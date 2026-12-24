// Package main is a C library over Lattigo's CKKS, for the lattigo backend of ckksml (ckksml/ckks/libraries/lattigo.py).
//
// Every Lattigo object (context, plaintext, ciphertext) lives in a table on the Go side and is named by a handle, a
// positive 64-bit integer, so no Go pointer crosses into C. Functions return 0 on success and -1 on failure, with the
// message in ckl_last_error. Byte buffers are allocated with malloc and released by ckl_buffer_free.
//
// Scales are explicit: the caller (Python) gives the scale of every encoding and sets the canonical scale of a level
// after each rescale, as the SEAL backend does, so that operands at the same level always have the same scale.
package main

/*
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"math/big"
	"os"
	"runtime/debug"
	"sync"
	"unsafe"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

type context struct {
	params    ckks.Parameters
	encoder   *ckks.Encoder
	eval      *ckks.Evaluator
	sk        *rlwe.SecretKey
	pk        *rlwe.PublicKey
	evk       *rlwe.MemEvaluationKeySet
	encryptor *rlwe.Encryptor
	decryptor *rlwe.Decryptor
}

// Ciphertexts become garbage as soon as Python releases them, and Go's default collector lets the heap grow to
// twice the live data before collecting: with ciphertexts of tens of megabytes that doubles the memory of a deep
// program. A collection at 10% of growth keeps the k-NN test at 4.9 GB instead of 8.1 GB, with the same running
// time. GOGC, when set, takes precedence.
func init() {
	if os.Getenv("GOGC") == "" {
		debug.SetGCPercent(10)
	}
}

var (
	mu      sync.Mutex
	objects = map[uint64]any{}
	next    uint64
	lastErr string
)

func put(v any) C.uint64_t {
	mu.Lock()
	defer mu.Unlock()
	next++
	objects[next] = v
	return C.uint64_t(next)
}

func get[T any](h C.uint64_t) (T, error) {
	mu.Lock()
	v, ok := objects[uint64(h)]
	mu.Unlock()
	var zero T
	if !ok {
		return zero, fmt.Errorf("unknown handle %d", uint64(h))
	}
	t, ok := v.(T)
	if !ok {
		return zero, fmt.Errorf("handle %d has type %T", uint64(h), v)
	}
	return t, nil
}

// fail records the error (and a recovered panic) and returns -1.
func fail(err error) C.int {
	mu.Lock()
	lastErr = err.Error()
	mu.Unlock()
	return -1
}

// guard turns a panic inside Lattigo into an error return instead of a crash of the Python process.
func guard(rc *C.int) {
	if r := recover(); r != nil {
		*rc = fail(fmt.Errorf("lattigo: %v", r))
	}
}

func output(out *C.uint64_t, v any) C.int {
	*out = put(v)
	return 0
}

func toBuffer(data []byte, outp **C.uchar, outn *C.size_t) C.int {
	p := C.malloc(C.size_t(len(data)) + 1)
	if p == nil {
		return fail(errors.New("out of memory"))
	}
	if len(data) > 0 {
		C.memcpy(p, unsafe.Pointer(&data[0]), C.size_t(len(data)))
	}
	*outp = (*C.uchar)(p)
	*outn = C.size_t(len(data))
	return 0
}

// goBytes copies a C buffer of any size (C.GoBytes takes a 32-bit length; evaluation keys can be larger).
func goBytes(buf *C.uchar, n C.size_t) []byte {
	data := make([]byte, int(n))
	if n > 0 {
		copy(data, unsafe.Slice((*byte)(unsafe.Pointer(buf)), int(n)))
	}
	return data
}

func uint64s(p *C.uint64_t, n C.int) []uint64 {
	out := make([]uint64, int(n))
	if n > 0 {
		src := unsafe.Slice((*uint64)(unsafe.Pointer(p)), int(n))
		copy(out, src)
	}
	return out
}

func float64s(p *C.double, n C.int) []float64 {
	out := make([]float64, int(n))
	if n > 0 {
		copy(out, unsafe.Slice((*float64)(unsafe.Pointer(p)), int(n)))
	}
	return out
}

//export ckl_last_error
func ckl_last_error(buf *C.char, n C.int) C.int {
	mu.Lock()
	msg := lastErr
	mu.Unlock()
	if n <= 0 {
		return C.int(len(msg))
	}
	b := unsafe.Slice((*byte)(unsafe.Pointer(buf)), int(n))
	k := copy(b[:int(n)-1], msg)
	b[k] = 0
	return C.int(len(msg))
}

//export ckl_free
func ckl_free(h C.uint64_t) {
	mu.Lock()
	delete(objects, uint64(h))
	mu.Unlock()
}

//export ckl_count
func ckl_count() C.int {
	mu.Lock()
	defer mu.Unlock()
	return C.int(len(objects))
}

//export ckl_buffer_free
func ckl_buffer_free(p unsafe.Pointer) {
	C.free(p)
}

// ------------------------------------------------------------------------------------------------------------ context

//export ckl_context_new
func ckl_context_new(logN C.int, q *C.uint64_t, nq C.int, p *C.uint64_t, np C.int, out *C.uint64_t) (rc C.int) {
	defer guard(&rc)
	params, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN:            int(logN),
		Q:               uint64s(q, nq),
		P:               uint64s(p, np),
		LogDefaultScale: 40,
		Xs:              rlwe.DefaultXs,
		Xe:              rlwe.DefaultXe,
	})
	if err != nil {
		return fail(err)
	}
	ctx := &context{params: params, encoder: ckks.NewEncoder(params)}
	ctx.eval = ckks.NewEvaluator(params, nil)
	return output(out, ctx)
}

//export ckl_slots
func ckl_slots(h C.uint64_t) C.int {
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	return C.int(ctx.params.MaxSlots())
}

//export ckl_keygen
func ckl_keygen(h C.uint64_t, steps *C.longlong, ns C.int) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	kgen := ckks.NewKeyGenerator(ctx.params)
	ctx.sk, ctx.pk = kgen.GenKeyPairNew()
	rlk := kgen.GenRelinearizationKeyNew(ctx.sk)
	ks := make([]int, int(ns))
	if ns > 0 {
		for i, s := range unsafe.Slice((*int64)(unsafe.Pointer(steps)), int(ns)) {
			ks[i] = int(s)
		}
	}
	var gks []*rlwe.GaloisKey
	if len(ks) > 0 {
		gks = kgen.GenGaloisKeysNew(ctx.params.GaloisElements(ks), ctx.sk)
	}
	ctx.evk = rlwe.NewMemEvaluationKeySet(rlk, gks...)
	ctx.eval = ckks.NewEvaluator(ctx.params, ctx.evk)
	ctx.encryptor = ckks.NewEncryptor(ctx.params, ctx.pk)
	ctx.decryptor = ckks.NewDecryptor(ctx.params, ctx.sk)
	return 0
}

// Key kinds of ckl_key_save and ckl_key_load. The evaluation keys travel as two blobs, the relinearization key and
// the rotation keys, as with the other backends of ckksml.
const (
	keySecret   = 0
	keyPublic   = 1
	keyRelin    = 2
	keyRotation = 3
)

//export ckl_key_save
func ckl_key_save(h C.uint64_t, which C.int, outp **C.uchar, outn *C.size_t) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	var data []byte
	switch which {
	case keySecret:
		if ctx.sk == nil {
			return fail(errors.New("no secret key"))
		}
		data, err = ctx.sk.MarshalBinary()
	case keyPublic:
		if ctx.pk == nil {
			return fail(errors.New("no public key"))
		}
		data, err = ctx.pk.MarshalBinary()
	case keyRelin, keyRotation:
		if ctx.evk == nil {
			return fail(errors.New("no evaluation keys"))
		}
		part := &rlwe.MemEvaluationKeySet{}
		if which == keyRelin {
			part.RelinearizationKey = ctx.evk.RelinearizationKey
		} else if len(ctx.evk.GaloisKeys) == 0 {
			return toBuffer(nil, outp, outn) // no rotation keys: an empty blob
		} else {
			part.GaloisKeys = ctx.evk.GaloisKeys
		}
		data, err = part.MarshalBinary()
	default:
		return fail(fmt.Errorf("unknown key kind %d", int(which)))
	}
	if err != nil {
		return fail(err)
	}
	return toBuffer(data, outp, outn)
}

//export ckl_key_load
func ckl_key_load(h C.uint64_t, which C.int, buf *C.uchar, n C.size_t) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	data := goBytes(buf, n)
	switch which {
	case keySecret:
		sk := new(rlwe.SecretKey)
		if err = sk.UnmarshalBinary(data); err != nil {
			return fail(err)
		}
		ctx.sk, ctx.decryptor = sk, ckks.NewDecryptor(ctx.params, sk)
	case keyPublic:
		pk := new(rlwe.PublicKey)
		if err = pk.UnmarshalBinary(data); err != nil {
			return fail(err)
		}
		ctx.pk, ctx.encryptor = pk, ckks.NewEncryptor(ctx.params, pk)
	case keyRelin, keyRotation:
		part := new(rlwe.MemEvaluationKeySet)
		if err = part.UnmarshalBinary(data); err != nil {
			return fail(err)
		}
		if ctx.evk == nil {
			ctx.evk = rlwe.NewMemEvaluationKeySet(nil)
		}
		if which == keyRelin {
			ctx.evk.RelinearizationKey = part.RelinearizationKey
		} else {
			ctx.evk.GaloisKeys = part.GaloisKeys
		}
		ctx.eval = ckks.NewEvaluator(ctx.params, ctx.evk)
	default:
		return fail(fmt.Errorf("unknown key kind %d", int(which)))
	}
	return 0
}

// ------------------------------------------------------------------------------------------------- encode, encrypt

func encode(ctx *context, vals *C.double, n C.int, level C.int, scale C.double) (*rlwe.Plaintext, error) {
	if int(level) < 0 || int(level) > ctx.params.MaxLevel() {
		return nil, fmt.Errorf("level %d outside 0..%d", int(level), ctx.params.MaxLevel())
	}
	if int(n) > ctx.params.MaxSlots() {
		return nil, fmt.Errorf("%d values do not fit in %d slots", int(n), ctx.params.MaxSlots())
	}
	pt := ckks.NewPlaintext(ctx.params, int(level))
	pt.Scale = rlwe.NewScale(float64(scale))
	if err := ctx.encoder.Encode(float64s(vals, n), pt); err != nil {
		return nil, err
	}
	return pt, nil
}

//export ckl_plaintext
func ckl_plaintext(h C.uint64_t, vals *C.double, n C.int, level C.int, scale C.double, out *C.uint64_t) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	pt, err := encode(ctx, vals, n, level, scale)
	if err != nil {
		return fail(err)
	}
	return output(out, pt)
}

//export ckl_encrypt
func ckl_encrypt(h C.uint64_t, vals *C.double, n C.int, level C.int, scale C.double, out *C.uint64_t) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	if ctx.encryptor == nil {
		return fail(errors.New("no public key"))
	}
	pt, err := encode(ctx, vals, n, level, scale)
	if err != nil {
		return fail(err)
	}
	ct, err := ctx.encryptor.EncryptNew(pt)
	if err != nil {
		return fail(err)
	}
	return output(out, ct)
}

//export ckl_decrypt
func ckl_decrypt(h C.uint64_t, hct C.uint64_t, vals *C.double, n C.int) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	ct, err := get[*rlwe.Ciphertext](hct)
	if err != nil {
		return fail(err)
	}
	if ctx.decryptor == nil {
		return fail(errors.New("no secret key"))
	}
	values := make([]float64, ctx.params.MaxSlots())
	if err = ctx.encoder.Decode(ctx.decryptor.DecryptNew(ct), values); err != nil {
		return fail(err)
	}
	if int(n) > len(values) {
		return fail(fmt.Errorf("asked for %d values, the ciphertext has %d", int(n), len(values)))
	}
	copy(unsafe.Slice((*float64)(unsafe.Pointer(vals)), int(n)), values)
	return 0
}

// ----------------------------------------------------------------------------------------------------- arithmetic

func ciphertexts(h C.uint64_t, handles ...C.uint64_t) (*context, []*rlwe.Ciphertext, error) {
	ctx, err := get[*context](h)
	if err != nil {
		return nil, nil, err
	}
	cts := make([]*rlwe.Ciphertext, len(handles))
	for i, hc := range handles {
		if cts[i], err = get[*rlwe.Ciphertext](hc); err != nil {
			return nil, nil, err
		}
	}
	return ctx, cts, nil
}

// binary applies a ciphertext-ciphertext operation; the operands must have the same level and scale.
func binary(h, a, b C.uint64_t, out *C.uint64_t, op func(*ckks.Evaluator, *rlwe.Ciphertext, *rlwe.Ciphertext) (*rlwe.Ciphertext, error)) (rc C.int) {
	defer guard(&rc)
	ctx, cts, err := ciphertexts(h, a, b)
	if err != nil {
		return fail(err)
	}
	if cts[0].Level() != cts[1].Level() {
		return fail(fmt.Errorf("operands at levels %d and %d", cts[0].Level(), cts[1].Level()))
	}
	res, err := op(ctx.eval, cts[0], cts[1])
	if err != nil {
		return fail(err)
	}
	return output(out, res)
}

//export ckl_add
func ckl_add(h, a, b C.uint64_t, out *C.uint64_t) C.int {
	return binary(h, a, b, out, func(e *ckks.Evaluator, x, y *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
		return e.AddNew(x, y)
	})
}

//export ckl_sub
func ckl_sub(h, a, b C.uint64_t, out *C.uint64_t) C.int {
	return binary(h, a, b, out, func(e *ckks.Evaluator, x, y *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
		return e.SubNew(x, y)
	})
}

//export ckl_mul
func ckl_mul(h, a, b C.uint64_t, out *C.uint64_t) C.int {
	return binary(h, a, b, out, func(e *ckks.Evaluator, x, y *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
		return e.MulRelinNew(x, y)
	})
}

//export ckl_add_inplace
func ckl_add_inplace(h, acc, b C.uint64_t) (rc C.int) {
	defer guard(&rc)
	ctx, cts, err := ciphertexts(h, acc, b)
	if err != nil {
		return fail(err)
	}
	if err = ctx.eval.Add(cts[0], cts[1], cts[0]); err != nil {
		return fail(err)
	}
	return 0
}

// plain applies a ciphertext-plaintext operation.
func plain(h, a, p C.uint64_t, out *C.uint64_t, op func(*ckks.Evaluator, *rlwe.Ciphertext, *rlwe.Plaintext) (*rlwe.Ciphertext, error)) (rc C.int) {
	defer guard(&rc)
	ctx, cts, err := ciphertexts(h, a)
	if err != nil {
		return fail(err)
	}
	pt, err := get[*rlwe.Plaintext](p)
	if err != nil {
		return fail(err)
	}
	res, err := op(ctx.eval, cts[0], pt)
	if err != nil {
		return fail(err)
	}
	return output(out, res)
}

//export ckl_add_plain
func ckl_add_plain(h, a, p C.uint64_t, out *C.uint64_t) C.int {
	return plain(h, a, p, out, func(e *ckks.Evaluator, x *rlwe.Ciphertext, y *rlwe.Plaintext) (*rlwe.Ciphertext, error) {
		return e.AddNew(x, y)
	})
}

//export ckl_sub_plain
func ckl_sub_plain(h, a, p C.uint64_t, out *C.uint64_t) C.int {
	return plain(h, a, p, out, func(e *ckks.Evaluator, x *rlwe.Ciphertext, y *rlwe.Plaintext) (*rlwe.Ciphertext, error) {
		return e.SubNew(x, y)
	})
}

// ckl_mul_plain multiplies by a plaintext without rescaling: the scale of the result is the product of the scales.
//
//export ckl_mul_plain
func ckl_mul_plain(h, a, p C.uint64_t, out *C.uint64_t) C.int {
	return plain(h, a, p, out, func(e *ckks.Evaluator, x *rlwe.Ciphertext, y *rlwe.Plaintext) (*rlwe.Ciphertext, error) {
		return e.MulNew(x, y)
	})
}

// ckl_add_const adds a real constant, encoded at the scale of the ciphertext.
//
//export ckl_add_const
func ckl_add_const(h, a C.uint64_t, c C.double, out *C.uint64_t) (rc C.int) {
	defer guard(&rc)
	ctx, cts, err := ciphertexts(h, a)
	if err != nil {
		return fail(err)
	}
	// AddNew would give the result the default scale of the parameters; a copy keeps the scale of the operand.
	res := cts[0].CopyNew()
	if err = ctx.eval.Add(cts[0], float64(c), res); err != nil {
		return fail(err)
	}
	return output(out, res)
}

// rounded is round(c * scale) as an integer.
func rounded(c, scale float64) (*big.Int, error) {
	if math.IsNaN(c) || math.IsInf(c, 0) {
		return nil, fmt.Errorf("constant %v is not finite", c)
	}
	f := new(big.Float).SetPrec(256).SetFloat64(c)
	f.Mul(f, new(big.Float).SetPrec(256).SetFloat64(scale))
	half := big.NewFloat(0.5)
	if f.Sign() >= 0 {
		f.Add(f, half)
	} else {
		f.Sub(f, half)
	}
	k, _ := f.Int(nil)
	return k, nil
}

// mulInt multiplies by round(c * scale), an integer, which needs no encoding, and records the scale.
func mulInt(e *ckks.Evaluator, ct *rlwe.Ciphertext, c, scale float64, out *rlwe.Ciphertext) error {
	k, err := rounded(c, scale)
	if err != nil {
		return err
	}
	s := ct.Scale
	if err = e.Mul(ct, k, out); err != nil {
		return err
	}
	out.Scale = s.Mul(rlwe.NewScale(scale))
	return nil
}

// ckl_mul_const multiplies by the constant c encoded at scale (no rescale).
//
//export ckl_mul_const
func ckl_mul_const(h, a C.uint64_t, c, scale C.double, out *C.uint64_t) (rc C.int) {
	defer guard(&rc)
	ctx, cts, err := ciphertexts(h, a)
	if err != nil {
		return fail(err)
	}
	res := cts[0].CopyNew()
	if err = mulInt(ctx.eval, cts[0], float64(c), float64(scale), res); err != nil {
		return fail(err)
	}
	return output(out, res)
}

// ckl_wsum is sum_i w_i * ct_i with every w_i encoded at scale (no rescale); the ciphertexts must share a level
// and a scale.
//
//export ckl_wsum
func ckl_wsum(h C.uint64_t, handles *C.uint64_t, ws *C.double, n C.int, scale C.double, out *C.uint64_t) (rc C.int) {
	defer guard(&rc)
	if n < 1 {
		return fail(errors.New("empty weighted sum"))
	}
	hs := unsafe.Slice((*C.uint64_t)(unsafe.Pointer(handles)), int(n))
	ctx, cts, err := ciphertexts(h, hs...)
	if err != nil {
		return fail(err)
	}
	weights := float64s(ws, n)
	acc := cts[0].CopyNew()
	if err = mulInt(ctx.eval, cts[0], weights[0], float64(scale), acc); err != nil {
		return fail(err)
	}
	tmp := cts[0].CopyNew()
	for i := 1; i < len(cts); i++ {
		if cts[i].Level() != acc.Level() {
			return fail(fmt.Errorf("weighted sum over levels %d and %d", acc.Level(), cts[i].Level()))
		}
		if err = mulInt(ctx.eval, cts[i], weights[i], float64(scale), tmp); err != nil {
			return fail(err)
		}
		if err = ctx.eval.Add(acc, tmp, acc); err != nil {
			return fail(err)
		}
	}
	return output(out, acc)
}

//export ckl_neg
func ckl_neg(h, a C.uint64_t, out *C.uint64_t) (rc C.int) {
	defer guard(&rc)
	ctx, cts, err := ciphertexts(h, a)
	if err != nil {
		return fail(err)
	}
	res := cts[0].CopyNew()
	if err = ctx.eval.Mul(cts[0], -1, res); err != nil {
		return fail(err)
	}
	res.Scale = cts[0].Scale
	return output(out, res)
}

// ckl_rescale divides by the last prime and sets the scale of the result to scale (the canonical scale of the
// level below; it differs from the exact quotient by rounding of the float scales only).
//
//export ckl_rescale
func ckl_rescale(h, a C.uint64_t, scale C.double, out *C.uint64_t) (rc C.int) {
	defer guard(&rc)
	ctx, cts, err := ciphertexts(h, a)
	if err != nil {
		return fail(err)
	}
	if cts[0].Level() == 0 {
		return fail(errors.New("the ciphertext has no level left"))
	}
	res := ckks.NewCiphertext(ctx.params, cts[0].Degree(), cts[0].Level()-1)
	if err = ctx.eval.Rescale(cts[0], res); err != nil {
		return fail(err)
	}
	res.Scale = rlwe.NewScale(float64(scale))
	return output(out, res)
}

//export ckl_drop_level
func ckl_drop_level(h, a C.uint64_t, levels C.int, out *C.uint64_t) (rc C.int) {
	defer guard(&rc)
	ctx, cts, err := ciphertexts(h, a)
	if err != nil {
		return fail(err)
	}
	if int(levels) < 0 || int(levels) > cts[0].Level() {
		return fail(fmt.Errorf("cannot drop %d levels from level %d", int(levels), cts[0].Level()))
	}
	return output(out, ctx.eval.DropLevelNew(cts[0], int(levels)))
}

//export ckl_rotate
func ckl_rotate(h, a C.uint64_t, k C.longlong, out *C.uint64_t) (rc C.int) {
	defer guard(&rc)
	ctx, cts, err := ciphertexts(h, a)
	if err != nil {
		return fail(err)
	}
	res, err := ctx.eval.RotateNew(cts[0], int(k))
	if err != nil {
		return fail(err)
	}
	return output(out, res)
}

//export ckl_info
func ckl_info(a C.uint64_t, level *C.int, scale *C.double) (rc C.int) {
	defer guard(&rc)
	ct, err := get[*rlwe.Ciphertext](a)
	if err != nil {
		return fail(err)
	}
	f, _ := ct.Scale.Value.Float64()
	*level = C.int(ct.Level())
	*scale = C.double(f)
	return 0
}

// ---------------------------------------------------------------------------------------------------- ciphertexts

//export ckl_ciphertext_save
func ckl_ciphertext_save(a C.uint64_t, outp **C.uchar, outn *C.size_t) (rc C.int) {
	defer guard(&rc)
	ct, err := get[*rlwe.Ciphertext](a)
	if err != nil {
		return fail(err)
	}
	data, err := ct.MarshalBinary()
	if err != nil {
		return fail(err)
	}
	return toBuffer(data, outp, outn)
}

//export ckl_ciphertext_load
func ckl_ciphertext_load(h C.uint64_t, buf *C.uchar, n C.size_t, out *C.uint64_t) (rc C.int) {
	defer guard(&rc)
	if _, err := get[*context](h); err != nil {
		return fail(err)
	}
	ct := new(rlwe.Ciphertext)
	if err := ct.UnmarshalBinary(goBytes(buf, n)); err != nil {
		return fail(err)
	}
	return output(out, ct)
}

func main() {}
