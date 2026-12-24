// Package main is a C library over Lattigo's CKKS, for the lattigo backend of ckksml (ckksml/ckks/libraries/lattigo.py).
//
// Every Lattigo object (context, plaintext, ciphertext) lives in a table on the Go side and is named by a handle, a
// positive 64-bit integer, so no Go pointer crosses into C. Functions return 0 on success and a positive code on failure, with the
// message, by the code the call returned, in ckl_last_error. Byte buffers are allocated with malloc and released by ckl_buffer_free.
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
	"io"
	"math"
	"math/big"
	"os"
	"runtime"
	"runtime/debug"
	"strconv"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/bootstrapping"
	"github.com/tuneinsight/lattigo/v6/circuits/ckks/dft"
	"github.com/tuneinsight/lattigo/v6/circuits/ckks/mod1"
	"github.com/tuneinsight/lattigo/v6/circuits/ckks/polynomial"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

type context struct {
	params  ckks.Parameters
	mu      sync.Mutex // guards sk, pk, evk, workers, sealers and openers
	workers chan *ckks.Evaluator
	sealers chan *sealer
	openers chan *opener
	sk      *rlwe.SecretKey
	pk      *rlwe.PublicKey
	evk     *rlwe.MemEvaluationKeySet

	// bootstrapping (ckl_boot_setup): its parameters, its evaluation keys, an evaluator made at the first
	// bootstrap (its precomputed DFT matrices are large and shared) and the copies that run at the same time
	btp     *bootstrapping.Parameters
	btpEvk  *bootstrapping.EvaluationKeys
	btpBase *bootstrapping.Evaluator
	boots   chan *bootstrapping.Evaluator

	mp *multipartyState // multiparty keys (multiparty.go)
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
	errs    = map[C.int]string{} // messages of failed calls, by the code the call returned
	lastErr C.int
)

// maxErrs bounds the messages kept for codes that nobody asks about.
const maxErrs = 1024

func put(v any) C.uint64_t {
	mu.Lock()
	defer mu.Unlock()
	next++
	objects[next] = v
	return C.uint64_t(next)
}

func lookup(h C.uint64_t) (any, error) {
	mu.Lock()
	v, ok := objects[uint64(h)]
	mu.Unlock()
	if !ok {
		return nil, fmt.Errorf("unknown handle %d", uint64(h))
	}
	return v, nil
}

// get returns the object of a handle, waiting for it when an operation is still computing it.
func get[T any](h C.uint64_t) (T, error) {
	var zero T
	v, err := lookup(h)
	if err == nil {
		v, err = resolve(v)
	}
	if err != nil {
		return zero, err
	}
	t, ok := v.(T)
	if !ok {
		return zero, fmt.Errorf("handle %d has type %T", uint64(h), v)
	}
	return t, nil
}

// fail records the error (or a recovered panic) and returns a positive code for it, which ckl_last_error takes:
// calls that fail at the same time on several threads keep their own messages.
func fail(err error) C.int {
	mu.Lock()
	defer mu.Unlock()
	if len(errs) >= maxErrs {
		clear(errs)
	}
	if lastErr++; lastErr <= 0 {
		lastErr = 1
	}
	errs[lastErr] = err.Error()
	return lastErr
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

// ckl_last_error gives the message of the call that returned code: its length when n <= 0, otherwise the message,
// cut to n-1 bytes and terminated, after which the message is forgotten.
//
//export ckl_last_error
func ckl_last_error(code C.int, buf *C.char, n C.int) C.int {
	mu.Lock()
	defer mu.Unlock()
	msg, ok := errs[code]
	if !ok {
		msg = fmt.Sprintf("error %d (no message kept)", int(code))
	}
	if n <= 0 || buf == nil {
		return C.int(len(msg))
	}
	delete(errs, code)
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
	ctx := &context{params: params}
	ctx.setKeys(nil)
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
	ctx.setKeys(rlwe.NewMemEvaluationKeySet(rlk, gks...))
	ctx.setPublicKey(ctx.pk)
	ctx.setSecretKey(ctx.sk)
	if ctx.btp != nil {
		btpEvk, _, err := ctx.btp.GenEvaluationKeys(ctx.sk)
		if err != nil {
			return fail(err)
		}
		ctx.setBootstrapKeys(btpEvk)
	}
	return 0
}

// Key kinds of ckl_key_save and ckl_key_load. The evaluation keys travel as two blobs, the relinearization key and
// the rotation keys, as with the other backends of ckksml.
const (
	keySecret    = 0
	keyPublic    = 1
	keyRelin     = 2
	keyRotation  = 3
	keyBootstrap = 4
)

// serializable is what Lattigo's keys and ciphertexts implement.
type serializable interface {
	BinarySize() int
	WriteTo(w io.Writer) (int64, error)
}

// cWriter writes into a C buffer of known size.
type cWriter struct {
	buf []byte
	n   int
}

func (w *cWriter) Write(p []byte) (int, error) {
	if len(p) > len(w.buf)-w.n {
		return 0, errors.New("serialized object larger than its BinarySize")
	}
	w.n += copy(w.buf[w.n:], p)
	return len(p), nil
}

// serialize writes v straight into a C buffer, without an intermediate Go slice: evaluation keys of deep models
// take several gigabytes, and each extra copy is as large.
func serialize(v serializable, outp **C.uchar, outn *C.size_t) C.int {
	size := v.BinarySize()
	p := C.malloc(C.size_t(size) + 1)
	if p == nil {
		return fail(fmt.Errorf("out of memory for %d bytes", size))
	}
	w := &cWriter{buf: unsafe.Slice((*byte)(p), size)}
	if _, err := v.WriteTo(w); err != nil {
		C.free(p)
		return fail(err)
	}
	*outp = (*C.uchar)(p)
	*outn = C.size_t(w.n)
	return 0
}

// keyObject is the key of kind which, or nil for an empty set of rotation keys.
func keyObject(ctx *context, which C.int) (serializable, error) {
	ctx.mu.Lock()
	pk, evk := ctx.pk, ctx.evk
	ctx.mu.Unlock()
	switch which {
	case keySecret:
		if ctx.sk == nil {
			return nil, errors.New("no secret key")
		}
		return ctx.sk, nil
	case keyPublic:
		if pk == nil {
			return nil, errors.New("no public key")
		}
		return pk, nil
	case keyRelin, keyRotation:
		if evk == nil {
			return nil, errors.New("no evaluation keys")
		}
		if which == keyRelin {
			return &rlwe.MemEvaluationKeySet{RelinearizationKey: evk.RelinearizationKey}, nil
		}
		if len(evk.GaloisKeys) == 0 {
			return nil, nil
		}
		return &rlwe.MemEvaluationKeySet{GaloisKeys: evk.GaloisKeys}, nil
	case keyBootstrap:
		ctx.mu.Lock()
		btpEvk := ctx.btpEvk
		ctx.mu.Unlock()
		if btpEvk == nil {
			return nil, nil
		}
		return btpEvk, nil
	}
	return nil, fmt.Errorf("unknown key kind %d", int(which))
}

//export ckl_key_save
func ckl_key_save(h C.uint64_t, which C.int, outp **C.uchar, outn *C.size_t) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	key, err := keyObject(ctx, which)
	if err != nil {
		return fail(err)
	}
	if key == nil {
		return toBuffer(nil, outp, outn) // no rotation keys: an empty blob
	}
	return serialize(key, outp, outn)
}

// ckl_key_size is the serialized size of a key, without serializing it.
//
//export ckl_key_size
func ckl_key_size(h C.uint64_t, which C.int, out *C.size_t) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	key, err := keyObject(ctx, which)
	if err != nil {
		return fail(err)
	}
	*out = 0
	if key != nil {
		*out = C.size_t(key.BinarySize())
	}
	return 0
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
		if err = decode(sk, data, ctx.params); err != nil {
			return fail(err)
		}
		ctx.setSecretKey(sk)
	case keyPublic:
		pk := new(rlwe.PublicKey)
		if err = decode(pk, data, ctx.params); err != nil {
			return fail(err)
		}
		ctx.setPublicKey(pk)
	case keyRelin, keyRotation:
		part := new(rlwe.MemEvaluationKeySet)
		if err = decode(part, data, ctx.params); err != nil {
			return fail(err)
		}
		evk := rlwe.NewMemEvaluationKeySet(nil)
		if ctx.evk != nil {
			evk.RelinearizationKey, evk.GaloisKeys = ctx.evk.RelinearizationKey, ctx.evk.GaloisKeys
		}
		if which == keyRelin {
			evk.RelinearizationKey = part.RelinearizationKey
		} else {
			evk.GaloisKeys = part.GaloisKeys
		}
		ctx.setKeys(evk)
	case keyBootstrap:
		if ctx.btp == nil {
			return fail(errors.New("bootstrapping keys given to a context without bootstrapping"))
		}
		btpEvk := new(bootstrapping.EvaluationKeys)
		if err = decode(btpEvk, data, ctx.params); err != nil {
			return fail(err)
		}
		ctx.setBootstrapKeys(btpEvk)
	default:
		return fail(fmt.Errorf("unknown key kind %d", int(which)))
	}
	return 0
}

// ------------------------------------------------------------------------------------------------- bootstrapping

// ckl_boot_setup adds bootstrapping to a context, before its keys: the context's parameters become the residual parameters of
// Lattigo's bootstrapping, whose circuit takes its own primes above them (Lattigo's default circuit, 2^-138 failure
// probability with its sparse-secret encapsulation). It gives the bits of the modulus of the bootstrapping
// parameters (Q and P), which the caller checks against its security table, and the multiplicative depth of the
// circuit. Below 2^16 (rings without security, for tests) the message ratio is raised as in Lattigo's examples.
//
//export ckl_boot_setup
func ckl_boot_setup(h C.uint64_t, logScale C.int, logQP *C.double, depth *C.int) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	// the circuit returns its result at the default scale of the residual parameters, which must be the scale of
	// the top level of the caller's chain (2^logScale)
	residual := ctx.params.ParametersLiteral()
	residual.LogDefaultScale = int(logScale)
	params, err := ckks.NewParametersFromLiteral(residual)
	if err != nil {
		return fail(err)
	}
	logN := params.LogN()
	lit := bootstrapping.ParametersLiteral{LogN: &logN, Xs: params.Xs()}
	btp, err := bootstrapping.NewParametersFromLiteral(params, lit)
	if err != nil {
		return fail(err)
	}
	if logN < 16 {
		btp.Mod1ParametersLiteral.LogMessageRatio += 16 - logN
	}
	ctx.mu.Lock()
	ctx.params, ctx.btp = params, &btp
	ctx.mu.Unlock()
	*logQP = C.double(btp.BootstrappingParameters.LogQP())
	*depth = C.int(btp.BootstrappingParameters.MaxLevel() - btp.ResidualParameters.MaxLevel())
	return 0
}

// setBootstrapKeys installs the bootstrapping keys; evaluators made with the previous keys are dropped.
func (ctx *context) setBootstrapKeys(evk *bootstrapping.EvaluationKeys) {
	ctx.mu.Lock()
	ctx.btpEvk, ctx.btpBase = evk, nil
	ctx.boots = make(chan *bootstrapping.Evaluator, runtime.NumCPU())
	ctx.mu.Unlock()
}

// bootstrapper takes a bootstrapping evaluator of the context, or makes one; release gives it back. The first
// is made with Lattigo's constructor, which precomputes the DFT matrices; the others are copies that share those
// matrices (read only) and have their own evaluators and buffers.
func (ctx *context) bootstrapper() (*bootstrapping.Evaluator, func(), error) {
	ctx.mu.Lock()
	defer ctx.mu.Unlock()
	if ctx.btp == nil || ctx.btpEvk == nil {
		return nil, nil, errors.New("no bootstrapping keys")
	}
	pool := ctx.boots
	release := func(b *bootstrapping.Evaluator) func() {
		return func() {
			select {
			case pool <- b:
			default:
			}
		}
	}
	select {
	case b := <-pool:
		return b, release(b), nil
	default:
	}
	if ctx.btpBase == nil {
		base, err := bootstrapping.NewEvaluator(*ctx.btp, ctx.btpEvk)
		if err != nil {
			return nil, nil, err
		}
		ctx.btpBase = base
		return base, release(base), nil
	}
	b := *ctx.btpBase
	params := b.BootstrappingParameters
	b.Evaluator = ckks.NewEvaluator(params, b.EvaluationKeys)
	b.DFTEvaluator = dft.NewEvaluator(params, b.Evaluator)
	b.Mod1Evaluator = mod1.NewEvaluator(b.Evaluator, polynomial.NewEvaluator(params, b.Evaluator), b.Mod1Parameters)
	return &b, release(&b), nil
}

// ckl_bootstrap refreshes a ciphertext to the top level of the residual parameters, at their default scale. The
// message is first read as m / 2^logB (a change of the recorded scale, no computation), so that it lies in [-1, 1]
// as the circuit needs, and multiplied back by the integer 2^logB afterwards, which consumes no level. The
// ciphertext must keep one level (Lattigo scales it to Q[0]/ratio with one rescale).
//
//export ckl_bootstrap
func ckl_bootstrap(h, a C.uint64_t, logB C.int, out *C.uint64_t) C.int {
	shift := int(logB)
	return unary(h, a, out, func(e *ckks.Evaluator, x *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
		ctx, err := get[*context](h)
		if err != nil {
			return nil, err
		}
		b, release, err := ctx.bootstrapper()
		if err != nil {
			return nil, err
		}
		defer release()
		in := x.CopyNew()
		factor := new(big.Int).Lsh(big.NewInt(1), uint(shift))
		in.Scale = in.Scale.Mul(rlwe.NewScale(factor))
		res, err := b.Bootstrap(in)
		if err != nil {
			return nil, err
		}
		if shift > 0 {
			s := res.Scale
			if err = e.Mul(res, factor, res); err != nil {
				return nil, err
			}
			res.Scale = s
		}
		return res, nil
	})
}

// ------------------------------------------------------------------------------------------------- encode, encrypt

func encode(ctx *context, ecd *ckks.Encoder, values []float64, level int, scale float64) (*rlwe.Plaintext, error) {
	if level < 0 || level > ctx.params.MaxLevel() {
		return nil, fmt.Errorf("level %d outside 0..%d", level, ctx.params.MaxLevel())
	}
	if len(values) > ctx.params.MaxSlots() {
		return nil, fmt.Errorf("%d values do not fit in %d slots", len(values), ctx.params.MaxSlots())
	}
	pt := ckks.NewPlaintext(ctx.params, level)
	pt.Scale = rlwe.NewScale(scale)
	if err := ecd.Encode(values, pt); err != nil {
		return nil, err
	}
	return pt, nil
}

// ckl_plaintext encodes a vector on a worker (the values are copied first).
//
//export ckl_plaintext
func ckl_plaintext(h C.uint64_t, vals *C.double, n C.int, level C.int, scale C.double, out *C.uint64_t) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	values, lvl, s := float64s(vals, n), int(level), float64(scale)
	return spawn(h, out, nil, func(e *ckks.Evaluator, _ []any) (any, error) {
		return encode(ctx, e.Encoder, values, lvl, s)
	})
}

// sealer encrypts on a worker: Lattigo's encryptors and encoders are not safe for concurrent use. Each encryptor
// draws its randomness from its own generator, seeded from crypto/rand.
type sealer struct {
	ecd *ckks.Encoder
	enc *rlwe.Encryptor
}

// ckl_encrypt encrypts a vector on a worker (the values are copied first).
//
//export ckl_encrypt
func ckl_encrypt(h C.uint64_t, vals *C.double, n C.int, level C.int, scale C.double, out *C.uint64_t) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	ctx.mu.Lock()
	pk, sealers := ctx.pk, ctx.sealers
	ctx.mu.Unlock()
	if pk == nil {
		return fail(errors.New("no public key"))
	}
	values, lvl, s := float64s(vals, n), int(level), float64(scale)
	return spawn(h, out, nil, func(_ *ckks.Evaluator, _ []any) (any, error) {
		var w *sealer
		select {
		case w = <-sealers:
		default:
			w = &sealer{ecd: ckks.NewEncoder(ctx.params), enc: ckks.NewEncryptor(ctx.params, pk)}
		}
		defer func() {
			select {
			case sealers <- w:
			default:
			}
		}()
		pt, err := encode(ctx, w.ecd, values, lvl, s)
		if err != nil {
			return nil, err
		}
		return w.enc.EncryptNew(pt)
	})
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
	ctx.mu.Lock()
	sk, openers := ctx.sk, ctx.openers
	ctx.mu.Unlock()
	if sk == nil {
		return fail(errors.New("no secret key"))
	}
	var w *opener
	select {
	case w = <-openers:
	default:
		w = &opener{ecd: ckks.NewEncoder(ctx.params), dec: ckks.NewDecryptor(ctx.params, sk)}
	}
	defer func() {
		select {
		case openers <- w:
		default:
		}
	}()
	values := make([]float64, ctx.params.MaxSlots())
	if err = w.ecd.Decode(w.dec.DecryptNew(ct), values); err != nil {
		return fail(err)
	}
	if int(n) > len(values) {
		return fail(fmt.Errorf("asked for %d values, the ciphertext has %d", int(n), len(values)))
	}
	copy(unsafe.Slice((*float64)(unsafe.Pointer(vals)), int(n)), values)
	return 0
}

// ----------------------------------------------------------------------------------------------------- arithmetic
//
// Operations are asynchronous: each call checks its operands, registers a promise for the result and returns its
// handle at once; a goroutine computes the result as soon as the operands are ready. Python thus issues the
// program while Go evaluates its independent operations on all cores, without changes to the programs. Every
// goroutine computes with its own evaluator (Lattigo's evaluators hold buffers and are not safe for concurrent
// use; the keys are shared and only read). Functions that read a result (decryption, serialization, ckl_info)
// wait for it, and the error of a failed operation is reported there and by the operations that use its result.

// promise is the result of an operation that runs on a worker goroutine.
type promise struct {
	done chan struct{}
	v    any
	err  error
}

// resolve waits for v when it is a promise.
func resolve(v any) (any, error) {
	if p, ok := v.(*promise); ok {
		<-p.done
		return p.v, p.err
	}
	return v, nil
}

// limits bounds the operations: started and not yet finished (and so the memory of results not yet used), and
// computing at the same time (and so the evaluators).
type limits struct {
	inflight chan struct{}
	running  chan struct{}
}

var current atomic.Pointer[limits]

func setThreads(n int) {
	if n < 1 {
		n = runtime.NumCPU()
	}
	runtime.GOMAXPROCS(n)
	current.Store(&limits{inflight: make(chan struct{}, 4*n), running: make(chan struct{}, n)})
}

func init() {
	n := runtime.GOMAXPROCS(0)
	if v, err := strconv.Atoi(os.Getenv("CKKSML_NUM_THREADS")); err == nil && v > 0 {
		n = v
	}
	setThreads(n)
}

// ckl_set_threads sets the number of operations computed at the same time (0: one per CPU).
//
//export ckl_set_threads
func ckl_set_threads(n C.int) {
	setThreads(int(n))
}

//export ckl_threads
func ckl_threads() C.int {
	return C.int(cap(current.Load().running))
}

// evaluator takes an evaluator of the context, or makes one; release gives it back.
func (ctx *context) evaluator() (*ckks.Evaluator, func()) {
	ctx.mu.Lock()
	pool, evk := ctx.workers, ctx.evk
	ctx.mu.Unlock()
	var e *ckks.Evaluator
	select {
	case e = <-pool:
	default:
		e = ckks.NewEvaluator(ctx.params, keySet(evk))
	}
	return e, func() {
		select {
		case pool <- e:
		default:
		}
	}
}

// keySet is evk as an rlwe.EvaluationKeySet (a nil pointer must become a nil interface).
func keySet(evk *rlwe.MemEvaluationKeySet) rlwe.EvaluationKeySet {
	if evk == nil {
		return nil
	}
	return evk
}

// opener decrypts and decodes. A client may decrypt on several threads; each concurrent decryption takes its own
// decryptor and encoder, as Lattigo asks of goroutines that share keys (ShallowCopy), and reads the secret key under
// the lock, since loading a key replaces it.
type opener struct {
	ecd *ckks.Encoder
	dec *rlwe.Decryptor
}

// setSecretKey installs the secret key; decryptors made with the previous key are dropped.
func (ctx *context) setSecretKey(sk *rlwe.SecretKey) {
	ctx.mu.Lock()
	ctx.sk = sk
	ctx.openers = make(chan *opener, runtime.NumCPU())
	ctx.mu.Unlock()
}

// setPublicKey installs the public key; encryptors made with the previous key are dropped.
func (ctx *context) setPublicKey(pk *rlwe.PublicKey) {
	ctx.mu.Lock()
	ctx.pk = pk
	ctx.sealers = make(chan *sealer, runtime.NumCPU())
	ctx.mu.Unlock()
}

// setKeys installs the evaluation keys; evaluators made with the previous keys are dropped.
func (ctx *context) setKeys(evk *rlwe.MemEvaluationKeySet) {
	ctx.mu.Lock()
	ctx.evk = evk
	ctx.workers = make(chan *ckks.Evaluator, runtime.NumCPU())
	ctx.mu.Unlock()
}

// spawn starts f on the results of the inputs and returns, in out, the handle of its result.
func spawn(h C.uint64_t, out *C.uint64_t, inputs []C.uint64_t, f func(e *ckks.Evaluator, in []any) (any, error)) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	values := make([]any, len(inputs))
	for i, hi := range inputs {
		if values[i], err = lookup(hi); err != nil {
			return fail(err)
		}
	}
	lim := current.Load()
	lim.inflight <- struct{}{}
	p := &promise{done: make(chan struct{})}
	*out = put(p)
	go func() {
		defer func() { <-lim.inflight }()
		defer close(p.done)
		defer func() {
			if r := recover(); r != nil {
				p.err = fmt.Errorf("lattigo: %v", r)
			}
		}()
		for i, v := range values {
			if values[i], p.err = resolve(v); p.err != nil {
				return
			}
		}
		lim.running <- struct{}{}
		defer func() { <-lim.running }()
		e, release := ctx.evaluator()
		defer release()
		p.v, p.err = f(e, values)
	}()
	return 0
}

// asCiphertexts checks that every value is a ciphertext.
func asCiphertexts(values []any) ([]*rlwe.Ciphertext, error) {
	cts := make([]*rlwe.Ciphertext, len(values))
	for i, v := range values {
		ct, ok := v.(*rlwe.Ciphertext)
		if !ok {
			return nil, fmt.Errorf("operand %d is a %T, not a ciphertext", i, v)
		}
		cts[i] = ct
	}
	return cts, nil
}

// unary applies an operation to one ciphertext.
func unary(h, a C.uint64_t, out *C.uint64_t, op func(*ckks.Evaluator, *rlwe.Ciphertext) (*rlwe.Ciphertext, error)) C.int {
	return spawn(h, out, []C.uint64_t{a}, func(e *ckks.Evaluator, in []any) (any, error) {
		cts, err := asCiphertexts(in)
		if err != nil {
			return nil, err
		}
		return op(e, cts[0])
	})
}

// binary applies a ciphertext-ciphertext operation; the operands must have the same level and scale.
func binary(h, a, b C.uint64_t, out *C.uint64_t, op func(*ckks.Evaluator, *rlwe.Ciphertext, *rlwe.Ciphertext) (*rlwe.Ciphertext, error)) C.int {
	return spawn(h, out, []C.uint64_t{a, b}, func(e *ckks.Evaluator, in []any) (any, error) {
		cts, err := asCiphertexts(in)
		if err != nil {
			return nil, err
		}
		if cts[0].Level() != cts[1].Level() {
			return nil, fmt.Errorf("operands at levels %d and %d", cts[0].Level(), cts[1].Level())
		}
		return op(e, cts[0], cts[1])
	})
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

// ckl_sum adds n ciphertexts of the same level and scale.
//
//export ckl_sum
func ckl_sum(h C.uint64_t, handles *C.uint64_t, n C.int, out *C.uint64_t) (rc C.int) {
	defer guard(&rc)
	if n < 1 {
		return fail(errors.New("empty sum"))
	}
	hs := append([]C.uint64_t(nil), unsafe.Slice((*C.uint64_t)(unsafe.Pointer(handles)), int(n))...)
	return spawn(h, out, hs, func(e *ckks.Evaluator, in []any) (any, error) {
		cts, err := asCiphertexts(in)
		if err != nil {
			return nil, err
		}
		acc := cts[0].CopyNew()
		for i := 1; i < len(cts); i++ {
			if cts[i].Level() != acc.Level() {
				return nil, fmt.Errorf("sum over levels %d and %d", acc.Level(), cts[i].Level())
			}
			if err = e.Add(acc, cts[i], acc); err != nil {
				return nil, err
			}
		}
		return acc, nil
	})
}

// plain applies a ciphertext-plaintext operation.
func plain(h, a, p C.uint64_t, out *C.uint64_t, op func(*ckks.Evaluator, *rlwe.Ciphertext, *rlwe.Plaintext) (*rlwe.Ciphertext, error)) C.int {
	return spawn(h, out, []C.uint64_t{a, p}, func(e *ckks.Evaluator, in []any) (any, error) {
		ct, ok := in[0].(*rlwe.Ciphertext)
		if !ok {
			return nil, fmt.Errorf("operand 0 is a %T, not a ciphertext", in[0])
		}
		pt, ok := in[1].(*rlwe.Plaintext)
		if !ok {
			return nil, fmt.Errorf("operand 1 is a %T, not a plaintext", in[1])
		}
		return op(e, ct, pt)
	})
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
func ckl_add_const(h, a C.uint64_t, c C.double, out *C.uint64_t) C.int {
	value := float64(c)
	return unary(h, a, out, func(e *ckks.Evaluator, x *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
		// AddNew would give the result the default scale of the parameters; a copy keeps the scale of the operand.
		res := x.CopyNew()
		return res, e.Add(x, value, res)
	})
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
func ckl_mul_const(h, a C.uint64_t, c, scale C.double, out *C.uint64_t) C.int {
	value, s := float64(c), float64(scale)
	return unary(h, a, out, func(e *ckks.Evaluator, x *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
		res := x.CopyNew()
		return res, mulInt(e, x, value, s, res)
	})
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
	hs := append([]C.uint64_t(nil), unsafe.Slice((*C.uint64_t)(unsafe.Pointer(handles)), int(n))...)
	weights, s := float64s(ws, n), float64(scale)
	return spawn(h, out, hs, func(e *ckks.Evaluator, in []any) (any, error) {
		cts, err := asCiphertexts(in)
		if err != nil {
			return nil, err
		}
		acc := cts[0].CopyNew()
		if err = mulInt(e, cts[0], weights[0], s, acc); err != nil {
			return nil, err
		}
		tmp := cts[0].CopyNew()
		for i := 1; i < len(cts); i++ {
			if cts[i].Level() != acc.Level() {
				return nil, fmt.Errorf("weighted sum over levels %d and %d", acc.Level(), cts[i].Level())
			}
			if err = mulInt(e, cts[i], weights[i], s, tmp); err != nil {
				return nil, err
			}
			if err = e.Add(acc, tmp, acc); err != nil {
				return nil, err
			}
		}
		return acc, nil
	})
}

//export ckl_neg
func ckl_neg(h, a C.uint64_t, out *C.uint64_t) C.int {
	return unary(h, a, out, func(e *ckks.Evaluator, x *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
		res := x.CopyNew()
		if err := e.Mul(x, -1, res); err != nil {
			return nil, err
		}
		res.Scale = x.Scale
		return res, nil
	})
}

// ckl_rescale divides by the last prime and sets the scale of the result to scale (the canonical scale of the
// level below; it differs from the exact quotient by rounding of the float scales only).
//
//export ckl_rescale
func ckl_rescale(h, a C.uint64_t, scale C.double, out *C.uint64_t) C.int {
	s := float64(scale)
	return unary(h, a, out, func(e *ckks.Evaluator, x *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
		if x.Level() == 0 {
			return nil, errors.New("the ciphertext has no level left")
		}
		res := ckks.NewCiphertext(*e.GetParameters(), x.Degree(), x.Level()-1)
		if err := e.Rescale(x, res); err != nil {
			return nil, err
		}
		res.Scale = rlwe.NewScale(s)
		return res, nil
	})
}

//export ckl_drop_level
func ckl_drop_level(h, a C.uint64_t, levels C.int, out *C.uint64_t) C.int {
	k := int(levels)
	return unary(h, a, out, func(e *ckks.Evaluator, x *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
		if k < 0 || k > x.Level() {
			return nil, fmt.Errorf("cannot drop %d levels from level %d", k, x.Level())
		}
		return e.DropLevelNew(x, k), nil
	})
}

//export ckl_rotate
func ckl_rotate(h, a C.uint64_t, k C.longlong, out *C.uint64_t) C.int {
	step := int(k)
	return unary(h, a, out, func(e *ckks.Evaluator, x *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
		return e.RotateNew(x, step)
	})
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
	return serialize(ct, outp, outn)
}

//export ckl_ciphertext_load
func ckl_ciphertext_load(h C.uint64_t, buf *C.uchar, n C.size_t, out *C.uint64_t) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	ct, err := decodeCiphertext(goBytes(buf, n), ctx.params)
	if err != nil {
		return fail(err)
	}
	return output(out, ct)
}

func main() {}
