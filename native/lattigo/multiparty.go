package main

// Multiparty CKKS (ckksml/multiparty.py): n parties hold additive shares of the secret key, a server aggregates
// their messages, evaluates the model under the collective key and switches each party's results to that party's
// own key with the help of every party (Mouchet et al., "Multiparty homomorphic encryption from ring-learning-with-
// errors", PETS 2021, as implemented in Lattigo's multiparty package).
//
// Keys take two rounds. In the first, each party samples its share of the secret key and sends a share of the
// collective public key, of every rotation key and of the first round of the relinearization key, together with
// the public key of its own share (the key its results are switched to). The server aggregates them into the
// collective public key and the rotation keys, and sends back the collective public key, the aggregate of the first
// relinearization round and the parties' own public keys. In the second round each party sends its share of the
// second relinearization round, from which the server makes the relinearization key.
//
// The common random polynomials of the protocols come from a public seed chosen by the server; each protocol and
// each rotation draws from a pseudorandom generator keyed by the seed and a label of its own, so the parties and the
// server sample the same polynomials whatever the order of the calls.
//
// Messages are lists of byte strings: a little-endian uint32 count, then each string as a uint64 length and its
// bytes.

/*
#include <stdint.h>
#include <stdlib.h>
*/
import "C"

import (
	bytesio "encoding/binary"
	"errors"
	"fmt"
	"unsafe"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/multiparty"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/sampling"
)

// multipartyState is what a context keeps between the rounds of the key generation.
type multipartyState struct {
	seed      []byte
	ephSk     *rlwe.SecretKey                      // party: secret of the first relinearization round
	round1    *multiparty.RelinearizationKeyGenShare // server: aggregate of the first relinearization round
	galois    []*rlwe.GaloisKey                    // server: the collective rotation keys
	partyKeys []*rlwe.PublicKey                    // the parties' own public keys (targets of the key switch)
}

func packMessages(parts [][]byte) []byte {
	size := 4
	for _, p := range parts {
		size += 8 + len(p)
	}
	out := make([]byte, 0, size)
	out = bytesio.LittleEndian.AppendUint32(out, uint32(len(parts)))
	for _, p := range parts {
		out = bytesio.LittleEndian.AppendUint64(out, uint64(len(p)))
		out = append(out, p...)
	}
	return out
}

func unpackMessages(data []byte) ([][]byte, error) {
	if len(data) < 4 {
		return nil, errors.New("truncated multiparty message")
	}
	n := int(bytesio.LittleEndian.Uint32(data))
	if n > (len(data)-4)/8 {
		return nil, errors.New("malformed multiparty message: more parts than bytes")
	}
	pos, parts := 4, make([][]byte, 0, n)
	for i := 0; i < n; i++ {
		if pos+8 > len(data) {
			return nil, errors.New("truncated multiparty message")
		}
		l := bytesio.LittleEndian.Uint64(data[pos:])
		pos += 8
		if l > uint64(len(data)-pos) {
			return nil, errors.New("truncated multiparty message")
		}
		parts = append(parts, data[pos:pos+int(l)])
		pos += int(l)
	}
	if pos != len(data) {
		return nil, errors.New("malformed multiparty message: trailing bytes")
	}
	return parts, nil
}

type marshaler interface{ MarshalBinary() ([]byte, error) }

func marshalAll(objs ...marshaler) ([][]byte, error) {
	out := make([][]byte, len(objs))
	for i, o := range objs {
		b, err := o.MarshalBinary()
		if err != nil {
			return nil, err
		}
		out[i] = b
	}
	return out, nil
}

// crs is the common reference string of one protocol: a generator keyed by the session seed and a label.
func crs(seed []byte, label string, index uint64) (*sampling.KeyedPRNG, error) {
	key := append(append(append([]byte{}, seed...), []byte(label)...), bytesio.LittleEndian.AppendUint64(nil, index)...)
	return sampling.NewKeyedPRNG(key)
}

func galoisElements(ctx *context, steps *C.longlong, ns C.int) []uint64 {
	if ns <= 0 {
		return nil
	}
	ks := make([]int, int(ns))
	for i, s := range unsafe.Slice((*int64)(unsafe.Pointer(steps)), int(ns)) {
		ks[i] = int(s)
	}
	return ctx.params.GaloisElements(ks)
}

type keyProtocols struct {
	ckg    multiparty.PublicKeyGenProtocol
	rkg    multiparty.RelinearizationKeyGenProtocol
	gkg    multiparty.GaloisKeyGenProtocol
	ckgCRP multiparty.PublicKeyGenCRP
	rkgCRP multiparty.RelinearizationKeyGenCRP
	gkgCRP []multiparty.GaloisKeyGenCRP
}

func newKeyProtocols(ctx *context, seed []byte, galEls []uint64) (*keyProtocols, error) {
	p := &keyProtocols{
		ckg: multiparty.NewPublicKeyGenProtocol(ctx.params),
		rkg: multiparty.NewRelinearizationKeyGenProtocol(ctx.params),
		gkg: multiparty.NewGaloisKeyGenProtocol(ctx.params),
	}
	prng, err := crs(seed, "public key", 0)
	if err != nil {
		return nil, err
	}
	p.ckgCRP = p.ckg.SampleCRP(prng)
	if prng, err = crs(seed, "relinearization key", 0); err != nil {
		return nil, err
	}
	p.rkgCRP = p.rkg.SampleCRP(prng)
	for _, g := range galEls {
		if prng, err = crs(seed, "rotation key", g); err != nil {
			return nil, err
		}
		p.gkgCRP = append(p.gkgCRP, p.gkg.SampleCRP(prng))
	}
	return p, nil
}

// ckl_mp_party_round1 samples the party's share of the secret key and returns its first message: its own public
// key, its share of the collective public key, its first relinearization share and a share of every rotation key.
//
//export ckl_mp_party_round1
func ckl_mp_party_round1(h C.uint64_t, seed *C.uchar, seedn C.size_t, steps *C.longlong, ns C.int,
	outp **C.uchar, outn *C.size_t) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	s := append([]byte{}, goBytes(seed, seedn)...)
	galEls := galoisElements(ctx, steps, ns)
	p, err := newKeyProtocols(ctx, s, galEls)
	if err != nil {
		return fail(err)
	}
	kgen := ckks.NewKeyGenerator(ctx.params)
	ctx.sk = kgen.GenSecretKeyNew()
	ctx.decryptor = ckks.NewDecryptor(ctx.params, ctx.sk)
	own := kgen.GenPublicKeyNew(ctx.sk)

	ckgShare := p.ckg.AllocateShare()
	p.ckg.GenShare(ctx.sk, p.ckgCRP, &ckgShare)
	ephSk, r1, _ := p.rkg.AllocateShare()
	p.rkg.GenShareRoundOne(ctx.sk, p.rkgCRP, ephSk, &r1)
	objs := []marshaler{own, ckgShare, r1}
	for i, g := range galEls {
		share := p.gkg.AllocateShare()
		if err := p.gkg.GenShare(ctx.sk, g, p.gkgCRP[i], &share); err != nil {
			return fail(err)
		}
		objs = append(objs, share)
	}
	parts, err := marshalAll(objs...)
	if err != nil {
		return fail(err)
	}
	ctx.mp = &multipartyState{seed: s, ephSk: ephSk}
	return toBuffer(packMessages(parts), outp, outn)
}

// ckl_mp_server_round1 aggregates the first messages of the parties (a message of messages, one per party, in the
// order of the parties) into the collective public key and rotation keys, and returns the server's answer: the
// collective public key, the aggregate of the first relinearization round and the parties' own public keys.
//
//export ckl_mp_server_round1
func ckl_mp_server_round1(h C.uint64_t, seed *C.uchar, seedn C.size_t, steps *C.longlong, ns C.int,
	msg *C.uchar, msgn C.size_t, outp **C.uchar, outn *C.size_t) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	s := append([]byte{}, goBytes(seed, seedn)...)
	galEls := galoisElements(ctx, steps, ns)
	p, err := newKeyProtocols(ctx, s, galEls)
	if err != nil {
		return fail(err)
	}
	messages, err := unpackMessages(goBytes(msg, msgn))
	if err != nil {
		return fail(err)
	}
	if len(messages) < 2 {
		return fail(errors.New("multiparty keys need at least two parties"))
	}
	var ckgAgg multiparty.PublicKeyGenShare
	var rkgAgg multiparty.RelinearizationKeyGenShare
	gkgAgg := make([]multiparty.GaloisKeyGenShare, len(galEls))
	var own []*rlwe.PublicKey
	for k, m := range messages {
		parts, err := unpackMessages(m)
		if err != nil {
			return fail(err)
		}
		if len(parts) != 3+len(galEls) {
			return fail(fmt.Errorf("party %d sent %d key shares, expected %d", k, len(parts), 3+len(galEls)))
		}
		pk := rlwe.NewPublicKey(ctx.params)
		if err := decode(pk, parts[0], ctx.params); err != nil {
			return fail(fmt.Errorf("party %d: %w", k, err))
		}
		own = append(own, pk)
		var ckgShare multiparty.PublicKeyGenShare
		var r1 multiparty.RelinearizationKeyGenShare
		if err := decode(&ckgShare, parts[1], ctx.params); err != nil {
			return fail(fmt.Errorf("party %d: %w", k, err))
		}
		if err := decode(&r1, parts[2], ctx.params); err != nil {
			return fail(fmt.Errorf("party %d: %w", k, err))
		}
		if k == 0 {
			ckgAgg, rkgAgg = ckgShare, r1
		} else {
			p.ckg.AggregateShares(ckgAgg, ckgShare, &ckgAgg)
			p.rkg.AggregateShares(rkgAgg, r1, &rkgAgg)
		}
		for i := range galEls {
			var share multiparty.GaloisKeyGenShare
			if err := decode(&share, parts[3+i], ctx.params); err != nil {
				return fail(fmt.Errorf("party %d: %w", k, err))
			}
			if share.GaloisElement != galEls[i] {
				return fail(fmt.Errorf("party %d: rotation key share for the wrong rotation", k))
			}
			if k == 0 {
				gkgAgg[i] = share
			} else if err := p.gkg.AggregateShares(gkgAgg[i], share, &gkgAgg[i]); err != nil {
				return fail(err)
			}
		}
	}
	pk := rlwe.NewPublicKey(ctx.params)
	p.ckg.GenPublicKey(ckgAgg, p.ckgCRP, pk)
	galois := make([]*rlwe.GaloisKey, len(galEls))
	for i := range galEls {
		galois[i] = rlwe.NewGaloisKey(ctx.params)
		if err := p.gkg.GenGaloisKey(gkgAgg[i], p.gkgCRP[i], galois[i]); err != nil {
			return fail(err)
		}
	}
	ctx.setPublicKey(pk)
	ctx.mp = &multipartyState{seed: s, round1: &rkgAgg, galois: galois, partyKeys: own}
	objs := []marshaler{pk, rkgAgg}
	for _, k := range own {
		objs = append(objs, k)
	}
	parts, err := marshalAll(objs...)
	if err != nil {
		return fail(err)
	}
	return toBuffer(packMessages(parts), outp, outn)
}

// ckl_mp_party_round2 reads the server's answer to the first round (the party then encrypts under the collective
// public key) and returns the party's share of the second relinearization round.
//
//export ckl_mp_party_round2
func ckl_mp_party_round2(h C.uint64_t, msg *C.uchar, msgn C.size_t, outp **C.uchar, outn *C.size_t) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	if ctx.mp == nil || ctx.mp.ephSk == nil {
		return fail(errors.New("the first round of the multiparty keys has not been run"))
	}
	parts, err := unpackMessages(goBytes(msg, msgn))
	if err != nil {
		return fail(err)
	}
	if len(parts) < 4 {
		return fail(errors.New("malformed answer of the server"))
	}
	pk := rlwe.NewPublicKey(ctx.params)
	if err := decode(pk, parts[0], ctx.params); err != nil {
		return fail(err)
	}
	var round1 multiparty.RelinearizationKeyGenShare
	if err := decode(&round1, parts[1], ctx.params); err != nil {
		return fail(err)
	}
	var own []*rlwe.PublicKey
	for _, b := range parts[2:] {
		k := rlwe.NewPublicKey(ctx.params)
		if err := decode(k, b, ctx.params); err != nil {
			return fail(err)
		}
		own = append(own, k)
	}
	rkg := multiparty.NewRelinearizationKeyGenProtocol(ctx.params)
	_, _, r2 := rkg.AllocateShare()
	rkg.GenShareRoundTwo(ctx.mp.ephSk, ctx.sk, round1, &r2)
	ctx.mp.ephSk, ctx.mp.partyKeys = nil, own
	ctx.setPublicKey(pk)
	out, err := r2.MarshalBinary()
	if err != nil {
		return fail(err)
	}
	return toBuffer(out, outp, outn)
}

// ckl_mp_server_round2 aggregates the second relinearization round (a message of messages) and installs the
// collective evaluation keys: relinearization and rotations.
//
//export ckl_mp_server_round2
func ckl_mp_server_round2(h C.uint64_t, msg *C.uchar, msgn C.size_t) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	if ctx.mp == nil || ctx.mp.round1 == nil {
		return fail(errors.New("the first round of the multiparty keys has not been aggregated"))
	}
	messages, err := unpackMessages(goBytes(msg, msgn))
	if err != nil {
		return fail(err)
	}
	if len(messages) != len(ctx.mp.partyKeys) {
		return fail(fmt.Errorf("%d relinearization shares for %d parties", len(messages), len(ctx.mp.partyKeys)))
	}
	rkg := multiparty.NewRelinearizationKeyGenProtocol(ctx.params)
	var agg multiparty.RelinearizationKeyGenShare
	for k, m := range messages {
		var share multiparty.RelinearizationKeyGenShare
		if err := decode(&share, m, ctx.params); err != nil {
			return fail(fmt.Errorf("party %d: %w", k, err))
		}
		if k == 0 {
			agg = share
		} else {
			rkg.AggregateShares(agg, share, &agg)
		}
	}
	rlk := rlwe.NewRelinearizationKey(ctx.params)
	rkg.GenRelinearizationKey(*ctx.mp.round1, agg, rlk)
	ctx.setKeys(rlwe.NewMemEvaluationKeySet(rlk, ctx.mp.galois...))
	ctx.mp.round1, ctx.mp.galois = nil, nil
	return 0
}

func keySwitchProtocol(ctx *context, sigma float64) (multiparty.PublicKeySwitchProtocol, error) {
	if !(sigma > 0) {
		return multiparty.PublicKeySwitchProtocol{}, errors.New("the flooding noise must be positive")
	}
	return multiparty.NewPublicKeySwitchProtocol(ctx.params, ring.DiscreteGaussian{Sigma: sigma, Bound: 6 * sigma})
}

// ckl_mp_decrypt_share returns the party's share of the switch of a ciphertext to the own key of party target; the
// flooding noise (standard deviation sigma) hides the party's secret in the share.
//
//export ckl_mp_decrypt_share
func ckl_mp_decrypt_share(h C.uint64_t, a C.uint64_t, target C.int, sigma C.double, outp **C.uchar,
	outn *C.size_t) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	if ctx.sk == nil || ctx.mp == nil || ctx.mp.partyKeys == nil {
		return fail(errors.New("the multiparty keys are not ready"))
	}
	if int(target) < 0 || int(target) >= len(ctx.mp.partyKeys) {
		return fail(fmt.Errorf("no party %d", int(target)))
	}
	v, err := lookup(a)
	if err != nil {
		return fail(err)
	}
	if v, err = resolve(v); err != nil {
		return fail(err)
	}
	ct, ok := v.(*rlwe.Ciphertext)
	if !ok {
		return fail(errors.New("not a ciphertext"))
	}
	pcks, err := keySwitchProtocol(ctx, float64(sigma))
	if err != nil {
		return fail(err)
	}
	share := pcks.AllocateShare(ct.Level())
	pcks.GenShare(ctx.sk, ctx.mp.partyKeys[int(target)], ct, &share)
	out, err := share.MarshalBinary()
	if err != nil {
		return fail(err)
	}
	return toBuffer(out, outp, outn)
}

// ckl_mp_decrypt_combine aggregates the parties' shares (a message of messages) and returns the ciphertext switched
// to the target party's own key.
//
//export ckl_mp_decrypt_combine
func ckl_mp_decrypt_combine(h C.uint64_t, a C.uint64_t, msg *C.uchar, msgn C.size_t, out *C.uint64_t) (rc C.int) {
	defer guard(&rc)
	ctx, err := get[*context](h)
	if err != nil {
		return fail(err)
	}
	v, err := lookup(a)
	if err != nil {
		return fail(err)
	}
	if v, err = resolve(v); err != nil {
		return fail(err)
	}
	ct, ok := v.(*rlwe.Ciphertext)
	if !ok {
		return fail(errors.New("not a ciphertext"))
	}
	messages, err := unpackMessages(goBytes(msg, msgn))
	if err != nil {
		return fail(err)
	}
	if len(messages) == 0 {
		return fail(errors.New("no decryption shares"))
	}
	pcks, err := keySwitchProtocol(ctx, 1) // the noise matters only when the shares are made
	if err != nil {
		return fail(err)
	}
	var agg multiparty.PublicKeySwitchShare
	for k, m := range messages {
		var share multiparty.PublicKeySwitchShare
		if err := decode(&share, m, ctx.params); err != nil {
			return fail(fmt.Errorf("party %d: %w", k, err))
		}
		if share.Value[0].Level() != ct.Level() {
			return fail(fmt.Errorf("party %d: decryption share at level %d for a ciphertext at level %d", k,
				share.Value[0].Level(), ct.Level()))
		}
		if k == 0 {
			agg = share
		} else if err := pcks.AggregateShares(agg, share, &agg); err != nil {
			return fail(err)
		}
	}
	res := ckks.NewCiphertext(ctx.params, 1, ct.Level())
	pcks.KeySwitch(ct, agg, res)
	return output(out, res)
}
