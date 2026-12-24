//go:build bridgetest

// Go wrappers of the C functions, for bridge_test.go (cgo is not allowed in test files). Built only with the
// bridgetest tag: go test -race -tags bridgetest .
package main

/*
#include <stdint.h>
*/
import "C"

import (
	"errors"
	"unsafe"
)

func callErr(rc C.int) error {
	if rc == 0 {
		return nil
	}
	buf := make([]byte, 512)
	ckl_last_error(rc, (*C.char)(unsafe.Pointer(&buf[0])), C.int(len(buf)))
	for i, b := range buf {
		if b == 0 {
			buf = buf[:i]
			break
		}
	}
	return errors.New(string(buf))
}

func tNewContext(logN int, q, p []uint64) (uint64, error) {
	var out C.uint64_t
	rc := ckl_context_new(C.int(logN), (*C.uint64_t)(unsafe.Pointer(&q[0])), C.int(len(q)),
		(*C.uint64_t)(unsafe.Pointer(&p[0])), C.int(len(p)), &out)
	return uint64(out), callErr(rc)
}

func tKeygen(h uint64, steps []int64) error {
	var ptr *C.longlong
	if len(steps) > 0 {
		ptr = (*C.longlong)(unsafe.Pointer(&steps[0]))
	}
	return callErr(ckl_keygen(C.uint64_t(h), ptr, C.int(len(steps))))
}

func tEncrypt(h uint64, values []float64, level int, scale float64) (uint64, error) {
	var out C.uint64_t
	rc := ckl_encrypt(C.uint64_t(h), (*C.double)(unsafe.Pointer(&values[0])), C.int(len(values)), C.int(level),
		C.double(scale), &out)
	return uint64(out), callErr(rc)
}

func tDecrypt(h, ct uint64, n int) ([]float64, error) {
	values := make([]float64, n)
	return values, callErr(ckl_decrypt(C.uint64_t(h), C.uint64_t(ct), (*C.double)(unsafe.Pointer(&values[0])), C.int(n)))
}

func tBinary(op func(h, a, b C.uint64_t, out *C.uint64_t) C.int, h, a, b uint64) (uint64, error) {
	var out C.uint64_t
	return uint64(out), callErr(op(C.uint64_t(h), C.uint64_t(a), C.uint64_t(b), &out))
}

func tAdd(h, a, b uint64) (uint64, error) { return tBinary(ckl_add, h, a, b) }
func tMul(h, a, b uint64) (uint64, error) { return tBinary(ckl_mul, h, a, b) }

func tRotate(h, a uint64, k int64) (uint64, error) {
	var out C.uint64_t
	return uint64(out), callErr(ckl_rotate(C.uint64_t(h), C.uint64_t(a), C.longlong(k), &out))
}

func tRescale(h, a uint64, scale float64) (uint64, error) {
	var out C.uint64_t
	return uint64(out), callErr(ckl_rescale(C.uint64_t(h), C.uint64_t(a), C.double(scale), &out))
}

func tLoadCiphertext(h uint64, data []byte) error {
	var out C.uint64_t
	return callErr(ckl_ciphertext_load(C.uint64_t(h), (*C.uchar)(unsafe.Pointer(&data[0])), C.size_t(len(data)), &out))
}

func tFree(h uint64) { ckl_free(C.uint64_t(h)) }
