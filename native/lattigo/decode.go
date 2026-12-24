package main

// Decoding of everything that comes from outside the process: ciphertexts, keys and multiparty shares. Lattigo's
// decoders trust the data. A size header is allocated before the data behind it is read, so a few bytes can ask for
// terabytes; and the polynomial arithmetic takes the length of a coefficient row from its first operand and walks it
// eight words at a time without bounds checks, so a short row read from the network makes Lattigo read and write
// past the end of a buffer. decode refuses both before Lattigo touches the object.

import (
	bytesio "encoding/binary"
	"errors"
	"fmt"
	"io"
	"reflect"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/buffer"
)

// boundedReader is a buffer.Reader that refuses a size header larger than the data left. Lattigo reads every size
// header, and nothing else, with an 8-byte Peek (coefficient rows are read in one Peek of the whole row), and every
// element it then reads takes at least 8 bytes.
type boundedReader struct{ *buffer.Buffer }

func (r boundedReader) Peek(n int) ([]byte, error) {
	b, err := r.Buffer.Peek(n)
	if err == nil && n == 8 {
		if v := bytesio.LittleEndian.Uint64(b); v > uint64(r.Buffer.Size()-8)/8 {
			return nil, fmt.Errorf("a length of %d exceeds the %d bytes left", v, r.Buffer.Size()-8)
		}
	}
	return b, err
}

// decode reads obj from data: the whole of data, with bounded headers, and every coefficient row of the object of
// length N, the ring degree of the context.
func decode(obj io.ReaderFrom, data []byte, params ckks.Parameters) error {
	r := boundedReader{buffer.NewBuffer(data)}
	if _, err := obj.ReadFrom(r); err != nil {
		return fmt.Errorf("malformed data: %w", err)
	}
	if r.Buffer.Size() != 0 {
		return errors.New("malformed data: trailing bytes")
	}
	if err := checkRows(reflect.ValueOf(obj), params.N()); err != nil {
		return fmt.Errorf("malformed data: %w", err)
	}
	return nil
}

// checkRows walks a decoded object and checks that every coefficient row ([]uint64) has n entries.
func checkRows(v reflect.Value, n int) error {
	switch v.Kind() {
	case reflect.Pointer, reflect.Interface:
		if !v.IsNil() {
			return checkRows(v.Elem(), n)
		}
	case reflect.Struct:
		if v.Type().PkgPath() == "math/big" {
			return nil
		}
		for i := 0; i < v.NumField(); i++ {
			if err := checkRows(v.Field(i), n); err != nil {
				return err
			}
		}
	case reflect.Slice, reflect.Array:
		if v.Type().Elem().Kind() == reflect.Uint64 {
			if v.Len() != n {
				return fmt.Errorf("a coefficient row of %d entries, not %d", v.Len(), n)
			}
			return nil
		}
		for i := 0; i < v.Len(); i++ {
			if err := checkRows(v.Index(i), n); err != nil {
				return err
			}
		}
	case reflect.Map:
		it := v.MapRange()
		for it.Next() {
			if err := checkRows(it.Value(), n); err != nil {
				return err
			}
		}
	}
	return nil
}

// decodeCiphertext reads a ciphertext of degree 1, in the NTT domain, at a level of the context, with the slots of
// the context.
func decodeCiphertext(data []byte, params ckks.Parameters) (*rlwe.Ciphertext, error) {
	ct := new(rlwe.Ciphertext)
	if err := decode(ct, data, params); err != nil {
		return nil, err
	}
	if ct.MetaData == nil || !ct.IsNTT || len(ct.Value) != 2 {
		return nil, errors.New("malformed ciphertext: not a CKKS ciphertext of degree 1 in the NTT domain")
	}
	rows := len(ct.Value[0].Coeffs)
	if rows == 0 || rows > params.MaxLevel()+1 || len(ct.Value[1].Coeffs) != rows {
		return nil, fmt.Errorf("malformed ciphertext: %d and %d rows for at most %d levels", rows,
			len(ct.Value[1].Coeffs), params.MaxLevel()+1)
	}
	if ct.LogDimensions != params.LogMaxDimensions() {
		return nil, errors.New("malformed ciphertext: slots of another ring")
	}
	return ct, nil
}
