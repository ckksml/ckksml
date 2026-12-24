# ckksml-lattigo

[Lattigo](https://github.com/tuneinsight/lattigo)'s CKKS scheme as a C library, for the `lattigo` backend of
[ckksml](https://github.com/ckksml/ckksml). Install it next to ckksml and pick the backend:

```bash
pip install ckksml ckksml-lattigo
```

```python
from ckksml.sklearn import LogisticRegression
from ckksml import CKKSParams

model = LogisticRegression(ckks_params=CKKSParams(backend="lattigo")).fit(X, y)
model.compile(X)
model.predict(X_test, fhe="execute")
```

The package holds one compiled library (`bridge.go`, built with `go build -buildmode=c-shared`) and no Python code
beyond the function that locates it. It does not use the Python C API, so one wheel per platform serves every
CPython 3 version.

## Building from source

Needs Go (the version in `go.mod`) and a C compiler for cgo: gcc or clang, MinGW-w64 on Windows.

```bash
pip install ./native/lattigo          # from a checkout of ckksml
```

For development, `CKKSML_LATTIGO_LIBRARY=/path/to/libckksml_lattigo.so` makes ckksml load a library built by hand.

## Licence

The bridge is BSD-3-Clause, like ckksml (`LICENSE`). The compiled library also contains Lattigo, Apache-2.0
(Copyright 2022 EPFL, Tune Insight SA; see `NOTICE`), and the Go modules listed with their licences (BSD-3-Clause,
MIT, ISC) in `THIRD_PARTY_LICENSES.txt`.
