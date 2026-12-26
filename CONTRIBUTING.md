# Contributing

## Development environment

ckksml needs Python 3.12 or later, on Linux, Windows or macOS (see `README.md#platforms`). OpenFHE comes with it and
the other backends with the `all-backends` extra. The packages of the three libraries are built in their own
repositories: [any-openfhe](https://github.com/enkando/any-openfhe),
[any-seal](https://github.com/enkando/any-seal) and
[any-lattigo](https://github.com/enkando/any-lattigo), which holds the Go code of the Lattigo bridge.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[all-backends,xgboost,torch,dev]"
```

`CKKSML_BACKEND=openfhe|lattigo|seal|ckksml-engine` runs the test suite on one backend; tests deeper than SEAL allows are
skipped on it.

## Checks

```bash
ruff check ckksml tests examples    # lint (configuration in pyproject.toml)
python -m pytest -q            # test suite, insecure small rings (minutes)
python -m pytest -q -m slow    # real 128-bit execution (tens of minutes, several GB of memory)
.github/run-tests.sh           # as the CI runs it, one process per file, with less memory
```

The CI runs the lint and the test suite on OpenFHE, SEAL, Lattigo and ckksml-engine, on Linux, Windows and macOS, and installs the
built package with OpenFHE, SEAL and Lattigo on a clean machine of each system. On Linux the suite runs with the oldest
supported versions of the dependencies (`.github/constraints-oldest.txt`) and with their latest releases, also every
week, so that a new release of scikit-learn, XGBoost or PyTorch is tested before users meet it. A change that needs a
newer minimum version raises the bound in `pyproject.toml` and the pin in `constraints-oldest.txt` together.

## Changes

- One topic per pull request, with a test. A fixed defect gets a test in `tests/test_regressions.py` that
  fails before the fix.
- Every change that a user can see goes in `CHANGELOG.md`, under the unreleased version.
- Encrypted programs must keep the guarantees described in `DESIGN.md`: every approximation evaluated inside
  its interval, every value inside the CKKS headroom computed by `value_bound`, and nothing of the model in the
  client artifact (`client_view`).

## Releases

1. Set the version in `ckksml/version.py` (`pyproject.toml` reads it from there), date its section in
   `CHANGELOG.md`, and update `version` and `date-released` in `CITATION.cff`.
2. Tag the commit `v<version>` and push the tag. `.github/workflows/release.yml` builds and checks the source and
   wheel distributions and publishes a GitHub release with them and the notes of that version in `CHANGELOG.md`.
   When the repository variable `PUBLISH_TO_PYPI` is `true`, it also publishes them to PyPI with trusted
   publishing, so no token is stored in the repository.
