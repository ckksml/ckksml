# Contributing

## Development environment

ckksml runs on Linux x86-64 with Python 3.12, the only Python version for which the `openfhe` package is
published. On Windows use WSL 2; on macOS use the Docker image (see `README.md`).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install "openfhe==1.6.1.0.24.4"          # the suffix is the Ubuntu release the package was built for
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[xgboost,torch,dev]"
```

If importing OpenFHE fails with `libgomp.so.1`, create the link once:
`cd "$(python -c 'import openfhe, os; print(os.path.dirname(openfhe.__file__))')/lib" && ln -s libgomp.so libgomp.so.1`.

## Checks

```bash
ruff check ckksml tests examples    # lint (configuration in pyproject.toml)
python -m pytest -q            # test suite, insecure small rings (minutes)
python -m pytest -q -m slow    # real 128-bit execution (tens of minutes, several GB of memory)
for f in tests/test_*.py; do python -m pytest -q "$f"; done   # as the CI runs it, one process per file, with less memory
```

The CI runs the lint and the test suite twice: with the oldest supported versions of the dependencies
(`.github/constraints-oldest.txt`) and with their latest releases, also every week, so that a new release of
scikit-learn, XGBoost or PyTorch is tested before users meet it. A change that needs a newer minimum version
raises the bound in `pyproject.toml` and the pin in `constraints-oldest.txt` together.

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
