## What this changes

<!-- One topic per pull request. -->

## Checks

- [ ] `ruff check ckksml tests` passes
- [ ] `python -m pytest -q` passes, and a new test covers the change
- [ ] `CHANGELOG.md` describes any change a user can see
- [ ] encrypted programs keep the guarantees in `DESIGN.md`: approximations inside their intervals, values inside
      the CKKS headroom, no model parameters in the client artifact
