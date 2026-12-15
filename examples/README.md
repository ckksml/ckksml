# Examples

Each script runs on its own with the datasets shipped in scikit-learn and executes under encryption at 128-bit
security.

| Script | What it shows | Time |
|---|---|---|
| `quickstart.py` | a logistic regression predicting in the clear, in simulation and on ciphertexts | about 15 s |
| `deployment.py` | model owner, client and server, each with only its own archive and keys | about 10 s |
| `private_bounds.py` | a decision tree whose calibration box is computed with differential privacy | about 1.5 min |

```bash
python examples/quickstart.py
```

Times were measured on a laptop and include loading OpenFHE.
