# Security

## Reporting a vulnerability

Report vulnerabilities privately through GitHub's security advisories of this repository ("Report a
vulnerability" in the Security tab), not in a public issue. Include the version, a description and, if
possible, a script that reproduces the problem. You will get an answer within 14 days.

## What ckksml protects, and what it does not

- **Confidentiality of the client's data against the server.** The client encrypts its inputs with the CKKS
  scheme of OpenFHE; the server computes on ciphertexts with public evaluation keys only and never holds the
  secret key. The default parameters target 128-bit classical security (HE standard); `security_level="none"`
  is insecure and exists only for tests.
- **The server is honest but curious.** It is assumed to follow the protocol. A malicious server could return a
  wrong result; ckksml does not verify the computation.
- **The model is not protected against the client.** The client decrypts model outputs (scores,
  probabilities, or values close to 0 and 1 in `label` modes, which still depend on the margin). A client that
  chooses its queries can learn about the model, as with any prediction API. The client artifact of
  `ckksml.deployment` holds no model parameters, but CKKS decryption reveals approximate values, not only the
  final decision.
- **The calibration box is public to the client.** By default it is the minimum and maximum of each feature
  in the data given to `compile`, which are often values of single records. Pass `input_bounds` (bounds known
  in advance, or `DPBounds` for epsilon-differentially private ones) when the calibration data is sensitive.
  Client-side steps of a `Pipeline` (imputers, encoders) ship their own fitted statistics.
- **Approximate arithmetic.** CKKS is approximate: decrypted values carry a small error. ckksml bounds every
  value to keep decryption correct, but results are not bit-exact.
- **No bootstrapping, no side-channel hardening** beyond what OpenFHE provides.

## Supported versions

Security fixes are released for the latest minor version.
