# Security

## Reporting a vulnerability

Report vulnerabilities privately through GitHub's security advisories of this repository ("Report a
vulnerability" in the Security tab), not in a public issue. Include the version, a description and, if
possible, a script that reproduces the problem. You will get an answer within 14 days.

## What ckksml protects, and what it does not

- **Confidentiality of the client's data against the server.** The client encrypts its inputs with CKKS (OpenFHE,
  Lattigo or SEAL); the server computes on ciphertexts with public evaluation keys only and never holds the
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
- **Several data owners (`ckksml.multiparty`).** The owners hold additive shares of the secret key, and every
  owner takes part in each decryption. The server and the owners are assumed to follow the protocol, and the
  server not to collude with an owner: a server allied with an owner could ask every owner for decryption shares
  of another owner's ciphertexts, aimed at its ally, and no owner can tell such ciphertexts from results. An owner
  alone learns only its own predictions and how many samples each owner sent; the server alone learns those
  counts and nothing else. Decryption shares carry Gaussian noise
  (standard deviation 2^30 by default, `noise_flooding_bits`) that hides each owner's key share.
- **Bootstrapping (Lattigo).** It uses Lattigo's default circuit at 128-bit security; its precision (about 24
  bits) is below that of a computation without bootstrapping. The bound of the model's values that it needs is
  derived from the calibration data and stays in the server's files.
- **ckksml-engine is experimental.** This optional backend is our own implementation of CKKS and has had no external
  review. ckksml never chooses it by itself. Do not use it to protect real data.
- **No side-channel hardening** beyond what the CKKS libraries provide.

## Supported versions

Security fixes are released for the latest minor version.
