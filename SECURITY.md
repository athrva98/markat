# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 0.2.x | Yes |
| < 0.2 | No |

## Reporting a vulnerability

Report suspected vulnerabilities privately to **athrva98@gmail.com**. Do not open a public issue, discussion, or pull request that describes the issue before it has been addressed.

Please include:

- the affected version or commit;
- the platform and Python/PyTorch/ONNX versions;
- a minimal reproducer or the model input that triggers the issue;
- the impact you believe is possible;
- any suggested mitigation.

You will receive an acknowledgement on a best-effort basis, normally within five business days. Confirmed issues will be fixed on a private branch and disclosed with a release note once a fix is available.

## Scope

This policy covers the Markat compiler, its generated ONNX graphs, and the exported runner header. Vulnerabilities in PyTorch, ONNX, ONNX Runtime, SymPy, NumPy, Rich, or a target runtime should be reported to the respective project, though a report here is still useful if Markat's use of the dependency is the root cause.
