Enforce strict no-EP-emulation across `OrtEpOracle`, `create_oracle()`, and
`resolve_ponnx()`: non-CPU Execution Providers always require and verify the
exact requested primary EP on the created `InferenceSession`, `fallback_to_cpu=True`
is rejected with `ValueError`, and Windows `OpenVINOExecutionProvider` runs
register runtime libraries via `onnxruntime.tools.add_openvino_win_libs` before
session creation.
