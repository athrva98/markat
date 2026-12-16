### Fixed

- The ONNX Runtime CPU execution gate (export_onnx(verify_ort=True) and the optimization-corpus gate) now runs float16 Gemm/MatMul/Conv/ConvTranspose with float32 accumulation on every host. On aarch64 ORT 1.32.0 selects a float16-accumulating kernel that measured 55.9 dB on an artifact that measures 71.2 dB on x86-64; the emitted artifact is unchanged.
