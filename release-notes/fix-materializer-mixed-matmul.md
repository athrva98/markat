### Fixed
- Guarded `low_prec_tensors` propagation in `src/markat/ponnx/materializer.py` so multi-input ops (`Add`, `Sub`, `Mul`, `Div`, `Concat`, `MatMul`, `Gemm`) only propagate a reduced-precision dtype when all non-empty inputs agree, preventing mixed `(float, float16)` `MatMul` type errors seen on `nvidia/segformer-b2-finetuned-ade-512-512`.
