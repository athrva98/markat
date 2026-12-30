### Fixed

- Gate `float64` `Cos`/`Sin` downcast on a new declarative `supports_fp64_trig` capability flag (`false` on OpenVINO CPU profiles, `true` elsewhere) in `export_ponnx()` so OpenVINO EP CPU no longer receives `TensorProto.DOUBLE` `Cos(7)`/`Sin` nodes from sinusoidal positional embeddings (such as `rtdetr_v2_r18vd` and `dfine-small-coco`), while preserving `float64` semantics on default/CUDA/TensorRT/MLAS/TPU/QNN profiles (#661).
