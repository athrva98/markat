### Added
- Extended cross-site boundary `Cast` elimination in `markat.ponnx.materializer._eliminate_redundant_cast_pairs`:
  - Supports multi-output `Split` when all non-empty outputs are non-graph-outputs flowing only into matching entry casts, promoted candidates, or dtype-agnostic shape queries (`Shape`, `Size`).
  - Extends `_CAST_PUSH_THROUGH_OPS` with `Split`, `Gather`, `Expand`, `Tile`, `Where`, `Neg`, `Abs`, `Sqrt`, `Reciprocal`, `Pow`, and float `ConstantOfShape`, using per-op float data indices (`_float_data_indices`) so integer indices/shapes/splits and boolean conditions stay untouched.
  - Supports cloning/casting `Constant` (`value` tensor of dtype `FLOAT`) and float `ConstantOfShape` nodes without mutating sources shared with unpromoted consumers.
  - Ignores dtype-agnostic `Shape`/`Size` consumers during Pass A/B closure and redirects them past eliminated `Cast` nodes.
  - Adds Pass C to eliminate identity `Cast(T -> T)` nodes, collapse lossless `Cast(fp16->fp32)->Cast(fp32->fp16)` and `Cast(bf16->fp32)->Cast(fp32->bf16)` chains (never collapsing intentional `fp32->fp16->fp32` rounding), and prune dead `Cast`/`Constant`/`ConstantOfShape` nodes.
