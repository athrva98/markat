# Changelog

All notable changes to Markat are documented here. This project follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and uses
[Semantic Versioning](https://semver.org/).

## [0.3.1] — 2026-12-06

### Fixed
- Eliminate x86-64 AVX2 `vpmaddubsw` `int16` pair saturation in static INT8 QDQ
  exports (`StaticINT8QDQLinear`, `StaticINT8QDQConv2d`). ONNX Runtime's
  `QDQS8ToU8Transformer` lowers signed `INT8 (zp=0)` activation Q/DQ boundaries
  to `UINT8 (zp=128)` (`U8S8` `QLinearConv`/`QGemm`/`QLinearMatMul`), which
  saturates 16-bit pair accumulators on non-VNNI AVX2 CPUs (e.g., AMD Zen 3,
  dropping ResNet-18 ORT parity from ~32 dB to 12.6 dB) whenever same-sign
  adjacent weight pairs sum above 128. Per-output-channel QDQ weight scales now
  bound adjacent same-sign weight pairs to `<= 128` across Linear, NCHW/NHWC
  `im2col`, and per-tap `MlasConvSymPackW` layouts, making AVX2 `vpmaddubsw`
  bit-identical to 32-bit VNNI/TensorCore accumulation and restoring strict
  universal ORT parity floors (`>= 25 dB` / `>= 0.99` cosine on ResNet-18,
  `> 45–50 dB` on robotics bundles).

## [0.3.0] — 2026-12-05

First public release of the Markat compiler (`markat-compiler` on PyPI).

### Compiler IR (MKT-101)
- Unified canonical operator registry mapping `call_function`, `call_method`,
  `call_module`, and `torch.ops.aten.*` overload spellings onto typed
  descriptors; cost model and e-graph dispatch go through the registry with
  zero string heuristics.
- `canonicalize_graph` normalizes tensor-layout method calls (`view`,
  `reshape`, `transpose`, `permute`, `flatten`, `split`, `chunk`,
  `contiguous`, `clone`) and elides inference `detach` / provable scalar
  identities; rank-dependent rewrites require a concrete shape.
- `torch.cond`, `scan`, and `while_loop` regions are discovered and
  recursively simplified (`markat.ir.regions`); bounded fixed-trip scans
  unroll on backends that forbid ONNX `Loop`/`Scan`; the EP audit recurses
  into `If`/`Loop`/`Scan` subgraphs (MKT-104).

### Dynamic shapes (MKT-102)
- `dynamic_shapes` (`torch.export.Dim` declarations) flow through
  `markat.simplify` and `markat.export_onnx`: exported ONNX keeps named
  symbolic axes; one artifact serves any in-range shape (verified for an MLP,
  ViT-B/32 at B=1/4/8, and a two-input model with `batch` and `seq` axes).
- Symbolic interval metadata with (min, typical, max) bounds; the e-graph
  only accepts rewrites that improve at the typical point and never regress
  at sampled endpoints, priced on the artifact actually spliced.

### Operator coverage (MKT-103)
- Exact shapes and roofline FLOPs for `Conv1d/2d/3d`, `ConvTranspose2d`,
  depthwise and grouped convolutions, `GroupNorm`, `InstanceNorm2d`,
  `RMSNorm`, `F.interpolate`, `F.grid_sample`.
- Affine folding: Conv/ConvTranspose + BatchNorm, LayerNorm and RMSNorm
  affine absorption, static per-channel Mul/Add chains — with shared-module
  and observed-attribute safety guards.
- Multi-stream batching covers `grid_sample` (both input and grid packed).

### Memory (MKT-105)
- Copy-on-write ingestion/export/planning: parameter and buffer storage is
  shared, not deep-copied; passes that mutate weights materialize owned
  copies first; caller models stay bit-identical.
- Memory-bounded quantized candidate evaluation and construction.
- `markat.ingest_from_safetensors`: meta-device model initialization with
  shard-by-shard mmap streaming from safetensors checkpoints.

### Diagnostics (MKT-106)
- `node.meta["markat_lineage"]` records original module hierarchy, source
  locations, and every rewrite/quantization decision applied to a node.
- `markat.bisect_regression` and `markat bisect` isolate the minimal culprit
  rewrite or quantized layer behind a metric violation in
  `ceil(log2 N) + 2` evaluations.

### Target-aware export (MKT-107)
- Legal dtype gating per target: BF16 never reaches ONNX `Conv`, and BF16
  `Gemm`/`MatMul` is refused on providers without a kernel; static INT8
  emits calibrated output Q/DQ so Conv/MatMul fuse to `QLinearConv`/
  `QLinearMatMul`, audited on the provider-optimized graph.
- Static latency/speedup estimates removed from all reports, CLI, and
  scoring; only deterministic FLOP/byte counts and explicitly measured
  benchmark results are reported.
- `markat benchmark` harness: warmup, p50/p95/p99, provider, hardware/ISA
  metadata, fusion counts, memory traffic.

### Infrastructure
- CI: Linux 3.10/3.12, Windows 3.12, policy job; ONNX Runtime executes
  representative exported artifacts (real torchvision models, dynamic-shape
  MLP, cond + bounded scan) with numerical parity — a required check.
- Coverage floor 95% with 95% patch coverage enforced (`diff-cover`).

## [0.2.0] — 2026-12-04

Pre-release engineering build (GitHub only).

## [0.1.0] — 2026-11-30

Initial internal prototype.
