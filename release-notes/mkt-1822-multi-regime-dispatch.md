# MKT-1822: Multi-Regime Dynamic Shape Bucket Resolution & C++20 Runner Dispatch

- Added `markat.resolve.regimes` (`RegimeSpec`, `RegimeArtifact`, `RegimeManifest`, `resolve_regimes`, `select_regime_for_shape`) to resolve dynamic-shape `.ponnx` models into per-regime static-shape `.onnx` and `.ponnx.lock.json` artifacts without ONNX `If` ops.
- Added `generate_regime_dispatch_header` in `markat.robotics.cpp_runner` to emit zero-allocation C++20 host-side regime dispatch headers compatible with TensorRT and QNN execution providers.
- Extended `markat resolve` with `--regimes <spec_json_or_inline>` to emit per-regime artifacts and `regimes.manifest.json`.
