### MKT-1823: End-to-End AV Trajectory Prediction Benchmark Suite & Zero-Regression Proof

- Added `benchmarks/suite_av_trajectory.py` with representative AV trajectory prediction models (`AvPolylineMapEncoder`, `AvAgentMapCrossAttention`, `AvMultiModeTrajectoryDecoder`, `AvTrajectoryPredictor`) and `run_av_trajectory_benchmark(...)` comparing Baseline `.onnx` (Option 0), Legacy AOT scalar-cost `.onnx`, and `markat resolve` `.onnx` over `.ponnx` with zero-regression enforcement.
- Documented the `.ponnx` two-stage polymorphic compilation workflow (`export_ponnx`, `markat verify-ponnx`, `markat resolve`) in `README.md`.
- Added hardware-free CI tests in `tests/test_av_trajectory_proof.py` covering `.ponnx` emission, candidate branch validation, ORT CPU execution, and zero-regression proofs under `MockRuntimeOracle` and `OrtEpOracle`.
