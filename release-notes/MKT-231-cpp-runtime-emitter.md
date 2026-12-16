### Changed

- MKT-231: Decoupled the experimental C++20 multi-rate runner header emitter
  (`markat_runner.hpp`) from `markat.exporter.onnx_export` into
  `markat.robotics.cpp_runner` (`emit_cpp20_runner_header` and
  `RUNNER_HEADER_TEMPLATE`), using pure template substitution, current
  `markat.__version__` banner labeling, a formal `EngineSessionLike` C++20
  concept, 64-byte aligned static-arena buffer sizing metadata, and
  `RunnerStatus` null/empty buffer guards. Added unit, structural, and
  validation tests in `tests/test_cpp_runner_emitter.py`.
