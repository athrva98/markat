# API Reference

This page documents the public `markat` Python API exported in `markat.__all__`.

## Core Simplification & Configuration

```{eval-rst}
.. autofunction:: markat.simplify
.. autoclass:: markat.MarkatSimplifier
   :members:
.. autoclass:: markat.SimplificationConfig
   :members:
.. autoclass:: markat.AlgebraicConfig
   :members:
.. autoclass:: markat.StructuralConfig
   :members:
.. autoclass:: markat.QuantizationConfig
   :members:
.. autoclass:: markat.RoboticsConfig
   :members:
.. autoclass:: markat.HardwareProfile
   :members:
.. autoclass:: markat.QuantScheme
   :members:
```

## Backends & Export

```{eval-rst}
.. autoclass:: markat.TargetBackendProfile
   :members:
.. autoclass:: markat.QDQDialect
   :members:
.. autofunction:: markat.export_onnx
.. autofunction:: markat.export_ponnx
.. autoclass:: markat.ExportPonnXReport
   :members:
.. autofunction:: markat.export_hoisted_bundle
.. autoclass:: markat.ONNXExportReport
   :members:
.. autoclass:: markat.MultiRateBundleReport
   :members:
.. autoclass:: markat.RooflineCostModel
   :members:
```

## `.ponnx` ChoiceGraph & Target Resolution

```{eval-rst}
.. autofunction:: markat.ponnx.validate_ponnx
.. autofunction:: markat.ponnx.verify_ponnx
.. autofunction:: markat.ponnx.materialize_onnx
.. autofunction:: markat.resolve.resolve_ponnx
.. autofunction:: markat.resolve.resolve_regimes
.. autofunction:: markat.resolve.replay_lock
```

## Frontend & Safetensors

```{eval-rst}
.. autofunction:: markat.ingest_from_safetensors
.. autofunction:: markat.materialize_from_safetensors
```

## Robotics & Diffusion

```{eval-rst}
.. autofunction:: markat.vectorize_isomorphic_streams
.. autofunction:: markat.hoist_loop_invariant_conditioning
.. autoclass:: markat.HoistedDiffusionRollout
   :members:
.. autoclass:: markat.LoopHoistReport
   :members:
.. autoclass:: markat.SceneCacheQuantization
   :members:
```

## Reports, Diagnostics & Benchmarking

```{eval-rst}
.. autoclass:: markat.SimplificationReport
   :members:
.. autoclass:: markat.FidelityMetrics
   :members:
.. autoclass:: markat.GraphStats
   :members:
.. autoclass:: markat.LayerQuantDecision
   :members:
.. autoclass:: markat.RewriteEvent
   :members:
.. autoclass:: markat.NodeLineage
   :members:
.. autoclass:: markat.RewriteRecord
   :members:
.. autofunction:: markat.bisect_regression
.. autoclass:: markat.BisectResult
   :members:
.. autofunction:: markat.benchmark_onnx_artifact
.. autofunction:: markat.benchmark_simplified
.. autoclass:: markat.BenchmarkResult
   :members:
```
