# Quick Start

## Simplify and Export to ONNX

`markat.simplify` runs algebraic, structural, and mixed-precision passes driven by `SimplificationConfig`, then `markat.export_onnx` exports the compiled graph and verifies numerical parity in ONNX Runtime:

```python
import torch
import torch.nn as nn
import markat

torch.manual_seed(0)

model = nn.Sequential(
    nn.Linear(256, 256),
    nn.ReLU(),
    nn.Linear(256, 256),
).eval()
calibration = [torch.randn(8, 256) for _ in range(4)]

config = markat.SimplificationConfig(
    quantization=markat.QuantizationConfig(min_sqnr_db=30.0),
)
graph, report = markat.simplify(
    model,
    example_inputs=calibration[0],
    calibration_data=calibration,
    config=config,
)
print(report.summary())

proto, export_report = markat.export_onnx(graph, calibration[0])
print(export_report.summary())
```

To inspect per-layer quantization decisions:

```python
decision = report.quantization_map["0"]
print(decision.scheme, decision.original_bytes, decision.quantized_bytes, decision.estimated_sqnr_db)
```

## Symbolic Dynamic Shapes

Pass a `torch.export.Dim` mapping as `dynamic_shapes` to `markat.simplify` and `markat.export_onnx` to preserve named symbolic axes instead of baking the example batch size. Keys must match the model's `forward` argument names:

```python
from torch.export import Dim

batch = Dim("batch", min=1, max=8)
seq = Dim("seq", min=4, max=64)
dynamic_shapes = {"x": {0: batch}, "y": {0: batch, 1: seq}}

graph, report = markat.simplify(
    model,
    example_inputs=(x_example, y_example),
    dynamic_shapes=dynamic_shapes,
    config=config,
)
proto, export_report = markat.export_onnx(
    graph,
    (x_example, y_example),
    dynamic_shapes=dynamic_shapes,
)
```

## Streaming `meta`-Device Safetensors Hydration

`markat.ingest_from_safetensors` and `markat.materialize_from_safetensors` hydrate a `meta`-device or placeholder module directly from `safetensors` shards without materializing a duplicate full state dict in memory:

```python
from safetensors.torch import save_file

save_file(model.state_dict(), "model.safetensors")

meta_model = nn.Sequential(
    nn.Linear(256, 256, device="meta"),
    nn.ReLU(),
    nn.Linear(256, 256, device="meta"),
).eval()
graph = markat.ingest_from_safetensors(
    meta_model, "model.safetensors", example_inputs=calibration[0]
)
```

## External Data Sidecars

Initializers are inlined into `.onnx` by default. When the materialized `ModelProto` reaches `EXTERNAL_DATA_THRESHOLD_BYTES` (1.8 GiB), `markat.export_onnx` automatically writes external weights to `<artifact>.onnx.data` when `output_path` is provided. Pass `external_data=True` to force a sidecar for smaller models, or `external_data=False` to keep a single file.
