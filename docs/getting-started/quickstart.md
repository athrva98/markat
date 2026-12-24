# Quick Start

Markat is a **target-aware compiler** (not a runtime). Its primary pipeline exports a PyTorch model (or imports an existing `.onnx` model) into a **`.ponnx` ChoiceGraph** with zero weight duplication, then resolves the fastest numerically safe graph on your target runtime via live measurement.

## 1. Compile a PyTorch Model (`.ponnx` ChoiceGraph)

```python
import torch
from transformers import AutoModelForImageClassification
import markat
from markat.ponnx import validate_ponnx
from markat.resolve import resolve_ponnx

model = AutoModelForImageClassification.from_pretrained("facebook/dinov2-base").eval()
x = torch.randn(1, 3, 224, 224)

# Stage 1: Export Pareto-optimal .ponnx ChoiceGraph (shared base weights)
ponnx_model, report = markat.export_ponnx(
    model,
    (x,),
    enable_precision_choices=True,
    precision_choices=("fp16",),
    output_path="dinov2.ponnx",
)
assert validate_ponnx(ponnx_model).valid

# Stage 2: Resolve fastest finite/safe graph on your live target runtime
resolved = resolve_ponnx(
    ponnx_model,
    backend="cuda",  # or "cpu"
    input_feed={"input": x.numpy()},
    budget=20,
    check_output_finite=True,
    output_path="dinov2.resolved.onnx",
)
print("Resolved baseline -> winning p50 (ms):", resolved.stage2_result.baseline_stats.p50_ms, "->", resolved.stage2_result.winning_stats.p50_ms)
```

On the CLI:

```shell
markat verify-ponnx dinov2.ponnx
markat resolve dinov2.ponnx --backend cuda --budget 20 --output dinov2.resolved.onnx
```

## 2. Import an Existing ONNX Model into `.ponnx`

When you already have an exported `.onnx` model (for example an autonomous-vehicle planner or perception backbone) and do not need to re-trace PyTorch:

```python
from markat.ponnx.onnx_importer import import_onnx_to_ponnx
from markat.resolve import resolve_ponnx

ponnx_model, report = import_onnx_to_ponnx(
    "bevformer_tiny_fixed.onnx",
    precision_choices=("fp16",),
    max_chunk_nodes=64,
)
resolved = resolve_ponnx(
    ponnx_model,
    backend="cuda",
    input_feed=feeds,
    budget=12,
    check_output_finite=True,
    output_path="bevformer.resolved.onnx",
)
```

`import_onnx_to_ponnx()` isolates non-standard custom-domain ops and control-flow/QDQ ops into singleton chunks so surrounding compute stages remain eligible for precision tuning.

## 3. Earlier Quantization / FX Utilities (`markat.simplify`)

For static INT8/FP8/INT4 QDQ experiments, symbolic dynamic shapes (`torch.export.Dim`), and `meta`-device `safetensors` streaming (`markat.ingest_from_safetensors`), the existing `markat.simplify` and `markat.export_onnx` helpers remain available:

```python
import torch
import torch.nn as nn
import markat

model = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256)).eval()
calibration = [torch.randn(8, 256) for _ in range(4)]

config = markat.SimplificationConfig(
    quantization=markat.QuantizationConfig(min_sqnr_db=30.0),
)
graph, report = markat.simplify(model, example_inputs=calibration[0], calibration_data=calibration, config=config)
proto, export_report = markat.export_onnx(graph, calibration[0])
```

When a materialized `ModelProto` reaches `EXTERNAL_DATA_THRESHOLD_BYTES` (1.8 GiB), `markat.export_onnx` writes external weights to `<artifact>.onnx.data` when `output_path` is provided.
