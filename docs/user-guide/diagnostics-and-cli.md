# Diagnostics, Benchmarking, and CLI

## Provenance Lineage

Every node in a simplified graph carries `node.meta["markat_lineage"]` (`NodeLineage`), recording the origin module or operator identity, source file/line metadata when available, and the ordered list of rewrites applied to it:

```python
from markat.diagnostics.provenance import NodeLineage

graph, report = markat.simplify(model, calibration_data=calibration, config=config)
for node in graph.graph.nodes:
    lineage = node.meta.get("markat_lineage")
    if isinstance(lineage, NodeLineage):
        print(node.name, lineage.origin_module, lineage.source, len(lineage.rewrites))
```

## Fault Bisection

`markat.bisect_regression` isolates the single rewrite or quantized layer responsible for a metric regression using binary search over the recorded transformation items:

```python
result = markat.bisect_regression(
    model,
    eval_fn=lambda compiled: sqnr_db(compiled, reference),
    threshold=30.0,
    example_inputs=example,
    calibration_data=calibration,
    config=config,
)
print(result.culprit, result.evaluations_used, result.message)
```

## Measured Benchmarks

`markat.benchmark_onnx_artifact` loads a `.onnx` file (or in-memory proto) in ONNX Runtime, runs warmup iterations, and reports measured `p50`/`p95`/`p99`/`mean` latency, artifact size, provider, device metadata, and software versions. `markat.benchmark_simplified` exports a simplified graph with default settings and measures it directly.

## Command-Line Interface

Installing Markat registers the `markat` console script (equivalent to `python -m markat.cli`):

```shell
# Run Transformer simplification demo
markat --demo --seq-len 512 --min-sqnr 28

# Run 4-camera DiT robotics + multi-rate bundle demo
markat --demo-robotics --steps 10

# Isolate a regression in a torch-saved nn.Module checkpoint
markat bisect policy.pt --threshold 30 --example-inputs 1,16,7

# Measure ONNX Runtime CPU latency on an exported artifact
markat benchmark model.onnx --warmup 10 --iters 50

# Validate a .ponnx ChoiceGraph artifact and branch equivalence on CPU
markat verify-ponnx model.ponnx

# Resolve a .ponnx ChoiceGraph on the target backend into .onnx + .ponnx.lock.json
markat resolve model.ponnx --backend cpu --budget 20 --output model.resolved.onnx
```
