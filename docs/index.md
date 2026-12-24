# Markat Documentation

**Target-aware PyTorch-to-ONNX compiler for latency-critical robotics and automotive inference.**

Markat compiles PyTorch models (`nn.Module`, `torch.fx.GraphModule`, TorchScript `ScriptModule`, and `torch.export.ExportedProgram`) into calibrated ONNX/QDQ artifacts and multi-rate robotics/diffusion bundles, with hardware targets treated as explicit compiler inputs.

```{toctree}
:maxdepth: 2
:caption: Getting Started

getting-started/installation
getting-started/quickstart
```

```{toctree}
:maxdepth: 2
:caption: User Guide

user-guide/pipeline
user-guide/targets-and-precision
user-guide/robotics-and-diffusion
user-guide/diagnostics-and-cli
```

```{toctree}
:maxdepth: 2
:caption: Reference & Examples

api/index
examples/index
```

```{toctree}
:maxdepth: 2
:caption: Development

development/contributing
model_registry
hw-speedup-gate
gpu-proof
development/limitations
```
