# Examples

Markat includes standalone Python demos and matching Google Colab notebooks under `examples/`.

## `.ponnx` Vision Benchmark (TensorRT EP FP16, CUDA EP, or CPU/MLAS)

Exports a real pretrained Hugging Face vision model (e.g. `facebook/deit-small-patch16-224` or `facebook/dinov2-base`) to a validated `.ponnx` ChoiceGraph, materializes baseline vs FP16, and measures latency and SQNR/cosine parity on your selected Execution Provider (`trt-fp16`, `cuda`, or `cpu`).

- **TensorRT EP FP16:** `python examples/ponnx_vision_demo.py --model facebook/deit-small-patch16-224 --ep trt-fp16`
- **CUDA EP:** `python examples/ponnx_vision_demo.py --model facebook/dinov2-base --ep cuda`
- **CPU / MLAS:** `python examples/ponnx_vision_demo.py --model facebook/deit-small-patch16-224 --ep cpu`

## `.ponnx` Autonomous-Vehicle ONNX Import & Resolution

Imports a pre-exported AV ONNX model (e.g. `AXERA-TECH/bevformer/bevformer_tiny_fixed.onnx` or `AutowareFoundation/diffusion_planner_encoder.onnx`) into a multi-stage `.ponnx` ChoiceGraph via `import_onnx_to_ponnx()` and resolves the fastest finite graph via `resolve_ponnx()`.

- **BEVFormer:** `python examples/ponnx_av_onnx_demo.py --repo AXERA-TECH/bevformer --file bevformer_tiny_fixed.onnx --backend cuda`
- **Diffusion Planner:** `python examples/ponnx_av_onnx_demo.py --repo AutowareFoundation/diffusion_planner --file diffusion_planner_encoder.onnx --backend cuda`

## Earlier Demos (Synthetic / `markat.simplify`)

### ResNet-18 Static INT8 QDQ

Simplifies ResNet-18 to static INT8 QDQ, exports ONNX, runs inference in ONNX Runtime, and compares artifact bytes and numerical parity against FP32.

- **Local script:** `python examples/resnet_int8_demo.py`
- **Colab notebook:** [`examples/01_resnet18_int8.ipynb`](https://colab.research.google.com/github/athrva98/markat/blob/main/examples/01_resnet18_int8.ipynb)

## ViT Static INT8 + AWQ & GPTQ

Compares a small randomly initialized ViT across baseline static INT8, AWQ scaling (`enable_awq_scaling=True`), and GPTQ (`enable_gptq=True`) in ONNX Runtime.

- **Local script:** `python examples/vit_demo.py`
- **Colab notebook:** [`examples/02_vit_awq_gptq.ipynb`](https://colab.research.google.com/github/athrva98/markat/blob/main/examples/02_vit_awq_gptq.ipynb)

## Diffusion Policy Multi-Rate Bundle

Hoists scene conditioning out of a 10-step denoising rollout, exports multi-rate ONNX bundles (`scene_encoder.onnx`, `denoise_step.onnx`, `markat_schedule.json`, `markat_runner.hpp`) with FP32 vs INT8 scene caches, and verifies rollout parity in ONNX Runtime.

- **Local script:** `python examples/diffusion_demo.py`
- **Colab notebook:** [`examples/03_diffusion_bundle.ipynb`](https://colab.research.google.com/github/athrva98/markat/blob/main/examples/03_diffusion_bundle.ipynb)
