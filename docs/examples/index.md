# Examples

Markat includes standalone Python demos and matching Google Colab notebooks under `examples/`.

## ResNet-18 Static INT8 QDQ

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
