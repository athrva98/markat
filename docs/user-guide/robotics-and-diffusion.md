# Multi-Sensor & Diffusion Graph Utilities (Experimental)

> **Status & Scope:** Markat is a **compiler, not a runtime**. The graph utilities on this page (`vectorize_isomorphic_streams`, `hoist_loop_invariant_conditioning`, and `export_hoisted_bundle`) are **experimental** and currently covered only by **synthetic unit/smoke tests** — they have **not** been benchmarked on real pretrained diffusion/VLA checkpoints or physical Jetson Orin hardware.
>
> For **real measured** autonomous-vehicle model results (`WayFormer`, `SparseDrive`, `HiVT`, `QCNet`, `Autoware Diffusion Planner`, `BEVFormer`, `UniAD`), see the Model Registry (measured via the `.ponnx` ChoiceGraph compiler).

## Multi-Stream Vectorization

`markat.vectorize_isomorphic_streams` detects independent identical sensor or camera stems in an FX graph and packs them into a single batched execution, then splits the batched output back to downstream consumers. Covered in synthetic tests for convolutions, `ConvTranspose2d`, `GroupNorm`, `InstanceNorm2d`, `RMSNorm`, `interpolate`, and `grid_sample`.

## Multi-Rate Loop Hoisting

For diffusion/flow-matching steps of the form `v_theta(noisy_action, t, *scene)`, `markat.hoist_loop_invariant_conditioning` splits scene-encoding computation from the per-step denoising loop into `scene_encoder.onnx` and `denoise_step.onnx`.

> **Note on C++ header emission:** `export_hoisted_bundle` also writes a small experimental `markat_schedule.json` and `markat_runner.hpp` stub. Markat does **not** ship or support a production C++ runtime — deploy the emitted `.onnx` graphs on your own runtime (ONNX Runtime, TensorRT, etc.).
