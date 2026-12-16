# Multi-Sensor & Diffusion Robotics

## Multi-Stream Vectorization

`markat.vectorize_isomorphic_streams` detects independent identical sensor or camera stems and packs them into a single batched execution, then splits the batched output back to the downstream consumers. This covers convolutions, `ConvTranspose2d`, `GroupNorm`, `InstanceNorm2d`, `RMSNorm`, `interpolate`, and `grid_sample` (packing both input and grid tensors).

## Multi-Rate Loop Hoisting

For diffusion and flow-matching policies whose denoising step has the signature `v_theta(noisy_action, t, *scene)`, `markat.hoist_loop_invariant_conditioning` separates scene-encoding computation (including cross-attention K/V projections) from the per-step denoising loop.

```python
import markat

config = markat.SimplificationConfig(
    target_backend=markat.TargetBackendProfile.tensorrt_orin(),
)

rollout, hoist_report = markat.hoist_loop_invariant_conditioning(
    policy,
    example_step_inputs=(noisy_action, t, cam0, cam1, cam2, cam3),
    varying_inputs=(0, 1),  # noisy_action and t
    num_steps=10,
    config=config,
)
print(hoist_report.summary())

bundle = markat.export_hoisted_bundle(
    rollout,
    init_action=noisy_action,
    invariant_scene_inputs=[cam0, cam1, cam2, cam3],
    output_dir="orin_bundle",
    target_backend=config.target_backend,
)
```

`export_hoisted_bundle` writes:

- `scene_encoder.onnx` (executed once per control tick)
- `denoise_step.onnx` (executed `K` times per tick)
- `markat_schedule.json` (control-loop schedule metadata, including optional `scene_cache_quantization="int8"` or `"fp8"`)
- `markat_runner.hpp` (C++20 static-arena `ControlLoopSchedule` and `MultiRateDiffusionRunner` header)
