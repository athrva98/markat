### Fixed

- Use checked `i128` multiplication in `matmul_flops` so large matmul shapes return a whole-batch decline instead of panicking in debug or wrapping to negative cost in release (MKT-1417, #507).
