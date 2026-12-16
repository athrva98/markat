# Installation

## Requirements

- **Python:** 3.10 or newer
- **PyTorch:** 2.4.0 or newer (`torch>=2.4.0`)
- **ONNX / ONNX Runtime:** `onnx>=1.16.0`, `onnxscript>=0.1.0`, `onnxruntime>=1.18.0`
- **Other runtime dependencies:** `sympy>=1.12`, `numpy>=1.26.0`, `rich>=13.0.0`, `safetensors>=0.4.0`

## Install from Source

```shell
git clone https://github.com/athrva98/markat.git
cd markat
python -m venv .venv

# Windows
.\.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -e ".[dev]"
```

## Build the Rust E-Graph Extension

The e-graph saturation and DAG extraction engine is implemented in the compiled Rust extension (`markat._egraph_rs`). Without the compiled extension, `import markat` and all non-e-graph passes still run, while the algebraic e-graph pass declines with `egraph_declined_missing_extension` and leaves the graph unchanged.

Build and install the extension in place using `maturin` (one `abi3` build targets Python 3.10+):

```shell
pip install maturin
maturin develop --release
```

To verify that the Rust extension is active:

```shell
python -c "from markat.egraph._rs_bridge import rust_extension_available; print(rust_extension_available())"
```

## Prebuilt Wheels

CI builds `abi3` wheels as workflow artifacts for:

| Platform | Notes |
|---|---|
| `linux-x86_64` | Built on `ubuntu-latest` (requires glibc >= 2.39) |
| `linux-aarch64` | Built on `ubuntu-24.04-arm` (requires glibc >= 2.39) |
| `windows-x86_64` | Standard `abi3` wheel |
| `macos-arm64` | Standard `abi3` wheel |

On older Linux distributions such as NVIDIA Jetson Orin / Thor (glibc 2.35), build from source with `maturin develop --release`.
