# Installation

## Requirements

- **Python:** 3.10 or newer
- **PyTorch:** 2.4.0 or newer (`torch>=2.4.0`)
- **ONNX / ONNX Runtime:** `onnx>=1.16.0`, `onnxscript>=0.1.0`, `onnxruntime>=1.18.0`
- **Other runtime dependencies:** `sympy>=1.12`, `numpy>=1.26.0`, `rich>=13.0.0`, `safetensors>=0.4.0`

## Install from PyPI

Install the latest published release with `pip`:

```shell
pip install markat-compiler
```

PyPI distributes prebuilt `abi3` wheels (Python 3.10+, bundling the compiled Rust e-graph extension `markat._egraph_rs`) for `linux-x86_64`, `linux-aarch64`, `windows-x86_64`, and `macos-arm64`.

Verify the installation and Rust extension:

```shell
python -c "import markat; from markat.egraph._rs_bridge import rust_extension_available; print(markat.__version__, rust_extension_available())"
```

## Install from Source

For development or platforms without a compatible prebuilt wheel (such as older Linux distributions with glibc < 2.39, including NVIDIA Jetson Orin / Thor on glibc 2.35):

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

The e-graph saturation, rewrite rules, cost model, and Pareto-K DAG extraction engine live in the compiled Rust extension (`markat._egraph_rs`). When installing from source, build it in place using `maturin` (one `abi3` build targets Python 3.10+):

```shell
pip install maturin
maturin develop --release
```

`.ponnx` and e-graph compilation require `markat._egraph_rs` to be built or installed. To verify that the Rust extension is active:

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
