# Contributing to Markat

Thanks for considering a contribution. Markat is a compiler, so correctness and numerical parity matter more than surface area.

## Before you start

- Read the [Code of Conduct](CODE_OF_CONDUCT.md).
- Report security issues privately as described in [SECURITY.md](SECURITY.md). Do not open a public issue for a vulnerability.
- For non-trivial changes, open an issue or a draft pull request first so the approach can be discussed.

## Development setup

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

Python 3.10+ and PyTorch 2.4+ are required. ONNX Runtime is used by the export parity tests.

To build the Rust e-graph extension (`markat._egraph_rs`) locally:

```shell
pip install maturin
maturin develop --release
```

## Making a change

1. Branch from `main`.
2. Keep the change focused. Do not mix refactors, dependency upgrades, or reformatting into an unrelated fix.
3. Add tests for the success path, the fallback path, and invalid or boundary inputs.
4. Add a regression test for every bug fix.
5. Update `README.md` when behaviour, commands, or coverage policy change.
6. Run the suite before opening a pull request:

   ```shell
   python -m pytest -q --cov=markat --cov-branch --cov-report=term-missing
   ```

7. Open a pull request and fill in the template, including before/after coverage numbers.

## Coverage and CI

- Total branch coverage must stay at or above the `fail_under` floor in `pyproject.toml` (currently 95.0) and must not fall below the base branch.
- Patch coverage of changed executable lines must be at least 95%; CI enforces it with `diff-cover`:

  ```shell
  python -m pytest -q --cov=markat --cov-branch --cov-report=xml
  diff-cover coverage.xml --compare-branch origin/main --fail-under=95
  ```

- Every required CI job must pass: Linux Python 3.10, Linux Python 3.12, Windows Python 3.12, and `policy`.
- The `policy` job checks the coverage floor, new skip/xfail markers, workflow bypasses, and that executable source changes include tests.
- Do not skip or xfail a test, lower the coverage floor, loosen numerical tolerances, or remove operators from a target audit to make CI pass.

The repository merge policy in [AGENTS.md](AGENTS.md) describes the exact conditions under which a pull request can be merged.

## GPU proof (manual gate evidence)

No GPU gate runs automatically in CI. If your PR touches a GPU-affecting path (e-graph, quantization, loop hoister, exporter, structure, calibration, simplifier, the gate or parser scripts, or `ci.yml`), run the real-model gate on your own GPU machine (or on a remote Colab GPU via `google-colab-cli` / `colab` when no local GPU is attached) and paste the proof into the PR body:

```shell
python scripts/real_model_gate.py --model lerobot/smolvla_base --strict --proof-out proof.txt
```

Paste the full contents of `proof.txt` under a `## GPU Proof` heading in a fenced `text` block. The `gpu-proof-check` CI job parses it (from the base ref, never your head) and fails fast -- before the test jobs run -- if it is absent, invalid, or bound to a different commit SHA than your PR head. See [docs/gpu-proof.md](docs/gpu-proof.md) for the full rules, and regenerate the proof after every further commit.

## Licensing of contributions

Markat is licensed under the Apache License, Version 2.0. By submitting a contribution, you agree that it is provided under the terms of that license, consistent with Section 5 of the license. No separate contributor license agreement is required.

## Reporting bugs

Include:

- the Markat version and commit;
- Python, PyTorch, ONNX, and ONNX Runtime versions;
- the platform and target backend;
- a minimal model or graph that reproduces the problem;
- the expected and observed output, including SQNR or relative L2 if relevant.

## Suggesting features

Describe the graph pattern or target constraint the feature addresses, and include a small example if possible. Features that change exported models should state the expected numerical effect and the target hardware assumptions.
