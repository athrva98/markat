# Contributing

Contributions are welcome. See [`CONTRIBUTING.md`](https://github.com/athrva98/markat/blob/main/CONTRIBUTING.md) in the repository root for full setup, testing, and governance rules.

## Local Verification

Before opening a pull request, run the full test suite, patch coverage check, and repository policy check:

```shell
python -m pytest -q --cov=markat --cov-branch --cov-report=term-missing --cov-report=xml
diff-cover coverage.xml --compare-branch origin/main --fail-under=95
python scripts/policy_check.py
```

For changes under `crates/`, also run:

```shell
cargo fmt --manifest-path crates/markat-egraph/Cargo.toml --all -- --check
cargo clippy --manifest-path crates/markat-egraph/Cargo.toml --all-targets --features extension-module -- -D warnings
cargo test --manifest-path crates/markat-egraph/Cargo.toml
```

## Read the Docs Hosting

Markat's documentation is configured for free open-source hosting on [Read the Docs](https://readthedocs.org/) via `.readthedocs.yaml`. To build the HTML docs locally:

```shell
pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```
