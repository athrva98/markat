### Fixed
- Used top-level `jaxonnxruntime.config.update("jaxort_only_allow_initializers_as_static_args", False)` in `JaxXlaOracle` (`src/markat/benchmark/oracle.py`) instead of the nonexistent `jaxonnxruntime.core.config_class` submodule (MKT-1855).
