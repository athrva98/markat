### Fixed

- CI `wheels (macos-arm64)` could never start: GitHub retired the `macos-14` runner image (job annotation: `The configuration 'macos-14-arm64-us-default' is not supported`). The job now runs on `macos-15` (Apple Silicon arm64).
