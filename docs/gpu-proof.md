# GPU proof: manual gate evidence, auto-parsed in CI

Nothing GPU-related runs automatically from GitHub. There is no
self-hosted runner job, no `workflow_dispatch` GPU job, and no hosted GPU
job in CI (MKT-1396, owner directive 2026-12-13: "no CI, proof txt").
Instead, a contributor runs the real-model gate manually on their own
GPU machine, and CI **auto-parses the resulting proof text and fails
fast** when a GPU-affecting PR does not carry a valid one. The gate
itself is never executed by CI; the proof is the evidence, and
maintainer spot-reproduction on a local GPU run is the verification.

## When a proof is required

A proof is required for every pull request that touches a GPU-affecting
path. The `gpu-proof-check` CI job decides scope from the PR's changed
file list (fetched with `gh api repos/<owner>/<repo>/pulls/<n>/files
--paginate`); no PR-head code is checked out to make that decision. The
GPU-affecting paths are:

- `src/markat/egraph/`
- `src/markat/quantization/`
- `src/markat/robotics/loop_hoister.py`
- `src/markat/exporter/`
- `src/markat/structure/`
- `src/markat/calibration/`
- `src/markat/simplifier.py`
- `scripts/real_model_gate.py`
- `scripts/parse_gpu_proof.py`
- `.github/workflows/ci.yml`

If none of these paths changed, `gpu-proof-check` passes immediately.
For `push` and `workflow_dispatch` events the job also passes: proofs
bind to PR head SHAs, pushes are merges of already-proven PRs (or direct
maintainer commits), and there is no automatic GPU execution to gate.

When a proof is required and missing or invalid, `gpu-proof-check`
fails and `test`, `cargo`, and `wheels` -- which `needs` it -- do not
run. The `policy` job stays independent.

## How to generate a proof

On a CUDA-capable GPU machine (the BF16 cell needs a BF16-capable
device, e.g. Ada or newer; Turing/T4-class GPUs cannot run it), with the
markat venv that carries the gate dependencies (editable markat install,
`onnxruntime-gpu==1.23.2`, `lerobot[smolvla]==0.7.1`,
`transformers>=5.22,<5.23`, and CUDA torch/torchvision from the cu128
index installed last -- the same set the former CI job used):

```shell
python scripts/real_model_gate.py --model lerobot/smolvla_base --strict --proof-out proof.txt
```

`--proof-out` writes a deterministic proof text after the matrix run:
a `markat-gpu-proof/v1` header (git SHA, model and checkpoint revision,
`tensorrt_thor_sm100` profile -- the emitted
`TargetBackendProfile.tensorrt_thor().name`, CUDA device name and compute
capability or `CPU`/`n/a`, Python/torch/ONNX Runtime versions, SQNR floor
-- the live `QuantizationConfig().min_sqnr_db` default the gate reads),
one line per matrix cell (PASS/FAIL, SQNR, floor, ScatterND step/scene counts,
fusion events, e-graph extractions/triggered/node-delta), and the
`cells passed: X/Y` plus `exit_code=N` summary. Proof writing never
changes the gate's assertions or exit code. The gate exits 1 if any
cell fails, and a proof carrying `exit_code != 0` or any FAIL cell is
not merging evidence.

Canonical shape (values illustrative):

```text
markat-gpu-proof/v1
git_sha: 0123456789abcdef0123456789abcdef01234567
model: lerobot/smolvla_base
checkpoint_revision: 5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6
profile: tensorrt_thor_sm100
device: CUDA
gpu_name: NVIDIA GeForce RTX 5060 Laptop GPU
compute_capability: 12.0
python_version: 3.12.7
torch_version: 2.11.0+cu128
onnxruntime_version: 1.23.2
sqnr_floor_db: 26.00
cell: baseline_noquant result: PASS sqnr_db=36.00 floor_db=26.00 scatternd_step=0 scatternd_scene=0 fusion_events=92 egraph_extractions=12 egraph_triggered_total=40 egraph_node_delta=25
cells passed: 1/1
exit_code=0
```

## Where to put it

Paste the full contents of `proof.txt` into the PR body under a
`## GPU Proof` heading, in a fenced `text` block (a bare fence also
works):

````markdown
## GPU Proof

```text
<paste proof.txt verbatim>
```
````

## SHA binding

The proof header carries the markat git SHA the gate ran at
(`git rev-parse HEAD`, falling back to the `MARKAT_GIT_SHA` env var).
CI validates it against the PR head SHA (`--expected-sha`), so a proof
generated at any other commit -- including a proof made stale by an
amend, a rebase, or one more commit -- is rejected with a
`git_sha mismatch` reason. Regenerate and re-paste the proof after
every change to the PR branch; editing the PR body does not change the
head SHA.

## What CI validates (parser rules)

`scripts/parse_gpu_proof.py` is standard-library only and strict. It
fails loudly, with a named reason per failure, on:

- malformed or truncated structure: bad magic header, missing,
  duplicate, or unknown header fields, malformed cell/summary lines,
  missing summary or `exit_code` lines, trailing content;
- `exit_code != 0`;
- any cell labelled FAIL, or `cells passed` disagreeing with the cell
  lines / not equal to the total;
- any cell SQNR below its floor, a cell floor that disagrees with
  the header floor, or a header `sqnr_floor_db` other than the config
  default the generator emits (`QuantizationConfig().min_sqnr_db`,
  `26.00` at time of writing -- a lowered-floor proof fails even when
  its cell floors and SHA match);
- step-graph ScatterND count != 0;
- fusion events <= 0 (the gate fails such a cell, so a PASS-labelled
  proof may not claim it);
- e-graph extractions <= 3, triggered rules <= 3, or node delta <= 0
  (the same interim trivial-baseline floor the gate asserts);
- a git SHA that is malformed or does not equal the PR head SHA;
- an unexpected profile (only `tensorrt_thor_sm100`, the emitted
  `TargetBackendProfile.tensorrt_thor().name`, is a valid gate proof),
  or an inconsistent device header (CUDA proofs name the GPU and its
  compute capability; CPU proofs carry `n/a` for both).

You can run the same parser locally before pushing:
`python scripts/parse_gpu_proof.py proof.txt --expected-sha <head-sha>`.

## Trust boundary

The parser is executed from the **base ref**, never from the PR head:
`gpu-proof-check` checks out `github.base_ref` into `.base-check` and
runs `.base-check/scripts/parse_gpu_proof.py` against the extracted
proof. A PR that modifies the parser therefore cannot weaken its own
gate -- the previous (base) rules judge its proof. Scope determination
needs no checkout at all (API file list only), and no PR-head code runs
before the proof gate passes. The workflow file itself is the one
exception inherent to GitHub `pull_request` runs (the PR's workflow
definition is what executes), which is why `.github/workflows/ci.yml`
is itself a GPU-affecting path requiring a proof and careful review.

The parser duplicates the gate's interim e-graph floors, the emitted
profile name, and the default SQNR floor instead of importing
`real_model_gate`: importing it would pull torch and markat into a
standard-library-only check that must run before any checkout of PR
code. The mirrored constants are documented in the parser header;
change both together. Tests pin the mirrors against the live values
(`TargetBackendProfile.tensorrt_thor().name` and
`QuantizationConfig().min_sqnr_db`) and round-trip a proof written by
`write_proof` through the parser, so a generator-side rename or floor
change fails in tests instead of silently rejecting every real proof.

Proofs are evidence, not execution. Maintainers may re-run
`python scripts/real_model_gate.py --model lerobot/smolvla_base
--strict --proof-out proof.txt` locally to spot-reproduce a proof
before merging a GPU-affecting PR.
