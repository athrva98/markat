#!/usr/bin/env python3
"""Mandatory pre-iteration preflight (AGENTS.md Phase 3).

One command eliminates the two recurring churn sources before an iteration
starts:

1. Artifact hygiene. A stale ``markat._egraph_rs`` binary under ``src/markat/``
   is the stale-extension trap: the suite then runs against an extension that
   no longer matches ``crates/``, and locally-green evidence proves nothing.
   Preflight deletes the native artifacts unconditionally (a rebuild costs
   ~25 s; a silent stale binary costs a false gate result), deletes every
   ``__pycache__`` under ``src/``, rebuilds with
   ``maturin build --release --out dist`` and copies the fresh extension into
   ``src/markat/`` -- the same pattern the CI workflow uses after building the
   wheel.
2. Base currency. ``git fetch origin`` and verify ``origin/main`` is an
   ancestor of HEAD; a branch behind origin/main diffs, ratchets and
   policy-checks against the wrong base. A stamp file records the last-seen
   origin/main tip so a moved base warns even while the branch is still an
   ancestor.

With ``--gates`` the CI-identical sequence runs after the checks: the
Rust-engine pytest run with branch coverage into ``coverage.xml``, the Python
reference engine appended into the same file, ``scripts/policy_check.py``,
and ``diff_cover`` at the 95% patch floor. Any failing gate is named and the
script exits non-zero.

Standard library only; works on Windows, Linux and macOS.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Native extension artifacts that must never outlive their own sources.
EXTENSION_PATTERNS = ("_egraph_rs*.pyd", "*.pdb", "*.so")

# The base branch every iteration starts from (AGENTS.md Phase 1).
BASE_REF = "origin/main"

# Last-seen origin/main tip; local-only state, never committed.
STAMP_NAME = ".preflight_base_stamp"


class PreflightError(RuntimeError):
    """A preflight check failed; the message is the operator-facing reason."""


@dataclass(frozen=True)
class Gate:
    """One CI-identical gate command."""

    argv: list[str]
    env: dict[str, str]
    unset: tuple[str, ...]
    label: str


@dataclass(frozen=True)
class BaseCurrency:
    """Result of the base-currency check."""

    origin_sha: str
    warned: bool


def _git(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


# --- artifact hygiene -------------------------------------------------------


def stale_extension_artifacts(root: Path = ROOT) -> list[Path]:
    """Native build artifacts under src/markat/ that a rebuild must replace."""
    src_markat = root / "src" / "markat"
    if not src_markat.is_dir():
        return []
    found = [
        entry
        for entry in sorted(src_markat.iterdir())
        if entry.is_file()
        and any(fnmatch.fnmatch(entry.name, pattern) for pattern in EXTENSION_PATTERNS)
    ]
    return found


def bytecache_dirs(root: Path = ROOT) -> list[Path]:
    """Every __pycache__ directory under src/ (stale bytecode is also an artifact)."""
    src = root / "src"
    if not src.is_dir():
        return []
    return sorted(path for path in src.rglob("__pycache__") if path.is_dir())


def delete_paths(paths: Sequence[Path]) -> list[Path]:
    """Delete files or directories, returning what was removed."""
    deleted: list[Path] = []
    for path in paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
        deleted.append(path)
    return deleted


def copy_extension_from_wheel(wheel: Path, dest: Path) -> Path:
    """Copy the fresh ``_egraph_rs`` extension out of a built wheel into dest."""
    with zipfile.ZipFile(wheel) as archive:
        candidates = [
            name
            for name in archive.namelist()
            if name.startswith("markat/")
            and Path(name).name.startswith("_egraph_rs")
            and name.endswith((".pyd", ".so"))
        ]
        if not candidates:
            raise PreflightError(f"wheel {wheel.name} contains no _egraph_rs extension")
        member = sorted(candidates)[0]
        target = dest / Path(member).name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(member))
    return target


def rebuild_extension(root: Path = ROOT, *, python: str | None = None) -> Path:
    """Build the native extension and copy it into src/markat/."""
    python = python or sys.executable
    dist = root / "dist"
    print("preflight: building native extension (maturin build --release --out dist)")
    build = subprocess.run(
        [python, "-m", "maturin", "build", "--release", "--out", str(dist)],
        cwd=str(root),
    )
    if build.returncode != 0:
        raise PreflightError(
            f"maturin build failed (exit {build.returncode}); the stale extension "
            "was already deleted, so MARKAT_REQUIRE_RS=1 runs will fail until it succeeds"
        )
    wheels = sorted(
        dist.glob("markat_compiler-*.whl"), key=lambda path: path.stat().st_mtime
    )
    if not wheels:
        raise PreflightError(f"maturin produced no markat_compiler-*.whl in {dist}")
    copied = copy_extension_from_wheel(wheels[-1], root / "src" / "markat")
    print(f"preflight: copied fresh extension from {wheels[-1].name} into src/markat/")
    return copied


def clean_artifacts(
    root: Path = ROOT,
    *,
    rebuild: bool = True,
    builder: Callable[[Path], Path] = rebuild_extension,
) -> list[Path]:
    """Delete stale artifacts; rebuild the native extension unless disabled.

    The extension artifacts are deleted unconditionally before the rebuild:
    a rebuild costs ~25 s, a silent stale binary costs a false gate result.
    With ``rebuild=False`` (``--skip-rebuild``) the existing extension is left
    untouched and only ``__pycache__`` directories are removed.
    """
    deleted = delete_paths(bytecache_dirs(root))
    if not rebuild:
        return deleted
    deleted += delete_paths(stale_extension_artifacts(root))
    builder(root)
    return deleted


# --- base currency ----------------------------------------------------------


def check_base_currency(root: Path = ROOT, *, stamp: Path | None = None) -> BaseCurrency:
    """Fetch origin and verify origin/main is an ancestor of HEAD.

    Warns (non-fatally) when origin/main's tip moved since the last preflight
    run, as recorded in the stamp file.
    """
    stamp = stamp if stamp is not None else root / "scripts" / STAMP_NAME
    fetch = _git("fetch", "origin", cwd=root)
    if fetch.returncode != 0:
        raise PreflightError(
            f"git fetch origin failed (exit {fetch.returncode}): {fetch.stderr.strip()}"
        )
    tip = _git("rev-parse", f"{BASE_REF}^{{commit}}", cwd=root)
    if tip.returncode != 0:
        raise PreflightError(
            f"{BASE_REF} not found after fetch (exit {tip.returncode}): {tip.stderr.strip()}"
        )
    sha = tip.stdout.strip()

    warned = False
    if stamp.is_file():
        last = stamp.read_text(encoding="utf-8").strip()
        if last and last != sha:
            warned = True
            print(
                f"preflight warning: {BASE_REF} moved since the last preflight run "
                f"({last[:12]} -> {sha[:12]})"
            )
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(sha + "\n", encoding="utf-8")

    ancestor = _git("merge-base", "--is-ancestor", BASE_REF, "HEAD", cwd=root)
    if ancestor.returncode == 1:
        raise PreflightError("branch is behind origin/main - run git rebase origin/main")
    if ancestor.returncode != 0:
        raise PreflightError(
            f"git merge-base --is-ancestor {BASE_REF} HEAD failed "
            f"(exit {ancestor.returncode}): {ancestor.stderr.strip()}"
        )
    return BaseCurrency(origin_sha=sha, warned=warned)


# --- gates ------------------------------------------------------------------


def _diff_cover_command(python: str) -> list[str]:
    """Resolve the diff-cover console script beside the running interpreter."""
    exe_dir = Path(python).resolve().parent
    for candidate in (
        exe_dir / "diff-cover.exe",
        exe_dir / "diff-cover.cmd",
        exe_dir / "diff-cover",
    ):
        if candidate.is_file():
            return [str(candidate)]
    which = shutil.which("diff-cover")
    if which:
        return [which]
    return [python, "-m", "diff_cover"]


def gate_commands(
    root: Path,
    python: str,
    diff_cover_cmd: Sequence[str] | None = None,
) -> list[Gate]:
    """The CI-identical gate sequence (ci.yml `test` and `policy` steps)."""
    cov = [
        "-q",
        "--cov=markat",
        "--cov-branch",
        "--cov-report=term-missing",
        "--cov-report=xml",
    ]
    diff_cover = (
        list(diff_cover_cmd) if diff_cover_cmd is not None else _diff_cover_command(python)
    )
    return [
        Gate(
            [python, "-m", "pytest", *cov],
            {"MARKAT_REQUIRE_RS": "1"},
            ("MARKAT_EGRAPH",),
            "MARKAT_REQUIRE_RS=1 python -m pytest " + " ".join(cov),
        ),
        Gate(
            [python, "-m", "pytest", *cov, "--cov-append"],
            {"MARKAT_EGRAPH": "python"},
            ("MARKAT_REQUIRE_RS",),
            "MARKAT_EGRAPH=python python -m pytest " + " ".join(cov) + " --cov-append",
        ),
        Gate(
            [python, str(root / "scripts" / "policy_check.py"), "--base-ref", "origin/main"],
            {},
            (),
            "python scripts/policy_check.py --base-ref origin/main",
        ),
        Gate(
            [*diff_cover, "coverage.xml", "--compare-branch", "origin/main", "--fail-under=95"],
            {},
            (),
            "diff_cover coverage.xml --compare-branch origin/main --fail-under=95",
        ),
    ]


def run_gates(
    root: Path = ROOT,
    *,
    python: str | None = None,
    runner: Callable[..., object] | None = None,
    diff_cover_cmd: Sequence[str] | None = None,
) -> int:
    """Run the CI-identical gates; return the first failing command's exit code."""
    python = python or sys.executable
    run = runner if runner is not None else subprocess.run
    base_env = dict(os.environ)
    base_env["PYTHONHASHSEED"] = "0"
    for gate in gate_commands(root, python, diff_cover_cmd):
        env = {name: value for name, value in base_env.items() if name not in gate.unset}
        env.update(gate.env)
        print(f"preflight gate: {gate.label}")
        result = run(gate.argv, cwd=root, env=env)
        if result.returncode != 0:
            print(f"FAIL: gate failed: {gate.label} (exit {result.returncode})")
            return result.returncode
    return 0


# --- entry point ------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="preflight",
        description=(
            "Mandatory pre-iteration preflight (AGENTS.md Phase 3): artifact "
            "hygiene, base currency, optional CI-identical gates."
        ),
    )
    parser.add_argument(
        "--gates",
        action="store_true",
        help="run the CI-identical gate sequence after the checks",
    )
    parser.add_argument(
        "--skip-rebuild",
        action="store_true",
        help="keep the existing native extension and skip the maturin rebuild",
    )
    args = parser.parse_args(argv)

    try:
        base = check_base_currency()
        moved = " (origin/main moved since the last preflight run)" if base.warned else ""
        print(f"preflight: base currency ok: origin/main={base.origin_sha[:12]}{moved}")
        if args.skip_rebuild and not stale_extension_artifacts():
            print(
                "preflight warning: no native extension in src/markat/; "
                "MARKAT_REQUIRE_RS=1 runs will fail - rerun without --skip-rebuild"
            )
        deleted = clean_artifacts(rebuild=not args.skip_rebuild)
        if deleted:
            joined = ", ".join(str(path.relative_to(ROOT)) for path in deleted)
            print(f"preflight: deleted {joined}")
        if args.skip_rebuild:
            print("preflight: --skip-rebuild set; native extension left untouched")
    except PreflightError as error:
        print(f"FAIL: {error}")
        return 1
    if not args.gates:
        print("preflight: OK (pass --gates to also run the CI-identical gate sequence)")
        return 0
    code = run_gates()
    if code == 0:
        print("preflight: all gates green")
    return code


if __name__ == "__main__":
    sys.exit(main())
