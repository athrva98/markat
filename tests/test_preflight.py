"""Tests for the mandatory pre-iteration preflight script."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "markat_preflight", ROOT / "scripts" / "preflight.py"
)
assert _SPEC is not None and _SPEC.loader is not None
preflight = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = preflight
_SPEC.loader.exec_module(preflight)


# --- artifact hygiene -------------------------------------------------------


def test_preflight_deletes_fake_extension_artifacts(tmp_path: Path) -> None:
    src_markat = tmp_path / "src" / "markat"
    src_markat.mkdir(parents=True)
    pyd = src_markat / "_egraph_rs.pyd"
    pyd.write_bytes(b"stale")
    pdb = src_markat / "markat_egraph_rs.pdb"
    pdb.write_bytes(b"stale")
    so = src_markat / "_egraph_rs.so"
    so.write_bytes(b"stale")
    keep = src_markat / "__init__.py"
    keep.write_text("", encoding="utf-8")
    cache = tmp_path / "src" / "markat" / "egraph" / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "m.cpython-312.pyc").write_bytes(b"stale")

    rebuilt: list[Path] = []
    deleted = preflight.clean_artifacts(
        tmp_path, rebuild=True, builder=lambda root: rebuilt.append(root)
    )

    assert not pyd.exists()
    assert not pdb.exists()
    assert not so.exists()
    assert not cache.exists()
    assert keep.exists()
    assert rebuilt == [tmp_path]
    assert {path.name for path in deleted} >= {
        "_egraph_rs.pyd",
        "markat_egraph_rs.pdb",
        "_egraph_rs.so",
        "__pycache__",
    }


def test_skip_rebuild_leaves_the_extension_in_place(tmp_path: Path) -> None:
    src_markat = tmp_path / "src" / "markat"
    src_markat.mkdir(parents=True)
    pyd = src_markat / "_egraph_rs.pyd"
    pyd.write_bytes(b"current")
    cache = tmp_path / "src" / "markat" / "__pycache__"
    cache.mkdir()

    rebuilt: list[Path] = []
    preflight.clean_artifacts(
        tmp_path, rebuild=False, builder=lambda root: rebuilt.append(root)
    )

    assert pyd.read_bytes() == b"current"
    assert not cache.exists()
    assert rebuilt == []


def test_missing_trees_are_tolerated(tmp_path: Path) -> None:
    assert preflight.stale_extension_artifacts(tmp_path) == []
    assert preflight.bytecache_dirs(tmp_path) == []


def test_copy_extension_from_wheel(tmp_path: Path) -> None:
    wheel = tmp_path / "markat_compiler-0.4.1-cp310-abi3-win_amd64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("markat/__init__.py", "")
        archive.writestr("markat/markat_egraph_rs.pdb", b"debug-info")
        archive.writestr("markat/_egraph_rs.pyd", b"extension-bytes")

    dest = tmp_path / "src" / "markat"
    copied = preflight.copy_extension_from_wheel(wheel, dest)

    assert copied == dest / "_egraph_rs.pyd"
    assert copied.read_bytes() == b"extension-bytes"
    assert not (dest / "markat_egraph_rs.pdb").exists()


def test_copy_extension_from_wheel_without_extension_fails(tmp_path: Path) -> None:
    wheel = tmp_path / "markat_compiler-0.4.1-cp310-abi3-win_amd64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("markat/__init__.py", "")

    with pytest.raises(preflight.PreflightError, match="no _egraph_rs extension"):
        preflight.copy_extension_from_wheel(wheel, tmp_path / "dest")


# --- base currency ----------------------------------------------------------


def _git(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)
    if result.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result


def _commit(repo: Path, message: str, filename: str) -> None:
    (repo / filename).write_text(filename, encoding="utf-8")
    _git("add", ".", cwd=repo)
    _git("commit", "-m", message, cwd=repo)


@pytest.fixture
def git_repo(tmp_path: Path) -> tuple[Path, Path]:
    """A bare origin and a work clone sharing history, both local."""
    origin = tmp_path / "origin.git"
    work = tmp_path / "work"
    _git("init", "--bare", "-b", "main", "origin.git", cwd=tmp_path)
    _git("init", "-b", "main", "work", cwd=tmp_path)
    _git("config", "user.email", "dev@example.com", cwd=work)
    _git("config", "user.name", "dev", cwd=work)
    _git("remote", "add", "origin", str(origin), cwd=work)
    return origin, work


def test_base_currency_up_to_date_passes(
    git_repo: tuple[Path, Path], tmp_path: Path
) -> None:
    _origin, work = git_repo
    _commit(work, "base", "a.txt")
    _git("push", "origin", "main", cwd=work)
    _git("checkout", "-b", "feature", cwd=work)
    _commit(work, "feature work", "b.txt")

    stamp = tmp_path / "stamp"
    result = preflight.check_base_currency(work, stamp=stamp)

    assert result.origin_sha
    assert result.warned is False
    assert stamp.read_text(encoding="utf-8").strip() == result.origin_sha


def test_base_currency_behind_fails(git_repo: tuple[Path, Path], tmp_path: Path) -> None:
    _origin, work = git_repo
    _commit(work, "base", "a.txt")
    _git("push", "origin", "main", cwd=work)
    _git("checkout", "-b", "feature", cwd=work)
    _commit(work, "feature work", "b.txt")
    # main (and origin/main) advance past the feature branch's base.
    _git("checkout", "main", cwd=work)
    _commit(work, "main moves on", "c.txt")
    _git("push", "origin", "main", cwd=work)
    _git("checkout", "feature", cwd=work)

    with pytest.raises(preflight.PreflightError) as excinfo:
        preflight.check_base_currency(work, stamp=tmp_path / "stamp")

    message = str(excinfo.value)
    assert "branch is behind origin/main" in message
    assert "git rebase origin/main" in message


def test_base_currency_warns_when_origin_main_moved(
    git_repo: tuple[Path, Path], tmp_path: Path
) -> None:
    _origin, work = git_repo
    _commit(work, "base", "a.txt")
    _git("push", "origin", "main", cwd=work)
    _git("checkout", "-b", "feature", cwd=work)
    _commit(work, "feature work", "b.txt")
    stamp = tmp_path / "stamp"
    assert preflight.check_base_currency(work, stamp=stamp).warned is False

    # origin/main advances while the branch stays based on it: up to date,
    # but the moved tip must warn.
    _git("checkout", "main", cwd=work)
    _commit(work, "main moves on", "c.txt")
    _git("push", "origin", "main", cwd=work)

    result = preflight.check_base_currency(work, stamp=stamp)
    assert result.warned is True


def test_base_currency_fails_when_fetch_fails(tmp_path: Path) -> None:
    lonely = tmp_path / "lonely"
    _git("init", "-b", "main", "lonely", cwd=tmp_path)
    _git("remote", "add", "origin", str(tmp_path / "missing.git"), cwd=lonely)

    with pytest.raises(preflight.PreflightError, match="git fetch origin failed"):
        preflight.check_base_currency(lonely, stamp=tmp_path / "stamp")


# --- gates ------------------------------------------------------------------


class _Result:
    def __init__(self, returncode: int) -> None:
        self.returncode = returncode


def test_gates_run_the_ci_identical_sequence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MARKAT_EGRAPH", "python")
    monkeypatch.setenv("MARKAT_REQUIRE_RS", "0")
    calls: list[tuple[list[str], dict[str, str], Path]] = []

    def runner(cmd, cwd, env):
        calls.append((list(cmd), dict(env), Path(cwd)))
        return _Result(0)

    code = preflight.run_gates(
        tmp_path, python="python-x", runner=runner, diff_cover_cmd=["diff-cover"]
    )

    assert code == 0
    assert len(calls) == 4
    argv1, env1, cwd1 = calls[0]
    assert argv1[:3] == ["python-x", "-m", "pytest"]
    for flag in ("-q", "--cov=markat", "--cov-branch", "--cov-report=xml"):
        assert flag in argv1
    assert env1["MARKAT_REQUIRE_RS"] == "1"
    assert "MARKAT_EGRAPH" not in env1
    argv2, env2, _ = calls[1]
    assert "--cov-append" in argv2
    assert env2["MARKAT_EGRAPH"] == "python"
    assert "MARKAT_REQUIRE_RS" not in env2
    argv3, _env3, _ = calls[2]
    assert argv3[1].endswith("policy_check.py")
    assert argv3[2:] == ["--base-ref", "origin/main"]
    argv4, _env4, _ = calls[3]
    assert argv4 == [
        "diff-cover",
        "coverage.xml",
        "--compare-branch",
        "origin/main",
        "--fail-under=95",
    ]
    for _argv, env, cwd in calls:
        assert env["PYTHONHASHSEED"] == "0"
        assert cwd == tmp_path


def test_gates_name_the_failing_command(tmp_path: Path, capsys) -> None:
    ran: list[list[str]] = []

    def runner(cmd, cwd, env):
        ran.append(list(cmd))
        policy_check = len(cmd) > 1 and cmd[1].endswith("policy_check.py")
        return _Result(1 if policy_check else 0)

    code = preflight.run_gates(
        tmp_path, python="python-x", runner=runner, diff_cover_cmd=["diff-cover"]
    )

    assert code == 1
    output = capsys.readouterr().out
    assert "FAIL: gate failed: python scripts/policy_check.py" in output
    assert "exit 1" in output
    # Fail-fast: diff_cover never ran after the policy gate failed.
    assert len(ran) == 3


def test_gates_report_the_first_failure(tmp_path: Path) -> None:
    def runner(cmd, cwd, env):
        return _Result(7)

    code = preflight.run_gates(
        tmp_path, python="python-x", runner=runner, diff_cover_cmd=["diff-cover"]
    )
    assert code == 7


def test_diff_cover_command_prefers_the_console_script() -> None:
    argv = preflight._diff_cover_command(sys.executable)
    assert argv
    assert Path(argv[0]).name.startswith("diff-cover")


def test_diff_cover_command_falls_back_to_the_module(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(preflight.shutil, "which", lambda name: None)
    missing_python = tmp_path / "python.exe"
    argv = preflight._diff_cover_command(str(missing_python))
    assert argv == [str(missing_python), "-m", "diff_cover"]
