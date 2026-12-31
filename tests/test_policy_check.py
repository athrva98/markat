"""Tests for the repository policy checker used by CI."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "markat_policy_check", ROOT / "scripts" / "policy_check.py"
)
assert _SPEC is not None and _SPEC.loader is not None
policy = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = policy
_SPEC.loader.exec_module(policy)


def test_coverage_settings_are_parsed() -> None:
    text = """
[tool.coverage.run]
branch = true

[tool.coverage.report]
fail_under = 95.0
"""
    assert policy.parse_coverage_settings(text) == (95.0, True)
    assert policy.parse_fail_under(text) == 95.0
    assert policy.branch_coverage_enabled(text) is True
    assert policy.parse_fail_under("[project]\nname = 'x'\n") is None


def test_diff_line_parsing() -> None:
    diff = (
        "--- a/mod.py\n"
        "+++ b/mod.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-old = 1\n"
        "+new = 2\n"
    )
    assert list(policy.added_lines(diff)) == ["new = 2"]
    assert list(policy.changed_lines(diff)) == ["old = 1", "new = 2"]


def test_comment_and_docstring_lines_are_ignorable() -> None:
    assert policy.is_ignorable("")
    assert policy.is_ignorable("   # SPDX-License-Identifier: Apache-2.0")
    assert policy.is_ignorable('"""A module docstring."""')
    assert policy.is_ignorable("r'''raw docstring'''")
    assert not policy.is_ignorable("x = 1")
    assert not policy.is_ignorable("@torch.no_grad()")


def test_skip_marker_detection() -> None:
    sample = "pytest." + "mark.skip"
    sample_if = "pytest." + "mark.skipif"
    sample_xfail = "pytest." + "mark.xfail"
    assert policy.matches_skip(sample)
    assert policy.matches_skip(sample_if)
    assert policy.matches_skip(sample_xfail)
    assert not policy.matches_skip("x = 1")


def test_workflow_bypass_patterns() -> None:
    bypass = "continue-on-" + "error: true"
    assert any(
        re.search(pattern, bypass, re.IGNORECASE)
        for pattern in policy.WORKFLOW_BYPASS_PATTERNS
    )
    assert not any(
        re.search(pattern, "continue-on-error: false", re.IGNORECASE)
        for pattern in policy.WORKFLOW_BYPASS_PATTERNS
    )


def test_wall_clock_assertions_are_flagged() -> None:
    """MKT-217: a clock read compared on the same line is a banned assertion.

    The fixtures are assembled from pieces defined on separate lines so this
    self-test file does not trip the scan it exercises (the same trick the
    skip-marker test uses for its own markers).
    """
    budget = " " + "<= 0.02"
    floor = " " + ">= deadline"
    above = " " + "> before"
    under = " " + "< budget_s"
    message = " " + "< BUDGET, f'took {elapsed:.1f} ms'"
    process = "time." + "process_time()"
    perf = "time." + "perf_counter()"

    assert policy.matches_timing_assertion("assert " + process + " - start" + budget)
    assert policy.matches_timing_assertion("assert " + "time.time()" + above)
    assert policy.matches_timing_assertion("assert " + "perf_counter()" + floor)
    assert policy.matches_timing_assertion("assert " + "monotonic() - start" + under)
    assert policy.matches_timing_assertion("assert " + perf + " - start" + message)


def test_non_asserting_clock_lines_are_not_flagged() -> None:
    """Measurement scaffolding without a same-line comparison stays allowed."""
    assert not policy.matches_timing_assertion("started = time." + "perf_counter()")
    assert not policy.matches_timing_assertion(
        'monkey.setattr(module.time, "process_' + 'time", step_clock)'
    )
    assert not policy.matches_timing_assertion("def step_clock() -> float:")
    assert not policy.matches_timing_assertion(
        "deadline = time." + "process_time() + 1.0"
    )
    assert not policy.matches_timing_assertion("return calls[0] * 0.01")
    assert not policy.matches_timing_assertion("assert solution.expansions == 6")
    # Deliberate scan limit (low false positives over full coverage): a
    # comparison over a timing *variable* carries no clock-call name, so it is
    # not flagged here and stays a review obligation.


def test_benchmark_test_paths_are_exempt() -> None:
    # 2. Check benchmark test allowlist (explicit allowlist, not substring match).
    assert policy.is_benchmark_test_path("tests/test_egraph_rs_benchmark.py")
    assert policy.is_benchmark_test_path("crates/markat-egraph/tests/benchmark.rs")
    assert not policy.is_benchmark_test_path("tests/test_benchmark.py")
    assert not policy.is_benchmark_test_path("tests/test_my_benchmark_hack.py")
    assert not policy.is_benchmark_test_path("tests/test_egraph_extract_dag.py")
    assert not policy.is_benchmark_test_path("src/markat/benchmark/runner.py")


# --- CHANGELOG discipline (every PR must edit CHANGELOG.md) -----------------


def test_changelog_rule_unit() -> None:
    assert policy.changelog_error([]) == policy.CHANGELOG_RULE_MESSAGE
    assert policy.changelog_error(["scripts/preflight.py"]) == policy.CHANGELOG_RULE_MESSAGE
    assert policy.changelog_error(["release-notes/README.md"]) == policy.CHANGELOG_RULE_MESSAGE
    assert policy.changelog_error(["CHANGELOG.md", "scripts/preflight.py"]) is None
    assert policy.changelog_error(["release-notes/MKT-123.md", "scripts/preflight.py"]) is None


def test_main_allows_deleted_release_note_when_changelog_updated(monkeypatch, capsys) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)
    monkeypatch.delenv("PR_BODY", raising=False)

    def _fake_git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        if args[0] in ("merge-base", "rev-parse"):
            stdout = "abc123\n"
        elif args[:2] == ("diff", "--name-only"):
            stdout = "CHANGELOG.md\nrelease-notes/MKT-123.md\n"
        elif args[:2] == ("diff", "--unified=0") and "CHANGELOG.md" in args:
            stdout = "+- Assembled entry (MKT-123).\n"
        elif args[:2] == ("diff", "--unified=0"):
            stdout = "--- a/release-notes/MKT-123.md\n+++ /dev/null\n-- Assembled entry.\n"
        else:
            stdout = ""
        return subprocess.CompletedProcess(["git", *args], 0, stdout=stdout, stderr="")

    monkeypatch.setattr(policy, "_git", _fake_git)
    rc = policy.main(["--base-ref", "origin/main"])
    captured = capsys.readouterr()
    assert rc == 0, captured.out


def _completed(returncode: int, stdout: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr="")


def _fake_git(changed: list[str]):
    """A scripted _git for main(): merge-base resolves, every diff is empty
    except --name-only, which reports `changed`."""

    def fake(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        if args[0] == "merge-base":
            return _completed(0, "b" * 40)
        if args[0] == "show":
            return _completed(1, "")
        if args[0] == "log":
            return _completed(0, "")
        if args[0] == "diff" and "--name-only" in args:
            return _completed(0, "\n".join(changed) + "\n")
        if args[0] == "diff":
            return _completed(0, "")
        raise AssertionError(f"unexpected git invocation: {args}")

    return fake


def test_main_fails_when_changelog_is_not_edited(monkeypatch, capsys) -> None:
    monkeypatch.setattr(policy, "_git", _fake_git(["scripts/preflight.py"]))
    monkeypatch.delenv("PR_BODY", raising=False)
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)

    assert policy.main(["--base-ref", "origin/main"]) == 1
    output = capsys.readouterr().out
    assert f"FAIL: {policy.CHANGELOG_RULE_MESSAGE}" in output


def test_main_passes_when_changelog_is_edited(monkeypatch, capsys) -> None:
    monkeypatch.setattr(policy, "_git", _fake_git(["CHANGELOG.md", "scripts/preflight.py"]))
    monkeypatch.delenv("PR_BODY", raising=False)
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)

    assert policy.main(["--base-ref", "origin/main"]) == 0
    output = capsys.readouterr().out
    assert "policy: OK" in output
    assert "FAIL:" not in output


def test_forbidden_local_planning_paths() -> None:
    errs = policy.check_forbidden_paths(
        ["plan/queue.json", "scripts/.preflight_base_stamp", "src/markat/cli.py"]
    )
    assert len(errs) == 2
    assert any("plan/queue.json" in e for e in errs)
    assert any(".preflight_base_stamp" in e for e in errs)
    assert policy.check_forbidden_paths(["src/markat/cli.py", "CHANGELOG.md"]) == []


def test_banned_wording_and_ai_trailers() -> None:
    bad_owner = "Implemented per " + "own" + "er directive."
    bad_trailer = "Co-authored-" + "by: Cla" + "ude <noreply@anthropic.com>"
    bad_gen = "Generated " + "by A" + "I assistant"
    assert len(policy.check_banned_wording(bad_owner, context="diff")) == 1
    assert len(policy.check_banned_wording(bad_trailer, context="commit")) == 1
    assert len(policy.check_banned_wording(bad_gen, context="PR body")) == 1
    assert policy.check_banned_wording("Authored by Athrva Pandhare", context="commit") == []


def test_python_suppressions_and_stubs() -> None:
    pragma = "+x = 1  # " + "pragma: no cover\n"
    bare_noqa = "+x = 1  # " + "noqa\n"
    coded_noqa = "+x = 1  # " + "noqa: E402\n"
    bare_ti = "+x = 1  # " + "type: ignore\n"
    coded_ti = "+x = 1  # " + "type: ignore[arg-type]\n"
    pylint_dis = "+x = 1  # " + "pylint: disable=all\n"
    warn_ign = "+warnings." + 'filterwarnings("ignore")\n'

    assert len(policy.check_python_suppressions(pragma, path="src/markat/a.py")) == 1
    assert len(policy.check_python_suppressions(bare_noqa, path="src/markat/a.py")) == 1
    assert policy.check_python_suppressions(coded_noqa, path="src/markat/a.py") == []
    assert len(policy.check_python_suppressions(bare_ti, path="src/markat/a.py")) == 1
    assert policy.check_python_suppressions(coded_ti, path="src/markat/a.py") == []
    assert len(policy.check_python_suppressions(pylint_dis, path="src/markat/a.py")) == 1
    assert len(policy.check_python_suppressions(warn_ign, path="src/markat/a.py")) == 1

    stub_todo = "+# " + "TODO: revisit\n"
    stub_nie = "+raise " + "NotImplementedError()\n"
    assert len(policy.check_python_stubs(stub_todo, path="src/markat/a.py")) == 1
    assert len(policy.check_python_stubs(stub_nie, path="src/markat/a.py")) == 1
    assert policy.check_python_stubs("+return 42\n", path="src/markat/a.py") == []


def test_rust_parity_checks() -> None:
    rs_ignore = "+#[" + "ignore]\n"
    rs_cov = "+#[" + "coverage(off)]\n"
    rs_todo = "+let x = " + "todo!();\n"
    rs_allow = "+#[" + "allow(dead_code)]\n"
    rs_unsafe = "+" + "unsafe { ptr::read(p) }\n"
    rs_clock = "+assert!(Instant::" + "now().elapsed() < limit);\n"

    assert len(policy.check_rust_diff(rs_ignore, path="crates/x/tests/t.rs", is_prod=False)) == 1
    assert len(policy.check_rust_diff(rs_clock, path="crates/x/tests/t.rs", is_prod=False)) == 1
    assert len(policy.check_rust_diff(rs_clock, path="crates/x/tests/benchmark.rs", is_prod=False)) == 1
    assert policy.check_rust_diff(rs_clock, path="crates/markat-egraph/tests/benchmark.rs", is_prod=False) == []
    assert len(policy.check_rust_diff(rs_cov, path="crates/x/src/lib.rs", is_prod=True)) == 1
    assert len(policy.check_rust_diff(rs_todo, path="crates/x/src/lib.rs", is_prod=True)) == 1
    assert len(policy.check_rust_diff(rs_allow, path="crates/x/src/lib.rs", is_prod=True)) == 1
    assert len(policy.check_rust_diff(rs_unsafe, path="crates/x/src/lib.rs", is_prod=True)) == 1
    assert policy.check_rust_diff("+let x = 1 + 2;\n", path="crates/x/src/lib.rs", is_prod=True) == []


def test_ast_test_quality_gate() -> None:
    good = "def test_real():\n    assert 1 + 1 == 2\n"
    good_raises = "def test_err():\n    with pytest.raises(ValueError):\n        int('x')\n"
    no_assert = "def test_empty():\n    x = 1 + 1\n"
    taut = "def test_taut():\n    assert True\n"
    not_none = "def test_crash_only():\n    x = object()\n    assert x is not None\n"
    swallowed = "def test_swallow():\n    try:\n        x = 1\n    except Exception:\n        pass\n    assert x == 1\n"

    assert policy.check_test_file_ast(good, path="tests/t.py") == []
    assert policy.check_test_file_ast(good_raises, path="tests/t.py") == []
    assert any("assertionless" in e for e in policy.check_test_file_ast(no_assert, path="tests/t.py"))
    assert any("tautological" in e for e in policy.check_test_file_ast(taut, path="tests/t.py"))
    assert any("crash-only" in e for e in policy.check_test_file_ast(not_none, path="tests/t.py"))
    assert any("swallowed" in e for e in policy.check_test_file_ast(swallowed, path="tests/t.py"))
    assert any("syntax error" in e for e in policy.check_test_file_ast("def test_bad(:\n", path="tests/t.py"))


def _valid_pr_body() -> str:
    prompt_sha = hashlib.sha256(
        (ROOT / "docs/policy/review_agent_prompt.md")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    ).hexdigest()
    return (
        "## Change Summary\n"
        "- **Type:** feature\n"
        "- **What changed:** Added strict check.\n"
        "- **Why:** Enforces AGENTS.md mechanically.\n\n"
        "## Scope & Blast Radius\n"
        "- **Files modified:** scripts/policy_check.py\n"
        "- **Callers / error paths checked:** CI policy job.\n"
        "- **Numerics impact:** none\n\n"
        "## RCA Proof\n"
        "- **Plan ticket:** MKT-1412 (Fixes #492)\n"
        "- N/A - not a bugfix\n\n"
        "## Local Verification Output\n"
        "```text\n100 passed\n```\n\n"
        "## Coverage Delta\n"
        "- **Base:** 98.31%\n"
        "- **PR:** 98.31%\n\n"
        "## Docs & README Check\n"
        "- **README & docs read:** README.md, docs/model_registry.md\n"
        "- **Updates needed:** no — verified accurate\n"
        "- **Details:** Confirmed policy description matches updated script.\n\n"
        "## Phase 5 Review\n"
        "- **Reviewer:** independent-reviewer-01\n"
        "- **Reviewed SHA:** abc1234\n"
        "- **Review prompt path:** docs/policy/review_agent_prompt.md\n"
        f"- **Review prompt SHA-256:** {prompt_sha}\n"
        "- **Verdict:** approve\n"
        "- **All comments & nits resolved:** yes (0 open)\n"
        "- **Adversarial findings checked:** Verified no unwired YAML/config fields, no cross-EP shortcuts, no < 1.00x regressions, and boundary/failure-mode test coverage.\n"
        "- **Review comments:** Checked diff and error paths; 0 blockers and 0 nits open.\n\n"
        "## Governance Checklist\n"
        "- [x] Zero HALT conditions\n"
    )


def test_pr_body_validation_and_live_issue_verification(monkeypatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)

    def ok_fetcher(repo: str, num: int, token: str) -> dict[str, object]:
        assert repo == "athrva98/markat" and num == 492 and token == "tok"
        return {"number": 492, "title": "MKT-1412: Strict policy check", "body": ""}

    assert policy.validate_pr_body(_valid_pr_body(), repo="athrva98/markat", token="tok", issue_fetcher=ok_fetcher) == []

    # Linking a PR instead of an issue must fail.
    def pr_fetcher(_repo: str, _num: int, _token: str) -> dict[str, object]:
        return {"number": 492, "title": "MKT-1412", "pull_request": {}}

    errs = policy.validate_pr_body(_valid_pr_body(), repo="athrva98/markat", token="tok", issue_fetcher=pr_fetcher)
    assert any("pull request, not a GitHub issue" in e for e in errs)

    # Ticket mismatch must fail.
    def wrong_ticket_fetcher(_repo: str, _num: int, _token: str) -> dict[str, object]:
        return {"number": 492, "title": "MKT-9999: Unrelated", "body": ""}

    errs = policy.validate_pr_body(_valid_pr_body(), repo="athrva98/markat", token="tok", issue_fetcher=wrong_ticket_fetcher)
    assert any("does not reference MKT-1412" in e for e in errs)

    # Unchecked checklist item and missing headers must fail.
    bad_body = _valid_pr_body().replace("- [x]", "- [ ]").replace("## Coverage Delta", "## Other")
    errs = policy.validate_pr_body(bad_body)
    assert any("unchecked item" in e for e in errs)
    assert any("## Coverage Delta" in e for e in errs)

    # Bugfix PR cannot mark RCA as N/A.
    bugfix_na = _valid_pr_body().replace("**Type:** feature", "**Type:** bugfix")
    errs = policy.validate_pr_body(bugfix_na)
    assert any("bugfix PR cannot mark" in e for e in errs)


def test_phase5_review_validation(monkeypatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    full_sha = "abc1234def5678901234567890abcdef12345678"
    assert policy.validate_pr_body(_valid_pr_body(), head_sha=full_sha) == []

    # Missing section fails.
    missing = _valid_pr_body().replace("## Phase 5 Review", "## Review Notes")
    assert any("## Phase 5 Review" in e for e in policy.validate_pr_body(missing))

    # Non-approve verdict fails.
    changes = _valid_pr_body().replace("**Verdict:** approve", "**Verdict:** changes")
    assert any("Verdict:** approve" in e for e in policy.validate_pr_body(changes))

    # Placeholder / self reviewer fails.
    self_rev = _valid_pr_body().replace("**Reviewer:** independent-reviewer-01", "**Reviewer:** self")
    assert any("Reviewer:**" in e for e in policy.validate_pr_body(self_rev))

    # Invalid hex SHA and mismatched SHA against PR head fail.
    bad_sha = _valid_pr_body().replace("**Reviewed SHA:** abc1234", "**Reviewed SHA:** not-a-sha")
    assert any("7-40 hex" in e for e in policy.validate_pr_body(bad_sha))
    assert any("does not match PR head SHA" in e for e in policy.validate_pr_body(_valid_pr_body(), head_sha="deadbeef1234567"))

    # Placeholder / empty review comments fail.
    bad_comments = _valid_pr_body().replace(
        "**Review comments:** Checked diff and error paths; 0 blockers and 0 nits open.",
        "**Review comments:** TBD",
    )
    assert any("Review comments:**" in e for e in policy.validate_pr_body(bad_comments))

    # Wrong review prompt path fails.
    bad_prompt_path = _valid_pr_body().replace(
        "docs/policy/review_agent_prompt.md", "docs/other_prompt.md"
    )
    assert any("Review prompt path" in e for e in policy.validate_pr_body(bad_prompt_path))

    # Invalid or mismatched prompt SHA-256 fails.
    real_sha = hashlib.sha256((ROOT / "docs/policy/review_agent_prompt.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    bad_prompt_sha = _valid_pr_body().replace(real_sha, "not-a-sha")
    assert any("valid 64-hex" in e for e in policy.validate_pr_body(bad_prompt_sha))
    wrong_prompt_sha = _valid_pr_body().replace(real_sha, "0" * 64)
    assert any("does not match docs/policy/review_agent_prompt.md" in e for e in policy.validate_pr_body(wrong_prompt_sha))

    # Open nit / unresolved comments fail.
    open_nit = _valid_pr_body().replace("yes (0 open)", "no (1 nit deferred)")
    assert any("All comments & nits resolved" in e for e in policy.validate_pr_body(open_nit))


def test_phase5_adversarial_findings_validation(monkeypatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    valid_line = (
        "- **Adversarial findings checked:** Verified no unwired YAML/config fields, "
        "no cross-EP shortcuts, no < 1.00x regressions, and boundary/failure-mode test coverage."
    )
    base_body = _valid_pr_body()
    assert policy.validate_pr_body(base_body) == []

    # Missing bullet fails.
    missing = base_body.replace(valid_line + "\n", "")
    assert any("Adversarial findings checked:**" in e for e in policy.validate_pr_body(missing))

    # Empty, placeholder, boilerplate (case-insensitive), and single-word values fail.
    bad_values = (
        "",
        "   ",
        "<...>",
        "<list concrete items>",
        "TBD",
        "tbd",
        "N/A",
        "n/a",
        "none",
        "NONE",
        "looks good",
        "Looks Good!",
        "  looks good to me  ",
        "lgtm",
        "LGTM",
        "checked",
        "verified",
        "ok",
        "clean",
        "no issues found.",
    )
    for value in bad_values:
        body = base_body.replace(valid_line, f"- **Adversarial findings checked:** {value}")
        errs = policy.validate_pr_body(body)
        assert any("Adversarial findings checked:**" in e for e in errs), (
            f"expected rejection for adversarial findings value {value!r}, got {errs}"
        )

    # Empty bullet immediately followed by the next field must fail.
    empty_before_next = base_body.replace(valid_line, "- **Adversarial findings checked:**")
    assert any("Adversarial findings checked:**" in e for e in policy.validate_pr_body(empty_before_next))

    # Leading/trailing whitespace around a concrete finding passes.
    padded = base_body.replace(
        valid_line,
        "  - **Adversarial findings checked:**   Verified YAML fields wired in config.py; no cross-EP shortcuts.   ",
    )
    assert policy.validate_pr_body(padded) == []

    # Multiline indented sub-bullets with concrete items pass.
    multiline_ok = base_body.replace(
        valid_line,
        "- **Adversarial findings checked:** Audited:\n"
        "  - Checked target YAML fields are all read in compiler\n"
        "  - Verified no cross-EP shortcuts or pinned cand=1\n"
        "  - Verified no < 1.00x regression on targeted EPs",
    )
    assert policy.validate_pr_body(multiline_ok) == []

    # Multiline wrapped prose passes.
    wrapped_ok = base_body.replace(
        valid_line,
        "- **Adversarial findings checked:** Verified all target YAML fields are wired in\n"
        "  config.py and checked boundary inputs.",
    )
    assert policy.validate_pr_body(wrapped_ok) == []

    # Multiline sub-bullets with boilerplate or placeholder fail.
    multiline_bad = base_body.replace(
        valid_line,
        "- **Adversarial findings checked:**\n"
        "  - none\n"
        "  - N/A",
    )
    assert any("Adversarial findings checked:**" in e for e in policy.validate_pr_body(multiline_bad))

    multiline_mixed_bad = base_body.replace(
        valid_line,
        "- **Adversarial findings checked:**\n"
        "  - Checked target YAML fields are wired in compiler\n"
        "  - looks good",
    )
    assert any("Adversarial findings checked:**" in e for e in policy.validate_pr_body(multiline_mixed_bad))

    multiline_placeholder = base_body.replace(
        valid_line,
        "- **Adversarial findings checked:**\n"
        "  - Verified YAML fields\n"
        "  - <add remaining audit item>",
    )
    assert any("Adversarial findings checked:**" in e for e in policy.validate_pr_body(multiline_placeholder))

    # Non-indented blank-line-separated paragraph after empty bullet fails.
    after_blank = base_body.replace(
        valid_line,
        "- **Adversarial findings checked:**\n\nUnrelated trailing note.",
    )
    assert any("Adversarial findings checked:**" in e for e in policy.validate_pr_body(after_blank))


def test_docs_readme_check_validation(monkeypatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    assert policy.validate_pr_body(_valid_pr_body()) == []

    # Missing section fails.
    missing = _valid_pr_body().replace("## Docs & README Check", "## Docs Notes")
    assert any("## Docs & README Check" in e for e in policy.validate_pr_body(missing))

    # Placeholder / missing fields fail.
    bad_read = _valid_pr_body().replace("README.md, docs/model_registry.md", "TBD")
    assert any("README & docs read" in e for e in policy.validate_pr_body(bad_read))

    bad_updates = _valid_pr_body().replace("no — verified accurate", "maybe")
    assert any("Updates needed" in e for e in policy.validate_pr_body(bad_updates))

    yes_updates = _valid_pr_body().replace("no — verified accurate", "yes — updated README.md")
    assert policy.validate_pr_body(yes_updates) == []

    bad_details = _valid_pr_body().replace(
        "Confirmed policy description matches updated script.", "N/A"
    )
    assert any("Details:**" in e for e in policy.validate_pr_body(bad_details))


def test_ci_step_guards_live_and_regressions() -> None:
    ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert policy.check_ci_step_guards(ci_text) == []

    # Synthetic valid workflow with inline and nested `if:` forms.
    good_yml = (
        "jobs:\n"
        "  cargo:\n"
        "    steps:\n"
        "      - name: Skip\n"
        "        if: needs.policy.outputs.run_cargo != 'true'\n"
        "      - if: needs.policy.outputs.run_cargo == 'true'\n"
        "        uses: actions/checkout@v4\n"
        "      - name: Upload\n"
        "        if: needs.policy.outputs.run_cargo == 'true' && always()\n"
        "        uses: actions/upload-artifact@v4\n"
        "  wheels:\n"
        "    steps:\n"
        "      - name: Skip\n"
        "        if: needs.policy.outputs.run_wheels != 'true'\n"
        "      - name: Build\n"
        "        if: needs.policy.outputs.run_wheels == 'true'\n"
        "        run: echo build\n"
    )
    assert policy.check_ci_step_guards(good_yml) == []

    # Unguarded post-skip step (the #498 regression) must fail.
    unguarded_yml = good_yml.replace("        if: needs.policy.outputs.run_wheels == 'true'\n", "")
    errs = policy.check_ci_step_guards(unguarded_yml)
    assert any("wheels" in e and "Build" in e for e in errs)

    # Missing job and too-few-steps edge cases must fail.
    assert any("missing required job 'wheels'" in e for e in policy.check_ci_step_guards("jobs:\n  cargo:\n    steps:\n      - name: Only\n        run: echo hi\n"))
    assert any("has no guarded steps" in e for e in policy.check_ci_step_guards("jobs:\n  cargo:\n    steps:\n      - name: Only\n        run: echo hi\n"))


def test_detect_release_version_bump(monkeypatch) -> None:
    def _git_with_blobs(blobs: dict[str, str], diffs: dict[str, str] | None = None):
        def fake(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
            if args[0] == "show":
                key = args[1]
                return _completed(0, blobs[key]) if key in blobs else _completed(1, "")
            if args[0] == "diff":
                path = args[-1]
                return _completed(0, (diffs or {}).get(path, ""))
            return _completed(0, "")

        return fake

    monkeypatch.setattr(
        policy,
        "_git",
        _git_with_blobs(
            {
                "base:pyproject.toml": '[project]\nname = "markat"\nversion = "1.1.0"\n',
                "head:pyproject.toml": '[project]\nname = "markat"\nversion = "1.2.0"\n',
            }
        ),
    )
    assert policy.detect_release_version_bump("base", "head", ["pyproject.toml"]) == "1.2.0"

    monkeypatch.setattr(
        policy,
        "_git",
        _git_with_blobs(
            {
                "base:crates/markat-egraph/Cargo.toml": '[package]\nname = "m"\nversion = "1.1.0"\n',
                "head:crates/markat-egraph/Cargo.toml": '[package]\nname = "m"\nversion = "1.2.0"\n',
            }
        ),
    )
    assert (
        policy.detect_release_version_bump("base", "head", ["crates/markat-egraph/Cargo.toml"])
        == "1.2.0"
    )

    monkeypatch.setattr(
        policy,
        "_git",
        _git_with_blobs(
            {
                "base:pyproject.toml": '[project]\nname = "markat"\nversion = "1.1.0"\n',
                "head:pyproject.toml": '[project]\nname = "markat"\nversion = "1.1.0"\n',
            }
        ),
    )
    assert policy.detect_release_version_bump("base", "head", ["pyproject.toml"]) is None

    # Diff-only fallback when git blobs are absent.
    monkeypatch.setattr(
        policy,
        "_git",
        _git_with_blobs(
            {},
            diffs={
                "pyproject.toml": '-version = "1.1.0"\n+version = "1.3.0"\n',
            },
        ),
    )
    assert policy.detect_release_version_bump("base", "head", ["pyproject.toml"]) == "1.3.0"


def test_check_release_registry_gate(monkeypatch, tmp_path: Path) -> None:
    import hashlib
    import json

    manifest_path = tmp_path / "benchmarks" / "registry_manifest.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        "  - key: tiny_model\n"
        "    repo: org/tiny\n"
        "    domain: vision_backbone\n"
        "    loader: hf_image\n"
        "    input_shape: [1, 3, 224, 224]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [cuda, cpu]\n"
        "    colab_gpu: T4\n"
        "    notes: fixture\n",
        encoding="utf-8",
    )
    manifest_hash = hashlib.sha256(
        manifest_path.read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    proof_path = tmp_path / "benchmarks" / "release_registry_proof.json"
    docs_path = tmp_path / "docs" / "model_registry.md"
    docs_path.parent.mkdir(parents=True)
    docs_path.write_text(
        "# Model Registry\n<!-- RELEASE_REGISTRY_START -->\n<!-- RELEASE_REGISTRY_END -->\n",
        encoding="utf-8",
    )

    def _write_proof(version: str = "1.2.0", *, emulated: bool = False, speedup: float = 1.5) -> None:
        payload = {
            "schema": "markat-release-registry-proof/v1",
            "markat_version": version,
            "git_sha": "f" * 40,
            "manifest_sha256": manifest_hash,
            "timestamp_utc": "2026-12-28T00:00:00Z",
            "results": [
                {
                    "model": "tiny_model",
                    "backend": "cuda",
                    "status": "ok",
                    "emulated": emulated,
                    "fallback_to_cpu": False,
                    "eps_active": ["CUDAExecutionProvider"],
                    "baseline_p50_ms": 10.0 * speedup,
                    "resolved_p50_ms": 10.0,
                    "speedup": speedup,
                    "sqnr_db": 45.0,
                    "cos": 0.9999,
                    "finite": True,
                },
                {
                    "model": "tiny_model",
                    "backend": "cpu",
                    "status": "ok",
                    "emulated": False,
                    "fallback_to_cpu": False,
                    "eps_active": ["CPUExecutionProvider"],
                    "baseline_p50_ms": 12.0,
                    "resolved_p50_ms": 10.0,
                    "speedup": 1.2,
                    "sqnr_db": 50.0,
                    "cos": 0.99999,
                    "finite": True,
                },
            ],
        }
        proof_path.write_text(json.dumps(payload), encoding="utf-8")

    def _bump_git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        if args[0] == "show" and args[1] == "base:pyproject.toml":
            return _completed(0, '[project]\nversion = "1.1.0"\n')
        if args[0] == "show" and args[1] == "head:pyproject.toml":
            return _completed(0, '[project]\nversion = "1.2.0"\n')
        return _completed(0, "")

    monkeypatch.setattr(policy, "_git", _bump_git)

    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.2.0"\n', encoding="utf-8")
    cargo_file = tmp_path / "crates" / "markat-egraph" / "Cargo.toml"
    cargo_file.parent.mkdir(parents=True)
    cargo_file.write_text('[package]\nversion = "1.2.0"\n', encoding="utf-8")

    # 1. Release PR missing proof and docs must be rejected.
    errs = policy.check_release_registry_gate("base", "head", ["pyproject.toml"], root=tmp_path)
    assert any("release_registry_proof.json" in e for e in errs)
    assert any("docs/model_registry.md" in e for e in errs)

    # 2. Release PR with stale version / emulated / regressed proof must be rejected.
    release_changed = [
        "pyproject.toml",
        "benchmarks/release_registry_proof.json",
        "docs/model_registry.md",
    ]
    _write_proof(version="1.1.0")
    errs = policy.check_release_registry_gate("base", "head", release_changed, root=tmp_path)
    assert any("markat_version" in e for e in errs)

    _write_proof(version="1.2.0", emulated=True)
    errs = policy.check_release_registry_gate("base", "head", release_changed, root=tmp_path)
    assert any("emulated" in e for e in errs)

    _write_proof(version="1.2.0", speedup=0.85)
    errs = policy.check_release_registry_gate("base", "head", release_changed, root=tmp_path)
    assert any("speedup regression" in e for e in errs)

    # 3. Release PR with valid proof + docs update is accepted.
    _write_proof(version="1.2.0", emulated=False, speedup=1.5)
    assert policy.check_release_registry_gate("base", "head", release_changed, root=tmp_path) == []

    # 4. Non-release PR untouched is accepted.
    assert policy.check_release_registry_gate("base", "head", ["src/markat/cli.py"], root=tmp_path) == []

    # 5. Non-release PR modifying manifest with invalid YAML is rejected.
    manifest_path.write_text("schema: markat-registry-manifest/v1\nmodels: []\n", encoding="utf-8")
    errs = policy.check_release_registry_gate(
        "base", "head", ["benchmarks/registry_manifest.yaml"], root=tmp_path
    )
    assert any("registry manifest validation failed" in e for e in errs)

    # 6. Non-release PR modifying proof with failing row is rejected.
    manifest_path.write_text(
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        "  - key: tiny_model\n"
        "    repo: org/tiny\n"
        "    domain: vision_backbone\n"
        "    loader: hf_image\n"
        "    input_shape: [1, 3, 224, 224]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [cuda, cpu]\n"
        "    colab_gpu: T4\n"
        "    notes: fixture\n",
        encoding="utf-8",
    )
    _write_proof(version="1.2.0", speedup=0.9)
    errs = policy.check_release_registry_gate(
        "base", "head", ["benchmarks/release_registry_proof.json"], root=tmp_path
    )
    assert any("release registry proof validation failed" in e for e in errs)


def test_u4_f007_f008_policy_hardening(monkeypatch, tmp_path: Path, capsys) -> None:
    # 1. Fail closed when base is None unless --allow-no-base is passed.
    def _no_base_git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return _completed(128, "")

    monkeypatch.setattr(policy, "_git", _no_base_git)
    monkeypatch.delenv("PR_BODY", raising=False)
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)
    assert policy.main(["--base-ref", "nonexistent"]) == 1
    assert "unable to resolve base ref" in capsys.readouterr().out
    assert policy.main(["--base-ref", "nonexistent", "--allow-no-base"]) == 0

    # 2. Case-sensitive noqa code check, simplefilter, and keyword action="ignore".
    assert len(policy.check_python_suppressions("+x = 1  # " + "noqa: e402\n", path="a.py")) == 1
    assert policy.check_python_suppressions("+x = 1  # " + "noqa: E402\n", path="a.py") == []
    assert len(
        policy.check_python_suppressions("+warnings." + 'simplefilter("ignore")\n', path="a.py")
    ) == 1
    assert len(
        policy.check_python_suppressions(
            "+warnings." + 'filterwarnings("default", action="ignore")\n', path="a.py"
        )
    ) == 1

    # 3. Rust multi-item #[allow(...)], .unwrap(), .expect(), panic!() in prod.
    assert len(
        policy.check_rust_diff(
            "+#[" + "allow(missing_docs, clippy::unwrap_used)]\n",
            path="crates/x/src/lib.rs",
            is_prod=True,
        )
    ) == 1
    assert len(
        policy.check_rust_diff(
            "+let v = opt." + "unwrap();\n", path="crates/x/src/lib.rs", is_prod=True
        )
    ) == 1
    assert len(
        policy.check_rust_diff(
            "+let v = opt." + 'expect("msg");\n', path="crates/x/src/lib.rs", is_prod=True
        )
    ) == 1
    assert len(
        policy.check_rust_diff(
            "+" + 'panic!("boom");\n', path="crates/x/src/lib.rs", is_prod=True
        )
    ) == 1
    assert policy.check_rust_diff(
        "+let v = opt." + "unwrap();\n", path="crates/x/tests/t.rs", is_prod=False
    ) == []

    # 4. Multi-line timing assertions in Python tests.
    ml_bad = (
        "import time\n"
        "def test_slow():\n"
        "    t0 = time." + "perf_counter()\n"
        "    elapsed = time." + "perf_counter() - t0\n"
        "    assert elapsed < 1.0\n"
    )
    assert any(
        "multi-line wall-clock assertion" in e
        for e in policy.check_python_multiline_timing_assertions(ml_bad, path="tests/t.py")
    )

    # 5. Broadened _is_swallowed_except: tuple (Exception, ValueError) and trivial no-ops.
    for body in ("pass", "continue", "return None", "123", "..."):
        src = (
            "def test_sw():\n"
            "    try:\n"
            "        x = 1\n"
            "    except (ValueError, Exception):\n"
            f"        {body}\n"
            "    assert x == 1\n"
        )
        assert any("swallowed" in e for e in policy.check_test_file_ast(src, path="tests/t.py")), body

    # 6. _strip_policy_regex_literals removes BANNED_WORDING_PATTERNS only.
    sample_pc = (
        'BANNED_WORDING_PATTERNS = (\n'
        '    (r"own' + 'er[- ]directed", "desc"),\n'
        ')\n'
        'COMMENT = "ok line"\n'
    )
    stripped = policy._strip_policy_regex_literals(sample_pc)
    assert "COMMENT = \"ok line\"" in stripped
    assert "er[- ]directed" not in stripped

    # 7. Live issue check fails in CI without GITHUB_TOKEN, warns locally.
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    errs_ci = policy.validate_pr_body(_valid_pr_body(), repo=None, token=None)
    assert any("requires GITHUB_TOKEN and GITHUB_REPOSITORY in CI" in e for e in errs_ci)
    monkeypatch.setenv("GITHUB_ACTIONS", "false")
    errs_local = policy.validate_pr_body(_valid_pr_body(), repo=None, token=None)
    assert not any("GITHUB_TOKEN" in e for e in errs_local)
    assert "WARNING: skipping live GitHub issue verification" in capsys.readouterr().err

    # 8. Manifest regression check rejects lowered floors / dropped backends / silent removals.
    base_yaml = (
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        "  - key: m1\n"
        "    repo: org/m1\n"
        "    domain: vision_backbone\n"
        "    loader: hf_image\n"
        "    input_shape: [1, 3, 224, 224]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [cuda, cpu]\n"
        "    colab_gpu: T4\n"
        "    notes: base\n"
    )
    manifest_path = tmp_path / "benchmarks" / "registry_manifest.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        base_yaml.replace("35.0", "20.0").replace("[cuda, cpu]", "[cuda]").replace("0.999", "0.95"),
        encoding="utf-8",
    )

    def _manifest_git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        if args[0] == "show" and args[1].endswith("registry_manifest.yaml"):
            return _completed(0, base_yaml)
        return _completed(1, "")

    monkeypatch.setattr(policy, "_git", _manifest_git)
    gate = policy._load_registry_gate_module()
    m_errs = policy._check_manifest_no_regression("base", manifest_path, gate)
    assert any("lowered min_sqnr_db" in e for e in m_errs)
    assert any("lowered min_cosine" in e for e in m_errs)
    assert any("dropped required_backends" in e for e in m_errs)

    # Silent removal rejected; tracked excluded_known_blockers move accepted.
    silent_rm = "schema: markat-registry-manifest/v1\nmodels:\n  - key: m2\n    repo: o/m2\n    domain: d\n    loader: l\n    input_shape: [1]\n    min_sqnr_db: 35.0\n    min_cosine: 0.999\n    required_backends: [cpu]\n    colab_gpu: T4\n    notes: n\n"
    manifest_path.write_text(silent_rm, encoding="utf-8")
    assert any("dropped model 'm1'" in e for e in policy._check_manifest_no_regression("base", manifest_path, gate))
    tracked_rm = (
        silent_rm
        + "excluded_known_blockers:\n"
        + "  - key: m1\n"
        + "    repo: org/m1\n"
        + "    domain: vision_backbone\n"
        + "    blocker_type: runtime_bug\n"
        + "    reason: \"tracked #779\"\n"
    )
    manifest_path.write_text(tracked_rm, encoding="utf-8")
    assert policy._check_manifest_no_regression("base", manifest_path, gate) == []

    # 9. Version mismatch check between pyproject.toml and Cargo.toml.
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.2.0"\n', encoding="utf-8")
    cargo_p = tmp_path / "crates" / "markat-egraph" / "Cargo.toml"
    cargo_p.parent.mkdir(parents=True)
    cargo_p.write_text('[package]\nversion = "1.1.0"\n', encoding="utf-8")
    assert any("version mismatch" in e for e in policy._check_version_files_match(tmp_path))
    cargo_p.write_text('[package]\nversion = "1.2.0"\n', encoding="utf-8")
    assert policy._check_version_files_match(tmp_path) == []

    # 10. Language-matched substantive test check: Rust src change rejected with only Python test change.
    def _rust_only_py_test(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        if args[0] == "merge-base":
            return _completed(0, "a" * 40)
        if args[0] == "diff" and "--name-only" in args:
            return _completed(
                0,
                "crates/markat-egraph/src/rules.rs\ntests/test_policy_check.py\nCHANGELOG.md\n",
            )
        if args[0] == "diff" and "crates/markat-egraph/src/rules.rs" in args:
            return _completed(0, "+let x = 1;\n")
        if args[0] == "diff" and "CHANGELOG.md" in args:
            return _completed(0, "+- Fixed rule.\n")
        return _completed(0, "")

    monkeypatch.setattr(policy, "_git", _rust_only_py_test)
    assert policy.main(["--base-ref", "origin/main"]) == 1
    assert "executable Rust changes without a Rust test change" in capsys.readouterr().out


def test_u4r2_f007_f010_policy_bypasses_and_false_positives(monkeypatch, tmp_path: Path, capsys) -> None:
    # 1. Bare uppercase noqa rejected while uppercase rule codes pass.
    assert len(policy.check_python_suppressions("+x = 1  # NO" + "QA\n", path="a.py")) == 1
    assert len(policy.check_python_suppressions("+x = 1  # NO" + "QA: e402\n", path="a.py")) == 1
    assert policy.check_python_suppressions("+x = 1  # NO" + "QA: E402\n", path="a.py") == []

    # 2. filterwarnings with nested parens and simplefilter keyword action ignore.
    nested_warn = "+warnings." + 'filterwarnings("default", message=re.escape("x"), action="ignore")\n'
    simple_kw = "+warnings." + 'simplefilter(action="ignore")\n'
    filtered_ok = "+warnings." + 'filterwarnings("default", message=re.escape("x"))\n'
    assert len(policy.check_python_suppressions(nested_warn, path="a.py")) == 1
    assert len(policy.check_python_suppressions(simple_kw, path="a.py")) == 1
    assert policy.check_python_suppressions(filtered_ok, path="a.py") == []

    # 3. Multi-line timing assertions: direct call, block order, tuple unpack, and/or, ns, from time import time.
    cmp_tail = " < 10.0\n"
    direct_src = "import time\ndef test_d():\n    assert time." + "perf_counter()" + cmp_tail
    assert any("multi-line" in e for e in policy.check_python_multiline_timing_assertions(direct_src, path="tests/t.py"))

    block_src = (
        "import time\n"
        "def test_b(ctx):\n"
        "    with ctx:\n"
        "        t0 = time." + "perf_counter_ns()\n"
        "    if True:\n"
        "        for _ in range(1):\n"
        "            elapsed = time." + "perf_counter_ns() - t0\n"
        "    assert ctx and elapsed < 1000\n"
    )
    assert any("multi-line" in e for e in policy.check_python_multiline_timing_assertions(block_src, path="tests/t.py"))

    tuple_src = (
        "from time import time as now\n"
        "def test_tu():\n"
        "    start, n = now(), 1\n"
        "    assert n == 1 or (now() - start) < 5.0\n"
    )
    assert any("multi-line" in e for e in policy.check_python_multiline_timing_assertions(tuple_src, path="tests/t.py"))

    order_ok = (
        "import time\n"
        "def test_order():\n"
        "    elapsed = 1\n"
        "    assert elapsed < 2\n"
        "    elapsed = time." + "perf_counter()\n"
    )
    assert policy.check_python_multiline_timing_assertions(order_ok, path="tests/t.py") == []

    # 4. Rust diff ignores comments and inline #[cfg(test)] blocks in src/*.rs.
    rs_src = (
        "fn prod() -> i32 {\n"
        "    // mentions .un" + "wrap() only in comment\n"
        "    1\n"
        "}\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    #[test]\n"
        "    fn t() {\n"
        "        let _ = Some(1).un" + "wrap();\n"
        "    }\n"
        "}\n"
    )
    rs_diff_comment = "@@ -1,0 +2,1 @@\n+    // mentions .un" + "wrap() only in comment\n"
    rs_diff_test_blk = "@@ -8,0 +9,1 @@\n+        let _ = Some(1).un" + "wrap();\n"
    rs_diff_prod = "@@ -2,0 +3,1 @@\n+    let _ = Some(1).un" + "wrap();\n"
    assert policy.check_rust_diff(rs_diff_comment, path="crates/x/src/lib.rs", is_prod=True, source=rs_src) == []
    assert policy.check_rust_diff(rs_diff_test_blk, path="crates/x/src/lib.rs", is_prod=True, source=rs_src) == []
    assert len(policy.check_rust_diff(rs_diff_prod, path="crates/x/src/lib.rs", is_prod=True, source=rs_src)) == 1

    # 5. _is_swallowed_except catches multi-statement handlers ending in pass or dummy assigns + pass.
    sw_multi = (
        "def test_sm():\n"
        "    try:\n"
        "        x = 1\n"
        "    except Exception as exc:\n"
        "        _ = exc\n"
        "        y = None\n"
        "        pass\n"
        "    assert True or x == 1\n"
    )
    assert any("swallowed" in e for e in policy.check_test_file_ast(sw_multi, path="tests/t.py"))
    sw_call_pass = (
        "def test_sc():\n"
        "    try:\n"
        "        x = 1\n"
        "    except Exception as exc:\n"
        "        print(exc)\n"
        "        pass\n"
        "    assert x == 1\n"
    )
    assert any("swallowed" in e for e in policy.check_test_file_ast(sw_call_pass, path="tests/t.py"))

    # 6. _strip_policy_regex_literals strips only regex strings, preserving trailing comments.
    sample_pc = (
        "BANNED_WORDING_PATTERNS = (\n"
        '    (r"own' + 'er[- ]directed", "desc"),  # per own' + 'er note\n'
        ")\n"
    )
    stripped_pc = policy._strip_policy_regex_literals(sample_pc)
    assert "er[- ]directed" not in stripped_pc
    assert "per own" + "er note" in stripped_pc

    # 7. added_lines_with_lineno tracks line positions across hunks.
    diff_pos = "@@ -1,1 +10,2 @@\n-old\n+alpha\n+beta\n"
    assert list(policy.added_lines_with_lineno(diff_pos)) == [(10, "alpha"), (11, "beta")]

    # 8. Test deletions alone do not satisfy executable_rust / commented // #[test] ignored.
    def _rust_del_only(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        if args[0] == "merge-base":
            return _completed(0, "a" * 40)
        if args[0] == "diff" and "--name-only" in args:
            return _completed(
                0,
                "crates/markat-egraph/src/rules.rs\ncrates/markat-egraph/tests/t.rs\nCHANGELOG.md\n",
            )
        if args[0] == "diff" and "crates/markat-egraph/src/rules.rs" in args:
            return _completed(0, "@@ -1,1 +1,2 @@\n+let x = 1;\n+// #[test]\n")
        if args[0] == "diff" and "crates/markat-egraph/tests/t.rs" in args:
            return _completed(0, "@@ -1,1 +1,0 @@\n-assert!(true);\n")
        if args[0] == "diff" and "CHANGELOG.md" in args:
            return _completed(0, "+- Updated rule.\n")
        return _completed(0, "")

    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)
    monkeypatch.delenv("PR_BODY", raising=False)
    monkeypatch.setattr(policy, "_git", _rust_del_only)
    assert policy.main(["--base-ref", "origin/main"]) == 1
    assert "executable Rust changes without a Rust test change" in capsys.readouterr().out

    # 9. _check_version_files_match fails closed if either version file is missing.
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.2.0"\n', encoding="utf-8")
    assert any("missing required version file" in e for e in policy._check_version_files_match(tmp_path))

    # 10. _check_manifest_no_regression requires #<n> when moving model to excluded_known_blockers.
    base_yaml = (
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        "  - key: m1\n"
        "    repo: org/m1\n"
        "    domain: vision_backbone\n"
        "    loader: hf_image\n"
        "    input_shape: [1, 3, 224, 224]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [cpu]\n"
        "    colab_gpu: T4\n"
        "    notes: base\n"
    )
    manifest_path = tmp_path / "benchmarks" / "registry_manifest.yaml"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        "  - key: m2\n"
        "    repo: o/m2\n"
        "    domain: d\n"
        "    loader: l\n"
        "    input_shape: [1]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [cpu]\n"
        "    colab_gpu: T4\n"
        "    notes: n\n"
        "excluded_known_blockers:\n"
        "  - key: m1\n"
        "    repo: org/m1\n"
        "    domain: vision_backbone\n"
        "    blocker_type: runtime_bug\n"
        "    reason: deferred without issue ref\n",
        encoding="utf-8",
    )

    def _m_git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        if args[0] == "show" and args[1].endswith("registry_manifest.yaml"):
            return _completed(0, base_yaml)
        return _completed(1, "")

    monkeypatch.setattr(policy, "_git", _m_git)
    gate = policy._load_registry_gate_module()
    assert any(
        "tracking issue reference" in e
        for e in policy._check_manifest_no_regression("base", manifest_path, gate)
    )


def test_u4r3_f001_f002_rust_lexer_char_lifetime_and_raw_strings() -> None:
    # U4R3-F-001: char literals '{', '}', '\'', '\\', '\x7b', '\u{007b}' and lifetimes inside #[cfg(test)]
    # must never corrupt brace depth or disable production checks for the rest of the file.
    unw = ".un" + "wrap()"
    rs_src = "\n".join(
        [
            "#[cfg(test)]",
            "mod tests {",
            "    #[test]",
            "    fn chars_and_lifetimes<'a, 'b>() {",
            "        let _a = '{';",
            "        let _b = '}';",
            "        let _c = '\\'';",
            "        let _d = '\\\\';",
            "        let _e = '\\x7b';",
            "        let _f = '\\u{007b}';",
            "        let _g: &'a str = \"{\";",
            "        let _h = b'{';",
            "    }",
            "}",
            "fn prod(opt: Option<i32>) -> i32 {",
            "    opt" + unw,
            "}",
        ]
    )
    cfg_lines = policy._rust_cfg_test_lines(rs_src)
    assert 1 in cfg_lines and 14 in cfg_lines
    assert 15 not in cfg_lines and 16 not in cfg_lines
    prod_diff = "@@ -15,0 +16,1 @@\n+    opt" + unw + "\n"
    assert len(policy.check_rust_diff(prod_diff, path="crates/x/src/lib.rs", is_prod=True, source=rs_src)) == 1

    # U4R3-F-002: raw strings r"...", r#"..."#, br#"..."# containing // must never hide trailing banned tokens.
    raw_uns = 'let s = r#"a" // b"#; ' + "un" + "safe { foo() }"
    braw_uns = 'let s = br#"a" // b"#; ' + "un" + "safe { foo() }"
    plain_raw = 'let s = r"a // b"; ' + "opt" + unw
    assert "un" + "safe" in policy._strip_rust_line_comment(raw_uns)
    assert "un" + "safe" in policy._strip_rust_line_comment(braw_uns)
    assert "opt" + unw in policy._strip_rust_line_comment(plain_raw)
    assert len(policy.check_rust_diff("+" + raw_uns + "\n", path="crates/x/src/lib.rs", is_prod=True)) == 1
    assert len(policy.check_rust_diff("+" + braw_uns + "\n", path="crates/x/src/lib.rs", is_prod=True)) == 1
    assert len(policy.check_rust_diff("+" + plain_raw + "\n", path="crates/x/src/lib.rs", is_prod=True)) == 1


def test_u4r3_f004_noqa_anchor_and_multiline_warnings_ast() -> None:
    # Anchored noqa directive rejects trailing commas and garbage while accepting clean rule lists and trailing comment.
    noqa = "# no" + "qa"
    assert policy.check_python_suppressions("+x = 1  " + noqa + ": E501\n", path="a.py") == []
    assert policy.check_python_suppressions("+x = 1  " + noqa + ": E501, F401\n", path="a.py") == []
    assert policy.check_python_suppressions("+x = 1  " + noqa + ": E501  # valid reason\n", path="a.py") == []
    assert len(policy.check_python_suppressions("+x = 1  " + noqa + ": E501,\n", path="a.py")) == 1
    assert len(policy.check_python_suppressions("+x = 1  " + noqa + ": E501, garbage\n", path="a.py")) == 1
    assert len(policy.check_python_suppressions("+x = 1  " + noqa + ": E501 garbage\n", path="a.py")) == 1

    # Full-file AST catches multi-line, aliased, and direct-import warnings filter calls.
    ign = '"' + "ignore" + '"'
    mod_src = (
        "import warnings as w\n"
        "def f():\n"
        "    w." + "filterwarnings(\n"
        f"        {ign},\n"
        "    )\n"
    )
    from_src = (
        "from warnings import simplefilter as sf\n"
        "def g():\n"
        f"    sf(\n        action={ign},\n    )\n"
    )
    safe_src = (
        "import warnings as w\n"
        "def h():\n"
        "    w." + 'filterwarnings(\n        "default",\n    )\n'
    )
    assert len(policy.check_python_warnings_filters(mod_src, path="a.py")) == 1
    assert len(policy.check_python_warnings_filters(mod_src, path="a.py", added_linenos={4})) == 1
    assert policy.check_python_warnings_filters(mod_src, path="a.py", added_linenos={1}) == []
    assert len(policy.check_python_warnings_filters(from_src, path="a.py")) == 1
    assert policy.check_python_warnings_filters(safe_src, path="a.py") == []


def test_u4r3_f005_swallowed_except_uniform_noop_check() -> None:
    single_underscore = (
        "def test_u():\n"
        "    try:\n"
        "        x = 1\n"
        "    except Exception:\n"
        "        _ = 1\n"
        "    assert x == 1\n"
    )
    multi_assign_only = (
        "def test_m():\n"
        "    try:\n"
        "        x = 1\n"
        "    except Exception as e:\n"
        "        _ = e\n"
        "        _ = 0\n"
        "    assert x == 1\n"
    )
    real_handler = (
        "def test_r():\n"
        "    errs = []\n"
        "    try:\n"
        "        x = 1\n"
        "    except Exception as e:\n"
        "        errs.append(e)\n"
        "    assert errs == [] and x == 1\n"
    )
    assert any("swallowed" in e for e in policy.check_test_file_ast(single_underscore, path="tests/t.py"))
    assert any("swallowed" in e for e in policy.check_test_file_ast(multi_assign_only, path="tests/t.py"))
    assert policy.check_test_file_ast(real_handler, path="tests/t.py") == []


def test_u4r3_f006_block_comment_stubs_clock_cmp_bool_and_inline_rust_tests() -> None:
    # 1. TODO/FIXME/HACK/XXX inside /* ... */ block comments in Rust prod files are rejected.
    mk_todo = "TO" + "DO"
    mk_fix = "FIX" + "ME"
    single_blk = f"+/* {mk_todo}: fix later */\n"
    multi_blk_src = f"fn f() {{\n    /*\n     * {mk_fix}: broken\n     */\n}}\n"
    multi_blk_diff = f"@@ -2,0 +3,1 @@\n+     * {mk_fix}: broken\n"
    str_lit_ok = f'+let s = "{mk_todo}: literal";\n'
    assert len(policy.check_rust_diff(single_blk, path="crates/x/src/lib.rs", is_prod=True)) == 1
    assert len(policy.check_rust_diff(multi_blk_diff, path="crates/x/src/lib.rs", is_prod=True, source=multi_blk_src)) == 1
    assert policy.check_rust_diff(str_lit_ok, path="crates/x/src/lib.rs", is_prod=True) == []

    # 2. Propagated comparison booleans over clock_vars are flagged (ok = elapsed < 1.0; assert ok).
    clk_bool_src = (
        "import time\n"
        "def test_bool_cmp():\n"
        "    t0 = time." + "perf_counter()\n"
        "    elapsed = time." + "perf_counter() - t0\n"
        "    ok = elapsed < 1.0\n"
        "    assert ok\n"
    )
    clk_bool_alias = (
        "import time\n"
        "def test_bool_alias():\n"
        "    elapsed = time." + "monotonic()\n"
        "    flag = elapsed <= 5.0\n"
        "    copy_flag = flag\n"
        "    assert copy_flag\n"
    )
    clk_non_cmp_ok = (
        "import time\n"
        "def test_non_cmp():\n"
        "    elapsed = time." + "perf_counter()\n"
        "    assert elapsed == 0 or True\n"
    )
    assert any("multi-line" in e for e in policy.check_python_multiline_timing_assertions(clk_bool_src, path="tests/t.py"))
    assert any("multi-line" in e for e in policy.check_python_multiline_timing_assertions(clk_bool_alias, path="tests/t.py"))
    assert policy.check_python_multiline_timing_assertions(clk_non_cmp_ok, path="tests/t.py") == []

    # 3. Empty #[cfg(test)] mod empty {} does NOT satisfy inline_rust_tests; real #[test] with assert! does.
    empty_mod_src = "#[cfg(test)]\nmod empty {}\n"
    empty_mod_diff = "@@ -0,0 +1,2 @@\n+#[cfg(test)]\n+mod empty {}\n"
    no_assert_src = "#[cfg(test)]\nmod t {\n    #[test]\n    fn f() { let _ = 1; }\n}\n"
    no_assert_diff = "@@ -2,0 +3,2 @@\n+    #[test]\n+    fn f() { let _ = 1; }\n"
    real_test_src = "#[cfg(test)]\nmod t {\n    #[test]\n    fn f() {\n        assert_eq!(1 + 1, 2);\n    }\n}\n"
    real_test_diff = "@@ -2,0 +3,4 @@\n+    #[test]\n+    fn f() {\n+        assert_eq!(1 + 1, 2);\n+    }\n"
    assert not policy._has_substantive_inline_rust_test(empty_mod_diff, empty_mod_src)
    assert not policy._has_substantive_inline_rust_test(no_assert_diff, no_assert_src)
    assert policy._has_substantive_inline_rust_test(real_test_diff, real_test_src)


def test_u4r3_f007_read_head_text_uses_git_show_for_non_head_ref(monkeypatch) -> None:
    seen: list[tuple[str, ...]] = []

    def _fake_git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        seen.append(args)
        if args == ("show", "deadbeef:scripts/policy_check.py"):
            return _completed(0, "# from git show\n")
        return _completed(1, "")

    monkeypatch.setattr(policy, "_git", _fake_git)
    assert policy._read_head_text("deadbeef", "scripts/policy_check.py") == "# from git show\n"
    assert policy._read_head_text("deadbeef", "missing.py") is None
    assert ("show", "deadbeef:scripts/policy_check.py") in seen
    assert ("show", "deadbeef:missing.py") in seen


def test_u4r4_f001_augassign_preserves_clock_taint() -> None:
    aug_elapsed = (
        "import time\n"
        "def test_aug_elapsed():\n"
        "    t0 = time." + "perf_counter()\n"
        "    elapsed = time." + "perf_counter() - t0\n"
        "    elapsed += 0.0\n"
        "    assert elapsed < 1.0\n"
    )
    aug_bool = (
        "import time\n"
        "def test_aug_bool():\n"
        "    t0 = time." + "perf_counter()\n"
        "    elapsed = time." + "perf_counter() - t0\n"
        "    ok = elapsed < 1.0\n"
        "    ok &= True\n"
        "    assert ok\n"
    )
    assert any(
        "multi-line" in e
        for e in policy.check_python_multiline_timing_assertions(aug_elapsed, path="tests/t.py")
    )
    assert any(
        "multi-line" in e
        for e in policy.check_python_multiline_timing_assertions(aug_bool, path="tests/t.py")
    )


def test_u4r4_f002_swallowed_except_allows_capture_rejects_noops() -> None:
    capture_bool = (
        "def test_cb():\n"
        "    caught = False\n"
        "    try:\n"
        "        raise ValueError('x')\n"
        "    except Exception:\n"
        "        caught = True\n"
        "    assert caught is True\n"
    )
    capture_exc = (
        "def test_ce():\n"
        "    caught = None\n"
        "    try:\n"
        "        raise ValueError('x')\n"
        "    except Exception as exc:\n"
        "        caught = exc\n"
        "    assert isinstance(caught, ValueError)\n"
    )
    capture_ann = (
        "def test_ca():\n"
        "    try:\n"
        "        raise ValueError('x')\n"
        "    except Exception:\n"
        "        caught: bool = True\n"
        "    assert caught is True\n"
    )
    assert policy.check_test_file_ast(capture_bool, path="tests/t.py") == []
    assert policy.check_test_file_ast(capture_exc, path="tests/t.py") == []
    assert policy.check_test_file_ast(capture_ann, path="tests/t.py") == []

    for body in (
        "pass",
        "continue",
        "return",
        "return None",
        "return 0",
        "123",
        "_ = 1",
        "_ = exc\n        continue",
        "_ = exc\n        return None",
        "_ = exc\n        pass",
    ):
        src = (
            "def test_sw():\n"
            "    try:\n"
            "        x = 1\n"
            "    except Exception as exc:\n"
            f"        {body}\n"
            "    assert x == 1\n"
        )
        assert any(
            "swallowed" in e for e in policy.check_test_file_ast(src, path="tests/t.py")
        ), body


def test_u4r4_f006_warnings_forward_import_in_scope() -> None:
    fwd_src = (
        "def f():\n"
        "    warnings." + 'filterwarnings("ignore")\n'
        "import warnings\n"
    )
    fwd_alias = (
        "def f():\n"
        "    sf('ignore')\n"
        "from warnings import simplefilter as sf\n"
    )
    sibling_local = (
        "def other():\n"
        "    import warnings\n"
        "    return warnings\n"
        "def f():\n"
        "    warnings." + 'filterwarnings("ignore")\n'
    )
    assert len(policy.check_python_warnings_filters(fwd_src, path="a.py")) == 1
    assert len(policy.check_python_warnings_filters(fwd_alias, path="a.py")) == 1
    assert policy.check_python_warnings_filters(sibling_local, path="a.py") == []


def test_u4r4_f007_should_panic_before_test_attr() -> None:
    src_direct = (
        "#[cfg(test)]\n"
        "mod t {\n"
        "    #[should_panic]\n"
        "    #[test]\n"
        "    fn panics() {\n"
        "        panic!(\"boom\");\n"
        "    }\n"
        "}\n"
    )
    diff_direct = (
        "@@ -2,0 +3,5 @@\n"
        "+    #[should_panic]\n"
        "+    #[test]\n"
        "+    fn panics() {\n"
        "+        panic!(\"boom\");\n"
        "+    }\n"
    )
    src_intervening = (
        "#[cfg(test)]\n"
        "mod t {\n"
        "    #[should_panic(expected = \"boom\")]\n"
        "    #[allow(dead_code)]\n"
        "    #[test]\n"
        "    fn panics() {\n"
        "        panic!(\"boom\");\n"
        "    }\n"
        "}\n"
    )
    diff_intervening = (
        "@@ -2,0 +3,6 @@\n"
        "+    #[should_panic(expected = \"boom\")]\n"
        "+    #[allow(dead_code)]\n"
        "+    #[test]\n"
        "+    fn panics() {\n"
        "+        panic!(\"boom\");\n"
        "+    }\n"
    )
    src_unrelated = (
        "#[cfg(test)]\n"
        "mod t {\n"
        "    #[should_panic]\n"
        "    #[test]\n"
        "    fn other() { panic!(\"x\"); }\n"
        "\n"
        "    #[test]\n"
        "    fn empty() { let _ = 1; }\n"
        "}\n"
    )
    diff_unrelated = (
        "@@ -6,0 +7,2 @@\n"
        "+    #[test]\n"
        "+    fn empty() { let _ = 1; }\n"
    )
    assert policy._has_substantive_inline_rust_test(diff_direct, src_direct)
    assert policy._has_substantive_inline_rust_test(diff_intervening, src_intervening)
    assert not policy._has_substantive_inline_rust_test(diff_unrelated, src_unrelated)


def test_u4r4_f009_rust_diff_reports_stub_and_banned_code_on_same_line() -> None:
    mk_todo = "TO" + "DO"
    diff = f"+unsafe {{ foo() }} // {mk_todo}: fix\n"
    errs = policy.check_rust_diff(diff, path="crates/x/src/lib.rs", is_prod=True)
    assert len(errs) == 2, errs
    assert any(mk_todo in e for e in errs), errs
    assert any("unsafe" in e.lower() for e in errs), errs


def test_u4r4_f010_main_reads_pyproject_and_ci_from_head_ref(monkeypatch, capsys) -> None:
    pyproject_ok = (
        "[tool.coverage.run]\nbranch = true\n"
        "[tool.coverage.report]\nfail_under = 95.0\n"
    )
    ci_ok = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    def _make_git(files: dict[str, str]):
        def fake(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
            if args[0] == "merge-base":
                return _completed(0, "b" * 40)
            if args[0] == "show":
                spec = args[1]
                if spec.startswith("deadbeef:"):
                    rel = spec.split(":", 1)[1]
                    if rel in files:
                        return _completed(0, files[rel])
                return _completed(1, "")
            if args[0] == "log":
                return _completed(0, "")
            if args[0] == "diff" and "--name-only" in args:
                return _completed(0, "CHANGELOG.md\n")
            if args[0] == "diff":
                return _completed(0, "")
            raise AssertionError(f"unexpected git invocation: {args}")

        return fake

    monkeypatch.delenv("PR_BODY", raising=False)
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)

    # Missing pyproject.toml at head fails closed.
    monkeypatch.setattr(policy, "_git", _make_git({".github/workflows/ci.yml": ci_ok}))
    assert policy.main(["--base-ref", "origin/main", "--head-ref", "deadbeef"]) == 1
    out = capsys.readouterr().out
    assert "unable to read pyproject.toml at ref 'deadbeef'" in out

    # Missing ci.yml at head fails closed.
    monkeypatch.setattr(policy, "_git", _make_git({"pyproject.toml": pyproject_ok}))
    assert policy.main(["--base-ref", "origin/main", "--head-ref", "deadbeef"]) == 1
    out = capsys.readouterr().out
    assert "unable to read .github/workflows/ci.yml at ref 'deadbeef'" in out

    # Both present at head passes.
    monkeypatch.setattr(
        policy,
        "_git",
        _make_git({"pyproject.toml": pyproject_ok, ".github/workflows/ci.yml": ci_ok}),
    )
    assert policy.main(["--base-ref", "origin/main", "--head-ref", "deadbeef"]) == 0
    assert "policy: OK" in capsys.readouterr().out


