"""Tests for the GitHub-backed plan queue script (``scripts/plan_queue.py``).

The ``gh`` CLI boundary (``plan_queue._run_gh``) is stubbed with canned
issue payloads; everything above that boundary -- ticket lookup,
next-ticket selection, label/comment/close command construction, and
the CLI dispatch -- is the real production code under test. No test
touches the network or a real GitHub issue.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "markat_plan_queue", ROOT / "scripts" / "plan_queue.py"
)
assert _SPEC is not None and _SPEC.loader is not None
pq = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = pq
_SPEC.loader.exec_module(pq)


def _issue(number, ticket, labels=(), state="OPEN", name="slice"):
    return {
        "number": number,
        "title": f"{ticket}: {name}",
        "state": state,
        "labels": [{"name": label} for label in labels],
        "assignees": [],
    }


class FakeGh:
    """Records every gh invocation and answers the two list queries."""

    def __init__(self, search_results=(), open_issues=()):
        self.calls: list[list[str]] = []
        self.search_results = list(search_results)
        self.open_issues = list(open_issues)

    def __call__(self, args):
        self.calls.append(list(args))
        if args[:2] == ["issue", "list"] and "--search" in args:
            return json.dumps(self.search_results)
        if args[:2] == ["issue", "list"]:
            return json.dumps(self.open_issues)
        return ""

    def kinds(self):
        return [call[1] for call in self.calls if len(call) > 1]

    def find(self, verb):
        return [call for call in self.calls if len(call) > 1 and call[1] == verb]


def _install(monkeypatch, fake):
    monkeypatch.setattr(pq, "_run_gh", fake)
    return fake


# ---------------------------------------------------------------------------
# Ticket lookup by id
# ---------------------------------------------------------------------------


def test_find_issue_returns_exact_title_match(monkeypatch):
    fake = _install(
        monkeypatch,
        FakeGh(
            search_results=[
                _issue(40, "MKT-1010"),
                _issue(9, "MKT-101"),
            ]
        ),
    )
    issue = pq.find_issue("MKT-101")
    assert issue["number"] == 9
    search_call = fake.calls[0]
    assert search_call[:2] == ["issue", "list"]
    assert "MKT-101 in:title" in search_call


def test_find_issue_zero_matches_fails_loudly(monkeypatch):
    _install(monkeypatch, FakeGh(search_results=[_issue(40, "MKT-1010")]))
    with pytest.raises(SystemExit, match="no GitHub issue titled"):
        pq.find_issue("MKT-101")


def test_find_issue_multiple_exact_matches_fails_loudly(monkeypatch):
    _install(
        monkeypatch,
        FakeGh(search_results=[_issue(9, "MKT-101"), _issue(11, "MKT-101", name="dup")]),
    )
    with pytest.raises(SystemExit, match="multiple GitHub issues"):
        pq.find_issue("MKT-101")


def test_find_issue_rejects_malformed_ticket_id_without_calling_gh(monkeypatch):
    fake = _install(monkeypatch, FakeGh())
    with pytest.raises(SystemExit, match="invalid ticket id"):
        pq.find_issue("101")
    assert fake.calls == []


# ---------------------------------------------------------------------------
# --next selection
# ---------------------------------------------------------------------------


def test_select_next_picks_lowest_open_unblocked_issue():
    selection = pq.select_next(
        [
            _issue(5, "MKT-105"),
            _issue(3, "MKT-103", labels=["status: blocked"]),
            _issue(4, "MKT-104"),
        ]
    )
    assert selection["ready"] is True
    assert selection["resume"] is False
    assert selection["ticket"] == "MKT-104"
    assert selection["issue"] == 4
    assert selection["in_progress"] == []
    assert selection["blocked"] == ["MKT-103"]
    assert selection["candidate"]["ticket"] == "MKT-104"


def test_select_next_resumes_single_in_progress_and_reports_candidate():
    selection = pq.select_next(
        [
            _issue(2, "MKT-102", labels=["mkt", "status: in-progress"]),
            _issue(7, "MKT-107"),
        ]
    )
    assert selection["ready"] is True
    assert selection["resume"] is True
    assert selection["ticket"] == "MKT-102"
    assert selection["issue"] == 2
    assert selection["in_progress"] == ["MKT-102"]
    assert selection["candidate"] == {
        "ticket": "MKT-107",
        "issue": 7,
        "title": "MKT-107: slice",
    }


def test_select_next_all_blocked_is_not_ready():
    selection = pq.select_next([_issue(3, "MKT-103", labels=["status: blocked"])])
    assert selection["ready"] is False
    assert selection["ticket"] is None
    assert "blocked" in selection["reason"]


def test_select_next_multiple_in_progress_is_not_ready():
    selection = pq.select_next(
        [
            _issue(2, "MKT-102", labels=["status: in-progress"]),
            _issue(4, "MKT-104", labels=["status:in-progress"]),
        ]
    )
    assert selection["ready"] is False
    assert selection["error"] == "multiple tickets are in-progress"
    assert selection["in_progress"] == ["MKT-102", "MKT-104"]


def test_select_next_no_open_issues_reports_reason():
    selection = pq.select_next([])
    assert selection["ready"] is False
    assert selection["reason"] == "no open mkt issues on GitHub"
    assert selection["candidate"] is None


def test_main_next_json_exit_codes(monkeypatch, capsys):
    _install(monkeypatch, FakeGh(open_issues=[_issue(4, "MKT-104")]))
    assert pq.main(["--next", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ready"] is True
    assert payload["ticket"] == "MKT-104"

    _install(monkeypatch, FakeGh(open_issues=[]))
    assert pq.main(["--next", "--json"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ready"] is False
    assert payload["reason"]


def test_main_next_human_output(monkeypatch, capsys):
    _install(monkeypatch, FakeGh(open_issues=[_issue(4, "MKT-104")]))
    assert pq.main(["--next"]) == 0
    out = capsys.readouterr().out
    assert "next: MKT-104 #4" in out


# ---------------------------------------------------------------------------
# --start
# ---------------------------------------------------------------------------


def test_start_labels_assigns_and_comments_scope(monkeypatch):
    target = _issue(9, "MKT-101")
    fake = _install(
        monkeypatch, FakeGh(search_results=[target], open_issues=[target])
    )
    assert pq.command_start("MKT-101", "exact increment", force=False) == 0
    edits = fake.find("edit")
    assert len(edits) == 1
    assert "--add-label" in edits[0]
    assert "status: in-progress" in edits[0]
    assert "--add-assignee" in edits[0]
    assert "athrva98" in edits[0]
    comments = fake.find("comment")
    assert len(comments) == 1
    assert "Scope: exact increment" in comments[0][-1]
    assert fake.kinds().index("edit") < fake.kinds().index("comment")


def test_start_refuses_when_another_ticket_in_progress(monkeypatch):
    target = _issue(9, "MKT-101")
    busy = _issue(2, "MKT-102", labels=["status: in-progress"])
    fake = _install(
        monkeypatch,
        FakeGh(search_results=[target], open_issues=[target, busy]),
    )
    with pytest.raises(SystemExit, match="already in-progress"):
        pq.command_start("MKT-101", "scope", force=False)
    assert fake.find("edit") == []
    assert fake.find("comment") == []


def test_start_force_overrides_in_progress_refusal(monkeypatch):
    target = _issue(9, "MKT-101")
    busy = _issue(2, "MKT-102", labels=["status: in-progress"])
    _install(
        monkeypatch,
        FakeGh(search_results=[target], open_issues=[target, busy]),
    )
    assert pq.command_start("MKT-101", "scope", force=True) == 0


def test_start_same_ticket_already_in_progress_is_allowed(monkeypatch):
    target = _issue(9, "MKT-101", labels=["status: in-progress"])
    _install(
        monkeypatch,
        FakeGh(search_results=[target], open_issues=[target]),
    )
    assert pq.command_start("MKT-101", "second slice", force=False) == 0


def test_start_closed_issue_is_refused(monkeypatch):
    closed = _issue(9, "MKT-101", state="CLOSED")
    _install(monkeypatch, FakeGh(search_results=[closed], open_issues=[]))
    with pytest.raises(SystemExit, match="not open"):
        pq.command_start("MKT-101", "scope", force=False)


# ---------------------------------------------------------------------------
# --record / --complete / --block / --unblock
# ---------------------------------------------------------------------------


def test_record_comment_includes_only_given_fields(monkeypatch):
    fake = _install(monkeypatch, FakeGh(search_results=[_issue(9, "MKT-101")]))
    assert (
        pq.command_record("MKT-101", 12, None, "95.7 total / 100 patch", "landed")
        == 0
    )
    body = fake.find("comment")[0][-1]
    assert "- PR: #12" in body
    assert "- Coverage: 95.7 total / 100 patch" in body
    assert "- Note: landed" in body
    assert "Merge commit" not in body


def test_record_without_optional_args_still_comments(monkeypatch):
    fake = _install(monkeypatch, FakeGh(search_results=[_issue(9, "MKT-101")]))
    assert pq.command_record("MKT-101", None, None, None, "") == 0
    body = fake.find("comment")[0][-1]
    assert "Slice record for MKT-101" in body


def test_complete_comments_removes_label_then_closes(monkeypatch):
    open_issue = _issue(9, "MKT-101", labels=["mkt", "status: in-progress"])
    fake = _install(monkeypatch, FakeGh(search_results=[open_issue]))
    assert pq.command_complete("MKT-101", "all acceptance criteria met") == 0
    mutating = [kind for kind in fake.kinds() if kind in {"comment", "edit", "close"}]
    assert mutating == ["comment", "edit", "close"]
    edit = fake.find("edit")[0]
    assert "--remove-label" in edit
    assert "status: in-progress" in edit
    assert "all acceptance criteria met" in fake.find("comment")[0][-1]


def test_complete_already_closed_issue_skips_close_call(monkeypatch):
    closed = _issue(
        9, "MKT-101", labels=["status: in-progress"], state="CLOSED"
    )
    fake = _install(monkeypatch, FakeGh(search_results=[closed]))
    assert pq.command_complete("MKT-101", "") == 0
    assert fake.find("close") == []


def test_block_adds_blocked_label_and_drops_in_progress(monkeypatch):
    current = _issue(9, "MKT-101", labels=["status: in-progress"])
    fake = _install(monkeypatch, FakeGh(search_results=[current]))
    assert pq.command_block("MKT-101", "waiting on upstream") == 0
    edit = fake.find("edit")[0]
    assert "--add-label" in edit
    assert "status: blocked" in edit
    assert "--remove-label" in edit
    assert "status: in-progress" in edit
    assert "waiting on upstream" in fake.find("comment")[0][-1]


def test_unblock_removes_blocked_label(monkeypatch):
    current = _issue(9, "MKT-101", labels=["status: blocked"])
    fake = _install(monkeypatch, FakeGh(search_results=[current]))
    assert pq.command_unblock("MKT-101") == 0
    edit = fake.find("edit")[0]
    assert "--remove-label" in edit
    assert "status: blocked" in edit


# ---------------------------------------------------------------------------
# Listing and failure modes
# ---------------------------------------------------------------------------


def test_list_groups_open_issues_by_status(monkeypatch, capsys):
    _install(
        monkeypatch,
        FakeGh(
            open_issues=[
                _issue(2, "MKT-102", labels=["status: in-progress"]),
                _issue(3, "MKT-103", labels=["status: blocked"]),
                _issue(4, "MKT-104"),
            ]
        ),
    )
    assert pq.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "in-progress (1):" in out
    assert "blocked (1):" in out
    assert "ready (1):" in out
    assert "MKT-104 #4" in out


def test_status_counts_groups(monkeypatch, capsys):
    _install(
        monkeypatch,
        FakeGh(open_issues=[_issue(4, "MKT-104"), _issue(5, "MKT-105")]),
    )
    assert pq.main(["--status"]) == 0
    out = capsys.readouterr().out
    assert "open mkt issues: 2" in out
    assert "ready=2" in out


def test_init_is_removed_with_pointed_message(capsys):
    assert pq.command_init() == 2
    assert "removed" in capsys.readouterr().err


def test_missing_gh_fails_loudly(monkeypatch):
    monkeypatch.setattr(pq.shutil, "which", lambda _name: None)
    with pytest.raises(SystemExit, match="not found on PATH"):
        pq._run_gh(["issue", "list"])


def test_gh_nonzero_exit_surfaces_gh_stderr(monkeypatch):
    monkeypatch.setattr(pq.shutil, "which", lambda _name: "gh")
    monkeypatch.setattr(
        pq.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(
            returncode=4, stdout="", stderr="gh: authentication required"
        ),
    )
    with pytest.raises(SystemExit, match="authentication required"):
        pq._run_gh(["issue", "list"])
