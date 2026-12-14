#!/usr/bin/env python3
"""GitHub-backed ticket queue for the Markat plan.

Tickets are GitHub issues titled ``MKT-<nnnn>: <name>`` carrying the
``mkt`` label. This script keeps no local state file: every command
reads and writes GitHub through the ``gh`` CLI, and fails loudly with
``gh``'s own stderr when ``gh`` is missing or unauthenticated.

Status is carried by labels: ``status: in-progress`` marks the single
active ticket and ``status: blocked`` parks a ticket. Issue numbers
are creation order, so the lowest-numbered open issue is next.

Commands::

    python scripts/plan_queue.py --next [--json]
    python scripts/plan_queue.py --list [--json]
    python scripts/plan_queue.py --status
    python scripts/plan_queue.py --start MKT-101 --scope "..." [--force]
    python scripts/plan_queue.py --record MKT-101 --pr 12 --merge <sha> --coverage "95.7 total / 100 patch" --note "..."
    python scripts/plan_queue.py --complete MKT-101 --note "..."
    python scripts/plan_queue.py --block MKT-101 --reason "..."
    python scripts/plan_queue.py --unblock MKT-101
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ISSUE_FIELDS = "number,title,state,labels,assignees"
ASSIGNEE = "athrva98"
IN_PROGRESS_LABEL = "status: in-progress"
BLOCKED_LABEL = "status: blocked"
# Historical no-space spellings seen in the wild; treated as the same status.
IN_PROGRESS_LABELS = frozenset({IN_PROGRESS_LABEL, "status:in-progress"})
BLOCKED_LABELS = frozenset({BLOCKED_LABEL, "status:blocked"})

TICKET_ID_RE = re.compile(r"^MKT-\d+$")
TITLE_RE = re.compile(r"^(MKT-\d+):\s*(.*)$")


# ---------------------------------------------------------------------------
# gh boundary: every GitHub access goes through here so a missing or
# unauthenticated CLI fails loudly with gh's own stderr, never silently.
# ---------------------------------------------------------------------------


def _run_gh(args: list[str]) -> str:
    gh = shutil.which("gh")
    if gh is None:
        raise SystemExit(
            "error: GitHub CLI (`gh`) not found on PATH; install it and run "
            "`gh auth login` (plan_queue.py keeps no local state to fall back to)"
        )
    try:
        result = subprocess.run(
            [gh, *args], capture_output=True, text=True, check=False
        )
    except OSError as exc:
        raise SystemExit(f"error: failed to run `gh {args[0]}`: {exc}") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise SystemExit(
            f"error: `{' '.join(args[:3])}` failed (exit {result.returncode}):\n"
            f"{detail or 'no output from gh'}"
        )
    return result.stdout


def _gh_json(args: list[str]) -> object:
    stdout = _run_gh(args)
    try:
        return json.loads(stdout)
    except ValueError as exc:
        raise SystemExit(
            f"error: `{' '.join(args[:3])}` returned non-JSON output: {stdout[:200]!r}"
        ) from exc


def _label_names(issue: dict) -> list[str]:
    return [label.get("name", "") for label in issue.get("labels") or []]


def _ticket_id_of(issue: dict) -> str | None:
    match = TITLE_RE.match(issue.get("title") or "")
    return match.group(1) if match else None


def _ref(issue: dict) -> dict:
    return {
        "ticket": _ticket_id_of(issue),
        "issue": issue.get("number"),
        "title": issue.get("title", ""),
        "state": issue.get("state", ""),
        "labels": _label_names(issue),
        "assignees": [
            person.get("login", "") for person in issue.get("assignees") or []
        ],
    }


def _display_id(issue: dict) -> str:
    ticket = _ticket_id_of(issue)
    return ticket if ticket else f"#{issue.get('number')}"


def _has_label(issue: dict, names: frozenset[str]) -> bool:
    return not names.isdisjoint(_label_names(issue))


def _is_in_progress(issue: dict) -> bool:
    return _has_label(issue, IN_PROGRESS_LABELS)


def _is_blocked(issue: dict) -> bool:
    return _has_label(issue, BLOCKED_LABELS)


# ---------------------------------------------------------------------------
# Issue lookup
# ---------------------------------------------------------------------------


def find_issue(ticket_id: str) -> dict:
    """Return the unique ``mkt`` issue titled ``<ticket_id>: ...``."""
    if not TICKET_ID_RE.match(ticket_id):
        raise SystemExit(
            f"error: invalid ticket id {ticket_id!r}; expected MKT-<nnnn>"
        )
    found = _gh_json(
        [
            "issue",
            "list",
            "--label",
            "mkt",
            "--state",
            "all",
            "--search",
            f"{ticket_id} in:title",
            "--limit",
            "5",
            "--json",
            ISSUE_FIELDS,
        ]
    )
    if not isinstance(found, list):
        raise SystemExit(f"error: unexpected `gh` output while finding {ticket_id}")
    exact = [
        issue
        for issue in found
        if (issue.get("title") or "").startswith(f"{ticket_id}:")
    ]
    if not exact:
        raise SystemExit(
            f"error: no GitHub issue titled '{ticket_id}: ...' found "
            f"(search matched {[i.get('number') for i in found] or 'nothing'})"
        )
    if len(exact) > 1:
        numbers = ", ".join(f"#{i.get('number')}" for i in exact)
        raise SystemExit(
            f"error: multiple GitHub issues titled '{ticket_id}: ...': {numbers}"
        )
    return exact[0]


def _open_mkt_issues() -> list[dict]:
    found = _gh_json(
        [
            "issue",
            "list",
            "--label",
            "mkt",
            "--state",
            "open",
            "--limit",
            "1000",
            "--json",
            ISSUE_FIELDS,
        ]
    )
    if not isinstance(found, list):
        raise SystemExit("error: unexpected `gh` output while listing mkt issues")
    return sorted(found, key=lambda issue: issue.get("number") or 0)


def _comment(issue: dict, body: str) -> None:
    _run_gh(["issue", "comment", str(issue["number"]), "--body", body])


def _edit_issue(issue: dict, *flags: str) -> None:
    _run_gh(["issue", "edit", str(issue["number"]), *flags])


def _remove_status_labels(issue: dict, names: frozenset[str]) -> list[str]:
    """Remove only the status labels the issue actually carries."""
    flags: list[str] = []
    for name in _label_names(issue):
        if name in names:
            flags += ["--remove-label", name]
    return flags


# ---------------------------------------------------------------------------
# Selection (`--next`): resume the in-progress ticket when there is one,
# otherwise the lowest-numbered open issue that is neither blocked nor
# in-progress. The startable candidate is reported either way.
# ---------------------------------------------------------------------------


def select_next(issues: list[dict]) -> dict:
    issues = sorted(issues, key=lambda issue: issue.get("number") or 0)
    in_progress = [issue for issue in issues if _is_in_progress(issue)]
    blocked = [
        issue
        for issue in issues
        if _is_blocked(issue) and not _is_in_progress(issue)
    ]
    candidate = next(
        (
            issue
            for issue in issues
            if not _is_blocked(issue) and not _is_in_progress(issue)
        ),
        None,
    )
    payload: dict = {
        "ready": False,
        "resume": False,
        "ticket": None,
        "issue": None,
        "title": None,
        "in_progress": [_display_id(i) for i in in_progress],
        "blocked": [_display_id(i) for i in blocked],
        "candidate": (
            {
                "ticket": _ticket_id_of(candidate),
                "issue": candidate.get("number"),
                "title": candidate.get("title", ""),
            }
            if candidate is not None
            else None
        ),
    }
    if len(in_progress) > 1:
        payload["error"] = "multiple tickets are in-progress"
        return payload
    if in_progress:
        chosen = in_progress[0]
        payload.update(
            ready=True,
            resume=True,
            ticket=_ticket_id_of(chosen),
            issue=chosen.get("number"),
            title=chosen.get("title", ""),
        )
        return payload
    if candidate is not None:
        payload.update(
            ready=True,
            ticket=_ticket_id_of(candidate),
            issue=candidate.get("number"),
            title=candidate.get("title", ""),
        )
        return payload
    if not issues:
        payload["reason"] = "no open mkt issues on GitHub"
    elif blocked:
        payload["reason"] = "all open mkt issues are blocked"
    else:
        payload["reason"] = "no unblocked open mkt issue"
    return payload


def command_next(as_json: bool) -> int:
    selection = select_next(_open_mkt_issues())
    if as_json:
        print(json.dumps(selection, indent=2, ensure_ascii=False))
        return 0 if selection.get("ready") else 2
    if not selection.get("ready"):
        print(selection.get("error") or selection.get("reason") or "no ready ticket")
        return 2
    state = "resuming" if selection["resume"] else "next"
    print(f"{state}: {selection['ticket']} #{selection['issue']} {selection['title']}")
    if selection["in_progress"]:
        print(f"in-progress: {', '.join(selection['in_progress'])}")
    candidate = selection.get("candidate")
    if selection["resume"] and candidate is not None:
        print(f"next candidate: {candidate['ticket']} #{candidate['issue']} {candidate['title']}")
    return 0


# ---------------------------------------------------------------------------
# Mutating commands
# ---------------------------------------------------------------------------


def command_start(ticket_id: str, scope: str, force: bool) -> int:
    issue = find_issue(ticket_id)
    if (issue.get("state") or "").upper() != "OPEN":
        raise SystemExit(
            f"error: cannot start {ticket_id}: issue #{issue['number']} is "
            f"{issue.get('state', 'unknown')}, not open"
        )
    busy = [
        other
        for other in _open_mkt_issues()
        if _is_in_progress(other) and other.get("number") != issue.get("number")
    ]
    if busy and not force:
        listing = ", ".join(
            f"{_display_id(o)} (#{o.get('number')})" for o in busy
        )
        raise SystemExit(
            f"error: another ticket is already in-progress: {listing}; "
            "pass --force to start anyway"
        )
    _edit_issue(
        issue,
        "--add-label",
        IN_PROGRESS_LABEL,
        "--add-assignee",
        ASSIGNEE,
    )
    body = f"Started {ticket_id} (#{issue['number']})."
    if scope:
        body += f"\n\nScope: {scope}"
    _comment(issue, body)
    print(f"started {ticket_id} #{issue['number']}")
    return 0


def command_record(
    ticket_id: str,
    pr: int | None,
    merge: str | None,
    coverage: str | None,
    note: str,
) -> int:
    issue = find_issue(ticket_id)
    lines = [f"Slice record for {ticket_id} (#{issue['number']})."]
    if pr is not None:
        lines.append(f"- PR: #{pr}")
    if merge:
        lines.append(f"- Merge commit: {merge}")
    if coverage:
        lines.append(f"- Coverage: {coverage}")
    if note:
        lines.append(f"- Note: {note}")
    _comment(issue, "\n".join(lines))
    print(f"recorded slice for {ticket_id} #{issue['number']}")
    return 0


def command_complete(ticket_id: str, note: str) -> int:
    issue = find_issue(ticket_id)
    body = f"Completed {ticket_id} (#{issue['number']})."
    if note:
        body += f"\n\n{note}"
    _comment(issue, body)
    remove_flags = _remove_status_labels(issue, IN_PROGRESS_LABELS)
    if remove_flags:
        _edit_issue(issue, *remove_flags)
    if (issue.get("state") or "").upper() != "CLOSED":
        _run_gh(["issue", "close", str(issue["number"])])
    print(f"completed {ticket_id} #{issue['number']}")
    return 0


def command_block(ticket_id: str, reason: str) -> int:
    issue = find_issue(ticket_id)
    flags = ["--add-label", BLOCKED_LABEL]
    flags += _remove_status_labels(issue, IN_PROGRESS_LABELS)
    _edit_issue(issue, *flags)
    _comment(issue, f"Blocked {ticket_id} (#{issue['number']}): {reason}")
    print(f"blocked {ticket_id} #{issue['number']}: {reason}")
    return 0


def command_unblock(ticket_id: str) -> int:
    issue = find_issue(ticket_id)
    remove_flags = _remove_status_labels(issue, BLOCKED_LABELS)
    if remove_flags:
        _edit_issue(issue, *remove_flags)
    _comment(issue, f"Unblocked {ticket_id} (#{issue['number']}).")
    print(f"unblocked {ticket_id} #{issue['number']}")
    return 0


# ---------------------------------------------------------------------------
# Listing (`--list` / `--status`)
# ---------------------------------------------------------------------------


def group_issues(issues: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {"in-progress": [], "blocked": [], "ready": []}
    for issue in issues:
        if _is_in_progress(issue):
            groups["in-progress"].append(_ref(issue))
        elif _is_blocked(issue):
            groups["blocked"].append(_ref(issue))
        else:
            groups["ready"].append(_ref(issue))
    return groups


def command_list(as_json: bool) -> int:
    groups = group_issues(_open_mkt_issues())
    if as_json:
        print(json.dumps(groups, indent=2, ensure_ascii=False))
        return 0
    for name in ("in-progress", "blocked", "ready"):
        entries = groups[name]
        print(f"{name} ({len(entries)}):")
        for entry in entries:
            print(f"  {entry['ticket'] or '?'} #{entry['issue']} {entry['title']}")
    return 0


def command_status() -> int:
    groups = group_issues(_open_mkt_issues())
    total = sum(len(entries) for entries in groups.values())
    print(f"open mkt issues: {total}")
    print(
        " ".join(f"{name}={len(groups[name])}" for name in sorted(groups))
    )
    for name in ("in-progress", "blocked"):
        for entry in groups[name]:
            print(f"{name}: {entry['ticket'] or '?'} #{entry['issue']} {entry['title']}")
    return 0


def command_init() -> int:
    print(
        "error: --init was removed: tickets live in GitHub issues "
        "(label `mkt`, titled `MKT-<nnnn>: <name>`); there is no local "
        "queue to initialize. Use --list or --next.",
        file=sys.stderr,
    )
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "GitHub-backed Markat plan queue (issues labelled `mkt`, "
            "titled `MKT-<nnnn>: <name>`; no local state file)."
        ),
        epilog=(
            "examples: --next --json | --start MKT-101 --scope \"...\" | "
            "--record MKT-101 --pr 12 --coverage \"95.7 total / 100 patch\" "
            "| --complete MKT-101 --note \"...\" | --list"
        ),
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--init", action="store_true", help="removed; see --list")
    group.add_argument("--next", action="store_true", help="show the next (or resumable) ticket")
    group.add_argument("--start", metavar="TICKET", help="label ticket in-progress, assign, comment scope")
    group.add_argument("--record", metavar="TICKET", help="comment a slice record (PR/merge/coverage/note)")
    group.add_argument("--complete", metavar="TICKET", help="comment, drop in-progress label, close ticket")
    group.add_argument("--block", metavar="TICKET", help="label ticket blocked (comment --reason)")
    group.add_argument("--unblock", metavar="TICKET", help="remove the blocked label")
    group.add_argument("--status", action="store_true", help="count open mkt issues by status")
    group.add_argument("--list", action="store_true", help="list open mkt issues grouped by status")
    parser.add_argument("--scope", default="")
    parser.add_argument("--force", action="store_true", help="--start even if another ticket is in-progress")
    parser.add_argument("--pr", type=int)
    parser.add_argument("--merge")
    parser.add_argument("--coverage")
    parser.add_argument("--note", default="")
    parser.add_argument("--reason", default="")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.init:
        return command_init()
    if args.next:
        return command_next(args.json)
    if args.start:
        return command_start(args.start, args.scope, args.force)
    if args.record:
        return command_record(args.record, args.pr, args.merge, args.coverage, args.note)
    if args.complete:
        return command_complete(args.complete, args.note)
    if args.block:
        return command_block(args.block, args.reason or "blocked")
    if args.unblock:
        return command_unblock(args.unblock)
    if args.list:
        return command_list(args.json)
    return command_status()


if __name__ == "__main__":
    raise SystemExit(main())
