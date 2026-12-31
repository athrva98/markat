# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests ensuring GitHub Actions workflow YAML files parse cleanly."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"


def _load_workflow_yaml(text: str) -> dict[str, Any]:
    data = yaml.safe_load(text)
    assert isinstance(data, dict) and data, "workflow YAML must parse to a non-empty mapping"
    jobs = data.get("jobs")
    assert isinstance(jobs, dict) and jobs, "workflow YAML must define a non-empty 'jobs' mapping"
    return data


def test_all_github_workflows_parse_as_valid_yaml() -> None:
    workflow_files = sorted(
        [*WORKFLOWS_DIR.glob("*.yml"), *WORKFLOWS_DIR.glob("*.yaml")]
    )
    names = {path.name for path in workflow_files}
    assert workflow_files, f"no workflow files found in {WORKFLOWS_DIR}"
    assert {"ci.yml", "release-notes.yml"}.issubset(names)

    for path in workflow_files:
        data = _load_workflow_yaml(path.read_text(encoding="utf-8"))
        for job_id, job in data["jobs"].items():
            assert isinstance(job, dict), f"{path.name}: job {job_id!r} must be a mapping"
            if "uses" in job:
                assert isinstance(job["uses"], str) and job["uses"].strip()
            else:
                assert job.get("runs-on"), f"{path.name}: job {job_id!r} missing runs-on"
                steps = job.get("steps")
                assert isinstance(steps, list) and steps, (
                    f"{path.name}: job {job_id!r} must define non-empty steps"
                )


def test_release_notes_workflow_heredoc_structure() -> None:
    workflow_path = WORKFLOWS_DIR / "release-notes.yml"
    data = _load_workflow_yaml(workflow_path.read_text(encoding="utf-8"))
    assemble_job = data["jobs"]["assemble"]
    target_steps = [
        step
        for step in assemble_job["steps"]
        if isinstance(step, dict) and step.get("name") == "Commit and push or open PR"
    ]
    assert len(target_steps) == 1
    run_script = target_steps[0]["run"]
    assert isinstance(run_script, str)

    heredoc_start = run_script.find("cat <<'EOF' > /tmp/pr_body.md")
    assert heredoc_start != -1, "expected heredoc opening for /tmp/pr_body.md"
    body_marker = run_script.find("\n## Change Summary\n", heredoc_start)
    assert body_marker != -1, "heredoc body must start at column 0 after YAML unindentation"
    heredoc_end = run_script.find("\nEOF\n", body_marker)
    assert heredoc_end != -1, "heredoc terminator EOF must appear at column 0"
    gh_create = run_script.find("gh pr create", heredoc_end)
    assert gh_create != -1, "expected gh pr create command after heredoc terminator"


def test_unindented_heredoc_workflow_fails_yaml_parse() -> None:
    broken_workflow = (
        "name: Broken\n"
        "on: [push]\n"
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - name: Open PR\n"
        "        run: |\n"
        "          cat <<'EOF' > /tmp/pr_body.md\n"
        "## Change Summary\n"
        "- broken\n"
        "EOF\n"
        "          echo done\n"
    )
    with pytest.raises(yaml.YAMLError):
        _load_workflow_yaml(broken_workflow)


def test_ci_policy_job_passes_github_token_and_repository() -> None:
    workflow_path = WORKFLOWS_DIR / "ci.yml"
    data = _load_workflow_yaml(workflow_path.read_text(encoding="utf-8"))
    policy_job = data["jobs"]["policy"]
    target_steps = [
        step
        for step in policy_job["steps"]
        if isinstance(step, dict)
        and step.get("name") == "Check repository policy (trusted base-ref script on PRs)"
    ]
    assert len(target_steps) == 1
    env = target_steps[0].get("env")
    assert isinstance(env, dict)
    assert env.get("GITHUB_TOKEN") == "${{ secrets.GITHUB_TOKEN }}"
    assert env.get("GITHUB_REPOSITORY") == "${{ github.repository }}"
