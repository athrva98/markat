"""Smoke tests for the command-line entry points."""

from __future__ import annotations

import sys

import pytest

from markat.cli import main


def test_cli_transformer_demo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["markat", "--demo", "--seq-len", "48"])
    main()


def test_cli_robotics_demo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["markat", "--demo-robotics", "--steps", "2"])
    main()
