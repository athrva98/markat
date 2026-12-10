# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""The precision-lock protection contract shared by planning and rewriting.

``protected_module_patterns`` names the safety-critical modules and
``protected_allowed_schemes`` the only schemes they may take. The lock is
matched on the module's path (case-insensitive substring), which is why every
pass that renames or merges modules must consult this same predicate BEFORE it
generates a new name: a fused module's generated name matches no pattern, so
merging a protected module into it silently drops the lock (MKT-230).

This module imports no project modules: both the planner (``markat.quantization.planner``)
and the horizontal-fusion pass (``markat.passes.fusion``) depend on it, so a
single predicate — not two drifting copies — decides what the lock protects.
"""

from __future__ import annotations

from typing import Sequence


def is_protected_module(name: str, patterns: Sequence[str]) -> bool:
    """True when `name` matches any protection pattern (case-insensitive substring)."""
    lname = name.lower()
    return any(pat.lower() in lname for pat in patterns)
