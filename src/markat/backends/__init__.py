# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Target hardware and Execution Provider (EP) profiles for backend-aware simplification."""

from markat.backends.probe import EpProbeResult, clear_ep_probe_cache, probe_ep_capabilities
from markat.backends.profiles import (
    QDQDialect,
    TargetBackendProfile,
    list_builtin_target_yamls,
    load_target_capability_yaml,
    resolve_profile,
)

__all__ = [
    "EpProbeResult",
    "QDQDialect",
    "TargetBackendProfile",
    "clear_ep_probe_cache",
    "list_builtin_target_yamls",
    "load_target_capability_yaml",
    "probe_ep_capabilities",
    "resolve_profile",
]
