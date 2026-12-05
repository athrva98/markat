# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Target hardware and Execution Provider (EP) profiles for backend-aware simplification."""

from markat.backends.profiles import QDQDialect, TargetBackendProfile, resolve_profile

__all__ = ["QDQDialect", "TargetBackendProfile", "resolve_profile"]
