# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Compilation diagnostics: node provenance lineage and automatic fault bisection.

The concrete helpers live in :mod:`markat.diagnostics.provenance` and
:mod:`markat.diagnostics.bisect`. They are intentionally not re-exported here:
``provenance`` is imported by the pass pipeline, while ``bisect`` imports the
pipeline back, so eager re-exports would create an import cycle.
"""
