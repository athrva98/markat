# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Markat optimization corpus: pinned model/graph expectations as gating tests.

The package exposes three pieces:

- :mod:`corpus.builders` — model builders and the ``CORPUS`` registry;
- :mod:`corpus.manifests` — the pinned per-model expectation manifests;
- :mod:`corpus.runner` — the measurement/checking machinery.
"""

from __future__ import annotations

from corpus.builders import CORPUS, CorpusEntry
from corpus.manifests import MANIFESTS, Manifest
from corpus.runner import Measurement, check_manifest, measurement_provenance

__all__ = [
    "CORPUS",
    "CorpusEntry",
    "MANIFESTS",
    "Manifest",
    "Measurement",
    "check_manifest",
    "measurement_provenance",
]
