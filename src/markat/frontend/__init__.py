# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Frontend ingestion and symbolic metadata propagation."""

from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import propagate_metadata

__all__ = ["ingest_model", "propagate_metadata"]
