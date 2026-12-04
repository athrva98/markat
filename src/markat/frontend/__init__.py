"""Frontend ingestion and symbolic metadata propagation."""

from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import propagate_metadata

__all__ = ["ingest_model", "propagate_metadata"]
