"""Diagnostic MLAS U8S8 dispatch probe classifies the host and caches."""

from __future__ import annotations

import _ort_host_probe as probe


def test_probe_classifies_the_host_and_caches() -> None:
    assert probe._mlas_quality_class() in ("vnni_int32", "avx2_vpmaddubsw")
    # Cached: repeated calls must not re-run the ORT probe session.
    assert probe._mlas_quality_class() is probe._mlas_quality_class()
    desc = probe.describe_host()
    assert "mlas_dispatch=" in desc and "probe_sqnr_db=" in desc
