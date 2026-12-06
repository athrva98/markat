"""The MLAS kernel probe classifies the host and qualifies the parity floors."""

from __future__ import annotations

import _ort_host_probe as probe


def test_probe_classifies_the_host_and_caches() -> None:
    assert probe._mlas_quality_class() in ("high", "drift")
    # Cached: repeated calls must not re-run the ORT probe session.
    assert probe._mlas_quality_class() is probe._mlas_quality_class()


def test_floors_follow_the_measured_class() -> None:
    strict, relaxed = 45.0, 20.0
    expected = strict if probe._mlas_quality_class() == "high" else relaxed
    assert probe.ort_sqnr_floor(strict, relaxed) == expected
    assert probe.ort_cosine_floor(0.99, 0.97) == (
        0.99 if probe._mlas_quality_class() == "high" else 0.97
    )
