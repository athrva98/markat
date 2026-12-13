"""MKT-1374: exporter ORT fidelity must certify *every* output.

``export_onnx``'s ORT verification historically compared only
``ort_outs[0]`` against the primary (first) torch output tensor. A
multi-output export (e.g. a hoisted scene encoder emitting 108 cache
tensors) whose second-or-later output diverged in ONNX Runtime was
therefore certified with a perfect score while the corrupt output
shipped unchecked -- the same blindness class MKT-1370 fixed in the
profiler, here in the exporter verifier.

The fix reuses :class:`FidelityMetrics` per output and reports the
per-field worst aggregate as ``ort_fidelity`` (unchanged for a single
output), plus per-output entries, the worst-output index, and recorded
structural mismatches on ``ONNXExportReport``.
"""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn

from markat.exporter.onnx_export import (
    ONNXExportReport,
    _extract_output_tensors,
    _ort_all_output_fidelity,
    _ort_step_velocity,
    export_onnx,
)
from markat.report import FidelityMetrics


class _ThreeOutputs(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * 2.0, x * 3.0 + 1.0, torch.relu(x) * -1.0


class _SingleOutput(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * 2.0 + 1.0


def _example() -> torch.Tensor:
    return torch.arange(12, dtype=torch.float32).reshape(1, 3, 4) / 4 - 1.0


# --- torch output extraction (alignment with graph-output order) ----------


def test_extract_output_tensors_depth_first_and_skips_non_tensors() -> None:
    t1 = torch.randn(2, 3)
    t2 = torch.randn(2, 4)
    assert _extract_output_tensors(t1) == [t1]
    assert _extract_output_tensors((None, 42, t1, (t2,))) == [t1, t2]
    assert _extract_output_tensors([t1, [t2]]) == [t1, t2]
    assert _extract_output_tensors({"a": t1, "b": {"c": t2}}) == [t1, t2]
    assert _extract_output_tensors((None, 42, "tag")) == []
    assert _extract_output_tensors(None) == []


# --- all-output fidelity helper: happy / corrupt / boundary paths ---------


def test_all_output_fidelity_happy_multioutput() -> None:
    pt = [torch.ones(2, 3), torch.arange(8, dtype=torch.float32).reshape(2, 4)]
    ort_outs = [pt[0].numpy().copy(), pt[1].numpy().copy()]
    agg, per_output, worst, mismatches = _ort_all_output_fidelity(pt, ort_outs)
    assert mismatches == ()
    assert len(per_output) == 2
    assert agg is not None
    for entry in per_output:
        assert entry.sqnr_db == 120.0
        assert entry.max_abs_error == 0.0
        assert entry.cosine_similarity == pytest.approx(1.0)
    # Aggregate is the per-field worst; ties resolve to the first output.
    assert agg.sqnr_db == 120.0
    assert agg.max_abs_error == 0.0
    assert worst == 0


def test_all_output_fidelity_corrupted_later_output_fails() -> None:
    pt = [torch.ones(3, 4), torch.ones(3, 4) * 2.0, torch.ones(3, 4) * 3.0]
    ort_outs = [
        pt[0].numpy().copy(),
        pt[1].numpy().copy() + 100.0,  # output 1 diverges; 0 and 2 match
        pt[2].numpy().copy(),
    ]
    agg, per_output, worst, mismatches = _ort_all_output_fidelity(pt, ort_outs)
    assert mismatches == ()
    assert per_output[0].sqnr_db == 120.0
    assert per_output[2].sqnr_db == 120.0
    assert per_output[1].max_abs_error == pytest.approx(100.0)
    assert agg is not None
    # The aggregate must fail, not dilute the corruption against output 0.
    assert agg.sqnr_db == per_output[1].sqnr_db
    assert agg.sqnr_db < 0.0
    assert agg.relative_l2_error == per_output[1].relative_l2_error
    assert agg.max_abs_error == pytest.approx(100.0)
    assert worst == 1


def test_all_output_fidelity_small_output_corruption_not_diluted() -> None:
    # A huge, perfectly-matching first output dominating a concatenated
    # energy budget must not hide a destroyed small later output.
    pt = [torch.full((4, 4), 1e6), torch.ones(4)]
    ort_outs = [pt[0].numpy().copy(), np.zeros(4, dtype=np.float32)]
    agg, per_output, worst, mismatches = _ort_all_output_fidelity(pt, ort_outs)
    assert mismatches == ()
    assert per_output[0].sqnr_db == 120.0
    assert per_output[1].sqnr_db == pytest.approx(0.0)
    assert per_output[1].cosine_similarity == 0.0
    assert agg is not None
    assert agg.sqnr_db == pytest.approx(0.0)
    assert worst == 1


def test_all_output_fidelity_single_output_byte_identical() -> None:
    pt_t = torch.randn(5, 7)
    ort_t = pt_t * 1.001
    agg, per_output, worst, mismatches = _ort_all_output_fidelity(
        [pt_t], [ort_t.numpy()]
    )
    expected = FidelityMetrics.compute(pt_t, ort_t)
    assert agg == expected
    assert per_output == (expected,)
    assert worst == 0
    assert mismatches == ()


def test_all_output_fidelity_accepts_torch_tensor_ort_outputs() -> None:
    pt = [torch.ones(2), torch.full((2,), 3.0)]
    ort_outs = [torch.ones(2), torch.full((2,), 3.0)]  # already tensors
    agg, per_output, worst, mismatches = _ort_all_output_fidelity(pt, ort_outs)
    assert mismatches == ()
    assert agg is not None and agg.sqnr_db == 120.0
    assert len(per_output) == 2
    assert worst == 0


def test_all_output_fidelity_empty_tensor_output() -> None:
    pt = [torch.empty(0), torch.ones(2)]
    ort_outs = [np.empty(0, dtype=np.float32), np.ones(2, dtype=np.float32)]
    agg, per_output, worst, mismatches = _ort_all_output_fidelity(pt, ort_outs)
    assert mismatches == ()
    assert agg is not None and agg.sqnr_db == 120.0
    assert per_output[0].max_abs_error == 0.0
    assert worst == 0


def test_all_output_fidelity_zero_outputs_both_sides() -> None:
    agg, per_output, worst, mismatches = _ort_all_output_fidelity([], [])
    assert agg is None
    assert per_output == ()
    assert worst is None
    assert mismatches == ()


def test_all_output_fidelity_count_mismatch_more_ort_outputs() -> None:
    pt = [torch.ones(2)]
    ort_outs = [np.ones(2, dtype=np.float32), np.ones(2, dtype=np.float32)]
    agg, per_output, worst, mismatches = _ort_all_output_fidelity(pt, ort_outs)
    assert len(mismatches) == 1
    assert "output count mismatch" in mismatches[0]
    assert "torch produced 1" in mismatches[0]
    assert "ORT returned 2" in mismatches[0]
    assert len(per_output) == 2
    assert per_output[0].sqnr_db == 120.0
    sentinel = per_output[1]
    assert sentinel.sqnr_db == float("-inf")
    assert sentinel.relative_l2_error == float("inf")
    assert sentinel.cosine_similarity == 0.0
    assert agg == sentinel
    assert worst == 1


def test_all_output_fidelity_count_mismatch_fewer_ort_outputs() -> None:
    pt = [torch.ones(2), torch.ones(2)]
    ort_outs = [np.ones(2, dtype=np.float32)]
    agg, per_output, worst, mismatches = _ort_all_output_fidelity(pt, ort_outs)
    assert len(mismatches) == 1
    assert "torch produced 2" in mismatches[0]
    assert "ORT returned 1" in mismatches[0]
    assert len(per_output) == 2
    assert per_output[1].sqnr_db == float("-inf")
    assert agg is not None and agg.sqnr_db == float("-inf")
    assert worst == 1


def test_all_output_fidelity_zero_torch_outputs_with_ort_output() -> None:
    agg, per_output, worst, mismatches = _ort_all_output_fidelity(
        [], [np.ones(2, dtype=np.float32)]
    )
    assert len(mismatches) == 1
    assert "torch produced 0" in mismatches[0]
    assert len(per_output) == 1
    assert per_output[0].sqnr_db == float("-inf")
    assert agg is not None and agg.max_abs_error == float("inf")
    assert worst == 0


def test_all_output_fidelity_shape_mismatch_same_numel() -> None:
    # Same element count, different shape: a flattened comparison would
    # pass silently; certification must record the shape mismatch.
    pt = [torch.arange(6, dtype=torch.float32).reshape(2, 3)]
    ort_outs = [np.arange(6, dtype=np.float32).reshape(3, 2)]
    agg, per_output, worst, mismatches = _ort_all_output_fidelity(pt, ort_outs)
    assert len(mismatches) == 1
    assert "output 0: shape mismatch" in mismatches[0]
    assert "(2, 3)" in mismatches[0] and "(3, 2)" in mismatches[0]
    assert per_output[0].sqnr_db == float("-inf")
    assert agg is not None and agg.sqnr_db == float("-inf")
    assert worst == 0


def test_all_output_fidelity_dtype_promotion_is_not_a_mismatch() -> None:
    # torch float64 / int64 vs ORT float32 with equal values: comparison
    # casts to float (FidelityMetrics.compute), so equal values certify.
    pt = [
        torch.arange(6, dtype=torch.float64).reshape(2, 3),
        torch.arange(4, dtype=torch.int64),
    ]
    ort_outs = [
        np.arange(6, dtype=np.float32).reshape(2, 3),
        np.arange(4, dtype=np.float32),
    ]
    agg, per_output, worst, mismatches = _ort_all_output_fidelity(pt, ort_outs)
    assert mismatches == ()
    assert agg is not None and agg.sqnr_db == 120.0
    assert len(per_output) == 2
    assert worst == 0


def test_all_output_fidelity_unconvertible_dtype_recorded() -> None:
    pt = [torch.ones(2), torch.ones(1)]
    ort_outs = [np.array(["x", "y"]), np.ones(1, dtype=np.float32)]
    agg, per_output, worst, mismatches = _ort_all_output_fidelity(pt, ort_outs)
    assert len(mismatches) == 1
    assert "output 0: ORT output cannot be converted" in mismatches[0]
    assert per_output[0].sqnr_db == float("-inf")
    assert per_output[1].sqnr_db == 120.0
    assert agg is not None and agg.sqnr_db == float("-inf")
    assert worst == 0


def test_all_output_fidelity_incomparable_layout_recorded() -> None:
    # A sparse torch output has the right shape but cannot be compared by
    # FidelityMetrics.compute (no reshape for sparse tensors): recorded
    # failure, not a crash and not a pass.
    pt = [torch.eye(3).to_sparse(), torch.ones(2)]
    ort_outs = [np.eye(3, dtype=np.float32), np.ones(2, dtype=np.float32)]
    agg, per_output, worst, mismatches = _ort_all_output_fidelity(pt, ort_outs)
    assert len(mismatches) == 1
    assert "output 0: outputs cannot be compared" in mismatches[0]
    assert per_output[0].sqnr_db == float("-inf")
    assert per_output[1].sqnr_db == 120.0
    assert agg is not None and agg.sqnr_db == float("-inf")
    assert worst == 0


def test_ort_step_velocity_requires_exactly_one_output() -> None:
    vel = np.ones(2, dtype=np.float32)
    assert _ort_step_velocity([vel]) is vel
    with pytest.raises(ValueError, match="expected exactly 1 velocity tensor"):
        _ort_step_velocity([])
    with pytest.raises(ValueError, match="returned 2 output"):
        _ort_step_velocity([vel, vel])


# --- report plumbing: summary stays single-output-shaped -------------------


def test_report_summary_single_output_unchanged_shape() -> None:
    report = ONNXExportReport(
        onnx_path=None,
        model_size_bytes=16,
        total_nodes=1,
        ort_fidelity=FidelityMetrics(
            max_abs_error=0.0,
            mean_abs_error=0.0,
            relative_l2_error=0.0,
            cosine_similarity=1.0,
            sqnr_db=120.0,
        ),
        ort_fidelity_per_output=(
            FidelityMetrics(
                max_abs_error=0.0,
                mean_abs_error=0.0,
                relative_l2_error=0.0,
                cosine_similarity=1.0,
                sqnr_db=120.0,
            ),
        ),
        ort_fidelity_worst_output_index=0,
    )
    summary = report.summary()
    assert "ORT Parity vs Torch: SQNR=120.00 dB, MaxAbs=0.00e+00" in summary
    assert "ORT Outputs Certified" not in summary
    assert "ORT Fidelity Mismatches" not in summary


def test_report_summary_multioutput_and_mismatches() -> None:
    good = FidelityMetrics(
        max_abs_error=0.0,
        mean_abs_error=0.0,
        relative_l2_error=0.0,
        cosine_similarity=1.0,
        sqnr_db=120.0,
    )
    bad = FidelityMetrics(
        max_abs_error=float("inf"),
        mean_abs_error=float("inf"),
        relative_l2_error=float("inf"),
        cosine_similarity=0.0,
        sqnr_db=float("-inf"),
    )
    report = ONNXExportReport(
        onnx_path=None,
        model_size_bytes=16,
        total_nodes=1,
        ort_fidelity=bad,
        ort_fidelity_per_output=(good, bad),
        ort_fidelity_worst_output_index=1,
        ort_fidelity_mismatches=("output 1: shape mismatch torch=(2,) ORT=(3,)",),
    )
    summary = report.summary()
    assert "ORT Outputs Certified: 2 (worst output 1)" in summary
    assert "ORT Fidelity Mismatches: output 1: shape mismatch" in summary


# --- integration: real export + real ONNX Runtime --------------------------


def test_export_onnx_multioutput_certifies_every_output() -> None:
    proto, report = export_onnx(_ThreeOutputs().eval(), _example())
    assert report.ort_fidelity is not None
    assert len(proto.graph.output) == 3
    assert len(report.ort_fidelity_per_output) == 3
    assert report.ort_fidelity_mismatches == ()
    assert report.ort_fidelity_worst_output_index in (0, 1, 2)
    assert report.ort_fidelity.sqnr_db == min(
        m.sqnr_db for m in report.ort_fidelity_per_output
    )
    assert report.ort_fidelity.sqnr_db > 60.0
    worst = report.ort_fidelity_worst_output_index
    assert worst is not None
    worst_entry = report.ort_fidelity_per_output[worst]
    assert worst_entry.sqnr_db == report.ort_fidelity.sqnr_db
    assert worst_entry.relative_l2_error == report.ort_fidelity.relative_l2_error
    assert worst_entry.max_abs_error == report.ort_fidelity.max_abs_error
    assert "ORT Outputs Certified: 3" in report.summary()


_REAL_SESSION = ort.InferenceSession


class _CorruptingSession:
    """Wrap a real ORT session and corrupt every output after the first.

    The wrapped session genuinely executes the exported graph in ONNX
    Runtime; only the returned arrays for outputs[1:] are diverged,
    simulating a runtime/artifact whose later outputs do not match
    torch. Output 0 is returned untouched.
    """

    def __init__(self, *args, **kwargs):
        self._session = _REAL_SESSION(*args, **kwargs)

    def get_inputs(self):
        return self._session.get_inputs()

    def run(self, output_names, feed):
        outs = self._session.run(output_names, feed)
        return [outs[0]] + [
            np.asarray(o, dtype=np.float64) * 100.0 + 7.0 for o in outs[1:]
        ]

    def __getattr__(self, name):
        return getattr(self._session, name)


def test_export_onnx_corrupted_later_output_fails_fidelity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ort, "InferenceSession", _CorruptingSession)
    _proto, report = export_onnx(_ThreeOutputs().eval(), _example())
    assert report.ort_fidelity is not None
    assert len(report.ort_fidelity_per_output) == 3
    # Output 0 genuinely matches; outputs 1 and 2 diverge.
    assert report.ort_fidelity_per_output[0].sqnr_db == 120.0
    assert report.ort_fidelity_per_output[1].sqnr_db < 0.0
    assert report.ort_fidelity_per_output[2].sqnr_db < 0.0
    # Pre-fix this certified a perfect 120 dB from output 0 alone.
    assert report.ort_fidelity.sqnr_db < 0.0
    assert report.ort_fidelity.sqnr_db == min(
        m.sqnr_db for m in report.ort_fidelity_per_output
    )
    assert report.ort_fidelity_worst_output_index in (1, 2)
    assert report.ort_fidelity_mismatches == ()
    assert "ORT Outputs Certified: 3" in report.summary()
    assert f"(worst output {report.ort_fidelity_worst_output_index})" in (
        report.summary()
    )


def test_export_onnx_single_output_report_byte_identical() -> None:
    model = _SingleOutput().eval()
    x = _example()
    proto, report = export_onnx(model, x)
    assert report.ort_fidelity is not None
    assert len(proto.graph.output) == 1
    assert report.ort_fidelity_per_output == (report.ort_fidelity,)
    assert report.ort_fidelity_worst_output_index == 0
    assert report.ort_fidelity_mismatches == ()
    # Exact equality with a direct recomputation of the one output.
    session = ort.InferenceSession(
        proto.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    feed = {session.get_inputs()[0].name: x.numpy()}
    ort_out = session.run(None, feed)[0]
    with torch.no_grad():
        expected = FidelityMetrics.compute(
            model(x).cpu(), torch.from_numpy(np.asarray(ort_out))
        )
    assert report.ort_fidelity == expected
    assert "ORT Outputs Certified" not in report.summary()
    assert "ORT Fidelity Mismatches" not in report.summary()


def test_export_onnx_verify_disabled_leaves_report_empty() -> None:
    _proto, report = export_onnx(
        _ThreeOutputs().eval(), _example(), verify_ort=False
    )
    assert report.ort_fidelity is None
    assert report.ort_fidelity_per_output == ()
    assert report.ort_fidelity_worst_output_index is None
    assert report.ort_fidelity_mismatches == ()
