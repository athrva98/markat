"""Smoke tests for the command-line entry points."""

from __future__ import annotations

import sys

import pytest

from markat.cli import main


def test_cli_transformer_demo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["markat", "--demo", "--seq-len", "48"])
    main()


def test_cli_robotics_demo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["markat", "--demo-robotics", "--steps", "2"])
    main()


def test_cli_resolve_wires_probe_ep_sqnr_cosine_and_rejects_conflicts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pytest.TempPathFactory,
) -> None:
    import types
    from pathlib import Path
    from markat import cli as cli_mod

    ponnx = Path(str(tmp_path)) / "dummy.ponnx"
    ponnx.write_bytes(b"placeholder")
    captured: dict[str, object] = {}

    def _fake_resolve_ponnx(src: Path, **kwargs: object) -> object:
        captured.update(kwargs)
        return types.SimpleNamespace(
            fingerprint=types.SimpleNamespace(
                ep_name="CPUExecutionProvider",
                fingerprint_id=lambda: "0123456789abcdef0123",
            ),
            stage2_result=types.SimpleNamespace(
                winning_stats=types.SimpleNamespace(p50_ms=1.25),
                evaluations_used=2,
            ),
            cache_hits=1,
            cache_misses=1,
        )

    monkeypatch.setattr(cli_mod, "resolve_ponnx", _fake_resolve_ponnx)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "markat",
            "resolve",
            str(ponnx),
            "--probe-ep",
            "--min-sqnr",
            "35.0",
            "--min-cosine",
            "0.995",
            "--cache-dir",
            str(ponnx.parent / "cache"),
        ],
    )
    main()
    assert captured["probe_ep"] is True
    assert captured["min_sqnr_db"] == 35.0
    assert captured["min_cosine"] == 0.995
    assert str(captured["cache_dir"]).endswith("cache")

    for bad_args in (
        ["--regimes", '[{"name":"r","input_shapes":{"x":[1,4]}}]', "--probe-ep"],
        ["--regimes", '[{"name":"r","input_shapes":{"x":[1,4]}}]', "--min-sqnr", "30"],
        ["--regimes", '[{"name":"r","input_shapes":{"x":[1,4]}}]', "--cache-dir", "c"],
        ["--replay-lock", str(ponnx), "--min-cosine", "0.99"],
        ["--replay-lock", str(ponnx), "--probe-ep"],
    ):
        with pytest.raises(ValueError, match="not supported"):
            cli_mod.run_resolve(
                str(ponnx),
                regimes=bad_args[1] if bad_args[0] == "--regimes" else None,
                replay_lock_path=bad_args[1] if bad_args[0] == "--replay-lock" else None,
                probe_ep="--probe-ep" in bad_args,
                min_sqnr_db=30.0 if "--min-sqnr" in bad_args else None,
                min_cosine=0.99 if "--min-cosine" in bad_args else None,
                cache_dir="c" if "--cache-dir" in bad_args else None,
            )


def test_cli_benchmark_inputs_nonzero_and_bfloat16(tmp_path: pytest.TempPathFactory) -> None:
    from pathlib import Path
    import numpy as np
    import onnx
    from onnx import TensorProto, helper
    from markat.cli import _benchmark_example_inputs

    model_path = Path(str(tmp_path)) / "f32_i64.onnx"
    g = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "id",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3]),
            helper.make_tensor_value_info("idx", TensorProto.INT64, [2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
    )
    onnx.save(
        helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 19)]),
        str(model_path),
    )
    inputs = _benchmark_example_inputs(str(model_path))
    assert len(inputs) == 2
    assert inputs[0].dtype == np.float32 and np.any(inputs[0] != 0.0)
    assert inputs[1].dtype == np.int64 and np.all(inputs[1] >= 1)

    bf16_path = Path(str(tmp_path)) / "bf16.onnx"
    g_bf = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "id_bf",
        [helper.make_tensor_value_info("x", TensorProto.BFLOAT16, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [2, 3])],
    )
    onnx.save(
        helper.make_model(g_bf, ir_version=10, opset_imports=[helper.make_opsetid("", 19)]),
        str(bf16_path),
    )
    bf_inputs = _benchmark_example_inputs(str(bf16_path))
    assert len(bf_inputs) == 1
    assert bf_inputs[0].shape == (2, 3)


def test_cli_config_single_warning_non_mutation_and_empty_intersection() -> None:
    import warnings
    from markat.backends.profiles import TargetBackendProfile
    from markat.config import AlgebraicConfig, QuantScheme, QuantizationConfig, SimplificationConfig

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        alg = AlgebraicConfig(unified_egraph_mode=False)
        cfg = SimplificationConfig(algebraic=alg)
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep_warnings) == 1
    assert cfg.unified_egraph_mode is False

    qcfg = QuantizationConfig(candidate_schemes=[QuantScheme.FP32, QuantScheme.BF16])
    orig_schemes = list(qcfg.candidate_schemes)
    scfg = SimplificationConfig(
        target_backend=TargetBackendProfile.cuda_gpu(),
        quantization=qcfg,
    )
    assert qcfg.candidate_schemes == orig_schemes
    assert scfg.quantization.candidate_schemes == [QuantScheme.FP32]

    with pytest.raises(ValueError, match="No requested candidate_schemes"):
        SimplificationConfig(
            target_backend=TargetBackendProfile.mlas_cpu(),
            quantization=QuantizationConfig(candidate_schemes=[QuantScheme.FP16]),
        )
