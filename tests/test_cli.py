"""Smoke tests for the command-line entry points."""

from __future__ import annotations

import sys

import pytest

from markat.cli import main


def test_cli_transformer_demo(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["markat", "--demo", "--seq-len", "48"])
    main()
    out = " ".join(capsys.readouterr().out.split())
    assert "Markat Simplification Benchmark (seq_len=48)" in out
    assert "FX Call Ops" in out
    assert "Estimated FLOPs" in out
    assert "Measured" in out and "Wall-Clock" in out
    assert "ms" in out and "dB" in out


def test_cli_robotics_demo(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["markat", "--demo-robotics", "--steps", "2"])
    main()
    out = " ".join(capsys.readouterr().out.split())
    assert "Robotics 4-Camera DiT Policy" in out
    assert "Batch=1" in out and "Latency" in out
    assert "ONNX" in out and "Partitions" in out
    assert "ms" in out and "FLOPs" in out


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
    captured_regimes: dict[str, object] = {}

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

    def _fake_resolve_regimes(src: Path, specs: object, **kwargs: object) -> object:
        captured_regimes.update(kwargs)
        return types.SimpleNamespace(
            regimes=[
                types.SimpleNamespace(
                    spec=types.SimpleNamespace(name="r"),
                    onnx_path=str(ponnx.parent / "r.onnx"),
                    lock_path=str(ponnx.parent / "r.lock"),
                    measured_latency_ms=1.5,
                )
            ]
        )

    monkeypatch.setattr(cli_mod, "resolve_ponnx", _fake_resolve_ponnx)
    monkeypatch.setattr(cli_mod, "resolve_regimes", _fake_resolve_regimes)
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

    cli_mod.run_resolve(
        str(ponnx),
        regimes='[{"name":"r","input_shapes":{"x":[1,4]}}]',
        cache_dir=str(ponnx.parent / "regimes_cache"),
        probe_ep=True,
        min_sqnr_db=33.0,
        min_cosine=0.992,
    )
    assert captured_regimes["probe_ep"] is True
    assert captured_regimes["min_sqnr_db"] == 33.0
    assert captured_regimes["min_cosine"] == 0.992
    assert str(captured_regimes["cache_dir"]).endswith("regimes_cache")

    with pytest.raises(ValueError, match="cannot be combined with --replay-lock"):
        cli_mod.run_resolve(
            str(ponnx),
            regimes='[{"name":"r","input_shapes":{"x":[1,4]}}]',
            replay_lock_path=str(ponnx),
        )
    with pytest.raises(ValueError, match="--lock is not supported with --regimes"):
        cli_mod.run_resolve(
            str(ponnx),
            regimes='[{"name":"r","input_shapes":{"x":[1,4]}}]',
            lock_path=str(ponnx.parent / "out.lock"),
        )

    for bad_args in (
        ["--replay-lock", str(ponnx), "--min-cosine", "0.99"],
        ["--replay-lock", str(ponnx), "--probe-ep"],
        ["--replay-lock", str(ponnx), "--min-sqnr", "30"],
        ["--replay-lock", str(ponnx), "--cache-dir", "c"],
    ):
        with pytest.raises(ValueError, match="not supported"):
            cli_mod.run_resolve(
                str(ponnx),
                replay_lock_path=bad_args[1],
                probe_ep="--probe-ep" in bad_args,
                min_sqnr_db=30.0 if "--min-sqnr" in bad_args else None,
                min_cosine=0.99 if "--min-cosine" in bad_args else None,
                cache_dir="c" if "--cache-dir" in bad_args else None,
            )


def test_cli_benchmark_inputs_index_safe_and_bfloat16(tmp_path: pytest.TempPathFactory) -> None:
    from pathlib import Path
    import ml_dtypes
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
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
    assert inputs[1].dtype == np.int64 and np.all((inputs[1] >= 0) & (inputs[1] < 2))

    # Ensure _format_speedup formats regressions, parity, non-positive latency, and speedups honestly.
    from markat.cli import _format_speedup

    assert _format_speedup(0.85, 1.0) == "0.85x (slower)"
    assert _format_speedup(0.994, 1.0) == "0.99x (slower)"
    assert _format_speedup(0.996, 1.0) == "1.00x (parity)"
    assert _format_speedup(1.0, 1.0) == "1.00x (parity)"
    assert _format_speedup(1.004, 1.0) == "1.00x (parity)"
    assert _format_speedup(1.25, 1.0) == "1.25x faster"
    assert _format_speedup(1.0, 0.0) == "n/a"
    assert _format_speedup(1.0, -0.5) == "n/a"
    assert _format_speedup(-1.0, 1.0) == "n/a"
    assert _format_speedup(float("nan"), 1.0) == "n/a"
    assert _format_speedup(1.0, float("nan")) == "n/a"
    assert _format_speedup(float("inf"), 1.0) == "n/a"
    assert _format_speedup(1.0, float("inf")) == "n/a"
    assert _format_speedup(float("-inf"), 1.0) == "n/a"
    assert _format_speedup(1.0, float("-inf")) == "n/a"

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
    assert bf_inputs[0].dtype == ml_dtypes.bfloat16

    # Skip initializers also declared in graph.input.
    init_in_path = Path(str(tmp_path)) / "init_in_inputs.onnx"
    w_init = numpy_helper.from_array(np.ones((3, 3), dtype=np.float32), name="w")
    g_init = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "init_in",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [3, 3]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
        [w_init],
    )
    onnx.save(
        helper.make_model(g_init, ir_version=10, opset_imports=[helper.make_opsetid("", 19)]),
        str(init_in_path),
    )
    init_inputs = _benchmark_example_inputs(str(init_in_path))
    assert len(init_inputs) == 1
    assert init_inputs[0].shape == (2, 3)

    # Succeed on an external-data model without loading its sidecar file.
    ext_path = Path(str(tmp_path)) / "external.onnx"
    ext_init = TensorProto(name="w", data_type=TensorProto.FLOAT, dims=[3, 3])
    ext_init.data_location = TensorProto.EXTERNAL
    loc_entry = ext_init.external_data.add()
    loc_entry.key = "location"
    loc_entry.value = "missing_sidecar.bin"
    g_ext = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "ext_graph",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
        [ext_init],
    )
    onnx.save(
        helper.make_model(g_ext, ir_version=10, opset_imports=[helper.make_opsetid("", 19)]),
        str(ext_path),
    )
    ext_inputs = _benchmark_example_inputs(str(ext_path))
    assert len(ext_inputs) == 1
    assert ext_inputs[0].shape == (2, 3)
    assert ext_inputs[0].dtype == np.float32


def test_cli_config_single_warning_non_mutation_and_empty_intersection() -> None:
    import warnings
    from markat.backends.profiles import TargetBackendProfile
    from markat.config import (
        AlgebraicConfig,
        QuantScheme,
        QuantizationConfig,
        RoboticsConfig,
        SimplificationConfig,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        alg = AlgebraicConfig(unified_egraph_mode=False)
        cfg = SimplificationConfig(algebraic=alg)
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep_warnings) == 1
    assert cfg.unified_egraph_mode is False

    rob = RoboticsConfig()
    qcfg = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.BF16],
        output_channel_weights=[1.0, 2.0],
    )
    orig_schemes = list(qcfg.candidate_schemes)
    tb = TargetBackendProfile.cuda_gpu()
    scfg = SimplificationConfig(
        robotics=rob,
        target_backend=tb,
        quantization=qcfg,
    )
    assert qcfg.candidate_schemes == orig_schemes
    assert scfg.quantization.candidate_schemes == [QuantScheme.FP32]
    assert scfg.hardware is not tb.hardware
    assert scfg.hardware == tb.hardware
    assert scfg.robotics is not rob
    assert scfg.quantization.protected_module_patterns is not qcfg.protected_module_patterns
    assert scfg.quantization.protected_allowed_schemes is not qcfg.protected_allowed_schemes
    assert scfg.quantization.output_channel_weights is not qcfg.output_channel_weights
    assert scfg.quantization.output_channel_weights == [1.0, 2.0]

    with pytest.raises(ValueError, match="No requested candidate_schemes"):
        SimplificationConfig(
            target_backend=TargetBackendProfile.mlas_cpu(),
            quantization=QuantizationConfig(candidate_schemes=[QuantScheme.FP16]),
        )
    with pytest.raises(ValueError, match="default profile"):
        SimplificationConfig(
            target_backend=None,
            quantization=QuantizationConfig(candidate_schemes=[QuantScheme.BF16]),
        )
