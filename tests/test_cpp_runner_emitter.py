# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Behavioral, structural, and error-handling tests for the C++20 runner emitter (MKT-231)."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

import markat
from markat.exporter.onnx_export import _generate_cpp20_runner_header
from markat.robotics import RUNNER_HEADER_TEMPLATE, emit_cpp20_runner_header


def _base_schedule(**overrides: Any) -> dict[str, Any]:
    schedule: dict[str, Any] = {
        "markat_version": markat.__version__,
        "target_backend": "orin_int8",
        "num_steps": 8,
        "dt": 0.125,
        "convention": "noise_at_zero",
        "t_start": 0.0,
        "t_end": 1.0,
        "scene_encoder_onnx": "scene_encoder.onnx",
        "denoise_step_onnx": "denoise_step.onnx",
        "scene_inputs": ["cam_front", "cam_rear"],
        "scene_cache_tensors": [
            {"scene_output": "c0", "step_input": "c0", "shape": [1, 17]},
            {"scene_output": "c1", "step_input": "c1", "shape": [1, 4, 8]},
        ],
        "step_varying_inputs": ["act", "t"],
        "step_output": "vel",
    }
    schedule.update(overrides)
    return schedule


def _check_balanced_delimiters(source: str) -> None:
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = {v: k for k, v in pairs.items()}
    stack: list[str] = []
    in_line_comment = False
    in_string = False
    escape = False
    idx = 0
    while idx < len(source):
        ch = source[idx]
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            idx += 1
            continue
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            idx += 1
            continue
        if ch == "/" and idx + 1 < len(source) and source[idx + 1] == "/":
            in_line_comment = True
            idx += 2
            continue
        if ch == '"':
            in_string = True
            idx += 1
            continue
        if ch in pairs:
            stack.append(ch)
        elif ch in closing:
            assert stack and stack[-1] == closing[ch], f"unbalanced {ch!r} at index {idx}"
            stack.pop()
        idx += 1
    assert not stack, f"unclosed delimiters remaining: {stack}"


def test_multirate_scheduling_and_exporter_delegation() -> None:
    float_lit_re = re.compile(r"^-?\d+(?:\.\d+|\.\d*[eE][+-]?\d+|[eE][+-]?\d+)f$")
    sched_zero = _base_schedule()
    header_zero = emit_cpp20_runner_header(sched_zero)
    assert header_zero == _generate_cpp20_runner_header(sched_zero)
    assert "static constexpr int kNumDenoiseSteps = 8;" in header_zero
    assert "static constexpr float kStartTime = 0.0f;" in header_zero
    assert "static constexpr float kEndTime = 1.0f;" in header_zero
    assert "static constexpr float kStepDt = 0.125f;" in header_zero
    assert "static constexpr bool kIsNoiseAtOne = false;" in header_zero
    assert "static constexpr std::size_t kNumSceneInputs = 2;" in header_zero
    assert "static constexpr std::size_t kNumSceneCacheBuffers = 2;" in header_zero
    assert "[[nodiscard]] RunnerStatus UpdateSceneConditioning(" in header_zero
    assert "[[nodiscard]] RunnerStatus RolloutActionTrajectory(" in header_zero
    assert "static_cast<void>(" not in header_zero

    sched_one = _base_schedule(
        convention="noise_at_one",
        t_start=1.0,
        t_end=0.0,
        dt=-0.125,
    )
    header_one = emit_cpp20_runner_header(sched_one)
    assert "static constexpr float kStartTime = 1.0f;" in header_one
    assert "static constexpr float kEndTime = 0.0f;" in header_one
    assert "static constexpr float kStepDt = -0.125f;" in header_one
    assert "static constexpr bool kIsNoiseAtOne = true;" in header_one

    sched_sci = _base_schedule(convention=None, t_start=-1.0, t_end=1.0, dt=1e-5)
    header_sci = emit_cpp20_runner_header(sched_sci)
    assert "static constexpr float kStartTime = -1.0f;" in header_sci
    assert "static constexpr float kEndTime = 1.0f;" in header_sci
    assert "static constexpr float kStepDt = 1e-05f;" in header_sci

    for header in (header_zero, header_one, header_sci):
        for field in ("kStartTime", "kEndTime", "kStepDt"):
            match = re.search(rf"static constexpr float {field} = ([^;]+);", header)
            assert match is not None
            assert float_lit_re.fullmatch(match.group(1)), f"malformed literal {match.group(1)!r}"


def test_buffer_sizing_and_64_byte_alignment() -> None:
    # Tensor 0: 1*17 = 17 elems * 4B = 68B -> aligned to 128B.
    # Tensor 1: 1*4*8 = 32 elems * 4B = 128B -> aligned to 128B. Total = 256B.
    fp32_header = emit_cpp20_runner_header(_base_schedule())
    assert "kBufferAlignmentBytes = kDefaultBufferAlignmentBytes;" in fp32_header
    assert "kSceneCacheElementBytes = 4;" in fp32_header
    assert "kSceneCacheBufferBytes = {128, 128};" in fp32_header
    assert "kTotalSceneCacheBytes = 256;" in fp32_header

    # INT8 quantized cache: 17*1B = 17B -> 64B, 32*1B = 32B -> 64B. Total = 128B.
    int8_header = emit_cpp20_runner_header(
        _base_schedule(scene_cache_quantization={"scheme": "int8", "dtype": "int8"})
    )
    assert "kSceneCacheElementBytes = 1;" in int8_header
    assert "kSceneCacheBufferBytes = {64, 64};" in int8_header
    assert "kTotalSceneCacheBytes = 128;" in int8_header

    # FP16 quantized cache: 17*2B = 34B -> 64B, 32*2B = 64B -> 64B. Total = 128B.
    fp16_header = emit_cpp20_runner_header(
        _base_schedule(scene_cache_quantization={"scheme": "fp16", "dtype": "float16"})
    )
    assert "kSceneCacheElementBytes = 2;" in fp16_header
    assert "kSceneCacheBufferBytes = {64, 64};" in fp16_header
    assert "kTotalSceneCacheBytes = 128;" in fp16_header

    # Zero cache tensors (all promoted or stateless) -> empty brace-init and 0 total.
    empty_header = emit_cpp20_runner_header(_base_schedule(scene_cache_tensors=[]))
    assert "kNumSceneCacheBuffers = 0;" in empty_header
    assert "kSceneCacheBufferBytes = {};" in empty_header
    assert "kTotalSceneCacheBytes = 0;" in empty_header


def test_emitter_input_validation_and_error_handling() -> None:
    with pytest.raises(TypeError, match="mapping"):
        emit_cpp20_runner_header(["not", "a", "mapping"])  # type: ignore[arg-type]

    for bad_steps in (0, -4, True, 2.5):
        with pytest.raises(ValueError, match="num_steps"):
            emit_cpp20_runner_header(_base_schedule(num_steps=bad_steps))

    for bad_dt in (0.0, float("nan"), float("inf"), False, "0.25"):
        with pytest.raises(ValueError, match="dt"):
            emit_cpp20_runner_header(_base_schedule(dt=bad_dt))

    with pytest.raises(ValueError, match="scene_cache_tensors"):
        emit_cpp20_runner_header(_base_schedule(scene_cache_tensors="invalid"))

    with pytest.raises(ValueError, match="shape"):
        emit_cpp20_runner_header(
            _base_schedule(scene_cache_tensors=[{"shape": [1, 0]}])
        )

    with pytest.raises(ValueError, match="dtype"):
        emit_cpp20_runner_header(
            _base_schedule(scene_cache_quantization={"dtype": "uint4"})
        )

    with pytest.raises(ValueError, match="scene_cache_quantization must be a mapping"):
        emit_cpp20_runner_header(_base_schedule(scene_cache_quantization="int8"))

    with pytest.raises(ValueError, match="entry must be a mapping"):
        emit_cpp20_runner_header(_base_schedule(scene_cache_tensors=["bad"]))

    with pytest.raises(ValueError, match="shape must be a sequence"):
        emit_cpp20_runner_header(_base_schedule(scene_cache_tensors=[{"shape": "1x4"}]))

    with pytest.raises(ValueError, match="non-None 'shape'"):
        emit_cpp20_runner_header(_base_schedule(scene_cache_tensors=[{"shape": None}]))

    with pytest.raises(ValueError, match="underflows|rounds to 0.0f"):
        emit_cpp20_runner_header(_base_schedule(dt=1e-50))

    with pytest.raises(ValueError, match="overflows"):
        emit_cpp20_runner_header(_base_schedule(dt=1e50))

    with pytest.raises(ValueError, match="scene_inputs must be a sequence"):
        emit_cpp20_runner_header(_base_schedule(scene_inputs="cam_front"))

    for bad_t in (float("nan"), float("inf"), True, 1e50):
        with pytest.raises(ValueError, match="t_start"):
            emit_cpp20_runner_header(_base_schedule(convention=None, t_start=bad_t))
        with pytest.raises(ValueError, match="t_end"):
            emit_cpp20_runner_header(_base_schedule(convention=None, t_end=bad_t))

    with pytest.raises(ValueError, match="t_start.*underflows"):
        emit_cpp20_runner_header(_base_schedule(convention=None, t_start=1e-50, t_end=1.0, dt=0.1))
    with pytest.raises(ValueError, match="t_end.*underflows"):
        emit_cpp20_runner_header(_base_schedule(convention=None, t_start=0.0, t_end=1e-50, dt=0.1))

    with pytest.raises(ValueError, match="dt sign disagrees with t_end - t_start"):
        emit_cpp20_runner_header(_base_schedule(convention=None, t_start=0.0, t_end=1.0, dt=-0.1))
    with pytest.raises(ValueError, match="dt sign disagrees with t_end - t_start"):
        emit_cpp20_runner_header(_base_schedule(convention=None, t_start=1.0, t_end=0.0, dt=0.1))

    with pytest.raises(ValueError, match="exceeds uint64 max"):
        emit_cpp20_runner_header(
            _base_schedule(scene_cache_tensors=[{"shape": [1 << 32, 1 << 32]}])
        )

    from markat.robotics.cpp_runner import _format_cpp_float32_literal

    assert _format_cpp_float32_literal(-0.0) == "-0.0f"
    with pytest.raises(ValueError, match="must be finite"):
        _format_cpp_float32_literal(float("inf"))
    with pytest.raises(ValueError, match="overflows"):
        _format_cpp_float32_literal(1e50)
    with pytest.raises(ValueError, match="underflows"):
        _format_cpp_float32_literal(1e-50)


def test_cpp20_structural_invariants_and_runtime_guards() -> None:
    header = emit_cpp20_runner_header(_base_schedule())

    # Experimental label & current version (not stale v0.2).
    assert "Experimental:" in header
    assert f"Markat {markat.__version__}" in header
    assert "Markat v0.2" not in header

    # C++20 concept + headers + status enum + static_asserts.
    assert "#pragma once" in header
    assert "#include <concepts>" in header
    assert "concept EngineSessionLike" in header
    assert "template <EngineSessionLike EngineSession>" in header
    assert "enum class RunnerStatus" in header
    assert "kNullBuffer" in header
    assert "kEmptyAction" in header
    assert "TryUpdateSceneConditioning" in header
    assert "TryRolloutActionTrajectory" in header
    assert "static_assert(kNumDenoiseSteps > 0" in header
    assert "static_assert(kStepDt != 0.0f" in header

    # Zero-allocation invariant: no heap allocation primitives in generated code.
    code_lines = [
        line for line in header.splitlines() if not line.lstrip().startswith("//")
    ]
    code_only = "\n".join(code_lines)
    for forbidden in ("malloc", "calloc", "realloc", "free(", "std::vector", " new ", " delete "):
        assert forbidden not in code_only

    # Balanced delimiters and no unexpanded template placeholders.
    _check_balanced_delimiters(header)
    assert re.search(r"\$[a-zA-Z_][a-zA-Z0-9_]*", header) is None


def test_emitter_is_pure_template_substitution_against_golden() -> None:
    schedule = _base_schedule()
    emitted = emit_cpp20_runner_header(schedule)
    golden = RUNNER_HEADER_TEMPLATE.substitute(
        markat_version=markat.__version__,
        convention="noise_at_zero",
        t_start=0.0,
        t_end=1.0,
        dt=0.125,
        num_steps=8,
        t_start_f="0.0f",
        t_end_f="1.0f",
        dt_f="0.125f",
        is_noise_at_one="false",
        num_scene_inputs=2,
        cache_count=2,
        elem_bytes=4,
        cache_buffer_bytes_init="{128, 128}",
        total_cache_bytes=256,
    )
    assert emitted == golden


def test_cpp20_mock_engine_session_compile_if_compiler_present(tmp_path: Path) -> None:
    header = emit_cpp20_runner_header(_base_schedule())
    header_path = tmp_path / "markat_runner.hpp"
    header_path.write_text(header, encoding="utf-8")
    assert header_path.is_file()

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is not None:
        harness = tmp_path / "test_runner.cpp"
        harness.write_text(
            """
#include "markat_runner.hpp"
#include <cassert>
#include <cmath>

struct MockSession {
    int static_calls = 0;
    int step_calls = 0;
    void EnqueueStatic(const void* const*, void* const*) { ++static_calls; }
    void EnqueueStepWithTime(float*, float, const void* const*, float* vel) {
        ++step_calls;
        vel[0] = 2.0f;
        vel[1] = -4.0f;
    }
};

static_assert(markat::runtime::EngineSessionLike<MockSession>);

int main() {
    MockSession scene, step;
    markat::runtime::MultiRateDiffusionRunner<MockSession> runner(scene, step);
    const void* sensors[2] = {nullptr, nullptr};
    void* cache[2] = {nullptr, nullptr};
    assert(runner.TryUpdateSceneConditioning(nullptr, cache) == markat::runtime::RunnerStatus::kNullBuffer);
    assert(runner.TryUpdateSceneConditioning(sensors, cache) == markat::runtime::RunnerStatus::kOk);
    assert(scene.static_calls == 1);

    float act[2] = {0.0f, 4.0f};
    float vel[2] = {0.0f, 0.0f};
    assert(runner.TryRolloutActionTrajectory(act, 0, cache, vel) == markat::runtime::RunnerStatus::kEmptyAction);
    assert(runner.TryRolloutActionTrajectory(act, 2, cache, vel) == markat::runtime::RunnerStatus::kOk);
    assert(step.step_calls == 8);
    assert(std::fabs(act[0] - 2.0f) < 1e-5f);
    assert(std::fabs(act[1] - 0.0f) < 1e-5f);
    return 0;
}
""",
            encoding="utf-8",
        )
        exe_path = tmp_path / "test_runner.exe"
        subprocess.run(
            [compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(harness), "-o", str(exe_path)],
            check=True,
        )
        subprocess.run([str(exe_path)], check=True)


def test_regime_dispatch_rejects_uint64_volume_overflow() -> None:
    from markat.robotics.cpp_runner import generate_regime_dispatch_header
    from markat.resolve.regimes import RegimeArtifact, RegimeManifest, RegimeSpec

    huge = 1 << 33
    spec = RegimeSpec(
        name="huge",
        input_shapes={"x": (1, 1)},
        min_bounds={"x": (1, 1)},
        max_bounds={"x": (huge, huge)},
    )
    manifest = RegimeManifest(
        regimes=[RegimeArtifact(spec=spec, onnx_path="h.onnx", lock_path="h.lock")],
        default_regime="huge",
    )
    with pytest.raises(ValueError, match="exceeds uint64 max"):
        generate_regime_dispatch_header(manifest)
