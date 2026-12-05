# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Reject export-only dtype/format combinations before ONNX export touches them.

ONNX's ``Conv``/``ConvTranspose`` type constraint admits only float16/float/
double, so a bfloat16 Conv can never be serialized. A bfloat16 ``Linear``
(``Gemm``/``MatMul``) is serializable but only executable where the execution
provider has a BF16 kernel; ONNX Runtime's CPU EP has none.

Two complementary checks enforce the capability matrix:

1. Module-level (:func:`assert_exportable_dtypes`) walks the module tree before
   ``torch.onnx.export`` and validates Markat's ``HalfPrecision*`` and integer
   quantized wrapper classes.
2. Graph-level (:func:`markat.exporter.onnx_export._audit_graph_dtypes`) runs on
   the produced ``ModelProto`` after export and before serialization, resolving
   ``Conv``/``ConvTranspose`` weight-initializer dtypes and ``Gemm``/``MatMul``
   weight dtypes. This catches raw ``nn.Conv2d``/``nn.Linear`` parameters that
   the module walk cannot recognise.

Either check fails with the offending module or node and execution provider
instead of a schema or kernel error from ONNX/ORT.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from markat.backends.profiles import TargetBackendProfile, resolve_profile
from markat.quantization.ops import (
    INT4GroupwiseLinear,
    INT8DynamicLinear,
    INT8WeightOnlyLinear,
    HalfPrecisionConv2d,
    HalfPrecisionLinear,
    StaticINT8QDQConv2d,
    StaticINT8QDQLinear,
)

#: Modules whose exported graph carries INT8/INT4 quantized tensors. They are
#: legal in QDQ form everywhere, but not for a provider that only consumes
#: QOperator kernels and does not implement INT8 legs.
_INTEGER_QUANTIZED_MODULES = (
    StaticINT8QDQLinear,
    StaticINT8QDQConv2d,
    INT8WeightOnlyLinear,
    INT8DynamicLinear,
    INT4GroupwiseLinear,
)


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


def assert_exportable_dtypes(
    model: nn.Module,
    profile: TargetBackendProfile | None,
) -> TargetBackendProfile:
    """Validate every quantized module against the target capability matrix.

    Returns the resolved profile (the generic ORT CPU descriptor when
    ``profile`` is ``None``) so the caller can reuse it for the fusion audit.
    Raises ``ValueError`` naming the module path and execution provider.
    """
    resolved = resolve_profile(profile)
    for module_path, module in model.named_modules():
        path = module_path or "<root>"
        if isinstance(module, HalfPrecisionConv2d):
            dtype = module.qweight.dtype
            if dtype is torch.bfloat16:
                raise ValueError(
                    f"BF16 Conv is not representable in ONNX: Conv/ConvTranspose only "
                    f"allow float16/float/double, and {resolved.ep_name} cannot accept it "
                    f"(module '{path}')"
                )
            if dtype not in resolved.conv_dtypes:
                raise ValueError(
                    f"{_dtype_name(dtype)} Conv is not supported by {resolved.ep_name} "
                    f"(module '{path}'; legal conv dtypes: "
                    f"{sorted(_dtype_name(d) for d in resolved.conv_dtypes)})"
                )
        elif isinstance(module, HalfPrecisionLinear):
            dtype = module.qweight.dtype
            if dtype not in resolved.matmul_dtypes:
                if dtype is torch.bfloat16:
                    detail = (
                        "ONNX Runtime CPU has no BF16 Gemm/MatMul kernel; declare bfloat16 "
                        "matmul support on the target profile to export it"
                    )
                else:
                    detail = "the target profile does not declare this matmul dtype"
                raise ValueError(
                    f"{_dtype_name(dtype)} Linear is not supported by {resolved.ep_name} "
                    f"(module '{path}'): {detail}"
                )
        elif isinstance(module, _INTEGER_QUANTIZED_MODULES):
            if not resolved.int8_kernels and resolved.quant_format != "qdq":
                raise ValueError(
                    f"Integer-quantized module '{path}' is not supported by "
                    f"{resolved.ep_name}: the export emits QDQ, but the provider declares "
                    f"quant_format='{resolved.quant_format}' and no INT8 kernels"
                )
    return resolved
