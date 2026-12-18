# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""The ``.ponnx`` polymorphic choice-graph format, schema, validator, and materializer."""

from markat.ponnx.exporter import ExportPonnXReport, export_ponnx
from markat.ponnx.materializer import (
    MaterializationReport,
    PonnXLockfile,
    materialize_onnx,
    read_lockfile,
    write_lockfile,
)
from markat.ponnx.schema import (
    CHOICE_SITE_OP,
    PONNX_DOMAIN,
    PONNX_OPSET_VERSION,
    PONNX_VERSION,
    PONNX_VERSION_PROP,
    WEIGHT_RECIPE_OPS,
    WEIGHT_RECIPES_PROP,
    PonnXValidationError,
    ValidationIssue,
    ValidationReport,
    WeightRecipe,
    WeightRecipeTable,
    attach_weight_recipes,
    make_choice_site_node,
    read_weight_recipes,
    validate_ponnx,
)
from markat.ponnx.verifier import (
    BranchVerificationResult,
    PonnXVerificationReport,
    verify_ponnx,
)

__all__ = [
    "BranchVerificationResult",
    "CHOICE_SITE_OP",
    "ExportPonnXReport",
    "MaterializationReport",
    "PONNX_DOMAIN",
    "PONNX_OPSET_VERSION",
    "PONNX_VERSION",
    "PONNX_VERSION_PROP",
    "PonnXLockfile",
    "PonnXValidationError",
    "PonnXVerificationReport",
    "ValidationIssue",
    "ValidationReport",
    "WEIGHT_RECIPES_PROP",
    "WEIGHT_RECIPE_OPS",
    "WeightRecipe",
    "WeightRecipeTable",
    "attach_weight_recipes",
    "export_ponnx",
    "make_choice_site_node",
    "materialize_onnx",
    "read_lockfile",
    "read_weight_recipes",
    "validate_ponnx",
    "verify_ponnx",
    "write_lockfile",
]
