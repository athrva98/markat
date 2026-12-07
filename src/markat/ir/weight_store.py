# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Copy-on-write sharing of parameters and buffers.

Markat ingests, plans, and exports without duplicating model weights. A
:func:`cow_clone` deep-copies the module tree (so every submodule, attribute,
and generated ``GraphModule.forward`` stays independent) while every registered
parameter and buffer in the clone aliases the original storage.

Ownership contract
------------------
A clone produced by :func:`cow_clone` shares tensor storage with its source.
The shared tensors are **read-only**: any pass that mutates a weight or buffer
in place must first replace the owning module with a materialized copy, for
example ``_set_submodule(gm, name, own_module(gm.get_submodule(name)))``, and
then mutate that owned copy. Mutating shared storage would silently change the
caller's model. Folding and fusion always build a brand-new module with
freshly allocated storage and need no extra step. Quantized replacements are
not uniformly fresh: ``build_quantized_module`` returns the source module
itself for FP32, and ``HalfPrecisionLinear``/``HalfPrecisionConv2d`` alias the
caller's weight (and bias) whenever the source dtype already matches the
target, so a replacement from those paths must still be materialized with
``own_module`` before any in-place mutation.

Only registered parameters (``nn.Module.parameters``) and buffers
(``nn.Module.buffers``, including non-persistent ones) share storage. Plain
tensor attributes that are not registered as parameters or buffers are
deep-copied like any other attribute. References to ``types.ModuleType``
objects (config modules, as stored by Hydra/Lightning models) are shared
rather than copied: a module object is a process-global singleton that
cannot be deep-copied without pickling.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from types import ModuleType
from typing import Any

import torch
import torch.nn as nn


def share_storage(a: Any, b: Any) -> bool:
    """Return whether two tensors alias the same storage allocation.

    Views into one allocation count as shared, so this is broader than tensor
    pointer equality: a transposed or sliced view still aliases the original
    bytes. Non-tensors, tensors on different devices, and empty or meta tensors
    (which have no addressable allocation) return ``False``.
    """
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        return False
    if a.device != b.device:
        return False
    try:
        storage_a = a.untyped_storage()
        storage_b = b.untyped_storage()
        nbytes_a = storage_a.nbytes()
        nbytes_b = storage_b.nbytes()
        ptr_a = storage_a.data_ptr()
        ptr_b = storage_b.data_ptr()
    except (NotImplementedError, RuntimeError):
        # Tensor subclasses may not expose a plain untyped storage.
        return False
    if nbytes_a == 0 or nbytes_b == 0 or ptr_a == 0 or ptr_b == 0:
        return False
    return ptr_a == ptr_b


def _state_tensors(model: nn.Module) -> Iterator[torch.Tensor]:
    yield from model.parameters()
    yield from model.buffers()


def parameter_storage_bytes(model: nn.Module) -> int:
    """Bytes of unique storage backing all registered parameters and buffers.

    Storage shared by tied parameters or by a parameter and a view of it is
    counted exactly once. Empty and meta tensors contribute zero because they
    own no addressable allocation.
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"parameter_storage_bytes expects an nn.Module, got {type(model).__name__}")
    seen: set[tuple[str, int]] = set()
    total = 0
    for tensor in _state_tensors(model):
        try:
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            nbytes = storage.nbytes()
        except (NotImplementedError, RuntimeError):
            continue
        if ptr == 0 or nbytes == 0:
            continue
        key = (str(tensor.device), ptr)
        if key in seen:
            continue
        seen.add(key)
        total += nbytes
    return total


def _seed_module_references(model: nn.Module, memo: dict[int, Any]) -> None:
    """Pre-seed ``memo`` so ``deepcopy`` shares module references, not pickles them.

    ``copy.deepcopy`` resolves objects without a registered copier through
    ``__reduce_ex__``, and ``types.ModuleType`` instances cannot be pickled:
    a model holding a config-module reference (Hydra/Lightning patterns) as a
    plain attribute made :func:`cow_clone` raise ``TypeError: cannot pickle
    'module' object`` (MKT-208). A module object is a process-global
    singleton, so the only sound "copy" is the reference itself; seeding the
    memo forces ``deepcopy`` to reuse it. Config trees nest such references
    inside plain containers and generic config objects (OmegaConf nodes,
    ``SimpleNamespace``, dataclass instances), so the walk recurses through
    those, guarded against reference cycles. Every other value is left to
    ``deepcopy``.
    """
    seen: set[int] = set()
    stack: list[Any] = [vars(module) for module in model.modules()]
    while stack:
        value = stack.pop()
        if isinstance(value, ModuleType):
            memo[id(value)] = value
        elif isinstance(value, (nn.Module, torch.Tensor)):
            # Submodules are covered by ``model.modules()``; tensors carry no
            # config state to scan.
            continue
        elif isinstance(value, dict):
            if id(value) in seen:
                continue
            seen.add(id(value))
            for key, item in value.items():
                stack.append(key)
                stack.append(item)
        elif isinstance(value, (list, tuple, set, frozenset)):
            if id(value) in seen:
                continue
            seen.add(id(value))
            stack.extend(value)
        else:
            # Config namespaces (OmegaConf nodes, ``SimpleNamespace``,
            # dataclass instances) nest module references inside their
            # instance ``__dict__``; walk it with the same cycle guard
            # (primitives and ``__slots__``-only objects have none).
            attrs = getattr(value, "__dict__", None)
            if isinstance(attrs, dict):
                stack.append(attrs)


def cow_clone(model: nn.Module) -> nn.Module:
    """Deep-copy ``model`` while sharing parameter and buffer storage.

    The returned clone is in eval mode with ``requires_grad=False`` on every
    parameter. Its module tree, non-tensor attributes, and ``forward`` code are
    independent of the source; only the registered tensor storage is shared and
    must be treated as read-only (see the module docstring).

    Tied parameters stay tied in the clone because the deep-copy memo maps each
    original parameter object to a single replacement.
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"cow_clone expects an nn.Module, got {type(model).__name__}")

    memo: dict[int, Any] = {}
    for parameter in model.parameters():
        memo[id(parameter)] = nn.Parameter(parameter.detach(), requires_grad=False)
    for buffer in model.buffers():
        # ``setdefault`` keeps a parameter replacement if a tensor is registered
        # as both a parameter and a buffer, which would otherwise downgrade the
        # parameter to a plain tensor.
        memo.setdefault(id(buffer), buffer.detach())
    # Module references cannot be deep-copied (they cannot be pickled); share
    # them instead so the deep-copy below never reaches the pickle path.
    _seed_module_references(model, memo)
    clone = copy.deepcopy(model, memo)
    clone.eval()
    for parameter in clone.parameters():
        parameter.requires_grad_(False)
    return clone


def own_module(module: nn.Module) -> nn.Module:
    """Materialize an independent copy of one module, including its tensors.

    Use this for the one-module copy-on-write step before a pass mutates that
    module in place. Accepts any module (leaf submodule, container, or
    ``GraphModule``); the result never shares storage with ``module``.
    """
    if not isinstance(module, nn.Module):
        raise TypeError(f"own_module expects an nn.Module, got {type(module).__name__}")
    memo: dict[int, Any] = {}
    # Same unpicklable-safe path as ``cow_clone``: module references are
    # shared, everything else (including every tensor) is copied.
    _seed_module_references(module, memo)
    return copy.deepcopy(module, memo)
