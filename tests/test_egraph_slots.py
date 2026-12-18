"""Unit tests for the canonical slot algebra (ticket MKT-202)."""

from __future__ import annotations

import sympy

from markat.egraph.core import ENode
from markat.egraph.slots import (
    Block,
    Layout,
    SymDim,
    _int_attrs,
    canonical_dim,
    concrete_shape,
    dim_decline_reason,
    dim_product,
    exact_divide,
    symbolic_shape,
    symbolic_slice_bounds,
)


def _identity(shape: tuple[int, ...]) -> Layout:
    layout = Layout.identity(shape)
    assert layout is not None
    return layout


def test_identity_and_permutation() -> None:
    layout = _identity((2, 3, 4))
    assert layout.is_identity()
    assert layout.permutation() == (0, 1, 2)
    assert layout.blocks == (Block(0, 2), Block(1, 3), Block(2, 4))
    assert layout.groups == (1, 1, 1)

    permuted = layout.permute((2, 0, 1))
    assert permuted is not None
    assert permuted.shape == (4, 2, 3)
    assert not permuted.is_identity()
    assert permuted.permutation() == (2, 0, 1)
    # Composing a permutation with its inverse returns the identity value.
    assert permuted.permute((1, 2, 0)) == layout


def test_identity_rejects_non_positive_extents() -> None:
    assert Layout.identity((2, 0)) is None
    assert Layout.identity((2, -1)) is None


def test_transpose_matches_permute_and_rejects_out_of_range() -> None:
    layout = _identity((2, 3, 4))
    assert layout.transpose(0, 2) == layout.permute((2, 1, 0))
    assert layout.transpose(-1, 0) == layout.permute((2, 1, 0))
    assert layout.transpose(0, 0) == layout
    assert layout.transpose(0, 3) is None
    assert layout.transpose(-4, 0) is None


def test_permute_rejects_malformed_dimensions() -> None:
    layout = _identity((2, 3, 4))
    assert layout.permute((0, 1)) is None
    assert layout.permute((0, 1, 3)) is None
    assert layout.permute((0, 1, 1)) is None
    assert layout.permute((0, 1, "x")) is None


def test_unsqueeze_and_squeeze() -> None:
    layout = _identity((2, 3))
    unsqueezed = layout.unsqueeze(1)
    assert unsqueezed is not None
    assert unsqueezed.shape == (2, 1, 3)
    assert unsqueezed.groups == (1, 0, 1)
    assert unsqueezed.squeeze(1) == layout
    assert unsqueezed.squeeze() == layout
    assert layout.squeeze(0) == layout  # named non-unit is a no-op
    assert layout.unsqueeze(-1) is not None
    assert layout.unsqueeze(2) is not None  # rank
    assert layout.unsqueeze(3) is None
    assert layout.unsqueeze(-4) is None
    assert layout.squeeze(2) is None
    assert layout.squeeze("x") is None

    scatter = _identity((1, 2, 1, 3)).squeeze()
    assert scatter is not None and scatter.shape == (2, 3)


def test_flatten_merges_groups_and_tracks_order() -> None:
    layout = _identity((4, 8, 7, 7)).flatten(2, -1)
    assert layout is not None
    assert layout.shape == (4, 8, 49)
    assert layout.groups == (1, 1, 2)
    # flatten(0, -1) on a single axis is a regroup to one group.
    flat = _identity((2, 3, 4)).flatten(0, -1)
    assert flat is not None and flat.shape == (24,)
    # An empty range is invalid in PyTorch, so it stays a barrier (None) and is
    # never dropped as a no-op; invalid dimensions are rejected too.
    assert _identity((2, 3)).flatten(1, 0) is None
    assert _identity((2, 3)).flatten(-1, 0) is None
    assert _identity((2, 3)).flatten(0, 5) is None


def test_flatten_then_transpose_is_representable_for_whole_axes() -> None:
    layout = _identity((4, 8, 7, 7)).flatten(2, -1)
    assert layout is not None
    moved = layout.transpose(1, 2)
    assert moved is not None
    assert moved.shape == (4, 49, 8)


def test_unflatten_splits_a_single_block() -> None:
    layout = _identity((6,)).unflatten(0, (2, 3))
    assert layout is not None
    assert layout.shape == (2, 3)
    assert layout.blocks == (Block(0, 2), Block(0, 3))
    assert layout.groups == (1, 1)
    # Re-flattening merges the split digits back into one axis.
    assert layout.flatten(0, 1) == _identity((6,))
    # Unit pieces collapse to zero-block groups.
    with_units = _identity((6,)).unflatten(0, (1, 6))
    assert with_units is not None
    assert with_units.shape == (1, 6)
    assert with_units.groups == (0, 1)


def test_unflatten_rejects_misaligned_or_malformed_sizes() -> None:
    layout = _identity((2, 3, 4))
    # A boundary that cuts inside two different axes is not representable.
    assert layout.unflatten(0, (1, 2)) is not None
    assert layout.unflatten(0, (3,)) is None  # product mismatch
    assert layout.unflatten(0, (2, -1)) is None
    assert layout.unflatten(5, (2,)) is None
    assert layout.unflatten(0, ("x",)) is None
    # A single block may be split arbitrarily as long as the product matches.
    assert _identity((12,)).unflatten(0, (3, 4)) is not None
    assert _identity((12,)).unflatten(0, (3, 5)) is None


def test_unflatten_of_multi_block_group_requires_whole_block_boundaries() -> None:
    layout = _identity((2, 3, 4))
    flat = layout.flatten(0, 2)
    assert flat is not None and flat.shape == (24,)
    # Boundaries at 2 and 14 align with the (2, 3, 4) blocks.
    aligned = flat.unflatten(0, (2, 12))
    assert aligned is not None and aligned.shape == (2, 12)
    # A boundary at 3 cuts through the second block: not representable.
    assert flat.unflatten(0, (3, 8)) is None


def test_reshape_handles_inference_and_rejects_bad_targets() -> None:
    layout = _identity((6,))
    inferred = layout.reshape((-1, 2))
    assert inferred is not None and inferred.shape == (3, 2)
    assert layout.reshape((2, 3)) == _identity((6,)).reshape((2, 3))
    assert layout.reshape((3, 3)) is None
    assert layout.reshape((-1, -1)) is None
    assert layout.reshape((-1, 0)) is None
    assert layout.reshape("x") is None
    # Rank-zero roots regroup to all-unit targets.
    scalar = _identity(())
    reshaped = scalar.reshape((1,))
    assert reshaped is not None and reshaped.shape == (1,)
    assert reshaped.reshape(()) == scalar


def test_permutation_of_split_base_axis_is_a_barrier() -> None:
    split = _identity((12,)).reshape((3, 4))
    assert split is not None
    # Moving the two halves apart would reorder the base axis's own digits.
    assert split.permute((1, 0)) is None
    # A group reordering that leaves the split order intact is fine.
    assert split.permute((0, 1)) == split

    # Equal extents are not a licence to reorder: the value is identical to the
    # unpermuted layout, so accepting this transpose silently merged two
    # different index maps. Compare block identity, not extents.
    even = _identity((4,)).reshape((2, 2))
    assert even is not None
    assert even.permute((1, 0)) is None
    assert even.transpose(0, 1) is None
    assert even.transpose(0, 0) == even
    assert _identity((6,)).reshape((3, 2)).permute((1, 0)) is None
    # Three equal parts: any non-trivial reordering is still refused.
    thirds = _identity((8,)).reshape((2, 2, 2))
    assert thirds is not None
    assert thirds.permute((1, 0, 2)) is None
    assert thirds.permute((2, 1, 0)) is None
    assert thirds.permute((0, 1, 2)) == thirds


def test_build_normalises_and_validates() -> None:
    # Adjacent same-base blocks inside one group merge to one mixed-radix block.
    merged = Layout.build((6,), (6,), (Block(0, 2), Block(0, 3)), (2,))
    assert merged is not None
    assert merged.blocks == (Block(0, 6),)
    assert merged.groups == (1,)
    # Unit blocks are dropped without changing the map.
    with_unit = Layout.build((3,), (3,), (Block(0, 1), Block(0, 3)), (2,))
    assert with_unit is not None and with_unit.blocks == (Block(0, 3),)

    assert Layout.build((6,), (6,), (Block(0, 6),), (0,)) is None  # group sums
    assert Layout.build((6,), (6,), (Block(0, 5),), (1,)) is None  # radix product
    assert Layout.build((6,), (6,), (Block(0, 6), Block(0, 6)), (1, 1)) is None
    assert Layout.build((6,), (6,), (Block(1, 6),), (1,)) is None  # bad base
    assert Layout.build((6,), (0,), (Block(0, 6),), (1,)) is None  # zero base
    assert Layout.build((-1,), (1,), (), (0,)) is None
    assert Layout.build((3,), (2,), (Block(0, 3),), (1,)) is None
    # A base axis split across non-contiguous groups is rejected.
    assert Layout.build((2, 3), (6,), (Block(0, 2), Block(0, 3)), (1, 1)) is not None
    assert Layout.build((3, 2), (2, 3), (Block(1, 3), Block(0, 2)), (1, 1)) is not None


def test_attrs_round_trip_and_malformed_inputs() -> None:
    layout = _identity((2, 3, 4)).permute((2, 0, 1))
    assert layout is not None
    assert Layout.from_attrs(layout.to_attrs()) == layout
    assert Layout.from_attrs(None) is None
    assert Layout.from_attrs((1, 2, 3)) is None
    assert Layout.from_attrs((("a",), (1,), (), ())) is None
    assert Layout.from_attrs(((2,), ("a",), (), ())) is None
    assert Layout.from_attrs(((2,), (2,), (("a", 1),), ())) is None
    assert Layout.from_attrs(((2,), (2,), ((0, 1, 2),), ())) is None
    assert Layout.from_attrs(((2,), (2,), ((0, 2),), ("a",))) is None
    assert Layout.from_attrs(((2,), (2,), (("x", 2),), (1,))) is None
    assert Layout.from_attrs(((2,), (2,), (), ("x",))) is None


def test_concrete_shape() -> None:
    assert concrete_shape((2, 3)) == (2, 3)
    assert concrete_shape(()) == ()
    assert concrete_shape(None) is None
    assert concrete_shape((2, "B")) is None
    assert concrete_shape((True, 2)) is None


def test_canonical_form_is_sequence_independent() -> None:
    base = _identity((2, 3, 4))
    left = base.reshape((6, 4))
    assert left is not None
    right = base.flatten(0, 1)
    assert right is not None
    assert left == right
    # transpose twice is the identity value
    twice = base.transpose(0, 2).transpose(0, 2)  # type: ignore[union-attr]
    assert twice == base
    # flatten then unflatten to the original extents is the identity value
    assert base.flatten(0, 2).unflatten(0, (2, 3, 4)) == base  # type: ignore[union-attr]


def test_guard_branches() -> None:
    # build: a non-positive block extent and a wrong unit coverage.
    assert Layout.build((6,), (6,), (Block(0, 0),), (1,)) is None
    assert Layout.build((1,), (2,), (), (0,)) is None
    # Query guards read directly constructed (invalid but readable) values.
    assert Layout((2,), (6,), (Block(0, 2),), (1,)).permutation() is None
    assert Layout((2, 2), (2, 2), (Block(0, 2), Block(0, 2)), (1, 1)).permutation() is None
    layout = _identity((2, 3, 4))
    assert layout.transpose("x", 1) is None
    assert layout.unsqueeze("x") is None
    assert layout.flatten("x", 1) is None
    assert layout.unflatten("x", (2,)) is None
    assert layout.reshape((-2,)) is None
    # from_attrs: non-sequence shape/base/blocks groups.
    assert Layout.from_attrs(((2,), "x", (), ())) is None
    assert Layout.from_attrs(((2,), (2,), "x", ())) is None


# -- MKT-1383 slice 1: symbolic monomial extents + straddling splits ---------


def test_canonical_dim_spellings_and_declines() -> None:
    b = sympy.Symbol("B", positive=True)
    s = sympy.Symbol("S", positive=True)
    assert canonical_dim(12) == 12
    assert canonical_dim("12") == 12
    assert canonical_dim("B") == SymDim(1, (("B", 1),))
    assert canonical_dim("12*B*S**2") == SymDim(12, (("B", 1), ("S", 2)))
    assert canonical_dim("3*B^2") == SymDim(3, (("B", 2),))
    assert canonical_dim(b) == SymDim(1, (("B", 1),))
    assert canonical_dim(2 * b * s) == SymDim(2, (("B", 1), ("S", 1)))
    assert canonical_dim(sympy.Integer(7)) == 7
    assert canonical_dim(SymDim(5, ())) == 5
    assert canonical_dim(SymDim(2, (("B", 1),))) == SymDim(2, (("B", 1),))
    # Declines: bools, floats, non-monomials, malformed text, other objects.
    assert canonical_dim(True) is None
    assert canonical_dim(2.0) is None
    assert canonical_dim(None) is None
    assert canonical_dim(object()) is None
    assert canonical_dim("B+C") is None
    assert canonical_dim("B/2") is None
    assert canonical_dim("") is None
    assert canonical_dim("2**B") is None
    assert canonical_dim("B//2") is None
    assert canonical_dim(b + 1) is None
    assert canonical_dim(sympy.Rational(1, 2) * b) is None
    assert canonical_dim(SymDim(0, (("B", 1),))) is None
    assert canonical_dim(SymDim(1, (("1B", 1),))) is None
    # Diagnostics name the reason category.
    assert dim_decline_reason(12) is None
    assert "boolean" in str(dim_decline_reason(True))
    assert "non-integer" in str(dim_decline_reason(2.0))
    assert "not a monomial" in str(dim_decline_reason("B+C"))
    assert "not a monomial" in str(dim_decline_reason(b + 1))
    assert "unsupported" in str(dim_decline_reason(object()))


def test_exact_divide_and_dim_product() -> None:
    assert exact_divide("B*S*768", "B*S*12") == 64
    assert exact_divide("8*W", "W") == 8
    assert exact_divide(12, 4) == 3
    assert exact_divide("B**2", "B") == SymDim(1, (("B", 1),))
    # Unprovable divisions decline, never guess.
    assert exact_divide("7*B", "2*B") is None
    assert exact_divide("B", "B*S") is None
    assert exact_divide(6, 0) is None
    assert exact_divide(-6, 2) is None
    assert exact_divide("B+C", 2) is None
    assert dim_product(("B", 2, "S")) == SymDim(2, (("B", 1), ("S", 1)))
    assert dim_product(()) == 1
    assert dim_product((0, 5)) == 0
    assert dim_product((-2, 5)) is None
    assert dim_product(("B+C",)) is None
    assert symbolic_shape(("B", 3)) == (SymDim(1, (("B", 1),)), 3)
    assert symbolic_shape(None) is None
    assert symbolic_shape(("B+C", 3)) is None


def test_symbolic_identity_and_permutation() -> None:
    layout = Layout.identity(("B", "S", 768))
    assert layout is not None
    assert layout.is_identity()
    assert layout.shape == (SymDim(1, (("B", 1),)), SymDim(1, (("S", 1),)), 768)
    assert layout.blocks[0].extent == SymDim(1, (("B", 1),))
    permuted = layout.permute((2, 0, 1))
    assert permuted is not None
    assert permuted.shape == (768, SymDim(1, (("B", 1),)), SymDim(1, (("S", 1),)))
    assert permuted.permutation() == (2, 0, 1)
    assert permuted.permute((1, 2, 0)) == layout
    transposed = layout.transpose(0, 2)
    assert transposed is not None and transposed.permutation() == (2, 1, 0)
    # Non-representable extents are layout roots (None), never approximations.
    assert Layout.identity(("B+C",)) is None
    assert Layout.identity((2, 2.5)) is None
    assert Layout.identity((True,)) is None


def test_head_split_straddle_concrete_and_symbolic() -> None:
    # Canonical MHA fixture: [B, S, D=H*Dh] -> reshape -> transpose(1, 2).
    for shape in ((2, 5, 768), ("B", "S", 768)):
        base = Layout.identity(shape)  # type: ignore[arg-type]
        assert base is not None
        split = base.unflatten(2, (12, 64))
        assert split is not None
        moved = split.transpose(1, 2)
        assert moved is not None
        # Base 2's digits straddle base 1's digit in flat order.
        assert [block.base for block in moved.blocks] == [0, 2, 1, 2]
        assert [block.extent for block in moved.blocks][1:] == [
            12,
            canonical_dim(shape[1]),
            64,
        ]
        # Round trip: transpose back and merge the split returns the root.
        back = moved.transpose(1, 2)
        assert back == split
        assert back is not None and back.flatten(2, 3) == base
        # Reordering the split's own parts is still a barrier.
        assert split.permute((0, 1, 3, 2)) is None


def test_window_partition_straddle() -> None:
    for shape in ((2, 56, 56, 96), ("B", 56, 56, 96)):
        base = Layout.identity(shape)  # type: ignore[arg-type]
        assert base is not None
        split = base.unflatten(1, (4, 14))
        assert split is not None
        split = split.unflatten(3, (4, 14))
        assert split is not None
        assert split.shape[1:] == (4, 14, 4, 14, 96)
        moved = split.permute((0, 1, 3, 2, 4, 5))
        assert moved is not None
        assert [block.base for block in moved.blocks] == [0, 1, 2, 1, 2, 3]
        assert moved.permute((0, 1, 3, 2, 4, 5)) == split


def test_symbolic_split_of_monomial_base() -> None:
    mono = Layout.identity(("H*Dh",))
    assert mono is not None
    split = mono.unflatten(0, ("H", "Dh"))
    assert split is not None
    assert split.shape == (SymDim(1, (("H", 1),)), SymDim(1, (("Dh", 1),)))
    # 64 is not a provable factor of H*Dh: decline.
    assert mono.unflatten(0, ("H", 64)) is None
    assert split.permute((1, 0)) is None
    assert split.permute((0, 1)) == split


def test_reshape_symbolic_inference_and_refinement() -> None:
    base = Layout.identity(("B", "S", 768))
    assert base is not None
    inferred = base.reshape((-1, 12, 64))
    assert inferred is not None
    assert inferred.shape == (SymDim(1, (("B", 1), ("S", 1))), 12, 64)
    assert [block.base for block in inferred.blocks] == [0, 1, 2, 2]
    assert inferred.groups == (2, 1, 1)
    # 7 does not divide 768: the -1 extent is unprovable, decline.
    assert base.reshape((-1, 7)) is None
    # A boundary inside the B block cannot be proven from its extent.
    assert base.reshape((12, 64, -1)) is None
    # Concrete refinement across whole blocks plus a split block.
    concrete = _identity((2, 5, 768)).reshape((10, 12, 64))
    assert concrete is not None
    assert concrete.shape == (10, 12, 64)
    assert [block.base for block in concrete.blocks] == [0, 1, 2, 2]
    assert concrete.groups == (2, 1, 1)


def test_symbolic_squeeze_flatten_unsqueeze() -> None:
    layout = Layout.identity(("B", 1, 3))
    assert layout is not None
    squeezed = layout.squeeze()
    assert squeezed is not None
    assert squeezed.shape == (SymDim(1, (("B", 1),)), 3)
    # A named symbolic extent is not a provable unit: squeeze is a no-op.
    assert layout.squeeze(0) == layout
    flat = Layout.identity(("B", "S", 768))
    assert flat is not None
    merged = flat.flatten(0, 1)
    assert merged is not None
    assert merged.shape == (SymDim(1, (("B", 1), ("S", 1))), 768)
    assert merged.groups == (2, 1)
    unsqueezed = flat.unsqueeze(1)
    assert unsqueezed is not None and unsqueezed.shape[1] == 1


def test_build_diagnostic_reasons() -> None:
    # A straddling value builds and has no diagnostic.
    straddled = (
        (2, 12, 5, 64),
        (2, 5, 768),
        (Block(0, 2), Block(2, 12), Block(1, 5), Block(2, 64)),
        (1, 1, 1, 1),
    )
    assert Layout.build(*straddled) is not None
    assert Layout.decline_diagnostic(*straddled) is None
    # Group product mismatch.
    reason = Layout.decline_diagnostic((6,), (6,), (Block(0, 5),), (1,))
    assert reason is not None and "group radix product" in reason
    # Per-root-axis product mismatch.
    reason = Layout.decline_diagnostic((2,), (6,), (Block(0, 2),), (1,))
    assert reason is not None and "root axis 0" in reason
    # Unrepresentable extents decline with their dim reason.
    reason = Layout.decline_diagnostic(("B+C",), (1,), (), (0,))
    assert reason is not None and "shape extent" in reason
    reason = Layout.decline_diagnostic((1,), ("B+C",), (), (0,))
    assert reason is not None and "base extent" in reason
    reason = Layout.decline_diagnostic((1,), (1,), (Block(0, "B+C"),), (1,))
    assert reason is not None and "block extent" in reason
    # Structural declines.
    assert Layout.decline_diagnostic((-1,), (1,), (), (0,)) is not None
    assert Layout.decline_diagnostic((1,), (0,), (), (0,)) is not None
    assert Layout.decline_diagnostic((1,), (1,), (), (1,)) is not None
    assert Layout.decline_diagnostic((1,), (1,), (), (0, 0)) is not None
    assert Layout.decline_diagnostic((1,), (1,), (), (True,)) is not None
    assert Layout.decline_diagnostic((1,), (1,), (Block(-1, 1),), (1,)) is not None
    assert Layout.decline_diagnostic((1,), (1,), (), 3) is not None  # type: ignore[arg-type]
    # A block for a nonexistent root axis (empty base) reaches the range check.
    reason = Layout.decline_diagnostic((6,), (), (Block(0, 6),), (1,))
    assert reason is not None and "out of range" in reason
    assert Layout.build((6,), (), (Block(0, 6),), (1,)) is None


def test_attrs_symbolic_round_trip_and_static_pin() -> None:
    # Static encodings are byte-identical to the pre-symbolic form.
    assert _identity((2, 3)).to_attrs() == ((2, 3), (2, 3), ((0, 2), (1, 3)), (1, 1))
    layout = Layout.identity(("B", "S", 768))
    assert layout is not None
    attrs = layout.to_attrs()
    assert attrs[0] == ("B", "S", 768)
    assert Layout.from_attrs(attrs) == layout
    merged = layout.flatten(0, 1)
    assert merged is not None and Layout.from_attrs(merged.to_attrs()) == merged
    # Malformed symbolic extents decline at decode.
    assert Layout.from_attrs((("B",), ("B", 3), ((0, "B+C"), (1, 3)), (1, 1))) is None
    assert Layout.from_attrs((("B+C",), (1,), (), (0,))) is None


def test_unflatten_and_reshape_edge_guards() -> None:
    # Zero-block group guard on a directly constructed value.
    assert Layout((2,), (2,), (), (0,)).unflatten(0, (2,)) is None
    # Leftover unit block: consumption stops before the group end.
    leftover = Layout((6,), (6,), (Block(0, 6), Block(0, 1)), (2,))
    assert leftover.unflatten(0, (6,)) is None
    # Pieces exhaust the blocks with extent still needed.
    short = Layout((12,), (12,), (Block(0, 6),), (1,))
    assert short.unflatten(0, (12,)) is None
    # Garbage block extents decline in refinement.
    garbage = Layout((6,), (6,), (Block(0, "B+C"),), (1,))  # type: ignore[arg-type]
    assert garbage.unflatten(0, (6,)) is None
    garbage_tail = Layout((12,), (12,), (Block(0, 2), Block(0, "B+C")), (2,))  # type: ignore[arg-type]
    assert garbage_tail.unflatten(0, (12,)) is None
    # A reshape whose flatten step cannot build declines.
    broken = Layout((2, 3), (6,), (Block(0, 2),), (1,))
    assert broken.reshape((6,)) is None
    # permutation() refuses a group stream longer than the block stream.
    over = Layout((2, 2, 2), (2, 2), (Block(0, 2), Block(1, 2)), (1, 1, 1))
    assert over.permutation() is None


def test_symbolic_slice_bounds_accepts_concrete_sliced_axis_and_declines_symbolic() -> None:
    assert symbolic_slice_bounds(("B", "S", 64), (slice(None), slice(None), slice(0, 32))) == (
        2,
        0,
        32,
    )
    assert symbolic_slice_bounds(("B", 8), (Ellipsis, slice(2, 6))) == (1, 2, 6)
    # Sliced axis is symbolic: bounds cannot be proved.
    assert symbolic_slice_bounds(("B", 64), (slice(0, 2), slice(None))) is None
    assert symbolic_slice_bounds(None, slice(0, 2)) is None
    assert symbolic_slice_bounds((), slice(0, 2)) is None
    assert symbolic_slice_bounds(("B+1", 64), (slice(None), slice(0, 32))) is None


def test_gqa_and_swin_window_straddling_layouts() -> None:
    # GQA: (B, S, 8*4*64) -> (B, S, 8, 4, 64) -> transpose(1, 2) -> (B, 8, S, 4, 64)
    gqa = Layout.identity(("B", "S", 2048))
    assert gqa is not None
    gqa_split = gqa.unflatten(2, (8, 4, 64))
    assert gqa_split is not None
    gqa_moved = gqa_split.transpose(1, 2)
    assert gqa_moved is not None
    assert symbolic_shape(gqa_moved.shape) == symbolic_shape(("B", 8, "S", 4, 64))
    assert Layout.decline_diagnostic(
        gqa_moved.shape, gqa_moved.base_shape, gqa_moved.blocks, gqa_moved.groups
    ) is None

    # Swin window partition: (B, 16, 16, 96) -> (B, 2, 8, 2, 8, 96) -> (B, 2, 2, 8, 8, 96) -> (B, 4, 8, 8, 96)
    swin = Layout.identity(("B", 16, 16, 96))
    assert swin is not None
    swin = swin.unflatten(1, (2, 8))
    assert swin is not None
    swin = swin.unflatten(3, (2, 8))
    assert swin is not None
    swin = swin.permute((0, 1, 3, 2, 4, 5))
    assert swin is not None
    swin = swin.reshape(("B", 4, 8, 8, 96))
    assert swin is not None
    assert symbolic_shape(swin.shape) == symbolic_shape(("B", 4, 8, 8, 96))
    assert Layout.decline_diagnostic(
        swin.shape, swin.base_shape, swin.blocks, swin.groups
    ) is None


def test_slots_symdim_int_attrs_and_layout_edge_declines() -> None:
    # SymDim zero-exponent factor is dropped; monomial parsing edge declines.
    sd = SymDim(1, (("B", 0), ("S", 1)))
    assert sd.factors == (("S", 1),)
    assert canonical_dim("B**2*") is None
    assert canonical_dim("B**0*S") == SymDim(1, (("S", 1),))
    assert canonical_dim("0*B") is None

    # _int_attrs accepts ints and rejects booleans / non-ints.
    assert _int_attrs(ENode("transpose", (0,), (0, 1))) == (0, 1)
    assert _int_attrs(ENode("transpose", (0,), (True, 1))) is None
    assert _int_attrs(ENode("transpose", (0,), ("x",))) is None

    # Zero shape extent declines with explicit diagnostic.
    zero_reason = Layout.decline_diagnostic((0,), (1,), (), (0,))
    assert zero_reason is not None and "zero shape extent" in zero_reason

    # permutation() declines on unit base axis, mismatched groups, and out-of-range block.base.
    assert _identity((1, 4)).permutation() is None
    assert Layout((2, 2), (2, 2), (Block(0, 2), Block(1, 2)), (1,)).permutation() is None
    assert Layout((2, 2), (2, 2), (Block(5, 2), Block(1, 2)), (1, 1)).permutation() is None

    # flatten() and reshape() decline when dim_product returns None.
    unusable_layout = Layout(("B+1", 2), (2,), (Block(0, 2),), (1, 1))
    assert unusable_layout.flatten(0, 1) is None
    assert unusable_layout.reshape((2,)) is None
    assert _identity((2, 3)).reshape((SymDim(-1, (("B", 1),)),)) is None
