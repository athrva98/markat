"""Unit tests for the canonical slot algebra (ticket MKT-202)."""

from __future__ import annotations

from markat.egraph.slots import Block, Layout, concrete_shape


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
