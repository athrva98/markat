//! Unit tests for the canonical slot algebra (ticket MKT-202).

use markat_egraph_rs::slots::{Block, Layout};

fn identity(shape: &[i64]) -> Layout {
    Layout::identity(shape).expect("identity layout")
}

#[test]
fn identity_and_permutation() {
    let layout = identity(&[2, 3, 4]);
    assert!(layout.is_identity());
    assert_eq!(layout.permutation(), Some(vec![0, 1, 2]));
    assert_eq!(
        layout.blocks,
        vec![
            Block { base: 0, extent: 2 },
            Block { base: 1, extent: 3 },
            Block { base: 2, extent: 4 }
        ]
    );
    let permuted = layout.permute(&[2, 0, 1]).unwrap();
    assert_eq!(permuted.shape, vec![4, 2, 3]);
    assert!(!permuted.is_identity());
    assert_eq!(permuted.permutation(), Some(vec![2, 0, 1]));
    assert_eq!(permuted.permute(&[1, 2, 0]), Some(layout));
}

#[test]
fn identity_rejects_non_positive_extents() {
    assert!(Layout::identity(&[2, 0]).is_none());
    assert!(Layout::identity(&[2, -1]).is_none());
}

#[test]
fn transpose_matches_permute_and_rejects_out_of_range() {
    let layout = identity(&[2, 3, 4]);
    assert_eq!(layout.transpose(0, 2), layout.permute(&[2, 1, 0]));
    assert_eq!(layout.transpose(-1, 0), layout.permute(&[2, 1, 0]));
    assert_eq!(layout.transpose(0, 0), Some(layout.clone()));
    assert!(layout.transpose(0, 3).is_none());
    assert!(layout.transpose(-4, 0).is_none());
}

#[test]
fn permute_rejects_malformed_dimensions() {
    let layout = identity(&[2, 3, 4]);
    assert!(layout.permute(&[0, 1]).is_none());
    assert!(layout.permute(&[0, 1, 3]).is_none());
    assert!(layout.permute(&[0, 1, 1]).is_none());
}

#[test]
fn unsqueeze_and_squeeze() {
    let layout = identity(&[2, 3]);
    let unsqueezed = layout.unsqueeze(1).unwrap();
    assert_eq!(unsqueezed.shape, vec![2, 1, 3]);
    assert_eq!(unsqueezed.groups, vec![1, 0, 1]);
    assert_eq!(unsqueezed.squeeze(Some(1)), Some(layout.clone()));
    assert_eq!(unsqueezed.squeeze(None), Some(layout.clone()));
    assert_eq!(layout.squeeze(Some(0)), Some(layout.clone()));
    assert!(layout.unsqueeze(-1).is_some());
    assert!(layout.unsqueeze(2).is_some());
    assert!(layout.unsqueeze(3).is_none());
    assert!(layout.unsqueeze(-4).is_none());
    assert!(layout.squeeze(Some(2)).is_none());

    let scatter = identity(&[1, 2, 1, 3]).squeeze(None).unwrap();
    assert_eq!(scatter.shape, vec![2, 3]);
}

#[test]
fn flatten_merges_groups_and_tracks_order() {
    let layout = identity(&[4, 8, 7, 7]).flatten(2, -1).unwrap();
    assert_eq!(layout.shape, vec![4, 8, 49]);
    assert_eq!(layout.groups, vec![1, 1, 2]);
    let flat = identity(&[2, 3, 4]).flatten(0, -1).unwrap();
    assert_eq!(flat.shape, vec![24]);
    // An empty range raises in PyTorch, so it is a barrier, not a no-op.
    assert!(identity(&[2, 3]).flatten(1, 0).is_none());
    assert!(identity(&[2, 3]).flatten(-1, 0).is_none());
    assert!(identity(&[2, 3]).flatten(0, 5).is_none());

    let moved = layout.transpose(1, 2).unwrap();
    assert_eq!(moved.shape, vec![4, 49, 8]);
}

#[test]
fn unflatten_splits_a_single_block() {
    let layout = identity(&[6]).unflatten(0, &[2, 3]).unwrap();
    assert_eq!(layout.shape, vec![2, 3]);
    assert_eq!(
        layout.blocks,
        vec![Block { base: 0, extent: 2 }, Block { base: 0, extent: 3 }]
    );
    assert_eq!(layout.groups, vec![1, 1]);
    assert_eq!(layout.flatten(0, 1), Some(identity(&[6])));
    let with_units = identity(&[6]).unflatten(0, &[1, 6]).unwrap();
    assert_eq!(with_units.shape, vec![1, 6]);
    assert_eq!(with_units.groups, vec![0, 1]);
}

#[test]
fn unflatten_rejects_misaligned_or_malformed_sizes() {
    let layout = identity(&[2, 3, 4]);
    assert!(layout.unflatten(0, &[3]).is_none());
    assert!(layout.unflatten(0, &[2, -1]).is_none());
    assert!(layout.unflatten(5, &[2]).is_none());
    assert!(identity(&[12]).unflatten(0, &[3, 4]).is_some());
    assert!(identity(&[12]).unflatten(0, &[3, 5]).is_none());

    let flat = layout.flatten(0, 2).unwrap();
    assert_eq!(flat.unflatten(0, &[2, 12]).unwrap().shape, vec![2, 12]);
    assert!(flat.unflatten(0, &[3, 8]).is_none());
}

#[test]
fn reshape_handles_inference_and_rejects_bad_targets() {
    let layout = identity(&[6]);
    assert_eq!(layout.reshape(&[-1, 2]).unwrap().shape, vec![3, 2]);
    assert!(layout.reshape(&[3, 3]).is_none());
    assert!(layout.reshape(&[-1, -1]).is_none());
    assert!(layout.reshape(&[-1, 0]).is_none());
    assert!(layout.reshape(&[2, -1]).is_some());
    let scalar = identity(&[]);
    let reshaped = scalar.reshape(&[1]).unwrap();
    assert_eq!(reshaped.shape, vec![1]);
    assert_eq!(reshaped.reshape(&[]), Some(scalar));
}

#[test]
fn permutation_of_split_base_axis_is_a_barrier() {
    let split = identity(&[12]).reshape(&[3, 4]).unwrap();
    assert!(split.permute(&[1, 0]).is_none());
    assert_eq!(split.permute(&[0, 1]), Some(split));

    // Equal extents are not a licence to reorder: the value equals the
    // unpermuted layout while the index map differs, so composition must be
    // refused by comparing block identity, not extents.
    let even = identity(&[4]).reshape(&[2, 2]).unwrap();
    assert!(even.permute(&[1, 0]).is_none());
    assert!(even.transpose(0, 1).is_none());
    assert_eq!(even.transpose(0, 0), Some(even));
    assert!(identity(&[6])
        .reshape(&[3, 2])
        .unwrap()
        .permute(&[1, 0])
        .is_none());
    let thirds = identity(&[8]).reshape(&[2, 2, 2]).unwrap();
    assert!(thirds.permute(&[1, 0, 2]).is_none());
    assert!(thirds.permute(&[2, 1, 0]).is_none());
    assert_eq!(thirds.permute(&[0, 1, 2]), Some(thirds));
}

#[test]
fn build_normalises_and_validates() {
    let merged = Layout::build(
        vec![6],
        vec![6],
        vec![Block { base: 0, extent: 2 }, Block { base: 0, extent: 3 }],
        vec![2],
    )
    .unwrap();
    assert_eq!(merged.blocks, vec![Block { base: 0, extent: 6 }]);
    assert_eq!(merged.groups, vec![1]);

    assert!(Layout::build(
        vec![6],
        vec![6],
        vec![Block { base: 0, extent: 6 }],
        vec![0]
    )
    .is_none());
    assert!(Layout::build(
        vec![6],
        vec![6],
        vec![Block { base: 0, extent: 5 }],
        vec![1]
    )
    .is_none());
    assert!(Layout::build(
        vec![6],
        vec![6],
        vec![Block { base: 1, extent: 6 }],
        vec![1]
    )
    .is_none());
    assert!(Layout::build(vec![6], vec![0], vec![], vec![0]).is_none());
    assert!(Layout::build(vec![-1], vec![1], vec![], vec![0]).is_none());
}

#[test]
fn attrs_round_trip_and_malformed_inputs() {
    use markat_egraph_rs::egraph::Attr;

    let layout = identity(&[2, 3, 4]).permute(&[2, 0, 1]).unwrap();
    let attrs = layout.to_attrs();
    assert_eq!(Layout::from_attrs(&attrs), Some(layout));

    assert!(Layout::from_attrs(&[]).is_none());
    assert!(Layout::from_attrs(&[Attr::Tuple(vec![Attr::Int(2)])]).is_none());
    assert!(Layout::from_attrs(&[
        Attr::Tuple(vec![Attr::Str("x".into())]),
        Attr::Tuple(vec![Attr::Int(2)]),
        Attr::Tuple(vec![]),
        Attr::Tuple(vec![]),
    ])
    .is_none());
    assert!(Layout::from_attrs(&[
        Attr::Tuple(vec![Attr::Int(2)]),
        Attr::Tuple(vec![Attr::Int(2)]),
        Attr::Tuple(vec![Attr::Tuple(vec![Attr::Int(0)])]),
        Attr::Tuple(vec![Attr::Int(1)]),
    ])
    .is_none());
    assert!(Layout::from_attrs(&[
        Attr::Tuple(vec![Attr::Int(2)]),
        Attr::Tuple(vec![Attr::Int(2)]),
        Attr::Tuple(vec![Attr::Tuple(vec![Attr::Int(-1), Attr::Int(2)])]),
        Attr::Tuple(vec![Attr::Int(1)]),
    ])
    .is_none());
    assert!(Layout::from_attrs(&[
        Attr::Tuple(vec![Attr::Int(2)]),
        Attr::Tuple(vec![Attr::Int(2)]),
        Attr::Tuple(vec![]),
        Attr::Tuple(vec![Attr::Int(-1)]),
    ])
    .is_none());
}

#[test]
fn concrete_shape_rejects_symbolic_dims() {
    use markat_egraph_rs::egraph::Dim;
    use markat_egraph_rs::slots::concrete_shape;

    assert_eq!(
        concrete_shape(&Some(vec![Dim::Int(2), Dim::Int(3)])),
        Some(vec![2, 3])
    );
    assert_eq!(concrete_shape(&None), None);
    assert_eq!(
        concrete_shape(&Some(vec![Dim::Int(2), Dim::Other("B".into())])),
        None
    );
}
