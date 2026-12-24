//! Unit tests for the canonical slot algebra (ticket MKT-202).

use markat_egraph_rs::slots::{Block, Layout, SymDim};

fn identity(shape: &[i64]) -> Layout {
    let syms: Vec<SymDim> = shape.iter().map(|value| SymDim::Int(*value)).collect();
    Layout::identity(&syms).expect("identity layout")
}

fn ints(values: &[i64]) -> Vec<SymDim> {
    values.iter().map(|value| SymDim::Int(*value)).collect()
}

fn sym(text: &str) -> SymDim {
    SymDim::parse(text).expect("monomial")
}

fn block(base: usize, extent: i64) -> Block {
    Block {
        base,
        extent: SymDim::Int(extent),
    }
}

#[test]
fn identity_and_permutation() {
    let layout = identity(&[2, 3, 4]);
    assert!(layout.is_identity());
    assert_eq!(layout.permutation(), Some(vec![0, 1, 2]));
    assert_eq!(layout.blocks, vec![block(0, 2), block(1, 3), block(2, 4)]);
    let permuted = layout.permute(&[2, 0, 1]).unwrap();
    assert_eq!(permuted.shape, ints(&[4, 2, 3]));
    assert!(!permuted.is_identity());
    assert_eq!(permuted.permutation(), Some(vec![2, 0, 1]));
    assert_eq!(permuted.permute(&[1, 2, 0]), Some(layout));
}

#[test]
fn identity_rejects_non_positive_extents() {
    assert!(Layout::identity(&ints(&[2, 0])).is_none());
    assert!(Layout::identity(&ints(&[2, -1])).is_none());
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
    assert_eq!(unsqueezed.shape, ints(&[2, 1, 3]));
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
    assert_eq!(scatter.shape, ints(&[2, 3]));
}

#[test]
fn flatten_merges_groups_and_tracks_order() {
    let layout = identity(&[4, 8, 7, 7]).flatten(2, -1).unwrap();
    assert_eq!(layout.shape, ints(&[4, 8, 49]));
    assert_eq!(layout.groups, vec![1, 1, 2]);
    let flat = identity(&[2, 3, 4]).flatten(0, -1).unwrap();
    assert_eq!(flat.shape, ints(&[24]));
    // An empty range raises in PyTorch, so it is a barrier, not a no-op.
    assert!(identity(&[2, 3]).flatten(1, 0).is_none());
    assert!(identity(&[2, 3]).flatten(-1, 0).is_none());
    assert!(identity(&[2, 3]).flatten(0, 5).is_none());

    let moved = layout.transpose(1, 2).unwrap();
    assert_eq!(moved.shape, ints(&[4, 49, 8]));
}

#[test]
fn unflatten_splits_a_single_block() {
    let layout = identity(&[6]).unflatten(0, &ints(&[2, 3])).unwrap();
    assert_eq!(layout.shape, ints(&[2, 3]));
    assert_eq!(layout.blocks, vec![block(0, 2), block(0, 3)]);
    assert_eq!(layout.groups, vec![1, 1]);
    assert_eq!(layout.flatten(0, 1), Some(identity(&[6])));
    let with_units = identity(&[6]).unflatten(0, &ints(&[1, 6])).unwrap();
    assert_eq!(with_units.shape, ints(&[1, 6]));
    assert_eq!(with_units.groups, vec![0, 1]);
}

#[test]
fn unflatten_rejects_misaligned_or_malformed_sizes() {
    let layout = identity(&[2, 3, 4]);
    assert!(layout.unflatten(0, &ints(&[3])).is_none());
    assert!(layout.unflatten(0, &ints(&[2, -1])).is_none());
    assert!(layout.unflatten(5, &ints(&[2])).is_none());
    assert!(identity(&[12]).unflatten(0, &ints(&[3, 4])).is_some());
    assert!(identity(&[12]).unflatten(0, &ints(&[3, 5])).is_none());

    let flat = layout.flatten(0, 2).unwrap();
    assert_eq!(
        flat.unflatten(0, &ints(&[2, 12])).unwrap().shape,
        ints(&[2, 12])
    );
    assert!(flat.unflatten(0, &ints(&[3, 8])).is_none());
}

#[test]
fn reshape_handles_inference_and_rejects_bad_targets() {
    let layout = identity(&[6]);
    assert_eq!(
        layout.reshape(&ints(&[-1, 2])).unwrap().shape,
        ints(&[3, 2])
    );
    assert!(layout.reshape(&ints(&[3, 3])).is_none());
    assert!(layout.reshape(&ints(&[-1, -1])).is_none());
    assert!(layout.reshape(&ints(&[-1, 0])).is_none());
    assert!(layout.reshape(&ints(&[2, -1])).is_some());
    let scalar = identity(&[]);
    let reshaped = scalar.reshape(&ints(&[1])).unwrap();
    assert_eq!(reshaped.shape, ints(&[1]));
    assert_eq!(reshaped.reshape(&[]), Some(scalar));
}

#[test]
fn permutation_of_split_base_axis_is_a_barrier() {
    let split = identity(&[12]).reshape(&ints(&[3, 4])).unwrap();
    assert!(split.permute(&[1, 0]).is_none());
    assert_eq!(split.permute(&[0, 1]), Some(split));

    // Equal extents are not a licence to reorder: the value equals the
    // unpermuted layout while the index map differs, so composition must be
    // refused by comparing block identity, not extents.
    let even = identity(&[4]).reshape(&ints(&[2, 2])).unwrap();
    assert!(even.permute(&[1, 0]).is_none());
    assert!(even.transpose(0, 1).is_none());
    assert_eq!(even.transpose(0, 0), Some(even));
    assert!(identity(&[6])
        .reshape(&ints(&[3, 2]))
        .unwrap()
        .permute(&[1, 0])
        .is_none());
    let thirds = identity(&[8]).reshape(&ints(&[2, 2, 2])).unwrap();
    assert!(thirds.permute(&[1, 0, 2]).is_none());
    assert!(thirds.permute(&[2, 1, 0]).is_none());
    assert_eq!(thirds.permute(&[0, 1, 2]), Some(thirds));
}

#[test]
fn build_normalises_and_validates() {
    let merged = Layout::build(
        ints(&[6]),
        ints(&[6]),
        vec![block(0, 2), block(0, 3)],
        vec![2],
    )
    .unwrap();
    assert_eq!(merged.blocks, vec![block(0, 6)]);
    assert_eq!(merged.groups, vec![1]);

    assert!(Layout::build(ints(&[6]), ints(&[6]), vec![block(0, 6)], vec![0]).is_none());
    assert!(Layout::build(ints(&[6]), ints(&[6]), vec![block(0, 5)], vec![1]).is_none());
    assert!(Layout::build(ints(&[6]), ints(&[6]), vec![block(1, 6)], vec![1]).is_none());
    assert!(Layout::build(ints(&[6]), ints(&[0]), vec![], vec![0]).is_none());
    assert!(Layout::build(ints(&[-1]), ints(&[1]), vec![], vec![0]).is_none());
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

#[test]
fn symdim_parse_and_exact_divide() {
    assert_eq!(
        sym("B"),
        SymDim::Mono {
            coeff: 1,
            factors: vec![("B".into(), 1)]
        }
    );
    assert_eq!(SymDim::parse("12"), Some(SymDim::Int(12)));
    assert_eq!(SymDim::from(42), SymDim::Int(42));
    assert_eq!(SymDim::parse("12*B*S**2").unwrap().to_string(), "12*B*S**2");
    assert!(SymDim::parse("B+C").is_none());
    assert!(SymDim::parse("B/2").is_none());
    assert!(SymDim::parse("").is_none());
    assert!(SymDim::parse("2**B").is_none());
    // Exact division only where the monomials prove it.
    let total = sym("B*S*768");
    assert_eq!(total.exact_divide(&sym("B*S*12")), Some(SymDim::Int(64)));
    assert_eq!(sym("8*W").exact_divide(&sym("W")), Some(SymDim::Int(8)));
    assert_eq!(sym("7*B").exact_divide(&sym("2*B")), None);
    assert_eq!(sym("B").exact_divide(&sym("B*S")), None);
    assert_eq!(
        SymDim::Int(12).exact_divide(&SymDim::Int(4)),
        Some(SymDim::Int(3))
    );
}

#[test]
fn symbolic_identity_and_head_split() {
    let base = Layout::identity(&[sym("B"), sym("S"), SymDim::Int(768)]).unwrap();
    assert!(base.is_identity());
    let split = base.unflatten(2, &ints(&[12, 64])).unwrap();
    assert_eq!(
        split.shape,
        vec![sym("B"), sym("S"), SymDim::Int(12), SymDim::Int(64)]
    );
    // The head-split straddle: base 2's blocks surround base 1's block.
    let moved = split.transpose(1, 2).unwrap();
    assert_eq!(
        moved.shape,
        vec![sym("B"), SymDim::Int(12), sym("S"), SymDim::Int(64)]
    );
    let bases: Vec<usize> = moved.blocks.iter().map(|block| block.base).collect();
    assert_eq!(bases, vec![0, 2, 1, 2]);
    // Round trip back through the straddle returns the split value.
    assert_eq!(moved.transpose(1, 2), Some(split.clone()));
    assert_eq!(moved.transpose(1, 2).unwrap().flatten(2, 3), Some(base));
    // Reordering a split axis's own parts is still refused (origin guard).
    let halves = Layout::identity(&[sym("H*Dh")])
        .unwrap()
        .unflatten(0, &[sym("H"), sym("Dh")])
        .unwrap();
    assert!(halves.permute(&[1, 0]).is_none());
    assert_eq!(halves.permute(&[0, 1]), Some(halves));
}

#[test]
fn window_partition_straddle() {
    let split = identity(&[2, 56, 56, 96])
        .unflatten(1, &ints(&[4, 14]))
        .unwrap()
        .unflatten(3, &ints(&[4, 14]))
        .unwrap();
    assert_eq!(split.shape, ints(&[2, 4, 14, 4, 14, 96]));
    let moved = split.permute(&[0, 1, 3, 2, 4, 5]).unwrap();
    assert_eq!(moved.shape, ints(&[2, 4, 4, 14, 14, 96]));
    let bases: Vec<usize> = moved.blocks.iter().map(|block| block.base).collect();
    assert_eq!(bases, vec![0, 1, 2, 1, 2, 3]);
    assert_eq!(moved.permute(&[0, 1, 3, 2, 4, 5]), Some(split));
}

#[test]
fn symbolic_reshape_inference_and_decline() {
    let base = Layout::identity(&[sym("B"), sym("S"), SymDim::Int(768)]).unwrap();
    let inferred = base
        .reshape(&[SymDim::Int(-1), SymDim::Int(12), SymDim::Int(64)])
        .unwrap();
    assert_eq!(
        inferred.shape,
        vec![sym("B*S"), SymDim::Int(12), SymDim::Int(64)]
    );
    // 7 does not divide the coefficient 768: unprovable, decline.
    assert!(base.reshape(&[SymDim::Int(-1), SymDim::Int(7)]).is_none());
    // Splitting a monomial base into its factors is provable.
    let mono = Layout::identity(&[sym("H*Dh"), SymDim::Int(3)]).unwrap();
    let split = mono.unflatten(0, &[sym("H"), sym("Dh")]).unwrap();
    assert_eq!(split.shape, vec![sym("H"), sym("Dh"), SymDim::Int(3)]);
    assert!(mono.unflatten(0, &[sym("H"), SymDim::Int(64)]).is_none());
}

#[test]
fn decline_diagnostic_and_attrs_round_trip() {
    use markat_egraph_rs::egraph::Attr;
    // A straddling layout builds; a wrong per-axis product declines loudly.
    let ok = Layout::build(
        vec![sym("B"), SymDim::Int(12), sym("S"), SymDim::Int(64)],
        vec![sym("B"), sym("S"), SymDim::Int(768)],
        vec![
            Block {
                base: 0,
                extent: sym("B"),
            },
            Block {
                base: 2,
                extent: SymDim::Int(12),
            },
            Block {
                base: 1,
                extent: sym("S"),
            },
            Block {
                base: 2,
                extent: SymDim::Int(64),
            },
        ],
        vec![1, 1, 1, 1],
    );
    assert!(ok.is_some());
    let reason = Layout::decline_diagnostic(ints(&[6]), ints(&[6]), vec![block(0, 5)], vec![1])
        .expect("diagnostic");
    assert!(reason.contains("does not equal"), "{reason}");
    let axis_reason =
        Layout::decline_diagnostic(ints(&[2]), ints(&[6]), vec![block(0, 2)], vec![1])
            .expect("diagnostic");
    assert!(axis_reason.contains("root axis 0"), "{axis_reason}");

    // Symbolic attrs round-trip; concrete attrs stay plain integers.
    let layout = Layout::identity(&[sym("B"), SymDim::Int(3)]).unwrap();
    let attrs = layout.to_attrs();
    assert_eq!(Layout::from_attrs(&attrs), Some(layout));
    let concrete = identity(&[2, 3]).to_attrs();
    assert_eq!(
        concrete,
        vec![
            Attr::Tuple(vec![Attr::Int(2), Attr::Int(3)]),
            Attr::Tuple(vec![Attr::Int(2), Attr::Int(3)]),
            Attr::Tuple(vec![
                Attr::Tuple(vec![Attr::Int(0), Attr::Int(2)]),
                Attr::Tuple(vec![Attr::Int(1), Attr::Int(3)]),
            ]),
            Attr::Tuple(vec![Attr::Int(1), Attr::Int(1)]),
        ]
    );
}

#[test]
fn symdim_constructors_conversions_and_arithmetic() {
    use markat_egraph_rs::egraph::Dim;
    use markat_egraph_rs::slots::dim_product;

    // from_mono validation: non-positive coeff and invalid symbol names decline.
    assert_eq!(SymDim::from_mono(0, vec![("B".into(), 1)]), None);
    assert_eq!(SymDim::from_mono(-2, vec![("B".into(), 1)]), None);
    assert_eq!(SymDim::from_mono(1, vec![("1bad".into(), 1)]), None);
    assert_eq!(SymDim::from_mono(1, vec![("".into(), 1)]), None);

    // from_mono merges duplicate symbols and drops zero-exponent factors.
    assert_eq!(
        SymDim::from_mono(2, vec![("B".into(), 1), ("B".into(), 2)]),
        Some(sym("2*B**3"))
    );
    assert_eq!(
        SymDim::from_mono(3, vec![("B".into(), 0)]),
        Some(SymDim::Int(3))
    );

    // Trailing/leading '*' produces an empty token and declines.
    assert_eq!(SymDim::parse("B*"), None);
    assert_eq!(SymDim::parse("*B"), None);

    // to_dim, concrete, and From<i64> round-trip exact values.
    assert_eq!(SymDim::from(5_i64), SymDim::Int(5));
    assert_eq!(SymDim::Int(5).concrete(), Some(5));
    assert_eq!(sym("B").concrete(), None);
    assert_eq!(SymDim::Int(5).to_dim(), Dim::Int(5));
    assert_eq!(sym("2*B").to_dim(), Dim::Other("2*B".into()));

    // mul handles negatives, zeros, and shared symbolic factors.
    assert_eq!(SymDim::Int(-2).mul(&SymDim::Int(3)), None);
    assert_eq!(SymDim::Int(2).mul(&SymDim::Int(-3)), None);
    assert_eq!(SymDim::Int(0).mul(&sym("B")), Some(SymDim::Int(0)));
    assert_eq!(sym("B").mul(&SymDim::Int(0)), Some(SymDim::Int(0)));
    assert_eq!(sym("2*B*S").mul(&sym("3*B")), Some(sym("6*B**2*S")));

    // dim_product handles zero-coeff Mono and negative factors.
    let zero_mono = SymDim::Mono {
        coeff: 0,
        factors: vec![("B".into(), 1)],
    };
    assert_eq!(
        dim_product(&[zero_mono, SymDim::Int(4)]),
        Some(SymDim::Int(0))
    );
    assert_eq!(dim_product(&[SymDim::Int(-1), SymDim::Int(4)]), None);
}

#[test]
fn decline_diagnostic_and_reshape_and_attrs_edge_cases() {
    use markat_egraph_rs::egraph::Attr;

    // Zero shape extent, non-positive block extent, product overflow, and out-of-range base.
    let zero_shape = Layout::decline_diagnostic(ints(&[0]), ints(&[1]), vec![], vec![0])
        .expect("zero shape diagnostic");
    assert!(zero_shape.contains("zero shape"), "{zero_shape}");

    let non_pos_block =
        Layout::decline_diagnostic(ints(&[6]), ints(&[6]), vec![block(0, 0)], vec![1])
            .expect("non-positive block diagnostic");
    assert!(
        non_pos_block.contains("non-positive block"),
        "{non_pos_block}"
    );

    let overflow_block = Layout::decline_diagnostic(
        ints(&[1]),
        ints(&[1]),
        vec![block(0, i64::MAX), block(0, 2)],
        vec![2],
    )
    .expect("overflow diagnostic");
    assert!(overflow_block.contains("overflow"), "{overflow_block}");

    let bad_base = Layout::decline_diagnostic(
        ints(&[12]),
        ints(&[6]),
        vec![block(0, 6), block(1, 2)],
        vec![2],
    )
    .expect("out of range base diagnostic");
    assert!(bad_base.contains("out of range"), "{bad_base}");

    // Negative target dim other than -1 is rejected by reshape.
    assert!(identity(&[6]).reshape(&ints(&[-2, -3])).is_none());
    assert!(identity(&[6]).reshape(&ints(&[-2])).is_none());

    // Malformed non-tuple outer attrs and non-int/non-str inner attrs decline.
    assert!(Layout::from_attrs(&[
        Attr::Int(0),
        Attr::Tuple(vec![]),
        Attr::Tuple(vec![]),
        Attr::Tuple(vec![]),
    ])
    .is_none());
    assert!(Layout::from_attrs(&[
        Attr::Tuple(vec![]),
        Attr::Int(0),
        Attr::Tuple(vec![]),
        Attr::Tuple(vec![]),
    ])
    .is_none());
    assert!(Layout::from_attrs(&[
        Attr::Tuple(vec![]),
        Attr::Tuple(vec![]),
        Attr::Int(0),
        Attr::Tuple(vec![]),
    ])
    .is_none());
    assert!(Layout::from_attrs(&[
        Attr::Tuple(vec![Attr::float(1.0)]),
        Attr::Tuple(vec![Attr::Int(1)]),
        Attr::Tuple(vec![]),
        Attr::Tuple(vec![Attr::Int(0)]),
    ])
    .is_none());
}
