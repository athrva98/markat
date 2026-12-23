//! Tests for the native standard-cost pricing (`cost::price_nodes`) through
//! its public API, covering the branches the inline unit tests do not reach:
//! broadcast-batch matmul prefixes, sdpa batch broadcasting (compatible,
//! padded, and incompatible), the conv2d floor-division adjustment, select
//! and expand shape handling, activation pricing, layout materialisation
//! steps with unit axes, and the explicit decline paths. Expected values
//! follow the Python oracle in `pass_runner._make_enode_cost_fn` and
//! `cost_model.RooflineCostModel.matmul_flops` branch for branch.

use markat_egraph_rs::cost::{dtype_bytes, price_nodes, CostClass, CostContext, CostDim, CostNode};
use markat_egraph_rs::egraph::Attr;
use markat_egraph_rs::slots::{Block, Layout, SymDim};

fn ctx() -> CostContext {
    CostContext::new(
        vec![("B".to_string(), 3), ("S".to_string(), 5)],
        1e-9,
        1e-5,
        1e-7,
    )
}

fn class(shape: Option<Vec<CostDim>>, dtype: Option<&str>, is_const: bool) -> CostClass {
    CostClass {
        shape,
        dtype_tag: dtype.map(str::to_string),
        dtype_known: dtype.is_some(),
        is_const,
        // MKT-1382 summary fields: empty candidates disable every
        // epilogue/reformat term, preserving the legacy expected values.
        candidate_ops: Vec::new(),
        consumer_owners: 0,
    }
}

fn ints(values: &[i64]) -> Option<Vec<CostDim>> {
    Some(values.iter().map(|value| CostDim::Int(*value)).collect())
}

fn sym_ints(values: &[i64]) -> Vec<SymDim> {
    values.iter().map(|value| SymDim::Int(*value)).collect()
}

fn block(base: usize, extent: i64) -> Block {
    Block {
        base,
        extent: SymDim::Int(extent),
    }
}

fn node(op: &str, args: &[usize], attrs: Vec<Attr>) -> CostNode {
    CostNode {
        op: op.to_string(),
        args: args.to_vec(),
        attrs,
    }
}

fn price_one(case: &CostNode, classes: &[CostClass]) -> f64 {
    price_nodes(std::slice::from_ref(case), classes, &ctx())
        .unwrap()
        .swap_remove(0)
}

fn layout_price(layout: &Layout, shape: &[i64]) -> f64 {
    let classes = vec![class(ints(shape), Some("torch.float32"), false)];
    price_one(&node("layout", &[0], layout.to_attrs()), &classes)
}

#[test]
fn matmul_rank_one_left_operand_and_longer_right_batch_prefix() {
    let classes = vec![
        class(ints(&[8]), Some("torch.float32"), false), // 0: vector
        class(ints(&[8, 16]), Some("torch.float32"), false), // 1: matrix
        class(ints(&[4, 8]), Some("torch.float32"), false), // 2: matrix
        class(ints(&[2, 3, 8, 16]), Some("torch.float32"), false), // 3: batched
    ];
    let tie = 1e-5;
    // (8,) x (8,16): m defaults to 1 for a rank-1 left operand;
    // flops 2*1*16*8=256, mem (8+128+16)*4=608.
    assert_eq!(
        price_one(&node("matmul", &[0, 1], vec![]), &classes),
        (256.0 + 608.0) * 1e-9 + tie
    );
    // (4,8) x (2,3,8,16): the right operand's batch prefix (2,3) is longer
    // than the left's (empty), so batch=6; flops 2*6*4*16*8=6144,
    // mem (32+768+64)*4=3456.
    assert_eq!(
        price_one(&node("matmul", &[2, 3], vec![]), &classes),
        (6144.0 + 3456.0) * 1e-9 + tie
    );
}

#[test]
fn matmul_huge_vector_uses_stepwise_float_order() {
    // 2^53+1: the oracle's `2.0 * m * k` rounds float(m) first, landing one
    // ulp below the single rounding of the exact product.
    let huge = 9_007_199_254_740_993i64;
    let classes = vec![
        class(ints(&[huge, 8]), Some("torch.float32"), false),
        class(ints(&[3]), Some("torch.float32"), false),
    ];
    let flops = 54_043_195_528_445_952.0f64;
    assert_ne!(flops, (2 * i128::from(huge) * 3) as f64);
    let total = i128::from(huge) * 8 + 3 + i128::from(huge) * 3;
    let want = (flops + total as f64 * 4.0) * 1e-9 + 1e-5;
    assert_eq!(price_one(&node("matmul", &[0, 1], vec![]), &classes), want);
}

#[test]
fn matmul_overflows_decline() {
    let classes = vec![
        class(
            ints(&[i64::MAX, i64::MAX, i64::MAX, 8]),
            Some("torch.float32"),
            false,
        ),
        class(ints(&[3]), Some("torch.float32"), false),
        class(ints(&[4, 8]), Some("torch.float32"), false),
        class(
            ints(&[i64::MAX, i64::MAX, i64::MAX, 8, 16]),
            Some("torch.float32"),
            false,
        ),
    ];
    // Vector branch: the prefix product overruns the exact accumulator.
    assert_eq!(
        price_nodes(
            std::slice::from_ref(&node("matmul", &[0, 1], vec![])),
            &classes,
            &ctx()
        ),
        Err("product overflow".to_string())
    );
    // Batched branch: the longer right batch prefix overruns it instead.
    assert_eq!(
        price_nodes(
            std::slice::from_ref(&node("matmul", &[2, 3], vec![])),
            &classes,
            &ctx()
        ),
        Err("matmul batch overflow".to_string())
    );
}

#[test]
fn sdpa_broadcasts_padded_batch_axes() {
    let classes = vec![
        class(ints(&[2, 3, 8, 16]), Some("torch.float32"), false), // q batch (2,3)
        class(ints(&[3, 8, 16]), Some("torch.float32"), false),    // k batch (3,)
        class(ints(&[16, 8]), Some("torch.float32"), false),       // v batch ()
    ];
    // Right-aligned broadcast pads k and v with leading ones: batch (2,3),
    // batch_n 6, scores 6*8*8=384, flops 384*(32+5+16)=20352,
    // mem (768+384+128+384)*4=6656.
    let flops = 384.0 * (2.0 * 16.0 + 5.0 + 2.0 * 8.0);
    assert_eq!(
        price_one(&node("sdpa", &[0, 1, 2], vec![]), &classes),
        (flops + 1664.0 * 4.0) * 1e-9 + 1e-5
    );
}

#[test]
fn sdpa_incompatible_batch_falls_back_to_unit_batch() {
    let classes = vec![
        class(ints(&[2, 8, 16]), Some("torch.float32"), false), // q batch (2,)
        class(ints(&[3, 8, 16]), Some("torch.float32"), false), // k batch (3,)
        class(ints(&[8, 8]), Some("torch.float32"), false),     // v batch ()
    ];
    // Batch dims 2 and 3 cannot broadcast: the oracle prices a unit batch
    // with output shape (8,8); scores 8*8=64, flops 64*(32+5+16)=3392,
    // mem (256+384+64+64)*4=3072.
    let flops = 64.0 * (2.0 * 16.0 + 5.0 + 2.0 * 8.0);
    assert_eq!(
        price_one(&node("sdpa", &[0, 1, 2], vec![]), &classes),
        (flops + 768.0 * 4.0) * 1e-9 + 1e-5
    );
}

#[test]
fn conv_negative_extent_uses_floor_division() {
    let classes = vec![
        class(ints(&[1, 3, 2, 2]), Some("torch.float32"), false),
        class(ints(&[1, 3, 3, 3]), Some("torch.float32"), false),
    ];
    // Kernel 3x3 over a 2x2 input at stride 2: the raw extent numerator is
    // 2-2-1=-1, and Python floor division gives -1//2+1=0 (truncation
    // would give 1). Zero output extent zeroes the flops; traffic is the
    // operands plus a clamped unit output: (12+27+1)*4=160.
    let attrs: Vec<Attr> = [2, 2, 0, 0, 1, 1, 1].into_iter().map(Attr::Int).collect();
    assert_eq!(
        price_one(&node("conv2d", &[0, 1], attrs), &classes),
        160.0 * 1e-9 + 1e-5
    );
}

#[test]
fn select_drops_axis_or_prices_full_input() {
    let classes = vec![class(ints(&[4, 8]), Some("torch.float32"), false)];
    let tie = 1e-5;
    // No attrs: the oracle defaults the dim to -1, out of the dropping
    // range, so the full input extent is priced at the view rate.
    assert_eq!(
        price_one(&node("select", &[0], vec![]), &classes),
        32.0 * 4.0 * 0.15 * 1e-9 + tie
    );
    // In-range axis 1 drops it: output (4,) at the view rate.
    assert_eq!(
        price_one(&node("select", &[0], vec![Attr::Int(1)]), &classes),
        4.0 * 4.0 * 0.15 * 1e-9 + tie
    );
    // In-range axis 0 drops it: output (8,) at the view rate.
    assert_eq!(
        price_one(&node("select", &[0], vec![Attr::Int(0)]), &classes),
        8.0 * 4.0 * 0.15 * 1e-9 + tie
    );
}

#[test]
fn activation_ops_price_flops_and_double_traffic() {
    let classes = vec![class(ints(&[4, 8]), Some("torch.float32"), false)];
    for op in ["relu", "gelu", "silu", "sigmoid"] {
        assert_eq!(
            price_one(&node(op, &[0], vec![]), &classes),
            (32.0 + 2.0 * 32.0 * 4.0) * 1e-9 + 1e-5,
            "op {op}"
        );
    }
}

#[test]
fn expand_sizes_shorter_than_input_keep_the_lead() {
    let classes = vec![class(ints(&[4, 8]), Some("torch.float32"), false)];
    let tie = 1e-5;
    // One size for a rank-2 input: the leading extent 4 is kept and the
    // size aligns to the trailing axis, giving (4,16).
    let short = node("expand", &[0], vec![Attr::Tuple(vec![Attr::Int(16)])]);
    assert_eq!(price_one(&short, &classes), 64.0 * 4.0 * 0.15 * 1e-9 + tie);
    // -1 in the short form keeps the aligned trailing extent: (4,8).
    let short_inferred = node("expand", &[0], vec![Attr::Tuple(vec![Attr::Int(-1)])]);
    assert_eq!(
        price_one(&short_inferred, &classes),
        32.0 * 4.0 * 0.15 * 1e-9 + tie
    );
    // More sizes than the input rank pads the input with leading ones:
    // (2,4,16) over (4,8) prices 128 elements.
    let long = node(
        "expand",
        &[0],
        vec![Attr::Tuple(vec![Attr::Int(2), Attr::Int(4), Attr::Int(16)])],
    );
    assert_eq!(price_one(&long, &classes), 128.0 * 4.0 * 0.15 * 1e-9 + tie);
}

#[test]
fn cat_without_axis_attribute_declines() {
    let classes = vec![class(ints(&[4, 8]), Some("torch.float32"), false)];
    assert_eq!(
        price_nodes(
            std::slice::from_ref(&node("cat", &[0, 0], vec![])),
            &classes,
            &ctx()
        ),
        Err("missing attribute 0".to_string())
    );
}

#[test]
fn layout_unit_base_axis_materialises_no_steps() {
    // Base axis 0 is unit: it owns no block and its group is empty, so the
    // materialisation is a no-op priced at exactly zero.
    let layout = Layout::identity(&sym_ints(&[1, 8])).unwrap();
    assert_eq!(layout.blocks, vec![block(1, 8)]);
    assert_eq!(layout.groups, vec![0, 1]);
    assert_eq!(layout_price(&layout, &[1, 8]), 0.0);

    // Unit axis at the end instead: same no-op materialisation.
    let trailing = Layout::identity(&sym_ints(&[8, 1])).unwrap();
    assert_eq!(trailing.blocks, vec![block(0, 8)]);
    assert_eq!(trailing.groups, vec![1, 0]);
    assert_eq!(layout_price(&trailing, &[8, 1]), 0.0);
}

#[test]
fn layout_split_base_axis_reshape_step_prices() {
    // Splitting base extent 8 into blocks 2 and 4 materialises one reshape
    // to the block extents in root-axis order, priced at the view rate.
    let layout = Layout::identity(&sym_ints(&[8]))
        .unwrap()
        .reshape(&sym_ints(&[2, 4]))
        .unwrap();
    assert_eq!(layout.base_shape, sym_ints(&[8]));
    assert_eq!(layout.blocks, vec![block(0, 2), block(0, 4)]);
    assert_eq!(
        layout_price(&layout, &[2, 4]),
        1.0 * 8.0 * 4.0 * 0.15 * 1e-9 + 1.0 * 1e-5
    );
}

#[test]
fn layout_unsqueezed_axis_uses_block_decomposition() {
    // The unit output axis exists only on the iteration side, so the
    // decomposition is reshape-to-blocks (a no-op here), identity
    // permutation, then a final reshape to the output shape: one step.
    let layout = Layout::identity(&sym_ints(&[8]))
        .unwrap()
        .unsqueeze(1)
        .unwrap();
    assert_eq!(layout.shape, sym_ints(&[8, 1]));
    assert_eq!(layout.base_shape, sym_ints(&[8]));
    assert_eq!(layout.groups, vec![1, 0]);
    assert_eq!(
        layout_price(&layout, &[8, 1]),
        1.0 * 8.0 * 4.0 * 0.15 * 1e-9 + 1.0 * 1e-5
    );
}

fn expect_decline(case: &CostNode, classes: &[CostClass], message: &str) {
    assert_eq!(
        price_nodes(std::slice::from_ref(case), classes, &ctx()),
        Err(message.to_string()),
        "op {}",
        case.op
    );
}

#[test]
fn dtype_bytes_remaining_table_arms() {
    assert_eq!(dtype_bytes(Some("torch.int32"), true), 4);
    assert_eq!(dtype_bytes(Some("torch.int16"), true), 2);
    assert_eq!(dtype_bytes(Some("torch.int8"), true), 1);
    assert_eq!(dtype_bytes(Some("torch.uint8"), true), 1);
}

#[test]
fn monomial_overflows_decline() {
    // Each monomial failure mode (power, product, i64 range) declines the
    // whole batch rather than approximating the extent.
    for factors in [
        vec![("B".to_string(), 100u32)],
        vec![("B".to_string(), 50u32)],
        vec![("B".to_string(), 2u32)],
    ] {
        let dim = CostDim::Mono {
            coeff: i64::MAX,
            factors,
        };
        let classes = vec![class(Some(vec![dim]), Some("torch.float32"), false)];
        expect_decline(&node("relu", &[0], vec![]), &classes, "monomial overflow");
    }
}

#[test]
fn missing_arguments_and_operands_decline() {
    let one = vec![class(ints(&[4, 8]), Some("torch.float32"), false)];
    expect_decline(
        &node("relu", &[99], vec![]),
        &one,
        "argument class 99 out of range",
    );
    expect_decline(
        &node("matmul", &[], vec![]),
        &one,
        "missing operand shape 0",
    );
    expect_decline(
        &node("cat", &[], vec![Attr::Int(0)]),
        &one,
        "missing operand shape 0",
    );
    expect_decline(
        &node("select", &[], vec![Attr::Int(0)]),
        &one,
        "missing operand shape 0",
    );
    expect_decline(
        &node("layer_norm", &[], vec![]),
        &one,
        "missing operand shape 0",
    );
    expect_decline(&node("relu", &[], vec![]), &one, "missing operand shape 0");
    expect_decline(
        &node("expand", &[], vec![]),
        &one,
        "missing operand shape 0",
    );
    expect_decline(
        &node("flatten", &[], vec![]),
        &one,
        "missing operand shape 0",
    );
    expect_decline(&node("sdpa", &[], vec![]), &one, "missing operand shape 0");
    expect_decline(&node("sdpa", &[0], vec![]), &one, "missing operand shape 1");
    expect_decline(
        &node("contiguous", &[], vec![]),
        &one,
        "missing operand shape 0",
    );
    expect_decline(
        &node("slice", &[], vec![Attr::Int(0), Attr::Int(0), Attr::Int(1)]),
        &one,
        "missing operand shape 0",
    );
    // An empty resolved second shape has no last extent to broadcast to.
    let empty_second = vec![
        class(ints(&[4, 8]), Some("torch.float32"), false),
        class(Some(vec![]), Some("torch.float32"), false),
    ];
    expect_decline(
        &node("matmul", &[0, 1], vec![]),
        &empty_second,
        "matmul second operand has empty shape",
    );
    // A layout node with no argument class cannot price its materialisation.
    let layout = Layout::identity(&sym_ints(&[4, 8])).unwrap();
    expect_decline(
        &node("layout", &[], layout.to_attrs()),
        &one,
        "missing operand shape 0",
    );
    // A layout over an extent-count-overflowing argument shape declines.
    let huge = vec![class(
        ints(&[i64::MAX, i64::MAX, i64::MAX]),
        Some("torch.float32"),
        false,
    )];
    expect_decline(
        &node("layout", &[0], layout.to_attrs()),
        &huge,
        "numel overflow",
    );
}

#[test]
fn cat_and_slice_and_select_declines() {
    let classes = vec![
        class(ints(&[4, 8]), Some("torch.float32"), false), // 0
        class(ints(&[4, i64::MAX]), Some("torch.float32"), false), // 1
        class(ints(&[i64::MAX, i64::MAX, 1]), Some("torch.float32"), false), // 2
        class(
            ints(&[i64::MAX, i64::MAX, i64::MAX]),
            Some("torch.float32"),
            false,
        ), // 3
        class(ints(&[2, 2, 2]), Some("torch.float32"), false), // 4
        class(ints(&[i64::MAX, i64::MAX, 4]), Some("torch.float32"), false), // 5
    ];
    // Negative axes wrap: axis -1 on (4,8)+(4,8) sums the trailing extent.
    assert_eq!(
        price_one(&node("cat", &[0, 0], vec![Attr::Int(-1)]), &classes),
        (64.0 + 512.0) * 1e-9 + 1e-5
    );
    expect_decline(
        &node("cat", &[0, 0], vec![Attr::Int(9)]),
        &classes,
        "axis 9 out of range for rank 2",
    );
    // The summed axis extent fits i128 but not i64.
    expect_decline(
        &node("cat", &[1, 1], vec![Attr::Int(1)]),
        &classes,
        "cat axis overflow",
    );
    // Operand traffic fits, adding the output extent overflows.
    expect_decline(
        &node("cat", &[2, 2], vec![Attr::Int(2)]),
        &classes,
        "cat traffic overflow",
    );
    expect_decline(
        &node(
            "slice",
            &[0],
            vec![Attr::Int(0), Attr::Int(i64::MIN), Attr::Int(i64::MAX)],
        ),
        &classes,
        "slice extent overflow",
    );
    expect_decline(
        &node("select", &[0], vec![Attr::Str("x".to_string())]),
        &classes,
        "attribute \"x\" is not an integer",
    );
    // A single huge operand overflows the output element count, and a
    // huge later operand overflows it inside the traffic sum.
    expect_decline(
        &node("cat", &[3], vec![Attr::Int(2)]),
        &classes,
        "numel overflow",
    );
    expect_decline(
        &node("cat", &[4, 5], vec![Attr::Int(2)]),
        &classes,
        "numel overflow",
    );
    expect_decline(
        &node(
            "slice",
            &[0],
            vec![Attr::Int(9), Attr::Int(0), Attr::Int(1)],
        ),
        &classes,
        "axis 9 out of range for rank 2",
    );
    expect_decline(
        &node("select", &[3], vec![Attr::Int(9)]),
        &classes,
        "numel overflow",
    );
    expect_decline(&node("relu", &[3], vec![]), &classes, "numel overflow");
    expect_decline(&node("expand", &[3], vec![]), &classes, "numel overflow");
    expect_decline(&node("flatten", &[3], vec![]), &classes, "numel overflow");
}

#[test]
fn conv_declines() {
    let attrs = |values: [i64; 7]| values.into_iter().map(Attr::Int).collect::<Vec<_>>();
    let unit = vec![class(ints(&[1, 3, 8, 8]), Some("torch.float32"), false)];
    expect_decline(
        &node("conv2d", &[], attrs([1, 1, 1, 1, 1, 1, 1])),
        &unit,
        "missing operand shape 0",
    );
    expect_decline(
        &node("conv2d", &[0], attrs([1, 1, 1, 1, 1, 1, 1])),
        &unit,
        "missing operand shape 1",
    );
    expect_decline(
        &node("conv2d", &[0, 0], vec![Attr::Int(1), Attr::Int(1)]),
        &unit,
        "expected at least 7 attributes, got 2",
    );
    let huge = vec![
        class(ints(&[i64::MAX, 3, 8, 8]), Some("torch.float32"), false),
        class(ints(&[i64::MAX, 3, 3, 3]), Some("torch.float32"), false),
    ];
    expect_decline(
        &node("conv2d", &[0, 1], attrs([1, 1, 1, 1, 1, 1, 1])),
        &huge,
        "product overflow",
    );
    // The derived output height exceeds i64 while the flop product fits.
    let tall = vec![
        class(ints(&[1, 1, i64::MAX, 1]), Some("torch.float32"), false),
        class(ints(&[1, 1, 1, 1]), Some("torch.float32"), false),
    ];
    expect_decline(
        &node("conv2d", &[0, 1], attrs([1, 1, i64::MAX, 0, 1, 1, 1])),
        &tall,
        "conv output overflow",
    );
    // The derived output width overflows instead of the height.
    let wide = vec![
        class(ints(&[1, 1, 1, i64::MAX]), Some("torch.float32"), false),
        class(ints(&[1, 1, 1, 1]), Some("torch.float32"), false),
    ];
    expect_decline(
        &node("conv2d", &[0, 1], attrs([1, 1, 0, i64::MAX, 1, 1, 1])),
        &wide,
        "conv output overflow",
    );
    // A huge bias operand overflows the traffic element sum.
    let biased = vec![
        class(ints(&[1, 3, 8, 8]), Some("torch.float32"), false),
        class(ints(&[1, 3, 3, 3]), Some("torch.float32"), false),
        class(
            ints(&[i64::MAX, i64::MAX, i64::MAX]),
            Some("torch.float32"),
            false,
        ),
    ];
    expect_decline(
        &node("conv2d", &[0, 1, 2], attrs([1, 1, 1, 1, 1, 1, 1])),
        &biased,
        "numel overflow",
    );
}

#[test]
fn elementwise_norm_and_copy_traffic_declines() {
    let classes = vec![
        class(ints(&[i64::MAX, i64::MAX, 1]), Some("torch.float32"), false), // 0
        class(ints(&[4]), Some("torch.float32"), false),                     // 1
        class(
            ints(&[i64::MAX, i64::MAX, i64::MAX]),
            Some("torch.float32"),
            false,
        ), // 2
        class(ints(&[i64::MAX, i64::MAX, 2]), Some("torch.float32"), false), // 3
    ];
    // Three operands each fit, their traffic sum does not.
    expect_decline(&node("add", &[0, 0, 0], vec![]), &classes, "numel overflow");
    // Two fit together, adding the output extent overflows.
    expect_decline(
        &node("add", &[0, 0], vec![]),
        &classes,
        "elementwise traffic overflow",
    );
    expect_decline(
        &node("layer_norm", &[0, 0], vec![]),
        &classes,
        "layer_norm traffic overflow",
    );
    // The first operand fits; a later operand overflows inside the sum.
    expect_decline(
        &node("layer_norm", &[1, 2], vec![]),
        &classes,
        "numel overflow",
    );
    expect_decline(&node("add", &[2], vec![]), &classes, "numel overflow");
    expect_decline(
        &node("layer_norm", &[2], vec![]),
        &classes,
        "numel overflow",
    );
    // Copy traffic doubles a near-maximal element count.
    expect_decline(
        &node("contiguous", &[3], vec![]),
        &classes,
        "copy traffic overflow",
    );
}

#[test]
fn sdpa_overflow_declines() {
    let classes = vec![
        class(
            ints(&[i64::MAX, i64::MAX, i64::MAX, 8, 16]),
            Some("torch.float32"),
            false,
        ), // 0
        class(
            ints(&[i64::MAX, i64::MAX, i64::MAX, 16]),
            Some("torch.float32"),
            false,
        ), // 1
        class(
            ints(&[i64::MAX, i64::MAX, 8, 8]),
            Some("torch.float32"),
            false,
        ), // 2
        class(ints(&[i64::MAX, i64::MAX, 4]), Some("torch.float32"), false), // 3
        class(ints(&[1, 1]), Some("torch.float32"), false),                  // 4
        class(ints(&[i64::MAX, i64::MAX, 1]), Some("torch.float32"), false), // 5
        class(ints(&[i64::MAX, 1, i64::MAX]), Some("torch.float32"), false), // 6
        class(ints(&[1, 8]), Some("torch.float32"), false),                  // 7
        class(ints(&[i64::MAX, i64::MAX, 1]), Some("torch.float32"), false), // 8
        class(ints(&[i64::MAX, 1, 1]), Some("torch.float32"), false),        // 9
        class(ints(&[i64::MAX, 1, i64::MAX]), Some("torch.float32"), false), // 10
    ];
    expect_decline(
        &node("sdpa", &[0, 0, 0], vec![]),
        &classes,
        "sdpa batch overflow",
    );
    expect_decline(
        &node("sdpa", &[1, 1, 2], vec![]),
        &classes,
        "sdpa scores overflow",
    );
    expect_decline(
        &node("sdpa", &[3, 4, 7], vec![]),
        &classes,
        "numel overflow",
    );
    expect_decline(
        &node("sdpa", &[5, 6, 4], vec![]),
        &classes,
        "sdpa traffic overflow",
    );
    // Scores fit, but the broadcast output element count overflows.
    expect_decline(
        &node("sdpa", &[8, 9, 10], vec![]),
        &classes,
        "numel overflow",
    );
}

#[test]
fn matmul_batch_prefix_overflows_decline() {
    let classes = vec![
        class(
            ints(&[i64::MAX, i64::MAX, i64::MAX, 8, 16]),
            Some("torch.float32"),
            false,
        ), // 0
        class(ints(&[8, 16]), Some("torch.float32"), false), // 1
        class(
            ints(&[i64::MAX, i64::MAX, i64::MAX]),
            Some("torch.float32"),
            false,
        ), // 2
        class(ints(&[3]), Some("torch.float32"), false),     // 3
    ];
    // Paired batch prefixes overflow inside the zip.
    expect_decline(
        &node("matmul", &[0, 0], vec![]),
        &classes,
        "matmul batch overflow",
    );
    // The unpaired left prefix overflows on its own.
    expect_decline(
        &node("matmul", &[0, 1], vec![]),
        &classes,
        "matmul batch overflow",
    );
    // The vector branch reaches traffic accounting, where the element
    // count of the huge left operand overflows.
    expect_decline(&node("matmul", &[2, 3], vec![]), &classes, "numel overflow");
}

#[test]
fn layout_straddled_split_with_unit_axis_prices_three_steps() {
    // Base extent 8 is split into blocks 2 and 4 straddling the other base
    // axis, plus a trailing unit axis. The block decomposition needs a
    // reshape to the split block sizes, a permute into iteration order,
    // and a final reshape re-inserting the unit axis: three steps.
    let layout = Layout::build(
        sym_ints(&[4, 2, 4, 1]),
        sym_ints(&[8, 4]),
        vec![block(1, 4), block(0, 2), block(0, 4)],
        vec![1, 1, 1, 0],
    )
    .unwrap();
    assert_eq!(layout.shape, sym_ints(&[4, 2, 4, 1]));
    assert_eq!(layout.blocks, vec![block(1, 4), block(0, 2), block(0, 4)]);
    assert_eq!(
        layout_price(&layout, &[4, 2, 4, 1]),
        3.0 * 32.0 * 4.0 * 0.15 * 1e-9 + 3.0 * 1e-5
    );
}

#[test]
fn layout_squeezed_unit_axis_skips_final_reshape() {
    // Squeezing the unit base axis leaves the block decomposition at the
    // output shape already, so only the reshape to block sizes is priced.
    let layout = Layout::identity(&sym_ints(&[1, 8]))
        .unwrap()
        .squeeze(Some(0))
        .unwrap();
    assert_eq!(layout.shape, sym_ints(&[8]));
    assert_eq!(layout.base_shape, sym_ints(&[1, 8]));
    assert_eq!(
        layout_price(&layout, &[8]),
        1.0 * 8.0 * 4.0 * 0.15 * 1e-9 + 1.0 * 1e-5
    );
}

#[test]
fn matmul_flops_overflow_declines() {
    let dim_2_42 = 1i64 << 42;
    let classes = vec![
        // 0: batch product (i64::MAX)^2 fits in i128, but 2 * batch * m * n * k overflows.
        class(
            ints(&[i64::MAX, i64::MAX, 8, 16]),
            Some("torch.float32"),
            false,
        ),
        // 1: compatible rhs (16, 8)
        class(ints(&[16, 8]), Some("torch.float32"), false),
        // 2: [2^42, 2^42] where m * n * k = 2^126 fits, but 2 * m * n * k = 2^127 overflows.
        class(ints(&[dim_2_42, dim_2_42]), Some("torch.float32"), false),
    ];
    expect_decline(
        &node("matmul", &[0, 1], vec![]),
        &classes,
        "matmul flops overflow",
    );
    expect_decline(
        &node("matmul", &[2, 2], vec![]),
        &classes,
        "matmul flops overflow",
    );
}

#[test]
fn group_norm_matches_layer_norm_price() {
    let classes = vec![
        class(ints(&[2, 4, 8, 16]), Some("f32"), false),
        class(ints(&[4]), Some("f32"), true),
        class(ints(&[4]), Some("f32"), true),
    ];
    let context = ctx();
    let ln = CostNode {
        op: "layer_norm".to_string(),
        args: vec![0, 1, 2],
        attrs: vec![],
        out_cid: 0,
    };
    let gn = CostNode {
        op: "group_norm".to_string(),
        args: vec![0, 1, 2],
        attrs: vec![],
        out_cid: 0,
    };
    assert_eq!(
        price_nodes(&[gn], &classes, &context).unwrap(),
        price_nodes(&[ln], &classes, &context).unwrap()
    );
}
