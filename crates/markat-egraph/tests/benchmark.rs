//! Measured saturation benchmark at 10,000 e-nodes.
//!
//! The test is a hard threshold, not a smoke test: it prints the measured time
//! and fails when the engine cannot saturate the workload in under 15 ms. The
//! best of several trials is reported so a scheduler hiccup does not mask the
//! engine's real cost.

use std::time::Instant;

use markat_egraph_rs::egraph::{Attr, ClassMeta, Dim, EGraph, ENode};
use markat_egraph_rs::rules::RULE_NAMES;
use markat_egraph_rs::saturation::saturate;

const TRIPLES: usize = 1_500;
const TOTAL_NODES: usize = 10_000;
const LIMIT_SECONDS: f64 = 0.015;

fn meta(shape: &[i64]) -> ClassMeta {
    ClassMeta {
        conflict: None,
        shape: Some(shape.iter().map(|value| Dim::Int(*value)).collect()),
        dtype: Some("torch.float32".to_string()),
        is_const: false,
        scalar_val: None,
        const_bounds: None,
    }
}

fn build() -> EGraph {
    let mut eg = EGraph::new();
    for index in 0..TRIPLES {
        let x = eg.add(
            ENode::new("leaf", Vec::new(), vec![Attr::Str(format!("x{index}"))]),
            Some(meta(&[4])),
        );
        let inner = eg.add(ENode::new("neg", vec![x], Vec::new()), Some(meta(&[4])));
        eg.add(ENode::new("neg", vec![inner], Vec::new()), Some(meta(&[4])));
    }
    for index in 0..TOTAL_NODES - 3 * TRIPLES {
        eg.add(
            ENode::new("leaf", Vec::new(), vec![Attr::Str(format!("e{index}"))]),
            Some(meta(&[4])),
        );
    }
    eg
}

#[test]
fn ten_thousand_node_saturation_completes_under_fifteen_milliseconds() {
    let names: Vec<String> = RULE_NAMES.iter().map(|name| (*name).to_string()).collect();
    let mut best = f64::INFINITY;
    let mut triggered: Vec<String> = Vec::new();
    for _ in 0..5 {
        let mut eg = build();
        assert_eq!(eg.num_nodes(), TOTAL_NODES);
        let start = Instant::now();
        triggered = saturate(&mut eg, &names, 8, 1_000_000);
        let elapsed = start.elapsed().as_secs_f64();
        best = best.min(elapsed);
    }
    println!("rust egraph saturation: {:.3} ms", best * 1e3);
    assert_eq!(triggered, vec!["double_neg"]);
    // Measured on this host; a failure is a signal to fix the engine, never to
    // relax the threshold.
    assert!(best < LIMIT_SECONDS, "measured {:.3} ms", best * 1e3);
}
