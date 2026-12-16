use std::hash::Hasher;

use markat_egraph_rs::fastmap::{FastMap, FastSet, FxHasher};

#[test]
fn fx_hasher_is_deterministic_across_all_write_methods() {
    let hash_with = |f: &dyn Fn(&mut FxHasher)| -> u64 {
        let mut h = FxHasher::default();
        f(&mut h);
        h.finish()
    };

    let seq = |h: &mut FxHasher| {
        h.write_u8(0xAB);
        h.write_u32(0x1234_5678);
        h.write_u64(0xDEAD_BEEF_CAFE_BABE);
        h.write_usize(42);
        h.write(b"hello-markat-egraph");
    };

    assert_eq!(hash_with(&seq), hash_with(&seq));

    // Distinct inputs produce distinct hashes.
    let h0 = hash_with(&|h| h.write_u32(0));
    let h1 = hash_with(&|h| h.write_u32(1));
    let h_max = hash_with(&|h| h.write_u32(u32::MAX));
    assert_ne!(h0, h1);
    assert_ne!(h1, h_max);
    assert_ne!(h0, h_max);

    // write_u32 widens to u64 identically to write_u64.
    let as_u32 = hash_with(&|h| {
        h.write_u8(7);
        h.write_u32(0xCAFE_BABE);
    });
    let as_u64 = hash_with(&|h| {
        h.write_u8(7);
        h.write_u64(0xCAFE_BABE);
    });
    assert_eq!(as_u32, as_u64);
}

#[test]
fn fx_hasher_write_handles_empty_exact_and_remainder_slices() {
    let hash_bytes = |bytes: &[u8]| -> u64 {
        let mut h = FxHasher::default();
        h.write(bytes);
        h.finish()
    };

    assert_eq!(hash_bytes(b""), 0);

    // Empty write after non-empty state is a no-op; trailing zero byte mutates state.
    let mut h_empty_tail = FxHasher::default();
    h_empty_tail.write(b"x");
    h_empty_tail.write(b"");

    let mut h_zero_tail = FxHasher::default();
    h_zero_tail.write(b"x");
    h_zero_tail.write(b"\0");
    assert_eq!(h_empty_tail.finish(), hash_bytes(b"x"));
    assert_ne!(h_zero_tail.finish(), hash_bytes(b"x"));

    // Exercise <8, ==8, >8 (with remainder), and ==16 byte slices.
    let h3 = hash_bytes(b"abc");
    let h8 = hash_bytes(b"abcdefgh");
    let h11 = hash_bytes(b"abcdefghijk");
    let h16 = hash_bytes(b"abcdefghijklmnop");
    assert_ne!(h3, h8);
    assert_ne!(h8, h11);
    assert_ne!(h11, h16);
}

#[test]
fn fast_map_and_set_u32_and_string_operations_are_deterministic() {
    let mut map_a: FastMap<u32, &str> = FastMap::default();
    let mut map_b: FastMap<u32, &str> = FastMap::default();

    for (k, v) in [
        (0u32, "zero"),
        (7, "seven"),
        (u32::MAX, "max"),
        (42, "forty-two"),
    ] {
        assert_eq!(map_a.insert(k, v), None);
        assert_eq!(map_b.insert(k, v), None);
    }

    assert_eq!(map_a.len(), 4);
    assert_eq!(map_a.get(&u32::MAX), Some(&"max"));
    assert_eq!(map_a.insert(7, "SEVEN"), Some("seven"));
    assert_eq!(map_a.get(&7), Some(&"SEVEN"));
    assert_eq!(map_a.remove(&42), Some("forty-two"));
    assert!(!map_a.contains_key(&42));
    assert_eq!(map_a.len(), 3);

    // Re-apply identical mutations to map_b and verify deterministic iteration order.
    map_b.insert(7, "SEVEN");
    map_b.remove(&42);
    let entries_a: Vec<_> = map_a.iter().collect();
    let entries_b: Vec<_> = map_b.iter().collect();
    assert_eq!(entries_a, entries_b);

    let mut set: FastSet<u32> = FastSet::default();
    assert!(set.insert(1));
    assert!(!set.insert(1));
    assert!(set.insert(u32::MAX));
    assert!(set.contains(&1));
    assert!(set.contains(&u32::MAX));
    assert!(set.remove(&1));
    assert!(!set.contains(&1));
    assert_eq!(set.len(), 1);
}
