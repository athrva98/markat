//! Zero-dependency deterministic scoped parallelism helpers.
//!
//! Built solely on [`std::thread::scope`] with disjoint output buckets:
//! - zero `unsafe` code,
//! - zero external crates,
//! - zero `.unwrap()` / `.expect()` / `panic!` in production paths,
//! - deterministic output ordering identical to sequential execution.

use std::num::NonZeroUsize;

/// Environment variable controlling the default e-graph worker thread count.
pub const THREADS_ENV_VAR: &str = "MARKAT_EGRAPH_THREADS";

/// Resolve the worker thread count for parallel e-graph phases.
///
/// Precedence:
/// 1. Explicit `requested` count (clamped to at least 1).
/// 2. `MARKAT_EGRAPH_THREADS` environment variable (positive integer).
/// 3. [`std::thread::available_parallelism`], falling back to 1.
pub fn resolve_num_threads(requested: Option<usize>) -> usize {
    if let Some(n) = requested {
        return n.max(1);
    }
    if let Ok(raw) = std::env::var(THREADS_ENV_VAR) {
        if let Ok(parsed) = raw.trim().parse::<usize>() {
            if parsed > 0 {
                return parsed;
            }
        }
    }
    std::thread::available_parallelism()
        .map(NonZeroUsize::get)
        .unwrap_or(1)
}

/// Apply `f(index, item)` to every element of `items` using up to `num_threads`
/// scoped threads, returning results in exact input index order.
///
/// Chunk 0 runs on the calling thread; remaining chunks run on `workers - 1`
/// scoped threads writing into disjoint owned `Vec<R>` buckets. No mutexes or
/// fallible `join().unwrap()` calls are required.
pub fn par_map_indexed<T, R, F>(items: &[T], num_threads: usize, f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &T) -> R + Sync,
{
    let len = items.len();
    if len == 0 {
        return Vec::new();
    }
    let workers = num_threads.max(1).min(len);
    if workers <= 1 {
        return items
            .iter()
            .enumerate()
            .map(|(idx, item)| f(idx, item))
            .collect();
    }

    let chunk_size = len.div_ceil(workers);
    let chunks: Vec<(usize, &[T])> = items
        .chunks(chunk_size)
        .enumerate()
        .map(|(chunk_idx, slice)| (chunk_idx * chunk_size, slice))
        .collect();
    let mut buckets: Vec<Vec<R>> = chunks
        .iter()
        .map(|(_, slice)| Vec::with_capacity(slice.len()))
        .collect();

    if let Some((first_bucket, rest_buckets)) = buckets.split_first_mut() {
        let f_ref = &f;
        std::thread::scope(|scope| {
            for ((offset, slice), bucket) in chunks[1..].iter().zip(rest_buckets.iter_mut()) {
                let start = *offset;
                let part = *slice;
                scope.spawn(move || {
                    for (local_idx, item) in part.iter().enumerate() {
                        bucket.push(f_ref(start + local_idx, item));
                    }
                });
            }
            if let Some((start, part)) = chunks.first() {
                for (local_idx, item) in part.iter().enumerate() {
                    first_bucket.push(f_ref(*start + local_idx, item));
                }
            }
        });
    }

    let mut out = Vec::with_capacity(len);
    for bucket in buckets {
        out.extend(bucket);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn par_map_indexed_handles_empty_singleton_and_thread_counts() {
        let empty: Vec<i32> = Vec::new();
        assert_eq!(
            par_map_indexed(&empty, 4, |i, &x| x + i as i32),
            Vec::<i32>::new()
        );

        let one = vec![7i32];
        assert_eq!(par_map_indexed(&one, 0, |i, &x| x * 2 + i as i32), vec![14]);
        assert_eq!(par_map_indexed(&one, 8, |i, &x| x * 2 + i as i32), vec![14]);

        let items: Vec<usize> = (0..100).collect();
        let seq = par_map_indexed(&items, 1, |i, &x| (i, x * x + 3));
        for threads in [0, 1, 2, 3, 4, 7, 16, 200] {
            let par = par_map_indexed(&items, threads, |i, &x| (i, x * x + 3));
            assert_eq!(par, seq, "mismatch for threads={threads}");
        }
    }

    #[test]
    fn resolve_num_threads_clamps_and_honors_explicit_values() {
        assert_eq!(resolve_num_threads(Some(0)), 1);
        assert_eq!(resolve_num_threads(Some(1)), 1);
        assert_eq!(resolve_num_threads(Some(4)), 4);
        assert!(resolve_num_threads(None) >= 1);
    }
}
