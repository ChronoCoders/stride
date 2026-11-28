//! Benchmark helper tests: byte derivation, pool sizing, rotation, percentiles,
//! timing, and the streaming-then-shapes ordering.

use std::time::Duration;

use stride::scalar;
use stride_bench::cache::L3;
use stride_bench::gemv::{
    SHAPES, TIMED_RUNS, Timing, WARMUP_RUNS, bench, bytes_read, gbps, percentile, plan_shape,
    pool_instances, rotation_index, time_call, weight_bytes,
};

const MIB: u64 = 1024 * 1024;

#[test]
fn weight_bytes_come_from_the_block_count() {
    // ffn_up, attn_qo, attn_kv against the figures in SPEC.
    assert_eq!(weight_bytes(14336, 4096), 33_030_144);
    assert_eq!(weight_bytes(4096, 4096), 9_437_184);
    assert_eq!(weight_bytes(1024, 4096), 2_359_296);
    // 18 bytes per 32-weight block, one block minimum.
    assert_eq!(weight_bytes(1, 32), 18);
    assert_eq!(weight_bytes(1, 1), 18);
    // K rounds up to whole blocks.
    assert_eq!(weight_bytes(1, 33), 36);
    assert_eq!(weight_bytes(2, 64), 2 * 2 * 18);
}

#[test]
fn the_llama_shapes_are_the_specified_ones() {
    let names: Vec<_> = SHAPES.iter().map(|s| (s.name, s.m, s.k)).collect();
    assert_eq!(
        names,
        vec![("ffn_up", 14336, 4096), ("attn_qo", 4096, 4096), ("attn_kv", 1024, 4096)]
    );
}

#[test]
fn bytes_read_is_weights_plus_the_input() {
    assert_eq!(bytes_read(1, 32), 18 + 32 * 4);
    assert_eq!(bytes_read(14336, 4096), 33_030_144 + 4096 * 4);
}

#[test]
fn every_shape_rotates_to_at_least_two_x() {
    // No size test: copies = ceil(2*L3 / wb), min 1, and the resulting pool is
    // always at least twice aggregate L3. Checked well below, at, and well above
    // L3, and at exact multiples where ceil and floor diverge.
    let l3 = 4 * MIB;
    let cases = [
        1u64,
        MIB,
        2 * MIB,
        l3 - 1,
        l3,
        l3 + 1,
        2 * l3 - 1,
        2 * l3,       // exact multiple: ceil == floor == 1
        2 * l3 + 1,
        8 * l3,
        weight_bytes(1024, 4096), // attn_kv on this L3 wants four
    ];
    for wb in cases {
        let n = pool_instances(wb, l3);
        assert_eq!(
            n as u64,
            (2 * l3).div_ceil(wb).max(1),
            "wb={wb} l3={l3} copy count off the ceil rule"
        );
        assert!(n >= 1, "wb={wb} produced zero copies");
        assert!(n as u64 * wb >= 2 * l3, "wb={wb} pool under 2x l3");
    }
}

#[test]
fn attn_kv_rotates_rather_than_sitting_resident() {
    // The defect this rule replaced left a sub-L3 shape at one copy. It must now
    // take four on a 4 MiB L3 and its pool must clear 2x.
    let l3 = 4 * MIB;
    let wb = weight_bytes(1024, 4096);
    let n = pool_instances(wb, l3);
    assert_eq!(n, 4);
    assert!(n as u64 * wb >= 2 * l3);
}

#[test]
fn exact_multiple_of_twice_l3_takes_one_copy() {
    // Where wb divides 2*L3 exactly, ceil must not round up to an extra copy.
    let l3 = 4 * MIB;
    assert_eq!(pool_instances(2 * l3, l3), 1);
    assert_eq!(pool_instances(l3, l3), 2);
    assert_eq!(pool_instances(l3 / 2, l3), 4);
}

#[test]
fn copy_count_is_never_zero() {
    // ceil yields zero only for a zero L3, which the floor lifts to one so the
    // pool is never empty and the rotation modulo never divides by zero.
    assert_eq!(pool_instances(18, 0), 1);
    assert_eq!(pool_instances(weight_bytes(14336, 4096), 0), 1);
}

#[test]
fn sizing_uses_aggregate_not_a_smaller_slice() {
    // A larger aggregate must not produce fewer copies than a smaller one for
    // the same shape; swapping aggregate for a per-instance slice would.
    let wb = 8 * MIB;
    assert!(pool_instances(wb, 32 * MIB) >= pool_instances(wb, 4 * MIB));
    assert_eq!(pool_instances(wb, 32 * MIB), 8);
}

/// A chiplet topology whose aggregate and per-instance slice differ, so the two
/// cannot be confused for each other.
fn chiplet() -> L3 {
    L3 {
        slice_bytes: 32 * MIB,
        aggregate_bytes: 256 * MIB,
        instances: 8,
        slice_cpus: "0-7".to_owned(),
    }
}

#[test]
fn plan_sizes_from_aggregate_not_the_slice() {
    let l3 = chiplet();
    let wb = weight_bytes(14336, 4096); // 31.5 MiB, below both slice and aggregate

    let plan = plan_shape(wb, &l3);
    // Aggregate is 256 MiB, so 2x is 512 MiB and the pool needs ceil(512/31.5) copies.
    assert_eq!(plan.instances, pool_instances(wb, l3.aggregate_bytes));
    // Sizing from the 32 MiB slice would ask for far fewer copies; the plan must
    // not match that.
    assert_ne!(plan.instances, pool_instances(wb, l3.slice_bytes));
    assert!(plan.instances > pool_instances(wb, l3.slice_bytes));

    assert_eq!(plan.pool_bytes, wb * plan.instances as u64);
    assert!(plan.pool_bytes >= 2 * l3.aggregate_bytes, "pool under 2x aggregate");
    assert!(plan.rotation_applied);
    let expected = plan.pool_bytes as f64 / l3.aggregate_bytes as f64;
    assert_eq!(plan.rotation_multiple, expected);
}

#[test]
fn plan_slice_would_underrotate_and_measure_cache() {
    // Concretely: on this topology, sizing from the slice hands back a pool that
    // does not clear 2x aggregate, which is the cache-measuring defect.
    let l3 = chiplet();
    let wb = weight_bytes(14336, 4096);
    let from_slice = pool_instances(wb, l3.slice_bytes);
    assert!(
        wb * from_slice as u64 <= 2 * l3.aggregate_bytes,
        "slice-sized pool should fall short of 2x aggregate"
    );
    // The real plan does clear it.
    assert!(plan_shape(wb, &l3).pool_bytes >= 2 * l3.aggregate_bytes);
}

#[test]
fn rotation_cycles_through_the_pool() {
    // Single copy: every run reads it, so a resident shape stays resident.
    for run in 0..5 {
        assert_eq!(rotation_index(run, 1), 0);
    }
    // Four copies advance and wrap, so consecutive runs never repeat.
    let seen: Vec<_> = (0..9).map(|r| rotation_index(r, 4)).collect();
    assert_eq!(seen, vec![0, 1, 2, 3, 0, 1, 2, 3, 0]);
    for w in seen.windows(2) {
        assert_ne!(w[0], w[1], "consecutive runs reused a copy");
    }
}

#[test]
fn percentiles_pick_the_expected_ranks() {
    let s: Vec<Duration> = (1..=100).map(Duration::from_micros).collect();
    assert_eq!(percentile(&s, 1, 2), Duration::from_micros(50));
    assert_eq!(percentile(&s, 99, 100), Duration::from_micros(99));
    assert_eq!(percentile(&s, 100, 100), Duration::from_micros(100));

    // The 50-sample case the harness actually uses.
    let s: Vec<Duration> = (1..=50).map(Duration::from_micros).collect();
    assert_eq!(percentile(&s, 1, 2), Duration::from_micros(25));
    assert_eq!(percentile(&s, 99, 100), Duration::from_micros(50));

    // p99 must not be the median; a mutation collapsing them fails here.
    assert_ne!(percentile(&s, 99, 100), percentile(&s, 1, 2));
}

#[test]
fn timing_reports_min_median_p99_from_its_sample() {
    let times: Vec<Duration> = [10u64, 40, 20, 50, 30]
        .iter()
        .map(|us| Duration::from_micros(*us))
        .collect();
    let mut sorted = times.clone();
    sorted.sort();
    let t = Timing { warmups: 3, times: sorted };
    assert_eq!(t.min(), Duration::from_micros(10));
    assert_eq!(t.median(), Duration::from_micros(30));
    assert_eq!(t.p99(), Duration::from_micros(50));
}

#[test]
fn gbps_is_decimal() {
    assert_eq!(gbps(1_000_000_000, Duration::from_secs(1)), 1.0);
    assert_eq!(gbps(500_000_000, Duration::from_millis(250)), 2.0);
}

#[test]
fn timed_runs_is_fifty() {
    assert_eq!(TIMED_RUNS, 50);
}

#[test]
fn time_call_measures_the_closure_not_an_empty_region() {
    // Each loop value goes through `black_box`. Wrapping only the bound or only
    // the result is not enough: at opt-level 2 the compiler still derives the
    // closed form of the sum and the timed region is empty. Measured on this box
    // with `cargo test -p stride-bench --test gemv time_call_measures --
    // --nocapture` and a temporary print of `elapsed`: 36.9 to 38.7 ms over six
    // runs, 106 to 143 ms with four busy loops running. The bound below is 100
    // microseconds, about 370 times under the quiet reading.
    let (sum, elapsed) = time_call(|| {
        let mut acc = 0u64;
        for i in 0..50_000_000u64 {
            acc = acc.wrapping_add(std::hint::black_box(i));
        }
        std::hint::black_box(acc)
    });
    assert_eq!(sum, 50_000_000u64 * (50_000_000 - 1) / 2);
    assert!(
        elapsed >= Duration::from_micros(100),
        "timer measured {elapsed:?}, likely not bracketing the closure"
    );
}

#[test]
fn bench_times_every_run_after_warming_up() {
    // A tiny shape so the scalar kernel runs quickly; a pool of two so rotation
    // is exercised.
    let m = 2;
    let k = 64;
    let wb = weight_bytes(m, k) as usize;
    let pool: Vec<Vec<u8>> = (0..2)
        .map(|c| {
            // Distinct but valid: a modest fixed scale, nibbles seeded by copy.
            (0..wb)
                .map(|i| if i % 18 < 2 { 0x3c } else { (i + c) as u8 })
                .collect()
        })
        .collect();
    let x = vec![0.5f32; k];

    const { assert!(WARMUP_RUNS >= 1) };
    let t = bench(scalar::gemv, &pool, &x, m, k).expect("scalar bench on a valid shape");
    assert_eq!(t.warmups, WARMUP_RUNS);
    assert!(t.warmups >= 1, "no warmup run before timing");
    assert_eq!(t.times.len(), TIMED_RUNS);
    assert!(t.times.iter().all(|d| d.as_nanos() > 0), "a run took no time");
    assert!(t.times.windows(2).all(|w| w[0] <= w[1]), "times not sorted");
}
