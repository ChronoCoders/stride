//! Benchmark helper tests: byte derivation, pool sizing, rotation, percentiles,
//! timing, and the streaming-then-shapes ordering.

use std::time::Duration;

use stride::scalar;
use stride_bench::gemv::{
    SHAPES, TIMED_RUNS, Timing, WARMUP_RUNS, bench, bytes_read, gbps, percentile, pool_instances,
    rotation_index, time_call, weight_bytes,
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
fn resident_shapes_are_not_inflated() {
    // Below aggregate L3: one copy, left cache resident so the warning can fire.
    let l3 = 4 * MIB;
    assert_eq!(pool_instances(weight_bytes(1024, 4096), l3), 1);
    assert_eq!(pool_instances(2 * MIB, l3), 1);
    assert_eq!(pool_instances(l3 - 1, l3), 1);
}

#[test]
fn non_resident_shapes_span_at_least_two_x() {
    let l3 = 4 * MIB;
    // Single footprint already >= 2x: one copy is enough and self-evicts.
    for wb in [8 * MIB, 9 * MIB, 33 * MIB] {
        let n = pool_instances(wb, l3) as u64;
        assert_eq!(n, 1, "wb={wb} should need one copy");
        assert!(n * wb >= 2 * l3, "wb={wb} n={n} under 2x");
    }
    // Larger than L3 but below 2x: a second copy takes the pool over 2x. Since a
    // non-resident shape has wb >= L3, the ceiling is at most 2, so this is the
    // only multi-copy case that arises.
    for wb in [(4 * MIB) + 1, 5 * MIB, 7 * MIB, (8 * MIB) - 1] {
        let n = pool_instances(wb, l3);
        assert_eq!(n, 2, "wb={wb} should need two copies");
        assert!(n as u64 * wb >= 2 * l3, "wb={wb} n={n} under 2x");
    }
    // A big aggregate L3 makes a 33 MiB shape resident, so it is not inflated.
    assert_eq!(pool_instances(33 * MIB, 64 * MIB), 1);

    // Exactly aggregate L3 does not fit with room to spare, so it is not treated
    // as resident: it takes the two-copy path. This pins < against <=.
    assert_eq!(pool_instances(l3, l3), 2);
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
    // Work large enough that a correctly-placed timer reads far above the bound
    // while a timer moved off the call reads essentially zero. The margin is
    // hundreds-fold, so a loaded machine does not make this flaky.
    let (sum, elapsed) = time_call(|| {
        let mut acc = 0u64;
        for i in 0..50_000_000u64 {
            acc = acc.wrapping_add(i);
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
