//! Buffer sizing and the read pass itself.

use std::collections::HashSet;
use std::time::Duration;

use stride_bench::stream::{
    Baseline, L3_MULTIPLE, MIN_BUFFER_BYTES, WARMUP_PASSES, baseline, buffer_bytes, fill,
    read_pass,
};

const MIB: u64 = 1024 * 1024;

#[test]
fn small_caches_take_the_floor() {
    // 4 MiB L3 wants 64 MiB, which the floor raises to 256 MiB.
    assert_eq!(buffer_bytes(4 * MIB), MIN_BUFFER_BYTES);
    assert_eq!(buffer_bytes(MIB), MIN_BUFFER_BYTES);
    assert_eq!(buffer_bytes(0), MIN_BUFFER_BYTES);
}

#[test]
fn the_floor_and_the_multiple_meet_at_sixteen_mib() {
    assert_eq!(buffer_bytes(16 * MIB), MIN_BUFFER_BYTES);
    assert_eq!(buffer_bytes(16 * MIB + 1), 16 * MIB * L3_MULTIPLE + L3_MULTIPLE);
}

#[test]
fn large_caches_take_the_multiple() {
    assert_eq!(buffer_bytes(32 * MIB), 512 * MIB);
    assert_eq!(buffer_bytes(256 * MIB), 4096 * MIB);
    assert_eq!(buffer_bytes(384 * MIB), 6144 * MIB);
}

#[test]
fn every_size_rotates_at_least_the_multiple() {
    for mib in [1u64, 4, 8, 16, 17, 32, 64, 96, 128, 256, 512] {
        let l3 = mib * MIB;
        let bytes = buffer_bytes(l3);
        assert!(
            bytes >= l3 * L3_MULTIPLE,
            "{mib} MiB l3 sized to {bytes} bytes, under {L3_MULTIPLE}x"
        );
        assert!(bytes >= MIN_BUFFER_BYTES, "{mib} MiB l3 fell under the floor");
    }
}

#[test]
fn read_pass_sums_every_element() {
    for len in [0usize, 1, 7, 8, 9, 63, 64, 65, 1000] {
        let buf: Vec<u64> = (0..len as u64).map(|i| i * 3 + 1).collect();
        let want = buf.iter().fold(0u64, |a, b| a.wrapping_add(*b));
        assert_eq!(read_pass(&buf), want, "len {len}");
    }
}

#[test]
fn read_pass_wraps_rather_than_overflowing() {
    let buf = vec![u64::MAX; 40];
    assert_eq!(read_pass(&buf), u64::MAX.wrapping_mul(40));
}

#[test]
fn fill_leaves_no_page_shareable_with_another() {
    // 64 pages worth, so a fill that repeats or leaves zeroes shows up.
    let mut buf = vec![0u64; 64 * 4096 / 8];
    fill(&mut buf);
    assert!(buf.iter().all(|v| *v != 0), "fill left a zero element");

    let pages: HashSet<&[u64]> = buf.chunks(4096 / 8).collect();
    assert_eq!(
        pages.len(),
        64,
        "fill produced pages a kernel could back with one shared frame"
    );
}

#[test]
fn baseline_reads_the_whole_buffer_and_times_every_pass() {
    let bytes = 8 * MIB;
    let result = baseline(bytes, 5);
    assert_eq!(result.buffer_bytes, bytes);
    assert_eq!(result.times.len(), 5);
    assert!(result.times.windows(2).all(|w| w[0] <= w[1]), "not ascending");
    assert!(result.best() <= result.median());
    assert!(result.best().as_nanos() > 0, "a pass took no measurable time");
    assert!(result.gbps(result.best()) >= result.gbps(result.median()));
}

#[test]
fn baseline_warms_up_before_timing() {
    // The count is asserted, not any duration: removing the warmup pass drops
    // this to zero and fails here without comparing timings on a shared box.
    const { assert!(WARMUP_PASSES >= 1) };
    let result = baseline(4 * MIB, 3);
    assert_eq!(result.warmups, WARMUP_PASSES);
    assert!(result.warmups >= 1, "no warmup pass ran before timing");
}

#[test]
fn baseline_always_times_at_least_one_pass() {
    let result = baseline(MIB, 0);
    assert_eq!(result.times.len(), 1);
    assert!(result.best().as_nanos() > 0);
}

#[test]
fn baseline_reports_the_bytes_it_actually_read() {
    // A request that is not a whole number of elements rounds down. The report
    // has to state what was read, not what was asked for.
    let result = baseline(MIB + 5, 1);
    assert_eq!(result.buffer_bytes, MIB);
    assert_eq!(result.buffer_bytes % 8, 0);
}

#[test]
fn best_and_median_pick_the_stated_samples() {
    let sample = |micros: &[u64]| Baseline {
        buffer_bytes: 1,
        warmups: 1,
        times: micros.iter().map(|us| Duration::from_micros(*us)).collect(),
    };
    assert_eq!(sample(&[7]).best(), Duration::from_micros(7));
    assert_eq!(sample(&[7]).median(), Duration::from_micros(7));

    let odd = sample(&[10, 20, 30, 40, 50]);
    assert_eq!(odd.best(), Duration::from_micros(10));
    assert_eq!(odd.median(), Duration::from_micros(30));

    // Even length takes the upper middle, not the mean of the two.
    let even = sample(&[10, 20, 30, 40]);
    assert_eq!(even.best(), Duration::from_micros(10));
    assert_eq!(even.median(), Duration::from_micros(30));
}

#[test]
fn gbps_is_decimal_not_binary() {
    let one_gb_in_one_second = Baseline {
        buffer_bytes: 1_000_000_000,
        warmups: 1,
        times: vec![Duration::from_secs(1)],
    };
    assert_eq!(one_gb_in_one_second.gbps(Duration::from_secs(1)), 1.0);

    let half = Baseline {
        buffer_bytes: 500_000_000,
        warmups: 1,
        times: vec![Duration::from_millis(250)],
    };
    assert_eq!(half.gbps(Duration::from_millis(250)), 2.0);
}
