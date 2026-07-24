//! Sequential read baseline: the measured ceiling for this machine's
//! single-threaded read path.

use std::hint::black_box;
use std::time::{Duration, Instant};

/// Smallest streaming buffer, whatever the cache size.
pub const MIN_BUFFER_BYTES: u64 = 256 << 20;

/// Multiple of aggregate L3 the streaming buffer must reach.
pub const L3_MULTIPLE: u64 = 16;

/// Untimed passes before the timed ones, so the first timed pass is not
/// charged for faulting the buffer in.
pub const WARMUP_PASSES: usize = 1;

/// Streaming buffer size for a machine whose aggregate L3 is `aggregate_l3`.
pub fn buffer_bytes(aggregate_l3: u64) -> u64 {
    MIN_BUFFER_BYTES.max(aggregate_l3.saturating_mul(L3_MULTIPLE))
}

/// One baseline measurement.
///
/// The individual pass timings are kept rather than reduced on the spot, so
/// the reported statistics can be checked against the sample they came from.
#[derive(Debug)]
pub struct Baseline {
    /// Bytes actually allocated and read, after rounding to whole elements.
    pub buffer_bytes: u64,
    /// Untimed passes actually performed before timing started.
    pub warmups: usize,
    /// Every timed pass, ascending. Never empty.
    pub times: Vec<Duration>,
}

impl Baseline {
    /// Decimal GB/s for one pass: bytes divided by 1e9, per second.
    pub fn gbps(&self, pass: Duration) -> f64 {
        self.buffer_bytes as f64 / 1e9 / pass.as_secs_f64()
    }

    pub fn best(&self) -> Duration {
        self.times[0]
    }

    /// An even-length sample takes the upper of the two middle timings rather
    /// than averaging them, so the figure reported is always a pass that
    /// actually happened.
    pub fn median(&self) -> Duration {
        self.times[self.times.len() / 2]
    }
}

/// Allocates `buffer_bytes`, reads it once as warmup, then times `passes`
/// further sequential reads.
pub fn baseline(buffer_bytes: u64, passes: usize) -> Baseline {
    let mut buf = vec![0u64; (buffer_bytes / 8) as usize];
    fill(&mut buf);

    // Counted from the reads themselves so the field cannot report a warmup
    // that did not run.
    let warmups = (0..WARMUP_PASSES)
        .map(|_| {
            black_box(read_pass(&buf));
            1
        })
        .sum();

    // Seeded with one timing so the vector is never empty and the indexing
    // below cannot go out of range.
    let mut times = vec![timed_pass(&buf)];
    for _ in 1..passes {
        times.push(timed_pass(&buf));
    }
    times.sort();
    Baseline {
        buffer_bytes: buf.len() as u64 * 8,
        warmups,
        times,
    }
}

/// Writes a distinct non-zero value to every element.
///
/// A freshly mapped allocation can have all its pages backed by one shared
/// zero frame, so reading it would stay inside L1 and report a bandwidth the
/// memory system never delivered. Writing every element forces a private
/// frame per page.
pub fn fill(buf: &mut [u64]) {
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    }
}

fn timed_pass(buf: &[u64]) -> Duration {
    let start = Instant::now();
    let sum = read_pass(buf);
    let elapsed = start.elapsed();
    black_box(sum);
    elapsed
}

/// Sums the buffer sequentially.
///
/// Eight independent accumulators, so the loop is bounded by the read path
/// rather than by the latency of a single dependency chain.
pub fn read_pass(buf: &[u64]) -> u64 {
    let mut acc = [0u64; 8];
    let (chunks, tail) = buf.as_chunks::<8>();
    for chunk in chunks {
        for (slot, value) in acc.iter_mut().zip(chunk) {
            *slot = slot.wrapping_add(*value);
        }
    }
    let mut total = 0u64;
    for slot in acc {
        total = total.wrapping_add(slot);
    }
    for value in tail {
        total = total.wrapping_add(*value);
    }
    total
}
