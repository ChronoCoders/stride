//! Per-token latency recording. See SPEC-SERVE.md.
//!
//! Two regimes kept apart: prefill happens once and scales with prompt length,
//! decode happens per token. Averaging them describes neither.
//!
//! The timer wraps model work and nothing else. Detokenisation, serialisation
//! and socket writes sit outside it, because a figure that includes them stops
//! describing the engine and starts describing the transport, and the HTTP path
//! would then report worse latency than the CLI for identical work.
//!
//! Absolutes only. Nothing here divides: no rate, no throughput, no ratio. A
//! rate invites comparison against numbers measured on other hardware, and this
//! project does not publish those.

use core::fmt;

/// Why a recording was rejected.
#[derive(Debug, PartialEq, Eq)]
pub enum LatencyError {
    /// More samples than the reserved capacity. Never a silent drop and never
    /// a reallocation.
    Full { capacity: usize },
    /// A summary was asked for with no decode samples.
    Empty,
}

impl fmt::Display for LatencyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full { capacity } => {
                write!(f, "latency recorder is full at {capacity} samples")
            }
            Self::Empty => write!(f, "no decode samples were recorded"),
        }
    }
}

/// Nanosecond statistics over the decode samples. Absolutes only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Summary {
    pub count: usize,
    pub min_ns: u64,
    pub median_ns: u64,
    pub p95_ns: u64,
    pub p99_ns: u64,
    pub max_ns: u64,
    /// `p99 - median`. Reported because a tail far above the median is the
    /// interesting failure and a median alone hides it.
    pub spread_ns: u64,
}

/// Nearest-rank percentile over an ascending slice.
///
/// `rank = ceil(p/100 * n)` clamped to `[1, n]`, index `rank - 1`. Stated in
/// SPEC-SERVE.md because an off-by-one here is silent: it returns a real
/// observed sample, just the wrong one.
///
/// No interpolation. It would invent values never observed, and at these
/// sample counts it would mostly average two adjacent measurements.
fn nearest_rank(sorted: &[u64], percentile: u32) -> u64 {
    let n = sorted.len();
    if n == 0 {
        return 0;
    }
    // Integer ceil of p * n / 100 without floating point.
    let rank = (percentile as usize * n).div_ceil(100).clamp(1, n);
    sorted[rank - 1]
}

/// Per-token timings for one generation.
pub struct Latency {
    prefill_ns: u64,
    decode_ns: Vec<u64>,
    /// Sorted copy for `summary`, reserved up front so summarising allocates
    /// nothing either.
    scratch: Vec<u64>,
    capacity: usize,
}

impl Latency {
    /// Reserves room for `capacity` decode samples. Nothing after this
    /// allocates.
    pub fn with_capacity(capacity: usize) -> Self {
        Latency {
            prefill_ns: 0,
            decode_ns: Vec::with_capacity(capacity),
            scratch: Vec::with_capacity(capacity),
            capacity,
        }
    }

    /// The whole prompt, recorded once.
    pub fn set_prefill_ns(&mut self, ns: u64) {
        self.prefill_ns = ns;
    }

    pub fn prefill_ns(&self) -> u64 {
        self.prefill_ns
    }

    /// One generated token. A bounds check and a push into reserved space.
    pub fn push_decode_ns(&mut self, ns: u64) -> Result<(), LatencyError> {
        if self.decode_ns.len() == self.capacity {
            return Err(LatencyError::Full {
                capacity: self.capacity,
            });
        }
        self.decode_ns.push(ns);
        Ok(())
    }

    pub fn decode_samples(&self) -> &[u64] {
        &self.decode_ns
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Clears both regimes, keeping the reserved buffers.
    pub fn clear(&mut self) {
        self.prefill_ns = 0;
        self.decode_ns.clear();
        self.scratch.clear();
    }

    /// Statistics over the decode samples.
    ///
    /// Sorts into the reserved scratch, so this allocates nothing. It runs once
    /// after generation and is outside the decode loop regardless; keeping it
    /// allocation-free costs one field and removes the need to argue about
    /// where the loop ends.
    pub fn summary(&mut self) -> Result<Summary, LatencyError> {
        if self.decode_ns.is_empty() {
            return Err(LatencyError::Empty);
        }
        self.scratch.clear();
        self.scratch.extend_from_slice(&self.decode_ns);
        self.scratch.sort_unstable();

        let s = &self.scratch;
        let median = nearest_rank(s, 50);
        let p99 = nearest_rank(s, 99);
        Ok(Summary {
            count: s.len(),
            min_ns: s[0],
            median_ns: median,
            p95_ns: nearest_rank(s, 95),
            p99_ns: p99,
            max_ns: s[s.len() - 1],
            spread_ns: p99.saturating_sub(median),
        })
    }
}
