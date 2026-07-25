//! The GEMV benchmark: three Llama 3 8B projection shapes, each measured
//! against the scalar and vector kernels, reported separately.

use std::time::{Duration, Instant};

use stride::{GemvError, scalar, simd};

use crate::cache::L3;
use crate::stream::{self, Baseline};

/// Untimed runs before timing, so the first timed run is not charged for
/// faulting in the pool.
pub const WARMUP_RUNS: usize = 3;

/// Timed runs per shape per kernel.
pub const TIMED_RUNS: usize = 50;

/// Seed for the synthetic weights and inputs. Printed with the report.
pub const SEED: u64 = 0x9d2c_5681_bf30_11a7;

/// A projection shape. `M` rows of `K` q4_0 weights.
pub struct Shape {
    pub name: &'static str,
    pub m: usize,
    pub k: usize,
}

/// From Llama 3 8B: hidden 4096, intermediate 14336, GQA ratio 4.
pub const SHAPES: [Shape; 3] = [
    Shape { name: "ffn_up", m: 14336, k: 4096 },
    Shape { name: "attn_qo", m: 4096, k: 4096 },
    Shape { name: "attn_kv", m: 1024, k: 4096 },
];

/// Weight bytes of an `M` by `K` q4_0 matrix, from the block count: each row is
/// `ceil(K / 32)` blocks of 18 bytes.
pub fn weight_bytes(m: usize, k: usize) -> u64 {
    (m as u64) * (k as u64).div_ceil(32) * 18
}

/// Bytes read per call: the weights plus the `K`-element `f32` input. The
/// output is written, not read, and is reported separately.
pub fn bytes_read(m: usize, k: usize) -> u64 {
    weight_bytes(m, k) + (k as u64) * 4
}

/// Copies of the weight buffer to cycle through so consecutive runs do not
/// reuse resident lines.
///
/// Every shape rotates, with no size test. A matrix whose single footprint does
/// not itself exceed the cache is given enough copies that the pool does; a
/// small matrix simply needs more of them. Sizing is against aggregate L3, not
/// the per-instance slice, so a chiplet part over-rotates, which is the safe
/// direction.
pub fn pool_instances(weight_bytes: u64, aggregate_l3: u64) -> usize {
    (2 * aggregate_l3).div_ceil(weight_bytes).max(1) as usize
}

/// Which pool copy run `run` reads.
pub fn rotation_index(run: usize, instances: usize) -> usize {
    run % instances
}

/// Nearest-rank percentile of an ascending sample: the smallest element with at
/// least `num/den` of the sample at or below it.
pub fn percentile(sorted: &[Duration], num: u64, den: u64) -> Duration {
    let n = sorted.len() as u64;
    let rank = (num * n).div_ceil(den).max(1);
    sorted[(rank - 1).min(n - 1) as usize]
}

/// Decimal GB/s: bytes per 1e9 per second.
pub fn gbps(bytes: u64, elapsed: Duration) -> f64 {
    bytes as f64 / 1e9 / elapsed.as_secs_f64()
}

/// A minimal xorshift, so weights and inputs are reproducible without a
/// dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.0 = s;
        s
    }

    /// An f16 with exponent 1..=15, so scales are finite and never denormal;
    /// denormal results would trip slow microcode and corrupt the timing.
    fn modest_f16(&mut self) -> u16 {
        let bits = self.next();
        let exp = 1 + (bits >> 20) as u16 % 15;
        ((bits as u16) & 0x83ff) | (exp << 10)
    }

    fn unit_f32(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 8_388_608.0 - 1.0
    }
}

/// Fills a weight buffer with valid q4_0 blocks: a modest finite scale and
/// random nibbles per block.
fn fill_weights(buf: &mut [u8], rng: &mut Rng) {
    for block in buf.chunks_mut(18) {
        let scale = rng.modest_f16().to_le_bytes();
        block[0] = scale[0];
        block[1] = scale[1];
        for byte in &mut block[2..] {
            *byte = rng.next() as u8;
        }
    }
}

/// Sorted timings from one shape and one kernel, with the warmup count so its
/// removal fails a test rather than passing silently.
pub struct Timing {
    pub warmups: usize,
    pub times: Vec<Duration>,
}

impl Timing {
    pub fn min(&self) -> Duration {
        self.times[0]
    }

    pub fn median(&self) -> Duration {
        percentile(&self.times, 1, 2)
    }

    pub fn p99(&self) -> Duration {
        percentile(&self.times, 99, 100)
    }
}

type Kernel = fn(&[u8], &[f32], &mut [f32], usize, usize) -> Result<(), GemvError>;

/// Warms up, then times `TIMED_RUNS` calls of `kernel`, cycling the weight
/// pool. Errors from the kernel propagate; a mismatched dimension or an absent
/// feature is not swallowed.
pub fn bench(kernel: Kernel, pool: &[Vec<u8>], x: &[f32], m: usize, k: usize) -> Result<Timing, GemvError> {
    let mut y = vec![0.0f32; m];
    let instances = pool.len();

    let warmups = (0..WARMUP_RUNS)
        .map(|run| {
            let w = &pool[rotation_index(run, instances)];
            kernel(w, x, &mut y, m, k).map(|()| 1usize)
        })
        .sum::<Result<usize, GemvError>>()?;

    let mut times = Vec::with_capacity(TIMED_RUNS);
    for run in 0..TIMED_RUNS {
        let w = &pool[rotation_index(run, instances)];
        let (result, elapsed) = time_call(|| kernel(w, x, &mut y, m, k));
        result?;
        std::hint::black_box(&y);
        times.push(elapsed);
    }
    times.sort();
    Ok(Timing { warmups, times })
}

/// Times a single call. The value returned comes from inside the timed region,
/// so the call cannot be lifted out of it without breaking the data flow.
pub fn time_call<T>(f: impl FnOnce() -> T) -> (T, Duration) {
    let start = Instant::now();
    let out = f();
    let elapsed = start.elapsed();
    (out, elapsed)
}

/// The rotation plan for one shape: how many copies, how much memory, and
/// whether the pool clears twice aggregate L3.
pub struct ShapePlan {
    pub instances: usize,
    pub pool_bytes: u64,
    pub rotation_multiple: f64,
    pub rotation_applied: bool,
}

/// Plans a shape's rotation pool from cache topology.
///
/// Sizing is taken from **aggregate** L3, never the per-instance slice: on a
/// chiplet part a single thread sees only its slice, but sizing to the
/// aggregate over-rotates, and over-rotation is the safe direction. Taking the
/// slice here would shrink every pool by the instance count and let the shapes
/// measure cache on exactly the machines the rotation exists for.
///
/// Takes topology as data. It does not read sysfs; detection stays in the
/// caller.
pub fn plan_shape(weight_bytes: u64, l3: &L3) -> ShapePlan {
    let instances = pool_instances(weight_bytes, l3.aggregate_bytes);
    let pool_bytes = weight_bytes * instances as u64;
    ShapePlan {
        instances,
        pool_bytes,
        rotation_multiple: pool_bytes as f64 / l3.aggregate_bytes as f64,
        rotation_applied: pool_bytes >= 2 * l3.aggregate_bytes,
    }
}

/// Builds one shape's rotation pool and input vector from a seed, so a caller
/// can bench several kernels on identical data. The main harness threads a
/// single RNG across shapes and does not use this; it exists for the FMA
/// comparison, where scalar, vector, and FMA must see the same weights.
pub fn shape_inputs(shape: &Shape, l3: &L3, seed: u64) -> (Vec<Vec<u8>>, Vec<f32>, ShapePlan) {
    let wb = weight_bytes(shape.m, shape.k);
    let plan = plan_shape(wb, l3);
    let mut rng = Rng(seed);
    let pool = (0..plan.instances)
        .map(|_| {
            let mut buf = vec![0u8; wb as usize];
            fill_weights(&mut buf, &mut rng);
            buf
        })
        .collect();
    let x = (0..shape.k).map(|_| rng.unit_f32()).collect();
    (pool, x, plan)
}

/// One shape's full measurement.
pub struct ShapeResult {
    pub name: &'static str,
    pub m: usize,
    pub k: usize,
    pub weight_bytes: u64,
    pub x_bytes: u64,
    pub y_bytes: u64,
    pub bytes_read: u64,
    pub instances: usize,
    pub pool_bytes: u64,
    pub rotation_multiple: f64,
    pub rotation_applied: bool,
    pub scalar: Timing,
    pub vector: Option<Timing>,
}

/// The whole run: the streaming baseline and the three shapes.
pub struct Report {
    pub baseline: Baseline,
    pub baseline_bytes: u64,
    pub shapes: Vec<ShapeResult>,
    pub seed: u64,
}

/// Runs the streaming baseline, frees its buffer, then measures the shapes.
///
/// The baseline runs first and returns only its statistics, so its buffer is
/// gone before any rotation pool is allocated; the two large allocations never
/// coexist. `assemble` takes the baseline by value, which is what fixes that
/// order.
pub fn measure(l3: &L3) -> Result<Report, GemvError> {
    let streaming_bytes = stream::buffer_bytes(l3.aggregate_bytes);
    let baseline = stream::baseline(streaming_bytes, stream::WARMUP_PASSES.max(1) + 9);
    assemble(baseline, streaming_bytes, l3)
}

fn assemble(baseline: Baseline, baseline_bytes: u64, l3: &L3) -> Result<Report, GemvError> {
    let mut rng = Rng(SEED);
    let mut shapes = Vec::with_capacity(SHAPES.len());

    for shape in &SHAPES {
        let wb = weight_bytes(shape.m, shape.k);
        let plan = plan_shape(wb, l3);
        let pool: Vec<Vec<u8>> = (0..plan.instances)
            .map(|_| {
                let mut buf = vec![0u8; wb as usize];
                fill_weights(&mut buf, &mut rng);
                buf
            })
            .collect();
        let x: Vec<f32> = (0..shape.k).map(|_| rng.unit_f32()).collect();

        let scalar = bench(scalar::gemv, &pool, &x, shape.m, shape.k)?;
        let vector = match bench(simd::gemv, &pool, &x, shape.m, shape.k) {
            Ok(t) => Some(t),
            Err(GemvError::Unsupported { .. }) => None,
            Err(e) => return Err(e),
        };

        shapes.push(ShapeResult {
            name: shape.name,
            m: shape.m,
            k: shape.k,
            weight_bytes: wb,
            x_bytes: (shape.k as u64) * 4,
            y_bytes: (shape.m as u64) * 4,
            bytes_read: bytes_read(shape.m, shape.k),
            instances: plan.instances,
            pool_bytes: plan.pool_bytes,
            rotation_multiple: plan.rotation_multiple,
            rotation_applied: plan.rotation_applied,
            scalar,
            vector,
        });
    }

    Ok(Report {
        baseline,
        baseline_bytes,
        shapes,
        seed: SEED,
    })
}
