//! Benchmark-only comparison: scalar, bit-identical vector, and FMA vector over
//! the three shapes in one invocation, on the same machine state.
//!
//! This is a measurement instrument. It names the FMA kernel directly; nothing
//! in the library dispatches to it. It exists to replace an estimate of the
//! FMA throughput cost with a number.

use std::path::Path;
use std::process::ExitCode;

use stride::{GemvError, fma, scalar, simd};
use stride_bench::UNSAFE_BLOCKS;
use stride_bench::cache::{self, CPU_ROOT};
use stride_bench::gemv::{
    SEED, SHAPES, Shape, Timing, bench, bytes_read, gbps, shape_inputs, weight_bytes,
};

type Kernel = fn(&[u8], &[f32], &mut [f32], usize, usize) -> Result<(), GemvError>;

fn main() -> ExitCode {
    let l3 = match cache::detect(Path::new(CPU_ROOT)) {
        Ok(l3) => l3,
        Err(e) => {
            eprintln!("fma_compare: {e}");
            return ExitCode::FAILURE;
        }
    };

    println!("fma comparison  scalar vs bit-identical vector vs fma vector");
    println!("  l3 aggregate      {} bytes", l3.aggregate_bytes);
    println!("  vector avx2       {}", simd::available());
    println!("  fma avx2+fma      {}", fma::available());
    println!("  seed              {SEED:#018x}");
    println!();

    for shape in &SHAPES {
        if let Err(e) = report_shape(shape, &l3) {
            eprintln!("fma_compare: {shape}: {e}", shape = shape.name);
            return ExitCode::FAILURE;
        }
    }

    println!();
    println!("  unsafe blocks     {UNSAFE_BLOCKS}");
    ExitCode::SUCCESS
}

fn report_shape(shape: &Shape, l3: &cache::L3) -> Result<(), GemvError> {
    let (pool, x, _plan) = shape_inputs(shape, l3, SEED);
    let bytes = bytes_read(shape.m, shape.k);

    let scalar = bench(scalar::gemv, &pool, &x, shape.m, shape.k)?;
    let vector = run(simd::gemv, &pool, &x, shape.m, shape.k)?;
    let fma_t = run(fma::gemv_fma, &pool, &x, shape.m, shape.k)?;

    let rel = fma_vs_scalar_error(&pool[0], &x, shape.m, shape.k)?;

    println!(
        "shape {}  m={} k={}  weight_bytes={}",
        shape.name,
        shape.m,
        shape.k,
        weight_bytes(shape.m, shape.k)
    );
    println!("  bytes read/call   {bytes}");
    println!("  {:<18}{:>12}{:>14}", "kernel", "min GB/s", "median GB/s");
    row("scalar", Some(&scalar), bytes);
    row("vector (bit-id)", vector.as_ref(), bytes);
    row("fma", fma_t.as_ref(), bytes);
    match rel {
        Some(e) => println!("  fma vs scalar max relative error   {e:.3e}"),
        None => println!("  fma vs scalar max relative error   n/a (fma unavailable)"),
    }
    println!();
    Ok(())
}

/// Runs a kernel, mapping an absent feature to `None` rather than an error.
fn run(kernel: Kernel, pool: &[Vec<u8>], x: &[f32], m: usize, k: usize) -> Result<Option<Timing>, GemvError> {
    match bench(kernel, pool, x, m, k) {
        Ok(t) => Ok(Some(t)),
        Err(GemvError::Unsupported { .. }) => Ok(None),
        Err(e) => Err(e),
    }
}

fn row(label: &str, timing: Option<&Timing>, bytes: u64) {
    match timing {
        Some(t) => println!(
            "  {label:<18}{:>12.3}{:>14.3}",
            gbps(bytes, t.min()),
            gbps(bytes, t.median())
        ),
        None => println!("  {label:<18}{:>12}{:>14}", "n/a", "n/a"),
    }
}

/// Largest relative difference between the FMA output and the scalar reference
/// over the whole matrix, so a numerically broken FMA path shows up as a huge
/// error rather than a plausible-looking speed.
fn fma_vs_scalar_error(w: &[u8], x: &[f32], m: usize, k: usize) -> Result<Option<f64>, GemvError> {
    if !fma::available() {
        return Ok(None);
    }
    let mut ys = vec![0.0f32; m];
    let mut yf = vec![0.0f32; m];
    scalar::gemv(w, x, &mut ys, m, k)?;
    fma::gemv_fma(w, x, &mut yf, m, k)?;

    let mut worst = 0.0f64;
    for (s, f) in ys.iter().zip(&yf) {
        let (s, f) = (*s as f64, *f as f64);
        let denom = s.abs().max(1.0);
        worst = worst.max((s - f).abs() / denom);
    }
    Ok(Some(worst))
}
