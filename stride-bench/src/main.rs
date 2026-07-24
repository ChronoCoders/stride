use std::fmt;
use std::path::Path;
use std::process::ExitCode;

use stride::GemvError;
use stride_bench::cache::{self, CPU_ROOT, L3};
use stride_bench::env::{self, CPUINFO, Environment, LOADAVG};
use stride_bench::gemv::{self, ShapeResult, Timing};
use stride_bench::stream::{self, Baseline};
use stride_bench::{ProbeError, UNSAFE_BLOCKS};

enum RunError {
    Probe(ProbeError),
    Gemv(GemvError),
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Probe(e) => write!(f, "{e}"),
            Self::Gemv(e) => write!(f, "{e}"),
        }
    }
}

impl From<ProbeError> for RunError {
    fn from(e: ProbeError) -> Self {
        Self::Probe(e)
    }
}

impl From<GemvError> for RunError {
    fn from(e: GemvError) -> Self {
        Self::Gemv(e)
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("stride-bench: {err}");
            eprintln!("stride-bench: this run is invalid, no reading was produced");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), RunError> {
    let environment = env::detect(Path::new(CPUINFO), Path::new(LOADAVG))?;
    let l3 = cache::detect(Path::new(CPU_ROOT))?;

    report_environment(&environment);
    report_cache(&l3);

    let streaming_bytes = stream::buffer_bytes(l3.aggregate_bytes);
    let report = gemv::measure(l3.aggregate_bytes, streaming_bytes)?;

    report_baseline(&report.baseline, &l3);
    for shape in &report.shapes {
        report_shape(shape, &l3);
    }

    let total_pool: u64 = report.shapes.iter().map(|s| s.pool_bytes).sum();
    println!();
    println!("run");
    println!("  total pool RAM    {total_pool} bytes");
    println!("  unsafe blocks     {UNSAFE_BLOCKS}");
    println!("  seed              {:#018x}", report.seed);
    Ok(())
}

fn report_environment(environment: &Environment) {
    let present: Vec<&str> = environment
        .features
        .iter()
        .filter(|(_, ok)| *ok)
        .map(|(name, _)| *name)
        .collect();
    let absent: Vec<&str> = environment
        .features
        .iter()
        .filter(|(_, ok)| !*ok)
        .map(|(name, _)| *name)
        .collect();

    println!("environment");
    println!("  cpu model         {}", environment.cpu_model);
    println!("  isa present       {}", present.join(" "));
    println!("  isa absent        {}", absent.join(" "));
    println!("  load average      {}", environment.load_average);
}

fn report_cache(l3: &L3) {
    println!();
    println!("cache               from {CPU_ROOT}");
    println!(
        "  l3 slice          {} bytes    cpus {}",
        l3.slice_bytes, l3.slice_cpus
    );
    println!(
        "  l3 aggregate      {} bytes    {} instance(s)",
        l3.aggregate_bytes, l3.instances
    );
}

fn report_baseline(baseline: &Baseline, l3: &L3) {
    let rotation = baseline.buffer_bytes as f64 / l3.aggregate_bytes as f64;
    println!();
    println!("streaming read baseline");
    println!("  buffer            {} bytes", baseline.buffer_bytes);
    println!("  rotation          {rotation:.2}x aggregate l3");
    println!("  warmup passes     {}", baseline.warmups);
    println!("  timed passes      {}", baseline.times.len());
    println!(
        "  best              {:>9} us    {:>8.3} GB/s",
        baseline.best().as_micros(),
        baseline.gbps(baseline.best())
    );
    println!(
        "  median            {:>9} us    {:>8.3} GB/s",
        baseline.median().as_micros(),
        baseline.gbps(baseline.median())
    );
    println!("  GB/s is bytes / 1e9 per second, measured in process");
}

fn report_shape(shape: &ShapeResult, l3: &L3) {
    println!();
    println!("shape {}", shape.name);
    println!("  m                 {}", shape.m);
    println!("  k                 {}", shape.k);
    println!("  weight bytes      {}", shape.weight_bytes);
    println!("  x bytes           {}", shape.x_bytes);
    println!("  y bytes           {}", shape.y_bytes);
    println!("  aggregate l3      {} bytes", l3.aggregate_bytes);
    println!(
        "  l3 slice          {} bytes    cpus {}",
        l3.slice_bytes, l3.slice_cpus
    );
    println!("  rotation copies   {}", shape.instances);
    println!("  pool bytes        {}", shape.pool_bytes);
    println!("  pool multiple     {:.4}x aggregate l3", shape.rotation_multiple);
    if !shape.rotation_applied {
        println!("  WARNING: pool below 2x aggregate l3 even after rotation");
        println!("           this shape was measured partly from cache; the run is");
        println!("           not a memory bandwidth result");
    }
    println!("  bytes read/call   {}", shape.bytes_read);

    report_timing("scalar", &shape.scalar, shape.bytes_read);
    match &shape.vector {
        Some(t) => report_timing("vector", t, shape.bytes_read),
        None => println!("  vector            avx2 not detected, kernel not run"),
    }
}

fn report_timing(label: &str, t: &Timing, bytes_read: u64) {
    println!("  {label} warmups     {}", t.warmups);
    println!(
        "  {label} min        {:>9} us    {:>8.3} GB/s",
        t.min().as_micros(),
        gemv::gbps(bytes_read, t.min())
    );
    println!(
        "  {label} median     {:>9} us    {:>8.3} GB/s",
        t.median().as_micros(),
        gemv::gbps(bytes_read, t.median())
    );
    println!("  {label} p99        {:>9} us", t.p99().as_micros());
}
