use std::path::Path;
use std::process::ExitCode;

use stride_bench::cache::{self, CPU_ROOT, L3};
use stride_bench::env::{self, CPUINFO, Environment, LOADAVG};
use stride_bench::stream::{self, Baseline};
use stride_bench::{ProbeError, UNSAFE_BLOCKS};

const PASSES: usize = 10;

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

fn run() -> Result<(), ProbeError> {
    let environment = env::detect(Path::new(CPUINFO), Path::new(LOADAVG))?;
    let l3 = cache::detect(Path::new(CPU_ROOT))?;

    report_environment(&environment);
    report_cache(&l3);

    let bytes = stream::buffer_bytes(l3.aggregate_bytes);
    let baseline = stream::baseline(bytes, PASSES);
    report_baseline(&baseline, &l3);

    println!();
    println!("unsafe blocks       {UNSAFE_BLOCKS}");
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
        "  best              {:>9} us    {:>7.3} GB/s",
        baseline.best().as_micros(),
        baseline.gbps(baseline.best())
    );
    println!(
        "  median            {:>9} us    {:>7.3} GB/s",
        baseline.median().as_micros(),
        baseline.gbps(baseline.median())
    );
    println!("  GB/s is bytes / 1e9 per second, measured in process");
}
