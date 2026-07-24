//! Environment capture, against synthetic /proc files.

use std::fs;
use std::path::{Path, PathBuf};

use stride_bench::ProbeError;
use stride_bench::env::{CPUINFO, FEATURES, LOADAVG, detect};

fn fixture(name: &str, contents: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    fs::write(&path, contents).unwrap();
    path
}

const CPUINFO_SAMPLE: &str = "processor\t: 0
vendor_id\t: GenuineIntel
model\t\t: 78
model name\t: Intel(R) Core(TM) i7-6500U CPU @ 2.50GHz
stepping\t: 3
";

#[test]
fn model_name_is_taken_verbatim() {
    let cpuinfo = fixture("cpuinfo_ok", CPUINFO_SAMPLE);
    let loadavg = fixture("loadavg_ok", "0.32 0.22 0.33 1/512 82811\n");
    let environment = detect(&cpuinfo, &loadavg).unwrap();
    // Verbatim so it can be diffed against a captured lscpu.
    assert_eq!(
        environment.cpu_model,
        "Intel(R) Core(TM) i7-6500U CPU @ 2.50GHz"
    );
    assert_eq!(environment.load_average, "0.32 0.22 0.33");
    assert_eq!(environment.features.len(), FEATURES.len());
}

#[test]
fn model_line_is_not_confused_with_the_model_number() {
    let cpuinfo = fixture("cpuinfo_model_only", "processor\t: 0\nmodel\t\t: 78\n");
    let loadavg = fixture("loadavg_for_model", "0.00 0.00 0.00 1/1 1\n");
    match detect(&cpuinfo, &loadavg) {
        Err(ProbeError::MissingField { field, .. }) => assert_eq!(field, "model name"),
        other => panic!("expected a missing model name, got {other:?}"),
    }
}

#[test]
fn a_short_loadavg_is_rejected() {
    let cpuinfo = fixture("cpuinfo_for_load", CPUINFO_SAMPLE);
    let loadavg = fixture("loadavg_short", "0.32 0.22\n");
    match detect(&cpuinfo, &loadavg) {
        Err(ProbeError::MissingField { field, .. }) => assert_eq!(field, "three load averages"),
        other => panic!("expected a missing load average, got {other:?}"),
    }
}

#[test]
fn missing_files_are_named_not_guessed() {
    let absent = Path::new(env!("CARGO_TARGET_TMPDIR")).join("absent_proc_file");
    let _ = fs::remove_file(&absent);
    let loadavg = fixture("loadavg_for_absent", "0.0 0.0 0.0 1/1 1\n");
    match detect(&absent, &loadavg) {
        Err(ProbeError::Unreadable { path, .. }) => assert_eq!(path, absent),
        other => panic!("expected an Unreadable naming the path, got {other:?}"),
    }
}

#[test]
fn the_real_machine_is_readable() {
    let environment = detect(Path::new(CPUINFO), Path::new(LOADAVG)).unwrap();
    assert!(!environment.cpu_model.is_empty());
    assert_eq!(environment.features.len(), FEATURES.len());
    println!("{environment:?}");
}
