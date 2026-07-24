//! Sysfs topology parsing, against synthetic trees.

use std::fs;
use std::path::{Path, PathBuf};

use stride_bench::ProbeError;
use stride_bench::cache::detect;

/// A fresh tree per test, named so a failure points at its own directory.
fn root(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    if path.exists() {
        fs::remove_dir_all(&path).unwrap();
    }
    fs::create_dir_all(&path).unwrap();
    path
}

/// One cache index directory: level, size and the cpus sharing it.
fn index(root: &Path, cpu: &str, index: usize, level: &str, size: &str, shared: &str) {
    let dir = root.join(cpu).join("cache").join(format!("index{index}"));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("level"), format!("{level}\n")).unwrap();
    fs::write(dir.join("size"), format!("{size}\n")).unwrap();
    fs::write(dir.join("shared_cpu_list"), format!("{shared}\n")).unwrap();
}

/// Private caches at L1 and L2, which must be ignored, plus one L3.
fn cpu_with_l3(root: &Path, cpu: usize, l3_size: &str, l3_shared: &str) {
    let name = format!("cpu{cpu}");
    index(root, &name, 0, "1", "32K", &cpu.to_string());
    index(root, &name, 2, "2", "256K", &cpu.to_string());
    index(root, &name, 3, "3", l3_size, l3_shared);
}

#[test]
fn monolithic_part_has_one_instance() {
    let root = root("monolithic");
    for cpu in 0..4 {
        cpu_with_l3(&root, cpu, "4096K", "0-3");
    }
    let l3 = detect(&root).unwrap();
    assert_eq!(l3.slice_bytes, 4 * 1024 * 1024);
    assert_eq!(l3.aggregate_bytes, 4 * 1024 * 1024);
    assert_eq!(l3.instances, 1);
    assert_eq!(l3.slice_cpus, "0-3");
}

#[test]
fn chiplet_part_aggregates_distinct_instances() {
    let root = root("chiplet");
    for cpu in 0..8 {
        cpu_with_l3(&root, cpu, "32768K", "0-7");
    }
    for cpu in 8..16 {
        cpu_with_l3(&root, cpu, "32768K", "8-15");
    }
    let l3 = detect(&root).unwrap();
    // A single thread reaches its own 32 MiB; lscpu would report the 64 MiB sum.
    assert_eq!(l3.slice_bytes, 32 * 1024 * 1024);
    assert_eq!(l3.aggregate_bytes, 64 * 1024 * 1024);
    assert_eq!(l3.instances, 2);
    assert_eq!(l3.slice_cpus, "0-7");
}

#[test]
fn four_domains_do_not_collapse() {
    let root = root("four_ccds");
    for cpu in 0..32 {
        let domain = cpu / 8;
        cpu_with_l3(&root, cpu, "16384K", &format!("{}-{}", domain * 8, domain * 8 + 7));
    }
    let l3 = detect(&root).unwrap();
    assert_eq!(l3.instances, 4);
    assert_eq!(l3.aggregate_bytes, 64 * 1024 * 1024);
    assert_eq!(l3.slice_bytes, 16 * 1024 * 1024);
}

#[test]
fn size_suffixes_are_binary() {
    for (raw, want) in [
        ("4096K", 4u64 * 1024 * 1024),
        ("32M", 32 * 1024 * 1024),
        ("1G", 1024 * 1024 * 1024),
        ("524288", 524_288),
    ] {
        let root = root(&format!("suffix_{raw}"));
        cpu_with_l3(&root, 0, raw, "0");
        let l3 = detect(&root).unwrap();
        assert_eq!(l3.aggregate_bytes, want, "size {raw:?}");
    }
}

#[test]
fn lower_levels_alone_are_not_an_l3() {
    let root = root("no_l3");
    index(&root, "cpu0", 0, "1", "32K", "0");
    index(&root, "cpu0", 2, "2", "256K", "0");
    assert!(matches!(
        detect(&root),
        Err(ProbeError::NoL3 { cpus_scanned: 1, .. })
    ));
}

#[test]
fn l3_that_does_not_serve_cpu0_is_rejected() {
    let root = root("no_cpu0_l3");
    index(&root, "cpu0", 0, "1", "32K", "0");
    cpu_with_l3(&root, 1, "4096K", "1");
    assert!(matches!(detect(&root), Err(ProbeError::NoL3ForCpu0 { .. })));
}

#[test]
fn missing_root_is_named_not_guessed() {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("absent_root");
    let _ = fs::remove_dir_all(&path);
    match detect(&path) {
        Err(ProbeError::Unreadable { path: named, .. }) => assert_eq!(named, path),
        other => panic!("expected an Unreadable naming the path, got {other:?}"),
    }
}

#[test]
fn missing_size_file_is_named_not_guessed() {
    let root = root("no_size_file");
    let dir = root.join("cpu0").join("cache").join("index3");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("level"), "3\n").unwrap();
    fs::write(dir.join("shared_cpu_list"), "0\n").unwrap();
    match detect(&root) {
        Err(ProbeError::Unreadable { path, .. }) => assert!(path.ends_with("size")),
        other => panic!("expected an Unreadable for size, got {other:?}"),
    }
}

#[test]
fn malformed_fields_are_rejected() {
    for (n, bad_size) in ["abc", "0", "12X", "", "-4096K"].iter().enumerate() {
        let root = root(&format!("bad_size_{n}"));
        cpu_with_l3(&root, 0, bad_size, "0");
        match detect(&root) {
            Err(ProbeError::Malformed { field, value, .. }) => {
                assert_eq!(field, "size");
                assert_eq!(value, *bad_size);
            }
            other => panic!("size {bad_size:?} should be malformed, got {other:?}"),
        }
    }

    let root = root("bad_level");
    index(&root, "cpu0", 3, "three", "4096K", "0");
    match detect(&root) {
        Err(ProbeError::Malformed { field, value, .. }) => {
            assert_eq!(field, "level");
            assert_eq!(value, "three");
        }
        other => panic!("expected a malformed level, got {other:?}"),
    }
}

#[test]
fn non_cpu_directories_are_ignored() {
    let root = root("noise");
    for cpu in 0..2 {
        cpu_with_l3(&root, cpu, "4096K", "0-1");
    }
    // Real sysfs carries these alongside the cpuN entries. They are given a
    // plausible L3 of their own, so a prefix match that does not insist on
    // digits would inflate the aggregate rather than merely being untidy.
    for noise in ["cpufreq", "cpuidle", "power", "cpuX", "cpu0extra"] {
        index(&root, noise, 3, "3", "512M", "0-999");
    }
    let l3 = detect(&root).unwrap();
    assert_eq!(l3.instances, 1);
    assert_eq!(l3.aggregate_bytes, 4 * 1024 * 1024);
    assert_eq!(l3.slice_cpus, "0-1");
}

#[test]
fn cpu_without_a_cache_directory_is_skipped() {
    let root = root("offline_cpu");
    cpu_with_l3(&root, 0, "4096K", "0-1");
    fs::create_dir_all(root.join("cpu1")).unwrap();
    let l3 = detect(&root).unwrap();
    assert_eq!(l3.instances, 1);
    assert_eq!(l3.slice_bytes, 4 * 1024 * 1024);
}

#[test]
fn the_real_machine_is_readable() {
    let root = Path::new(stride_bench::cache::CPU_ROOT);
    let l3 = detect(root).unwrap();
    assert!(l3.slice_bytes > 0);
    assert!(l3.aggregate_bytes >= l3.slice_bytes);
    assert!(l3.instances >= 1);
    println!("{l3:?}");
}
