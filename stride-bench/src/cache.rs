//! Cache topology read from sysfs.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::ProbeError;

/// Sysfs directory the topology is read from.
pub const CPU_ROOT: &str = "/sys/devices/system/cpu";

/// Level 3 cache as sysfs describes it.
///
/// `slice_bytes` and `aggregate_bytes` differ on chiplet parts, where a single
/// thread only ever reaches its own domain's slice while `lscpu` reports the
/// sum. Both are carried so the report can show both.
#[derive(Debug)]
pub struct L3 {
    /// Size of the instance serving cpu0.
    pub slice_bytes: u64,
    /// Sum over distinct instances.
    pub aggregate_bytes: u64,
    /// Number of distinct instances.
    pub instances: usize,
    /// `shared_cpu_list` of the instance serving cpu0.
    pub slice_cpus: String,
}

/// Reads level 3 topology from a sysfs cpu root.
///
/// Every cpu directory is visited, not just cpu0, because the aggregate is
/// only observable by finding every distinct instance. Instances are told
/// apart by `shared_cpu_list`, so the cpus sharing one cache collapse to one
/// entry however many of them report it.
pub fn detect(root: &Path) -> Result<L3, ProbeError> {
    let mut by_domain: BTreeMap<String, u64> = BTreeMap::new();
    let mut cpu0 = None;
    let mut cpus_scanned = 0;

    for cpu_dir in sorted_entries(root)? {
        if !is_cpu_dir(&cpu_dir) {
            continue;
        }
        let cache = cpu_dir.join("cache");
        if !cache.is_dir() {
            continue;
        }
        cpus_scanned += 1;
        for index_dir in sorted_entries(&cache)? {
            if !index_dir.is_dir() {
                continue;
            }
            let level = field(&index_dir, "level")?;
            let parsed = level.parse::<u32>().map_err(|_| ProbeError::Malformed {
                path: index_dir.join("level"),
                field: "level",
                value: level.clone(),
            })?;
            if parsed != 3 {
                continue;
            }
            let raw = field(&index_dir, "size")?;
            let size = parse_size(index_dir.join("size"), &raw)?;
            let cpus = field(&index_dir, "shared_cpu_list")?;
            if cpu_dir.file_name().is_some_and(|n| n == "cpu0") {
                cpu0 = Some((size, cpus.clone()));
            }
            by_domain.insert(cpus, size);
        }
    }

    if by_domain.is_empty() {
        return Err(ProbeError::NoL3 {
            root: root.to_path_buf(),
            cpus_scanned,
        });
    }
    let Some((slice_bytes, slice_cpus)) = cpu0 else {
        return Err(ProbeError::NoL3ForCpu0 {
            root: root.to_path_buf(),
        });
    };
    Ok(L3 {
        slice_bytes,
        aggregate_bytes: by_domain.values().sum(),
        instances: by_domain.len(),
        slice_cpus,
    })
}

fn is_cpu_dir(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_prefix("cpu"))
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

fn sorted_entries(dir: &Path) -> Result<Vec<PathBuf>, ProbeError> {
    let read = fs::read_dir(dir).map_err(|cause| ProbeError::Unreadable {
        path: dir.to_path_buf(),
        cause,
    })?;
    let mut paths = Vec::new();
    for entry in read {
        let entry = entry.map_err(|cause| ProbeError::Unreadable {
            path: dir.to_path_buf(),
            cause,
        })?;
        paths.push(entry.path());
    }
    paths.sort();
    Ok(paths)
}

fn field(dir: &Path, name: &'static str) -> Result<String, ProbeError> {
    let path = dir.join(name);
    fs::read_to_string(&path)
        .map(|s| s.trim().to_owned())
        .map_err(|cause| ProbeError::Unreadable { path, cause })
}

/// Parses a sysfs cache size such as `4096K`. Binary suffixes, as the kernel
/// writes them.
fn parse_size(path: PathBuf, raw: &str) -> Result<u64, ProbeError> {
    let (digits, unit) = match raw.as_bytes().last() {
        Some(b'K') => (&raw[..raw.len() - 1], 1024),
        Some(b'M') => (&raw[..raw.len() - 1], 1024 * 1024),
        Some(b'G') => (&raw[..raw.len() - 1], 1024 * 1024 * 1024),
        _ => (raw, 1),
    };
    match digits.parse::<u64>() {
        Ok(value) if value > 0 => Ok(value * unit),
        _ => Err(ProbeError::Malformed {
            path,
            field: "size",
            value: raw.to_owned(),
        }),
    }
}
