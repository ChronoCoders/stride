//! Environment capture, from /proc so that it can be checked line for line
//! against a manually captured `lscpu`.

use std::fs;
use std::path::Path;

use crate::ProbeError;

pub const CPUINFO: &str = "/proc/cpuinfo";
pub const LOADAVG: &str = "/proc/loadavg";

/// ISA features reported in the banner.
///
/// Presence is recorded for the machine's sake. Which of them a kernel is
/// allowed to use is fixed by SPEC.md and is not inferred from this list.
pub const FEATURES: [&str; 8] = [
    "sse4.2", "avx", "avx2", "fma", "f16c", "bmi1", "bmi2", "avx512f",
];

#[derive(Debug)]
pub struct Environment {
    pub cpu_model: String,
    pub features: Vec<(&'static str, bool)>,
    pub load_average: String,
}

/// Reads the CPU model and load average, and probes for the ISA features in
/// [`FEATURES`].
pub fn detect(cpuinfo: &Path, loadavg: &Path) -> Result<Environment, ProbeError> {
    let info = read(cpuinfo)?;
    let model = info
        .lines()
        .find_map(|line| line.strip_prefix("model name"))
        .and_then(|rest| rest.split_once(':'))
        .map(|(_, value)| value.trim().to_owned())
        .ok_or_else(|| ProbeError::MissingField {
            path: cpuinfo.to_path_buf(),
            field: "model name",
        })?;

    let load = read(loadavg)?;
    let fields: Vec<&str> = load.split_whitespace().take(3).collect();
    if fields.len() < 3 {
        return Err(ProbeError::MissingField {
            path: loadavg.to_path_buf(),
            field: "three load averages",
        });
    }

    Ok(Environment {
        cpu_model: model,
        features: features(),
        load_average: fields.join(" "),
    })
}

fn read(path: &Path) -> Result<String, ProbeError> {
    fs::read_to_string(path).map_err(|cause| ProbeError::Unreadable {
        path: path.to_path_buf(),
        cause,
    })
}

#[cfg(target_arch = "x86_64")]
fn features() -> Vec<(&'static str, bool)> {
    FEATURES
        .iter()
        .map(|name| {
            let present = match *name {
                "sse4.2" => is_x86_feature_detected!("sse4.2"),
                "avx" => is_x86_feature_detected!("avx"),
                "avx2" => is_x86_feature_detected!("avx2"),
                "fma" => is_x86_feature_detected!("fma"),
                "f16c" => is_x86_feature_detected!("f16c"),
                "bmi1" => is_x86_feature_detected!("bmi1"),
                "bmi2" => is_x86_feature_detected!("bmi2"),
                "avx512f" => is_x86_feature_detected!("avx512f"),
                _ => false,
            };
            (*name, present)
        })
        .collect()
}

#[cfg(not(target_arch = "x86_64"))]
fn features() -> Vec<(&'static str, bool)> {
    FEATURES.iter().map(|name| (*name, false)).collect()
}
