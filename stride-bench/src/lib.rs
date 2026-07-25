//! Machine probes: cache topology, environment capture, and the streaming
//! read baseline that every other figure in this project is divided by.

use std::fmt;
use std::io;
use std::path::PathBuf;

pub mod cache;
pub mod env;
pub mod gemv;
pub mod stream;

/// Count of `unsafe` blocks across the workspace, checked against the sources
/// by `tests/unsafe_count.rs`.
pub const UNSAFE_BLOCKS: usize = 15;

/// Why a probe could not produce a trustworthy reading.
///
/// Every variant invalidates the run. None of them carries a substitute value,
/// because a guessed cache size or an assumed CPU model would be indis-
/// tinguishable in the output from a measured one.
#[derive(Debug)]
pub enum ProbeError {
    /// A file the probe depends on could not be read.
    Unreadable { path: PathBuf, cause: io::Error },
    /// A file was read but its contents did not parse.
    Malformed {
        path: PathBuf,
        field: &'static str,
        value: String,
    },
    /// A file was read and parsed but did not contain a required entry.
    MissingField { path: PathBuf, field: &'static str },
    /// Sysfs exposed no level 3 cache at all.
    NoL3 { root: PathBuf, cpus_scanned: usize },
    /// Sysfs exposed a level 3 cache, but none serving cpu0.
    NoL3ForCpu0 { root: PathBuf },
}

impl fmt::Display for ProbeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreadable { path, cause } => {
                write!(f, "cannot read {}: {cause}", path.display())
            }
            Self::Malformed { path, field, value } => {
                write!(f, "{} has a malformed {field}: {value:?}", path.display())
            }
            Self::MissingField { path, field } => {
                write!(f, "{} contains no {field}", path.display())
            }
            Self::NoL3 {
                root,
                cpus_scanned,
            } => write!(
                f,
                "no level 3 cache under {} after scanning {cpus_scanned} cpus",
                root.display()
            ),
            Self::NoL3ForCpu0 { root } => {
                write!(f, "no level 3 cache serving cpu0 under {}", root.display())
            }
        }
    }
}
