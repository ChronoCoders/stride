//! Keeps the printed unsafe count honest by counting the sources.
//!
//! The figure the harness prints has to be a fact about the tree rather than a
//! constant someone forgot to raise, so it is checked here against every
//! `src/` file in the workspace.

use std::fs;
use std::path::{Path, PathBuf};

use stride_bench::UNSAFE_BLOCKS;

/// The crate SPEC.md confines `unsafe` to.
const UNSAFE_CRATE: &str = "stride-kernels";

/// Every syntactic form that introduces unsafety, so that prose mentioning the
/// word is not mistaken for a use of it.
const UNSAFE_FORMS: [&str; 5] = [
    "unsafe {",
    "unsafe fn",
    "unsafe impl",
    "unsafe trait",
    "unsafe extern",
];

fn unsafe_uses(text: &str) -> Vec<&'static str> {
    UNSAFE_FORMS
        .iter()
        .filter(|form| text.contains(**form))
        .copied()
        .collect()
}

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("stride-bench sits directly under the workspace root")
        .to_path_buf()
}

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

fn all_sources() -> Vec<PathBuf> {
    let root = workspace();
    let mut out = Vec::new();
    for krate in [UNSAFE_CRATE, "stride-bench"] {
        sources(&root.join(krate).join("src"), &mut out);
    }
    out.sort();
    assert!(out.len() >= 5, "found only {} sources", out.len());
    out
}

#[test]
fn the_printed_count_matches_the_sources() {
    let mut found = 0;
    for path in all_sources() {
        found += fs::read_to_string(&path).unwrap().matches("unsafe {").count();
    }
    assert_eq!(
        found, UNSAFE_BLOCKS,
        "UNSAFE_BLOCKS says {UNSAFE_BLOCKS}, the sources contain {found}"
    );
}

#[test]
fn unsafe_appears_only_where_spec_confines_it() {
    for path in all_sources() {
        let text = fs::read_to_string(&path).unwrap();
        if path.components().any(|c| c.as_os_str() == UNSAFE_CRATE) {
            continue;
        }
        let uses = unsafe_uses(&text);
        assert!(
            uses.is_empty(),
            "{} is outside {UNSAFE_CRATE} and uses {uses:?}",
            path.display()
        );
    }
}

#[test]
fn every_unsafe_block_carries_a_safety_comment() {
    for path in all_sources() {
        let text = fs::read_to_string(&path).unwrap();
        assert_eq!(
            text.matches("unsafe {").count(),
            text.matches("// SAFETY:").count(),
            "{} has an unsafe block without a SAFETY comment",
            path.display()
        );
    }
}
