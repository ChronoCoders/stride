//! Read-only memory map of a file, over a direct libc binding.
//!
//! The only module in this crate with `unsafe`. std has no `mmap`, so the
//! syscall is reached through an `extern "C"` binding to the system C library
//! rather than a third-party crate.

use std::ffi::c_void;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::{io, slice};

use crate::GgufError;

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;

unsafe extern "C" {
    fn mmap(addr: *mut c_void, length: usize, prot: i32, flags: i32, fd: i32, offset: i64)
    -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
}

/// A read-only mapping. The bytes live as long as this value; nothing hands out
/// a reference that outlives it.
pub struct Mmap {
    ptr: *mut c_void,
    len: usize,
    // Held so the descriptor stays open for the mapping's lifetime.
    _file: File,
}

impl Mmap {
    /// Maps `path` read-only and private.
    pub fn open(path: &Path) -> Result<Self, GgufError> {
        let file = File::open(path).map_err(|source| GgufError::Open {
            path: path.to_path_buf(),
            source,
        })?;
        let len = file
            .metadata()
            .map_err(|source| GgufError::Open {
                path: path.to_path_buf(),
                source,
            })?
            .len() as usize;
        if len == 0 {
            return Err(GgufError::Empty {
                path: path.to_path_buf(),
            });
        }

        // SAFETY: `file` is open and its descriptor is valid here. A null hint
        // with a non-zero length asks the kernel to place the mapping; read-only
        // and private means no writes reach the file. The returned pointer is
        // checked against MAP_FAILED before any use.
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if ptr == usize::MAX as *mut c_void {
            return Err(GgufError::Mmap {
                path: path.to_path_buf(),
                source: io::Error::last_os_error(),
            });
        }
        Ok(Mmap { ptr, len, _file: file })
    }

    /// The mapped bytes.
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `mmap` returned a region of exactly `len` readable bytes and
        // did not fail (checked in `open`). The slice borrows `self`, so it
        // cannot outlive the mapping, and the region is never written.
        unsafe { slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        // SAFETY: `ptr`/`len` are the exact region returned by `mmap` and not
        // unmapped elsewhere; `bytes` borrows `self`, so no slice into the
        // region is alive once `drop` runs.
        unsafe {
            munmap(self.ptr, self.len);
        }
    }
}
