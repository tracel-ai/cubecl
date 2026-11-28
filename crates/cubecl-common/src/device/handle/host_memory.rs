//! How much host memory the system could still give the process, and handing back what the
//! allocator holds freed.

/// The host memory the system could still give the process, as it stood when read.
///
/// Work that holds a lot of memory per thread, such as compiling large kernels, reads it to
/// decide how many threads it can afford.
///
/// # Guarantees
///
/// - [`read`](Self::read) answers `None` rather than a guess wherever the system does not say:
///   outside Linux, under Miri, or when `/proc/meminfo` has no `MemAvailable` line.
/// - On a device that takes its memory from the host, such as an integrated GPU, memory the
///   driver pinned for the device is not counted as available.
#[derive(Clone, Copy, Debug)]
pub struct HostMemory {
    available_bytes: u64,
}

impl HostMemory {
    /// Reads what the system reports now.
    pub fn read() -> Option<Self> {
        #[cfg(all(target_os = "linux", not(miri)))]
        {
            let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
            mem_available_bytes(&meminfo).map(|available_bytes| Self { available_bytes })
        }
        #[cfg(not(all(target_os = "linux", not(miri))))]
        {
            None
        }
    }

    /// The memory the system could give the process without swapping.
    pub fn available_bytes(&self) -> u64 {
        self.available_bytes
    }

    /// Hands the memory the allocator holds freed back to the system, so that memory many
    /// threads freed stops counting against the process.
    ///
    /// # Guarantees
    ///
    /// Frees no live allocation. Does nothing outside glibc.
    pub fn release_freed() {
        #[cfg(all(target_os = "linux", target_env = "gnu", not(miri)))]
        // SAFETY: `malloc_trim` only returns free pages, and is safe to call from any thread.
        unsafe {
            libc::malloc_trim(0);
        }
    }
}

/// The `MemAvailable` line of `/proc/meminfo`, which the kernel writes in KiB, in bytes.
#[cfg_attr(not(all(target_os = "linux", not(miri))), allow(dead_code))]
fn mem_available_bytes(meminfo: &str) -> Option<u64> {
    const KIB_BYTES: u64 = 1024;

    let line = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?;
    let kib = line.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()?;
    Some(kib.saturating_mul(KIB_BYTES))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mem_available_reads_kib_as_bytes() {
        let meminfo = "MemTotal:       65536 kB\nMemAvailable:    2048 kB\n";

        assert_eq!(mem_available_bytes(meminfo), Some(2_097_152));
    }

    #[test]
    fn meminfo_without_mem_available_reads_none() {
        assert_eq!(mem_available_bytes("MemTotal:       65536 kB\n"), None);
    }
}
