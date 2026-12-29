use super::{HostAtomicRange, HostFileRange, HostRange};

/// Host memory a device imports and its kernels read in place, as
/// [`Client::import_host_memory`](crate::client::Client::import_host_memory) takes it.
#[derive(Clone, Debug)]
pub enum HostImport {
    /// A [`HostRange`] of read-only memory.
    Range(HostRange),
    /// A [`HostFileRange`] backed by a file on disk, mapped read-only on unified-memory devices.
    FileRange(HostFileRange),
    /// A [`HostAtomicRange`] the host stores to while kernels read it.
    AtomicRange(HostAtomicRange),
}

impl HostImport {
    /// The bytes the import spans on the device.
    pub fn size_bytes(&self) -> u64 {
        match self {
            Self::Range(range) => range.len(),
            Self::FileRange(range) => range.len(),
            Self::AtomicRange(words) => words.size_bytes() as u64,
        }
    }
}

impl From<HostRange> for HostImport {
    fn from(range: HostRange) -> Self {
        Self::Range(range)
    }
}

impl From<HostFileRange> for HostImport {
    fn from(range: HostFileRange) -> Self {
        Self::FileRange(range)
    }
}

impl From<HostAtomicRange> for HostImport {
    fn from(words: HostAtomicRange) -> Self {
        Self::AtomicRange(words)
    }
}
