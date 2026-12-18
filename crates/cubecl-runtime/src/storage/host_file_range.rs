use crate::server::IoError;
use alloc::format;
use cubecl_environment::backtrace::BackTrace;
use cubecl_environment::bytes::{AllocationProperty, Bytes};

/// A read-only range of bytes backed by a file on disk that a unified-memory device may import
/// in place ([`Client::import_host_memory`](crate::client::Client::import_host_memory)) through
/// a clean read-only memory mapping, keeping its pages out of dirty physical memory.
///
/// # Guarantees
///
/// The range is non-empty, file-backed ([`AllocationProperty::File`]), and aliases no mutable
/// host storage.
#[derive(Clone, Debug)]
pub struct HostFileRange {
    bytes: Bytes,
}

impl HostFileRange {
    /// `bytes`, a non-empty read-only file-backed byte range.
    ///
    /// # Errors
    ///
    /// [`IoError::HostMemoryRefused`] when `bytes` is empty, not file-backed, or may alias
    /// mutable storage.
    pub fn new(bytes: Bytes) -> Result<Self, IoError> {
        let refused = |reason: &str| IoError::HostMemoryRefused {
            reason: format!("file range of {} bytes: {reason}", bytes.len()).into(),
            backtrace: BackTrace::capture(),
        };
        if bytes.property() != AllocationProperty::File {
            return Err(refused("the bytes must be file-backed"));
        }
        if bytes.may_alias_mutable_storage() {
            return Err(refused("no other owner may write the file range"));
        }
        if bytes.is_empty() {
            return Err(refused("the file range must be non-empty"));
        }
        Ok(Self { bytes })
    }

    /// The underlying file-backed bytes.
    pub fn bytes(&self) -> &Bytes {
        &self.bytes
    }

    /// The range's bytes.
    pub fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    /// Always false: an empty range is refused.
    pub fn is_empty(&self) -> bool {
        false
    }
}
