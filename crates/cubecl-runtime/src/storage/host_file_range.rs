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
        // Slice methods dereference Bytes and materialize the file before import.
        let len = bytes.len();
        let refused = |reason: &str| IoError::HostMemoryRefused {
            reason: format!("file range of {len} bytes: {reason}").into(),
            backtrace: BackTrace::capture(),
        };
        if bytes.property() != AllocationProperty::File {
            return Err(refused("the bytes must be file-backed"));
        }
        if bytes.may_alias_mutable_storage() {
            return Err(refused("no other owner may write the file range"));
        }
        if len == 0 {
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

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::boxed::Box;
    use alloc::vec::Vec;
    use core::mem::MaybeUninit;
    use cubecl_environment::bytes::{AccessError, AccessPolicy, MemoryFacts, MemoryProvider};

    struct StubProvider {
        property: AllocationProperty,
        aliases: bool,
        storage: Vec<MaybeUninit<u8>>,
    }

    impl MemoryProvider for StubProvider {
        fn facts(&self) -> MemoryFacts {
            MemoryFacts {
                align_bytes: 1,
                capacity_bytes: self.storage.len(),
                property: self.property,
                may_alias_mutable_storage: self.aliases,
                detach_align_bytes: None,
            }
        }

        unsafe fn provide_mut(
            &mut self,
            _policy: AccessPolicy,
        ) -> Result<&mut [MaybeUninit<u8>], AccessError> {
            Ok(&mut self.storage)
        }

        fn provide(&self, _policy: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
            panic!("validating a file range must not read its contents")
        }
    }

    fn stub_bytes(property: AllocationProperty, aliases: bool, len: usize) -> Bytes {
        let storage = alloc::vec![MaybeUninit::new(0u8); len];
        let provider = StubProvider {
            property,
            aliases,
            storage,
        };
        // SAFETY: `storage` has `len` initialized bytes and never hands memory over.
        unsafe { Bytes::from_provider(Box::new(provider), len) }
    }

    #[test]
    fn non_empty_file_bytes_are_accepted_without_reading() {
        let range = HostFileRange::new(stub_bytes(AllocationProperty::File, false, 16)).unwrap();
        assert_eq!(range.len(), 16);
        assert!(!range.is_empty());
        assert_eq!(range.bytes().len(), 16);
    }

    #[test]
    fn non_file_backed_bytes_are_refused() {
        let err =
            HostFileRange::new(stub_bytes(AllocationProperty::Native, false, 16)).unwrap_err();
        assert!(matches!(err, IoError::HostMemoryRefused { .. }));
    }

    #[test]
    fn aliasing_mutable_file_bytes_are_refused() {
        let err = HostFileRange::new(stub_bytes(AllocationProperty::File, true, 16)).unwrap_err();
        assert!(matches!(err, IoError::HostMemoryRefused { .. }));
    }

    #[test]
    fn empty_file_bytes_are_refused() {
        let err = HostFileRange::new(stub_bytes(AllocationProperty::File, false, 0)).unwrap_err();
        assert!(matches!(err, IoError::HostMemoryRefused { .. }));
    }
}
