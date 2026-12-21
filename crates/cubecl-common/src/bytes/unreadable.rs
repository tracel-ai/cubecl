//! Lazy memory that never materializes, for tests of what reading it does.

use alloc::boxed::Box;
use alloc::string::ToString;
use core::mem::MaybeUninit;

use super::{AccessError, AccessPolicy, AllocationProperty, Bytes, MemoryFacts, MemoryProvider};

/// Four bytes of lazy memory whose every read fails.
pub struct UnreadableMemoryProvider;

impl UnreadableMemoryProvider {
    /// The four bytes, as [`Bytes`].
    pub fn bytes() -> Bytes {
        // SAFETY: the four bytes are never served, and the provider never hands memory over.
        unsafe { Bytes::from_provider(Box::new(Self), 4) }
    }
}

impl MemoryProvider for UnreadableMemoryProvider {
    fn facts(&self) -> MemoryFacts {
        MemoryFacts {
            align_bytes: 1,
            capacity_bytes: 4,
            property: AllocationProperty::Device,
            may_alias_mutable_storage: false,
            detach_align_bytes: None,
        }
    }

    fn provide(&self, policy: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
        refused(policy)
    }

    unsafe fn provide_mut(
        &mut self,
        policy: AccessPolicy,
    ) -> Result<&mut [MaybeUninit<u8>], AccessError> {
        refused(policy)
    }
}

/// The error a read `policy` allows answers: a failed read, or a refused copy.
fn refused<T>(policy: AccessPolicy) -> Result<T, AccessError> {
    match policy.copy_allowed() {
        true => Err(AccessError::Read("unreadable".to_string())),
        false => Err(AccessError::WouldCopy),
    }
}
