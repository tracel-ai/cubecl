use cubecl_common::bytes::{
    AccessError, AccessPolicy, AllocationProperty, Bytes, MemoryFacts, MemoryProvider, Reader,
    Writer,
};
use cubecl_core::server::IoError;
use cubecl_server::{
    memory_management::{ManagedMemoryBinding, MemoryManagement},
    storage::{BytesResource, BytesStorage},
};

pub struct CpuMemoryProvider {
    resource: BytesResource,
    // Needed to keep the binding alive.
    _binding: ManagedMemoryBinding,
    /// Private copy of the data, created on the first mutable access (copy-on-write).
    private: Option<Bytes>,
}

// SAFETY: `&self` lends the pool's bytes, which the binding keeps alive whichever thread
// reads them, or the private copy. Before the copy those bytes alias pool memory a later
// kernel may write, which `may_alias_mutable_storage` reports: a reader synchronizes with
// the stream before reading them, as it would on one thread.
unsafe impl Sync for CpuMemoryProvider {}

impl MemoryProvider for CpuMemoryProvider {
    fn facts(&self) -> MemoryFacts {
        match &self.private {
            Some(bytes) => MemoryFacts {
                align_bytes: bytes.align(),
                capacity_bytes: bytes.len(),
                property: AllocationProperty::Other,
                may_alias_mutable_storage: false,
                detach_align_bytes: None,
            },
            None => MemoryFacts {
                align_bytes: align_of::<u8>(),
                capacity_bytes: self.resource.read().len(),
                property: AllocationProperty::Other,
                may_alias_mutable_storage: true,
                detach_align_bytes: None,
            },
        }
    }

    /// SAFETY:
    /// - The caller must ensure only initialized memory is written.
    // Reads are zero-copy: the returned memory aliases the live pool allocation, which the
    // server keeps owning (and which live tensors may still reference). Writing through that
    // alias would corrupt the allocation, so mutation copies into a private buffer first.
    unsafe fn provide_mut(
        &mut self,
        policy: AccessPolicy,
    ) -> Result<&mut [std::mem::MaybeUninit<u8>], AccessError> {
        if self.private.is_none() {
            if !policy.copy_allowed() {
                return Err(AccessError::WouldCopy);
            }
            self.private = Some(Bytes::from_bytes_vec(self.resource.read().to_vec()));
        }

        let slice = self
            .private
            .as_mut()
            .expect("private buffer set above")
            .write(Writer::new())?;

        // SAFETY:
        // - MaybeUninit has the same layout as u8.
        // - Caller upholds only writing initialized memory.
        Ok(unsafe {
            std::slice::from_raw_parts_mut(
                slice.as_mut_ptr() as *mut std::mem::MaybeUninit<u8>,
                slice.len(),
            )
        })
    }

    fn provide(&self, _policy: AccessPolicy) -> Result<&[std::mem::MaybeUninit<u8>], AccessError> {
        let slice = match &self.private {
            // Once copy-on-write happened, the private buffer is the source of truth.
            Some(bytes) => bytes.read(Reader::new())?,
            None => self.resource.read(),
        };

        // SAFETY:
        // - MaybeUninit has the same layout as u8.
        Ok(unsafe {
            std::slice::from_raw_parts(
                slice.as_ptr() as *const std::mem::MaybeUninit<u8>,
                slice.len(),
            )
        })
    }
}

impl CpuMemoryProvider {
    pub fn init(
        binding: cubecl_core::server::BufferBinding,
        memory_management: &mut MemoryManagement<BytesStorage>,
    ) -> Result<Self, IoError> {
        let memory = binding.memory.clone();
        let resource = memory_management.get_resource(
            binding.memory,
            binding.offset_start,
            binding.offset_end,
        )?;

        Ok(Self {
            _binding: memory,
            resource,
            private: None,
        })
    }
}
