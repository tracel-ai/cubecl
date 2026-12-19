//! Versioned, per-kernel exchange independent of the persistent store's schema.

use crate::id::KernelId;
use alloc::vec::Vec;
use core::hash::Hash;
use cubecl_common::hash::StableHasher;
use cubecl_common::sync::RwLock;
use hashbrown::HashMap;
use serde::{Serialize, de::DeserializeOwned};

const FORMAT: &[u8] = concat!("CubeCL-artifact-v1/", env!("CARGO_PKG_VERSION"), "\0").as_bytes();

/// An artifact could not be exchanged. No import changes the cache on error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ArtifactError {
    /// The format or runtime version differs.
    #[error("unsupported artifact format or CubeCL version")]
    Version,
    /// The artifact was compiled for a different specialization or device.
    #[error("artifact belongs to another backend, kernel, variant or target")]
    Incompatible,
    /// The payload could not be encoded or decoded intact.
    #[error("invalid artifact data")]
    Invalid,
}

/// A process-local layer in front of a backend's persistent compilation cache.
/// Only explicitly imported or requested artifacts occupy space here.
/// The target includes any launch variant the kernel identity does not cover.
pub struct ArtifactCache<T, A> {
    entries: RwLock<Option<Entries<T, A>>>,
}

type Entries<T, A> = HashMap<(KernelId, T), Entry<A>>;

enum Entry<A> {
    Imported(A),
    Requested,
    Captured(A),
}

impl<T, A> Default for ArtifactCache<T, A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, A> ArtifactCache<T, A> {
    /// Empty until an application imports an artifact or requests an export.
    pub const fn new() -> Self {
        Self {
            entries: RwLock::new(None),
        }
    }
}

impl<T: Hash + Eq, A: Clone + Serialize + DeserializeOwned> ArtifactCache<T, A> {
    fn key(kernel: &KernelId, target: &T) -> [u8; 16] {
        StableHasher::hash_one(&(core::any::type_name::<A>(), kernel.stable_hash(), target))
            .to_le_bytes()
    }

    /// Encode a compiler output for an offline build, without loading a device.
    /// Include a source revision in the kernel's comptime arguments when sharing
    /// between builds. Kernel IDs alone do not identify changes to the body.
    pub fn export_artifact(
        &self,
        kernel: &KernelId,
        target: &T,
        artifact: &A,
    ) -> Result<Vec<u8>, ArtifactError> {
        let mut bytes = FORMAT.to_vec();
        bytes.extend_from_slice(&Self::key(kernel, target));
        ciborium::into_writer(artifact, &mut bytes).map_err(|_| ArtifactError::Invalid)?;
        let checksum = StableHasher::hash_one(&bytes.as_slice());
        bytes.extend_from_slice(&checksum.to_le_bytes());
        Ok(bytes)
    }

    /// Import before first use. An already loaded kernel stays loaded. A target
    /// miss at launch follows normal compilation. Imports never write to disk.
    ///
    /// # Safety
    /// Only import trusted compiler output for this exact kernel body, ABI,
    /// device features and launch contract. Version and corruption checks do
    /// not authenticate machine code or validate its effects on buffers.
    pub unsafe fn import_artifact(
        &self,
        kernel: &KernelId,
        target: T,
        bytes: &[u8],
    ) -> Result<(), ArtifactError> {
        let data = bytes.strip_prefix(FORMAT).ok_or(ArtifactError::Version)?;
        if data.len() < 32 {
            return Err(ArtifactError::Invalid);
        }
        let (content, checksum) = bytes.split_at(bytes.len() - 16);
        if StableHasher::hash_one(&content) != u128::from_le_bytes(checksum.try_into().unwrap()) {
            return Err(ArtifactError::Invalid);
        }
        if data[..16] != Self::key(kernel, &target) {
            return Err(ArtifactError::Incompatible);
        }
        let mut payload = &data[16..data.len() - 16];
        let artifact = ciborium::from_reader(&mut payload).map_err(|_| ArtifactError::Invalid)?;
        if !payload.is_empty() {
            return Err(ArtifactError::Invalid);
        }
        self.entries
            .write()
            .get_or_insert_with(HashMap::new)
            .insert((kernel.clone(), target), Entry::Imported(artifact));
        Ok(())
    }

    /// Request a copy on the next compilation. Call before first launch.
    pub fn request_export(&self, kernel: &KernelId, target: T) {
        self.entries
            .write()
            .get_or_insert_with(HashMap::new)
            .entry((kernel.clone(), target))
            .or_insert(Entry::Requested);
    }

    /// Return a requested compiler output once. Synchronize the client first.
    /// An imported artifact may be re-exported without consuming it.
    pub fn take_export(
        &self,
        kernel: &KernelId,
        target: T,
    ) -> Result<Option<Vec<u8>>, ArtifactError> {
        let key = (kernel.clone(), target);
        let artifact = {
            let mut guard = self.entries.write();
            let Some(entries) = guard.as_mut() else {
                return Ok(None);
            };
            match entries.get(&key) {
                Some(Entry::Imported(a)) => a.clone(),
                Some(Entry::Captured(_)) => match entries.remove(&key) {
                    Some(Entry::Captured(a)) => a,
                    _ => unreachable!(),
                },
                _ => return Ok(None),
            }
        };
        self.export_artifact(kernel, &key.1, &artifact).map(Some)
    }

    /// Backend hook. A captured value is never executable until explicitly imported.
    pub fn capture(
        &self,
        kernel: &KernelId,
        target: impl FnOnce() -> T,
        artifact: impl FnOnce() -> A,
    ) {
        if self.entries.read().is_none() {
            return;
        }
        let key = (kernel.clone(), target());
        if !matches!(
            self.entries.read().as_ref().and_then(|m| m.get(&key)),
            Some(Entry::Requested)
        ) {
            return;
        }
        // Building the export can allocate or re-enter the runtime. Never do that under the lock.
        let value = artifact();
        if let Some(slot @ Entry::Requested) =
            self.entries.write().as_mut().and_then(|m| m.get_mut(&key))
        {
            *slot = Entry::Captured(value);
        }
    }

    /// Whether the compiler should retain a requested object.
    pub fn requested(&self, kernel: &KernelId, target: impl FnOnce() -> T) -> bool {
        if self.entries.read().is_none() {
            return false;
        }
        let key = (kernel.clone(), target());
        self.entries
            .read()
            .as_ref()
            .is_some_and(|m| matches!(m.get(&key), Some(Entry::Requested)))
    }

    /// Backend lookup for an exact launch.
    pub fn lookup(&self, kernel: &KernelId, target: impl FnOnce() -> T) -> Option<A> {
        self.entries.read().as_ref()?;
        let key = (kernel.clone(), target());
        match self.entries.read().as_ref()?.get(&key)? {
            Entry::Imported(a) => Some(a.clone()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::compiler::{ArtifactCache, ArtifactError};
    use crate::id::KernelId;
    use cubecl_ir::AddressType;

    #[test]
    fn capture_and_import_are_separate() {
        let cache = ArtifactCache::<u32, u32>::new();
        let id = KernelId::new::<u32>().with_address_type(AddressType::U32);
        let wide = id.clone().with_address_type(AddressType::U64);
        cache.capture(&id, || unreachable!(), || unreachable!());
        cache.request_export(&id, 80);
        cache.capture(&id, || 80, || 42);
        let mut bytes = cache.take_export(&id, 80).unwrap().unwrap();
        assert!(cache.take_export(&id, 80).unwrap().is_none());
        assert_eq!(cache.lookup(&id, || 80), None);
        // SAFETY: this test cache contains only integer test data.
        let import = |id: &KernelId, target, bytes: &[u8]| unsafe {
            cache.import_artifact(id, target, bytes)
        };
        assert_eq!(import(&wide, 80, &bytes), Err(ArtifactError::Incompatible));
        assert_eq!(import(&id, 90, &bytes), Err(ArtifactError::Incompatible));
        import(&id, 80, &bytes).unwrap();
        assert_eq!(cache.lookup(&id, || 90), None);
        assert_eq!(cache.lookup(&wide, || 80), None);
        for end in 0..bytes.len() {
            assert!(import(&id, 80, &bytes[..end]).is_err());
        }
        *bytes.last_mut().unwrap() ^= 1;
        assert_eq!(import(&id, 80, &bytes), Err(ArtifactError::Invalid));
        bytes[0] ^= 1;
        assert_eq!(import(&id, 80, &bytes), Err(ArtifactError::Version));
        assert_eq!(cache.lookup(&id, || 80), Some(42));
    }
}
