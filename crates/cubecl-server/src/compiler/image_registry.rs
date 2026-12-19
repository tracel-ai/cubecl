//! Explicit registrations are process local and independent of the persistent store.

use crate::id::KernelId;
use core::hash::Hash;
use cubecl_common::sync::RwLock;
use hashbrown::HashMap;

/// Images for one backend, keyed by kernel specialization and launch target.
/// Only the backend owns the registry and defines the safety contract for insertion.
pub struct ImageRegistry<T, I> {
    images: RwLock<Option<HashMap<(KernelId, T), I>>>,
}

impl<T, I> Default for ImageRegistry<T, I> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, I> ImageRegistry<T, I> {
    /// An empty registry, suitable for a backend static.
    pub const fn new() -> Self {
        Self {
            images: RwLock::new(None),
        }
    }
}

impl<T: Eq + Hash, I: Clone> ImageRegistry<T, I> {
    /// Install a specialization for future loads.
    pub fn insert(&self, id: KernelId, target: T, image: I) {
        self.images
            .write()
            .get_or_insert_with(HashMap::new)
            .insert((id, target), image);
    }

    /// Resolve the target only if this backend has registered images.
    pub fn lookup(&self, id: &KernelId, target: impl FnOnce() -> T) -> Option<I> {
        self.images
            .read()
            .as_ref()?
            .get(&(id.clone(), target()))
            .cloned()
    }
}

#[cfg(test)]
mod tests {
    use crate::compiler::ImageRegistry;
    use crate::id::KernelId;

    #[test]
    fn registration_is_scoped_to_kernel_and_target() {
        let registry = ImageRegistry::new();
        let id = KernelId::new::<u32>();
        assert_eq!(registry.lookup(&id, || unreachable!()), None);
        registry.insert(id.clone(), (1, 64), 12);
        registry.insert(id.clone(), (1, 32), 34);
        assert_eq!(registry.lookup(&id, || (1, 64)), Some(12));
        assert_eq!(registry.lookup(&id, || (1, 32)), Some(34));
        assert_eq!(registry.lookup(&id, || (2, 64)), None);
        assert_eq!(registry.lookup(&KernelId::new::<u64>(), || (1, 64)), None);
    }
}
