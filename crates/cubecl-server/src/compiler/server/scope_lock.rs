//! Crate-private synchronization facade over a scope's mutable state.

use cubecl_common::sync::Mutex;

/// Synchronization facade guarding mutable scope state across threads and on `no_std` targets.
#[derive(Debug)]
pub struct ScopeLock<T> {
    holder: LockHolder<T>,
}

impl<T> ScopeLock<T> {
    /// Wraps `value` in a new scope lock.
    pub fn new(value: T) -> Self {
        Self {
            holder: LockHolder::new(value),
        }
    }

    /// Runs `operation` with exclusive mutable access to the guarded value.
    ///
    /// # Assumptions
    ///
    /// `operation` does not re-entrantly lock this same [`ScopeLock`].
    pub fn with<R>(&self, operation: impl FnOnce(&mut T) -> R) -> R {
        self.holder.hold_with(operation)
    }
}

/// Behavior struct owning the underlying mutex primitive.
#[derive(Debug)]
struct LockHolder<T> {
    inner: Mutex<T>,
}

impl<T> LockHolder<T> {
    pub fn new(value: T) -> Self {
        Self {
            inner: Mutex::new(value),
        }
    }

    pub fn hold_with<R>(&self, operation: impl FnOnce(&mut T) -> R) -> R {
        let mut guard = self.inner.lock();
        operation(&mut guard)
    }
}
