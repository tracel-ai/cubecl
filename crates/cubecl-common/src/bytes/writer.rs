use super::AccessPolicy;

/// How [`Bytes::write`](super::Bytes::write) reaches the bytes: copying shared memory on
/// write by default, or refusing to with [`Writer::no_copy`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Writer {
    policy: AccessPolicy,
}

impl Writer {
    /// A write that may copy shared memory into a private buffer.
    pub fn new() -> Self {
        Self::default()
    }

    /// The same write, served from private memory only.
    pub fn no_copy(self) -> Self {
        Self {
            policy: AccessPolicy::zero_copy(),
        }
    }
}

impl Writer {
    /// What the write may copy.
    pub(crate) fn policy(&self) -> AccessPolicy {
        self.policy
    }
}
