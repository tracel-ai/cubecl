use super::AccessPolicy;

/// How [`Bytes::read`](super::Bytes::read) reaches the bytes: copying lazy memory into the
/// host by default, as `Deref` does, or refusing to with [`Reader::no_copy`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Reader {
    policy: AccessPolicy,
}

impl Reader {
    /// A read that may materialize lazy memory.
    pub fn new() -> Self {
        Self::default()
    }

    /// The same read, served from resident memory only.
    pub fn no_copy(self) -> Self {
        Self {
            policy: AccessPolicy::zero_copy(),
        }
    }
}

impl Reader {
    /// A read under `policy`.
    pub(crate) fn from_policy(policy: AccessPolicy) -> Self {
        Self { policy }
    }

    /// What the read may copy.
    pub(crate) fn policy(&self) -> AccessPolicy {
        self.policy
    }
}
