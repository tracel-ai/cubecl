//! What reaching the memory of a [`Bytes`](super::Bytes) may do.
//!
//! Reaching it may copy in two ways, which an [`AccessPolicy`] allows or forbids:
//!
//! - **copy on read**: materializing lazy memory, a file or a device's, into host memory.
//! - **copy on write**: copying shared memory into a private buffer before writing it.

use alloc::string::String;

/// Whether reading or writing a [`Bytes`](super::Bytes) may copy its memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccessPolicy {
    allow_copy: bool,
}

impl Default for AccessPolicy {
    fn default() -> Self {
        Self::allow_copy()
    }
}

impl AccessPolicy {
    /// An access that may copy: materializing lazy memory, or copying shared memory on
    /// write.
    pub fn allow_copy() -> Self {
        Self { allow_copy: true }
    }

    /// An access served from memory already resident and private, or refused with
    /// [`AccessError::WouldCopy`].
    pub fn zero_copy() -> Self {
        Self { allow_copy: false }
    }

    /// Whether the access may copy.
    pub fn copy_allowed(&self) -> bool {
        self.allow_copy
    }
}

/// Why reading or writing a [`Bytes`](super::Bytes) failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AccessError {
    /// The access had to copy, which its [`AccessPolicy`] forbade.
    WouldCopy,
    /// Materializing the memory failed, a file or a device read; the message says why.
    Read(String),
}

impl core::fmt::Display for AccessError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::WouldCopy => f.write_str("access would require a copy, which the policy forbids"),
            Self::Read(msg) => write!(f, "failed to materialize bytes: {msg}"),
        }
    }
}

impl core::error::Error for AccessError {}
