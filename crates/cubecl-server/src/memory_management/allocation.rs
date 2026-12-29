use cubecl_environment::stream::StreamId;
use cubecl_runtime::memory_management::ManagedMemoryHandle;
use cubecl_runtime::server::{IoError, ServerError};

use crate::stream::Placement;

/// A reservation of device memory refused in a way that freeing room may fix: what retrying it
/// takes, as the refused reservation planned it.
#[derive(Debug)]
pub struct AllocationRetry {
    /// The handle the memory is for, neither bound nor failed.
    pub memory: ManagedMemoryHandle,
    /// How many bytes it asked for.
    pub size_bytes: u64,
    /// Where the capture under way placed it, which the retry keeps.
    pub placement: Placement,
    /// The stream it was asked on, which the retry reserves on.
    pub stream_id: StreamId,
    /// Why the reservation was refused.
    pub error: IoError,
}

/// Why a reservation of device memory that does not reclaim left its handle unbound, other than
/// a recording that refused the page update the reservation needed: that recording already
/// failed, and the reservation answers `Ok`.
#[derive(Debug)]
pub enum AllocationFailure {
    /// Freeing room may let the reservation succeed.
    Reclaimable(AllocationRetry),
    /// Nothing freeing room does helps, and the handle already carries the error.
    Failed(ServerError),
}
