use super::{RelocationReason, StreamRelocationState, StreamsSubmitted};
use crate::memory_management::{ErrorGraph, ManagedMemoryBinding};
use crate::server::ServerError;

/// Relocates one stream's memory: what a runtime whose streams share one way
/// to finish their work (a scheduler, say) supplies per stream, leaving the
/// rest of [`DeviceRelocator`](super::DeviceRelocator) to that shared way.
///
/// # Assumptions
///
/// `failures` is the [`ErrorGraph`] that holds the failures the stream's
/// memory carries.
pub trait StreamRelocator {
    /// What a relocation reads of the stream's memory: its need, unresolved,
    /// and the bytes it holds from the device.
    ///
    /// # Guarantees
    ///
    /// The need is [`RelocationNeed::Recording`](super::RelocationNeed::Recording) whenever a stream of the
    /// device records a graph.
    fn relocation_state(&self) -> StreamRelocationState;

    /// Move what the stream's memory holds on outdated pages, with a copier
    /// whose wait covers the work `submitted` proves was handed to the device.
    ///
    /// # Guarantees
    ///
    /// With nothing outdated, moves nothing and waits on nothing.
    fn relocate(
        &mut self,
        reason: RelocationReason,
        submitted: &StreamsSubmitted,
        failures: &mut ErrorGraph,
    );

    /// Give back every page the stream's memory holds and nothing needs.
    fn cleanup_memory(&mut self, failures: &mut ErrorGraph);

    /// Move every allocation of `kept` that sits on a graph-guarded page off the shared room,
    /// using a copier whose wait covers the work `submitted` proves was handed to the device.
    ///
    /// Does nothing by default, for a stream whose graphs share no pages.
    ///
    /// # Errors
    ///
    /// When the stream's memory cannot allocate room apart or copy a kept allocation into it.
    fn move_apart(
        &mut self,
        _kept: &[ManagedMemoryBinding],
        _submitted: &StreamsSubmitted,
        _failures: &mut ErrorGraph,
    ) -> Result<(), ServerError> {
        Ok(())
    }
}
