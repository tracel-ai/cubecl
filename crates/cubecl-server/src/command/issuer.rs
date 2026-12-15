use cubecl_environment::stream::StreamId;

use super::{Command, Driver};
use crate::memory_management::{AllocationFailure, AllocationRetry, ManagedMemoryHandle};
use crate::server::ServerError;
use crate::stream::ScopedWriter;

/// A server that issues the device work of a stream as a [`Command`] of its [`Driver`].
pub trait CommandIssuer: ScopedWriter {
    /// The driver the commands run on.
    type Driver: Driver;

    /// The command for `stream_id`, its streams resolved with no input to wait on.
    ///
    /// # Errors
    ///
    /// Why the stream could not be resolved, or the device could not be made current.
    fn issue_command(
        &mut self,
        stream_id: StreamId,
    ) -> Result<Command<'_, Self::Driver>, ServerError>;

    /// [`Command::try_initialize_memory`] on `stream_id`'s command.
    ///
    /// # Errors
    ///
    /// As [`Command::try_initialize_memory`], and [`AllocationFailure::Failed`], with `memory`
    /// carrying the error, when no command could be issued.
    fn try_initialize_memory(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), AllocationFailure> {
        let error = match self.issue_command(stream_id) {
            Ok(mut command) => return command.try_initialize_memory(memory, size),
            Err(error) => error,
        };
        // No stream to allocate on: the buffer carries the error instead.
        Err(AllocationFailure::Failed(
            self.fail_unallocated(&memory, error),
        ))
    }

    /// [`Command::reclaim_and_initialize`] on the command of the stream `retry` was asked on.
    ///
    /// # Errors
    ///
    /// As [`Command::reclaim_and_initialize`], and why no command could be issued, which
    /// `retry.memory` then carries.
    fn reclaim_and_initialize(&mut self, retry: AllocationRetry) -> Result<(), ServerError> {
        let error = match self.issue_command(retry.stream_id) {
            Ok(mut command) => return command.reclaim_and_initialize(retry),
            Err(error) => error,
        };
        Err(self.fail_unallocated(&retry.memory, error))
    }
}
