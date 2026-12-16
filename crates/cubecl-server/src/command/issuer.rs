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

    /// Runs `run` on `stream_id`'s command, or maps a command-issuance error through `on_error`.
    ///
    /// # Guarantees
    ///
    /// Calls `run` when [`issue_command`](Self::issue_command) succeeds; otherwise records the
    /// command-issuance error on `memory(&arg)` via [`ScopedWriter::fail_unallocated`] before
    /// passing it to `on_error`, without calling `run`.
    ///
    /// # Errors
    ///
    /// Whatever `run` returns, or `on_error` applied to why no command could be issued.
    fn with_allocation_command<A, E>(
        &mut self,
        stream_id: StreamId,
        arg: A,
        memory: impl FnOnce(&A) -> &ManagedMemoryHandle,
        run: impl FnOnce(&mut Command<'_, Self::Driver>, A) -> Result<(), E>,
        on_error: impl FnOnce(ServerError) -> E,
    ) -> Result<(), E> {
        let error = match self.issue_command(stream_id) {
            Ok(mut command) => return run(&mut command, arg),
            Err(error) => error,
        };
        // No stream to allocate on: the buffer carries the error instead.
        Err(on_error(self.fail_unallocated(memory(&arg), error)))
    }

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
        self.with_allocation_command(
            stream_id,
            memory,
            |memory| memory,
            |command, memory| command.try_initialize_memory(memory, size),
            AllocationFailure::Failed,
        )
    }

    /// [`Command::reclaim_and_initialize`] on the command of the stream `retry` was asked on.
    ///
    /// # Errors
    ///
    /// As [`Command::reclaim_and_initialize`], and why no command could be issued, which
    /// `retry.memory` then carries.
    fn reclaim_and_initialize(&mut self, retry: AllocationRetry) -> Result<(), ServerError> {
        self.with_allocation_command(
            retry.stream_id,
            retry,
            |retry| &retry.memory,
            |command, retry| command.reclaim_and_initialize(retry),
            |error| error,
        )
    }
}
