//! The device's failures and the streams whose memory carries them.
//!
//! Both multi-streams, the event-ordered `MultiStream` and the
//! [`SchedulerMultiStream`](super::SchedulerMultiStream), hold one of these and delegate every
//! taint rule to it, so the two cannot drift apart. Whether a buffer can be trusted lives on its
//! allocation, so every operation here is the same two steps: resolve each binding to the stream
//! that allocated it, and tell that stream's memory what happened.

use super::{StreamCreator, StreamPool, Tainter};
use crate::id::KernelId;
use crate::logging::ServerLogger;
use crate::memory_management::{
    Claim, ErrorGraph, FailureId, ManagedMemoryBinding, ManagedMemoryId, SkippedLaunch,
};
use crate::server::{BufferBinding, ServerError};
use alloc::sync::Arc;
use alloc::vec::Vec;

/// The most write sets the pool keeps: one per scope open at once, and scopes nest no deeper
/// than a launch inside a host write's settlement.
const MAX_WRITE_SET_COUNT: usize = 4;

/// A [`PoolTainter`]'s streams, failure graph and logger, borrowed together.
pub struct PoolParts<'a, P> {
    /// The streams.
    pub pool: &'a P,
    /// The device's failures.
    pub graph: &'a ErrorGraph,
    /// The server's logger.
    pub logger: &'a Arc<ServerLogger>,
}

/// What a launch's read-set check found: the failure claiming an input, the input it claims,
/// and the error, which the skip reports to its caller.
pub struct ReadFailure {
    /// The failure claiming the input.
    pub failure: FailureId,
    /// The claimed input, which the skip record names as what the launch needed.
    pub needed: ManagedMemoryId,
    /// The failure's error.
    pub error: ServerError,
}

/// The streams of a multi-stream and every failure the device still holds.
///
/// One graph per device rather than per stream: a launch failing on one stream can claim a
/// slice another stream allocated, and both have to point at the same failure. There is no
/// device-wide failure beside the graph: a failure belongs to the memory it left unwritten.
///
/// # Assumptions
///
/// - Every allocated binding handed in was bound by a stream of this pool, or its slot was never
///   created.
/// - Every `Some(found)` returned by [`read_failure`](Self::read_failure) is followed by
///   [`propagate`](Self::propagate) so a failure minted for shared memory is pruned if unused.
///
/// # Guarantees
///
/// - Slice lookups and taints on an unshared allocated binding whose slot was never created are
///   skipped: it is not this pool's to answer for.
/// - Memory shared with peers carries a settled failure in its write failure record, never in
///   its slice.
pub struct PoolTainter<F: StreamCreator<Stream: Tainter>> {
    pool: StreamPool<F>,
    graph: ErrorGraph,
    /// The write sets scopes stage, lent and handed back so a launch allocates nothing for
    /// one. Arrival usage: a set lent is popped, a set handed back is pushed, emptied.
    write_sets: Vec<Vec<BufferBinding>>,
    logger: Arc<ServerLogger>,
}

impl<F: StreamCreator<Stream: Tainter>> PoolTainter<F> {
    /// A device that has failed at nothing yet, over `pool`.
    pub fn new(pool: StreamPool<F>, logger: Arc<ServerLogger>) -> Self {
        Self {
            pool,
            graph: ErrorGraph::default(),
            write_sets: Vec::new(),
            logger,
        }
    }

    /// The streams, the failure graph and the server's logger.
    pub fn parts(&self) -> PoolParts<'_, StreamPool<F>> {
        PoolParts {
            pool: &self.pool,
            graph: &self.graph,
            logger: &self.logger,
        }
    }

    /// The streams, mutably.
    pub fn pool_mut(&mut self) -> &mut StreamPool<F> {
        &mut self.pool
    }

    /// The streams, the failure graph and the logger, split-borrowed for the paths that hand the
    /// graph to a stream's memory: every reserve, bind and cleanup, where slices shed their
    /// failures.
    pub fn parts_mut(&mut self) -> (&mut StreamPool<F>, &mut ErrorGraph, &ServerLogger) {
        (&mut self.pool, &mut self.graph, &self.logger)
    }

    /// Fails when the bytes `handles` name carry a failure: a read of them would hand back
    /// whatever was in memory before the work that failed to write them.
    ///
    /// # Errors
    ///
    /// [`ServerError::Several`] naming every failure the buffers carry, each once however many
    /// buffers carry it, and every buffer that was never allocated.
    pub fn ensure_written<'a>(
        &self,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> Result<(), ServerError> {
        self.graph.reports(handles.filter_map(|handle| {
            let memory = handle.memory.id();
            if !handle.memory.descriptor().is_allocated() {
                return Some(Claim::Unallocated(memory));
            }
            match self.claim_on(handle)? {
                BytesClaim::Own(failure) => Some(Claim::Failed(failure, memory)),
                BytesClaim::Shared(error) => Some(Claim::Shared(error, memory)),
            }
        }))
    }

    /// The failure claiming bytes any of `reads` names, with its error: the check a launch
    /// makes before it runs. A failure of shared memory is held on the graph from here, so the
    /// launch's outputs carry it as they would any other failure.
    pub fn read_failure<'a>(
        &mut self,
        mut reads: impl Iterator<Item = &'a BufferBinding>,
    ) -> Option<ReadFailure> {
        let (claim, needed) = reads.find_map(|handle| {
            // A buffer that was never allocated has no slice to carry a failure: the reason
            // it was not allocated is recorded on the graph instead.
            let claim = match handle.memory.descriptor().is_allocated() {
                true => self.claim_on(handle)?,
                false => BytesClaim::Own(self.graph.unallocated_failure(handle.memory.id())?),
            };
            Some((claim, handle.memory.id()))
        })?;
        let failure = match claim {
            BytesClaim::Own(failure) => failure,
            BytesClaim::Shared(error) => self.graph.insert(error),
        };
        Some(ReadFailure {
            failure,
            needed,
            error: self.graph.error(failure).clone(),
        })
    }

    /// Taint the bytes every binding in `written` names with `error`, under a failure dropped
    /// again when it claimed nothing.
    pub fn taint<'a>(
        &mut self,
        error: ServerError,
        written: impl Iterator<Item = &'a BufferBinding>,
    ) {
        let failure = self.graph.insert(error);
        self.taint_with(failure, written);
        self.graph.prune(failure);
    }

    /// Release every failure on the bytes the bindings in `written` name: work that writes them
    /// has been enqueued.
    pub fn written<'a>(&mut self, written: impl Iterator<Item = &'a BufferBinding>) {
        for handle in written {
            self.release_slice(handle);
            if let Some(record) = handle.write_failures() {
                record.written(handle.range());
            }
        }
    }

    /// Record `error` as the reason `memory` was never allocated, so a read of it reports that
    /// error.
    pub fn fail_unallocated(&mut self, memory: &ManagedMemoryBinding, error: ServerError) {
        self.graph.fail_unallocated(memory, error);
    }

    /// Point a skipped launch's `written` at the failure `found` that stopped it, record the
    /// skip on that failure, and hand `written` back to the pool.
    pub fn propagate(
        &mut self,
        found: &ReadFailure,
        kernel: KernelId,
        written: Vec<BufferBinding>,
    ) {
        self.graph.skipped(
            found.failure,
            SkippedLaunch {
                kernel,
                needed: found.needed,
                produced: written.iter().map(|handle| handle.memory.id()).collect(),
            },
        );
        self.taint_with(found.failure, written.iter());
        // A failure of shared memory was minted for this launch alone.
        self.graph.prune(found.failure);
        self.return_write_set(written);
    }

    /// An empty write set, lent from the pool [`return_write_set`](Self::return_write_set)
    /// refills: the caller owns the vector until it gives it back.
    pub fn write_set(&mut self) -> Vec<BufferBinding> {
        self.write_sets.pop().unwrap_or_default()
    }

    /// Hand `written` back to the pool [`write_set`](Self::write_set) lends from, emptied. The
    /// pool keeps at most [`MAX_WRITE_SET_COUNT`] non-empty-capacity sets and drops any other: a
    /// vector it did not lend, as a failed peer write hands back, would otherwise grow it on every
    /// such return, and zero-capacity vectors would evict pre-allocated buffers.
    pub fn return_write_set(&mut self, mut written: Vec<BufferBinding>) {
        if written.capacity() == 0 || self.write_sets.len() >= MAX_WRITE_SET_COUNT {
            return;
        }
        written.clear();
        self.write_sets.push(written);
    }

    /// Taint every buffer of `written` with a provisional failure, minted for the scope: the
    /// write set is tainted until the scope's exit proves it written, so a body that never
    /// reaches the exit leaves it claimed. An empty write set claims and mints nothing.
    pub fn enter_write(&mut self, written: &[BufferBinding]) -> Option<FailureId> {
        if written.is_empty() {
            return None;
        }
        // Payload-free on purpose: minted and dropped on every launch that succeeds.
        let provisional = self.graph.insert(ServerError::TornDown);
        for binding in written {
            self.taint_slice(binding, provisional);
        }
        Some(provisional)
    }

    /// Settle the scope entered over `written`: release the provisional failure when the work
    /// was enqueued, swap `error` in for it when it was not, log the error, and hand `written`
    /// back to the pool.
    pub fn exit_write(
        &mut self,
        provisional: Option<FailureId>,
        written: Vec<BufferBinding>,
        error: Option<&ServerError>,
    ) {
        match error {
            None => self.written(written.iter()),
            Some(error) => self.fail_write(provisional, &written, error),
        }
        // Covers the failure that tainted nothing, every binding resolving to a slot no stream
        // ever created, and costs one lookup otherwise.
        if let Some(provisional) = provisional {
            self.graph.prune(provisional);
        }
        self.return_write_set(written);
    }
}

impl<F: StreamCreator<Stream: Tainter>> PoolTainter<F> {
    /// What claims the bytes `handle` names: its slice, then for memory shared with peers its
    /// record. On shared memory the slice holds only the provisional failure of a write scope
    /// this device left open.
    fn claim_on(&self, handle: &BufferBinding) -> Option<BytesClaim> {
        let own = self
            .pool
            .get(&handle.stream)
            .and_then(|stream| stream.failure(handle))
            .map(BytesClaim::Own);
        own.or_else(|| {
            handle
                .write_failures()?
                .failure(handle.range())
                .map(BytesClaim::Shared)
        })
    }

    /// Point the bytes every binding in `written` names at `failure`, on the stream that
    /// allocated it, wherever the failure happened. Memory shared with peers takes the error in
    /// its write failure record instead.
    fn taint_with<'a>(
        &mut self,
        failure: FailureId,
        written: impl Iterator<Item = &'a BufferBinding>,
    ) {
        for handle in written {
            match handle.write_failures() {
                Some(record) => record.fail(handle.range(), self.graph.error(failure).clone()),
                None => self.taint_slice(handle, failure),
            }
        }
    }

    fn taint_slice(&mut self, binding: &BufferBinding, failure: FailureId) {
        if let Some(stream) = self.pool.get_mut(&binding.stream) {
            stream.taint(binding, failure, &mut self.graph);
        }
    }

    fn release_slice(&mut self, binding: &BufferBinding) {
        if let Some(stream) = self.pool.get_mut(&binding.stream) {
            stream.written(binding, &mut self.graph);
        }
    }

    /// The scope over `written` failed with `error`: swap it in for the provisional failure,
    /// and log it, the backstop for a failure nobody reads.
    fn fail_write(
        &mut self,
        provisional: Option<FailureId>,
        written: &[BufferBinding],
        error: &ServerError,
    ) {
        self.fail_shared(written, error);
        self.logger.log_failure(error);
        if let Some(provisional) = provisional {
            self.graph.replace(provisional, error.clone());
        }
    }

    /// Memory shared with peers among `written` drops the scope's provisional failure from its
    /// slice and takes `error` in its record, the one place its peers see it.
    fn fail_shared(&mut self, written: &[BufferBinding], error: &ServerError) {
        for binding in written {
            if let Some(record) = binding.write_failures() {
                self.release_slice(binding);
                record.fail(binding.range(), error.clone());
            }
        }
    }
}

impl<F> core::fmt::Debug for PoolTainter<F>
where
    F: StreamCreator<Stream: Tainter + core::fmt::Debug> + core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PoolTainter")
            .field("pool", &self.pool)
            .field("graph", &self.graph)
            .finish()
    }
}

/// What claims the bytes of an allocated buffer.
enum BytesClaim {
    /// A failure of this device's own bookkeeping.
    Own(FailureId),
    /// A failure recorded on shared memory, by this device or a peer.
    Shared(ServerError),
}

#[cfg(all(test, feature = "storage-bytes"))]
mod tests {
    use super::super::test_harness::{Harness, error, reason, service};
    use super::MAX_WRITE_SET_COUNT;
    use crate::memory_management::MemoryConfiguration;
    use crate::server::{BufferBinding, Handle};
    use crate::stream::ExecuteScope;
    use alloc::vec;
    use alloc::vec::Vec;
    use cubecl_environment::stream::StreamId;

    const RUN_OP_COUNT: usize = 300;
    const SEED_COUNT: u64 = 40;

    /// A launch on a random stream, writing random slices of up to three live buffers and
    /// succeeding or failing, through the write scope a server's launch path runs in.
    fn launch(harness: &mut Harness, fail: bool) {
        if harness.buffers.is_empty() {
            return;
        }
        let count = 1 + harness.rng.below(3.min(harness.buffers.len()));
        let mut writes: Vec<(usize, core::ops::Range<u64>)> = Vec::new();
        for _ in 0..count {
            let index = harness.rng.below(harness.buffers.len());
            if writes.iter().all(|(written, _)| *written != index) {
                let range = harness.pick_range(harness.buffers[index].size());
                writes.push((index, range));
            }
        }
        let bindings = writes
            .iter()
            .map(|(index, range)| harness.buffers[*index].slice(range))
            .collect();
        let outcome = match fail {
            true => Err(error("launch")),
            false => Ok(()),
        };
        let _ = ExecuteScope::over(&mut harness.device, StreamId::current(), bindings)
            .execute(|_| outcome);
        for (index, range) in writes {
            harness.buffers[index].stale[range.start as usize..range.end as usize].fill(fail);
        }
    }

    /// A host write: fills a slice of one buffer, whatever state it was in.
    fn host_write(harness: &mut Harness) {
        if harness.buffers.is_empty() {
            return;
        }
        let index = harness.rng.below(harness.buffers.len());
        let range = harness.pick_range(harness.buffers[index].size());
        let binding = harness.buffers[index].slice(&range);
        harness.write(binding, Ok(()));
        harness.buffers[index].stale[range.start as usize..range.end as usize].fill(false);
    }

    /// The oracle: a read fails if and only if the model says the bytes are stale.
    fn read(harness: &mut Harness) {
        if harness.buffers.is_empty() {
            return;
        }
        let index = harness.rng.below(harness.buffers.len());
        let range = harness.pick_range(harness.buffers[index].size());
        let buffer = &harness.buffers[index];
        let result = harness.read(&buffer.slice(&range));
        let stale = buffer.stale[range.start as usize..range.end as usize]
            .iter()
            .any(|stale| *stale);
        assert_eq!(
            result.is_err(),
            stale,
            "a read should fail exactly when its bytes' last writer failed: {result:?}"
        );
    }

    fn free(harness: &mut Harness) {
        if harness.buffers.is_empty() {
            return;
        }
        let index = harness.rng.below(harness.buffers.len());
        harness.buffers.swap_remove(index);
    }

    /// Random interleavings of allocate, launch, write, read, free and cleanup across several
    /// logical streams: a read returns bytes if and only if every byte it returns was last
    /// written by work that succeeded, and once every buffer is dropped and the pools are
    /// swept, the graph is empty.
    fn run(config: MemoryConfiguration, seed: u64) {
        let mut harness = Harness::new(config, seed);
        for _ in 0..RUN_OP_COUNT {
            match harness.rng.below(100) {
                0..=19 => drop(harness.alloc()),
                20..=39 => launch(&mut harness, true),
                40..=59 => launch(&mut harness, false),
                60..=69 => host_write(&mut harness),
                70..=89 => read(&mut harness),
                90..=95 => free(&mut harness),
                _ => harness.cleanup(),
            }
        }
        for buffer in &harness.buffers {
            let stale = buffer.stale.iter().any(|stale| *stale);
            assert_eq!(harness.read(&buffer.binding).is_err(), stale, "at rest");
        }
        harness.buffers.clear();
        harness.sweep();
        assert!(
            harness.graph().is_empty(),
            "the graph held {} failure(s) after every buffer was dropped and every pool swept",
            harness.graph().len()
        );
    }

    #[cfg(not(exclusive_memory_only))]
    #[test]
    fn a_read_returns_bytes_iff_their_last_writer_succeeded_adaptive() {
        for seed in 0..SEED_COUNT {
            run(MemoryConfiguration::Adaptive, seed);
        }
    }

    #[test]
    fn a_read_returns_bytes_iff_their_last_writer_succeeded_exclusive_pages() {
        for seed in 0..SEED_COUNT {
            run(MemoryConfiguration::ExclusivePages, seed);
        }
    }

    /// A buffer of a reservation that failed has no bytes to read.
    fn unallocated() -> BufferBinding {
        Handle::new(service(), StreamId::current(), 32).binding()
    }

    #[test]
    fn an_unallocated_buffer_fails_a_read() {
        let harness = Harness::new(MemoryConfiguration::ExclusivePages, 1);

        assert!(harness.read(&unallocated()).is_err());
    }

    #[test]
    fn an_unallocated_buffer_carries_the_failure_that_stopped_its_reservation() {
        let mut harness = Harness::new(MemoryConfiguration::ExclusivePages, 1);
        let binding = unallocated();
        let tainter = &mut harness.device.tainter;
        assert!(tainter.read_failure([&binding].into_iter()).is_none());

        tainter.fail_unallocated(&binding.memory, error("out of memory"));

        let found = tainter
            .read_failure([&binding].into_iter())
            .expect("the reservation's failure should claim the buffer");
        assert!(reason(&found.error).contains("out of memory"));
    }

    /// A shared buffer whose write failed reads its write failure record, and the graph holds
    /// no failure of it.
    #[test]
    fn a_shared_buffer_whose_write_failed_reads_its_record() {
        let mut harness = Harness::new(MemoryConfiguration::ExclusivePages, 1);
        let binding = harness.alloc();
        binding.memory.descriptor().share();

        harness.write(binding.clone(), Err(error("a peer's write")));

        let read = harness
            .read(&binding)
            .expect_err("the record should hold the failure");
        assert!(reason(&read).contains("a peer's write"));
        assert!(
            harness.graph().is_empty(),
            "the graph holds no failure of it"
        );
    }

    #[test]
    fn a_shared_buffer_written_again_reads_clean() {
        let mut harness = Harness::new(MemoryConfiguration::ExclusivePages, 1);
        let binding = harness.alloc();
        binding.memory.descriptor().share();
        harness.write(binding.clone(), Err(error("a peer's write")));

        harness.write(binding.clone(), Ok(()));

        harness
            .read(&binding)
            .expect("written again, the record should be clean");
    }

    /// A launch reading a shared buffer whose write failed finds that failure, held on the graph
    /// from then on.
    #[test]
    fn a_read_of_a_shared_buffer_finds_its_records_failure() {
        let mut harness = Harness::new(MemoryConfiguration::ExclusivePages, 1);
        let binding = harness.alloc();
        binding.memory.descriptor().share();
        harness.write(binding.clone(), Err(error("a peer's write")));

        let found = harness
            .device
            .tainter
            .read_failure([&binding].into_iter())
            .expect("the record's failure should claim the input");

        assert!(reason(&found.error).contains("a peer's write"));
        assert_eq!(harness.graph().len(), 1, "held on the graph now");
    }

    /// A binding whose slot no stream was ever created on is not the pool's to answer for: a
    /// taint of it claims nothing and leaves no failure behind, and a release is a no-op.
    #[test]
    fn a_binding_of_a_slot_never_created_is_skipped() {
        let mut harness = Harness::new(MemoryConfiguration::ExclusivePages, 1);
        let foreign = unallocated();
        let tainter = &mut harness.device.tainter;

        tainter.taint(error("nowhere to land"), [&foreign].into_iter());
        tainter.written([&foreign].into_iter());

        assert!(harness.graph().is_empty());
        assert_eq!(harness.device.tainter.parts().pool.streams().count(), 0);
    }

    /// The pool keeps a bounded number of write sets: work handed a vector of its own, as a
    /// failed peer write is, does not grow it past the bound.
    #[test]
    fn the_write_set_pool_stays_bounded() {
        let mut harness = Harness::new(MemoryConfiguration::ExclusivePages, 1);
        let tainter = &mut harness.device.tainter;
        for _ in 0..MAX_WRITE_SET_COUNT + 2 {
            tainter.return_write_set(Vec::with_capacity(4));
        }

        assert_eq!(tainter.write_sets.len(), MAX_WRITE_SET_COUNT);
    }

    #[test]
    fn zero_capacity_write_sets_are_not_pooled() {
        let mut harness = Harness::new(MemoryConfiguration::ExclusivePages, 1);
        let tainter = &mut harness.device.tainter;
        for _ in 0..MAX_WRITE_SET_COUNT {
            tainter.return_write_set(Vec::new());
        }

        assert!(tainter.write_sets.is_empty());
    }

    #[test]
    fn an_empty_write_set_claims_and_mints_nothing() {
        let mut harness = Harness::new(MemoryConfiguration::ExclusivePages, 1);

        assert_eq!(harness.device.tainter.enter_write(&[]), None);
        assert!(harness.graph().is_empty());
    }

    #[test]
    fn a_clean_exit_releases_the_write_set() {
        let mut harness = Harness::new(MemoryConfiguration::ExclusivePages, 1);
        let binding = harness.alloc();
        let tainter = &mut harness.device.tainter;
        let provisional = tainter.enter_write(core::slice::from_ref(&binding));

        tainter.exit_write(provisional, vec![binding.clone()], None);

        harness
            .read(&binding)
            .expect("a written buffer should read");
        assert!(
            harness.graph().is_empty(),
            "the provisional failure is gone"
        );
    }

    #[test]
    fn a_failed_exit_claims_the_write_set_with_its_error() {
        let mut harness = Harness::new(MemoryConfiguration::ExclusivePages, 1);
        let binding = harness.alloc();
        let tainter = &mut harness.device.tainter;
        let provisional = tainter.enter_write(core::slice::from_ref(&binding));

        let failure = error("the real failure");
        tainter.exit_write(provisional, vec![binding.clone()], Some(&failure));

        let read = reason(
            &harness
                .read(&binding)
                .expect_err("a failed write should not read"),
        );
        assert!(read.contains("the real failure"), "got: {read}");
        assert!(
            !read.contains("torn down"),
            "the provisional error was replaced: {read}"
        );
    }

    /// A failed launch taints the range it was going to write, and a partial host write
    /// releases exactly the bytes it covers.
    #[test]
    fn a_partial_write_releases_only_the_bytes_it_covers() {
        let mut harness = Harness::new(MemoryConfiguration::ExclusivePages, 7);
        let whole = harness.alloc();
        let size = harness.buffers[0].size();
        let middle = harness.buffers[0].slice(&(size / 4..size / 2));
        let front = harness.buffers[0].slice(&(0..size / 4));

        harness.write(
            whole.clone(),
            Err(error("the launch that left these bytes")),
        );
        harness.write(middle.clone(), Ok(()));

        harness
            .read(&middle)
            .expect("the rewritten bytes should have a writer");
        let read = harness
            .read(&front)
            .expect_err("the untouched bytes should still carry the failure");
        assert!(reason(&read).contains("the launch that left these bytes"));
        assert!(
            harness.read(&whole).is_err(),
            "a read spanning stale bytes fails"
        );
    }
}
