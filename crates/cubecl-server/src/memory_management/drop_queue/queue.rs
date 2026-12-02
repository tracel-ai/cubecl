use crate::memory_management::drop_queue::{FlushingPolicy, StreamSyncer, policy::FlushTracker};
use crate::memory_management::release_or_leak;
use crate::server::{BufferBinding, ServerError};
use alloc::vec::Vec;
use cubecl_environment::bytes::Bytes;

/// Defers the drop of host [`Bytes`] and of memory of other devices until the
/// device has finished reading them.
///
/// # How it works
///
/// The device uploads are asynchronous: after you copy bytes into a staging buffer
/// and enqueue an upload command, the host memory must remain valid until the
/// device is done. The queue manages this lifetime in two phases:
///
/// 1. **Stage** – what is handed over in flight joins the current batch.
/// 2. **Flush** – the current batch goes behind a new fence marking the end of
///    it. The batch behind the previous fence is freed if the device has
///    passed that fence; if not, it moves behind the new fence too, which is
///    later on the same stream and so covers it.
///
/// A flush asks the device whether it passed a fence rather than waiting for
/// it, so the host goes on issuing work while the device catches up, and
/// waits only once the bytes it would keep held reach the policy's
/// [`max_held_bytes`](FlushingPolicy::max_held_bytes).
///
/// # Guarantees
///
/// - Nothing the queue holds is freed before the device has passed every
///   command that reads it, unless the wait or the query on its fence failed
///   on a poisoned device, which reads nothing any more. After a wait or a
///   query that failed on a device that is not poisoned, the batch is leaked,
///   since the device may still be reading it.
/// - A flush waits on the device only when the bytes it would keep behind a
///   fence the device has not passed reach the policy's held limit; a
///   [`drain`](Self::drain) always waits.
/// - Dropping the queue leaks what it still holds and the fence it waits
///   behind, without waiting on the device or calling it: peer bindings
///   included, which keeps their allocations on the owner device for that
///   device's lifetime.
/// - A queue that holds nothing mints no fence: a fence is recorded on the
///   stream, which an open capture window cannot tolerate.
pub struct PendingDropQueue<F: StreamSyncer> {
    flusher: DropFlusher<F>,
}

impl<F: StreamSyncer> PendingDropQueue<F> {
    /// An empty queue that asks to be flushed as `policy` says.
    pub fn new(policy: FlushingPolicy) -> Self {
        Self {
            flusher: DropFlusher::new(policy),
        }
    }
}

impl<F: StreamSyncer> PendingDropQueue<F> {
    /// Keep `bytes` until the device has finished reading them: they join the
    /// current batch, freed by a later flush once the device has passed the
    /// fence the next flush records.
    ///
    /// Crate-visible, like every mutation of the queue: the only paths allowed
    /// to move it are the shared [`Command`](crate::command::Command) and
    /// [`Window`](crate::command::Window), which carry the capture-deferral
    /// rule a backend touching the queue directly would have to remember.
    pub(crate) fn push(&mut self, bytes: Bytes) {
        self.flusher.push(bytes);
    }

    /// Keep `binding`, memory of another device, allocated and in place
    /// until the device finished the work queued so far, the kernel that
    /// binds it included.
    ///
    /// It counts toward the policy as an entry and not by its size: holding it
    /// costs this device nothing, and a size-driven flush after each large
    /// peer buffer would make every such launch wait on the one before. A
    /// sync drains whatever peer memory is still held, so it does not stay
    /// pinned on its owner for as long as this stream idles.
    pub(crate) fn hold_peer(&mut self, binding: BufferBinding) {
        self.flusher.hold_peer(binding);
    }

    /// Whether the queue holds memory of another device.
    pub(crate) fn holds_peers(&self) -> bool {
        self.flusher.holds_peers()
    }

    /// Whether the staged batch has reached the policy's thresholds.
    pub(crate) fn should_flush(&self) -> bool {
        self.flusher.should_flush()
    }

    /// Flush until nothing is held back, waiting on the device.
    ///
    /// One flush that waits frees the batch behind the last fence and puts
    /// the current one behind a new fence, so what was just dropped is still
    /// held when it returns. A caller that needs the memory *now* — an
    /// explicit cleanup, a capture window about to open onto pools that may
    /// not allocate — wants both rotations, each waiting.
    pub(crate) fn drain<Factory: Fn() -> F>(&mut self, factory: Factory) {
        self.flusher.flush(&factory, FlushWait::Always);
        self.flusher.flush(&factory, FlushWait::Always);
    }

    /// Free the batch the device is done with, and put the current one
    /// behind a fence `factory` produces. `factory` submits (or records) a
    /// device signal, so that passing the fence means all preceding device
    /// work is complete.
    ///
    /// The batch behind the last fence, when the device has not passed it,
    /// is kept behind the new fence, unless the bytes then held would reach
    /// the policy's [`max_held_bytes`](FlushingPolicy::max_held_bytes): the
    /// flush then waits on that fence and frees it.
    pub(crate) fn flush<Factory: Fn() -> F>(&mut self, factory: Factory) {
        self.flusher.flush(factory, FlushWait::PastHeldLimit);
    }
}

impl<F: StreamSyncer> core::fmt::Debug for PendingDropQueue<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PendingDropQueue")
            .field("flusher", &self.flusher)
            .finish()
    }
}

impl<F: StreamSyncer> Default for PendingDropQueue<F> {
    fn default() -> Self {
        Self::new(Default::default())
    }
}

/// When a flush waits on the fence of the batch it holds.
#[derive(Debug, Clone, Copy)]
enum FlushWait {
    /// Once keeping the batch would hold the policy's held limit of bytes;
    /// below it, the batch is freed only if the device passed its fence.
    PastHeldLimit,
    /// Always, so the batch is freed by the time the flush returns.
    Always,
}

/// Flushes a [`PendingDropQueue`]: holds each batch until the device passed
/// a fence that follows it.
struct DropFlusher<F: StreamSyncer> {
    /// What earlier flushes hold, in the order it was staged (Arrival), with
    /// the last fence recorded, which signals the device consumed all of it.
    pending: Option<(F, Vec<HeldMemory>)>,
    /// The bytes `pending` holds, peer memory counting none.
    pending_bytes: u64,
    /// What the current cycle holds, not yet behind a fence, in the order it
    /// was staged (Arrival).
    staged: Vec<HeldMemory>,
    tracker: FlushTracker,
}

impl<F: StreamSyncer> Drop for DropFlusher<F> {
    fn drop(&mut self) {
        self.staged.drain(..).for_each(core::mem::forget);
        self.pending.take().into_iter().for_each(core::mem::forget);
    }
}

impl<F: StreamSyncer> core::fmt::Debug for DropFlusher<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DropFlusher")
            .field("pending", &self.pending.as_ref().map(|(_, held)| held))
            .field("pending_bytes", &self.pending_bytes)
            .field("staged", &self.staged)
            .field("tracker", &self.tracker)
            .finish()
    }
}

/// What the queue keeps alive until the device is done with it.
#[derive(Debug)]
enum HeldMemory {
    /// Host memory an upload reads.
    Bytes(Bytes),
    /// Memory of another device a kernel binds: held, it stays allocated and
    /// in place there.
    Peer(#[allow(unused)] BufferBinding),
}

impl HeldMemory {
    /// The bytes it holds on this side: a peer's memory weighs nothing here.
    fn size_bytes(&self) -> u64 {
        match self {
            Self::Bytes(bytes) => bytes.len() as u64,
            Self::Peer(_) => 0,
        }
    }
}

impl<F: StreamSyncer> DropFlusher<F> {
    fn new(policy: FlushingPolicy) -> Self {
        Self {
            pending: None,
            pending_bytes: 0,
            staged: Vec::new(),
            tracker: FlushTracker::new(policy),
        }
    }

    fn push(&mut self, bytes: Bytes) {
        self.tracker.track_staged_bytes(bytes.len());
        self.staged.push(HeldMemory::Bytes(bytes));
    }

    fn hold_peer(&mut self, binding: BufferBinding) {
        self.tracker.track_staged_bytes(0);
        self.staged.push(HeldMemory::Peer(binding));
    }

    fn holds_peers(&self) -> bool {
        self.staged
            .iter()
            .chain(self.pending.iter().flat_map(|(_, held)| held))
            .any(|held| matches!(held, HeldMemory::Peer(_)))
    }

    fn should_flush(&self) -> bool {
        self.tracker.should_flush()
    }

    /// Free `held` once its fence's wait or query answered `passed`, or leak
    /// it when the device may still be reading it, and answer an empty batch
    /// to stage into next.
    fn retire(
        &mut self,
        mut held: Vec<HeldMemory>,
        passed: Result<(), ServerError>,
    ) -> Vec<HeldMemory> {
        self.pending_bytes = 0;
        if let Err(err) = passed {
            release_or_leak(held, &err);
            return Vec::new();
        }
        held.clear();
        held
    }

    /// Retire `held` when the device passed `fence`, waiting on it as `wait`
    /// says, or answer it unchanged to keep behind the next fence, beside
    /// `staged_bytes` more.
    fn settle(
        &mut self,
        fence: F,
        held: Vec<HeldMemory>,
        staged_bytes: u64,
        wait: FlushWait,
    ) -> Vec<HeldMemory> {
        let must_wait = match wait {
            FlushWait::PastHeldLimit => self
                .tracker
                .should_wait_on_held_bytes(self.pending_bytes + staged_bytes),
            FlushWait::Always => true,
        };
        if must_wait {
            return self.retire(held, fence.sync_host());
        }
        match fence.is_reached() {
            Ok(true) => self.retire(held, Ok(())),
            Ok(false) => held,
            Err(err) => self.retire(held, Err(err)),
        }
    }

    /// Whether nothing is staged and nothing waits behind the last fence.
    fn holds_nothing(&self) -> bool {
        self.staged.is_empty()
            && self
                .pending
                .as_ref()
                .is_none_or(|(_, held)| held.is_empty())
    }

    fn flush<Factory: Fn() -> F>(&mut self, factory: Factory, wait: FlushWait) {
        if self.holds_nothing() {
            return;
        }
        let staged_bytes = self.staged.iter().map(HeldMemory::size_bytes).sum();
        let mut batch = match self.pending.take() {
            Some((fence, held)) => self.settle(fence, held, staged_bytes, wait),
            None => Vec::new(),
        };
        batch.append(&mut self.staged);
        self.pending = Some((factory(), batch));
        self.pending_bytes += staged_bytes;
        self.tracker.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::ServerError;
    use alloc::vec;
    use core::cell::Cell;

    /// What the device answers when asked whether it passed a fence.
    #[derive(Clone, Copy)]
    enum FenceState {
        Reached,
        Unreached,
        /// The query fails on a poisoned device.
        Poisoned,
    }

    /// A fence that counts its waits, and answers a query with the state the
    /// test set.
    #[derive(Clone)]
    struct MockStreamSyncer<'a> {
        sync_count: &'a Cell<u32>,
        state: &'a Cell<FenceState>,
    }

    impl StreamSyncer for MockStreamSyncer<'_> {
        fn sync_host(self) -> Result<(), ServerError> {
            self.sync_count.set(self.sync_count.get() + 1);
            Ok(())
        }

        fn is_reached(&self) -> Result<bool, ServerError> {
            match self.state.get() {
                FenceState::Reached => Ok(true),
                FenceState::Unreached => Ok(false),
                FenceState::Poisoned => Err(crate::driver::DevicePoison::new("status 700").into()),
            }
        }
    }

    fn make_queue<'a>(
        sync_count: &'a Cell<u32>,
        state: &'a Cell<FenceState>,
        policy: FlushingPolicy,
    ) -> (
        PendingDropQueue<MockStreamSyncer<'a>>,
        impl Fn() -> MockStreamSyncer<'a> + 'a,
    ) {
        let queue = PendingDropQueue::new(policy);
        let factory = move || MockStreamSyncer { sync_count, state };
        (queue, factory)
    }

    fn sample_bytes() -> Bytes {
        Bytes::from_elems(vec![1u8, 2, 3])
    }

    /// Flushes past 8 staged bytes, and waits once 16 bytes would be held.
    fn test_policy() -> FlushingPolicy {
        FlushingPolicy {
            max_staged_count: 2048,
            max_staged_bytes: 8,
            max_held_bytes: 16,
        }
    }

    fn pending_len(queue: &PendingDropQueue<MockStreamSyncer<'_>>) -> Option<usize> {
        queue.flusher.pending.as_ref().map(|(_, held)| held.len())
    }

    /// Bytes that count how many times they were freed.
    struct CountingAllocationController {
        frees: alloc::rc::Rc<Cell<u32>>,
    }

    impl Drop for CountingAllocationController {
        fn drop(&mut self) {
            self.frees.set(self.frees.get() + 1);
        }
    }

    impl cubecl_environment::bytes::AllocationController for CountingAllocationController {
        fn alloc_align(&self) -> usize {
            1
        }

        fn property(&self) -> cubecl_environment::bytes::AllocationProperty {
            cubecl_environment::bytes::AllocationProperty::Other
        }

        fn may_alias_mutable_storage(&self) -> bool {
            false
        }

        unsafe fn memory_mut(
            &mut self,
            _policy: cubecl_environment::bytes::AccessPolicy,
        ) -> Result<&mut [core::mem::MaybeUninit<u8>], cubecl_environment::bytes::AccessError>
        {
            Ok(&mut [])
        }

        fn memory(
            &self,
            _policy: cubecl_environment::bytes::AccessPolicy,
        ) -> Result<&[core::mem::MaybeUninit<u8>], cubecl_environment::bytes::AccessError> {
            Ok(&[])
        }
    }

    fn counted_bytes(frees: &alloc::rc::Rc<Cell<u32>>) -> Bytes {
        // SAFETY: the controller holds zero bytes, all of them initialized.
        unsafe {
            Bytes::from_controller(
                alloc::boxed::Box::new(CountingAllocationController {
                    frees: frees.clone(),
                }),
                0,
            )
        }
    }

    /// Dropping a queue frees none of what it holds, staged or pending.
    #[test]
    fn a_dropped_queue_frees_nothing_it_holds() {
        let sync_count = Cell::new(0u32);
        let state = Cell::new(FenceState::Reached);
        let frees = alloc::rc::Rc::new(Cell::new(0u32));
        let (mut queue, factory) = make_queue(&sync_count, &state, test_policy());
        queue.push(counted_bytes(&frees));
        queue.flush(&factory);
        queue.push(counted_bytes(&frees));

        drop(queue);

        assert_eq!(frees.get(), 0);
    }

    #[test]
    fn push_at_count_threshold_triggers_flush_hint() {
        let sync_count = Cell::new(0u32);
        let state = Cell::new(FenceState::Reached);
        let (mut queue, _factory) = make_queue(&sync_count, &state, test_policy());

        for _ in 0..test_policy().max_staged_count {
            queue.push(sample_bytes());
        }

        assert!(queue.should_flush());
    }

    #[test]
    fn first_flush_creates_fence_without_syncing() {
        let sync_count = Cell::new(0u32);
        let state = Cell::new(FenceState::Unreached);
        let (mut queue, factory) = make_queue(&sync_count, &state, test_policy());

        queue.push(sample_bytes());
        queue.flush(&factory);

        assert_eq!(
            sync_count.get(),
            0,
            "fence should not be synced on first flush"
        );
    }

    /// A held limit of zero makes every flush wait on the fence before it.
    #[test]
    fn a_held_limit_of_zero_waits_on_every_flush() {
        let sync_count = Cell::new(0u32);
        let state = Cell::new(FenceState::Unreached);
        let policy = FlushingPolicy {
            max_held_bytes: 0,
            ..test_policy()
        };
        let (mut queue, factory) = make_queue(&sync_count, &state, policy);

        for _ in 0..10 {
            queue.push(sample_bytes());
            queue.flush(&factory);
        }

        // Each flush except the first syncs the fence from the previous one.
        assert_eq!(sync_count.get(), 9);
        assert_eq!(pending_len(&queue), Some(1));
    }

    #[test]
    fn pending_holds_previously_staged_bytes_after_flush() {
        let sync_count = Cell::new(0u32);
        let state = Cell::new(FenceState::Reached);
        let (mut queue, factory) = make_queue(&sync_count, &state, test_policy());

        for _ in 0..5 {
            queue.push(sample_bytes());
        }
        queue.flush(&factory);

        assert!(queue.flusher.staged.is_empty());
        assert_eq!(pending_len(&queue), Some(5));
    }

    /// A batch whose fence the device passed is freed, and the flush does
    /// not wait.
    #[test]
    fn a_reached_batch_is_freed_without_waiting() {
        let sync_count = Cell::new(0u32);
        let state = Cell::new(FenceState::Reached);
        let frees = alloc::rc::Rc::new(Cell::new(0u32));
        let (mut queue, factory) = make_queue(&sync_count, &state, test_policy());
        queue.push(counted_bytes(&frees));
        queue.flush(&factory);

        queue.push(sample_bytes());
        queue.flush(&factory);

        assert_eq!(frees.get(), 1);
        assert_eq!(sync_count.get(), 0);
        assert_eq!(pending_len(&queue), Some(1));
    }

    /// A batch whose fence the device has not passed stays held, behind the
    /// fence the flush records, and the flush does not wait.
    #[test]
    fn an_unreached_batch_is_held_under_the_next_fence() {
        let sync_count = Cell::new(0u32);
        let state = Cell::new(FenceState::Unreached);
        let frees = alloc::rc::Rc::new(Cell::new(0u32));
        let (mut queue, factory) = make_queue(&sync_count, &state, test_policy());
        queue.push(counted_bytes(&frees));
        queue.flush(&factory);

        queue.push(sample_bytes());
        queue.flush(&factory);

        assert_eq!(frees.get(), 0);
        assert_eq!(sync_count.get(), 0);
        assert_eq!(pending_len(&queue), Some(2));
    }

    /// Once the bytes a flush would keep held reach the limit, it waits on
    /// the fence before it and frees that batch.
    #[test]
    fn held_bytes_reaching_the_limit_make_the_flush_wait() {
        let sync_count = Cell::new(0u32);
        let state = Cell::new(FenceState::Unreached);
        let (mut queue, factory) = make_queue(&sync_count, &state, test_policy());

        // 3 bytes a flush: held 3, 6, ..., 15, then 18 would reach 16.
        for _ in 0..5 {
            queue.push(sample_bytes());
            queue.flush(&factory);
        }
        assert_eq!(sync_count.get(), 0);
        queue.push(sample_bytes());
        queue.flush(&factory);

        assert_eq!(sync_count.get(), 1);
        assert_eq!(pending_len(&queue), Some(1));
    }

    /// A query that fails retires the batch as a failed wait does: on a
    /// poisoned device it is released, and not kept behind the next fence.
    #[test]
    fn a_failed_query_retires_the_batch() {
        let sync_count = Cell::new(0u32);
        let state = Cell::new(FenceState::Poisoned);
        let frees = alloc::rc::Rc::new(Cell::new(0u32));
        let (mut queue, factory) = make_queue(&sync_count, &state, test_policy());
        queue.push(counted_bytes(&frees));
        queue.flush(&factory);

        queue.push(sample_bytes());
        queue.flush(&factory);

        assert_eq!(frees.get(), 1);
        assert_eq!(sync_count.get(), 0);
        assert_eq!(pending_len(&queue), Some(1));
    }

    #[test]
    fn should_flush_resets_after_flush() {
        let sync_count = Cell::new(0u32);
        let state = Cell::new(FenceState::Reached);
        let (mut queue, factory) = make_queue(&sync_count, &state, test_policy());

        for _ in 0..test_policy().max_staged_count {
            queue.push(sample_bytes());
        }

        queue.flush(&factory);

        assert!(
            !queue.should_flush(),
            "policy state should be reset after flush"
        );
    }

    #[test]
    fn flush_on_empty_queue_mints_no_fence() {
        let sync_count = Cell::new(0u32);
        let state = Cell::new(FenceState::Reached);
        let (mut queue, _factory) = make_queue(&sync_count, &state, test_policy());

        queue.flush(|| panic!("an idle queue should mint no fence"));

        assert_eq!(pending_len(&queue), None);
    }

    /// A drain waits on the device and frees everything held, even what the
    /// device has not passed yet.
    #[test]
    fn a_drain_frees_everything_held() {
        let sync_count = Cell::new(0u32);
        let state = Cell::new(FenceState::Unreached);
        let (mut queue, factory) = make_queue(&sync_count, &state, test_policy());
        queue.push(sample_bytes());
        queue.flush(&factory);
        queue.push(sample_bytes());

        queue.drain(&factory);

        assert_eq!(pending_len(&queue), Some(0));
        assert_eq!(sync_count.get(), 2);
    }

    /// A flush after a drain finds nothing held: it waits on no fence and
    /// mints none.
    #[test]
    fn a_flush_after_a_drain_waits_on_nothing() {
        let sync_count = Cell::new(0u32);
        let state = Cell::new(FenceState::Unreached);
        let (mut queue, factory) = make_queue(&sync_count, &state, test_policy());
        queue.push(sample_bytes());
        queue.drain(&factory);

        queue.flush(|| panic!("a drained queue should mint no fence"));

        assert_eq!(sync_count.get(), 1, "the last fence was not waited on");
    }

    /// Memory of another device is held, and counts toward the policy as an
    /// entry and not by its size.
    #[test]
    fn peer_memory_is_held_as_an_entry() {
        let sync_count = Cell::new(0u32);
        let state = Cell::new(FenceState::Reached);
        let (mut queue, factory) = make_queue(&sync_count, &state, test_policy());
        assert!(!queue.holds_peers());

        let service =
            cubecl_common::device::ServiceId::of::<()>(cubecl_common::device::DeviceId::new(0, 0));
        let stream = cubecl_environment::stream::StreamId { value: 1 };
        queue.hold_peer(crate::server::Handle::new(service, stream, 8).binding());

        assert!(queue.holds_peers());
        assert!(!queue.should_flush(), "a peer buffer weighs nothing");
        queue.flush(&factory);
        assert!(queue.holds_peers(), "still held behind its fence");
    }
}
