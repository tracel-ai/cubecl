use crate::memory_management::drop_queue::{
    FlushingPolicy, StreamSyncer,
    policy::{FlushTracker, HeldWeight},
};
use crate::memory_management::release_or_leak;
use crate::server::{BufferBinding, ServerError};
use alloc::collections::VecDeque;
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
/// 2. **Flush** – every held batch whose fence the device has passed is
///    freed, oldest first, and the current batch goes behind a new fence
///    marking the end of it, after the batches still held.
///
/// A flush asks the device whether it passed a fence rather than waiting for
/// it, so the host goes on issuing work while the device catches up. It waits
/// only while what earlier flushes hold reaches the policy's
/// [`max_held_bytes`](FlushingPolicy::max_held_bytes) or
/// [`max_held_count`](FlushingPolicy::max_held_count), and then on the oldest
/// fences, until it is back under both.
///
/// # Assumptions
///
/// Every fence a flush's `factory` returns is recorded on one stream, after
/// every fence it returned before: the device passes them in that order.
///
/// # Guarantees
///
/// - Nothing the queue holds is freed before the device has passed every
///   command that reads it, unless the wait or the query on its fence failed
///   on a poisoned device, which reads nothing any more. After a wait or a
///   query that failed on a device that is not poisoned, the batch is leaked,
///   since the device may still be reading it.
/// - A flush waits on the device only while what earlier flushes hold reaches
///   a held limit of the policy, and leaves it below both; a
///   [`drain`](Self::drain) always waits.
/// - Dropping the queue leaks what it still holds and the fences it waits
///   behind, without waiting on the device or calling it: peer bindings
///   included, which keeps their allocations on the owner device for that
///   device's lifetime.
/// - A flush with nothing staged mints no fence: a fence is recorded on the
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
    /// peer buffer would make every such launch wait on the one before. The
    /// policy's [`max_held_count`](FlushingPolicy::max_held_count) bounds how
    /// many stay held behind fences the device has not passed, and a sync
    /// drains whatever peer memory is still held, so it does not stay pinned
    /// on its owner for as long as this stream idles.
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

    /// Free everything held, waiting on the device.
    ///
    /// A caller that needs the memory *now* — an explicit cleanup, a capture
    /// window about to open onto pools that may not allocate — wants what was
    /// just dropped freed too, so the current batch goes behind a fence that
    /// is waited on as well.
    pub(crate) fn drain<Factory: Fn() -> F>(&mut self, factory: Factory) {
        self.flusher.flush(&factory, FlushWait::Always);
        self.flusher.flush(&factory, FlushWait::Always);
    }

    /// Free the batches the device is done with, and put the current one
    /// behind a fence `factory` produces. `factory` submits (or records) a
    /// device signal, so that passing the fence means all preceding device
    /// work is complete.
    ///
    /// Batches the device has not passed stay held behind their own fences,
    /// unless they reach a held limit of the policy: the flush then waits on
    /// the oldest of them until they are below it.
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

/// When a flush waits on the fences of the batches earlier flushes hold.
#[derive(Debug, Clone, Copy)]
enum FlushWait {
    /// While they reach a held limit of the policy, on the oldest first.
    PastHeldLimit,
    /// On every one of them, so they are freed by the time the flush returns.
    Always,
}

/// Flushes a [`PendingDropQueue`]: holds each batch until the device passed
/// the fence that follows it.
struct DropFlusher<F: StreamSyncer> {
    /// What earlier flushes hold, each batch behind the fence recorded after
    /// it, oldest first (Arrival): retired from the front, the order the
    /// device passes the fences in.
    held: VecDeque<(F, Vec<HeldMemory>, HeldWeight)>,
    /// What the current cycle holds, not yet behind a fence, in the order it
    /// was staged (Arrival).
    staged: Vec<HeldMemory>,
    tracker: FlushTracker,
}

impl<F: StreamSyncer> Drop for DropFlusher<F> {
    fn drop(&mut self) {
        self.staged.drain(..).for_each(core::mem::forget);
        self.held.drain(..).for_each(core::mem::forget);
    }
}

impl<F: StreamSyncer> core::fmt::Debug for DropFlusher<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DropFlusher")
            .field(
                "held",
                &self
                    .held
                    .iter()
                    .map(|(_, held, _)| held)
                    .collect::<Vec<_>>(),
            )
            .field("staged", &self.staged)
            .field("tracker", &self.tracker)
            .finish()
    }
}

/// What the queue keeps alive until the device is done with it.
#[derive(Debug)]
enum HeldMemory {
    /// Host memory an upload reads.
    Bytes(#[allow(unused)] Bytes),
    /// Memory of another device a kernel binds: held, it stays allocated and
    /// in place there.
    Peer(#[allow(unused)] BufferBinding),
}

impl<F: StreamSyncer> DropFlusher<F> {
    fn new(policy: FlushingPolicy) -> Self {
        Self {
            held: VecDeque::new(),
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
            .chain(self.held.iter().flat_map(|(_, held, _)| held))
            .any(|held| matches!(held, HeldMemory::Peer(_)))
    }

    fn should_flush(&self) -> bool {
        self.tracker.should_flush()
    }

    /// Free `held` once its fence's wait or query answered `passed`, or leak
    /// it when the device may still be reading it, and stop counting it.
    fn retire(
        &mut self,
        held: Vec<HeldMemory>,
        weight: HeldWeight,
        passed: Result<(), ServerError>,
    ) {
        self.tracker.release_held(weight);
        match passed {
            Ok(()) => drop(held),
            Err(err) => release_or_leak(held, &err),
        }
    }

    /// Retire the oldest held batch when the device passed its fence, or when
    /// the query failed, as a failed wait; answer whether one was retired.
    fn retire_front_if_reached(&mut self) -> bool {
        let reached = match self.held.front() {
            Some((fence, _, _)) => fence.is_reached(),
            None => return false,
        };
        let passed = match reached {
            Ok(true) => Ok(()),
            Ok(false) => return false,
            Err(err) => Err(err),
        };
        self.retire_front(|_| passed);
        true
    }

    /// Wait on the oldest held batch's fence and retire it, answering whether
    /// there was one.
    fn wait_on_front(&mut self) -> bool {
        self.retire_front(StreamSyncer::sync_host)
    }

    /// Retire the oldest held batch as `passed` answers for its fence, and
    /// answer whether there was one.
    fn retire_front(&mut self, passed: impl FnOnce(F) -> Result<(), ServerError>) -> bool {
        let Some((fence, held, weight)) = self.held.pop_front() else {
            return false;
        };
        self.retire(held, weight, passed(fence));
        true
    }

    /// Whether a flush waiting as `wait` says should wait on the oldest held
    /// fence now.
    fn should_wait(&self, wait: FlushWait) -> bool {
        match wait {
            FlushWait::PastHeldLimit => self.tracker.should_wait(),
            FlushWait::Always => true,
        }
    }

    /// Whether nothing is staged and nothing is held behind a fence.
    fn holds_nothing(&self) -> bool {
        self.staged.is_empty() && self.held.is_empty()
    }

    fn flush<Factory: Fn() -> F>(&mut self, factory: Factory, wait: FlushWait) {
        if self.holds_nothing() {
            return;
        }
        while self.retire_front_if_reached() {}
        while self.should_wait(wait) && self.wait_on_front() {}
        if self.staged.is_empty() {
            return;
        }
        let weight = self.tracker.hold_staged();
        // The batch takes the staged allocation as its own rather than a copy
        // of it: it outlives this flush, so its memory cannot be reused here.
        let batch = core::mem::take(&mut self.staged);
        self.held.push_back((factory(), batch, weight));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::ServerError;
    use alloc::vec;
    use core::cell::Cell;

    /// A device whose progress the test sets: it has passed the first
    /// `passed` fences minted, and a wait passes the fence it waits on.
    #[derive(Default)]
    struct MockDevice {
        minted: Cell<u32>,
        passed: Cell<u32>,
        sync_count: Cell<u32>,
        /// Every query fails as on a poisoned device.
        poisoned: Cell<bool>,
    }

    impl MockDevice {
        fn pass_everything(&self) {
            self.passed.set(u32::MAX);
        }

        fn factory<'a>(&'a self) -> impl Fn() -> MockStreamSyncer<'a> {
            move || {
                let index = self.minted.get();
                self.minted.set(index + 1);
                MockStreamSyncer {
                    device: self,
                    index,
                }
            }
        }
    }

    /// The fence a [`MockDevice`] minted `index`-th.
    struct MockStreamSyncer<'a> {
        device: &'a MockDevice,
        index: u32,
    }

    impl StreamSyncer for MockStreamSyncer<'_> {
        fn sync_host(self) -> Result<(), ServerError> {
            let device = self.device;
            device.sync_count.set(device.sync_count.get() + 1);
            device.passed.set(device.passed.get().max(self.index + 1));
            Ok(())
        }

        fn is_reached(&self) -> Result<bool, ServerError> {
            if self.device.poisoned.get() {
                return Err(crate::driver::DevicePoison::new("status 700").into());
            }
            Ok(self.index < self.device.passed.get())
        }
    }

    fn sample_bytes() -> Bytes {
        Bytes::from_elems(vec![1u8, 2, 3])
    }

    /// Flushes past 8 staged bytes, and waits once 9 bytes or 8 entries are
    /// held.
    fn test_policy() -> FlushingPolicy {
        FlushingPolicy {
            max_staged_count: 2048,
            max_staged_bytes: 8,
            max_held_bytes: 9,
            max_held_count: 8,
        }
    }

    /// The length of each held batch, oldest first.
    fn held_lens(queue: &PendingDropQueue<MockStreamSyncer<'_>>) -> Vec<usize> {
        queue
            .flusher
            .held
            .iter()
            .map(|(_, held, _)| held.len())
            .collect()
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

    /// Dropping a queue frees none of what it holds, staged or held.
    #[test]
    fn a_dropped_queue_frees_nothing_it_holds() {
        let device = MockDevice::default();
        let frees = alloc::rc::Rc::new(Cell::new(0u32));
        let mut queue = PendingDropQueue::new(test_policy());
        queue.push(counted_bytes(&frees));
        queue.flush(device.factory());
        queue.push(counted_bytes(&frees));

        drop(queue);

        assert_eq!(frees.get(), 0);
    }

    #[test]
    fn push_at_count_threshold_triggers_flush_hint() {
        let mut queue = PendingDropQueue::<MockStreamSyncer<'_>>::new(test_policy());

        for _ in 0..test_policy().max_staged_count {
            queue.push(sample_bytes());
        }

        assert!(queue.should_flush());
    }

    #[test]
    fn first_flush_creates_fence_without_syncing() {
        let device = MockDevice::default();
        let mut queue = PendingDropQueue::new(test_policy());

        queue.push(sample_bytes());
        queue.flush(device.factory());

        assert_eq!(device.minted.get(), 1);
        assert_eq!(device.sync_count.get(), 0);
    }

    /// A held limit of zero makes every flush wait on the fence before it.
    #[test]
    fn a_held_limit_of_zero_waits_on_every_flush() {
        let device = MockDevice::default();
        let policy = FlushingPolicy {
            max_held_bytes: 0,
            ..test_policy()
        };
        let mut queue = PendingDropQueue::new(policy);

        for _ in 0..10 {
            queue.push(sample_bytes());
            queue.flush(device.factory());
        }

        // Each flush except the first syncs the fence from the previous one.
        assert_eq!(device.sync_count.get(), 9);
        assert_eq!(held_lens(&queue), vec![1]);
    }

    #[test]
    fn a_flush_puts_what_is_staged_behind_a_fence() {
        let device = MockDevice::default();
        let mut queue = PendingDropQueue::new(test_policy());

        for _ in 0..5 {
            queue.push(sample_bytes());
        }
        queue.flush(device.factory());

        assert!(queue.flusher.staged.is_empty());
        assert_eq!(held_lens(&queue), vec![5]);
    }

    /// A batch whose fence the device passed is freed, and the flush does
    /// not wait.
    #[test]
    fn a_reached_batch_is_freed_without_waiting() {
        let device = MockDevice::default();
        let frees = alloc::rc::Rc::new(Cell::new(0u32));
        let mut queue = PendingDropQueue::new(test_policy());
        queue.push(counted_bytes(&frees));
        queue.flush(device.factory());
        device.pass_everything();

        queue.push(sample_bytes());
        queue.flush(device.factory());

        assert_eq!(frees.get(), 1);
        assert_eq!(device.sync_count.get(), 0);
        assert_eq!(held_lens(&queue), vec![1]);
    }

    /// A batch whose fence the device has not passed stays held behind its
    /// own fence, and the flush does not wait.
    #[test]
    fn an_unreached_batch_stays_held() {
        let device = MockDevice::default();
        let frees = alloc::rc::Rc::new(Cell::new(0u32));
        let mut queue = PendingDropQueue::new(test_policy());
        queue.push(counted_bytes(&frees));
        queue.flush(device.factory());

        queue.push(sample_bytes());
        queue.flush(device.factory());

        assert_eq!(frees.get(), 0);
        assert_eq!(device.sync_count.get(), 0);
        assert_eq!(held_lens(&queue), vec![1, 1]);
    }

    /// With the device a flush behind, the batches it passed are freed even
    /// though the newest one is not.
    #[test]
    fn every_reached_batch_is_freed_while_newer_ones_stay() {
        let device = MockDevice::default();
        let mut queue = PendingDropQueue::new(test_policy());
        for _ in 0..3 {
            queue.push(counted_bytes(&alloc::rc::Rc::default()));
            queue.flush(device.factory());
        }
        device.passed.set(2);

        queue.push(sample_bytes());
        queue.flush(device.factory());

        assert_eq!(device.sync_count.get(), 0);
        assert_eq!(held_lens(&queue), vec![1, 1]);
    }

    /// Once what earlier flushes hold reaches the byte limit, a flush waits
    /// on the oldest fence only, until it is back under the limit.
    #[test]
    fn held_bytes_reaching_the_limit_wait_on_the_oldest_fence() {
        let device = MockDevice::default();
        let mut queue = PendingDropQueue::new(test_policy());

        // 3 bytes a flush: 9 are held after the third.
        for _ in 0..3 {
            queue.push(sample_bytes());
            queue.flush(device.factory());
        }
        assert_eq!(device.sync_count.get(), 0);
        queue.push(sample_bytes());
        queue.flush(device.factory());

        assert_eq!(device.sync_count.get(), 1);
        assert_eq!(
            device.passed.get(),
            1,
            "only the oldest fence was waited on"
        );
        assert_eq!(held_lens(&queue), vec![1, 1, 1]);
    }

    /// Staged bytes alone past the limit make no flush wait: waiting cannot
    /// release them.
    #[test]
    fn staged_bytes_past_the_limit_wait_on_nothing() {
        let device = MockDevice::default();
        let mut queue = PendingDropQueue::new(test_policy());
        queue.push(Bytes::from_elems(vec![0u8; 64]));

        queue.flush(device.factory());

        assert_eq!(device.sync_count.get(), 0);
        assert_eq!(held_lens(&queue), vec![1]);
    }

    /// Memory of another device weighs no bytes, but the held entry limit
    /// bounds it: past that many, a flush waits.
    #[test]
    fn held_peers_reaching_the_count_limit_make_the_flush_wait() {
        let device = MockDevice::default();
        let mut queue = PendingDropQueue::new(test_policy());
        for _ in 0..test_policy().max_held_count {
            queue.hold_peer(peer_binding());
        }
        queue.flush(device.factory());
        assert_eq!(device.sync_count.get(), 0);

        queue.hold_peer(peer_binding());
        queue.flush(device.factory());

        assert_eq!(device.sync_count.get(), 1);
        assert_eq!(held_lens(&queue), vec![1]);
    }

    /// A query that fails retires the batch as a failed wait does: on a
    /// poisoned device it is released, and not kept held.
    #[test]
    fn a_failed_query_retires_the_batch() {
        let device = MockDevice::default();
        let frees = alloc::rc::Rc::new(Cell::new(0u32));
        let mut queue = PendingDropQueue::new(test_policy());
        queue.push(counted_bytes(&frees));
        queue.flush(device.factory());
        device.poisoned.set(true);

        queue.push(sample_bytes());
        queue.flush(device.factory());

        assert_eq!(frees.get(), 1);
        assert_eq!(device.sync_count.get(), 0);
        assert_eq!(held_lens(&queue), vec![1]);
    }

    #[test]
    fn should_flush_resets_after_flush() {
        let device = MockDevice::default();
        let mut queue = PendingDropQueue::new(test_policy());

        for _ in 0..test_policy().max_staged_count {
            queue.push(sample_bytes());
        }

        queue.flush(device.factory());

        assert!(
            !queue.should_flush(),
            "policy state should be reset after flush"
        );
    }

    #[test]
    fn flush_on_empty_queue_mints_no_fence() {
        let mut queue = PendingDropQueue::<MockStreamSyncer<'_>>::new(test_policy());

        queue.flush(|| panic!("an idle queue should mint no fence"));

        assert!(held_lens(&queue).is_empty());
    }

    /// A flush with nothing staged frees what the device passed, and mints
    /// no fence.
    #[test]
    fn a_flush_with_nothing_staged_mints_no_fence() {
        let device = MockDevice::default();
        let mut queue = PendingDropQueue::new(test_policy());
        queue.push(sample_bytes());
        queue.flush(device.factory());
        device.pass_everything();

        queue.flush(|| panic!("nothing staged should mint no fence"));

        assert!(held_lens(&queue).is_empty());
    }

    /// A drain waits on the device and frees everything held, even what the
    /// device has not passed yet.
    #[test]
    fn a_drain_frees_everything_held() {
        let device = MockDevice::default();
        let mut queue = PendingDropQueue::new(test_policy());
        queue.push(sample_bytes());
        queue.flush(device.factory());
        queue.push(sample_bytes());

        queue.drain(device.factory());

        assert!(held_lens(&queue).is_empty());
        assert_eq!(device.sync_count.get(), 2);
    }

    /// A flush after a drain finds nothing held: it waits on no fence and
    /// mints none.
    #[test]
    fn a_flush_after_a_drain_waits_on_nothing() {
        let device = MockDevice::default();
        let mut queue = PendingDropQueue::new(test_policy());
        queue.push(sample_bytes());
        queue.drain(device.factory());

        queue.flush(|| panic!("a drained queue should mint no fence"));

        assert_eq!(
            device.sync_count.get(),
            1,
            "the last fence was not waited on"
        );
    }

    fn peer_binding() -> BufferBinding {
        let service =
            cubecl_common::device::ServiceId::of::<()>(cubecl_common::device::DeviceId::new(0, 0));
        let stream = cubecl_environment::stream::StreamId { value: 1 };
        crate::server::Handle::new(service, stream, 8).binding()
    }

    /// Memory of another device is held, and counts toward the staged policy
    /// as an entry and not by its size.
    #[test]
    fn peer_memory_is_held_as_an_entry() {
        let device = MockDevice::default();
        let mut queue = PendingDropQueue::new(test_policy());
        assert!(!queue.holds_peers());

        queue.hold_peer(peer_binding());

        assert!(queue.holds_peers());
        assert!(!queue.should_flush(), "a peer buffer weighs nothing");
        queue.flush(device.factory());
        assert!(queue.holds_peers(), "still held behind its fence");
    }
}
