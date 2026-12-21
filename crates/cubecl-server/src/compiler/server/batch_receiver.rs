//! Crate-private handle streaming pipelined compilation completions for one batch.

#[cfg(not(multi_threading))]
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, Ordering};
#[cfg(multi_threading)]
use std::sync::mpsc::{self, Receiver, Sender};

#[cfg(not(multi_threading))]
use super::ScopeLock;
use super::{CompletedItem, CompletionSender};

/// Handle receiving pipelined [`CompletedItem`]s for a single compilation batch and marking the
/// batch cancelled if dropped early.
pub struct BatchReceiver<A, S, P> {
    puller: BatchPuller<A, S, P>,
}

impl<A, S, P> BatchReceiver<A, S, P> {
    /// Creates a receiver expecting `expected_count` completed items.
    pub fn with_expected_count(expected_count: usize) -> Self {
        Self {
            puller: BatchPuller::with_expected_count(expected_count),
        }
    }

    /// Returns a [`CompletionSender`] feeding this receiver.
    ///
    /// # Assumptions
    ///
    /// Called before the first [`next_completed`](Self::next_completed) call.
    pub fn sender(&self) -> CompletionSender<A, S, P> {
        self.puller.sender()
    }

    /// Blocks until the next completed item arrives, or returns `None` once all expected items
    /// have been received or every sender has dropped.
    pub fn next_completed(&mut self) -> Option<CompletedItem<A, S, P>> {
        self.puller.pull()
    }
}

impl<A, S, P> Drop for BatchReceiver<A, S, P> {
    fn drop(&mut self) {
        self.puller.cancel();
    }
}

/// Behavior struct pulling counted items from a channel or queue and tracking cancellation.
struct BatchPuller<A, S, P> {
    #[cfg(multi_threading)]
    sender: Option<Sender<CompletedItem<A, S, P>>>,
    #[cfg(multi_threading)]
    receiver: Receiver<CompletedItem<A, S, P>>,
    /// Queued completions on single-threaded targets. Arrival Usage: pushed at back, popped from
    /// front.
    #[cfg(not(multi_threading))]
    queue: Arc<ScopeLock<VecDeque<CompletedItem<A, S, P>>>>,
    cancelled: Arc<AtomicBool>,
    remaining_count: usize,
}

impl<A, S, P> BatchPuller<A, S, P> {
    pub fn with_expected_count(expected_count: usize) -> Self {
        #[cfg(multi_threading)]
        let (sender, receiver) = mpsc::channel();
        Self {
            #[cfg(multi_threading)]
            sender: Some(sender),
            #[cfg(multi_threading)]
            receiver,
            #[cfg(not(multi_threading))]
            queue: Arc::new(ScopeLock::new(VecDeque::new())),
            cancelled: Arc::new(AtomicBool::new(false)),
            remaining_count: expected_count,
        }
    }

    pub fn sender(&self) -> CompletionSender<A, S, P> {
        #[cfg(multi_threading)]
        {
            let sender = self
                .sender
                .as_ref()
                .expect("BatchReceiver::sender should be called before next_completed")
                .clone();
            CompletionSender::new(sender, Arc::clone(&self.cancelled))
        }
        #[cfg(not(multi_threading))]
        {
            CompletionSender::new(Arc::clone(&self.queue), Arc::clone(&self.cancelled))
        }
    }

    pub fn pull(&mut self) -> Option<CompletedItem<A, S, P>> {
        #[cfg(multi_threading)]
        let _ = self.sender.take();
        if self.remaining_count == 0 {
            return None;
        }
        let item = self.receive_one()?;
        self.remaining_count -= 1;
        Some(item)
    }

    pub fn cancel(&mut self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

impl<A, S, P> BatchPuller<A, S, P> {
    fn receive_one(&self) -> Option<CompletedItem<A, S, P>> {
        #[cfg(multi_threading)]
        {
            self.receiver.recv().ok()
        }
        #[cfg(not(multi_threading))]
        {
            self.queue.with(|queue| queue.pop_front())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::CompilationTrace;
    use super::super::CompilationReceipt;
    use super::*;

    fn ready_item(request_index: usize, value: u32) -> CompletedItem<u32, (), ()> {
        CompletedItem::Ready {
            request_index,
            artifact: Arc::new(value),
            prepared: Some(()),
            spill: None,
            receipt: CompilationReceipt::noop(),
            trace: CompilationTrace::loaded(),
        }
    }

    #[test]
    fn batch_receiver_cancels_unstarted_tasks_on_drop() {
        let receiver: BatchReceiver<u32, (), ()> = BatchReceiver::with_expected_count(2);
        let sender = receiver.sender();
        assert!(!sender.is_cancelled());

        drop(receiver);

        assert!(sender.is_cancelled());
        // Sending after cancellation is a no-op and never panics.
        sender.send(ready_item(0, 1));
    }

    #[test]
    fn batch_receiver_delivers_expected_items_then_none() {
        let mut receiver: BatchReceiver<u32, (), ()> = BatchReceiver::with_expected_count(2);
        let sender = receiver.sender();
        sender.send(ready_item(0, 10));
        sender.send(ready_item(1, 20));
        drop(sender);

        let first = receiver.next_completed();
        let second = receiver.next_completed();
        assert!(matches!(
            first,
            Some(CompletedItem::Ready {
                request_index: 0,
                ..
            })
        ));
        assert!(matches!(
            second,
            Some(CompletedItem::Ready {
                request_index: 1,
                ..
            })
        ));
        assert!(receiver.next_completed().is_none());
    }

    #[test]
    fn batch_receiver_returns_none_when_senders_drop_before_expected_count() {
        let mut receiver: BatchReceiver<u32, (), ()> = BatchReceiver::with_expected_count(2);
        let sender = receiver.sender();
        sender.send(ready_item(0, 10));
        drop(sender);

        assert!(receiver.next_completed().is_some());
        assert!(
            receiver.next_completed().is_none(),
            "receiver should terminate rather than block once all senders drop"
        );
    }

    #[test]
    fn batch_receiver_zero_expected_returns_none_immediately() {
        let mut receiver: BatchReceiver<u32, (), ()> = BatchReceiver::with_expected_count(0);
        assert!(receiver.next_completed().is_none());
    }
}
