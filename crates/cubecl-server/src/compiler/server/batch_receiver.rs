//! Crate-private handle streaming pipelined compilation completions for one batch.

#[cfg(not(multi_threading))]
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, Ordering};
#[cfg(not(multi_threading))]
use cubecl_common::sync::Mutex;
#[cfg(multi_threading)]
use std::sync::mpsc::{self, Receiver};

use super::{CompletedItem, CompletionSender};

/// Handle receiving pipelined [`CompletedItem`]s for a single compilation batch and marking the
/// batch cancelled if dropped early.
pub struct BatchReceiver<A, S, P> {
    #[cfg(multi_threading)]
    receiver: Receiver<CompletedItem<A, S, P>>,
    /// Queued completions on single-threaded targets. Arrival Usage: pushed at back, popped from
    /// front.
    #[cfg(not(multi_threading))]
    queue: Arc<Mutex<VecDeque<CompletedItem<A, S, P>>>>,
    cancelled: Arc<AtomicBool>,
    remaining_count: usize,
}

impl<A, S, P> BatchReceiver<A, S, P> {
    /// Creates a paired sender and receiver expecting `expected_count` completed items.
    pub fn channel_with_expected_count(expected_count: usize) -> (CompletionSender<A, S, P>, Self) {
        let cancelled = Arc::new(AtomicBool::new(false));
        #[cfg(multi_threading)]
        {
            let (tx, receiver) = mpsc::channel();
            let sender = CompletionSender::new(tx, Arc::clone(&cancelled));
            (
                sender,
                Self {
                    receiver,
                    cancelled,
                    remaining_count: expected_count,
                },
            )
        }
        #[cfg(not(multi_threading))]
        {
            let queue = Arc::new(Mutex::new(VecDeque::new()));
            let sender = CompletionSender::new(Arc::clone(&queue), Arc::clone(&cancelled));
            (
                sender,
                Self {
                    queue,
                    cancelled,
                    remaining_count: expected_count,
                },
            )
        }
    }

    /// Blocks until the next completed item arrives, or returns `None` once all expected items
    /// have been received or every sender has dropped.
    pub fn next_completed(&mut self) -> Option<CompletedItem<A, S, P>> {
        if self.remaining_count == 0 {
            return None;
        }
        let item = self.receive_one()?;
        self.remaining_count -= 1;
        Some(item)
    }
}

impl<A, S, P> BatchReceiver<A, S, P> {
    fn receive_one(&self) -> Option<CompletedItem<A, S, P>> {
        #[cfg(multi_threading)]
        {
            self.receiver.recv().ok()
        }
        #[cfg(not(multi_threading))]
        {
            self.queue.lock().pop_front()
        }
    }
}

impl<A, S, P> Drop for BatchReceiver<A, S, P> {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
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
            prepared: (),
            spill: None,
            receipt: CompilationReceipt::noop(),
            trace: CompilationTrace::loaded(),
        }
    }

    #[test]
    fn batch_receiver_cancels_unstarted_tasks_on_drop() {
        let (sender, receiver) = BatchReceiver::<u32, (), ()>::channel_with_expected_count(2);
        assert!(!sender.is_cancelled());

        drop(receiver);

        assert!(sender.is_cancelled());
        // Sending after cancellation is a no-op and never panics.
        sender.send(ready_item(0, 1));
    }

    #[test]
    fn batch_receiver_delivers_expected_items_then_none() {
        let (sender, mut receiver) = BatchReceiver::<u32, (), ()>::channel_with_expected_count(2);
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
        let (sender, mut receiver) = BatchReceiver::<u32, (), ()>::channel_with_expected_count(2);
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
        let (_sender, mut receiver) = BatchReceiver::<u32, (), ()>::channel_with_expected_count(0);
        assert!(receiver.next_completed().is_none());
    }
}
