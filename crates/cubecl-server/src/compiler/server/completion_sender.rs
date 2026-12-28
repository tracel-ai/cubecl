//! Crate-private handle delivering completed compilation items into a batch receiver.

#[cfg(not(multi_threading))]
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, Ordering};
#[cfg(not(multi_threading))]
use cubecl_common::sync::Mutex;
#[cfg(multi_threading)]
use std::sync::mpsc::Sender;

use super::CompletedItem;

/// Handle pushing completed compilation items into the owning
/// [`BatchReceiver`](super::BatchReceiver).
pub struct CompletionSender<A, S, P> {
    #[cfg(multi_threading)]
    sender: Sender<CompletedItem<A, S, P>>,
    /// Queued completions on single-threaded targets. Arrival Usage: pushed at back, popped from
    /// front.
    #[cfg(not(multi_threading))]
    queue: Arc<Mutex<VecDeque<CompletedItem<A, S, P>>>>,
    cancelled: Arc<AtomicBool>,
}

impl<A, S, P> Clone for CompletionSender<A, S, P> {
    fn clone(&self) -> Self {
        Self {
            #[cfg(multi_threading)]
            sender: self.sender.clone(),
            #[cfg(not(multi_threading))]
            queue: Arc::clone(&self.queue),
            cancelled: Arc::clone(&self.cancelled),
        }
    }
}

impl<A, S, P> CompletionSender<A, S, P> {
    /// Creates a sender over a multi-threaded channel and shared cancellation flag.
    #[cfg(multi_threading)]
    pub fn new(sender: Sender<CompletedItem<A, S, P>>, cancelled: Arc<AtomicBool>) -> Self {
        Self { sender, cancelled }
    }

    /// Creates a sender over a single-threaded queue and shared cancellation flag.
    #[cfg(not(multi_threading))]
    pub fn new(
        queue: Arc<Mutex<VecDeque<CompletedItem<A, S, P>>>>,
        cancelled: Arc<AtomicBool>,
    ) -> Self {
        Self { queue, cancelled }
    }

    /// Whether the receiving batch has been dropped and cancelled.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Clones the underlying cancellation flag so slot waiters can inspect liveness without
    /// carrying the concrete prepared type `P`.
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }

    /// Delivers `item` to the batch receiver unless the receiver has been cancelled.
    pub fn send(&self, item: CompletedItem<A, S, P>) {
        self.send_if_live(|| item);
    }

    /// Builds and delivers an item only if the receiving batch is still live.
    pub fn send_if_live(&self, build: impl FnOnce() -> CompletedItem<A, S, P>) {
        if self.is_cancelled() {
            return;
        }
        self.send_raw(build());
    }
}

impl<A, S, P> CompletionSender<A, S, P> {
    fn send_raw(&self, item: CompletedItem<A, S, P>) {
        #[cfg(multi_threading)]
        {
            let _ = self.sender.send(item);
        }
        #[cfg(not(multi_threading))]
        {
            self.queue.lock().push_back(item);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::CompilationTrace;
    use super::super::{BatchReceiver, CompilationReceipt};
    use super::*;

    #[test]
    fn completion_sender_send_if_live_skips_build_after_receiver_drops() {
        let (sender, receiver) = BatchReceiver::<u32, (), ()>::channel_with_expected_count(1);
        drop(receiver);

        let built = AtomicBool::new(false);
        sender.send_if_live(|| {
            built.store(true, Ordering::SeqCst);
            CompletedItem::Ready {
                request_index: 0,
                artifact: Arc::new(1),
                prepared: (),
                spill: None,
                receipt: CompilationReceipt::noop(),
                trace: CompilationTrace::loaded(),
            }
        });

        assert!(
            !built.load(Ordering::SeqCst),
            "build closure should not run after the batch receiver has dropped"
        );
    }
}
