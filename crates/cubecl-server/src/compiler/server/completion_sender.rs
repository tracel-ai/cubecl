//! Crate-private handle delivering completed compilation items into a batch receiver.

#[cfg(not(multi_threading))]
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, Ordering};
#[cfg(multi_threading)]
use std::sync::mpsc::Sender;

use super::CompletedItem;
#[cfg(not(multi_threading))]
use super::ScopeLock;

/// Handle pushing completed compilation items into the owning
/// [`BatchReceiver`](super::BatchReceiver).
pub struct CompletionSender<A, S, P> {
    pusher: CompletionPusher<A, S, P>,
}

impl<A, S, P> Clone for CompletionSender<A, S, P> {
    fn clone(&self) -> Self {
        Self {
            pusher: self.pusher.clone(),
        }
    }
}

impl<A, S, P> CompletionSender<A, S, P> {
    /// Creates a sender over a multi-threaded channel and shared cancellation flag.
    #[cfg(multi_threading)]
    pub fn new(sender: Sender<CompletedItem<A, S, P>>, cancelled: Arc<AtomicBool>) -> Self {
        Self {
            pusher: CompletionPusher::new(sender, cancelled),
        }
    }

    /// Creates a sender over a single-threaded queue and shared cancellation flag.
    #[cfg(not(multi_threading))]
    pub fn new(
        queue: Arc<ScopeLock<VecDeque<CompletedItem<A, S, P>>>>,
        cancelled: Arc<AtomicBool>,
    ) -> Self {
        Self {
            pusher: CompletionPusher::new(queue, cancelled),
        }
    }

    /// Whether the receiving batch has been dropped and cancelled.
    pub fn is_cancelled(&self) -> bool {
        self.pusher.is_cancelled()
    }

    /// Clones the underlying cancellation flag so slot waiters can inspect liveness without
    /// carrying the concrete prepared type `P`.
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        self.pusher.cancel_flag()
    }

    /// Delivers `item` to the batch receiver unless the receiver has been cancelled.
    pub fn send(&self, item: CompletedItem<A, S, P>) {
        self.pusher.push(item);
    }
}

/// Behavior struct pushing items into a channel or queue while honoring cancellation.
struct CompletionPusher<A, S, P> {
    #[cfg(multi_threading)]
    sender: Sender<CompletedItem<A, S, P>>,
    /// Queued completions on single-threaded targets. Arrival Usage: pushed at back, popped from
    /// front.
    #[cfg(not(multi_threading))]
    queue: Arc<ScopeLock<VecDeque<CompletedItem<A, S, P>>>>,
    cancelled: Arc<AtomicBool>,
}

impl<A, S, P> Clone for CompletionPusher<A, S, P> {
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

impl<A, S, P> CompletionPusher<A, S, P> {
    #[cfg(multi_threading)]
    pub fn new(sender: Sender<CompletedItem<A, S, P>>, cancelled: Arc<AtomicBool>) -> Self {
        Self { sender, cancelled }
    }

    #[cfg(not(multi_threading))]
    pub fn new(
        queue: Arc<ScopeLock<VecDeque<CompletedItem<A, S, P>>>>,
        cancelled: Arc<AtomicBool>,
    ) -> Self {
        Self { queue, cancelled }
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub fn push(&self, item: CompletedItem<A, S, P>) {
        if self.is_cancelled() {
            return;
        }
        #[cfg(multi_threading)]
        {
            let _ = self.sender.send(item);
        }
        #[cfg(not(multi_threading))]
        {
            self.queue.with(|queue| queue.push_back(item));
        }
    }
}

impl<A, S, P> CompletionPusher<A, S, P> {
    fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }
}
