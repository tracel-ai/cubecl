//! Crate-private internals of the process-wide compilation server.

mod artifact_storer;
mod batch_receiver;
mod completion_sender;
mod coordinator;
mod inline_executor;
#[cfg(multi_threading)]
mod pool_executor;
mod receipt;
mod scope_lock;
mod scope_tracker;
mod submission;
mod task_dispatcher;

pub use artifact_storer::ArtifactStorer;
pub use batch_receiver::BatchReceiver;
pub use completion_sender::CompletionSender;
pub use coordinator::CompilationCoordinator;
pub use inline_executor::InlineExecutor;
#[cfg(multi_threading)]
pub use pool_executor::PoolExecutor;
pub use receipt::CompilationReceipt;
pub use scope_lock::ScopeLock;
pub use scope_tracker::ScopeTracker;
pub use submission::{
    CompletedItem, InFlightKernelKey, InFlightSourceKey, ScopeId, SubmissionOptions,
};
pub use task_dispatcher::TaskDispatcher;
