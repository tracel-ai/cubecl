use crate::memory_management::{ErrorGraph, FailureId};
use crate::server::BufferBinding;

/// Records on a stream's memory which bytes a failure left unwritten.
///
/// Whether a buffer can be trusted lives on its allocation, inside the stream's memory manager
/// whose allocations back [`BufferBinding`]s, never the staging or uniform managers. A claim
/// covers exactly the byte range a binding names ([`BufferBinding::range`]): a launch that
/// failed writing one region of a buffer says nothing about the rest of it.
///
/// # Assumptions
///
/// - `failures` is the graph of the device the stream belongs to.
///
/// # Guarantees
///
/// - [`failure`](Self::failure) answers a failure exactly when one claims a byte the binding
///   names.
/// - [`written`](Self::written) releases every claim on the bytes the binding names, and only
///   on them.
pub trait Tainter {
    /// The failure claiming any byte `binding` names, if one does.
    fn failure(&self, binding: &BufferBinding) -> Option<FailureId>;

    /// Point the bytes `binding` names at `failure`.
    fn taint(&mut self, binding: &BufferBinding, failure: FailureId, failures: &mut ErrorGraph);

    /// The bytes `binding` names have a writer again.
    fn written(&mut self, binding: &BufferBinding, failures: &mut ErrorGraph);
}
