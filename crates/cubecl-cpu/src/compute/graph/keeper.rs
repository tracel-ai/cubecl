//! Storage for live [`CpuGraph`] instances owned by a CPU server.

use std::collections::HashMap;

use cubecl_core::server::BufferBinding;
use cubecl_environment::stream::StreamId;
use cubecl_server::id::GraphId;

use super::CpuGraph;

/// Replay state of a live graph kept by [`GraphKeeper`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphStatus {
    /// Stream that last replayed the graph, if any.
    pub last_stream: Option<StreamId>,
}

/// One kept graph and the stream that last replayed it, so a replay or destroy on another stream
/// waits for the previous stream before touching its shared scratch or guards.
#[derive(Debug)]
struct KeptGraph {
    graph: CpuGraph,
    last_stream: Option<StreamId>,
}

/// Keeps live [`CpuGraph`] values keyed by [`GraphId`] for replay, destroy, and server drop.
///
/// # Assumptions
///
/// Accessed exclusively from the owning server's actor thread.
///
/// # Guarantees
///
/// - [`keep`](Self::keep) stores a graph reachable by its [`GraphId`] until [`take`](Self::take)
///   or [`clear`](Self::clear).
/// - [`take`](Self::take) removes and returns the graph and its last replay stream without
///   dropping the graph, so the caller can wait on in-flight work before dropping its pins.
#[derive(Debug, Default)]
pub struct GraphKeeper {
    /// Live graphs owned by the server. Keyed Usage: looked up on replay and removed on destroy.
    graphs: HashMap<GraphId, KeptGraph>,
}

impl GraphKeeper {
    /// Creates an empty keeper.
    pub fn new() -> Self {
        Self::default()
    }

    /// Stores `graph` under `id`.
    pub fn keep(&mut self, id: GraphId, graph: CpuGraph) {
        self.graphs.insert(
            id,
            KeptGraph {
                graph,
                last_stream: None,
            },
        );
    }

    /// Replay status of `id`, or `None` when `id` names no live graph.
    pub fn status(&self, id: GraphId) -> Option<GraphStatus> {
        self.graphs.get(&id).map(|entry| GraphStatus {
            last_stream: entry.last_stream,
        })
    }

    /// Appends every buffer binding written by `id` onto `written`, doing nothing for an unknown
    /// id.
    pub fn extend_written(&self, id: GraphId, written: &mut Vec<BufferBinding>) {
        if let Some(entry) = self.graphs.get(&id) {
            written.extend(entry.graph.written.iter().cloned());
        }
    }

    /// Records `stream_id` as the latest stream to replay `id`.
    pub fn mark_replayed(&mut self, id: GraphId, stream_id: StreamId) {
        if let Some(entry) = self.graphs.get_mut(&id) {
            entry.last_stream = Some(stream_id);
        }
    }

    /// Mutably borrows the [`CpuGraph`] for `id`, if present.
    pub fn get_mut(&mut self, id: GraphId) -> Option<&mut CpuGraph> {
        self.graphs.get_mut(&id).map(|entry| &mut entry.graph)
    }

    /// Removes and returns the graph and its last replay stream for `id`, if present.
    pub fn take(&mut self, id: GraphId) -> Option<(CpuGraph, Option<StreamId>)> {
        self.graphs
            .remove(&id)
            .map(|entry| (entry.graph, entry.last_stream))
    }

    /// Drops every stored graph in place.
    pub fn clear(&mut self) {
        self.graphs.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_common::device::{DeviceId, ServiceId};
    use cubecl_server::{memory_management::SharedMemoryBindings, server::Handle};

    fn empty_graph(written: Vec<BufferBinding>) -> CpuGraph {
        CpuGraph {
            tasks: Vec::new(),
            guards: Vec::new(),
            retained_shared: SharedMemoryBindings::default(),
            retained_outputs: Vec::new(),
            written,
        }
    }

    #[test]
    fn keep_mark_get_mut_and_take_track_graph_and_last_stream() {
        let mut keeper = GraphKeeper::new();
        let id = GraphId::new();
        let stream = StreamId { value: 42 };

        assert_eq!(keeper.status(id), None);

        keeper.keep(id, empty_graph(Vec::new()));
        assert_eq!(keeper.status(id), Some(GraphStatus { last_stream: None }));
        keeper.mark_replayed(id, stream);
        assert_eq!(
            keeper.status(id),
            Some(GraphStatus {
                last_stream: Some(stream)
            })
        );
        assert!(keeper.get_mut(id).is_some());

        let (_, last) = keeper.take(id).expect("kept graph should be removable");
        assert_eq!(last, Some(stream));
        assert_eq!(keeper.status(id), None);
        assert!(keeper.take(id).is_none());
    }

    #[test]
    fn extend_written_appends_known_and_ignores_unknown() {
        let mut keeper = GraphKeeper::new();
        let id = GraphId::new();
        let unknown = GraphId::new();
        let handle = Handle::new(
            ServiceId::of::<()>(DeviceId::new(0, 0)),
            StreamId { value: 1 },
            16,
        );
        keeper.keep(id, empty_graph(vec![handle.to_binding()]));

        let mut written = Vec::new();
        keeper.extend_written(unknown, &mut written);
        assert!(written.is_empty());

        keeper.extend_written(id, &mut written);
        assert_eq!(written.len(), 1);
    }

    #[test]
    fn clear_removes_all_graphs() {
        let mut keeper = GraphKeeper::new();
        let a = GraphId::new();
        let b = GraphId::new();
        keeper.keep(a, empty_graph(Vec::new()));
        keeper.keep(b, empty_graph(Vec::new()));

        keeper.clear();
        assert_eq!(keeper.status(a), None);
        assert_eq!(keeper.status(b), None);
    }
}
