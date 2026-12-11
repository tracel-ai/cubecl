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

/// One kept graph paired with the stream that last replayed it, so a replay or destroy on another
/// stream waits for the previous stream before touching its shared scratch or guards.
#[derive(Debug)]
struct KeptGraph {
    pub graph: CpuGraph,
    pub last_stream: Option<StreamId>,
}

/// Keeps live [`CpuGraph`] values keyed by [`GraphId`] for replay, destroy, and server drop.
///
/// # Assumptions
///
/// Accessed exclusively from the owning server's actor thread.
#[derive(Debug, Default)]
pub struct GraphKeeper {
    /// Live graphs owned by the server. Keyed Usage: looked up on replay and removed on destroy.
    graphs: HashMap<GraphId, KeptGraph>,
}

impl GraphKeeper {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `graph` under `id` with no prior replay stream.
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

    /// Records `stream_id` as the latest stream to replay `id`, doing nothing for an unknown id.
    pub fn mark_replayed(&mut self, id: GraphId, stream_id: StreamId) {
        if let Some(entry) = self.graphs.get_mut(&id) {
            entry.last_stream = Some(stream_id);
        }
    }

    /// Mutably borrows the [`CpuGraph`] for `id`, or `None` when `id` is unknown.
    pub fn get_mut(&mut self, id: GraphId) -> Option<&mut CpuGraph> {
        self.graphs.get_mut(&id).map(|entry| &mut entry.graph)
    }

    /// Removes `id` and hands back its graph and last replay stream so the caller can wait on
    /// in-flight work before dropping the graph's pins.
    pub fn take(&mut self, id: GraphId) -> Option<(CpuGraph, Option<StreamId>)> {
        self.graphs
            .remove(&id)
            .map(|entry| (entry.graph, entry.last_stream))
    }

    /// Removes every kept graph in place.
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
    fn unknown_graph_returns_none_and_ignores_mark_replayed() {
        let mut keeper = GraphKeeper::new();
        let unknown = GraphId::new();

        keeper.mark_replayed(unknown, StreamId { value: 1 });
        assert_eq!(keeper.status(unknown), None);
        assert!(keeper.get_mut(unknown).is_none());
        assert!(keeper.take(unknown).is_none());
    }

    #[test]
    fn keep_and_mark_replayed_track_last_stream() {
        let mut keeper = GraphKeeper::new();
        let id = GraphId::new();
        let stream = StreamId { value: 42 };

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
    }

    #[test]
    fn take_removes_graph_and_returns_last_stream() {
        let mut keeper = GraphKeeper::new();
        let id = GraphId::new();
        let stream = StreamId { value: 7 };
        keeper.keep(id, empty_graph(Vec::new()));
        keeper.mark_replayed(id, stream);

        let (_, last) = keeper.take(id).expect("kept graph should be removable");
        assert_eq!(last, Some(stream));
        assert_eq!(keeper.status(id), None);
    }

    #[test]
    fn extend_written_appends_for_known_graph() {
        let mut keeper = GraphKeeper::new();
        let id = GraphId::new();
        let handle = Handle::new(
            ServiceId::of::<()>(DeviceId::new(0, 0)),
            StreamId { value: 1 },
            16,
        );
        keeper.keep(id, empty_graph(vec![handle.to_binding()]));

        let mut written = Vec::new();
        keeper.extend_written(id, &mut written);
        assert_eq!(written.len(), 1);
    }

    #[test]
    fn extend_written_ignores_unknown_graph() {
        let keeper = GraphKeeper::new();
        let mut written = Vec::new();
        keeper.extend_written(GraphId::new(), &mut written);
        assert!(written.is_empty());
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
