//! HIP's half of graph capture: opening the recording, closing it into an
//! executable, staging that executable, and replaying it.
//!
//! Everything around those four — arming the pools, draining the drop queue,
//! pinning what the window touched, claiming what a refused recording would
//! have written — is the shared
//! [`Window`](cubecl_server::command::Window)'s.

use crate::compute::driver::Hip;
use crate::compute::status::checked;
use crate::compute::stream::Stream;
use cubecl_hip_sys::{hipGraph_t, hipGraphExec_t};
use cubecl_server::command::{GraphDriver, GraphUpdateResult};
use cubecl_server::server::ServerError;

/// An instantiated HIP executable graph, destroyed on drop, or a no-op for an
/// empty recording that enqueued no device work.
pub struct Executable(Option<hipGraphExec_t>);

impl Drop for Executable {
    fn drop(&mut self) {
        let Some(exec) = self.0 else {
            return;
        };
        // SAFETY: produced by `hipGraphInstantiate` and destroyed exactly once
        // here; the handle is never copied out.
        unsafe {
            cubecl_hip_sys::hipGraphExecDestroy(exec);
        }
    }
}

impl GraphDriver for Hip {
    type Executable = Executable;

    // HIP before 7.2.1 voids the capture. Newer ones wait too, which costs only where the stream
    // has a release pending.
    const HOST_WAIT_VOIDS_CAPTURE: bool = true;

    fn begin(stream: &mut Stream) -> Result<(), ServerError> {
        // SAFETY: `stream.sys` is a valid HIP stream; capture records every
        // launch issued on it until `hipStreamEndCapture`.
        // Thread-local, not global: devices recording one collective step each
        // hold a window open at once, and under global mode the first to close
        // is refused instantiation while a peer's window still records.
        let status = unsafe {
            cubecl_hip_sys::hipStreamBeginCapture(
                stream.sys,
                cubecl_hip_sys::hipStreamCaptureMode_hipStreamCaptureModeThreadLocal,
            )
        };
        Ok(checked("hipStreamBeginCapture", status)?)
    }

    fn instantiate(
        stream: &mut Stream,
        doomed: Option<ServerError>,
    ) -> Result<Executable, ServerError> {
        // SAFETY: a capture was begun on this stream — the shared window's
        // `capturing.end` rejects the call otherwise.
        unsafe { instantiate_recording(stream.sys, doomed) }
    }

    fn prepare_update(
        stream: &mut Stream,
        doomed: Option<ServerError>,
    ) -> Result<impl FnOnce(&Executable) -> GraphUpdateResult<Executable> + use<>, ServerError>
    {
        let sys = stream.sys;
        let mut graph = std::ptr::null_mut();
        // SAFETY: the window has an active native recording on this stream.
        unsafe {
            checked(
                "hipStreamEndCapture",
                cubecl_hip_sys::hipStreamEndCapture(sys, &mut graph),
            )?;
        }
        let recording = Recording(graph);
        if let Some(error) = doomed {
            return Err(error);
        }
        Ok(move |existing: &Executable| {
            // SAFETY: The server owns the stream and serializes graph operations.
            // Existing replays may still read the old host staging and device pages.
            unsafe {
                checked(
                    "hipStreamSynchronize",
                    cubecl_hip_sys::hipStreamSynchronize(sys),
                )?;
                update_recording(existing, recording)
            }
        })
    }

    fn upload(exec: &Executable, stream: &mut Stream) {
        let Some(exec) = exec.0 else {
            return;
        };
        // SAFETY: `exec` was instantiated above and `sys` is this stream; the
        // upload is enqueued stream-ordered.
        let uploaded = unsafe { cubecl_hip_sys::hipGraphUpload(exec, stream.sys) };
        if let Err(err) = checked("hipGraphUpload", uploaded) {
            log::warn!(
                "Pre-uploading the captured graph failed; \
                 the first replay will upload on demand: {err}"
            );
        }
    }

    fn replay(exec: &Executable, stream: &mut Stream) -> Result<(), ServerError> {
        let Some(exec) = exec.0 else {
            return Ok(());
        };
        // SAFETY: `exec` is a valid instantiated graph; launching it on the
        // stream re-runs the recorded sequence.
        let status = unsafe { cubecl_hip_sys::hipGraphLaunch(exec, stream.sys) };
        Ok(checked("hipGraphLaunch", status)?)
    }
}

/// Close the capture recording on `sys` and instantiate it into an executable.
///
/// `doomed` is a recording already known not to instantiate — a launch inside
/// the window read a buffer carrying a failure, so an operation is missing.
/// The driver capture is closed either way: a stream left in capture mode
/// records every launch that follows it.
///
/// A capture that recorded a memory node is rejected here too. The graph
/// allocates on launch and never frees, so the driver refuses every relaunch
/// while the first quietly succeeds — failing at capture time is what keeps
/// the diagnostic pointing at the cause.
///
/// The intermediate graph is freed on every path, leaving only the executable
/// the caller now owns.
///
/// # Safety
///
/// `sys` must be a valid HIP stream with a capture begun on it.
unsafe fn instantiate_recording(
    sys: cubecl_hip_sys::hipStream_t,
    doomed: Option<ServerError>,
) -> Result<Executable, ServerError> {
    unsafe {
        let mut graph: hipGraph_t = std::ptr::null_mut();
        checked(
            "hipStreamEndCapture",
            cubecl_hip_sys::hipStreamEndCapture(sys, &mut graph),
        )?;
        if let Some(doomed) = doomed {
            cubecl_hip_sys::hipGraphDestroy(graph);
            return Err(doomed);
        }
        let Some(num_nodes) = graph_node_count(graph) else {
            // Driver failed to report node count; skip memory-node inspection and instantiate.
            return instantiate_graph(graph);
        };
        if num_nodes == 0 {
            cubecl_hip_sys::hipGraphDestroy(graph);
            return Ok(Executable(None));
        }
        let alloc_nodes = count_memory_nodes(graph, num_nodes);
        if alloc_nodes > 0 {
            cubecl_hip_sys::hipGraphDestroy(graph);
            return Err(ServerError::graph_state(format!(
                "capture recorded {alloc_nodes} memory node(s): an allocation inside the capture \
                 window makes the graph un-relaunchable, so the capture is rejected (the \
                 pages held before the capture should have served this allocation)"
            )));
        }
        instantiate_graph(graph)
    }
}

/// An uncommitted recording, including one the planner rejects after capture ends.
struct Recording(hipGraph_t);

impl Drop for Recording {
    fn drop(&mut self) {
        // SAFETY: the recording owns the intermediate graph until commit.
        unsafe {
            cubecl_hip_sys::hipGraphDestroy(self.0);
        }
    }
}

/// # Safety
/// The executable must be live and its last replay complete.
unsafe fn update_recording(
    existing: &Executable,
    recording: Recording,
) -> GraphUpdateResult<Executable> {
    let graph = recording.0;
    // Every path below consumes the intermediate graph.
    std::mem::forget(recording);
    unsafe {
        let Some(num_nodes) = graph_node_count(graph) else {
            return match existing.0 {
                Some(exec) => try_update_or_instantiate(exec, graph),
                None => instantiate_graph(graph).map(Some),
            };
        };
        if num_nodes == 0 {
            cubecl_hip_sys::hipGraphDestroy(graph);
            return Ok(existing.0.map(|_| Executable(None)));
        }
        let alloc_nodes = count_memory_nodes(graph, num_nodes);
        if alloc_nodes > 0 {
            cubecl_hip_sys::hipGraphDestroy(graph);
            return Err(ServerError::graph_state(format!(
                "capture recorded {alloc_nodes} memory node(s): an allocation inside the capture \
                 window makes the graph un-relaunchable, so the capture is rejected (the \
                 pages held before the capture should have served this allocation)"
            )));
        }
        match existing.0 {
            Some(exec) => try_update_or_instantiate(exec, graph),
            None => instantiate_graph(graph).map(Some),
        }
    }
}

/// Try updating `exec` in place from `graph`, falling back to instantiating a
/// fresh executable on the same graph. Always destroys `graph`.
///
/// # Safety
///
/// `exec` and `graph` must be valid, not-yet-destroyed HIP handles.
unsafe fn try_update_or_instantiate(
    exec: hipGraphExec_t,
    graph: hipGraph_t,
) -> GraphUpdateResult<Executable> {
    unsafe {
        let mut error_node: cubecl_hip_sys::hipGraphNode_t = std::ptr::null_mut();
        let mut result: cubecl_hip_sys::hipGraphExecUpdateResult =
            cubecl_hip_sys::hipGraphExecUpdateResult_hipGraphExecUpdateError;
        let status = cubecl_hip_sys::hipGraphExecUpdate(exec, graph, &mut error_node, &mut result);
        if status == 0
            && result == cubecl_hip_sys::hipGraphExecUpdateResult_hipGraphExecUpdateSuccess
        {
            cubecl_hip_sys::hipGraphDestroy(graph);
            return Ok(None);
        }
        log::debug!(
            "hipGraphExecUpdate fell back to hipGraphInstantiate (status={status}, result={result})"
        );
        instantiate_graph(graph).map(Some)
    }
}

/// Instantiate `graph` into an executable and destroy the intermediate graph handle.
///
/// # Safety
///
/// `graph` must be a valid, not-yet-destroyed `hipGraph_t`.
unsafe fn instantiate_graph(graph: hipGraph_t) -> Result<Executable, ServerError> {
    unsafe {
        let mut exec: hipGraphExec_t = std::ptr::null_mut();
        let instantiated = checked(
            "hipGraphInstantiate",
            cubecl_hip_sys::hipGraphInstantiate(
                &mut exec,
                graph,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            ),
        );
        cubecl_hip_sys::hipGraphDestroy(graph);
        instantiated
            .map(|_| Executable(Some(exec)))
            .map_err(Into::into)
    }
}

/// Count the top-level nodes recorded in `graph`, or `None` if the driver rejects the query.
///
/// # Safety
///
/// `graph` must be a valid, not-yet-destroyed `hipGraph_t`.
unsafe fn graph_node_count(graph: cubecl_hip_sys::hipGraph_t) -> Option<usize> {
    let mut num_nodes: usize = 0;
    // SAFETY: `graph` is a valid `hipGraph_t` per this function's contract. A null node array
    // asks the driver for the node count only, written to `num_nodes`.
    let counted =
        unsafe { cubecl_hip_sys::hipGraphGetNodes(graph, std::ptr::null_mut(), &mut num_nodes) };
    if let Err(err) = checked("hipGraphGetNodes", counted) {
        log::warn!("{err} while counting the graph's nodes; skipping the memory-node check");
        return None;
    }
    Some(num_nodes)
}

/// Count the top-level memory-allocation/free nodes recorded in `graph`.
///
/// A captured graph is only replayable if it owns no memory nodes: the driver refuses to
/// relaunch a graph whose allocation nodes have not been freed. Every allocation the capture
/// window needs must therefore be served by the pages warmed before it. The server refuses to
/// allocate while recording, so a memory node here means something went around it.
///
/// # Safety
///
/// `graph` must be a valid, not-yet-destroyed `hipGraph_t` containing `num_nodes > 0` nodes.
unsafe fn count_memory_nodes(graph: cubecl_hip_sys::hipGraph_t, num_nodes: usize) -> usize {
    let mut nodes: Vec<cubecl_hip_sys::hipGraphNode_t> = vec![std::ptr::null_mut(); num_nodes];
    let mut num_read = num_nodes;
    // SAFETY: `graph` is valid per this function's contract, and `nodes` has room for
    // `num_read` entries — the node count passed in by the caller.
    let read =
        unsafe { cubecl_hip_sys::hipGraphGetNodes(graph, nodes.as_mut_ptr(), &mut num_read) };
    if let Err(err) = checked("hipGraphGetNodes", read) {
        log::warn!(
            "{err} while reading the graph's {num_nodes} node(s); \
             skipping the memory-node check"
        );
        return 0;
    }
    nodes
        .iter()
        .take(num_read)
        .filter(|node| {
            let mut ty: cubecl_hip_sys::hipGraphNodeType =
                cubecl_hip_sys::hipGraphNodeType_hipGraphNodeTypeKernel;
            // SAFETY: `node` is one of the handles the driver just wrote into `nodes`, so it
            // is a valid node of the still-live `graph`.
            let queried = unsafe { cubecl_hip_sys::hipGraphNodeGetType(**node, &mut ty) };
            if let Err(err) = checked("hipGraphNodeGetType", queried) {
                log::warn!("{err}; treating the node as not a memory node");
                return false;
            }
            matches!(
                ty,
                cubecl_hip_sys::hipGraphNodeType_hipGraphNodeTypeMemAlloc
                    | cubecl_hip_sys::hipGraphNodeType_hipGraphNodeTypeMemFree
            )
        })
        .count()
}
