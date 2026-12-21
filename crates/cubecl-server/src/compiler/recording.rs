//! Public recording handle passed to [`ArtifactCompiler::compile_ir`](super::ArtifactCompiler::compile_ir).

use core::time::Duration;

use super::{CompilationOutcome, CompilationRecorder, CompilationTrace};
use crate::id::KernelId;
use crate::kernel::KernelDefinition;

/// A kernel compilation trip being recorded into the active environment session.
///
/// # Guarantees
///
/// - Every call is a no-op when environment recording is disabled.
/// - Dropping a recording without calling [`close`](Self::close) writes nothing to the session.
/// - IR and source text are retained only when full recording is active.
#[derive(Debug)]
pub struct CompilationRecording {
    recorder: CompilationRecorder,
}

impl CompilationRecording {
    /// Opens a recording for `kernel_id` in the active environment session.
    pub fn open(kernel_id: &KernelId) -> Self {
        Self {
            recorder: CompilationRecorder::open(kernel_id),
        }
    }

    /// Records the kernel IR from `definition` when full code recording is active.
    pub fn defined(&mut self, definition: &KernelDefinition) {
        self.recorder.record_definition(definition);
    }

    /// Whether [`source`](Self::source) retains the source text passed to it.
    pub fn keeps_source(&self) -> bool {
        self.recorder.keeps_code()
    }

    /// Records backend `source` when full code recording is active.
    pub fn source(&mut self, source: &str) {
        self.recorder.record_source(source);
    }

    /// Adds `duration` of local compilation work to this trip's recorded work time.
    pub fn worked(&mut self, duration: Duration) {
        self.recorder.record_work(duration);
    }

    /// Closes the recording with `outcome` and whether the artifact was `stored`.
    pub fn close(self, outcome: CompilationOutcome, stored: bool) {
        self.recorder.finish(outcome, stored);
    }
}

impl CompilationRecording {
    /// Opens a worker-side recording handle capturing code only when `capture_code` is true.
    pub(crate) fn for_worker(capture_code: bool) -> Self {
        Self {
            recorder: CompilationRecorder::for_worker(capture_code),
        }
    }

    /// Reconstructs a worker-side recording handle seeded with a previously captured trace.
    pub(crate) fn from_worker_trace(capture_code: bool, trace: CompilationTrace) -> Self {
        Self {
            recorder: CompilationRecorder::from_worker_trace(capture_code, trace),
        }
    }

    /// Applies a worker-captured trace to this device-thread recording.
    pub(crate) fn apply_trace(&mut self, trace: CompilationTrace) {
        self.recorder.record_trace(trace);
    }

    /// Extracts the worker-captured trace from this recording.
    pub(crate) fn into_trace(self, outcome: CompilationOutcome) -> CompilationTrace {
        self.recorder.into_trace(outcome)
    }
}
