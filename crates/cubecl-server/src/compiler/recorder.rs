//! Crate-private operational recorder backing [`CompilationRecording`](super::CompilationRecording).

use alloc::string::String;
use core::time::Duration;

use cubecl_environment::environment::BuildStamp;
use cubecl_environment::records::{RecordEffect, RecordLevel, Span};

use super::{CompilationOutcome, CompilationRecord, CompilationTrace, KernelCacheKey};
use crate::id::KernelId;
use crate::kernel::KernelDefinition;

/// Recording state of a [`CompilationRecorder`].
#[derive(Debug)]
enum RecorderState {
    /// No active recording session.
    Inactive,
    /// Worker-side trace capture without opening an environment span.
    Worker {
        capture_code: bool,
        work: Duration,
        ir: Option<String>,
        source: Option<String>,
    },
    /// Device-thread recording bound to an open environment [`Span`].
    Environment {
        span: Span,
        work: Duration,
        kernel: &'static str,
        key: KernelCacheKey,
        ir: Option<String>,
        source: Option<String>,
    },
}

/// Captures IR, source text, and CPU work duration for a single kernel compilation trip and
/// flushes a [`CompilationRecord`] when closed on the device thread.
#[derive(Debug)]
pub struct CompilationRecorder {
    state: RecorderState,
}

impl CompilationRecorder {
    /// Opens an environment-bound recorder for `kernel_id` when recording is enabled.
    pub fn open(kernel_id: &KernelId) -> Self {
        let state = match Span::new() {
            Some(span) => RecorderState::Environment {
                span,
                work: Duration::ZERO,
                kernel: kernel_id.type_name(),
                key: KernelCacheKey::new(kernel_id, BuildStamp::current()),
                ir: None,
                source: None,
            },
            None => RecorderState::Inactive,
        };
        Self { state }
    }

    /// Opens a worker-side recorder that captures code only when `capture_code` is true.
    pub fn for_worker(capture_code: bool) -> Self {
        Self {
            state: RecorderState::Worker {
                capture_code,
                work: Duration::ZERO,
                ir: None,
                source: None,
            },
        }
    }

    /// Reconstructs a worker-side recorder seeded with a previously captured [`CompilationTrace`].
    pub fn from_worker_trace(capture_code: bool, trace: CompilationTrace) -> Self {
        Self {
            state: RecorderState::Worker {
                capture_code,
                work: trace.work,
                ir: trace.ir,
                source: trace.source,
            },
        }
    }

    /// Whether this recorder retains IR and source text.
    pub fn keeps_code(&self) -> bool {
        match &self.state {
            RecorderState::Inactive => false,
            RecorderState::Worker { capture_code, .. } => *capture_code,
            RecorderState::Environment { .. } => environment_keeps_code(),
        }
    }

    /// Records the textual IR of `definition` when code capture is active.
    pub fn record_definition(&mut self, definition: &KernelDefinition) {
        if !self.keeps_code() {
            return;
        }
        self.set_ir(alloc::format!("{}", definition.body));
    }

    /// Records backend `source` when code capture is active.
    pub fn record_source(&mut self, source: &str) {
        if !self.keeps_code() {
            return;
        }
        self.set_source(String::from(source));
    }

    /// Adds `duration` to the recorded CPU work time.
    pub fn record_work(&mut self, duration: Duration) {
        match &mut self.state {
            RecorderState::Inactive => {}
            RecorderState::Worker { work, .. } | RecorderState::Environment { work, .. } => {
                *work += duration;
            }
        }
    }

    /// Merges a worker-captured [`CompilationTrace`] into this recorder.
    pub fn record_trace(&mut self, trace: CompilationTrace) {
        let RecorderState::Environment {
            work, ir, source, ..
        } = &mut self.state
        else {
            return;
        };
        *work += trace.work;
        overwrite_if_some(ir, trace.ir);
        overwrite_if_some(source, trace.source);
    }

    /// Flushes a [`CompilationRecord`] to the active recording session with `outcome` and
    /// `stored`, dropping the record if the session closed before finishing.
    pub fn finish(self, outcome: CompilationOutcome, stored: bool) {
        let RecorderState::Environment {
            span,
            work,
            kernel,
            key,
            ir,
            source,
        } = self.state
        else {
            return;
        };
        if span.elapsed().is_none() {
            return;
        }
        let record = CompilationRecord {
            kernel: String::from(kernel),
            key,
            ir,
            outcome,
            work,
            source,
        };
        span.close(record_effect_for_stored(stored), &record);
    }

    /// Consumes this recorder and returns its accumulated [`CompilationTrace`].
    pub fn into_trace(self, outcome: CompilationOutcome) -> CompilationTrace {
        match self.state {
            RecorderState::Inactive => CompilationTrace {
                ir: None,
                source: None,
                work: Duration::ZERO,
                outcome,
            },
            RecorderState::Worker {
                work, ir, source, ..
            }
            | RecorderState::Environment {
                work, ir, source, ..
            } => CompilationTrace {
                ir,
                source,
                work,
                outcome,
            },
        }
    }
}

impl CompilationRecorder {
    fn set_ir(&mut self, captured: String) {
        match &mut self.state {
            RecorderState::Inactive => {}
            RecorderState::Worker { ir, .. } | RecorderState::Environment { ir, .. } => {
                *ir = Some(captured);
            }
        }
    }

    fn set_source(&mut self, captured: String) {
        match &mut self.state {
            RecorderState::Inactive => {}
            RecorderState::Worker { source, .. } | RecorderState::Environment { source, .. } => {
                *source = Some(captured);
            }
        }
    }
}

/// Overwrites `slot` when `incoming` is `Some`.
fn overwrite_if_some(slot: &mut Option<String>, incoming: Option<String>) {
    if let Some(value) = incoming {
        *slot = Some(value);
    }
}

/// Whether the active environment recording level keeps IR and source text.
fn environment_keeps_code() -> bool {
    cubecl_environment::records::level() == RecordLevel::Full
}

/// Persisting a compiled artifact marks the recording session as changed.
fn record_effect_for_stored(stored: bool) -> RecordEffect {
    match stored {
        true => RecordEffect::Changed,
        false => RecordEffect::Observed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_recorder_captures_code_only_when_enabled() {
        let mut quiet = CompilationRecorder::for_worker(false);
        assert!(!quiet.keeps_code());
        quiet.record_source("ignored");
        quiet.record_work(Duration::from_millis(5));
        let trace = quiet.into_trace(CompilationOutcome::Compiled);
        assert_eq!(trace.source, None);
        assert_eq!(trace.work, Duration::from_millis(5));

        let mut full = CompilationRecorder::for_worker(true);
        assert!(full.keeps_code());
        full.record_source("kept");
        full.record_work(Duration::from_millis(3));
        let trace = full.into_trace(CompilationOutcome::Rekeyed);
        assert_eq!(trace.source.as_deref(), Some("kept"));
        assert_eq!(trace.work, Duration::from_millis(3));
        assert_eq!(trace.outcome, CompilationOutcome::Rekeyed);
    }

    #[test]
    fn worker_recorder_from_trace_preserves_ir_source_and_work() {
        let initial = CompilationTrace {
            ir: Some(String::from("ir-body")),
            source: Some(String::from("src-body")),
            work: Duration::from_millis(4),
            outcome: CompilationOutcome::Rekeyed,
        };
        let mut resumed = CompilationRecorder::from_worker_trace(true, initial);
        resumed.record_work(Duration::from_millis(6));
        let trace = resumed.into_trace(CompilationOutcome::Compiled);
        assert_eq!(trace.ir.as_deref(), Some("ir-body"));
        assert_eq!(trace.source.as_deref(), Some("src-body"));
        assert_eq!(trace.work, Duration::from_millis(10));
        assert_eq!(trace.outcome, CompilationOutcome::Compiled);
    }
}
