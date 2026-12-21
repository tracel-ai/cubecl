//! Public recording handle passed to [`ArtifactCompiler::compile_ir`](super::ArtifactCompiler::compile_ir).

use alloc::string::String;
use core::time::Duration;

use cubecl_environment::environment::BuildStamp;
use cubecl_environment::records::{Record, RecordEffect, RecordLevel, Span};

use super::{
    CompilationBatchRecord, CompilationOutcome, CompilationRecord, CompilationTrace, KernelCacheKey,
};
use crate::id::KernelId;
use crate::kernel::KernelDefinition;

type EnvironmentTarget = (Span, &'static str, KernelCacheKey);

/// A kernel compilation trip being recorded into the active environment session.
///
/// # Guarantees
///
/// - Every call is a no-op when environment recording is disabled.
/// - Dropping a recording without calling [`close`](Self::close) writes nothing to the session.
/// - IR and source text are retained only when full recording is active.
#[derive(Debug)]
pub struct CompilationRecording {
    target: Option<EnvironmentTarget>,
    capture_code: bool,
    trace: CompilationTrace,
}

impl CompilationRecording {
    /// Opens a recording for `kernel_id` in the active environment session.
    pub fn open(kernel_id: &KernelId) -> Self {
        let (target, capture_code) = open_target(kernel_id);
        Self {
            target,
            capture_code,
            trace: CompilationTrace::loaded(),
        }
    }

    /// Records the kernel IR from `definition` when full code recording is active.
    pub fn defined(&mut self, definition: &KernelDefinition) {
        if !self.capture_code {
            return;
        }
        self.trace.ir = Some(alloc::format!("{}", definition.body));
    }

    /// Whether [`source`](Self::source) retains the source text passed to it.
    pub fn keeps_source(&self) -> bool {
        self.capture_code
    }

    /// Records backend `source` when full code recording is active.
    pub fn source(&mut self, source: &str) {
        if !self.capture_code {
            return;
        }
        self.trace.source = Some(String::from(source));
    }

    /// Adds `duration` of local compilation work to this trip's recorded work time.
    pub fn worked(&mut self, duration: Duration) {
        self.trace.work += duration;
    }

    /// Closes the recording with `outcome` and whether the artifact was `stored`.
    pub fn close(self, outcome: CompilationOutcome, stored: bool) {
        close_recording(self.target, self.trace, outcome, stored);
    }
}

impl CompilationRecording {
    /// Opens a worker-side recording handle capturing code only when `capture_code` is true.
    pub(crate) fn for_worker_capturing_code(capture_code: bool) -> Self {
        Self::from_worker_trace(capture_code, CompilationTrace::loaded())
    }

    /// Reconstructs a worker-side recording handle seeded with a previously captured trace.
    pub(crate) fn from_worker_trace(capture_code: bool, trace: CompilationTrace) -> Self {
        Self {
            target: None,
            capture_code,
            trace,
        }
    }

    /// Applies a worker-captured trace to this device-thread recording.
    pub(crate) fn apply_trace(&mut self, trace: CompilationTrace) {
        merge_trace(&mut self.trace, trace);
    }

    /// Extracts the worker-captured trace from this recording.
    pub(crate) fn into_trace(mut self, outcome: CompilationOutcome) -> CompilationTrace {
        self.trace.outcome = outcome;
        self.trace
    }

    /// Closes an optional batch `span` and writes its [`CompilationBatchRecord`], dropping it if
    /// the recording session ended before the batch completed.
    pub(crate) fn record_batch(
        span: Option<Span>,
        kernel_count: usize,
        thread_count: usize,
        stored: bool,
    ) {
        close_batch(span, kernel_count, thread_count, stored);
    }
}

fn open_target(kernel_id: &KernelId) -> (Option<EnvironmentTarget>, bool) {
    let target = Span::new().map(|span| {
        (
            span,
            kernel_id.type_name(),
            KernelCacheKey::new(kernel_id, BuildStamp::current()),
        )
    });
    let capture_code =
        target.is_some() && cubecl_environment::records::level() == RecordLevel::Full;
    (target, capture_code)
}

fn merge_trace(current: &mut CompilationTrace, incoming: CompilationTrace) {
    current.work += incoming.work;
    current.ir = incoming.ir.or_else(|| current.ir.take());
    current.source = incoming.source.or_else(|| current.source.take());
}

fn close_recording(
    target: Option<EnvironmentTarget>,
    trace: CompilationTrace,
    outcome: CompilationOutcome,
    stored: bool,
) {
    let Some((span, kernel, key)) = target else {
        return;
    };
    close_span(span, stored, |_| CompilationRecord {
        kernel: String::from(kernel),
        key,
        ir: trace.ir,
        outcome,
        work: trace.work,
        source: trace.source,
    });
}

fn close_batch(span: Option<Span>, kernel_count: usize, thread_count: usize, stored: bool) {
    let Some(span) = span else {
        return;
    };
    close_span(span, stored, |wall| CompilationBatchRecord {
        kernels: kernel_count.try_into().unwrap_or(u32::MAX),
        threads: thread_count.try_into().unwrap_or(u32::MAX),
        wall,
    });
}

fn close_span<R: Record + serde::Serialize>(
    span: Span,
    stored: bool,
    build: impl FnOnce(Duration) -> R,
) {
    let Some(wall) = span.elapsed() else {
        return;
    };
    let effect = match stored {
        true => RecordEffect::Changed,
        false => RecordEffect::Observed,
    };
    span.close(effect, &build(wall));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_recorder_skips_source_when_code_capture_disabled() {
        let mut quiet = CompilationRecording::for_worker_capturing_code(false);
        assert!(!quiet.keeps_source());
        quiet.source("ignored");
        quiet.worked(Duration::from_millis(5));
        let trace = quiet.into_trace(CompilationOutcome::Compiled);
        assert_eq!(trace.source, None);
        assert_eq!(trace.work, Duration::from_millis(5));
    }

    #[test]
    fn worker_recorder_captures_source_when_code_capture_enabled() {
        let mut full = CompilationRecording::for_worker_capturing_code(true);
        assert!(full.keeps_source());
        full.source("kept");
        full.worked(Duration::from_millis(3));
        let trace = full.into_trace(CompilationOutcome::Rekeyed);
        assert_eq!(trace.source.as_deref(), Some("kept"));
        assert_eq!(trace.work, Duration::from_millis(3));
        assert_eq!(trace.outcome, CompilationOutcome::Rekeyed);
    }

    #[test]
    fn apply_trace_preserves_existing_code_when_incoming_is_none() {
        let initial = CompilationTrace {
            ir: Some(String::from("existing-ir")),
            source: Some(String::from("existing-src")),
            work: Duration::from_millis(4),
            outcome: CompilationOutcome::Loaded,
        };
        let incoming = CompilationTrace {
            ir: None,
            source: None,
            work: Duration::from_millis(6),
            outcome: CompilationOutcome::Compiled,
        };
        let mut recording = CompilationRecording::from_worker_trace(true, initial);
        recording.apply_trace(incoming);
        let trace = recording.into_trace(CompilationOutcome::Compiled);
        assert_eq!(trace.ir.as_deref(), Some("existing-ir"));
        assert_eq!(trace.source.as_deref(), Some("existing-src"));
        assert_eq!(trace.work, Duration::from_millis(10));
    }

    #[test]
    fn apply_trace_overwrites_existing_code_when_incoming_is_some() {
        let initial = CompilationTrace {
            ir: Some(String::from("old-ir")),
            source: Some(String::from("old-src")),
            work: Duration::from_millis(2),
            outcome: CompilationOutcome::Loaded,
        };
        let incoming = CompilationTrace {
            ir: Some(String::from("new-ir")),
            source: Some(String::from("new-src")),
            work: Duration::from_millis(7),
            outcome: CompilationOutcome::Compiled,
        };
        let mut recording = CompilationRecording::from_worker_trace(true, initial);
        recording.apply_trace(incoming);
        let trace = recording.into_trace(CompilationOutcome::Compiled);
        assert_eq!(trace.ir.as_deref(), Some("new-ir"));
        assert_eq!(trace.source.as_deref(), Some("new-src"));
        assert_eq!(trace.work, Duration::from_millis(9));
    }

    #[test]
    fn worker_recorder_from_trace_preserves_ir_source_and_work() {
        let initial = CompilationTrace {
            ir: Some(String::from("ir-body")),
            source: Some(String::from("src-body")),
            work: Duration::from_millis(4),
            outcome: CompilationOutcome::Rekeyed,
        };
        let mut resumed = CompilationRecording::from_worker_trace(true, initial);
        resumed.worked(Duration::from_millis(6));
        let trace = resumed.into_trace(CompilationOutcome::Compiled);
        assert_eq!(trace.ir.as_deref(), Some("ir-body"));
        assert_eq!(trace.source.as_deref(), Some("src-body"));
        assert_eq!(trace.work, Duration::from_millis(10));
        assert_eq!(trace.outcome, CompilationOutcome::Compiled);
    }
}
