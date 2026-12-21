//! Crate-private recorder for [`CompilationBatchRecord`](super::CompilationBatchRecord).

use cubecl_environment::records::{RecordEffect, Span};

use super::CompilationBatchRecord;

/// Summary of one completed compilation batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchOutcome {
    /// Number of kernels requested in the batch, failures included.
    pub kernel_count: usize,
    /// Concurrent compilation threads used for the batch.
    pub thread_count: usize,
    /// Whether any kernel in the batch was persisted to the compilation store.
    pub stored: bool,
}

/// Records the wall-clock duration and summary of one compilation batch into the active
/// environment session.
#[derive(Debug)]
pub struct BatchRecorder {
    span: Option<Span>,
}

impl BatchRecorder {
    /// Opens a batch recording span when environment recording is active.
    pub fn open() -> Self {
        Self { span: Span::new() }
    }

    /// Closes the batch span and writes its [`CompilationBatchRecord`], dropping it if the
    /// recording session ended before the batch completed.
    pub fn record_batch(self, outcome: BatchOutcome) {
        let Some(span) = self.span else {
            return;
        };
        let Some(wall) = span.elapsed() else {
            return;
        };
        let record = CompilationBatchRecord {
            kernels: outcome.kernel_count.try_into().unwrap_or(u32::MAX),
            threads: outcome.thread_count.try_into().unwrap_or(u32::MAX),
            wall,
        };
        span.close(record_effect_for_stored(outcome.stored), &record);
    }
}

/// Persisting any artifact in the batch marks the recording session as changed.
fn record_effect_for_stored(stored: bool) -> RecordEffect {
    match stored {
        true => RecordEffect::Changed,
        false => RecordEffect::Observed,
    }
}
