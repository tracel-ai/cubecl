//! What the environment records of a kernel's compilation.

use crate::id::KernelId;
use cubecl_environment::records::{Record, RecordEffect, RecordLevel, Span};

use super::KernelCacheKey;
use cubecl_environment::environment::BuildStamp;

/// One kernel's trip through a backend's compilation path, as the environment
/// records it: compiled fresh, loaded from the compilation store, or rekeyed
/// from an artifact the store held for the same source.
///
/// A kernel the [`KernelLoader`](super::KernelLoader) already holds is not a
/// trip and is not recorded:
/// nothing here runs per launch. Neither is a trip that fails: the launch
/// error carries that account, and the environment holds nothing of it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CompilationRecord {
    /// The kernel's type.
    pub kernel: alloc::string::String,
    /// The kernel and the build the artifact is stored under, in variant
    /// zero whatever variant a backend stores it in: what tells two instances
    /// of one kernel type apart.
    pub key: KernelCacheKey,
    /// The kernel as cubecl defined it, before the backend's compiler — the
    /// IR's textual form, for a reader to render — at [`RecordLevel::Full`].
    /// Only a trip that misses the store defines the kernel, so a
    /// [`Loaded`](CompilationOutcome::Loaded) one carries none.
    pub ir: Option<alloc::string::String>,
    /// How the artifact was obtained.
    pub outcome: CompilationOutcome,
    /// The work obtaining it took: its own lowering, finalizing and loading,
    /// which is what it would have cost alone. A kernel compiled beside others
    /// counts none of the time it waited for them, so the work of a batch adds
    /// up to more than the time it took when it ran on several threads: that
    /// time is its [`CompilationBatchRecord::wall`].
    ///
    /// Also read from `duration`, the name older records carry: each of those
    /// kernels compiled alone, so the time it took is its work.
    #[serde(alias = "duration")]
    pub work: core::time::Duration,
    /// The source the backend compiled, at [`RecordLevel::Full`].
    pub source: Option<alloc::string::String>,
}

/// How a backend obtained a kernel's artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CompilationOutcome {
    /// Compiled from its definition: expanded, compiled by the backend's
    /// compiler, loaded on the device.
    Compiled,
    /// Read from the compilation store and loaded on the device.
    Loaded,
    /// Expanded to a source the store already held an artifact for, under
    /// another key: the artifact was kept under this one too — moved, when
    /// the other key is of an earlier build — and loaded, and the backend's
    /// compiler never ran.
    Rekeyed,
}

impl Record for CompilationRecord {
    const KIND: &'static str = "compilation";
}

/// One batch of kernels a server obtained together — compiled, or read from
/// the compilation store, and loaded — as the environment records it. A
/// kernel a launch compiles alone is a batch of one.
///
/// Each kernel the batch obtained has its [`CompilationRecord`], stamped when
/// the batch started, as this one is. What the batch cost the process is its
/// [`wall`](Self::wall): adding up its kernels' [`work`](CompilationRecord::work)
/// counts every thread's time as if they ran one after another.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CompilationBatchRecord {
    /// How many kernels the batch was asked for, failures included.
    pub kernels: u32,
    /// How many threads compiled at once: one when at most one kernel had to
    /// be compiled, the rest read from the store.
    pub threads: u32,
    /// The time from the batch's start to its last kernel loaded.
    pub wall: core::time::Duration,
}

impl Record for CompilationBatchRecord {
    const KIND: &'static str = "compilation_batch";
}

/// How a batch went, for its [`CompilationBatchRecording`] to record.
#[derive(Debug)]
pub(crate) struct BatchOutcome {
    /// How many kernels it was asked for, failures included.
    pub(crate) kernels: usize,
    /// How many threads compiled at once.
    pub(crate) threads: usize,
    /// Whether the store took any of its kernels, as their records say.
    pub(crate) stored: bool,
}

/// A batch being recorded: opened where a server starts obtaining kernels,
/// closed when it has them. A no-op when the environment records nothing.
#[derive(Debug)]
pub(crate) struct CompilationBatchRecording {
    span: Option<Span>,
}

impl CompilationBatchRecording {
    pub(crate) fn new() -> Self {
        Self { span: Span::new() }
    }

    /// The batch obtained what it was asked for.
    pub(crate) fn close(self, batch: BatchOutcome) {
        let Some(span) = self.span else {
            return;
        };
        // A batch for a session that is gone is dropped, as its kernels are.
        let Some(wall) = span.elapsed() else {
            return;
        };
        let record = CompilationBatchRecord {
            kernels: batch.kernels.try_into().unwrap_or(u32::MAX),
            threads: batch.threads.try_into().unwrap_or(u32::MAX),
            wall,
        };
        span.close(effect(batch.stored), &record);
    }
}

/// A compilation being recorded: the [`KernelLoader`](super::KernelLoader)
/// opens one for each kernel it does not hold, the backend tells it what the
/// trip goes through as it lowers the kernel, and the loader closes it with how
/// the artifact was obtained. Every call is a
/// no-op when the environment records nothing, and one dropped unclosed, by a
/// trip that failed, records nothing.
#[derive(Debug)]
pub struct CompilationRecording {
    open: Option<OpenRecording>,
}

/// What a [`CompilationRecording`] holds while the environment records.
#[derive(Debug)]
struct OpenRecording {
    span: Span,
    /// The work done so far, as [`CompilationRecording::worked`] reports it.
    work: core::time::Duration,
    kernel: &'static str,
    key: KernelCacheKey,
    ir: Option<alloc::string::String>,
    source: Option<alloc::string::String>,
}

impl CompilationRecording {
    /// Start recording `kernel_id`'s trip.
    pub fn new(kernel_id: &KernelId) -> Self {
        let open = Span::new().map(|span| OpenRecording {
            span,
            work: core::time::Duration::ZERO,
            kernel: kernel_id.type_name(),
            key: KernelCacheKey::new(kernel_id, BuildStamp::current()),
            ir: None,
            source: None,
        });
        Self { open }
    }

    /// The kernel was defined: keep its IR, at [`RecordLevel::Full`] only.
    /// The textual IR runs to hundreds of KB per kernel, where the compiled
    /// artifact is tens.
    pub fn defined(&mut self, definition: &crate::kernel::KernelDefinition) {
        if let Some(open) = self.open.as_mut().filter(|_| keeps_code()) {
            open.ir = Some(alloc::format!("{}", definition.body));
        }
    }

    /// Whether [`source`](Self::source) keeps the text it is given: a backend
    /// that prints its source only for those who read it asks this first.
    pub fn keeps_source(&self) -> bool {
        keeps_code_of(self.open.as_ref())
    }

    /// The backend's compiler produced `source`: keep it, at
    /// [`RecordLevel::Full`] only.
    pub fn source(&mut self, source: &str) {
        if let Some(open) = self.open.as_mut().filter(|_| keeps_code()) {
            open.source = Some(source.into());
        }
    }

    /// The trip did `duration` more of its work: what the record's
    /// [`work`](CompilationRecord::work) adds up.
    pub fn worked(&mut self, duration: core::time::Duration) {
        if let Some(open) = self.open.as_mut() {
            open.work += duration;
        }
    }

    /// The trip obtained its artifact by `outcome`. `stored` is whether the
    /// store took it, as [`store_compiled`](super::store_compiled) answers:
    /// a trip whose artifact the store did not take — read from it, or with
    /// no store to take it — changed nothing.
    pub fn close(self, outcome: CompilationOutcome, stored: bool) {
        let Some(open) = self.open else {
            return;
        };
        // The span still says whether the session the trip started in is
        // the one recording: a record for a session that is gone is dropped.
        if open.span.elapsed().is_none() {
            return;
        }
        let record = CompilationRecord {
            kernel: open.kernel.into(),
            key: open.key,
            ir: open.ir,
            outcome,
            work: open.work,
            source: open.source,
        };
        open.span.close(effect(stored), &record);
    }
}

/// Whether a recording keeps code: it is open, at [`RecordLevel::Full`].
fn keeps_code_of(open: Option<&OpenRecording>) -> bool {
    open.is_some() && keeps_code()
}

/// Whether a record keeps the kernel's code, its IR and its source: code is
/// the heaviest thing a record can carry.
fn keeps_code() -> bool {
    cubecl_environment::records::level() == RecordLevel::Full
}

/// An artifact the store took is the environment changing.
fn effect(stored: bool) -> RecordEffect {
    if stored {
        RecordEffect::Changed
    } else {
        RecordEffect::Observed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_closed_recording_keeps_no_source() {
        assert!(!keeps_code_of(None));
    }
}
