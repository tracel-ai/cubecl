//! One scope around a unit of device work.
//!
//! Without the scope, every backend keeps the same bookkeeping by hand:
//! decide whether an input can be trusted, gather what the work writes, claim
//! it on every failure path, release it on the success path, and hope no
//! early return forgot. The scope makes forgetting loud instead of silent.
//!
//! A scope is opened one of two ways and the choice is made once, in the
//! constructor, which is why the two can never interleave:
//!
//! - a launch whose inputs all read cleanly, or work that reads nothing it
//!   must trust, **enters**: the write set is claimed by a provisional
//!   failure, and leaving either releases it or swaps the real error in;
//! - a launch whose input carries a failure **skips**: the write set is
//!   pointed at that same failure instead, so a read downstream names the
//!   original cause rather than a new one, and the body never runs.
//!
//! Entering on a skip would be wrong rather than merely wasteful: the
//! provisional would be minted, overwritten by the propagated failure, and
//! never pruned, because the exit that prunes it is on the path that does not
//! run.
//!
//! The body is a closure and the scope is not a guard value, because a guard
//! enforces nothing here: `#[must_use]` says nothing about a bound value on a
//! path that returns early, and a `Drop` implementation cannot reach the
//! failure store and must not assert during an unwind. A path that never
//! reaches the exit, a panic mid-launch above all, leaves the write set
//! claimed, which is exactly what a read of one of its buffers has to fail on.

use super::ScopedWriter;
use crate::id::KernelId;
use crate::memory_management::FailureId;
use crate::server::{BufferBinding, ServerError};
use crate::stream::TainterLender;
use alloc::vec::Vec;
use cubecl_environment::stream::StreamId;
use cubecl_runtime::execution::LaunchPurpose;

/// What a scope's work did.
#[derive(Debug)]
pub enum ScopedOutcome<R> {
    /// It ran, and its write set has a writer again.
    Executed(R),
    /// It did not run, because an input it needed carried this failure. Its
    /// write set carries that same failure now, so a read of one of those
    /// buffers names the original cause.
    Skipped(ServerError),
    /// It ran and failed. Its write set carries the error.
    Failed(ServerError),
}

impl<R> ScopedOutcome<R> {
    /// The result, when the work ran and succeeded.
    ///
    /// # Errors
    ///
    /// The error it failed with. A skip answers [`ServerError::Skipped`]: the
    /// failure its inputs carried is not the caller's to receive here; the
    /// claim on the write set is the report, and a read of one of those
    /// buffers names the root cause.
    pub fn into_result(self) -> Result<R, ServerError> {
        match self {
            ScopedOutcome::Executed(result) => Ok(result),
            ScopedOutcome::Failed(error) => Err(error),
            ScopedOutcome::Skipped(_) => Err(ServerError::Skipped),
        }
    }
}

/// Whether the scope claimed its write set for work about to run, or pointed
/// it at the failure that stopped the work happening at all.
enum Opened {
    /// Entered: the write set carries a provisional failure until the exit
    /// replaces or releases it. `None` when the set was empty, which claims
    /// and mints nothing.
    Entered {
        provisional: Option<FailureId>,
        written: Vec<BufferBinding>,
    },
    /// Skipped: the write set already carries the failure its inputs did, and
    /// nothing else is owed.
    Skipped(ServerError),
}

/// One scope around a unit of device work, which a scope either enters or skips, decided once
/// by its constructor.
///
/// # Assumptions
///
/// - The write set names every buffer the work writes.
///
/// # Guarantees
///
/// - From construction until [`execute`](Self::execute) settles it, every buffer of the write
///   set fails a read.
/// - A recording window on the scope's stream hears how the work ended: a clean exit records
///   the write set, a failure or a skip dooms the window.
/// - The write set goes back to the server's pool however the scope ends, a panic in the body
///   aside.
pub struct ExecuteScope<'a, S: ScopedWriter> {
    server: &'a mut S,
    /// The stream this work is for, which is what a failure has to name.
    stream: StreamId,
    opened: Opened,
}

impl<'a, S: ScopedWriter> ExecuteScope<'a, S> {
    /// A scope over work that writes `written` and reads nothing it has to
    /// trust: a host copy, a graph replay, a launch that never compiled. It
    /// always enters.
    pub fn over(server: &'a mut S, stream: StreamId, written: Vec<BufferBinding>) -> Self {
        let provisional = server.write_streams().lend_tainter().enter_write(&written);
        Self {
            server,
            stream,
            opened: Opened::Entered {
                provisional,
                written,
            },
        }
    }

    /// A scope over a launch of `kernel` on `stream`, reading `reads` and
    /// writing `written`.
    ///
    /// Skips when an input carries a failure: a buffer holding garbage can be
    /// read as a dynamic cube count or as gather indices, scattering into
    /// memory that carried no failure at all. The skipped launch's outputs take
    /// the failure that stopped it, so a read downstream fails on the root
    /// cause.
    pub fn launching<'b>(
        server: &'a mut S,
        kernel: KernelId,
        stream: StreamId,
        reads: impl Iterator<Item = &'b BufferBinding>,
        written: Vec<BufferBinding>,
    ) -> Self {
        let opened = open(server, kernel, stream, reads, written);
        Self {
            server,
            stream,
            opened,
        }
    }

    /// Run `body`, unless the scope skipped, and settle the write set: the
    /// claim is released when `body` succeeded and replaced by its error when
    /// it did not. `body` may return early anywhere.
    pub fn execute<R>(
        self,
        body: impl FnOnce(&mut S) -> Result<R, ServerError>,
    ) -> ScopedOutcome<R> {
        match self.opened {
            Opened::Entered {
                provisional,
                written,
            } => settle(self.server, self.stream, provisional, written, body),
            Opened::Skipped(error) => ScopedOutcome::Skipped(error),
        }
    }

    /// Settle `written` for work on `stream` that never started, failing with `error`: a read
    /// of one of its buffers fails on that error.
    ///
    /// A race's launch refused before it ran claims nothing: its destinations keep the claims
    /// they carried, and the race's next candidate writes them again. Claiming them would make
    /// every later candidate that reads one skip and report this refusal as its own. A
    /// measurement in flight and a recording window still hear of it.
    pub fn fail_writing(
        server: &'a mut S,
        stream: StreamId,
        written: Vec<BufferBinding>,
        error: ServerError,
    ) {
        if error.is_refusal() && LaunchPurpose::running().is_race() {
            return refuse_to_race(server, stream, written, &error);
        }
        let _ = Self::over(server, stream, written).execute(|_| Err::<(), _>(error));
    }
}

/// Enter a scope over `written`, or skip it when an input of `reads` carries a failure.
fn open<'b, S: ScopedWriter>(
    server: &mut S,
    kernel: KernelId,
    stream: StreamId,
    reads: impl Iterator<Item = &'b BufferBinding>,
    written: Vec<BufferBinding>,
) -> Opened {
    let tainter = server.write_streams().lend_tainter();
    let Some(found) = tainter.read_failure(reads) else {
        let provisional = tainter.enter_write(&written);
        return Opened::Entered {
            provisional,
            written,
        };
    };
    server.on_failure(stream, &found.error);
    doom_window(server, stream, &found.error);
    server
        .write_streams()
        .lend_tainter()
        .propagate(&found, kernel, written);
    Opened::Skipped(found.error)
}

/// Run `body` in an entered scope and settle its write set.
fn settle<S: ScopedWriter, R>(
    server: &mut S,
    stream: StreamId,
    provisional: Option<FailureId>,
    written: Vec<BufferBinding>,
    body: impl FnOnce(&mut S) -> Result<R, ServerError>,
) -> ScopedOutcome<R> {
    let result = body(server);
    // The window hears the exit before the claim settles: what the graph writes is what a
    // scope inside it wrote. Both are no-ops outside a window.
    match result.as_ref() {
        Ok(_) => record_in_window(server, stream, &written),
        Err(error) => doom_window(server, stream, error),
    }
    server
        .write_streams()
        .lend_tainter()
        .exit_write(provisional, written, result.as_ref().err());
    result.map_or_else(
        |error| {
            server.on_failure(stream, &error);
            ScopedOutcome::Failed(error)
        },
        ScopedOutcome::Executed,
    )
}

/// Hand a recording window on `stream` the write set of work that exited clean.
fn record_in_window<S: ScopedWriter>(server: &mut S, stream: StreamId, written: &[BufferBinding]) {
    if let Some(capture) = server.capturing(stream) {
        capture.record(written.iter().cloned());
    }
}

/// Doom a recording window on `stream`: work inside it failed with `error` or was skipped, so
/// the recording is missing an operation and must not seal.
fn doom_window<S: ScopedWriter>(server: &mut S, stream: StreamId, error: &ServerError) {
    if let Some(capture) = server.capturing(stream) {
        capture.fail(error.clone());
    }
}

/// Tell the measurement in flight on `stream` and its recording window that a race's launch was
/// refused with `error`, leave every buffer's claims as they were, and hand `written` back.
fn refuse_to_race<S: ScopedWriter>(
    server: &mut S,
    stream: StreamId,
    written: Vec<BufferBinding>,
    error: &ServerError,
) {
    doom_window(server, stream, error);
    server.on_failure(stream, error);
    server
        .write_streams()
        .lend_tainter()
        .return_write_set(written);
}

#[cfg(test)]
mod tests {
    use super::super::super::test_harness::{Harness, error, reason};
    use super::*;
    use crate::compiler::CompilationError;
    use crate::memory_management::MemoryConfiguration;
    use crate::server::LaunchError;
    use alloc::vec;
    use cubecl_runtime::execution::IssuedLaunch;

    fn harness() -> Harness {
        Harness::new(MemoryConfiguration::ExclusivePages, 7)
    }

    /// A buffer whose writer failed, which a launch reading it skips on.
    fn stale(harness: &mut Harness, cause: &str) -> BufferBinding {
        let binding = harness.alloc();
        harness.write(binding.clone(), Err(error(cause)));
        binding
    }

    #[test]
    fn a_scope_that_succeeds_releases_the_provisional_failure() {
        let mut harness = harness();
        let binding = harness.alloc();

        let result = ExecuteScope::over(
            &mut harness.device,
            StreamId::current(),
            vec![binding.clone()],
        )
        .execute(|_| Ok::<(), ServerError>(()));

        assert!(matches!(result, ScopedOutcome::Executed(())));
        assert!(harness.graph().is_empty(), "success leaves no failure");
        harness
            .read(&binding)
            .expect("a buffer whose writer succeeded should read");
    }

    #[test]
    fn a_scope_that_fails_names_the_real_error() {
        let mut harness = harness();
        let binding = harness.alloc();

        let result = ExecuteScope::over(
            &mut harness.device,
            StreamId::current(),
            vec![binding.clone()],
        )
        .execute(|_| Err::<(), ServerError>(error("the real failure")));

        assert!(matches!(result, ScopedOutcome::Failed(_)));
        let read = reason(
            &harness
                .read(&binding)
                .expect_err("a buffer whose writer failed should not read"),
        );
        assert!(read.contains("the real failure"), "got: {read}");
    }

    /// A body that panics never reaches the exit, and the write set is left carrying the
    /// failure the scope entered with.
    #[test]
    fn a_mid_launch_panic_leaves_the_write_set_tainted() {
        let mut harness = harness();
        let binding = harness.alloc();

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ExecuteScope::over(
                &mut harness.device,
                StreamId::current(),
                vec![binding.clone()],
            )
            .execute(|_| -> Result<(), ServerError> {
                panic!("mid-launch, before anything could report")
            });
        }));
        assert!(panicked.is_err(), "the panic propagates");

        let read = reason(
            &harness
                .read(&binding)
                .expect_err("the write set should be tainted after a mid-launch panic"),
        );
        assert!(read.contains("torn down"), "got: {read}");
    }

    /// A skipped scope points its write set at the failure its input carried, and never mints
    /// one of its own.
    #[test]
    fn a_skipped_scope_claims_the_failure_its_input_carried_and_mints_none() {
        let mut harness = harness();
        let input = stale(&mut harness, "the launch that left these bytes");
        let output = harness.alloc();
        let carried = harness.graph().len();

        let outcome = ExecuteScope::launching(
            &mut harness.device,
            KernelId::new::<()>(),
            StreamId::current(),
            [&input].into_iter(),
            vec![output.clone()],
        )
        .execute(|_| -> Result<(), ServerError> {
            unreachable!("a skipped scope should not run its body")
        });

        assert!(matches!(outcome, ScopedOutcome::Skipped(_)));
        assert_eq!(harness.graph().len(), carried, "a skip mints no failure");
        let read = reason(
            &harness
                .read(&output)
                .expect_err("a skipped launch's output should not read"),
        );
        assert!(
            read.contains("the launch that left these bytes"),
            "got: {read}"
        );
    }

    /// A skip hands the pooled write set back, so a loop that skips on every iteration
    /// allocates nothing.
    #[test]
    fn a_skip_returns_the_pooled_write_set() {
        let mut harness = harness();
        let input = stale(&mut harness, "the launch that left these bytes");
        let output = harness.alloc();
        let mut primed = harness.device.write_set();
        primed.push(output.clone());
        let pooled = primed.as_ptr();
        ExecuteScope::over(&mut harness.device, StreamId::current(), primed)
            .execute(|_| Ok::<(), ServerError>(()));

        let mut skipping = harness.device.write_set();
        assert_eq!(skipping.as_ptr(), pooled, "the clean exit returned the set");
        skipping.push(output);
        ExecuteScope::launching(
            &mut harness.device,
            KernelId::new::<()>(),
            StreamId::current(),
            [&input].into_iter(),
            skipping,
        )
        .execute(|_| -> Result<(), ServerError> {
            unreachable!("a skipped scope should not run its body")
        });

        let returned = harness.device.write_set();
        assert_eq!(
            returned.as_ptr(),
            pooled,
            "the skip should hand the write set back"
        );
    }

    /// A race's launch refused before it ran leaves its destinations' claims as they were,
    /// and hands its write set back.
    #[test]
    fn a_refused_race_launch_claims_nothing_and_returns_the_write_set() {
        let mut harness = harness();
        let output = harness.alloc();
        let mut primed = harness.device.write_set();
        primed.push(output.clone());
        let pooled = primed.as_ptr();
        ExecuteScope::over(&mut harness.device, StreamId::current(), primed)
            .execute(|_| Ok::<(), ServerError>(()));

        let mut refused = harness.device.write_set();
        refused.push(output.clone());
        let refusal =
            ServerError::Launch(LaunchError::CompilationError(CompilationError::Generic {
                reason: "refused".into(),
                backtrace: Default::default(),
            }));
        IssuedLaunch::new(LaunchPurpose::Race).run(|| {
            ExecuteScope::fail_writing(&mut harness.device, StreamId::current(), refused, refusal)
        });

        harness
            .read(&output)
            .expect("a refused race launch should claim nothing");
        let returned = harness.device.write_set();
        assert_eq!(
            returned.as_ptr(),
            pooled,
            "the refusal should hand the write set back"
        );
    }

    #[test]
    fn work_that_never_started_claims_its_write_set() {
        let mut harness = harness();
        let output = harness.alloc();

        ExecuteScope::fail_writing(
            &mut harness.device,
            StreamId::current(),
            vec![output.clone()],
            error("never started"),
        );

        let read = reason(
            &harness
                .read(&output)
                .expect_err("an output nothing wrote should not read"),
        );
        assert!(read.contains("never started"), "got: {read}");
    }

    #[test]
    fn a_failed_scope_dooms_the_recording_window() {
        let mut harness = harness();
        let binding = harness.alloc();
        harness.device.capture.prepare(StreamId::current()).unwrap();
        harness.device.capture.begin().unwrap();

        harness.write(binding, Err(error("failed mid-window")));

        harness.device.capture.end(StreamId::current()).unwrap();
        let doomed = harness
            .device
            .capture
            .take_failure()
            .expect("a failure inside the window should doom the recording");
        assert!(
            reason(&doomed).contains("failed mid-window"),
            "got: {doomed}"
        );
    }

    #[test]
    fn a_skipped_scope_dooms_the_recording_window() {
        let mut harness = harness();
        let input = stale(&mut harness, "the writer that never wrote");
        let output = harness.alloc();
        harness.device.capture.prepare(StreamId::current()).unwrap();
        harness.device.capture.begin().unwrap();

        let outcome = ExecuteScope::launching(
            &mut harness.device,
            KernelId::new::<()>(),
            StreamId::current(),
            [&input].into_iter(),
            vec![output],
        )
        .execute(|_| -> Result<(), ServerError> {
            unreachable!("a skipped scope should not run its body")
        });

        assert!(matches!(outcome, ScopedOutcome::Skipped(_)));
        harness.device.capture.end(StreamId::current()).unwrap();
        assert!(
            harness.device.capture.take_failure().is_some(),
            "a skip inside the window should doom the recording"
        );
    }

    /// A clean scope hands the window its write set; a failed one records nothing, since the
    /// graph will not contain its work.
    #[test]
    fn a_clean_scope_hands_the_window_its_write_set() {
        let mut harness = harness();
        let recorded = harness.alloc();
        let failed = harness.alloc();
        harness.device.capture.prepare(StreamId::current()).unwrap();
        harness.device.capture.begin().unwrap();

        harness.write(recorded.clone(), Ok(()));
        harness.write(failed, Err(error("enqueued nothing")));

        harness.device.capture.end(StreamId::current()).unwrap();
        let written = harness.device.capture.take_recorded();
        assert_eq!(written.len(), 1, "the window holds what clean scopes wrote");
        assert_eq!(written[0].claim_key(), recorded.claim_key());
    }

    #[test]
    fn a_scope_outside_a_window_neither_dooms_nor_records() {
        let mut harness = harness();
        let binding = harness.alloc();

        harness.write(binding.clone(), Ok(()));
        harness.write(binding, Err(error("no window to doom")));

        assert!(harness.device.capture.take_failure().is_none());
        assert!(harness.device.capture.take_recorded().is_empty());
    }
}
