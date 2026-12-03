//! What the process does with the work it is asked to run, and what that
//! work triggered.
//!
//! Two levels decide what a launch does. The [`ProcessMode`] is the whole
//! process's, on every device: it is where the state it governs lives — each
//! server's compile queue, the tune cache keyed by tune key, measurements
//! any other work on a device would skew, pages shared across streams. A
//! stream only knows whether its launches run, its [`StreamMode`]: the process mode
//! sets every stream's default, and a measurement — autotune's candidates, a
//! throughput probe — switches the stream it measures on to
//! [`StreamMode::Execute`] while it measures. The stream never knows why.
//!
//! Under [`ProcessMode::CompileOnly`] launches and tunes only queue their
//! kernels, so a pass gathers what a workload and its tuning reach; nothing compiles until a later launch loads
//! a kernel — the first of a [`CompileAndAutotune`](ProcessMode::CompileAndAutotune)
//! pass, or the first tune before it measures — which compiles the whole
//! queue in one batch. Under `CompileAndAutotune` every launch compiles its
//! kernel and is discarded, except those a tune gathers, which queue to compile
//! together, and the tunes measure. A workload then pays for
//! compilation and tuning without paying for the work that provoked them,
//! which is what makes producing a shippable environment affordable.
//!
//! A [`ProcessModeOverride`] counts what it triggers into a
//! [`StatisticsCollector`], which a [`StatisticsReader`] reads from any
//! thread: the kernels obtained and the tunes measured, counted to it by the
//! code doing the work, on every device.
//!
//! **Buffers are left as they were** under either process mode that discards
//! launches, so anything read back is meaningless. It only suits a pass
//! driven by the *shapes* it produces, which is what keys the caches, and
//! never one that branches on a computed value.
//!
//! The verdict is resolved where the launch is issued, on the stream it goes
//! out on, and handed to the server as a [`LaunchMode`].

mod base;
mod collector;
mod countable;
mod counter;
mod issued;
mod open_mode;
mod process_mode;
mod process_mode_setter;
mod purpose;
mod reader;
mod recorder;
mod registration;
mod scoped;
mod settled;
mod statistics;
mod stream_mode;
mod stream_mode_setter;

pub use base::LaunchMode;
pub use collector::StatisticsCollector;
pub use countable::{KernelHandling, KernelOutcome};
pub use issued::IssuedLaunch;
pub use process_mode::{ProcessMode, ProcessModeOverride};
pub use purpose::LaunchPurpose;
pub use reader::StatisticsReader;
pub use recorder::StatisticsRecorder;
pub use registration::{KernelRegistration, Registration};
pub use settled::SettledKernel;
pub use statistics::{
    AutotuneStatistics, CompilationStatistics, ExecutionStatistics, WorkCompilationFailure,
};
pub use stream_mode::{StreamMode, StreamModeOverride};

pub(crate) use countable::TuneOutcome;
// Only a persisted pick names it.
#[cfg_attr(not(persistence), allow(unused_imports))]
pub(crate) use countable::TuneHandling;
#[cfg(feature = "autotune-checks")]
pub(crate) use purpose::share_races;
pub(crate) use purpose::{hold_for_races, race, run_decided, run_provisionally};
pub(crate) use registration::TuneRegistration;
pub(crate) use stream_mode::ServiceStream;
pub(crate) use stream_mode_setter::STREAM_MODES;

use countable::{Countable, CountedWork};
use counter::StatisticsCounter;
use open_mode::OPEN_MODE;
use process_mode_setter::PROCESS_MODES;
use scoped::with_value;
use settled::Settled;
