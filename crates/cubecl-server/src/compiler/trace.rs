//! Crate-private compilation trace and register-spill refusal policy data types.

use alloc::string::String;
use core::time::Duration;

use super::CompilationOutcome;

/// Per-kernel compilation trace captured by the compiling worker and merged into the device
/// thread's [`CompilationRecording`](super::CompilationRecording).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompilationTrace {
    /// Textual IR captured when full recording is active.
    pub ir: Option<String>,
    /// Backend source text captured when full recording is active.
    pub source: Option<String>,
    /// CPU work time spent compiling and preparing this kernel, excluding queue and peer wait.
    pub work: Duration,
    /// How the artifact was obtained.
    pub outcome: CompilationOutcome,
}

impl CompilationTrace {
    /// Empty trace for a cache or peer hit that performed no local compilation work.
    pub fn loaded() -> Self {
        Self {
            ir: None,
            source: None,
            work: Duration::ZERO,
            outcome: CompilationOutcome::Loaded,
        }
    }
}

/// Which launches an artifact whose compiler reported a register spill is refused to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpillRefusal {
    /// Refuses spilling artifacts on every launch before device loading.
    pub everywhere: bool,
    /// Refuses spilling artifacts on autotune race warmups after loading and storing once.
    pub in_races: bool,
}

impl SpillRefusal {
    /// Whether any launch may refuse an artifact that spills registers.
    pub fn refuses_any(self) -> bool {
        self.everywhere || self.in_races
    }
}
