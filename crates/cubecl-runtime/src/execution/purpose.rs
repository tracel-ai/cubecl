//! What a launch is issued for: the work itself, or an autotune race measuring
//! or gathering candidates. Decided where the launch is issued and carried to
//! the thread that loads its kernel by its [`IssuedLaunch`].
//!
//! A kernel the work launched is one a later run of that work launches again,
//! whatever shape it was launched for; a kernel only a race launched is a
//! candidate the work may never pick. That is what keeps an environment's
//! prune from removing anything the work needs: the server records each
//! kernel the work launches, and nothing a race launches.

use super::{IssuedLaunch, with_value};

/// What a launch is issued for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchPurpose {
    /// The work: a call of an operation, its tuned pick included.
    Work,
    /// An autotune race: a candidate run to be measured, or to gather its
    /// kernels before it is.
    Race,
    /// An autotune race run while its sampler holds the device to itself, so
    /// no launch but the race's loads a kernel meanwhile: the only purpose a
    /// server may refuse a kernel for by default, as one that spills registers
    /// (see
    /// [`refuse_register_spills_in_races`](crate::config::compilation::CompilationConfig::refuse_register_spills_in_races)).
    ExclusiveRace,
    /// The work, run by a candidate of a tune that has not decided its pick
    /// yet — its kernels only gathered, or its measurement still pending. The
    /// work's as far as what it launched goes, but a kernel of it that fails
    /// is the tune's to drop when it measures, not a failure of the work.
    Provisional,
}

impl LaunchPurpose {
    /// Whether a kernel launched for it is one a later run of the work
    /// launches again: the work's, or a candidate run in place of a pick not
    /// decided yet.
    pub fn is_works(self) -> bool {
        match self {
            Self::Work | Self::Provisional => true,
            Self::Race | Self::ExclusiveRace => false,
        }
    }

    /// Whether it is an autotune race's, shared or exclusive: a launch whose
    /// result only its race reads.
    pub fn is_race(self) -> bool {
        matches!(self, Self::Race | Self::ExclusiveRace)
    }

    /// The purpose of a kernel two launches asked for, one issued for
    /// `self` and one for `other`: the work's when either was, provisional
    /// when either was otherwise, a shared race's when either was otherwise,
    /// and an exclusive race's only when both were.
    pub fn joined(self, other: Self) -> Self {
        match (self, other) {
            (Self::Work, _) | (_, Self::Work) => Self::Work,
            (Self::Provisional, _) | (_, Self::Provisional) => Self::Provisional,
            (Self::Race, _) | (_, Self::Race) => Self::Race,
            (Self::ExclusiveRace, Self::ExclusiveRace) => Self::ExclusiveRace,
        }
    }

    /// The purpose of the launch whose kernel this thread is loading. A kernel
    /// loaded outside a launch counts as the work's: keeping a kernel a race
    /// launched costs space, losing one the work launches costs a compile.
    pub fn running() -> Self {
        IssuedLaunch::running_purpose().unwrap_or(Self::Work)
    }
}

impl LaunchPurpose {
    /// The purpose of a launch issued on this thread now: a race inside
    /// [`race`], provisional inside [`run_provisionally`], the work otherwise.
    pub(crate) fn issued() -> Self {
        issuing::get().unwrap_or(Self::Work)
    }

    /// The purpose of a race issued on this thread now: an exclusive race
    /// inside [`hold_for_races`] and outside [`share_races`], a race
    /// otherwise.
    fn raced() -> Self {
        match holding::get() {
            true => Self::ExclusiveRace,
            false => Self::Race,
        }
    }

    /// The purpose of a launch issued inside a run for `inner` opened while
    /// `self` was in force: a race's anywhere inside a race, an exclusive
    /// one's when either is, provisional anywhere inside a provisional run
    /// otherwise.
    fn nested(self, inner: Self) -> Self {
        match (self, inner) {
            (Self::ExclusiveRace, _) | (_, Self::ExclusiveRace) => Self::ExclusiveRace,
            (Self::Race, _) | (_, Self::Race) => Self::Race,
            (Self::Provisional, _) | (_, Self::Provisional) => Self::Provisional,
            (Self::Work, Self::Work) => Self::Work,
        }
    }
}

/// Runs `candidate`, a race's run of one candidate: the launches it issues
/// on this thread are issued for the race. The thread is the one that
/// issues them, the device's own when the race runs there.
pub fn race<R>(candidate: impl FnOnce() -> R) -> R {
    issue_for(LaunchPurpose::raced(), candidate)
}

/// Runs `task`, run while a race's sampler holds the device to itself: the
/// races it runs on this thread issue their launches as
/// [exclusive races](LaunchPurpose::ExclusiveRace). The thread is the one the
/// hold runs on, the device's own when the device runs work on a thread of
/// its own.
pub fn hold_for_races<R>(task: impl FnOnce() -> R) -> R {
    with_value(holding::replace, true, task)
}

/// Runs `task`, whose races judge their kernels as the work would load them
/// even while a race's sampler holds the device: the races it runs on this
/// thread issue their launches as shared [races](LaunchPurpose::Race), those
/// of a tune nested in an exclusive race's candidate included.
pub fn share_races<R>(task: impl FnOnce() -> R) -> R {
    with_value(holding::replace, false, || run_decided(task))
}

/// Runs `task`, a tune's run of its winner for a call, or of a candidate it
/// runs as the work before it decided one: inside an exclusive race its
/// launches are issued as a shared [race](LaunchPurpose::Race)'s, and as
/// before otherwise. A race whose candidate nests that tune then measures
/// the kernel the work would run, spills included, rather than refuse it.
pub fn run_decided<R>(task: impl FnOnce() -> R) -> R {
    match LaunchPurpose::issued() {
        LaunchPurpose::ExclusiveRace => with_value(issuing::replace, LaunchPurpose::Race, task),
        _ => task(),
    }
}

/// Runs `candidate`, a candidate of a tune not decided yet run as the
/// work: the launches it issues on this thread are
/// [provisional](LaunchPurpose::Provisional), unless a race inside it issues them.
pub fn run_provisionally<R>(candidate: impl FnOnce() -> R) -> R {
    issue_for(LaunchPurpose::Provisional, candidate)
}

/// Runs `candidate` with the launches it issues on this thread issued for
/// `purpose`, nested in the purpose in force.
fn issue_for<R>(purpose: LaunchPurpose, candidate: impl FnOnce() -> R) -> R {
    with_value(
        issuing::replace,
        LaunchPurpose::issued().nested(purpose),
        candidate,
    )
}

/// The purpose of the launches this thread issues now, inside a race or a
/// provisional run.
#[cfg(feature = "std")]
mod issuing {
    use super::LaunchPurpose;
    use core::cell::Cell;

    std::thread_local! {
        static ISSUING: Cell<Option<LaunchPurpose>> = const { Cell::new(None) };
    }

    pub fn replace(purpose: Option<LaunchPurpose>) -> Option<LaunchPurpose> {
        ISSUING.with(|issuing| issuing.replace(purpose))
    }

    pub fn get() -> Option<LaunchPurpose> {
        ISSUING.with(Cell::get)
    }
}

/// Whether this thread runs inside [`hold_for_races`], and not inside a
/// [`share_races`] opened in it.
#[cfg(feature = "std")]
mod holding {
    use core::cell::Cell;

    std::thread_local! {
        static HOLDING: Cell<bool> = const { Cell::new(false) };
    }

    /// Sets the flag to `holding`, cleared for `None`, and returns what it was.
    pub fn replace(holding: Option<bool>) -> Option<bool> {
        Some(HOLDING.with(|cell| cell.replace(holding.unwrap_or(false))))
    }

    pub fn get() -> bool {
        HOLDING.with(Cell::get)
    }
}

/// Without std no launch is a race's, as [`issuing`] says: nothing is held
/// for one either.
#[cfg(not(feature = "std"))]
mod holding {
    pub fn replace(_holding: Option<bool>) -> Option<bool> {
        None
    }

    pub fn get() -> bool {
        false
    }
}

/// Without std nothing records a work launch, so nothing tells a race's
/// launch from the work's: every launch is the work's, and a launch pays
/// nothing to say so.
#[cfg(not(feature = "std"))]
mod issuing {
    use super::LaunchPurpose;

    pub fn replace(_purpose: Option<LaunchPurpose>) -> Option<LaunchPurpose> {
        None
    }

    pub fn get() -> Option<LaunchPurpose> {
        None
    }
}

// Without std every launch is the work's: there is nothing to tell apart.
#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn a_launch_is_the_works_outside_a_race() {
        assert_eq!(LaunchPurpose::issued(), LaunchPurpose::Work);
    }

    #[test]
    fn a_launch_issued_by_a_race_is_the_races() {
        assert_eq!(race(LaunchPurpose::issued), LaunchPurpose::Race);
    }

    #[test]
    fn a_launch_issued_by_a_provisional_run_is_provisional() {
        assert_eq!(
            run_provisionally(LaunchPurpose::issued),
            LaunchPurpose::Provisional
        );
    }

    #[test]
    fn a_race_inside_a_provisional_run_is_still_a_race() {
        let nested = run_provisionally(|| race(LaunchPurpose::issued));
        assert_eq!(nested, LaunchPurpose::Race);
    }

    #[test]
    fn a_provisional_run_inside_a_race_is_still_a_race() {
        let nested = race(|| run_provisionally(LaunchPurpose::issued));
        assert_eq!(nested, LaunchPurpose::Race);
    }

    #[test]
    fn a_race_inside_a_hold_is_an_exclusive_race() {
        let held = hold_for_races(|| race(LaunchPurpose::issued));
        assert_eq!(held, LaunchPurpose::ExclusiveRace);
    }

    #[test]
    fn a_launch_inside_a_hold_outside_a_race_is_the_works() {
        assert_eq!(hold_for_races(LaunchPurpose::issued), LaunchPurpose::Work);
    }

    #[test]
    fn a_race_after_a_hold_is_not_exclusive() {
        hold_for_races(|| ());
        assert_eq!(race(LaunchPurpose::issued), LaunchPurpose::Race);
    }

    #[test]
    fn a_kernel_a_shared_and_an_exclusive_race_asked_for_is_a_shared_races() {
        assert_eq!(
            LaunchPurpose::ExclusiveRace.joined(LaunchPurpose::Race),
            LaunchPurpose::Race
        );
    }

    #[test]
    fn a_kernel_only_exclusive_races_asked_for_is_an_exclusive_races() {
        assert_eq!(
            LaunchPurpose::ExclusiveRace.joined(LaunchPurpose::ExclusiveRace),
            LaunchPurpose::ExclusiveRace
        );
    }

    #[test]
    fn a_provisional_run_inside_an_exclusive_race_is_still_exclusive() {
        let nested = hold_for_races(|| race(|| run_provisionally(LaunchPurpose::issued)));
        assert_eq!(nested, LaunchPurpose::ExclusiveRace);
    }

    /// A tune nested in an exclusive race's candidate runs its winner as the
    /// work would, so the outer race measures it rather than refuse it.
    #[test]
    fn a_decided_run_inside_an_exclusive_race_is_a_shared_race() {
        let decided = hold_for_races(|| race(|| run_decided(LaunchPurpose::issued)));
        assert_eq!(decided, LaunchPurpose::Race);
    }

    #[test]
    fn a_decided_run_outside_a_race_is_the_works() {
        assert_eq!(run_decided(LaunchPurpose::issued), LaunchPurpose::Work);
    }

    #[test]
    fn a_decided_run_inside_a_shared_race_is_a_race() {
        assert_eq!(
            race(|| run_decided(LaunchPurpose::issued)),
            LaunchPurpose::Race
        );
    }

    #[test]
    fn a_race_inside_a_hold_shared_again_is_a_shared_race() {
        let shared = hold_for_races(|| share_races(|| race(LaunchPurpose::issued)));
        assert_eq!(shared, LaunchPurpose::Race);
    }

    /// A tune nested in an exclusive race's candidate that shares its own
    /// races measures them as shared races, not as the outer race's.
    #[test]
    fn a_race_shared_inside_an_exclusive_race_is_a_shared_race() {
        let shared = hold_for_races(|| race(|| share_races(|| race(LaunchPurpose::issued))));
        assert_eq!(shared, LaunchPurpose::Race);
    }

    #[test]
    fn a_race_after_sharing_inside_a_hold_is_exclusive_again() {
        let after = hold_for_races(|| {
            share_races(|| ());
            race(LaunchPurpose::issued)
        });
        assert_eq!(after, LaunchPurpose::ExclusiveRace);
    }

    #[test]
    fn a_provisional_launch_is_the_works() {
        assert!(LaunchPurpose::Provisional.is_works());
    }

    #[test]
    fn a_race_launch_is_not_the_works() {
        assert!(!LaunchPurpose::Race.is_works());
    }

    #[test]
    fn a_kernel_two_launches_asked_for_is_the_works_when_either_was() {
        assert_eq!(
            LaunchPurpose::Race.joined(LaunchPurpose::Work),
            LaunchPurpose::Work
        );
    }

    #[test]
    fn a_kernel_two_races_asked_for_is_a_races() {
        assert_eq!(
            LaunchPurpose::Race.joined(LaunchPurpose::Race),
            LaunchPurpose::Race
        );
    }

    #[test]
    fn a_kernel_loaded_outside_a_launch_is_the_works() {
        assert_eq!(LaunchPurpose::running(), LaunchPurpose::Work);
    }
}
