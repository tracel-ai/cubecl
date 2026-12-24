//! How a thread waits at either end of a channel: it spins, then yields, then sleeps.

use core::{
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

/// Set by [`ChannelThreads::sleep_when_idle`]; read only by threads that found nothing to do.
static SLEEPS_WHEN_IDLE: AtomicBool = AtomicBool::new(false);
/// Spins of a thread that sleeps when idle, on either end of a channel.
const SPIN_BUDGET_SLEEPING: u32 = 64;
/// The park of a server that sleeps when idle; a full buffer still wakes it at once.
const PARK_STEP_SLEEPING: Duration = Duration::from_millis(1);

/// The threads at both ends of every device channel of this process.
pub struct ChannelThreads;

impl ChannelThreads {
    /// Makes every channel of this process sleep instead of spinning while it waits.
    pub fn sleep_when_idle() {
        SLEEPS_WHEN_IDLE.store(true, Ordering::Relaxed);
    }
}

/// What a waiting thread does on one round that found nothing to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdleStep {
    Spin,
    Yield,
    Sleep,
}

impl IdleStep {
    /// The step after `idle_count` idle rounds, for a thread that spins `spin_count` times and
    /// yields `yield_count` times unless the process asked its channels to sleep.
    pub fn after(idle_count: u32, spin_count: u32, yield_count: u32) -> Self {
        let (spin_end, yield_end) = match SLEEPS_WHEN_IDLE.load(Ordering::Relaxed) {
            true => (SPIN_BUDGET_SLEEPING, SPIN_BUDGET_SLEEPING),
            false => (spin_count, spin_count + yield_count),
        };
        match (idle_count < spin_end, idle_count < yield_end) {
            (true, _) => Self::Spin,
            (false, true) => Self::Yield,
            (false, false) => Self::Sleep,
        }
    }

    /// How long a server that sleeps parks, `spinning_park` unless the process asked its
    /// channels to sleep.
    pub fn park_timeout(spinning_park: Duration) -> Duration {
        match SLEEPS_WHEN_IDLE.load(Ordering::Relaxed) {
            true => PARK_STEP_SLEEPING,
            false => spinning_park,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thread_not_asked_to_sleep_spins_and_yields_its_whole_budget() {
        let steps = [0, 7, 8, 9, 10].map(|idle_count| IdleStep::after(idle_count, 8, 2));

        assert_eq!(
            steps,
            [
                IdleStep::Spin,
                IdleStep::Spin,
                IdleStep::Yield,
                IdleStep::Yield,
                IdleStep::Sleep
            ]
        );
    }
}
