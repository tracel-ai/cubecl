use crate::config::{CubeClRuntimeConfig, RuntimeConfig};

/// Suppresses live throughput probes on the calling thread until it drops, so cached values still
/// answer while uncached keys skip probing.
///
/// # Assumptions
///
/// - A suppression drops on the thread that opened it.
/// - Without `std`, there are no threads to be local to: the depth is one for the whole process.
///
/// # Guarantees
///
/// - While a suppression is open on a thread, [`probes_disabled`](Self::probes_disabled) answers
///   `true` on that thread.
pub struct ProbeSuppression {
    _private: (),
}

impl ProbeSuppression {
    /// A suppression open on this thread until it drops.
    pub fn open() -> Self {
        depth::enter();
        Self { _private: () }
    }

    /// Whether live throughput probes are disabled by configuration or suppressed on this thread.
    pub fn probes_disabled() -> bool {
        probes_disabled()
    }
}

impl Drop for ProbeSuppression {
    fn drop(&mut self) {
        depth::leave();
    }
}

fn probes_disabled() -> bool {
    CubeClRuntimeConfig::get().throughput.disable_probes || depth::get() > 0
}

/// How many suppressions are open on this thread.
#[cfg(feature = "std")]
mod depth {
    std::thread_local! {
        static DEPTH: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    }

    pub fn get() -> usize {
        DEPTH.with(core::cell::Cell::get)
    }

    pub fn enter() {
        DEPTH.with(|depth| depth.set(depth.get() + 1));
    }

    pub fn leave() {
        DEPTH.with(|depth| depth.set(depth.get() - 1));
    }
}

/// How many suppressions are open: with no threads to be local to, one depth for the process.
#[cfg(not(feature = "std"))]
mod depth {
    use cubecl_environment::sync::{AtomicUsize, Ordering};

    static DEPTH: AtomicUsize = AtomicUsize::new(0);

    pub fn get() -> usize {
        DEPTH.load(Ordering::Relaxed)
    }

    pub fn enter() {
        DEPTH.fetch_add(1, Ordering::Relaxed);
    }

    pub fn leave() {
        DEPTH.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probes_are_not_suppressed_by_default() {
        assert_eq!(depth::get(), 0);
    }

    #[test]
    fn an_open_suppression_disables_probes_until_dropped() {
        let suppression = ProbeSuppression::open();

        assert_eq!(depth::get(), 1);
        assert!(ProbeSuppression::probes_disabled());
        drop(suppression);
        assert_eq!(depth::get(), 0);
    }

    #[test]
    fn a_nested_suppression_leaves_the_outer_one_open() {
        let outer = ProbeSuppression::open();
        drop(ProbeSuppression::open());
        let still = depth::get();
        drop(outer);

        assert_eq!(still, 1);
        assert_eq!(depth::get(), 0);
    }
}
