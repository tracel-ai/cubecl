use crate::config::{CubeClRuntimeConfig, RuntimeConfig};
use core::marker::PhantomData;

/// Suppresses live throughput probes on the calling thread until it drops, so cached values still
/// answer while uncached keys skip probing. Without `std`, where there are no threads to be local
/// to, suppression is process-wide.
///
/// # Guarantees
///
/// - While a suppression is open on a thread, [`probes_disabled`](Self::probes_disabled) answers
///   `true` on that thread.
pub struct ProbeSuppression {
    _not_send: PhantomData<*const ()>,
}

impl ProbeSuppression {
    /// A suppression open on this thread until it drops.
    pub fn open() -> Self {
        enter_depth();
        Self {
            _not_send: PhantomData,
        }
    }

    /// Whether live throughput probes are disabled by configuration or suppressed on this thread.
    pub fn probes_disabled() -> bool {
        probes_disabled()
    }
}

impl Drop for ProbeSuppression {
    fn drop(&mut self) {
        leave_depth();
    }
}

fn probes_disabled() -> bool {
    CubeClRuntimeConfig::get().throughput.disable_probes || current_depth() > 0
}

#[cfg(feature = "std")]
std::thread_local! {
    static DEPTH: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[cfg(feature = "std")]
fn current_depth() -> usize {
    DEPTH.with(core::cell::Cell::get)
}

#[cfg(feature = "std")]
fn enter_depth() {
    DEPTH.with(|depth| {
        let next = depth
            .get()
            .checked_add(1)
            .expect("probe suppression depth should not overflow");
        depth.set(next);
    });
}

#[cfg(feature = "std")]
fn leave_depth() {
    DEPTH.with(|depth| {
        let next = depth
            .get()
            .checked_sub(1)
            .expect("probe suppression depth should not underflow");
        depth.set(next);
    });
}

#[cfg(not(feature = "std"))]
static DEPTH: cubecl_environment::sync::AtomicUsize = cubecl_environment::sync::AtomicUsize::new(0);

#[cfg(not(feature = "std"))]
fn current_depth() -> usize {
    DEPTH.load(cubecl_environment::sync::Ordering::Relaxed)
}

#[cfg(not(feature = "std"))]
fn enter_depth() {
    DEPTH
        .fetch_add(1, cubecl_environment::sync::Ordering::Relaxed)
        .checked_add(1)
        .expect("probe suppression depth should not overflow");
}

#[cfg(not(feature = "std"))]
fn leave_depth() {
    DEPTH
        .fetch_sub(1, cubecl_environment::sync::Ordering::Relaxed)
        .checked_sub(1)
        .expect("probe suppression depth should not underflow");
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn probes_are_not_suppressed_by_default() {
        assert_eq!(current_depth(), 0);
    }

    #[test]
    fn an_open_suppression_disables_probes_until_dropped() {
        let suppression = ProbeSuppression::open();

        assert_eq!(current_depth(), 1);
        assert!(ProbeSuppression::probes_disabled());
        drop(suppression);
        assert_eq!(current_depth(), 0);
    }

    #[test]
    fn a_nested_suppression_leaves_the_outer_one_open() {
        let outer = ProbeSuppression::open();
        drop(ProbeSuppression::open());
        let still = current_depth();
        drop(outer);

        assert_eq!(still, 1);
        assert_eq!(current_depth(), 0);
    }
}
