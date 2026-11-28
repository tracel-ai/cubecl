//! How many threads a batch of kernels compiles on: no more than the cores it may use, the
//! kernels it has to compile, and the compiles the host memory beyond a reserve can hold.

use alloc::format;
use alloc::string::String;
use core::num::NonZeroU64;

/// What decides how many threads one batch compiles on.
#[derive(Clone, Copy, Debug)]
pub struct CompileBudget {
    /// The configured parallelism.
    pub thread_count: usize,
    /// The kernels the batch lowers and finalizes.
    pub kernel_count: usize,
    /// The host memory available when the batch started; `None` where the system does not say,
    /// or where nothing asked.
    pub available_host_bytes: Option<u64>,
    /// The host memory the compile threads leave free.
    pub reserved_host_bytes: u64,
    /// The most host memory one compile holds; `None` when memory does not limit the compiles.
    pub compile_host_bytes: Option<NonZeroU64>,
}

/// How many threads a batch compiles on, and which limit set that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchThreads {
    /// At least one.
    pub thread_count: usize,
    /// The limit `thread_count` came from.
    pub bound: ThreadBound,
}

/// The limit a batch's thread count came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadBound {
    /// The configured parallelism.
    Cores,
    /// The kernels of the batch.
    Kernels,
    /// The compiles the host memory beyond the reserve can hold.
    HostMemory,
}

impl CompileBudget {
    /// The tightest of the limits, and never zero threads, so every batch makes progress even
    /// when memory is below the reserve.
    ///
    /// # Guarantees
    ///
    /// `bound` is [`HostMemory`](ThreadBound::HostMemory) only when the memory's share is
    /// strictly the tightest limit, and [`Kernels`](ThreadBound::Kernels) whenever the kernels
    /// are at most every other limit.
    pub fn threads(&self) -> BatchThreads {
        let kernels = (ThreadBound::Kernels, self.kernel_count);
        let others = [
            Some((ThreadBound::Cores, self.thread_count)),
            self.memory_thread_count()
                .map(|count| (ThreadBound::HostMemory, count)),
        ];
        // `min_by_key` keeps the first of equal limits.
        let (bound, count) = core::iter::once(kernels)
            .chain(others.into_iter().flatten())
            .min_by_key(|(_, count)| *count)
            .unwrap_or(kernels);

        BatchThreads {
            thread_count: count.max(1),
            bound,
        }
    }

    /// What a log line adds when `bound` is [`HostMemory`](ThreadBound::HostMemory): the memory
    /// available, the reserve and one compile's peak, in MiB. Empty for every other bound.
    pub fn memory_hold(&self, bound: ThreadBound) -> String {
        const MIB_BYTES: u64 = 1 << 20;

        match bound {
            ThreadBound::HostMemory => format!(
                ", held there by host memory ({} MiB available, {} MiB reserved, {} MiB per compile)",
                self.available_host_bytes.unwrap_or_default() / MIB_BYTES,
                self.reserved_host_bytes / MIB_BYTES,
                self.compile_host_bytes.map_or(0, NonZeroU64::get) / MIB_BYTES,
            ),
            ThreadBound::Cores | ThreadBound::Kernels => String::new(),
        }
    }

    /// How many compiles the available memory beyond the reserve holds, when both the memory
    /// and the compile's peak are known.
    fn memory_thread_count(&self) -> Option<usize> {
        let available = self.available_host_bytes?;
        let compile = self.compile_host_bytes?;
        let share = available.saturating_sub(self.reserved_host_bytes) / compile.get();

        Some(usize::try_from(share).unwrap_or(usize::MAX))
    }
}

/// The host memory available now, for a batch whose compiles hold `compile_host_bytes` each:
/// `None` without a peak, so the system is read only for a compiler that gives one.
pub fn available_host_bytes(compile_host_bytes: Option<NonZeroU64>) -> Option<u64> {
    compile_host_bytes?;
    #[cfg(feature = "std")]
    {
        cubecl_common::device_handle::HostMemory::read().map(|memory| memory.available_bytes())
    }
    #[cfg(not(feature = "std"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB_BYTES: u64 = 1 << 30;

    fn budget() -> CompileBudget {
        CompileBudget {
            thread_count: 32,
            kernel_count: 40,
            available_host_bytes: Some(64 * GIB_BYTES),
            reserved_host_bytes: 4 * GIB_BYTES,
            compile_host_bytes: NonZeroU64::new(4 * GIB_BYTES),
        }
    }

    #[test]
    fn memory_holds_threads_below_cores() {
        assert_eq!(
            budget().threads(),
            BatchThreads {
                thread_count: 15,
                bound: ThreadBound::HostMemory,
            }
        );
    }

    #[test]
    fn short_memory_still_compiles_on_one_thread() {
        let budget = CompileBudget {
            available_host_bytes: Some(GIB_BYTES),
            ..budget()
        };

        assert_eq!(
            budget.threads(),
            BatchThreads {
                thread_count: 1,
                bound: ThreadBound::HostMemory,
            }
        );
    }

    #[test]
    fn no_peak_leaves_the_cores() {
        let budget = CompileBudget {
            compile_host_bytes: None,
            ..budget()
        };

        assert_eq!(budget.threads().bound, ThreadBound::Cores);
    }

    #[test]
    fn unknown_free_memory_leaves_the_cores() {
        let budget = CompileBudget {
            available_host_bytes: None,
            ..budget()
        };

        assert_eq!(budget.threads().bound, ThreadBound::Cores);
    }

    #[test]
    fn a_short_batch_is_bound_by_its_kernels() {
        let budget = CompileBudget {
            kernel_count: 3,
            ..budget()
        };

        assert_eq!(
            budget.threads(),
            BatchThreads {
                thread_count: 3,
                bound: ThreadBound::Kernels,
            }
        );
    }

    #[test]
    fn an_empty_batch_still_has_a_thread() {
        let budget = CompileBudget {
            kernel_count: 0,
            ..budget()
        };

        assert_eq!(budget.threads().thread_count, 1);
    }

    #[test]
    fn a_memory_hold_names_the_memory() {
        let budget = budget();

        assert_eq!(
            budget.memory_hold(ThreadBound::HostMemory),
            ", held there by host memory (65536 MiB available, 4096 MiB reserved, 4096 MiB per compile)"
        );
    }

    #[test]
    fn other_bounds_add_nothing() {
        assert_eq!(budget().memory_hold(ThreadBound::Cores), "");
    }

    #[test]
    fn a_compiler_without_a_peak_reads_no_memory() {
        assert_eq!(available_host_bytes(None), None);
    }
}
