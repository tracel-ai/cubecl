//! Medium tests exercising cross-loader compilation sharing and global concurrency limiting.
//!
//! Every test serializes on the `records` fixture because `KernelLoader::compile` writes batch
//! recordings to the active process-wide recording session.

use super::tests::{Numbered, id};
use super::*;
use crate::compiler::TargetInfo;
use crate::kernel::KernelMetadata;
use alloc::vec;
use core::sync::atomic::{AtomicUsize, Ordering};
use cubecl_environment::backtrace::BackTrace;
use std::sync::{Barrier, Mutex, PoisonError};
use std::time::Duration;

#[derive(Debug, Clone)]
struct SharedArtifact {
    number: u32,
    shareable: bool,
    share_calls: Arc<AtomicUsize>,
}

#[derive(Debug)]
struct SharedCounters {
    lowered: AtomicUsize,
    finalized: AtomicUsize,
    stored: AtomicUsize,
    shared: Arc<AtomicUsize>,
    active: AtomicUsize,
    peak_active: AtomicUsize,
}

impl SharedCounters {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            lowered: AtomicUsize::new(0),
            finalized: AtomicUsize::new(0),
            stored: AtomicUsize::new(0),
            shared: Arc::new(AtomicUsize::new(0)),
            active: AtomicUsize::new(0),
            peak_active: AtomicUsize::new(0),
        })
    }

    fn enter_active(&self) {
        let now = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_active.fetch_max(now, Ordering::SeqCst);
    }

    fn exit_active(&self) {
        self.active.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Debug, Default)]
struct SharedStore {
    by_kernel: Mutex<HashMap<u32, SharedArtifact>>,
    by_source: Mutex<HashMap<String, SharedArtifact>>,
}

#[derive(Debug)]
struct SharedCompiler {
    counters: Arc<SharedCounters>,
    delay: Duration,
    slow_kernel: Option<(u32, Duration)>,
    on_first_lower: Mutex<Option<Arc<Barrier>>>,
    on_kernel_finished: Option<(u32, Arc<Barrier>)>,
    failing: Option<u32>,
    failing_device_poison: Option<u32>,
    failing_finalize: bool,
    shared_source: bool,
    shareable: bool,
}

impl ArtifactCompiler for SharedCompiler {
    type Variant = ();
    type Lowered = (u32, Option<String>);
    type Artifact = SharedArtifact;

    fn lower(
        &self,
        _kernel: &dyn CubeKernel,
        id: &ArtifactId<()>,
        _recording: &mut CompilationRecording,
        _logger: &ServerLogger,
    ) -> Result<(u32, Option<String>), LaunchError> {
        if let Some(barrier) = self
            .on_first_lower
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            barrier.wait();
        }
        self.counters.enter_active();
        self.counters.lowered.fetch_add(1, Ordering::SeqCst);
        let number = (0..64)
            .find(|number| Numbered(*number).id() == id.kernel)
            .expect("kernel number should match a Numbered id");
        let sleep_for = match self.slow_kernel {
            Some((slow, duration)) if slow == number => duration,
            _ => self.delay,
        };
        if !sleep_for.is_zero() {
            std::thread::sleep(sleep_for);
        }
        self.counters.exit_active();

        if self.failing_device_poison == Some(number) {
            return Err(LaunchError::CompilationError(
                CompilationError::DevicePoisoned(crate::driver::DevicePoison::new(
                    "leader device poisoned",
                )),
            ));
        }
        if self.failing == Some(number) {
            return Err(LaunchError::Unknown {
                reason: alloc::format!("kernel {number} failed"),
                backtrace: BackTrace::capture(),
            });
        }
        let source = self
            .shared_source
            .then(|| alloc::string::String::from("shared"));
        Ok((number, source))
    }

    fn source(lowered: &(u32, Option<String>)) -> Option<&str> {
        lowered.1.as_deref()
    }

    fn finalize(
        &self,
        _id: &ArtifactId<()>,
        lowered: (u32, Option<String>),
    ) -> Result<SharedArtifact, LaunchError> {
        self.counters.enter_active();
        self.counters.finalized.fetch_add(1, Ordering::SeqCst);
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay / 2);
        }
        self.counters.exit_active();
        if self.failing_finalize {
            return Err(LaunchError::Unknown {
                reason: alloc::format!("finalize failed for {}", lowered.0),
                backtrace: BackTrace::capture(),
            });
        }
        if let Some((target, barrier)) = &self.on_kernel_finished
            && *target == lowered.0
        {
            barrier.wait();
        }
        Ok(SharedArtifact {
            number: lowered.0,
            shareable: self.shareable,
            share_calls: Arc::clone(&self.counters.shared),
        })
    }

    fn share_artifact(artifact: &SharedArtifact) -> Option<SharedArtifact> {
        artifact.share_calls.fetch_add(1, Ordering::SeqCst);
        artifact.shareable.then(|| artifact.clone())
    }
}

#[derive(Debug)]
struct SharedTarget {
    compiler: SharedCompiler,
    scope: String,
    persists: bool,
    store: Arc<SharedStore>,
    on_first_lookup_miss: Option<(Arc<Barrier>, Arc<Barrier>)>,
    on_store_refuse: Option<(Arc<Barrier>, Arc<Barrier>)>,
    reject_load: Option<u32>,
    refuse_store: bool,
}

impl CompilationTarget for SharedTarget {
    type Compiler = SharedCompiler;
    type Loaded = u32;

    fn info(&self) -> TargetInfo<'_, SharedCompiler> {
        TargetInfo {
            compiler: &self.compiler,
            persists: self.persists,
            compilation_scope: Some(&self.scope),
        }
    }

    fn stored(&mut self, id: &ArtifactId<()>) -> Option<SharedArtifact> {
        let number = (0..64).find(|number| Numbered(*number).id() == id.kernel)?;
        let hit = self
            .store
            .by_kernel
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&number)
            .cloned();
        if hit.is_none()
            && let Some((missed, resume)) = self.on_first_lookup_miss.take()
        {
            missed.wait();
            resume.wait();
        }
        hit
    }

    fn stored_for_source(&mut self, source: &str) -> Option<SharedArtifact> {
        self.store
            .by_source
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(source)
            .cloned()
    }

    fn load(
        &mut self,
        _id: &ArtifactId<()>,
        artifact: &SharedArtifact,
    ) -> Result<u32, CompilationError> {
        if self.reject_load == Some(artifact.number) {
            return Err(CompilationError::Validation {
                reason: alloc::format!("load rejected {}", artifact.number),
                backtrace: BackTrace::capture(),
            });
        }
        Ok(artifact.number)
    }

    fn store(
        &mut self,
        id: &ArtifactId<()>,
        artifact: SharedArtifact,
        source: Option<&str>,
    ) -> bool {
        if self.refuse_store {
            if let Some((store_reached, holder_acquired)) = self.on_store_refuse.take() {
                store_reached.wait();
                holder_acquired.wait();
            }
            return false;
        }
        self.compiler.counters.stored.fetch_add(1, Ordering::SeqCst);
        if let Some(number) = (0..64).find(|number| Numbered(*number).id() == id.kernel) {
            self.store
                .by_kernel
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(number, artifact.clone());
        }
        if let Some(source) = source {
            self.store
                .by_source
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(String::from(source), artifact);
        }
        true
    }
}

fn shared_loader(
    scope: &str,
    parallelism: usize,
    counters: Arc<SharedCounters>,
    store: Arc<SharedStore>,
    compilations: Arc<CompilationTracker>,
    limiter: Arc<CompilationLimiter>,
    delay: Duration,
) -> KernelLoader<SharedTarget> {
    let mut loader = KernelLoader::new(SharedTarget {
        compiler: SharedCompiler {
            counters,
            delay,
            slow_kernel: None,
            on_first_lower: Mutex::new(None),
            on_kernel_finished: None,
            failing: None,
            failing_device_poison: None,
            failing_finalize: false,
            shared_source: false,
            shareable: true,
        },
        scope: String::from(scope),
        persists: true,
        store,
        on_first_lookup_miss: None,
        on_store_refuse: None,
        reject_load: None,
        refuse_store: false,
    });
    loader.set_parallelism_count(parallelism);
    loader.set_coordinators(compilations, limiter);
    loader.spill_refusal = SpillRefusal {
        everywhere: false,
        in_races: false,
    };
    loader.work = None;
    loader
}

/// Four loaders sharing a target scope compile an identical batch once and store each kernel once.
#[test]
#[serial_test::serial(records)]
fn concurrent_loaders_same_scope_compile_each_kernel_once() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let barrier = Arc::new(Barrier::new(4));
    let kernel_count = 16u32;

    let mut loaders: Vec<_> = (0..4)
        .map(|_| {
            let mut loader = shared_loader(
                "hip/gfx1201-llvm",
                4,
                Arc::clone(&counters),
                Arc::clone(&store),
                Arc::clone(&tracker),
                Arc::clone(&limiter),
                Duration::from_millis(15),
            );
            for number in 0..kernel_count {
                loader.enqueue(Box::new(Numbered(number)), ());
            }
            loader
        })
        .collect();

    std::thread::scope(|scope| {
        for loader in loaders.iter_mut() {
            let barrier = Arc::clone(&barrier);
            scope.spawn(move || {
                let logger = ServerLogger::default();
                barrier.wait();
                loader.compile_queued(&logger);
            });
        }
    });

    for loader in loaders.iter_mut() {
        for number in 0..kernel_count {
            assert_eq!(loader.get(&id(number)), Some(&number));
        }
    }
    assert_eq!(
        counters.lowered.load(Ordering::SeqCst),
        kernel_count as usize,
        "each unique kernel should lower exactly once across all four devices"
    );
    assert_eq!(
        counters.finalized.load(Ordering::SeqCst),
        kernel_count as usize,
        "each unique kernel should finalize exactly once across all four devices"
    );
    assert_eq!(
        counters.stored.load(Ordering::SeqCst),
        kernel_count as usize,
        "only the leader should store each compiled kernel"
    );
}

/// Loaders targeting distinct hardware scopes compile independently without sharing artifacts.
#[test]
#[serial_test::serial(records)]
fn concurrent_loaders_different_scopes_compile_independently() {
    let counters = SharedCounters::new();
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let barrier = Arc::new(Barrier::new(2));
    let kernel_count = 8u32;

    let mut first = shared_loader(
        "hip/gfx1201-llvm",
        2,
        Arc::clone(&counters),
        Arc::new(SharedStore::default()),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::from_millis(10),
    );
    let mut second = shared_loader(
        "hip/gfx1100-llvm",
        2,
        Arc::clone(&counters),
        Arc::new(SharedStore::default()),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::from_millis(10),
    );
    for number in 0..kernel_count {
        first.enqueue(Box::new(Numbered(number)), ());
        second.enqueue(Box::new(Numbered(number)), ());
    }

    std::thread::scope(|scope| {
        for loader in [&mut first, &mut second] {
            let barrier = Arc::clone(&barrier);
            scope.spawn(move || {
                let logger = ServerLogger::default();
                barrier.wait();
                loader.compile_queued(&logger);
            });
        }
    });

    assert_eq!(
        counters.lowered.load(Ordering::SeqCst),
        (kernel_count * 2) as usize,
        "distinct scopes must not share artifacts"
    );
}

/// Concurrent loaders sharing a `CompilationLimiter` never exceed the configured concurrency cap.
#[test]
#[serial_test::serial(records)]
fn concurrent_loaders_respect_shared_concurrency_limit() {
    let counters = SharedCounters::new();
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let barrier = Arc::new(Barrier::new(2));
    let kernel_count = 8u32;
    let parallelism = 2usize;

    let mut first = shared_loader(
        "hip/gfx1201-llvm",
        parallelism,
        Arc::clone(&counters),
        Arc::new(SharedStore::default()),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::from_millis(15),
    );
    let mut second = shared_loader(
        "hip/gfx1100-llvm",
        parallelism,
        Arc::clone(&counters),
        Arc::new(SharedStore::default()),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::from_millis(15),
    );
    for number in 0..kernel_count {
        first.enqueue(Box::new(Numbered(number)), ());
        second.enqueue(Box::new(Numbered(number)), ());
    }

    std::thread::scope(|scope| {
        for loader in [&mut first, &mut second] {
            let barrier = Arc::clone(&barrier);
            scope.spawn(move || {
                let logger = ServerLogger::default();
                barrier.wait();
                loader.compile_queued(&logger);
            });
        }
    });

    assert!(
        counters.peak_active.load(Ordering::SeqCst) <= parallelism,
        "peak active compilations {} exceeded global cap {parallelism}",
        counters.peak_active.load(Ordering::SeqCst)
    );
}

/// Two loaders claiming overlapping subsets in opposite order never deadlock and compile
/// each kernel once.
#[test]
#[serial_test::serial(records)]
fn concurrent_loaders_overlapping_opposite_order_do_not_deadlock() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let barrier = Arc::new(Barrier::new(2));
    let kernel_count = 8u32;

    let mut forward = shared_loader(
        "hip/gfx1201-llvm",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::from_millis(10),
    );
    let mut reverse = shared_loader(
        "hip/gfx1201-llvm",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::from_millis(10),
    );
    for number in 0..kernel_count {
        forward.enqueue(Box::new(Numbered(number)), ());
        reverse.enqueue(Box::new(Numbered(kernel_count - 1 - number)), ());
    }

    std::thread::scope(|scope| {
        for loader in [&mut forward, &mut reverse] {
            let barrier = Arc::clone(&barrier);
            scope.spawn(move || {
                let logger = ServerLogger::default();
                barrier.wait();
                loader.compile_queued(&logger);
            });
        }
    });

    for loader in [&mut forward, &mut reverse] {
        for number in 0..kernel_count {
            assert_eq!(loader.get(&id(number)), Some(&number));
        }
    }
    assert_eq!(
        counters.lowered.load(Ordering::SeqCst),
        kernel_count as usize
    );
}

/// A compilation failure propagates to waiting peers without running the failing compiler again.
#[test]
#[serial_test::serial(records)]
fn concurrent_loaders_share_compilation_failure() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let barrier = Arc::new(Barrier::new(2));

    let mut loaders: Vec<_> = (0..2)
        .map(|_| {
            let mut loader = shared_loader(
                "hip/gfx1201-llvm",
                2,
                Arc::clone(&counters),
                Arc::clone(&store),
                Arc::clone(&tracker),
                Arc::clone(&limiter),
                Duration::from_millis(20),
            );
            loader.target.compiler.failing = Some(3);
            loader
        })
        .collect();

    let results: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = loaders
            .iter_mut()
            .map(|loader| {
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    let logger = ServerLogger::default();
                    barrier.wait();
                    loader.load(&Numbered(3), &id(3), &logger)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("thread should not panic"))
            .collect()
    });

    assert!(results.iter().all(Result::is_err));
    assert_eq!(
        counters.lowered.load(Ordering::SeqCst),
        1,
        "concurrent failure should compile only once"
    );
}

/// Once a failed compilation retires, a subsequent load retries compilation cleanly.
#[test]
#[serial_test::serial(records)]
fn loader_retries_compilation_after_failed_compilation_retires() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let mut loader = shared_loader(
        "hip/gfx1201-llvm",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::ZERO,
    );
    loader.target.compiler.failing = Some(3);
    let logger = ServerLogger::default();
    assert!(loader.load(&Numbered(3), &id(3), &logger).is_err());
    assert_eq!(tracker.retired_count(), 1);

    loader.target.compiler.failing = None;
    assert_eq!(loader.load(&Numbered(3), &id(3), &logger).unwrap(), 3);
    assert_eq!(counters.lowered.load(Ordering::SeqCst), 2);
}

/// When a compiler reports an artifact as unshareable, followers fall back to local
/// compilation instead of hanging.
#[test]
#[serial_test::serial(records)]
fn concurrent_loaders_unshareable_artifact_falls_back_cleanly() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let barrier = Arc::new(Barrier::new(2));

    let mut loaders: Vec<_> = (0..2)
        .map(|_| {
            let mut loader = shared_loader(
                "wgpu/wgsl",
                2,
                Arc::clone(&counters),
                Arc::clone(&store),
                Arc::clone(&tracker),
                Arc::clone(&limiter),
                Duration::from_millis(15),
            );
            loader.target.compiler.shareable = false;
            loader.enqueue(Box::new(Numbered(0)), ());
            loader.enqueue(Box::new(Numbered(1)), ());
            loader
        })
        .collect();

    std::thread::scope(|scope| {
        for loader in loaders.iter_mut() {
            let barrier = Arc::clone(&barrier);
            scope.spawn(move || {
                let logger = ServerLogger::default();
                barrier.wait();
                loader.compile_queued(&logger);
            });
        }
    });

    for loader in loaders.iter_mut() {
        assert_eq!(loader.get(&id(0)), Some(&0));
        assert_eq!(loader.get(&id(1)), Some(&1));
    }
    assert_eq!(counters.lowered.load(Ordering::SeqCst), 4);
}

/// Multiple kernels expanding to a shared source deduplicate both intra-batch and across
/// concurrent loaders.
#[test]
#[serial_test::serial(records)]
fn concurrent_loaders_shared_source_deduplicates_across_devices() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let leader_claimed = Arc::new(Barrier::new(2));
    let kernel_count = 4u32;

    let mut leader = shared_loader(
        "hip/gfx1201-cpp",
        4,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::from_millis(15),
    );
    leader.target.compiler.shared_source = true;
    *leader
        .target
        .compiler
        .on_first_lower
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(Arc::clone(&leader_claimed));

    let mut follower = shared_loader(
        "hip/gfx1201-cpp",
        4,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::from_millis(15),
    );
    follower.target.compiler.shared_source = true;

    for number in 0..kernel_count {
        leader.enqueue(Box::new(Numbered(number)), ());
        follower.enqueue(Box::new(Numbered(number)), ());
    }

    std::thread::scope(|scope| {
        let leader_handle = scope.spawn(|| {
            let logger = ServerLogger::default();
            leader.compile_queued(&logger);
        });
        // Wait until `leader` has claimed all four compilations and entered `lower`, then let
        // `follower` join them concurrently while compilation is still in progress.
        leader_claimed.wait();
        let logger = ServerLogger::default();
        follower.compile_queued(&logger);
        leader_handle
            .join()
            .expect("leader thread should not panic");
    });

    for loader in [&mut leader, &mut follower] {
        for number in 0..kernel_count {
            assert!(loader.get(&id(number)).is_some());
        }
    }
    assert_eq!(
        counters.lowered.load(Ordering::SeqCst),
        kernel_count as usize
    );
    assert_eq!(
        counters.finalized.load(Ordering::SeqCst),
        1,
        "shared source should finalize exactly once across both devices"
    );
}

/// A peer arriving after a fast kernel finished compiling on the leader, but before the
/// leader's batch has reached the store phase, still reuses the published compilation slot.
#[test]
#[serial_test::serial(records)]
fn concurrent_loaders_late_peer_reuses_finished_unretired_artifact() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let kernel0_done = Arc::new(Barrier::new(2));

    let mut leader = shared_loader(
        "hip/gfx1201-llvm",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::ZERO,
    );
    leader.target.compiler.slow_kernel = Some((1, Duration::from_millis(80)));
    leader.target.compiler.on_kernel_finished = Some((0, Arc::clone(&kernel0_done)));
    leader.enqueue(Box::new(Numbered(0)), ());
    leader.enqueue(Box::new(Numbered(1)), ());

    let mut late_peer = shared_loader(
        "hip/gfx1201-llvm",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::ZERO,
    );

    std::thread::scope(|scope| {
        let leader_handle = scope.spawn(|| {
            let logger = ServerLogger::default();
            leader.compile_queued(&logger);
        });
        // Wait until kernel 0 has finished finalizing on the leader while kernel 1 is
        // still compiling (so nothing has been written to the store yet).
        kernel0_done.wait();
        let logger = ServerLogger::default();
        assert_eq!(late_peer.load(&Numbered(0), &id(0), &logger).unwrap(), 0);
        leader_handle
            .join()
            .expect("leader thread should not panic");
    });

    assert_eq!(
        counters.lowered.load(Ordering::SeqCst),
        2,
        "late peer must reuse kernel 0's published slot rather than recompiling it"
    );
    assert_eq!(counters.finalized.load(Ordering::SeqCst), 2);
}

/// If a peer stores and retires a kernel between this loader's initial store lookup and its
/// tracking claim, `track_compilations` re-checks the store and avoids recompiling.
#[test]
#[serial_test::serial(records)]
fn track_compilations_rechecks_store_after_peer_retirement() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let peer_missed = Arc::new(Barrier::new(2));
    let leader_retired = Arc::new(Barrier::new(2));

    let mut peer = shared_loader(
        "hip/gfx1201-llvm",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::ZERO,
    );
    peer.target.on_first_lookup_miss =
        Some((Arc::clone(&peer_missed), Arc::clone(&leader_retired)));

    let mut leader = shared_loader(
        "hip/gfx1201-llvm",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::ZERO,
    );

    std::thread::scope(|scope| {
        let peer_handle = scope.spawn(|| {
            let logger = ServerLogger::default();
            peer.load(&Numbered(0), &id(0), &logger)
        });
        // Wait until peer has missed its initial store lookup and paused before track_compilations.
        peer_missed.wait();
        // Leader now compiles, stores, and retires kernel 0 while peer waits, then unblocks peer.
        let logger = ServerLogger::default();
        assert_eq!(leader.load(&Numbered(0), &id(0), &logger).unwrap(), 0);
        assert_eq!(tracker.retired_count(), 1);
        leader_retired.wait();

        assert_eq!(
            peer_handle
                .join()
                .expect("peer thread should not panic")
                .unwrap(),
            0
        );
    });

    assert_eq!(
        counters.lowered.load(Ordering::SeqCst),
        1,
        "re-check after peer retirement should hit the store without recompiling"
    );
}

/// A shared-source finalization failure propagates to a peer following one of the waiting jobs.
#[test]
#[serial_test::serial(records)]
fn shared_source_failure_propagates_to_peer_following_waiting_job() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let leader_claimed = Arc::new(Barrier::new(2));

    let mut leader = shared_loader(
        "hip/gfx1201-cpp",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::from_millis(15),
    );
    leader.target.compiler.shared_source = true;
    leader.target.compiler.failing_finalize = true;
    *leader
        .target
        .compiler
        .on_first_lower
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(Arc::clone(&leader_claimed));
    leader.enqueue(Box::new(Numbered(0)), ());
    leader.enqueue(Box::new(Numbered(1)), ());

    let mut peer = shared_loader(
        "hip/gfx1201-cpp",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::from_millis(15),
    );
    peer.target.compiler.shared_source = true;
    peer.target.compiler.failing_finalize = true;

    let peer_result = std::thread::scope(|scope| {
        let leader_handle = scope.spawn(|| {
            let logger = ServerLogger::default();
            leader.compile_queued(&logger);
        });
        leader_claimed.wait();
        let logger = ServerLogger::default();
        let res = peer.load(&Numbered(1), &id(1), &logger);
        leader_handle
            .join()
            .expect("leader thread should not panic");
        res
    });

    assert!(peer_result.is_err());
    assert_eq!(counters.finalized.load(Ordering::SeqCst), 1);
}

/// Publishing a compiled kernel calls `share_artifact` once per compiling job, never
/// double-cloning.
#[test]
#[serial_test::serial(records)]
fn compile_missing_calls_share_artifact_once_per_published_kernel() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let mut loader = shared_loader(
        "hip/gfx1201-llvm",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::ZERO,
    );
    loader.enqueue(Box::new(Numbered(0)), ());
    loader.enqueue(Box::new(Numbered(1)), ());

    let logger = ServerLogger::default();
    loader.compile_queued(&logger);

    assert_eq!(
        counters.shared.load(Ordering::SeqCst),
        2,
        "each compiled leader should call share_artifact exactly once"
    );
}

/// If a leader publishes an artifact and then fails to load it (retiring without storing), a
/// follower that loads the shared artifact persists it to the store itself.
#[test]
#[serial_test::serial(records)]
fn follower_stores_artifact_when_leader_retires_without_storing() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let kernel0_done = Arc::new(Barrier::new(2));

    let mut leader = shared_loader(
        "hip/gfx1201-llvm",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::ZERO,
    );
    leader.target.reject_load = Some(0);
    leader.target.compiler.slow_kernel = Some((1, Duration::from_millis(30)));
    leader.target.compiler.on_kernel_finished = Some((0, Arc::clone(&kernel0_done)));
    leader.enqueue(Box::new(Numbered(0)), ());
    leader.enqueue(Box::new(Numbered(1)), ());

    let mut follower = shared_loader(
        "hip/gfx1201-llvm",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::ZERO,
    );

    std::thread::scope(|scope| {
        let leader_handle = scope.spawn(|| {
            let logger = ServerLogger::default();
            leader.compile_queued(&logger);
        });
        kernel0_done.wait();
        // Join kernel 0 while the compiling loader is still compiling kernel 1, then wait until it
        // finishes (failing load of 0 and retiring without storing).
        let key = CompilationKey {
            scope: String::from("hip/gfx1201-llvm"),
            environment_generation: Some(cubecl_environment::environment::generation()),
            artifact_type: TypeId::of::<SharedArtifact>(),
            cache_key: KernelCacheKey::from_artifact_id(&id(0), BuildStamp::current()),
        };
        let CompilationClaim::Wait(pending) = tracker.track(key) else {
            panic!("kernel 0 should still be registered while leader compiles kernel 1");
        };
        leader_handle
            .join()
            .expect("leader thread should not panic");
        assert!(!pending.is_stored());
        assert_eq!(counters.stored.load(Ordering::SeqCst), 1); // only kernel 1 stored by leader

        // Simulate a peer job receiving that artifact after the compiling loader retired without
        // storing.
        let mut job = Job::new(Request {
            id: id(0),
            kernel: &Numbered(0),
            registration: None,
            purpose: LaunchPurpose::Work,
        });
        job.step = Step::AwaitingPeer(PeerCompilation {
            pending,
            generation: Some(cubecl_environment::environment::generation()),
        });
        job.await_peer();
        let outcome = job.load(&mut follower.target, follower.spill_refusal, &limiter, 2);
        assert!(outcome.result.is_ok());
        assert!(outcome.stored);
    });

    assert!(
        store
            .by_kernel
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains_key(&0),
        "follower should persist the shared artifact when the leader retired without storing"
    );
}

/// Fallback `finalize` for a `Step::Waiting` job inside `Job::load` runs under `CompilationLimiter`.
#[test]
#[serial_test::serial(records)]
fn fallback_finalize_in_load_respects_concurrency_limiter() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let store_reached = Arc::new(Barrier::new(2));
    let holder_acquired = Arc::new(Barrier::new(2));

    let mut loader = shared_loader(
        "hip/gfx1201-cpp",
        1,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::from_millis(20),
    );
    loader.target.compiler.shared_source = true;
    // Refuse store writes so kernel 1 misses `stored_for_source` and falls back to `finalize`
    // inside `Job::load` while `holder` holds the single `CompilationLimiter` permit.
    loader.target.refuse_store = true;
    loader.target.on_store_refuse =
        Some((Arc::clone(&store_reached), Arc::clone(&holder_acquired)));
    loader.enqueue(Box::new(Numbered(0)), ());
    loader.enqueue(Box::new(Numbered(1)), ());

    std::thread::scope(|scope| {
        let holder = {
            let limiter = Arc::clone(&limiter);
            let counters = Arc::clone(&counters);
            let store_reached = Arc::clone(&store_reached);
            let holder_acquired = Arc::clone(&holder_acquired);
            scope.spawn(move || {
                store_reached.wait();
                limiter.limit(1, || {
                    counters.enter_active();
                    holder_acquired.wait();
                    std::thread::sleep(Duration::from_millis(30));
                    counters.exit_active();
                });
            })
        };
        let logger = ServerLogger::default();
        loader.compile_queued(&logger);
        holder.join().expect("holder should not panic");
        assert_eq!(loader.get(&id(0)), Some(&0));
        assert_eq!(loader.get(&id(1)), Some(&1));
    });

    assert_eq!(
        counters.finalized.load(Ordering::SeqCst),
        2,
        "kernel 1 should have run fallback finalize inside Job::load"
    );
    assert_eq!(
        counters.peak_active.load(Ordering::SeqCst),
        1,
        "fallback finalize in load must respect CompilationLimiter cap"
    );
}

/// A peer whose active environment generation changed since it joined the compilation persists
/// the shared artifact into the current environment's store rather than skipping `store`.
#[test]
#[serial_test::serial(records)]
fn follower_stores_artifact_when_environment_generation_changed() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let stale_generation = cubecl_environment::environment::generation().wrapping_sub(1);

    let key = CompilationKey {
        scope: String::from("hip/gfx1201-llvm"),
        environment_generation: Some(stale_generation),
        artifact_type: TypeId::of::<SharedArtifact>(),
        cache_key: KernelCacheKey::from_artifact_id(&id(0), BuildStamp::current()),
    };
    let CompilationClaim::Compile(mut active) = tracker.track(key.clone()) else {
        panic!("first claim should compile");
    };
    let CompilationClaim::Wait(pending) = tracker.track(key) else {
        panic!("second claim should wait");
    };
    active.publish_artifact(SharedArtifact {
        number: 0,
        shareable: true,
        share_calls: Arc::clone(&counters.shared),
    });
    active.mark_stored();
    drop(active);

    let mut follower = shared_loader(
        "hip/gfx1201-llvm",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::ZERO,
    );
    let mut job = Job::new(Request {
        id: id(0),
        kernel: &Numbered(0),
        registration: None,
        purpose: LaunchPurpose::Work,
    });
    job.step = Step::AwaitingPeer(PeerCompilation {
        pending,
        generation: Some(stale_generation),
    });
    job.await_peer();
    let outcome = job.load(&mut follower.target, follower.spill_refusal, &limiter, 2);

    assert!(outcome.result.is_ok());
    assert!(
        outcome.stored,
        "follower should persist into the new environment when generation changed"
    );
}

/// A follower that finishes loading kernel 0 before the leader fails to load kernel 0 and retires
/// still persists kernel 0 into the store.
#[test]
#[serial_test::serial(records)]
fn follower_stores_artifact_before_leader_fails_load_and_retires() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let kernel0_done = Arc::new(Barrier::new(2));

    let mut leader = shared_loader(
        "hip/gfx1201-llvm",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::ZERO,
    );
    leader.target.reject_load = Some(0);
    leader.target.compiler.slow_kernel = Some((1, Duration::from_millis(60)));
    leader.target.compiler.on_kernel_finished = Some((0, Arc::clone(&kernel0_done)));
    leader.enqueue(Box::new(Numbered(0)), ());
    leader.enqueue(Box::new(Numbered(1)), ());

    let mut follower = shared_loader(
        "hip/gfx1201-llvm",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::ZERO,
    );

    let follower_result = std::thread::scope(|scope| {
        let leader_handle = scope.spawn(|| {
            let logger = ServerLogger::default();
            leader.compile_queued(&logger);
        });
        kernel0_done.wait();
        let logger = ServerLogger::default();
        let loaded = follower.load(&Numbered(0), &id(0), &logger);
        leader_handle
            .join()
            .expect("leader thread should not panic");
        loaded
    });

    assert_eq!(follower_result.unwrap(), 0);
    assert!(
        store
            .by_kernel
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains_key(&0),
        "follower should persist kernel 0 even when it finishes before the leader fails load"
    );
    assert_eq!(counters.stored.load(Ordering::SeqCst), 2);
    assert_eq!(counters.lowered.load(Ordering::SeqCst), 2);
}

/// When a compiling loader fails with a device-poisoned error, its active compilation is
/// abandoned rather than propagating the device-local error so a healthy peer compiles locally and
/// succeeds.
#[test]
#[serial_test::serial(records)]
fn device_poisoned_compiler_abandons_sharing_so_healthy_peer_succeeds() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let leader_claimed = Arc::new(Barrier::new(2));

    let mut leader = shared_loader(
        "cuda/ptx_sm90-llvm-tc-ibv",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::from_millis(30),
    );
    leader.target.compiler.failing_device_poison = Some(0);
    *leader
        .target
        .compiler
        .on_first_lower
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(Arc::clone(&leader_claimed));

    let mut follower = shared_loader(
        "cuda/ptx_sm90-llvm-tc-ibv",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::ZERO,
    );

    let (leader_result, follower_result) = std::thread::scope(|scope| {
        let leader_handle = scope.spawn(|| {
            let logger = ServerLogger::default();
            leader.load(&Numbered(0), &id(0), &logger)
        });
        leader_claimed.wait();
        let logger = ServerLogger::default();
        let follower_result = follower.load(&Numbered(0), &id(0), &logger);
        let leader_result = leader_handle
            .join()
            .expect("leader thread should not panic");
        (leader_result, follower_result)
    });

    assert!(
        leader_result
            .expect_err("poisoned leader should fail")
            .is_device_poisoned()
    );
    assert_eq!(follower_result.unwrap(), 0);
    assert_eq!(counters.lowered.load(Ordering::SeqCst), 2);
}

/// Targets without persistent storage still deduplicate concurrent active compilations without
/// rechecking or writing the store.
#[test]
#[serial_test::serial(records)]
fn track_compilations_deduplicates_without_persistence() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let barrier = Arc::new(Barrier::new(2));
    let kernel_count = 4u32;

    let mut loaders: Vec<_> = (0..2)
        .map(|_| {
            let mut loader = shared_loader(
                "hip/gfx1201-llvm",
                2,
                Arc::clone(&counters),
                Arc::clone(&store),
                Arc::clone(&tracker),
                Arc::clone(&limiter),
                Duration::from_millis(15),
            );
            loader.target.persists = false;
            loader.target.refuse_store = true;
            for number in 0..kernel_count {
                loader.enqueue(Box::new(Numbered(number)), ());
            }
            loader
        })
        .collect();

    std::thread::scope(|scope| {
        for loader in loaders.iter_mut() {
            let barrier = Arc::clone(&barrier);
            scope.spawn(move || {
                let logger = ServerLogger::default();
                barrier.wait();
                loader.compile_queued(&logger);
            });
        }
    });

    for loader in loaders.iter_mut() {
        for number in 0..kernel_count {
            assert_eq!(loader.get(&id(number)), Some(&number));
        }
    }
    assert_eq!(
        counters.lowered.load(Ordering::SeqCst),
        kernel_count as usize
    );
    assert_eq!(counters.stored.load(Ordering::SeqCst), 0);
}

/// When an unrelated kernel retires between lookup and tracking claim, `recheck_store` misses and
/// the job compiles normally.
#[test]
#[serial_test::serial(records)]
fn track_compilations_recheck_miss_compiles_normally_after_unrelated_retirement() {
    let counters = SharedCounters::new();
    let store = Arc::new(SharedStore::default());
    let tracker = Arc::new(CompilationTracker::new());
    let limiter = Arc::new(CompilationLimiter::new());
    let peer_missed = Arc::new(Barrier::new(2));
    let unrelated_retired = Arc::new(Barrier::new(2));

    let mut peer = shared_loader(
        "hip/gfx1201-llvm",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::ZERO,
    );
    peer.target.on_first_lookup_miss =
        Some((Arc::clone(&peer_missed), Arc::clone(&unrelated_retired)));

    let mut other = shared_loader(
        "hip/gfx1201-llvm",
        2,
        Arc::clone(&counters),
        Arc::clone(&store),
        Arc::clone(&tracker),
        Arc::clone(&limiter),
        Duration::ZERO,
    );

    std::thread::scope(|scope| {
        let peer_handle = scope.spawn(|| {
            let logger = ServerLogger::default();
            peer.load(&Numbered(0), &id(0), &logger)
        });
        peer_missed.wait();
        let logger = ServerLogger::default();
        assert_eq!(other.load(&Numbered(1), &id(1), &logger).unwrap(), 1);
        assert_eq!(tracker.retired_count(), 1);
        unrelated_retired.wait();

        assert_eq!(
            peer_handle
                .join()
                .expect("peer thread should not panic")
                .unwrap(),
            0
        );
    });

    assert_eq!(counters.lowered.load(Ordering::SeqCst), 2);
}
