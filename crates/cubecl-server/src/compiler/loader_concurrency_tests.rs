//! Medium tests exercising cross-loader compilation sharing, heterogeneous concurrency limiting,
//! pipelined device loading, parallel `DevicePreparer`, device-local failure promotion,
//! non-blocking reusable-source continuations, corrupted store recovery, and panic containment.
//!
//! Every test serializes on the `records` fixture because compilations touch process-wide
//! environment recording or generation state.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Barrier, Mutex, PoisonError};
use std::time::Duration;

use cubecl_environment::backtrace::BackTrace;
use cubecl_environment::environment::BuildStamp;
use cubecl_environment::persistence::{CacheOption, Namespace, Store, StoreOptions};

use super::super::server::ArtifactStorer;
use super::super::{
    ArtifactCompiler, ArtifactId, CompilationError, CompilationRecording, CompilationScope,
    CompilationService, DeviceLoader, DevicePreparer, DirectPreparation, KernelCacheKey,
    KernelLoader, PersistenceSpec, SpillRefusal,
};
use super::loader_tests::{Numbered, id};
use crate::kernel::{CubeKernel, KernelMetadata};
use crate::logging::ServerLogger;
use crate::server::LaunchError;

#[derive(Debug)]
struct SharedCounters {
    lowered: AtomicUsize,
    finalized: AtomicUsize,
    prepared: AtomicUsize,
    stored: AtomicUsize,
    active: AtomicUsize,
    peak_active: AtomicUsize,
}

impl SharedCounters {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            lowered: AtomicUsize::new(0),
            finalized: AtomicUsize::new(0),
            prepared: AtomicUsize::new(0),
            stored: AtomicUsize::new(0),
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

#[derive(Debug)]
struct SharedCompiler {
    counters: Arc<SharedCounters>,
    delay: Duration,
    slow_kernel: Option<(u32, Duration)>,
    on_first_lower: Mutex<Option<Arc<Barrier>>>,
    on_kernel_finished: Option<(u32, Arc<Barrier>)>,
    failing: Mutex<Option<u32>>,
    failing_device_poison: Option<u32>,
    failing_oom_finalize: Option<u32>,
    failing_finalize: bool,
    panicking_ir: Option<u32>,
    panicking_artifact: Option<u32>,
    shared_source: bool,
    corrupt_stored_value: Option<u32>,
}

impl ArtifactCompiler for SharedCompiler {
    type Variant = ();
    type Lowered = (u32, Option<String>);
    type Artifact = u32;
    type Stored = u32;

    fn compile_ir(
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

        if self.panicking_ir == Some(number) {
            panic!("ir panic for {number}");
        }
        if self.failing_device_poison == Some(number) {
            return Err(LaunchError::CompilationError(
                CompilationError::DevicePoisoned(crate::driver::DevicePoison::new(
                    "leader device poisoned",
                )),
            ));
        }
        if *self.failing.lock().unwrap_or_else(PoisonError::into_inner) == Some(number) {
            return Err(LaunchError::Unknown {
                reason: alloc::format!("kernel {number} failed"),
                backtrace: BackTrace::capture(),
            });
        }
        let source = self.shared_source.then(|| String::from("shared"));
        Ok((number, source))
    }

    fn reusable_source(lowered: &(u32, Option<String>)) -> Option<&str> {
        lowered.1.as_deref()
    }

    fn compile_artifact(
        &self,
        _id: &ArtifactId<()>,
        lowered: (u32, Option<String>),
    ) -> Result<u32, LaunchError> {
        self.counters.enter_active();
        self.counters.finalized.fetch_add(1, Ordering::SeqCst);
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay / 2);
        }
        self.counters.exit_active();
        if self.panicking_artifact == Some(lowered.0) {
            panic!("artifact panic for {}", lowered.0);
        }
        if self.failing_oom_finalize == Some(lowered.0) {
            return Err(LaunchError::OutOfMemory {
                reason: alloc::format!("oom finalizing {}", lowered.0),
                backtrace: BackTrace::capture(),
            });
        }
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
        Ok(lowered.0)
    }

    fn encode_stored(&self, artifact: &u32) -> Option<u32> {
        self.counters.stored.fetch_add(1, Ordering::SeqCst);
        Some(*artifact)
    }

    fn decode_stored(&self, _id: &ArtifactId<()>, stored: u32) -> Option<u32> {
        if self.corrupt_stored_value == Some(stored) {
            return None;
        }
        Some(stored)
    }
}

#[derive(Debug, Default)]
struct SharedDeviceLoader {
    reject_load: Option<u32>,
}

impl DeviceLoader for SharedDeviceLoader {
    type Compiler = SharedCompiler;
    type Preparer = DirectPreparation<(), u32>;
    type Loaded = u32;

    fn load(
        &mut self,
        _id: &ArtifactId<()>,
        _prepared: (),
        artifact: &u32,
    ) -> Result<u32, CompilationError> {
        if self.reject_load == Some(*artifact) {
            return Err(CompilationError::Validation {
                reason: alloc::format!("load rejected {artifact}"),
                backtrace: BackTrace::capture(),
            });
        }
        Ok(*artifact)
    }
}

fn default_compiler(counters: Arc<SharedCounters>, delay: Duration) -> SharedCompiler {
    SharedCompiler {
        counters,
        delay,
        slow_kernel: None,
        on_first_lower: Mutex::new(None),
        on_kernel_finished: None,
        failing: Mutex::new(None),
        failing_device_poison: None,
        failing_oom_finalize: None,
        failing_finalize: false,
        panicking_ir: None,
        panicking_artifact: None,
        shared_source: false,
        corrupt_stored_value: None,
    }
}

fn memory_storer(tag: &str) -> (ArtifactStorer<u32>, Store<KernelCacheKey, u32>) {
    let kernel_ns = Namespace::from(alloc::format!("conc-kernels-{tag}"));
    let source_ns = Namespace::from(alloc::format!("conc-sources-{tag}"));
    let make_k = || {
        Store::new(
            StoreOptions::new()
                .shared_memory(kernel_ns.clone())
                .cache(CacheOption::Lazy),
        )
    };
    let make_s = || {
        Store::new(
            StoreOptions::new()
                .shared_memory(source_ns.clone())
                .cache(CacheOption::Lazy),
        )
    };
    (
        ArtifactStorer::with_stores(Some(make_k()), Some(make_s()), BuildStamp::current()),
        make_k(),
    )
}

fn open_shared_loader(
    scope: &str,
    service: CompilationService,
    compiler: Arc<SharedCompiler>,
    loader: SharedDeviceLoader,
    storer: ArtifactStorer<u32>,
) -> KernelLoader<SharedDeviceLoader> {
    KernelLoader::open_for_test(
        compiler,
        Arc::new(DirectPreparation::new()),
        loader,
        Some(CompilationScope::new(scope)),
        storer,
        None,
        SpillRefusal {
            everywhere: false,
            in_races: false,
        },
        Arc::new(ServerLogger::default()),
        service,
    )
}

/// Four loaders sharing a target scope compile an identical batch once and store each kernel once.
#[test]
#[serial_test::serial(records)]
fn concurrent_loaders_same_scope_compile_each_kernel_once() {
    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(4);
    let barrier = Arc::new(Barrier::new(4));
    let kernel_count = 16u32;

    let mut loaders: Vec<_> = (0..4)
        .map(|_| {
            let (storer, _) = memory_storer("same-scope-once");
            let mut loader = open_shared_loader(
                "hip/gfx1201-llvm",
                service.clone(),
                Arc::new(default_compiler(
                    Arc::clone(&counters),
                    Duration::from_millis(10),
                )),
                SharedDeviceLoader::default(),
                storer,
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
                barrier.wait();
                loader.compile_queued();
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
    assert_eq!(
        counters.finalized.load(Ordering::SeqCst),
        kernel_count as usize
    );
    assert_eq!(
        counters.stored.load(Ordering::SeqCst),
        kernel_count as usize
    );
}

/// Loaders targeting distinct hardware scopes compile independently without sharing artifacts.
#[test]
#[serial_test::serial(records)]
fn concurrent_loaders_different_scopes_compile_independently() {
    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(2);
    let barrier = Arc::new(Barrier::new(2));
    let kernel_count = 8u32;

    let (storer_a, _) = memory_storer("diff-scope-a");
    let (storer_b, _) = memory_storer("diff-scope-b");
    let mut first = open_shared_loader(
        "hip/gfx1201-llvm",
        service.clone(),
        Arc::new(default_compiler(
            Arc::clone(&counters),
            Duration::from_millis(10),
        )),
        SharedDeviceLoader::default(),
        storer_a,
    );
    let mut second = open_shared_loader(
        "hip/gfx1100-llvm",
        service,
        Arc::new(default_compiler(
            Arc::clone(&counters),
            Duration::from_millis(10),
        )),
        SharedDeviceLoader::default(),
        storer_b,
    );
    for number in 0..kernel_count {
        first.enqueue(Box::new(Numbered(number)), ());
        second.enqueue(Box::new(Numbered(number)), ());
    }

    std::thread::scope(|scope| {
        for loader in [&mut first, &mut second] {
            let barrier = Arc::clone(&barrier);
            scope.spawn(move || {
                barrier.wait();
                loader.compile_queued();
            });
        }
    });

    assert_eq!(
        counters.lowered.load(Ordering::SeqCst),
        (kernel_count * 2) as usize
    );
}

/// Concurrent loaders sharing one `CompilationService` never exceed its worker concurrency cap.
#[test]
#[serial_test::serial(records)]
fn concurrent_loaders_respect_shared_concurrency_limit() {
    let counters = SharedCounters::new();
    let cap = 2usize;
    let service = CompilationService::with_worker_count(cap);
    let barrier = Arc::new(Barrier::new(2));
    let kernel_count = 8u32;

    let (storer_a, _) = memory_storer("cap-a");
    let (storer_b, _) = memory_storer("cap-b");
    let mut first = open_shared_loader(
        "hip/gfx1201-llvm",
        service.clone(),
        Arc::new(default_compiler(
            Arc::clone(&counters),
            Duration::from_millis(15),
        )),
        SharedDeviceLoader::default(),
        storer_a,
    );
    let mut second = open_shared_loader(
        "hip/gfx1100-llvm",
        service,
        Arc::new(default_compiler(
            Arc::clone(&counters),
            Duration::from_millis(15),
        )),
        SharedDeviceLoader::default(),
        storer_b,
    );
    for number in 0..kernel_count {
        first.enqueue(Box::new(Numbered(number)), ());
        second.enqueue(Box::new(Numbered(number)), ());
    }

    std::thread::scope(|scope| {
        for loader in [&mut first, &mut second] {
            let barrier = Arc::clone(&barrier);
            scope.spawn(move || {
                barrier.wait();
                loader.compile_queued();
            });
        }
    });

    assert!(
        counters.peak_active.load(Ordering::SeqCst) <= cap,
        "peak active compilations {} exceeded cap {cap}",
        counters.peak_active.load(Ordering::SeqCst)
    );
}

/// Distinct backend `Artifact` types sharing one `CompilationService` never exceed `worker_count`.
#[test]
#[serial_test::serial(records)]
fn heterogeneous_backends_share_single_concurrency_budget() {
    #[derive(Debug)]
    struct AltArtifact(u32);

    struct AltCompiler {
        counters: Arc<SharedCounters>,
    }

    impl ArtifactCompiler for AltCompiler {
        type Variant = ();
        type Lowered = u32;
        type Artifact = AltArtifact;
        type Stored = ();

        fn compile_ir(
            &self,
            _kernel: &dyn CubeKernel,
            id: &ArtifactId<()>,
            _recording: &mut CompilationRecording,
            _logger: &ServerLogger,
        ) -> Result<u32, LaunchError> {
            self.counters.enter_active();
            self.counters.lowered.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(15));
            self.counters.exit_active();
            Ok((0..64)
                .find(|number| Numbered(*number).id() == id.kernel)
                .unwrap_or(0))
        }

        fn compile_artifact(
            &self,
            _id: &ArtifactId<()>,
            lowered: u32,
        ) -> Result<AltArtifact, LaunchError> {
            Ok(AltArtifact(lowered))
        }
    }

    struct AltLoader;

    impl DeviceLoader for AltLoader {
        type Compiler = AltCompiler;
        type Preparer = DirectPreparation<(), AltArtifact>;
        type Loaded = u32;

        fn load(
            &mut self,
            _id: &ArtifactId<()>,
            _prepared: (),
            artifact: &AltArtifact,
        ) -> Result<u32, CompilationError> {
            Ok(artifact.0)
        }
    }

    let counters = SharedCounters::new();
    let cap = 2usize;
    let service = CompilationService::with_worker_count(cap);
    let barrier = Arc::new(Barrier::new(2));

    let (storer_a, _) = memory_storer("hetero-a");
    let mut loader_a = open_shared_loader(
        "cuda/sm90",
        service.clone(),
        Arc::new(default_compiler(
            Arc::clone(&counters),
            Duration::from_millis(15),
        )),
        SharedDeviceLoader::default(),
        storer_a,
    );
    let mut loader_b = KernelLoader::open_for_test(
        Arc::new(AltCompiler {
            counters: Arc::clone(&counters),
        }),
        Arc::new(DirectPreparation::new()),
        AltLoader,
        Some(CompilationScope::new("metal/m3")),
        ArtifactStorer::open(&PersistenceSpec::Disabled),
        None,
        SpillRefusal {
            everywhere: false,
            in_races: false,
        },
        Arc::new(ServerLogger::default()),
        service,
    );

    for number in 0..6u32 {
        loader_a.enqueue(Box::new(Numbered(number)), ());
        loader_b.enqueue(Box::new(Numbered(number)), ());
    }

    std::thread::scope(|scope| {
        let b1 = Arc::clone(&barrier);
        let h1 = scope.spawn(move || {
            b1.wait();
            loader_a.compile_queued();
        });
        barrier.wait();
        loader_b.compile_queued();
        h1.join().expect("loader_a thread should not panic");
    });

    assert_eq!(counters.lowered.load(Ordering::SeqCst), 12);
    assert!(
        counters.peak_active.load(Ordering::SeqCst) <= cap,
        "heterogeneous peak {} exceeded cap {cap}",
        counters.peak_active.load(Ordering::SeqCst)
    );
}

/// Two loaders claiming overlapping subsets in opposite order never deadlock and compile once.
#[test]
#[serial_test::serial(records)]
fn concurrent_loaders_overlapping_opposite_order_do_not_deadlock() {
    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(2);
    let barrier = Arc::new(Barrier::new(2));
    let kernel_count = 8u32;

    let (storer_a, _) = memory_storer("opposite-order");
    let (storer_b, _) = memory_storer("opposite-order");
    let mut forward = open_shared_loader(
        "hip/gfx1201-llvm",
        service.clone(),
        Arc::new(default_compiler(
            Arc::clone(&counters),
            Duration::from_millis(10),
        )),
        SharedDeviceLoader::default(),
        storer_a,
    );
    let mut reverse = open_shared_loader(
        "hip/gfx1201-llvm",
        service,
        Arc::new(default_compiler(
            Arc::clone(&counters),
            Duration::from_millis(10),
        )),
        SharedDeviceLoader::default(),
        storer_b,
    );
    for number in 0..kernel_count {
        forward.enqueue(Box::new(Numbered(number)), ());
        reverse.enqueue(Box::new(Numbered(kernel_count - 1 - number)), ());
    }

    std::thread::scope(|scope| {
        for loader in [&mut forward, &mut reverse] {
            let barrier = Arc::clone(&barrier);
            scope.spawn(move || {
                barrier.wait();
                loader.compile_queued();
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

/// A deterministic compilation failure propagates to waiting peers without recompiling.
#[test]
#[serial_test::serial(records)]
fn concurrent_loaders_share_compilation_failure() {
    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(2);
    let barrier = Arc::new(Barrier::new(2));

    let mut loaders: Vec<_> = (0..2)
        .map(|_| {
            let (storer, _) = memory_storer("share-failure");
            let compiler = default_compiler(Arc::clone(&counters), Duration::from_millis(20));
            *compiler.failing.lock().unwrap() = Some(3);
            open_shared_loader(
                "hip/gfx1201-llvm",
                service.clone(),
                Arc::new(compiler),
                SharedDeviceLoader::default(),
                storer,
            )
        })
        .collect();

    let results: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = loaders
            .iter_mut()
            .map(|loader| {
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    barrier.wait();
                    loader.load(&Numbered(3), &id(3))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("thread should not panic"))
            .collect()
    });

    assert!(results.iter().all(Result::is_err));
    assert_eq!(counters.lowered.load(Ordering::SeqCst), 1);
}

/// Once a failed compilation retires, a subsequent load retries compilation cleanly.
#[test]
#[serial_test::serial(records)]
fn loader_retries_compilation_after_failed_compilation_retires() {
    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(2);
    let (storer, _) = memory_storer("retry-after-fail");
    let compiler = Arc::new(default_compiler(Arc::clone(&counters), Duration::ZERO));
    *compiler.failing.lock().unwrap() = Some(3);
    let mut loader = open_shared_loader(
        "hip/gfx1201-llvm",
        service,
        Arc::clone(&compiler),
        SharedDeviceLoader::default(),
        storer,
    );

    assert!(loader.load(&Numbered(3), &id(3)).is_err());

    *compiler.failing.lock().unwrap() = None;
    assert_eq!(loader.load(&Numbered(3), &id(3)).unwrap(), 3);
    assert_eq!(counters.lowered.load(Ordering::SeqCst), 2);
}

/// Multiple kernels expanding to a shared source deduplicate both intra-batch and across devices.
#[test]
#[serial_test::serial(records)]
fn concurrent_loaders_shared_source_deduplicates_across_devices() {
    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(4);
    let leader_claimed = Arc::new(Barrier::new(2));
    let kernel_count = 4u32;

    let (storer_a, _) = memory_storer("shared-src-cross-dev");
    let (storer_b, _) = memory_storer("shared-src-cross-dev");

    let mut c_leader = default_compiler(Arc::clone(&counters), Duration::from_millis(15));
    c_leader.shared_source = true;
    *c_leader.on_first_lower.lock().unwrap() = Some(Arc::clone(&leader_claimed));
    let mut leader = open_shared_loader(
        "hip/gfx1201-cpp",
        service.clone(),
        Arc::new(c_leader),
        SharedDeviceLoader::default(),
        storer_a,
    );

    let mut c_follower = default_compiler(Arc::clone(&counters), Duration::from_millis(15));
    c_follower.shared_source = true;
    let mut follower = open_shared_loader(
        "hip/gfx1201-cpp",
        service,
        Arc::new(c_follower),
        SharedDeviceLoader::default(),
        storer_b,
    );

    for number in 0..kernel_count {
        leader.enqueue(Box::new(Numbered(number)), ());
        follower.enqueue(Box::new(Numbered(number)), ());
    }

    std::thread::scope(|scope| {
        let leader_handle = scope.spawn(|| {
            leader.compile_queued();
        });
        leader_claimed.wait();
        follower.compile_queued();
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
    assert_eq!(counters.finalized.load(Ordering::SeqCst), 1);
}

/// Fast kernel invokes `DeviceLoader::load` before a slower kernel in the same batch finishes
/// compiling.
#[test]
#[serial_test::serial(records)]
fn pipelined_load_runs_while_slow_kernel_still_compiles() {
    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(2);
    let fast_loaded = Arc::new(AtomicBool::new(false));
    let slow_started = Arc::new(Barrier::new(2));
    let slow_release = Arc::new(Barrier::new(2));

    struct PipelineCompiler {
        slow_started: Arc<Barrier>,
        slow_release: Arc<Barrier>,
    }

    impl ArtifactCompiler for PipelineCompiler {
        type Variant = ();
        type Lowered = u32;
        type Artifact = u32;
        type Stored = ();

        fn compile_ir(
            &self,
            _kernel: &dyn CubeKernel,
            id: &ArtifactId<()>,
            _recording: &mut CompilationRecording,
            _logger: &ServerLogger,
        ) -> Result<u32, LaunchError> {
            let number = (0..16)
                .find(|number| Numbered(*number).id() == id.kernel)
                .unwrap();
            if number == 1 {
                self.slow_started.wait();
                self.slow_release.wait();
            }
            Ok(number)
        }

        fn compile_artifact(&self, _id: &ArtifactId<()>, lowered: u32) -> Result<u32, LaunchError> {
            Ok(lowered)
        }
    }

    struct PipelineLoader {
        fast_loaded: Arc<AtomicBool>,
        slow_started: Arc<Barrier>,
        slow_release: Arc<Barrier>,
    }

    impl DeviceLoader for PipelineLoader {
        type Compiler = PipelineCompiler;
        type Preparer = DirectPreparation<(), u32>;
        type Loaded = u32;

        fn load(
            &mut self,
            _id: &ArtifactId<()>,
            _prepared: (),
            artifact: &u32,
        ) -> Result<u32, CompilationError> {
            if *artifact == 0 {
                self.fast_loaded.store(true, Ordering::SeqCst);
                self.slow_started.wait();
                self.slow_release.wait();
            }
            Ok(*artifact)
        }
    }

    let _ = counters;
    let mut loader = KernelLoader::open_for_test(
        Arc::new(PipelineCompiler {
            slow_started: Arc::clone(&slow_started),
            slow_release: Arc::clone(&slow_release),
        }),
        Arc::new(DirectPreparation::new()),
        PipelineLoader {
            fast_loaded: Arc::clone(&fast_loaded),
            slow_started,
            slow_release,
        },
        None,
        ArtifactStorer::open(&PersistenceSpec::Disabled),
        None,
        SpillRefusal {
            everywhere: false,
            in_races: false,
        },
        Arc::new(ServerLogger::default()),
        service,
    );
    loader.enqueue(Box::new(Numbered(0)), ());
    loader.enqueue(Box::new(Numbered(1)), ());
    loader.compile_queued();

    assert!(fast_loaded.load(Ordering::SeqCst));
    assert_eq!(loader.get(&id(0)), Some(&0));
    assert_eq!(loader.get(&id(1)), Some(&1));
}

/// `DevicePreparer::prepare` runs concurrently across workers on both fresh compiles and
/// persistent store hits, bounded by `worker_count`.
#[test]
#[serial_test::serial(records)]
fn parallel_device_preparer_runs_on_worker_pool_even_on_store_hit() {
    struct CountingPreparer {
        counters: Arc<SharedCounters>,
        fail_on: Option<u32>,
        panic_on: Option<u32>,
    }

    impl DevicePreparer for CountingPreparer {
        type Variant = ();
        type Artifact = u32;
        type Prepared = u32;

        fn prepare(&self, _id: &ArtifactId<()>, artifact: &u32) -> Result<u32, CompilationError> {
            self.counters.enter_active();
            self.counters.prepared.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(20));
            self.counters.exit_active();
            if self.panic_on == Some(*artifact) {
                panic!("prepare panic on {artifact}");
            }
            if self.fail_on == Some(*artifact) {
                return Err(CompilationError::Generic {
                    reason: alloc::format!("prepare failed on {artifact}"),
                    backtrace: BackTrace::capture(),
                });
            }
            Ok(*artifact + 100)
        }
    }

    struct PreparedLoader;

    impl DeviceLoader for PreparedLoader {
        type Compiler = SharedCompiler;
        type Preparer = CountingPreparer;
        type Loaded = u32;

        fn load(
            &mut self,
            _id: &ArtifactId<()>,
            prepared: u32,
            _artifact: &u32,
        ) -> Result<u32, CompilationError> {
            Ok(prepared)
        }
    }

    let counters = SharedCounters::new();
    let cap = 2usize;
    let service = CompilationService::with_worker_count(cap);
    let (storer1, _) = memory_storer("prep-store-hit");
    let mut first = KernelLoader::open_for_test(
        Arc::new(default_compiler(Arc::clone(&counters), Duration::ZERO)),
        Arc::new(CountingPreparer {
            counters: Arc::clone(&counters),
            fail_on: None,
            panic_on: None,
        }),
        PreparedLoader,
        Some(CompilationScope::new("metal/prep-test")),
        storer1,
        None,
        SpillRefusal {
            everywhere: false,
            in_races: false,
        },
        Arc::new(ServerLogger::default()),
        service.clone(),
    );
    for number in 0..4u32 {
        first.enqueue(Box::new(Numbered(number)), ());
    }
    first.compile_queued();
    assert_eq!(counters.lowered.load(Ordering::SeqCst), 4);
    assert_eq!(counters.prepared.load(Ordering::SeqCst), 4);

    // Second loader in a fresh service hitting the same backing store runs `prepare` in parallel
    // without lowering again.
    let (storer2, _) = memory_storer("prep-store-hit");
    let mut second = KernelLoader::open_for_test(
        Arc::new(default_compiler(Arc::clone(&counters), Duration::ZERO)),
        Arc::new(CountingPreparer {
            counters: Arc::clone(&counters),
            fail_on: None,
            panic_on: None,
        }),
        PreparedLoader,
        Some(CompilationScope::new("metal/prep-test-2")),
        storer2,
        None,
        SpillRefusal {
            everywhere: false,
            in_races: false,
        },
        Arc::new(ServerLogger::default()),
        CompilationService::with_worker_count(cap),
    );
    for number in 0..4u32 {
        second.enqueue(Box::new(Numbered(number)), ());
    }
    second.compile_queued();

    assert_eq!(
        counters.lowered.load(Ordering::SeqCst),
        4,
        "second loader should hit persistent store without recompiling"
    );
    assert_eq!(
        counters.prepared.load(Ordering::SeqCst),
        8,
        "second loader should still prepare pipelines on worker pool"
    );
    assert!(counters.peak_active.load(Ordering::SeqCst) <= cap);
    for number in 0..4u32 {
        assert_eq!(second.get(&id(number)), Some(&(number + 100)));
    }
}

/// `DevicePreparer::prepare` failure on device 0 leaves shared `Arc<Artifact>` intact so device 1
/// succeeds and persists.
#[test]
#[serial_test::serial(records)]
fn device_preparer_failure_isolates_broken_device_from_healthy_peer() {
    struct FlakyPreparer {
        broken: bool,
    }

    impl DevicePreparer for FlakyPreparer {
        type Variant = ();
        type Artifact = u32;
        type Prepared = u32;

        fn prepare(&self, _id: &ArtifactId<()>, artifact: &u32) -> Result<u32, CompilationError> {
            if self.broken {
                return Err(CompilationError::Generic {
                    reason: String::from("lost device in prepare"),
                    backtrace: BackTrace::capture(),
                });
            }
            Ok(*artifact)
        }
    }

    struct PreparedLoader;

    impl DeviceLoader for PreparedLoader {
        type Compiler = SharedCompiler;
        type Preparer = FlakyPreparer;
        type Loaded = u32;

        fn load(
            &mut self,
            _id: &ArtifactId<()>,
            prepared: u32,
            _artifact: &u32,
        ) -> Result<u32, CompilationError> {
            Ok(prepared)
        }
    }

    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(2);
    let leader_claimed = Arc::new(Barrier::new(2));
    let (storer, mut inspect_store) = memory_storer("prep-isolation");
    let (storer2, _) = memory_storer("prep-isolation");

    let c_broken = default_compiler(Arc::clone(&counters), Duration::from_millis(25));
    *c_broken.on_first_lower.lock().unwrap() = Some(Arc::clone(&leader_claimed));
    let mut broken = KernelLoader::open_for_test(
        Arc::new(c_broken),
        Arc::new(FlakyPreparer { broken: true }),
        PreparedLoader,
        Some(CompilationScope::new("wgpu/prep-iso")),
        storer,
        None,
        SpillRefusal {
            everywhere: false,
            in_races: false,
        },
        Arc::new(ServerLogger::default()),
        service.clone(),
    );

    let mut healthy = KernelLoader::open_for_test(
        Arc::new(default_compiler(Arc::clone(&counters), Duration::ZERO)),
        Arc::new(FlakyPreparer { broken: false }),
        PreparedLoader,
        Some(CompilationScope::new("wgpu/prep-iso")),
        storer2,
        None,
        SpillRefusal {
            everywhere: false,
            in_races: false,
        },
        Arc::new(ServerLogger::default()),
        service,
    );

    let (broken_res, healthy_res) = std::thread::scope(|scope| {
        let h = scope.spawn(|| broken.load(&Numbered(0), &id(0)));
        leader_claimed.wait();
        let ok = healthy.load(&Numbered(0), &id(0));
        (h.join().expect("broken thread should not panic"), ok)
    });

    assert!(broken_res.is_err());
    assert_eq!(healthy_res.unwrap(), 0);
    assert_eq!(
        counters.lowered.load(Ordering::SeqCst),
        1,
        "healthy peer reused the shared artifact without recompiling"
    );
    let key = KernelCacheKey::new(&Numbered(0).id(), BuildStamp::current());
    assert_eq!(inspect_store.get_mut(&key).copied(), Some(0));
}

/// `DevicePoisoned` or `OutOfMemory` in `compile_artifact` fails only the leader device and
/// promotes a waiting owned peer's fallback compiler to succeed.
#[test]
#[serial_test::serial(records)]
fn device_local_compile_failure_promotes_healthy_peer() {
    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(2);
    let leader_claimed = Arc::new(Barrier::new(2));
    let (storer_a, _) = memory_storer("promote-oom");
    let (storer_b, _) = memory_storer("promote-oom");

    let mut c_leader = default_compiler(Arc::clone(&counters), Duration::from_millis(25));
    c_leader.failing_oom_finalize = Some(0);
    *c_leader.on_first_lower.lock().unwrap() = Some(Arc::clone(&leader_claimed));

    let mut leader = open_shared_loader(
        "cuda/ptx_sm90-oom",
        service.clone(),
        Arc::new(c_leader),
        SharedDeviceLoader::default(),
        storer_a,
    );
    let mut peer = open_shared_loader(
        "cuda/ptx_sm90-oom",
        service,
        Arc::new(default_compiler(Arc::clone(&counters), Duration::ZERO)),
        SharedDeviceLoader::default(),
        storer_b,
    );

    leader.enqueue(Box::new(Numbered(0)), ());
    peer.enqueue(Box::new(Numbered(0)), ());

    std::thread::scope(|scope| {
        let h = scope.spawn(|| leader.compile_queued());
        leader_claimed.wait();
        peer.compile_queued();
        h.join().expect("leader should not panic");
    });

    assert!(leader.load(&Numbered(0), &id(0)).is_err());
    assert_eq!(peer.get(&id(0)), Some(&0));
}

/// Poisoned borrowed leader fails only itself while healthy borrowed follower retries locally.
#[test]
#[serial_test::serial(records)]
fn device_poisoned_compiler_abandons_sharing_so_healthy_peer_succeeds() {
    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(2);
    let leader_claimed = Arc::new(Barrier::new(2));
    let (storer_a, _) = memory_storer("poison-borrowed");
    let (storer_b, _) = memory_storer("poison-borrowed");

    let mut c_leader = default_compiler(Arc::clone(&counters), Duration::from_millis(25));
    c_leader.failing_device_poison = Some(0);
    *c_leader.on_first_lower.lock().unwrap() = Some(Arc::clone(&leader_claimed));

    let mut leader = open_shared_loader(
        "cuda/ptx_sm90-llvm-tc-ibv",
        service.clone(),
        Arc::new(c_leader),
        SharedDeviceLoader::default(),
        storer_a,
    );
    let mut follower = open_shared_loader(
        "cuda/ptx_sm90-llvm-tc-ibv",
        service,
        Arc::new(default_compiler(Arc::clone(&counters), Duration::ZERO)),
        SharedDeviceLoader::default(),
        storer_b,
    );

    let (leader_result, follower_result) = std::thread::scope(|scope| {
        let leader_handle = scope.spawn(|| leader.load(&Numbered(0), &id(0)));
        leader_claimed.wait();
        let follower_result = follower.load(&Numbered(0), &id(0));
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

/// At `worker_count == 1`, multiple queued kernels plus a borrowed `load` lowering to identical
/// `reusable_source` finalize once with zero worker deadlock, both with and without persistence.
#[test]
#[serial_test::serial(records)]
fn shared_cpp_source_non_blocking_continuation_at_parallelism_one() {
    for persists in [false, true] {
        let counters = SharedCounters::new();
        let service = CompilationService::with_worker_count(1);
        let mut compiler = default_compiler(Arc::clone(&counters), Duration::from_millis(5));
        compiler.shared_source = true;

        let storer = if persists {
            memory_storer("cpp-p1-persisted").0
        } else {
            ArtifactStorer::open(&PersistenceSpec::Disabled)
        };
        let mut loader = open_shared_loader(
            if persists {
                "cuda/cpp-p1-persisted"
            } else {
                "cuda/cpp-p1-disabled"
            },
            service,
            Arc::new(compiler),
            SharedDeviceLoader::default(),
            storer,
        );

        for number in 0..3u32 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        assert!(loader.load(&Numbered(3), &id(3)).is_ok());

        for number in 0..4u32 {
            assert!(loader.get(&id(number)).is_some());
        }
        assert_eq!(
            counters.finalized.load(Ordering::SeqCst),
            1,
            "persists={persists}: shared source should finalize once at parallelism 1"
        );
    }
}

/// `decode_stored` returning `None` purges the corrupted entry and falls back to fresh compile.
#[test]
#[serial_test::serial(records)]
fn corrupted_stored_artifact_is_purged_and_recompiled() {
    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(2);
    let (storer, mut inspect_store) = memory_storer("corrupted-entry");
    let key = KernelCacheKey::new(&Numbered(5).id(), BuildStamp::current());
    inspect_store.insert(key, 999).unwrap();

    let mut compiler = default_compiler(Arc::clone(&counters), Duration::ZERO);
    compiler.corrupt_stored_value = Some(999);
    let mut loader = open_shared_loader(
        "cpu/corrupt-test",
        service,
        Arc::new(compiler),
        SharedDeviceLoader::default(),
        storer,
    );

    assert_eq!(loader.load(&Numbered(5), &id(5)).unwrap(), 5);
    assert_eq!(counters.lowered.load(Ordering::SeqCst), 1);
    assert_eq!(inspect_store.get_mut(&key).copied(), Some(5));
}

/// Calling borrowed `KernelLoader::load(&dyn CubeKernel)` while queued owned kernels occupy the
/// single worker finishes cleanly with zero deadlock.
#[test]
#[serial_test::serial(records)]
fn borrowed_load_with_non_empty_queue_at_parallelism_one_no_deadlock() {
    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(1);
    let mut loader = open_shared_loader(
        "hip/borrowed-p1",
        service,
        Arc::new(default_compiler(
            Arc::clone(&counters),
            Duration::from_millis(10),
        )),
        SharedDeviceLoader::default(),
        ArtifactStorer::open(&PersistenceSpec::Disabled),
    );
    for number in 0..4u32 {
        loader.enqueue(Box::new(Numbered(number)), ());
    }
    assert_eq!(loader.load(&Numbered(4), &id(4)).unwrap(), 4);
    for number in 0..5u32 {
        assert_eq!(loader.get(&id(number)), Some(&number));
    }
}

/// Panic inside `compile_ir`, `compile_artifact`, or `prepare` converts to
/// `CompilationError::Generic`, keeps the worker pool healthy, and loads all sibling kernels.
#[test]
#[serial_test::serial(records)]
fn compiler_panic_contained_fails_only_panicking_kernel() {
    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(2);
    let mut compiler = default_compiler(Arc::clone(&counters), Duration::ZERO);
    compiler.panicking_ir = Some(1);
    compiler.panicking_artifact = Some(2);

    let mut loader = open_shared_loader(
        "hip/panic-contained",
        service,
        Arc::new(compiler),
        SharedDeviceLoader::default(),
        ArtifactStorer::open(&PersistenceSpec::Disabled),
    );
    for number in 0..4u32 {
        loader.enqueue(Box::new(Numbered(number)), ());
    }
    loader.compile_queued();

    assert_eq!(loader.get(&id(0)), Some(&0));
    assert_eq!(loader.get(&id(3)), Some(&3));
    let err1 = loader.load(&Numbered(1), &id(1)).unwrap_err();
    let err2 = loader.load(&Numbered(2), &id(2)).unwrap_err();
    assert!(alloc::format!("{err1}").contains("ir panic for 1"));
    assert!(alloc::format!("{err2}").contains("artifact panic for 2"));
    // Worker pool stays healthy for subsequent batches.
    assert_eq!(loader.load(&Numbered(4), &id(4)).unwrap(), 4);
}

/// Leader `DeviceLoader::load` failure causes a healthy follower's `confirm_loaded` to persist
/// exactly once, and an environment switch persists into the new environment as well.
#[test]
#[serial_test::serial(records)]
fn follower_persists_when_leader_load_fails_or_env_switches() {
    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(2);
    let leader_entered = Arc::new(Barrier::new(2));
    let (storer_a, mut inspect_store) = memory_storer("leader-load-fail");
    let (storer_b, _) = memory_storer("leader-load-fail");

    let c_leader = default_compiler(Arc::clone(&counters), Duration::from_millis(40));
    *c_leader.on_first_lower.lock().unwrap() = Some(Arc::clone(&leader_entered));
    let mut leader = open_shared_loader(
        "hip/leader-fail-load",
        service.clone(),
        Arc::new(c_leader),
        SharedDeviceLoader {
            reject_load: Some(0),
        },
        storer_a,
    );

    let mut follower = open_shared_loader(
        "hip/leader-fail-load",
        service,
        Arc::new(default_compiler(Arc::clone(&counters), Duration::ZERO)),
        SharedDeviceLoader::default(),
        storer_b,
    );

    let (leader_res, follower_res) = std::thread::scope(|scope| {
        let h = scope.spawn(|| leader.load(&Numbered(0), &id(0)));
        leader_entered.wait();
        let res = follower.load(&Numbered(0), &id(0));
        (h.join().expect("leader should not panic"), res)
    });

    assert!(leader_res.is_err());
    assert_eq!(follower_res.unwrap(), 0);
    let key0 = KernelCacheKey::new(&Numbered(0).id(), BuildStamp::current());
    assert_eq!(inspect_store.get_mut(&key0).copied(), Some(0));
    assert_eq!(
        counters.lowered.load(Ordering::SeqCst),
        1,
        "follower should share leader's artifact and persist after leader's load rejects it"
    );
}

/// When the active environment generation switches between leader confirmation and follower
/// confirmation, the follower persists the shared artifact into the new environment as well.
#[test]
#[cfg(compilation_cache)]
#[serial_test::serial(records)]
fn follower_persists_again_when_environment_generation_switches() {
    use super::super::server::{InFlightKernelKey, ScopeTracker};

    let root_a = tempfile::tempdir().unwrap();
    let root_b = tempfile::tempdir().unwrap();
    cubecl_environment::environment::set_root(root_a.path());

    let by_kernel = Store::new(
        StoreOptions::new()
            .storage(Namespace::new("env-switch-kernels"))
            .cache(CacheOption::Lazy),
    );
    let tracker = Arc::new(ScopeTracker::<u32, u32>::new(ArtifactStorer::with_stores(
        Some(by_kernel),
        None,
        BuildStamp::current(),
    )));
    let cache_key = KernelCacheKey::new(&Numbered(7).id(), BuildStamp::current());
    let slot_key = InFlightKernelKey {
        environment_generation: Some(cubecl_environment::environment::generation()),
        cache_key,
    };

    let (mut r_leader, mut r_follower) =
        tracker.insert_ready_slot_for_test(slot_key, Arc::new(7), 2);
    assert!(r_leader.confirm_loaded(|value| Some(*value)));
    assert!(
        !r_leader.confirm_loaded(|value| Some(*value)),
        "re-confirming the same receipt should be a no-op"
    );

    // Switch environment root so generation advances; follower must persist into root_b.
    cubecl_environment::environment::set_root(root_b.path());
    assert!(
        r_follower.confirm_loaded(|value| Some(*value)),
        "follower should persist into the newly activated environment"
    );

    drop(r_leader);
    drop(r_follower);
    assert_eq!(tracker.active_slot_counts().kernel_count, 0);

    let mut verify = Store::<KernelCacheKey, u32>::new(
        StoreOptions::new()
            .storage(Namespace::new("env-switch-kernels"))
            .cache(CacheOption::Lazy),
    );
    assert_eq!(verify.get_mut(&cache_key).copied(), Some(7));
}

/// A shared-source finalization failure propagates to a peer following one of the waiting jobs.
#[test]
#[serial_test::serial(records)]
fn shared_source_failure_propagates_to_peer_following_waiting_job() {
    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(2);
    let leader_claimed = Arc::new(Barrier::new(2));
    let (storer_a, _) = memory_storer("src-fail-peer");
    let (storer_b, _) = memory_storer("src-fail-peer");

    let mut c_leader = default_compiler(Arc::clone(&counters), Duration::from_millis(15));
    c_leader.shared_source = true;
    c_leader.failing_finalize = true;
    *c_leader.on_first_lower.lock().unwrap() = Some(Arc::clone(&leader_claimed));
    let mut leader = open_shared_loader(
        "hip/gfx1201-cpp-fail",
        service.clone(),
        Arc::new(c_leader),
        SharedDeviceLoader::default(),
        storer_a,
    );
    leader.enqueue(Box::new(Numbered(0)), ());
    leader.enqueue(Box::new(Numbered(1)), ());

    let mut c_peer = default_compiler(Arc::clone(&counters), Duration::from_millis(15));
    c_peer.shared_source = true;
    c_peer.failing_finalize = true;
    let mut peer = open_shared_loader(
        "hip/gfx1201-cpp-fail",
        service,
        Arc::new(c_peer),
        SharedDeviceLoader::default(),
        storer_b,
    );

    let peer_result = std::thread::scope(|scope| {
        let leader_handle = scope.spawn(|| leader.compile_queued());
        leader_claimed.wait();
        let res = peer.load(&Numbered(1), &id(1));
        leader_handle
            .join()
            .expect("leader thread should not panic");
        res
    });

    assert!(peer_result.is_err());
    assert_eq!(counters.finalized.load(Ordering::SeqCst), 1);
}

/// Targets without persistent storage still deduplicate concurrent active compilations.
#[test]
#[serial_test::serial(records)]
fn track_compilations_deduplicates_without_persistence() {
    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(2);
    let barrier = Arc::new(Barrier::new(2));
    let kernel_count = 4u32;

    let mut loaders: Vec<_> = (0..2)
        .map(|_| {
            let mut loader = open_shared_loader(
                "hip/no-persist-dedup",
                service.clone(),
                Arc::new(default_compiler(
                    Arc::clone(&counters),
                    Duration::from_millis(15),
                )),
                SharedDeviceLoader::default(),
                ArtifactStorer::open(&PersistenceSpec::Disabled),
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
                barrier.wait();
                loader.compile_queued();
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

/// A corrupted source-indexed stored artifact is purged from both stores and freshly finalized.
#[test]
#[serial_test::serial(records)]
fn corrupted_source_stored_artifact_is_purged_and_recompiled() {
    let counters = SharedCounters::new();
    let service = CompilationService::with_worker_count(2);
    let (mut storer, mut inspect_store) = memory_storer("corrupted-source-entry");
    let stale_key = KernelCacheKey::new(&Numbered(9).id(), BuildStamp::current());
    assert!(storer.store(stale_key, 999, Some("shared")));

    let mut compiler = default_compiler(Arc::clone(&counters), Duration::ZERO);
    compiler.shared_source = true;
    compiler.corrupt_stored_value = Some(999);
    let mut loader = open_shared_loader(
        "cuda/corrupt-source-test",
        service,
        Arc::new(compiler),
        SharedDeviceLoader::default(),
        storer,
    );

    assert_eq!(loader.load(&Numbered(5), &id(5)).unwrap(), 5);
    assert_eq!(counters.finalized.load(Ordering::SeqCst), 1);
    assert_eq!(
        inspect_store.get_mut(&stale_key).copied(),
        None,
        "corrupted prior kernel entry should be purged"
    );
    let fresh_key = KernelCacheKey::new(&Numbered(5).id(), BuildStamp::current());
    assert_eq!(inspect_store.get_mut(&fresh_key).copied(), Some(5));
}

/// Dropping a `StoreHit` receipt with a reusable source while a fresh `Compiling` source slot
/// for the same source has an attached resumer keeps the live slot intact so all kernels finish.
#[test]
#[serial_test::serial(records)]
fn store_hit_receipt_drop_preserves_live_compiling_source_slot() {
    use super::super::server::{
        BatchReceiver, CompletedItem, ScopeTracker, SubmissionOptions, TaskDispatcher,
    };

    let counters = SharedCounters::new();
    let (mut storer, _) = memory_storer("store-hit-vs-compiling");
    // Seed a prior-build entry for `"shared"` so kernel 0 takes and purges it via `StoreHit`,
    // leaving the store empty for kernel 1 to open a fresh `Compiling` source slot while kernel 0
    // still holds its `StoreHit` receipt.
    let prior_build = BuildStamp {
        hash: BuildStamp::current().hash.wrapping_add(1),
    };
    let prior_key = KernelCacheKey::new(&Numbered(9).id(), prior_build);
    assert!(storer.store(prior_key, 90, Some("shared")));
    storer.set_built_by(BuildStamp::current());

    let finalize_entered = Arc::new(Barrier::new(2));
    let release_finalize = Arc::new(Barrier::new(2));

    struct GatedSharedCompiler {
        counters: Arc<SharedCounters>,
        finalize_entered: Arc<Barrier>,
        release_finalize: Arc<Barrier>,
    }

    impl ArtifactCompiler for GatedSharedCompiler {
        type Variant = ();
        type Lowered = (u32, String);
        type Artifact = u32;
        type Stored = u32;

        fn compile_ir(
            &self,
            _kernel: &dyn CubeKernel,
            id: &ArtifactId<()>,
            _recording: &mut CompilationRecording,
            _logger: &ServerLogger,
        ) -> Result<(u32, String), LaunchError> {
            self.counters.lowered.fetch_add(1, Ordering::SeqCst);
            let number = (0..16)
                .find(|number| Numbered(*number).id() == id.kernel)
                .expect("kernel number should match Numbered");
            Ok((number, String::from("shared")))
        }

        fn reusable_source(lowered: &(u32, String)) -> Option<&str> {
            Some(lowered.1.as_str())
        }

        fn compile_artifact(
            &self,
            _id: &ArtifactId<()>,
            lowered: (u32, String),
        ) -> Result<u32, LaunchError> {
            self.counters.finalized.fetch_add(1, Ordering::SeqCst);
            self.finalize_entered.wait();
            self.release_finalize.wait();
            Ok(lowered.0)
        }

        fn decode_stored(&self, _id: &ArtifactId<()>, stored: u32) -> Option<u32> {
            Some(stored)
        }
    }

    let tracker = Arc::new(ScopeTracker::<u32, u32>::new(storer));
    let dispatcher = Arc::new(TaskDispatcher::with_worker_count(3));
    let compiler = Arc::new(GatedSharedCompiler {
        counters: Arc::clone(&counters),
        finalize_entered: Arc::clone(&finalize_entered),
        release_finalize: Arc::clone(&release_finalize),
    });
    let preparer = Arc::new(DirectPreparation::<(), u32>::new());
    let logger = Arc::new(ServerLogger::default());
    let options = SubmissionOptions {
        skip_prepare_on_spill: false,
        capture_code: false,
    };

    // 1. Kernel 0 hits `StoreHit` on `"shared"`, purging the prior-build entry and returning a
    //    `Ready` item whose `CompilationReceipt` carries `source: Some("shared")` with no
    //    counted source-slot hold. Keep `receipt_0` alive until the fresh `Compiling` slot exists.
    let item_0 = tracker.track_borrowed(
        0,
        id(0),
        &Numbered(0),
        Arc::clone(&compiler),
        Arc::clone(&preparer),
        Arc::clone(&logger),
        &dispatcher,
        options,
    );
    let receipt_0 = match item_0 {
        CompletedItem::Ready {
            artifact, receipt, ..
        } => {
            assert_eq!(*artifact, 90);
            receipt
        }
        _ => panic!("kernel 0 should hit prior-build source store entry"),
    };

    // 2. Kernel 1 lowers `"shared"`, misses the now-empty store, opens a fresh `Compiling`
    //    `SourceSlotKeeper`, and blocks inside `compile_artifact`.
    let (tx_12, mut rx_12) = BatchReceiver::<u32, u32, ()>::channel_with_expected_count(2);
    tracker.track_owned(
        0,
        id(1),
        super::super::SharedKernel::from(Box::new(Numbered(1)) as Box<dyn CubeKernel>),
        Arc::clone(&compiler),
        Arc::clone(&preparer),
        Arc::clone(&logger),
        &dispatcher,
        options,
        tx_12.clone(),
    );
    finalize_entered.wait();

    // 3. Kernel 2 lowers `"shared"` and attaches as a waiting `SourceResumer` on kernel 1's
    //    `Compiling` source slot.
    tracker.track_owned(
        1,
        id(2),
        super::super::SharedKernel::from(Box::new(Numbered(2)) as Box<dyn CubeKernel>),
        Arc::clone(&compiler),
        Arc::clone(&preparer),
        Arc::clone(&logger),
        &dispatcher,
        options,
        tx_12,
    );
    while counters.lowered.load(Ordering::SeqCst) < 3 {
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(20));

    // 4. Drop kernel 0's uncounted `StoreHit` receipt while kernel 1's `Compiling` slot is active.
    drop(receipt_0);
    assert_eq!(
        tracker.active_slot_counts().source_count,
        1,
        "dropping StoreHit receipt should not remove the live Compiling source slot"
    );

    // 5. Release kernel 1 so it finishes finalizing and wakes kernel 2's resumer.
    release_finalize.wait();

    let first = rx_12
        .next_completed()
        .expect("first kernel in batch should complete");
    let second = rx_12
        .next_completed()
        .expect("resumer kernel in batch should complete");
    assert!(matches!(first, CompletedItem::Ready { .. }));
    assert!(matches!(second, CompletedItem::Ready { .. }));
    assert_eq!(
        counters.finalized.load(Ordering::SeqCst),
        1,
        "fresh compiling source slot should serve both kernel 1 and resumer kernel 2"
    );
}

/// When a source leader hits a device-local failure (`DevicePoisoned`) while a cancelled
/// `SourceResumer` for `K_B` has a live owned peer on `K_B`, the live peer is promoted cleanly
/// and succeeds instead of hitting `RetryLocally`.
#[test]
#[serial_test::serial(records)]
fn cancelled_source_resumer_promotes_live_owned_peer_on_device_local_source_failure() {
    use super::super::server::{BatchReceiver, ScopeTracker, SubmissionOptions, TaskDispatcher};

    let counters = SharedCounters::new();
    let tracker = Arc::new(ScopeTracker::<u32, u32>::new(ArtifactStorer::open(
        &PersistenceSpec::Disabled,
    )));
    let dispatcher = Arc::new(TaskDispatcher::with_worker_count(3));
    let finalize_entered = Arc::new(Barrier::new(2));
    let release_finalize = Arc::new(Barrier::new(2));

    struct GatedSourceCompiler {
        counters: Arc<SharedCounters>,
        finalize_entered: Arc<Barrier>,
        release_finalize: Arc<Barrier>,
        fail_poison_on_finalize: bool,
    }

    impl ArtifactCompiler for GatedSourceCompiler {
        type Variant = ();
        type Lowered = (u32, String);
        type Artifact = u32;
        type Stored = u32;

        fn compile_ir(
            &self,
            _kernel: &dyn CubeKernel,
            id: &ArtifactId<()>,
            _recording: &mut CompilationRecording,
            _logger: &ServerLogger,
        ) -> Result<(u32, String), LaunchError> {
            self.counters.lowered.fetch_add(1, Ordering::SeqCst);
            let number = (0..16)
                .find(|number| Numbered(*number).id() == id.kernel)
                .expect("kernel number should match Numbered");
            Ok((number, String::from("shared")))
        }

        fn reusable_source(lowered: &(u32, String)) -> Option<&str> {
            Some(lowered.1.as_str())
        }

        fn compile_artifact(
            &self,
            _id: &ArtifactId<()>,
            lowered: (u32, String),
        ) -> Result<u32, LaunchError> {
            self.counters.finalized.fetch_add(1, Ordering::SeqCst);
            if self.fail_poison_on_finalize && lowered.0 == 0 {
                self.finalize_entered.wait();
                self.release_finalize.wait();
                return Err(LaunchError::CompilationError(
                    CompilationError::DevicePoisoned(crate::driver::DevicePoison::new(
                        "poisoned source leader",
                    )),
                ));
            }
            Ok(lowered.0)
        }
    }

    let options = SubmissionOptions {
        skip_prepare_on_spill: false,
        capture_code: false,
    };
    let preparer = Arc::new(DirectPreparation::<(), u32>::new());
    let logger = Arc::new(ServerLogger::default());

    let leader_compiler = Arc::new(GatedSourceCompiler {
        counters: Arc::clone(&counters),
        finalize_entered: Arc::clone(&finalize_entered),
        release_finalize: Arc::clone(&release_finalize),
        fail_poison_on_finalize: true,
    });
    let peer_compiler = Arc::new(GatedSourceCompiler {
        counters: Arc::clone(&counters),
        finalize_entered: Arc::clone(&finalize_entered),
        release_finalize: Arc::clone(&release_finalize),
        fail_poison_on_finalize: false,
    });

    // 1. Submit K_A (kernel 0) as the source leader and wait until it enters `compile_artifact`.
    let (tx_a, mut rx_a) = BatchReceiver::<u32, u32, ()>::channel_with_expected_count(1);
    tracker.track_owned(
        0,
        id(0),
        super::super::SharedKernel::from(Box::new(Numbered(0)) as Box<dyn CubeKernel>),
        Arc::clone(&leader_compiler),
        Arc::clone(&preparer),
        Arc::clone(&logger),
        &dispatcher,
        options,
        tx_a,
    );
    finalize_entered.wait();

    // 2. Submit K_B (kernel 1) from batch 1; it lowers to `"shared"` and attaches as a
    //    `SourceResumer` on `"shared"`.
    let (tx_b1, rx_b1) = BatchReceiver::<u32, u32, ()>::channel_with_expected_count(1);
    tracker.track_owned(
        0,
        id(1),
        super::super::SharedKernel::from(Box::new(Numbered(1)) as Box<dyn CubeKernel>),
        Arc::clone(&peer_compiler),
        Arc::clone(&preparer),
        Arc::clone(&logger),
        &dispatcher,
        options,
        tx_b1,
    );
    // Wait until K_B has lowered and attached as a SourceResumer (2 lowers total).
    while counters.lowered.load(Ordering::SeqCst) < 2 {
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(20));

    // 3. Submit a live owned peer for K_B (kernel 1) from batch 2, which attaches to K_B's
    //    `KernelSlotKeeper` with an owned `FallbackCompiler`.
    let (tx_b2, mut rx_b2) = BatchReceiver::<u32, u32, ()>::channel_with_expected_count(1);
    tracker.track_owned(
        0,
        id(1),
        super::super::SharedKernel::from(Box::new(Numbered(1)) as Box<dyn CubeKernel>),
        Arc::clone(&peer_compiler),
        Arc::clone(&preparer),
        Arc::clone(&logger),
        &dispatcher,
        options,
        tx_b2,
    );

    // 4. Cancel batch 1 so K_B's `SourceResumer` is cancelled while peer B2 remains live.
    drop(rx_b1);

    // 5. Release K_A so it returns `DevicePoisoned`.
    release_finalize.wait();

    // K_A receives its `DevicePoisoned` error.
    let item_a = rx_a.next_completed().expect("K_A should complete");
    assert!(matches!(
        item_a,
        super::super::server::CompletedItem::Failed { ref error, .. } if error.is_device_poisoned()
    ));

    // Peer B2 MUST be promoted and complete with `Ready(1)` — NOT `RetryLocally`!
    let item_b2 = rx_b2
        .next_completed()
        .expect("live owned peer B2 should complete cleanly");
    match item_b2 {
        super::super::server::CompletedItem::Ready { artifact, .. } => assert_eq!(*artifact, 1),
        super::super::server::CompletedItem::RetryLocally { .. } => {
            panic!("live owned peer on K_B should be promoted, not sent RetryLocally")
        }
        super::super::server::CompletedItem::Failed { error, .. } => {
            panic!("live owned peer on K_B should succeed, got {error}")
        }
        super::super::server::CompletedItem::Spilled { .. } => {
            panic!("live owned peer on K_B should not spill")
        }
    }
}
