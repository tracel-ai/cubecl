//! Medium tests covering [`KernelLoader`] batch compilation, queueing, spill refusal,
//! statistics settling, recording, work-use tracking, and persistent source caching.
//!
//! Every test serializes on the `records` fixture because compilations interact with the
//! process-wide recording session or environment root.

use alloc::boxed::Box;
use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use cubecl_common::hash::{StableHash, StableHasher};
use cubecl_environment::backtrace::BackTrace;
use cubecl_environment::environment::{BuildStamp, WorkUses};
use cubecl_environment::persistence::{CacheOption, Namespace, Store, StoreOptions};
use cubecl_runtime::execution::{IssuedLaunch, LaunchPurpose};

use super::super::server::ArtifactStorer;
use super::super::{
    ArtifactCompiler, ArtifactId, CompilationError, CompilationRecording, CompilationService,
    DeviceLoader, DirectPreparation, KernelCacheKey, KernelLoader, PersistenceSpec, SpillRefusal,
    SpillReport,
};
use crate::id::KernelId;
use crate::kernel::{CubeKernel, KernelDefinition, KernelMetadata};
use crate::logging::ServerLogger;
use crate::server::LaunchError;

/// The number of the kernel whose compiler reports [`SPILL`].
const SPILLING: u32 = 40;
/// The number of the kernel whose compiler reports nothing of its spills.
const UNREPORTED: u32 = 41;
/// What the compiler reports of [`SPILLING`].
const SPILL: SpillReport = SpillReport {
    spill_store_bytes: 4,
    scratch_bytes: 64,
};
/// A lowering long enough for other threads to pick up the rest of the queue.
const SLOW_LOWERING: core::time::Duration = core::time::Duration::from_millis(20);

pub fn id(number: u32) -> ArtifactId<()> {
    ArtifactId {
        kernel: Numbered(number).id(),
        variant: (),
    }
}

/// A kernel the fake compiler tells apart by its number, and never expands.
#[derive(Debug)]
pub struct Numbered(pub u32);

impl KernelMetadata for Numbered {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().with_info(self.0)
    }

    fn address_type(&self) -> cubecl_ir::ElemType {
        cubecl_ir::ElemType::UInt(cubecl_ir::UIntKind::U32)
    }
}

impl CubeKernel for Numbered {
    fn define(&self) -> KernelDefinition {
        unreachable!("the fake compiler should read the number, not the definition")
    }
}

#[derive(Debug, Default)]
struct FakeCompiler {
    lowered: AtomicUsize,
    failing: Mutex<Option<u32>>,
    panicking: Mutex<Option<u32>>,
    lowering: Mutex<core::time::Duration>,
    threads: Mutex<BTreeSet<String>>,
    shared_source: AtomicBool,
    finalized: AtomicUsize,
    refusing: AtomicBool,
    persist_only_with_source: AtomicBool,
    lowered_on: Mutex<alloc::collections::BTreeMap<u32, String>>,
    finalized_on: Mutex<alloc::collections::BTreeMap<u32, String>>,
    unloaded_in_flight: Option<Arc<(AtomicUsize, AtomicUsize)>>,
}

impl FakeCompiler {
    fn lowered(&self) -> usize {
        self.lowered.load(Ordering::Relaxed)
    }

    fn record_in_flight_start(&self) {
        let Some(counters) = &self.unloaded_in_flight else {
            return;
        };
        let current = counters.0.fetch_add(1, Ordering::AcqRel) + 1;
        counters.1.fetch_max(current, Ordering::AcqRel);
    }
}

impl ArtifactCompiler for FakeCompiler {
    type Variant = ();
    type Lowered = (u32, Option<String>);
    type Artifact = u32;
    type Stored = u32;

    fn compile_ir(
        &self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<()>,
        _recording: &mut CompilationRecording,
        _logger: &ServerLogger,
    ) -> Result<(u32, Option<String>), LaunchError> {
        self.lowered.fetch_add(1, Ordering::Relaxed);
        self.threads
            .lock()
            .unwrap()
            .insert(alloc::format!("{:?}", std::thread::current().id()));
        let delay = *self.lowering.lock().unwrap();
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }

        let number = (0..64)
            .find(|number| Numbered(*number).id() == id.kernel)
            .expect("a numbered kernel");
        assert_eq!(kernel.id(), id.kernel);
        self.lowered_on
            .lock()
            .unwrap()
            .insert(number, alloc::format!("{:?}", std::thread::current().id()));
        if *self.panicking.lock().unwrap() == Some(number) {
            panic!("kernel {number} panicked");
        }
        if *self.failing.lock().unwrap() == Some(number) {
            return Err(LaunchError::Unknown {
                reason: "refused".into(),
                backtrace: BackTrace::capture(),
            });
        }
        Ok((
            number,
            self.shared_source
                .load(Ordering::Relaxed)
                .then(|| "shared".into()),
        ))
    }

    fn reusable_source(lowered: &(u32, Option<String>)) -> Option<&str> {
        lowered.1.as_deref()
    }

    fn spill_report(artifact: &u32) -> Option<SpillReport> {
        match *artifact {
            SPILLING => Some(SPILL),
            UNREPORTED => None,
            _ => Some(SpillReport {
                spill_store_bytes: 0,
                scratch_bytes: 64,
            }),
        }
    }

    fn compile_artifact(
        &self,
        _id: &ArtifactId<()>,
        lowered: (u32, Option<String>),
    ) -> Result<u32, LaunchError> {
        self.finalized.fetch_add(1, Ordering::Relaxed);
        self.finalized_on.lock().unwrap().insert(
            lowered.0,
            alloc::format!("{:?}", std::thread::current().id()),
        );
        if self.refusing.load(Ordering::Relaxed) {
            return Err(LaunchError::Unknown {
                reason: "refused".into(),
                backtrace: BackTrace::capture(),
            });
        }
        self.record_in_flight_start();
        Ok(lowered.0)
    }

    fn encode_stored(&self, artifact: &u32) -> Option<u32> {
        if self.persist_only_with_source.load(Ordering::Relaxed)
            && !self.shared_source.load(Ordering::Relaxed)
        {
            return None;
        }
        Some(*artifact)
    }

    fn decode_stored(&self, _id: &ArtifactId<()>, stored: u32) -> Option<u32> {
        Some(stored)
    }
}

#[derive(Debug, Default)]
struct FakeLoader {
    rejecting: Option<u32>,
    unloaded_in_flight: Option<Arc<(AtomicUsize, AtomicUsize)>>,
    load_delay: core::time::Duration,
}

impl FakeLoader {
    fn wait_load_delay(&self) {
        if !self.load_delay.is_zero() {
            std::thread::sleep(self.load_delay);
        }
    }

    fn record_in_flight_finish(&self) {
        if let Some(counters) = &self.unloaded_in_flight {
            counters.0.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl DeviceLoader for FakeLoader {
    type Compiler = FakeCompiler;
    type Preparer = DirectPreparation<(), u32>;
    type Loaded = u32;

    fn load(
        &mut self,
        loaded: &ArtifactId<()>,
        _prepared: (),
        artifact: &u32,
    ) -> Result<u32, CompilationError> {
        self.wait_load_delay();
        self.record_in_flight_finish();
        match self.rejecting.is_some_and(|number| *loaded == id(number)) {
            true => Err(CompilationError::Validation {
                reason: "rejected".into(),
                backtrace: BackTrace::capture(),
            }),
            false => Ok(*artifact),
        }
    }
}

struct TestRig {
    loader: KernelLoader<FakeLoader>,
    compiler: Arc<FakeCompiler>,
    by_source: Store<StableHash, KernelCacheKey>,
    by_kernel: Store<KernelCacheKey, u32>,
}

fn rig(parallelism: usize) -> (TestRig, Store<StableHash, ()>) {
    static LOADERS: AtomicUsize = AtomicUsize::new(0);
    let number = LOADERS.fetch_add(1, Ordering::Relaxed);

    let compiler = Arc::new(FakeCompiler::default());
    compiler
        .persist_only_with_source
        .store(true, Ordering::Relaxed);

    let kernel_ns = Namespace::from(alloc::format!("fake-kernels-{number}"));
    let source_ns = Namespace::from(alloc::format!("fake-sources-{number}"));
    let make_kernel_store = || {
        Store::new(
            StoreOptions::new()
                .shared_memory(kernel_ns.clone())
                .cache(CacheOption::Lazy),
        )
    };
    let make_source_store = || {
        Store::new(
            StoreOptions::new()
                .shared_memory(source_ns.clone())
                .cache(CacheOption::Lazy),
        )
    };
    let storer = ArtifactStorer::with_stores(
        Some(make_kernel_store()),
        Some(make_source_store()),
        BuildStamp::current(),
    );

    let work_ns = Namespace::from(alloc::format!("work-launches-{number}"));
    let make_work_store = || {
        Store::new(
            StoreOptions::new()
                .shared_memory(work_ns.clone())
                .cache(CacheOption::Lazy),
        )
    };

    let loader = KernelLoader::open_for_test(
        Arc::clone(&compiler),
        Arc::new(DirectPreparation::new()),
        FakeLoader::default(),
        None,
        storer,
        Some(WorkUses::from_store(make_work_store())),
        SpillRefusal {
            everywhere: false,
            in_races: false,
        },
        Arc::new(ServerLogger::default()),
        CompilationService::with_worker_count(parallelism),
    );
    (
        TestRig {
            loader,
            compiler,
            by_source: make_source_store(),
            by_kernel: make_kernel_store(),
        },
        make_work_store(),
    )
}

fn simple_rig(parallelism: usize) -> TestRig {
    rig(parallelism).0
}

/// Nothing compiles before something asks: queuing is free, and a load compiles the queue with
/// the kernel it asked for.
#[test]
#[serial_test::serial(records)]
fn a_load_compiles_the_queue() {
    let mut r = simple_rig(8);
    for number in 0..3 {
        r.loader.enqueue(Box::new(Numbered(number)), ());
    }
    assert_eq!(r.compiler.lowered(), 0, "queuing compiles nothing");

    assert_eq!(r.loader.load(&Numbered(3), &id(3)).unwrap(), 3);
    assert_eq!(r.compiler.lowered(), 4, "the queue compiled with it");
    for number in 0..3 {
        assert_eq!(r.loader.get(&id(number)), Some(&number));
    }
}

#[test]
#[serial_test::serial(records)]
fn try_load_loaded_returns_none_when_missing() {
    let mut r = simple_rig(2);
    assert!(r.loader.try_load_loaded(&Numbered(1), &id(1)).is_none());
}

#[test]
#[serial_test::serial(records)]
fn try_load_loaded_returns_loaded_kernel_when_queue_empty() {
    let mut r = simple_rig(2);
    IssuedLaunch::unrecorded(LaunchPurpose::Work).run(|| {
        assert_eq!(r.loader.load(&Numbered(1), &id(1)).unwrap(), 1);
        assert_eq!(
            r.loader
                .try_load_loaded(&Numbered(1), &id(1))
                .expect("loaded kernel should hit cache")
                .expect("loaded kernel should succeed"),
            1
        );
    });
}

#[test]
#[serial_test::serial(records)]
fn try_load_loaded_returns_none_when_queue_non_empty() {
    let mut r = simple_rig(2);
    IssuedLaunch::unrecorded(LaunchPurpose::Work).run(|| {
        assert_eq!(r.loader.load(&Numbered(1), &id(1)).unwrap(), 1);
        r.loader.enqueue(Box::new(Numbered(2)), ());
        assert_eq!(r.loader.queue_state().queued_count, 1);
        assert!(r.loader.try_load_loaded(&Numbered(1), &id(1)).is_none());
    });
}

#[test]
#[serial_test::serial(records)]
fn queue_state_counts_unique_unloaded_kernels() {
    let mut r = simple_rig(2);
    IssuedLaunch::unrecorded(LaunchPurpose::Work).run(|| {
        assert_eq!(r.loader.load(&Numbered(1), &id(1)).unwrap(), 1);
        r.loader.enqueue(Box::new(Numbered(1)), ());
        r.loader.enqueue(Box::new(Numbered(2)), ());
        r.loader.enqueue(Box::new(Numbered(2)), ());
        r.loader.enqueue(Box::new(Numbered(3)), ());
        assert_eq!(r.loader.queue_state().queued_count, 2);

        r.loader.compile_queued();
        assert_eq!(r.loader.queue_state().queued_count, 0);
    });
}

#[test]
#[serial_test::serial(records)]
fn queue_state_reports_configured_parallelism() {
    let r = simple_rig(7);
    assert_eq!(r.loader.queue_state().parallelism_count, 7);
}

#[test]
#[serial_test::serial(records)]
fn a_batch_settles_every_kernel_to_the_collector_that_registered_it() {
    use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

    let mut r = simple_rig(2);
    r.loader.enqueue(Box::new(Numbered(9)), ());
    let collector = StatisticsCollector::new();
    let compile = ProcessModeOverride::new(ProcessMode::CompileOnly, &collector);
    for number in 0..5 {
        r.loader.enqueue(Box::new(Numbered(number)), ());
    }
    r.loader.enqueue(Box::new(Numbered(0)), ());
    core::mem::drop(compile);
    let queued = collector.statistics().compilation;
    assert_eq!((queued.registered_count, queued.settled_count()), (5, 0));

    let tune = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
    r.loader.load(&Numbered(5), &id(5)).unwrap();
    let batch = collector.statistics().compilation;
    assert_eq!(
        (
            batch.registered_count,
            batch.settled_count(),
            batch.failed_count
        ),
        (6, 6, 0),
        "the kernel queued with no override open counts nowhere"
    );
    assert_eq!(batch.compiled_count + batch.loaded_count, 6);

    r.loader.load(&Numbered(5), &id(5)).unwrap();
    assert_eq!(
        collector.statistics().compilation,
        batch,
        "a loaded kernel is not registered again"
    );
    core::mem::drop(tune);
}

fn counted(
    collector: &cubecl_runtime::execution::StatisticsCollector,
) -> (usize, usize, usize, usize, usize) {
    let statistics = collector.statistics().compilation;
    (
        statistics.registered_count,
        statistics.compiled_count,
        statistics.loaded_count,
        statistics.failed_count,
        statistics.refused_count,
    )
}

#[test]
#[serial_test::serial(records)]
fn a_failure_settles_as_failed_and_a_retry_registers_again() {
    use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

    let collector = StatisticsCollector::new();
    let tune = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
    let mut r = simple_rig(4);
    *r.compiler.failing.lock().unwrap() = Some(1);
    for number in 0..3 {
        r.loader.enqueue(Box::new(Numbered(number)), ());
    }
    r.loader.load(&Numbered(3), &id(3)).unwrap();
    assert_eq!(counted(&collector), (4, 3, 0, 1, 0));

    assert!(r.loader.load(&Numbered(1), &id(1)).is_err());
    assert_eq!(counted(&collector), (4, 3, 0, 1, 0), "reported, not tried");
    assert!(r.loader.load(&Numbered(1), &id(1)).is_err());
    assert_eq!(counted(&collector), (5, 3, 0, 2, 0), "tried again");

    *r.compiler.failing.lock().unwrap() = None;
    r.loader.load(&Numbered(1), &id(1)).unwrap();
    assert_eq!(counted(&collector), (6, 4, 0, 2, 0));
    core::mem::drop(tune);
}

#[test]
#[serial_test::serial(records)]
fn kernels_sharing_a_source_settle_with_it() {
    use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

    for (refusing, expected) in [(false, (4, 1, 3, 0, 0)), (true, (4, 0, 0, 4, 0))] {
        let collector = StatisticsCollector::new();
        let tune = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
        let mut r = simple_rig(4);
        r.compiler.shared_source.store(true, Ordering::Relaxed);
        r.compiler.refusing.store(refusing, Ordering::Relaxed);
        for number in 0..3 {
            r.loader.enqueue(Box::new(Numbered(number)), ());
        }
        let _ = r.loader.load(&Numbered(3), &id(3));
        assert_eq!(counted(&collector), expected, "refusing: {refusing}");
        let stored = collector.statistics().compilation.stored_count;
        assert_eq!(stored, if refusing { 0 } else { 4 }, "refusing: {refusing}");
        core::mem::drop(tune);
    }
}

#[test]
#[serial_test::serial(records)]
fn a_refused_kernel_is_counted_beside_its_outcome() {
    use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

    let collector = StatisticsCollector::new();
    let tune = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
    let mut r = simple_rig(4);
    r.loader.loader_mut().rejecting = Some(1);
    for number in 0..3 {
        r.loader.enqueue(Box::new(Numbered(number)), ());
    }
    r.loader.load(&Numbered(3), &id(3)).unwrap();
    assert_eq!(r.loader.get(&id(1)), None);
    assert_eq!(counted(&collector), (4, 4, 0, 0, 1));
    assert_eq!(
        collector.statistics().compilation.stored_count,
        0,
        "a store keeps by source, and these kernels have none"
    );
    core::mem::drop(tune);
}

#[test]
#[serial_test::serial(records)]
fn a_panicking_batch_settles_every_kernel() {
    use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

    let collector = StatisticsCollector::new();
    let tune = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
    let mut r = simple_rig(4);
    *r.compiler.panicking.lock().unwrap() = Some(2);
    for number in 0..4 {
        r.loader.enqueue(Box::new(Numbered(number)), ());
    }
    r.loader.load(&Numbered(4), &id(4)).unwrap();
    let statistics = collector.statistics().compilation;
    assert_eq!(statistics.registered_count, 5);
    assert_eq!(statistics.settled_count(), 5);
    assert_eq!(statistics.failed_count, 1, "only the kernel that panicked");
    assert_eq!(statistics.abandoned_count, 0);
    core::mem::drop(tune);
}

#[test]
#[serial_test::serial(records)]
fn the_queue_compiles_when_asked() {
    let mut r = simple_rig(8);
    for number in 0..3 {
        r.loader.enqueue(Box::new(Numbered(number)), ());
    }
    r.loader.compile_queued();
    assert_eq!(r.compiler.lowered(), 3);
    assert_eq!(r.loader.load(&Numbered(0), &id(0)).unwrap(), 0);
    assert_eq!(r.compiler.lowered(), 3, "nothing left to compile");
}

#[test]
#[serial_test::serial(records)]
fn a_long_queue_compiles_in_one_phase() {
    let mut r = simple_rig(2);
    for number in 0..5 {
        r.loader.enqueue(Box::new(Numbered(number)), ());
    }
    assert_eq!(r.compiler.lowered(), 0, "the queue waits");
    r.loader.load(&Numbered(5), &id(5)).unwrap();
    assert_eq!(r.compiler.lowered(), 6, "with the kernel launched");
}

#[test]
#[serial_test::serial(records)]
fn a_kernel_compiles_once() {
    let mut r = simple_rig(8);
    r.loader.enqueue(Box::new(Numbered(0)), ());
    r.loader.load(&Numbered(0), &id(0)).unwrap();
    r.loader.enqueue(Box::new(Numbered(0)), ());
    r.loader.load(&Numbered(0), &id(0)).unwrap();
    assert_eq!(r.compiler.lowered(), 1);
}

#[test]
#[serial_test::serial(records)]
fn a_failure_is_reported_by_its_own_launch() {
    let mut r = simple_rig(8);
    *r.compiler.failing.lock().unwrap() = Some(1);
    for number in 0..3 {
        r.loader.enqueue(Box::new(Numbered(number)), ());
    }
    r.loader.load(&Numbered(3), &id(3)).unwrap();
    assert_eq!(r.loader.get(&id(0)), Some(&0));
    assert_eq!(r.loader.get(&id(1)), None);
    assert_eq!(r.loader.get(&id(2)), Some(&2));
    assert_eq!(r.compiler.lowered(), 4);

    assert!(r.loader.load(&Numbered(1), &id(1)).is_err());
    assert_eq!(r.compiler.lowered(), 4, "reported, not compiled again");
    assert!(r.loader.load(&Numbered(1), &id(1)).is_err());
    assert_eq!(r.compiler.lowered(), 5, "the next launch tries again");
}

#[test]
#[serial_test::serial(records)]
fn a_spilling_kernel_is_refused_when_spills_are_refused() {
    let mut r = simple_rig(1);
    r.loader.set_spill_refusal(SpillRefusal {
        everywhere: true,
        in_races: false,
    });

    let refused = r.loader.load(&Numbered(SPILLING), &id(SPILLING));
    assert!(matches!(
        refused,
        Err(LaunchError::CompilationError(
            CompilationError::RegisterSpill { report: SPILL, .. }
        ))
    ));
}

#[test]
#[serial_test::serial(records)]
fn a_spilling_kernel_loads_when_spills_are_accepted() {
    let mut r = simple_rig(1);
    let loaded = r.loader.load(&Numbered(SPILLING), &id(SPILLING));
    assert_eq!(loaded.unwrap(), SPILLING);
}

#[test]
#[serial_test::serial(records)]
fn a_refused_kernel_is_not_stored() {
    let mut r = simple_rig(1);
    r.loader.set_spill_refusal(SpillRefusal {
        everywhere: true,
        in_races: false,
    });
    r.compiler.shared_source.store(true, Ordering::Relaxed);

    let refused = r.loader.load(&Numbered(SPILLING), &id(SPILLING));
    assert!(refused.is_err());
    assert!(
        r.by_source
            .get_mut(&StableHasher::hash_one(&"shared"))
            .is_none(),
        "nothing was stored"
    );
}

#[test]
#[serial_test::serial(records)]
fn a_spilling_kernel_from_the_store_is_refused() {
    let mut r = simple_rig(1);
    r.loader.set_spill_refusal(SpillRefusal {
        everywhere: true,
        in_races: false,
    });
    r.compiler.shared_source.store(true, Ordering::Relaxed);
    let key = KernelCacheKey::new(&Numbered(SPILLING).id(), BuildStamp::current());
    r.by_kernel.insert(key, SPILLING).unwrap();
    r.by_source
        .insert(StableHasher::hash_one(&"shared"), key)
        .unwrap();

    let refused = r.loader.load(&Numbered(1), &id(1));
    assert!(matches!(
        refused,
        Err(LaunchError::CompilationError(
            CompilationError::RegisterSpill { .. }
        ))
    ));
}

#[test]
#[serial_test::serial(records)]
fn a_kernel_without_a_report_loads_when_spills_are_refused() {
    let mut r = simple_rig(1);
    r.loader.set_spill_refusal(SpillRefusal {
        everywhere: true,
        in_races: false,
    });

    let loaded = r.loader.load(&Numbered(UNREPORTED), &id(UNREPORTED));
    assert_eq!(loaded.unwrap(), UNREPORTED);
}

fn load_for(
    loader: &mut KernelLoader<FakeLoader>,
    purpose: LaunchPurpose,
    number: u32,
) -> Result<u32, LaunchError> {
    IssuedLaunch::new(purpose).run(|| loader.load(&Numbered(number), &id(number)))
}

fn is_spill_refusal(result: &Result<u32, LaunchError>) -> bool {
    matches!(
        result,
        Err(LaunchError::CompilationError(
            CompilationError::RegisterSpill { report: SPILL, .. }
        ))
    )
}

fn refusing_races(in_races: bool) -> TestRig {
    let mut r = simple_rig(1);
    r.loader.set_spill_refusal(SpillRefusal {
        everywhere: false,
        in_races,
    });
    r
}

#[test]
#[serial_test::serial(records)]
fn a_race_warmup_is_refused_a_spilling_kernel_a_race_runs_it() {
    let mut r = refusing_races(true);

    for _ in 0..2 {
        let refused = load_for(&mut r.loader, LaunchPurpose::RaceWarmup, SPILLING);
        assert!(is_spill_refusal(&refused));
    }
    let loaded = load_for(&mut r.loader, LaunchPurpose::Race, SPILLING);

    assert_eq!(loaded.unwrap(), SPILLING);
    assert_eq!(r.compiler.lowered(), 1, "compiled once");
}

#[test]
#[serial_test::serial(records)]
fn a_race_warmup_loads_a_spilling_kernel_when_races_accept_spills() {
    let mut r = refusing_races(false);
    let loaded = load_for(&mut r.loader, LaunchPurpose::RaceWarmup, SPILLING);
    assert_eq!(loaded.unwrap(), SPILLING);
}

#[test]
#[serial_test::serial(records)]
fn the_work_loads_a_spilling_kernel_when_only_races_refuse_spills() {
    let mut r = refusing_races(true);
    let loaded = load_for(&mut r.loader, LaunchPurpose::Work, SPILLING);
    assert_eq!(loaded.unwrap(), SPILLING);
}

#[test]
#[serial_test::serial(records)]
fn a_kernel_refused_to_a_race_warmup_is_stored() {
    let mut r = refusing_races(true);
    r.compiler.shared_source.store(true, Ordering::Relaxed);

    load_for(&mut r.loader, LaunchPurpose::RaceWarmup, SPILLING).unwrap_err();

    assert!(
        r.by_source
            .get_mut(&StableHasher::hash_one(&"shared"))
            .is_some(),
        "the artifact should be stored"
    );
}

#[test]
#[serial_test::serial(records)]
fn a_queued_kernel_is_refused_to_its_race_s_warmup() {
    let mut r = refusing_races(true);
    IssuedLaunch::new(LaunchPurpose::Race)
        .run(|| r.loader.enqueue(Box::new(Numbered(SPILLING)), ()));
    r.loader.compile_queued();

    let refused = load_for(&mut r.loader, LaunchPurpose::RaceWarmup, SPILLING);

    assert!(is_spill_refusal(&refused));
    assert_eq!(r.compiler.lowered(), 1, "compiled once");
}

#[test]
#[serial_test::serial(records)]
fn a_spilling_kernel_the_work_loaded_is_refused_to_a_race_warmup() {
    let mut r = refusing_races(true);
    load_for(&mut r.loader, LaunchPurpose::Work, SPILLING).unwrap();

    let refused = load_for(&mut r.loader, LaunchPurpose::RaceWarmup, SPILLING);
    assert!(is_spill_refusal(&refused));
}

#[test]
#[serial_test::serial(records)]
fn a_refusal_to_a_race_warmup_leaves_the_works_kernel_loaded() {
    let mut r = refusing_races(true);
    load_for(&mut r.loader, LaunchPurpose::Work, SPILLING).unwrap();
    load_for(&mut r.loader, LaunchPurpose::RaceWarmup, SPILLING).unwrap_err();

    let loaded = load_for(&mut r.loader, LaunchPurpose::Work, SPILLING);
    assert_eq!(loaded.unwrap(), SPILLING);
}

#[test]
#[serial_test::serial(records)]
fn a_stale_failure_compiles_again() {
    let mut r = simple_rig(8);
    *r.compiler.failing.lock().unwrap() = Some(1);
    r.loader.enqueue(Box::new(Numbered(1)), ());
    r.loader.load(&Numbered(0), &id(0)).unwrap();
    r.loader.enqueue(Box::new(Numbered(2)), ());
    r.loader.load(&Numbered(0), &id(0)).unwrap();
    assert_eq!(r.compiler.lowered(), 3);

    *r.compiler.failing.lock().unwrap() = None;
    assert_eq!(r.loader.load(&Numbered(1), &id(1)).unwrap(), 1);
    assert_eq!(r.compiler.lowered(), 4, "compiled again");
}

#[test]
#[serial_test::serial(records)]
fn a_failure_queued_again_is_retried() {
    let mut r = simple_rig(8);
    *r.compiler.failing.lock().unwrap() = Some(1);
    r.loader.enqueue(Box::new(Numbered(1)), ());
    r.loader.load(&Numbered(0), &id(0)).unwrap();
    assert_eq!(r.loader.get(&id(1)), None);

    *r.compiler.failing.lock().unwrap() = None;
    r.loader.enqueue(Box::new(Numbered(1)), ());
    r.loader.compile_queued();
    assert_eq!(r.loader.get(&id(1)), Some(&1));
}

#[test]
#[serial_test::serial(records)]
fn a_panic_fails_only_its_own_kernel() {
    let mut r = simple_rig(4);
    *r.compiler.panicking.lock().unwrap() = Some(2);
    for number in 0..4 {
        r.loader.enqueue(Box::new(Numbered(number)), ());
    }
    r.loader.load(&Numbered(4), &id(4)).unwrap();
    for number in [0, 1, 3] {
        assert_eq!(r.loader.get(&id(number)), Some(&number));
    }
    let err = r
        .loader
        .load(&Numbered(2), &id(2))
        .expect_err("the kernel that panicked fails");
    assert!(
        alloc::format!("{err}").contains("kernel 2 panicked"),
        "the failure keeps the panic's message: {err}"
    );
}

#[test]
#[cfg(persistence)]
#[serial_test::serial(records)]
fn a_batch_is_recorded_beside_its_kernels() {
    use crate::compiler::{CompilationBatchRecord, CompilationRecord};
    use crate::config::RuntimeConfig;
    use cubecl_environment::persistence::Database;
    use cubecl_environment::records::{self, RecordLevel, Records, RecordsConfig};

    struct ResetRecordsOnDrop;
    impl Drop for ResetRecordsOnDrop {
        fn drop(&mut self) {
            records::configure(RecordsConfig {
                level: RecordLevel::Off,
                ..Default::default()
            });
        }
    }

    let root = tempfile::tempdir().unwrap();
    let _ = crate::config::CubeClRuntimeConfig::get();
    cubecl_environment::environment::set_root(root.path());
    let _reset = ResetRecordsOnDrop;
    records::configure(RecordsConfig {
        level: RecordLevel::Basic,
        ..Default::default()
    });

    let mut r = simple_rig(4);
    *r.compiler.lowering.lock().unwrap() = core::time::Duration::from_millis(250);
    r.compiler.shared_source.store(true, Ordering::Relaxed);
    for number in 0..3 {
        r.loader.enqueue(Box::new(Numbered(number)), ());
    }
    r.loader.load(&Numbered(3), &id(3)).unwrap();

    let database = Database::open_active().unwrap();
    let records = Records::new(&database);
    let batches = records.read::<CompilationBatchRecord>();
    let kernels: alloc::vec::Vec<_> = records
        .read::<CompilationRecord>()
        .into_iter()
        .filter(|entry| entry.record.kernel.ends_with("::Numbered"))
        .collect();
    assert_eq!(kernels.len(), 4);
    let matching_batches: alloc::vec::Vec<_> = batches
        .iter()
        .filter(|entry| entry.record.kernels == 4 && entry.record.threads == 4)
        .collect();
    assert_eq!(matching_batches.len(), 1);
    let batch = &matching_batches[0].record;
    let work: core::time::Duration = kernels.iter().map(|kernel| kernel.record.work).sum();
    assert!(
        batch.wall < work,
        "four threads: {:?} of wall for {work:?} of work",
        batch.wall
    );
}

#[test]
#[serial_test::serial(records)]
fn a_failed_source_is_finalized_once() {
    let mut r = simple_rig(8);
    r.compiler.shared_source.store(true, Ordering::Relaxed);
    r.compiler.refusing.store(true, Ordering::Relaxed);
    for number in 0..3 {
        r.loader.enqueue(Box::new(Numbered(number)), ());
    }
    assert!(r.loader.load(&Numbered(3), &id(3)).is_err());
    assert_eq!(r.compiler.finalized.load(Ordering::Relaxed), 1);
    for number in 0..3 {
        assert_eq!(r.loader.get(&id(number)), None);
    }
}

#[test]
#[serial_test::serial(records)]
fn a_kernel_without_a_source_finalizes_where_it_lowered() {
    let mut r = simple_rig(4);
    *r.compiler.lowering.lock().unwrap() = SLOW_LOWERING;
    for number in 0..3 {
        r.loader.enqueue(Box::new(Numbered(number)), ());
    }
    r.loader.load(&Numbered(3), &id(3)).unwrap();
    let lowered = r.compiler.lowered_on.lock().unwrap().clone();
    let finalized = r.compiler.finalized_on.lock().unwrap().clone();
    assert_eq!(lowered.len(), 4);
    assert_eq!(lowered, finalized);
}

#[test]
#[serial_test::serial(records)]
fn a_loaded_kernel_still_compiles_the_queue() {
    let mut r = simple_rig(8);
    r.loader.load(&Numbered(0), &id(0)).unwrap();
    r.loader.enqueue(Box::new(Numbered(1)), ());
    r.loader.load(&Numbered(0), &id(0)).unwrap();
    assert_eq!(r.loader.get(&id(1)), Some(&1));
}

#[test]
#[serial_test::serial(records)]
fn one_source_finalizes_once() {
    let mut r = simple_rig(8);
    r.compiler.shared_source.store(true, Ordering::Relaxed);
    for number in 0..4 {
        r.loader.enqueue(Box::new(Numbered(number)), ());
    }
    r.loader.load(&Numbered(4), &id(4)).unwrap();
    assert_eq!(r.compiler.finalized.load(Ordering::Relaxed), 1);
    for number in 0..5 {
        assert!(r.loader.get(&id(number)).is_some());
    }
}

#[test]
#[serial_test::serial(records)]
fn a_stored_source_serves_the_whole_batch() {
    let mut r = simple_rig(8);
    r.compiler.shared_source.store(true, Ordering::Relaxed);
    let stored_key = KernelCacheKey::new(&Numbered(99).id(), BuildStamp::current());
    r.by_kernel.insert(stored_key, 99).unwrap();
    r.by_source
        .insert(StableHasher::hash_one(&"shared"), stored_key)
        .unwrap();
    for number in 0..2 {
        r.loader.enqueue(Box::new(Numbered(number)), ());
    }
    r.loader.load(&Numbered(2), &id(2)).unwrap();
    assert_eq!(r.compiler.finalized.load(Ordering::Relaxed), 0);
    for number in 0..3 {
        assert_eq!(r.loader.get(&id(number)), Some(&99));
    }
}

/// Without persistent storage, reusable sources still deduplicate within a single batch, while
/// sequential batches finalize independently since nothing is persisted between batches.
#[test]
#[serial_test::serial(records)]
fn without_a_store_each_sequential_batch_finalizes_once() {
    let compiler = Arc::new(FakeCompiler::default());
    compiler.shared_source.store(true, Ordering::Relaxed);
    let mut loader = KernelLoader::open_for_test(
        Arc::clone(&compiler),
        Arc::new(DirectPreparation::new()),
        FakeLoader::default(),
        None,
        ArtifactStorer::open(&PersistenceSpec::Disabled),
        None,
        SpillRefusal {
            everywhere: false,
            in_races: false,
        },
        Arc::new(ServerLogger::default()),
        CompilationService::with_worker_count(8),
    );
    for number in 0..3 {
        loader.enqueue(Box::new(Numbered(number)), ());
    }
    loader.load(&Numbered(3), &id(3)).unwrap();
    assert_eq!(
        compiler.finalized.load(Ordering::Relaxed),
        1,
        "within one batch, in-memory source deduplication finalizes once"
    );

    loader.load(&Numbered(4), &id(4)).unwrap();
    assert_eq!(
        compiler.finalized.load(Ordering::Relaxed),
        2,
        "a later batch without persistence finalizes its own artifact"
    );
}

#[test]
#[serial_test::serial(records)]
fn a_queue_compiles_on_several_threads() {
    let mut r = simple_rig(4);
    *r.compiler.lowering.lock().unwrap() = SLOW_LOWERING;
    for number in 0..8 {
        r.loader.enqueue(Box::new(Numbered(number)), ());
    }
    r.loader.load(&Numbered(8), &id(8)).unwrap();
    let threads = r.compiler.threads.lock().unwrap().len();
    assert!(threads > 1, "lowered on {threads} thread");
}

#[test]
#[serial_test::serial(records)]
fn a_race_load_then_a_work_load_records_the_kernel() {
    let (mut r, mut recorded) = rig(1);
    let kernel = Numbered(0).id().stable_hash();

    IssuedLaunch::new(LaunchPurpose::Race)
        .run(|| r.loader.load(&Numbered(0), &id(0)))
        .unwrap();
    assert!(recorded.get_mut(&kernel).is_none(), "raced only");

    IssuedLaunch::new(LaunchPurpose::Work)
        .run(|| r.loader.load(&Numbered(0), &id(0)))
        .unwrap();
    assert!(recorded.get_mut(&kernel).is_some());
}

#[test]
#[serial_test::serial(records)]
fn a_kernel_queued_is_recorded_for_the_work_only() {
    let (mut r, mut recorded) = rig(1);

    IssuedLaunch::new(LaunchPurpose::Race).run(|| r.loader.enqueue(Box::new(Numbered(1)), ()));
    IssuedLaunch::new(LaunchPurpose::Work).run(|| r.loader.enqueue(Box::new(Numbered(2)), ()));

    assert!(
        recorded.get_mut(&Numbered(1).id().stable_hash()).is_none(),
        "queued for a race"
    );
    assert!(
        recorded.get_mut(&Numbered(2).id().stable_hash()).is_some(),
        "queued for the work"
    );
}

#[test]
#[serial_test::serial(records)]
fn a_queued_work_kernel_that_fails_is_listed_and_a_race_one_is_not() {
    use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

    let collector = StatisticsCollector::new();
    let compile = ProcessModeOverride::new(ProcessMode::CompileOnly, &collector);
    let mut r = simple_rig(2);
    *r.compiler.panicking.lock().unwrap() = Some(1);
    IssuedLaunch::new(LaunchPurpose::Race).run(|| r.loader.enqueue(Box::new(Numbered(1)), ()));
    r.loader.compile_queued();
    assert_eq!(collector.statistics().compilation.failed_count, 1);
    assert!(
        collector.work_failures().is_empty(),
        "a race's failure is its own"
    );

    IssuedLaunch::new(LaunchPurpose::Work).run(|| r.loader.enqueue(Box::new(Numbered(1)), ()));
    r.loader.compile_queued();
    let failures = collector.work_failures();
    assert_eq!(failures.len(), 1, "the work's failure is listed");
    assert_eq!(failures[0].kernel, Numbered(1).id());
    assert!(
        alloc::format!("{}", failures[0].error).contains("kernel 1 panicked"),
        "the failure keeps the panic's message: {}",
        failures[0].error
    );
    core::mem::drop(compile);
}

#[test]
#[serial_test::serial(records)]
fn a_kernel_queued_by_a_race_then_the_work_is_the_works() {
    use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

    let collector = StatisticsCollector::new();
    let compile = ProcessModeOverride::new(ProcessMode::CompileOnly, &collector);
    let mut r = simple_rig(2);
    *r.compiler.failing.lock().unwrap() = Some(1);
    IssuedLaunch::new(LaunchPurpose::Race).run(|| r.loader.enqueue(Box::new(Numbered(1)), ()));
    IssuedLaunch::new(LaunchPurpose::Work).run(|| r.loader.enqueue(Box::new(Numbered(1)), ()));
    r.loader.compile_queued();
    assert_eq!(collector.work_failures().len(), 1);
    core::mem::drop(compile);
}

#[test]
#[serial_test::serial(records)]
fn a_work_load_that_fails_is_listed() {
    use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

    let collector = StatisticsCollector::new();
    let tune = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
    let mut r = simple_rig(1);
    *r.compiler.failing.lock().unwrap() = Some(0);
    let raced = IssuedLaunch::new(LaunchPurpose::Race).run(|| r.loader.load(&Numbered(0), &id(0)));
    assert!(raced.is_err());
    assert!(collector.work_failures().is_empty());
    let worked = IssuedLaunch::new(LaunchPurpose::Work).run(|| r.loader.load(&Numbered(0), &id(0)));
    assert!(worked.is_err());
    assert_eq!(collector.work_failures().len(), 1);
    core::mem::drop(tune);
}

#[test]
#[serial_test::serial(records)]
fn the_work_meeting_a_races_failure_lists_it() {
    use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

    let collector = StatisticsCollector::new();
    let tune = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
    let mut r = simple_rig(2);
    *r.compiler.failing.lock().unwrap() = Some(1);
    IssuedLaunch::new(LaunchPurpose::Race).run(|| r.loader.enqueue(Box::new(Numbered(1)), ()));
    r.loader.compile_queued();
    let provisional =
        IssuedLaunch::new(LaunchPurpose::Provisional).run(|| r.loader.load(&Numbered(1), &id(1)));
    assert!(provisional.is_err());
    assert!(collector.work_failures().is_empty(), "a provisional run's");

    IssuedLaunch::new(LaunchPurpose::Race).run(|| r.loader.enqueue(Box::new(Numbered(1)), ()));
    r.loader.compile_queued();
    let worked = IssuedLaunch::new(LaunchPurpose::Work).run(|| r.loader.load(&Numbered(1), &id(1)));
    assert!(worked.is_err());
    assert_eq!(
        collector.statistics().compilation.failed_count,
        2,
        "reported, not tried"
    );
    assert_eq!(collector.work_failures().len(), 1);
    IssuedLaunch::new(LaunchPurpose::Work).run(|| r.loader.enqueue(Box::new(Numbered(1)), ()));
    r.loader.compile_queued();
    assert_eq!(
        collector.work_failures().len(),
        1,
        "one kernel is listed once, however often the work meets it"
    );
    core::mem::drop(tune);
}

#[test]
#[serial_test::serial(records)]
fn evict_unrecorded_drops_tuning_only_kernels_and_keeps_work_kernels() {
    let mut r = simple_rig(1);

    IssuedLaunch::new(LaunchPurpose::RaceWarmup).run(|| {
        r.loader.load(&Numbered(1), &id(1)).unwrap();
        r.loader.load(&Numbered(2), &id(2)).unwrap();
    });
    IssuedLaunch::new(LaunchPurpose::Work).run(|| {
        r.loader.load(&Numbered(1), &id(1)).unwrap();
    });

    assert_eq!(r.loader.get(&id(1)), Some(&1));
    assert_eq!(r.loader.get(&id(2)), Some(&2));

    r.loader.evict_unrecorded();

    assert_eq!(
        r.loader.get(&id(1)),
        Some(&1),
        "work-launched kernels stay loaded"
    );
    assert_eq!(
        r.loader.get(&id(2)),
        None,
        "tuning-only kernels are evicted"
    );
}

#[test]
#[serial_test::serial(records)]
fn compile_queued_bounds_in_flight_artifacts_to_window() {
    let counters = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
    let compiler = Arc::new(FakeCompiler {
        unloaded_in_flight: Some(Arc::clone(&counters)),
        ..Default::default()
    });
    let loader_backend = FakeLoader {
        rejecting: None,
        unloaded_in_flight: Some(Arc::clone(&counters)),
        load_delay: core::time::Duration::from_millis(5),
    };
    let mut loader = KernelLoader::open_for_test(
        Arc::clone(&compiler),
        Arc::new(DirectPreparation::new()),
        loader_backend,
        None,
        ArtifactStorer::open(&PersistenceSpec::Disabled),
        None,
        SpillRefusal {
            everywhere: false,
            in_races: false,
        },
        Arc::new(ServerLogger::default()),
        CompilationService::with_worker_count(2),
    );

    for number in 0..20 {
        loader.enqueue(Box::new(Numbered(number)), ());
    }
    loader.compile_queued();

    assert_eq!(compiler.lowered(), 20);
    assert_eq!(counters.0.load(Ordering::Acquire), 0);
    assert!(
        counters.1.load(Ordering::Acquire) <= 4,
        "at most 2 * worker_count (4) compiled artifacts should sit unloaded at once, saw {}",
        counters.1.load(Ordering::Acquire)
    );
}

#[test]
#[serial_test::serial(records)]
fn clear_drops_loaded_kernels_and_forces_recompilation() {
    let mut r = simple_rig(2);
    assert_eq!(r.loader.load(&Numbered(1), &id(1)).unwrap(), 1);
    assert_eq!(r.compiler.lowered(), 1);

    r.loader.clear();
    assert_eq!(r.loader.get(&id(1)), None);

    assert_eq!(r.loader.load(&Numbered(1), &id(1)).unwrap(), 1);
    assert_eq!(r.compiler.lowered(), 2);
}

#[test]
#[serial_test::serial(records)]
fn load_with_long_queue_deduplicates_shared_source_across_window_boundaries() {
    let compiler = Arc::new(FakeCompiler::default());
    compiler.shared_source.store(true, Ordering::Relaxed);
    let mut loader = KernelLoader::open_for_test(
        Arc::clone(&compiler),
        Arc::new(DirectPreparation::new()),
        FakeLoader::default(),
        None,
        ArtifactStorer::open(&PersistenceSpec::Disabled),
        None,
        SpillRefusal {
            everywhere: false,
            in_races: false,
        },
        Arc::new(ServerLogger::default()),
        CompilationService::with_worker_count(2),
    );

    // Queue 12 kernels (> 2 * worker_count = 4) sharing one reusable source without persistence,
    // plus a borrowed kernel, verifying `batch_receipts` keeps the shared source slot alive
    // across window boundaries.
    for number in 0..12 {
        loader.enqueue(Box::new(Numbered(number)), ());
    }
    loader.load(&Numbered(12), &id(12)).unwrap();

    assert_eq!(
        compiler.finalized.load(Ordering::Relaxed),
        1,
        "shared source should finalize once across all window slices in the batch"
    );
    for number in 0..=12 {
        assert!(loader.get(&id(number)).is_some());
    }
}

#[test]
#[serial_test::serial(records)]
fn load_with_long_queue_deduplicates_failed_shared_source_across_window_boundaries() {
    let compiler = Arc::new(FakeCompiler::default());
    compiler.shared_source.store(true, Ordering::Relaxed);
    compiler.refusing.store(true, Ordering::Relaxed);
    let mut loader = KernelLoader::open_for_test(
        Arc::clone(&compiler),
        Arc::new(DirectPreparation::new()),
        FakeLoader::default(),
        None,
        ArtifactStorer::open(&PersistenceSpec::Disabled),
        None,
        SpillRefusal {
            everywhere: false,
            in_races: false,
        },
        Arc::new(ServerLogger::default()),
        CompilationService::with_worker_count(2),
    );

    // Queue 12 kernels (> 2 * worker_count = 4) sharing one failing reusable source plus a
    // borrowed kernel, verifying failed-source receipts stay live across window boundaries.
    for number in 0..12 {
        loader.enqueue(Box::new(Numbered(number)), ());
    }
    assert!(loader.load(&Numbered(12), &id(12)).is_err());

    assert_eq!(
        compiler.finalized.load(Ordering::Relaxed),
        1,
        "failed shared source should finalize once across all window slices in the batch"
    );
    for number in 0..=12 {
        assert_eq!(loader.get(&id(number)), None);
    }
}

#[cfg(compilation_cache)]
mod persistent_store_tests {
    use super::*;
    use cubecl_environment::persistence::{StoreKey, StoreValue};

    struct First;
    struct Second;
    struct Third;

    fn storer_at(root: &std::path::Path) -> ArtifactStorer<u32> {
        fn lazy<K: StoreKey, V: StoreValue>(namespace: &str) -> Store<K, V> {
            Store::new(
                StoreOptions::new()
                    .storage(Namespace::new(namespace))
                    .cache(CacheOption::Lazy),
            )
        }

        cubecl_environment::environment::set_root(root);
        ArtifactStorer::with_stores(
            Some(lazy("kernels")),
            Some(lazy("sources")),
            BuildStamp::current(),
        )
    }

    #[test]
    #[serial_test::serial(records)]
    fn kernels_sharing_a_source_each_keep_it() {
        let root = tempfile::tempdir().unwrap();
        let mut storer = storer_at(root.path());
        let build = BuildStamp::current();
        let keys = [
            KernelCacheKey::new(&KernelId::new::<First>(), build),
            KernelCacheKey::new(&KernelId::new::<Second>(), build),
            KernelCacheKey::new(&KernelId::new::<Third>(), build),
        ];
        assert!(storer.store(keys[0], 7, Some("shared")));
        for key in &keys[1..] {
            let (_, artifact) = storer.take_by_source("shared").expect("kept by source");
            assert!(storer.store(*key, artifact, Some("shared")));
        }
        for key in &keys {
            assert_eq!(storer.take(key), Some(7));
        }
    }

    #[test]
    #[serial_test::serial(records)]
    fn an_earlier_build_is_moved() {
        let root = tempfile::tempdir().unwrap();
        let mut storer = storer_at(root.path());
        let current = BuildStamp::current();
        let earlier = BuildStamp {
            hash: StableHasher::hash_one(&"an earlier build"),
        };
        let earlier_key = KernelCacheKey::new(&KernelId::new::<First>(), earlier);
        storer.set_built_by(earlier);
        assert!(storer.store(earlier_key, 7, Some("shared")));

        storer.set_built_by(current);
        assert_eq!(storer.take_by_source("shared"), Some((earlier_key, 7)));
        assert_eq!(storer.take(&earlier_key), None, "moved out");
    }
}
