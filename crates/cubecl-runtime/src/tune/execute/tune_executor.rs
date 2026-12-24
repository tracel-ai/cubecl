use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::TypeId;
use core::hash::Hash;
use cubecl_environment::sync::{Mutex, RwLock};

use crate::client::Client;
use crate::logging::{ExecutionPlace, StreamRole, TunedCall};
use crate::tune::cache::tracker::TuneAnswer;
use crate::tune::execute::set_initializer::SetInitializer;
use crate::tune::execute::tuner::Tuner;
use crate::tune::execute::tuner_opener::TunerOpener;
use crate::tune::{
    AutotuneError, AutotuneKey, AutotuneOutput, CheckResult, TunableSet, TuneInputs,
};

/// Executes what a [`LocalTuner`](crate::tune::LocalTuner) is asked to: builds its sets, opens its
/// tuners, and runs the candidate a key's tune elects.
pub struct TuneExecutor<AK: AutotuneKey, ID> {
    name: &'static str,
    tuners: Mutex<TunerOpener<AK, ID>>,
    sets: RwLock<SetInitializer<ID>>,
}

impl<AK: AutotuneKey, ID: Hash + Eq + Clone> TuneExecutor<AK, ID> {
    pub const fn new(name: &'static str) -> Self {
        Self {
            name,
            tuners: Mutex::new(TunerOpener::new()),
            sets: RwLock::new(SetInitializer::new()),
        }
    }

    /// [`LocalTuner::init`](crate::tune::LocalTuner::init).
    pub fn init<I, Out, Id, F>(&self, id: &ID, init_set: F) -> Arc<TunableSet<AK, I, Out, Id>>
    where
        F: Fn() -> TunableSet<AK, I, Out, Id> + 'static + Send + Sync,
        Id: Send + Sync + 'static,
        I: TuneInputs,
        Out: AutotuneOutput,
    {
        let key = (TypeId::of::<F>(), id.clone());
        if let Some(set) = self.sets.read().cached(&key) {
            return set;
        }
        self.sets.write().initialize(key, init_set)
    }

    /// [`LocalTuner::winner_identity`](crate::tune::LocalTuner::winner_identity).
    pub fn winner_identity<I, Out, Id>(
        &self,
        id: &ID,
        operations: &TunableSet<AK, I, Out, Id>,
        key: &AK,
    ) -> Option<Id>
    where
        I: TuneInputs,
        Id: Clone,
    {
        let tuner = self
            .tuners
            .lock()
            .opened(id, operations.checksum())?
            .clone();
        let TuneAnswer::Hit { winner_index } = tuner.decided(key) else {
            return None;
        };
        Some(operations.identity_at(winner_index).clone())
    }

    /// [`LocalTuner::clear`](crate::tune::LocalTuner::clear).
    pub fn clear(&self) {
        // Dropped after unlocking: a captured value's drop may call back into this tuner.
        let closed = {
            let mut sets = self.sets.write();
            (self.tuners.lock().close(), sets.close())
        };
        core::mem::drop(closed);
    }

    /// [`LocalTuner::execute`](crate::tune::LocalTuner::execute).
    pub fn execute<'a, I: TuneInputs, Out, Id>(
        &self,
        id: &ID,
        client: &Client,
        operations: Arc<TunableSet<AK, I, Out, Id>>,
        inputs: <I as TuneInputs>::At<'a>,
    ) -> Out
    where
        <I as TuneInputs>::At<'a>: Clone + Send,
        Out: AutotuneOutput,
        Id: Send + Sync,
    {
        let key = operations.generate_key(&inputs);
        let tuner = self.tuners.lock().open(id, self.name, client, &operations);

        let (served, output) = run_tuned(&tuner, client, &operations, &key, inputs);
        self.report_choice(client, &operations, &key, served);
        output
    }
}

impl<AK: AutotuneKey, ID> TuneExecutor<AK, ID> {
    /// Tells an installed observer that hears tunes the candidate at `served` ran for `key`.
    fn report_choice<I: TuneInputs, Out: 'static, Id>(
        &self,
        client: &Client,
        operations: &TunableSet<AK, I, Out, Id>,
        key: &AK,
        served: usize,
    ) {
        let observer = crate::logging::OBSERVERS.installed();
        let Some(observer) = observer.filter(|observer| observer.hears_tunes()) else {
            return;
        };
        let order = operations.order_candidates(key);
        let candidates: Vec<&str> = order
            .iter()
            .map(|&index| operations.function_at(index).name())
            .collect();
        let served = order
            .iter()
            .position(|&index| index == served)
            .expect("the run order should list every candidate");
        let place = ExecutionPlace {
            service: client.service_id(),
            stream: StreamRole::Compute(client.stream_id()),
        };
        observer.observe_tune(
            key,
            &TunedCall {
                tuner: self.name,
                place,
                candidates: &candidates,
                served,
            },
        );
    }
}

/// Runs the candidate `tuner` elects for `key` on `inputs`, answering its index and output.
fn run_tuned<'a, AK: AutotuneKey, I: TuneInputs, Out, Id>(
    tuner: &Tuner<AK>,
    client: &Client,
    operations: &TunableSet<AK, I, Out, Id>,
    key: &AK,
    inputs: <I as TuneInputs>::At<'a>,
) -> (usize, Out)
where
    <I as TuneInputs>::At<'a>: Clone + Send,
    Out: AutotuneOutput,
    Id: Send + Sync,
{
    // Fast path: a cached hit skips straight to the winner. A miss falls through to
    // `tune`, which reads the store.
    if let TuneAnswer::Hit { winner_index } = tuner.reset_and_answer(key) {
        // `autotune-checks` cross-checks the candidates of every launch, a hit's included:
        // nothing reports a hit's checks, so a mismatch there panics.
        check_candidates(operations, &inputs, client, false);
        return execute_winner(operations, key, winner_index, inputs);
    }

    #[cfg(persistence)]
    let generation = cubecl_environment::environment::generation();
    let checks = |collect| check_candidates(operations, &inputs, client, collect);
    match tuner.tune::<I, Out, Id>(key, &inputs, operations, client, checks) {
        TuneAnswer::Hit { winner_index } => execute_winner(operations, key, winner_index, inputs),
        TuneAnswer::Miss => elect_and_execute(
            tuner,
            operations,
            key,
            inputs,
            #[cfg(persistence)]
            generation,
        ),
        // Still waiting (e.g. on wasm), stopped on a lost device, or its candidates' kernels
        // queued under a `CompileOnly` override, where an operation only queues its kernels:
        // the candidates run in the plan's order, the one the measurement follows, so the
        // best ranked candidate that launches runs rather than the first declared.
        TuneAnswer::Pending | TuneAnswer::Compiled => run_in_plan_order(operations, key, inputs),
    }
}

/// Under the `autotune-checks` feature, the cross-check of every candidate of `operations` on
/// `inputs`, collected where `collect`: each raced contained, with the device held and its launches
/// executed, as a measurement races it. `None` without the feature, on a device that runs no
/// kernel, and where the process discards launches or the candidates only gather kernels: a check
/// is the call's work, which such a pass exists to skip.
#[cfg_attr(
    not(feature = "autotune-checks"),
    allow(unused_variables, clippy::unnecessary_wraps)
)]
fn check_candidates<'a, AK: AutotuneKey, I: TuneInputs, Out: AutotuneOutput, Id: Sync>(
    operations: &TunableSet<AK, I, Out, Id>,
    inputs: &<I as TuneInputs>::At<'a>,
    client: &Client,
    collect: bool,
) -> Option<Vec<CheckResult>>
where
    <I as TuneInputs>::At<'a>: Clone + Send,
{
    #[cfg(feature = "autotune-checks")]
    {
        use crate::execution::{ProcessMode, StreamMode, StreamModeOverride};
        use crate::tune::CandidateGathering;
        use crate::tune::measure::candidate_sampler::CandidateSampler;
        use alloc::string::ToString;
        use alloc::vec::IntoIter;

        if ProcessMode::current().discards_launches()
            || CandidateGathering::is_open()
            || !client.runs_kernels()
        {
            return None;
        }
        let sampler = CandidateSampler::new(client, operations.device_access());
        let inputs = inputs.clone();
        let raced = sampler.hold(move || {
            // Inside the hold, as a measurement's override is: the stream executes only while the
            // checks hold the device.
            let executing = StreamModeOverride::new(StreamMode::Execute, sampler.client());
            // The checks compare every candidate the work could run, a spilling one included:
            // their races warm nothing up, so no kernel is refused for spilling.
            let outputs: Vec<_> = operations
                .autotunables()
                .map(|operation| sampler.contain_race(operation, inputs.clone()))
                .collect();
            core::mem::drop(executing);
            outputs
        });
        let mut raced = raced.map(Vec::into_iter).inspect_err(|reason| {
            log::warn!(
                "The autotune cross-checks did not run: the device could not be held. {reason}"
            )
        });
        let outputs = operations
            .autotunables()
            .map(|operation| {
                let output = match &mut raced {
                    Ok(outputs) => IntoIter::next(outputs)
                        .expect("a race should be one of the set's candidates"),
                    Err(reason) => Err(AutotuneError::hold_failed(operation.name(), reason)),
                };
                (operation.name().to_string(), output)
            })
            .collect();
        Some(crate::tune::execute::checks::check_outputs(
            outputs, collect,
        ))
    }
    #[cfg(not(feature = "autotune-checks"))]
    {
        None
    }
}

/// Runs the candidates of `key` in its run order directly as the call's work, records the first
/// candidate that serves `inputs` as the in-memory winner on `tuner`, and returns its output.
///
/// # Panics
///
/// When no candidate serves `inputs`.
fn elect_and_execute<'a, AK: AutotuneKey, I: TuneInputs, Out: 'static, Id>(
    tuner: &Tuner<AK>,
    operations: &TunableSet<AK, I, Out, Id>,
    key: &AK,
    inputs: <I as TuneInputs>::At<'a>,
    #[cfg(persistence)] generation: u32,
) -> (usize, Out)
where
    <I as TuneInputs>::At<'a>: Clone,
{
    let (winner_index, output) =
        elect_in_plan_order(operations, &operations.order_candidates(key), inputs).unwrap_or_else(
            |failures| panic!("Some autotune candidate for {key} should launch.\n{failures:?}"),
        );
    tuner.track_tune(
        key.clone(),
        winner_index,
        #[cfg(persistence)]
        generation,
    );
    (winner_index, output)
}

/// Runs the candidates in `order` directly as the call's work, returning the winning index and its
/// output, or every candidate's error when none launches.
fn elect_in_plan_order<'a, AK: AutotuneKey, I: TuneInputs, Out: 'static, Id>(
    operations: &TunableSet<AK, I, Out, Id>,
    order: &[usize],
    inputs: <I as TuneInputs>::At<'a>,
) -> Result<(usize, Out), Vec<AutotuneError>>
where
    <I as TuneInputs>::At<'a>: Clone,
{
    first_served(order.iter().copied(), |index| {
        execute_candidate(operations, index, inputs.clone())
    })
}

/// Runs the candidates of `key` in its run order, the first that launches answering.
///
/// # Panics
///
/// When no candidate launches: some candidate serves the problem.
fn run_in_plan_order<'a, AK: AutotuneKey, I: TuneInputs, Out: 'static, Id>(
    operations: &TunableSet<AK, I, Out, Id>,
    key: &AK,
    inputs: <I as TuneInputs>::At<'a>,
) -> (usize, Out)
where
    <I as TuneInputs>::At<'a>: Clone,
{
    execute_in_plan_order(operations, &operations.order_candidates(key), inputs).unwrap_or_else(
        |failures| panic!("Some autotune candidate for {key} should launch.\n{failures:?}"),
    )
}

/// Runs the candidates in `order`, the key's run order, and hands back the first index and output,
/// or every candidate's error when none launches. A candidate that fails to launch is skipped, as the
/// measurement skips it.
fn execute_in_plan_order<'a, AK: AutotuneKey, I: TuneInputs, Out: 'static, Id>(
    operations: &TunableSet<AK, I, Out, Id>,
    order: &[usize],
    inputs: <I as TuneInputs>::At<'a>,
) -> Result<(usize, Out), Vec<AutotuneError>>
where
    <I as TuneInputs>::At<'a>: Clone,
{
    first_served(order.iter().copied(), |index| {
        // Run as the work, but before the tune decided: a candidate whose kernel fails to compile
        // is the tune's to drop, not the work's failure.
        crate::execution::run_provisionally(|| execute_candidate(operations, index, inputs.clone()))
    })
}

/// Executes the candidate at `index` in `operations` on `inputs`.
fn execute_candidate<'a, AK: AutotuneKey, I: TuneInputs, Out: 'static, Id>(
    operations: &TunableSet<AK, I, Out, Id>,
    index: usize,
    inputs: <I as TuneInputs>::At<'a>,
) -> Result<Out, AutotuneError> {
    operations.function_at(index).execute(inputs)
}

/// The first `(index, output)` `run` gives over `order`, or every candidate's error when none
/// gives one.
fn first_served<Out>(
    order: impl Iterator<Item = usize>,
    run: impl Fn(usize) -> Result<Out, AutotuneError>,
) -> Result<(usize, Out), Vec<AutotuneError>> {
    let mut failures = Vec::new();
    for index in order {
        match run(index) {
            Ok(output) => return Ok((index, output)),
            Err(err) => failures.push(err),
        }
    }
    Err(failures)
}

/// Runs `decided`, the winner for `key`, or the next one in the key's run
/// order that serves `inputs` when it rejects them: a key groups calls, and the winner
/// may serve only some of them.
fn execute_winner<'a, AK: AutotuneKey, I: TuneInputs, Out: 'static, Id>(
    operations: &TunableSet<AK, I, Out, Id>,
    key: &AK,
    decided: usize,
    inputs: <I as TuneInputs>::At<'a>,
) -> (usize, Out) {
    let spare = I::spare(&inputs);
    let decided_run = execute_candidate(operations, decided, inputs);
    let rejection = match decided_run {
        Ok(output) => return (decided, output),
        Err(rejection) => rejection,
    };
    log::debug!("The candidate decided for {key} rejected a call of it: {rejection}");

    let spare = spare.unwrap_or_else(|| {
        panic!("The candidate decided for {key} should serve every call of it.\n{rejection}")
    });
    let order = operations.order_candidates(key);
    let others = order.iter().copied().filter(|&index| index != decided);
    first_served(others, |index| {
        execute_candidate(operations, index, spare.clone())
    })
    .unwrap_or_else(|failures| {
        panic!(
            "Some autotune candidate for {key} should serve this call.\n{rejection}\n{failures:?}"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tune::{Tunable, TuneGroup};
    use alloc::string::String;
    use core::fmt::Display;
    use serde::{Deserialize, Serialize};

    #[derive(Clone, Copy, Hash, PartialEq, Eq, Serialize, Deserialize, Debug)]
    struct FakeAutotuneKey;

    impl Display for FakeAutotuneKey {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str("FakeAutotuneKey")
        }
    }

    impl AutotuneKey for FakeAutotuneKey {}

    fn set() -> TunableSet<FakeAutotuneKey, (), usize> {
        TunableSet::new(|_: &()| FakeAutotuneKey, |_: &FakeAutotuneKey, _: &()| ())
    }

    fn answers(name: &str, index: usize) -> Tunable<FakeAutotuneKey, (), usize> {
        Tunable::new(name, move |_: ()| Ok::<_, String>(index))
    }

    fn fails(name: &str) -> Tunable<FakeAutotuneKey, (), usize> {
        Tunable::new(name, |_: ()| Err::<usize, _>("does not launch here"))
    }

    #[test]
    fn the_pending_fallback_runs_the_plan_s_first_candidate_not_the_first_declared() {
        let group = TuneGroup::<FakeAutotuneKey>::new("group", |_| 1);
        let operations = set()
            .with(answers("declared_first", 0))
            .with(answers("planned_first", 1).group(&group, |_| 1));

        assert_eq!(
            execute_in_plan_order(
                &operations,
                &operations.order_candidates(&FakeAutotuneKey),
                ()
            )
            .ok(),
            Some((1, 1))
        );
    }

    #[test]
    fn the_pending_fallback_moves_down_the_plan_when_a_candidate_does_not_launch() {
        let group = TuneGroup::<FakeAutotuneKey>::new("group", |_| 1);
        let operations = set()
            .with(answers("planned_last", 0).group(&group, |_| 0))
            .with(fails("planned_first").group(&group, |_| 2))
            .with(answers("planned_second", 2).group(&group, |_| 1));

        assert_eq!(
            execute_in_plan_order(
                &operations,
                &operations.order_candidates(&FakeAutotuneKey),
                ()
            )
            .ok(),
            Some((2, 2))
        );
    }

    #[test]
    fn the_pending_fallback_tries_what_the_plan_left_out_last() {
        let never = TuneGroup::<FakeAutotuneKey>::new("never", |_| -1);
        let operations = set()
            .with(fails("declared_first"))
            .with(answers("left_out", 1).group(&never, |_| 1));

        assert_eq!(
            execute_in_plan_order(
                &operations,
                &operations.order_candidates(&FakeAutotuneKey),
                ()
            )
            .ok(),
            Some((1, 1))
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn the_pending_fallback_still_runs_a_candidate_whose_priority_panicked() {
        let group = TuneGroup::<FakeAutotuneKey>::new("group", |_| 1);
        let operations = set()
            .with(answers("unpriced", 0).group(&group, |_| -> i8 { panic!("no estimate") }))
            .with(fails("planned").group(&group, |_| 1));

        assert_eq!(
            execute_in_plan_order(
                &operations,
                &operations.order_candidates(&FakeAutotuneKey),
                ()
            )
            .ok(),
            Some((0, 0))
        );
    }

    #[test]
    fn a_pending_fallback_nothing_launches_hands_back_every_failure() {
        let nothing = set().with(fails("first")).with(fails("second"));

        let failures =
            execute_in_plan_order(&nothing, &nothing.order_candidates(&FakeAutotuneKey), ());

        assert!(failures.is_err_and(|failures| failures.len() == 2));
    }

    #[test]
    fn a_rejected_call_is_served_by_the_next_candidate_in_the_plan() {
        let group = TuneGroup::<FakeAutotuneKey>::new("group", |_| 1);
        let operations = set()
            .with(answers("planned_last", 0).group(&group, |_| 0))
            .with(fails("decided").group(&group, |_| 2))
            .with(answers("planned_second", 2).group(&group, |_| 1));

        assert_eq!(execute_winner(&operations, &FakeAutotuneKey, 1, ()), (2, 2));
    }

    #[test]
    fn a_winner_that_serves_the_call_runs_alone() {
        let operations = set().with(answers("other", 0)).with(answers("decided", 1));

        assert_eq!(execute_winner(&operations, &FakeAutotuneKey, 1, ()), (1, 1));
    }

    #[test]
    #[should_panic(expected = "should serve this call")]
    fn a_call_no_candidate_serves_panics() {
        let operations = set().with(fails("decided")).with(fails("other"));

        execute_winner(&operations, &FakeAutotuneKey, 0, ());
    }

    #[test]
    #[should_panic(expected = "should serve every call")]
    fn a_rejected_call_with_no_spare_panics() {
        /// Inputs that implement the trait by hand, and so have no spare.
        struct Borrowed;

        impl TuneInputs for Borrowed {
            type At<'a> = ();
        }

        let operations =
            TunableSet::<FakeAutotuneKey, Borrowed, usize>::new_cloning_inputs(|_: &()| {
                FakeAutotuneKey
            })
            .with(Tunable::<FakeAutotuneKey, Borrowed, usize>::new(
                "decided",
                |_| Err::<usize, _>("does not launch here"),
            ))
            .with(Tunable::<FakeAutotuneKey, Borrowed, usize>::new(
                "other",
                |_| Ok::<_, String>(1),
            ));

        execute_winner(&operations, &FakeAutotuneKey, 0, ());
    }

    #[test]
    fn an_id_that_executed_nothing_has_no_fastest_identity() {
        let executor = TuneExecutor::<FakeAutotuneKey, u8>::new("test");

        assert_eq!(executor.winner_identity(&0, &set(), &FakeAutotuneKey), None);
    }

    /// An initializer of empty sets, counting the sets it built in `built`.
    fn counting(
        built: &Arc<core::sync::atomic::AtomicUsize>,
    ) -> impl Fn() -> TunableSet<FakeAutotuneKey, (), ()> + Clone + Send + Sync + 'static {
        let built = built.clone();
        move || {
            built.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            TunableSet::<FakeAutotuneKey, (), ()>::new_cloning_inputs(|_: &()| FakeAutotuneKey)
        }
    }

    #[test]
    fn an_id_answers_the_set_it_built() {
        let build = counting(&Arc::default());
        let executor = TuneExecutor::<FakeAutotuneKey, u8>::new("test");

        let first = executor.init(&0, build.clone());
        let again = executor.init(&0, build);

        assert!(Arc::ptr_eq(&first, &again));
    }

    #[test]
    fn each_id_builds_its_own_set() {
        let built = Arc::default();
        let build = counting(&built);
        let executor = TuneExecutor::<FakeAutotuneKey, u8>::new("test");

        executor.init(&0, build.clone());
        executor.init(&1, build);

        assert_eq!(built.load(core::sync::atomic::Ordering::Relaxed), 2);
    }

    #[test]
    fn election_skips_failing_candidates_and_returns_winner_index_and_output() {
        let group = TuneGroup::<FakeAutotuneKey>::new("group", |_| 1);
        let operations = set()
            .with(answers("planned_last", 10).group(&group, |_| 0))
            .with(fails("planned_first").group(&group, |_| 2))
            .with(answers("planned_second", 42).group(&group, |_| 1));

        let elected = elect_in_plan_order(
            &operations,
            &operations.order_candidates(&FakeAutotuneKey),
            (),
        );

        assert_eq!(elected.ok(), Some((2, 42)));
    }

    #[test]
    fn election_runs_as_work_purpose() {
        let operations = TunableSet::<FakeAutotuneKey, (), crate::execution::LaunchPurpose>::new(
            |_: &()| FakeAutotuneKey,
            |_: &FakeAutotuneKey, _: &()| (),
        )
        .with(Tunable::new("work", |_: ()| {
            Ok::<_, String>(crate::execution::LaunchPurpose::issued())
        }));

        let elected = elect_in_plan_order(
            &operations,
            &operations.order_candidates(&FakeAutotuneKey),
            (),
        );

        assert_eq!(
            elected.ok(),
            Some((0, crate::execution::LaunchPurpose::Work))
        );
    }
}
