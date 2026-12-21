use alloc::sync::Arc;
use alloc::vec::Vec;
use core::hash::Hash;
use cubecl_common::hash::{StableHash, StableHasher};
use cubecl_environment::collections::HashMap;
use cubecl_environment::sync::Mutex;

use crate::config::{CubeClRuntimeConfig, RuntimeConfig};
use crate::throughput::ProbeSuppression;
use crate::tune::measure::tune_fn::TuneFn;
use crate::tune::plan::planner::TunePlanner;
use crate::tune::{AutotuneKey, Tunable, TuneInputs};

/// Orders the candidates of a [`TunableSet`](crate::tune::TunableSet) for each key.
pub struct CandidateOrderer<K, F: TuneInputs, Out, Id> {
    /// The candidates in registration order (Arrival Usage), each found by its index (Position
    /// Usage).
    tunables: Vec<Tunable<K, F, Out, Id>>,
    /// The run order of each key planned, by key (Keyed Usage). Planned once a key: ranking
    /// candidates can build every one's blueprint, which costs more than the launch, and an
    /// untuned key is reached at every layer of a compile pass. Behind a lock because a set is
    /// shared, behind an `Arc`, by every thread that calls it, and plans a key on its first call.
    run_orders: Mutex<HashMap<K, Arc<[usize]>>>,
}

impl<K: AutotuneKey, F: TuneInputs, Out: 'static, Id> CandidateOrderer<K, F, Out, Id> {
    pub fn new() -> Self {
        Self {
            tunables: Vec::new(),
            run_orders: Mutex::new(HashMap::new()),
        }
    }

    /// Add `tunable` after the others, forgetting every run order planned without it, and answer
    /// the [hash](names_hash) of the names of the candidates the orderer now holds.
    pub fn add(&mut self, tunable: Tunable<K, F, Out, Id>) -> StableHash {
        self.tunables.push(tunable);
        self.run_orders.lock().clear();
        names_hash(&self.tunables)
    }

    /// Every candidate's function, in registration order.
    pub fn functions(&self) -> impl ExactSizeIterator<Item = &TuneFn<F, Out>> {
        self.tunables.iter().map(Tunable::function)
    }

    /// The candidate at `index`, an index into the registration order.
    pub fn tunable_at(&self, index: usize) -> &Tunable<K, F, Out, Id> {
        self.tunables
            .get(index)
            .expect("an index should be one of the set's candidates")
    }

    /// The plan of the candidates for `key`, keeping its run order so a later
    /// [`order_candidates`](Self::order_candidates) for `key` reuses it without pricing every
    /// candidate again.
    pub fn plan(&self, key: &K) -> TunePlanner {
        let plan = self.build_plan(key);
        self.remember_order(key, &plan);
        plan
    }

    /// The candidates of `key` in the order an untuned key runs them: its plan's
    /// [order](TunePlanner::order).
    pub fn order_candidates(&self, key: &K) -> Arc<[usize]> {
        if let Some(order) = self.run_orders.lock().get(key) {
            return order.clone();
        }
        // Planned outside the lock: a priority may run for long.
        let plan = self.build_plan(key);
        self.remember_order(key, &plan)
    }
}

impl<K: AutotuneKey, F: TuneInputs, Out: 'static, Id> CandidateOrderer<K, F, Out, Id> {
    /// Plan the candidates for `key`, suppressing live throughput probes when autotune races are
    /// disabled so planning relies on cached peaks alone.
    fn build_plan(&self, key: &K) -> TunePlanner {
        let _suppressed = CubeClRuntimeConfig::get()
            .autotune
            .disable_races
            .then(ProbeSuppression::open);
        TunePlanner::new(key, self.tunables.iter().map(Tunable::groups))
    }

    /// Keep `plan`'s run order for `key` if none is kept yet, and answer the kept order.
    fn remember_order(&self, key: &K, plan: &TunePlanner) -> Arc<[usize]> {
        if let Some(order) = self.run_orders.lock().get(key) {
            return order.clone();
        }
        let order: Arc<[usize]> = plan.order().into_iter().map(|(index, _)| index).collect();
        self.run_orders
            .lock()
            .entry(key.clone())
            .or_insert_with(|| order.clone())
            .clone()
    }
}

/// The hash of the names of `tunables`, in order. Each name is hashed with its own terminator, so
/// `["a", "bc"]` and `["abc"]` differ.
pub fn names_hash<K, F: TuneInputs, Out: 'static, Id>(
    tunables: &[Tunable<K, F, Out, Id>],
) -> StableHash {
    let mut hasher = StableHasher::new();
    for tunable in tunables {
        tunable.function().name().hash(&mut hasher);
    }
    hasher.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tune::TuneGroup;
    use alloc::string::String;
    use core::sync::atomic::{AtomicUsize, Ordering};

    fn tunable(name: &str, index: usize) -> Tunable<String, (), usize> {
        Tunable::new(name, move |_: ()| Ok::<_, String>(index))
    }

    #[test]
    fn an_untuned_key_is_planned_once() {
        let asked = Arc::new(AtomicUsize::new(0));
        let counted = asked.clone();
        let group = TuneGroup::<String>::new("group", move |_| {
            counted.fetch_add(1, Ordering::Relaxed);
            1
        });
        let mut orderer = CandidateOrderer::<String, (), usize, ()>::new();
        orderer.add(tunable("first", 0).group(&group, |_| 1));
        orderer.add(tunable("second", 1).group(&group, |_| 2));
        let key = String::from("key");

        let first = orderer.order_candidates(&key);
        let planned = asked.load(Ordering::Relaxed);
        let again = orderer.order_candidates(&key);

        assert_eq!((&*first, &*again), (&[1, 0][..], &[1, 0][..]));
        assert_eq!(asked.load(Ordering::Relaxed), planned);
    }

    #[test]
    fn planning_a_key_caches_its_run_order() {
        let asked = Arc::new(AtomicUsize::new(0));
        let counted = asked.clone();
        let group = TuneGroup::<String>::new("group", move |_| {
            counted.fetch_add(1, Ordering::Relaxed);
            1
        });
        let mut orderer = CandidateOrderer::<String, (), usize, ()>::new();
        orderer.add(tunable("first", 0).group(&group, |_| 1));
        orderer.add(tunable("second", 1).group(&group, |_| 2));
        let key = String::from("key");

        let _plan = orderer.plan(&key);
        let planned = asked.load(Ordering::Relaxed);
        let order = orderer.order_candidates(&key);

        assert_eq!(&*order, &[1, 0]);
        assert_eq!(asked.load(Ordering::Relaxed), planned);
    }

    #[test]
    fn a_candidate_added_after_planning_is_planned_in() {
        let group = TuneGroup::<String>::new("group", |_| 1);
        let mut orderer = CandidateOrderer::<String, (), usize, ()>::new();
        orderer.add(tunable("first", 0));
        orderer.add(tunable("second", 1));
        let key = String::from("key");
        assert_eq!(&*orderer.order_candidates(&key), &[0, 1]);

        orderer.add(tunable("added", 2).group(&group, |_| 1));

        assert_eq!(orderer.order_candidates(&key)[0], 2);
    }

    #[test]
    fn the_names_hash_tells_a_split_name_from_a_joined_one() {
        let mut split = CandidateOrderer::<String, (), usize, ()>::new();
        split.add(tunable("a", 0));
        let split = split.add(tunable("bc", 1));
        let joined = CandidateOrderer::<String, (), usize, ()>::new().add(tunable("abc", 0));

        assert_ne!(split, joined);
    }
}
