use alloc::collections::BTreeMap;
#[cfg(persistence)]
use alloc::string::ToString;
use alloc::vec::Vec;
use core::cmp::Reverse;
use core::fmt::Debug;
use cubecl_environment::collections::{HashMap, HashSet};

#[cfg(persistence)]
use crate::tune::cache::record::{Placement, PlannedCandidate};
use crate::tune::panic_containment::caught;
use crate::tune::plan::batch::Batch;
use crate::tune::plan::group::{BoundReach, GroupId, Patience, TuneGroup};
use crate::tune::plan::membership::GroupMembership;

/// Plans which tunables a tune benchmarks, and in what order: a batch at a time, each the round
/// of the highest group priority and member level left.
#[derive(Debug, Clone)]
pub struct TunePlanner {
    /// How many tunables the plan is of.
    count: usize,
    /// The plan of each group priority, highest last (Keyed and Ordered Usages).
    groups: BTreeMap<i8, GroupPlan>,
    /// The tunables in no group, in registration order (Arrival Usage), drained into the first
    /// batch.
    ungrouped: Vec<usize>,
    /// The tunables a batch already held (Membership Usage).
    returned: HashSet<usize>,
    /// The [`Patience`] of every group that has one, by group (Keyed Usage).
    patience: HashMap<GroupId, Patience>,
    /// The groups whose bound ends them alone (Membership Usage).
    ending_alone: HashSet<GroupId>,
    /// Each tunable's place in each of its groups, as the key priced it, by tunable index
    /// (Position Usage).
    #[cfg(persistence)]
    placements: Vec<Vec<Placement>>,
}

/// The groups that share one group priority.
#[derive(Default, Debug, Clone)]
pub struct GroupPlan {
    /// The tunables of each member level, highest last (Keyed and Ordered Usages), each level
    /// held highest priority first and registration order among equals (Ordered Usage).
    pub levels: BTreeMap<i8, Vec<PlannedTunable>>,
}

/// One tunable's place in a [`GroupPlan`]: which tunable, through which group, and the priority
/// that orders it within its batch.
///
/// The group is its id, not its name: a name is the caller's label and two groups may share one,
/// which the cross-level dedup in [`TunePlanner::strike`] would then read as a single group and
/// strike a live candidate out of the plan.
#[derive(Debug, Clone)]
pub struct PlannedTunable {
    pub index: usize,
    pub group: GroupId,
    pub priority: i8,
}

impl PlannedTunable {
    /// Whether `other` is the same tunable through the same group.
    fn joins_as(&self, other: &PlannedTunable) -> bool {
        self.index == other.index && self.group == other.group
    }

    /// The key a level is kept sorted by.
    fn rank(&self) -> (Reverse<i8>, usize) {
        (Reverse(self.priority), self.index)
    }
}

/// One tunable's membership of one group, priced for a key.
struct PricedMembership<'g, K> {
    pub index: usize,
    pub group: &'g TuneGroup<K>,
    pub group_priority: i8,
    pub priority: i8,
}

impl<K> PricedMembership<'_, K> {
    #[cfg(persistence)]
    fn placement(&self) -> Placement {
        Placement {
            group: self.group.name().to_string(),
            ordered: self.group.is_ordered(),
            group_priority: self.group_priority,
            priority: self.priority,
        }
    }
}

impl TunePlanner {
    /// The plan for `key` of the tunables whose groups `memberships` lists, one slice each, in
    /// registration order.
    ///
    /// Each of the caller's priority functions is asked once and its answer carried: an ordered
    /// group's level is its best member's priority, which is known only once every member is
    /// priced.
    ///
    /// A membership whose group priority or priority panics is left out of the plan, as a
    /// negative priority leaves it: a defect in one candidate's priority costs that candidate,
    /// not the tune. Without `std` the panic is not caught.
    pub fn new<'m, K: Debug + 'm>(
        key: &K,
        memberships: impl Iterator<Item = &'m [GroupMembership<K>]>,
    ) -> Self {
        let memberships: Vec<_> = memberships.collect();
        let priced: Vec<PricedMembership<'_, K>> = memberships
            .iter()
            .enumerate()
            .flat_map(|(index, groups)| {
                groups
                    .iter()
                    .filter_map(move |membership| priced(index, membership, key))
            })
            .collect();

        Self {
            count: memberships.len(),
            groups: group_plans(&priced),
            ungrouped: memberships
                .iter()
                .enumerate()
                .filter(|(_, groups)| groups.is_empty())
                .map(|(index, _)| index)
                .collect(),
            returned: HashSet::new(),
            patience: priced
                .iter()
                .filter_map(|priced| Some((priced.group.id(), priced.group.patience()?)))
                .collect(),
            ending_alone: priced
                .iter()
                .filter(|priced| priced.group.bound_reach() == BoundReach::Group)
                .map(|priced| priced.group.id())
                .collect(),
            #[cfg(persistence)]
            placements: placements(&priced, memberships.len()),
        }
    }

    /// Every tunable in the order the plan releases them, with the batch each comes in. A tunable
    /// no batch holds, its every priority negative, comes last in declaration order, in no batch.
    pub fn order(&self) -> Vec<(usize, Option<usize>)> {
        let mut plan = self.clone();
        let batches = core::iter::from_fn(|| {
            Some(plan.plan_next())
                .filter(|batch| !batch.is_empty())
                .map(|batch| batch.indices().collect::<Vec<_>>())
        });
        let mut order: Vec<_> = batches
            .enumerate()
            .flat_map(|(batch, indices)| indices.into_iter().map(move |index| (index, Some(batch))))
            .collect();
        let excluded: Vec<_> = (0..self.count)
            .filter(|index| !order.iter().any(|(seen, _)| seen == index))
            .map(|index| (index, None))
            .collect();
        order.extend(excluded);
        order
    }

    /// The [order](Self::order) as a recorded tune reports it: each tunable named by `name_of` its
    /// index, with its place in each of its groups.
    #[cfg(persistence)]
    pub fn account<'n>(&self, name_of: impl Fn(usize) -> &'n str) -> Vec<PlannedCandidate> {
        self.order()
            .into_iter()
            .map(|(index, batch)| PlannedCandidate {
                name: name_of(index).to_string(),
                index,
                batch,
                groups: self
                    .placements
                    .get(index)
                    .expect("an index should be one of the set's candidates")
                    .clone(),
            })
            .collect()
    }

    /// Hand `queue` the top of the plan, in its order, as a pass that compiles ahead of the tune
    /// does: the candidates leading the first batch at its highest priority, then the candidates
    /// after them until `queue` has accepted `parallelism` of them. `queue` runs a candidate and
    /// answers whether it served the problem; one that declines queues nothing and counts for
    /// nothing.
    ///
    /// A batch in which no candidate served hands its every candidate over, then the next batch's,
    /// as the tune falls back to it. Once one has served, no later batch is reached, since the tune
    /// stops at that batch.
    ///
    /// # Assumptions
    ///
    /// - `parallelism` is at least one.
    pub fn plan_top(&mut self, parallelism: usize, mut queue: impl FnMut(usize) -> bool) {
        loop {
            let batch = self.plan_next();
            if batch.is_empty() {
                return;
            }
            let leading = batch.leading_len();
            let mut served = 0;
            for (position, index) in batch.indices().enumerate() {
                if position >= leading && served >= parallelism {
                    return;
                }
                served += usize::from(queue(index));
            }
            if served > 0 {
                return;
            }
        }
    }

    /// The next batch to benchmark. An empty one means the plan is exhausted.
    ///
    /// A tunable in no group states no priority, so it trails the first batch: the grouped
    /// candidates decide what is compiled and benchmarked first.
    pub fn plan_next(&mut self) -> Batch {
        let grouped = self.take_top_level();
        let batch = Batch::new(
            grouped
                .iter()
                .flatten()
                .filter(|planned| !self.returned.contains(&planned.index))
                .cloned(),
            self.ungrouped.drain(..),
            &self.patience,
        )
        .ending_alone(&self.ending_alone);
        // A level whose every tunable was skipped or already returned says nothing of the levels
        // under it.
        if batch.is_empty() && grouped.is_some() {
            return self.plan_next();
        }
        self.returned.extend(batch.indices());
        batch
    }
}

impl TunePlanner {
    /// The tunables of the highest level of the highest group priority left, struck out of every
    /// other level they joined through the same group. Empty where the group priority or the
    /// level is negative, which skips them; `None` once no group is left.
    fn take_top_level(&mut self) -> Option<Vec<PlannedTunable>> {
        let mut top = self.groups.last_entry()?;
        let group_priority = *top.key();
        let (level, mut planned) = top
            .get_mut()
            .levels
            .pop_last()
            .expect("a group plan in the plan should hold a level");
        self.strike(&planned);
        if group_priority < 0 || level < 0 {
            planned.clear();
        }
        Some(planned)
    }

    /// Take `struck` out of every level, dropping the levels and the group plans it empties.
    fn strike(&mut self, struck: &[PlannedTunable]) {
        for plan in self.groups.values_mut() {
            for level in plan.levels.values_mut() {
                level.retain(|planned| !struck.iter().any(|other| other.joins_as(planned)));
            }
            plan.levels.retain(|_, level| !level.is_empty());
        }
        self.groups.retain(|_, plan| !plan.levels.is_empty());
    }
}

/// `membership` of the tunable at `index` priced for `key`, or `None`, logged, where pricing it
/// panicked.
fn priced<'g, K: Debug>(
    index: usize,
    membership: &'g GroupMembership<K>,
    key: &K,
) -> Option<PricedMembership<'g, K>> {
    let group = membership.group();
    caught(|| (group.priority(key), membership.priority(key)))
        .inspect_err(|err| {
            log::error!(
                "The priority of autotune candidate {index} in group `{}` panicked for key {key:?}; the candidate is left out of that group's plan: {err}",
                group.name()
            );
        })
        .ok()
        .map(|(group_priority, priority)| PricedMembership {
            index,
            group,
            group_priority,
            priority,
        })
}

/// The plan of each group priority of `priced`, an ordered group as one level at its best
/// member's priority, and the ordered groups whose bound ends them alone as one level at the best
/// of theirs: those race in one batch ([`BoundReach::Group`]).
fn group_plans<K>(priced: &[PricedMembership<'_, K>]) -> BTreeMap<i8, GroupPlan> {
    let mut ordered_levels = HashMap::<GroupId, i8>::new();
    for member in priced
        .iter()
        .filter(|member| member.group.orders_priority(member.priority))
    {
        ordered_levels
            .entry(member.group.id())
            .and_modify(|level| *level = (*level).max(member.priority))
            .or_insert(member.priority);
    }
    raise_groups_ending_alone(priced, &mut ordered_levels);

    let mut groups = BTreeMap::<i8, GroupPlan>::new();
    for member in priced {
        let level = ordered_levels
            .get(&member.group.id())
            .copied()
            .filter(|_| member.group.orders_priority(member.priority))
            .unwrap_or(member.priority);
        let planned = PlannedTunable {
            index: member.index,
            group: member.group.id(),
            priority: member.priority,
        };
        let tunables = groups
            .entry(member.group_priority)
            .or_default()
            .levels
            .entry(level)
            .or_default();
        let at = tunables.partition_point(|held| held.rank() <= planned.rank());
        tunables.insert(at, planned);
    }
    groups
}

/// Raise every ordered group whose bound ends it alone to the highest level among those of its
/// group priority, so they share one batch: one family's member reaching the bound in an earlier
/// batch would otherwise win the tune before a later family's members are measured.
fn raise_groups_ending_alone<K>(
    priced: &[PricedMembership<'_, K>],
    ordered_levels: &mut HashMap<GroupId, i8>,
) {
    let ending_alone = |member: &&PricedMembership<'_, K>| {
        member.group.bound_reach() == BoundReach::Group
            && ordered_levels.contains_key(&member.group.id())
    };
    let mut shared = HashMap::<i8, i8>::new();
    for member in priced.iter().filter(ending_alone) {
        let level = ordered_levels[&member.group.id()];
        shared
            .entry(member.group_priority)
            .and_modify(|best| *best = (*best).max(level))
            .or_insert(level);
    }
    let raised: Vec<(GroupId, i8)> = priced
        .iter()
        .filter(ending_alone)
        .map(|member| (member.group.id(), shared[&member.group_priority]))
        .collect();
    ordered_levels.extend(raised);
}

/// The placements of each of `len` tunables, in the order it joined its groups.
#[cfg(persistence)]
fn placements<K>(priced: &[PricedMembership<'_, K>], len: usize) -> Vec<Vec<Placement>> {
    let mut placements = alloc::vec![Vec::new(); len];
    for member in priced {
        placements
            .get_mut(member.index)
            .expect("a member should be one of the set's candidates")
            .push(member.placement());
    }
    placements
}

#[cfg(test)]
mod tests {
    use core::fmt::Display;

    use serde::{Deserialize, Serialize};

    use super::*;
    use crate::tune::plan::batch::BatchEntry;
    use crate::tune::{AutotuneKey, OrderedSettings, Tunable, TuneInputs};
    use alloc::string::String;

    /// The plan of `tunables` for `key`.
    fn plan_of<K: Debug, F: TuneInputs, Out: 'static, Id>(
        key: &K,
        tunables: &[Tunable<K, F, Out, Id>],
    ) -> TunePlanner {
        TunePlanner::new(key, tunables.iter().map(Tunable::groups))
    }
    use alloc::vec;

    fn indices(batch: &Batch) -> Vec<usize> {
        batch.indices().collect()
    }

    #[derive(Clone, Copy, Hash, PartialEq, Eq, Serialize, Deserialize, Debug)]
    struct FakeAutotuneKey;

    impl Display for FakeAutotuneKey {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str("FakeAutotuneKey")
        }
    }

    impl AutotuneKey for FakeAutotuneKey {}

    #[test]
    fn test_plan_order() {
        let group0 = TuneGroup::<FakeAutotuneKey>::new("group0", |_| 2);
        let group1 = TuneGroup::<FakeAutotuneKey>::new("group1", |_| 1);

        let tunable0 = Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel);
        let tunable1 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| 1);
        let tunable2 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| 2);
        let tunable3 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group1, |_| 2);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1, tunable2, tunable3]);

        // tunable0 is in no group, so it trails the batch rather than leading it.
        assert_eq!(indices(&plan.plan_next()), vec![2, 0]);
        assert_eq!(indices(&plan.plan_next()), vec![1]);
        assert_eq!(indices(&plan.plan_next()), vec![3]);
        assert!(plan.plan_next().is_empty());
    }

    #[test]
    fn test_plan_order_multi_groups_same_priority() {
        let group0 = TuneGroup::<FakeAutotuneKey>::new("group0", |_| 2);
        let group1 = TuneGroup::<FakeAutotuneKey>::new("group1", |_| 1);
        let group2 = TuneGroup::<FakeAutotuneKey>::new("group2", |_| 1);

        let tunable0 = Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel);
        let tunable1 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| 1);
        let tunable2 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| 2);
        let tunable3 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group1, |_| 2);
        let tunable4 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group2, |_| 2);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1, tunable2, tunable3, tunable4]);

        assert_eq!(indices(&plan.plan_next()), vec![2, 0]);
        assert_eq!(indices(&plan.plan_next()), vec![1]);
        assert_eq!(indices(&plan.plan_next()), vec![3, 4]);
        assert!(plan.plan_next().is_empty());
    }

    #[test]
    fn test_plan_order_tunable_multiple_groups() {
        let group0 = TuneGroup::<FakeAutotuneKey>::new("group0", |_| 1);
        let group1 = TuneGroup::<FakeAutotuneKey>::new("group1", |_| 2);

        let tunable0 = Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel);
        let tunable1 = Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel)
            .group(&group0, |_| 1)
            .group(&group1, |_| 2);
        let tunable2 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| 2);
        let tunable3 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group1, |_| 3);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1, tunable2, tunable3]);

        assert_eq!(indices(&plan.plan_next()), vec![3, 0]);
        assert_eq!(indices(&plan.plan_next()), vec![1]);
        assert_eq!(indices(&plan.plan_next()), vec![2]);
        assert!(plan.plan_next().is_empty());
    }

    #[test]
    fn test_plan_negative_priority() {
        let group0 = TuneGroup::<FakeAutotuneKey>::new("group0", |_| 2);
        let group1 = TuneGroup::<FakeAutotuneKey>::new("group1", |_| 1);

        let tunable0 = Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel);
        let tunable1 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| -1);
        let tunable2 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| 2);
        let tunable3 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group1, |_| 2);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1, tunable2, tunable3]);

        assert_eq!(indices(&plan.plan_next()), vec![2, 0]);
        assert_eq!(indices(&plan.plan_next()), vec![3]);
        assert!(plan.plan_next().is_empty());
    }

    /// A plan of four tunables, one ungrouped and one its group skips.
    #[cfg(persistence)]
    fn accounted_plan() -> TunePlanner {
        let group0 = TuneGroup::<FakeAutotuneKey>::new("group0", |_| 2);
        let group1 = TuneGroup::<FakeAutotuneKey>::new("group1", |_| 1);
        let tunables = [
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel),
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| -1),
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| 2),
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group1, |_| 2),
        ];
        plan_of(&FakeAutotuneKey, &tunables)
    }

    #[cfg(persistence)]
    const NAMES: [&str; 4] = ["t0", "t1", "t2", "t3"];

    #[cfg(persistence)]
    #[test]
    fn test_plan_account_lists_every_tunable_in_release_order() {
        let account = accounted_plan().account(|index| NAMES[index]);

        let order: Vec<_> = account
            .iter()
            .map(|planned| (planned.name.as_str(), planned.batch))
            .collect();
        assert_eq!(
            order,
            vec![
                ("t2", Some(0)),
                ("t0", Some(0)),
                ("t3", Some(1)),
                ("t1", None)
            ]
        );
    }

    #[cfg(persistence)]
    #[test]
    fn test_plan_account_places_each_tunable_in_its_groups() {
        let account = accounted_plan().account(|index| NAMES[index]);

        assert_eq!(
            account[0].groups,
            vec![Placement {
                group: "group0".into(),
                ordered: false,
                group_priority: 2,
                priority: 2,
            }]
        );
    }

    #[cfg(persistence)]
    #[test]
    fn test_plan_account_leaves_the_plan_at_its_first_batch() {
        let mut plan = accounted_plan();
        plan.account(|index| NAMES[index]);

        assert_eq!(indices(&plan.plan_next()), vec![2, 0]);
    }

    #[test]
    fn test_plan_no_group() {
        let tunable0 = Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel);
        let tunable1 = Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1]);

        assert_eq!(indices(&plan.plan_next()), vec![0, 1]);
        assert!(plan.plan_next().is_empty());
    }

    #[test]
    fn test_plan_falls_through_when_all_group_tunables_fail() {
        // Every tunable lives in exactly one group; the caller treats every batch as a failure
        // by continuing to call plan_next(). The plan must still surface every tunable, in priority
        // order, before going empty.
        let group0 = TuneGroup::<FakeAutotuneKey>::new("group0", |_| 2);
        let group1 = TuneGroup::<FakeAutotuneKey>::new("group1", |_| 1);

        let tunable0 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| 1);
        let tunable1 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| 2);
        let tunable2 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group1, |_| 1);
        let tunable3 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group1, |_| 2);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1, tunable2, tunable3]);

        let mut all_returned: Vec<usize> = Vec::new();
        loop {
            let batch = plan.plan_next();
            if batch.is_empty() {
                break;
            }
            all_returned.extend(batch.indices());
        }

        // Highest group (prio 2) drains first from highest intra-priority down, then next group.
        assert_eq!(all_returned, vec![1, 0, 3, 2]);
    }

    #[test]
    fn test_plan_single_group_exhausts_all_intra_priorities() {
        // A single group with multiple intra-priorities should yield each batch separately,
        // allowing the caller to continue on failures until the group is exhausted.
        let group0 = TuneGroup::<FakeAutotuneKey>::new("group0", |_| 0);

        let tunable0 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| 1);
        let tunable1 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| 2);
        let tunable2 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| 3);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1, tunable2]);

        assert_eq!(indices(&plan.plan_next()), vec![2]);
        assert_eq!(indices(&plan.plan_next()), vec![1]);
        assert_eq!(indices(&plan.plan_next()), vec![0]);
        assert!(plan.plan_next().is_empty());
    }

    #[test]
    fn test_plan_all_negative_group_advances_to_next_group() {
        // A group whose every tunable has a negative intra-priority should be skipped entirely
        // without stopping autotuning — the next group must still be reached.
        let group0 = TuneGroup::<FakeAutotuneKey>::new("group0", |_| 2);
        let group1 = TuneGroup::<FakeAutotuneKey>::new("group1", |_| 1);

        let tunable0 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| -1);
        let tunable1 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| -2);
        let tunable2 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group1, |_| 1);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1, tunable2]);

        assert_eq!(indices(&plan.plan_next()), vec![2]);
        assert!(plan.plan_next().is_empty());
    }

    #[test]
    fn test_plan_no_group_tunables_only_emitted_once_even_on_failures() {
        // The ungrouped tunables are emitted together with the first group batch. If the caller
        // keeps calling plan_next() (treating the first batch as failing), they must not be
        // re-emitted, and the plan must still advance to later groups.
        let group0 = TuneGroup::<FakeAutotuneKey>::new("group0", |_| 2);
        let group1 = TuneGroup::<FakeAutotuneKey>::new("group1", |_| 1);

        let tunable0 = Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel);
        let tunable1 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| 1);
        let tunable2 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group1, |_| 1);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1, tunable2]);

        assert_eq!(indices(&plan.plan_next()), vec![1, 0]);
        assert_eq!(indices(&plan.plan_next()), vec![2]);
        assert!(plan.plan_next().is_empty());
    }

    #[test]
    fn test_plan_multi_group_tunable_not_duplicated_across_failed_groups() {
        // tunable1 belongs to both group0 and group1. It must be returned exactly once (via its
        // higher-priority group), even if the caller continues iterating after failures.
        let group0 = TuneGroup::<FakeAutotuneKey>::new("group0", |_| 1);
        let group1 = TuneGroup::<FakeAutotuneKey>::new("group1", |_| 2);

        let tunable0 = Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel)
            .group(&group0, |_| 1)
            .group(&group1, |_| 1);
        let tunable1 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group0, |_| 2);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1]);

        let mut all_returned: Vec<usize> = Vec::new();
        loop {
            let batch = plan.plan_next();
            if batch.is_empty() {
                break;
            }
            all_returned.extend(batch.indices());
        }

        // tunable0 comes from group1 (higher priority). tunable1 is the sole member of group0
        // after cross-group dedup. No duplicates.
        assert_eq!(all_returned, vec![0, 1]);
    }

    #[test]
    fn test_plan_recurses_when_batch_is_fully_already_returned() {
        // Regression test: a tunable that lives in multiple groups was already emitted via its
        // higher-priority group, so when its lower-priority group's batch fires the only index
        // is one already present in `returned`. The plan must NOT return an empty batch here
        // (that signals "no more work" to the caller and aborts with an exhausted plan); it
        // must recurse to the next intra-priority and surface the remaining tunable.
        //
        // Cross-group dedup in strike compares (index, group id), so a
        // tunable appearing in both group_hi and group_lo isn't auto-removed from group_lo
        // when popped from group_hi: `returned` is the only guard.
        let group_hi = TuneGroup::<FakeAutotuneKey>::new("hi", |_| 2);
        let group_lo = TuneGroup::<FakeAutotuneKey>::new("lo", |_| 1);

        // tunable0 is in both groups. tunable1 is only in group_lo at a lower intra-priority.
        let tunable0 = Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel)
            .group(&group_hi, |_| 1)
            .group(&group_lo, |_| 2);
        let tunable1 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group_lo, |_| 1);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1]);

        // First call: group_hi yields tunable0.
        assert_eq!(indices(&plan.plan_next()), vec![0]);
        // Second call: group_lo's higher intra-priority batch is just tunable0 (already
        // returned), so the plan recurses and yields tunable1 rather than an empty batch.
        assert_eq!(indices(&plan.plan_next()), vec![1]);
        assert!(plan.plan_next().is_empty());
    }

    #[test]
    fn test_plan_ordered_group_is_one_batch_best_first() {
        // Every member is in the round, best first, and a negative priority still skips.
        let group =
            TuneGroup::<FakeAutotuneKey>::ordered("ordered", |_| 1, OrderedSettings::default());

        let tunable0 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group, |_| 1);
        let tunable1 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group, |_| 3);
        let tunable2 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group, |_| -1);
        let tunable3 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group, |_| 3);
        let tunable4 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group, |_| 2);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1, tunable2, tunable3, tunable4]);

        assert_eq!(indices(&plan.plan_next()), vec![1, 3, 4, 0]);
        assert!(plan.plan_next().is_empty());
    }

    #[test]
    fn test_plan_groups_ending_alone_share_one_batch() {
        // Two ordered groups of one group priority, their best members at different levels: each
        // is a batch of its own, unless both end alone, when they share the higher level's batch,
        // each member still ordered by its own priority.
        let batches = |bound_reach: BoundReach| {
            let settings = OrderedSettings::default().with_bound_reach(bound_reach);
            let high = TuneGroup::<FakeAutotuneKey>::ordered("high", |_| 1, settings);
            let low = TuneGroup::<FakeAutotuneKey>::ordered("low", |_| 1, settings);
            let tunables = [
                Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&low, |_| 0),
                Tunable::new("fake", fake_kernel).group(&high, |_| 9),
                Tunable::new("fake", fake_kernel).group(&high, |_| 5),
            ];
            let mut plan = plan_of(&FakeAutotuneKey, &tunables);
            core::iter::from_fn(|| Some(plan.plan_next()).filter(|batch| !batch.is_empty()))
                .map(|batch| indices(&batch))
                .collect::<Vec<_>>()
        };

        assert_eq!(batches(BoundReach::Batch), vec![vec![1, 2], vec![0]]);
        assert_eq!(batches(BoundReach::Group), vec![vec![1, 2, 0]]);
    }

    #[test]
    fn test_plan_batch_carries_every_group_of_an_entry() {
        // A tunable two groups bring in is one entry naming both.
        let patience = Patience {
            min_measured_count: 10,
            max_miss_count: 5,
            wait_for_priority_drop: false,
        };
        let ordered = TuneGroup::<FakeAutotuneKey>::ordered(
            "ordered",
            |_| 1,
            OrderedSettings::default().with_patience(patience),
        );
        let cutoff = TuneGroup::<FakeAutotuneKey>::new("cutoff", |_| 1);

        let tunable0 = Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel);
        let tunable1 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&ordered, |_| 2);
        let tunable2 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&cutoff, |_| 2);
        let tunable3 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&ordered, |_| 1);
        let tunable4 = Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel)
            .group(&cutoff, |_| 2)
            .group(&ordered, |_| 1);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1, tunable2, tunable3, tunable4]);
        let batch = plan.plan_next();
        let entry = |index, groups: &[GroupId], priority| BatchEntry {
            index,
            groups: groups.to_vec(),
            priority,
        };

        assert_eq!(
            batch.entries,
            vec![
                entry(1, &[ordered.id()], Some(2)),
                entry(2, &[cutoff.id()], Some(2)),
                entry(4, &[cutoff.id(), ordered.id()], Some(2)),
                entry(3, &[ordered.id()], Some(1)),
                entry(0, &[], None),
            ]
        );
    }

    #[test]
    fn test_plan_entry_names_a_group_listed_twice_once() {
        // A group listed twice on one tunable is still one group: naming it twice would
        // count each of the tunable's times twice against its patience.
        let ordered =
            TuneGroup::<FakeAutotuneKey>::ordered("ordered", |_| 1, OrderedSettings::default());

        let tunable = Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel)
            .group(&ordered, |_| 2)
            .group(&ordered, |_| 1);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable]);

        assert_eq!(
            plan.plan_next().entries,
            vec![BatchEntry {
                index: 0,
                groups: vec![ordered.id()],
                priority: Some(2),
            }]
        );
    }

    #[test]
    fn test_plan_ordered_group_keeps_the_group_cutoff() {
        // The order is within the group. A lower-priority group is still a fallback,
        // reached only once the ordered batch fails.
        let first =
            TuneGroup::<FakeAutotuneKey>::ordered("first", |_| 2, OrderedSettings::default());
        let fallback = TuneGroup::<FakeAutotuneKey>::new("fallback", |_| 1);

        let tunable0 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&first, |_| 1);
        let tunable1 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&first, |_| 2);
        let tunable2 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&fallback, |_| 1);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1, tunable2]);

        assert_eq!(indices(&plan.plan_next()), vec![1, 0]);
        assert_eq!(indices(&plan.plan_next()), vec![2]);
        assert!(plan.plan_next().is_empty());
    }

    #[test]
    fn test_plan_ordered_batch_leads_the_ungrouped_tunables() {
        // A tunable in no group must not preempt the ordered group's best candidate. The
        // batch stops at the first candidate under the bound, so whatever leads it is
        // what gets compiled.
        let group =
            TuneGroup::<FakeAutotuneKey>::ordered("ordered", |_| 1, OrderedSettings::default());

        let tunable0 = Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel);
        let tunable1 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group, |_| 1);
        let tunable2 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group, |_| 5);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1, tunable2]);

        assert_eq!(indices(&plan.plan_next()), vec![2, 1, 0]);
        assert!(plan.plan_next().is_empty());
    }

    #[test]
    fn test_plan_ordered_batch_is_not_jumped_by_a_cutoff_group_beside_it() {
        // Both groups sit at group priority 1. The ordered batch is planned at its best
        // member's priority, so the cutoff member under it is a fallback behind the batch
        // and cannot take a round of its own in front of it, where a short circuit would
        // skip the ordered group whole.
        let ordered =
            TuneGroup::<FakeAutotuneKey>::ordered("ordered", |_| 1, OrderedSettings::default());
        let cutoff = TuneGroup::<FakeAutotuneKey>::new("cutoff", |_| 1);

        let tunable0 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&ordered, |_| 3);
        let tunable1 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&ordered, |_| 1);
        let tunable2 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&cutoff, |_| 2);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1, tunable2]);

        assert_eq!(indices(&plan.plan_next()), vec![0, 1]);
        assert_eq!(indices(&plan.plan_next()), vec![2]);
        assert!(plan.plan_next().is_empty());
    }

    #[test]
    fn test_plan_cutoff_member_above_the_ordered_batch_still_leads() {
        // The interleaving cuts both ways. A cutoff member priced above the ordered
        // group's best keeps its round in front, and one priced level with it joins the
        // batch, ordered among the members by priority.
        let ordered =
            TuneGroup::<FakeAutotuneKey>::ordered("ordered", |_| 1, OrderedSettings::default());
        let cutoff = TuneGroup::<FakeAutotuneKey>::new("cutoff", |_| 1);

        let tunable0 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&ordered, |_| 2);
        let tunable1 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&ordered, |_| 1);
        let tunable2 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&cutoff, |_| 3);
        let tunable3 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&cutoff, |_| 2);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1, tunable2, tunable3]);

        assert_eq!(indices(&plan.plan_next()), vec![2]);
        assert_eq!(indices(&plan.plan_next()), vec![0, 3, 1]);
        assert!(plan.plan_next().is_empty());
    }

    #[test]
    fn test_plan_same_named_groups_do_not_strike_each_other_out() {
        // Two groups may share a name, and the cross-level dedup must still tell them
        // apart. Keyed on the name, popping `hi`'s discarded negative level takes
        // tunable1 out of `lo`'s plan and the only viable candidate is never benchmarked.
        let hi = TuneGroup::<FakeAutotuneKey>::new("shared", |_| 2);
        let lo = TuneGroup::<FakeAutotuneKey>::new("shared", |_| 1);

        let tunable0 =
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&hi, |_| 1);
        let tunable1 = Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel)
            .group(&hi, |_| -1)
            .group(&lo, |_| 1);

        let key = FakeAutotuneKey;
        let mut plan = plan_of(&key, &[tunable0, tunable1]);

        assert_eq!(indices(&plan.plan_next()), vec![0]);
        assert_eq!(indices(&plan.plan_next()), vec![1]);
        assert!(plan.plan_next().is_empty());
    }

    #[derive(Clone, Copy, Hash, PartialEq, Eq, Serialize, Deserialize, Debug)]
    struct SizeKey(pub i8);

    impl Display for SizeKey {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            write!(f, "SizeKey({})", self.0)
        }
    }

    impl AutotuneKey for SizeKey {}

    #[test]
    fn test_plan_orders_each_key_by_its_own_priorities() {
        // The plan asks every priority function of the key it is built for: two keys that
        // rank the same members in opposite orders get opposite batches, and members the
        // key ties stay in registration order.
        let group = TuneGroup::<SizeKey>::ordered("ordered", |_| 2, OrderedSettings::default());
        let tunables = || {
            [
                Tunable::<SizeKey, (), ()>::new("rises", fake_kernel)
                    .group(&group, |key: &SizeKey| key.0),
                Tunable::<SizeKey, (), ()>::new("falls", fake_kernel)
                    .group(&group, |key: &SizeKey| 10 - key.0),
                Tunable::<SizeKey, (), ()>::new("flat", fake_kernel).group(&group, |_| 5),
            ]
        };

        assert_eq!(
            indices(&plan_of(&SizeKey(9), &tunables()).plan_next()),
            vec![0, 2, 1]
        );
        assert_eq!(
            indices(&plan_of(&SizeKey(1), &tunables()).plan_next()),
            vec![1, 2, 0]
        );
        assert_eq!(
            indices(&plan_of(&SizeKey(5), &tunables()).plan_next()),
            vec![0, 1, 2]
        );
    }

    /// An ordered group of `priorities.len()` members, each at its priority, and an ungrouped
    /// tunable after them.
    fn ordered_plan(priorities: &[i8]) -> TunePlanner {
        let group =
            TuneGroup::<FakeAutotuneKey>::ordered("ordered", |_| 1, OrderedSettings::default());
        let mut tunables: Vec<_> = priorities
            .iter()
            .map(|&priority| {
                Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel)
                    .group(&group, move |_| priority)
            })
            .collect();
        tunables.push(Tunable::new("ungrouped", fake_kernel));
        plan_of(&FakeAutotuneKey, &tunables)
    }

    /// What [`TunePlanner::plan_top`] hands over, each candidate serving unless `declines` names it.
    fn queued(mut plan: TunePlanner, parallelism: usize, declines: &[usize]) -> Vec<usize> {
        let mut queued = Vec::new();
        plan.plan_top(parallelism, |index| {
            queued.push(index);
            !declines.contains(&index)
        });
        queued
    }

    #[test]
    fn test_plan_top_takes_every_candidate_tied_at_the_top() {
        let plan = ordered_plan(&[9, 9, 9, 9, 3, 3]);
        assert_eq!(queued(plan, 2, &[]), vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_plan_top_extends_a_small_top_to_the_parallelism() {
        let plan = ordered_plan(&[3, 9, 5, 7, 1]);
        assert_eq!(queued(plan, 3, &[]), vec![1, 3, 2]);
    }

    #[test]
    fn test_plan_top_does_not_count_a_declining_candidate() {
        let plan = ordered_plan(&[3, 9, 5, 7, 1]);
        assert_eq!(queued(plan, 2, &[3]), vec![1, 3, 2]);
    }

    #[test]
    fn test_plan_top_stops_at_a_batch_that_served() {
        let first = TuneGroup::<FakeAutotuneKey>::new("first", |_| 2);
        let fallback = TuneGroup::<FakeAutotuneKey>::new("fallback", |_| 1);
        let tunables = || {
            [
                Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&first, |_| 1),
                Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel)
                    .group(&fallback, |_| 1),
                Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel)
                    .group(&fallback, |_| 1),
            ]
        };
        let plan = || plan_of(&FakeAutotuneKey, &tunables());

        assert_eq!(queued(plan(), 4, &[]), vec![0]);
    }

    #[test]
    fn test_plan_top_falls_back_past_a_batch_that_served_nothing() {
        let first = TuneGroup::<FakeAutotuneKey>::new("first", |_| 2);
        let fallback = TuneGroup::<FakeAutotuneKey>::new("fallback", |_| 1);
        let tunables = [
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&first, |_| 1),
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&fallback, |_| 1),
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&fallback, |_| 1),
        ];

        assert_eq!(
            queued(plan_of(&FakeAutotuneKey, &tunables), 4, &[0]),
            vec![0, 1, 2]
        );
    }

    #[test]
    fn test_plan_top_hands_over_the_whole_plan_when_nothing_serves() {
        let plan = ordered_plan(&[2, 1]);
        assert_eq!(queued(plan, 1, &[0, 1, 2]), vec![0, 1, 2]);
    }

    /// A priority that panics, as an estimate reading a dimension its key lacks would.
    #[cfg(feature = "std")]
    fn panicking(_: &FakeAutotuneKey) -> i8 {
        panic!("dimension not present")
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_panicking_priority_leaves_only_its_candidate_out() {
        let group = TuneGroup::<FakeAutotuneKey>::new("group", |_| 1);
        let tunables = [
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group, panicking),
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group, |_| 1),
        ];

        let plan = plan_of(&FakeAutotuneKey, &tunables);

        assert_eq!(plan.order(), vec![(1, Some(0)), (0, None)]);
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_panicking_group_priority_leaves_its_members_out() {
        let broken = TuneGroup::<FakeAutotuneKey>::new("broken", panicking);
        let group = TuneGroup::<FakeAutotuneKey>::new("group", |_| 1);
        let tunables = [
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&broken, |_| 2),
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group, |_| 1),
        ];

        let plan = plan_of(&FakeAutotuneKey, &tunables);

        assert_eq!(plan.order(), vec![(1, Some(0)), (0, None)]);
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_panicking_priority_in_one_group_keeps_the_candidate_in_its_other_groups() {
        let broken = TuneGroup::<FakeAutotuneKey>::new("broken", |_| 2);
        let group = TuneGroup::<FakeAutotuneKey>::new("group", |_| 1);
        let tunables = [Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel)
            .group(&broken, panicking)
            .group(&group, |_| 1)];

        let plan = plan_of(&FakeAutotuneKey, &tunables);

        assert_eq!(plan.order(), vec![(0, Some(0))]);
    }

    #[cfg(feature = "std")]
    #[test]
    fn every_priority_panicking_plans_no_batch() {
        let group = TuneGroup::<FakeAutotuneKey>::new("group", |_| 1);
        let tunables = [
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group, panicking),
            Tunable::<FakeAutotuneKey, (), ()>::new("fake", fake_kernel).group(&group, panicking),
        ];

        let mut plan = plan_of(&FakeAutotuneKey, &tunables);

        assert!(plan.plan_next().is_empty());
    }

    fn fake_kernel(_: ()) -> Result<(), String> {
        Ok(())
    }
}
