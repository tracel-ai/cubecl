//! Host model of a barrier slot's protocol, checked over every interleaving of producers and
//! consumers for deadlock, early reads and early refills.

use std::collections::HashSet;

/// One mbarrier: arrivals per phase, arrivals so far, and the phase's parity.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct Mbarrier {
    arrivals: u32,
    arrived: u32,
    parity: u32,
}

impl Mbarrier {
    fn new(arrivals: u32) -> Mbarrier {
        Mbarrier {
            arrivals,
            arrived: 0,
            parity: 0,
        }
    }

    fn arrive(&mut self) {
        self.arrived += 1;
        if self.arrived == self.arrivals {
            self.complete_phase();
        }
    }

    /// Start the next phase: no arrivals yet, the parity flipped.
    fn complete_phase(&mut self) {
        self.arrived = 0;
        self.parity ^= 1;
    }

    fn passes_waited_parity(&self, waited: u32) -> bool {
        self.parity != waited
    }
}

/// One slot: its two barriers, the region it holds, and its current readers.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct Slot {
    full: Mbarrier,
    empty: Mbarrier,
    holds: Option<usize>,
    readers: u32,
}

/// One unit's place in its side's walk.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct Unit {
    step: usize,
    waiting: bool,
}

impl Unit {
    fn new() -> Unit {
        Unit {
            step: 0,
            waiting: true,
        }
    }

    fn parity_at_depth(&self, depth: usize) -> u32 {
        ((self.step / depth) % 2) as u32
    }
}

/// The protocol's whole state.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct State {
    slots: Vec<Slot>,
    producers: Vec<Unit>,
    consumers: Vec<Unit>,
}

/// The shape of one run; producer 0 is the elected unit, the only one that writes.
#[derive(Clone, Copy, Debug)]
struct Shape {
    depth: usize,
    regions: usize,
    producers: u32,
    consumers: u32,
    /// Whether `full` counts every producer's arrival or the elected unit's alone.
    publishes_all: bool,
}

impl Shape {
    fn publishers(&self) -> u32 {
        if self.publishes_all {
            self.producers
        } else {
            1
        }
    }

    fn start(&self) -> State {
        State {
            slots: (0..self.depth)
                .map(|_| Slot {
                    full: Mbarrier::new(self.publishers()),
                    empty: Mbarrier::new(self.consumers),
                    holds: None,
                    readers: 0,
                })
                .collect(),
            producers: (0..self.producers).map(|_| Unit::new()).collect(),
            consumers: (0..self.consumers).map(|_| Unit::new()).collect(),
        }
    }

    fn done(&self, state: &State) -> bool {
        let walked = |units: &Vec<Unit>| units.iter().all(|u| u.step == self.regions && u.waiting);
        walked(&state.producers) && walked(&state.consumers)
    }

    /// Walk every reachable state, checking the protocol; returns the state count.
    fn explore(&self) -> usize {
        self.explore_from(self.start())
    }

    /// [`explore`](Shape::explore) from a caller-supplied state.
    fn explore_from(&self, start: State) -> usize {
        let mut seen = HashSet::new();
        let mut stack = vec![start.clone()];
        seen.insert(start);

        while let Some(state) = stack.pop() {
            let next = state.moves(*self);
            if next.is_empty() {
                self.check_ended(&state);
            }
            push_unseen(&mut seen, &mut stack, next);
        }

        seen.len()
    }

    /// Check `state`, where no unit can move, is the walk's end: every unit finished, every slot
    /// filled as often as it was read and no reader left in it.
    fn check_ended(&self, state: &State) {
        assert!(
            self.done(state),
            "every unfinished unit is waiting and none can pass: {self:?} deadlocks at \
             {state:?}"
        );
        for (s, slot) in state.slots.iter().enumerate() {
            assert_eq!(
                slot.full.parity, slot.empty.parity,
                "slot {s} was filled and read a different number of times"
            );
            assert_eq!(slot.readers, 0, "slot {s} ends with a reader in it");
        }
    }
}

/// Push onto `stack` each state of `next` not yet in `seen`, recording it there.
fn push_unseen(seen: &mut HashSet<State>, stack: &mut Vec<State>, next: Vec<State>) {
    stack.extend(next.into_iter().filter(|state| seen.insert(state.clone())));
}

impl State {
    /// Every state one unit's move could lead to: each producer's, then each consumer's.
    fn moves(&self, shape: Shape) -> Vec<State> {
        let producers = (0..self.producers.len()).filter_map(|u| self.producer_move(shape, u));
        let consumers = (0..self.consumers.len()).filter_map(|u| self.consumer_move(shape, u));
        producers.chain(consumers).collect()
    }

    /// The state producer `u`'s move leads to, `None` where it finished or waits.
    fn producer_move(&self, shape: Shape, u: usize) -> Option<State> {
        let unit = &self.producers[u];
        if unit.step == shape.regions {
            return None;
        }
        let slot = unit.step % shape.depth;
        if unit.waiting {
            self.producer_acquires(shape, u, slot)
        } else {
            Some(self.producer_releases(shape, u, slot))
        }
    }

    /// Producer `u` passing `empty` on slot `slot`, `None` where it waits.
    fn producer_acquires(&self, shape: Shape, u: usize, slot: usize) -> Option<State> {
        let unit = &self.producers[u];
        if !self.slots[slot]
            .empty
            .passes_waited_parity(unit.parity_at_depth(shape.depth) ^ 1)
        {
            return None;
        }
        let mut after = self.clone();
        // Only the elected unit writes, so only its pass must mean the slot is free.
        if u == 0 {
            after.write_slot(slot, unit.step);
        }
        after.producers[u].waiting = false;
        Some(after)
    }

    /// Slot `slot` written with region `step` by the elected unit.
    fn write_slot(&mut self, slot: usize, step: usize) {
        assert!(
            self.slots[slot].holds.is_none() || self.slots[slot].readers == 0,
            "a slot was refilled while a consumer was still reading it"
        );
        self.slots[slot].holds = Some(step);
    }

    /// Producer `u` publishing slot `slot` and stepping on.
    fn producer_releases(&self, shape: Shape, u: usize, slot: usize) -> State {
        let mut after = self.clone();
        if shape.publishes_all || u == 0 {
            after.slots[slot].full.arrive();
        }
        after.producers[u].step += 1;
        after.producers[u].waiting = true;
        after
    }

    /// The state consumer `u`'s move leads to, `None` where it finished or waits.
    fn consumer_move(&self, shape: Shape, u: usize) -> Option<State> {
        let unit = &self.consumers[u];
        if unit.step == shape.regions {
            return None;
        }
        let slot = unit.step % shape.depth;
        if unit.waiting {
            self.consumer_acquires(shape, u, slot)
        } else {
            Some(self.consumer_releases(u, slot))
        }
    }

    /// Consumer `u` passing `full` on slot `slot` and reading it, `None` where it waits.
    fn consumer_acquires(&self, shape: Shape, u: usize, slot: usize) -> Option<State> {
        let unit = &self.consumers[u];
        if !self.slots[slot]
            .full
            .passes_waited_parity(unit.parity_at_depth(shape.depth))
        {
            return None;
        }
        let mut after = self.clone();
        assert_eq!(
            after.slots[slot].holds,
            Some(unit.step),
            "a slot was read holding a region other than the one being walked"
        );
        after.slots[slot].readers += 1;
        after.consumers[u].waiting = false;
        Some(after)
    }

    /// Consumer `u` freeing slot `slot` and stepping on.
    fn consumer_releases(&self, u: usize, slot: usize) -> State {
        let mut after = self.clone();
        after.slots[slot].readers -= 1;
        after.slots[slot].empty.arrive();
        after.consumers[u].step += 1;
        after.consumers[u].waiting = true;
        after
    }
}

#[test]
fn the_two_sides_agree_however_they_interleave() {
    for depth in 1..=3 {
        for regions in 1..=4 {
            for consumers in 1..=3 {
                let shape = Shape {
                    depth,
                    regions,
                    producers: 2,
                    consumers,
                    publishes_all: true,
                };
                assert!(shape.explore() > 0);
            }
        }
    }
}

#[test]
fn a_single_slot_never_runs_ahead() {
    let shape = Shape {
        depth: 1,
        regions: 3,
        producers: 1,
        consumers: 1,
        publishes_all: true,
    };
    shape.explore();
}

#[test]
fn the_producer_runs_at_most_a_ring_ahead() {
    let shape = Shape {
        depth: 2,
        regions: 4,
        producers: 1,
        consumers: 1,
        publishes_all: true,
    };
    let mut seen = HashSet::new();
    let mut stack = vec![shape.start()];
    seen.insert(shape.start());
    let mut lead = 0;
    while let Some(state) = stack.pop() {
        lead = lead.max(state.producers[0].step - state.consumers[0].step);
        push_unseen(&mut seen, &mut stack, state.moves(shape));
    }
    assert_eq!(lead, shape.depth);
}

/// `empty` armed for more units than read it deadlocks.
#[test]
#[should_panic(expected = "deadlocks")]
fn a_slot_freed_by_fewer_units_than_it_waits_for_hangs() {
    let shape = Shape {
        depth: 1,
        regions: 2,
        producers: 1,
        consumers: 1,
        publishes_all: true,
    };
    let mut start = shape.start();
    start.slots[0].empty.arrivals = 2;
    shape.explore_from(start);
}

/// `full` published by the elected unit alone lets a second filling plane drift and deadlock.
#[test]
#[should_panic(expected = "deadlocks")]
fn a_slot_published_by_the_elected_unit_alone_lets_a_second_filling_plane_drift() {
    let shape = Shape {
        depth: 1,
        regions: 1,
        producers: 2,
        consumers: 1,
        publishes_all: false,
    };
    shape.explore();
}
