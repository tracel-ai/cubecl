//! A box the runs of a share hold parts of, merged by the last run to arrive: the [`LastArrival`].

use cubecl::prelude::*;

use crate::algebra::monoid::Monoid;
use crate::launch::arg::adding::combining_tile;
use crate::launch::arg::destination::{ServedDestination, ServedDestinationExpand};
use crate::launch::arg::tensor::TileTensor;
use crate::space::base::Space;
use crate::space::partition::base::Partitioning;
use crate::space::region::Region;
use crate::space::walk::base::Walk;
use crate::space::walk::portion::Portion;
use crate::tile::base::Tile;

/// One output box of a [`Levels::shared_by`](crate::Levels::shared_by) share, held whole by one run or in parts by several
/// (`Portion::holders`). A run holding it whole hands its sum straight on to the output. Each run
/// holding a part parks it in a slot of its own and counts itself in at the box; the last to count
/// adds the box's slots in the order of their runs and hands the total on to the output.
///
/// No run waits on another, so the merge does not depend on how the device schedules cubes. The
/// parts are added in the order of their runs, so the total is the same bits whichever run arrives
/// last.
///
/// The slots are one operand over the output's dimensions, in its order, of two boxes a run
/// ([`Partitioning::arrival_slots`]): the first holds the part of the box the run starts in, the
/// second the part of the box it ends in. A run's other boxes are its own whole, so no part needs a
/// third. The counters are one `u32` a box ([`Partitioning::arrival_counters`]), holding zero, and
/// left holding zero. A count publishes the run's part at device scope first, so it runs only where
/// the runtime hands one cube's writes to another within a dispatch (`device_memory_scope`).
#[derive(CubeType)]
pub struct LastArrival<'a> {
    /// The slots, as the boxes of [`Partitioning::arrival_slots`]'s space.
    slots: Tile,
    /// The slots written adding into what they hold, as the last run sums into the first's.
    adding: Tile,
    /// The slot boxes, one flat index: a run's two are `2 · run` and the next.
    boxes: Walk,
    /// This run's slot of this box.
    own: Tile,
    arrivals: &'a [Atomic<u32>],
    /// This run's box of the output.
    region: Region,
    /// This box's counter.
    counter: usize,
    /// The runs holding parts of this box, from the first.
    first: usize,
    holders: usize,
    /// The first run's slot of this box: its second where it started in a box before.
    first_slot: usize,
}

#[cube]
pub fn last_arrival<'a, 't, V: Size>(
    this: &mut TileTensor<'a>,
    partitioning: &Partitioning,
    portion: &Portion,
    i: usize,
    arrivals: &'t [Atomic<u32>],
) -> LastArrival<'t> {
    last_arrival_monoid::<V>(this, partitioning, portion, i, arrivals, Monoid::Sum)
}

/// [`last_arrival`] combining parked partial boxes under `monoid` (`Sum`, `Prod`, `Max`, `Min`).
#[cube]
pub fn last_arrival_monoid<'a, 't, V: Size>(
    this: &mut TileTensor<'a>,
    partitioning: &Partitioning,
    portion: &Portion,
    i: usize,
    arrivals: &'t [Atomic<u32>],
    #[comptime] monoid: Monoid,
) -> LastArrival<'t> {
    let boxes_space = comptime!(
        partitioning
            .clone()
            .arrival_slots_space(this.spec().dimensions())
    );
    let launched = partitioning.space();
    let boxes = Partitioning::from_parts(
        Space::with_sizes(boxes_space.space(), launched.sizes().clone()),
        boxes_space.levels().to_vec(),
    );
    let (first, holders) = portion.nth_holders(i);
    let run = portion.run();
    let first_slot = 2 * first + select(portion.starts_in(i, first), 0usize, 1usize);
    let slots = this.tile_mut(&boxes);
    let define!(Served) = this.element();
    let walk = boxes.walk();
    let own_box = walk.region(2 * run + select(portion.starts_in(i, run), 0usize, 1usize));
    let own = slots.at(&own_box);
    // The merge combines every later run's part into the first run's slot, which already holds
    // that run's part: no write replaces.
    let first_turn = false;
    LastArrival::<'t> {
        slots,
        adding: combining_tile::<Served, V>(this, &boxes, first_turn, monoid),
        boxes: walk,
        own,
        arrivals,
        region: portion.region(i),
        counter: portion.nth_index(i),
        first,
        holders,
        first_slot,
    }
}

#[cube]
impl<'a> LastArrival<'a> {
    /// This run's slot of its box: what a sum it hands on is opened on.
    pub fn tile(&self) -> Tile {
        self.own.clone()
    }

    /// Hand `sum`, opened on [`tile`](LastArrival::tile), on to `dest` at this box: the sum
    /// itself where this run holds the box whole, otherwise parked, and the total merged by the
    /// last run to arrive, which alone hands it on. Every unit of the cube reaches it.
    pub fn hand_on<D: ServedDestination>(&self, sum: &Tile, dest: &D) {
        let slot = self.own.projection();
        let output = dest.tile().projection();
        comptime!(assert!(
            slot.dimensions() == output.dimensions(),
            "LastArrival::hand_on: the slots span {:?} and the output {:?}; a sum opened on a slot \
             drains into the output dimension for dimension, so the slots span the output's dimensions in its order",
            slot.dimensions(),
            output.dimensions()
        ));
        if self.holders == 1 {
            sum.consumed_by::<D>(dest, &self.region);
        } else {
            self.park::<D>(sum, dest);
        }
    }
}

#[cube]
impl<'a> LastArrival<'a> {
    /// Park `sum` in this run's slot and count the run in at the box; the last run to arrive
    /// merges the box's parts into `dest`.
    fn park<D: ServedDestination>(&self, sum: &Tile, dest: &D) {
        sum.drained_into(&self.tile());
        // The part lands at device scope before the run counts itself in.
        sync_storage();
        let mut arrived = Shared::<[u32]>::new_slice(1usize);
        self.count_in(&mut arrived);
        sync_cube();
        // Uniform across the cube: only the last run merges.
        if arrived[0] as usize + 1 == self.holders {
            self.merge::<D>(dest);
        }
    }

    /// Count this run in at the box, `arrived` holding how many came before it.
    fn count_in(&self, arrived: &mut Shared<[u32]>) {
        if UNIT_POS == 0 {
            arrived[0] = self.arrivals[self.counter].fetch_add(1u32);
        }
    }

    /// Add every run's part of the box into the first's slot, in the order of the runs, hand the
    /// total on to `dest` and leave the counter at zero.
    fn merge<D: ServedDestination>(&self, dest: &D) {
        // What the other runs parked is acquired before it is read.
        sync_storage();
        let total = self.boxes.region(self.first_slot);
        let mut sum_into = self.adding.at(&total);
        // Every run after the first starts in this box: its part is in its first slot.
        for run in self.first + 1..self.first + self.holders {
            sum_into.copy_from(&self.slots.at(&self.boxes.region(2 * run)));
        }
        // Every line of the total is in before any is read back.
        sync_storage();
        self.slots.at(&total).consumed_by::<D>(dest, &self.region);
        if UNIT_POS == 0 {
            self.arrivals[self.counter].store(0u32);
        }
    }
}
