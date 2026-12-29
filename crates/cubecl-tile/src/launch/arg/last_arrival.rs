//! A box the runs of a share hold parts of, merged by the last run to arrive: the [`LastArrival`].

use core::marker::PhantomData;

use cubecl::ir::{ExpandValue, VectorSize};
use cubecl::prelude::*;
use cubecl::unexpanded;
use cubecl_std::tensor::{
    ErasedTensor, ErasedTensorExpand, ErasedTensorOperationsExpand, ReadsLines,
};

use crate::launch::arg::destination::{ServedDestination, ServedDestinationExpand};
use crate::launch::arg::tensor::TileTensor;
use crate::layout::storage::runtime_geometry::RuntimeGeometry;
use crate::space::base::Space;
use crate::space::partition::base::Partitioning;
use crate::space::region::Region;
use crate::space::walk::base::Walk;
use crate::space::walk::portion::Portion;
use crate::tile::base::Tile;
use crate::tile::kind::memory::global::GlobalOperand;

/// One output box of a [`Levels::shared_by`](crate::Levels::shared_by) share, held whole by one run or in parts by several
/// (`Portion::holders`). A run holding it whole hands its sum straight on to the output. Each run
/// holding a part parks it in a slot of its own and counts itself in at the box; the last to count
/// adds the box's slots in the order of their runs in registers and hands the total straight on to
/// the output.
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
    /// A virtual tile reading the run-ordered sum of this box's slots in registers (indexed at
    /// slot 0 of `boxes`).
    merged: Tile,
    /// The slot boxes, one flat index: a run's two are `2 · run` and the next.
    boxes: Walk,
    /// This run's slot of this box.
    own: Tile,
    arrivals: &'a [Atomic<u32>],
    /// This run's box of the output.
    region: Region,
    /// This box's counter.
    counter: usize,
    /// The number of runs holding parts of this box.
    holders: usize,
}

#[cube]
pub fn last_arrival<'a, 't, V: Size>(
    this: &mut TileTensor<'a>,
    partitioning: &Partitioning,
    portion: &Portion,
    i: usize,
    arrivals: &'t [Atomic<u32>],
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
    let stacked = comptime!(this.spec().dimensions()[0]);
    let stacked_axis = comptime!(this.spec().projection().sole_axis(stacked));
    let slot_edge = comptime!(
        boxes_space.levels()[0]
            .child(boxes_space.space())
            .shape()
            .extent(stacked)
    );
    let lines = this.lines::<Served, V>();
    let slot_stride = (slot_edge * lines.stride(stacked_axis)) / V::value();
    let geometry = RuntimeGeometry::of_tensor::<Vector<Served, V>>(
        lines,
        comptime!(this.spec().projection().physical_rank()),
    );
    let merged = GlobalOperand::source::<Served>(
        merged_slots_source::<Served, V>(lines, slot_stride, first_slot, first, holders),
        geometry,
        V::value(),
        comptime!(boxes.space().clone()),
        comptime!(this.spec().clone()),
    )
    .tile::<Served>(comptime!(boxes.levels().to_vec()));
    LastArrival::<'t> {
        merged,
        boxes: walk,
        own,
        arrivals,
        region: portion.region(i),
        counter: portion.nth_index(i),
        holders,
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

    /// Count this run in at the box, `arrived` holding how many came before it, and reset the
    /// counter immediately once the last holder has checked in so no later run touches it again.
    fn count_in(&self, arrived: &mut Shared<[u32]>) {
        if UNIT_POS == 0 {
            let prev = self.arrivals[self.counter].fetch_add(1u32);
            arrived[0] = prev;
            if prev as usize + 1 == self.holders {
                self.arrivals[self.counter].store(0u32);
            }
        }
    }

    /// Sum every run's parked slot of the box in run order in registers and hand the total
    /// directly on to `dest`.
    fn merge<D: ServedDestination>(&self, dest: &D) {
        // What the other runs parked is acquired before it is read.
        sync_storage();
        let origin = self.boxes.region(0usize);
        self.merged.at(&origin).consumed_by::<D>(dest, &self.region);
    }
}

/// An erased read-only tensor over `values` that reads each line of slot `0` as the run-ordered
/// sum of `first_slot` and every subsequent holder's first slot (`2 * run`).
#[allow(clippy::extra_unused_type_parameters)]
fn merged_slots_source<E: Numeric, N: Size>(
    _values: &Tensor<Vector<E, N>>,
    _slot_stride: usize,
    _first_slot: usize,
    _first: usize,
    _holders: usize,
) -> ErasedTensor<E, ReadOnly> {
    unexpanded!()
}

mod merged_slots_source {
    use super::*;

    pub fn expand<E: Numeric, N: Size>(
        _scope: &Scope,
        values: &<Tensor<Vector<E, N>> as CubeType>::ExpandType,
        slot_stride: NativeExpand<usize>,
        first_slot: NativeExpand<usize>,
        first: NativeExpand<usize>,
        holders: NativeExpand<usize>,
    ) -> ErasedTensorExpand<E, ReadOnly> {
        ErasedTensorExpand::new(MergedSlotsSource::<E, N> {
            values: ExpandTypeClone::clone_unchecked(values),
            slot_stride,
            first_slot,
            first,
            holders,
            _n: PhantomData,
        })
    }
}

/// Backing that reduces all holders' parked slots for one line in run order in registers.
struct MergedSlotsSource<E: Numeric, N: Size> {
    values: <Tensor<Vector<E, N>> as CubeType>::ExpandType,
    slot_stride: NativeExpand<usize>,
    first_slot: NativeExpand<usize>,
    first: NativeExpand<usize>,
    holders: NativeExpand<usize>,
    _n: PhantomData<N>,
}

impl<E: Numeric, N: Size> ErasedTensorOperationsExpand<E> for MergedSlotsSource<E, N> {
    fn __expand_vector_size_method(&self, scope: &Scope) -> VectorSize {
        <N as Size>::__expand_value(scope)
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        self.values.__expand_buffer_len_method(scope)
    }

    fn __expand_read_line_method(&self, scope: &Scope, index: NativeExpand<usize>) -> ExpandValue {
        sum_slots_line::expand::<E, N>(
            scope,
            &self.values,
            index,
            self.slot_stride,
            self.first_slot,
            self.first,
            self.holders,
        )
        .expand
    }
}

impl<E: Numeric, N: Size> ReadsLines<E> for MergedSlotsSource<E, N> {}

/// Sum one box-relative line `index` across `first_slot` and `first + 1 .. first + holders` in
/// exact run order.
#[cube]
fn sum_slots_line<E: Numeric, N: Size>(
    values: &Tensor<Vector<E, N>>,
    index: usize,
    slot_stride: usize,
    first_slot: usize,
    first: usize,
    holders: usize,
) -> Vector<E, N> {
    let mut acc = values[first_slot * slot_stride + index];
    for run in first + 1..first + holders {
        acc += values[2 * run * slot_stride + index];
    }
    acc
}
