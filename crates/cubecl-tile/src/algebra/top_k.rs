//! The `K` best values seen, each with the index it was read at, for the top-k.

use core::marker::PhantomData;

use cubecl::prelude::*;

use super::carrier::Carrier;
use super::indexed::{Indexed, nan_lanes, ordered_only, step_cursor, wins};
use super::monoid::Monoid;
use super::unit_share::UnitShare;

/// The most steps a `K`-by-`K` walk of a [`TopK`] is unrolled to, up to `k = 64`: within it the
/// list stays in registers. Past it, as for the `k = 300` of an object-detection head, the walks
/// stay loops, since unrolled the kernel grows with `K²` and the backend compilers stop
/// returning from it. A loop around a walk, over the values a list takes in from memory, stays a
/// loop whatever `K`: unrolled, its code outgrows the instruction cache.
pub const TOP_K_UNROLL_BUDGET: usize = 4096;

/// The `K` best values seen, each with the index it was read at, best first, pointwise on
/// vectors: `Monoid::Max` over it is the top-k, `Monoid::Min` the bottom-k.
///
/// Best is [`Indexed`]'s order: the larger value under `Max` (smaller under `Min`), then the lower
/// index, a NaN ahead of every number. Combining two lists keeps the `K` best of both, which is
/// associative and commutative, and the identity is `K` of [`Indexed`]'s identity. The plane step
/// finds the unit that held a winner by its index.
///
/// # Assumptions
///
/// - The monoid is `Max` or `Min`.
/// - The caller of [`new`](Self::new) and [`set_slot`](Self::set_slot) keeps the list best first,
///   each index in it once but the identity's, before an `insert`, a combine or a read as a list.
#[derive(CubeType, CubeTypeMut, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct TopK<E: Numeric, N: Size, K: Size> {
    /// The kept values, best first, read by their slot.
    values: Array<Vector<E, N>>,
    /// The index each kept value was read at, read by the value's slot.
    indices: Array<Vector<u32, N>>,
    #[cube(comptime)]
    k: PhantomData<K>,
}

#[cube]
impl<E: Numeric, N: Size, K: Size> TopK<E, N, K> {
    /// The list holding `values`, best first, each read at its index in `indices`: a list stored
    /// apart and read back.
    pub fn new(values: Array<Vector<E, N>>, indices: Array<Vector<u32, N>>) -> Self {
        TopK::<E, N, K> {
            values,
            indices,
            k: comptime!(PhantomData),
        }
    }

    /// The value in slot `slot`, the best first.
    pub fn value(&self, slot: usize) -> Vector<E, N> {
        self.values[slot]
    }

    /// The index the value in slot `slot` was read at.
    pub fn index(&self, slot: usize) -> Vector<u32, N> {
        self.indices[slot]
    }

    /// Slot `slot` set to `value`, read at `index`.
    pub fn set_slot(&mut self, slot: usize, value: Vector<E, N>, index: Vector<u32, N>) {
        self.values[slot] = value;
        self.indices[slot] = index;
    }

    /// `value`, read at `index`, kept in this list if it is among the `K` best: the one-item
    /// combine, `K` steps where combining with a list of one is `K * K`. In place, since a
    /// reduction inserts once a value read: a list returned anew is copied back slot by slot.
    ///
    /// A value that is no NaN on any lane, almost every value, walks with the compares numbers
    /// take: it moves into a slot it beats by value, or ties by value at a lower index, and a NaN
    /// slot, which compares false, stays ahead of it as the order wants. It skips the walk where
    /// it beats the last kept slot on no lane: over a long row, almost every value. Its walk
    /// unrolls within [`TOP_K_UNROLL_BUDGET`]. A value with a NaN, rare, walks in the full order,
    /// and that walk stays a loop: unrolled beside the first, it would double the walks' code.
    /// For a list in registers, the loop turns the list instead of picking a slot at run time
    /// (`walk_turning`).
    ///
    /// # Panics
    ///
    /// As the kernel expands, where the monoid is neither `Max` nor `Min`.
    pub fn insert(
        &mut self,
        value: Vector<E, N>,
        index: Vector<u32, N>,
        #[comptime] monoid: Monoid,
    ) {
        insert_value::<E, N, K>(self, value, index, monoid)
    }

    /// `value`, read at `index`, kept in this list if it is among the `K` best, every step
    /// comparing in the full order (value, then the lower index, NaN first): for values that
    /// may be NaN, such as another list's. One walk, where [`insert`](Self::insert) has two,
    /// so an unrolled combine stays half the size. A value the last kept slot beats on every
    /// lane skips the walk.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where the monoid is neither `Max` nor `Min`.
    pub fn insert_in_full_order(
        &mut self,
        value: Vector<E, N>,
        index: Vector<u32, N>,
        #[comptime] monoid: Monoid,
    ) {
        insert_in_order::<E, N, K>(self, value, index, monoid)
    }
}

/// [`TopK::insert_in_full_order`].
#[cube]
fn insert_in_order<E: Numeric, N: Size, K: Size>(
    this: &mut TopK<E, N, K>,
    value: Vector<E, N>,
    index: Vector<u32, N>,
    #[comptime] monoid: Monoid,
) {
    ordered_only(monoid);
    let k = K::value();
    let last = Indexed::<E, N> {
        value: this.values[k - 1],
        index: this.indices[k - 1],
    };
    let read = Indexed::<E, N> { value, index };
    if any_lane::<N>(wins::<E, N>(read, last, monoid)) {
        this.walk_in_full_order(
            value,
            index,
            monoid,
            comptime!(k * k <= TOP_K_UNROLL_BUDGET),
        );
    }
}

/// [`TopK::insert`].
#[cube]
fn insert_value<E: Numeric, N: Size, K: Size>(
    this: &mut TopK<E, N, K>,
    value: Vector<E, N>,
    index: Vector<u32, N>,
    #[comptime] monoid: Monoid,
) {
    ordered_only(monoid);
    let nan = holds_nan::<E, N>(value);
    if nan {
        insert_nan::<E, N, K>(this, value, index, monoid);
    } else {
        insert_number::<E, N, K>(this, value, index, monoid);
    }
}

/// Whether a lane of `value` holds NaN: never on integers.
#[cube]
fn holds_nan<E: Numeric, N: Size>(value: Vector<E, N>) -> bool {
    let elem = elem_type_of::<E>();
    let mut nan = false;
    if comptime!(elem.is_float()) {
        nan = any_lane::<N>(nan_lanes::<E, N>(value));
    }
    nan
}

/// [`insert_value`] of a read holding NaN.
#[cube]
fn insert_nan<E: Numeric, N: Size, K: Size>(
    this: &mut TopK<E, N, K>,
    value: Vector<E, N>,
    index: Vector<u32, N>,
    #[comptime] monoid: Monoid,
) {
    let k = K::value();
    let unrolled = comptime!(k * k <= TOP_K_UNROLL_BUDGET);
    if unrolled {
        this.walk_turning(value, index, monoid);
    } else {
        this.walk_in_full_order(value, index, monoid, false);
    }
}

/// [`insert_value`] of a read holding no NaN.
#[cube]
fn insert_number<E: Numeric, N: Size, K: Size>(
    this: &mut TopK<E, N, K>,
    value: Vector<E, N>,
    index: Vector<u32, N>,
    #[comptime] monoid: Monoid,
) {
    let k = K::value();
    let enters = takes_the_slot::<E, N>(
        this.values[k - 1],
        this.indices[k - 1],
        value,
        index,
        monoid,
    );
    if any_lane::<N>(enters) {
        enter::<E, N, K>(this, value, index, monoid);
    }
}

/// `value`, read at `index` and no NaN, entering the list it beats the last slot of.
#[cube]
fn enter<E: Numeric, N: Size, K: Size>(
    this: &mut TopK<E, N, K>,
    value: Vector<E, N>,
    index: Vector<u32, N>,
    #[comptime] monoid: Monoid,
) {
    let k = K::value();
    let unrolled = comptime!(k * k <= TOP_K_UNROLL_BUDGET);
    let lanes = N::value();
    if comptime!(unrolled || lanes > 1) {
        this.walk(value, index, monoid, unrolled);
    } else {
        this.shift_in(value, index, monoid);
    }
}

#[cube]
impl<E: Numeric, N: Size, K: Size> TopK<E, N, K> {
    /// `value`, read at `index` and no NaN, walked down this list: each slot keeps the better
    /// of what it holds and what comes down, and passes the other on.
    ///
    /// What a slot passes on is picked before the slot is written. Metal on Apple GPUs keeps a
    /// list walked the other way round out of registers, and a top-32 runs twice as long.
    fn walk(
        &mut self,
        value: Vector<E, N>,
        index: Vector<u32, N>,
        #[comptime] monoid: Monoid,
        #[comptime] unrolled: bool,
    ) {
        let k = K::value();
        let mut value = value;
        let mut index = index;
        #[unroll(unrolled)]
        for j in 0..k {
            let kept_value = self.values[j];
            let kept_index = self.indices[j];
            let takes = takes_the_slot::<E, N>(kept_value, kept_index, value, index, monoid);
            let passed_value = select_many(takes, kept_value, value);
            self.values[j] = select_many(takes, value, kept_value);
            value = passed_value;
            let passed_index = select_many(takes, kept_index, index);
            self.indices[j] = select_many(takes, index, kept_index);
            index = passed_index;
        }
    }

    /// `value`, read at `index`, walked down this list in the full order as
    /// [`walk_in_full_order`](Self::walk_in_full_order) does, but as a loop that touches fixed
    /// slots only: each step meets the first slot, then the list turns up one slot, and after
    /// `K` steps every slot is back in place. For a list in registers, which a slot picked at run
    /// time would move to memory for the whole kernel: the walk of a rare NaN read.
    fn walk_turning(
        &mut self,
        value: Vector<E, N>,
        index: Vector<u32, N>,
        #[comptime] monoid: Monoid,
    ) {
        let k = K::value();
        let mut value = value;
        let mut index = index;
        for _step in 0..k {
            let kept = Indexed::<E, N> {
                value: self.values[0],
                index: self.indices[0],
            };
            let keep = wins::<E, N>(kept, Indexed::<E, N> { value, index }, monoid);
            let passed_value = select_many(keep, value, kept.value);
            let passed_index = select_many(keep, index, kept.index);
            #[unroll]
            for j in 0..comptime!(k - 1) {
                self.values[j] = self.values[j + 1];
                self.indices[j] = self.indices[j + 1];
            }
            self.values[k - 1] = select_many(keep, kept.value, value);
            self.indices[k - 1] = select_many(keep, kept.index, index);
            value = passed_value;
            index = passed_index;
        }
    }

    /// `value`, read at `index` and no NaN, entering this one-lane list past its last slot: the
    /// slots it beats move down one, from the end up, and it takes the last of them. A value
    /// that enters a long list lands near its end, so this touches a few slots where a walk
    /// touches every one, and a list too long to unroll lives in memory, where each touch costs.
    fn shift_in(&mut self, value: Vector<E, N>, index: Vector<u32, N>, #[comptime] monoid: Monoid) {
        let k = K::value();
        let mut slot = comptime!(k - 1).runtime();
        loop {
            if slot == 0 {
                break;
            }
            let above = slot - 1;
            let takes = takes_the_slot::<E, N>(
                self.values[above],
                self.indices[above],
                value,
                index,
                monoid,
            );
            if any_lane::<N>(takes) {
                slot = self.moved_down(slot, above);
            } else {
                break;
            }
        }
        self.values[slot] = value;
        self.indices[slot] = index;
    }

    /// The slot `above` moved down into `slot`: `above`, the slot it frees.
    fn moved_down(&mut self, slot: usize, above: usize) -> usize {
        self.values[slot] = self.values[above];
        self.indices[slot] = self.indices[above];
        above
    }

    /// The `K` best of the units' lists, by shifts where the lists unroll or hold several lanes,
    /// by cursor otherwise.
    fn across_units(value: Self, #[comptime] share: UnitShare, #[comptime] monoid: Monoid) -> Self {
        let k = K::value();
        let lanes = N::value();
        if comptime!(k * k <= TOP_K_UNROLL_BUDGET || lanes > 1) {
            TopK::<E, N, K>::across_by_shifts(value, share, monoid)
        } else {
            TopK::<E, N, K>::across_by_cursor(value, share, monoid)
        }
    }

    /// The `K` best of the units' lists, in `K` rounds: the holders' heads meet as an
    /// [`Indexed`] does, the winner takes the round's slot, and the unit that held it moves its
    /// list up one. For lists in registers, unrolled: a move is a select per slot.
    fn across_by_shifts(
        value: Self,
        #[comptime] share: UnitShare,
        #[comptime] monoid: Monoid,
    ) -> Self {
        let k = K::value();
        let unrolled = comptime!(k * k <= TOP_K_UNROLL_BUDGET);
        let none = Indexed::<E, N>::identity(monoid);
        let mut held_values = Array::new(k);
        let mut held_indices = Array::new(k);
        #[unroll]
        for j in 0..k {
            held_values[j] = value.values[j];
            held_indices[j] = value.indices[j];
        }
        let mut values = Array::new(k);
        let mut indices = Array::new(k);
        #[unroll(unrolled)]
        for round in 0..k {
            let head = Indexed::<E, N> {
                value: held_values[0],
                index: held_indices[0],
            };
            let best = Indexed::<E, N>::across(head, share, monoid);
            values[round] = best.value;
            indices[round] = best.index;
            let taken = held_indices[0].equal(&best.index);
            #[unroll(unrolled)]
            for j in 0..comptime!(k - 1) {
                held_values[j] = select_many(taken, held_values[j + 1], held_values[j]);
                held_indices[j] = select_many(taken, held_indices[j + 1], held_indices[j]);
            }
            held_values[k - 1] = select_many(taken, none.value, held_values[k - 1]);
            held_indices[k - 1] = select_many(taken, none.index, held_indices[k - 1]);
        }
        TopK::<E, N, K> {
            values,
            indices,
            k: comptime!(PhantomData),
        }
    }

    /// The `K` best of the units' one-lane lists, in `K` rounds as
    /// [`across_by_shifts`](Self::across_by_shifts) does, but each unit keeps its head apart and
    /// the unit that held the winner reads its next at a cursor: for lists too long to unroll,
    /// which live in memory, where moving a whole list each round costs `K` loads and stores.
    fn across_by_cursor(
        value: Self,
        #[comptime] share: UnitShare,
        #[comptime] monoid: Monoid,
    ) -> Self {
        let k = K::value();
        let mut values = Array::new(k);
        let mut indices = Array::new(k);
        let none = Indexed::<E, N>::identity(monoid);
        let mut head = Indexed::<E, N> {
            value: value.values[0],
            index: value.indices[0],
        };
        let mut cursor = comptime!(0usize).runtime();
        for round in 0..k {
            let best = Indexed::<E, N>::across(head, share, monoid);
            values[round] = best.value;
            indices[round] = best.index;
            if any_lane::<N>(head.index.equal(&best.index)) {
                value.advance_cursor(&mut cursor, &mut head, none);
            }
        }
        TopK::<E, N, K> {
            values,
            indices,
            k: comptime!(PhantomData),
        }
    }

    /// [`across_by_cursor`](Self::across_by_cursor)'s step past a taken `head`: `cursor` moves on
    /// along this list, and `head` becomes its entry there, `none` past its end.
    fn advance_cursor(&self, cursor: &mut usize, head: &mut Indexed<E, N>, none: Indexed<E, N>) {
        let more = step_cursor(cursor, K::value());
        *head = none;
        if more {
            *head = self.entry_at(*cursor);
        }
    }

    /// The entry of this list at `position`.
    fn entry_at(&self, position: usize) -> Indexed<E, N> {
        Indexed::<E, N> {
            value: self.values[position],
            index: self.indices[position],
        }
    }

    /// `value`, read at `index`, walked down this list in the full order: each slot keeps the
    /// better of what it holds and what comes down, and passes the other on, picked before the
    /// slot is written as in [`walk`](Self::walk).
    fn walk_in_full_order(
        &mut self,
        value: Vector<E, N>,
        index: Vector<u32, N>,
        #[comptime] monoid: Monoid,
        #[comptime] unrolled: bool,
    ) {
        let k = K::value();
        let mut value = value;
        let mut index = index;
        #[unroll(unrolled)]
        for j in 0..k {
            let kept = Indexed::<E, N> {
                value: self.values[j],
                index: self.indices[j],
            };
            let keep = wins::<E, N>(kept, Indexed::<E, N> { value, index }, monoid);
            let passed_value = select_many(keep, value, kept.value);
            self.values[j] = select_many(keep, kept.value, value);
            value = passed_value;
            let passed_index = select_many(keep, index, kept.index);
            self.indices[j] = select_many(keep, kept.index, index);
            index = passed_index;
        }
    }
}

/// Where `value`, read at `index` and no NaN, takes the slot holding `kept` read at
/// `kept_index`: it is better, or as good at a lower index. A NaN `kept` compares false both
/// ways, so it keeps its slot.
#[cube(harness)]
fn takes_the_slot<E: Numeric, N: Size>(
    kept: Vector<E, N>,
    kept_index: Vector<u32, N>,
    value: Vector<E, N>,
    index: Vector<u32, N>,
    #[comptime] monoid: Monoid,
) -> Vector<bool, N> {
    let better = match monoid {
        Monoid::Max => kept.less_than(&value),
        _ => kept.greater_than(&value),
    };
    select_many(kept.equal(&value), index.less_than(&kept_index), better)
}

/// Whether any lane of `lanes` is set.
#[cube]
fn any_lane<N: Size>(lanes: Vector<bool, N>) -> bool {
    let mut any = false;
    #[unroll]
    for lane in 0..N::value() {
        if lanes.extract(lane) {
            any = true;
        }
    }
    any
}

#[cube]
impl<E: Numeric, N: Size, K: Size> Carrier for TopK<E, N, K> {
    fn combine(lhs: Self, rhs: Self, #[comptime] monoid: Monoid) -> Self {
        ordered_only(monoid);
        let k = K::value();
        let unrolled = comptime!(k * k <= TOP_K_UNROLL_BUDGET);
        let mut total = lhs;
        #[unroll(unrolled)]
        for j in 0..k {
            total.insert_in_full_order(rhs.values[j], rhs.indices[j], monoid);
        }
        total
    }

    fn identity(#[comptime] monoid: Monoid) -> Self {
        ordered_only(monoid);
        let k = K::value();
        let none = Indexed::<E, N>::identity(monoid);
        let mut values = Array::new(k);
        let mut indices = Array::new(k);
        #[unroll]
        for j in 0..k {
            values[j] = none.value;
            indices[j] = none.index;
        }
        TopK::<E, N, K> {
            values,
            indices,
            k: comptime!(PhantomData),
        }
    }

    /// `K` rounds: the holders' heads meet as an [`Indexed`] does, the winner takes the round's
    /// slot, and the unit that held it moves on to its next: by moving its list up one where the
    /// list unrolls, by a cursor where a one-lane list is too long to.
    fn across(value: Self, #[comptime] share: UnitShare, #[comptime] monoid: Monoid) -> Self {
        ordered_only(monoid);
        let hardware = comptime::hardware_properties().comptime();
        // A singleton plane already holds the entire list and needs no lane communication.
        let share = comptime!(
            if hardware.plane_size_min == 1 && hardware.plane_size_max == 1 {
                UnitShare::Whole
            } else {
                share
            }
        );
        match share {
            UnitShare::Repeated | UnitShare::Whole => value,
            UnitShare::Plane | UnitShare::Group { .. } => {
                TopK::<E, N, K>::across_units(value, share, monoid)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// Against what each slot keeps: a larger value, a smaller one, an equal one read at a lower
    /// index, and any value against a kept NaN. Under `Max` the larger and the earlier tie take
    /// the slot.
    #[test]
    fn under_max_a_larger_value_or_an_earlier_tie_takes_the_slot() {
        let takes = takes_the_slot::harness::<TestRuntime, f32, Const<4>>(
            &[1.0, 2.0, 2.0, f32::NAN],
            &[0, 0, 5, 0],
            &[2.0, 1.0, 2.0, 3.0],
            &[1, 1, 3, 1],
            Monoid::Max,
        );
        assert_eq!(takes, [true, false, true, false]);
    }

    /// Against what each slot keeps: a smaller value, a larger one, an equal one read at a lower
    /// index, and any value against a kept NaN. Under `Min` the smaller and the earlier tie take
    /// the slot.
    #[test]
    fn under_min_a_smaller_value_or_an_earlier_tie_takes_the_slot() {
        let takes = takes_the_slot::harness::<TestRuntime, f32, Const<4>>(
            &[2.0, 1.0, 2.0, f32::NAN],
            &[0, 0, 5, 0],
            &[1.0, 2.0, 2.0, 0.0],
            &[1, 1, 3, 1],
            Monoid::Min,
        );
        assert_eq!(takes, [true, false, true, false]);
    }

    /// An equal value read at a higher index leaves the slot as it is.
    #[test]
    fn a_later_tie_keeps_the_slot() {
        let takes = takes_the_slot::harness::<TestRuntime, f32, Const<1>>(
            &[2.0],
            &[3],
            &[2.0],
            &[5],
            Monoid::Max,
        );
        assert_eq!(takes, [false]);
    }
}
