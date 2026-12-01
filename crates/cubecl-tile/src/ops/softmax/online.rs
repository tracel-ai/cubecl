//! The online softmax as a tile op: a score taken in along one dimension, one block of it at a
//! time, into each slice's running max and sum, where its holder already keeps the score.

use core::f64::consts::{LN_2, LOG2_E};

use cubecl::prelude::*;

use crate::dialect::LogsumexpOp;
use crate::ops::softmax::Rescale;
use crate::space::path::Path;
use crate::*;

/// The running max `m` and sum `l` of every slice along `dimension` of a score, in the registers of
/// its holder.
///
/// The score is cut where its holder keeps it ([`DimensionSlices`]): a unit's register block holds
/// whole slices of its own, and a plane's window of shared memory is the plane's, every unit of
/// it keeping the state of every slice.
///
/// # Assumptions
///
/// Every unit of the holder calls each of its functions, in uniform control flow, and the caller
/// meets the holder before what a function writes into shared memory is read.
#[derive(CubeType)]
pub struct OnlineSoftmax<E: Float> {
    /// Each slice's running max and sum.
    running: OnlineSoftmaxState<E>,
    #[cube(comptime)]
    slices: usize,
    #[cube(comptime)]
    dimension: Dimension,
    #[cube(comptime)]
    slots: SliceSlots,
    /// Octaves a slice's max may rise above its `m` before `m` follows it
    /// ([`with_headroom`](Self::with_headroom)).
    #[cube(comptime)]
    headroom: u32,
}

/// Which slice slot `i` of an [`OnlineSoftmax`]'s state keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SliceSlots {
    /// Slice `i`, on every unit alike.
    Every,
    /// The `i`-th row the unit holds cells of in a manual-mma grid, a different slice on each
    /// unit: such a state merges with no other plane's slot by slot.
    Held,
}

/// Every slice's running max and sum as they stand, undivided ([`OnlineSoftmax::state`]): what
/// a holder writes beside its unnormalized sum against the values where another merges its slices
/// with other holders' parts of them.
#[derive(CubeType)]
pub struct OnlineSoftmaxState<E: Float> {
    /// Each slice's running max, `E::min_value()` for a slice whose every cell so far is masked.
    pub max: Array<E>,
    /// Each slice's running sum of `exp(score − max)`, zero for a slice whose every cell so far is
    /// masked.
    pub sum: Array<E>,
}

#[cube]
impl<E: Float> OnlineSoftmax<E> {
    /// The state of every slice along `dimension` of a score held as `score` is, before any block
    /// is taken in: each unit keeps the slices it holds cells of.
    pub fn along(score: &Tile, #[comptime] dimension: Dimension) -> OnlineSoftmax<E> {
        let slices = score.slices_per_unit(dimension);
        let slots = comptime!(
            if slices == score.placement().space.slices_along(dimension) {
                SliceSlots::Every
            } else {
                SliceSlots::Held
            }
        );
        OnlineSoftmax::<E>::empty(slices, dimension, slots)
    }

    /// The state of `slices` slices along `dimension` before any block is taken in: what a holder
    /// opens before the walk that hands it its score, as a cube's plane does before the cube's
    /// ring.
    pub fn new(#[comptime] slices: usize, #[comptime] dimension: Dimension) -> OnlineSoftmax<E> {
        OnlineSoftmax::<E>::empty(slices, dimension, SliceSlots::Every)
    }

    /// This state, before any block is taken in, letting a slice's scores rise `octaves` above its
    /// `max` before `max` follows them: where they stay within it the block's rescale costs
    /// nothing, and each probability is at most `2^octaves`, which the element they are read in
    /// must hold. The result is the same to rounding, `max` and every sum standing under one factor
    /// either way. At 0, as a state opens, `max` is the slice's max after every block.
    pub fn with_headroom(self, #[comptime] octaves: u32) -> OnlineSoftmax<E> {
        OnlineSoftmax::<E> {
            running: self.running,
            slices: self.slices,
            dimension: self.dimension,
            slots: self.slots,
            headroom: octaves,
        }
    }

    /// Take one block of `score` into the slices. The block becomes `score · scale + bias`, the
    /// slices' max and sum move on, and `score` is left holding `exp(score − max)`: the block's
    /// probabilities, unnormalized. Returns each slice's `exp(max before − max after)`, what
    /// anything summed against the earlier blocks is multiplied by ([`DimensionSlices::rescale`]).
    /// Under a headroom, `max` is at or below the scores' max
    /// ([`with_headroom`](Self::with_headroom)).
    ///
    /// A `score` that carries a per-tensor factor, taken out of an operand it was summed over
    /// ([`Tile::factor`]) and put back on it ([`Tile::scaled`]), is read under it: the factor,
    /// positive as `scale` is, multiplies `scale`, so a key cache scaled per tensor costs the
    /// softmax nothing. The probabilities it leaves are whole, so read them from the tile
    /// [`Tile::scaled`] was called on, not from the one it returned, which would apply the factor
    /// again.
    ///
    /// `bias` is a procedural tile windowed to the same region as `score`. A masked cell's bias is
    /// `E::min_value()`; a slice whose every cell so far is masked holds zeros and a zero sum. A
    /// bias zero everywhere ([`Procedural::zero`]) is no bias: the max is then taken over the raw
    /// scores and scaled once a slice, and each cell's `exp(score · scale − max)` is one
    /// multiply-add and one exponential, `score · scale` never stored. On a plane's window the
    /// caller also meets the plane before it.
    pub fn step(&mut self, score: &Tile, bias: &Tile, scale: E) -> Rescale<E> {
        let scale = scale * E::cast_from(score.carried_scales().whole());
        let unbiased = bias.is_zero();
        if comptime!(unbiased) {
            self.step_unbiased(score, scale)
        } else {
            self.step_biased(score, bias, scale)
        }
    }

    /// What this plane's sum against the values is multiplied by once its last block is taken in:
    /// each slice's `1 / l`, or, where the cube's planes split this dimension, each holding part of
    /// the same slices, the correction to the merged max times `1 / L` of the merged sum, so the
    /// planes' products only remain to be added ([`PlanesOutput`](crate::kind::PlanesOutput)).
    /// `plane` is this plane's region of the cube; the partitioning it was cut by says how many
    /// planes share its slices.
    ///
    /// A slice every plane masked stays at zero.
    ///
    /// # Assumptions
    ///
    /// Where planes split the dimension it is a meeting of the cube: every unit of every plane
    /// calls it, each holding its plane's state as a plane's window or fragments keep it, and it
    /// meets the cube twice through shared memory.
    ///
    /// # Guarantees
    ///
    /// The planes' values are read in plane order, so the merged sum is the same bits from run to
    /// run.
    pub fn normalizer(&mut self, plane: &Region) -> Array<E> {
        let dimension = self.dimension;
        let planes = comptime!(planes_sharing_slices(&plane.path(), dimension));
        if planes == 1 {
            self.recip_l()
        } else {
            self.merged_normalizer(plane.coord(dimension), planes)
        }
    }

    /// Every slice's running max and sum as they stand, copied out: nothing is divided and the
    /// state walks on unchanged.
    pub fn state(&self) -> OnlineSoftmaxState<E> {
        self.refuse_merging("OnlineSoftmax::state");
        self.running.copied(self.slices)
    }

    /// Every slice's running max and sum as they stand, written into `max` and `sum`, a plane's
    /// windows of one cell a slice in slice order: what a holder leaves beside its undivided sum
    /// where its slices merge with other holders' parts of them, and the one way to read out a
    /// state taken in from a manual-mma grid, whose units each keep the rows they hold cells of.
    ///
    /// `score` is the tile the state was taken in from ([`along`](OnlineSoftmax::along)), which
    /// says which unit holds which row: each writes its own, one cell a row. A state every unit
    /// holds whole is written by the plane's first unit.
    pub fn store_rows(&self, score: &Tile, max: &mut Tile, sum: &mut Tile) {
        if comptime!(self.slots == SliceSlots::Every) {
            self.store_every_row(max, sum);
        } else {
            self.store_held_rows(score, max, sum);
        }
    }

    /// Every slice's logsumexp, `m + ln(l)`, written into `logsumexp`, a window of one cell a
    /// slice in slice order that a unit or a plane holds: what a pass that walks the slices again
    /// reads its probabilities back from ([`DimensionSlices::probabilities`]). A slice whose every
    /// cell was masked keeps the minimum value, which reads back as probabilities of zero.
    ///
    /// `score` is the tile the state was taken in from, which says which unit holds which slice,
    /// as [`store_rows`](OnlineSoftmax::store_rows) reads it.
    ///
    /// It reaches the IR as one `tile.logsumexp` op.
    pub fn store_logsumexp(&self, score: &Tile, logsumexp: &mut Tile) {
        intrinsic!(|scope| LogsumexpOp::trace(scope, |scope| {
            self.__expand_write_logsumexp_method(scope, score, logsumexp)
        }))
    }

    /// Each slice's `1 / l`, what its sum of probabilities times values is normalized by; zero
    /// for a slice whose every cell was masked.
    pub fn recip_l(&self) -> Array<E> {
        self.running.recip_sum(self.slices)
    }
}

#[cube]
impl<E: Float> OnlineSoftmax<E> {
    /// [`step`](OnlineSoftmax::step) with a bias read at each cell.
    fn step_biased(&mut self, score: &Tile, bias: &Tile, scale: E) -> Rescale<E> {
        let mut slices = score.along(self.dimension);
        slices.scale_add::<E>(scale, bias);
        let max = self.followed(&slices.maxima::<E>(&self.running.max));
        self.exp_minus(&mut slices, E::from_int(1), &max);
        self.take_in(&slices, &max)
    }

    /// [`step`](OnlineSoftmax::step) with no bias. `scale` is positive, so the raw scores' max
    /// scales to the scaled scores' max.
    fn step_unbiased(&mut self, score: &Tile, scale: E) -> Rescale<E> {
        let mut slices = score.along(self.dimension);
        let mut floor = Array::<E>::new(self.slices);
        #[unroll]
        for i in 0..self.slices {
            floor[i] = E::min_value();
        }
        let raw = slices.maxima::<E>(&floor);
        let mut max = Array::<E>::new(self.slices);
        #[unroll]
        for i in 0..self.slices {
            max[i] = self.running.max[i].max(raw[i] * scale);
        }
        let max = self.followed(&max);
        self.exp_minus(&mut slices, scale, &max);
        self.take_in(&slices, &max)
    }

    /// Merge this state with those of the `planes` planes, this one at `plane`, that took in other
    /// parts of the same slices: every plane leaves holding the merged max and sum. Returns each
    /// slice's `exp(max before − max after)`. The first unit of each plane writes its maxima, and
    /// then its corrected sums beside them rather than over them, so the cube meets once before
    /// each read and never to let a read finish before a write.
    fn merge_planes(&mut self, plane: usize, #[comptime] planes: usize) -> Array<E> {
        self.refuse_merging("OnlineSoftmax::normalizer");
        let slices = self.slices;
        let mut maxima = Shared::<[E]>::new_slice(comptime!(planes * slices));
        let mut sums = Shared::<[E]>::new_slice(comptime!(planes * slices));
        let writes = UNIT_POS_PLANE == 0;
        let max = self.merged_max(&mut maxima, writes, plane, planes);
        self.merge_sums(&mut sums, &max, writes, plane, planes)
    }

    /// [`store_logsumexp`](OnlineSoftmax::store_logsumexp)'s write, as tracing writes it inside
    /// the op.
    #[allow(
        dead_code,
        reason = "reached only through its expansion, inside the op"
    )]
    fn write_logsumexp(&self, score: &Tile, logsumexp: &mut Tile) {
        let values = self.running.logsumexp(self.slices);
        if comptime!(self.slots == SliceSlots::Every) {
            logsumexp.set_cells(&values, self.slices);
        } else {
            score
                .along(self.dimension)
                .store_held::<E>(&values, logsumexp);
        }
    }

    /// `slices[i, s] = exp(slices[i, s] · scale − max[i])`, zero along a slice whose max is
    /// still the minimum value, nothing live in it yet. It runs in base 2, as the hardware does:
    /// each slice's offset `max · log2(e)` once, then each cell's
    /// `2^(score · scale · log2(e) − offset)`. A dead slice's offset is infinite.
    fn exp_minus(&self, slices: &mut DimensionSlices, scale: E, max: &Array<E>) {
        let log2_e = E::new(LOG2_E);
        let mut offsets = Array::<E>::new(self.slices);
        #[unroll]
        for i in 0..self.slices {
            offsets[i] = exp2_offset::<E>(max[i], log2_e);
        }
        slices.exp2_scaled_minus::<E>(scale * log2_e, &offsets);
    }

    /// The max each slice moves on to, `max` its scores': `m` where `max` is within the headroom
    /// of it.
    fn followed(&self, max: &Array<E>) -> Array<E> {
        self.running.followed(max, self.slices, self.headroom)
    }

    /// Move the slices' sum and max on past a block whose probabilities `slices` holds, under the
    /// block's new `max`. Returns each slice's `exp(max before − max after)`.
    fn take_in(&mut self, slices: &DimensionSlices, max: &Array<E>) -> Rescale<E> {
        let sum = slices.sums::<E>();
        let lazy = comptime!(self.headroom > 0);
        let mut factors = Array::<E>::new(self.slices);
        let moved = self.moved_where_lazy(&mut factors, max, lazy);
        if !lazy || moved {
            self.move_on(&mut factors, max);
        }
        #[unroll]
        for i in 0..self.slices {
            self.running.sum[i] += sum[i];
        }
        Rescale::<E> {
            factors,
            moved,
            lazy,
        }
    }

    /// The state of `slices` slices before any block is taken in, its slots keeping `slots`.
    fn empty(
        #[comptime] slices: usize,
        #[comptime] dimension: Dimension,
        #[comptime] slots: SliceSlots,
    ) -> OnlineSoftmax<E> {
        OnlineSoftmax::<E> {
            running: OnlineSoftmaxState::<E>::empty(slices),
            slices,
            dimension,
            slots,
            headroom: 0u32,
        }
    }

    /// Panics where each unit keeps only its own rows ([`SliceSlots::Held`]): merged slot by slot,
    /// another plane's state would land on other slices.
    fn refuse_merging(&self, #[comptime] op: &'static str) {
        comptime!(assert!(
            self.slots == SliceSlots::Every,
            "{op}: this state was taken in from a manual-mma grid, each unit keeping the rows it \
             holds cells of; a state merged with another holder's is taken in from a window or a \
             cmma grid, or written out row by row first (OnlineSoftmax::store_rows)"
        ));
    }
}

#[cube]
impl<E: Float> OnlineSoftmax<E> {
    /// [`normalizer`](OnlineSoftmax::normalizer) where `planes` planes split this dimension, this
    /// one at `plane`.
    fn merged_normalizer(&mut self, plane: usize, #[comptime] planes: usize) -> Array<E> {
        let mut factor = Array::<E>::new(self.slices);
        let correction = self.merge_planes(plane, planes);
        let recip = self.recip_l();
        #[unroll]
        for i in 0..self.slices {
            factor[i] = correction[i] * recip[i];
        }
        factor
    }

    /// The max of every plane's maxima, each plane's first unit (`writes`) writing its own into
    /// `maxima` at its `plane`'s slots ([`plane_slot`]).
    fn merged_max(
        &self,
        maxima: &mut Shared<[E]>,
        writes: bool,
        plane: usize,
        #[comptime] planes: usize,
    ) -> Array<E> {
        let slices = self.slices;
        if writes {
            self.write_maxima(maxima, plane);
        }
        sync_cube();
        let mut max = Array::<E>::new(slices);
        #[unroll]
        for i in 0..slices {
            max[i] = E::min_value();
            #[unroll]
            for p in 0..planes {
                max[i] = max[i].max(maxima[plane_slot(p, slices, i)]);
            }
        }
        max
    }

    /// This plane's maxima written into `maxima` at its slots.
    fn write_maxima(&self, maxima: &mut Shared<[E]>, plane: usize) {
        #[unroll]
        for i in 0..self.slices {
            maxima[plane_slot(plane, self.slices, i)] = self.running.max[i];
        }
    }

    /// Every plane's sums, corrected to the merged `max`, summed into this state, each plane's
    /// first unit (`writes`) writing its own into `sums` at its slots. Returns each slice's
    /// correction.
    fn merge_sums(
        &mut self,
        sums: &mut Shared<[E]>,
        max: &Array<E>,
        writes: bool,
        plane: usize,
        #[comptime] planes: usize,
    ) -> Array<E> {
        let slices = self.slices;
        let correction = self.running.corrections_to(max, slices);
        if writes {
            self.write_corrected_sums(sums, plane, &correction);
        }
        sync_cube();
        #[unroll]
        for i in 0..slices {
            let mut sum = E::from_int(0);
            #[unroll]
            for p in 0..planes {
                sum += sums[plane_slot(p, slices, i)];
            }
            self.running.sum[i] = sum;
            self.running.max[i] = max[i];
        }
        correction
    }

    /// This plane's sums under `correction` written into `sums` at its slots.
    fn write_corrected_sums(&self, sums: &mut Shared<[E]>, plane: usize, correction: &Array<E>) {
        #[unroll]
        for i in 0..self.slices {
            sums[plane_slot(plane, self.slices, i)] = correction[i] * self.running.sum[i];
        }
    }

    /// [`store_rows`](OnlineSoftmax::store_rows) of a state every unit holds whole.
    fn store_every_row(&self, max: &mut Tile, sum: &mut Tile) {
        max.set_cells(&self.running.max, self.slices);
        sum.set_cells(&self.running.sum, self.slices);
    }

    /// [`store_rows`](OnlineSoftmax::store_rows) of a state each unit holds its own rows of.
    fn store_held_rows(&self, score: &Tile, max: &mut Tile, sum: &mut Tile) {
        let slices = score.along(self.dimension);
        slices.store_held::<E>(&self.running.max, max);
        slices.store_held::<E>(&self.running.sum, sum);
    }

    /// Whether any slice's `max` rose past its `m`, every factor set to one, where the state is
    /// `lazy`; `false` otherwise.
    fn moved_where_lazy(
        &self,
        factors: &mut Array<E>,
        max: &Array<E>,
        #[comptime] lazy: bool,
    ) -> bool {
        let mut moved = false;
        if lazy {
            moved = self.moved_past(factors, max);
        }
        moved
    }

    /// Whether any slice's `max` rose past its `m`, every factor set to one.
    fn moved_past(&self, factors: &mut Array<E>, max: &Array<E>) -> bool {
        let mut moved = false;
        #[unroll]
        for i in 0..self.slices {
            moved = moved || max[i] > self.running.max[i];
            factors[i] = E::from_int(1);
        }
        moved
    }

    /// Every slice's sum and max moved on to `max`, `factors` set to each slice's
    /// `exp(max before − max after)`.
    fn move_on(&mut self, factors: &mut Array<E>, max: &Array<E>) {
        #[unroll]
        for i in 0..self.slices {
            factors[i] = (self.running.max[i] - max[i]).exp();
            self.running.sum[i] *= factors[i];
            self.running.max[i] = max[i];
        }
    }
}

#[cube]
impl<E: Float> OnlineSoftmaxState<E> {
    /// The state of `slices` slices before any block is taken in: each max the minimum value, each
    /// sum zero.
    pub fn empty(#[comptime] slices: usize) -> OnlineSoftmaxState<E> {
        let mut max = Array::<E>::new(slices);
        let mut sum = Array::<E>::new(slices);
        #[unroll]
        for i in 0..slices {
            max[i] = E::min_value();
            sum[i] = E::from_int(0);
        }
        OnlineSoftmaxState::<E> { max, sum }
    }

    /// A copy of the first `slices` slices' max and sum.
    pub fn copied(&self, #[comptime] slices: usize) -> OnlineSoftmaxState<E> {
        let mut max = Array::<E>::new(slices);
        let mut sum = Array::<E>::new(slices);
        #[unroll]
        for i in 0..slices {
            max[i] = self.max[i];
            sum[i] = self.sum[i];
        }
        OnlineSoftmaxState::<E> { max, sum }
    }

    /// Each of `slices` slices' `1 / sum`, zero for a slice whose every cell was masked.
    pub fn recip_sum(&self, #[comptime] slices: usize) -> Array<E> {
        let mut recip = Array::<E>::new(slices);
        #[unroll]
        for i in 0..slices {
            recip[i] = live_recip::<E>(self.sum[i]);
        }
        recip
    }

    /// Each of `slices` slices' logsumexp, `max + ln(sum)`; the minimum value for a slice whose
    /// every cell was masked.
    pub fn logsumexp(&self, #[comptime] slices: usize) -> Array<E> {
        let mut values = Array::<E>::new(slices);
        #[unroll]
        for i in 0..slices {
            values[i] = live_logsumexp::<E>(self.max[i], self.sum[i]);
        }
        values
    }

    /// The max each of `slices` slices moves on to, `max` its scores': its own max where `max` is
    /// within `headroom` octaves of it.
    pub fn followed(
        &self,
        max: &Array<E>,
        #[comptime] slices: usize,
        #[comptime] headroom: u32,
    ) -> Array<E> {
        let mut followed = Array::<E>::new(slices);
        let room = E::new(comptime!(headroom as f64 * LN_2));
        #[unroll]
        for i in 0..slices {
            followed[i] = match comptime!(headroom) {
                0 => max[i],
                _ => max_past_headroom::<E>(max[i], self.max[i], room),
            };
        }
        followed
    }

    /// Each of `slices` slices' `exp(max − merged)`, what its sum is multiplied by once its max
    /// moves on to `merged`.
    pub fn corrections_to(&self, merged: &Array<E>, #[comptime] slices: usize) -> Array<E> {
        let mut correction = Array::<E>::new(slices);
        #[unroll]
        for i in 0..slices {
            correction[i] = (self.max[i] - merged[i]).exp();
        }
        correction
    }
}

/// The planes of the cube that split `dimension`, each holding part of the same slices, read off
/// the `path` of levels the plane was cut by.
fn planes_sharing_slices(path: &Path, dimension: Dimension) -> usize {
    path.planes_along(|along| along == dimension)
        .iter()
        .map(|&(_, count)| count)
        .product::<usize>()
}

/// `1 / sum`, or zero for a slice whose every cell was masked, its sum zero.
#[cube(harness)]
fn live_recip<E: Float>(sum: E) -> E {
    let live = sum > E::from_int(0);
    select(live, sum.recip(), E::from_int(0))
}

/// A slice's logsumexp, `max + ln(sum)`, or the minimum value for a slice whose every cell was
/// masked, its sum zero.
#[cube(harness)]
fn live_logsumexp<E: Float>(max: E, sum: E) -> E {
    let live = sum > E::from_int(0);
    select(live, max + sum.ln(), E::min_value())
}

/// A slice's offset in base 2, `max · log2_e`, or infinity for a slice whose max is still the
/// minimum value, nothing live in it yet.
#[cube(harness)]
fn exp2_offset<E: Float>(max: E, log2_e: E) -> E {
    let live = max > E::min_value();
    select(live, max * log2_e, E::new(f64::INFINITY))
}

/// The max a slice moves on to: its scores' `max` where it rises more than `headroom` above the
/// running `m`, `m` otherwise.
#[cube(harness)]
fn max_past_headroom<E: Float>(max: E, m: E, headroom: E) -> E {
    select(max - m > headroom, max, m)
}

/// The slot of slice `slice` of plane `plane` in a cube's shared list of `slices` slots a plane,
/// plane major: where the planes merging one state meet.
#[cube(harness)]
fn plane_slot(plane: usize, #[comptime] slices: usize, slice: usize) -> usize {
    plane.times(slices.runtime()).plus(slice)
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// A plane's slots follow every slot of the planes before it.
    #[test]
    fn a_plane_slot_follows_the_earlier_planes_slots() {
        assert_eq!(plane_slot::harness::<TestRuntime>(2, 4, 1), 9);
    }

    #[test]
    fn a_live_sum_reads_its_reciprocal() {
        assert_eq!(live_recip::harness::<TestRuntime, f32>(4.0), 0.25);
    }

    #[test]
    fn a_masked_sum_reads_zero() {
        assert_eq!(live_recip::harness::<TestRuntime, f32>(0.0), 0.0);
    }

    #[test]
    fn a_live_slice_logsumexp_is_its_max_plus_the_log_of_its_sum() {
        let got = live_logsumexp::harness::<TestRuntime, f32>(2.0, 1.0f32.exp());
        assert!((got - 3.0).abs() < 1e-6, "{got}");
    }

    #[test]
    fn a_masked_slice_logsumexp_is_the_minimum_value() {
        assert_eq!(
            live_logsumexp::harness::<TestRuntime, f32>(2.0, 0.0),
            f32::MIN
        );
    }

    #[test]
    fn a_live_slice_offset_is_its_max_in_base_2() {
        assert_eq!(exp2_offset::harness::<TestRuntime, f32>(3.0, 2.0), 6.0);
    }

    #[test]
    fn a_slice_with_nothing_live_offsets_by_infinity() {
        assert_eq!(
            exp2_offset::harness::<TestRuntime, f32>(f32::MIN, 2.0),
            f32::INFINITY
        );
    }

    #[test]
    fn a_max_past_the_headroom_is_followed() {
        assert_eq!(
            max_past_headroom::harness::<TestRuntime, f32>(5.0, 1.0, 2.0),
            5.0
        );
    }

    #[test]
    fn a_max_within_the_headroom_keeps_the_running_max() {
        assert_eq!(
            max_past_headroom::harness::<TestRuntime, f32>(3.0, 1.0, 2.0),
            1.0
        );
    }
}
