//! The online softmax as a tile op: a score taken in along one dimension, one block of it at a
//! time, into each slice's running max and sum, where its holder already keeps the score.

use core::f64::consts::LOG2_E;

use cubecl::prelude::*;

use crate::dialect::LogsumexpOp;
use crate::ops::softmax::Rescale;
use crate::ops::softmax::accumulator::SoftmaxAccumulator;
use crate::space::dimension::Dimension;
use crate::space::path::Path;
use crate::space::region::Region;
use crate::tile::base::Tile;
use crate::tile::slices::DimensionSlices;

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
    running: SoftmaxAccumulator<E>,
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
    /// Whether a slice's `m` is placed the whole headroom below its new max as it follows it
    /// ([`with_raised_probabilities`](Self::with_raised_probabilities)).
    #[cube(comptime)]
    raised: bool,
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
    /// Each slice's running max, `E::min_value()` for a slice whose every cell so far is masked: a
    /// Position Usage by slice.
    pub max: Array<E>,
    /// Each slice's running sum of `exp(score − max)`, zero for a slice whose every cell so far is
    /// masked: a Position Usage by slice.
    pub sum: Array<E>,
}

#[cube]
impl<E: Float> OnlineSoftmax<E> {
    /// The state of every slice along `dimension` of a score held as `score` is, before any block
    /// is taken in: each unit keeps the slices it holds cells of.
    pub fn along(score: &Tile, #[comptime] dimension: Dimension) -> OnlineSoftmax<E> {
        let slices = score.slices_per_unit(dimension);
        let slots = comptime!(
            if slices == score.placement().space.shape().slices_along(dimension) {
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
            raised: self.raised,
        }
    }

    /// This state with its probabilities raised by the whole headroom
    /// ([`with_headroom`](Self::with_headroom)): where `max` follows a slice's scores it is placed
    /// the headroom below their max, so the largest probabilities of a block reach `2^headroom`
    /// and its smallest keep that many more octaves, in an element whose range ends near zero.
    /// `max` then follows every rise of a slice's scores. Without a headroom nothing changes.
    ///
    /// # Guarantees
    ///
    /// Every probability is at most `2^headroom`, as under the headroom alone, and the normalized
    /// output and the logsumexp are the same to rounding: `max` and every sum stand under one
    /// factor either way.
    pub fn with_raised_probabilities(self) -> OnlineSoftmax<E> {
        OnlineSoftmax::<E> {
            running: self.running,
            slices: self.slices,
            dimension: self.dimension,
            slots: self.slots,
            headroom: self.headroom,
            raised: true,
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
    /// bias zero everywhere ([`Procedural::zero`](crate::procedural::Procedural::zero)) is no bias: the max is then taken over the raw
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
        self.running.to_state()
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
        self.running.recip_sum()
    }
}

#[cube]
impl<E: Float> OnlineSoftmax<E> {
    /// [`step`](OnlineSoftmax::step) with a bias read at each cell.
    fn step_biased(&mut self, score: &Tile, bias: &Tile, scale: E) -> Rescale<E> {
        let mut slices = score.along(self.dimension);
        slices.scale_add::<E>(scale, bias);
        let max = self.followed(&slices.maxima::<E>(&self.running.state().max));
        self.exp_minus(&mut slices, E::from_int(1), &max);
        self.take_in(&slices, &max)
    }

    /// [`step`](OnlineSoftmax::step) with no bias. `scale` is positive, so the raw scores' max
    /// scales to the scaled scores' max.
    fn step_unbiased(&mut self, score: &Tile, scale: E) -> Rescale<E> {
        let mut slices = score.along(self.dimension);
        let raw = slices.maxima::<E>(&self.running.floor());
        let max = self.followed(&self.running.raised_to(&raw, scale));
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
        let values = self.running.logsumexp();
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
        let offsets = self.running.exp2_offsets(max, log2_e);
        slices.exp2_scaled_minus::<E>(scale * log2_e, &offsets);
    }

    /// The max each slice moves on to, `max` its scores': `m` where `max` is within the headroom
    /// of it, and otherwise `max`, or the headroom below it where the probabilities are raised.
    fn followed(&self, max: &Array<E>) -> Array<E> {
        self.running.followed(max, self.headroom, self.raised)
    }

    /// Move the slices' sum and max on past a block whose probabilities `slices` holds, under the
    /// block's new `max`. Returns each slice's `exp(max before − max after)`.
    fn take_in(&mut self, slices: &DimensionSlices, max: &Array<E>) -> Rescale<E> {
        let sum = slices.sums::<E>();
        let lazy = comptime!(self.headroom > 0);
        let mut factors = Array::<E>::new(self.slices);
        let moved = self.moved_where_lazy(&mut factors, max, lazy);
        if !lazy || moved {
            self.running.accumulate_moved_on(&mut factors, max);
        }
        self.running.accumulate_sums(&sum);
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
            running: SoftmaxAccumulator::<E>::empty_of_slices(slices),
            slices,
            dimension,
            slots,
            headroom: 0u32,
            raised: false,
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
        let correction = self.merge_planes(plane, planes);
        self.running.corrected_recip_sum(&correction)
    }

    /// The max of every plane's maxima, each plane's first unit (`writes`) writing its own into
    /// `maxima` at its `plane`'s slots (`plane_slot`).
    fn merged_max(
        &self,
        maxima: &mut Shared<[E]>,
        writes: bool,
        plane: usize,
        #[comptime] planes: usize,
    ) -> Array<E> {
        if writes {
            self.running.write_maxima(maxima, plane);
        }
        sync_cube();
        self.running.merged_max(maxima, planes)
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
        let correction = self.running.corrections_to(max);
        if writes {
            self.running.write_corrected_sums(sums, plane, &correction);
        }
        sync_cube();
        self.running.accumulate_merged(sums, max, planes);
        correction
    }

    /// [`store_rows`](OnlineSoftmax::store_rows) of a state every unit holds whole.
    fn store_every_row(&self, max: &mut Tile, sum: &mut Tile) {
        max.set_cells(&self.running.state().max, self.slices);
        sum.set_cells(&self.running.state().sum, self.slices);
    }

    /// [`store_rows`](OnlineSoftmax::store_rows) of a state each unit holds its own rows of.
    fn store_held_rows(&self, score: &Tile, max: &mut Tile, sum: &mut Tile) {
        let slices = score.along(self.dimension);
        slices.store_held::<E>(&self.running.state().max, max);
        slices.store_held::<E>(&self.running.state().sum, sum);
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
            moved = self.running.moved_past(factors, max);
        }
        moved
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
