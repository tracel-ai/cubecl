//! The online softmax as a tile op: a score taken in along one dimension, one block of it at a
//! time, into each slice's running max and sum, where its holder already keeps the score.

use core::f64::consts::LOG2_E;

use cubecl::prelude::*;

use crate::dialect::LogsumexpOp;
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
    /// The power of two every probability is stored times
    /// ([`with_probability_scale`](Self::with_probability_scale)).
    #[cube(comptime)]
    probability_scale_exponent: u32,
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
    /// Position Usage by slice. Under a probability scale it is the max the softmax keeps, below
    /// the scores' ([`OnlineSoftmax::with_probability_scale`]).
    pub max: Array<E>,
    /// Each slice's running sum of `exp(score − max)`, zero for a slice whose every cell so far is
    /// masked: a Position Usage by slice. Under a probability scale it is the plain sum times the
    /// scale, so only the pair, `sum · e^max`, means what the plain state's does.
    pub sum: Array<E>,
}

#[cube]
impl<E: Float> OnlineSoftmax<E> {
    /// The state of every slice along `dimension` of a score held as `score` is, before any block
    /// is taken in: each unit keeps the slices it holds cells of.
    pub fn along(score: &Tile, #[comptime] dimension: Dimension) -> OnlineSoftmax<E> {
        let slices = score.slices_per_unit(dimension);
        let every = score.slices_along(dimension);
        let slots = comptime!(if slices == every {
            SliceSlots::Every
        } else {
            SliceSlots::Held
        });
        OnlineSoftmax::<E>::empty(slices, dimension, slots)
    }

    /// The state of `slices` slices along `dimension` before any block is taken in: what a holder
    /// opens before the walk that hands it its score, as a cube's plane does before the cube's
    /// ring.
    pub fn new(#[comptime] slices: usize, #[comptime] dimension: Dimension) -> OnlineSoftmax<E> {
        OnlineSoftmax::<E>::empty(slices, dimension, SliceSlots::Every)
    }

    /// This state, before any block is taken in, storing every probability times `2^exponent`:
    /// each slice's max is kept `exponent · ln 2` below its scores', so the smallest probabilities
    /// stay above an element's least value when they are cast to it. The normalization takes the
    /// factor out. At 0, as a state opens, it is the plain softmax.
    ///
    /// # Assumptions
    ///
    /// - The element the probabilities are cast to holds `2^exponent`, and every sum taken against
    ///   them, `2^exponent` times its plain value.
    /// - Every state this one merges with, through [`normalizer`](Self::normalizer),
    ///   [`normalizer_with_sinks`](Self::normalizer_with_sinks) or through what
    ///   [`state`](Self::state) and [`store_rows`](Self::store_rows) hand out, has the same
    ///   exponent.
    /// - Where `exponent` is above 0, `E` holds a score and the kept max to at least `f32`'s
    ///   precision: a narrower `E`'s rounding of them could carry a probability past `2^exponent`.
    ///
    /// # Guarantees
    ///
    /// - Every probability [`step`](Self::step) leaves is at most `2^exponent`, to one
    ///   exponential's rounding.
    /// - After every block, each slice with a live cell keeps its scores' max so far less
    ///   `exponent · ln 2`: the max follows every rise.
    /// - [`normalizer`](Self::normalizer), [`normalizer_with_sinks`](Self::normalizer_with_sinks),
    ///   [`recip_l`](Self::recip_l) and [`recip_l_with_sinks`](Self::recip_l_with_sinks), applied to
    ///   a sum taken against the probabilities, and [`store_logsumexp`](Self::store_logsumexp) give
    ///   the plain softmax's results, to rounding.
    /// - What [`state`](Self::state) and [`store_rows`](Self::store_rows) hand out is each slice's
    ///   kept max and its sum `2^exponent` times the plain one: a pair that merges with another
    ///   kept under the same exponent as two plain pairs do.
    /// - A slice that has seen nothing live keeps the element's minimum as its max and 0 as its
    ///   sum, so its probabilities are 0.
    pub fn with_probability_scale(self, #[comptime] exponent: u32) -> OnlineSoftmax<E> {
        OnlineSoftmax::<E> {
            running: self.running,
            slices: self.slices,
            dimension: self.dimension,
            slots: self.slots,
            probability_scale_exponent: exponent,
        }
    }

    /// Take one block of `score` into the slices. The block becomes `score · scale + bias`, the
    /// slices' max and sum move on, and `score` is left holding `exp(score − max)`: the block's
    /// probabilities, unnormalized. Returns each slice's `exp(max before − max after)`, what
    /// anything summed against the earlier blocks is multiplied by ([`DimensionSlices::mul`]).
    /// Under a probability scale, `max` is the max the softmax keeps, below the scores'
    /// ([`with_probability_scale`](Self::with_probability_scale)).
    ///
    /// A `score` that carries a per-tensor factor, taken out of an operand it was summed over
    /// ([`Tile::factor`]) and put back on it ([`Tile::mul`]), is read under it: the factor,
    /// positive as `scale` is, multiplies `scale`, so a key cache scaled per tensor costs the
    /// softmax nothing. The probabilities it leaves are whole, so read them from the tile
    /// [`Tile::mul`] was called on, not from the one it returned, which would apply the factor
    /// again.
    ///
    /// `bias` is a procedural tile windowed to the same region as `score`. A masked cell's bias is
    /// `E::min_value()`; a slice whose every cell so far is masked holds zeros and a zero sum. A
    /// bias zero everywhere ([`Procedural::zero`](crate::procedural::Procedural::zero)) is no bias: the max is then taken over the raw
    /// scores and scaled once a slice, and each cell's `exp(score · scale − max)` is one
    /// multiply-add and one exponential, `score · scale` never stored. On a plane's window the
    /// caller also meets the plane before it.
    pub fn step(&mut self, score: &Tile, bias: &Tile, scale: E) -> Array<E> {
        let (unscaled, whole) = score.take_whole_scale();
        let scale = scale * E::cast_from(whole);
        let unbiased = bias.is_zero();
        if comptime!(unbiased) {
            self.step_unbiased(&unscaled, scale)
        } else {
            self.step_biased(&unscaled, bias, scale)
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

    /// [`normalizer`](OnlineSoftmax::normalizer) with each slice's logit in `sinks` folded in once,
    /// after the planes merge: a logit with no value, which a logsumexp written afterwards counts.
    ///
    /// # Assumptions
    ///
    /// - Those of [`normalizer`](OnlineSoftmax::normalizer).
    /// - `score` is the tile the state was taken in from.
    /// - `sinks` is a window of one cell a slice in slice order, written before the call, in the
    ///   units of `score · scale + bias`.
    /// - It is called once, after the last [`step`](OnlineSoftmax::step).
    /// - Planes sharing a slice pass it the same logit.
    /// - Every merge of this state with another holder's happens before this call, or inside it.
    ///
    /// # Guarantees
    ///
    /// - A logsumexp stored and a state handed out afterwards count the logit.
    /// - A slice whose every cell was masked gives zero, and its logit as its logsumexp.
    /// - The planes are read in plane order, as [`normalizer`](OnlineSoftmax::normalizer) promises.
    pub fn normalizer_with_sinks(
        &mut self,
        plane: &Region,
        score: &Tile,
        sinks: &Tile,
    ) -> Array<E> {
        let dimension = self.dimension;
        let planes = comptime!(planes_sharing_slices(&plane.path(), dimension));
        let sinks = self.held_sinks(score, sinks);
        if planes == 1 {
            self.folded_recip_l(&sinks)
        } else {
            self.merged_folded_normalizer(plane.coord(dimension), planes, &sinks)
        }
    }

    /// [`recip_l`](OnlineSoftmax::recip_l) with one more logit a slice folded in, as
    /// [`normalizer_with_sinks`](OnlineSoftmax::normalizer_with_sinks) folds it: what the sum of
    /// probabilities times values is multiplied by.
    ///
    /// # Assumptions
    ///
    /// - `score` is the tile the state was taken in from.
    /// - `sinks` is a window of one cell a slice in slice order, written before the call, in the
    ///   units of `score · scale + bias`.
    /// - It is called once, after the last [`step`](OnlineSoftmax::step).
    /// - This plane holds every cell of its slices; where planes split the dimension,
    ///   [`normalizer_with_sinks`](OnlineSoftmax::normalizer_with_sinks) is used.
    /// - Every merge of this state with another holder's happens before this call, or inside it.
    ///
    /// # Guarantees
    ///
    /// - A logsumexp stored and a state handed out afterwards count the logit.
    /// - A slice whose every cell was masked gives zero, and its logit as its logsumexp.
    pub fn recip_l_with_sinks(&mut self, score: &Tile, sinks: &Tile) -> Array<E> {
        let sinks = self.held_sinks(score, sinks);
        self.folded_recip_l(&sinks)
    }
}

#[cube]
impl<E: Float> OnlineSoftmax<E> {
    /// [`step`](OnlineSoftmax::step) with a bias read at each cell.
    fn step_biased(&mut self, score: &Tile, bias: &Tile, scale: E) -> Array<E> {
        let mut slices = score.along(self.dimension);
        slices.scale_add::<E>(scale, bias);
        let block = slices.maxima::<E>(&self.running.floor());
        let max = self.followed(&block, E::from_int(1));
        self.exp_minus(&mut slices, E::from_int(1), &max);
        self.take_in(&slices, &max)
    }

    /// [`step`](OnlineSoftmax::step) with no bias. `scale` is positive, so the raw scores' max
    /// scales to the scaled scores' max.
    fn step_unbiased(&mut self, score: &Tile, scale: E) -> Array<E> {
        let mut slices = score.along(self.dimension);
        let raw = slices.maxima::<E>(&self.running.floor());
        let max = self.followed(&raw, scale);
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

    /// The max each slice moves on to past a block whose own max is `raw · scale`, under this
    /// state's probability scale.
    fn followed(&self, raw: &Array<E>, scale: E) -> Array<E> {
        self.running
            .followed(raw, scale, self.probability_scale_exponent)
    }

    /// Move the slices' sum and max on past a block whose probabilities `slices` holds, under the
    /// block's new `max`. Returns each slice's `exp(max before − max after)`.
    fn take_in(&mut self, slices: &DimensionSlices, max: &Array<E>) -> Array<E> {
        let sum = slices.sums::<E>();
        let factors = self.running.corrections_to(max);
        self.running.accumulate_moved_on(&factors, max);
        self.running.accumulate_sums(&sum);
        factors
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
            probability_scale_exponent: 0u32,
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

    /// [`recip_l`](OnlineSoftmax::recip_l) once the logits `sinks` holds, one a slot, are folded
    /// into the state.
    fn folded_recip_l(&mut self, sinks: &Array<E>) -> Array<E> {
        let fold = self.running.fold_sinks(sinks);
        self.running.corrected_recip_sum(&fold)
    }

    /// [`merged_normalizer`](OnlineSoftmax::merged_normalizer) with the logits `sinks` holds, one
    /// a slot, folded into the merged state, so each is counted once across the planes.
    fn merged_folded_normalizer(
        &mut self,
        plane: usize,
        #[comptime] planes: usize,
        sinks: &Array<E>,
    ) -> Array<E> {
        let correction = self.merge_planes(plane, planes);
        let fold = self.running.fold_sinks(sinks);
        self.running.twice_corrected_recip_sum(&correction, &fold)
    }

    /// The logit of each slice this state keeps a slot of, read from `sinks`, a window of one cell
    /// a slice in slice order: every slot where every unit keeps every slice, and the rows a unit
    /// holds cells of in a manual-mma grid ([`DimensionSlices::held`]).
    fn held_sinks(&self, score: &Tile, sinks: &Tile) -> Array<E> {
        let dimension = self.dimension;
        let every = score.slices_along(dimension);
        let cells = sinks.cells::<E>(every);
        if comptime!(self.slots == SliceSlots::Every) {
            cells
        } else {
            score.along(dimension).held::<E>(&cells)
        }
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
}

/// The planes of the cube that split `dimension`, each holding part of the same slices, read off
/// the `path` of levels the plane was cut by.
fn planes_sharing_slices(path: &Path, dimension: Dimension) -> usize {
    path.planes_along(|along| along == dimension)
        .iter()
        .map(|&(_, count)| count)
        .product::<usize>()
}
