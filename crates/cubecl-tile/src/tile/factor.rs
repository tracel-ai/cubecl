//! The tiles a tile's stored values are multiplied by ([`Tile::mul`](crate::Tile::mul)): the right
//! sides of its pairs, each windowed with the values and read where they are, never applied by the
//! tile itself. `((c, g), t)` is `c` under `[g, t]`, and `(c, (g, t))` is `c` under `[g]`, `g`
//! itself under `[t]`.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::tile::kind::memory::base::Guard;
use crate::tile::packing::view::pack_line;
use cubecl::e4m3;
use cubecl::frontend::{
    AsMutExpand, AsRefExpand, CubeDebug, ExpandTypeClone, IntoExpand, PlaceExpand,
};
use cubecl::ir::{ExpandValue, Scope, types::Fp8Format};
use cubecl::prelude::*;
use cubecl::quant::scheme::{QuantValue, ScaleDtype};
use cubecl_std::tensor::layout::{Coords2d, CoordsDyn};
use half::f16;

use crate::layout::projection::{Divisor, Projection};
use crate::layout::storage::vector_tile::VectorTile;
use crate::operand::packing::{Field, Packing};
use crate::ops::matmul::leaf::scale::Side;
use crate::space::base::Space;
use crate::space::coords::{Coords, CoordsExpand};
use crate::space::dimension::Dimension;
use crate::space::matrix::MatrixDimensions;
use crate::space::step::{Step, StepExpand};
use crate::stage::base::StageStorage;
use crate::stage::pipeline::payload::base::{StageOperand, StageRequest, StageSpec, stage_one};
use crate::stage::rendezvous::base::MeetingExpand;
use crate::tile::base::{Tile, TileExpand};
use crate::tile::cell_scales::{CellScales, CellScalesExpand};
use crate::tile::kind::base::TileKindExpand;
use crate::tile::kind::memory::view::matrix::TileMatrix;
use crate::tile::kind::procedural::kind::Procedural;
use crate::tile::packing::decoder::{
    ConversionSupport, DecodeSite, Decoder, ScaleLevel, ScaleSplit, decode_facts,
};

/// The tiles a tile's stored values are multiplied by, in the order they were
/// ([`Tile::mul`](crate::Tile::mul)), each a tile of its own.
#[derive(Clone)]
pub struct Factor;

#[derive(Clone, Default)]
pub struct FactorExpand {
    /// The right side of each pair, the innermost first: multiplied in and taken back at the
    /// outermost end, and read innermost first.
    scales: Vec<TileExpand>,
    /// Whether a stage keeps these scales beside the values though they are not words of block
    /// scales ([`Tile::scales_kept_beside`](crate::Tile::scales_kept_beside)).
    kept_beside: bool,
    /// The split a decode of these values follows ([`ScaleSplit`]): a contraction's read of
    /// codes, or the fragments it loaded ahead, as the sum they feed decided it; every scale kept
    /// by default.
    split: ScaleSplit,
    /// The splits a sum opened over its operands decided, its `lhs`'s then its `rhs`'s; none
    /// taken by default ([`Tile::with_operand_scales`](crate::Tile::with_operand_scales)).
    taken: (ScaleSplit, ScaleSplit),
}

#[cube]
impl Factor {
    /// No scale: what every operand carries until [`Tile::mul`](crate::Tile::mul).
    pub fn none() -> Factor {
        intrinsic!(|_| FactorExpand::default())
    }

    /// This factor windowed to `step`, as the values it rides are.
    pub fn at(&self, step: &Step) -> Factor {
        intrinsic!(|scope| self.windowed(scope, step))
    }

    /// This factor with every scale that spans `dimension` one wide at `coord` along it, as the
    /// values it rides are ([`Tile::placed_at`](crate::Tile::placed_at)).
    #[allow(dead_code)] // Reached through its expand, from [`Tile::indexed_at`](crate::Tile::indexed_at).
    pub fn placed_at(&self, #[comptime] dimension: Dimension, coord: u32) -> Factor {
        intrinsic!(|scope| self.spanning(dimension, &|scale| {
            scale.__expand_placed_at_method(scope, dimension, coord)
        }))
    }

    /// This factor with every scale that spans `dimension` reading the run `[from, until)` along
    /// it, as the values it rides are ([`Tile::run_within`](crate::Tile::run_within)).
    #[allow(dead_code)] // Reached through its expand, from [`Tile::indexed_at`](crate::Tile::indexed_at).
    pub fn run_within(&self, #[comptime] dimension: Dimension, from: u32, until: u32) -> Factor {
        intrinsic!(|scope| self.spanning(dimension, &|scale| {
            scale.__expand_run_within_method(scope, dimension, from, until)
        }))
    }

    /// Whether the innermost scales vary along `dimension`, so a run along it spans scales.
    pub fn varies_along(&self, #[comptime] dimension: Dimension) -> comptime_type!(bool) {
        intrinsic!(|scope| self.innermost_varies_along(scope, dimension))
    }

    /// Values one innermost scale covers along the dims of `space` from position `from` in: the
    /// extents of the innermost of them the scales do not vary along, up to the first they do. A
    /// block-split `k` stated as its blocks and the position inside one gives the block, or the
    /// part of one a window holds.
    pub fn values_a_scale(
        &self,
        #[comptime] space: Space,
        #[comptime] from: usize,
    ) -> comptime_type!(usize) {
        intrinsic!(|scope| self.values_under_one_scale(scope, &space, from))
    }

    /// The scale covering the value at `coords`: the product of every scale, each scale read
    /// under `guard`. [`Guard::Proved`] where the reader proved the value's read in bounds, which
    /// puts the scales covering it in bounds.
    pub fn at_coords(
        &self,
        coords: &Coords<u32>,
        #[comptime] values: Space,
        #[comptime] guard: Guard,
    ) -> f32 {
        intrinsic!(|scope| self.product_at(scope, coords, &values, guard))
    }

    /// The one scale every value shares: the product of scales none of which varies along any
    /// dimension, `1` where there are none.
    ///
    /// Expansion panics on a scale that varies along a dimension.
    pub fn whole(&self) -> f32 {
        intrinsic!(|scope| self.product_of_wholes(scope))
    }

    /// These scales, read for the cells of a sum over `sum` whose rows and columns lie along
    /// `dimensions`.
    pub fn of_cells(
        &self,
        #[comptime] sum: Space,
        #[comptime] dimensions: MatrixDimensions,
    ) -> CellScales {
        intrinsic!(|scope| CellScalesExpand::new(scope, self, sum, dimensions))
    }

    /// Whether these values carry a scale at all.
    pub fn scaled(&self) -> comptime_type!(bool) {
        intrinsic!(|_| self.scaled())
    }

    /// Whether the innermost scales are [words](Factor::word_field) of block scales.
    pub fn holds_words(&self) -> comptime_type!(bool) {
        intrinsic!(|scope| self.innermost_word_field(scope).is_some())
    }

    /// The field of the innermost scales' [words](Packing::Words): what one scale of a word is.
    /// `None` where they are no words.
    pub fn word_field(&self) -> comptime_type!(Option<Field>) {
        intrinsic!(|scope| self.innermost_word_field(scope))
    }

    /// The innermost scale tile, without the scale it carries in turn: the block scales an
    /// encoding copy writes ([`Tile::quantize_from`](crate::Tile::quantize_from)).
    pub fn innermost_scale(&self) -> Tile {
        intrinsic!(|_| self.innermost_tile().expect(
            "Tile::quantize_from: the values are written under the block scales they carry"
        ))
    }

    /// Whether any scale tile in this factor overhangs its buffer, underflows a signed origin, or
    /// clamps at a boundary.
    pub fn overhangs(&self) -> comptime_type!(bool) {
        intrinsic!(|scope| self.has_overhang(scope))
    }

    /// The packed field of the single innermost scale tile when `count` aligned consecutive scales
    /// along `values`'s dimensions from `from` in lie contiguously in one `u32` word; `None`
    /// otherwise.
    pub fn innermost_packed_scale_field(
        &self,
        #[comptime] values: Space,
        #[comptime] from: usize,
        #[comptime] count: usize,
    ) -> comptime_type!(Option<Field>) {
        intrinsic!(|scope| self.packed_scale_field_in_word(scope, &values, from, count))
    }

    /// Every scale outside the innermost, multiplied into one value read at the region's origin.
    pub fn coarse(&self) -> f32 {
        intrinsic!(|scope| self.coarse(scope))
    }

    /// How many scales a value is under.
    pub fn depth(&self) -> comptime_type!(usize) {
        intrinsic!(|_| self.depth())
    }

    /// The 8-bit float format of the innermost scales, packed as fields in words or read alone as
    /// their element alike: `None` where they are no 8-bit float, or held as whole words a
    /// block-scaled instruction reads.
    pub fn inner_fp8(&self) -> comptime_type!(Option<Fp8Format>) {
        intrinsic!(|scope| self.innermost_fp8(scope))
    }

    /// Whether all the values of `load`, one of a tile over `values`, are under one scale.
    pub fn broadcasts_over(
        &self,
        #[comptime] load: &VectorTile,
        #[comptime] values: Space,
    ) -> comptime_type!(bool) {
        intrinsic!(|scope| self.one_scale_over(scope, load, &values))
    }

    /// Whether a register fetch can hold these scales as they are stored, for a decode to read
    /// later ([`Tile::fetch_decoded_from`](crate::Tile::fetch_decoded_from)): the innermost in
    /// memory, packed as fields of words or stored plain in at most a byte, held one to a word;
    /// and every scale outside it one value across the whole tile, which
    /// [`coarse`](Factor::coarse) reads once.
    pub fn fetches_as_stored(&self) -> comptime_type!(bool) {
        intrinsic!(|scope| self.fetchable_as_stored(scope))
    }

    /// The innermost scales' word at the value at `coords`, read as it is stored.
    pub fn word_at(&self, coords: &Coords<u32>, #[comptime] values: Space) -> u32 {
        intrinsic!(|scope| self.innermost_word_at(scope, coords, &values))
    }

    /// The innermost scales' load holding the scale covering the value at `coords` written as
    /// `scales`, the mirror of [`at_coords`](Factor::at_coords): stored plain, or packed as their
    /// field, as many to a word as it holds (`ue8m0` and `ue4m3` four, `f16` and `bf16` two,
    /// `f32` one). A word is written whole, so `scales` is its every scale.
    #[allow(dead_code)] // Reached through its expand, from [`Tile::quantize_from`](crate::Tile::quantize_from).
    pub fn write_at<N: Size>(
        &self,
        coords: &Coords<u32>,
        #[comptime] values: Space,
        scales: Vector<f32, N>,
    ) {
        intrinsic!(|scope| self
            .innermost_to_fill("Factor::write_at: these values carry no scale to write")
            .__expand_write_scales_for_method::<N>(scope, coords, &values, scales))
    }

    /// The innermost scales calibrated from `src`, the float values they scale, as burn's
    /// `quantize_dynamic` calibrates them for values written as `value`: each block's largest
    /// magnitude over the format's, relative to `coarse`, every scale outside the innermost, where
    /// there is one. The units that fill the scales take their blocks in turn: lanes a block each,
    /// meeting through the plane where a word packs several; otherwise a unit a word at a time
    /// ([`Tile::quantize_from`](crate::Tile::quantize_from)).
    #[allow(dead_code)] // Reached through its expand, from [`Tile::quantize_from`](crate::Tile::quantize_from).
    #[allow(clippy::extra_unused_type_parameters)] // `F` is the source's float, which the expand reads.
    pub fn calibrate_from<F: Float>(&self, src: &Tile, coarse: f32, #[comptime] value: QuantValue) {
        intrinsic!(|scope| self.calibrate_innermost::<F>(scope, src, coarse, value))
    }

    /// The innermost scale word's sub-word phase (in scales, `0..per_word`) along the contraction
    /// physical axis addressing any dimension in `along`: accepts `Divisor::Static(per_word)` (in
    /// blocks) or `Divisor::Static(per_word * block_value_count)` (in values, divided by
    /// `block_value_count`), and returns `0` where none is divided.
    pub fn word_residue_modulo(
        &self,
        #[comptime] along: Vec<Dimension>,
        #[comptime] per_word: usize,
        #[comptime] block_value_count: usize,
    ) -> u32 {
        intrinsic!(|scope| self.innermost_word_residue(scope, &along, per_word, block_value_count))
    }

    /// The `(physical_axis, divisor)` of the innermost scale tile's contraction axis when its
    /// divisor is neither `1`, `per_word`, nor `per_word * block_value_count`; `None` when valid
    /// or not in memory.
    pub fn invalid_word_divisor(
        &self,
        #[comptime] along: Vec<Dimension>,
        #[comptime] per_word: usize,
        #[comptime] block_value_count: usize,
    ) -> comptime_type!(Option<(usize, Divisor)>) {
        intrinsic!(|scope| self.innermost_invalid_word_divisor(
            scope,
            &along,
            per_word,
            block_value_count
        ))
    }
}

impl FactorExpand {
    /// A factor of `scale` alone, read at the values' coordinates, under whatever it is multiplied
    /// by in turn.
    pub fn of(scale: &TileExpand) -> Self {
        FactorExpand::default().and(scale)
    }

    /// This factor, the values under it multiplied by `scale` too, outside the rest.
    pub fn and(mut self, scale: &TileExpand) -> Self {
        self.scales.push(scale.clone());
        self
    }

    /// This factor without its outermost scale, and that scale, where it has one.
    pub fn split(mut self) -> (Self, Option<TileExpand>) {
        let outermost = self.scales.pop();
        (self, outermost)
    }

    /// Whether the values were marked as staged as they are stored, their scales, if any, kept
    /// beside them ([`Tile::scales_kept_beside`](crate::Tile::scales_kept_beside)): a reader
    /// decodes them as it loads.
    pub fn is_kept_beside(&self) -> bool {
        self.kept_beside
    }

    /// This factor, its values decoded as `split` says.
    pub fn following(self, split: ScaleSplit) -> Self {
        FactorExpand { split, ..self }
    }

    /// The split a decode of these values follows ([`following`](Self::following)).
    pub fn decode_split(&self) -> ScaleSplit {
        self.split
    }

    /// This factor, a sum's that decided `lhs` and `rhs` for its operands' decodes.
    pub fn taking(self, lhs: ScaleSplit, rhs: ScaleSplit) -> Self {
        FactorExpand {
            taken: (lhs, rhs),
            ..self
        }
    }

    /// The split a sum decided for its operand on `side` ([`taking`](Self::taking)).
    pub fn taken_on(&self, side: Side) -> ScaleSplit {
        match side {
            Side::Lhs => self.taken.0,
            Side::Rhs => self.taken.1,
        }
    }

    /// How many scales a decode of these values multiplies in: every level but those the sum
    /// takes under the split it follows.
    pub fn decoded_depth(&self) -> usize {
        self.depth()
            .checked_sub(self.split.sum.outer_level_count)
            .expect("Factor: a split should leave the sum no more levels than the values carry")
    }

    /// The scales a decode of these values multiplies in under the split it follows, each read
    /// alone, for a reader that knows no split: every level the sum does not take, and the power
    /// of two of the codes' lift the sum takes divided back out.
    pub fn kept_by_decode(&self, scope: &Scope) -> FactorExpand {
        if self.split == ScaleSplit::default() {
            return self.clone();
        }
        let lift_log2 = self.split.sum.lift_log2;
        let lift = (lift_log2 != 0)
            .then(|| Procedural::__expand_constant_tile::<f32>(scope, 2f64.powi(-lift_log2)));
        FactorExpand {
            scales: self
                .alone()
                .take(self.decoded_depth())
                .chain(lift)
                .collect(),
            split: ScaleSplit::default(),
            ..self.clone()
        }
    }

    /// Each scale a value is read under, the innermost first, as a [`ScaleSplit`] reads it.
    pub fn scale_levels(&self, scope: &Scope) -> Vec<ScaleLevel> {
        self.leaves()
            .map(|scale| ScaleLevel {
                whole: !addresses_any(scope, scale),
                dtype: block_scale_dtype(scope, scale),
            })
            .collect()
    }

    /// Every level outside the innermost, each read alone, the innermost first.
    pub fn coarser(&self) -> impl Iterator<Item = TileExpand> + '_ {
        self.alone().skip(1)
    }

    /// This factor, its scales kept beside the values by a stage.
    pub fn kept_beside(self) -> Self {
        FactorExpand {
            kept_beside: true,
            ..self
        }
    }

    /// Every scale tile, the innermost first, under no scale of its own.
    pub fn each_alone(&self) -> Vec<TileExpand> {
        self.alone().collect()
    }

    /// The innermost scale tile, under no scale of its own.
    pub fn innermost_tile(&self) -> Option<TileExpand> {
        self.each_alone().into_iter().next()
    }

    /// [`Factor::scaled`], readable as the kernel expands.
    pub fn scaled(&self) -> bool {
        self.depth() > 0
    }

    /// [`Factor::depth`], readable as the kernel expands.
    pub fn depth(&self) -> usize {
        self.leaves().count()
    }

    /// This factor's innermost scale alone.
    pub fn innermost(&self) -> FactorExpand {
        match self.innermost_tile() {
            Some(scale) => FactorExpand::of(&scale),
            None => FactorExpand::default(),
        }
    }

    /// The factor as a reader of `values` reads it: the levels it reads at each line, the
    /// innermost and every coarser one that varies across `values`, and the levels it reads once,
    /// each one value over `values`.
    pub fn split_over(&self, scope: &Scope, values: &Space) -> (FactorExpand, FactorExpand) {
        let (per_line, once): (Vec<_>, Vec<_>) = self
            .alone()
            .enumerate()
            .partition(|(level, scale)| read_per_line(scope, *level, scale, values));
        let factor = |levels: Vec<(usize, TileExpand)>| FactorExpand {
            scales: levels.into_iter().map(|(_, scale)| scale).collect(),
            ..FactorExpand::default()
        };
        (factor(per_line), factor(once))
    }

    /// The product of its scales, each read at its origin.
    pub fn at_origin(&self, scope: &Scope) -> NativeExpand<f32> {
        product_at_origin(scope, self.leaves())
    }

    /// [`Factor::coarse`] as the kernel expands.
    pub fn coarse(&self, scope: &Scope) -> NativeExpand<f32> {
        product_at_origin(scope, self.leaves().skip(1))
    }

    /// This factor with `place` applied to every scale that spans `dimension`, which carries its
    /// own scales along; the scales that do not span it, as they are.
    pub fn spanning(
        &self,
        dimension: Dimension,
        place: &dyn Fn(&TileExpand) -> TileExpand,
    ) -> FactorExpand {
        self.mapped(|scale| {
            if scale.placement().space.contains(dimension) {
                place(scale)
            } else {
                scale.with_factor(scale.carried_scales().spanning(dimension, place))
            }
        })
    }

    /// Whether these scales are staged beside the values they scale rather than decoded into
    /// them, so the values under them are staged as they are stored: words of block scales, which
    /// only the block-scaled instruction reads, or scales a reader that decodes as it loads asked
    /// to keep there ([`Tile::scales_kept_beside`](crate::Tile::scales_kept_beside)).
    pub fn staged_beside(&self, scope: &Scope) -> bool {
        self.scaled() && (self.kept_beside || self.innermost_word_field(scope).is_some())
    }

    /// This factor's stage as `spec` shapes the values': the innermost scales staged beside them,
    /// laid out plain whatever the values' storage and contraction, since no instruction
    /// fragment-loads them; every coarser level as it is, unstaged, one value over the operand,
    /// which the sum opened over the stage takes.
    pub fn staged(&self, scope: &Scope, spec: &StageSpec) -> FactorExpand {
        let spec = StageSpec {
            request: StageRequest {
                storage: StageStorage::STRIDED,
                width: None,
                contracted: None,
                rhs_contracted: None,
                // The declared element is for operand values. Fragment loads need the
                // original format of the block scales staged beside them.
                decoded: None,
            },
            ..spec.clone()
        };
        let staged = stage_one::expand(scope, &self.beside(), spec);
        let coarser = self
            .coarser()
            .map(|scale| refuse_varying_coarser(scope, scale));
        FactorExpand {
            scales: core::iter::once(staged).chain(coarser).collect(),
            ..self.clone()
        }
    }

    /// Fill this factor's stage from `src`, the factor it stages windowed as the values are.
    pub fn fill_from(&self, scope: &Scope, src: &FactorExpand, meeting: &MeetingExpand) {
        meeting.__expand_fill_method(scope, &mut self.beside(), &src.beside());
    }

    /// The scales as a slot plans them, beside the values they scale.
    pub fn stage_operands(&self, scope: &Scope) -> Vec<StageOperand> {
        let scale = self.beside();
        vec![StageOperand {
            delivery: scale.clone().__expand_delivery_method(scope),
            space: scale.placement().space.clone(),
            keys: Vec::new(),
        }]
    }

    /// Free the shared memory this factor's stage holds.
    pub fn free_stage(&self, scope: &Scope) {
        self.beside().__expand_free_stage_method(scope);
    }

    /// Bytes of shared memory this factor's stage holds.
    pub fn staged_bytes(&self, scope: &Scope) -> usize {
        crate::stage::pipeline::payload::base::stage_bytes_of::expand(scope, &self.beside())
    }
}

impl FactorExpand {
    /// This factor, each of its scales as `map` makes it.
    fn mapped(&self, map: impl Fn(&TileExpand) -> TileExpand) -> Self {
        FactorExpand {
            scales: self.scales.iter().map(map).collect(),
            ..self.clone()
        }
    }

    /// This factor windowed to `step`. What a scale is itself under is windowed with it, by its
    /// `at_step`.
    fn windowed(&self, scope: &Scope, step: &StepExpand) -> FactorExpand {
        self.mapped(|scale| scale.clone().__expand_at_step_method(scope, step))
    }

    /// Each scale tile read for a value ([`leaves`](Self::leaves)), under no scale of its own.
    fn alone(&self) -> impl Iterator<Item = TileExpand> + '_ {
        self.leaves()
            .map(|scale| scale.with_factor(FactorExpand::default()))
    }

    /// The scale tiles read for a value, each read alone: every scale before the ones it is
    /// itself under, the innermost first, but for those that are one everywhere
    /// ([`Procedural::one`]), which no read multiplies by.
    fn leaves(&self) -> Box<dyn Iterator<Item = &TileExpand> + '_> {
        Box::new(
            crate::nested::each_and_nested(&self.scales, |scale| scale.carried_scales().leaves())
                .filter(|scale| !scale.is_one()),
        )
    }

    /// The innermost scale tile, the one staged beside the values, read alone. A coarser level
    /// stays where it lies ([`staged`](FactorExpand::staged)): a lane run or a step leaves it to
    /// the sum, and a block-scaled instruction, which holds one scale, refuses values under one.
    fn beside(&self) -> TileExpand {
        self.innermost_tile()
            .expect("Factor: these values should carry a scale to stage beside them")
    }

    /// The innermost scale tile, which a write or a calibration fills.
    fn innermost_to_fill(&self, refusal: &str) -> TileExpand {
        self.innermost_tile().expect(refusal)
    }

    /// [`Factor::calibrate_from`] as the kernel expands.
    fn calibrate_innermost<F: Float>(
        &self,
        scope: &Scope,
        src: &TileExpand,
        coarse: NativeExpand<f32>,
        value: QuantValue,
    ) {
        let outside = self.depth() > 1;
        self.innermost_to_fill("Factor::calibrate_from: these values carry no scale to calibrate")
            .__expand_calibrate_method::<F>(scope, src, coarse, value, outside);
    }

    /// The 8-bit float format of the innermost scales, where they are one.
    fn innermost_fp8(&self, scope: &Scope) -> Option<Fp8Format> {
        self.leaves()
            .next()
            .and_then(|scale| fp8_format(scope, scale))
    }

    /// Whether the innermost scales vary along `dimension`.
    fn innermost_varies_along(&self, scope: &Scope, dimension: Dimension) -> bool {
        self.leaves().next().is_some_and(|scale| {
            scale
                .clone()
                .__expand_projection_method(scope)
                .addresses(dimension)
        })
    }

    /// [`Factor::values_a_scale`] as the kernel expands.
    fn values_under_one_scale(&self, scope: &Scope, space: &Space, from: usize) -> usize {
        (from..space.rank())
            .rev()
            .take_while(|&p| !self.innermost_varies_along(scope, space.dimension_at(p)))
            .map(|p| space.extent_at(p))
            .product()
    }

    /// [`Factor::at_coords`] as the kernel expands.
    fn product_at(
        &self,
        scope: &Scope,
        coords: &CoordsExpand<u32>,
        values: &Space,
        guard: Guard,
    ) -> NativeExpand<f32> {
        let mut product: Option<NativeExpand<f32>> = None;
        for scale in self.leaves() {
            assert!(
                word_field(scope, scale).is_none(),
                "Factor: these scales are words of block scales, which only the block-scaled \
                 instruction reads whole; widened one at a time they mean nothing"
            );
            let one = scale_for(scope, scale, coords, values, guard);
            product = Some(match product {
                None => one,
                Some(product) => MulExpand::__expand_mul_method(product, scope, one),
            });
        }
        product.unwrap_or_else(|| ExpandValue::constant(1u64.into(), f32::elem_type(scope)).into())
    }

    /// [`Factor::whole`] as the kernel expands.
    fn product_of_wholes(&self, scope: &Scope) -> NativeExpand<f32> {
        for scale in self.leaves() {
            assert!(
                !addresses_any(scope, scale),
                "Factor::whole: a scale that varies across the output is applied where the output \
                 is written through memory, not on the sum's fragments"
            );
        }
        self.at_origin(scope)
    }

    /// The field of the words the innermost scales hold, `None` where they hold scales.
    fn innermost_word_field(&self, scope: &Scope) -> Option<Field> {
        self.leaves()
            .next()
            .and_then(|scale| word_field(scope, scale))
    }

    /// [`Factor::broadcasts_over`] as the kernel expands.
    fn one_scale_over(&self, scope: &Scope, load: &VectorTile, values: &Space) -> bool {
        self.leaves().all(|scale| {
            values.dimensions().all(|dimension| {
                !scale.varies_along(scope, dimension) || load.extent_along(dimension) == 1
            })
        })
    }

    /// [`Factor::fetches_as_stored`] as the kernel expands.
    fn fetchable_as_stored(&self, scope: &Scope) -> bool {
        let Some(inner) = self.leaves().next() else {
            return false;
        };
        let in_memory = matches!(inner.kind(), TileKindExpand::Memory(_));
        let held_in_a_word = match inner.clone().__expand_packing_method(scope) {
            Packing::Packed { .. } => true,
            Packing::Plain => inner.element().size() == 1,
            Packing::Words { .. } => false,
        };
        // A scale outside the innermost that addresses a dimension varies across the tile, and
        // `coarse` would read it at the origin alone.
        let coarse_is_whole = self
            .leaves()
            .skip(1)
            .all(|scale| !addresses_any(scope, scale));
        in_memory && held_in_a_word && coarse_is_whole
    }

    /// [`Factor::overhangs`] as the kernel expands.
    fn has_overhang(&self, scope: &Scope) -> bool {
        self.leaves()
            .any(|scale| scale.clone().__expand_overhangs_method(scope))
    }

    /// [`Factor::innermost_packed_scale_field`] as the kernel expands.
    fn packed_scale_field_in_word(
        &self,
        scope: &Scope,
        values: &Space,
        from: usize,
        count: usize,
    ) -> Option<Field> {
        if self.depth() != 1 || count == 0 {
            return None;
        }
        let inner = self.leaves().next()?;
        if !matches!(inner.kind(), TileKindExpand::Memory(_)) {
            return None;
        }
        let Packing::Packed { field } = inner.clone().__expand_packing_method(scope) else {
            return None;
        };
        if !field.per_word().is_multiple_of(count) {
            return None;
        }
        if count == 1 {
            return Some(field);
        }
        let scale_dim = (from..values.rank())
            .rev()
            .map(|p| values.dimension_at(p))
            .find(|&dim| self.innermost_varies_along(scope, dim))?;
        if !values.extent(scale_dim).is_multiple_of(count) {
            return None;
        }
        let projection = inner.clone().__expand_projection_method(scope);
        if (0..projection.physical_rank()).any(|pa| projection.divisor(pa).bound() != 1) {
            return None;
        }
        let scale_load = inner.clone().__expand_vector_tile_method(scope);
        let load_extent = scale_load.extent_along(scale_dim);
        // Require `scale_dim` origin alignment to `count` so a single packed scale word holds all
        // `count` consecutive block scales without crossing a 32-bit word boundary.
        let contiguous_in_word = scale_load.as_stated().step_along(scale_dim) == 1
            && load_extent >= count
            && load_extent.is_multiple_of(count);
        contiguous_in_word.then_some(field)
    }

    /// [`Factor::word_at`] as the kernel expands.
    fn innermost_word_at(
        &self,
        scope: &Scope,
        coords: &CoordsExpand<u32>,
        values: &Space,
    ) -> NativeExpand<u32> {
        let scale = self
            .leaves()
            .next()
            .filter(|scale| word_field(scope, scale).is_some())
            .expect("Factor::word_at: the innermost scales are no words of block scales");
        scale
            .clone()
            .__expand_scale_for_method::<u32>(scope, coords, values, Guard::Checked)
    }

    /// [`Factor::word_residue_modulo`] as the kernel expands.
    fn innermost_word_residue(
        &self,
        scope: &Scope,
        along: &[Dimension],
        per_word: usize,
        block_value_count: usize,
    ) -> NativeExpand<u32> {
        let Some(scale) = self.leaves().next() else {
            return NativeExpand::from_lit(scope, 0u32);
        };
        let TileKindExpand::Memory(mem) = scale.kind() else {
            return NativeExpand::from_lit(scope, 0u32);
        };
        let projection = mem.clone().__expand_projection_method(scope);
        let map = mem.__expand_map_method(scope);
        match word_residue_axis(&projection, along, per_word, block_value_count) {
            Ok(Some((pa, 1))) => map.residues.__expand_at_method(scope, pa.into()),
            Ok(Some((pa, unit))) => {
                let residue = map.residues.__expand_at_method(scope, pa.into());
                if let Some(c) = residue.expand.as_const() {
                    NativeExpand::from_lit(scope, c.as_u32() / unit as u32)
                } else {
                    let unit = NativeExpand::from_lit(scope, unit as u32);
                    DivExpand::__expand_div_method(residue, scope, unit)
                }
            }
            Ok(None) => NativeExpand::from_lit(scope, 0u32),
            Err((pa, other)) => panic!(
                "Factor::word_residue_modulo: expected static divisor {per_word} or {} along \
                 word-packed scale axis {pa}, got {other:?}",
                per_word * block_value_count
            ),
        }
    }

    /// [`Factor::invalid_word_divisor`] as the kernel expands.
    fn innermost_invalid_word_divisor(
        &self,
        scope: &Scope,
        along: &[Dimension],
        per_word: usize,
        block_value_count: usize,
    ) -> Option<(usize, Divisor)> {
        let scale = self.leaves().next()?;
        let TileKindExpand::Memory(mem) = scale.kind() else {
            return None;
        };
        let projection = mem.clone().__expand_projection_method(scope);
        word_residue_axis(&projection, along, per_word, block_value_count).err()
    }
}

/// The contraction physical axis of `projection` carrying a word-packing divisor along `along`:
/// `Ok(Some((pa, 1)))` for `Divisor::Static(per_word)` (block-indexed), `Ok(Some((pa,
/// block_value_count)))` for `Divisor::Static(per_word * block_value_count)` (value-indexed),
/// `Ok(None)` when no contraction axis is divided, or `Err((pa, divisor))` on any other divisor.
fn word_residue_axis(
    projection: &Projection,
    along: &[Dimension],
    per_word: usize,
    block_value_count: usize,
) -> Result<Option<(usize, usize)>, (usize, Divisor)> {
    let value_divisor = per_word * block_value_count;
    for pa in (0..projection.physical_rank()).rev() {
        let axis = projection.physical_axis(pa).as_stated();
        if !along.iter().any(|&dim| axis.addresses(dim)) {
            continue;
        }
        match axis.divisor {
            Divisor::Static(d) if d == per_word => return Ok(Some((pa, 1))),
            Divisor::Static(d) if d == value_divisor => return Ok(Some((pa, block_value_count))),
            Divisor::Static(1) => continue,
            other => return Err((pa, other)),
        }
    }
    Ok(None)
}

/// The [`Guard`] for a tile read: checked when the tile overhangs its backing buffer, proved
/// otherwise.
pub(crate) fn guard_for_overhang(overhangs: bool) -> Guard {
    if overhangs {
        Guard::Checked
    } else {
        Guard::Proved
    }
}

/// Decode two adjacent `e4m3` scales starting at `own0` from one packed `u32` `word` into `f16x2`.
#[cube]
pub(crate) fn decode_e4m3_pair_from_word(
    inner: &Tile,
    own0: &Coords<u32>,
    word: u32,
) -> Vector<f16, Const<2>> {
    let shift = inner.position_in_word(own0).times(8u32);
    let pair_u16 = u16::cast_from(word >> shift);
    Vector::<f16, Const<2>>::cast_from(Vector::<e4m3, Const<2>>::reinterpret(pair_u16))
}

#[cube]
pub fn write_scales_for<N: Size>(
    this: &mut Tile,
    coords: &Coords<u32>,
    #[comptime] values: &Space,
    scales: Vector<f32, N>,
) {
    let own = this.scale_coords(coords, values);
    this.write_scales::<N>(&own, scales);
}

#[cube]
pub fn write_scales<N: Size>(this: &mut Tile, start: &Coords<u32>, scales: Vector<f32, N>) {
    let space = comptime!(this.placement().space.clone());
    let load = this.vector_tile();
    let n = N::value();
    comptime!(assert!(
        load.values() == n,
        "Factor::write_at: a load of these scales holds {} of them, not {n}",
        load.values()
    ));
    let at = load.index(start, &space);
    let packing = this.packing();
    match comptime!(packing) {
        Packing::Plain | Packing::Words { .. } => write_stored_scales::<N>(this, at, scales),
        Packing::Packed { field } => write_packed_scales::<N>(this, at, scales, field),
    }
}

/// [`write_scales`] into scales stored one to a value.
#[cube]
fn write_stored_scales<N: Size>(this: &mut Tile, at: CoordsDyn, scales: Vector<f32, N>) {
    let define!(Stored) = this.element();
    let mut out = this.nd_mut::<Stored, N>();
    out.write(at, Vector::<Stored, N>::cast_from(scales));
}

/// [`write_scales`] into scales packed into words as `field`.
#[cube]
fn write_packed_scales<N: Size>(
    this: &mut Tile,
    at: CoordsDyn,
    scales: Vector<f32, N>,
    #[comptime] field: Field,
) {
    let n = N::value();
    let packing = this.packing();
    let size!(WP) = comptime!(packing.physical(n));
    let mut words = this.nd_words_mut::<WP>();
    words.write(at, pack_line::<WP, N>(scales, field));
}

/// The field of the words `scale` holds rather than scales: each `u32` the scales of the blocks
/// one block-scaled instruction step covers, the first block's in the low bits, as a checkpoint
/// packs them ([`Packing::Words`]). Only that instruction, and a reader decoding a word as it
/// lays the instruction's registers, read such scales ([`Factor::word_at`]); widened one at a
/// time they mean nothing. A packed scale holds `u32` words too, of fields read one at a time as
/// scales.
fn word_field(scope: &Scope, scale: &TileExpand) -> Option<Field> {
    match scale.__expand_packing_method(scope) {
        Packing::Words { field } => Some(field),
        Packing::Plain | Packing::Packed { .. } => None,
    }
}

/// The block scale dtype `scale` is stored as, packed, plain or in words: an `e4m3` scale is a
/// `ue4m3` one, its sign bit clear. `None` for any other.
fn block_scale_dtype(scope: &Scope, scale: &TileExpand) -> Option<ScaleDtype> {
    let format = fp8_format(scope, scale).or_else(|| word_field(scope, scale)?.fp8());
    match format? {
        Fp8Format::E4M3 => Some(ScaleDtype::UE4M3),
        Fp8Format::UE8M0 => Some(ScaleDtype::UE8M0),
        _ => None,
    }
}

/// `scale`, a level outside the innermost of values a stage keeps beside their scales, refused
/// where it varies along a dimension: unstaged, it would be read at the stage's coordinates.
fn refuse_varying_coarser(scope: &Scope, scale: TileExpand) -> TileExpand {
    assert!(
        !addresses_any(scope, &scale),
        "Factor: a level outside the block scales a stage keeps beside the values should be one \
         value over the operand; take it out for the sum (`Tile::factor`)"
    );
    scale
}

/// Whether `scale` varies along a dimension `values` spans more than one position of, a
/// dimension of runtime extent counting as one: a scale that does not is one value over them,
/// which a read at the origin gets right.
fn varies_across(scope: &Scope, scale: &TileExpand, values: &Space) -> bool {
    values.dimensions().any(|dimension| {
        scale.varies_along(scope, dimension)
            && (values.is_dynamic(dimension) || values.extent(dimension) > 1)
    })
}

/// Whether a reader of `values` reads `scale`, the factor's level `level` counted from the
/// innermost, at each line: the innermost always, a coarser one where it varies across `values`.
fn read_per_line(scope: &Scope, level: usize, scale: &TileExpand, values: &Space) -> bool {
    level == 0 || varies_across(scope, scale, values)
}

/// The product of `scales`, each read at its origin.
fn product_at_origin<'a>(
    scope: &Scope,
    scales: impl IntoIterator<Item = &'a TileExpand>,
) -> NativeExpand<f32> {
    let mut product: NativeExpand<f32> =
        ExpandValue::constant(1u64.into(), f32::elem_type(scope)).into();
    for scale in scales {
        let one = scale_at_origin(scope, scale);
        product = MulExpand::__expand_mul_method(product, scope, one);
    }
    product
}

/// Whether `scale` varies along any dimension it spans.
fn addresses_any(scope: &Scope, scale: &TileExpand) -> bool {
    let projection = scale.clone().__expand_projection_method(scope);
    scale
        .placement()
        .space
        .dimensions()
        .any(|dimension| projection.addresses(dimension))
}

/// The scale of `scale` covering the value at `coords` of a tile spanning `values`, widened to
/// `f32`, read under `guard`.
fn scale_for(
    scope: &Scope,
    scale: &TileExpand,
    coords: &CoordsExpand<u32>,
    values: &Space,
    guard: Guard,
) -> NativeExpand<f32> {
    scale
        .clone()
        .__expand_scale_for_method::<f32>(scope, coords, values, guard)
}

/// The value of `scale` at its own origin, read checked: what a scale covering a whole region is.
fn scale_at_origin(scope: &Scope, scale: &TileExpand) -> NativeExpand<f32> {
    let space = &scale.placement().space;
    let origin = origin_of(scope, space);
    scale_for(scope, scale, &origin, space, Guard::Checked)
}

/// The all-zero coordinate of `space`: where a scale covering a whole region is read.
fn origin_of(scope: &Scope, space: &Space) -> CoordsExpand<u32> {
    let mut origin = Coords::<u32>::__expand_new(scope);
    for _ in 0..space.rank() {
        let zero: NativeExpand<u32> =
            ExpandValue::constant(0u64.into(), u32::elem_type(scope)).into();
        origin.__expand_push_method(scope, zero);
    }
    origin
}

/// A factor as a leaf reads it: the innermost level and every coarser one that varies across the
/// tile per line, the others as one value.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct FactorReader {
    /// The levels read per line: the innermost and every coarser one that varies across the
    /// values, or nothing at all.
    pub per_line: Factor,
    /// The product of every other level, each one value over the values, read once.
    pub once: f32,
    /// The values' space, which a line's `(row, col)` resolves to a coordinate through.
    #[cube(comptime)]
    pub values: Space,
    #[cube(comptime)]
    pub dimensions: MatrixDimensions,
    #[cube(comptime)]
    pub vector_size: usize,
    /// The values' vector load, used to map matrix load coordinates back to scalar coordinates.
    #[cube(comptime)]
    pub load: VectorTile,
    /// Whether there is a scale at all.
    #[cube(comptime)]
    pub scaled: bool,
    /// Which batch matrix the lines are read from.
    pub matrix: usize,
}

#[cube]
impl FactorReader {
    /// `value`, the line at `pos` of the values' matrix, under the scale covering it.
    pub fn apply<E: Numeric, V: Size>(&self, value: Vector<E, V>, pos: Coords2d) -> Vector<E, V> {
        self.apply_scale::<E, V>(value, self.scale_at_pos(pos))
    }

    /// Values covered by one innermost scale along the matrix's column dimensions, or
    /// `vector_size` when unscaled.
    pub fn scale_read(&self) -> comptime_type!(usize) {
        if comptime!(self.scaled) {
            self.per_line.values_a_scale(
                comptime!(self.values.clone()),
                comptime!(self.dimensions.col_split),
            )
        } else {
            comptime!(self.vector_size)
        }
    }

    /// The scale covering the line at `pos` of the values' matrix (`per_line` at the line times
    /// `once`), or `1.0` when unscaled.
    pub fn scale_at_pos(&self, pos: Coords2d) -> f32 {
        if comptime!(self.scaled) {
            self.scaled_factor_at_pos(pos)
        } else {
            1.0f32.runtime()
        }
    }

    /// `count` consecutive scales covering the sub-blocks of line `pos`, each multiplied by `once`.
    /// Loads a single packed `u32` word when all `count` scales lie contiguously inside it.
    pub fn scales_at_pos(&self, pos: Coords2d, #[comptime] count: usize) -> Array<f32> {
        if comptime!(self.scaled) {
            self.scaled_scales_at_pos(pos, count)
        } else {
            unscaled_array(count)
        }
    }

    /// `value` multiplied by a preloaded `scale` from [`scale_at_pos`](Self::scale_at_pos).
    pub fn apply_scale<E: Numeric, V: Size>(
        &self,
        value: Vector<E, V>,
        scale: f32,
    ) -> Vector<E, V> {
        if comptime!(self.scaled) {
            self.scale_value::<E, V>(value, scale)
        } else {
            value
        }
    }

    /// `value`, the line whose first value lies at `coords`, under the scale covering it.
    pub fn apply_at<E: Numeric, V: Size>(
        &self,
        value: Vector<E, V>,
        coords: &Coords<u32>,
    ) -> Vector<E, V> {
        if comptime!(self.scaled) {
            self.scaled_at::<E, V>(value, coords)
        } else {
            value
        }
    }
}

#[cube]
impl FactorReader {
    /// [`scale_at_pos`](Self::scale_at_pos) of a scaled factor.
    fn scaled_factor_at_pos(&self, pos: Coords2d) -> f32 {
        let (row, col) = pos;
        let coords = TileMatrix::value_coords_in_loads(
            row,
            col,
            self.matrix,
            comptime!(&self.values),
            comptime!(self.dimensions),
            comptime!(&self.load),
        );
        self.scale_at(&coords)
    }

    /// [`scales_at_pos`](Self::scales_at_pos) on a scaled factor.
    fn scaled_scales_at_pos(&self, pos: Coords2d, #[comptime] count: usize) -> Array<f32> {
        if count == 1 {
            single_scale_array(self.scaled_factor_at_pos(pos))
        } else {
            self.multi_scales_at_pos(pos, count)
        }
    }

    /// [`scales_at_pos`](Self::scales_at_pos) for `count > 1` on a scaled factor.
    fn multi_scales_at_pos(&self, pos: Coords2d, #[comptime] count: usize) -> Array<f32> {
        let packed = self.per_line.innermost_packed_scale_field(
            comptime!(self.values.clone()),
            comptime!(self.dimensions.col_split),
            count,
        );
        if comptime!(packed.is_some()) {
            self.packed_word_scales_at_pos(
                pos,
                count,
                comptime!(packed.expect("packed field should exist when checked")),
            )
        } else {
            self.fallback_scales_at_pos(pos, count)
        }
    }

    /// Read `count` scales from one packed `u32` word of the innermost scale tile.
    fn packed_word_scales_at_pos(
        &self,
        pos: Coords2d,
        #[comptime] count: usize,
        #[comptime] field: Field,
    ) -> Array<f32> {
        let (row, col) = pos;
        let inner = self.per_line.innermost_scale();
        let overhangs = inner.overhangs();
        let scale_guard = comptime!(guard_for_overhang(overhangs));
        let col0 = col.times(comptime!(self.vector_size as u32));
        let coords0 = TileMatrix::value_coords(
            row,
            col0,
            self.matrix,
            comptime!(&self.values),
            comptime!(self.dimensions),
            1usize,
        );
        let own0 = inner.scale_coords(&coords0, comptime!(&self.values));
        let word = inner.scale_word_at(&own0, scale_guard);
        let facts = decode_facts();
        let fast_e4m3_pair = comptime!(
            count == 2
                && field.fp8() == Some(Fp8Format::E4M3)
                && facts.e4m3_conversion == ConversionSupport::Native
        );
        if fast_e4m3_pair {
            self.decode_e4m3_pair_scales(&inner, &own0, word)
        } else {
            self.decode_word_scales(&inner, row, col0, word, count)
        }
    }

    /// Convert two adjacent `e4m3` scales from one `u32` word in a single packed conversion and
    /// multiply by `once`.
    fn decode_e4m3_pair_scales(&self, inner: &Tile, own0: &Coords<u32>, word: u32) -> Array<f32> {
        let pair_f16 = decode_e4m3_pair_from_word(inner, own0, word);
        let scaled =
            Vector::<f32, Const<2>>::cast_from(pair_f16) * Vector::<f32, Const<2>>::new(self.once);
        let mut out = Array::<f32>::new(2usize);
        out[0usize] = scaled.extract(0usize);
        out[1usize] = scaled.extract(1usize);
        out
    }

    /// Decode `count` scales from one already-loaded `u32` word and multiply by `once`.
    fn decode_word_scales(
        &self,
        inner: &Tile,
        row: u32,
        col0: u32,
        word: u32,
        #[comptime] count: usize,
    ) -> Array<f32> {
        let block_len = comptime!(self.vector_size / count);
        let mut out = Array::<f32>::new(count);
        #[unroll]
        for b in 0..count {
            let coords_b = TileMatrix::value_coords(
                row,
                col0.plus(comptime!((b * block_len) as u32)),
                self.matrix,
                comptime!(&self.values),
                comptime!(self.dimensions),
                1usize,
            );
            let own_b = inner.scale_coords(&coords_b, comptime!(&self.values));
            out[b] = inner.scale_in_word::<f32>(word, &own_b) * self.once;
        }
        out
    }

    /// Fallback multi-scale read when scales are not packed contiguously in one word.
    fn fallback_scales_at_pos(&self, pos: Coords2d, #[comptime] count: usize) -> Array<f32> {
        let (row, col) = pos;
        let col0 = col.times(comptime!(self.vector_size as u32));
        let block_len = comptime!(self.vector_size / count);
        let mut out = Array::<f32>::new(count);
        #[unroll]
        for b in 0..count {
            let coords_b = TileMatrix::value_coords(
                row,
                col0.plus(comptime!((b * block_len) as u32)),
                self.matrix,
                comptime!(&self.values),
                comptime!(self.dimensions),
                1usize,
            );
            out[b] = self.scale_at(&coords_b);
        }
        out
    }

    /// The scale covering the line at `coords` (`per_line` at the line times `once`).
    fn scale_at(&self, coords: &Coords<u32>) -> f32 {
        let overhangs = self.per_line.overhangs();
        let guard = comptime!(guard_for_overhang(overhangs));
        let scale = self
            .per_line
            .at_coords(coords, comptime!(self.values.clone()), guard);
        scale * self.once
    }

    /// Multiply `value` by `scale` in registers.
    fn scale_value<E: Numeric, V: Size>(&self, value: Vector<E, V>, scale: f32) -> Vector<E, V> {
        // A placed value's lift is already in `once` ([`Tile::reader`]), so the decoder adds
        // none: its values are taken as they are served.
        Decoder::new(comptime!(Packing::Plain), comptime!(DecodeSite::Registers))
            .scaled::<E, E, V>(value, scale)
    }

    /// [`apply_at`](Self::apply_at) of a scaled factor.
    fn scaled_at<E: Numeric, V: Size>(
        &self,
        value: Vector<E, V>,
        coords: &Coords<u32>,
    ) -> Vector<E, V> {
        self.scale_value::<E, V>(value, self.scale_at(coords))
    }
}

/// An array of `count` unit scales for an unscaled [`FactorReader`].
#[cube]
fn unscaled_array(#[comptime] count: usize) -> Array<f32> {
    let mut out = Array::<f32>::new(count);
    #[unroll]
    for b in 0..count {
        out[b] = 1.0f32.runtime();
    }
    out
}

/// A one-element scale array holding `scale`.
#[cube]
fn single_scale_array(scale: f32) -> Array<f32> {
    let mut out = Array::<f32>::new(1usize);
    out[0usize] = scale;
    out
}

impl CubeType for Factor {
    type ExpandType = FactorExpand;
}
impl IntoExpand for FactorExpand {
    type Expand = Self;
    fn into_expand(self, _: &Scope) -> Self {
        self
    }
}
impl ExpandTypeClone for FactorExpand {
    fn clone_unchecked(&self) -> Self {
        self.clone()
    }
}
impl PlaceExpand for FactorExpand {
    fn create_mut_place(self, _: &Scope) -> Self {
        self
    }
    fn read_place(self, _: &Scope) -> Self {
        self
    }
}
impl CubeDebug for FactorExpand {}
impl AsRefExpand for FactorExpand {
    fn __expand_ref_method(&self, _: &Scope) -> &Self {
        self
    }
}
impl AsMutExpand for FactorExpand {
    fn __expand_ref_mut_method(&mut self, _: &Scope) -> &mut Self {
        self
    }
}

/// The 8-bit float format `scale` is stored in, packed as fields in words or read alone as its
/// element alike: `None` where it is no 8-bit float, or held as whole words a block-scaled
/// instruction reads.
fn fp8_format(scope: &Scope, scale: &TileExpand) -> Option<Fp8Format> {
    match scale.clone().__expand_packing_method(scope) {
        Packing::Packed { field } => field.fp8(),
        Packing::Plain => match scale.element() {
            ElemType::Float(kind) => Field::of_float(kind).fp8(),
            _ => None,
        },
        Packing::Words { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::projection::PhysicalAxisMap;
    use crate::layout::projection::runtime_map::RuntimeMap;
    use crate::test_scope::test_scope;
    use crate::tile::kind::memory::base::Memory;

    const M: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);
    const KB: Dimension = Dimension(2);

    /// A factor whose innermost scale is a memory tile carrying `projection` and `residues`.
    fn memory_factor(scope: &Scope, projection: Projection, residues: Vec<usize>) -> FactorExpand {
        let mut tile = Tile::__expand_shared::<u32>(
            scope,
            Space::new(&[(M, 16), (KB, 4)]),
            StageStorage::STRIDED,
        );
        let TileKindExpand::Memory(mem) = tile.kind_mut() else {
            unreachable!("Tile::shared builds a Memory tile");
        };
        let mut map = RuntimeMap::__expand_integral(scope, projection.physical_rank());
        map.residues = Coords::<u32>::__expand_constant(scope, residues);
        *mem = Memory::__expand_new(
            scope,
            mem.__expand_address_method(scope),
            mem.__expand_store_method(scope).clone(),
            mem.__expand_layout_method(scope).clone(),
            mem.__expand_window_method(scope).clone(),
            projection,
            map,
            mem.__expand_offsets_method(scope).clone(),
            mem.__expand_access_method(scope),
            mem.__expand_split_share_method(scope),
            mem.__expand_source_window_method(scope).clone(),
        );
        FactorExpand::of(&tile)
    }

    #[test]
    fn word_residue_picks_contraction_axis_and_ignores_outer_divisors() {
        let scope = test_scope();
        let projection = Projection::new(
            &[M, KB],
            &[
                PhysicalAxisMap::of(M).over(2),
                PhysicalAxisMap::of(KB).over(4),
            ],
        );
        let factor = memory_factor(&scope, projection, vec![1, 3]);
        assert_eq!(
            factor.innermost_invalid_word_divisor(&scope, &[KB], 4, 32),
            None
        );
        let residue = factor.innermost_word_residue(&scope, &[KB], 4, 32);
        assert_eq!(residue.expand.as_const().map(|c| c.as_u32()), Some(3));
    }

    #[test]
    fn word_residue_supports_value_indexed_contraction_divisor() {
        let scope = test_scope();
        let projection = Projection::new(
            &[M, K],
            &[PhysicalAxisMap::of(M), PhysicalAxisMap::of(K).over(4 * 32)],
        );
        let factor = memory_factor(&scope, projection, vec![0, 64]);
        assert_eq!(
            factor.innermost_invalid_word_divisor(&scope, &[K], 4, 32),
            None
        );
        let residue = factor.innermost_word_residue(&scope, &[K], 4, 32);
        assert_eq!(residue.expand.as_const().map(|c| c.as_u32()), Some(2));
    }

    #[test]
    fn word_residue_is_zero_when_unscaled_non_memory_or_undivided() {
        let scope = test_scope();

        let empty = FactorExpand::default();
        assert_eq!(
            empty
                .innermost_word_residue(&scope, &[KB], 4, 32)
                .expand
                .as_const()
                .map(|c| c.as_u32()),
            Some(0)
        );

        let procedural = FactorExpand::of(&Procedural::__expand_constant_tile::<f32>(&scope, 2.0));
        assert_eq!(
            procedural
                .innermost_word_residue(&scope, &[KB], 4, 32)
                .expand
                .as_const()
                .map(|c| c.as_u32()),
            Some(0)
        );

        let undivided = memory_factor(&scope, Projection::direct(&[M, KB]), vec![0, 0]);
        assert_eq!(
            undivided.innermost_invalid_word_divisor(&scope, &[KB], 4, 32),
            None
        );
        assert_eq!(
            undivided
                .innermost_word_residue(&scope, &[KB], 4, 32)
                .expand
                .as_const()
                .map(|c| c.as_u32()),
            Some(0)
        );
    }

    #[test]
    #[should_panic(expected = "Factor::word_residue_modulo: expected static divisor 4 or 128")]
    fn word_residue_panics_on_mismatched_contraction_divisor() {
        let scope = test_scope();
        let projection = Projection::new(
            &[M, KB],
            &[PhysicalAxisMap::of(M), PhysicalAxisMap::of(KB).over(2)],
        );
        let factor = memory_factor(&scope, projection, vec![0, 1]);
        assert_eq!(
            factor.innermost_invalid_word_divisor(&scope, &[KB], 4, 32),
            Some((1, Divisor::Static(2)))
        );
        let _ = factor.innermost_word_residue(&scope, &[KB], 4, 32);
    }

    #[test]
    #[should_panic(expected = "Factor::word_residue_modulo: expected static divisor 4 or 128")]
    fn word_residue_panics_on_dynamic_contraction_divisor() {
        let scope = test_scope();
        let projection = Projection::new(
            &[M, KB],
            &[
                PhysicalAxisMap::of(M),
                PhysicalAxisMap::of(KB).over(Divisor::Dynamic { min: 4 }),
            ],
        );
        let factor = memory_factor(&scope, projection, vec![0, 1]);
        assert_eq!(
            factor.innermost_invalid_word_divisor(&scope, &[KB], 4, 32),
            Some((1, Divisor::Dynamic { min: 4 }))
        );
        let _ = factor.innermost_word_residue(&scope, &[KB], 4, 32);
    }
}
