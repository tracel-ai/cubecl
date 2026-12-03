//! The tiles a tile's stored values are multiplied by ([`Tile::mul`](crate::Tile::mul)): the right
//! sides of its pairs, each windowed with the values and read where they are, never applied by the
//! tile itself. `((c, g), t)` is `c` under `[g, t]`, and `(c, (g, t))` is `c` under `[g]`, `g`
//! itself under `[t]`.

use cubecl::frontend::{
    AsMutExpand, AsRefExpand, CubeDebug, ExpandTypeClone, IntoExpand, PlaceExpand,
};
use cubecl::ir::{ExpandValue, FloatKind, Scope, types::Fp8Format};
use cubecl::prelude::*;
use cubecl::quant::scheme::{QuantValue, ScaleDtype};
use cubecl_std::tensor::layout::{Coords2d, CoordsDyn};

use crate::stage::pipeline::payload::base::{StageOperand, StageRequest, StageSpec, stage_one};
use crate::*;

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
    /// The element a stage holds the values in once its fill decodes them under these scales,
    /// where the reader stated it ([`Tile::decoded_into`](crate::Tile::decoded_into)).
    decoded_into: Option<ElemType>,
    /// Whether these are a stage's, whose fill leaves part of the scales of the values it decodes
    /// to the sum the stage is contracted into ([`ScaleSplit`]).
    owes_sum: bool,
    /// Whether these are a sum's, opened taking the part of its operands' scales their splits
    /// leave it ([`Tile::with_operand_scales`](crate::Tile::with_operand_scales)).
    takes_operand_splits: bool,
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

    /// The element a stage holds the values in once its fill decodes them, where the reader
    /// stated it ([`Tile::decoded_into`](crate::Tile::decoded_into)).
    pub fn decoded_element(&self) -> Option<ElemType> {
        self.decoded_into
    }

    /// This factor, a stage's whose fill leaves part of its values' scales to the sum.
    pub fn owing_sum(self) -> Self {
        FactorExpand {
            owes_sum: true,
            ..self
        }
    }

    /// Whether a stage's fill leaves part of its values' scales to the sum ([`owing_sum`](Self::owing_sum)).
    pub fn owes_sum(&self) -> bool {
        self.owes_sum
    }

    /// This factor, a sum's that takes its operands' sum-side scales.
    pub fn taking_operand_splits(self) -> Self {
        FactorExpand {
            takes_operand_splits: true,
            ..self
        }
    }

    /// Whether a sum takes its operands' sum-side scales
    /// ([`taking_operand_splits`](Self::taking_operand_splits)).
    pub fn takes_operand_splits(&self) -> bool {
        self.takes_operand_splits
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
        self.leaves()
            .map(|scale| scale.with_factor(FactorExpand::default()))
            .collect()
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

    /// [`Factor::coarse`] as the kernel expands.
    pub fn coarse(&self, scope: &Scope) -> NativeExpand<f32> {
        let mut scaled: NativeExpand<f32> =
            ExpandValue::constant(1u64.into(), f32::elem_type(scope)).into();
        for scale in self.leaves().skip(1) {
            let one = scale_at_origin(scope, scale);
            scaled = MulExpand::__expand_mul_method(scaled, scope, one);
        }
        scaled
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
    /// fragment-loads them; every coarser level as it is, unstaged, each one value over the
    /// operand read at the origin, which the sum opened over the stage takes
    /// ([`SumShare::OpenedInnermost`](crate::SumShare)).
    pub fn staged(&self, scope: &Scope, spec: &StageSpec) -> FactorExpand {
        let spec = StageSpec {
            request: StageRequest {
                storage: StageStorage::STRIDED,
                width: None,
                contracted: None,
                decoded: spec.request.decoded,
            },
            ..spec.clone()
        };
        let staged = stage_one::expand(scope, &self.beside(), spec);
        FactorExpand {
            scales: core::iter::once(staged).chain(self.coarser()).collect(),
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

    /// Each scale a value is read under, the innermost first, as a [`ScaleSplit`] reads it.
    pub fn scale_levels(&self, scope: &Scope) -> Vec<ScaleLevel> {
        self.leaves()
            .map(|scale| ScaleLevel {
                whole: !addresses_any(scope, scale),
                words: word_field(scope, scale).is_some(),
                dtype: scale_dtype(scope, scale),
            })
            .collect()
    }

    /// These scales as `split` deals them: the levels the decode of the values keeps, which
    /// keep this factor's marks, and the levels the sum takes. Each level is read alone, under
    /// none of the scales it carried, which are levels of their own.
    pub fn split_by(&self, scope: &Scope, split: &ScaleSplit) -> (FactorExpand, FactorExpand) {
        let levels = self.scale_levels(scope);
        let (kept, taken): (Vec<_>, Vec<_>) = self
            .leaves()
            .zip(&levels)
            .enumerate()
            .partition(|(index, (_, level))| split.keeps(*index, level));
        let alone = |levels: Vec<(usize, (&TileExpand, &ScaleLevel))>| {
            levels
                .into_iter()
                .map(|(_, (scale, _))| scale.with_factor(FactorExpand::default()))
                .collect()
        };
        (
            FactorExpand {
                scales: alone(kept),
                ..self.clone()
            },
            FactorExpand {
                scales: alone(taken),
                ..FactorExpand::default()
            },
        )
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

    /// Every level outside the innermost, each read alone, the innermost first.
    fn coarser(&self) -> impl Iterator<Item = TileExpand> + '_ {
        self.leaves()
            .skip(1)
            .map(|scale| scale.with_factor(FactorExpand::default()))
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
        let mut product: NativeExpand<f32> =
            ExpandValue::constant(1u64.into(), f32::elem_type(scope)).into();
        for scale in self.leaves() {
            assert!(
                !addresses_any(scope, scale),
                "Factor::whole: a scale that varies across the output is applied where the output \
                 is written through memory, not on the sum's fragments"
            );
            let one = scale_at_origin(scope, scale);
            product = MulExpand::__expand_mul_method(product, scope, one);
        }
        product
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

/// The dtype `scale` is stored as, where it is one a scheme names: an `e4m3` scale is a `ue4m3`
/// one, its sign bit clear.
fn scale_dtype(scope: &Scope, scale: &TileExpand) -> Option<ScaleDtype> {
    match fp8_format(scope, scale) {
        Some(Fp8Format::E4M3) => return Some(ScaleDtype::UE4M3),
        Some(Fp8Format::UE8M0) => return Some(ScaleDtype::UE8M0),
        Some(Fp8Format::E5M2) => return None,
        None => {}
    }
    match (scale.__expand_packing_method(scope), scale.element()) {
        (Packing::Plain, ElemType::Float(FloatKind::F32)) => Some(ScaleDtype::F32),
        (Packing::Plain, ElemType::Float(FloatKind::F16)) => Some(ScaleDtype::F16),
        (Packing::Plain, ElemType::Float(FloatKind::BF16)) => Some(ScaleDtype::BF16),
        _ => None,
    }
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

/// A factor as a leaf reads it: the innermost level per line, coarser levels as one value.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct FactorReader {
    /// The innermost level, or nothing at all.
    pub inner: Factor,
    /// Every coarser level, already met.
    pub coarse: f32,
    /// The values' space, which a line's `(row, col)` resolves to a coordinate through.
    #[cube(comptime)]
    pub values: Space,
    #[cube(comptime)]
    pub dimensions: MatrixDimensions,
    #[cube(comptime)]
    pub vector_size: usize,
    /// Whether there is a scale at all.
    #[cube(comptime)]
    pub scaled: bool,
    /// How the values' decoder multiplies the scales in, and the lift their codes are read short
    /// of ([`DecodePlan`]).
    #[cube(comptime)]
    pub plan: DecodePlan,
    /// Which batch matrix the lines are read from.
    pub matrix: usize,
}

#[cube]
impl FactorReader {
    /// `value`, the line at `pos` of the values' matrix, under the scale covering it.
    pub fn apply<E: Numeric, V: Size>(&self, value: Vector<E, V>, pos: Coords2d) -> Vector<E, V> {
        if comptime!(self.scaled) {
            self.scaled_at_pos::<E, V>(value, pos)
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
    /// [`apply`](Self::apply) of a scaled factor.
    fn scaled_at_pos<E: Numeric, V: Size>(
        &self,
        value: Vector<E, V>,
        pos: Coords2d,
    ) -> Vector<E, V> {
        let (row, col) = pos;
        let coords = TileMatrix::value_coords(
            row,
            col,
            self.matrix,
            comptime!(&self.values),
            comptime!(self.dimensions),
            comptime!(self.vector_size),
        );
        self.apply_at::<E, V>(value, &coords)
    }

    /// [`apply_at`](Self::apply_at) of a scaled factor.
    fn scaled_at<E: Numeric, V: Size>(
        &self,
        value: Vector<E, V>,
        coords: &Coords<u32>,
    ) -> Vector<E, V> {
        let scale = self.inner.at_coords(
            coords,
            comptime!(self.values.clone()),
            comptime!(Guard::Checked),
        );
        // As the plan multiplies it in: in `E` where every product is exact there, in `f32`
        // rounded to `E` once elsewhere, with the part of the lift the sum does not carry.
        Decoder::new(comptime!(self.plan)).scaled::<E, E, V>(value, scale * self.coarse)
    }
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
    use cubecl::frontend::IntoExpand;
    use cubecl::ir::{ConstantValue, Scope};

    use super::*;
    use crate::test_scope::test_scope;

    const ROW: Dimension = Dimension(0);
    const COL: Dimension = Dimension(1);

    fn sum() -> Space {
        Space::new(&[(ROW, 4), (COL, 8)])
    }

    /// A sum over [`sum`] carrying the lift tile `2^7` a split leaves it, outside `inner` where
    /// one is given.
    fn lifted_sum(scope: &Scope, inner: Option<&[(Dimension, usize)]>) -> TileExpand {
        let mut values = Tile::__expand_shared::<f32>(scope, sum(), StageStorage::STRIDED);
        if let Some(inner) = inner {
            let scale =
                Tile::__expand_shared::<f32>(scope, Space::new(inner), StageStorage::STRIDED);
            values = values.__expand_mul_method(scope, &scale);
        }
        let lift = Procedural::__expand_power_of_two_tile(scope, 7);
        values.__expand_mul_method(scope, &lift)
    }

    /// `whole` multiplies from one, which the expansion does not fold: it reads the lift
    /// without refusing it.
    #[test]
    fn whole_reads_a_procedural_scale() {
        let scope = test_scope();
        let factor = lifted_sum(&scope, None).carried_scales().clone();

        factor.product_of_wholes(&scope);
    }

    #[test]
    fn at_coords_reads_a_procedural_scale_as_its_value() {
        let scope = test_scope();
        let factor = lifted_sum(&scope, None).carried_scales().clone();
        let mut coords = Coords::<u32>::__expand_new(&scope);
        coords.__expand_push_method(&scope, 1u32.into_expand(&scope));
        coords.__expand_push_method(&scope, 2u32.into_expand(&scope));

        let value = factor.product_at(&scope, &coords, &sum(), Guard::Checked);

        assert_eq!(value.expand.as_const(), Some(ConstantValue::Float(128.0)));
    }

    /// `coarse` multiplies from one, which the expansion does not fold: it reads the lift
    /// outside the innermost scale without refusing it.
    #[test]
    fn coarse_reads_a_procedural_outer_scale() {
        let scope = test_scope();
        let factor = lifted_sum(&scope, Some(&[(COL, 8)]))
            .carried_scales()
            .clone();

        factor.coarse(&scope);
    }
}
