//! The tiles a tile's stored values are multiplied by ([`Tile::mul`](crate::Tile::mul)): the right
//! sides of its pairs, each windowed with the values and read where they are, never applied by the
//! tile itself. `((c, g), t)` is `c` under `[g, t]`, and `(c, (g, t))` is `c` under `[g]`, `g`
//! itself under `[t]`.

use cubecl::frontend::{
    AsMutExpand, AsRefExpand, CubeDebug, ExpandTypeClone, IntoExpand, PlaceExpand,
};
use cubecl::ir::{ExpandValue, Scope, types::Fp8Format};
use cubecl::prelude::*;
use cubecl::quant::scheme::QuantValue;
use cubecl::unexpanded;
use cubecl_std::tensor::layout::{Coords2d, CoordsDyn};

use crate::stage::pipeline::payload::base::{StageOperand, StageSpec, stage_one};
use crate::*;

/// The tiles a tile's stored values are multiplied by, in the order they were
/// ([`Tile::mul`](crate::Tile::mul)), each a tile of its own.
#[derive(Clone)]
pub struct Factor;

#[derive(Clone, Default)]
pub struct FactorExpand {
    /// The right side of each pair, the innermost first.
    scales: Vec<TileExpand>,
    /// Whether a stage keeps these scales beside the values though they are not words of block
    /// scales ([`Tile::scales_kept_beside`](crate::Tile::scales_kept_beside)).
    kept_beside: bool,
    /// The element a stage holds the values in once its fill decodes them under these scales,
    /// where the reader stated it ([`Tile::decoded_into`](crate::Tile::decoded_into)).
    decoded_into: Option<ElemType>,
}

impl Factor {
    /// No scale: what every operand carries until [`Tile::mul`](crate::Tile::mul).
    pub fn none() -> Factor {
        unexpanded!()
    }

    /// This factor windowed to `step`, as the values it rides are.
    pub fn at(&self, _step: &Step) -> Factor {
        unexpanded!()
    }

    /// This factor with every scale that spans `dimension` one wide at `coord` along it, as the
    /// values it rides are ([`Tile::placed_at`](crate::Tile::placed_at)).
    #[allow(dead_code)] // Reached through its expand, from [`Tile::indexed_at`](crate::Tile::indexed_at).
    pub fn placed_at(&self, _dimension: Dimension, _coord: u32) -> Factor {
        unexpanded!()
    }

    /// This factor with every scale that spans `dimension` reading the run `[from, until)` along
    /// it, as the values it rides are ([`Tile::run_within`](crate::Tile::run_within)).
    #[allow(dead_code)] // Reached through its expand, from [`Tile::indexed_at`](crate::Tile::indexed_at).
    pub fn run_within(&self, _dimension: Dimension, _from: u32, _until: u32) -> Factor {
        unexpanded!()
    }

    /// Whether the innermost scales vary along `dimension`, so a run along it spans scales.
    pub fn varies_along(&self, _dimension: Dimension) -> bool {
        unexpanded!()
    }

    /// Values one innermost scale covers along the dims of `space` from position `from` in: the
    /// extents of the innermost of them the scales do not vary along, up to the first they do. A
    /// block-split `k` stated as its blocks and the position inside one gives the block, or the
    /// part of one a window holds.
    pub fn values_a_scale(&self, _space: Space, _from: usize) -> comptime_type!(usize) {
        unexpanded!()
    }

    /// The scale covering the value at `coords`: the product of every scale, each scale read
    /// under `guard`. [`Guard::Proved`] where the reader proved the value's read in bounds, which
    /// puts the scales covering it in bounds.
    pub fn at_coords(&self, _coords: &Coords<u32>, _values: Space, _guard: Guard) -> f32 {
        unexpanded!()
    }

    /// The one scale every value shares: the product of scales none of which varies along any
    /// dimension, `1` where there are none.
    ///
    /// Expansion panics on a scale that varies along a dimension.
    pub fn whole(&self) -> f32 {
        unexpanded!()
    }

    /// These scales, read for the cells of a sum over `sum` whose rows and columns lie along
    /// `dimensions`.
    pub fn of_cells(&self, _sum: Space, _dimensions: MatrixDimensions) -> CellScales {
        unexpanded!()
    }

    /// Whether these values carry a scale at all.
    pub fn scaled(&self) -> comptime_type!(bool) {
        unexpanded!()
    }

    /// Whether the innermost scales are [words](FactorExpand::holds_words) of block scales.
    pub fn holds_words(&self) -> comptime_type!(bool) {
        unexpanded!()
    }

    /// The field of the innermost scales' [words](Packing::Words): what one scale of a word is.
    /// `None` where they are no words.
    pub fn word_field(&self) -> comptime_type!(Option<Field>) {
        unexpanded!()
    }

    /// The innermost scale tile, without the scale it carries in turn: the block scales an
    /// encoding copy writes ([`Tile::quantize_from`](crate::Tile::quantize_from)).
    pub fn innermost_scale(&self) -> Tile {
        unexpanded!()
    }

    /// Every scale outside the innermost, multiplied into one value read at the region's origin.
    pub fn coarse(&self) -> f32 {
        unexpanded!()
    }

    /// How many scales a value is under.
    pub fn depth(&self) -> comptime_type!(usize) {
        unexpanded!()
    }

    /// The 8-bit float format of the innermost scales, packed as fields in words or read alone as
    /// their element alike: `None` where they are no 8-bit float, or held as whole words a
    /// block-scaled instruction reads.
    pub fn inner_fp8(&self) -> comptime_type!(Option<Fp8Format>) {
        unexpanded!()
    }

    /// Whether all the values of `load`, one of a tile over `values`, are under one scale.
    pub fn broadcasts_over(&self, _load: &VectorTile, _values: Space) -> comptime_type!(bool) {
        unexpanded!()
    }

    /// Whether a register fetch can hold these scales as they are stored, for a decode to read
    /// later ([`Tile::fetch_decoded_from`](crate::Tile::fetch_decoded_from)): the innermost in
    /// memory, packed as fields of words or stored plain in at most a byte, held one to a word;
    /// and every scale outside it one value across the whole tile, which
    /// [`coarse`](Factor::coarse) reads once.
    pub fn fetches_as_stored(&self) -> comptime_type!(bool) {
        unexpanded!()
    }

    /// The innermost scales' word at the value at `coords`, read as it is stored.
    pub fn word_at(&self, _coords: &Coords<u32>, _values: Space) -> u32 {
        unexpanded!()
    }

    /// The innermost scales' load holding the scale covering the value at `coords` written as
    /// `scales`, the mirror of [`at_coords`](Factor::at_coords): stored plain, or packed as their
    /// field, as many to a word as it holds (`ue8m0` and `ue4m3` four, `f16` and `bf16` two,
    /// `f32` one). A word is written whole, so `scales` is its every scale.
    #[allow(dead_code)] // Reached through its expand, from [`Tile::quantize_from`](crate::Tile::quantize_from).
    pub fn write_at<N: Size>(
        &self,
        _coords: &Coords<u32>,
        _values: Space,
        _scales: Vector<f32, N>,
    ) {
        unexpanded!()
    }

    /// The innermost scales calibrated from `src`, the float values they scale, as burn's
    /// `quantize_dynamic` calibrates them for values written as `value`: each block's largest
    /// magnitude over the format's, relative to `coarse`, every scale outside the innermost, where
    /// there is one. The units that fill the scales take their blocks in turn: lanes a block each,
    /// meeting through the plane where a word packs several; otherwise a unit a word at a time
    /// ([`Tile::quantize_from`](crate::Tile::quantize_from)).
    #[allow(dead_code)] // Reached through its expand, from [`Tile::quantize_from`](crate::Tile::quantize_from).
    #[allow(clippy::extra_unused_type_parameters)] // `F` is the source's float, which the expand reads.
    pub fn calibrate_from<F: Float>(&self, _src: &Tile, _coarse: f32, _value: QuantValue) {
        unexpanded!()
    }

    pub fn __expand_none(_scope: &Scope) -> FactorExpand {
        FactorExpand::default()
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

    /// Whether these values carry a scale at all.
    pub fn scaled(&self) -> bool {
        self.depth() > 0
    }

    /// How many scales a value is under.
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

    /// Every scale outside the innermost, multiplied into one value read at the region's origin.
    pub fn coarse(&self, scope: &Scope) -> NativeExpand<f32> {
        let mut scaled: NativeExpand<f32> =
            ExpandValue::constant(1u64.into(), f32::elem_type(scope)).into();
        for scale in self.leaves().skip(1) {
            let origin = origin_of(scope, &scale.placement().space);
            let one = scale_for(
                scope,
                scale,
                &origin,
                &scale.placement().space,
                Guard::Checked,
            );
            scaled = MulExpand::__expand_mul_method(scaled, scope, one);
        }
        scaled
    }

    pub fn __expand_at_method(&self, scope: &Scope, step: &StepExpand) -> FactorExpand {
        // What a scale is itself under is windowed with it, by its `at_step`.
        self.mapped(|scale| scale.clone().__expand_at_step_method(scope, step))
    }

    pub fn __expand_placed_at_method(
        &self,
        scope: &Scope,
        dimension: Dimension,
        coord: NativeExpand<u32>,
    ) -> FactorExpand {
        self.spanning(dimension, &|scale| {
            scale.__expand_placed_at_method(scope, dimension, coord)
        })
    }

    pub fn __expand_run_within_method(
        &self,
        scope: &Scope,
        dimension: Dimension,
        from: NativeExpand<u32>,
        until: NativeExpand<u32>,
    ) -> FactorExpand {
        self.spanning(dimension, &|scale| {
            scale.__expand_run_within_method(scope, dimension, from, until)
        })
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

    pub fn __expand_at_coords_method(
        &self,
        scope: &Scope,
        coords: &CoordsExpand<u32>,
        values: Space,
        guard: Guard,
    ) -> NativeExpand<f32> {
        let mut product: Option<NativeExpand<f32>> = None;
        for scale in self.leaves() {
            assert!(
                !holds_words(scope, scale),
                "Factor: these scales are words of block scales, which only the block-scaled \
                 instruction reads whole; widened one at a time they mean nothing"
            );
            let one = scale_for(scope, scale, coords, &values, guard);
            product = Some(match product {
                None => one,
                Some(product) => MulExpand::__expand_mul_method(product, scope, one),
            });
        }
        product.unwrap_or_else(|| ExpandValue::constant(1u64.into(), f32::elem_type(scope)).into())
    }

    pub fn __expand_whole_method(&self, scope: &Scope) -> NativeExpand<f32> {
        let mut product: NativeExpand<f32> =
            ExpandValue::constant(1u64.into(), f32::elem_type(scope)).into();
        for scale in self.leaves() {
            let projection = scale.clone().__expand_projection_method(scope);
            assert!(
                scale
                    .placement()
                    .space
                    .dimensions()
                    .all(|dimension| !projection.addresses(dimension)),
                "Factor::whole: a scale that varies across the output is applied where the output \
                 is written through memory, not on the sum's fragments"
            );
            let origin = origin_of(scope, &scale.placement().space);
            let one = scale_for(
                scope,
                scale,
                &origin,
                &scale.placement().space,
                Guard::Checked,
            );
            product = MulExpand::__expand_mul_method(product, scope, one);
        }
        product
    }

    pub fn __expand_of_cells_method(
        &self,
        scope: &Scope,
        sum: Space,
        dimensions: MatrixDimensions,
    ) -> CellScalesExpand {
        CellScalesExpand::new(scope, self, sum, dimensions)
    }

    pub fn __expand_innermost_scale_method(&self, _scope: &Scope) -> TileExpand {
        self.innermost_tile()
            .expect("Tile::quantize_from: the values are written under the block scales they carry")
    }

    pub fn __expand_coarse_method(&self, scope: &Scope) -> NativeExpand<f32> {
        self.coarse(scope)
    }

    pub fn __expand_depth_method(&self, _scope: &Scope) -> usize {
        self.depth()
    }

    pub fn __expand_fetches_as_stored_method(&self, scope: &Scope) -> bool {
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
        let coarse_is_whole = self.leaves().skip(1).all(|scale| {
            let projection = scale.clone().__expand_projection_method(scope);
            !scale
                .placement()
                .space
                .dimensions()
                .any(|dimension| projection.addresses(dimension))
        });
        in_memory && held_in_a_word && coarse_is_whole
    }

    pub fn __expand_inner_fp8_method(&self, scope: &Scope) -> Option<Fp8Format> {
        fp8_format(scope, self.leaves().next()?)
    }

    pub fn __expand_broadcasts_over_method(
        &self,
        scope: &Scope,
        load: &VectorTile,
        values: Space,
    ) -> bool {
        self.leaves().all(|scale| {
            values.dimensions().all(|dimension| {
                !scale.varies_along(scope, dimension) || load.extent_along(dimension) == 1
            })
        })
    }

    pub fn __expand_scaled_method(&self, _scope: &Scope) -> bool {
        self.scaled()
    }

    pub fn __expand_word_field_method(&self, scope: &Scope) -> Option<Field> {
        self.leaves()
            .next()
            .and_then(|scale| word_field(scope, scale))
    }

    pub fn __expand_holds_words_method(&self, scope: &Scope) -> bool {
        self.leaves()
            .next()
            .is_some_and(|scale| holds_words(scope, scale))
    }

    /// Whether these scales are staged beside the values they scale rather than decoded into
    /// them, so the values under them are staged as they are stored: words of block scales, which
    /// only the block-scaled instruction reads, or scales a reader that decodes as it loads asked
    /// to keep there ([`Tile::scales_kept_beside`](crate::Tile::scales_kept_beside)).
    pub fn staged_beside(&self, scope: &Scope) -> bool {
        self.scaled() && (self.kept_beside || self.__expand_holds_words_method(scope))
    }

    /// This factor's stage as `spec` shapes the values': the scales staged beside them, laid out
    /// plain whatever the values' storage and contraction, since no instruction fragment-loads
    /// them.
    pub fn staged(&self, scope: &Scope, spec: &StageSpec) -> FactorExpand {
        let spec = StageSpec {
            storage: StageStorage::STRIDED,
            width: None,
            contracted: None,
            ..spec.clone()
        };
        FactorExpand {
            scales: vec![stage_one::expand(scope, self.beside(), spec)],
            ..self.clone()
        }
    }

    /// Fill this factor's stage from `src`, the factor it stages windowed as the values are.
    pub fn fill_from(&self, scope: &Scope, src: &FactorExpand, meeting: &MeetingExpand) {
        meeting.__expand_fill_method(scope, &mut self.beside().clone(), src.beside());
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
        self.beside().clone().__expand_free_stage_method(scope);
    }

    pub fn __expand_word_at_method(
        &self,
        scope: &Scope,
        coords: &CoordsExpand<u32>,
        values: Space,
    ) -> NativeExpand<u32> {
        let scale = self
            .leaves()
            .next()
            .filter(|scale| holds_words(scope, scale))
            .expect("Factor::word_at: the innermost scales are no words of block scales");
        scale
            .clone()
            .__expand_scale_for_method::<u32>(scope, coords, &values, Guard::Checked)
    }

    pub fn __expand_write_at_method<N: Size>(
        &self,
        scope: &Scope,
        coords: &CoordsExpand<u32>,
        values: Space,
        scales: NativeExpand<Vector<f32, N>>,
    ) {
        let mut scale = self
            .innermost_tile()
            .expect("Factor::write_at: these values carry no scale to write");
        scale.__expand_write_scales_for_method::<N>(scope, coords, &values, scales);
    }

    pub fn __expand_calibrate_from_method<F: Float>(
        &self,
        scope: &Scope,
        src: &TileExpand,
        coarse: NativeExpand<f32>,
        value: QuantValue,
    ) {
        let mut scale = self
            .innermost_tile()
            .expect("Factor::calibrate_from: these values carry no scale to calibrate");
        scale.__expand_calibrate_method::<F>(scope, src, coarse, value, self.depth() > 1);
    }
}

impl FactorExpand {
    pub fn __expand_values_a_scale_method(
        &self,
        scope: &Scope,
        space: Space,
        from: usize,
    ) -> usize {
        (from..space.rank())
            .rev()
            .take_while(|&p| !self.__expand_varies_along_method(scope, space.dimension_at(p)))
            .map(|p| space.extent_at(p))
            .product()
    }

    pub fn __expand_varies_along_method(&self, scope: &Scope, dimension: Dimension) -> bool {
        self.leaves().next().is_some_and(|scale| {
            scale
                .clone()
                .__expand_projection_method(scope)
                .addresses(dimension)
        })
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

    /// The scale tiles read for a value, each read alone: every scale before the ones it is
    /// itself under, the innermost first, but for those that are one everywhere
    /// ([`Procedural::one`]), which no read multiplies by.
    fn leaves(&self) -> Box<dyn Iterator<Item = &TileExpand> + '_> {
        Box::new(
            crate::nested::each_and_nested(&self.scales, |scale| scale.carried_scales().leaves())
                .filter(|scale| !scale.is_one()),
        )
    }

    /// The scale tile staged beside the values, which are under it alone.
    fn beside(&self) -> &TileExpand {
        let mut scales = self.leaves();
        let scale = scales
            .next()
            .expect("Factor: these values should carry a scale to stage beside them");
        assert!(
            scales.next().is_none(),
            "Factor: values under words of block scales carry no other scale, since the \
             block-scaled instruction that reads them holds one; take the coarser one out for the \
             sum (`Tile::factor`)"
        );
        scale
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
/// lays the instruction's registers, read such scales
/// ([`FactorExpand::__expand_word_at_method`]); widened one at a time they mean nothing. A packed
/// scale holds `u32` words too, of fields read one at a time as scales.
fn word_field(scope: &Scope, scale: &TileExpand) -> Option<Field> {
    match scale.__expand_packing_method(scope) {
        Packing::Words { field } => Some(field),
        Packing::Plain | Packing::Packed { .. } => None,
    }
}

/// Whether `scale` holds [words](word_field) rather than scales.
fn holds_words(scope: &Scope, scale: &TileExpand) -> bool {
    word_field(scope, scale).is_some()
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
        // Multiplied in `f32`, rounded to `E` once: a placed `e2m1` value is a lift short,
        // which the factor carries, and the lift times a scale is past a half's range where its
        // product with the value is not.
        let scaled =
            Vector::<f32, V>::cast_from(value) * Vector::<f32, V>::cast_from(scale * self.coarse);
        Vector::<E, V>::cast_from(scaled)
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
