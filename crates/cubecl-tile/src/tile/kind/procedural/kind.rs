use cubecl::frontend::IntoExpand;
use cubecl::ir::Scope;
use cubecl::prelude::{barrier::Barrier, *};
use cubecl::unexpanded;
use cubecl_std::tensor::{ViewOperations, ViewOperationsExpand, layout::CoordsDyn};

use crate::*;

use super::{ErasedRecipe, FactorReads, Identity, RecipeCoords, Separable, SeparableExpand};

/// Runtime state of a procedural source. `origin` tracks regions selected by `Tile::at`. Its
/// recipe computes at its own element; a read names the element it wants.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Procedural {
    origin: Coords<u32>,
    /// The source's static extent in the parent's coordinates; dynamic dimensions hold `u32::MAX`.
    bound: Coords<u32>,
    /// Whether any level can select a partial tile.
    #[cube(comptime)]
    bounds_check: bool,
    /// The statically overhanging dimensions.
    #[cube(comptime)]
    bounded_dimensions: Vec<Dimension>,
    /// Requested factor normalization, consumed by a separable contraction.
    #[cube(comptime)]
    normalization: Option<Normalization>,
    recipe: ErasedRecipe,
    #[cube(comptime)]
    space: Space,
}

impl Vectorized for Procedural {}

impl VectorizedExpand for ProceduralExpand {
    fn __expand_vector_size_method(&self, _scope: &Scope) -> VectorSize {
        1
    }
}

impl<T: Numeric, W: Size> ViewOperations<Vector<T, W>, CoordsDyn> for Procedural {}

impl<T: Numeric, W: Size> ViewOperationsExpand<Vector<T, W>, CoordsDyn> for ProceduralExpand {
    fn __expand_read_method(
        &self,
        scope: &Scope,
        pos: <CoordsDyn as CubeType>::ExpandType,
    ) -> NativeExpand<Vector<T, W>> {
        assert_eq!(
            W::__expand_value(scope),
            1,
            "Procedural: a procedural read is scalar; a vectorized read would broadcast \
             the first unit's value instead of ramping the innermost coordinate"
        );
        let value = self
            .clone()
            .__expand_read_at_method::<T>(scope, &pos, &self.space);
        Vector::<T, W>::__expand_cast_from(scope, value)
    }

    fn __expand_read_checked_method(
        &self,
        scope: &Scope,
        pos: <CoordsDyn as CubeType>::ExpandType,
    ) -> NativeExpand<Vector<T, W>> {
        let valid =
            <Self as ViewOperationsExpand<Vector<T, W>, CoordsDyn>>::__expand_is_in_bounds_method(
                self,
                scope,
                pos.clone(),
            );
        let value = self.__expand_read_method(scope, pos);
        let zero = Vector::<T, W>::__expand_cast_from(scope, 0.into());
        select::expand::<Vector<T, W>>(scope, valid, value, zero)
    }

    fn __expand_read_masked_method(
        &self,
        scope: &Scope,
        pos: <CoordsDyn as CubeType>::ExpandType,
        mask_value: NativeExpand<Vector<T, W>>,
    ) -> NativeExpand<Vector<T, W>> {
        let valid =
            <Self as ViewOperationsExpand<Vector<T, W>, CoordsDyn>>::__expand_is_in_bounds_method(
                self,
                scope,
                pos.clone(),
            );
        let value = self.__expand_read_method(scope, pos);
        select::expand::<Vector<T, W>>(scope, valid, value, mask_value)
    }

    fn __expand_read_unchecked_method(
        &self,
        scope: &Scope,
        pos: <CoordsDyn as CubeType>::ExpandType,
    ) -> NativeExpand<Vector<T, W>> {
        self.__expand_read_method(scope, pos)
    }

    fn __expand_as_linear_slice_method(
        &self,
        _scope: &Scope,
        _pos: <CoordsDyn as CubeType>::ExpandType,
        _end: <CoordsDyn as CubeType>::ExpandType,
    ) -> &SliceExpand<Vector<T, W>> {
        panic!("Procedural: procedural sources have no backing slice")
    }

    fn __expand_shape_method(&self, scope: &Scope) -> <CoordsDyn as CubeType>::ExpandType {
        CoordsDyn::__expand_new(scope)
    }

    fn __expand_is_in_bounds_method(
        &self,
        scope: &Scope,
        pos: <CoordsDyn as CubeType>::ExpandType,
    ) -> NativeExpand<bool> {
        let mut in_bounds: NativeExpand<bool> = true.into();
        for p in 0..comptime!(self.space.rank()) {
            let index = p.into_expand(scope);
            let origin = self.origin.__expand_at_method(scope, index);
            let bound = self.bound.__expand_at_method(scope, index);
            let pos = pos.clone();
            let coord = pos.__expand_index_method(scope, index);
            let absolute = origin.__expand_add_method(scope, *coord);
            let dimension_in_bounds = absolute.__expand_lt_method(scope, &bound);
            in_bounds = in_bounds.__expand_and_method(scope, dimension_in_bounds);
        }
        in_bounds
    }

    fn __expand_tensor_map_load_method(
        &self,
        _scope: &Scope,
        _barrier: &NativeExpand<Barrier>,
        _shared_memory: &mut SliceExpand<Vector<T, W>>,
        _pos: <CoordsDyn as CubeType>::ExpandType,
    ) {
        panic!("Procedural: procedural sources cannot issue TMA loads")
    }
}

#[cube]
impl Procedural {
    /// This source as a tile, placed alone.
    pub fn tile<T: Numeric>(self) -> Tile {
        let space = comptime!(self.space.clone());
        Tile::new::<T>(
            TileKind::new_Procedural(self),
            comptime!(Placement::alone(space)),
        )
    }

    /// This source as a tile at the root of `partitioning`, windowed by its regions like an
    /// operand bound to it: its space must be the partitioning's, or some of its dimensions.
    pub fn tile_in<T: Numeric>(self, partitioning: &Partitioning) -> Tile {
        let space = comptime!(self.space.clone());
        let levels = comptime!(partitioning.levels().to_vec());
        Tile::new::<T>(
            TileKind::new_Procedural(self),
            comptime!(Placement::root(space, levels)),
        )
    }
}

impl Procedural {
    /// A memory-free source over `space`, evaluated from `recipe`, which computes at `T`, where it
    /// is read.
    pub fn new<T: Numeric, R: Recipe<T> + 'static>(_space: Space, _recipe: R) -> Self {
        unexpanded!()
    }

    pub fn __expand_new<T: Numeric, R: Recipe<T> + 'static>(
        scope: &Scope,
        space: Space,
        recipe: R::ExpandType,
    ) -> ProceduralExpand {
        Self::__expand_erased(
            scope,
            space.clone(),
            ErasedRecipe::__expand_new::<T, R>(scope, recipe),
        )
    }

    /// A source over `space` that is zero everywhere, computing at `T`. It reads as zeros like a
    /// `Constant` zero, and an op it is handed to may skip it: a bias of zeros
    /// ([`OnlineSoftmax::step`](crate::ops::softmax::OnlineSoftmax::step)) is no bias.
    pub fn zero<T: Numeric>(_space: Space) -> Self {
        unexpanded!()
    }

    pub fn __expand_zero<T: Numeric>(scope: &Scope, space: Space) -> ProceduralExpand {
        Self::__expand_erased(
            scope,
            space.clone(),
            ErasedRecipe::__expand_identity::<T>(scope, Identity::Zero),
        )
    }

    /// A source over `space` that is one everywhere, computing at `T`: what a tile with nothing to
    /// take apart is multiplied by ([`Tile::factor`](crate::Tile::factor)). Multiplying by it
    /// ([`Tile::mul`](crate::Tile::mul)) changes nothing and reads nothing.
    pub fn one<T: Numeric>(_space: Space) -> Self {
        unexpanded!()
    }

    pub fn __expand_one<T: Numeric>(scope: &Scope, space: Space) -> ProceduralExpand {
        Self::__expand_erased(
            scope,
            space.clone(),
            ErasedRecipe::__expand_identity::<T>(scope, Identity::One),
        )
    }

    /// [`new`](Self::new) keeping the recipe's factorization, one factor per contracted dimension.
    pub fn separable<T: Numeric, R: Separable<T> + 'static>(_space: Space, _recipe: R) -> Self
    where
        R::ExpandType: FactorReads,
    {
        unexpanded!()
    }

    pub fn __expand_separable<T: Numeric, R: Separable<T> + 'static>(
        scope: &Scope,
        space: Space,
        recipe: R::ExpandType,
    ) -> ProceduralExpand
    where
        R::ExpandType: SeparableExpand<T> + FactorReads,
    {
        Self::__expand_erased(
            scope,
            space.clone(),
            ErasedRecipe::__expand_new_separable::<T, R>(scope, recipe),
        )
    }

    /// Normalize each factor's taps where the gather contraction evaluates them.
    /// The recipe must state a factorization.
    pub fn normalized(self, _taps: TapSupport, _guard: DivGuard) -> Self {
        unexpanded!()
    }
}

#[cube]
impl Procedural {
    #[allow(dead_code)] // Reached through its expand, from `new` and `separable`.
    fn erased(#[comptime] space: Space, recipe: ErasedRecipe) -> Self {
        let mut origin = Coords::<u32>::new();
        let mut bound = Coords::<u32>::new();
        #[unroll]
        for p in 0..space.rank() {
            origin.push(0u32.runtime());
            let dimension = space.dimension_at(p);
            let extent = comptime!(if space.is_dynamic(dimension) {
                u32::MAX.runtime()
            } else {
                space.runtime_extent_at(p) as u32
            });
            bound.push(extent);
        }
        let bounded_dimensions = comptime!(Vec::new());
        Procedural {
            origin,
            bound,
            bounds_check: comptime!(false),
            bounded_dimensions,
            normalization: None,
            recipe,
            space,
        }
    }

    pub(crate) fn at(&self, step: &Step, #[comptime] space: &Space) -> Self {
        let mut origin = Coords::<u32>::new();
        #[unroll]
        for p in 0..space.rank() {
            let dimension = space.dimension_at(p);
            match comptime!(step.level.tile(dimension)) {
                Some(tile) => origin.push(
                    self.origin.at(p)
                        + step.coord(dimension).cast::<u32>() * comptime!(tile as u32),
                ),
                None => origin.push(self.origin.at(p)),
            }
        }
        let bounded_dimensions = comptime!({
            let mut dimensions = self.bounded_dimensions.clone();
            for dimension in space.dimensions() {
                if !space.is_dynamic(dimension)
                    && step.level.overhangs(&step.space, space, dimension)
                    && !dimensions.contains(&dimension)
                {
                    dimensions.push(dimension);
                }
            }
            dimensions
        });
        Procedural {
            origin,
            bound: self.bound.clone(),
            bounds_check: !bounded_dimensions.is_empty(),
            bounded_dimensions,
            normalization: comptime!(self.normalization.clone()),
            recipe: self.recipe.clone(),
            space: comptime!(step.level.child(space)),
        }
    }

    pub(crate) fn evaluate<T: Numeric>(&self, pos: &Coords<u32>, #[comptime] space: &Space) -> T {
        let absolute = RecipeCoords::new(&self.origin, pos, space.clone());
        self.recipe.evaluate::<T>(&absolute)
    }

    /// This recipe's value at position `position` of slice `slice` of a tile over `space` along its
    /// innermost dimension, windowed to the same region: the slice unravelled over every other
    /// dimension of `space`, the position along the innermost, and a dimension `space` does not
    /// span at zero.
    pub(crate) fn value_at<T: Numeric>(
        &self,
        slice: u32,
        position: u32,
        #[comptime] space: &Space,
    ) -> T {
        // Where each of this recipe's dimensions reads its coordinate from: the position, a
        // coordinate of the slice, or nowhere.
        let (slice_extents, sources) = comptime!({
            let rank = space.rank();
            let extents: Vec<usize> = (0..rank - 1).map(|p| space.extent_at(p)).collect();
            let sources: Vec<Option<usize>> = self
                .space
                .dimensions()
                .map(|dimension| position_in(space, dimension))
                .collect();
            (extents, sources)
        });
        let position_at = space.rank() - 1;
        let slice_coords = Coords::<u32>::constant(slice_extents).unravel(slice);
        let mut coords = Coords::<u32>::new();
        // `#[unroll]` needs a range loop.
        #[allow(clippy::needless_range_loop)]
        #[unroll]
        for p in 0..sources.len() {
            match sources[p] {
                Some(at) if at == position_at => coords.push(position),
                Some(at) => coords.push(slice_coords.at(at)),
                None => coords.push(0u32.runtime()),
            }
        }
        self.evaluate::<T>(&coords, &self.space)
    }

    pub(crate) fn factorization(&self) -> comptime_type!(Option<usize>) {
        self.recipe.factorization()
    }

    /// The identity this source is everywhere, where it is one ([`zero`](Self::zero),
    /// [`one`](Self::one)).
    fn identity(&self) -> comptime_type!(Option<Identity>) {
        self.recipe.identity()
    }

    /// Whether this source is zero everywhere ([`zero`](Self::zero)).
    pub(crate) fn is_zero(&self) -> comptime_type!(bool) {
        let identity = self.identity();
        comptime!(identity == Some(Identity::Zero))
    }

    #[allow(dead_code)] // Reached through its expand, from [`Tile::factor_dependencies`].
    pub(crate) fn factor_reads(
        &self,
        #[comptime] factor: usize,
        #[comptime] dimension: Dimension,
    ) -> comptime_type!(bool) {
        self.recipe.factor_reads(factor, dimension)
    }

    pub(crate) fn read_factor_at<T: Numeric>(
        &self,
        pos: &CoordsDyn,
        #[comptime] factor: usize,
        #[comptime] space: &Space,
    ) -> T {
        let mut coords = Coords::<u32>::new();
        #[unroll]
        for p in 0..space.rank() {
            coords.push(pos[p]);
        }
        let absolute = RecipeCoords::new(&self.origin, &coords, space.clone());
        self.recipe.factor::<T>(&absolute, factor)
    }

    /// Whether `pos` remains inside the original procedural box along `dimension`.
    pub(crate) fn dimension_in_bounds(
        &self,
        pos: &CoordsDyn,
        #[comptime] dimension: Dimension,
    ) -> bool {
        if comptime!(self.bounded_dimensions.contains(&dimension) && self.space.contains(dimension))
        {
            self.lands_at(pos, comptime!(self.space.position(dimension)))
        } else {
            true.runtime()
        }
    }

    /// Evaluate with the static partial-tile mask; dynamic dimensions are unmasked.
    pub(crate) fn read_masked<T: Numeric>(
        &self,
        pos: &Coords<u32>,
        #[comptime] space: &Space,
    ) -> T {
        if comptime!(self.bounds_check) && !self.is_in_bounds(pos) {
            T::from_int(0)
        } else {
            self.evaluate::<T>(pos, space)
        }
    }

    #[allow(dead_code)] // Reached through its expand, from the `ViewOperationsExpand` impl below.
    fn read_at<T: Numeric>(&self, pos: &CoordsDyn, #[comptime] space: &Space) -> T {
        let mut coords = Coords::<u32>::new();
        #[unroll]
        for p in 0..space.rank() {
            coords.push(pos[p]);
        }
        self.evaluate::<T>(&coords, space)
    }

    /// Whether `pos` remains inside the original procedural box at position `p` of its space.
    fn lands_at(&self, pos: &CoordsDyn, #[comptime] p: usize) -> bool {
        self.origin.at(p) + pos[p] < self.bound.at(p)
    }

    fn is_in_bounds(&self, pos: &Coords<u32>) -> bool {
        let mut in_bounds = true;
        #[unroll]
        for p in 0..comptime!(self.space.rank()) {
            in_bounds = in_bounds && self.origin.at(p) + pos.at(p) < self.bound.at(p);
        }
        in_bounds
    }
}

#[cube]
impl Procedural {
    /// A tile that is one everywhere, along no dimension ([`one`](Self::one)).
    #[allow(dead_code)] // Reached through its expand, from [`Tile::factor`].
    pub(crate) fn one_tile() -> Tile {
        Procedural::one::<f32>(comptime!(Space::new(&[]))).tile::<f32>()
    }
}

impl ProceduralExpand {
    pub fn __expand_normalized_method(
        mut self,
        scope: &Scope,
        taps: TapSupport,
        guard: DivGuard,
    ) -> ProceduralExpand {
        assert!(
            self.__expand_factorization_method(scope).is_some(),
            "Procedural::normalized: the recipe states no separable factorization"
        );
        self.normalization = Some(Normalization::new(taps, guard, self.space.clone()));
        self
    }
}

impl ProceduralExpand {
    /// Whether this source is `identity` everywhere, and says so.
    pub(crate) fn states(&self, identity: Identity) -> bool {
        self.recipe.identity() == Some(identity)
    }
}

#[cube]
impl Procedural {
    pub(crate) fn bounds_check(&self) -> comptime_type!(bool) {
        comptime!(self.bounds_check)
    }

    pub(crate) fn normalization(&self) -> comptime_type!(Option<Normalization>) {
        comptime!(self.normalization.clone())
    }
}

impl ProceduralExpand {
    pub(crate) fn bounds_check(&self) -> bool {
        self.bounds_check
    }

    pub(crate) fn normalization(&self) -> &Option<Normalization> {
        &self.normalization
    }
}

/// Where `space` holds `dimension`, or `None` where it omits it.
fn position_in(space: &Space, dimension: Dimension) -> Option<usize> {
    if space.contains(dimension) {
        Some(space.position(dimension))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::ExpandValue;

    use crate::tile::kind::procedural::constant::{Constant, ConstantExpand};
    use crate::*;

    use crate::test_scope::test_scope;

    #[test]
    #[should_panic(expected = "the recipe states no separable factorization")]
    fn normalized_rejects_an_opaque_recipe() {
        let scope = test_scope();
        let source = Procedural::__expand_new::<f32, Constant<f32>>(
            &scope,
            Space::new(&[(Dimension(0), 4)]),
            ConstantExpand::<f32> {
                value: ExpandValue::constant(
                    0u64.into(),
                    cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F32),
                )
                .into(),
            },
        );
        source.__expand_normalized_method(&scope, TapSupport::Whole, DivGuard::default());
    }
}
