use crate::algebra::constant::{Integer, IntegerExpand};
use cubecl::ir::Scope;
use cubecl::prelude::{barrier::Barrier, *};
use cubecl_std::tensor::{ViewOperations, ViewOperationsExpand, layout::CoordsDyn};

use crate::space::base::Space;
use crate::space::coords::Coords;
use crate::space::dimension::Dimension;
use crate::space::partition::base::Partitioning;
use crate::space::step::Step;
use crate::tile::base::{Tile, TileExpand};
use crate::tile::kind::base::TileKind;
use crate::tile::kind::procedural::base::Recipe;
use crate::tile::kind::procedural::normalization::{DivGuard, Normalization, TapSupport};
use crate::tile::placement::Placement;

use super::constant::{Constant, ConstantExpand};
use super::{ErasedRecipe, FactorReads, Identity, RecipeCoords, Separable, SeparableExpand};

/// Runtime state of a procedural source. `origin` tracks regions selected by `Tile::at`. Its
/// recipe computes at its own element; a read names the element it wants.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Procedural {
    /// Where the selected region starts in the parent's coordinates, read by the dimension's
    /// position.
    origin: Coords<u32>,
    /// The source's static extent in the parent's coordinates; dynamic dimensions hold `u32::MAX`.
    /// Read by the dimension's position.
    bound: Coords<u32>,
    /// Whether any level can select a partial tile.
    #[cube(comptime)]
    bounds_check: bool,
    /// The statically overhanging dimensions, asked whether they hold a dimension.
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

#[cube]
impl<T: Numeric, W: Size> ViewOperations<Vector<T, W>, CoordsDyn> for Procedural {
    fn read(&self, pos: CoordsDyn) -> Vector<T, W> {
        self.read_vector::<T, W>(&pos)
    }

    fn read_checked(&self, pos: CoordsDyn) -> Vector<T, W> {
        let valid = self.in_box(&pos);
        let value = self.read_vector::<T, W>(&pos);
        select(valid, value, Vector::<T, W>::cast_from(0))
    }

    fn read_masked(&self, pos: CoordsDyn, value: Vector<T, W>) -> Vector<T, W> {
        let valid = self.in_box(&pos);
        let read = self.read_vector::<T, W>(&pos);
        select(valid, read, value)
    }

    fn read_unchecked(&self, pos: CoordsDyn) -> Vector<T, W> {
        self.read_vector::<T, W>(&pos)
    }

    fn as_linear_slice(&self, _pos: CoordsDyn, _size: CoordsDyn) -> &[Vector<T, W>] {
        intrinsic!(|_| panic!("Procedural: procedural sources have no backing slice"))
    }

    fn tensor_map_load(
        &self,
        _barrier: &Barrier,
        _shared_memory: &mut [Vector<T, W>],
        _pos: CoordsDyn,
    ) {
        intrinsic!(|_| panic!("Procedural: procedural sources cannot issue TMA loads"))
    }

    fn shape(&self) -> CoordsDyn {
        CoordsDyn::new()
    }

    fn is_in_bounds(&self, pos: CoordsDyn) -> bool {
        self.in_box(&pos)
    }
}

/// Refuses, at expansion, a read wider than one value: a vectorized read would broadcast the
/// first unit's value instead of ramping the innermost coordinate.
// `W` is read by the expansion, which is where a size has its value.
#[allow(clippy::extra_unused_type_parameters)]
#[cube]
fn refuse_vectorized_read<W: Size>() {
    intrinsic!(|scope| assert_eq!(
        W::__expand_value(scope),
        1,
        "Procedural: a procedural read is scalar; a vectorized read would broadcast \
         the first unit's value instead of ramping the innermost coordinate"
    ))
}

/// The first `rank` coordinates of `pos`.
#[cube]
fn coords_of(pos: &CoordsDyn, #[comptime] rank: usize) -> Coords<u32> {
    let mut coords = Coords::<u32>::new();
    #[unroll]
    for p in 0..rank {
        coords.push(pos[p]);
    }
    coords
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

    /// A memory-free source over `space`, evaluated from `recipe`, which computes at `T`, where it
    /// is read.
    pub fn new<T: Numeric, R: Recipe<T> + 'static>(#[comptime] space: Space, recipe: R) -> Self {
        Procedural::erased(space, ErasedRecipe::new::<T, R>(recipe))
    }

    /// A source over `space` that is zero everywhere, computing at `T`. It reads as zeros like a
    /// `Constant` zero, and an op it is handed to may skip it: a bias of zeros
    /// ([`OnlineSoftmax::step`](crate::ops::softmax::OnlineSoftmax::step)) is no bias.
    pub fn zero<T: Numeric>(#[comptime] space: Space) -> Self {
        Procedural::erased(space, ErasedRecipe::everywhere::<T>(Identity::Zero))
    }

    /// A source over `space` that is one everywhere, computing at `T`: what a tile with nothing to
    /// take apart is multiplied by ([`Tile::factor`](crate::Tile::factor)). Multiplying by it
    /// ([`Tile::mul`](crate::Tile::mul)) changes nothing and reads nothing.
    pub fn one<T: Numeric>(#[comptime] space: Space) -> Self {
        Procedural::erased(space, ErasedRecipe::everywhere::<T>(Identity::One))
    }

    /// [`new`](Self::new) keeping the recipe's factorization, one factor per contracted dimension.
    pub fn separable<T: Numeric, R: Separable<T> + 'static>(
        #[comptime] space: Space,
        recipe: R,
    ) -> Self
    where
        R::ExpandType: SeparableExpand<T> + FactorReads,
    {
        Procedural::erased(space, ErasedRecipe::new_separable::<T, R>(recipe))
    }

    /// Normalize each factor's taps where the gather contraction evaluates them.
    /// The recipe must state a factorization.
    pub fn normalized(self, #[comptime] taps: TapSupport, #[comptime] guard: DivGuard) -> Self {
        intrinsic!(|scope| {
            let mut this = self;
            assert!(
                this.__expand_factorization_method(scope).is_some(),
                "Procedural::normalized: the recipe states no separable factorization"
            );
            this.normalization = Some(Normalization::new(taps, guard, this.space.clone()));
            this
        })
    }
}

#[cube]
impl Procedural {
    #[allow(dead_code)] // Reached through its expand, from `new`, `zero`, `one` and `separable`.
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
        let max_cube_count = crate::space::partition::plane_order::device_max_cube_count();
        let bounded_dimensions = comptime!({
            let mut dimensions = self.bounded_dimensions.clone();
            for dimension in space.dimensions() {
                if !space.is_dynamic(dimension)
                    && step
                        .level
                        .overhangs_within(&step.space, space, dimension, max_cube_count)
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
        let coords = coords_of(pos, space.rank());
        let absolute = RecipeCoords::new(&self.origin, &coords, space.clone());
        self.recipe.factor::<T>(&absolute, factor)
    }

    /// Whether `pos` remains inside the original procedural box along `dimension`.
    pub(crate) fn dimension_in_bounds(
        &self,
        pos: &CoordsDyn,
        #[comptime] dimension: Dimension,
    ) -> bool {
        let bounded = comptime!(self.bounded_dimensions.contains(&dimension));
        match comptime!(position_in(&self.space, dimension).filter(|_| bounded)) {
            Some(p) => self.lands(pos[p], p),
            None => true.runtime(),
        }
    }

    /// Evaluate with the static partial-tile mask; dynamic dimensions are unmasked.
    pub(crate) fn read_masked<T: Numeric>(
        &self,
        pos: &Coords<u32>,
        #[comptime] space: &Space,
    ) -> T {
        if self.bounds_check && !self.holds(pos) {
            T::from_int(0)
        } else {
            self.evaluate::<T>(pos, space)
        }
    }

    #[allow(dead_code)] // Reached through its expand, from `read_vector`.
    fn read_at<T: Numeric>(&self, pos: &CoordsDyn, #[comptime] space: &Space) -> T {
        self.evaluate::<T>(&coords_of(pos, space.rank()), space)
    }

    /// Whether `coordinate`, at position `p` of the space, remains inside the original procedural
    /// box.
    fn lands(&self, coordinate: u32, #[comptime] p: usize) -> bool {
        self.origin.at(p) + coordinate < self.bound.at(p)
    }

    /// The value at `pos`, read as a vector of one value.
    fn read_vector<T: Numeric, W: Size>(&self, pos: &CoordsDyn) -> Vector<T, W> {
        refuse_vectorized_read::<W>();
        Vector::<T, W>::cast_from(self.read_at::<T>(pos, &self.space))
    }

    /// [`holds`](Self::holds) for a view's position.
    fn in_box(&self, pos: &CoordsDyn) -> bool {
        self.holds(&coords_of(pos, comptime!(self.space.rank())))
    }

    /// Whether `pos` lies inside the original procedural box along every dimension, every
    /// dimension tested without a branch.
    fn holds(&self, pos: &Coords<u32>) -> bool {
        let mut in_bounds = true;
        #[unroll]
        for p in 0..comptime!(self.space.rank()) {
            // Bound first: `&&` over a call would branch on every dimension.
            let lands = self.lands(pos.at(p), p);
            in_bounds = in_bounds && lands;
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

    /// A tile that is `value` everywhere, along no dimension, computing at `T`: a power of two
    /// of a decoded operand's lift, which a sum takes or a decode divides back out
    /// ([`ScaleSplit`]).
    #[allow(dead_code)] // Reached through its expand, from the scales a sum or a decode takes.
    pub(crate) fn constant_tile<T: Float>(#[comptime] value: f64) -> Tile {
        Procedural::new::<T, Constant<T>>(
            comptime!(Space::new(&[])),
            Constant::<T> {
                value: T::new(value),
            },
        )
        .tile::<T>()
    }
}

impl ProceduralExpand {
    /// A tile that is `value` everywhere, along no dimension, computing at `T`, from a runtime
    /// scalar argument.
    pub(crate) fn scalar_tile<T: Numeric>(scope: &Scope, value: NativeExpand<T>) -> TileExpand {
        Procedural::__expand_new::<T, Constant<T>>(
            scope,
            Space::new(&[]),
            ConstantExpand::<T> { value },
        )
        .__expand_tile_method::<T>(scope)
    }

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
    use super::*;
    use crate::space::base::Space;
    use crate::space::dimension::Dimension;
    use crate::tile::kind::procedural::normalization::{DivGuard, TapSupport};
    use cubecl::ir::ExpandValue;

    use crate::tile::kind::procedural::constant::{Constant, ConstantExpand};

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
