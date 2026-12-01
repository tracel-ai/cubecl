//! The coordinate space a tile lives in.

use cubecl::prelude::*;
use cubecl::zspace::SmallVec;

use crate::space::partition::LevelCutter;
use crate::{Dimension, Extent, Level, Shape};

/// The most dimensions a space holds inline.
pub const MAX_RANK: usize = 6;

/// The dimensions a kernel's work spans, each with its extent, in canonical order: a `Static`
/// extent known as the kernel compiles, a `Dynamic` one read at run time.
///
/// # Assumptions
///
/// Every host function that reads an extent's comptime size reads a `Static` one, of a dimension
/// the space holds.
///
/// # Guarantees
///
/// Two spaces are equal, and hash alike, where their dimensions and comptime extents are: the
/// run-time sizes of their `Dynamic` dimensions are never compared, so a space keys a compiled
/// kernel whatever sizes it is launched at.
#[derive(CubeType, CubeLaunch, Clone, Debug)]
pub struct Space {
    #[cube(comptime)]
    shape: Shape,
    sizes: Sequence<usize>,
}

impl PartialEq for Space {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape
    }
}
impl Eq for Space {}
impl std::hash::Hash for Space {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.shape.hash(state);
    }
}

/// The comptime reads of a runtime space.
impl SpaceExpand {
    #[allow(clippy::should_implement_trait)]
    pub fn clone(&self) -> Space {
        self.comptime()
    }

    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    pub fn dimension_at(&self, i: usize) -> Dimension {
        self.shape.dimension_at(i)
    }

    pub fn position(&self, dimension: Dimension) -> usize {
        self.shape.position(dimension)
    }

    pub fn contains(&self, dimension: Dimension) -> bool {
        self.shape.contains(dimension)
    }

    pub fn dimensions(&self) -> impl Iterator<Item = Dimension> + '_ {
        self.shape.dimensions()
    }

    /// As [`Space::extent`].
    pub fn extent(&self, dimension: Dimension) -> usize {
        self.shape.extent(dimension)
    }

    /// As [`Space::extent_at`].
    pub fn extent_at(&self, i: usize) -> usize {
        self.shape.extent_at(i)
    }

    pub fn is_dynamic(&self, dimension: Dimension) -> bool {
        self.shape.is_dynamic(dimension)
    }

    /// [`Space::subspace`] of the space a kernel is handed.
    pub fn subspace(&self, dimensions: &[Dimension]) -> Space {
        Space::from_shape(self.shape.subspace(dimensions))
    }
}

impl SpaceExpand {
    /// The comptime shape of a runtime `Space`.
    pub(crate) fn comptime(&self) -> Space {
        Space::from_shape(self.shape.clone())
    }
}

impl Space {
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    pub fn dimension_at(&self, i: usize) -> Dimension {
        self.shape.dimension_at(i)
    }

    pub fn position(&self, dimension: Dimension) -> usize {
        self.shape.position(dimension)
    }

    pub fn contains(&self, dimension: Dimension) -> bool {
        self.shape.contains(dimension)
    }

    pub fn dimensions(&self) -> impl Iterator<Item = Dimension> + '_ {
        self.shape.dimensions()
    }

    /// The dimension's comptime size.
    ///
    /// # Panics
    ///
    /// Where it reads the comptime size of a `Dynamic` extent, or of a dimension it does not hold,
    /// breaking the type's Assumption.
    pub fn extent(&self, dimension: Dimension) -> usize {
        self.shape.extent(dimension)
    }

    /// Dimension `i`'s comptime size.
    ///
    /// # Panics
    ///
    /// Where it reads the comptime size of a `Dynamic` extent, or of a dimension it does not hold,
    /// breaking the type's Assumption.
    pub fn extent_at(&self, i: usize) -> usize {
        self.shape.extent_at(i)
    }

    pub fn is_dynamic(&self, dimension: Dimension) -> bool {
        self.shape.is_dynamic(dimension)
    }

    /// The listed dimensions with their extents, in the order listed.
    pub fn subspace(&self, dimensions: &[Dimension]) -> Space {
        Space::from_shape(self.shape.subspace(dimensions))
    }
}

#[cube]
impl Space {
    /// Dimension `p`'s tile count for a sub-tile `edge`; comptime for a `Static` dimension.
    pub fn count(&self, #[comptime] p: usize, #[comptime] edge: usize) -> usize {
        match comptime!(self.shape.extent_raw(self.shape.dimension_at(p))) {
            Extent::Static(n) => comptime!(n.div_ceil(edge)).runtime(),
            Extent::Dynamic => (*self.sizes.index(p)).div_ceil(edge),
        }
    }
}

impl Space {
    /// A space of static `extents`, in the order given.
    ///
    /// # Assumptions
    ///
    /// `extents` name each dimension once.
    pub fn new(extents: &[(Dimension, usize)]) -> Self {
        let extents: SmallVec<[(Dimension, Extent); MAX_RANK]> = extents
            .iter()
            .map(|&(a, n)| (a, Extent::Static(n)))
            .collect();
        Space::from_extents(&extents)
    }

    /// Flip the listed dimensions to `Dynamic`.
    ///
    /// # Assumptions
    ///
    /// The space holds every listed dimension.
    ///
    /// # Panics
    ///
    /// Where a listed dimension breaks that Assumption: one the space lacks would be dropped
    /// silently, leaving the kernel specialized along the dimension the caller meant to free.
    pub fn with_dynamic(mut self, dimensions: &[Dimension]) -> Self {
        self.shape = self.shape.with_dynamic(dimensions);
        self
    }

    /// Every dimension dynamic (see [`with_dynamic`](Space::with_dynamic)).
    pub fn all_dynamic(self) -> Self {
        let dimensions: Vec<_> = self.dimensions().collect();
        self.with_dynamic(&dimensions)
    }

    /// The smallest box containing every `part`, dimensions in first-appearance order, shared
    /// dimensions broadcast-merged. E.g. `{M,K} ∪ {K,N} ∪ {M,N} = {M,N,K}`.
    ///
    /// # Assumptions
    ///
    /// The parts that share a dimension agree on its static extent there, or one of them is one
    /// wide or dynamic there.
    ///
    /// # Panics
    ///
    /// Where two parts break that Assumption.
    pub fn merge(parts: &[&Space]) -> Space {
        Space::from_shape(Shape::merge(parts.iter().map(|part| &part.shape)))
    }

    /// Each dimension with its comptime size, in dimension order.
    ///
    /// # Panics
    ///
    /// Where it reads the comptime size of a `Dynamic` extent, breaking the type's Assumption.
    pub fn extents(&self) -> impl Iterator<Item = (Dimension, usize)> + '_ {
        self.shape.static_extents()
    }

    /// How far this box reaches along `dimension`: one where it does not name it.
    ///
    /// # Panics
    ///
    /// Where it reads the comptime size of a `Dynamic` extent, breaking the type's Assumption.
    pub fn along(&self, dimension: Dimension) -> usize {
        self.shape.along(dimension)
    }

    /// How many of `tile` this box is long along `dimension`: `None` where it is no positive whole
    /// number of them, or `tile` is zero long there.
    ///
    /// # Panics
    ///
    /// Where it reads the comptime size of a `Dynamic` extent, breaking the type's Assumption.
    pub fn count_along(&self, dimension: Dimension, tile: &Space) -> Option<usize> {
        self.shape.count_along(dimension, &tile.shape)
    }

    /// How many `tile`s this box holds, laid side by side along every dimension `tile` names; a
    /// dimension it does not name it spans whole, one tile serving every position along it. An
    /// `f16` activation loaded `{k 8}` fills a step `{k 16, n 16}` in two loads.
    ///
    /// # Assumptions
    ///
    /// This box holds every dimension `tile` names, at an extent `tile`'s divides.
    ///
    /// # Panics
    ///
    /// Where `tile` breaks that Assumption.
    pub fn tiles(&self, tile: &Space) -> usize {
        self.shape.tiles(&tile.shape)
    }

    /// The dimensions `operands` jointly contract against `output`.
    ///
    /// # Assumptions
    ///
    /// As [`merge`](Self::merge), over `operands`.
    ///
    /// # Panics
    ///
    /// As [`merge`](Self::merge).
    pub fn contracted(operands: &[&Space], output: &Space) -> SmallVec<[Dimension; MAX_RANK]> {
        Shape::contracted(operands.iter().map(|operand| &operand.shape), &output.shape)
    }

    /// How many cells the space holds.
    ///
    /// # Panics
    ///
    /// Where it reads the comptime size of a `Dynamic` extent, breaking the type's Assumption.
    pub fn cells(&self) -> usize {
        self.shape.cells()
    }
}

impl Space {
    /// The box this space spans, the data its queries read.
    pub(crate) fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Whether `other` is this space with some one-wide dimensions dropped, order and extents kept.
    pub(crate) fn narrows_to(&self, other: &Space) -> bool {
        self.shape.narrows_to(&other.shape)
    }

    pub(crate) fn extent_raw(&self, dimension: Dimension) -> Extent {
        self.shape.extent_raw(dimension)
    }

    /// This box listed in `held`'s order where `held` spans its dimensions longer than one, the
    /// one-wide ones it leaves out first, as it is otherwise: the box a plane-resident accumulator
    /// writes through, its fragments' rows along its own leading dimensions whatever order the
    /// memory it drains into lists them in.
    pub(crate) fn in_order_of(&self, held: &Space) -> Space {
        Space::from_shape(self.shape.in_order_of(&held.shape))
    }
}

#[cube]
impl Space {
    /// The runtime operation space: the comptime space plus the runtime `sizes` of its
    /// `Dynamic` dimensions (aligned to dimension order; empty when fully `Static`).
    pub(crate) fn with_sizes(#[comptime] space: &Space, sizes: Sequence<usize>) -> Space {
        Space {
            shape: space.shape.clone(),
            sizes,
        }
    }
}

impl Space {
    /// Construct directly from [`Extent`]s.
    pub(crate) fn from_extents(extents: &[(Dimension, Extent)]) -> Self {
        Space::from_shape(Shape::new(extents))
    }

    /// A host space of `shape`, with no runtime sizes.
    pub(crate) fn from_shape(shape: Shape) -> Self {
        Space {
            shape,
            sizes: Sequence::new(),
        }
    }

    /// Every dimension is [`Static`](Extent::Static), so a walk over it is fully comptime.
    pub(crate) fn is_static(&self) -> bool {
        self.shape.is_static()
    }

    /// The leaf `levels` reach below this space.
    pub(crate) fn leaf(&self, levels: &[Level]) -> Space {
        LevelCutter::new(self, levels).cut_to_leaf()
    }

    /// Whether this box divides `other`: along each of its dimensions, its extent divides
    /// `other`'s, one where `other` does not name the dimension.
    pub(crate) fn divides(&self, other: &Space) -> bool {
        self.shape.divides(&other.shape)
    }

    /// How many of this box, along each dimension it or a divisor names, the smallest box made of
    /// it that every one of `divisors` divides holds.
    pub(crate) fn counts_whole_for(&self, divisors: &[Space]) -> Space {
        Space::from_shape(
            self.shape
                .counts_whole_for(divisors.iter().map(Space::shape)),
        )
    }

    /// The dimensions in this space but not in `output`: those contracted.
    pub(crate) fn difference<'a>(
        &'a self,
        output: &'a Space,
    ) -> impl Iterator<Item = Dimension> + 'a {
        self.shape.difference(&output.shape)
    }

    /// How many contracted values one step consumes off a `width`-wide line of this operand.
    pub(crate) fn contracted_per_step(&self, contracted: &[Dimension], width: usize) -> usize {
        self.shape.contracted_per_step(contracted, width)
    }

    /// The `k` edge this operand contracts over against `output`.
    pub(crate) fn contracted_extent(&self, output: &Space) -> usize {
        self.shape.contracted_extent(&output.shape)
    }

    /// Whether `lhs` and `rhs` enumerate their jointly contracted dimensions in the same order.
    pub(crate) fn contraction_agrees(lhs: &Space, rhs: &Space, output: &Space) -> bool {
        Shape::contraction_agrees(&lhs.shape, &rhs.shape, &output.shape)
    }

    /// How many slices along `dimension` the space holds: one for every index of its other
    /// dimensions. The extent of `dimension` itself may be one a walk has yet to cut, which only
    /// the launch knows.
    pub(crate) fn slices_along(&self, dimension: Dimension) -> usize {
        self.shape.slices_along(dimension)
    }

    /// The widest run along `dimension` that divides both `widest` and this space's extent there:
    /// the widest line a buffer read in boxes of this space can hold without a box starting
    /// mid-line.
    pub(crate) fn whole_run(&self, dimension: Dimension, widest: usize) -> usize {
        self.shape.whole_run(dimension, widest)
    }
}

#[cube]
impl Space {
    /// Dimension `i`'s extent, a dynamic extent as its runtime size.
    pub(crate) fn runtime_extent_at(&self, #[comptime] i: usize) -> usize {
        match comptime!(self.shape.extent_raw(self.shape.dimension_at(i))) {
            Extent::Static(n) => comptime!(n).runtime(),
            Extent::Dynamic => *self.sizes.index(i),
        }
    }
}

#[cube]
impl Space {
    pub(crate) fn sizes(&self) -> &Sequence<usize> {
        &self.sizes
    }
}

#[cfg(test)]
mod tests {
    use crate::*;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);
    const B0: Dimension = Dimension(4);

    #[test]
    fn new_builds_plain_dimensions() {
        let space = Space::new(&[(M, 4), (N, 8), (K, 2)]);
        assert_eq!(space.rank(), 3);
        assert_eq!(space.extent(M), 4);
        assert_eq!(space.extent(N), 8);
        assert_eq!(space.extent(K), 2);
    }

    #[test]
    fn project_keeps_listed_dimensions_in_order() {
        let space = Space::new(&[(B0, 12), (M, 16), (K, 8)]);
        let lhs = space.subspace(&[B0, M, K]);
        assert_eq!(lhs.rank(), 3);
        assert_eq!(lhs.extent(B0), 12);
        assert_eq!(lhs.extent(M), 16);

        // An operand broadcasts a batch dimension by simply leaving it out of the projection.
        let dropped = space.subspace(&[M, K]);
        assert_eq!(dropped.rank(), 2);
        assert!(!dropped.contains(B0));
    }
}
