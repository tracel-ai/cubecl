//! One dimension's size ([`Extent`]) and every dimension's at once ([`Shape`]).

use cubecl::zspace::SmallVec;

use crate::algebra::gcd;
use crate::{Dimension, DimensionMap, MAX_RANK};

/// One dimension's size: `Static` is comptime, `Dynamic` is resolved in-kernel from the tensor
/// shape.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Extent {
    Static(usize),
    Dynamic,
}

impl Extent {
    /// The comptime size; panics on `Dynamic`.
    pub fn get(self) -> usize {
        match self {
            Extent::Static(n) => n,
            Extent::Dynamic => {
                panic!("Extent::get: this dimension is Dynamic; its size is only known at runtime")
            }
        }
    }

    pub fn is_dynamic(self) -> bool {
        matches!(self, Extent::Dynamic)
    }

    /// The extent two spaces sharing a dimension broadcast to when they are
    /// [`merge`](crate::Space::merge)d.
    pub fn broadcast(self, other: Extent) -> Extent {
        match (self, other) {
            (Extent::Static(1), b) => b,
            (a, Extent::Static(1)) => a,
            (Extent::Dynamic, _) | (_, Extent::Dynamic) => Extent::Dynamic,
            (Extent::Static(a), Extent::Static(b)) if a == b => Extent::Static(a),
            _ => panic!("Space::merge: dimension appears with conflicting extents"),
        }
    }
}

/// Every dimension with its comptime extent, in canonical order: the box a
/// [`Space`](crate::Space) spans, and the box algebra on it.
///
/// # Assumptions
///
/// Every function that reads an extent's comptime size reads a [`Static`](Extent::Static) one,
/// of a dimension the shape holds.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Shape {
    /// Each dimension's extent: a Keyed Usage by dimension, a Position Usage by index, and an
    /// Arrival Usage for the canonical order.
    pub extents: DimensionMap<Extent>,
}

impl Shape {
    pub fn rank(&self) -> usize {
        self.extents.len()
    }

    pub fn dimension_at(&self, i: usize) -> Dimension {
        self.extents.dimension_at(i)
    }

    pub fn position(&self, dimension: Dimension) -> usize {
        self.extents.position(dimension)
    }

    pub fn contains(&self, dimension: Dimension) -> bool {
        self.extents.contains(dimension)
    }

    pub fn dimensions(&self) -> impl Iterator<Item = Dimension> + '_ {
        self.extents.dimensions()
    }

    /// The dimension's comptime size.
    ///
    /// # Panics
    ///
    /// Where it reads the comptime size of a `Dynamic` extent, or of a dimension it does not hold,
    /// breaking the type's Assumption.
    pub fn extent(&self, dimension: Dimension) -> usize {
        self.extent_raw(dimension).get()
    }

    /// Dimension `i`'s comptime size.
    ///
    /// # Panics
    ///
    /// Where it reads the comptime size of a `Dynamic` extent, or of a dimension it does not hold,
    /// breaking the type's Assumption.
    pub fn extent_at(&self, i: usize) -> usize {
        self.extent(self.dimension_at(i))
    }

    pub fn is_dynamic(&self, dimension: Dimension) -> bool {
        self.extent_raw(dimension).is_dynamic()
    }

    /// Each dimension with its comptime size, in dimension order.
    ///
    /// # Panics
    ///
    /// Where it reads the comptime size of a `Dynamic` extent, or of a dimension it does not hold,
    /// breaking the type's Assumption.
    pub fn static_extents(&self) -> impl Iterator<Item = (Dimension, usize)> + '_ {
        self.dimensions()
            .map(|dimension| (dimension, self.extent(dimension)))
    }

    /// How far this box reaches along `dimension`: one where it does not name it.
    ///
    /// # Panics
    ///
    /// Where it reads the comptime size of a `Dynamic` extent, or of a dimension it does not hold,
    /// breaking the type's Assumption.
    pub fn along(&self, dimension: Dimension) -> usize {
        if self.contains(dimension) {
            return self.extent(dimension);
        }
        1
    }

    /// How many of `tile` this box is long along `dimension`: `None` where it is no positive whole
    /// number of them, or `tile` is zero long there.
    ///
    /// # Panics
    ///
    /// Where it reads the comptime size of a `Dynamic` extent, or of a dimension it does not hold,
    /// breaking the type's Assumption.
    pub fn count_along(&self, dimension: Dimension, tile: &Shape) -> Option<usize> {
        let (whole, part) = (self.along(dimension), tile.along(dimension));
        if whole == 0 || part == 0 {
            return None;
        }
        whole.is_multiple_of(part).then(|| whole / part)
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
    pub fn tiles(&self, tile: &Shape) -> usize {
        tile.dimensions()
            .map(|dimension| {
                let (whole, part) = (self.extent(dimension), tile.extent(dimension));
                assert!(
                    whole.is_multiple_of(part),
                    "Space::tiles: {part} along {dimension:?} should tile {whole}"
                );
                whole / part
            })
            .product()
    }

    /// How many cells the box holds.
    ///
    /// # Panics
    ///
    /// Where it reads the comptime size of a `Dynamic` extent, or of a dimension it does not hold,
    /// breaking the type's Assumption.
    pub fn cells(&self) -> usize {
        self.dimensions()
            .map(|dimension| self.extent(dimension))
            .product()
    }

    /// The smallest box containing every `part`, dimensions in first-appearance order, shared
    /// dimensions broadcast-merged. E.g. `{M,K} ∪ {K,N} ∪ {M,N} = {M,N,K}`.
    ///
    /// # Assumptions
    ///
    /// The parts that share a dimension agree on its extent there, or one of them is one wide.
    ///
    /// # Panics
    ///
    /// Where two parts break that Assumption.
    pub fn merge<'a>(parts: impl IntoIterator<Item = &'a Shape>) -> Shape {
        let mut entries: SmallVec<[(Dimension, Extent); MAX_RANK]> = SmallVec::new();
        for part in parts {
            for dimension in part.dimensions() {
                let extent = part.extent_raw(dimension);
                match entries.iter_mut().find(|(a, _)| *a == dimension) {
                    Some(slot) => slot.1 = slot.1.broadcast(extent),
                    None => entries.push((dimension, extent)),
                }
            }
        }
        Shape::new(&entries)
    }

    /// The dimensions `operands` jointly contract against `output`.
    pub fn contracted<'a>(
        operands: impl IntoIterator<Item = &'a Shape> + Clone,
        output: &Shape,
    ) -> SmallVec<[Dimension; MAX_RANK]> {
        let merged = Shape::merge(operands.clone());
        // Read raw: asking a `Dynamic` extent's comptime size panics.
        let varies = |dimension: Dimension| merged.extent_raw(dimension) != Extent::Static(1);
        let shared = |dimension: Dimension| {
            operands
                .clone()
                .into_iter()
                .all(|operand| operand.contains(dimension))
        };
        merged
            .difference(output)
            .filter(|&dimension| varies(dimension) || shared(dimension))
            .collect()
    }
}

impl Shape {
    pub(crate) fn new(extents: &[(Dimension, Extent)]) -> Self {
        Shape {
            extents: DimensionMap::new(extents),
        }
    }

    pub(crate) fn extent_raw(&self, dimension: Dimension) -> Extent {
        self.extents.get(dimension)
    }

    /// Every dimension is [`Static`](Extent::Static), so a walk over it is fully comptime.
    pub(crate) fn is_static(&self) -> bool {
        self.dimensions()
            .all(|dimension| !self.is_dynamic(dimension))
    }

    /// The box [`Space::subspace`] keeps.
    pub(crate) fn subspace(&self, dimensions: &[Dimension]) -> Shape {
        let entries: Vec<_> = dimensions
            .iter()
            .map(|&a| (a, self.extent_raw(a)))
            .collect();
        Shape::new(&entries)
    }

    /// This box with the listed dimensions flipped to `Dynamic`.
    pub(crate) fn with_dynamic(&self, dimensions: &[Dimension]) -> Shape {
        for dimension in dimensions {
            assert!(
                self.contains(*dimension),
                "Space::with_dynamic: {dimension:?} should be a dimension of this space"
            );
        }
        let entries: Vec<_> = self
            .dimensions()
            .map(|a| {
                let extent = if dimensions.contains(&a) {
                    Extent::Dynamic
                } else {
                    self.extent_raw(a)
                };
                (a, extent)
            })
            .collect();
        Shape::new(&entries)
    }

    /// Whether `other` is this box with some one-wide dimensions dropped, order and extents kept.
    pub(crate) fn narrows_to(&self, other: &Shape) -> bool {
        self.dimensions()
            .filter(|&dimension| other.contains(dimension))
            .eq(other.dimensions())
            && self
                .dimensions()
                .last()
                .is_some_and(|dimension| other.contains(dimension))
            && self
                .dimensions()
                .all(|dimension| self.extent(dimension) == other.along(dimension))
    }

    /// This box listed in `held`'s order where `held` spans its dimensions longer than one, the
    /// one-wide ones it leaves out first, as it is otherwise: the box a plane-resident accumulator
    /// writes through, its fragments' rows along its own leading dimensions whatever order the
    /// memory it drains into lists them in.
    pub(crate) fn in_order_of(&self, held: &Shape) -> Shape {
        let one_wide =
            |dimension: &Dimension| matches!(self.extent_raw(*dimension), Extent::Static(1));
        let (shared, left_out): (Vec<_>, Vec<_>) = self
            .dimensions()
            .partition(|&dimension| held.contains(dimension));
        let spanned = shared.len() == held.rank() && left_out.iter().all(one_wide);
        if !spanned {
            return self.clone();
        }
        self.subspace(
            &left_out
                .into_iter()
                .chain(held.dimensions())
                .collect::<Vec<_>>(),
        )
    }

    /// Whether this box divides `other`: along each of its dimensions, its extent divides
    /// `other`'s, one where `other` does not name the dimension.
    pub(crate) fn divides(&self, other: &Shape) -> bool {
        self.dimensions()
            .all(|dimension| other.along(dimension).is_multiple_of(self.along(dimension)))
    }

    /// How many of this box, along each dimension it or a divisor names, the smallest box made of
    /// it that every one of `divisors` divides holds.
    pub(crate) fn counts_whole_for<'a>(
        &self,
        divisors: impl IntoIterator<Item = &'a Shape> + Clone,
    ) -> Shape {
        let mut counts: Vec<(Dimension, Extent)> = Vec::new();
        for dimension in self
            .dimensions()
            .chain(divisors.clone().into_iter().flat_map(Shape::dimensions))
        {
            if counts.iter().all(|&(counted, _)| counted != dimension) {
                let count = self.count_whole_for(divisors.clone(), dimension);
                counts.push((dimension, Extent::Static(count)));
            }
        }
        Shape::new(&counts)
    }

    /// The fewest of this box along `dimension` that every one of `divisors` divides.
    fn count_whole_for<'a>(
        &self,
        divisors: impl IntoIterator<Item = &'a Shape> + Clone,
        dimension: Dimension,
    ) -> usize {
        (1..)
            .find(|count| {
                divisors.clone().into_iter().all(|divisor| {
                    (self.along(dimension) * count).is_multiple_of(divisor.along(dimension))
                })
            })
            .expect("some count of a box should be a multiple of every divisor")
    }

    /// The dimensions in this box but not in `output`: those contracted.
    pub(crate) fn difference<'a>(
        &'a self,
        output: &'a Shape,
    ) -> impl Iterator<Item = Dimension> + 'a {
        self.dimensions()
            .filter(move |&dimension| !output.contains(dimension))
    }

    /// How many contracted values one step consumes off a `width`-wide line of this operand.
    pub(crate) fn contracted_per_step(&self, contracted: &[Dimension], width: usize) -> usize {
        let lined = self.dimension_at(self.rank() - 1);
        let whole_lines = match self.extent_raw(lined) {
            Extent::Static(extent) => extent.is_multiple_of(width),
            Extent::Dynamic => true,
        };
        let sums_lines = width > 1 && contracted.last() == Some(&lined) && whole_lines;
        if sums_lines { width } else { 1 }
    }

    /// The `k` edge this operand contracts over against `output`.
    pub(crate) fn contracted_extent(&self, output: &Shape) -> usize {
        self.difference(output)
            .map(|dimension| self.extent(dimension))
            .product()
    }

    /// Whether `lhs` and `rhs` enumerate their jointly contracted dimensions in the same order.
    pub(crate) fn contraction_agrees(lhs: &Shape, rhs: &Shape, output: &Shape) -> bool {
        let joint = Shape::contracted([lhs, rhs], output);
        let listed = |operand: &Shape| -> SmallVec<[Dimension; MAX_RANK]> {
            operand
                .difference(output)
                .filter(|dimension| joint.contains(dimension))
                .collect()
        };
        listed(lhs) == listed(rhs)
    }

    /// How many slices along `dimension` the box holds: one for every index of its other
    /// dimensions.
    pub(crate) fn slices_along(&self, dimension: Dimension) -> usize {
        self.dimensions()
            .filter(|&other| other != dimension)
            .map(|other| self.extent(other))
            .product()
    }

    /// The widest run along `dimension` that divides both `widest` and this box's extent there.
    pub(crate) fn whole_run(&self, dimension: Dimension, widest: usize) -> usize {
        gcd(widest, self.extent(dimension))
    }
}

#[cfg(test)]
mod tests {
    use crate::*;

    const M: Dimension = Dimension(0);
    const K: Dimension = Dimension(2);

    /// A dimension the box does not name reaches one.
    #[test]
    fn a_box_reaches_one_along_a_dimension_it_does_not_name() {
        assert_eq!(Space::new(&[(K, 16)]).shape().along(M), 1);
    }

    /// A zero-long tile counts nothing, whatever the box.
    #[test]
    fn a_box_counts_no_zero_long_tile() {
        let window = Space::new(&[(K, 16)]);
        assert_eq!(
            window.shape().count_along(K, Space::new(&[(K, 0)]).shape()),
            None
        );
    }

    /// A box that drops a dimension longer than one does not narrow to the rest.
    #[test]
    fn a_box_does_not_narrow_past_a_dropped_long_dimension() {
        let wide = Space::new(&[(M, 2), (K, 16)]);
        assert!(!wide.shape().narrows_to(Space::new(&[(K, 16)]).shape()));
    }

    /// A box that drops only one-wide dimensions narrows to the rest.
    #[test]
    fn a_box_narrows_past_a_dropped_one_wide_dimension() {
        let wide = Space::new(&[(M, 1), (K, 16)]);
        assert!(wide.shape().narrows_to(Space::new(&[(K, 16)]).shape()));
    }

    /// A box keeps its order where `held` leaves out a dimension longer than one.
    #[test]
    fn a_box_keeps_its_order_where_the_held_box_leaves_a_long_dimension_out() {
        let shape = Space::new(&[(M, 2), (K, 16)]);
        let held = Space::new(&[(K, 16)]);
        assert_eq!(
            shape.shape().in_order_of(held.shape()),
            shape.shape().clone()
        );
    }

    /// A box lists its dimensions in `held`'s order, the one-wide ones left out first.
    #[test]
    fn a_box_takes_the_held_order_where_it_leaves_out_only_one_wide_dimensions() {
        let n = Dimension(1);
        let shape = Space::new(&[(K, 16), (M, 1), (n, 4)]);
        let held = Space::new(&[(n, 4), (K, 16)]);
        let ordered = shape.shape().in_order_of(held.shape());
        assert_eq!(ordered.dimensions().collect::<Vec<_>>(), [M, n, K]);
    }

    /// A line wider than one sums its values where it runs along the last contracted dimension.
    #[test]
    fn a_line_along_the_last_contracted_dimension_sums_its_width() {
        let lhs = Space::new(&[(M, 8), (K, 16)]);
        assert_eq!(lhs.shape().contracted_per_step(&[K], 4), 4);
    }

    /// A line across the contraction consumes one contracted value a step.
    #[test]
    fn a_line_across_the_contraction_consumes_one_value() {
        let lhs = Space::new(&[(K, 16), (M, 8)]);
        assert_eq!(lhs.shape().contracted_per_step(&[K], 4), 1);
    }

    /// The widest whole run is the gcd of the widest line and the extent.
    #[test]
    fn a_whole_run_divides_the_extent() {
        assert_eq!(Space::new(&[(K, 12)]).shape().whole_run(K, 8), 4);
    }
}
