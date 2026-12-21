//! One dimension's size ([`Extent`]) and every dimension's at once ([`Shape`]).

use cubecl::zspace::SmallVec;

use crate::Dimension;
use crate::algebra::gcd;
use crate::space::base::MAX_RANK;
use crate::space::dimension::DimensionMap;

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

    /// As [`Space::is_dynamic`](crate::Space::is_dynamic).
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
/// Every function that reads an extent's comptime size reads a `Static` one,
/// of a dimension the shape holds.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Shape {
    /// Each dimension's extent: a Keyed Usage by dimension, a Position Usage by index, and an
    /// Arrival Usage for the canonical order.
    pub extents: DimensionMap<Extent>,
}

impl Shape {
    /// As [`Space::rank`](crate::Space::rank).
    pub fn rank(&self) -> usize {
        self.extents.len()
    }

    /// As [`Space::dimension_at`](crate::Space::dimension_at).
    pub fn dimension_at(&self, i: usize) -> Dimension {
        self.extents.dimension_at(i)
    }

    /// As [`Space::position`](crate::Space::position).
    pub fn position(&self, dimension: Dimension) -> usize {
        self.extents.position(dimension)
    }

    /// As [`Space::contains`](crate::Space::contains).
    pub fn contains(&self, dimension: Dimension) -> bool {
        self.extents.contains(dimension)
    }

    /// As [`Space::dimensions`](crate::Space::dimensions).
    pub fn dimensions(&self) -> impl Iterator<Item = Dimension> + '_ {
        self.extents.dimensions()
    }

    /// As [`Space::extent`](crate::Space::extent).
    pub fn extent(&self, dimension: Dimension) -> usize {
        self.extent_raw(dimension).get()
    }

    /// As [`Space::extent_at`](crate::Space::extent_at).
    pub fn extent_at(&self, i: usize) -> usize {
        self.extent(self.dimension_at(i))
    }

    pub fn is_dynamic(&self, dimension: Dimension) -> bool {
        self.extent_raw(dimension).is_dynamic()
    }

    /// As [`Space::extents`](crate::Space::extents).
    pub fn static_extents(&self) -> impl Iterator<Item = (Dimension, usize)> + '_ {
        self.dimensions()
            .map(|dimension| (dimension, self.extent(dimension)))
    }

    /// As [`Space::along`](crate::Space::along).
    pub fn along(&self, dimension: Dimension) -> usize {
        if self.contains(dimension) {
            return self.extent(dimension);
        }
        1
    }

    /// As [`Space::count_along`](crate::Space::count_along).
    pub fn count_along(&self, dimension: Dimension, tile: &Shape) -> Option<usize> {
        let (whole, part) = (self.along(dimension), tile.along(dimension));
        if whole == 0 {
            return None;
        }
        whole.is_multiple_of(part).then(|| whole / part)
    }

    /// As [`Space::tiles`](crate::Space::tiles).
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

    /// As [`Space::cells`](crate::Space::cells).
    pub fn cells(&self) -> usize {
        self.dimensions()
            .map(|dimension| self.extent(dimension))
            .product()
    }

    /// As [`Space::merge`](crate::Space::merge).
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

    /// As [`Space::contracted`](crate::Space::contracted).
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
    /// As [`Space::from_extents`](crate::Space::from_extents).
    pub fn new(extents: &[(Dimension, Extent)]) -> Self {
        Shape {
            extents: DimensionMap::new(extents),
        }
    }

    /// As [`Space::runtime_extent_at`](crate::Space::runtime_extent_at).
    pub fn extent_raw(&self, dimension: Dimension) -> Extent {
        self.extents.get(dimension)
    }

    /// Every dimension is [`Static`](Extent::Static), so a walk over it is fully comptime.
    pub fn is_static(&self) -> bool {
        self.dimensions()
            .all(|dimension| !self.is_dynamic(dimension))
    }

    /// As [`Space::subspace`](crate::Space::subspace).
    pub fn subspace(&self, dimensions: &[Dimension]) -> Shape {
        let entries: Vec<_> = dimensions
            .iter()
            .map(|&a| (a, self.extent_raw(a)))
            .collect();
        Shape::new(&entries)
    }

    /// As [`Space::with_dynamic`](crate::Space::with_dynamic).
    pub fn with_dynamic(&self, dimensions: &[Dimension]) -> Shape {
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

    /// Whether `other` is this space with some one-wide dimensions dropped, order and extents kept.
    pub fn narrows_to(&self, other: &Shape) -> bool {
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

    /// As [`Space::in_order_of`](crate::Space::in_order_of).
    pub fn in_order_of(&self, held: &Shape) -> Shape {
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
    pub fn divides(&self, other: &Shape) -> bool {
        self.dimensions()
            .all(|dimension| other.along(dimension).is_multiple_of(self.along(dimension)))
    }

    /// How many of this box, along each dimension it or a divisor names, the smallest box made of
    /// it that every one of `divisors` divides holds.
    ///
    /// # Assumptions
    ///
    /// This box and every divisor have a positive extent along each dimension they name.
    ///
    /// # Panics
    ///
    /// Where an extent breaks that Assumption, or the count along a dimension overflows a
    /// `usize`.
    pub fn counts_whole_for<'a>(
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

    /// The dimensions in this space but not in `output`: those contracted.
    pub fn difference<'a>(&'a self, output: &'a Shape) -> impl Iterator<Item = Dimension> + 'a {
        self.dimensions()
            .filter(move |&dimension| !output.contains(dimension))
    }

    /// How many contracted values one step consumes off a `width`-wide line of this operand.
    pub fn contracted_per_step(&self, contracted: &[Dimension], width: usize) -> usize {
        let lined = self.dimension_at(self.rank() - 1);
        let trailing_extent = self.trailing_contracted_extent(contracted);
        let whole_lines = match trailing_extent {
            Extent::Static(extent) => extent.is_multiple_of(width),
            Extent::Dynamic => true,
        };
        let sums_lines = width > 1 && contracted.last() == Some(&lined) && whole_lines;
        if sums_lines { width } else { 1 }
    }

    /// The `k` edge this operand contracts over against `output`.
    pub fn contracted_extent(&self, output: &Shape) -> usize {
        self.difference(output)
            .map(|dimension| self.extent(dimension))
            .product()
    }

    /// Whether `lhs` and `rhs` enumerate their jointly contracted dimensions in the same order.
    pub fn contraction_agrees(lhs: &Shape, rhs: &Shape, output: &Shape) -> bool {
        let joint = Shape::contracted([lhs, rhs], output);
        let listed = |operand: &Shape| -> SmallVec<[Dimension; MAX_RANK]> {
            operand
                .difference(output)
                .filter(|dimension| joint.contains(dimension))
                .collect()
        };
        listed(lhs) == listed(rhs)
    }

    /// How many slices along `dimension` the space holds: one for every index of its other
    /// dimensions. The extent of `dimension` itself may be one a walk has yet to cut, which only
    /// the launch knows.
    pub fn slices_along(&self, dimension: Dimension) -> usize {
        self.dimensions()
            .filter(|&other| other != dimension)
            .map(|other| self.extent(other))
            .product()
    }

    /// The widest run along `dimension` that divides both `widest` and this space's extent there:
    /// the widest line a buffer read in boxes of this space can hold without a box starting
    /// mid-line.
    pub fn whole_run(&self, dimension: Dimension, widest: usize) -> usize {
        gcd(widest, self.extent(dimension))
    }
}

impl Shape {
    /// The fewest of this box along `dimension` that every one of `divisors` divides: the least
    /// common multiple of what each divisor needs.
    ///
    /// # Assumptions
    ///
    /// This box and every divisor have a positive extent along `dimension`, and that least common
    /// multiple fits a `usize`.
    fn count_whole_for<'a>(
        &self,
        divisors: impl IntoIterator<Item = &'a Shape> + Clone,
        dimension: Dimension,
    ) -> usize {
        let own = self.along(dimension);
        assert!(
            own > 0,
            "Shape::count_whole_for: a box should reach a positive extent along {dimension:?}"
        );
        divisors.into_iter().fold(1usize, |count, divisor| {
            let d = divisor.along(dimension);
            assert!(
                d > 0,
                "Shape::count_whole_for: a divisor should reach a positive extent along \
                 {dimension:?}, as no positive multiple of {own} is divisible by 0"
            );
            let need = d / gcd(own, d);
            (count / gcd(count, need))
                .checked_mul(need)
                .expect("the count of a box every divisor divides should fit a usize")
        })
    }
}

impl Shape {
    /// The product of the contiguous trailing dimensions of `self` that belong to `contracted`,
    /// or [`Extent::Dynamic`] if any of them is dynamic.
    fn trailing_contracted_extent(&self, contracted: &[Dimension]) -> Extent {
        let mut product: usize = 1;
        for p in (0..self.rank()).rev() {
            let dim = self.dimension_at(p);
            if !contracted.contains(&dim) {
                break;
            }
            match self.extent_raw(dim) {
                Extent::Static(extent) => product *= extent,
                Extent::Dynamic => return Extent::Dynamic,
            }
        }
        Extent::Static(product)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::base::Space;
    use crate::space::dimension::Dimension;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);
    const R: Dimension = Dimension(3);
    // Two independent batch dimensions, a second contracted dimension and one a walk routes.
    const B0: Dimension = Dimension(4);
    const B1: Dimension = Dimension(5);
    const K2: Dimension = Dimension(6);
    const EXPERT: Dimension = Dimension(7);

    /// The box a static space of `extents` spans.
    fn shape(extents: &[(Dimension, usize)]) -> Shape {
        Space::new(extents).shape().clone()
    }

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

    /// A multi-block line spanning contiguous trailing contracted dimensions sums its full width
    /// when it divides their combined extent.
    #[test]
    fn a_multi_dim_contracted_line_sums_its_width() {
        let kb = Dimension(10);
        let ki = Dimension(11);
        let rhs = Space::new(&[(N, 8), (kb, 4), (ki, 16)]);
        assert_eq!(rhs.shape().contracted_per_step(&[kb, ki], 32), 32);
        assert_eq!(rhs.shape().contracted_per_step(&[kb, ki], 48), 1);
    }

    /// The widest whole run is the gcd of the widest line and the extent.
    #[test]
    fn a_whole_run_divides_the_extent() {
        assert_eq!(Space::new(&[(K, 12)]).shape().whole_run(K, 8), 4);
    }

    /// A dimension the space does not have would be dropped silently, leaving the kernel
    /// specialized along the dimension the caller meant to free.
    #[test]
    #[should_panic(expected = "should be a dimension of this space")]
    fn dynamic_along_an_unknown_dimension_panics() {
        let _ = shape(&[(M, 4), (N, 4)]).with_dynamic(&[R]);
    }

    /// A box holds its tiles side by side, one serving every position along a dimension it does
    /// not name.
    #[test]
    fn a_box_counts_the_tiles_it_holds() {
        let region = shape(&[(K, 16), (N, 16)]);
        let tiles = [
            shape(&[(K, 8)]),
            shape(&[(K, 16), (N, 16)]),
            shape(&[(K, 16), (N, 2)]),
        ];
        assert_eq!(tiles.map(|tile| region.tiles(&tile)), [2, 1, 8]);
    }

    /// A box divides another whose extent it divides along each of its own dimensions, whatever
    /// the other's along the rest.
    #[test]
    fn a_box_divides_along_its_own_dimensions() {
        let tile = shape(&[(K, 8)]);
        assert!(tile.divides(&shape(&[(N, 3), (K, 16)])));
    }

    /// A box a whole number of tiles long counts them.
    #[test]
    fn a_box_whole_tiles_long_counts_them() {
        let window = shape(&[(K, 64)]);
        assert_eq!(window.count_along(K, &shape(&[(K, 16)])), Some(4));
    }

    /// A box that cuts a tile short counts none.
    #[test]
    fn a_box_that_cuts_a_tile_short_counts_none() {
        let step = shape(&[(K, 16)]);
        assert_eq!(step.count_along(K, &shape(&[(K, 32)])), None);
    }

    /// A dimension the other box does not name is one wide, which only a box one wide divides.
    #[test]
    fn a_box_divides_no_box_lacking_a_dimension_it_reaches() {
        let tile = shape(&[(N, 2), (K, 8)]);
        assert!(!tile.divides(&shape(&[(K, 16)])));
    }

    /// A matmul's `k` is its one contracted dimension.
    #[test]
    fn a_matmul_contracts_its_one_dimension() {
        let lhs = shape(&[(M, 8), (K, 4)]);
        let out = shape(&[(M, 8), (N, 8)]);
        assert_eq!(lhs.contracted_extent(&out), 4);
    }

    /// A convolution's `k` is taps times channels.
    #[test]
    fn a_convolution_contracts_taps_times_channels() {
        let lhs = shape(&[(M, 8), (R, 3), (K, 4)]);
        let out = shape(&[(M, 8), (N, 8)]);
        assert_eq!(lhs.contracted_extent(&out), 12);
    }

    /// Contracting nothing is `k = 1`.
    #[test]
    fn contracting_nothing_is_a_unit_depth() {
        let lhs = shape(&[(M, 8), (N, 8)]);
        let out = shape(&[(M, 8), (N, 8)]);
        assert_eq!(lhs.contracted_extent(&out), 1);
    }

    /// Same contraction order on both operands.
    #[test]
    fn operands_listing_one_contraction_order_agree() {
        let lhs = shape(&[(M, 8), (R, 3), (K, 4)]);
        let rhs = shape(&[(R, 3), (K, 4), (N, 8)]);
        let out = shape(&[(M, 8), (N, 8)]);
        assert!(Shape::contraction_agrees(&lhs, &rhs, &out));
    }

    /// A permuted contraction order disagrees.
    #[test]
    fn a_permuted_contraction_order_disagrees() {
        let lhs = shape(&[(M, 8), (R, 3), (K, 4)]);
        let rhs = shape(&[(K, 4), (R, 3), (N, 8)]);
        let out = shape(&[(M, 8), (N, 8)]);
        assert!(!Shape::contraction_agrees(&lhs, &rhs, &out));
    }

    #[test]
    fn merge_assembles_two_batch_broadcast() {
        // lhs carries B0, rhs carries B1; each omits (broadcasts) the other's batch dimension.
        // The merge rebuilds the full {B0, B1, M, N, K} operation space.
        let lhs = shape(&[(B0, 4), (M, 16), (K, 8)]);
        let rhs = shape(&[(B1, 3), (K, 8), (N, 4)]);
        let out = shape(&[(B0, 4), (B1, 3), (M, 16), (N, 4)]);

        let merged = Shape::merge([&out, &lhs, &rhs]);
        assert_eq!(merged.rank(), 5);
        assert_eq!(merged.extent(B0), 4);
        assert_eq!(merged.extent(B1), 3);
        assert_eq!(merged.extent(K), 8);
        // First-appearance order: out's dimensions lead, K (only on the operands) comes last.
        assert_eq!(merged.dimension_at(0), B0);
        assert_eq!(merged.dimension_at(1), B1);
        assert_eq!(merged.dimension_at(4), K);
    }

    #[test]
    fn merge_shared_size_one_dimension_broadcasts() {
        // A shared dimension where one side is size 1 broadcasts to the other (numpy rule).
        let lhs = shape(&[(B0, 1), (M, 16)]);
        let rhs = shape(&[(B0, 4), (M, 16)]);
        assert_eq!(Shape::merge([&lhs, &rhs]).extent(B0), 4);
    }

    #[test]
    fn merge_omitted_dimension_broadcasts_wholesale() {
        let lhs = shape(&[(B0, 12), (M, 16), (K, 8)]);
        let rhs = shape(&[(K, 8), (N, 4)]);

        let merged = Shape::merge([&lhs, &rhs]);
        assert!(merged.contains(B0));
        assert_eq!(merged.extent(B0), 12);
    }

    #[test]
    fn merge_plain_shared_dimension_agrees() {
        let lhs = shape(&[(M, 16), (K, 8)]);
        let rhs = shape(&[(K, 8), (N, 4)]);
        let merged = Shape::merge([&lhs, &rhs]);
        assert_eq!(merged.extent(K), 8);
        assert_eq!(merged.rank(), 3);
    }

    #[test]
    #[should_panic(expected = "conflicting extents")]
    fn merge_conflicting_extent_panics() {
        let lhs = shape(&[(M, 16), (K, 8)]);
        let rhs = shape(&[(K, 4), (N, 4)]); // K disagrees: 8 vs 4
        let _ = Shape::merge([&lhs, &rhs]);
    }

    /// A routed dimension, as the leaf sees it: it holds one value, only the rhs spans it, and the
    /// output does not carry it. It pairs with nothing and contracts nothing, so it is not one of
    /// the contracted dimensions, and the fastest one is the one both operands line along.
    #[test]
    fn a_routed_dimension_is_not_contracted() {
        let lhs = shape(&[(M, 1), (K, 8)]);
        let rhs = shape(&[(EXPERT, 1), (N, 4), (K, 8)]);
        let out = shape(&[(M, 1), (N, 4)]);
        assert_eq!(&Shape::contracted([&lhs, &rhs], &out)[..], &[K]);
    }

    /// An rhs-only dimension holding more than one value is a contraction the walk has to step,
    /// and stays.
    #[test]
    fn a_dimension_one_operand_spans_is_contracted_while_it_varies() {
        let lhs = shape(&[(M, 1), (K, 8)]);
        let rhs = shape(&[(EXPERT, 3), (N, 4), (K, 8)]);
        let out = shape(&[(M, 1), (N, 4)]);
        assert_eq!(&Shape::contracted([&lhs, &rhs], &out)[..], &[K, EXPERT]);
    }

    /// A one-tap window on both dimensions of a separable filter, as nearest interpolation
    /// contracts: every operand spans both dimensions, so both stay, and each factor keeps the
    /// dimension it names by position.
    #[test]
    fn a_one_value_dimension_every_operand_spans_is_contracted() {
        let weights = shape(&[(M, 4), (K, 1), (K2, 1)]);
        let input = shape(&[(M, 4), (K, 1), (K2, 1), (N, 4)]);
        let out = shape(&[(M, 4), (N, 4)]);
        assert_eq!(&Shape::contracted([&weights, &input], &out)[..], &[K, K2]);
    }

    #[test]
    #[should_panic(expected = "a box should reach a positive extent")]
    fn count_whole_for_refuses_an_empty_box() {
        shape(&[(M, 0)]).count_whole_for([&shape(&[(M, 4)])], M);
    }

    /// Coprime divisors need their product, found without counting up to it.
    #[test]
    fn count_whole_for_coprime_divisors_is_their_product() {
        let (d1, d2) = (shape(&[(M, 997)]), shape(&[(M, 991)]));
        assert_eq!(shape(&[(M, 1)]).count_whole_for([&d1, &d2], M), 997 * 991);
    }
}
