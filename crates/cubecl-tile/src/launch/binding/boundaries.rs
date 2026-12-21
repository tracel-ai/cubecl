//! Where the [`Arg`](super::Arg) builder lands the bounds-check ([`Boundaries`]).

use crate::space::base::MAX_RANK;
use cubecl::zspace::SmallVec;

use crate::operand::boundary::Boundary;
use crate::operand::boundary::BoundaryPolicy;
use crate::operand::decline::Decline;
use crate::{Dimension, Projection, Space};

/// Where the bounds-check lands: on the coordinate dimensions that can leave the buffer, only
/// those.
pub struct Boundaries {
    /// One mode per coordinate dimension; empty when nothing is checked.
    pub modes: SmallVec<[Option<Boundary>; MAX_RANK]>,
}

impl Boundaries {
    /// `concrete` is the launch's real-extent space and `overhangs` the dimensions its tiles reach
    /// past: this launch's, or under [`AnyExtent`](BoundaryPolicy::AnyExtent) those any extent
    /// could.
    pub fn new(
        policy: Option<BoundaryPolicy>,
        projection: &Projection,
        addressed: &[Dimension],
        concrete: &Space,
        overhangs: &[Dimension],
        width: usize,
    ) -> Result<Self, Decline> {
        let coord_rank = projection.coordinate_rank();
        if coord_rank == 0 {
            return Err(Decline::NoCoordinate);
        }
        // Most operands check nothing, and the untiled map below is the costly part.
        let Some(boundary) = Self::mode(policy, projection, addressed, concrete, overhangs) else {
            return Ok(Boundaries {
                modes: SmallVec::new(),
            });
        };
        let coords = projection.untiled();

        // Whether coordinate dimension `pa` is always in bounds: it is one or more concrete
        // dimensions laid end to end (like `K = KB·16 + KI`), and the tiles reach past none of
        // them.
        let settled = |pa: usize| {
            coords
                .physical_axis(pa)
                .as_stated()
                .flattened_dimensions(concrete)
                .is_some_and(|dimensions| {
                    dimensions
                        .iter()
                        .all(|dimension| !overhangs.contains(dimension))
                })
        };

        // Whether coordinate dimension `pa` is checked whole lines at a time without clipping one:
        // the map never reaches below its start, and every vector line lies wholly before the edge
        // or wholly past it. For a single concrete dimension, `width` divides its extent; for
        // flattened dimensions (finest first), every dimension finer than the coarsest is settled
        // and their combined stride is a positive multiple of `width`, so no line crosses a coarse
        // edge. Only a zeroing mask is tested a line at a time, as a clamp moves each element; and
        // only one this launch's extent decides, since under `AnyExtent` the kernel serves extents
        // the width need not divide.
        let one_extent = !matches!(policy, Some(BoundaryPolicy::AnyExtent(_)));
        let whole_lines = |pa: usize| {
            one_extent
                && boundary.masks()
                && !projection.may_underflow()
                && coords
                    .physical_axis(pa)
                    .as_stated()
                    .flattened_dimensions(concrete)
                    .is_some_and(|dimensions| match dimensions.as_slice() {
                        [dimension] => concrete.extent(*dimension).is_multiple_of(width),
                        [inner @ .., _outer] if !inner.is_empty() => {
                            inner.iter().all(|dimension| !overhangs.contains(dimension))
                                && inner
                                    .iter()
                                    .try_fold(1usize, |stride, &dimension| {
                                        stride.checked_mul(concrete.extent(dimension))
                                    })
                                    .is_some_and(|stride| {
                                        stride > 0 && stride.is_multiple_of(width)
                                    })
                        }
                        _ => false,
                    })
        };

        let innermost = coord_rank - 1;
        if width > 1 && !settled(innermost) && !whole_lines(innermost) {
            return Err(Decline::UncheckableVectorEdge);
        }

        let modes: SmallVec<[Option<Boundary>; MAX_RANK]> = (0..coord_rank)
            .map(|pa| if settled(pa) { None } else { Some(boundary) })
            .collect();
        Ok(Self::of_modes(modes))
    }
}

impl Boundaries {
    /// The mode: the stated policy, else, where the operand overhangs or underflows, the boundary
    /// [`AnyExtent`](BoundaryPolicy::AnyExtent) states or [`Boundary::Zero`].
    fn mode(
        policy: Option<BoundaryPolicy>,
        projection: &Projection,
        addressed: &[Dimension],
        concrete: &Space,
        overhangs: &[Dimension],
    ) -> Option<Boundary> {
        match policy {
            Some(BoundaryPolicy::Unchecked) => None,
            Some(BoundaryPolicy::Every(boundary)) => Some(boundary),
            Some(BoundaryPolicy::AnyExtent(boundary) | BoundaryPolicy::Overhanging(boundary)) => {
                Self::where_reached(boundary, projection, addressed, concrete, overhangs)
            }
            None => Self::where_reached(Boundary::Zero, projection, addressed, concrete, overhangs),
        }
    }

    /// `boundary` where the operand overhangs or underflows, no mode otherwise.
    fn where_reached(
        boundary: Boundary,
        projection: &Projection,
        addressed: &[Dimension],
        concrete: &Space,
        overhangs: &[Dimension],
    ) -> Option<Boundary> {
        let overhangs = addressed
            .iter()
            .filter(|&&dimension| concrete.contains(dimension))
            .any(|dimension| overhangs.contains(dimension));
        if overhangs || projection.may_underflow() {
            Some(boundary)
        } else {
            None
        }
    }

    /// The boundaries of one mode per coordinate dimension in `modes`; "nothing is checked" has
    /// one form: the empty list.
    fn of_modes(modes: SmallVec<[Option<Boundary>; MAX_RANK]>) -> Self {
        if modes.iter().any(Option::is_some) {
            Boundaries { modes }
        } else {
            Boundaries {
                modes: SmallVec::new(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{PhysicalAxisMap, Scale};

    const OH: Dimension = Dimension(0);
    const RH: Dimension = Dimension(1);
    const CI: Dimension = Dimension(2);

    #[test]
    fn a_backward_map_with_no_policy_zeroes_its_spatial_dimension_only() {
        let p = Projection::new(
            &[OH, RH, CI],
            &[
                PhysicalAxisMap::scaled(&[(OH, Scale::Static(1)), (RH, Scale::Static(-1))])
                    .shifted(1),
                PhysicalAxisMap::of(CI),
            ],
        );
        let concrete = Space::new(&[(OH, 8), (RH, 3), (CI, 4)]);
        let boundaries = Boundaries::new(None, &p, &[OH, RH, CI], &concrete, &[], 1).unwrap();
        assert_eq!(boundaries.modes.as_slice(), &[Some(Boundary::Zero), None]);
    }

    #[test]
    fn a_flattened_outer_overhang_checks_whole_lines_when_inner_stride_divides_width() {
        const M: Dimension = Dimension(0);
        const KB: Dimension = Dimension(1);
        const KI: Dimension = Dimension(2);
        let p = Projection::new(
            &[M, KB, KI],
            &[
                PhysicalAxisMap::of(M),
                PhysicalAxisMap::affine(&[(KB, 32), (KI, 1)]),
            ],
        );
        let concrete = Space::new(&[(M, 4), (KB, 90), (KI, 32)]);

        let ok = Boundaries::new(None, &p, &[M, KB, KI], &concrete, &[KB], 8).unwrap();
        assert_eq!(ok.modes.as_slice(), &[None, Some(Boundary::Zero)]);

        // An inner overhang can wrap across the block boundary and cut a line.
        assert_eq!(
            Boundaries::new(None, &p, &[M, KB, KI], &concrete, &[KI], 8).err(),
            Some(Decline::UncheckableVectorEdge)
        );

        // An inner stride that `width` does not divide can straddle the coarse edge.
        let narrow_inner = Projection::new(
            &[M, KB, KI],
            &[
                PhysicalAxisMap::of(M),
                PhysicalAxisMap::affine(&[(KB, 12), (KI, 1)]),
            ],
        );
        let narrow_concrete = Space::new(&[(M, 4), (KB, 90), (KI, 12)]);
        assert_eq!(
            Boundaries::new(
                None,
                &narrow_inner,
                &[M, KB, KI],
                &narrow_concrete,
                &[KB],
                8
            )
            .err(),
            Some(Decline::UncheckableVectorEdge)
        );
    }
}
