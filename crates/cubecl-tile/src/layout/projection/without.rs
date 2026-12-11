//! The pass over a projection's axes that drops one dimension's own axis
//! ([`Projection::without`](crate::Projection::without)).

use cubecl::zspace::SmallVec;

use crate::Dimension;
use crate::layout::projection::axis_map::PhysicalAxisMap;
use crate::space::base::MAX_RANK;

/// `physical` without `axis`, and `dimensions` without `dimension`, which that axis carried
/// alone: the others in order.
pub fn axes_without(
    physical: &[PhysicalAxisMap],
    dimensions: &[Dimension],
    axis: usize,
    dimension: Dimension,
) -> (
    SmallVec<[PhysicalAxisMap; MAX_RANK]>,
    SmallVec<[Dimension; MAX_RANK]>,
) {
    let axes = physical
        .iter()
        .enumerate()
        .filter(|&(at, _)| at != axis)
        .map(|(_, map)| map.clone())
        .collect();
    let kept = dimensions
        .iter()
        .copied()
        .filter(|&other| other != dimension)
        .collect();
    (axes, kept)
}
