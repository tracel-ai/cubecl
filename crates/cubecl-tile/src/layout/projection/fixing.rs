//! The pass over a projection's axes that holds one of its dimensions at an index
//! ([`Projection::fixing`](crate::Projection::fixing)).

use cubecl::zspace::SmallVec;

use crate::{Dimension, MAX_RANK, PhysicalAxisMap};

/// `physical` with `dimension` held at `index` on every axis ([`PhysicalAxisMap::fixed`]), those
/// left addressing only that index dropped, and `dimensions` without it.
pub(super) fn fixed_axes(
    physical: &[PhysicalAxisMap],
    dimensions: &[Dimension],
    dimension: Dimension,
    index: usize,
) -> (
    SmallVec<[PhysicalAxisMap; MAX_RANK]>,
    SmallVec<[Dimension; MAX_RANK]>,
) {
    let axes = physical
        .iter()
        .filter_map(|map| map.fixed(dimension, index))
        .collect();
    let kept = dimensions
        .iter()
        .copied()
        .filter(|&other| other != dimension)
        .collect();
    (axes, kept)
}
