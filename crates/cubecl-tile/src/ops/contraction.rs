//! Where a contraction reads its operands: each operand's coordinate from the output's and the
//! reduced dimensions', which matmul, `product` and `reduce` all resolve the same way.

use crate::algebra::constant::{Integer, IntegerExpand};
use cubecl::prelude::*;
use cubecl_std::tensor::layout::CoordsDyn;

use crate::space::base::Space;
use crate::space::coords::Coords;
use crate::space::dimension::Dimension;

/// What the output's coordinates handed to [`resolve_nd_coords`] count along the innermost
/// dimension.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AccCoords {
    /// Cells, divided by the operand's width there.
    Cells,
    /// Lines already, read as they are.
    Lines,
}

/// The coordinate `operand` is read at, one entry per dimension of its space: from `acc_coords`
/// (indexed by `acc.position(dimension)`), from `reduce_coords`, or zero for a routed dimension.
/// The innermost dimension is divided by `width`, except an acc coordinate already counted in lines
/// ([`AccCoords::Lines`]).
#[cube]
// `#[cube]` converts each comptime argument with `From`, which gives no `&[Dimension]` from a
// `&Vec`.
#[allow(clippy::ptr_arg)]
pub fn resolve_nd_coords(
    #[comptime] operand: &Space,
    #[comptime] acc: &Space,
    #[comptime] reduce: &Vec<Dimension>,
    acc_coords: &Coords<u32>,
    reduce_coords: &Coords<u32>,
    #[comptime] width: usize,
    #[comptime] acc_counts: AccCoords,
) -> CoordsDyn {
    let operand_rank = operand.rank();
    let mut out = CoordsDyn::new();

    #[unroll]
    for p in 0..operand_rank {
        let dimension = operand.dimension_at(p);
        let in_acc = acc.contains(dimension);
        let raw_coord = coord_along(acc, reduce, acc_coords, reduce_coords, dimension);
        let divides = comptime!(
            p == operand_rank - 1 && width > 1 && (acc_counts == AccCoords::Cells || !in_acc)
        );
        let coord = if divides {
            raw_coord.divided_by(comptime!(width as u32))
        } else {
            raw_coord
        };
        out.push(coord);
    }

    out
}

/// The coordinate of `dimension`: from `acc_coords` where `acc` holds it, otherwise from
/// [`reduce_coord`].
#[cube]
#[allow(clippy::ptr_arg)]
pub fn coord_along(
    #[comptime] acc: &Space,
    #[comptime] reduce: &Vec<Dimension>,
    acc_coords: &Coords<u32>,
    reduce_coords: &Coords<u32>,
    #[comptime] dimension: Dimension,
) -> u32 {
    let in_acc = acc.contains(dimension);
    if in_acc {
        acc_coords.at(acc.position(dimension))
    } else {
        reduce_coord(reduce, dimension, reduce_coords)
    }
}

/// The coordinate `reduce_coords` holds for `dimension`, or zero for a dimension `reduce` does not
/// hold: one routed past the contraction.
#[cube]
#[allow(clippy::ptr_arg)]
fn reduce_coord(
    #[comptime] reduce: &Vec<Dimension>,
    #[comptime] dimension: Dimension,
    reduce_coords: &Coords<u32>,
) -> u32 {
    match comptime!(reduce.iter().position(|&r| r == dimension)) {
        Some(pos) => reduce_coords.at(comptime!(pos)),
        None => 0u32,
    }
}
