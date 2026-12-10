//! How one dimension of a walk's space is distributed at its level, and where an instance finds its
//! own position.

use cubecl::prelude::*;

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::space::coords::Coords;
use crate::space::extent::Extent;
use crate::space::partition::compute_scope::ComputeScope;
use crate::space::partition::count::Count;
use crate::space::partition::cube_axis::CubeAxis;
use crate::space::partition::spread::Spread;
use crate::{Dimension, Level, Space};

/// One dimension of a level: walked whole by every instance, or distributed over the level's scope.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum DimensionDistribution {
    /// Every instance steps the whole grid along this dimension.
    Walked,
    /// The grid is distributed over the scope's instances ([`Distribution`]).
    Distributed(Distribution),
}

/// How a dimension's grid is distributed over a level's scope.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Distribution {
    /// The scope whose instances take the tiles.
    pub scope: ComputeScope,
    /// The grid axis a cube level's dimension rides.
    pub cube_axis: Option<CubeAxis>,
    pub spread: Spread,
    /// Who the dimension's tiles are dealt to.
    pub workers: Workers,
    /// Whether the host proved every worker's run whole, so the kernel skips clamping it.
    pub divides: bool,
    /// The later dimensions sharing this dimension's hardware dimension.
    pub inner: Vec<usize>,
    /// The instance weight of same-dimension dimensions inside this one that the space does not
    /// span.
    pub unspanned: usize,
    /// Which of the two jointly decoded in-plane positions this dimension takes, when swizzled.
    pub swizzled: Option<usize>,
}

/// Who a distributed dimension's tiles are dealt to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Workers {
    /// One instance of the scope per tile of the grid.
    Grid,
    /// This many workers, each taking a run of tiles ([`AllAcross`](Count::AllAcross)).
    Across(usize),
    /// The units of one instance of `within`, taking the tiles in turns
    /// ([`InTurns`](Count::InTurns)), `units` of them where the launch states it, the cube's last
    /// `fillers` planes' alone where it sets them aside.
    Units {
        within: ComputeScope,
        units: Option<usize>,
        fillers: usize,
    },
}

impl DimensionDistribution {
    /// How `level` distributes dimension `p` of `space`.
    pub fn new(
        level: &Level,
        space: &Space,
        p: usize,
        swizzled: Option<(usize, usize)>,
    ) -> DimensionDistribution {
        let dimension = space.dimension_at(p);
        if !level.distributes(dimension) {
            return DimensionDistribution::Walked;
        }
        let cube_axis = level.cube_axis(dimension);
        DimensionDistribution::Distributed(Distribution {
            scope: level
                .coverage()
                .scope()
                .expect("a level that distributes a dimension should distribute it over a scope"),
            cube_axis,
            spread: level.cut(dimension).spread,
            workers: match level.cut(dimension).count {
                Count::AllAcross(workers) => Workers::Across(workers),
                Count::InTurns { within, units, .. } => Workers::Units {
                    within,
                    units,
                    fillers: level.fillers(),
                },
                Count::Stated(_) | Count::All => Workers::Grid,
            },
            divides: DimensionDistribution::divides(level, space, dimension),
            inner: level
                .dimensions()
                .skip_while(|&a| a != dimension)
                .skip(1)
                .filter(|&a| {
                    space.contains(a) && level.distributes(a) && level.cube_axis(a) == cube_axis
                })
                .map(|a| space.position(a))
                .collect(),
            unspanned: DimensionDistribution::unspanned_weight(level, space, dimension),
            swizzled: match swizzled {
                Some((x, _)) if x == p => Some(0),
                Some((_, y)) if y == p => Some(1),
                _ => None,
            },
        })
    }

    /// The instance counts of same-dimension dimensions inside `dimension` that `space` does not
    /// span. Panics where such a dimension has no comptime count.
    pub fn unspanned_weight(level: &Level, space: &Space, dimension: Dimension) -> usize {
        let cube_axis = level.cube_axis(dimension);
        level
            .dimensions()
            .skip_while(|&a| a != dimension)
            .skip(1)
            .filter(|&a| !space.contains(a) && level.distributes(a) && level.cube_axis(a) == cube_axis)
            .map(|a| {
                level.cut(a).count.stated().unwrap_or_else(|| {
                    panic!(
                        "DimensionDistribution: {a:?} is distributed inside {dimension:?} over the same scope but this \
                         operand does not span it, and its instance count is not comptime, so \
                         {dimension:?}'s coordinate in the instance index cannot be decoded"
                    )
                })
            })
            .product()
    }
}

#[cube]
impl DimensionDistribution {
    /// The tiles instance `pos` of `instances` takes of a `grid` distributed in runs of `run`.
    pub fn tiles(
        grid: usize,
        pos: usize,
        instances: usize,
        run: usize,
        #[comptime] spread: Spread,
        #[comptime] divides: bool,
    ) -> usize {
        if divides {
            run
        } else {
            DimensionDistribution::clamped_tiles(grid, pos, instances, run, spread)
        }
    }

    /// How many units of one instance of `within` take a level's tiles in turns: `units` where the
    /// launch states them, read off the launch otherwise, the cube's last `fillers` planes' alone
    /// where it sets them aside.
    pub fn units_within(
        #[comptime] within: ComputeScope,
        #[comptime] units: Option<usize>,
        #[comptime] fillers: usize,
    ) -> usize {
        match (units, fillers) {
            (Some(units), _) => units.runtime(),
            (None, 0) => match within {
                ComputeScope::Cube => CUBE_DIM as usize,
                ComputeScope::PlaneGroup { planes } => planes * CUBE_DIM_X as usize,
                ComputeScope::Plane => CUBE_DIM_X as usize,
                ComputeScope::Unit => 1usize.runtime(),
            },
            (None, fillers) => fillers * CUBE_DIM_X as usize,
        }
    }

    /// This unit's place among the units [`units_within`](DimensionDistribution::units_within)
    /// counts: its place in its instance of `within` ([`ComputeScope::unit`]), among the filling
    /// planes' units where the cube sets the last `fillers` aside.
    pub fn unit_within(#[comptime] within: ComputeScope, #[comptime] fillers: usize) -> usize {
        match fillers {
            0 => ComputeScope::unit(within),
            fillers => (UNIT_POS - (CUBE_DIM - comptime!(fillers as u32) * CUBE_DIM_X)) as usize,
        }
    }

    /// Pushes a dimension every instance walks whole onto a walk's coordinates: position `0`,
    /// every one of the `extent` tiles, one apart.
    pub fn push_walked(
        extent: usize,
        positions: &mut Coords<usize>,
        counts: &mut Coords<usize>,
        scales: &mut Coords<usize>,
    ) {
        positions.push(0usize);
        counts.push(extent);
        scales.push(1usize);
    }

    /// The raw hardware position of the instances this distribution hands tiles to.
    pub fn hardware(
        #[comptime] compute_scope: ComputeScope,
        #[comptime] cube_axis: Option<CubeAxis>,
    ) -> usize {
        match compute_scope {
            ComputeScope::Cube => CubeAxis::position(
                cube_axis.expect("a cube level's distributed dimension should ride a grid axis"),
            ),
            ComputeScope::Plane | ComputeScope::PlaneGroup { .. } | ComputeScope::Unit => {
                ComputeScope::position(compute_scope)
            }
        }
    }
}

impl DimensionDistribution {
    /// Whether every worker's run along a dimension is the full one.
    fn divides(level: &Level, space: &Space, dimension: Dimension) -> bool {
        match level.cut(dimension).count {
            Count::AllAcross(workers) => match space.shape().extent_raw(dimension) {
                Extent::Static(extent) => extent
                    .div_ceil(level.cut(dimension).tile)
                    .is_multiple_of(workers),
                Extent::Dynamic => false,
            },
            Count::InTurns { units, .. } => match (level.tiles_const(space, dimension), units) {
                (Some(tiles), Some(units)) => tiles.is_multiple_of(units),
                _ => false,
            },
            Count::Stated(_) | Count::All => true,
        }
    }
}

/// `dividend` divided by `divisor`, rounded up: the runs of `divisor` tiles that cover `dividend`
/// tiles, the last ragged, or the tiles each of `divisor` workers takes in runs of `dividend`.
///
/// # Assumptions
///
/// `divisor` is at least one.
#[cube(harness)]
pub fn quotient_rounded_up(dividend: usize, #[comptime] divisor: usize) -> usize {
    dividend
        .plus((divisor - 1).runtime())
        .divided_by(divisor.runtime())
}

#[cube]
impl DimensionDistribution {
    /// [`tiles`](DimensionDistribution::tiles) where a run may reach past the grid: the run
    /// clamped to the tiles left from where it starts.
    fn clamped_tiles(
        grid: usize,
        pos: usize,
        instances: usize,
        run: usize,
        #[comptime] spread: Spread,
    ) -> usize {
        match spread {
            Spread::Contiguous => DimensionDistribution::contiguous_tiles(grid, pos, run),
            Spread::Interleaved => grid
                .max_with(pos)
                .minus(pos)
                .plus(instances.minus(1usize))
                .divided_by(instances),
        }
    }

    /// The tiles left of a `grid` in the run of `run` tiles instance `pos` starts.
    fn contiguous_tiles(grid: usize, pos: usize, run: usize) -> usize {
        let start = pos.times(run);
        run.min_with(grid.max_with(start).minus(start))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    #[test]
    fn a_whole_quotient_is_kept() {
        assert_eq!(quotient_rounded_up::harness::<TestRuntime>(8, 4), 2);
    }

    #[test]
    fn a_ragged_quotient_rounds_up() {
        assert_eq!(quotient_rounded_up::harness::<TestRuntime>(9, 4), 3);
    }

    #[test]
    fn nothing_divided_is_nothing() {
        assert_eq!(quotient_rounded_up::harness::<TestRuntime>(0, 4), 0);
    }

    #[test]
    fn a_divisor_of_one_keeps_the_dividend() {
        assert_eq!(quotient_rounded_up::harness::<TestRuntime>(5, 1), 5);
    }

    #[test]
    fn inner_follows_level_dimension_order_and_matches_unit_share() {
        use crate::algebra::UnitShare;
        use crate::space::partition::levels::Levels;
        use crate::space::share::unit_share;

        const M: Dimension = Dimension(0);
        const N: Dimension = Dimension(1);
        const K: Dimension = Dimension(2);

        let space = Space::new(&[(M, 4), (N, 8), (K, 32)]);
        let level = Levels::leaf(&[(K, 8), (N, 1)])
            .units(&[(K, 4), (N, 8)])
            .level();
        let out = space.subspace(&[M, N]);

        let DimensionDistribution::Distributed(k_dist) =
            DimensionDistribution::new(&level, &space, 2, None)
        else {
            panic!("K should be distributed");
        };
        let DimensionDistribution::Distributed(n_dist) =
            DimensionDistribution::new(&level, &space, 1, None)
        else {
            panic!("N should be distributed");
        };
        assert_eq!(k_dist.inner, vec![1]);
        assert_eq!(k_dist.unspanned, 1);
        assert!(n_dist.inner.is_empty());
        assert_eq!(n_dist.unspanned, 1);

        let DimensionDistribution::Distributed(out_n) =
            DimensionDistribution::new(&level, &out, 1, None)
        else {
            panic!("N should be distributed in out");
        };
        assert!(out_n.inner.is_empty());
        assert_eq!(out_n.unspanned, 1);
        assert_eq!(
            unit_share(&level, &out),
            UnitShare::Group { unit_bits: 0b11000 }
        );
    }
}
