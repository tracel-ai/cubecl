//! The labelled reading of a buffer the [`Arg`](super::Arg) builder derives ([`Labels`]).

use crate::space::base::MAX_RANK;
use cubecl::zspace::{SmallVec, Tiling};

use crate::layout::projection::axis_map::PhysicalAxisMap;
use crate::operand::decline::Decline;
use crate::{Dimension, Geometry, Launcher, Projection, layout::storage::names_of_pieces};

/// The labelled reading of a buffer, as a [`Projection`] and the settled geometry.
pub struct Labels {
    /// The buffer less its dropped axes, its tiling restated over the axes it keeps: a tiling
    /// counts pieces from the leading axis, so one counted off a dropped axis claims a layout the
    /// buffer lacks.
    pub geometry: Geometry,
    pub projection: Projection,
    /// Every dimension the buffer carries, before broadcast axes dropped.
    pub addressed: Vec<Dimension>,
}

impl Labels {
    pub fn new(
        geometry: &Geometry,
        dimensions: &[Dimension],
        batches: &[Dimension],
    ) -> Result<Self, Decline> {
        let rank = geometry.rank();
        let block = geometry.pieces(dimensions)?;
        if rank < block.len() {
            return Err(Decline::RankBelowLabels {
                rank,
                block: block.len(),
            });
        }
        let batch_axes = rank - block.len();
        if batch_axes > batches.len() {
            return Err(Decline::UnlabelledBatchAxes {
                axes: batch_axes,
                dimensions: batches.len(),
            });
        }
        let addressed: Vec<(Dimension, usize)> = batches[batches.len() - batch_axes..]
            .iter()
            .map(|&dimension| (dimension, 0))
            .chain(block.iter().copied())
            .collect();

        let (kept, axes) = kept_axes(geometry, &addressed, dimensions, batches);
        let (kept, axes, tiling) = if geometry.tiling().is_tiled() {
            tiled_axes(kept, axes, dimensions, block.len())
        } else {
            untiled_axes(&kept, &axes)
        };
        let maps: SmallVec<[PhysicalAxisMap; MAX_RANK]> = kept
            .iter()
            .map(|&(dimension, piece)| PhysicalAxisMap::piece_of(dimension, piece))
            .collect();
        let logical = logical_dimensions(&kept);
        Ok(Labels {
            geometry: Geometry::new(&axes).with_tiling(tiling),
            projection: Projection::of_maps(&logical, maps),
            addressed: names_of_pieces(addressed),
        })
    }

    /// A stated gathered mapping, checked against the binding and the launch.
    pub fn stated(
        geometry: &Geometry,
        launch: &Launcher,
        projection: Projection,
        dimensions: &[Dimension],
        batches: &[Dimension],
        stored: Tiling,
    ) -> Result<Self, Decline> {
        if stored.is_tiled() {
            return Err(Decline::GatherOfATiledBinding(stored));
        }
        assert!(
            dimensions.is_empty() && batches.is_empty(),
            "Arg::gathered: the mapping is stated outright, so `dimensions` and `batches` have \
             nothing left to describe"
        );
        if projection.physical_rank() != geometry.rank() {
            return Err(Decline::GatherRankMismatch {
                mapped: projection.physical_rank(),
                rank: geometry.rank(),
            });
        }
        let space = launch.partitioning().space();
        let unknown = projection
            .dimensions()
            .iter()
            .find(|&&dimension| !space.contains(dimension));
        assert!(
            unknown.is_none(),
            "Arg::gathered: the mapping spans {unknown:?}, which the launched space does not have"
        );
        Ok(Labels {
            geometry: geometry.clone(),
            addressed: projection.dimensions().to_vec(),
            projection,
        })
    }
}

impl Labels {
    /// The tiling of the axes `kept` of a tiled buffer, each the dimension it is a piece of and
    /// which: `batches` batch axes, one each, then `dimensions`.
    fn tiling_of(kept: &[(Dimension, usize)], dimensions: &[Dimension], batches: usize) -> Tiling {
        let axes_of = |dimension: Dimension| {
            let mut axes: Vec<usize> = (batches..kept.len())
                .filter(|&axis| kept[axis].0 == dimension)
                .collect();
            axes.sort_by_key(|&axis| kept[axis].1);
            axes
        };
        let dims: Vec<Vec<usize>> = (0..batches)
            .map(|axis| vec![axis])
            .chain(dimensions.iter().copied().map(axes_of))
            .collect();
        Tiling::from_physical_dims(&dims)
            .expect("the binding's own tiling, less plain axes, should be a tiling")
    }
}

/// Each kept axis's piece: the dimension it is a piece of, and which.
type KeptPieces = SmallVec<[(Dimension, usize); MAX_RANK]>;

/// Each kept axis's extent and stride.
type AxisSteps = SmallVec<[(usize, usize); MAX_RANK]>;

/// A buffer's axes each `addressed` as the piece of the dimension it is, less the batch axes of
/// one element no label names: each kept piece, and its axis's extent and stride.
fn kept_axes(
    geometry: &Geometry,
    addressed: &[(Dimension, usize)],
    dimensions: &[Dimension],
    batches: &[Dimension],
) -> (KeptPieces, AxisSteps) {
    let mut kept = KeptPieces::new();
    let mut axes = AxisSteps::new();
    for (&(dimension, piece), (extent, stride)) in addressed.iter().zip(geometry.as_stated().axes())
    {
        // A labelled dimension never drops out: the tile is shaped over it.
        if batches.contains(&dimension) && extent == 1 && !dimensions.contains(&dimension) {
            continue;
        }
        kept.push((dimension, piece));
        axes.push((extent, stride));
    }
    (kept, axes)
}

/// `kept` and its `axes` reordered as a plain buffer's axes are bound
/// ([`innermost_axis_order`]).
fn in_innermost_axis_order(
    kept: &[(Dimension, usize)],
    axes: &[(usize, usize)],
) -> (KeptPieces, AxisSteps) {
    let order = innermost_axis_order(kept);
    (
        order.iter().map(|&axis| kept[axis]).collect(),
        order.iter().map(|&axis| axes[axis]).collect(),
    )
}

/// The `kept` pieces of a tiled buffer and their `axes` as they lie, with their tiling, `blocks`
/// of the axes being the labelled dimensions' pieces.
fn tiled_axes(
    kept: KeptPieces,
    axes: AxisSteps,
    dimensions: &[Dimension],
    blocks: usize,
) -> (KeptPieces, AxisSteps, Tiling) {
    let tiling = Labels::tiling_of(&kept, dimensions, axes.len() - blocks);
    (kept, axes, tiling)
}

/// The `kept` pieces of a plain buffer and their `axes`, reordered as its axes are bound
/// ([`in_innermost_axis_order`]), untiled.
fn untiled_axes(kept: &KeptPieces, axes: &AxisSteps) -> (KeptPieces, AxisSteps, Tiling) {
    let (kept, axes) = in_innermost_axis_order(kept, axes);
    (kept, axes, Tiling::UNTILED)
}

/// The dimensions `kept` names, each once, in the order they first appear.
fn logical_dimensions(kept: &[(Dimension, usize)]) -> SmallVec<[Dimension; MAX_RANK]> {
    let mut logical: SmallVec<[Dimension; MAX_RANK]> = SmallVec::new();
    for &(dimension, _) in kept {
        if !logical.contains(&dimension) {
            logical.push(dimension);
        }
    }
    logical
}

/// The order a plain buffer's axes are bound in, `kept` naming the piece each is: every
/// dimension's axes just before its innermost one, each axis placed by its dimension's innermost
/// axis, in buffer order within a dimension. A dimension spanning several axes (`[a, k, c]`
/// labelled `[B, K, B]`, bound `[k, a, c]` as `[K, B, B]`) then has its coordinate at its first
/// axis in the order of the innermost axes, so the innermost axis carries the last dimension, the
/// one a line runs along. Each axis keeps its stride, so the buffer is read as it lies.
fn innermost_axis_order(kept: &[(Dimension, usize)]) -> SmallVec<[usize; MAX_RANK]> {
    let innermost = |dimension: Dimension| {
        kept.iter()
            .rposition(|&(other, _)| other == dimension)
            .expect("a kept axis's dimension should be kept")
    };
    let mut order: SmallVec<[usize; MAX_RANK]> = (0..kept.len()).collect();
    order.sort_by_key(|&axis| (innermost(kept[axis].0), axis));
    order
}
