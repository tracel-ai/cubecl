//! [`Decline`]: why a launch cannot run as described, or an operand cannot be bound to it.

use core::fmt::{self, Display, Formatter};

use cubecl::zspace::{MetadataError, Tiling};

use super::copy_engine::CopyEngine;
use crate::space::dimension::Dimension;

/// Why the gather leaf cannot serve an lhs vectorized along a dimension.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LhsVectorMisfit {
    /// The dimension is neither the fastest contracted one, the accumulator's innermost row
    /// dimension nor its columns.
    DimensionNotServed,
    /// An lhs vectorized along the rows also spans the columns.
    SpansColumns,
    /// The vector width does not divide the accumulator's row extent.
    RowsNotWholeVectors,
}

impl Display for LhsVectorMisfit {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::DimensionNotServed => {
                "the lhs must be vectorized along the fastest contracted dimension, the accumulator's \
                 innermost row dimension, or its columns"
            }
            Self::SpansColumns => "an lhs vectorized along the rows must not span the columns",
            Self::RowsNotWholeVectors => {
                "the lhs's vector width must divide the accumulator's row extent"
            }
        })
    }
}

/// Where a tile stops being held by a [`StoragePartitioning`](crate::layout::StoragePartitioning).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileMisfit {
    /// A piece of another dimension sits inside a wanted piece: the wanted tile is not one run.
    Interleaved { wanted: Dimension, found: Dimension },
    /// A piece reaches past the wanted count.
    Overshoots {
        dimension: Dimension,
        wanted: usize,
        piece: usize,
    },
    /// The partitioning ends before the wanted piece closes.
    RunsOut { wanted: Dimension },
    /// A finer piece of the dimension lies coarser than the next one of it: no tile holds them.
    Unnested { dimension: Dimension },
    /// The stated tiles do not close the dimension's extent.
    Unwhole {
        dimension: Dimension,
        extent: usize,
        tile: usize,
    },
}

impl Display for TileMisfit {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Interleaved { wanted, found } => write!(
                f,
                "a piece along {found:?} sits inside the one wanted along {wanted:?}"
            ),
            Self::Overshoots {
                dimension,
                wanted,
                piece,
            } => write!(
                f,
                "a piece of {piece} along {dimension:?} reaches past the {wanted} wanted, and is not \
                 the rest of the dimension, which it would divide"
            ),
            Self::RunsOut { wanted } => {
                write!(f, "nothing is left along {wanted:?} for the piece wanted")
            }
            Self::Unnested { dimension } => write!(
                f,
                "a finer piece of {dimension:?} lies coarser than the next one of it, so no tile \
                 holds them"
            ),
            Self::Unwhole {
                dimension,
                extent,
                tile,
            } => write!(
                f,
                "dimension {dimension:?} runs {extent}, which is not a whole number of {tile}-wide tiles"
            ),
        }
    }
}

/// Why a [`Geometry`](crate::Geometry) cannot be read a tile at a time
/// ([`Geometry::serves`](crate::Geometry::serves)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineMisfit {
    /// The finest axis's own stride, when it is not 1: consecutive values are not one run.
    InnermostStrided(usize),
    /// An axis inside the tile that does not step by what is finer than it: a gap in the run.
    Gap(usize),
    /// The storage partitioning does not hold the tile: see [`TileMisfit`].
    Tile(TileMisfit),
    /// A stride outside the tile that is not a whole number of tiles.
    StrideInsideLine(usize),
    /// The buffer's order is no partitioning: a stated piece coarser than the rest of a dimension.
    NotPartitioned,
    /// No axes at all, so only a single value fits.
    NoAxes,
}

impl Display for LineMisfit {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::InnermostStrided(stride) => write!(
                f,
                "its finest axis steps by {stride} rather than 1, so consecutive values are not \
                 one run"
            ),
            Self::Gap(stride) => write!(
                f,
                "an axis inside the tile steps by {stride}, leaving a gap in its run"
            ),
            Self::Tile(why) => write!(f, "its storage does not hold the tile: {why}"),
            Self::StrideInsideLine(stride) => write!(
                f,
                "its stride {stride} is not a whole number of tiles, so a coarser step lands \
                 inside one"
            ),
            Self::NotPartitioned => write!(
                f,
                "a stated piece sits coarser than the rest of a dimension, so its order is no \
                 partitioning"
            ),
            Self::NoAxes => write!(f, "it has no axes, so only a single value fits"),
        }
    }
}

/// What kind of cause a [`Decline`] has, which a caller groups refusals by.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum DeclineClass {
    /// The device runs no such kernel.
    DeviceLacks,
    /// The operands' elements, schemes or layout are not ones the kernel takes.
    Format,
    /// Extents the kernel does not take.
    Shape,
    /// A cube holding `needed_bytes` of shared memory, where the device gives at most
    /// `limit_bytes`.
    SharedMemory {
        needed_bytes: usize,
        limit_bytes: usize,
    },
    /// A setting listed for one kind of input, asked about another.
    InputUnserved,
    /// A cause none of the others says.
    Other,
}

/// Why a launch cannot run as described, or an operand cannot be bound to it.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Decline {
    /// [`in_stride_order`](crate::launch::Arg::in_stride_order) on a gathered or storage-tiled operand.
    StrideOrderOfAStatedLayout,
    /// A gathered mapping over a storage-tiled binding.
    GatherOfATiledBinding(Tiling),
    /// The mapping addresses `mapped` axes but the operand has `rank`.
    GatherRankMismatch { mapped: usize, rank: usize },
    /// The operand's rank is smaller than its labelled block of axes.
    RankBelowLabels { rank: usize, block: usize },
    /// More leading axes than batch dimensions to label them.
    UnlabelledBatchAxes { axes: usize, dimensions: usize },
    /// The tiling stores a batch axis as several pieces, or among the pieces of the labelled axes:
    /// batch axes are ahead of them, one each.
    BatchAxesInPieces(Tiling),
    /// An operand must address at least one coordinate.
    NoCoordinate,
    /// The buffer cannot be served `width` wide.
    WidthNotServed { width: usize, why: LineMisfit },
    /// The innermost dimension is served in vector lines but is not provably in bounds.
    UncheckableVectorEdge,
    /// A storage-tiled operand whose storage tile is the tile of `level`, and which is checked: the
    /// launch overhangs a dimension it addresses, so its windows mask, while a window inside its
    /// storage tile is read as one unmasked run.
    CheckedInsideStorageTile { level: usize },
    /// A gathered mapping read in vector lines whose innermost physical axis does not step by the
    /// operand's last dimension at coefficient 1.
    GatherInnermostNotInLines,
    /// A dimension spanning several axes, its dimensions not in the order of its coordinates, or
    /// read in lines along an innermost axis that does not carry its last dimension.
    DimensionsOutOfAxisOrder {
        stated: Vec<Dimension>,
        by_axis: Vec<Dimension>,
    },
    /// A gathered mapping that reads `dimension` off several physical axes: the operand is
    /// storage-tiled, or reads one dimension from two places.
    GatherDimensionAddressedTwice(Dimension),
    /// A grid read off the levels ([`Grid::FromLevels`](crate::launch::Grid::FromLevels)) needs a
    /// units level of one unit or the whole `plane`; this one holds `units`.
    GridNotReadOffLevels { units: u32, plane: u32 },
    /// A cube of `units` units, past the `most` the device holds.
    CubePastDevice { units: u32, most: u32 },
    /// The kernel works in planes, and the device runs no plane operations.
    PlanesUnavailable,
    /// The kernel needs one plane width, and the device's varies between `min` and `max`.
    ImprecisePlaneDim { min: u32, max: u32 },
    /// The gather leaf cannot serve an lhs vectorized along `dimension`, for the reason `why`.
    LhsVectorNotServed {
        dimension: Dimension,
        why: LhsVectorMisfit,
    },
    /// A routine does not serve the problem, for the reason `why`.
    Unserved { why: &'static str },
    /// The device runs no such kernel, as `why` says.
    DeviceLacks { why: &'static str },
    /// The kernel does not take the operands' elements, schemes or layout, as `why` says.
    FormatUnserved { why: &'static str },
    /// The kernel does not take the problem's extents, as `why` says.
    ShapeUnserved { why: &'static str },
    /// A setting listed for one kind of input, asked about another, as `why` says.
    InputUnserved { why: &'static str },
    /// A cube shaped `shape` along x, y and z, past the `most` the device spawns along one of them:
    /// a cube legal in units can still be too long on a dimension.
    CubeShapePastDevice {
        shape: (u32, u32, u32),
        most: (u32, u32, u32),
    },
    /// A cube with a zero dimension, which spawns no units.
    NoUnits,
    /// A grid with a zero dimension, which spawns no cubes: the runtime returns without dispatching
    /// anything, and the outputs keep whatever they held.
    NoCubes,
    /// A grid of `count` cubes along x, y and z, past the `most` the device launches along one of
    /// them.
    GridPastDevice {
        count: (u32, u32, u32),
        most: (u32, u32, u32),
    },
    /// A cube holding `bytes` of shared memory, past the `most` the device gives one.
    SharedMemoryPastDevice { bytes: usize, most: usize },
    /// `fillers` planes are set aside to fill a walk's stages, and the device has no barrier type
    /// for the two roles to meet on.
    FillersWithoutBarriers { fillers: u32 },
    /// A copy engine, or the barrier what it moves lands on, that the device does not have
    /// ([`CopyEngine::runs_on`](crate::launch::CopyEngine::runs_on)).
    DeliveryNotOnDevice(CopyEngine),
    /// An operand with masking modes of two different monoids
    /// ([`Boundary::Zero`](crate::kind::Boundary::Zero) counting as the sum's identity): a masked read fills
    /// every position past an edge with one value.
    MixedEdgeFills,
    /// An operand of packed values whose edge reads a monoid's identity
    /// ([`Boundary::Identity`](crate::kind::Boundary::Identity)): a stored word is not one value, so no value's
    /// identity fills it.
    IdentityEdgeOfPackedValues,
    /// Lines `bits` long, which the copy engine does not move whole
    /// ([`CopyEngine::moves_lines`](crate::launch::CopyEngine::moves_lines)).
    LineNotCopied { bits: usize },
    /// A TMA box edge past the descriptor's per-dimension limit `most`.
    BoxPastDescriptor {
        dimension: Dimension,
        edge: usize,
        most: usize,
    },
    /// A TMA box lands its rows whole, one after the other, and the stage's blocks split the rows
    /// along `dimension`, the innermost, or stack `rows` of them where the swizzle repeats every
    /// `period`.
    BoxSplitsStageBlocks {
        dimension: Dimension,
        rows: usize,
        period: usize,
    },
    /// A TMA box lands its rows dense, at most swizzled within one span, and the stage keeps them
    /// as `why` says.
    RowsNoDescriptorLands { why: &'static str },
    /// [`indexed`](crate::TileTensorLaunch::indexed) over a pool of pages on a gathered or
    /// storage-tiled operand: a page is resolved coordinate by coordinate over a plain buffer's
    /// labelled axes.
    PagingOfAStatedLayout,
    /// [`indexed`](crate::TileTensorLaunch::indexed) over a pool of pages naming a dimension no
    /// axis of the operand is labelled with.
    PagingOfAnUnlabelledDimension(Dimension),
    /// [`indexed`](crate::TileTensorLaunch::indexed) over a pool of pages naming one axis for both
    /// the pages and their positions.
    PagingOfOneAxis(Dimension),
    /// [`indexed`](crate::TileTensorLaunch::indexed) over a pool of pages with the pages along the
    /// innermost axis, this dimension's: a line runs along it, so one line would span pages.
    PagesAlongALine(Dimension),
    /// [`indexed`](crate::TileTensorLaunch::indexed) over a pool of pages on a pool of no pages, or
    /// of pages of no positions: there is no page for a table entry to read.
    PagingOfAnEmptyPool,
    /// [`indexed`](crate::TileTensorLaunch::indexed) over a pool of pages on an operand moved by
    /// runs (a bulk copy, a tensor map): the table resolves one line at a time.
    PagingMovedByRuns,
    /// [`indexed`](crate::TileTensorLaunch::indexed) over a pool of pages with a scale spanning
    /// its pages or positions that another table places, so it cannot be paged.
    ScaleOfAPoolPlacedElsewhere,
    /// [`indexed`](crate::TileTensorLaunch::indexed) over a pool of pages with a scale whose pool
    /// holds other pages, or other positions a page: one table entry reads both.
    ScalePoolOfOtherPages,
    /// [`indexed`](crate::TileTensorLaunch::indexed) with a table that is not plain `u32` entries,
    /// one a line, its axes its keys in their order: an entry is a coordinate.
    IndexTableNotU32,
    /// [`indexed`](crate::TileTensorLaunch::indexed) with a table of `rank` axes keyed by `keys`
    /// dimensions: a table holds one axis per key.
    IndexTableRank { keys: usize, rank: usize },
    /// [`indexed`](crate::TileTensorLaunch::indexed) on a tensor map or a paged operand, placing a
    /// coordinate along a dimension a stored tile spans or the storage tiling splits, or a run of a
    /// gathered or storage-tiled operand: an entry moves a window along one axis of a buffer.
    IndexOfAStatedLayout,
    /// [`indexed`](crate::TileTensorLaunch::indexed) placing a dimension the operand does not span.
    IndexOfADimensionNotSpanned(Dimension),
    /// [`indexed`](crate::TileTensorLaunch::indexed) placing the innermost dimension, this one,
    /// which the operand reads more than one value a line along: an entry is an element, and a line
    /// would straddle two of them.
    IndexAlongALine(Dimension),
    /// [`indexed`](crate::TileTensorLaunch::indexed) with no key, or keyed by the dimension it
    /// places.
    IndexKeyedByItsDimension(Dimension),
    /// [`Indexing::Run`](crate::Indexing::Run) keyed by this many dimensions: a run's end is the
    /// next entry along its one key.
    RunKeyedByMany(usize),
    /// An indexed operand under a nest whose first level cutting one of these keys does not cut
    /// them all: the table is read at one step.
    IndexKeysCutApart(Vec<Dimension>),
    /// An indexed operand under a nest that cuts the dimension its entry places: a coordinate is
    /// the table's to state, and a run is placed whole before any level cuts it.
    IndexedDimensionCut(Dimension),
    /// [`codebook`](crate::TileTensorLaunch::codebook) on values not stored as indices
    /// ([`Field::Index`](crate::kind::Field::Index)).
    CodebookOfValuesNotIndices,
    /// [`codebook`](crate::TileTensorLaunch::codebook) with a table that is not a plain one-axis
    /// buffer read one value a line.
    CodebookTableNotPlain,
    /// [`codebook`](crate::TileTensorLaunch::codebook) with a table of `entries`, fewer than the
    /// `2^bits` the indices name.
    CodebookTableShort { entries: usize, bits: usize },
    /// [`physical`](crate::layout::StoragePartitioning::physical): the tiles along `dimension` do
    /// not close its extent.
    StoredTileUnwhole {
        dimension: Dimension,
        extent: usize,
        tile: usize,
    },
    /// [`physical`](crate::layout::StoragePartitioning::physical): the storage order does not name
    /// each of the tensor's axes once.
    StorageOrderUnmatched {
        order: Vec<Dimension>,
        dimensions: Vec<Dimension>,
    },
    /// [`physical`](crate::layout::StoragePartitioning::physical): more pieces than the buffer's
    /// metadata records ([`Tiling`]).
    StoragePiecesUnrecordable(MetadataError),
    /// `condition` should have held of a launch the kernel is meant to run, and does not, for
    /// `cause` where another decline is what shows it: a bug in the kernel, where every other
    /// variant is a launch it does not claim.
    Broken {
        condition: &'static str,
        cause: Option<Box<Decline>>,
    },
}

impl Decline {
    /// `cause`, met where `condition` should have held. A `cause` that is
    /// [`Broken`](Self::Broken) itself is kept, as the condition that failed first.
    pub fn broken_by(condition: &'static str, cause: Decline) -> Self {
        match cause {
            Decline::Broken { .. } => cause,
            cause => Decline::Broken {
                condition,
                cause: Some(Box::new(cause)),
            },
        }
    }

    /// The kind of cause this is.
    pub fn class(&self) -> DeclineClass {
        match self {
            Decline::DeviceLacks { .. }
            | Decline::PlanesUnavailable
            | Decline::ImprecisePlaneDim { .. }
            | Decline::DeliveryNotOnDevice(_)
            | Decline::FillersWithoutBarriers { .. }
            | Decline::CubePastDevice { .. }
            | Decline::CubeShapePastDevice { .. } => DeclineClass::DeviceLacks,
            Decline::FormatUnserved { .. } | Decline::IdentityEdgeOfPackedValues => {
                DeclineClass::Format
            }
            Decline::ShapeUnserved { .. }
            | Decline::NoUnits
            | Decline::NoCubes
            | Decline::GridPastDevice { .. }
            | Decline::CheckedInsideStorageTile { .. } => DeclineClass::Shape,
            &Decline::SharedMemoryPastDevice { bytes, most } => DeclineClass::SharedMemory {
                needed_bytes: bytes,
                limit_bytes: most,
            },
            Decline::InputUnserved { .. } => DeclineClass::InputUnserved,
            _ => DeclineClass::Other,
        }
    }

    /// The sentence a routine or a kernel refused with, whatever its class.
    pub fn why(&self) -> Option<&'static str> {
        match self {
            Decline::Unserved { why }
            | Decline::DeviceLacks { why }
            | Decline::FormatUnserved { why }
            | Decline::ShapeUnserved { why }
            | Decline::InputUnserved { why } => Some(*why),
            _ => None,
        }
    }

    /// Whether this is [`Broken`](Self::Broken): a test that skips what a device does not run
    /// fails on it.
    pub fn is_broken(&self) -> bool {
        matches!(self, Decline::Broken { .. })
    }
}

impl Display for Decline {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Decline::StrideOrderOfAStatedLayout => write!(
                f,
                "Arg::in_stride_order: the order a buffer steps is read off strides, which a \
                 gathered mapping states for itself and a storage-tiled binding stores in tiles"
            ),
            Decline::GatherOfATiledBinding(tiling) => write!(
                f,
                "Arg::gathered: the mapping addresses the buffer's own axes, so a storage-tiled \
                 binding ({tiling:?}) has no reading here"
            ),
            Decline::GatherRankMismatch { mapped, rank } => write!(
                f,
                "Arg::gathered: the mapping addresses {mapped} axes but the operand has {rank}"
            ),
            Decline::RankBelowLabels { rank, block } => write!(
                f,
                "Arg: operand rank {rank} is smaller than its labelled block of {block} axes"
            ),
            Decline::UnlabelledBatchAxes { axes, dimensions } => {
                write!(
                    f,
                    "Arg: {axes} batch axes but only {dimensions} batch dimensions given"
                )
            }
            Decline::BatchAxesInPieces(tiling) => write!(
                f,
                "Arg: batch axes are ahead of the labelled ones, one each, and {tiling:?} stores \
                 one otherwise"
            ),
            Decline::NoCoordinate => {
                write!(f, "Arg: an operand must address at least one coordinate")
            }
            Decline::WidthNotServed { width, why } => {
                write!(
                    f,
                    "Arg::vectorize: this operand cannot be served {width} wide: {why}"
                )
            }
            Decline::UncheckableVectorEdge => write!(
                f,
                "Arg: the innermost dimension is served in vector lines but is not provably in bounds \
                 (it overhangs its tiling at an extent the width does not divide, under a clamp or \
                 any extent, or it spans several dimensions, or its map reaches below its start or past \
                 any extent stated here); serve it at a width dividing its extent or scalar, or \
                 state BoundaryPolicy::Unchecked if the launch proves its vector lines are in \
                 bounds"
            ),
            Decline::CheckedInsideStorageTile { level } => write!(
                f,
                "Arg: this storage-tiled operand's storage tile is the tile of level {level}, \
                 where a window is read as one unmasked run, but the launch overhangs a \
                 dimension the operand addresses, so its windows mask; tile the launch so it \
                 divides the operand, or tile it coarser than the storage tile"
            ),
            Decline::DimensionsOutOfAxisOrder { stated, by_axis } => write!(
                f,
                "Projection: a dimension spans several axes, so the dimensions run in the order of \
                 their first axes, {by_axis:?} (not {stated:?}), and a line runs along the innermost \
                 axis's, the last; bind its axes so each dimension's innermost axis follows the \
                 others' (Arg::dimensions does)"
            ),
            Decline::GatherInnermostNotInLines => write!(
                f,
                "Arg::gathered: the innermost physical axis must step by the operand's last \
                 dimension at coefficient 1 (it is addressed in vector lines)"
            ),
            Decline::GatherDimensionAddressedTwice(dimension) => write!(
                f,
                "Arg::gathered: dimension {dimension:?} addresses several physical axes, so it is \
                 either storage-tiled (a gathered operand must be untiled gmem) or read off two \
                 places at once"
            ),
            Decline::GridNotReadOffLevels { units, plane } => write!(
                f,
                "Launcher: a grid read off the levels needs a units level of one unit or the \
                 whole plane ({plane}), got {units}"
            ),
            Decline::CubePastDevice { units, most } => write!(
                f,
                "Launcher: a cube of {units} units, but the device holds at most {most}"
            ),
            Decline::PlanesUnavailable => {
                write!(
                    f,
                    "the kernel works in planes, and the device runs no plane operations"
                )
            }
            Decline::ImprecisePlaneDim { min, max } => write!(
                f,
                "the kernel needs one plane width, and the device's varies from {min} to {max}"
            ),
            Decline::LhsVectorNotServed { dimension, why } => {
                write!(
                    f,
                    "contract gather: lhs vectorized along {dimension:?}: {why}"
                )
            }
            Decline::Unserved { why }
            | Decline::DeviceLacks { why }
            | Decline::FormatUnserved { why }
            | Decline::ShapeUnserved { why }
            | Decline::InputUnserved { why } => f.write_str(why),
            Decline::CubeShapePastDevice { shape, most } => write!(
                f,
                "Launcher: a cube shaped {shape:?}, but the device spawns at most {most:?}"
            ),
            Decline::NoUnits => write!(
                f,
                "Launcher: the cube has a zero dimension and spawns no units"
            ),
            Decline::NoCubes => write!(
                f,
                "Launcher: the grid has a zero dimension and spawns no cubes"
            ),
            Decline::GridPastDevice { count, most } => write!(
                f,
                "Launcher: a grid of {count:?} cubes, but the device launches at most {most:?}"
            ),
            Decline::SharedMemoryPastDevice { bytes, most } => write!(
                f,
                "Launcher: a cube holding {bytes} bytes of shared memory, but the device gives \
                 one at most {most}"
            ),
            Decline::FillersWithoutBarriers { fillers } => write!(
                f,
                "Launcher: {fillers} plane(s) are set aside to fill a walk's stages, and this \
                 device carries no barrier type for the two roles to meet on"
            ),
            Decline::DeliveryNotOnDevice(engine) => write!(
                f,
                "CopyEngine: this device has no engine for {engine:?}, or no barrier for what it \
                 moves to land on"
            ),
            Decline::MixedEdgeFills => write!(
                f,
                "Boundary: this operand's masked edges read different values, and a masked read \
                 fills every position past an edge with one"
            ),
            Decline::IdentityEdgeOfPackedValues => write!(
                f,
                "Boundary: this operand reads a monoid's identity past its edge, and its values \
                 are packed in words, which no one value's identity fills"
            ),
            Decline::LineNotCopied { bits } => write!(
                f,
                "CopyEngine: the copy engine moves lines of 4, 8 or 16 bytes, and these are {bits} \
                 bits"
            ),
            Decline::BoxPastDescriptor {
                dimension,
                edge,
                most,
            } => write!(
                f,
                "TMA: {edge} along {dimension:?} exceeds the {most}-per-dimension box limit"
            ),
            Decline::BoxSplitsStageBlocks {
                dimension,
                rows,
                period,
            } => write!(
                f,
                "TMA: a box lands its rows whole and in order, and the stage's blocks split \
                 {dimension:?} or stack {rows} rows apiece where the swizzle repeats every {period}"
            ),
            Decline::RowsNoDescriptorLands { why } => write!(
                f,
                "TMA: a box lands its rows dense, at most swizzled within a span, and the stage \
                 holds {why}"
            ),
            Decline::PagingOfAStatedLayout => write!(
                f,
                "TileTensorLaunch::indexed: a page is resolved coordinate by coordinate over a \
                 plain buffer's labelled axes, so a gathered mapping or a storage-tiled binding \
                 has no reading here"
            ),
            Decline::PagingOfAnUnlabelledDimension(dimension) => write!(
                f,
                "TileTensorLaunch::indexed: {dimension:?} labels no axis of this operand, so no axis \
                 holds its pages"
            ),
            Decline::PagingOfOneAxis(dimension) => write!(
                f,
                "TileTensorLaunch::indexed: {dimension:?} names the pages and their positions both, on \
                 one axis"
            ),
            Decline::PagesAlongALine(dimension) => write!(
                f,
                "TileTensorLaunch::indexed: the pages along {dimension:?} lie on the innermost axis, \
                 which a line runs along, so a line would span pages"
            ),
            Decline::PagingOfAnEmptyPool => write!(
                f,
                "TileTensorLaunch::indexed: the pool holds no page, or its pages no position, for \
                 a table entry to read"
            ),
            Decline::ScaleOfAPoolPlacedElsewhere => write!(
                f,
                "TileTensorLaunch::indexed: a scale of a pool of pages spans its pages or \
                 positions and another table places it, so it cannot be paged"
            ),
            Decline::ScalePoolOfOtherPages => write!(
                f,
                "TileTensorLaunch::indexed: a scale of a pool of pages holds the values' pages, \
                 and their positions a page"
            ),
            Decline::PagingMovedByRuns => write!(
                f,
                "TileTensorLaunch::indexed: a page table is resolved a line at a time, so a \
                 delivery that moves runs has no reading through it"
            ),
            Decline::CodebookOfValuesNotIndices => write!(
                f,
                "TileTensorLaunch::codebook: a codebook is read through values stored as indices \
                 (`Field::Index`)"
            ),
            Decline::CodebookTableNotPlain => write!(
                f,
                "TileTensorLaunch::codebook: the table is a plain one-axis buffer, one value a line"
            ),
            Decline::CodebookTableShort { entries, bits } => write!(
                f,
                "TileTensorLaunch::codebook: {bits}-bit indices name {} entries; the table holds \
                 {entries}",
                1usize << bits
            ),
            Decline::IndexTableNotU32 => write!(
                f,
                "TileTensorLaunch::indexed: a table holds plain u32 entries, one a line, its axes its \
                 keys in their order, each entry a coordinate"
            ),
            Decline::IndexTableRank { keys, rank } => write!(
                f,
                "TileTensorLaunch::indexed: the table has {rank} axes and {keys} keys; it holds \
                 one axis per key"
            ),
            Decline::IndexOfAStatedLayout => write!(
                f,
                "TileTensorLaunch::indexed: an entry moves the window along one axis of a buffer, \
                 which a tensor map, a paged operand, a dimension its storage tiles split, or a run of \
                 a gathered or storage-tiled operand is not"
            ),
            Decline::IndexOfADimensionNotSpanned(dimension) => write!(
                f,
                "TileTensorLaunch::indexed: the entry places {dimension:?}, which the operand does not \
                 span"
            ),
            Decline::IndexAlongALine(dimension) => write!(
                f,
                "TileTensorLaunch::indexed: the entry places {dimension:?}, the innermost dimension, which \
                 the operand reads more than one value a line along; bind it one value a line"
            ),
            Decline::IndexKeyedByItsDimension(dimension) => write!(
                f,
                "TileTensorLaunch::indexed: the table is keyed by no dimension, or by {dimension:?}, the \
                 dimension its entry places"
            ),
            Decline::RunKeyedByMany(keys) => write!(
                f,
                "Indexing::Run: a run ends at the next entry along its one key, and this table has \
                 {keys} keys"
            ),
            Decline::IndexKeysCutApart(keys) => write!(
                f,
                "Indexing: the first level cutting one of {keys:?} does not cut them all; the \
                 table is read at one step"
            ),
            Decline::IndexedDimensionCut(dimension) => write!(
                f,
                "Indexing: a level cuts {dimension:?}, the dimension the entry places; a coordinate is the \
                 table's to state, and a run is placed whole before any level cuts it"
            ),
            Decline::StoredTileUnwhole {
                dimension,
                extent,
                tile,
            } => write!(
                f,
                "StoragePartitioning::physical: dimension {dimension:?} runs {extent}, which is not a whole \
                 number of {tile}-wide tiles"
            ),
            Decline::StorageOrderUnmatched { order, dimensions } => write!(
                f,
                "StoragePartitioning::physical: the tiles follow {order:?}, but the tensor's axes \
                 are {dimensions:?}: the order names each once"
            ),
            Decline::StoragePiecesUnrecordable(why) => write!(
                f,
                "StoragePartitioning::physical: the buffer's metadata cannot record its pieces: \
                 {why:?}"
            ),
            Decline::Broken {
                condition,
                cause: None,
            } => write!(f, "broken, this should hold: {condition}"),
            Decline::Broken {
                condition,
                cause: Some(cause),
            } => write!(f, "broken, this should hold: {condition}; but {cause}"),
        }
    }
}

impl std::error::Error for Decline {}

#[cfg(test)]
mod tests {
    use super::*;

    const CONDITION: &str = "the engine binds what the routine prepared";

    #[test]
    fn a_decline_met_where_a_condition_should_hold_is_broken() {
        let broken = Decline::broken_by(CONDITION, Decline::NoUnits);

        assert_eq!(
            broken,
            Decline::Broken {
                condition: CONDITION,
                cause: Some(Box::new(Decline::NoUnits)),
            }
        );
    }

    #[test]
    fn a_broken_decline_keeps_the_condition_that_failed_first() {
        let first = Decline::broken_by(CONDITION, Decline::NoUnits);

        assert_eq!(Decline::broken_by("a later one", first.clone()), first);
    }

    #[test]
    fn a_broken_decline_says_so() {
        let broken = Decline::broken_by(CONDITION, Decline::NoUnits);

        assert!(broken.is_broken());
    }

    #[test]
    fn a_launch_a_kernel_does_not_claim_is_not_broken() {
        assert!(!Decline::NoUnits.is_broken());
    }

    #[test]
    fn a_broken_decline_names_its_condition_and_its_cause() {
        let broken = Decline::broken_by(CONDITION, Decline::PlanesUnavailable);

        assert_eq!(
            broken.to_string(),
            "broken, this should hold: the engine binds what the routine prepared; but the kernel \
             works in planes, and the device runs no plane operations"
        );
    }
}
