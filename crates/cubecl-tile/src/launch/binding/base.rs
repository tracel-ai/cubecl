//! The [`Arg`] builder, which turns a launched tensor into an operand.

use crate::MAX_RANK;
use core::marker::PhantomData;
use std::borrow::Cow;

use cubecl::zspace::{SmallVec, Tiling};

use cubecl::ir::ElemType;
use cubecl::prelude::*;

use super::{boundaries::Boundaries, derivation::Derivation, labels::Labels};
use crate::BoundaryPolicy;
use crate::launch::arg::output::{self, OutputArgs};
use crate::{
    Boundary, Decline, Delivery, Dimension, Extent, Field, Geometry, Indexing, Launcher,
    LineMisfit, Packing, Projection, Storage, StoragePartitioning, TileSpec, TileTensorLaunch,
    VectorTile,
};

/// Typestate marker: the operand's dimensions are not yet stated.
pub struct Unlabelled;
/// Typestate marker: the operand's dimensions are stated.
pub struct Labelled;

/// What the builder accumulates.
pub struct ArgData<'a> {
    pub launch: &'a Launcher,
    /// The tensor this operand is read from and the element its buffer holds; `None` for a
    /// destination with no address.
    pub binding: Option<(TensorBinding, ElemType)>,
    pub geometry: Geometry,
    pub dimensions: &'a [Dimension],
    pub batches: &'a [Dimension],
    /// The operand's own affine mapping; `None` derives it from the labelled axes.
    pub projection: Option<Projection>,
    pub width: usize,
    /// The stated policy; `None` derives one from the overhangs.
    pub boundary: Option<BoundaryPolicy>,
    pub packing: Packing,
    /// Who moves the operand into a stage ([`delivery`](Arg::delivery)).
    pub delivery: Delivery,
    /// Whether the labelled axes bind in stride order ([`in_stride_order`](Arg::in_stride_order)).
    pub in_stride_order: bool,
}

/// One operand of a launch, being described; `S` says whether its dimensions are stated yet.
pub struct Arg<'a, S> {
    data: ArgData<'a>,
    _state: PhantomData<S>,
}

impl<'a> Arg<'a, Unlabelled> {
    /// The dimensions the operand's trailing buffer axes carry.
    pub fn dimensions(mut self, dimensions: &'a [Dimension]) -> Arg<'a, Labelled> {
        self.data.dimensions = dimensions;
        self.labelled()
    }

    /// An explicit affine [`Projection`] for a gathered operand. Overruns past the buffer's tail
    /// are not detected; a gather that overruns must state [`BoundaryPolicy::Every`].
    pub fn gathered(mut self, projection: Projection) -> Arg<'a, Labelled> {
        self.data.projection = Some(projection);
        self.labelled()
    }
}

impl<'a> Arg<'a, Labelled> {
    /// The batch dimensions in the output's order, right-aligned to the leading axes (numpy
    /// broadcast).
    pub fn batches(mut self, dimensions: &'a [Dimension]) -> Self {
        self.data.batches = dimensions;
        self
    }

    /// Bind the labelled axes in the order they step, coarsest first; batch axes stay put.
    pub fn in_stride_order(mut self) -> Self {
        self.data.in_stride_order = true;
        self
    }

    /// Serve the innermost dimension in `width`-wide lines; that dimension must be contiguous.
    pub fn vectorize(mut self, width: usize) -> Self {
        self.data.width = width;
        self
    }

    /// How this operand's edges are checked.
    pub fn boundary(mut self, policy: BoundaryPolicy) -> Self {
        self.data.boundary = Some(policy);
        self
    }

    /// This operand's values are `field`-wide fields of a stored word.
    pub fn packed(mut self, field: impl Into<Field>) -> Self {
        self.data.packing = Packing::Packed {
            field: field.into(),
        };
        self
    }

    /// This operand's values are `u32` words of `field`-wide values, each word read whole: block
    /// scales as a block-scaled instruction takes them.
    pub fn words(mut self, field: impl Into<Field>) -> Self {
        self.data.packing = Packing::Words {
            field: field.into(),
        };
        self
    }

    /// Who moves this operand into a stage ([`SyncPerUnit`](Delivery::SyncPerUnit) unless
    /// stated); the kernel is the same either way.
    pub fn delivery(mut self, delivery: Delivery) -> Self {
        self.data.delivery = delivery;
        self
    }

    /// The operand, bound, or the [`Decline`] saying why it cannot be.
    ///
    /// # Errors
    ///
    /// The [`Decline`] of a binding this launch cannot serve.
    ///
    /// # Panics
    ///
    /// Where a [`gathered`](Arg::gathered) operand also states [`batches`](Arg::batches), or its
    /// mapping spans a dimension the launched space does not have.
    pub fn build(self) -> Result<Bound, Decline> {
        self.realize().map(|(bound, _)| bound)
    }

    /// [`build`](Self::build) without the tensor argument, for an operand with no address.
    ///
    /// # Errors
    ///
    /// As [`build`](Self::build).
    ///
    /// # Panics
    ///
    /// As [`build`](Self::build).
    pub fn build_spec(self) -> Result<Unbound, Decline> {
        let (bound, geometry) = self.realize()?;
        Ok(Unbound {
            spec: bound.spec,
            vector_size: bound.vector_size,
            geometry,
        })
    }
}

impl<'a> Arg<'a, Unlabelled> {
    pub(crate) fn bound(launch: &'a Launcher, binding: TensorBinding, element: ElemType) -> Self {
        let geometry = Geometry::from(&binding);
        Self::over(launch, Some((binding, element)), geometry)
    }

    pub(crate) fn unbound(launch: &'a Launcher, geometry: &Geometry) -> Self {
        Self::over(launch, None, geometry.clone())
    }

    fn over(
        launch: &'a Launcher,
        binding: Option<(TensorBinding, ElemType)>,
        geometry: Geometry,
    ) -> Self {
        Arg {
            data: ArgData {
                launch,
                binding,
                geometry,
                dimensions: &[],
                batches: &[],
                projection: None,
                width: 1,
                boundary: None,
                packing: Packing::Plain,
                delivery: Delivery::SyncPerUnit,
                in_stride_order: false,
            },
            _state: PhantomData,
        }
    }

    fn labelled(self) -> Arg<'a, Labelled> {
        Arg {
            data: self.data,
            _state: PhantomData,
        }
    }
}

impl<'a> Arg<'a, Labelled> {
    /// The derivation both builds share, looked up where an earlier launch already made it
    /// ([`Derivation`]): it reads nothing a launch changes but the tensor's address.
    fn realize(self) -> Result<(Bound, Geometry), Decline> {
        let packing = self.data.packing.read_on(self.data.launch.client());
        let stored = self
            .data
            .binding
            .as_ref()
            .map(|(b, _)| b.tiling)
            .unwrap_or_default();
        let derived = Derivation::view(&self.data, packing, stored)
            .derived(|| self.derive(packing, stored))?;
        let tensor = self.data.binding.map(|(mut binding, element)| {
            // Its tiling restated over the settled geometry's axes.
            binding.shape = derived.geometry.shape().into();
            binding.strides = derived.geometry.strides().into();
            binding.tiling = derived.geometry.tiling();
            (binding.into_tensor_arg(), element)
        });
        let bound = Bound {
            values: match tensor {
                Some((tensor, element)) => BoundValues::Tensor(tensor, element),
                None => BoundValues::Geometry,
            },
            vector_size: self.data.width,
            spec: derived.spec,
        };
        Ok((bound, derived.geometry))
    }

    /// The derivation itself, its packing read on the device as `packing` and its buffer stored as
    /// `stored`.
    fn derive(&self, packing: Packing, stored: Tiling) -> Result<Derived, Decline> {
        let data = &self.data;
        let launch = data.launch;
        let width = data.width;
        let (geometry, dimensions) = self.ordered(stored)?;
        let (storage, stored_tiles) = self.storage(&geometry, &dimensions)?;
        let Labels {
            geometry,
            projection,
            addressed,
        } = self.labels(&geometry, &dimensions, stored)?;
        self.check_projection(&projection, stored)?;
        // A stated width is checked here: `stride / width` would truncate silently.
        lines_served(&projection, &geometry, &stored_tiles, width)
            .map_err(|why| Decline::WidthNotServed { width, why })?;
        let overhangs = self.overhangs();
        let boundaries = Boundaries::new(
            data.boundary,
            &projection,
            &addressed,
            launch.space(),
            &overhangs,
            width,
        )?;
        let spec = TileSpec::derived(
            projection,
            boundaries.modes,
            launch.cube_dim().num_elems() as usize,
            packing,
            storage,
            stored_tiles,
            data.delivery,
        );
        spec.servable()?;
        Ok(Derived { spec, geometry })
    }

    /// The buffer's geometry and its labelled dimensions, its axes reordered by stride where the
    /// builder asks, its buffer stored as `stored`.
    fn ordered(&self, stored: Tiling) -> Result<(Geometry, Vec<Dimension>), Decline> {
        let data = &self.data;
        if data.in_stride_order {
            self.stride_ordered(stored)
        } else {
            Ok((data.geometry.clone(), data.dimensions.to_vec()))
        }
    }

    /// The buffer's geometry and its labelled dimensions, its axes reordered by stride, its buffer
    /// stored as `stored`.
    fn stride_ordered(&self, stored: Tiling) -> Result<(Geometry, Vec<Dimension>), Decline> {
        let data = &self.data;
        if data.projection.is_some() || stored.is_tiled() {
            return Err(Decline::StrideOrderOfAStatedLayout);
        }
        if data.geometry.rank() < data.dimensions.len() {
            return Err(Decline::RankBelowLabels {
                rank: data.geometry.rank(),
                block: data.dimensions.len(),
            });
        }
        Ok(data.geometry.clone().in_stride_order(data.dimensions))
    }

    /// The labelled reading of `geometry` over `dimensions`: the stated mapping where there is
    /// one, the labels' own otherwise.
    fn labels(
        &self,
        geometry: &Geometry,
        dimensions: &[Dimension],
        stored: Tiling,
    ) -> Result<Labels, Decline> {
        let data = &self.data;
        match data.projection.clone() {
            Some(projection) => Labels::stated(
                geometry,
                data.launch,
                projection,
                dimensions,
                data.batches,
                stored,
            ),
            None => Labels::new(geometry, dimensions, data.batches),
        }
    }

    /// Whether `projection` reads lines of the builder's width: a stated mapping of a plain
    /// buffer names its dimensions in axis order, and every mapping is one a line can follow.
    fn check_projection(&self, projection: &Projection, stored: Tiling) -> Result<(), Decline> {
        let width = self.data.width;
        if self.data.projection.is_some() && !stored.is_tiled() {
            projection.dimensions_in_axis_order(width)?;
        }
        projection.validate(width)
    }

    /// The dimensions the launch may overhang along: every one it may for an operand that reads
    /// any extent, those it does otherwise.
    fn overhangs(&self) -> Cow<'_, [Dimension]> {
        let launch = self.data.launch;
        match self.data.boundary {
            Some(BoundaryPolicy::AnyExtent(_)) => Cow::Owned(launch.may_overhang()),
            _ => Cow::Borrowed(launch.overhangs()),
        }
    }

    /// The coarsest level whose windows the operand's storage tiles address with one stride per
    /// dimension (one contiguous run each), every other window walked through the layout; and the
    /// stored tiles themselves, finest first ([`TileSpec::stored_tiles`]).
    fn storage(
        &self,
        geometry: &Geometry,
        dimensions: &[Dimension],
    ) -> Result<(Storage, Vec<(Dimension, usize)>), Decline> {
        if self.data.projection.is_none() && geometry.tiling().is_tiled() {
            self.tiled_storage(geometry, dimensions)
        } else {
            Ok((Storage::Strided, Vec::new()))
        }
    }

    /// [`storage`](Self::storage) of a tiled buffer read through its labels.
    fn tiled_storage(
        &self,
        geometry: &Geometry,
        dimensions: &[Dimension],
    ) -> Result<(Storage, Vec<(Dimension, usize)>), Decline> {
        let launch = self.data.launch;
        let labels = geometry.labels(dimensions)?;
        let partitioning = StoragePartitioning::new(geometry, &labels);
        let stored_tiles = partitioning
            .as_ref()
            .map_or_else(Vec::new, |storage| storage.tiles().to_vec());
        // A staggered buffer reads back as its dense statement: its strides say where a run ends.
        let dense_run = geometry.dense_run();
        let mut tiles = partitioning
            .map(|storage| storage.contiguous_tiles(&geometry.extents(&labels)))
            .unwrap_or_default();
        tiles.retain(|tile| tile.iter().map(|&(_, extent)| extent).product::<usize>() <= dense_run);
        // Each level's window along the operand's dimensions, outermost first: the extent this
        // launch cuts it to, and whether the kernel hands it down dynamic. A level that cuts a
        // dimension gives it its tile; one that does not passes the window above it down.
        let (space, kernel) = (launch.space(), launch.partitioning().space());
        let mut window: LevelWindow = dimensions
            .iter()
            .map(|&dimension| (space.extent_raw(dimension), kernel.is_dynamic(dimension)))
            .collect();
        let windows: SmallVec<[LevelWindow; 8]> = launch
            .partitioning()
            .levels()
            .iter()
            .map(|level| {
                for (&dimension, cut) in dimensions.iter().zip(window.iter_mut()) {
                    if let Some(tile) = level.tile(dimension) {
                        *cut = (Extent::Static(tile), false);
                    }
                }
                window.clone()
            })
            .collect();
        // A tile the kernel hands down dynamic is no window a storage tile can be, whatever this
        // launch's extent makes it.
        let cuts_to = |window: &[(Extent, bool)], tile: &[(Dimension, usize)]| {
            dimensions
                .iter()
                .zip(window)
                .all(|(&dimension, &(extent, dynamic))| {
                    let stored = tile
                        .iter()
                        .find(|&&(a, _)| a == dimension)
                        .map_or(1, |&(_, e)| e);
                    !dynamic && extent == Extent::Static(stored)
                })
        };
        let level = tiles
            .iter()
            .rev()
            .find_map(|tile| windows.iter().position(|window| cuts_to(window, tile)));
        Ok((Storage::Tiled(level), stored_tiles))
    }
}

/// Whether `geometry` serves lines of `width` read through `projection`, its buffer stored in
/// `stored_tiles`: a line runs along the innermost axis's dimension; a buffer with no labelled axis
/// has none.
fn lines_served(
    projection: &Projection,
    geometry: &Geometry,
    stored_tiles: &[(Dimension, usize)],
    width: usize,
) -> Result<(), LineMisfit> {
    let labels = projection.dense_labels();
    match labels.last() {
        Some(&dimension) => VectorTile::new(stored_tiles, dimension, width)
            .map_err(LineMisfit::Tile)
            .and_then(|tile| geometry.serves(tile.extents(), &labels)),
        None if width == 1 => Ok(()),
        None => Err(LineMisfit::NoAxes),
    }
}

/// What [`Arg::realize`] derives from an operand's labels and its launch: the comptime spec and the
/// geometry the tensor is bound at, stride order settled.
#[derive(Clone)]
pub struct Derived {
    pub spec: TileSpec,
    pub geometry: Geometry,
}

/// A bound operand: its tensor argument and the element its buffer holds, comptime [`TileSpec`] and
/// served width.
pub struct Bound {
    values: BoundValues,
    /// Served width (values per line); a packed binding is narrower by the packing factor.
    vector_size: usize,
    spec: TileSpec,
}

/// What a [`Bound`] operand reads: its tensor and the element its buffer holds, the launch a table
/// places it through, or nothing for an operand built over geometry alone.
enum BoundValues {
    Tensor(TensorArg, ElemType),
    Indexed(TileTensorLaunch),
    Geometry,
}

impl Bound {
    /// The operand as the kernel's [`TileTensor`](crate::TileTensor) launch argument.
    ///
    /// # Assumptions
    ///
    /// The operand holds a tensor: an [`Arg`] built with a binding.
    ///
    /// # Panics
    ///
    /// Where its Assumption is broken.
    pub fn arg(self) -> TileTensorLaunch {
        launch_arg(self)
    }

    /// This operand read through `table` under `indexing`, as
    /// [`TileTensorLaunch::indexed`] states it, so a destination that serves the operand serves
    /// the indexed one. [`spec`](Self::spec) is then the spec the indexed launch compiles with.
    ///
    /// # Assumptions
    ///
    /// The operand holds a tensor that no table places yet.
    ///
    /// # Errors
    ///
    /// As [`TileTensorLaunch::indexed`].
    ///
    /// # Panics
    ///
    /// Where its Assumption is broken.
    pub fn indexed(self, table: TileTensorLaunch, indexing: Indexing) -> Result<Self, Decline> {
        let vector_size = self.vector_size;
        let launch = self.arg().indexed(table, indexing)?;
        Ok(Bound {
            spec: launch.spec().clone(),
            values: BoundValues::Indexed(launch),
            vector_size,
        })
    }

    /// The tensor argument itself.
    ///
    /// # Assumptions
    ///
    /// The operand holds a tensor: an [`Arg`] built with a binding, and no table places it.
    ///
    /// # Panics
    ///
    /// Where its Assumption is broken.
    pub fn tensor(self) -> TensorArg {
        tensor_arg(self)
    }

    /// The comptime spec the kernel compiles this operand with.
    pub fn spec(&self) -> &TileSpec {
        &self.spec
    }

    /// The width it is served at, in values a line; a packed binding is declared narrower
    /// ([`bound_width`](Self::bound_width)).
    pub fn vector_size(&self) -> usize {
        self.vector_size
    }

    /// This operand with `boundaries` checking its coordinate dimensions, one entry per
    /// coordinate dimension: a `Some` replaces the mode the launch gave the dimension, and a
    /// `None` keeps it.
    ///
    /// # Assumptions
    ///
    /// The operand is not placed by a table, whose launch already holds its spec, and
    /// `boundaries` holds one entry per coordinate dimension.
    ///
    /// # Errors
    ///
    /// [`Decline::UncheckableVectorEdge`] where it adds a check on the innermost dimension of an
    /// operand served wider than one value a line, or turns a masking check there into a clamp;
    /// [`Decline::MixedEdgeFills`] where its masking modes are then of two different monoids;
    /// and
    /// [`Decline::IdentityEdgePastDelivery`], [`Decline::IdentityEdgeOfPackedValues`] or
    /// [`Decline::CheckedInsideStorageTile`] where the edges read through its delivery, packing
    /// or storage tiles as no launch can serve.
    ///
    /// # Panics
    ///
    /// For an operand a table places, or where `boundaries` holds a count other than its
    /// coordinate rank.
    pub fn with_boundaries(self, boundaries: &[Option<Boundary>]) -> Result<Self, Decline> {
        added_boundaries(self, boundaries)
    }

    /// The width the binding is declared at, narrower than `vector_size` when packed: a packed
    /// binding served fewer values a line than a word holds is still read a whole word at a time.
    pub fn bound_width(&self) -> usize {
        self.spec.packing().physical(self.vector_size).max(1)
    }

    /// This operand as an [`Output::Tensor`](crate::launch::Output::Tensor): read and replaced.
    pub fn output<E: Numeric>(self) -> OutputArgs<'static, E> {
        output::output::<E>(self)
    }

    /// This operand as an [`Output::Atomic`](crate::launch::Output::Atomic), which only ever adds.
    ///
    /// # Assumptions
    ///
    /// The operand holds a tensor: an [`Arg`] built with a binding, and no table places it. Its
    /// buffer arrives holding zero.
    ///
    /// # Panics
    ///
    /// Where its Assumption is broken.
    pub fn atomic<E: Numeric>(self) -> OutputArgs<'static, E> {
        output::atomic::<E>(self)
    }
}

/// [`Bound::tensor`].
fn tensor_arg(this: Bound) -> TensorArg {
    match this.values {
        BoundValues::Tensor(tensor, _) => tensor,
        BoundValues::Indexed(_) => {
            panic!("Bound::tensor: a table should not place an operand read as a bare tensor")
        }
        BoundValues::Geometry => {
            panic!("Bound::tensor: the operand should hold a tensor, not geometry alone")
        }
    }
}

/// [`Bound::arg`].
fn launch_arg(this: Bound) -> TileTensorLaunch {
    let width = this.bound_width();
    match this.values {
        BoundValues::Tensor(tensor, element) => {
            TileTensorLaunch::new(tensor, element, width, this.spec)
        }
        BoundValues::Indexed(launch) => launch,
        BoundValues::Geometry => {
            panic!("Bound::arg: the operand should hold a tensor, not geometry alone")
        }
    }
}

/// [`Bound::with_boundaries`].
fn added_boundaries(mut bound: Bound, boundaries: &[Option<Boundary>]) -> Result<Bound, Decline> {
    assert!(
        !matches!(bound.values, BoundValues::Indexed(_)),
        "Bound::with_boundaries: the spec should not change once a table places the operand"
    );
    let rank = bound.spec.projection().coordinate_rank();
    assert!(
        boundaries.len() == rank,
        "Bound::with_boundaries: {} modes stated but the operand has {rank} coordinate dimensions",
        boundaries.len()
    );
    let kept = bound.spec.boundary_modes();
    let kept_at = |pa: usize| kept.get(pa).copied().flatten();
    let merged: Vec<Option<Boundary>> = boundaries
        .iter()
        .enumerate()
        .map(|(pa, &stated)| stated.or(kept_at(pa)))
        .collect();
    // A line of the innermost dimension is checked whole only where it masks: a check added
    // there, or one turned into a clamp, could cut a line.
    let innermost = rank.saturating_sub(1);
    let (was, now) = (kept_at(innermost), merged.last().copied().flatten());
    let cuts_a_line = match (was, now) {
        (None, Some(_)) => true,
        (Some(before), Some(after)) => before.masks() && !after.masks(),
        (_, None) => false,
    };
    if bound.vector_size > 1 && cuts_a_line {
        return Err(Decline::UncheckableVectorEdge);
    }
    let spec = bound.spec.with_modes(&merged);
    spec.servable()?;
    bound.spec = spec;
    Ok(bound)
}

/// What [`build_spec`](Arg::build_spec) settles for an operand with no tensor to bind.
#[derive(Clone)]
pub struct Unbound {
    pub spec: TileSpec,
    /// Served width (values per line).
    pub vector_size: usize,
    pub geometry: Geometry,
}

/// One level's window along an operand's dimensions, in their order: the extent the launch cuts
/// each dimension to, and whether the kernel hands it down dynamic.
type LevelWindow = SmallVec<[(Extent, bool); MAX_RANK]>;
