//! The [`Arg`] builder, which turns a launched tensor into an operand.

use crate::MAX_RANK;
use core::marker::PhantomData;
use std::borrow::Cow;

use cubecl::zspace::{SmallVec, Tiling};

use cubecl::ir::ElemType;
use cubecl::prelude::*;

use super::{Bound, boundaries::Boundaries, derivation::Derivation, labels::Labels};
use crate::BoundaryPolicy;
use crate::{
    Decline, DecodeInstructions, Delivery, Dimension, Extent, Field, Geometry, Launcher,
    LineMisfit, Packing, Projection, Storage, StoragePartitioning, TileSpec, VectorTile,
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
    pub vector_value_count: usize,
    /// The stated policy; `None` derives one from the overhangs.
    pub boundary: Option<BoundaryPolicy>,
    pub packing: Packing,
    /// Who moves the operand into a stage ([`delivery`](Arg::delivery)).
    pub delivery: Delivery,
    /// Whether the labelled axes bind in stride order ([`in_stride_order`](Arg::in_stride_order)).
    pub in_stride_order: bool,
}

/// One operand of a launch, being described; `S` says whether its dimensions are stated yet.
///
/// # Assumptions
///
/// - The dimensions and batches it states ([`dimensions`](Arg::dimensions),
///   [`batches`](Arg::batches)) or the projection it states ([`gathered`](Arg::gathered)) are
///   dimensions of its launch's space.
/// - A gathered operand states no batches.
/// - A gathered operand whose reads overrun its buffer's tail states
///   [`BoundaryPolicy::Every`]: nothing detects such an overrun.
///
/// # Guarantees
///
/// An operand it builds ([`build`](Arg::build), [`build_spec`](Arg::build_spec)) is one its
/// launch serves at the width it states, or the build returns the [`Decline`] saying why not;
/// the same description over the same launch builds the same spec.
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

    /// An explicit affine [`Projection`] for a gathered operand.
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

    /// Serve the innermost dimension in lines of `width` values: the build declines a
    /// width the innermost dimension does not lie contiguous for.
    pub fn vectorize(mut self, width: usize) -> Self {
        self.data.vector_value_count = width;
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
        Ok(bound.into_unbound(geometry))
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
                vector_value_count: 1,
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
    /// ([`Derivation`]): it reads nothing a launch changes but the tensor's address, and no fact
    /// of the device, whose decode instructions the spec takes after.
    fn realize(self) -> Result<(Bound, Geometry), Decline> {
        let packing = self.data.packing;
        let instructions = DecodeInstructions::of(self.data.launch.client().features());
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
        let spec = derived.spec.read_with(instructions);
        let bound = Bound::new(tensor, self.data.vector_value_count, spec);
        Ok((bound, derived.geometry))
    }

    /// The derivation itself, its values stored as `packing` and its buffer as `stored`.
    fn derive(&self, packing: Packing, stored: Tiling) -> Result<Derived, Decline> {
        let data = &self.data;
        let launch = data.launch;
        let width = data.vector_value_count;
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
        Ok(data
            .geometry
            .clone()
            .as_stated()
            .in_stride_order(data.dimensions))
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
        let width = self.data.vector_value_count;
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
        let partitioning = StoragePartitioning::new(geometry.as_stated(), &labels);
        let stored_tiles = partitioning
            .as_ref()
            .map_or_else(Vec::new, |storage| storage.tiles().to_vec());
        // A staggered buffer reads back as its dense statement: its strides say where a run ends.
        let dense_run = geometry.as_stated().axes.dense_run();
        let mut tiles = partitioning
            .map(|storage| {
                storage
                    .as_stated()
                    .contiguous_tiles(&geometry.as_stated().extents(&labels))
            })
            .unwrap_or_default();
        tiles.retain(|tile| tile.iter().map(|&(_, extent)| extent).product::<usize>() <= dense_run);
        // Each level's window along the operand's dimensions, outermost first: the extent this
        // launch cuts it to, and whether the kernel hands it down dynamic. A level that cuts a
        // dimension gives it its tile; one that does not passes the window above it down.
        let (space, kernel) = (launch.space(), launch.partitioning().space());
        let mut window: LevelWindow = dimensions
            .iter()
            .map(|&dimension| {
                (
                    space.shape().extent_raw(dimension),
                    kernel.is_dynamic(dimension),
                )
            })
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
                    !dynamic && extent == Extent::Static(crate::Space::new(tile).along(dimension))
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

/// What [`build_spec`](Arg::build_spec) settles for an operand with no tensor to bind.
#[derive(Clone)]
pub struct Unbound {
    pub spec: TileSpec,
    /// Served width (values per line).
    pub vector_value_count: usize,
    pub geometry: Geometry,
}

/// One level's window along an operand's dimensions, in their order: the extent the launch cuts
/// each dimension to, and whether the kernel hands it down dynamic.
type LevelWindow = SmallVec<[(Extent, bool); MAX_RANK]>;
