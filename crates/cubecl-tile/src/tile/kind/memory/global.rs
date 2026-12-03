//! A launched memory operand ([`GlobalOperand`]) and the [`Memory`] tile it becomes.

use cubecl::prelude::*;

use cubecl_std::tensor::{ErasedTensor, WriteOnly};

use crate::*;

/// A launched memory operand: a buffer, a list of buffers, a fused sink or a fused producer, with
/// its geometry.
#[derive(CubeType)]
pub struct GlobalOperand {
    backing: Backing,
    /// The buffer's physical extents and strides in scalars, one per physical axis.
    geometry: RuntimeGeometry,
    /// The binding's own line width, before any packing factor.
    #[cube(comptime)]
    bound_width: usize,
    /// The kernel's space.
    #[cube(comptime)]
    space: Space,
    #[cube(comptime)]
    spec: TileSpec,
    /// What a write does to the cell it lands on.
    #[cube(comptime)]
    write: Write,
    /// One per [`Scale::Dynamic`](crate::Scale) term and one per
    /// [`Divisor::Dynamic`](crate::Divisor) dimension, by physical axis, divisor last. Read by
    /// position.
    coefficients: Coords<u32>,
    /// One signed value per [`Offset::Dynamic`](crate::Offset) dimension, read by position.
    offsets: Coords<i32>,
    /// The table a pool of pages is read as sequences through, where the spec states
    /// [`paging`](TileSpec::paging).
    paging: ComptimeOption<PageTable>,
}

#[cube]
impl GlobalOperand {
    /// A launched tensor, `space` projected onto the `spec` dimensions; shape and strides in
    /// scalars.
    /// Read-only: a write into a tile of it is refused as the kernel expands.
    pub fn tensor<T: Numeric, E: CubePrimitive<Scalar = T>>(
        tensor: &Tensor<E>,
        #[comptime] space: Space,
        #[comptime] spec: TileSpec,
    ) -> GlobalOperand {
        GlobalOperand::of_tensor::<T, E>(
            tensor,
            space.clone(),
            spec,
            Coords::<u32>::new(),
            Coords::<i32>::new(),
            ComptimeOption::new_None(),
            false,
        )
    }

    /// An operand whose values are handed to `sink` instead of stored, under the stated geometry.
    /// Under [`Exclusive`](Write::Exclusive) the buffer may hold anything: the first turn
    /// replaces it.
    ///
    /// # Assumptions
    ///
    /// - `spec` states no packing: a sink is written at the width it states.
    /// - Under [`Accumulate`](Write::Accumulate), the buffer holds zero.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where `spec` states a packing.
    pub fn sink<T: Numeric>(
        sink: ErasedTensor<T, WriteOnly>,
        geometry: RuntimeGeometry,
        #[comptime] vector_size: usize,
        #[comptime] space: Space,
        #[comptime] spec: TileSpec,
        #[comptime] write: Write,
    ) -> GlobalOperand {
        comptime!(assert!(
            spec.packing().as_stored(),
            "GlobalOperand::sink: a sink is written at the width it states, so its spec may not \
             state a packing ({:?}) on top of it",
            spec.packing()
        ));
        GlobalOperand {
            backing: Backing::new_WriteCall(RawCall::of::<T>(sink)),
            geometry,
            bound_width: vector_size,
            space,
            spec,
            write,
            coefficients: Coords::<u32>::new(),
            offsets: Coords::<i32>::new(),
            paging: ComptimeOption::new_None(),
        }
    }

    /// An operand written into the buffers of `buffers`, all of the stated `geometry`: a cell goes
    /// to the buffer `spec` names it ([`TileSpec::across_buffers`]), replaces what is there, and is
    /// never read back. A line is as wide as the buffers were pushed ([`BufferList::push`]).
    ///
    /// # Assumptions
    ///
    /// - The list holds at least one buffer, all pushed at one line width and all holding `T`.
    /// - `spec` states that it lies across buffers, no packing and no storage tiles.
    ///
    /// # Guarantees
    ///
    /// A cell past the last buffer of the list is stored nowhere.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where an Assumption is broken.
    pub fn buffer_list<T: Numeric>(
        buffers: BufferList,
        geometry: RuntimeGeometry,
        #[comptime] space: Space,
        #[comptime] spec: TileSpec,
    ) -> GlobalOperand {
        let width = buffers.width();
        comptime!(assert!(
            spec.stored_tiles().is_empty() && !spec.projection().is_tiled(),
            "GlobalOperand::buffer_list: a list lies plain, so its spec may not state storage tiles"
        ));
        comptime!(assert!(
            spec.packing().as_stored(),
            "GlobalOperand::buffer_list: a buffer is written at the width it states, so its spec \
             may not state a packing ({:?}) on top of it",
            spec.packing()
        ));
        let axes = geometry.shape().len();
        buffers.assert_addend_lies_over(axes, width);
        GlobalOperand {
            backing: Backing::new_Buffers(buffers),
            geometry,
            bound_width: width,
            space,
            spec,
            write: comptime!(Write::Replace),
            coefficients: Coords::<u32>::new(),
            offsets: Coords::<i32>::new(),
            paging: ComptimeOption::new_None(),
        }
    }

    /// An operand whose values come from `source` instead of memory, under the stated geometry.
    ///
    /// # Assumptions
    ///
    /// `spec` states no packing: a source is read at the width it states.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where `spec` states a packing.
    pub fn source<T: Numeric>(
        source: ErasedTensor<T, ReadOnly>,
        geometry: RuntimeGeometry,
        #[comptime] vector_size: usize,
        #[comptime] space: Space,
        #[comptime] spec: TileSpec,
    ) -> GlobalOperand {
        comptime!(assert!(
            spec.packing().as_stored(),
            "GlobalOperand::source: a source is read at the width it states, so its spec may not \
             state a packing ({:?}) on top of it",
            spec.packing()
        ));
        GlobalOperand {
            backing: Backing::new_ReadCall(RawCall::of::<T>(source)),
            geometry,
            bound_width: vector_size,
            space,
            spec,
            write: comptime!(Write::Replace),
            coefficients: Coords::<u32>::new(),
            offsets: Coords::<i32>::new(),
            paging: ComptimeOption::new_None(),
        }
    }

    /// This operand as a [`Tile`] at the top of `levels`.
    ///
    /// # Assumptions
    ///
    /// The spec's projection is valid at the operand's width, every axis it claims partitioned
    /// ([`PhysicalAxisMap::disjoint`]) is, its paging is one a table resolves, its boundaries name
    /// every coordinate dimension, and it clamps no line wider than one along the innermost
    /// dimension. Each of these, broken, would read or write the wrong cells with no error.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where the operand breaks one of those Assumptions.
    pub fn tile<T: Numeric>(self, #[comptime] levels: Vec<Level>) -> Tile {
        let place = comptime!(Placement::root(
            self.space.subspace(self.spec.dimensions()),
            levels
        ));
        Tile::new::<T>(TileKind::new_Memory(Memory::global(self)), place.clone())
    }
}

#[cube]
impl GlobalOperand {
    /// [`tensor`](GlobalOperand::tensor) over a pool of pages, read as the sequences `table` names
    /// as pages: the spec states which dimensions the table resolves, the tensor is the pool as
    /// it lies, and the operand's extent along the two dimensions is the table's. Read-only: a
    /// pool is written where it lies.
    pub(crate) fn paged<T: Numeric, E: CubePrimitive<Scalar = T>>(
        tensor: &Tensor<E>,
        table: &Tensor<u32>,
        #[comptime] space: Space,
        #[comptime] spec: TileSpec,
    ) -> GlobalOperand {
        let paging = comptime!(spec.paging().cloned().unwrap_or_else(|| panic!(
            "GlobalOperand::paged: the spec states no paging for the table to resolve"
        )));
        let projection = spec.projection().clone();
        let (sequence_axis, _) = comptime!(
            paging
                .axes(&projection)
                .unwrap_or_else(|decline| panic!("GlobalOperand::paged: {decline}"))
        );
        let table = PageTable::new(
            table,
            tensor.shape(sequence_axis) as u32,
            paging,
            &projection,
            tensor.vector_size(),
        );
        GlobalOperand::of_tensor::<T, E>(
            tensor,
            space.clone(),
            spec,
            Coords::<u32>::new(),
            Coords::<i32>::new(),
            ComptimeOption::new_Some(table),
            false,
        )
    }
}

#[cube]
impl GlobalOperand {
    /// [`tensor`](GlobalOperand::tensor) for a gather with a runtime affine map.
    /// `coefficients` and `offsets` follow the field order; only their lengths are checked.
    /// Written only where `writable`.
    pub(crate) fn gathered<T: Numeric, E: CubePrimitive<Scalar = T>>(
        tensor: &Tensor<E>,
        #[comptime] space: &Space,
        #[comptime] spec: TileSpec,
        coefficients: Coords<u32>,
        offsets: Coords<i32>,
        #[comptime] writable: bool,
    ) -> GlobalOperand {
        GlobalOperand::of_tensor::<T, E>(
            tensor,
            space.clone(),
            spec,
            coefficients,
            offsets,
            ComptimeOption::new_None(),
            writable,
        )
    }

    /// The shared body: `E` is the binding element, `T` the served scalar, `paging` the table a
    /// pool of pages is read through, which sets the operand's extent along its two dimensions,
    /// and `writable` whether a tile of it may be written.
    #[allow(clippy::too_many_arguments)]
    fn of_tensor<T: Numeric, E: CubePrimitive>(
        tensor: &Tensor<E>,
        #[comptime] space: Space,
        #[comptime] spec: TileSpec,
        coefficients: Coords<u32>,
        offsets: Coords<i32>,
        paging: ComptimeOption<PageTable>,
        #[comptime] writable: bool,
    ) -> GlobalOperand {
        let rank = spec.projection().physical_rank();
        // Held at what the binding holds: `T`, or the `u32` words a packed one packs it in.
        let raw = match spec.packing() {
            Packing::Plain | Packing::Words { .. } => held_as::<T, E>(tensor),
            Packing::Packed { .. } => held_as::<u32, E>(tensor),
        };
        let backing = backing_where_writable(raw, writable);
        let pool = RuntimeGeometry::of_tensor::<E>(tensor, rank);
        #[comptime]
        let geometry = match &paging {
            ComptimeOption::Some(table) => table.sequences_over(&pool),
            ComptimeOption::None => pool,
        };
        GlobalOperand {
            backing,
            geometry,
            bound_width: tensor.vector_size(),
            space,
            spec,
            write: comptime!(Write::Replace),
            coefficients,
            offsets,
            paging,
        }
    }
}

#[cfg(test)]
#[cube]
impl GlobalOperand {
    /// `buffer`, bound one value a line, under the stated geometry.
    pub(crate) fn over_buffer<T: Numeric>(
        buffer: &mut [T],
        geometry: RuntimeGeometry,
        #[comptime] space: Space,
        #[comptime] spec: TileSpec,
    ) -> GlobalOperand {
        GlobalOperand {
            backing: Backing::new_Buffer(Raw::<Slice>::of::<T>(unsafe {
                buffer.as_boxed_unchecked()
            })),
            geometry,
            bound_width: 1usize,
            space,
            spec,
            write: comptime!(Write::Replace),
            coefficients: Coords::<u32>::new(),
            offsets: Coords::<i32>::new(),
            paging: ComptimeOption::new_None(),
        }
    }
}

/// `raw` as a buffer a tile may write where `writable`, else as one it only reads.
#[cube]
fn backing_where_writable(raw: Raw<Slice>, #[comptime] writable: bool) -> Backing {
    if writable {
        Backing::new_Buffer(raw)
    } else {
        Backing::new_ReadBuffer(raw)
    }
}

/// The bytes of `tensor`, held at `H`.
#[cube]
fn held_as<H: Numeric, E: CubePrimitive>(tensor: &Tensor<E>) -> Raw<Slice> {
    Raw::<Slice>::of::<H>(unsafe {
        tensor
            .as_slice()
            .downcast_unchecked::<H>()
            .as_boxed_unchecked()
    })
}

#[cube]
// The unrolled loop over the buffer's axes indexes a compile-time list by the axis.
#[allow(clippy::needless_range_loop)]
pub fn global(operand: GlobalOperand) -> Memory {
    let backing = operand.backing;
    let geometry = operand.geometry;
    let paging = operand.paging;
    let coefficients = operand.coefficients;
    let offsets = operand.offsets;
    let bound_width = comptime!(operand.bound_width);
    let space = comptime!(operand.space.clone());
    let spec = comptime!(operand.spec.clone());
    let write = comptime!(operand.write);
    let split_share = comptime!(SplitShare::Whole);
    let space = space.subspace(spec.dimensions());
    let projection = spec.projection().clone();
    let coords = projection.untiled();
    let packing = spec.packing();
    let vector_size = packing.served(bound_width);
    let axes_given = geometry.shape().len();
    let coefficients_given = coefficients.len();
    let offsets_given = offsets.len();
    comptime!(assert!(
        axes_given == projection.physical_rank(),
        "GlobalOperand: the projection addresses {} physical axes but {axes_given} were given",
        projection.physical_rank()
    ));
    comptime!(assert!(
        coefficients_given == coords.dynamic_coefficient_count(),
        "GlobalOperand: the projection has {} Dynamic coefficients and divisors but \
         {coefficients_given} were given",
        coords.dynamic_coefficient_count()
    ));
    comptime!(assert!(
        offsets_given == coords.dynamic_offset_count(),
        "GlobalOperand: the projection has {} Dynamic offsets but {offsets_given} were given",
        coords.dynamic_offset_count()
    ));
    comptime!(check_operand(&space, &spec, vector_size));
    comptime!(assert!(
        paging.is_some() == spec.paging().is_some(),
        "GlobalOperand: a spec stating paging is read through its table \
         (GlobalOperand::paged), and only such a spec is"
    ));
    let across_buffers = backing.across_buffers();
    comptime!(assert!(
        across_buffers == projection.buffer_dimension().is_some(),
        "GlobalOperand: a spec across buffers (TileSpec::across_buffers) is served by \
         GlobalOperand::buffer_list, and only such a spec is"
    ));
    // Gathered buffers have fewer physical axes than logical; storage-tiled ones have more.
    let rank = projection.physical_rank();
    // The buffer read in loads: each axis's extent over what one load covers of it, every
    // stride counted in loads. A plain buffer's innermost axis counts lines one line apart and
    // the coarser strides divide by the width; a stored tile a load takes whole is one.
    let load = comptime!(
        VectorTile::new(
            spec.stored_tiles(),
            space.dimension_at(space.rank() - 1),
            vector_size
        )
        .unwrap_or_else(|why| panic!("GlobalOperand: {vector_size} values a load: {why}"))
    );
    let parts = load.as_stated().parts(spec.stored_tiles(), &projection);
    // A stated tile's extent is the statement's, not read off the buffer: the reads over it
    // divide by a constant.
    let stated = comptime!(
        crate::layout::storage::vector_tile::StatedVectorTile::stated_extents(
            spec.stored_tiles(),
            &projection
        )
    );
    let mut physical_shape = Coords::<u32>::new();
    let mut physical_strides = Coords::<u32>::new();
    #[unroll]
    for i in 0..rank {
        let part = comptime!(parts[i] as u32);
        let extent = if comptime!(stated[i].is_some()) {
            comptime!(stated[i].unwrap() as u32).runtime()
        } else {
            geometry.shape().at(i)
        };
        let axis = axis_in_loads(
            extent,
            geometry.strides().at(i),
            part,
            comptime!(vector_size as u32),
        );
        physical_shape.push(axis.extent_part_count);
        physical_strides.push(axis.stride_load_count);
    }
    let gmem_projection = projection.positional();
    // The product of the physical shape, so tiled (padded) operands get the logical extent.
    let bound = logical_extent(&gmem_projection, &physical_shape);
    let (origin, extent, map) = top_window(
        &space,
        &bound,
        &offsets,
        coefficients,
        load.clone(),
        &coords,
    );
    Memory::new(
        comptime!(AddressSpace::Global),
        Store::new(
            backing,
            comptime!(vector_size),
            comptime!(packing),
            spec.stored_tiles().to_vec(),
        ),
        BufferLayout {
            physical_shape,
            physical_strides,
            projection: gmem_projection,
            rows: RowArrangement::InOrder,
            order: StageOrder::AsSource,
            paging,
        },
        Window::new(
            origin,
            extent,
            bound,
            coords.may_underflow(),
            comptime!(cubecl::zspace::SmallVec::from_slice(spec.boundary_modes())),
        ),
        comptime!(coords),
        map,
        offsets,
        comptime!(Access {
            whole: true,
            overhang: overhang_of(&spec),
            write,
            copy: Level::copied_by_cube(spec.units()),
            storage: WindowStorage::Stored(spec.storage()),
            delivery: spec.delivered_by(),
        }),
        split_share,
        ComptimeOption::new_None(),
    )
}

/// How a launched operand relates to the window overhanging its data: masked where its spec
/// checks, excluded at launch where it does not.
fn overhang_of(spec: &TileSpec) -> Overhang {
    if spec.is_checked() {
        Overhang::Masked
    } else {
        Overhang::Fits
    }
}

/// The contract an operand's statement owes, checked on the host.
fn check_operand(space: &Space, spec: &TileSpec, vector_size: usize) {
    let projection = &spec.projection();
    // At expansion no caller takes a decline; a spec stated by hand, not bound, arrives here
    // unchecked.
    if let Err(decline) = projection.validate(vector_size) {
        panic!("{decline}");
    }
    projection.validate_composition(|dimension| space.extent(dimension));
    let paged = spec
        .paging()
        .map(|paging| paging.validate(projection, spec.stored_tiles(), spec.delivered_by()));
    if let Some(Err(decline)) = paged {
        panic!("GlobalOperand: {decline}");
    }
    let coord_rank = projection.coordinate_rank();
    assert!(
        spec.boundary_modes().is_empty() || spec.boundary_modes().len() == coord_rank,
        "GlobalOperand: boundaries rank ({}) does not match coordinate rank ({coord_rank})",
        spec.boundary_modes().len()
    );
    assert!(
        vector_size == 1
            || spec.boundary_modes().last().copied().flatten() != Some(Boundary::Clamp),
        "GlobalOperand: Boundary::Clamp cannot clamp the vectorized innermost dimension (served at \
         {vector_size})"
    );
}

/// [`full_window`] for the top gmem tile over the physical axes; `Dynamic` dimensions read `bound`.
#[cube]
fn top_window(
    #[comptime] space: &Space,
    bound: &Coords<u32>,
    offsets: &Coords<i32>,
    coefficients: Coords<u32>,
    #[comptime] load: VectorTile,
    #[comptime] projection: &Projection,
) -> (Coords<i32>, Coords<u32>, RuntimeMap) {
    let mut origin = Coords::<i32>::new();
    let mut extent = Coords::<u32>::new();
    let mut residues = Coords::<u32>::new();
    let rank = projection.physical_rank();
    let digit_starts = Coords::constant(comptime!(vec![0; projection.digit_dimensions().len()]));

    #[unroll]
    for pa in 0..rank {
        let (start, phase, size) = if projection.is_direct() {
            direct_axis(space, bound, load.clone(), pa)
        } else {
            gathered_axis(projection, bound, offsets, &coefficients, pa)
        };
        origin.push(start);
        residues.push(phase);
        extent.push(size);
    }

    (
        origin,
        extent,
        RuntimeMap {
            coefficients,
            residues,
            digit_starts,
            digit_radices: Coords::<u32>::new(),
        },
    )
}

/// The top window of direct physical axis `pa`: its origin and phase, both zero, and its extent in
/// loads, `bound`'s where the dimension is `Dynamic`.
#[cube]
fn direct_axis(
    #[comptime] space: &Space,
    bound: &Coords<u32>,
    #[comptime] load: VectorTile,
    #[comptime] pa: usize,
) -> (i32, u32, u32) {
    let dimension = space.dimension_at(pa);
    let size = match space.shape().extent_raw(dimension) {
        Extent::Static(e) => (comptime!(e / load.extent_along(dimension)) as u32).runtime(),
        Extent::Dynamic => bound.at(pa),
    };
    (0, 0u32, size)
}

/// The top window of gathered physical axis `pa`: where it starts, the phase its division left
/// behind, and `bound`'s extent.
#[cube]
fn gathered_axis(
    #[comptime] projection: &Projection,
    bound: &Coords<u32>,
    offsets: &Coords<i32>,
    coefficients: &Coords<u32>,
    #[comptime] pa: usize,
) -> (i32, u32, u32) {
    let (start, phase) = gathered_origin(projection, offsets, coefficients, pa);
    (start, phase, bound.at(pa))
}

/// Where a gathered physical axis's top window starts, and the phase its division left behind.
#[cube]
fn gathered_origin(
    #[comptime] projection: &Projection,
    offsets: &Coords<i32>,
    coefficients: &Coords<u32>,
    #[comptime] pa: usize,
) -> (i32, u32) {
    let axis_map = projection.physical_axis(pa);
    if axis_map.as_stated().origin().is_some() {
        (
            comptime!(axis_map.as_stated().origin().unwrap() as i32).runtime(),
            comptime!(axis_map.as_stated().residue().unwrap() as u32).runtime(),
        )
    } else {
        offset_origin(projection, offsets, coefficients, pa)
    }
}

/// [`gathered_origin`] for an axis whose origin follows from its offset.
#[cube]
fn offset_origin(
    #[comptime] projection: &Projection,
    offsets: &Coords<i32>,
    coefficients: &Coords<u32>,
    #[comptime] pa: usize,
) -> (i32, u32) {
    let axis_map = projection.physical_axis(pa);
    // Floor division: a negative (padding) offset must not round toward zero.
    let offset = match axis_map.offset() {
        Offset::Static(o) => comptime!(o as i32).runtime(),
        Offset::Dynamic => offsets.at(projection.dynamic_offset_index(pa).unwrap()),
    };
    if !axis_map.as_stated().is_rational() {
        (offset, 0u32)
    } else {
        divided_origin(projection, offset, coefficients, pa)
    }
}

/// [`offset_origin`] for a rational axis: `offset` floor-divided by the axis's divisor, and the
/// phase left behind.
#[cube]
fn divided_origin(
    #[comptime] projection: &Projection,
    offset: i32,
    coefficients: &Coords<u32>,
    #[comptime] pa: usize,
) -> (i32, u32) {
    let divisor = match projection.physical_axis(pa).as_stated().divisor {
        Divisor::Static(d) => comptime!(d as i32).runtime(),
        Divisor::Dynamic { .. } => coefficients
            .at(projection.dynamic_divisor_index(pa).unwrap())
            .cast::<i32>(),
    };
    let (start, residue) = floor_div_rem(offset, divisor);
    (start, residue.cast::<u32>())
}

/// One physical axis of a buffer read in loads, as [`axis_in_loads()`] counts it.
#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq, Eq)]
#[expand(derive(Clone))]
pub struct AxisInLoads {
    /// The axis's extent, in the parts of it one load covers.
    pub extent_part_count: u32,
    /// The stride that steps the axis, in loads of `width` values.
    pub stride_load_count: u32,
}

/// An axis of `extent` values stepped by `stride` values, read in loads of `width` values that
/// each cover `part` of it: its extent and stride counted in loads.
///
/// # Assumptions
///
/// `part` and `width` are at least one.
#[cube(harness)]
fn axis_in_loads(
    extent: u32,
    stride: u32,
    #[comptime] part: u32,
    #[comptime] width: u32,
) -> AxisInLoads {
    AxisInLoads {
        extent_part_count: extent.divided_by(part.runtime()),
        stride_load_count: stride * part / width,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use crate::test_scope::test_scope;
    use cubecl_runtime::TestRuntime;

    /// A stated tile's extent, `64` cut in parts of `4`, as `global` hands it on.
    #[cube]
    fn stated_extent_in_parts() {
        let axis = axis_in_loads(comptime!(64u32).runtime(), 1u32, 4u32, 4u32);
        let constant = axis.extent_part_count.constant();
        comptime!(assert_eq!(constant, Some(16)));
    }

    /// A stated tile's extent stays a constant where the kernel expands, which keeps the radices
    /// of its pieces static and its reads dividing by a constant.
    #[test]
    fn a_stated_extent_stays_constant_in_parts() {
        stated_extent_in_parts::expand(&test_scope());
    }

    const M: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);

    /// A checked operand masks what overhangs its edge.
    #[test]
    fn a_checked_operand_masks_its_overhang() {
        let spec = TileSpec::direct(&[M, K]).with_modes(&[Some(Boundary::Zero), None]);
        assert_eq!(overhang_of(&spec), Overhang::Masked);
    }

    /// An unchecked operand fits its window.
    #[test]
    fn an_unchecked_operand_fits() {
        assert_eq!(overhang_of(&TileSpec::direct(&[M, K])), Overhang::Fits);
    }

    /// A clamp cannot clamp a line wider than one along the innermost dimension.
    #[test]
    #[should_panic(expected = "Boundary::Clamp cannot clamp the vectorized innermost dimension")]
    fn a_clamped_innermost_dimension_served_wide_panics() {
        let spec = TileSpec::direct(&[M, K]).with_modes(&[None, Some(Boundary::Clamp)]);
        check_operand(&Space::new(&[(M, 8), (K, 8)]), &spec, 4);
    }

    /// A plain innermost axis a load takes a line of counts lines one line apart.
    #[test]
    fn a_plain_innermost_axis_counts_lines() {
        let axis = axis_in_loads::harness::<TestRuntime>(64, 1, 4, 4);
        assert_eq!(
            axis,
            AxisInLoads {
                extent_part_count: 16,
                stride_load_count: 1
            }
        );
    }

    /// A coarser axis keeps its extent, its stride divided by the width.
    #[test]
    fn a_coarser_axis_strides_in_loads() {
        let axis = axis_in_loads::harness::<TestRuntime>(8, 64, 1, 4);
        assert_eq!(
            axis,
            AxisInLoads {
                extent_part_count: 8,
                stride_load_count: 16
            }
        );
    }
}
