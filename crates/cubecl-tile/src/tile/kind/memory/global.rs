//! A launched memory operand ([`GlobalOperand`]) and the [`Memory`] tile it becomes.

use cubecl::prelude::*;

use cubecl_std::tensor::{ErasedTensor, WriteOnly};

use crate::*;

/// A launched memory operand: a buffer, a fused sink or a fused producer, with its geometry.
#[derive(CubeType)]
pub struct GlobalOperand {
    pub(crate) backing: Backing,
    /// The buffer's physical extents and strides in scalars, one per physical axis.
    pub geometry: RuntimeGeometry,
    /// The binding's own line width, before any packing factor.
    #[cube(comptime)]
    pub bound_width: usize,
    /// The kernel's space.
    #[cube(comptime)]
    pub space: Space,
    #[cube(comptime)]
    pub spec: TileSpec,
    /// What a write does to the cell it lands on.
    #[cube(comptime)]
    pub write: Write,
    /// One per [`Scale::Dynamic`](crate::Scale) term and one per
    /// [`Divisor::Dynamic`](crate::Divisor) dimension, by physical axis, divisor last.
    pub(crate) coefficients: Coords<u32>,
    /// One signed value per [`Offset::Dynamic`](crate::Offset) dimension.
    pub(crate) offsets: Coords<i32>,
    /// The table a pool of pages is read as sequences through, where the spec states
    /// [`paging`](TileSpec::paging).
    pub(crate) paging: ComptimeOption<PageTable>,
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

    /// The writable twin of [`tensor`](GlobalOperand::tensor).
    pub fn tensor_mut<T: Numeric, E: CubePrimitive<Scalar = T>>(
        tensor: &mut Tensor<E>,
        #[comptime] space: Space,
        #[comptime] spec: TileSpec,
    ) -> GlobalOperand {
        GlobalOperand::of_tensor::<T, E>(
            &*tensor,
            space.clone(),
            spec,
            Coords::<u32>::new(),
            Coords::<i32>::new(),
            ComptimeOption::new_None(),
            true,
        )
    }

    /// [`tensor`](GlobalOperand::tensor) over a pool of pages, read as the sequences `table` names
    /// ([`Paging`]): the spec states which dimensions the table resolves, the tensor is the pool as
    /// it lies, and the operand's extent along the two dimensions is the table's. Read-only: a
    /// pool is written where it lies.
    pub fn paged<T: Numeric, E: CubePrimitive<Scalar = T>>(
        tensor: &Tensor<E>,
        table: &Tensor<u32>,
        #[comptime] space: Space,
        #[comptime] spec: TileSpec,
    ) -> GlobalOperand {
        let paging = comptime!(spec.paging.unwrap_or_else(|| panic!(
            "GlobalOperand::paged: the spec states no paging for the table to resolve"
        )));
        let projection = spec.projection.clone();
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
        let rank = spec.projection.physical_rank();
        // Held at what the binding holds: `T`, or the `u32` words a packed one packs it in.
        let raw = match spec.packing {
            Packing::Plain | Packing::Words { .. } => Raw::<Slice>::of::<T>(unsafe {
                tensor
                    .as_slice()
                    .downcast_unchecked::<T>()
                    .as_boxed_unchecked()
            }),
            Packing::Packed { .. } => Raw::<Slice>::of::<u32>(unsafe {
                tensor
                    .as_slice()
                    .downcast_unchecked::<u32>()
                    .as_boxed_unchecked()
            }),
        };
        let backing = match writable {
            true => Backing::new_Buffer(raw),
            false => Backing::new_ReadBuffer(raw),
        };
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

    /// An operand whose values are handed to `sink` instead of stored, under the stated geometry.
    /// Under [`Accumulate`](Write::Accumulate) the buffer must hold zero; under
    /// [`Exclusive`](Write::Exclusive), anything: the first turn replaces it.
    pub fn sink<T: Numeric>(
        sink: ErasedTensor<T, WriteOnly>,
        geometry: RuntimeGeometry,
        #[comptime] vector_size: usize,
        #[comptime] space: Space,
        #[comptime] spec: TileSpec,
        #[comptime] write: Write,
    ) -> GlobalOperand {
        comptime!(assert!(
            spec.packing.as_stored(),
            "GlobalOperand::sink: a sink is written at the width it states, so its spec may not \
             state a packing ({:?}) on top of it",
            spec.packing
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

    /// An operand whose values come from `source` instead of memory, under the stated geometry.
    pub fn source<T: Numeric>(
        source: ErasedTensor<T, ReadOnly>,
        geometry: RuntimeGeometry,
        #[comptime] vector_size: usize,
        #[comptime] space: Space,
        #[comptime] spec: TileSpec,
    ) -> GlobalOperand {
        comptime!(assert!(
            spec.packing.as_stored(),
            "GlobalOperand::source: a source is read at the width it states, so its spec may not \
             state a packing ({:?}) on top of it",
            spec.packing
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
    pub fn tile<T: Numeric>(self, #[comptime] levels: Vec<Level>) -> Tile {
        let place = comptime!(Placement::root(
            self.space.subspace(self.spec.dimensions()),
            levels
        ));
        Tile::new::<T>(TileKind::new_Memory(Memory::global(self)), place.clone())
    }
}

#[cube]
impl Memory {
    /// The memory tile a launched operand becomes, its top window boxed over the physical axes.
    // The unrolled loop over the buffer's axes indexes a compile-time list by the axis.
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn global(operand: GlobalOperand) -> Memory {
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
        let projection = spec.projection.clone();
        let coords = projection.untiled();
        let packing = spec.packing;
        let vector_size = packing.served(bound_width);
        let axes_given = geometry.shape.len();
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
            paging.is_some() == spec.paging.is_some(),
            "GlobalOperand: a spec stating paging is read through its table \
             (GlobalOperand::paged), and only such a spec is"
        ));
        // Gathered buffers have fewer physical axes than logical; storage-tiled ones have more.
        let rank = projection.physical_rank();
        // The buffer read in loads: each axis's extent over what one load covers of it, every
        // stride counted in loads. A plain buffer's innermost axis counts lines one line apart and
        // the coarser strides divide by the width; a stored tile a load takes whole is one.
        let load = comptime!(
            VectorTile::new(
                &spec.stored_tiles,
                space.dimension_at(space.rank() - 1),
                vector_size
            )
            .unwrap_or_else(|why| panic!("GlobalOperand: {vector_size} values a load: {why}"))
        );
        let parts = load.parts(&spec.stored_tiles, &projection);
        // A stated tile's extent is the statement's, not read off the buffer: the reads over it
        // divide by a constant.
        let stated = comptime!(VectorTile::stated_extents(&spec.stored_tiles, &projection));
        let mut physical_shape = Coords::<u32>::new();
        let mut physical_strides = Coords::<u32>::new();
        #[unroll]
        for i in 0..rank {
            let part = comptime!(parts[i] as u32);
            if comptime!(stated[i].is_some()) {
                physical_shape.push(comptime!(stated[i].unwrap() as u32 / part));
            } else {
                physical_shape.push(geometry.shape.at(i) / part);
            }
            physical_strides.push(geometry.strides.at(i) * part / comptime!(vector_size as u32));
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
        Memory {
            address: comptime!(AddressSpace::Global),
            store: Store {
                backing,
                vector_size: comptime!(vector_size),
                packing: comptime!(packing),
                stored_tiles: spec.stored_tiles.clone(),
            },
            layout: BufferLayout {
                physical_shape,
                physical_strides,
                projection: gmem_projection,
                rows: RowArrangement::InOrder,
                order: StageOrder::AsSource,
                paging,
            },
            window: Window::new(
                origin,
                extent,
                bound,
                coords.may_underflow(),
                spec.boundaries.clone(),
            ),
            source_window: ComptimeOption::new_None(),
            projection: comptime!(coords),
            map,
            offsets,
            window_start: 0u32,
            access: comptime!(Access {
                whole: true,
                overhang: if spec.is_checked() {
                    Overhang::Masked
                } else {
                    Overhang::Fits
                },
                write,
                copy: Level::copied_by_cube(spec.units),
                storage: WindowStorage::Stored(spec.storage),
                delivery: spec.delivery,
            }),
            unit_share: comptime!(UnitShare::Repeated),
            split_share,
            init_from: comptime!(InitFrom::Cell),
            contraction: comptime!(None),
            codebook: Codebook::none(),
            index: ComptimeOption::new_None(),
        }
    }
}

/// The contract an operand's statement owes, checked on the host.
fn check_operand(space: &Space, spec: &TileSpec, vector_size: usize) {
    let projection = &spec.projection;
    // At expansion no caller takes a decline; a spec stated by hand, not bound, arrives here
    // unchecked.
    if let Err(decline) = projection.validate(vector_size) {
        panic!("{decline}");
    }
    projection.validate_composition(|dimension| space.extent(dimension));
    if let Some(paging) = &spec.paging {
        let checked = paging.validate(projection, &spec.stored_tiles, spec.delivery);
        if let Err(decline) = checked {
            panic!("GlobalOperand: {decline}");
        }
    }
    let coord_rank = projection.coordinate_rank();
    assert!(
        spec.boundaries.is_empty() || spec.boundaries.len() == coord_rank,
        "GlobalOperand: boundaries rank ({}) does not match coordinate rank ({coord_rank})",
        spec.boundaries.len()
    );
    assert!(
        vector_size == 1 || spec.boundaries.last().copied().flatten() != Some(Boundary::Clamp),
        "GlobalOperand: Boundary::Clamp cannot clamp the vectorized innermost dimension (served at \
         {vector_size})"
    );
    let positional = projection.positional();
    for (coordinate, &boundary) in spec.boundaries.iter().enumerate() {
        assert!(
            boundary != Some(Boundary::Clamp)
                || positional.carriers(Dimension(coordinate as u8)).len() == 1,
            "GlobalOperand: Boundary::Clamp on coordinate {coordinate}, which the buffer stores as \
             several pieces: a read is split into the pieces of its coordinate, and a clamped \
             coordinate is not split"
        );
    }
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
        let size = if projection.is_direct() {
            origin.push(0);
            residues.push(0u32);
            let dimension = space.dimension_at(pa);
            match space.extent_raw(dimension) {
                Extent::Static(e) => (comptime!(e / load.extent_along(dimension)) as u32).runtime(),
                Extent::Dynamic => bound.at(pa),
            }
        } else {
            let (start, phase) = gathered_origin(projection, offsets, &coefficients, pa);
            origin.push(start);
            residues.push(phase);
            bound.at(pa)
        };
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

/// Where a gathered physical axis's top window starts, and the phase its division left behind.
#[cube]
fn gathered_origin(
    #[comptime] projection: &Projection,
    offsets: &Coords<i32>,
    coefficients: &Coords<u32>,
    #[comptime] pa: usize,
) -> (i32, u32) {
    let axis_map = projection.physical_axis(pa);

    if axis_map.origin().is_some() {
        (
            comptime!(axis_map.origin().unwrap() as i32).runtime(),
            comptime!(axis_map.residue().unwrap() as u32).runtime(),
        )
    } else {
        // Floor division: a negative (padding) offset must not round toward zero.
        let offset = match axis_map.offset() {
            Offset::Static(o) => comptime!(o as i32).runtime(),
            Offset::Dynamic => offsets.at(projection.dynamic_offset_index(pa).unwrap()),
        };
        if !axis_map.is_rational() {
            (offset, 0u32)
        } else {
            let divisor = match axis_map.divisor() {
                Divisor::Static(d) => comptime!(d as i32).runtime(),
                Divisor::Dynamic { .. } => coefficients
                    .at(projection.dynamic_divisor_index(pa).unwrap())
                    .cast::<i32>(),
            };
            let (start, residue) = floor_div_rem(offset, divisor);
            (start, residue.cast::<u32>())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::zspace::SmallVec;

    const M: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);

    /// A clamp on a coordinate the buffer stores whole is kept; on one stored as pieces it is
    /// refused.
    #[test]
    #[should_panic(expected = "stores as several pieces")]
    fn a_clamped_boundary_on_a_tiled_dimension_is_refused() {
        let space = Space::new(&[(M, 32), (K, 16)]);
        let tiled = Projection::tiled(&[M, K], &[(M, 0), (K, 0), (M, 1)]);
        let mut spec = TileSpec::new(tiled);
        spec.boundaries = SmallVec::from_slice(&[None, Some(Boundary::Clamp)]);
        check_operand(&space, &spec, 1);
        spec.boundaries = SmallVec::from_slice(&[Some(Boundary::Clamp), None]);
        check_operand(&space, &spec, 1);
    }
}
