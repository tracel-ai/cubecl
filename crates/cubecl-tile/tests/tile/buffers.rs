//! A tile written into several buffers of one shape, the buffer its column names
//! ([`TileSpec::across_buffers`]).
//!
//! Full-size buffers stand for the buffers of a [`BufferList`]. A cell lands in the buffer
//! `coordinate / chunk` at the offset it has in one buffer, so each buffer holds values on its own
//! range of the split dimension only. Untouched cells keep `-1`, so a store that lands one cell or
//! one buffer over shows up as another cell's value rather than as a near miss.

use super::{Form, implied};
use crate::support::{
    HostData, HostDataType, StridedLayout, TestInput, TileInput, ValidationResult,
};
use cubecl::{prelude::*, zspace::shape};
use cubecl_tile::kind::{Boundary, BufferList, GlobalOperand, LinesPerBuffer};
use cubecl_tile::launch::{BoundaryPolicy, Grid};
use cubecl_tile::layout::RuntimeGeometry;
use cubecl_tile::*;

const ROW: Dimension = Dimension(0);
const COL: Dimension = Dimension(1);
const ROWS: usize = 4;
const COLS: usize = 12;
const CHUNK: usize = 4;

type Handle = cubecl::std::tensor::TensorHandle;

/// `tensors` as a list, `lines_per_buffer` lines of the split dimension to each.
#[cube]
fn listed<E: Float, N: Size>(
    tensors: &mut Sequence<OwnedTensor<Vector<E, N>>>,
    lines_per_buffer: u32,
) -> BufferList {
    let mut list = BufferList::new(LinesPerBuffer::of_count(lines_per_buffer));
    #[unroll]
    for i in 0..tensors.len() {
        list.push::<E, N>(tensors.index_mut(i).as_mut_slice());
    }
    list
}

/// The operand across the buffers of `list`, which hold `tensors` and share the geometry of the
/// first, over `space`.
#[cube]
fn across<E: Float, N: Size>(
    list: BufferList,
    tensors: &mut Sequence<OwnedTensor<Vector<E, N>>>,
    space: &Partitioning,
    #[comptime] spec: TileSpec,
) -> Tile {
    let mut geometry = RuntimeGeometry::new();
    #[unroll]
    for axis in 0..comptime!(spec.projection().physical_rank()) {
        let first = tensors.index(0);
        geometry.push(first.shape(axis) as u32, first.stride(axis) as u32);
    }
    GlobalOperand::buffer_list::<E>(list, geometry, comptime!(space.space().clone()), spec)
        .tile::<E>(comptime!(space.levels().to_vec()))
}

/// Whether a kernel copies or drains the whole space at once or one leaf tile at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Walk {
    Whole,
    EachTile,
}

/// `src` copied into `dst` one leaf tile at a time.
#[cube]
fn copy_each_tile(dst: &Tile, src: &Tile, space: &Partitioning) {
    for outer in space {
        for leaf in outer.leaves() {
            let mut at = dst.at(&leaf);
            at.copy_from(&src.at(&leaf));
        }
    }
}

/// `source` copied into the operand across `buffers`, whole or a leaf tile at a time.
#[cube(launch)]
fn copy_into_buffers<E: Float, N: Size>(
    source: &TileTensor<'_>,
    buffers: &mut Sequence<OwnedTensor<Vector<E, N>>>,
    space: Partitioning,
    lines_per_buffer: u32,
    #[comptime] spec: TileSpec,
    #[comptime] walk: Walk,
    #[define(E)] _dtype: ElemType,
) {
    let list = listed::<E, N>(buffers, lines_per_buffer);
    let mut dst = across::<E, N>(list, buffers, &space, spec);
    let src = source.tile(&space);
    match walk {
        Walk::Whole => dst.copy_from(&src),
        Walk::EachTile => copy_each_tile(&dst, &src, &space),
    }
}

/// Full-size buffers of `rows x cols` values that an operand is split across, `chunk` coordinates
/// of the rows or of the columns to a buffer.
#[derive(Clone, Copy)]
struct Split {
    rows: usize,
    cols: usize,
    chunk: usize,
    along: Dimension,
    /// The cells from one row of a buffer to the next.
    row_stride: usize,
}

impl Split {
    fn columns(rows: usize, cols: usize, chunk: usize) -> Self {
        Self {
            rows,
            cols,
            chunk,
            along: COL,
            row_stride: cols,
        }
    }

    fn rows(rows: usize, cols: usize, chunk: usize) -> Self {
        Self {
            along: ROW,
            ..Self::columns(rows, cols, chunk)
        }
    }

    fn space(&self) -> Space {
        Space::new(&[(ROW, self.rows), (COL, self.cols)])
    }

    /// Lines of `width` values along the columns each buffer holds.
    fn lines_per_buffer(&self, width: usize) -> u32 {
        match self.along == ROW {
            true => self.chunk as u32,
            false => (self.chunk / width) as u32,
        }
    }

    /// The buffers the cells name.
    fn reach(&self) -> usize {
        match self.along == ROW {
            true => self.rows.div_ceil(self.chunk),
            false => self.cols.div_ceil(self.chunk),
        }
    }

    /// `held` fresh `f32` buffers, every cell `-1`.
    fn untouched(&self, client: &Client, held: usize) -> Vec<Handle> {
        self.untouched_of(client, held, f32::elem_type_native())
    }

    /// `held` fresh buffers of `dtype`, every cell `-1`.
    fn untouched_of(&self, client: &Client, held: usize, dtype: ElemType) -> Vec<Handle> {
        (0..held)
            .map(|_| {
                TestInput::builder(client.clone(), shape![self.rows, self.cols])
                    .dtype(dtype)
                    .layout(StridedLayout::Explicit(vec![self.row_stride, 1]))
                    .custom(vec![-1.0; self.rows * self.cols])
                    .generate_without_host_data()
            })
            .collect()
    }

    /// Every buffer holds `value(row, col)` on the coordinates of its chunk and `-1` elsewhere.
    fn assert_holds(
        &self,
        client: &Client,
        buffers: &[Handle],
        value: impl Fn(usize, usize) -> f32,
    ) {
        for (buffer, handle) in buffers.iter().enumerate() {
            let host = HostData::from_tensor_handle(client, handle.clone(), HostDataType::F32);
            for (row, col) in (0..self.rows).flat_map(|r| (0..self.cols).map(move |c| (r, c))) {
                let along = match self.along == ROW {
                    true => row,
                    false => col,
                };
                let expected = match along / self.chunk == buffer {
                    true => value(row, col),
                    false => -1.0,
                };
                assert_eq!(
                    host.get_f32(&[row, col]),
                    expected,
                    "buffer {buffer} holds the wrong value at [{row}, {col}]"
                );
            }
        }
    }
}

fn bindings<E: CubePrimitive>(buffers: &[Handle]) -> SequenceArg<OwnedTensor<E>> {
    buffers
        .iter()
        .map(|buffer| buffer.clone().binding().into_tensor_arg())
        .collect()
}

/// One copy into the buffers of `split`: tiles of `tile.0 x tile.1`, stored `width` values a line.
#[derive(Clone, Copy)]
struct CopyCase {
    split: Split,
    tile: (usize, usize),
    width: usize,
    walk: Walk,
    /// The buffers the list holds.
    held: usize,
    form: Form<'static>,
}

impl CopyCase {
    /// A scalar copy of the whole space, into every buffer its cells name.
    fn new(split: Split, tile: (usize, usize)) -> Self {
        Self {
            split,
            tile,
            width: 1,
            walk: Walk::Whole,
            held: split.reach(),
            form: Form::Static,
        }
    }

    fn launcher(&self, client: &Client) -> Launcher {
        let Split { rows, cols, .. } = self.split;
        let leaf = Levels::leaf(&[(ROW, self.tile.0), (COL, self.tile.1)]);
        let levels = match self.walk {
            Walk::Whole => leaf.walk_every(&[ROW, COL]).build(),
            Walk::EachTile => leaf
                .walk(&[(ROW, rows / self.tile.0), (COL, cols / self.tile.1)])
                .build(),
        };
        implied(
            client,
            Partitioning::new(self.split.space(), levels),
            self.form,
        )
    }

    fn assert_lands(&self) {
        let client = cubecl::test_device().client();
        let launcher = self.launcher(&client);
        let cols = self.split.cols;
        let source = TileInput::builder(&client, self.split.space())
            .untiled()
            .arange();
        let buffers = self.split.untouched(&client, self.held);
        copy_into_buffers::launch(
            &client,
            launcher.cube_count(),
            launcher.cube_dim(),
            self.width,
            source.arg(&launcher, self.width),
            bindings(&buffers),
            launcher.partitioning_arg(),
            self.split.lines_per_buffer(self.width),
            TileSpec::direct(&[ROW, COL]).across_buffers(self.split.along),
            self.walk,
            f32::elem_type_native(),
        );
        self.split
            .assert_holds(&client, &buffers, |row, col| (row * cols + col) as f32);
    }
}

/// A tile against the chunks of a split along the columns: wider than a chunk, narrower, as
/// wide, spanning every column, and a chunk that does not divide the extent, each landing in the
/// buffers its columns name.
#[test]
fn a_tile_lands_in_the_buffers_of_its_column_ranges() {
    let twelve = Split::columns(ROWS, COLS, CHUNK);
    let each = |tile| CopyCase {
        walk: Walk::EachTile,
        ..CopyCase::new(twelve, tile)
    };
    for copy in [
        CopyCase::new(twelve, (2, 3)),
        each((2, 2)),
        each((2, CHUNK)),
        each((2, 6)),
        each((2, COLS)),
        CopyCase::new(Split::columns(ROWS, 10, CHUNK), (2, 5)),
    ] {
        copy.assert_lands();
    }
}

/// A cell whose buffer is past the last of the list is stored nowhere.
#[test]
fn a_cell_past_the_last_buffer_is_stored_nowhere() {
    CopyCase {
        held: BUFFERS - 1,
        ..CopyCase::new(Split::columns(ROWS, COLS, CHUNK), (2, 3))
    }
    .assert_lands();
}

/// Extents only the launch knows land as known ones do.
#[test]
fn a_tile_of_dynamic_extents_lands_in_the_buffers() {
    CopyCase {
        form: Form::Dynamic,
        ..CopyCase::new(Split::columns(ROWS, COLS, CHUNK), (2, 3))
    }
    .assert_lands();
}

/// Buffers whose rows lie apart are stored into at their own row stride.
#[test]
fn rows_lying_apart_are_stored_at_their_stride() {
    for width in [1, 4] {
        let split = Split {
            row_stride: 24,
            ..Split::columns(ROWS, 16, 8)
        };
        CopyCase {
            width,
            ..CopyCase::new(split, (2, 8))
        }
        .assert_lands();
    }
}

/// Lines of four values read from a vectorized source along the columns: a chunk of four values
/// is one line, a chunk of eight is two lines to a buffer.
#[test]
fn lines_of_four_land_in_chunks_of_four_and_eight() {
    for (chunk, tile) in [(4, (2, 8)), (8, (2, 4))] {
        CopyCase {
            width: 4,
            ..CopyCase::new(Split::columns(ROWS, 16, chunk), tile)
        }
        .assert_lands();
    }
}

/// The buffer is picked by the row when the split is along the rows, from scalar and from
/// vectorized lines.
#[test]
fn rows_pick_the_buffer_when_the_split_is_along_them() {
    let rows = CopyCase::new(Split::rows(8, 8, 2), (4, 4));
    for copy in [
        rows,
        CopyCase {
            width: 4,
            walk: Walk::EachTile,
            ..rows
        },
    ] {
        copy.assert_lands();
    }
}

// ===========================================================================
// A contraction drained across the buffers
// ===========================================================================

const M: Dimension = Dimension(2);
const N: Dimension = Dimension(3);
const K: Dimension = Dimension(4);
const BLOCK: SoftwareMatmul = SoftwareMatmul::with_register_budget(16);
const DEPTH: usize = 4;
const BUFFERS: usize = 3;

/// The matmul drained one output tile at a time into the operand at that tile.
#[cube]
fn contract_each_tile<E: Float>(a: &Tile, b: &Tile, out: &Tile, space: &Partitioning) {
    for outer in space {
        for at in outer.leaves() {
            let (a_at, b_at, out_at) = (a.at(&at), b.at(&at), out.at(&at));
            let mut sum =
                out_at.register_accumulator::<E>(&a_at, &b_at, comptime!(BLOCK), Semiring::SumProd);
            sum.mma(&a_at, &b_at);
            sum.drained_into(&out_at);
        }
    }
}

/// The matmul summed over the whole output, then drained into it at once.
#[cube]
fn contract_whole<E: Float>(
    a: &Tile,
    b: &Tile,
    out: &Tile,
    space: &Partitioning,
    #[comptime] level: Level,
) {
    let sum = out.register_accumulator::<E>(a, b, comptime!(BLOCK), Semiring::SumProd);
    for region in space.over(&level).unrolled() {
        let mut sum_region = sum.at(&region);
        sum_region.mma(&a.at(&region), &b.at(&region));
    }
    sum.drained_into(out);
}

/// The matmul summed in registers and drained into the operand across the buffers: at each output
/// tile, where the tile's columns name its buffer, or over the whole output at once, a sum
/// spanning the column ranges of every buffer.
#[cube(launch)]
fn contract_into_buffers<E: Float, N: Size>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    buffers: &mut Sequence<OwnedTensor<Vector<E, N>>>,
    space: Partitioning,
    lines_per_buffer: u32,
    #[comptime] level: Level,
    #[comptime] spec: TileSpec,
    #[comptime] walk: Walk,
    #[define(E)] _dtype: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let list = listed::<E, N>(buffers, lines_per_buffer);
    let out = across::<E, N>(list, buffers, &space, spec);
    match walk {
        Walk::EachTile => contract_each_tile::<E>(&a, &b, &out, &space),
        Walk::Whole => contract_whole::<E>(&a, &b, &out, &space, level),
    }
}

/// A sum drained at its own output tile lands in the buffer its columns name; one spanning every
/// buffer's columns, drained at once, lands as the plain output would, column range by column
/// range.
#[test]
fn a_contraction_drains_into_the_buffers() {
    let (rows, cols) = (ROWS, BUFFERS * CHUNK);
    let split = Split::columns(rows, cols, CHUNK);
    let leaf = Levels::leaf(&[(M, rows), (N, CHUNK), (K, DEPTH)]);
    for walk in [Walk::EachTile, Walk::Whole] {
        let levels = match walk {
            Walk::EachTile => leaf.clone().walk(&[(N, BUFFERS)]).build(),
            Walk::Whole => leaf.clone().walk_every(&[M, N, K]).build(),
        };
        let client = cubecl::test_device().client();
        let launcher = implied(
            &client,
            Partitioning::new(Space::new(&[(M, rows), (N, cols), (K, DEPTH)]), levels),
            Form::Static,
        );
        let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
            .untiled()
            .arange();
        let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
            .untiled()
            .arange();
        let buffers = split.untouched(&client, BUFFERS);
        contract_into_buffers::launch(
            &client,
            launcher.cube_count(),
            launcher.cube_dim(),
            1,
            a.arg(&launcher, 1),
            b.arg(&launcher, 1),
            bindings(&buffers),
            launcher.partitioning_arg(),
            split.lines_per_buffer(1),
            launcher.partitioning().level(0),
            TileSpec::direct(&[M, N]).across_buffers(N),
            walk,
            f32::elem_type_native(),
        );
        split.assert_holds(&client, &buffers, |row, col| {
            (0..DEPTH)
                .map(|p| ((row * DEPTH + p) * (p * cols + col)) as f32)
                .sum()
        });
    }
}

// ===========================================================================
// Sums drained into buffers that add to them
// ===========================================================================

/// `tensors` as a list that adds `d`, a tensor of their shape.
#[cube]
fn adding_to<E: Float, N: Size>(
    tensors: &mut Sequence<OwnedTensor<Vector<E, N>>>,
    d: &Tensor<Vector<E, N>>,
    lines_per_buffer: u32,
) -> BufferList {
    listed::<E, N>(tensors, lines_per_buffer).adding::<E, N>(
        d.as_slice(),
        RuntimeGeometry::of_tensor::<Vector<E, N>>(d, 2usize),
    )
}

/// `source` copied into the operand across `buffers`, which adds `d`.
#[cube(launch)]
fn copy_adding<E: Float, N: Size>(
    source: &TileTensor<'_>,
    d: &Tensor<Vector<E, N>>,
    buffers: &mut Sequence<OwnedTensor<Vector<E, N>>>,
    space: Partitioning,
    lines_per_buffer: u32,
    #[comptime] spec: TileSpec,
    #[define(E)] _dtype: ElemType,
) {
    let list = adding_to::<E, N>(buffers, d, lines_per_buffer);
    let mut dst = across::<E, N>(list, buffers, &space, spec);
    dst.copy_from(&source.tile(&space));
}

/// One copy into the buffers of `split`, which add a tensor, stored `width` values a line.
#[derive(Clone, Copy)]
struct AddingCopy {
    split: Split,
    width: usize,
    /// The cells from one row of the addend to the next.
    addend_stride: usize,
    /// The buffers the list holds.
    held: usize,
    form: Form<'static>,
}

impl AddingCopy {
    /// A copy in lines of four values into every buffer its cells name, the addend dense.
    fn new(split: Split) -> Self {
        Self {
            split,
            width: 4,
            addend_stride: split.cols,
            held: split.reach(),
            form: Form::Static,
        }
    }

    fn addend(&self, row: usize, col: usize) -> f32 {
        (1000 + (row * self.split.cols + col) * 3) as f32
    }

    /// The addend, its rows `addend_stride` cells apart.
    fn stored_addend(&self, client: &Client) -> Handle {
        let Split { rows, cols, .. } = self.split;
        let values = (0..rows * cols).map(|i| self.addend(i / cols, i % cols));
        TestInput::builder(client.clone(), shape![rows, cols])
            .dtype(f32::elem_type_native())
            .layout(StridedLayout::Explicit(vec![self.addend_stride, 1]))
            .custom(values.collect())
            .generate_without_host_data()
    }

    fn assert_lands(&self) {
        let client = cubecl::test_device().client();
        let Self { split, width, .. } = *self;
        let levels = Levels::leaf(&[(ROW, 4), (COL, 8)])
            .walk_every(&[ROW, COL])
            .build();
        let launcher = implied(&client, Partitioning::new(split.space(), levels), self.form);
        let source = TileInput::builder(&client, split.space())
            .untiled()
            .arange();
        let buffers = split.untouched(&client, self.held);
        copy_adding::launch(
            &client,
            launcher.cube_count(),
            launcher.cube_dim(),
            width,
            source.arg(&launcher, width),
            self.stored_addend(&client).binding().into_tensor_arg(),
            bindings(&buffers),
            launcher.partitioning_arg(),
            split.lines_per_buffer(width),
            TileSpec::direct(&[ROW, COL]).across_buffers(split.along),
            f32::elem_type_native(),
        );
        split.assert_holds(&client, &buffers, |row, col| {
            (row * split.cols + col) as f32 + self.addend(row, col)
        });
    }
}

/// Each lane of a line gets the addend's own cell, whichever dimension names the buffers.
#[test]
fn a_line_is_stored_plus_the_addend_of_its_cells() {
    for split in [Split::columns(8, 16, 8), Split::rows(8, 16, 2)] {
        AddingCopy::new(split).assert_lands();
    }
}

/// The addend is read at its own row stride and the buffers stored into at theirs.
#[test]
fn an_addend_whose_rows_lie_apart_is_read_at_its_stride() {
    let split = Split {
        row_stride: 24,
        ..Split::columns(8, 16, 8)
    };
    for width in [1, 4] {
        AddingCopy {
            width,
            addend_stride: 32,
            ..AddingCopy::new(split)
        }
        .assert_lands();
    }
}

/// An addend over extents only the launch knows is added as over known ones.
#[test]
fn an_addend_of_dynamic_extents_is_added() {
    AddingCopy {
        form: Form::Dynamic,
        ..AddingCopy::new(Split::columns(8, 16, 8))
    }
    .assert_lands();
}

/// A line past the last buffer stores nothing, and the buffers held still add theirs.
#[test]
fn a_cell_past_the_last_buffer_of_an_adding_list_is_stored_nowhere() {
    let split = Split::columns(8, 16, 8);
    AddingCopy {
        held: split.reach() - 1,
        ..AddingCopy::new(split)
    }
    .assert_lands();
}

/// Each unit of a launch sums its block in registers and drains it into the buffers, which add
/// `d`, at the unit's region.
#[cube(launch)]
fn units_drain_adding<E: Float, O: Float, N: Size>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    d: &Tensor<Vector<O, N>>,
    buffers: &mut Sequence<OwnedTensor<Vector<O, N>>>,
    space: Partitioning,
    lines_per_buffer: u32,
    #[comptime] spec: TileSpec,
    #[comptime] block: SoftwareMatmul,
    #[define(E)] _dtype: ElemType,
    #[define(O)] _out: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let list = adding_to::<O, N>(buffers, d, lines_per_buffer);
    let out = across::<O, N>(list, buffers, &space, spec);
    for cube in &space {
        for plane in cube {
            for unit in plane {
                let (a_unit, b_unit) = (a.at(&unit), b.at(&unit));
                let out_unit = out.at(&unit);
                let sum =
                    out_unit.register_accumulator::<E>(&a_unit, &b_unit, block, Semiring::SumProd);
                for step in &unit {
                    let mut sum_step = sum.at(&step);
                    sum_step.mma(&a_unit.at(&step), &b_unit.at(&step));
                }
                sum.drained_into(&out_unit);
            }
        }
    }
}

/// Each cube merges its planes' partials in shared memory and drains the total into the buffers,
/// which add `d`, at its region.
#[cube(launch)]
fn totals_drain_adding<E: Float, N: Size>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    d: &Tensor<Vector<E, N>>,
    buffers: &mut Sequence<OwnedTensor<Vector<E, N>>>,
    space: Partitioning,
    lines_per_buffer: u32,
    #[comptime] spec: TileSpec,
    #[comptime] planes: usize,
    #[define(E)] _dtype: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let list = adding_to::<E, N>(buffers, d, lines_per_buffer);
    let out = across::<E, N>(list, buffers, &space, spec);
    for cube in &space {
        let out_cube = out.at(&cube);
        let total = out_cube.smem_cyclic_accumulation::<E>(planes);
        for plane in cube {
            let (a_plane, b_plane) = (a.at(&plane), b.at(&plane));
            let mut partial = out_cube.at(&plane).register_accumulator::<E>(
                &a_plane,
                &b_plane,
                comptime!(BLOCK),
                Semiring::SumProd,
            );
            partial.mma(&a_plane, &b_plane);
            total.drain_at(&partial, &plane, plane.coord(K));
        }
        total.source().drained_into(&out_cube);
    }
}

/// Fragments summed over staged operands, drained into the buffers, which add `d`.
#[cube(launch)]
fn fragments_drain_adding<E: Float, N: Size>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    d: &Tensor<Vector<E, N>>,
    buffers: &mut Sequence<OwnedTensor<Vector<E, N>>>,
    space: Partitioning,
    lines_per_buffer: u32,
    #[comptime] spec: TileSpec,
    #[comptime] level: Level,
    #[comptime] storage: StageStorage,
    #[define(E)] _dtype: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let list = adding_to::<E, N>(buffers, d, lines_per_buffer);
    let out = across::<E, N>(list, buffers, &space, spec);
    let sum = out.accumulator::<E>(&a, &b, Semiring::SumProd);
    let walk = space.over(&level);
    let mut stages = Stages::smem(&walk, &a, &b, storage, 1usize, None);
    stages.pipelined(walk, |slot, region| {
        let mut sum_step = sum.at(region);
        slot.consume(|a_stage, b_stage| {
            sum_step.mma(a_stage, b_stage);
        });
    });
    sum.drained_into(&out);
}

/// `a · b + d` over `rows x cols x depth` drained into buffers split `chunk` columns apart.
#[derive(Clone, Copy)]
struct AddendDrain {
    rows: usize,
    cols: usize,
    depth: usize,
    chunk: usize,
    /// The values a line of the output and of the rhs holds.
    width: usize,
    out: ElemType,
    lhs: fn(usize, usize) -> f32,
    rhs: fn(usize, usize) -> f32,
    addend: fn(usize, usize) -> f32,
}

impl AddendDrain {
    /// Odd on every edge, its chunk of columns divided by no block of them.
    fn odd() -> Self {
        Self {
            rows: 3,
            cols: 37,
            depth: 67,
            chunk: 19,
            width: 1,
            out: f32::elem_type_native(),
            lhs: |row, p| ((row * 67 + p) % 7) as f32 - 3.0,
            rhs: |p, col| ((p * 37 + col) % 5) as f32 - 2.0,
            addend: |row, col| (((row * 37 + col) * 7) % 13) as f32 - 6.0,
        }
    }

    /// Lines of four values, of columns a line divides.
    fn lines() -> Self {
        Self {
            cols: 36,
            chunk: 20,
            width: 4,
            ..Self::odd()
        }
    }

    /// A sum of 2049 an `f16` rounds to 2048, plus one: 2048 again where the sum is cast first,
    /// 2050 where it is not.
    fn half_tie() -> Self {
        Self {
            depth: 3,
            out: half::f16::elem_type_native(),
            lhs: |_, _| 683.0,
            rhs: |_, _| 1.0,
            addend: |_, _| 1.0,
            ..Self::odd()
        }
    }

    /// Lines of columns each buffer holds.
    fn lines_per_buffer(&self) -> u32 {
        (self.chunk / self.width) as u32
    }

    /// `value` in the output's element.
    fn stored(&self, value: f32) -> f32 {
        if self.out == half::f16::elem_type_native() {
            half::f16::from_f32(value).to_f32()
        } else {
            value
        }
    }

    fn partitioning(&self, levels: Vec<Level>) -> Partitioning {
        let space = Space::new(&[(M, self.rows), (N, self.cols), (K, self.depth)]);
        Partitioning::new(space, levels)
    }

    fn tensor(
        client: &Client,
        extents: [usize; 2],
        dtype: ElemType,
        value: fn(usize, usize) -> f32,
    ) -> TensorArg {
        let values = (0..extents[0] * extents[1])
            .map(|i| value(i / extents[1], i % extents[1]))
            .collect();
        TestInput::builder(client.clone(), shape![extents[0], extents[1]])
            .dtype(dtype)
            .custom(values)
            .generate_without_host_data()
            .binding()
            .into_tensor_arg()
    }

    fn operand(
        client: &Client,
        extents: [usize; 2],
        dimensions: &[Dimension],
        width: usize,
        value: fn(usize, usize) -> f32,
    ) -> TileTensorLaunch {
        let dtype = f32::elem_type_native();
        let spec = TileSpec::direct(dimensions).boundary(BoundaryPolicy::Every(Boundary::Zero));
        TileTensorLaunch::new(
            Self::tensor(client, extents, dtype, value),
            dtype,
            width,
            spec,
        )
    }

    /// Checks what `launch` drains, handed the operands `a` and `b`, the addend, the buffers and
    /// the output's spec.
    fn assert_lands(
        &self,
        client: &Client,
        launch: impl FnOnce([TileTensorLaunch; 2], TensorArg, &[Handle], TileSpec),
    ) {
        let Self {
            rows, cols, depth, ..
        } = *self;
        let split = Split::columns(rows, cols, self.chunk);
        let buffers = split.untouched_of(client, split.reach(), self.out);
        let operands = [
            Self::operand(client, [rows, depth], &[M, K], 1, self.lhs),
            Self::operand(client, [depth, cols], &[K, N], self.width, self.rhs),
        ];
        let addend = Self::tensor(client, [rows, cols], self.out, self.addend);
        let spec = TileSpec::direct(&[M, N])
            .boundary(BoundaryPolicy::Every(Boundary::Zero))
            .across_buffers(N);
        launch(operands, addend, &buffers, spec);
        split.assert_holds(client, &buffers, |row, col| {
            let sum = (0..depth)
                .map(|p| (self.lhs)(row, p) * (self.rhs)(p, col))
                .sum::<f32>();
            self.stored(self.stored(sum) + (self.addend)(row, col))
        });
    }
}

/// Units holding `block_rows` rows of `4` columns of the product, the planes and cubes over the
/// rest.
#[derive(Clone, Copy)]
struct UnitsDrain {
    block_rows: usize,
    planes: usize,
    units: u32,
    blocks_per_plane: usize,
    block: SoftwareMatmul,
}

impl UnitsDrain {
    const BLOCK_COLS: usize = 4;

    /// One plane of four units, one block each, which a small cube holds.
    fn small(block_rows: usize) -> Self {
        Self {
            block_rows,
            planes: 1,
            units: 4,
            blocks_per_plane: 4,
            block: SoftwareMatmul::with_register_budget(block_rows * Self::BLOCK_COLS),
        }
    }

    /// A plane of 32 units dealt 32 blocks of columns, most past the output's edge, four planes
    /// along the rows: the layout of a register-block matmul over a product of a few rows.
    fn wide(block: SoftwareMatmul) -> Self {
        Self {
            planes: 4,
            units: 32,
            blocks_per_plane: 32,
            block,
            ..Self::small(4)
        }
    }

    /// Whether the test device holds one cube of `partitioning`, a case it does not skipped.
    fn holds_a_cube(&self, client: &Client, partitioning: &Partitioning) -> bool {
        let units = partitioning.cube_dim(self.units).num_elems();
        let most = client.properties().hardware.max_units_per_cube;
        if units > most {
            ValidationResult::Skipped(format!(
                "a cube of {units} units, past the {most} this device holds"
            ))
            .enforce();
        }
        units <= most
    }

    fn assert_lands(&self, case: AddendDrain) {
        let client = cubecl::test_device().client();
        let partitioning = case.partitioning(
            Levels::leaf(&[(M, self.block_rows), (N, Self::BLOCK_COLS), (K, 4)])
                .walk_every(&[K])
                .units_distributed(N, self.blocks_per_plane)
                .planes(&[(M, self.planes)])
                .cubes(&[M, N])
                .build(),
        );
        if !self.holds_a_cube(&client, &partitioning) {
            return;
        }
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.units),
        };
        let space = partitioning.space().clone();
        let launcher = Launcher::new(&client, partitioning, &space, grid).unwrap();
        case.assert_lands(&client, |[a, b], d, buffers, spec| {
            units_drain_adding::launch(
                &client,
                launcher.cube_count(),
                launcher.cube_dim(),
                case.width,
                a,
                b,
                d,
                bindings(buffers),
                launcher.partitioning_arg(),
                case.lines_per_buffer(),
                spec,
                self.block,
                f32::elem_type_native(),
                case.out,
            )
        });
    }
}

/// Every row of a block lands the product plus the addend of its own row.
#[test]
fn units_drain_an_addend_into_buffers() {
    for block_rows in [3, 1] {
        UnitsDrain::small(block_rows).assert_lands(AddendDrain::odd());
    }
}

/// Blocks of four rows overhang an output of three, and most of a plane's 32 blocks of columns lie
/// past it, with a block of whole cells and with one that keeps a lane of partials a cell.
#[test]
fn overhanging_blocks_add_only_inside_the_output() {
    let block = SoftwareMatmul::with_register_budget(16);
    for block in [block, block.partials()] {
        UnitsDrain::wide(block).assert_lands(AddendDrain::odd());
    }
}

/// Lines of four values of a block overhanging the output add the addend's lines, where they lie
/// inside it.
#[test]
fn overhanging_lines_add_only_inside_the_output() {
    let block = SoftwareMatmul::with_register_budget(16);
    for drain in [UnitsDrain::small(4), UnitsDrain::wide(block)] {
        drain.assert_lands(AddendDrain::lines());
    }
}

/// A sum held in `f32` is cast to the buffers' `f16` before the addend is added.
#[test]
fn a_half_precision_output_adds_in_its_own_element() {
    let client = cubecl::test_device().client();
    if !client
        .properties()
        .supports_type(half::f16::elem_type_native())
    {
        ValidationResult::Skipped("device stores no f16".to_string()).enforce();
        return;
    }
    UnitsDrain::small(3).assert_lands(AddendDrain::half_tie());
}

/// Three planes' partials merged in shared memory, the total drained into the buffers over cube
/// boxes wider than the output, so the addend follows the copy's own rows and not the box's.
#[test]
fn a_merged_total_drains_an_addend_into_buffers() {
    let planes = 3;
    let client = cubecl::test_device().client();
    let case = AddendDrain {
        depth: 24,
        ..AddendDrain::odd()
    };
    let launcher = implied(
        &client,
        case.partitioning(
            Levels::leaf(&[(M, 4), (N, 64), (K, case.depth / planes)])
                .planes(&[(K, planes)])
                .cubes(&[M, N])
                .build(),
        ),
        Form::Static,
    );
    case.assert_lands(&client, |[a, b], d, buffers, spec| {
        totals_drain_adding::launch(
            &client,
            launcher.cube_count(),
            launcher.cube_dim(),
            1,
            a,
            b,
            d,
            bindings(buffers),
            launcher.partitioning_arg(),
            case.lines_per_buffer(),
            spec,
            planes,
            f32::elem_type_native(),
        )
    });
}

/// A cmma sum drained into the buffers, its fragments bouncing through their scratch or written
/// out of their units' registers, whichever the device states.
#[test]
fn a_cmma_sum_drains_an_addend_into_buffers() {
    let edge = 8;
    let client = cubecl::test_device().client();
    let dtype = f32::elem_type_native();
    let offered = client.properties().features.matmul.cmma.iter().any(|cfg| {
        [cfg.a_type, cfg.b_type, cfg.cd_type] == [dtype; 3]
            && [cfg.m, cfg.n, cfg.k] == [edge as u32; 3]
    });
    if !offered {
        ValidationResult::Skipped("no 8x8x8 cmma fragment over f32".to_string()).enforce();
        return;
    }
    let case = AddendDrain {
        rows: edge,
        cols: edge,
        depth: 3 * edge,
        chunk: 4,
        ..AddendDrain::odd()
    };
    let launcher = implied(
        &client,
        case.partitioning(
            Levels::leaf(&[(M, edge), (N, edge), (K, edge)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );
    case.assert_lands(&client, |[a, b], d, buffers, spec| {
        fragments_drain_adding::launch(
            &client,
            launcher.cube_count(),
            launcher.cube_dim(),
            1,
            a,
            b,
            d,
            bindings(buffers),
            launcher.partitioning_arg(),
            case.lines_per_buffer(),
            spec,
            launcher.partitioning().level(0),
            StageStorage::STRIDED,
            dtype,
        )
    });
}
