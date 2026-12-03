//! A tile written into several buffers of one shape, the buffer its column names
//! ([`TileSpec::across_buffers`]).
//!
//! Full-size buffers stand for the buffers of a [`BufferList`]. A cell lands in the buffer
//! `coordinate / chunk` at the offset it has in one buffer, so each buffer holds values on its own
//! range of the split dimension only. Untouched cells keep `-1`, so a store that lands one cell or
//! one buffer over shows up as another cell's value rather than as a near miss.

use super::{Form, implied};
use crate::support::{HostData, HostDataType, StridedLayout, TestInput, TileInput};
use cubecl::{prelude::*, zspace::shape};
use cubecl_tile::kind::{BufferList, GlobalOperand, LinesPerBuffer};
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

    /// `held` fresh buffers, every cell `-1`.
    fn untouched(&self, client: &Client, held: usize) -> Vec<Handle> {
        (0..held)
            .map(|_| {
                TestInput::builder(client.clone(), shape![self.rows, self.cols])
                    .dtype(f32::elem_type_native())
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
