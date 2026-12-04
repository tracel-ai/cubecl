//! A storage-tiled operand masks and clamps where its coordinates do: `a` is stored
//! `[m / 16][k][m % 16]`, `M` as two pieces and `K` whole, and contracted through the software
//! matmul, which reads it through its N-D view. The window decides what a coordinate reads; the
//! split into pieces only says where it lies.

use crate::support::{HostData, HostDataType, TestInput};
use cubecl::{prelude::*, std::tensor::TensorHandle, zspace::Shape};
use cubecl_tile::kind::{Boundary, Storage};
use cubecl_tile::stage::Pipelining;
use cubecl_tile::{
    Dimension, Level, Levels, Partitioning, Projection, Semiring, SoftwareMatmul, Space, Tile,
    TileSpec, TileTensor, TileTensorLaunch,
};

use super::{Form, implied};

const M: Dimension = Dimension(0);
const N: Dimension = Dimension(1);
const K: Dimension = Dimension(2);

/// The rows of a stored tile of `a`.
const TILE_ROWS: usize = 16;
/// The product's rows, three tiles of them, and its columns.
const ROWS: usize = 48;
const COLS: usize = 4;
/// The depth `a` stores.
const DEPTH: usize = 8;

/// `c = a · b`, a leaf of one tile of rows at a time, `a` placed at row `from` and read up to row
/// `until`.
#[cube(launch)]
fn placed_matmul(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    from: usize,
    until: usize,
) {
    let a = a.tile(&space).within(M, from, until);
    contract(&a, &b.tile(&space), &mut c.tile_mut(&space), &space, level);
}

/// `c = a · b`, a leaf of one tile of rows at a time, `a` read where it lies.
#[cube(launch)]
fn plain_matmul(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
) {
    contract(
        &a.tile(&space),
        &b.tile(&space),
        &mut c.tile_mut(&space),
        &space,
        level,
    );
}

/// `c = a · b` region by region through the software matmul, `c` zeroed first.
#[cube]
fn contract(a: &Tile, b: &Tile, c: &mut Tile, space: &Partitioning, #[comptime] level: Level) {
    c.zero();
    for region in space.over(&level).unrolled() {
        let mut c_r = c.at(&region).accumulating(
            comptime!(SoftwareMatmul::with_register_budget(64)),
            Semiring::SumProd,
        );
        c_r.mma(&a.at(&region), &b.at(&region), Pipelining::SINGLE);
    }
}

fn value(i: usize) -> f32 {
    ((i * 7 + i / 3) % 9) as f32 - 4.0
}

/// How `c`'s rows read `a`'s.
#[derive(Clone, Copy, Debug)]
enum Rows {
    /// `a` placed at row `from` and read up to row `until`, zero past it.
    Placed { from: usize, until: usize },
    /// `a` read where it lies over `rows` rows, clamped onto its last.
    Clamped { rows: usize },
}

/// `c = a · b` over `depth` of `k`, `a` stored `ROWS` by `DEPTH` under `boundaries` and its rows
/// read as `rows` says; the product, and the one the host computes.
fn product(depth: usize, rows: Rows, boundaries: &[Option<Boundary>]) -> (HostData, Vec<f32>) {
    let client = cubecl::test_device().client();
    let out_rows = match rows {
        Rows::Placed { .. } => ROWS,
        Rows::Clamped { rows } => rows,
    };
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, out_rows), (N, COLS), (K, depth)]),
            Levels::leaf(&[(M, TILE_ROWS), (N, COLS), (K, depth)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );
    let a: Vec<f32> = (0..ROWS * DEPTH).map(value).collect();
    let mut stored = vec![0f32; ROWS * DEPTH];
    for (at, &v) in a.iter().enumerate() {
        let (m, k) = (at / DEPTH, at % DEPTH);
        stored[m / TILE_ROWS * DEPTH * TILE_ROWS + k * TILE_ROWS + m % TILE_ROWS] = v;
    }
    let b: Vec<f32> = (0..depth * COLS).map(|i| value(i + 5)).collect();
    let dtype = f32::elem_type_native();
    let a_handle = TensorHandle::new(
        client.create_from_slice(f32::as_bytes(&stored)),
        vec![ROWS / TILE_ROWS, DEPTH, TILE_ROWS],
        vec![DEPTH * TILE_ROWS, TILE_ROWS, 1],
        dtype,
    );
    let b_handle = TensorHandle::new(
        client.create_from_slice(f32::as_bytes(&b)),
        vec![depth, COLS],
        vec![COLS, 1],
        dtype,
    );
    let c = TestInput::builder(client.clone(), Shape::from(vec![out_rows, COLS]))
        .zeros()
        .generate_without_host_data();
    let a_spec = TileSpec::new(Projection::tiled(&[M, K], &[(M, 0), (K, 0), (M, 1)]))
        .with_storage(Storage::Tiled(None))
        .boundaries(boundaries);
    let c_spec = TileSpec::direct(&[M, N]).boundaries(&[Some(Boundary::Zero), None]);
    let a_arg = TileTensorLaunch::new(a_handle.binding().into_tensor_arg(), dtype, 1, a_spec);
    let b_arg = TileTensorLaunch::new(
        b_handle.binding().into_tensor_arg(),
        dtype,
        1,
        TileSpec::direct(&[K, N]),
    );
    let c_arg = TileTensorLaunch::new(c.clone().binding().into_tensor_arg(), c.dtype, 1, c_spec);
    let level = launcher.partitioning().level(0);
    match rows {
        Rows::Placed { from, until } => placed_matmul::launch(
            &client,
            launcher.cube_count(),
            launcher.cube_dim(),
            a_arg,
            b_arg,
            c_arg,
            launcher.partitioning_arg(),
            level,
            from,
            until,
        ),
        Rows::Clamped { .. } => plain_matmul::launch(
            &client,
            launcher.cube_count(),
            launcher.cube_dim(),
            a_arg,
            b_arg,
            c_arg,
            launcher.partitioning_arg(),
            level,
        ),
    }
    let got = HostData::from_tensor_handle(&client, c, HostDataType::F32);
    let source_row = |i: usize| match rows {
        Rows::Placed { from, until } => (i + from < until).then_some(i + from),
        Rows::Clamped { .. } => Some(i.min(ROWS - 1)),
    };
    let mut want = vec![0f32; out_rows * COLS];
    for (i, row) in want.chunks_mut(COLS).enumerate() {
        let Some(r) = source_row(i) else { continue };
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (0..depth)
                .map(|l| a[r * DEPTH + l.min(DEPTH - 1)] * b[l * COLS + j])
                .sum();
        }
    }
    (got, want)
}

fn assert_product((got, want): (HostData, Vec<f32>), case: &str) {
    let rows = want.len() / COLS;
    for i in 0..rows {
        for j in 0..COLS {
            assert_eq!(
                got.get_f32(&[i, j]),
                want[i * COLS + j],
                "({i}, {j}), {case}"
            );
        }
    }
}

/// Rows past `within`'s end read zero, inside a stored tile as past one.
#[test]
fn a_tiled_operand_placed_within_rows_reads_zero_past_them() {
    assert_product(
        product(
            DEPTH,
            Rows::Placed { from: 0, until: 40 },
            &[Some(Boundary::Zero), None],
        ),
        "rows up to 40",
    );
}

/// A window placed eight rows into the buffer, half a stored tile, and cut a tile of rows at a
/// time from there: each window's origin along `M` falls inside a stored tile.
#[test]
fn a_tiled_operand_placed_mid_tile_reads_from_its_origin() {
    assert_product(
        product(
            DEPTH,
            Rows::Placed { from: 8, until: 40 },
            &[Some(Boundary::Zero), None],
        ),
        "rows 8 to 40",
    );
}

/// `k` past the buffer's depth reads its last column, `k` stored whole beside `m`'s pieces.
#[test]
fn a_tiled_operand_clamped_along_a_whole_coordinate_reads_its_edge() {
    assert_product(
        product(
            DEPTH + 2,
            Rows::Placed {
                from: 0,
                until: ROWS,
            },
            &[Some(Boundary::Zero), Some(Boundary::Clamp)],
        ),
        "k clamped onto its last column",
    );
}

/// Rows past the buffer read its last row, `m` stored as two pieces.
#[test]
fn a_tiled_operand_clamped_along_a_coordinate_stored_as_pieces_reads_its_edge() {
    assert_product(
        product(
            DEPTH,
            Rows::Clamped { rows: 52 },
            &[Some(Boundary::Clamp), None],
        ),
        "m clamped onto its last row",
    );
}
