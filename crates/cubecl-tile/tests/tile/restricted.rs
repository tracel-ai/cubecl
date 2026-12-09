//! A tile's Restriction ([`Tile::restricted`]): its values at one index of one dimension, read
//! and written as a tile over the others, and a tile placed at a region over more dimensions than
//! its own Space.

use crate::support::{HostData, HostDataType, TestInput};
use crate::tile::{Form, implied, uncut};
use cubecl::std::tensor::layout::CoordsDyn;
use cubecl::{prelude::*, std::tensor::TensorHandle, zspace::Shape};
use cubecl_tile::*;

/// Rows.
const A: Dimension = Dimension(0);
/// The dimension a restriction holds: two indices, as a weight's gate and up are.
const S: Dimension = Dimension(1);
/// Columns, the innermost.
const B: Dimension = Dimension(2);

const ROWS: usize = 3;
const ROLES: usize = 2;
const COLUMNS: usize = 6;
/// The vector widths a row is read and written in: one value a load, and two, a load that holds
/// several of `B`'s values and none of `S`'s.
const WIDTHS: [usize; 2] = [1, 2];

/// `x[a, s, b]`, distinct everywhere, so a read of the wrong index lands on another value.
fn value(a: usize, s: usize, b: usize) -> f32 {
    (a * 100 + s * 10 + b) as f32
}

fn space() -> Space {
    Space::new(&[(A, ROWS), (S, ROLES), (B, COLUMNS)])
}

fn input(client: &Client, values: Vec<f32>, shape: Shape) -> TensorHandle {
    TestInput::builder(client.clone(), shape)
        .dtype(f32::elem_type_native())
        .custom(values)
        .generate_without_host_data()
}

fn whole(client: &Client) -> TensorHandle {
    let values = (0..ROWS * ROLES * COLUMNS)
        .map(|i| value(i / (ROLES * COLUMNS), i / COLUMNS % ROLES, i % COLUMNS))
        .collect();
    input(client, values, Shape::new([ROWS, ROLES, COLUMNS]))
}

/// A `[rows, columns]` buffer of a value no cell of `x` holds, so a cell left unwritten fails.
fn unwritten(client: &Client) -> TensorHandle {
    input(
        client,
        vec![-1.0; ROWS * COLUMNS],
        Shape::new([ROWS, COLUMNS]),
    )
}

/// `handle` bound `width` values a load, as `spec` says.
fn arg(handle: &TensorHandle, width: usize, spec: TileSpec) -> TileTensorLaunch {
    TileTensorLaunch::new(
        handle.clone().binding().into_tensor_arg(),
        f32::elem_type_native(),
        width,
        spec,
    )
}

/// `(a, b)` as the coordinates of a view over `[A, B]`, `b` in loads.
#[cube]
fn coordinates(a: u32, b: u32) -> CoordsDyn {
    let mut at = CoordsDyn::new();
    at.push(a);
    at.push(b);
    at
}

/// `out[a, b] = x[a, index, b]`, read through `x`'s restriction `width` values a load.
#[cube(launch)]
fn read_restricted(
    x: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] index: usize,
    #[comptime] width: usize,
) {
    let size!(W) = width;
    let restricted = x.tile(&space).restricted(S, index);
    let read = restricted.view::<f32, W>();
    let mut out = out.tile_mut(&space);
    let mut write = out.view_mut::<f32, W>();
    for a in 0..comptime!(ROWS as u32) {
        for b in 0..comptime!((COLUMNS / width) as u32) {
            write.write(coordinates(a, b), read.read(coordinates(a, b)));
        }
    }
}

/// `x[a, index, b] = from[a, b]`, written through `x`'s restriction `width` values a load.
#[cube(launch)]
fn write_restricted(
    x: &mut TileTensor<'_>,
    from: &TileTensor<'_>,
    space: Partitioning,
    #[comptime] index: usize,
    #[comptime] width: usize,
) {
    let size!(W) = width;
    let mut restricted = x.tile_mut(&space).restricted(S, index);
    let from = from.tile(&space);
    let read = from.view::<f32, W>();
    let mut write = restricted.view_mut::<f32, W>();
    for a in 0..comptime!(ROWS as u32) {
        for b in 0..comptime!((COLUMNS / width) as u32) {
            write.write(coordinates(a, b), read.read(coordinates(a, b)));
        }
    }
}

/// A cube a row: each places `out`, over `[A, B]`, at its region over `[A, S, B]`, and writes
/// there `x`'s region restricted at `index`.
#[cube(launch)]
fn restrict_each_cube(
    x: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] index: usize,
) {
    let x = x.tile(&space);
    let out = out.tile_mut(&space);
    for cube in space {
        let mut placed = out.at(&cube);
        let restricted = x.at(&cube).restricted(S, index);
        if UNIT_POS == 0 {
            let read = restricted.view::<f32, Const<1>>();
            let mut write = placed.view_mut::<f32, Const<1>>();
            for b in 0..comptime!(COLUMNS as u32) {
                write.write(coordinates(0u32, b), read.read(coordinates(0u32, b)));
            }
        }
    }
}

fn assert_rows(client: &Client, got: TensorHandle, want: impl Fn(usize, usize) -> f32) {
    let got = HostData::from_tensor_handle(client, got, HostDataType::F32);
    for a in 0..ROWS {
        for b in 0..COLUMNS {
            let (have, want) = (got.get_f32(&[a, b]), want(a, b));
            assert_eq!(have, want, "at ({a}, {b})");
        }
    }
}

/// Restricted at either index, read one value a load or two, the tile reads that index's cells and
/// no other.
#[test]
fn a_restriction_reads_the_cells_at_its_index() {
    let client: Client = cubecl::test_device().client();
    let x = whole(&client);
    let launch = uncut(&client, &space(), &space());
    for index in 0..ROLES {
        for width in WIDTHS {
            let out = unwritten(&client);
            read_restricted::launch(
                &client,
                launch.cube_count(),
                launch.cube_dim(),
                arg(&x, width, TileSpec::direct(&[A, S, B])),
                arg(&out, width, TileSpec::direct(&[A, B])),
                launch.partitioning_arg(),
                index,
                width,
            );
            assert_rows(&client, out, |a, b| value(a, index, b));
        }
    }
}

/// A write through the restriction at 1 lands on that index's cells and leaves index 0's as
/// they were.
#[test]
fn a_restriction_writes_only_its_index() {
    let client: Client = cubecl::test_device().client();
    let launch = uncut(&client, &space(), &space());
    for width in WIDTHS {
        let x = whole(&client);
        let written = |a: usize, b: usize| -((a * COLUMNS + b) as f32) - 2.0;
        let from = input(
            &client,
            (0..ROWS * COLUMNS)
                .map(|i| written(i / COLUMNS, i % COLUMNS))
                .collect(),
            Shape::new([ROWS, COLUMNS]),
        );
        write_restricted::launch(
            &client,
            launch.cube_count(),
            launch.cube_dim(),
            arg(&x, width, TileSpec::direct(&[A, S, B])),
            arg(&from, width, TileSpec::direct(&[A, B])),
            launch.partitioning_arg(),
            1,
            width,
        );
        let got = HostData::from_tensor_handle(&client, x, HostDataType::F32);
        for a in 0..ROWS {
            for b in 0..COLUMNS {
                assert_eq!(
                    got.get_f32(&[a, 0, b]),
                    value(a, 0, b),
                    "index 0 at ({a}, {b})"
                );
                assert_eq!(
                    got.get_f32(&[a, 1, b]),
                    written(a, b),
                    "index 1 at ({a}, {b})"
                );
            }
        }
    }
}

/// A tile over `[A, B]` placed at a cube's region over `[A, S, B]` is that region's rows, whatever
/// it says of `S`, so each cube's restriction of its region of `x` lands in its own rows.
#[test]
fn a_tile_placed_at_a_region_over_more_dimensions_takes_its_own() {
    let client: Client = cubecl::test_device().client();
    let x = whole(&client);
    let out = unwritten(&client);
    let launch = implied(
        &client,
        Partitioning::new(
            space(),
            Levels::leaf(&[(A, 1), (S, ROLES), (B, COLUMNS)])
                .planes(&[(A, 1)])
                .cubes(&[A])
                .build(),
        ),
        Form::Static,
    );
    restrict_each_cube::launch(
        &client,
        launch.cube_count(),
        launch.cube_dim(),
        arg(&x, 1, TileSpec::direct(&[A, S, B])),
        arg(&out, 1, TileSpec::direct(&[A, B])),
        launch.partitioning_arg(),
        1,
    );
    assert_rows(&client, out, |a, b| value(a, 1, b));
}
