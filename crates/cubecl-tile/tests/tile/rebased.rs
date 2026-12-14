//! A run of a buffer packed with several reads zero and skips writes outside itself, whether its
//! operand is direct or gathered.

use crate::support::{HostData, HostDataType};
use cubecl::{prelude::*, std::tensor::TensorHandle};
use cubecl_tile::layout::PhysicalAxisMap;
use cubecl_tile::{
    Dimension, Level, Levels, Partitioning, Projection, Semiring, SoftwareMatmul, Space, Tile,
    TileSpec, TileTensor, TileTensorLaunch,
};

use super::{Form, implied};

const M: Dimension = Dimension(0);
const N: Dimension = Dimension(1);
const K: Dimension = Dimension(2);
const R: Dimension = Dimension(3);

/// The rows the packed buffer holds.
const PACKED: usize = 20;
/// The rows of a launch, more than a run holds.
const ROWS: usize = 8;
const COLS: usize = 4;
const DEPTH: usize = 4;
const TAPS: usize = 3;
/// What an output holds where nothing writes it.
const UNWRITTEN: f32 = -1.0;

/// `c = a · b`, `a` the run of `extent` rows from `from`, moved by `shift`.
#[cube(launch)]
fn matmul_from_run(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    from: usize,
    shift: i32,
    extent: usize,
) {
    let a = a.tile(&space).rebased_along(M, from, shift, extent);
    contract(&a, &b.tile(&space), &mut c.tile_mut(&space), &space, level);
}

/// `c = a · b` into the run of `extent` rows of `c` from `from`.
#[cube(launch)]
fn matmul_into_run(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    from: usize,
    shift: i32,
    extent: usize,
) {
    let mut c = c.tile_mut(&space).rebased_along(M, from, shift, extent);
    contract(&a.tile(&space), &b.tile(&space), &mut c, &space, level);
}

/// The conv of `weight` over the run of `extent` rows of `input` from `from`.
#[cube(launch)]
fn conv_over_run(
    input: &TileTensor<'_>,
    weight: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    from: usize,
    extent: usize,
) {
    let input = input.tile(&space).rebased_along(M, from, 0i32, extent);
    contract(
        &input,
        &weight.tile(&space),
        &mut out.tile_mut(&space),
        &space,
        level,
    );
}

#[cube]
fn contract(a: &Tile, b: &Tile, c: &mut Tile, space: &Partitioning, #[comptime] level: Level) {
    c.zero();
    for region in space.over(&level).unrolled() {
        let mut c_r = c.at(&region).accumulating(
            comptime!(SoftwareMatmul::with_register_budget(16)),
            Semiring::SumProd,
        );
        c_r.mma(&a.at(&region), &b.at(&region));
    }
}

fn value(i: usize) -> f32 {
    ((i * 7 + i / 3) % 9) as f32 - 4.0
}

fn values(len: usize) -> Vec<f32> {
    (0..len).map(value).collect()
}

fn handle(client: &Client, data: &[f32], rows: usize, cols: usize) -> TensorHandle {
    TensorHandle::new(
        client.create_from_slice(f32::as_bytes(data)),
        vec![rows, cols],
        vec![cols, 1],
        f32::elem_type_native(),
    )
}

fn arg(handle: TensorHandle, spec: TileSpec) -> TileTensorLaunch {
    lines(handle, spec, 1)
}

/// `handle` read `width` values a line.
fn lines(handle: TensorHandle, spec: TileSpec, width: usize) -> TileTensorLaunch {
    let dtype = handle.dtype;
    TileTensorLaunch::new(handle.binding().into_tensor_arg(), dtype, width, spec)
}

fn assert_rows(client: &Client, got: TensorHandle, want: &[f32]) {
    let got = HostData::from_tensor_handle(client, got, HostDataType::F32);
    for (i, row) in want.chunks(COLS).enumerate() {
        for (j, &cell) in row.iter().enumerate() {
            assert_eq!(got.get_f32(&[i, j]), cell, "({i}, {j})");
        }
    }
}

/// `matmul_from_run` against the host's product over rows `from + i + shift`, `a` and `b` read
/// `width` values of `k` and of `n` a line.
fn check_read(from: usize, shift: i32, extent: usize, width: usize) {
    let client = cubecl::test_device().client();
    let launcher = implied(&client, matmul_space(), Form::Static);
    let a = values(PACKED * DEPTH);
    let b = values(DEPTH * COLS);
    let c = handle(&client, &[UNWRITTEN; ROWS * COLS], ROWS, COLS);
    matmul_from_run::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        lines(
            handle(&client, &a, PACKED, DEPTH),
            TileSpec::direct(&[M, K]),
            width,
        ),
        lines(
            handle(&client, &b, DEPTH, COLS),
            TileSpec::direct(&[K, N]),
            width,
        ),
        lines(c.clone(), TileSpec::direct(&[M, N]), width),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        from,
        shift,
        extent,
    );

    let mut want = vec![0.0; ROWS * COLS];
    for (i, row) in want.chunks_mut(COLS).enumerate() {
        let at = i as i32 + shift;
        if at < 0 || at as usize >= extent {
            continue;
        }
        let source = from + at as usize;
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (0..DEPTH)
                .map(|k| a[source * DEPTH + k] * b[k * COLS + j])
                .sum();
        }
    }
    assert_rows(&client, c, &want);
}

fn matmul_space() -> Partitioning {
    Partitioning::new(
        Space::new(&[(M, ROWS), (N, COLS), (K, DEPTH)]),
        Levels::leaf(&[(M, 4), (N, COLS), (K, DEPTH)])
            .walk_every(&[M, N, K])
            .build(),
    )
}

#[test]
fn a_run_reads_from_its_start_and_zero_past_its_extent() {
    check_read(5, 0, 6, 1);
}

#[test]
fn a_run_moved_back_reads_zero_before_its_start() {
    check_read(5, -3, 7, 1);
}

#[test]
fn a_run_of_a_vectorized_operand_reads_from_its_start() {
    check_read(5, -1, 6, 4);
}

#[test]
fn an_empty_run_at_the_end_of_its_buffer_reads_zero() {
    check_read(PACKED, 0, 0, 1);
}

#[test]
fn a_run_written_leaves_the_rest_of_the_buffer() {
    let client = cubecl::test_device().client();
    let launcher = implied(&client, matmul_space(), Form::Static);
    let (from, shift, extent) = (5, -2, 5);
    let a = values(ROWS * DEPTH);
    let b = values(DEPTH * COLS);
    let c = handle(&client, &[UNWRITTEN; PACKED * COLS], PACKED, COLS);
    matmul_into_run::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        arg(handle(&client, &a, ROWS, DEPTH), TileSpec::direct(&[M, K])),
        arg(handle(&client, &b, DEPTH, COLS), TileSpec::direct(&[K, N])),
        arg(c.clone(), TileSpec::direct(&[M, N])),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        from,
        shift,
        extent,
    );

    let mut want = vec![UNWRITTEN; PACKED * COLS];
    for i in 0..ROWS {
        let at = i as i32 + shift;
        if at < 0 || at as usize >= extent {
            continue;
        }
        for j in 0..COLS {
            want[(from + at as usize) * COLS + j] =
                (0..DEPTH).map(|k| a[i * DEPTH + k] * b[k * COLS + j]).sum();
        }
    }
    assert_rows(&client, c, &want);
}

#[test]
fn a_gathered_run_convolves_over_its_rows_alone() {
    let client = cubecl::test_device().client();
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, ROWS), (N, COLS), (R, TAPS), (K, DEPTH)]),
            Levels::leaf(&[(M, 4), (N, COLS), (R, TAPS), (K, DEPTH)])
                .walk_every(&[M, N, R, K])
                .build(),
        ),
        Form::Static,
    );
    let (from, extent) = (7, 6);
    let input = values(PACKED * DEPTH);
    let weight = values(TAPS * DEPTH * COLS);
    let out = handle(&client, &[UNWRITTEN; ROWS * COLS], ROWS, COLS);
    let causal = TileSpec::new(Projection::new(
        &[M, R, K],
        &[
            PhysicalAxisMap::affine(&[(M, 1), (R, 1)]).shifted(1 - TAPS as isize),
            PhysicalAxisMap::of(K),
        ],
    ));
    let weights = TensorHandle::new(
        client.create_from_slice(f32::as_bytes(&weight)),
        vec![TAPS, DEPTH, COLS],
        vec![DEPTH * COLS, COLS, 1],
        f32::elem_type_native(),
    );
    conv_over_run::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        arg(handle(&client, &input, PACKED, DEPTH), causal),
        arg(weights, TileSpec::direct(&[R, K, N])),
        arg(out.clone(), TileSpec::direct(&[M, N])),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        from,
        extent,
    );

    let mut want = vec![0.0; ROWS * COLS];
    for (i, row) in want.chunks_mut(COLS).enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            for r in 0..TAPS {
                let Some(at) = (i + r).checked_sub(TAPS - 1).filter(|&at| at < extent) else {
                    continue;
                };
                *cell += (0..DEPTH)
                    .map(|k| input[(from + at) * DEPTH + k] * weight[(r * DEPTH + k) * COLS + j])
                    .sum::<f32>();
            }
        }
    }
    assert_rows(&client, out, &want);
}
