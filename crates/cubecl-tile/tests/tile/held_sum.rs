//! A sum a plane holds in manual-mma fragments, its right operand staged in lines
//! ([`Tile::scratch_in_lines`]), scaled and added to a procedural bias where it is held
//! ([`DimensionSlices::scale_add`]), then drained into a window that lists its dimensions in the
//! other order, a one-wide one between them, against the host.
//!
//! Also a register sum over a gathered or a computed operand, contracted a tap step at a time and
//! drained as it is or mapped by a [`CellMapper`], against the host.
//!
//! [`Tile::scratch_in_lines`]: cubecl_tile::Tile::scratch_in_lines
//! [`DimensionSlices::scale_add`]: cubecl_tile::DimensionSlices::scale_add

use crate::support::{HostData, HostDataType, TestInput, ValidationResult};
use cubecl::{client::Client, prelude::*, std::tensor::TensorHandle, zspace::Shape};
use cubecl_tile::{
    CellMapper, CellMapperExpand, Dimension, Launcher, Levels, Partitioning, Projection, Region,
    Scratch, Semiring, SoftwareMatmul, Space, StageStorage, Tile, TileSpec, TileTensor,
    TileTensorLaunch,
    kind::Boundary,
    launch::BoundaryPolicy,
    layout::PhysicalAxisMap,
    procedural::{MemoryValues, Procedural, Reads, Recipe, RecipeCoords, RecipeExpand, Sum},
    space::Coords,
};

use super::{Form, implied};

const M: Dimension = Dimension(0);
const N: Dimension = Dimension(1);
const K: Dimension = Dimension(2);
/// A head, one wide.
const H: Dimension = Dimension(3);
/// Channels, contracted within each tap.
const C: Dimension = Dimension(4);

const SCALE: f32 = 2.0;
const SLOPE: f32 = 0.25;
/// Cells a line of the staged right operand holds.
const LINE: usize = 4;

/// What a cell is added to: how far its row lies past its column.
#[derive(CubeType, Clone)]
struct Slope {
    slope: f32,
}

#[cube]
impl Recipe<f32> for Slope {
    fn evaluate(&self, coordinates: &RecipeCoords) -> f32 {
        let (m, n) = (coordinates.along(M), coordinates.along(N));
        self.slope * (f32::cast_from(m) - f32::cast_from(n))
    }
}

impl Reads for SlopeExpand {
    fn reads(&self, _scope: &cubecl::ir::Scope, dimension: Dimension) -> bool {
        dimension == M || dimension == N
    }
}

/// `plane`'s window of `rhs` in its shared memory, served `L` cells a line, each line gathered and
/// written by one of its units.
#[cube]
fn staged_in_lines<L: Size>(plane: &Region, rhs: &Tile) -> Tile {
    let mut stage = Tile::scratch_in_lines::<half::f16>(
        &plane.walk(),
        comptime!(vec![N, K]),
        StageStorage::STRIDED,
        L::value().comptime(),
    );
    let window = rhs.at(plane);
    let cells = window.flat::<half::f16, Const<1>>();
    let mut staged = stage.flat_mut::<half::f16, L>();
    let lines = staged.shape();
    let mut line = UNIT_POS_PLANE as usize;
    while line < lines {
        let mut gathered = Vector::<half::f16, L>::empty();
        #[unroll]
        for cell in 0..L::value() {
            gathered.insert(cell, cells.read(line * L::value() + cell).extract(0usize));
        }
        staged.write(line, gathered);
        line += PLANE_DIM as usize;
    }
    sync_plane();
    stage
}

#[cube(launch)]
fn scaled_and_drained_across<L: Size>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    scale: f32,
    slope: f32,
    space: Partitioning,
) {
    let (lhs, rhs, out) = (lhs.tile(&space), rhs.tile(&space), out.tile_mut(&space));
    let dimensions = comptime!(space.space().subspace(&[M, N]));
    let bias =
        Procedural::new::<f32, Slope>(dimensions.clone(), Slope { slope }).tile_in::<f32>(&space);
    let shape = Procedural::zero::<f32>(dimensions).tile_in::<f32>(&space);
    for cube in space {
        for plane in cube {
            let (lhs_p, rhs_p) = (lhs.at(&plane), staged_in_lines::<L>(&plane, &rhs));
            let mut sum = shape.at(&plane).rescaled_accumulator::<f32>(
                &lhs_p,
                &rhs_p,
                Semiring::SumProd,
                Scratch::None,
            );
            sum.zero();
            for stage in plane.walk() {
                for fragment in stage.walk().unrolled() {
                    let mut cell = sum.at(&fragment);
                    cell.mma(&lhs_p.at(&fragment), &rhs_p.at(&fragment));
                }
            }
            sum.along(N).scale_add::<f32>(scale, &bias.at(&plane));
            sum.drained_into(&out.at(&plane));
        }
    }
}

/// Every square `f16` instruction summing in `f32` that `client` offers as the tile's own transport
/// runs it.
fn square_instructions(client: &Client) -> Vec<usize> {
    let (f16_ty, f32_ty) = (half::f16::elem_type_native(), f32::elem_type_native());
    let mut sizes: Vec<usize> = (client.properties().features.matmul.mma.iter())
        .filter(|config| {
            [config.a_type, config.b_type, config.cd_type] == [f16_ty, f16_ty, f32_ty]
                && config.m == config.n
                && config.n == config.k
        })
        .map(|config| config.m as usize)
        .collect();
    sizes.dedup();
    sizes
}

fn input(client: &Client, shape: [usize; 2], salt: usize) -> (TensorHandle, Vec<f32>) {
    // Multiples of 1/64 within ±1, which `f16` holds exactly.
    let values: Vec<f32> = (0..shape[0] * shape[1])
        .map(|i| ((i * 2654435761 + salt * 40503) % 128) as f32 / 64. - 1.)
        .collect();
    let handle = TestInput::builder(client.clone(), Shape::new(shape))
        .dtype(half::f16::elem_type_native())
        .custom(values.clone())
        .generate_without_host_data();
    (handle, values)
}

/// A plane's grid of fragments, its rows the output's last dimension.
fn check(client: &Client, tile: usize) {
    let (m, n, k) = (2 * tile, 3 * tile, 2 * tile);
    let (f16_ty, f32_ty) = (half::f16::elem_type_native(), f32::elem_type_native());
    let ((lhs, lhs_host), (rhs, rhs_host)) = (input(client, [m, k], 1), input(client, [n, k], 2));
    let out = TestInput::builder(client.clone(), Shape::new([n, 1, m]))
        .dtype(f32_ty)
        .zeros()
        .generate_without_host_data();
    let launcher = implied(
        client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k), (H, 1)]),
            Levels::leaf(&[(M, tile), (N, tile), (K, tile), (H, 1)])
                .walk(&[(M, 2), (N, 3), (K, 2)])
                .walk(&[(M, 1), (N, 1), (K, 1)])
                .planes(&[(M, 1)])
                .cubes(&[M])
                .build(),
        ),
        Form::Static,
    );
    let arg = |handle: &TensorHandle, dtype, dimensions: &[Dimension]| {
        TileTensorLaunch::new(
            handle.clone().binding().into_tensor_arg(),
            dtype,
            1,
            TileSpec::direct(dimensions),
        )
    };
    scaled_and_drained_across::launch(
        client,
        launcher.cube_count(),
        launcher.cube_dim(),
        LINE,
        arg(&lhs, f16_ty, &[M, K]),
        arg(&rhs, f16_ty, &[N, K]),
        arg(&out, f32_ty, &[N, H, M]),
        SCALE,
        SLOPE,
        launcher.partitioning_arg(),
    );
    let out = HostData::from_tensor_handle(client, out, HostDataType::F32);
    for row in 0..m {
        for column in 0..n {
            let product: f32 = (0..k)
                .map(|d| lhs_host[row * k + d] * rhs_host[column * k + d])
                .sum();
            let want = SCALE * product + SLOPE * (row as f32 - column as f32);
            let got = out.get_f32(&[column, 0, row]);
            assert!(
                (got - want).abs() <= 1e-3 * (1. + want.abs()),
                "{tile}: out[{column}, 0, {row}] = {got}, expected {want}"
            );
        }
    }
}

#[test]
fn a_held_sum_is_scaled_and_drained_into_a_transposed_window() {
    let client: Client = cubecl::test_device().client();
    let sizes = square_instructions(&client);
    if sizes.is_empty() {
        let why = "no square f16 instruction summing in f32".to_string();
        ValidationResult::Skipped(why).enforce();
        return;
    }
    sizes.into_iter().for_each(|tile| check(&client, tile));
}

/// Extents no leaf tile divides.
const ROWS: usize = 13;
const COLUMNS: usize = 37;
const TAPS: usize = 4;
const TILE_ROWS: usize = 4;
const TILE_COLUMNS: usize = 8;
/// Taps one `mma` contracts, so a sum takes several.
const TAP_STEP: usize = 2;
/// Not a power of two.
const CHANNELS: usize = 6;
/// Channels a line of each lined operand holds, so one step sums that many into a cell.
const CHANNEL_LINE: usize = 2;
const BLOCK: SoftwareMatmul = SoftwareMatmul::with_register_budget(64);

/// What the launch does to a finished sum before draining it.
#[cube]
trait SumFinisher: 'static + Send + Sync {
    fn finish(sum: &mut Tile);
}

struct PlainSumFinisher;

#[cube]
impl SumFinisher for PlainSumFinisher {
    fn finish(_sum: &mut Tile) {}
}

/// Maps the sum through [`Ramp`].
struct RampSumFinisher;

#[cube]
impl SumFinisher for RampSumFinisher {
    fn finish(sum: &mut Tile) {
        sum.along(N).map::<f32, Ramp>(&Ramp {});
    }
}

/// `out = lhs · rhs`, each tile's sum held in registers over the tap steps and finished by `F`.
#[cube(launch)]
fn held_over_steps<F: SumFinisher>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    space: Partitioning,
) {
    let (lhs, rhs, out) = (lhs.tile(&space), rhs.tile(&space), out.tile_mut(&space));
    for tile in space {
        let out_tile = out.at(&tile);
        let mut sum = out_tile.register_accumulator::<f32>(
            &lhs.at(&tile),
            &rhs.at(&tile),
            comptime!(BLOCK),
            Semiring::SumProd,
        );
        for step in tile {
            let mut held = sum.at(&step);
            held.mma(&lhs.at(&step), &rhs.at(&step));
        }
        F::finish(&mut sum);
        sum.drained_into(&out_tile);
    }
}

/// [`held_over_steps`] with the right operand computed as the sum of two tensors.
#[cube(launch)]
fn held_over_summed_weights(
    lhs: &TileTensor<'_>,
    weight: &TileTensor<'_>,
    offsets: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    space: Partitioning,
) {
    let (lhs, out) = (lhs.tile(&space), out.tile_mut(&space));
    let (weight, offsets) = (weight.tile(&space), offsets.tile(&space));
    let dimensions = comptime!(space.space().subspace(&[K, N]));
    let recipe = Sum::<MemoryValues, MemoryValues>::of(weight.values(), offsets.values());
    let rhs = Procedural::new::<f32, Sum<MemoryValues, MemoryValues>>(dimensions, recipe)
        .tile_in::<f32>(&space);
    for tile in space {
        let out_tile = out.at(&tile);
        let sum = out_tile.register_accumulator::<f32>(
            &lhs.at(&tile),
            &rhs.at(&tile),
            comptime!(BLOCK),
            Semiring::SumProd,
        );
        for step in tile {
            let mut held = sum.at(&step);
            held.mma(&lhs.at(&step), &rhs.at(&step));
        }
        sum.drained_into(&out_tile);
    }
}

/// Four times the sum, plus where its line starts, counted from the tile's origin.
#[derive(CubeType, Clone)]
struct Ramp;

#[cube]
impl CellMapper for Ramp {
    fn map<W: Size>(&self, at: &Coords<u32>, sum: Vector<f32, W>) -> Vector<f32, W> {
        let offset = at.at(0usize) * 100 + at.at(1usize);
        sum * Vector::new(4.0) + Vector::<f32, W>::cast_from(f32::cast_from(offset))
    }
}

/// What [`Ramp`] makes of the sum at `[m, n]`, the first cell of its line.
fn ramped(sum: f32, m: usize, n: usize) -> i32 {
    (4. * sum) as i32 + (100 * (m % TILE_ROWS) + n % TILE_COLUMNS) as i32
}

/// Half-integers, exact in `f32`, whose products sum to quarters: [`Ramp`]'s `4 ×` makes a sum an
/// integer.
fn halves(len: usize, salt: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 7 + salt) % 9) as f32 - 3.5)
        .collect()
}

/// [`RampSumFinisher`] into an `i32` output `[ROWS, COLUMNS]` whose rows lie `stride` apart in a
/// buffer filled with `fill`: the whole buffer, and the operands on the host.
fn run_mapped(stride: usize, fill: f32) -> (HostData, Vec<f32>, Vec<f32>) {
    let client: Client = cubecl::test_device().client();
    let launcher = tap_launcher(&client, COLUMNS);
    let x = halves(ROWS + TAPS - 1, 1);
    let w = halves(TAPS * COLUMNS, 3);
    let lhs = tensor(&client, &[x.len()], x.clone());
    let rhs = tensor(&client, &[TAPS, COLUMNS], w.clone());
    let out = TestInput::builder(client.clone(), Shape::new([ROWS, stride]))
        .dtype(i32::elem_type_native())
        .custom(vec![fill; ROWS * stride])
        .generate_without_host_data();
    let mut window = out.clone().binding();
    window.shape = [ROWS, COLUMNS].into();
    window.strides = [stride, 1].into();

    held_over_steps::launch::<RampSumFinisher>(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        operand(&lhs, windowed_rows()),
        operand(&rhs, TileSpec::direct(&[K, N])),
        TileTensorLaunch::new(
            window.into_tensor_arg(),
            i32::elem_type_native(),
            1,
            TileSpec::direct(&[M, N]).boundary(BoundaryPolicy::Every(Boundary::Zero)),
        ),
        launcher.partitioning_arg(),
    );

    let out = HostData::from_tensor_handle(&client, out, HostDataType::I32);
    (out, x, w)
}

#[test]
fn a_mapped_sum_drains_only_its_window_cells() {
    const FILL: i32 = -999_999;
    let stride = COLUMNS + TILE_COLUMNS;
    let (out, x, w) = run_mapped(stride, FILL as f32);
    for m in 0..ROWS {
        for n in 0..stride {
            let want = if n < COLUMNS {
                ramped(window_sum(&x, &w, m, n), m, n)
            } else {
                FILL
            };
            assert_eq!(out.get_i32(&[m, n]), want, "[{m}, {n}]");
        }
    }
}

/// Columns in whole lines of [`LINE`], the last tile half past them.
const LINED_COLUMNS: usize = 36;

#[test]
fn a_sum_mapped_in_lines_stores_at_f16() {
    let client: Client = cubecl::test_device().client();
    let (f16_ty, f32_ty) = (half::f16::elem_type_native(), f32::elem_type_native());
    if !client.properties().supports_type(f16_ty) {
        ValidationResult::Skipped("device stores no f16".to_string()).enforce();
        return;
    }
    let launcher = tap_launcher(&client, LINED_COLUMNS);
    let x = halves(ROWS + TAPS - 1, 1);
    let w = halves(TAPS * LINED_COLUMNS, 3);
    let lhs = tensor(&client, &[x.len()], x.clone());
    let rhs = tensor(&client, &[TAPS, LINED_COLUMNS], w.clone());
    let out = TestInput::builder(client.clone(), Shape::new([ROWS, LINED_COLUMNS]))
        .dtype(f16_ty)
        .zeros()
        .generate_without_host_data();
    let lined = |handle: &TensorHandle, dtype, dimensions: &[Dimension]| {
        TileTensorLaunch::new(
            handle.clone().binding().into_tensor_arg(),
            dtype,
            LINE,
            TileSpec::direct(dimensions).boundary(BoundaryPolicy::Every(Boundary::Zero)),
        )
    };

    held_over_steps::launch::<RampSumFinisher>(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        operand(&lhs, windowed_rows()),
        lined(&rhs, f32_ty, &[K, N]),
        lined(&out, f16_ty, &[M, N]),
        launcher.partitioning_arg(),
    );

    let out = HostData::from_tensor_handle(&client, out, HostDataType::F32);
    for m in 0..ROWS {
        for n in 0..LINED_COLUMNS {
            let want = ramped(window_sum(&x, &w, m, n), m, n - n % LINE);
            assert_eq!(out.get_f32(&[m, n]), want as f32, "[{m}, {n}]");
        }
    }
}

/// One tile of the output a turn, its taps walked in steps.
fn tap_launcher(client: &Client, columns: usize) -> Launcher {
    implied(
        client,
        Partitioning::new(
            Space::new(&[(M, ROWS), (N, columns), (K, TAPS)]),
            Levels::leaf(&[(M, TILE_ROWS), (N, TILE_COLUMNS), (K, TAP_STEP)])
                .walk_every(&[K])
                .walk_every(&[M, N])
                .build(),
        ),
        Form::Static,
    )
}

fn tensor(client: &Client, shape: &[usize], values: Vec<f32>) -> TensorHandle {
    TestInput::builder(client.clone(), Shape::from(shape.to_vec()))
        .dtype(f32::elem_type_native())
        .custom(values)
        .generate_without_host_data()
}

/// `handle` bound as an operand of `spec`, read as zero past its extents.
fn operand(handle: &TensorHandle, spec: TileSpec) -> TileTensorLaunch {
    operand_in_lines(handle, 1, spec)
}

/// [`operand`] read `width` values a line.
fn operand_in_lines(handle: &TensorHandle, width: usize, spec: TileSpec) -> TileTensorLaunch {
    TileTensorLaunch::new(
        handle.clone().binding().into_tensor_arg(),
        f32::elem_type_native(),
        width,
        spec.boundary(BoundaryPolicy::Every(Boundary::Zero)),
    )
}

/// The input of a one-wide causal window: row `m` at tap `k` reads position `m + k`.
fn windowed_rows() -> TileSpec {
    TileSpec::new(Projection::new(
        &[M, K],
        &[PhysicalAxisMap::affine(&[(M, 1), (K, 1)])],
    ))
}

/// `Σ_k x[m + k] · w[k, n]` on the host.
fn window_sum(x: &[f32], w: &[f32], m: usize, n: usize) -> f32 {
    let columns = w.len() / TAPS;
    (0..TAPS).map(|k| x[m + k] * w[k * columns + n]).sum()
}

#[test]
fn held_sum_over_a_gathered_lhs_matches_the_host() {
    let client: Client = cubecl::test_device().client();
    let launcher = tap_launcher(&client, COLUMNS);
    let x = halves(ROWS + TAPS - 1, 1);
    let w = halves(TAPS * COLUMNS, 3);
    let lhs = tensor(&client, &[x.len()], x.clone());
    let rhs = tensor(&client, &[TAPS, COLUMNS], w.clone());
    let out = tensor(&client, &[ROWS, COLUMNS], vec![0.; ROWS * COLUMNS]);

    held_over_steps::launch::<PlainSumFinisher>(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        operand(&lhs, windowed_rows()),
        operand(&rhs, TileSpec::direct(&[K, N])),
        operand(&out, TileSpec::direct(&[M, N])),
        launcher.partitioning_arg(),
    );

    let out = HostData::from_tensor_handle(&client, out, HostDataType::F32);
    for m in 0..ROWS {
        for n in 0..COLUMNS {
            let want = window_sum(&x, &w, m, n);
            assert_eq!(out.get_f32(&[m, n]), want, "[{m}, {n}]");
        }
    }
}

/// Both operands lined along the channels, so the block keeps each cell's partials a lane each
/// until it drains.
#[test]
fn held_partials_over_a_gathered_lhs_match_the_host() {
    let client: Client = cubecl::test_device().client();
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, ROWS), (N, COLUMNS), (K, TAPS), (C, CHANNELS)]),
            Levels::leaf(&[
                (M, TILE_ROWS),
                (N, TILE_COLUMNS),
                (K, TAP_STEP),
                (C, CHANNELS),
            ])
            .walk_every(&[K])
            .walk_every(&[M, N])
            .build(),
        ),
        Form::Static,
    );
    let positions = ROWS + TAPS - 1;
    let x = halves(positions * CHANNELS, 1);
    let w = halves(COLUMNS * TAPS * CHANNELS, 3);
    let lhs = tensor(&client, &[positions, CHANNELS], x.clone());
    let rhs = tensor(&client, &[COLUMNS, TAPS, CHANNELS], w.clone());
    let out = tensor(&client, &[ROWS, COLUMNS], vec![0.; ROWS * COLUMNS]);
    let windowed = TileSpec::new(Projection::new(
        &[M, K, C],
        &[
            PhysicalAxisMap::affine(&[(M, 1), (K, 1)]),
            PhysicalAxisMap::of(C),
        ],
    ));

    held_over_steps::launch::<PlainSumFinisher>(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        operand_in_lines(&lhs, CHANNEL_LINE, windowed),
        operand_in_lines(&rhs, CHANNEL_LINE, TileSpec::direct(&[N, K, C])),
        operand(&out, TileSpec::direct(&[M, N])),
        launcher.partitioning_arg(),
    );

    let out = HostData::from_tensor_handle(&client, out, HostDataType::F32);
    for m in 0..ROWS {
        for n in 0..COLUMNS {
            let want: f32 = (0..TAPS)
                .flat_map(|k| (0..CHANNELS).map(move |c| (k, c)))
                .map(|(k, c)| x[(m + k) * CHANNELS + c] * w[(n * TAPS + k) * CHANNELS + c])
                .sum();
            assert_eq!(out.get_f32(&[m, n]), want, "[{m}, {n}]");
        }
    }
}

#[test]
fn held_sum_with_a_procedural_sum_rhs() {
    let client: Client = cubecl::test_device().client();
    let launcher = tap_launcher(&client, COLUMNS);
    let x = halves(ROWS + TAPS - 1, 1);
    let (w, o) = (halves(TAPS * COLUMNS, 3), halves(TAPS * COLUMNS, 5));
    let lhs = tensor(&client, &[x.len()], x.clone());
    let weight = tensor(&client, &[TAPS, COLUMNS], w.clone());
    let offsets = tensor(&client, &[TAPS, COLUMNS], o.clone());
    let out = tensor(&client, &[ROWS, COLUMNS], vec![0.; ROWS * COLUMNS]);

    held_over_summed_weights::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        operand(&lhs, windowed_rows()),
        operand(&weight, TileSpec::direct(&[K, N])),
        operand(&offsets, TileSpec::direct(&[K, N])),
        operand(&out, TileSpec::direct(&[M, N])),
        launcher.partitioning_arg(),
    );

    let summed: Vec<f32> = w.iter().zip(&o).map(|(w, o)| w + o).collect();
    let out = HostData::from_tensor_handle(&client, out, HostDataType::F32);
    for m in 0..ROWS {
        for n in 0..COLUMNS {
            let want = window_sum(&x, &summed, m, n);
            assert_eq!(out.get_f32(&[m, n]), want, "[{m}, {n}]");
        }
    }
}
