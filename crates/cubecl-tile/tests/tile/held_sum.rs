//! A sum a plane holds in manual-mma fragments, its right operand staged in lines
//! ([`Tile::scratch_in_lines`]), scaled and added to a procedural bias where it is held
//! ([`DimensionSlices::scale_add`]), then drained into a window that lists its dimensions in the
//! other order, a one-wide one between them, against the host.
//!
//! Also a register sum over a gathered or a computed operand, contracted a tap step at a time and
//! drained as it is or through a [`CellMapper`], against the host.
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
const BLOCK: SoftwareMatmul = SoftwareMatmul::with_register_budget(64);

/// `out = lhs · rhs`, each tile's sum held in registers over the tap steps.
#[cube(launch)]
fn held_over_steps(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    space: Partitioning,
) {
    let (lhs, rhs, out) = (lhs.tile(&space), rhs.tile(&space), out.tile_mut(&space));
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

/// Four times the sum, plus where the cell lies in the drained window.
#[derive(CubeType, Clone)]
struct Ramp;

#[cube]
impl CellMapper for Ramp {
    fn map<W: Size>(&self, at: &Coords<u32>, sum: Vector<f32, W>) -> Vector<f32, W> {
        let offset = at.at(0usize) * 100 + at.at(1usize);
        sum * Vector::new(4.0) + Vector::<f32, W>::cast_from(f32::cast_from(offset))
    }
}

/// [`held_over_steps`] drained through [`Ramp`].
#[cube(launch)]
fn mapped_over_steps(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    space: Partitioning,
) {
    let (lhs, rhs, out) = (lhs.tile(&space), rhs.tile(&space), out.tile_mut(&space));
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
        sum.drained_mapped_into::<Ramp>(&out_tile, Ramp {});
    }
}

/// [`mapped_over_steps`] with each tile's taps dealt to the units of its plane, each holding a
/// partial of every cell.
#[cube(launch)]
fn mapped_over_split_taps(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    space: Partitioning,
) {
    let (lhs, rhs, out) = (lhs.tile(&space), rhs.tile(&space), out.tile_mut(&space));
    for tile in space {
        let out_tile = out.at(&tile);
        let sum = out_tile.register_accumulator::<f32>(
            &lhs.at(&tile),
            &rhs.at(&tile),
            comptime!(BLOCK),
            Semiring::SumProd,
        );
        for turn in tile {
            for step in turn {
                let mut held = sum.at(&step);
                held.mma(&lhs.at(&step), &rhs.at(&step));
            }
        }
        sum.drained_mapped_into::<Ramp>(&out_tile, Ramp {});
    }
}

/// What [`Ramp`] makes of the sum at `[m, n]`, a tile's cells counted from the tile's origin.
fn ramped(sum: f32, m: usize, n: usize) -> i32 {
    (4. * sum) as i32 + (100 * (m % TILE_ROWS) + n % TILE_COLUMNS) as i32
}

/// Halves, so a sum of their products is no integer until the mapper scales it.
fn halves(len: usize, salt: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 7 + salt) % 9) as f32 - 3.5)
        .collect()
}

/// [`mapped_over_steps`] into an `i32` output `[ROWS, COLUMNS]` whose rows lie `stride` apart in a
/// buffer filled with `fill`: the whole buffer, and the operands on the host.
fn run_mapped(stride: usize, fill: f32) -> (HostData, Vec<f32>, Vec<f32>) {
    let client: Client = cubecl::test_device().client();
    let launcher = tap_launcher(&client);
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

    mapped_over_steps::launch(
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
fn mapped_drain_combines_the_units_partials() {
    let client: Client = cubecl::test_device().client();
    // Every plane the device may run holds at least this many units.
    let plane = client.properties().hardware.plane_size_min as usize;
    // Two steps a unit, so every unit holds a partial.
    let taps = 2 * TAP_STEP * plane;
    let leaf = Levels::leaf(&[(M, TILE_ROWS), (N, TILE_COLUMNS), (K, TAP_STEP)]);
    // A one-unit plane cuts nothing, and a level states only what it cuts.
    let dealt = match plane {
        1 => leaf.units(&[]),
        _ => leaf.units(&[(K, plane)]).interleaved(K),
    };
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, ROWS), (N, COLUMNS), (K, taps)]),
            dealt.walk_every(&[K]).walk_every(&[M, N]).build(),
        ),
        Form::Static,
    );
    let x = halves(ROWS + taps - 1, 1);
    let w = halves(taps * COLUMNS, 3);
    let lhs = tensor(&client, &[x.len()], x.clone());
    let rhs = tensor(&client, &[taps, COLUMNS], w.clone());
    const FILL: i32 = -999_999;
    let stride = COLUMNS + TILE_COLUMNS;
    let out = TestInput::builder(client.clone(), Shape::new([ROWS, stride]))
        .dtype(i32::elem_type_native())
        .custom(vec![FILL as f32; ROWS * stride])
        .generate_without_host_data();
    let mut window = out.clone().binding();
    window.shape = [ROWS, COLUMNS].into();
    window.strides = [stride, 1].into();

    mapped_over_split_taps::launch(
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
    for m in 0..ROWS {
        for n in 0..stride {
            let sum = (n < COLUMNS).then(|| {
                (0..taps)
                    .map(|k| x[m + k] * w[k * COLUMNS + n])
                    .sum::<f32>()
            });
            let want = sum.map_or(FILL, |sum| ramped(sum, m, n));
            assert_eq!(out.get_i32(&[m, n]), want, "[{m}, {n}]");
        }
    }
}

#[test]
fn mapped_drain_skips_masked_cells() {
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

/// One tile of the output a turn, its taps walked in steps.
fn tap_launcher(client: &Client) -> Launcher {
    implied(
        client,
        Partitioning::new(
            Space::new(&[(M, ROWS), (N, COLUMNS), (K, TAPS)]),
            Levels::leaf(&[(M, TILE_ROWS), (N, TILE_COLUMNS), (K, TAP_STEP)])
                .walk_every(&[K])
                .walk_every(&[M, N])
                .build(),
        ),
        Form::Static,
    )
}

fn values(len: usize, salt: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 7 + salt) % 9) as f32 * 0.5 - 2.)
        .collect()
}

fn tensor(client: &Client, shape: &[usize], values: Vec<f32>) -> TensorHandle {
    TestInput::builder(client.clone(), Shape::from(shape.to_vec()))
        .dtype(f32::elem_type_native())
        .custom(values)
        .generate_without_host_data()
}

/// `handle` bound as an operand of `spec`, read as zero past its extents.
fn operand(handle: &TensorHandle, spec: TileSpec) -> TileTensorLaunch {
    TileTensorLaunch::new(
        handle.clone().binding().into_tensor_arg(),
        f32::elem_type_native(),
        1,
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
    (0..TAPS).map(|k| x[m + k] * w[k * COLUMNS + n]).sum()
}

#[test]
fn held_sum_over_a_gathered_lhs_matches_the_host() {
    let client: Client = cubecl::test_device().client();
    let launcher = tap_launcher(&client);
    let x = values(ROWS + TAPS - 1, 1);
    let w = values(TAPS * COLUMNS, 3);
    let lhs = tensor(&client, &[x.len()], x.clone());
    let rhs = tensor(&client, &[TAPS, COLUMNS], w.clone());
    let out = tensor(&client, &[ROWS, COLUMNS], vec![0.; ROWS * COLUMNS]);

    held_over_steps::launch(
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

#[test]
fn held_sum_with_a_procedural_sum_rhs() {
    let client: Client = cubecl::test_device().client();
    let launcher = tap_launcher(&client);
    let x = values(ROWS + TAPS - 1, 1);
    let (w, o) = (values(TAPS * COLUMNS, 3), values(TAPS * COLUMNS, 5));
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
