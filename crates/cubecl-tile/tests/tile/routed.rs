//! Expert routing as a coordinate the kernel states.
//!
//! A token's expert is a value read from a table, not a loop coordinate. [`Walk::routed`] takes one
//! step along the expert dimension at that value, so the dimension keeps the extent it truly has
//! while the walk visits one of them; the weights operand carries nothing, and `at` is the same
//! call.
//!
//! The leaf sees one value of the dimension, so it contracts nothing, and the block it opens sums
//! along `K` exactly as an unrouted one does.
#![allow(non_snake_case)]

use super::{Form, implied};
use crate::support::{HostData, HostDataType, TestInput, skip_unless_plane_holds};
use cubecl::{client::Client, prelude::*, std::tensor::TensorHandle, zspace::Shape};
use cubecl_tile::stage::Pipelining;
use cubecl_tile::*;

/// Token.
const M: Dimension = Dimension(0);
/// Output feature.
const N: Dimension = Dimension(1);
/// Contracted feature.
const K: Dimension = Dimension(2);
/// Which expert. Three of them, and the space says so.
const EXPERT: Dimension = Dimension(3);

const TOKENS: usize = 4;
const FEATURES: usize = 4;
const EXPERTS: usize = 3;
/// The contraction the summing leaf walks: two lines rather than one, so the walk has steps.
const DEPTH: usize = 8;
/// The line a summing step serves off each operand.
const LINE: usize = 4;

/// Which expert each token routes to. Distinct enough that reusing one token's expert for
/// another cannot land on the right answer.
const ROUTES: [u32; TOKENS] = [2, 0, 2, 1];

const SOFTWARE_MATMUL: SoftwareMatmul = SoftwareMatmul::with_register_budget(16);

/// `x[m, k]`.
fn activations(depth: usize) -> Vec<f32> {
    (0..TOKENS * depth).map(|i| (i % 5) as f32).collect()
}

/// `w[e, k, n]`. Each expert's weights are its own: expert `e` scales by `e + 1`, so contracting a
/// token against the wrong slab is off by a whole factor.
fn weights(depth: usize) -> Vec<f32> {
    (0..EXPERTS * depth * FEATURES)
        .map(|i| {
            let e = i / (depth * FEATURES);
            let rest = i % (depth * FEATURES);
            ((e + 1) * (rest % 3 + 1)) as f32
        })
        .collect()
}

/// [`weights`] with each slab transposed to `w[e, n, k]`, which is how an operand lined along the
/// contraction stores them.
fn weights_lined_along_k(depth: usize) -> Vec<f32> {
    let along_n = weights(depth);
    let mut along_k = vec![0.0; along_n.len()];
    for e in 0..EXPERTS {
        for k in 0..depth {
            for n in 0..FEATURES {
                along_k[(e * FEATURES + n) * depth + k] = along_n[(e * depth + k) * FEATURES + n];
            }
        }
    }
    along_k
}

/// Each token against its own expert, summed on the host.
fn expected(routes: &[u32], depth: usize) -> Vec<Vec<f32>> {
    let (x, w) = (activations(depth), weights(depth));
    (0..TOKENS)
        .map(|m| {
            let e = routes[m] as usize;
            (0..FEATURES)
                .map(|n| {
                    (0..depth)
                        .map(|k| x[m * depth + k] * w[(e * depth + k) * FEATURES + n])
                        .sum()
                })
                .collect()
        })
        .collect()
}

/// Every cell against the host's own sum, under the table the launch was given.
fn assert_routed(got: &HostData, routes: &[u32], depth: usize) {
    for (m, row) in expected(routes, depth).iter().enumerate() {
        for (n, cell) in row.iter().enumerate() {
            assert_eq!(
                got.get_f32(&[m, n]),
                *cell,
                "token {m} feature {n}: expert {}",
                routes[m]
            );
        }
    }
}

/// The table, one `u32` expert per token.
fn routing_table(client: &Client, routes: &[u32]) -> TensorHandle {
    TestInput::builder(client.clone(), Shape::new([TOKENS]))
        .dtype(u32::elem_type_native())
        .custom(routes.iter().map(|&r| r as f32).collect())
        .generate_without_host_data()
}

/// The output, filled with a value no product lands on, so a launch that never ran fails here
/// rather than passing.
fn unwritten_output(client: &Client) -> TensorHandle {
    TestInput::builder(client.clone(), Shape::new([TOKENS, FEATURES]))
        .dtype(f32::elem_type_native())
        .custom(vec![-1.0; TOKENS * FEATURES])
        .generate_without_host_data()
}

/// `out[m] = x[m] · W[routes[m]]`: one token per step, its expert's slab picked by the table.
#[cube(launch)]
fn routed_matmul_kernel(
    x: &TileTensor<'_>,
    w: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    routes: &Tensor<u32>,
    space: Partitioning,
    #[comptime] token: Level,
    #[comptime] expert: Level,
) {
    let x = x.tile(&space);
    let w = w.tile(&space);
    let out = out.tile_mut(&space);

    for tok in space.over(&token) {
        let e = routes[tok.coord(M)] as usize;

        // The whole of it: the expert dimension takes one step, at the coordinate the table named.
        for slab in tok.over(&expert).routed(EXPERT, e) {
            let mut o = out
                .at(&slab)
                .accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
            o.mm(&x.at(&slab), &w.at(&slab), Pipelining::SINGLE);
        }
    }
}

/// The routed weights staged in shared memory rather than read where they lie: the stages are built
/// over the routed walk, so what it fills is the expert the table named.
#[cube(launch)]
fn routed_staged_matmul_kernel(
    x: &TileTensor<'_>,
    w: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    routes: &Tensor<u32>,
    space: Partitioning,
    #[comptime] token: Level,
    #[comptime] expert: Level,
) {
    let x = x.tile(&space);
    let w = w.tile(&space);
    let out = out.tile_mut(&space);

    for tok in space.over(&token) {
        let e = routes[tok.coord(M)] as usize;
        let experts = tok.over(&expert).routed(EXPERT, e);

        let mut stages = Stages::smem_single(
            &experts,
            &w,
            StageStorage::STRIDED,
            Pipelining::SINGLE,
            None,
        );
        stages.walk(experts, |slot, slab| {
            let mut o = out
                .at(slab)
                .accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
            slot.consume(|w_s| {
                o.mm(&x.at(slab), w_s, Pipelining::SINGLE);
            });
        });
    }
}

/// What the token-per-step kernels above launch with: one token and one expert per leaf, the
/// expert dimension at its true extent, and the weights stored `[e, k, n]`.
///
/// Nothing here says a token uses one expert; the walk does.
fn per_token_operands(client: &Client) -> (Launcher, TensorHandle, TensorHandle) {
    let f32_ty = f32::elem_type_native();
    let launcher = implied(
        client,
        Partitioning::new(
            Space::new(&[(M, TOKENS), (N, FEATURES), (K, FEATURES), (EXPERT, EXPERTS)]),
            Levels::leaf(&[(M, 1), (EXPERT, 1)])
                .walk_every(&[EXPERT])
                .walk_every(&[M])
                .build(),
        ),
        Form::Static,
    );

    let (x, _) = TestInput::builder(client.clone(), Shape::new([TOKENS, FEATURES]))
        .dtype(f32_ty)
        .custom(activations(FEATURES))
        .generate_with_f32_host_data();
    let (w, _) = TestInput::builder(client.clone(), Shape::new([EXPERTS, FEATURES, FEATURES]))
        .dtype(f32_ty)
        .custom(weights(FEATURES))
        .generate_with_f32_host_data();

    (launcher, x, w)
}

fn run(routes: &[u32]) -> HostData {
    let client = cubecl::test_device().client();
    let (launcher, x, w) = per_token_operands(&client);
    let table = routing_table(&client, routes);
    let out = unwritten_output(&client);
    let f32_ty = f32::elem_type_native();

    routed_matmul_kernel::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        TileTensorLaunch::new(
            x.binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[M, K]),
        ),
        TileTensorLaunch::new(
            w.binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[EXPERT, K, N]),
        ),
        TileTensorLaunch::new(
            out.clone().binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[M, N]),
        ),
        table.binding().into_tensor_arg(),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        launcher.partitioning().level(1),
    );

    HostData::from_tensor_handle(&client, out, HostDataType::F32)
}

fn run_staged(routes: &[u32]) -> HostData {
    let client = cubecl::test_device().client();
    let (launcher, x, w) = per_token_operands(&client);
    let table = routing_table(&client, routes);
    let out = unwritten_output(&client);
    let f32_ty = f32::elem_type_native();

    routed_staged_matmul_kernel::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        TileTensorLaunch::new(
            x.binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[M, K]),
        ),
        TileTensorLaunch::new(
            w.binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[EXPERT, K, N]),
        ),
        TileTensorLaunch::new(
            out.clone().binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[M, N]),
        ),
        table.binding().into_tensor_arg(),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        launcher.partitioning().level(1),
    );

    HostData::from_tensor_handle(&client, out, HostDataType::F32)
}

/// Two tables over the same weights: the answer follows the table. A route that did nothing could
/// not, since it would sum every expert under both of them.
#[test]
fn a_routed_walk_contracts_each_token_against_the_expert_its_table_names() {
    for routes in [ROUTES, [0, 0, 0, 0]] {
        assert_routed(&run(&routes), &routes, FEATURES);
    }
}

/// Slot under a routed coordinate: the stage is filled from the expert the route named, not
/// from the first one and then reused. A window displacement living on the operand would owe a
/// decline (a staged operand inherits it); here the coordinate is the walk's, the stage per region.
#[test]
fn a_routed_operand_stages_the_expert_the_table_named() {
    assert_routed(&run_staged(&ROUTES), &ROUTES, FEATURES);
}

/// A routing table names a tile the dimension does not have. The coordinate came from data, so this
/// is not a mistake the caller can be told about (a decline inside a cube verb dies on a worker
/// thread). The walk clamps instead, so the read stays inside the weights, on the last expert.
#[test]
fn a_route_past_the_last_expert_clamps_to_it() {
    const OVER: [u32; TOKENS] = [99, 0, 2, 1];
    const CLAMPED: [u32; TOKENS] = [(EXPERTS - 1) as u32, 0, 2, 1];
    assert_routed(&run(&OVER), &CLAMPED, FEATURES);
}

/// `out[m] = x[m] · W[routes[m]]` with the partials in registers for the whole `K` walk: the block
/// is opened inside the route, so everything it reads is already the one expert the table named.
#[cube(launch)]
fn routed_block_matmul_kernel<E: Numeric>(
    x: &TileTensor<'_>,
    w: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    routes: &Tensor<u32>,
    space: Partitioning,
    #[comptime] token: Level,
    #[comptime] expert: Level,
    #[comptime] depth: Level,
    #[define(E)] _dtype: ElemType,
) {
    let x = x.tile(&space);
    let w = w.tile(&space);
    let out = out.tile_mut(&space);

    for tok in space.over(&token) {
        let e = routes[tok.coord(M)] as usize;

        for slab in tok.over(&expert).routed(EXPERT, e) {
            let out_s = out.at(&slab);
            let x_s = x.at(&slab);
            let w_s = w.at(&slab);
            let acc = out_s.register_accumulator::<E>(
                &x_s,
                &w_s,
                comptime!(SOFTWARE_MATMUL),
                Semiring::SumProd,
            );
            for step in slab.over(&depth) {
                let mut acc_s = acc.at(&step);
                acc_s.mma(&x_s.at(&step), &w_s.at(&step), Pipelining::SINGLE);
            }
            acc.drained_into(&out_s);
        }
    }
}

fn run_block(routes: &[u32]) -> HostData {
    let client = cubecl::test_device().client();
    let f32_ty = f32::elem_type_native();

    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, TOKENS), (N, FEATURES), (K, DEPTH), (EXPERT, EXPERTS)]),
            Levels::leaf(&[(M, 1), (EXPERT, 1), (K, LINE)])
                .walk_every(&[K])
                .walk_every(&[EXPERT])
                .walk_every(&[M])
                .build(),
        ),
        Form::Static,
    );

    let (x, _) = TestInput::builder(client.clone(), Shape::new([TOKENS, DEPTH]))
        .dtype(f32_ty)
        .custom(activations(DEPTH))
        .generate_with_f32_host_data();
    let (w, _) = TestInput::builder(client.clone(), Shape::new([EXPERTS, FEATURES, DEPTH]))
        .dtype(f32_ty)
        .custom(weights_lined_along_k(DEPTH))
        .generate_with_f32_host_data();
    let table = routing_table(&client, routes);
    let out = unwritten_output(&client);

    routed_block_matmul_kernel::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        TileTensorLaunch::new(
            x.binding().into_tensor_arg(),
            f32_ty,
            LINE,
            TileSpec::direct(&[M, K]),
        ),
        TileTensorLaunch::new(
            w.binding().into_tensor_arg(),
            f32_ty,
            LINE,
            TileSpec::direct(&[EXPERT, N, K]),
        ),
        TileTensorLaunch::new(
            out.clone().binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[M, N]),
        ),
        table.binding().into_tensor_arg(),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        launcher.partitioning().level(1),
        launcher.partitioning().level(2),
        f32_ty,
    );

    HostData::from_tensor_handle(&client, out, HostDataType::F32)
}

/// A routed walk contracting in a register block at a summing step: the weights line along `K`, so
/// a step consumes a whole line of each operand and the block's units are one cell's partials.
///
/// The expert dimension holds one value under the route, so it contracts nothing. Counted as a
/// contracted dimension it becomes the fastest one, not the dimension the operands line along, and
/// the sum every `K`-stored weight needs is gone: a route could only run one scalar cell at a time.
///
/// A decline inside a cube verb dies on the expansion worker, so a regression here reads as the
/// output keeping its fill value rather than as a message.
#[test]
fn a_routed_walk_sums_its_contraction_into_a_software_matmul() {
    assert_routed(&run_block(&ROUTES), &ROUTES, DEPTH);
}

/// Counts the steps of a walk routed on `dimension`, which the decline test hands a dimension the
/// space does not carry.
#[cube(launch)]
fn routed_dimension_kernel(
    k: &TileTensor<'_>,
    out: &mut Tensor<f32>,
    space: Partitioning,
    #[comptime] level: Level,
    #[comptime] dimension: Dimension,
) {
    let k = k.tile(&space);
    let mut steps = 0u32;
    for _region in k.over(&level).routed(dimension, 0usize) {
        steps += 1;
    }
    out[0] = f32::cast_from(steps);
}

fn launch_routed_on(dimension: Dimension) -> f32 {
    let client = cubecl::test_device().client();
    let f32_ty = f32::elem_type_native();

    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, TOKENS), (EXPERT, EXPERTS)]),
            Levels::leaf(&[(EXPERT, 1)]).walk_every(&[EXPERT]).build(),
        ),
        Form::Static,
    );

    let (k_handle, _) = TestInput::builder(client.clone(), Shape::new([TOKENS, EXPERTS]))
        .dtype(f32_ty)
        .custom(vec![0.0; TOKENS * EXPERTS])
        .generate_with_f32_host_data();
    let out_handle = TestInput::builder(client.clone(), Shape::new([1]))
        .dtype(f32_ty)
        .custom(vec![-7.0])
        .generate_without_host_data();

    routed_dimension_kernel::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        TileTensorLaunch::new(
            k_handle.binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[M, EXPERT]),
        ),
        out_handle.clone().binding().into_tensor_arg(),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        dimension,
    );

    HostData::from_tensor_handle(&client, out_handle, HostDataType::F32).get_f32(&[0])
}

/// A comptime decline inside a `#[cube]` verb does NOT reach the caller: expansion runs on a
/// worker thread, so `Walk::routed`'s assert panics there and the launch returns as if nothing
/// happened (see `CUBECL_DEBUG_LOG`; measured 2026-09-08). The routed decline must be host-side.
#[test]
fn routing_a_dimension_of_the_space_is_the_only_case_checked_here() {
    assert_eq!(launch_routed_on(EXPERT), 1.0);
}

/// Each unit writes the expert coordinate its region carried, so a walk that sums the unit's own
/// position into a routed dimension is visible as units disagreeing.
#[cube(launch)]
fn routed_units_kernel(
    out: &mut Tensor<f32>,
    space: Partitioning,
    #[comptime] plane_units: Level,
    #[comptime] target: usize,
) {
    for region in space
        .over(&plane_units)
        .routed(EXPERT, comptime!(target).runtime())
    {
        out[UNIT_POS_X as usize] = f32::cast_from(region.coord(EXPERT) as u32);
    }
}

/// A routed dimension spread across the plane's units: naming a coordinate names it for every unit,
/// since a unit's own share of the dimension is what the route replaces rather than shifts. Without
/// that, unit `l` would read expert `target + l` off one shared operand.
#[test]
fn a_routed_dimension_reads_the_same_coordinate_in_every_unit() {
    let client = cubecl::test_device().client();
    let f32_ty = f32::elem_type_native();
    // A unit level must partition the plane exactly, so the dimension is as wide as the plane.
    let plane_units = client.properties().hardware.plane_size_max as usize;
    let target = 2usize;
    // The dimension is as wide as the plane, so the plane must hold the expert the route names.
    if skip_unless_plane_holds(&client, target as u32 + 1) {
        return;
    }

    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(EXPERT, plane_units)]),
            Levels::leaf(&[(EXPERT, 1)])
                .units(&[(EXPERT, plane_units)])
                .build(),
        ),
        Form::Static,
    );

    let out_handle = TestInput::builder(client.clone(), Shape::new([plane_units]))
        .dtype(f32_ty)
        .custom(vec![-1.0; plane_units])
        .generate_without_host_data();

    routed_units_kernel::launch(
        &client,
        launcher.cube_count(),
        CubeDim::new_2d(plane_units as u32, 1),
        out_handle.clone().binding().into_tensor_arg(),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        target,
    );

    let got = HostData::from_tensor_handle(&client, out_handle, HostDataType::F32);
    for plane_unit in 0..plane_units {
        assert_eq!(
            got.get_f32(&[plane_unit]),
            target as f32,
            "unit {plane_unit} read a different expert than the one the route named"
        );
    }
}
