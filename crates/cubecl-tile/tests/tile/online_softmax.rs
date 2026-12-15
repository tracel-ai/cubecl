//! An attention whose softmax runs through [`OnlineSoftmax`] where its holder keeps the score: each
//! unit owning its rows in registers, or each plane owning its rows in its own window, from loading
//! to writing.
//!
//! A unit reads its query, keys and values where they lie, holds its score in a register block,
//! and contracts the probabilities it just computed with the values without leaving registers.
//!
//! One partitioning spans both contractions: `score = q · kᵀ` contracts `D` and `out = p · v`
//! contracts `S`, and each walks its own dimensions of the fragment level, the other's routed to
//! one step. The plane stages its query once and its keys and values a block at a time, in stages
//! of its own met on `sync_plane`; the score lands in the plane's own window, the softmax takes it
//! in there, and the output's fragments are corrected through the plane's own scratch.
//!
//! The same kernel serves planes that split the keys of the same queries: the partitioning says
//! so, each plane walks its share, the softmax normalizer merges the planes' states
//! ([`OnlineSoftmax::normalizer`]), and the cube's output sums their products before writing
//! them ([`PlanesOutput`](cubecl_tile::kind::PlanesOutput)).

use crate::support::{HostData, HostDataType, TestInput, ValidationResult};
use cubecl::{client::Client, prelude::*, zspace::Shape};
use cubecl_tile::layout::PhysicalAxisMap;
use cubecl_tile::stage::Pipelining;
use cubecl_tile::{
    Dimension, FragmentSource, Instruction, Levels, Partitioning, Projection, Region, Scratch,
    Semiring, SoftwareMatmul, Space, StageStorage, Stages, Tile, TileSpec, TileTensor,
    TileTensorLaunch,
    ops::softmax::OnlineSoftmax,
    procedural::{Procedural, Reads, Recipe, RecipeCoords, RecipeExpand},
};

use super::{Form, implied};

pub(super) const Q: Dimension = Dimension(0);
pub(super) const S: Dimension = Dimension(1);
pub(super) const D: Dimension = Dimension(2);
pub(super) const V: Dimension = Dimension(3);

/// The bias a query's scores are summed with: zero at a key it sees, the minimum value past the
/// attended keys and, under `causal`, past its own position aligned at the bottom right.
#[derive(CubeType, Clone)]
pub(super) struct Attended {
    pub(super) keys: u32,
    pub(super) queries: u32,
    #[cube(comptime)]
    pub(super) causal: bool,
}

#[cube]
impl Recipe<f32> for Attended {
    fn evaluate(&self, coordinates: &RecipeCoords) -> f32 {
        let s = coordinates.along(S);
        let mut seen = s < self.keys;
        if self.causal {
            seen = seen && s + self.queries <= coordinates.along(Q) + self.keys;
        }
        select(seen, 0.0, f32::min_value())
    }
}

impl Reads for AttendedExpand {
    fn reads(&self, _scope: &cubecl::ir::Scope, dimension: Dimension) -> bool {
        dimension == S || (self.causal && dimension == Q)
    }
}

/// An attention each plane runs over its own window of the score, the softmax ending in
/// [`OnlineSoftmax::normalizer`] or, where `sunk`, in [`OnlineSoftmax::normalizer_with_sinks`].
///
/// - `q`, `k`, `v`, `out`: the operands and the output, `out` in `f32`.
/// - `sinks`: each query's logit with no value, read where `sunk`.
/// - `lse`: each query's logsumexp, written where `sunk`.
/// - `keys`: the attended keys, `queries` the queries, `scale` the score's factor.
/// - `space`: the partitioning of the problem.
/// - `plane_rows`: the rows a plane holds, which `sinks` and `lse` are read and written by.
/// - `sunk`: whether the logit is folded in and the logsumexp written.
#[cube(launch)]
fn plane_attention<E: Float>(
    q: &TileTensor<'_>,
    k: &TileTensor<'_>,
    v: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    sinks: &Tensor<f32>,
    lse: &mut Tensor<f32>,
    keys: u32,
    queries: u32,
    scale: f32,
    space: Partitioning,
    #[comptime] causal: bool,
    #[comptime] block_keys: usize,
    #[comptime] plane_rows: usize,
    #[comptime] unbiased: bool,
    #[comptime] over_run: bool,
    #[comptime] rescaled: bool,
    #[comptime] probability_scale_exponent: u32,
    #[comptime] sunk: bool,
    #[define(E)] _dtype: ElemType,
) {
    let q = q.tile(&space);
    // Past the attended keys a read is zero: a masked probability never meets a stale value.
    let k = k.tile(&space).within(S, 0, keys as usize);
    let v = v.tile(&space).within(S, 0, keys as usize);
    let out = out.tile_mut(&space);
    let bias = Procedural::new::<f32, Attended>(
        comptime!(space.space().subspace(&[Q, S])),
        Attended {
            keys,
            queries,
            causal,
        },
    )
    .tile_in::<f32>(&space);
    // What an unbiased case's blocks are taken in with: no bias.
    let none =
        Procedural::zero::<f32>(comptime!(space.space().subspace(&[Q, S]))).tile_in::<f32>(&space);
    for cube in space {
        let mut out_cube = out.at(&cube).planes_output::<f32>(&cube);
        for plane in cube {
            let (q_p, k_p, v_p) = (q.at(&plane), k.at(&plane), v.at(&plane));
            let bias_p = bias.at(&plane);
            let none_p = none.at(&plane);
            // The plane's own keys, all of them or its share, and of those no block past the
            // attended keys.
            let origin = plane.origin(S);
            let reach = select(keys as usize > origin, keys as usize - origin, 0usize);
            // Over the attended keys' run, every block but the last fills unchecked.
            let keys_walk = match over_run {
                true => plane.walk().over_run(S),
                false => plane.walk(),
            };
            let blocks = reach.div_ceil(block_keys).min(keys_walk.total());
            let walk = keys_walk.range(0, blocks);
            let score = Tile::scratch::<f32>(&walk, comptime!(vec![Q, S]), StageStorage::STRIDED);
            let mut p = Tile::scratch::<E>(&walk, comptime!(vec![Q, S]), StageStorage::STRIDED);
            // The value's sum is opened against what it contracts: the probabilities. A rescaled
            // one is held where its units scale a row in registers, where the device offers that.
            let acc = match rescaled {
                true => out.at(&plane).rescaled_accumulator::<f32>(
                    &p,
                    &v_p,
                    Semiring::SumProd,
                    Scratch::OneTile,
                ),
                false => out
                    .at(&plane)
                    .accumulator::<f32>(&p, &v_p, Semiring::SumProd)
                    .with_scratch(Scratch::OneTile),
            };
            let mut softmax = OnlineSoftmax::<f32>::along(&score, S)
                .with_probability_scale(probability_scale_exponent);
            // The query spans no key: staged once, before the walk, where the keys are staged.
            let mut q_s = q_p.stage_for(&walk, StageStorage::STRIDED, None);
            q_s.copy_from(&q_p);
            sync_plane();
            let mut stages = Stages::smem(
                &walk,
                &k_p,
                &v_p,
                StageStorage::STRIDED,
                Pipelining::SINGLE,
                None,
            );
            stages.walk(walk, |slot, stage| {
                let bias_s = bias_p.at(stage);
                slot.consume(|k_s, v_s| {
                    let logits = score.accumulator::<f32>(&q_s, k_s, Semiring::SumProd);
                    for fragment in stage.walk().routed(V, 0).unrolled() {
                        let mut cell = logits.at(&fragment);
                        cell.mma(&q_s.at(&fragment), &k_s.at(&fragment));
                    }
                    logits.drained_into(&score);
                    // The score's cells were stored in the fragments' layout; the softmax reads
                    // them slice by slice.
                    sync_plane();
                    let correction = match unbiased {
                        true => softmax.step(&score, &none_p.at(stage), scale),
                        false => softmax.step(&score, &bias_s, scale),
                    };
                    p.copy_cast_from(&score);
                    // The probabilities land before the fragments load them.
                    sync_plane();
                    // The window's state holds every row in every unit.
                    match rescaled {
                        true => acc.along(V).mul_every_slice(&correction),
                        false => acc.along(V).mul(&correction),
                    }
                    for fragment in stage.walk().routed(D, 0).unrolled() {
                        let mut cell = acc.at(&fragment);
                        cell.mma(&p.at(&fragment), &v_s.at(&fragment));
                    }
                });
            });
            let normalizer = match sunk {
                true => softmax.normalizer_with_sinks(
                    &plane,
                    &score,
                    &sinks_window(&plane, sinks, queries, plane_rows),
                ),
                false => softmax.normalizer(&plane),
            };
            if sunk {
                write_logsumexp(&mut softmax, &plane, &score, lse, queries, plane_rows);
            }
            match rescaled {
                true => acc.along(V).mul_every_slice(&normalizer),
                false => acc.along(V).mul(&normalizer),
            }
            out_cube.drain(&acc, &plane);
        }
        out_cube.write();
    }
}

/// A window of the plane's `plane_rows` rows, one cell a row, holding each row's logit read from
/// `sinks`, every unit of the plane reading it whole.
#[cube]
fn sinks_window(
    plane: &Region,
    sinks: &Tensor<f32>,
    queries: u32,
    #[comptime] plane_rows: usize,
) -> Tile {
    let mut window = Tile::scratch::<f32>(&plane.walk(), comptime!(vec![Q]), StageStorage::STRIDED);
    if UNIT_POS_PLANE == 0 {
        fill_rows(&mut window, sinks, plane.origin(Q), queries, plane_rows);
    }
    sync_plane();
    window
}

/// Each of the plane's `plane_rows` rows' logsumexp, the state's as it stands, written into `lse`.
/// Planes splitting the keys hold the same merged rows: the first along the keys writes them.
#[cube]
fn write_logsumexp(
    softmax: &mut OnlineSoftmax<f32>,
    plane: &Region,
    score: &Tile,
    lse: &mut Tensor<f32>,
    queries: u32,
    #[comptime] plane_rows: usize,
) {
    let mut window = Tile::scratch::<f32>(&plane.walk(), comptime!(vec![Q]), StageStorage::STRIDED);
    softmax.store_logsumexp(score, &mut window);
    sync_plane();
    if plane.origin(S) == 0 {
        copy_rows(&window, lse, plane.origin(Q), queries, plane_rows);
    }
}

/// Each of a plane's `plane_rows` rows from `first` read from `values` into `window`, one cell a
/// row, all by the calling unit. A row past `queries` reads the last.
#[cube]
fn fill_rows(
    window: &mut Tile,
    values: &Tensor<f32>,
    first: usize,
    queries: u32,
    #[comptime] plane_rows: usize,
) {
    let mut cells = window.flat_mut::<f32, Const<1>>();
    let last = queries as usize - 1;
    for r in 0..plane_rows {
        cells.write(r, Vector::cast_from(values[(first + r).min(last)]));
    }
}

/// Each of a plane's `plane_rows` rows from `first` copied from `window`, one cell a row, into
/// `values`, the plane's units taking the rows in turns. A row past `queries` is not written.
#[cube]
fn copy_rows(
    window: &Tile,
    values: &mut Tensor<f32>,
    first: usize,
    queries: u32,
    #[comptime] plane_rows: usize,
) {
    let cells = window.flat::<f32, Const<1>>();
    let mut r = UNIT_POS_PLANE as usize;
    while r < plane_rows {
        if first + r < queries as usize {
            values[first + r] = cells.read(r).extract(0usize);
        }
        r += PLANE_DIM as usize;
    }
}

/// [`plane_attention`] with the score held in manual-mma registers from the score's contraction to
/// the value's: the softmax reads the accumulator where its units hold it, and the probabilities,
/// cast in the same registers ([`Tile::cast`]), are the value's left factor. The leaf is one
/// instruction `m × n` along the queries and keys, and the value contracts the keys as deep as the
/// level above the leaf steps them: `n`, or a run of the score's fragments read as one `A`.
///
/// Where `sunk`, the kernel folds in each query's logit from `sinks` and writes its logsumexp into
/// `lse`, as [`plane_attention`] does with `plane_rows` rows a plane; the host never asks it for an
/// undivided ending, whose rows merge with other holders', which a folded state must not.
#[cube(launch)]
fn register_plane_attention<E: Float>(
    q: &TileTensor<'_>,
    k: &TileTensor<'_>,
    v: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    max: &mut Tensor<f32>,
    sum: &mut Tensor<f32>,
    sinks: &Tensor<f32>,
    lse: &mut Tensor<f32>,
    keys: u32,
    queries: u32,
    scale: f32,
    space: Partitioning,
    #[comptime] causal: bool,
    #[comptime] block_keys: usize,
    #[comptime] plane_rows: usize,
    #[comptime] ending: Ending,
    #[comptime] unbiased: bool,
    #[comptime] probability_scale_exponent: u32,
    #[comptime] held: bool,
    #[comptime] single_value: bool,
    #[comptime] sunk: bool,
    #[define(E)] _dtype: ElemType,
) {
    let q = q.tile(&space);
    let k = k.tile(&space).within(S, 0, keys as usize);
    let v = v.tile(&space).within(S, 0, keys as usize);
    let out = out.tile_mut(&space);
    let bias = Procedural::new::<f32, Attended>(
        comptime!(space.space().subspace(&[Q, S])),
        Attended {
            keys,
            queries,
            causal,
        },
    )
    .tile_in::<f32>(&space);
    // What an unbiased case's blocks are taken in with: no bias.
    let none =
        Procedural::zero::<f32>(comptime!(space.space().subspace(&[Q, S]))).tile_in::<f32>(&space);
    // The innermost walk splits a run into score cells. The value instruction
    // reads the entire run, including all four cells of an FP8 operand.
    let value_out = out.with_levels(
        0usize,
        comptime!({
            let levels = space.levels();
            levels[..levels.len() - 1].to_vec()
        }),
    );
    for cube in space {
        let mut out_cube = out.at(&cube).planes_output::<f32>(&cube);
        for plane in cube {
            let (q_p, k_p, v_p) = (q.at(&plane), k.at(&plane), v.at(&plane));
            let bias_p = bias.at(&plane);
            let none_p = none.at(&plane);
            let origin = plane.origin(S);
            let reach = select(keys as usize > origin, keys as usize - origin, 0usize);
            let keys_walk = plane.walk();
            let blocks = reach.div_ceil(block_keys).min(keys_walk.total());
            let walk = keys_walk.range(0, blocks);
            let q_s = match held {
                true => q_p.clone(),
                false => {
                    let mut staged = q_p.stage_for(&walk, StageStorage::STRIDED, None);
                    staged.copy_from(&q_p);
                    sync_plane();
                    staged
                }
            };
            let logits = match held {
                true => Tile::held_factor_accumulator::<f32, E>(&walk, comptime!(vec![Q, S]), &q_s),
                false => Tile::stage_accumulator::<f32>(&walk, comptime!(vec![Q, S]), &q_s),
            };
            let q_s = match held {
                true => {
                    let mut fragments = q_s.held_for::<E>(&logits);
                    fragments.copy_cast_from(&q_s);
                    fragments
                }
                false => q_s,
            };
            // The value's sum is opened against what it contracts: the score's own fragments,
            // whose instruction it keeps.
            let acc = value_out
                .at(&plane)
                .accumulator::<f32>(&logits, &v_p, Semiring::SumProd);
            let mut softmax = OnlineSoftmax::<f32>::along(&logits, S)
                .with_probability_scale(probability_scale_exponent);
            let mut stages = Stages::smem(
                &walk,
                &k_p,
                &v_p,
                StageStorage::STRIDED,
                Pipelining::SINGLE,
                None,
            );
            stages.walk(walk, |slot, stage| {
                let bias_s = bias_p.at(stage);
                slot.consume(|k_s, v_s| {
                    let mut logits = logits.clone();
                    logits.reset();
                    for fragment in stage.walk().routed(V, 0).unrolled() {
                        let mut cell = logits.at(&fragment);
                        cell.mma(&q_s.at(&fragment), &k_s.at(&fragment));
                    }
                    let correction = match unbiased {
                        true => softmax.step(&logits, &none_p.at(stage), scale),
                        false => softmax.step(&logits, &bias_s, scale),
                    };
                    let p = logits.cast::<E>();
                    acc.along(V).mul(&correction);
                    if single_value {
                        let mut cell = acc.at(stage);
                        cell.mma(&p, &v_s);
                    } else {
                        for fragment in stage.walk().routed(D, 0).unrolled() {
                            let mut cell = acc.at(&fragment);
                            cell.mma(&p.at(&fragment), &v_s.at(&fragment));
                        }
                    }
                });
            });
            let recip = match sunk {
                true => softmax
                    .recip_l_with_sinks(&logits, &sinks_window(&plane, sinks, queries, plane_rows)),
                false => softmax.recip_l(),
            };
            if sunk {
                write_logsumexp(&mut softmax, &plane, &logits, lse, queries, plane_rows);
            }
            match ending {
                Ending::Normalized => acc.along(V).mul(&recip),
                Ending::Undivided => {
                    // Each unit holds its own rows' state: written out row by row, then read by
                    // any unit.
                    let rows_walk = plane.walk().range(0, blocks);
                    let mut max_w =
                        Tile::scratch::<f32>(&rows_walk, comptime!(vec![Q]), StageStorage::STRIDED);
                    let mut sum_w =
                        Tile::scratch::<f32>(&rows_walk, comptime!(vec![Q]), StageStorage::STRIDED);
                    softmax.store_rows(&logits, &mut max_w, &mut sum_w);
                    sync_plane();
                    let first = plane.origin(Q);
                    copy_rows(&max_w, max, first, queries, plane_rows);
                    copy_rows(&sum_w, sum, first, queries, plane_rows);
                }
            }
            out_cube.drain(&acc, &plane);
        }
        out_cube.write();
    }
}

/// [`register_plane_attention`] stating only each plane's tile: the plane holds its rows by a
/// block of keys, the whole head dim and the whole value dim, and calls each product once a block.
/// The tile picks the instruction, cuts the score into the cells it keeps in registers, walks the
/// head dim, and reads runs of the score's cells as the value's `A`, walking the keys.
#[cube(launch)]
fn cut_plane_attention<E: Float>(
    q: &TileTensor<'_>,
    k: &TileTensor<'_>,
    v: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    keys: u32,
    queries: u32,
    scale: f32,
    space: Partitioning,
    #[comptime] causal: bool,
    #[comptime] block_keys: usize,
    #[define(E)] _dtype: ElemType,
) {
    let q = q.tile(&space);
    let k = k.tile(&space).within(S, 0, keys as usize);
    let v = v.tile(&space).within(S, 0, keys as usize);
    let out = out.tile_mut(&space);
    let bias = Procedural::new::<f32, Attended>(
        comptime!(space.space().subspace(&[Q, S])),
        Attended {
            keys,
            queries,
            causal,
        },
    )
    .tile_in::<f32>(&space);
    for cube in space {
        let mut out_cube = out.at(&cube).planes_output::<f32>(&cube);
        for plane in cube {
            let (q_p, k_p, v_p) = (q.at(&plane), k.at(&plane), v.at(&plane));
            let bias_p = bias.at(&plane);
            let origin = plane.origin(S);
            let reach = select(keys as usize > origin, keys as usize - origin, 0usize);
            let keys_walk = plane.walk();
            let blocks = reach.div_ceil(block_keys).min(keys_walk.total());
            let walk = keys_walk.range(0, blocks);
            let mut q_s = q_p.stage_for(&walk, StageStorage::STRIDED, None);
            q_s.copy_from(&q_p);
            sync_plane();
            let logits = Tile::stage_accumulator::<f32>(&walk, comptime!(vec![Q, S]), &q_s);
            let acc =
                out.at(&plane)
                    .accumulator::<f32>(&logits.cast::<E>(), &v_p, Semiring::SumProd);
            let mut softmax = OnlineSoftmax::<f32>::along(&logits, S);
            let mut stages = Stages::smem(
                &walk,
                &k_p,
                &v_p,
                StageStorage::STRIDED,
                Pipelining::SINGLE,
                None,
            );
            stages.walk(walk, |slot, stage| {
                let bias_s = bias_p.at(stage);
                slot.consume(|k_s, v_s| {
                    let mut logits = logits.clone();
                    logits.reset();
                    logits.mma(&q_s, k_s);
                    let correction = softmax.step(&logits, &bias_s, scale);
                    let p = logits.cast::<E>();
                    acc.along(V).mul(&correction);
                    // The output's sum sits at the plane, above the walk over the blocks: this
                    // block's product adds into it at the stage.
                    let mut sum = acc.at(stage);
                    sum.mma(&p, v_s);
                });
            });
            acc.along(V).mul(&softmax.recip_l());
            out_cube.drain(&acc, &plane);
        }
        out_cube.write();
    }
}

/// [`cut_plane_attention`] on `case`, the planes' tiles `rows × block` of `8 × 8` cells.
fn run_cut<E: Float + CubeElement>(case: Case) {
    let client: Client = cubecl::test_device().client();
    let e_ty = E::elem_type_native();
    let f32_ty = f32::elem_type_native();
    let offered = client.properties().features.matmul.mma.iter().any(|cfg| {
        cfg.a_type == e_ty
            && cfg.b_type == e_ty
            && cfg.cd_type == f32_ty
            && [cfg.m, cfg.n, cfg.k] == [8, 8, 8]
    });
    if !offered {
        ValidationResult::Skipped(format!("no m8n8k8 {e_ty:?} instruction summing in f32"))
            .enforce();
        return;
    }
    // The tile keeps the score in registers only where the crate's transport adds a call the
    // fragment API lacks: elsewhere, as on Metal, it drains it, and this kernel holds nothing.
    let values = FragmentSource::Values(e_ty);
    let held = Instruction::for_stage_accumulator(
        client.properties(),
        client.target_properties(),
        values,
        values,
        f32_ty,
        [8, 8, 8],
    )
    .map(|call| call.instruction);
    if !matches!(held, Some(Instruction::Mma { .. })) {
        ValidationResult::Skipped(format!(
            "the tile keeps no {e_ty:?} score in registers here, it drains it ({held:?})"
        ))
        .enforce();
        return;
    }
    let Case {
        queries,
        keys,
        attended,
        head,
        value,
        rows,
        block,
        planes,
        causal,
        ..
    } = case;
    let (plane_rows, block_keys) = (8 * rows, 8 * block);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(Q, queries), (S, keys), (D, head), (V, value)]),
            planes_over(
                Levels::leaf(&[(Q, plane_rows), (S, block_keys), (D, head), (V, value)]),
                PlanesAlong::Queries,
                planes,
                keys / block_keys,
            )
            .cubes(&[Q])
            .build(),
        ),
        Form::Static,
    );
    let (q_data, k_data, v_data, q_handle, k_handle, v_handle) =
        inputs::<E>(&client, queries, keys, attended, head, value, false);
    let out_handle = TestInput::builder(client.clone(), Shape::new([queries, value]))
        .dtype(f32_ty)
        .zeros()
        .generate_without_host_data();
    let scale = 1. / (head as f32).sqrt();
    cut_plane_attention::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        TileTensorLaunch::new(
            q_handle.binding().into_tensor_arg(),
            e_ty,
            1,
            TileSpec::direct(&[Q, D]),
        ),
        TileTensorLaunch::new(
            k_handle.binding().into_tensor_arg(),
            e_ty,
            1,
            TileSpec::direct(&[S, D]),
        ),
        TileTensorLaunch::new(
            v_handle.binding().into_tensor_arg(),
            e_ty,
            1,
            TileSpec::direct(&[S, V]),
        ),
        TileTensorLaunch::new(
            out_handle.clone().binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[Q, V]),
        ),
        attended as u32,
        queries as u32,
        scale,
        launcher.partitioning_arg(),
        causal,
        block_keys,
        e_ty,
    );
    let out = HostData::from_tensor_handle(&client, out_handle, HostDataType::F32);
    check(
        &out, &q_data, &k_data, &v_data, queries, keys, attended, head, value, causal, false,
    );
}

#[cube(launch)]
fn unit_attention(
    q: &TileTensor<'_>,
    k: &TileTensor<'_>,
    v: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    max: &mut Tensor<f32>,
    sum: &mut Tensor<f32>,
    keys: u32,
    queries: u32,
    scale: f32,
    space: Partitioning,
    #[comptime] causal: bool,
    #[comptime] block_keys: usize,
    #[comptime] rows: usize,
    #[comptime] ending: Ending,
) {
    let q = q.tile(&space);
    let k = k.tile(&space).within(S, 0, keys as usize);
    let v = v.tile(&space).within(S, 0, keys as usize);
    let out = out.tile_mut(&space);
    let bias = Procedural::new::<f32, Attended>(
        comptime!(space.space().subspace(&[Q, S])),
        Attended {
            keys,
            queries,
            causal,
        },
    )
    .tile_in::<f32>(&space);
    let value = comptime!(space.space().extent(V));
    for cube in space {
        for unit in cube {
            let (q_u, k_u, v_u, out_u, bias_u) = (
                q.at(&unit),
                k.at(&unit),
                v.at(&unit),
                out.at(&unit),
                bias.at(&unit),
            );
            let mut acc = out_u.register_accumulator::<f32>(
                &bias_u,
                &v_u,
                comptime!(SoftwareMatmul::with_register_budget(rows * value)),
                Semiring::SumProd,
            );
            let mut softmax = OnlineSoftmax::<f32>::along(&bias_u, S);
            for step in unit.walk().range(0, (keys as usize).div_ceil(block_keys)) {
                let (q_s, k_s, v_s, bias_s) = (
                    q_u.at(&step),
                    k_u.at(&step),
                    v_u.at(&step),
                    bias_u.at(&step),
                );
                let mut score = bias_s.register_accumulator::<f32>(
                    &q_s,
                    &k_s,
                    comptime!(SoftwareMatmul::with_register_budget(rows * block_keys)),
                    Semiring::SumProd,
                );
                score.mma(&q_s, &k_s);
                let correction = softmax.step(&score, &bias_s, scale);
                acc.along(V).mul(&correction);
                acc.mma(&score, &v_s);
            }
            match ending {
                Ending::Normalized => acc.along(V).mul(&softmax.recip_l()),
                Ending::Undivided => {
                    let state = softmax.state();
                    let first = unit.origin(Q);
                    #[unroll]
                    for r in 0..rows {
                        if first + r < queries as usize {
                            max[first + r] = state.max[r];
                            sum[first + r] = state.sum[r];
                        }
                    }
                }
            }
            acc.drained_into(&out_u);
        }
    }
}

/// [`unit_attention`] over keys under a scale of their own, one over the whole tensor, as an `e4m3`
/// cache's keys are: the scale is taken out of the keys before the score sums them
/// ([`Tile::factor`]) and put back on the score ([`Tile::scaled`]), which the softmax reads under
/// it.
#[cube(launch)]
fn unit_attention_over_scaled_keys(
    q: &TileTensor<'_>,
    k: &TileTensor<'_>,
    v: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    keys: u32,
    queries: u32,
    scale: f32,
    space: Partitioning,
    #[comptime] block_keys: usize,
    #[comptime] rows: usize,
) {
    let q = q.tile(&space);
    let k = k.tile(&space).within(S, 0, keys as usize);
    let v = v.tile(&space).within(S, 0, keys as usize);
    let out = out.tile_mut(&space);
    let bias = Procedural::new::<f32, Attended>(
        comptime!(space.space().subspace(&[Q, S])),
        Attended {
            keys,
            queries,
            causal: false,
        },
    )
    .tile_in::<f32>(&space);
    let value = comptime!(space.space().extent(V));
    for cube in space {
        for unit in cube {
            let (q_u, k_u, v_u, out_u, bias_u) = (
                q.at(&unit),
                k.at(&unit),
                v.at(&unit),
                out.at(&unit),
                bias.at(&unit),
            );
            let mut acc = out_u.register_accumulator::<f32>(
                &bias_u,
                &v_u,
                comptime!(SoftwareMatmul::with_register_budget(rows * value)),
                Semiring::SumProd,
            );
            let mut softmax = OnlineSoftmax::<f32>::along(&bias_u, S);
            for step in unit.walk().range(0, (keys as usize).div_ceil(block_keys)) {
                let (q_s, k_s, v_s, bias_s) = (
                    q_u.at(&step),
                    k_u.at(&step),
                    v_u.at(&step),
                    bias_u.at(&step),
                );
                let mut score = bias_s.register_accumulator::<f32>(
                    &q_s,
                    &k_s,
                    comptime!(SoftwareMatmul::with_register_budget(rows * block_keys)),
                    Semiring::SumProd,
                );
                let (k_s, k_scale) = k_s.factor();
                score.mma(&q_s, &k_s);
                let correction = softmax.step(&score.mul(&k_scale), &bias_s, scale);
                acc.along(V).mul(&correction);
                acc.mma(&score, &v_s);
            }
            acc.along(V).mul(&softmax.recip_l());
            acc.drained_into(&out_u);
        }
    }
}

/// Which dimension a cube's planes split: the queries, each plane owning its own rows, or the keys,
/// the planes merging what each computed of the same rows.
#[derive(Clone, Copy)]
enum PlanesAlong {
    Queries,
    Keys,
}

/// The walk over the blocks of keys and the planes above it: every block walked by each plane
/// owning its own queries, or a share of the `blocks` walked by each plane splitting the keys.
fn planes_over(steps: Levels, along: PlanesAlong, planes: usize, blocks: usize) -> Levels {
    match along {
        PlanesAlong::Queries => steps.walk_every(&[S]).planes(&[(Q, planes)]),
        PlanesAlong::Keys => steps.walk(&[(S, blocks / planes)]).planes(&[(S, planes)]),
    }
}

/// The problem's shape and how the kernel cuts it.
#[derive(Clone, Copy)]
struct Case {
    queries: usize,
    keys: usize,
    /// Keys attended, at most `keys`: the rest is poisoned.
    attended: usize,
    head: usize,
    value: usize,
    /// Fragment edge: the instruction is `edge × edge × edge`.
    edge: usize,
    /// Fragments a plane holds along the queries, and along a block of keys.
    rows: usize,
    block: usize,
    planes: usize,
    along: PlanesAlong,
    causal: bool,
    /// Every block taken in as one no bias touches ([`Procedural::zero`]), for a
    /// case that masks nothing.
    unbiased: bool,
    /// The walk told it steps the attended keys' run ([`Walk::over_run`]): every block but the
    /// last filled unchecked ([`plane_attention`] alone).
    over_run: bool,
    /// The value's sum opened as a rescaled accumulator ([`Tile::rescaled_accumulator`]), scaled
    /// by every row's factor ([`DimensionSlices::mul_every_slice`]) ([`plane_attention`] alone).
    rescaled: bool,
    /// The power of two the softmax stores its probabilities times
    /// ([`OnlineSoftmax::with_probability_scale`]).
    probability_scale_exponent: u32,
    /// The query held in the plane's registers across the walk ([`Tile::held_for`]) rather than
    /// staged ([`register_plane_attention`] alone).
    held: bool,
    /// The logit folded into each row as its softmax ends ([`plane_attention`] and a normalized
    /// [`register_plane_attention`]).
    sink: Sink,
}

/// The logit with no value each row's softmax takes in as it ends
/// ([`OnlineSoftmax::normalizer_with_sinks`]), or none.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Sink {
    /// Nothing folded in: the softmax ends as [`OnlineSoftmax::normalizer`] ends it.
    Absent,
    /// Each row's logit within half a unit of this one, varying from row to row.
    Around(f32),
}

impl Sink {
    /// Each of `queries` rows' logit, zero where absent: what the kernel reads.
    fn logits(&self, queries: usize) -> Vec<f32> {
        match self {
            Sink::Absent => vec![0.; queries],
            Sink::Around(center) => (0..queries)
                .map(|i| center + (i % 5) as f32 * 0.25 - 0.5)
                .collect(),
        }
    }

    /// Whether the kernel folds a logit in.
    fn sunk(&self) -> bool {
        *self != Sink::Absent
    }
}

impl Case {
    /// Whether the kernel takes its blocks in unbiased, checked against what the case masks.
    fn unbiased(&self) -> bool {
        assert!(
            !self.unbiased || (self.attended == self.keys && !self.causal),
            "a case that masks keys takes its blocks in with their bias"
        );
        self.unbiased
    }
}

fn run<E: Float + CubeElement>(case: Case) {
    let client: Client = cubecl::test_device().client();
    let e_ty = E::elem_type_native();
    let f32_ty = f32::elem_type_native();
    let offered = client.properties().features.matmul.cmma.iter().any(|cfg| {
        cfg.a_type == e_ty
            && cfg.b_type == e_ty
            && cfg.cd_type == f32_ty
            && [cfg.m, cfg.n, cfg.k] == [case.edge as u32; 3]
    });
    if !offered {
        ValidationResult::Skipped(format!(
            "no {0}x{0}x{0} {e_ty:?} fragment summing in f32",
            case.edge
        ))
        .enforce();
        return;
    }
    let Case {
        queries,
        keys,
        attended,
        head,
        value,
        edge,
        rows,
        block,
        planes,
        along,
        causal,
        ..
    } = case;
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(Q, queries), (S, keys), (D, head), (V, value)]),
            planes_over(
                Levels::leaf(&[(Q, edge), (S, edge), (D, edge), (V, edge)]).walk(&[
                    (Q, rows),
                    (S, block),
                    (D, head / edge),
                    (V, value / edge),
                ]),
                along,
                planes,
                keys / (edge * block),
            )
            .cubes(&[Q])
            .build(),
        ),
        Form::Static,
    );
    let (q_data, k_data, v_data, q_handle, k_handle, v_handle) =
        inputs::<E>(&client, queries, keys, attended, head, value, false);
    let out_handle = TestInput::builder(client.clone(), Shape::new([queries, value]))
        .dtype(f32_ty)
        .zeros()
        .generate_without_host_data();
    let (sinks_handle, lse_handle) = row_handles(&client, case.sink, queries);
    let scale = 1. / (head as f32).sqrt();

    let (q_tensor, k_tensor, v_tensor, out_tensor) = (
        q_handle.binding().into_tensor_arg(),
        k_handle.binding().into_tensor_arg(),
        v_handle.binding().into_tensor_arg(),
        out_handle.clone().binding().into_tensor_arg(),
    );
    plane_attention::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        TileTensorLaunch::new(q_tensor, e_ty, 1, TileSpec::direct(&[Q, D])),
        TileTensorLaunch::new(k_tensor, e_ty, 1, TileSpec::direct(&[S, D])),
        TileTensorLaunch::new(v_tensor, e_ty, 1, TileSpec::direct(&[S, V])),
        TileTensorLaunch::new(out_tensor, f32_ty, 1, TileSpec::direct(&[Q, V])),
        sinks_handle.binding().into_tensor_arg(),
        lse_handle.clone().binding().into_tensor_arg(),
        attended as u32,
        queries as u32,
        scale,
        launcher.partitioning_arg(),
        causal,
        edge * block,
        edge * rows,
        case.unbiased(),
        case.over_run,
        case.rescaled,
        case.probability_scale_exponent,
        case.sink.sunk(),
        e_ty,
    );
    let out = HostData::from_tensor_handle(&client, out_handle, HostDataType::F32);
    match case.sink {
        Sink::Absent => check(
            &out, &q_data, &k_data, &v_data, queries, keys, attended, head, value, causal, false,
        ),
        Sink::Around(_) => check_sunk(&client, &out, lse_handle, &q_data, &k_data, &v_data, &case),
    }
}

/// The handles of each row's logit, as `sink` gives them, and of each row's logsumexp, zeroed.
fn row_handles(
    client: &Client,
    sink: Sink,
    queries: usize,
) -> (
    cubecl::std::tensor::TensorHandle,
    cubecl::std::tensor::TensorHandle,
) {
    let f32_ty = f32::elem_type_native();
    let (sinks, _) = TestInput::builder(client.clone(), Shape::new([queries]))
        .dtype(f32_ty)
        .custom(sink.logits(queries))
        .generate_with_f32_host_data();
    let lse = TestInput::builder(client.clone(), Shape::new([queries]))
        .dtype(f32_ty)
        .zeros()
        .generate_without_host_data();
    (sinks, lse)
}

/// A case through [`register_plane_attention`]: the leaf one `16 × n` instruction along the
/// queries and keys, as deep along the head as a register holds two rows of its operand, and `n`
/// wide along the values, under a level that steps the keys `run` leaves at a time. `n` is `8`
/// where the device offers `m16n8` (`mma.sync`), else `16` where it offers `m16n16` (RDNA's
/// WMMA). The score contracts each leaf of a run, and the value the run at once: on `m16n8`,
/// `m16n8k8` for a run of one and `m16n8k16` for a run of two.
fn run_registers<E: Float + CubeElement>(case: Case, ending: Ending, run: usize) {
    run_registers_at(E::elem_type_native(), case, ending, run)
}

/// [`run_registers`] with every operand at `e_ty`, an element no `Float` type stands for (an
/// 8-bit float) included.
fn run_registers_at(e_ty: ElemType, case: Case, ending: Ending, run: usize) {
    let client: Client = cubecl::test_device().client();
    let f32_ty = f32::elem_type_native();
    let offered = |n: u32, k: u32| {
        client.properties().features.matmul.mma.iter().any(|cfg| {
            cfg.a_type == e_ty
                && cfg.b_type == e_ty
                && cfg.cd_type == f32_ty
                && [cfg.m, cfg.n, cfg.k] == [16, n, k]
        })
    };
    // The score's instruction is as deep as a register holds its operand's cells in two rows.
    let depth = 32 / e_ty.size();
    // The score is held where the value rereads it only where the tile keeps it in the manual
    // mma; a device whose fragment API offers the same calls keeps it there instead.
    let pick = match case.held {
        true => Instruction::for_held_factor_accumulator,
        false => Instruction::for_stage_accumulator,
    };
    let kept_in_mma = |n: u32| {
        pick(
            client.properties(),
            client.target_properties(),
            FragmentSource::Values(e_ty),
            FragmentSource::Values(e_ty),
            f32_ty,
            [16, n as usize, depth],
        )
        .is_some_and(|pick| matches!(pick.instruction, Instruction::Mma { .. }))
    };
    let Some(n) = [8u32, 16].into_iter().find(|&n| {
        n as usize <= case.value
            && offered(n, depth as u32)
            && offered(n, n * run as u32)
            && kept_in_mma(n)
    }) else {
        ValidationResult::Skipped(format!(
            "no m16n8 or m16n16 {e_ty:?} instructions summing in f32, {depth} deep for a score \
             kept in the manual mma and a run of {run} leaves deep for the value"
        ))
        .enforce();
        return;
    };
    let n = n as usize;
    let Case {
        queries,
        keys,
        attended,
        head,
        value,
        rows,
        block,
        planes,
        causal,
        ..
    } = case;
    let m = 16;
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(Q, queries), (S, keys), (D, head), (V, value)]),
            planes_over(
                Levels::leaf(&[(Q, m), (S, n), (D, depth), (V, n)])
                    .walk(&[(S, run)])
                    .walk(&[
                        (Q, rows),
                        (S, block / run),
                        (D, head / depth),
                        (V, value / n),
                    ]),
                PlanesAlong::Queries,
                planes,
                keys / (n * block),
            )
            .cubes(&[Q])
            .build(),
        ),
        Form::Static,
    );
    let (q_data, k_data, v_data, q_handle, k_handle, v_handle) =
        inputs_at(&client, e_ty, queries, keys, attended, head, value, false);
    let out_handle = TestInput::builder(client.clone(), Shape::new([queries, value]))
        .dtype(f32_ty)
        .zeros()
        .generate_without_host_data();
    let state = || {
        TestInput::builder(client.clone(), Shape::new([queries]))
            .dtype(f32_ty)
            .zeros()
            .generate_without_host_data()
    };
    let (max_handle, sum_handle) = (state(), state());
    assert!(
        ending == Ending::Normalized || !case.sink.sunk(),
        "a logit is folded into a normalized ending"
    );
    let (sinks_handle, lse_handle) = row_handles(&client, case.sink, queries);
    let scale = 1. / (head as f32).sqrt();
    register_plane_attention::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        TileTensorLaunch::new(
            q_handle.binding().into_tensor_arg(),
            e_ty,
            1,
            TileSpec::direct(&[Q, D]),
        ),
        TileTensorLaunch::new(
            k_handle.binding().into_tensor_arg(),
            e_ty,
            1,
            TileSpec::direct(&[S, D]),
        ),
        TileTensorLaunch::new(
            v_handle.binding().into_tensor_arg(),
            e_ty,
            1,
            TileSpec::direct(&[S, V]),
        ),
        TileTensorLaunch::new(
            out_handle.clone().binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[Q, V]),
        ),
        max_handle.clone().binding().into_tensor_arg(),
        sum_handle.clone().binding().into_tensor_arg(),
        sinks_handle.binding().into_tensor_arg(),
        lse_handle.clone().binding().into_tensor_arg(),
        attended as u32,
        queries as u32,
        scale,
        launcher.partitioning_arg(),
        causal,
        n * block,
        m * rows,
        ending,
        case.unbiased(),
        case.probability_scale_exponent,
        case.held,
        rows == 1 && value == n,
        case.sink.sunk(),
        e_ty,
    );
    let out = HostData::from_tensor_handle(&client, out_handle, HostDataType::F32);
    match (case.sink, ending) {
        (Sink::Around(_), _) => {
            check_sunk(&client, &out, lse_handle, &q_data, &k_data, &v_data, &case)
        }
        // Operands and probabilities of `e_ty`: a few of its ulps through two contractions, three
        // bits of mantissa an 8-bit float's.
        (Sink::Absent, Ending::Normalized) => check_within(
            &out,
            &q_data,
            &k_data,
            &v_data,
            queries,
            keys,
            attended,
            head,
            value,
            causal,
            false,
            match e_ty.size() {
                1 => 6e-2,
                _ => 2e-2,
            },
        ),
        // f16 operands and probabilities: a few ulps of each through two contractions.
        (Sink::Absent, Ending::Undivided) => check_undivided(
            &out,
            &HostData::from_tensor_handle(&client, max_handle, HostDataType::F32),
            &HostData::from_tensor_handle(&client, sum_handle, HostDataType::F32),
            &q_data,
            &k_data,
            &v_data,
            queries,
            keys,
            attended,
            head,
            value,
            causal,
            false,
            case.probability_scale_exponent,
            2e-2,
        ),
    }
}

/// The query, keys and values of a case and their host copies. Every key past the attended ones
/// is NaN, so reading one shows; the keys are stored `[head, keys]` where `transposed_keys`.
#[allow(clippy::type_complexity)]
pub(super) fn inputs<E: Float + CubeElement>(
    client: &Client,
    queries: usize,
    keys: usize,
    attended: usize,
    head: usize,
    value: usize,
    transposed_keys: bool,
) -> (
    HostData,
    HostData,
    HostData,
    cubecl::std::tensor::TensorHandle,
    cubecl::std::tensor::TensorHandle,
    cubecl::std::tensor::TensorHandle,
) {
    inputs_at(
        client,
        E::elem_type_native(),
        queries,
        keys,
        attended,
        head,
        value,
        transposed_keys,
    )
}

/// [`inputs`] at `e_ty`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn inputs_at(
    client: &Client,
    e_ty: ElemType,
    queries: usize,
    keys: usize,
    attended: usize,
    head: usize,
    value: usize,
    transposed_keys: bool,
) -> (
    HostData,
    HostData,
    HostData,
    cubecl::std::tensor::TensorHandle,
    cubecl::std::tensor::TensorHandle,
    cubecl::std::tensor::TensorHandle,
) {
    let wobble =
        |i: usize, salt: usize| ((i * 2654435761 + salt * 40503) % 2048) as f32 / 512. - 2.;
    let key_cell = |j: usize, d: usize| match j < attended {
        true => wobble(j * head + d, 2),
        false => f32::NAN,
    };
    let key_values: Vec<f32> = match transposed_keys {
        true => (0..head * keys)
            .map(|i| key_cell(i % keys, i / keys))
            .collect(),
        false => (0..keys * head)
            .map(|i| key_cell(i / head, i % head))
            .collect(),
    };
    let key_shape = match transposed_keys {
        true => Shape::new([head, keys]),
        false => Shape::new([keys, head]),
    };
    let (q_handle, q_data) = TestInput::builder(client.clone(), Shape::new([queries, head]))
        .dtype(e_ty)
        .custom((0..queries * head).map(|i| wobble(i, 1)).collect())
        .generate_with_f32_host_data();
    let (k_handle, k_data) = TestInput::builder(client.clone(), key_shape)
        .dtype(e_ty)
        .custom(key_values)
        .generate_with_f32_host_data();
    let (v_handle, v_data) = TestInput::builder(client.clone(), Shape::new([keys, value]))
        .dtype(e_ty)
        .custom(
            (0..keys * value)
                .map(|i| match i / value < attended {
                    true => wobble(i, 3),
                    false => f32::NAN,
                })
                .collect(),
        )
        .generate_with_f32_host_data();
    (q_data, k_data, v_data, q_handle, k_handle, v_handle)
}

/// Row `i` of the attention computed on the host in `f64`: the max of its scaled logits, the
/// sum of their `exp(logit − max)`, and its output, normalized. A query sees the attended keys,
/// and under `causal` none past its own position aligned at the bottom right; a row that sees
/// none has a zero sum and a zero output.
#[allow(clippy::too_many_arguments)]
fn reference_row(
    i: usize,
    q_data: &HostData,
    k_data: &HostData,
    v_data: &HostData,
    queries: usize,
    keys: usize,
    attended: usize,
    head: usize,
    value: usize,
    causal: bool,
    transposed_keys: bool,
) -> (f64, f64, Vec<f64>) {
    let scale = 1. / (head as f64).sqrt();
    let key = |j: usize, d: usize| match transposed_keys {
        true => k_data.get_f32(&[d, j]),
        false => k_data.get_f32(&[j, d]),
    };
    let seen = |j: usize| j < attended && (!causal || j + queries <= i + attended);
    let logits: Vec<(usize, f64)> = (0..keys)
        .filter(|&j| seen(j))
        .map(|j| {
            let dot: f64 = (0..head)
                .map(|d| q_data.get_f32(&[i, d]) as f64 * key(j, d) as f64)
                .sum();
            (j, dot * scale)
        })
        .collect();
    let max = logits.iter().fold(f64::NEG_INFINITY, |m, &(_, s)| m.max(s));
    let sum: f64 = logits.iter().map(|&(_, s)| (s - max).exp()).sum();
    let out = (0..value)
        .map(|c| match logits.is_empty() {
            true => 0.,
            false => {
                logits
                    .iter()
                    .map(|&(j, s)| (s - max).exp() * v_data.get_f32(&[j, c]) as f64)
                    .sum::<f64>()
                    / sum
            }
        })
        .collect();
    (max, sum, out)
}

/// `out` against the attention computed on the host ([`reference_row`]), for `f16` operands and
/// probabilities: a few ulps of each through two contractions.
#[allow(clippy::too_many_arguments)]
pub(super) fn check(
    out: &HostData,
    q_data: &HostData,
    k_data: &HostData,
    v_data: &HostData,
    queries: usize,
    keys: usize,
    attended: usize,
    head: usize,
    value: usize,
    causal: bool,
    transposed_keys: bool,
) {
    check_within(
        out,
        q_data,
        k_data,
        v_data,
        queries,
        keys,
        attended,
        head,
        value,
        causal,
        transposed_keys,
        2e-2,
    );
}

/// [`check`], each output within `tolerance` of the host's relative to one plus its size.
#[allow(clippy::too_many_arguments)]
fn check_within(
    out: &HostData,
    q_data: &HostData,
    k_data: &HostData,
    v_data: &HostData,
    queries: usize,
    keys: usize,
    attended: usize,
    head: usize,
    value: usize,
    causal: bool,
    transposed_keys: bool,
    tolerance: f64,
) {
    for i in 0..queries {
        let (_, _, row) = reference_row(
            i,
            q_data,
            k_data,
            v_data,
            queries,
            keys,
            attended,
            head,
            value,
            causal,
            transposed_keys,
        );
        for (c, &expected) in row.iter().enumerate() {
            let actual = out.get_f32(&[i, c]) as f64;
            assert!(
                (actual - expected).abs() <= tolerance * (1. + expected.abs()),
                "out[{i}, {c}] = {actual}, expected {expected}"
            );
        }
    }
}

/// `out` and the `lse` handle's rows against the attention computed on the host
/// ([`reference_row`]) with each row's logit of `case`'s sink taken in as one more score with no
/// value: a row that saw no key holds a zero output and its logit as its logsumexp. Each within
/// [`SUNK_TOLERANCE`] of the host's relative to one plus its size, a logsumexp's size taken from
/// the logit where that is nearer, so a logit far above the scores does not widen it.
fn check_sunk(
    client: &Client,
    out: &HostData,
    lse: cubecl::std::tensor::TensorHandle,
    q_data: &HostData,
    k_data: &HostData,
    v_data: &HostData,
    case: &Case,
) {
    let Case {
        queries,
        keys,
        attended,
        head,
        value,
        causal,
        sink,
        ..
    } = *case;
    let lse = HostData::from_tensor_handle(client, lse, HostDataType::F32);
    let close = |actual: f64, expected: f64| {
        (actual - expected).abs() <= SUNK_TOLERANCE * (1. + expected.abs())
    };
    for (i, sink) in sink.logits(queries).into_iter().enumerate() {
        let (row_max, row_sum, row) = reference_row(
            i, q_data, k_data, v_data, queries, keys, attended, head, value, causal, false,
        );
        let sink = sink as f64;
        let max = row_max.max(sink);
        let kept = (row_max - max).exp();
        let sum = row_sum * kept + (sink - max).exp();
        let (held_lse, expected_lse) = (lse.get_f32(&[i]) as f64, max + sum.ln());
        let size = expected_lse.abs().min((expected_lse - sink).abs());
        assert!(
            (held_lse - expected_lse).abs() <= SUNK_TOLERANCE * (1. + size),
            "lse[{i}] = {held_lse}, expected {expected_lse}"
        );
        for (c, &normalized) in row.iter().enumerate() {
            let (actual, expected) = (
                out.get_f32(&[i, c]) as f64,
                normalized * row_sum * kept / sum,
            );
            assert!(
                close(actual, expected),
                "out[{i}, {c}] = {actual}, expected {expected}"
            );
        }
    }
}

/// An undivided ending against the host's rows ([`reference_row`]): each row's `max` and `sum` as
/// the state held them, and its `out` the normalized output times that sum, each within
/// `tolerance` of it relative to one plus its size. A row that saw no key holds a zero sum and a
/// zero output.
#[allow(clippy::too_many_arguments)]
fn check_undivided(
    out: &HostData,
    max: &HostData,
    sum: &HostData,
    q_data: &HostData,
    k_data: &HostData,
    v_data: &HostData,
    queries: usize,
    keys: usize,
    attended: usize,
    head: usize,
    value: usize,
    causal: bool,
    transposed_keys: bool,
    probability_scale_exponent: u32,
    tolerance: f64,
) {
    let close =
        |actual: f64, expected: f64| (actual - expected).abs() <= tolerance * (1. + expected.abs());
    // Under a probability scale the max is kept below the scores' and the sums carry the scale:
    // each is checked with the scale taken out, at the tolerance of the plain softmax's state.
    let scale = 2f64.powi(probability_scale_exponent as i32);
    let below = probability_scale_exponent as f64 * core::f64::consts::LN_2;
    for i in 0..queries {
        let (row_max, row_sum, row) = reference_row(
            i,
            q_data,
            k_data,
            v_data,
            queries,
            keys,
            attended,
            head,
            value,
            causal,
            transposed_keys,
        );
        let held_max = max.get_f32(&[i]) as f64 + below;
        let held_sum = sum.get_f32(&[i]) as f64 / scale;
        assert!(
            close(held_sum, row_sum),
            "sum[{i}] = {held_sum}, expected {row_sum}"
        );
        if row_sum > 0. {
            assert!(
                close(held_max, row_max),
                "max[{i}] = {held_max}, expected {row_max}"
            );
        }
        for (c, &normalized) in row.iter().enumerate() {
            let (actual, expected) = (out.get_f32(&[i, c]) as f64 / scale, normalized * row_sum);
            assert!(
                close(actual, expected),
                "out[{i}, {c}] = {actual}, expected {expected}"
            );
        }
    }
}

/// How a holder leaves its rows: normalized, or undivided beside the softmax state it read,
/// which the host divides by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Ending {
    Normalized,
    Undivided,
}

/// A unit-owned case: `rows` queries a unit, `units` units a cube, `block` keys a step, and how
/// each unit ends.
#[derive(Clone, Copy)]
struct UnitCase {
    queries: usize,
    keys: usize,
    attended: usize,
    head: usize,
    value: usize,
    rows: usize,
    units: usize,
    block: usize,
    causal: bool,
    ending: Ending,
}

fn run_units<E: Float + CubeElement>(case: UnitCase) {
    let client: Client = cubecl::test_device().client();
    let e_ty = E::elem_type_native();
    let f32_ty = f32::elem_type_native();
    let UnitCase {
        queries,
        keys,
        attended,
        head,
        value,
        rows,
        units,
        block,
        causal,
        ending,
    } = case;
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(Q, queries), (S, keys), (D, head), (V, value)]),
            Levels::leaf(&[(Q, rows), (S, block), (D, head), (V, value)])
                .walk_every(&[S])
                .units_distributed(Q, units)
                .cubes(&[Q])
                .build(),
        ),
        Form::Static,
    );
    let (q_data, k_data, v_data, q_handle, k_handle, v_handle) =
        inputs::<E>(&client, queries, keys, attended, head, value, true);
    let out_handle = TestInput::builder(client.clone(), Shape::new([queries, value]))
        .dtype(f32_ty)
        .zeros()
        .generate_without_host_data();
    let state = || {
        TestInput::builder(client.clone(), Shape::new([queries]))
            .dtype(f32_ty)
            .zeros()
            .generate_without_host_data()
    };
    let (max_handle, sum_handle) = (state(), state());
    let scale = 1. / (head as f32).sqrt();
    unit_attention::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        TileTensorLaunch::new(
            q_handle.binding().into_tensor_arg(),
            e_ty,
            1,
            TileSpec::direct(&[Q, D]),
        ),
        // The keys are stored transposed, so a step's rhs runs along the keys it scores.
        TileTensorLaunch::new(
            k_handle.binding().into_tensor_arg(),
            e_ty,
            1,
            TileSpec::direct(&[D, S]),
        ),
        TileTensorLaunch::new(
            v_handle.binding().into_tensor_arg(),
            e_ty,
            1,
            TileSpec::direct(&[S, V]),
        ),
        TileTensorLaunch::new(
            out_handle.clone().binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[Q, V]),
        ),
        max_handle.clone().binding().into_tensor_arg(),
        sum_handle.clone().binding().into_tensor_arg(),
        attended as u32,
        queries as u32,
        scale,
        launcher.partitioning_arg(),
        causal,
        block,
        rows,
        ending,
    );
    let out = HostData::from_tensor_handle(&client, out_handle, HostDataType::F32);
    match ending {
        Ending::Normalized => check(
            &out, &q_data, &k_data, &v_data, queries, keys, attended, head, value, causal, true,
        ),
        Ending::Undivided => {
            let max = HostData::from_tensor_handle(&client, max_handle, HostDataType::F32);
            let sum = HostData::from_tensor_handle(&client, sum_handle, HostDataType::F32);
            // f32 operands summed in f32: a few ulps through one contraction and the
            // exponentials. The keys are stored transposed.
            let unscaled = 0;
            check_undivided(
                &out, &max, &sum, &q_data, &k_data, &v_data, queries, keys, attended, head, value,
                causal, true, unscaled, 1e-4,
            );
        }
    }
}

/// **A score summed over keys under a scale of their own is softmaxed under it.** Keys bound under
/// one scale over the whole tensor, here 2, and a softmax scale half the reference's attend as the
/// reference does over the keys as they are: the score carries the keys' scale into the softmax,
/// which multiplies its own by it.
#[test]
fn a_unit_attention_reads_its_keys_under_a_per_tensor_scale() {
    let client: Client = cubecl::test_device().client();
    let f32_ty = f32::elem_type_native();
    let (queries, keys, head, value, rows, block) = (8, 16, 16, 16, 2, 2);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(Q, queries), (S, keys), (D, head), (V, value)]),
            Levels::leaf(&[(Q, rows), (S, block), (D, head), (V, value)])
                .walk_every(&[S])
                .units_distributed(Q, queries / rows)
                .cubes(&[Q])
                .build(),
        ),
        Form::Static,
    );
    let (q_data, k_data, v_data, q_handle, k_handle, v_handle) =
        inputs::<f32>(&client, queries, keys, keys, head, value, true);
    let (scale_handle, _) = TestInput::builder(client.clone(), Shape::new([1]))
        .dtype(f32_ty)
        .custom(vec![2.0])
        .generate_with_f32_host_data();
    let out_handle = TestInput::builder(client.clone(), Shape::new([queries, value]))
        .dtype(f32_ty)
        .zeros()
        .generate_without_host_data();
    let scale = 1. / (head as f32).sqrt();
    unit_attention_over_scaled_keys::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        TileTensorLaunch::new(
            q_handle.binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[Q, D]),
        ),
        // The keys are stored transposed, under one scale that addresses neither of their
        // dimensions.
        TileTensorLaunch::new(
            k_handle.binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[D, S]),
        )
        .scales(TileTensorLaunch::new(
            scale_handle.binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::new(Projection::new(&[D, S], &[PhysicalAxisMap::broadcast()])),
        )),
        TileTensorLaunch::new(
            v_handle.binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[S, V]),
        ),
        TileTensorLaunch::new(
            out_handle.clone().binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[Q, V]),
        ),
        keys as u32,
        queries as u32,
        scale / 2.0,
        launcher.partitioning_arg(),
        block,
        rows,
    );
    let out = HostData::from_tensor_handle(&client, out_handle, HostDataType::F32);
    check(
        &out, &q_data, &k_data, &v_data, queries, keys, keys, head, value, false, true,
    );
}

const PREFILL: Case = Case {
    queries: 32,
    keys: 64,
    attended: 64,
    head: 16,
    value: 16,
    edge: 8,
    rows: 2,
    block: 2,
    planes: 2,
    along: PlanesAlong::Queries,
    causal: false,
    unbiased: false,
    over_run: false,
    rescaled: false,
    probability_scale_exponent: 0,
    held: false,
    sink: Sink::Absent,
};

#[test]
fn plane_attention_matches_the_reference() {
    run::<half::f16>(PREFILL);
}

#[test]
fn plane_attention_reads_nothing_past_the_attended_keys() {
    run::<half::f16>(Case {
        attended: 40,
        ..PREFILL
    });
}

#[test]
fn plane_attention_masks_causally_from_the_bottom_right() {
    run::<half::f16>(Case {
        attended: 50,
        causal: true,
        ..PREFILL
    });
}

#[test]
fn plane_attention_in_f32() {
    run::<f32>(Case {
        value: 24,
        ..PREFILL
    });
}

/// [`PREFILL`] on `16 × 16 × 16` fragments, the one f16 shape some targets offer.
const WIDE_PREFILL: Case = Case {
    queries: 64,
    head: 16,
    value: 16,
    edge: 16,
    ..PREFILL
};

/// [`WIDE_PREFILL`] with a value four fragments wide: a plane's output holds a grid of fragments
/// along both the queries and the values, each scaled by its own rows' factors.
#[test]
fn plane_attention_on_wide_fragments_holds_a_grid_of_output_fragments() {
    run::<half::f16>(Case {
        value: 64,
        ..WIDE_PREFILL
    });
}

/// [`plane_attention_on_wide_fragments_holds_a_grid_of_output_fragments`] with the value's sum
/// opened as a rescaled accumulator, as a forward attention opens it: held where its units scale
/// a row in registers, each picking its own rows' factors out of the window's state. Causally
/// too, so a masked row's factor is the one its unit picks.
#[test]
fn plane_attention_rescales_a_grid_of_output_fragments_in_place() {
    for causal in [false, true] {
        run::<half::f16>(Case {
            value: 64,
            causal,
            rescaled: true,
            ..WIDE_PREFILL
        });
    }
}

/// Every block stepped as one no bias touches, the max over the raw scores and each cell's
/// exponential one multiply-add.
#[test]
fn plane_attention_steps_unbiased_blocks() {
    for case in [PREFILL, WIDE_PREFILL] {
        run::<half::f16>(Case {
            unbiased: true,
            ..case
        });
    }
}

/// A softmax storing its probabilities times `2^15`, `f16`'s largest power of two, normalizes to
/// the plain softmax's output: unbiased, causally into a rescaled sum, and with the first twelve
/// rows seeing no key, which stay zero.
#[test]
fn plane_attention_under_a_probability_scale_matches_the_reference() {
    for (attended, causal, unbiased, rescaled) in [
        (64, false, true, false),
        (50, true, false, true),
        (20, true, false, false),
    ] {
        run::<half::f16>(Case {
            attended,
            causal,
            unbiased,
            rescaled,
            probability_scale_exponent: 15,
            ..PREFILL
        });
    }
}

/// A walk over the attended keys' run fills every block but its last unchecked; the last, which
/// runs past the attended keys into poisoned ones, still reads zero there.
#[test]
fn plane_attention_over_the_run_bounds_only_its_last_block() {
    for causal in [false, true] {
        run::<half::f16>(Case {
            keys: 128,
            attended: 100,
            causal,
            over_run: true,
            ..WIDE_PREFILL
        });
    }
}

#[test]
fn plane_attention_on_wide_fragments_masks_causally_from_the_bottom_right() {
    run::<half::f16>(Case {
        attended: 50,
        causal: true,
        ..WIDE_PREFILL
    });
}

/// A plane's rows of a prefill held in manual-mma registers: two fragments along the queries, a
/// stage of four along the keys.
const REGISTER_PREFILL: Case = Case {
    queries: 64,
    keys: 128,
    attended: 128,
    head: 32,
    value: 32,
    edge: 0,
    rows: 2,
    block: 4,
    planes: 2,
    along: PlanesAlong::Queries,
    causal: false,
    unbiased: false,
    over_run: false,
    rescaled: false,
    probability_scale_exponent: 0,
    held: false,
    sink: Sink::Absent,
};

#[test]
fn register_plane_attention_matches_the_reference() {
    run_registers::<half::f16>(REGISTER_PREFILL, Ending::Normalized, 1);
}

/// Each unit's rows under a probability scale, the keys masked causally: `f16` probabilities
/// times `2^15`, `f16`'s largest power of two.
#[test]
fn register_plane_attention_under_a_probability_scale_matches_the_reference() {
    run_registers::<half::f16>(
        Case {
            attended: 100,
            causal: true,
            probability_scale_exponent: 15,
            ..REGISTER_PREFILL
        },
        Ending::Normalized,
        1,
    );
}

/// Each unit's rows under a probability scale at `e4m3`, the keys masked causally: the
/// probabilities times `2^8`, which `e4m3`'s 448 holds.
#[test]
fn register_plane_attention_in_e4m3_under_a_probability_scale_matches_the_reference() {
    run_registers_at(
        ElemType::Float(cubecl::ir::FloatKind::E4M3),
        Case {
            attended: 100,
            causal: true,
            probability_scale_exponent: 8,
            ..REGISTER_PREFILL
        },
        Ending::Normalized,
        1,
    );
}

/// The query read from global memory once, into fragments every block's scores then contract, as
/// many a plane along the head dim as the contraction takes steps and along the queries as it holds
/// rows.
#[test]
fn register_plane_attention_holds_its_query_in_registers() {
    for rows in [1, 2] {
        run_registers::<half::f16>(
            Case {
                rows,
                queries: 32 * rows,
                held: true,
                ..REGISTER_PREFILL
            },
            Ending::Normalized,
            1,
        );
    }
}

/// The same at `e4m3`, whose head dim the score walks in several steps of its instruction.
#[test]
fn register_plane_attention_holds_an_fp8_query_in_registers() {
    let e4m3 = ElemType::Float(cubecl::ir::FloatKind::E4M3);
    for head in [32, 128] {
        run_registers_at(
            e4m3,
            Case {
                rows: 1,
                queries: 32,
                head,
                held: true,
                ..REGISTER_PREFILL
            },
            Ending::Normalized,
            1,
        );
    }
}

#[test]
fn register_plane_attention_reads_nothing_past_the_attended_keys() {
    run_registers::<half::f16>(
        Case {
            attended: 90,
            ..REGISTER_PREFILL
        },
        Ending::Normalized,
        1,
    );
}

#[test]
fn register_plane_attention_masks_causally_from_the_bottom_right() {
    run_registers::<half::f16>(
        Case {
            attended: 100,
            causal: true,
            ..REGISTER_PREFILL
        },
        Ending::Normalized,
        1,
    );
}

/// Each unit holding only its own rows' state, written out row by row
/// ([`OnlineSoftmax::store_rows`]) beside the undivided sum: past the attended keys and causally,
/// so a masked cell weighs nothing in either.
#[test]
fn register_plane_attention_hands_its_undivided_state_by_rows() {
    run_registers::<half::f16>(
        Case {
            attended: 100,
            causal: true,
            ..REGISTER_PREFILL
        },
        Ending::Undivided,
        1,
    );
}

/// Under a probability scale, each row's state as it hands it out: its max `15 · ln 2` below its
/// scores' max, to the check's tolerance, and its sum and undivided sum `2^15` times the plain
/// ones. The first fourteen rows see no key and hand out nothing.
#[test]
fn register_plane_attention_hands_its_state_under_a_probability_scale() {
    run_registers::<half::f16>(
        Case {
            attended: 50,
            causal: true,
            probability_scale_exponent: 15,
            ..REGISTER_PREFILL
        },
        Ending::Undivided,
        1,
    );
}

/// An 8-bit score's run of four fragments is the `A` of one `m16n8k32` call: its cells lie along
/// the rows, the value reading its keys in their order. Causally and past the attended keys too,
/// so the masked cells, at the keys the run holds them at, weigh nothing.
#[test]
fn register_plane_attention_contracts_a_run_of_four_8_bit_score_fragments() {
    let e4m3 = ElemType::Float(cubecl::ir::FloatKind::E4M3);
    run_registers_at(e4m3, REGISTER_PREFILL, Ending::Normalized, 4);
    run_registers_at(
        e4m3,
        Case {
            attended: 100,
            causal: true,
            ..REGISTER_PREFILL
        },
        Ending::Normalized,
        4,
    );
}

/// The value contracting two of the score's fragments at once, `m16n8k16` reading both as its
/// `A`: causally and past the attended keys, so the masked cells of a run weigh nothing.
#[test]
fn register_plane_attention_contracts_a_run_of_two_score_fragments() {
    run_registers::<half::f16>(REGISTER_PREFILL, Ending::Normalized, 2);
    run_registers::<half::f16>(
        Case {
            attended: 100,
            causal: true,
            ..REGISTER_PREFILL
        },
        Ending::Normalized,
        2,
    );
}

/// [`register_plane_attention_matches_the_reference`] with every block stepped as one no bias
/// touches, on the score where the units hold it: alone and in runs of two fragments.
#[test]
fn register_plane_attention_steps_unbiased_blocks() {
    let case = Case {
        unbiased: true,
        ..REGISTER_PREFILL
    };
    run_registers::<half::f16>(case, Ending::Normalized, 1);
    run_registers::<half::f16>(case, Ending::Normalized, 2);
}

/// Planes splitting the keys of the same queries: two, then four, each walking a share.
const SPLIT_KEYS: Case = Case {
    queries: 16,
    keys: 128,
    attended: 128,
    planes: 2,
    along: PlanesAlong::Keys,
    ..PREFILL
};

#[test]
fn plane_attention_split_keys_matches_the_reference() {
    run::<half::f16>(SPLIT_KEYS);
    run::<half::f16>(Case {
        planes: 4,
        ..SPLIT_KEYS
    });
}

/// [`plane_attention_split_keys_matches_the_reference`] on `16 × 16 × 16` fragments, the edge
/// NVIDIA and AMD devices offer: no other test compiles the planes' merge for them, so a barrier
/// it lost would show nowhere there. A device without that fragment skips it.
#[test]
fn plane_attention_split_keys_matches_the_reference_on_sixteen_wide_fragments() {
    run::<half::f16>(Case {
        edge: 16,
        queries: 32,
        keys: 256,
        attended: 256,
        ..SPLIT_KEYS
    });
}

/// A share past the attended keys walks nothing, and its plane still meets the others: every
/// slice it holds is masked, so it adds nothing to the merged sum.
#[test]
fn plane_attention_split_keys_reads_nothing_past_the_attended_keys() {
    run::<half::f16>(Case {
        attended: 40,
        planes: 4,
        ..SPLIT_KEYS
    });
}

/// Four planes splitting the keys merge states kept under a probability scale, two of them
/// past the attended keys and so fully masked.
#[test]
fn plane_attention_split_keys_under_a_probability_scale_matches_the_reference() {
    run::<half::f16>(Case {
        attended: 40,
        planes: 4,
        probability_scale_exponent: 15,
        ..SPLIT_KEYS
    });
}

#[test]
fn plane_attention_split_keys_masks_causally_from_the_bottom_right() {
    run::<half::f16>(Case {
        attended: 100,
        causal: true,
        ..SPLIT_KEYS
    });
}

/// What a sunk case's outputs and logsumexp are held to: [`check`]'s, `f16` operands and
/// probabilities through two contractions.
const SUNK_TOLERANCE: f64 = 2e-2;

/// A logit far below every score: the normalizer it gives is the one without it.
const SUNK_LOW: Sink = Sink::Around(-1e4);

/// A logit far above every score: it takes the whole softmax, every output zero.
const SUNK_HIGH: Sink = Sink::Around(1e4);

/// A logit near a full row's logsumexp, taking about half of its softmax: counted twice, or not at
/// all, it moves both checks past their tolerance.
const SUNK_AMONG: Sink = Sink::Around(5.);

#[test]
fn plane_attention_folds_a_valueless_logit_into_one_plane() {
    for sink in [SUNK_AMONG, SUNK_LOW, SUNK_HIGH] {
        run::<half::f16>(Case { sink, ..PREFILL });
    }
}

/// Planes splitting the keys merge first and fold each row's logit once into the merged state.
#[test]
fn plane_attention_folds_a_valueless_logit_once_across_planes() {
    for sink in [SUNK_AMONG, SUNK_HIGH] {
        run::<half::f16>(Case { sink, ..SPLIT_KEYS });
    }
}

/// The rows within the queries of a plane that runs past them fold their logits.
#[test]
fn plane_attention_folds_a_valueless_logit_into_rows_short_of_a_plane() {
    run::<half::f16>(Case {
        queries: 24,
        sink: SUNK_AMONG,
        ..PREFILL
    });
}

/// A row that sees no key, its every cell masked causally, gives zero and its logit as its
/// logsumexp; on planes splitting the keys, one plane's share past the attended keys too.
#[test]
fn plane_attention_folds_a_valueless_logit_into_a_row_that_saw_no_key() {
    run::<half::f16>(Case {
        attended: 20,
        causal: true,
        sink: SUNK_AMONG,
        ..PREFILL
    });
    run::<half::f16>(Case {
        attended: 8,
        causal: true,
        planes: 4,
        sink: SUNK_AMONG,
        ..SPLIT_KEYS
    });
}

/// A state kept under a probability scale folds its logit as a plain one does: the kept max and
/// sum stand for the same total, one plane alone and planes merged.
#[test]
fn plane_attention_folds_a_valueless_logit_under_a_probability_scale() {
    for sink in [SUNK_AMONG, SUNK_HIGH] {
        run::<half::f16>(Case {
            sink,
            probability_scale_exponent: 15,
            ..PREFILL
        });
        run::<half::f16>(Case {
            sink,
            probability_scale_exponent: 15,
            ..SPLIT_KEYS
        });
    }
}

/// A state kept under a probability scale on a manual-mma grid folds its logit as a plain one does.
#[test]
fn register_plane_attention_folds_a_valueless_logit_under_a_probability_scale() {
    for sink in [SUNK_AMONG, SUNK_HIGH] {
        run_registers::<half::f16>(
            Case {
                sink,
                probability_scale_exponent: 15,
                ..REGISTER_PREFILL
            },
            Ending::Normalized,
            1,
        );
    }
}

/// Each unit of a manual-mma grid folds in the logits of the rows it holds cells of.
#[test]
fn register_plane_attention_folds_a_valueless_logit_into_its_held_rows() {
    for sink in [SUNK_AMONG, SUNK_HIGH] {
        run_registers::<half::f16>(
            Case {
                sink,
                ..REGISTER_PREFILL
            },
            Ending::Normalized,
            1,
        );
    }
}

/// A manual-mma grid's row that sees no key, its every cell masked causally, gives zero and its
/// logit as its logsumexp.
#[test]
fn register_plane_attention_folds_a_valueless_logit_into_a_row_that_saw_no_key() {
    run_registers::<half::f16>(
        Case {
            attended: 40,
            causal: true,
            sink: SUNK_AMONG,
            ..REGISTER_PREFILL
        },
        Ending::Normalized,
        1,
    );
}

const UNIT: UnitCase = UnitCase {
    queries: 24,
    keys: 40,
    attended: 40,
    head: 16,
    value: 8,
    rows: 2,
    units: 4,
    block: 4,
    causal: false,
    ending: Ending::Normalized,
};

#[test]
fn unit_attention_matches_the_reference() {
    run_units::<f32>(UNIT);
}

#[test]
fn unit_attention_reads_nothing_past_the_attended_keys() {
    run_units::<f32>(UnitCase {
        attended: 27,
        ..UNIT
    });
}

#[test]
fn unit_attention_masks_causally_from_the_bottom_right() {
    run_units::<f32>(UnitCase {
        attended: 30,
        causal: true,
        ..UNIT
    });
}

#[test]
fn unit_attention_in_f16() {
    run_units::<half::f16>(UNIT);
}

/// The state read off as it stands, its sum left undivided: past the attended keys and
/// causally, so a masked cell weighs nothing in either.
#[test]
fn unit_attention_hands_its_undivided_state() {
    run_units::<f32>(UnitCase {
        attended: 30,
        causal: true,
        ending: Ending::Undivided,
        ..UNIT
    });
}

/// A plane stating only its tile, `16 × 16` keys a block by the whole head and value dims: the
/// tile cuts its score into `8 × 8` cells held in registers, walks the head dim, and the value
/// reads runs of the score's cells, walking the keys. Causally and past the attended keys too.
#[test]
fn a_plane_stating_its_tile_holds_a_score_the_tile_cuts() {
    let case = Case {
        queries: 32,
        keys: 64,
        attended: 64,
        head: 16,
        value: 16,
        edge: 0,
        rows: 2,
        block: 2,
        planes: 2,
        along: PlanesAlong::Queries,
        causal: false,
        unbiased: false,
        over_run: false,
        rescaled: false,
        probability_scale_exponent: 0,
        held: false,
        sink: Sink::Absent,
    };
    run_cut::<half::f16>(case);
    run_cut::<half::f16>(Case {
        attended: 50,
        causal: true,
        ..case
    });
}

/// One output fragment reads a block of 64 scores in runs of two m16n8 accumulators.
#[test]
fn single_value_fragment_steps_over_held_scores() {
    run_registers::<half::f16>(
        Case {
            rows: 1,
            block: 8,
            value: 8,
            held: true,
            ..REGISTER_PREFILL
        },
        Ending::Normalized,
        2,
    );
}
