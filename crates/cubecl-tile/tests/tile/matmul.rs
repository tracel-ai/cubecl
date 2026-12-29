//! Matmul as a client of the dimension-agnostic tile DSL engine: every kernel here writes its own
//! walk, allocates its own stages and opens its own accumulator, one kernel per shape the tests
//! drive.
#![allow(non_snake_case)]

use crate::support::{
    HostData, HostDataType, TestInput, TileInput, ValidationResult, assert_equals_approx,
    skip_unless_plane_holds,
};
use cubecl::{ir::ElemType, prelude::*, std::tensor::TensorHandle, zspace::shape};
use cubecl_tile::stage::Pipelining;

use cubecl_tile::launch::Grid;
use cubecl_tile::space::CubeOrder;
use cubecl_tile::stage::{FragmentLoads, RowChunks, StagedOperands};
use cubecl_tile::*;

use half::f16;

use super::references;
use super::{Form, implied, uncut};

/// Skip guard for the tensor-core tests in this file, which all hardcode `8x8x8` `f32` fragments
/// (the native Metal simdgroup shape). Drivers accept only the exact fragment shapes they
/// advertise, so *some* config is not enough; returns `false` (after enforcing a skip) if absent.
pub(crate) fn require_cmma_8x8x8_f32(client: &Client) -> bool {
    let f32_ty = f32::elem_type_native();
    require_cmma_8x8x8(client, f32_ty, f32_ty)
}

/// Whether the device runs an 8x8x8 cmma fragment over `operands`, summing in `sum`; a skip where
/// it does not.
pub(crate) fn require_cmma_8x8x8(client: &Client, operands: ElemType, sum: ElemType) -> bool {
    let supported = client.properties().features.matmul.cmma.iter().any(|cfg| {
        cfg.a_type == operands
            && cfg.b_type == operands
            && cfg.cd_type == sum
            && cfg.m == 8
            && cfg.n == 8
            && cfg.k == 8
    });
    if !supported {
        ValidationResult::Skipped(format!(
            "device has no 8x8x8 cmma (tensor-core) fragment over {operands:?} summing in {sum:?}"
        ))
        .enforce();
    }
    supported
}

// Matmul's dimensions: the labels this client gives the engine's opaque `Dimension`. `B`
// is the leading batch dimension; `M`/`N`/`K` are the matrix dimensions.
const M: Dimension = Dimension(0);
const N: Dimension = Dimension(1);
const K: Dimension = Dimension(2);
const B: Dimension = Dimension(3);

// A broadcast batch carried as two independent dimensions: `lhs` spans `B0`, `rhs` spans
// `B1`, the output spans both. Each operand simply omits the dimension it broadcasts.
const B0: Dimension = Dimension(4);
const B1: Dimension = Dimension(5);

// A second contracted dimension, so a contraction that is otherwise a plain matmul takes the N-D
// nest.
const K2: Dimension = Dimension(6);

/// The software instruction most tests contract through: a 16-cell budget, no edge split, no
/// unit fan-out.
const SOFTWARE_MATMUL: SoftwareMatmul = SoftwareMatmul::with_register_budget(16);

/// The kernel-side level of one cube naming nothing: the whole space is its box.
fn one_cube() -> Level {
    Levels::leaf(&[]).cubes(&[]).level()
}

/// The edge of the innermost level naming `dimension`: the tile the inputs are laid out in.
fn leaf_edge(levels: &[Level], dimension: Dimension) -> usize {
    levels
        .iter()
        .rev()
        .find_map(|level| level.tile(dimension))
        .unwrap_or_else(|| panic!("leaf_edge: no level names {dimension:?}"))
}

/// The walk between a worker level and the steps under it, where a tiling states one: the
/// worker's run of boxes. Two levels have none; three have it in the middle.
fn runs_and_steps(launcher: &Launcher) -> (Option<Level>, Level) {
    match launcher.partitioning().levels().len() {
        2 => (None, launcher.partitioning().level(1)),
        3 => (
            Some(launcher.partitioning().level(1)),
            launcher.partitioning().level(2),
        ),
        depth => panic!("runs_and_steps: no kernel walks {depth} levels"),
    }
}

/// `A·B` off row-major `arange` operands: `lhs(i, p) = i·k + p`, `rhs(p, j) = p·n + j`.
fn arange_matmul_reference(m: usize, n: usize, k: usize) -> Vec<f32> {
    (0..m * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            (0..k).map(|p| ((i * k + p) * (p * n + j)) as f32).sum()
        })
        .collect()
}

/// `c == a·b` for the two `arange` operands most tests share.
fn assert_matmul_arange(client: &Client, handle: TensorHandle, m: usize, n: usize, k: usize) {
    let output = HostData::from_tensor_handle(client, handle, HostDataType::F32);
    let (_, expected) = TestInput::builder(client.clone(), shape![m, n])
        .custom(arange_matmul_reference(m, n, k))
        .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

// ---- the kernels ------------------------------------------------------------------

/// `c = a · b` with every operand read where it lies: `outer`'s workers each take their box of
/// it (through `runs` of boxes where the tiling states that level) and the leaf runs the software
/// instruction under `config` on each `inner` region, summing under `semiring` from its identity.
#[cube(launch)]
fn matmul_in_place<E: Numeric>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] outer: Level,
    #[comptime] runs: Option<Level>,
    #[comptime] inner: Level,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
    #[define(E)] _dtype: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    for outer in space.over(&outer) {
        match runs.clone() {
            Some(runs) => {
                for run in outer.over(&runs) {
                    contract_in_place::<E>(&a, &b, &c, &run, inner.clone(), config, semiring);
                }
            }
            None => contract_in_place::<E>(&a, &b, &c, &outer, inner.clone(), config, semiring),
        }
    }
}

/// One worker's box of `c = a · b`: every window of `c` initialized once, then each region of
/// `inner` contracted where the operands lie.
#[cube]
fn contract_in_place<E: Numeric>(
    a: &Tile,
    b: &Tile,
    c: &Tile,
    owned: &Region,
    #[comptime] inner: Level,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) {
    // This instance's windows of `c`, each initialized once: the level projected onto `c`'s
    // own dimensions walks nothing it does not span.
    let c_o = c.at(owned);
    for region in c_o.over(&inner) {
        let mut c_w = c_o.at(&region);
        c_w.init::<E>(Monoid::identity::<E>(semiring.add()));
    }
    for region in owned.over(&inner) {
        let mut c_r = c.at(&region).accumulating(config, semiring);
        c_r.mma(&a.at(&region), &b.at(&region));
    }
}

/// `c = a · b`, each cube's box of it, through `runs` of boxes where the tiling states that
/// level: both operands staged in shared memory per region of the walk under the cube, `depth`
/// regions in flight through the stages.
#[cube(launch)]
fn matmul_smem_ring(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] cubes: Level,
    #[comptime] runs: Option<Level>,
    #[comptime] steps: Level,
    #[comptime] depth: usize,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    for cube in space.over(&cubes) {
        match runs.clone() {
            Some(runs) => {
                for run in cube.over(&runs) {
                    contract_staged(&a, &b, &c, &run, steps.clone(), depth);
                }
            }
            None => contract_staged(&a, &b, &c, &cube, steps.clone(), depth),
        }
    }
}

/// One cube's box of `c = a · b`, zeroed once, then contracted through stages staging each
/// region of `steps`.
#[cube]
fn contract_staged(
    a: &Tile,
    b: &Tile,
    c: &Tile,
    owned: &Region,
    #[comptime] steps: Level,
    #[comptime] depth: usize,
) {
    let a = a.at(owned);
    let b = b.at(owned);
    let c = c.at(owned);
    for region in c.over(&steps) {
        let mut c_w = c.at(&region);
        c_w.zero();
    }
    let walk = owned.over(&steps);
    let mut stages = Stages::smem(
        &walk,
        &a,
        &b,
        StageStorage::STRIDED,
        comptime!(crate::support::in_flight(depth)),
        None,
    );
    stages.walk(walk, |slot, region| {
        let mut c_r = c
            .at(region)
            .accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
        slot.consume(|a_s, b_s| {
            c_r.mma(a_s, b_s);
        });
    });
}

/// [`matmul_smem_ring`] with `depth` stages in flight, its waiting stages where the Lowering puts
/// them.
#[cube(launch)]
fn matmul_smem_ring_scheduled(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] cubes: Level,
    #[comptime] steps: Level,
    #[comptime] depth: usize,
    #[comptime] unrolled: bool,
    #[comptime] streamed: bool,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    for cube in space.over(&cubes) {
        let a = a.at(&cube);
        let b = b.at(&cube);
        let c = c.at(&cube);
        for region in c.over(&steps) {
            let mut c_w = c.at(&region);
            c_w.zero();
        }
        let walk = match unrolled {
            true => cube.over(&steps).unrolled(),
            false => cube.over(&steps),
        };
        let mut stages = Stages::smem(
            &walk,
            &a,
            &b,
            StageStorage::STRIDED,
            comptime!(crate::support::in_flight(depth)),
            None,
        );
        // A fallback to the slots would pass these tests too, so say where the stages wait: the
        // units hold every stage behind the one contracted in registers, but where a walk of one
        // region holds its operands fixed, which the slots fill once.
        let ring = stages.ring();
        comptime!(assert_eq!(
            ring.held,
            streamed && depth >= 2,
            "where a pair the units fill waits with {depth} stages in flight"
        ));
        stages.walk(walk, |slot, region| {
            let c_r = c.at(region);
            slot.consume(|a_s, b_s| {
                contract_on_the_last_unit(&c_r, a_s, b_s);
            });
        });
    }
}

/// `c += a · b` on the cube's last unit alone, the rest having only filled the slot: the
/// contraction adds into `c` where it lies, so one unit makes it, and the last so that most of the
/// units that wrote the slot sit in other planes, where only a barrier orders their writes before
/// this read.
#[cube]
fn contract_on_the_last_unit(c: &Tile, a: &Tile, b: &Tile) {
    if UNIT_POS == CUBE_DIM - 1 {
        let mut c = c.clone().accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
        c.mma(a, b);
    }
}

/// `c += a · b`: [`matmul_smem_ring`] adding onto what `c` holds, for the caller that owns the
/// init.
#[cube(launch)]
fn matmul_smem_ring_accumulate(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    #[comptime] depth: usize,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    let walk = space.over(&level);
    let mut stages = Stages::smem(
        &walk,
        &a,
        &b,
        StageStorage::STRIDED,
        comptime!(crate::support::in_flight(depth)),
        None,
    );
    stages.walk(walk, |slot, region| {
        let mut c_r = c
            .at(region)
            .accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
        slot.consume(|a_s, b_s| {
            c_r.mma(a_s, b_s);
        });
    });
}

/// `c = a · b` with the operands `staged` names staged, the other read where it lies, `depth`
/// regions in flight.
#[cube(launch)]
fn matmul_smem_ring_staging(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    #[comptime] staged: StagedOperands,
    #[comptime] depth: usize,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let mut c = c.tile_mut(&space);
    c.zero();
    let walk = space.over(&level);
    let mut stages = Stages::smem_staging(
        &walk,
        &a,
        &b,
        staged,
        StageStorage::STRIDED,
        comptime!(crate::support::in_flight(depth)),
        None,
    );
    stages.walk(walk, |slot, region| {
        let mut c_r = c
            .at(region)
            .accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
        slot.consume(|a_r, b_r| {
            c_r.mma(a_r, b_r);
        });
    });
}

/// `c = a · b` with the scalar rhs staged into `width`-wide shared-memory lines: the stage pads
/// its innermost dimension out to whole lines an unvectorized global read could not give.
#[cube(launch)]
fn matmul_padded_rhs_stage(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    #[comptime] width: usize,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    // This instance's windows of `c`, each initialized once: the level projected
    // onto `c`'s own dimensions walks nothing it does not span.
    for region in c.over(&level) {
        let mut c_w = c.at(&region);
        c_w.zero();
    }
    let walk = space.over(&level);
    let mut stages = Stages::smem_single_at(
        &walk,
        &b,
        StageStorage::STRIDED,
        comptime!(Some(width)),
        Pipelining::SINGLE,
        None,
    );
    stages.walk(walk, |slot, region| {
        let mut c_r = c
            .at(region)
            .accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
        let a_r = a.at(region);
        slot.consume(|b_s| {
            c_r.mma(&a_r, b_s);
        });
    });
}

/// [`matmul_padded_rhs_stage`]'s lhs twin, the padded stage one level down: the outer level reads
/// the lhs where it lies, the inner one stages it `width` wide.
#[cube(launch)]
fn matmul_padded_lhs_stage_two_levels(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] outer: Level,
    #[comptime] inner: Level,
    #[comptime] width: usize,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    // This instance's windows of `c`, each initialized once: the level projected
    // onto `c`'s own dimensions walks nothing it does not span.
    for region in c.over(&outer) {
        let mut c_w = c.at(&region);
        c_w.zero();
    }
    for outer in space.over(&outer) {
        let c_o = c.at(&outer);
        let a_o = a.at(&outer);
        let b_o = b.at(&outer);
        let walk = outer.over(&inner);
        let mut stages = Stages::smem_single_at(
            &walk,
            &a_o,
            StageStorage::STRIDED,
            comptime!(Some(width)),
            Pipelining::SINGLE,
            None,
        );
        stages.walk(walk, |slot, region| {
            let mut c_r = c_o
                .at(region)
                .accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
            let b_r = b_o.at(region);
            slot.consume(|a_s| {
                c_r.mma(a_s, &b_r);
            });
        });
    }
}

/// Two levels: the outer stages both operands (laid out as `storage`, `depth` regions in flight),
/// the inner walks the stage's final tiles where they lie.
#[cube(launch)]
fn matmul_two_levels_smem_then_in_place(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] outer: Level,
    #[comptime] inner: Level,
    #[comptime] storage: StageStorage,
    #[comptime] depth: usize,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let mut c = c.tile_mut(&space);
    c.zero();
    let walk = space.over(&outer);
    let mut stages = Stages::smem(
        &walk,
        &a,
        &b,
        storage,
        comptime!(crate::support::in_flight(depth)),
        None,
    );
    stages.walk(walk, |slot, region| {
        let c_o = c.at(region);
        slot.consume(|a_s, b_s| {
            for cell in region.over(&inner) {
                let mut c_r = c_o
                    .at(&cell)
                    .accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
                c_r.mma(&a_s.at(&cell), &b_s.at(&cell));
            }
        });
    });
}

/// Two levels, both staging: the inner stages restages each final tile out of the outer stage.
#[cube(launch)]
fn matmul_two_levels_smem_then_smem(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] outer: Level,
    #[comptime] inner: Level,
    #[comptime] storage: StageStorage,
    #[comptime] depth_outer: usize,
    #[comptime] depth_inner: usize,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    // This instance's windows of `c`, each initialized once: the level projected
    // onto `c`'s own dimensions walks nothing it does not span.
    for region in c.over(&outer) {
        let mut c_w = c.at(&region);
        c_w.zero();
    }
    let walk = space.over(&outer);
    let mut stages = Stages::smem(
        &walk,
        &a,
        &b,
        storage.clone(),
        comptime!(crate::support::in_flight(depth_outer)),
        None,
    );
    stages.walk(walk, |slot, region| {
        let c_o = c.at(region);
        slot.consume(|a_s, b_s| {
            let cells = region.over(&inner);
            let mut inner_ring = Stages::smem(
                &cells,
                a_s,
                b_s,
                storage.clone(),
                comptime!(crate::support::in_flight(depth_inner)),
                None,
            );
            inner_ring.walk(cells, |slot, cell| {
                let mut c_r = c_o
                    .at(cell)
                    .accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
                slot.consume(|a_i, b_i| {
                    c_r.mma(a_i, b_i);
                });
            });
        });
    });
}

/// `c = a · b` through a register block promoted out of memory: opened over the one level,
/// seeded with the semiring's identity, every region's contraction summed into it, cast back down
/// on drain.
#[cube(launch)]
fn promoted_matmul_in_place<EA: Numeric>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
    #[define(EA)] _acc_dtype: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    let acc = c.register_accumulator::<EA>(&a, &b, config, semiring);
    for region in space.over(&level) {
        let mut acc_r = acc.at(&region);
        acc_r.mma(&a.at(&region), &b.at(&region));
    }
    acc.drained_into(&c);
}

/// [`promoted_matmul_in_place`] over the two-level cube/plane nest a real staged matmul composes:
/// the block is opened per plane region and contracted along the inner K walk.
#[cube(launch)]
fn promoted_matmul_two_levels_in_place<EA: Numeric>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] config: SoftwareMatmul,
    #[define(EA)] _acc_dtype: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    for cube in space {
        for plane in cube {
            let c_p = c.at(&plane);
            let a_p = a.at(&plane);
            let b_p = b.at(&plane);
            let acc = c_p.register_accumulator::<EA>(&a_p, &b_p, config, Semiring::SumProd);
            for step in plane {
                let mut acc_s = acc.at(&step);
                acc_s.mma(&a_p.at(&step), &b_p.at(&step));
            }
            acc.drained_into(&c_p);
        }
    }
}

/// A register block opened above two levels, the inner one staging both operands and *cutting*
/// the block: each inner region selects its own fragment of the partition, so that walk unrolls
/// and hands every region comptime coordinates.
#[cube(launch)]
fn block_matmul_two_levels_smem_below<E: Numeric>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] outer: Level,
    #[comptime] inner: Level,
    #[define(E)] _dtype: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    let acc = c.register_accumulator::<E>(&a, &b, comptime!(SOFTWARE_MATMUL), Semiring::SumProd);
    for outer in space.over(&outer) {
        let acc_o = acc.at(&outer);
        let a_o = a.at(&outer);
        let b_o = b.at(&outer);
        let walk = outer.over(&inner).unrolled();
        let mut stages = Stages::smem(
            &walk,
            &a_o,
            &b_o,
            StageStorage::STRIDED,
            Pipelining::SINGLE,
            None,
        );
        stages.walk(walk, |slot, cell| {
            let mut acc_r = acc_o.at(cell);
            slot.consume(|a_s, b_s| {
                acc_r.mma(a_s, b_s);
            });
        });
    }
    acc.drained_into(&c);
}

// ---- the tensor-core kernels ------------------------------------------------------

/// `c = a · b` through tensor cores over a K walk: the accumulator fragment opened before the
/// walk, both operands staged per region (laid out as `storage`, `depth` in flight), the drain to
/// global memory the epilogue.
#[cube(launch)]
fn cmma_matmul_k_walk<E: Numeric>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    #[comptime] storage: StageStorage,
    #[comptime] depth: usize,
    #[define(E)] _dtype: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    let acc = c.accumulator::<E>(&a, &b, Semiring::SumProd);
    let walk = space.over(&level);
    let mut stages = Stages::smem(
        &walk,
        &a,
        &b,
        storage,
        comptime!(crate::support::in_flight(depth)),
        None,
    );
    stages.walk(walk, |slot, region| {
        let mut acc_r = acc.at(region);
        slot.consume(|a_s, b_s| {
            acc_r.mma(a_s, b_s);
        });
    });
    acc.drained_into(&c);
}

/// The multi-plane cmma stage: the outer K walk fills a shared stage cooperatively (`depth` in
/// flight), the inner level hands each plane its own fragment of the stage, resident across
/// every K step.
#[cube(launch)]
fn cmma_matmul_two_levels_planes<E: Numeric>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] outer: Level,
    #[comptime] inner: Level,
    #[comptime] depth: usize,
    #[define(E)] _dtype: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    let acc = c.accumulator::<E>(&a, &b, Semiring::SumProd);
    let walk = space.over(&outer);
    let mut stages = Stages::smem(
        &walk,
        &a,
        &b,
        comptime!(StageStorage::Tiled {
            block: Partitioning::new(
                Space::merge(&[&a.space(), &b.space()]),
                vec![outer.clone(), inner.clone()]
            )
            .leaf()
            .extents()
            .collect(),
            chunks: RowChunks::InOrder,
            order: StageOrder::AsSource,
        }),
        comptime!(crate::support::in_flight(depth)),
        None,
    );
    stages.walk(walk, |slot, region| {
        let acc_o = acc.at(region);
        slot.consume(|a_s, b_s| {
            for region in region.over(&inner) {
                let mut acc_p = acc_o.at(&region);
                acc_p.mma(&a_s.at(&region), &b_s.at(&region));
            }
        });
    });
    acc.drained_into(&c);
}

/// The multi-fragment partition: each plane owns a grid of fragments, resident across the outer
/// K walk; the innermost level selects one per region, reloading the operand fragments per
/// execute out of the stage.
#[cube(launch)]
fn cmma_matmul_three_levels_planes_fragments<E: Numeric>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] stage: Level,
    #[comptime] plane: Level,
    #[comptime] fragment: Level,
    #[comptime] depth: usize,
    #[define(E)] _dtype: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    let acc = c.accumulator::<E>(&a, &b, Semiring::SumProd);
    let walk = space.over(&stage);
    let mut stages = Stages::smem(
        &walk,
        &a,
        &b,
        comptime!(StageStorage::Tiled {
            block: Partitioning::new(
                Space::merge(&[&a.space(), &b.space()]),
                vec![stage.clone(), plane.clone(), fragment.clone()]
            )
            .leaf()
            .extents()
            .collect(),
            chunks: RowChunks::InOrder,
            order: StageOrder::AsSource,
        }),
        comptime!(crate::support::in_flight(depth)),
        None,
    );
    stages.walk(walk, |slot, region| {
        let acc_o = acc.at(region);
        slot.consume(|a_s, b_s| {
            for region in region.over(&plane) {
                let acc_p = acc_o.at(&region);
                let a_p = a_s.at(&region);
                let b_p = b_s.at(&region);
                for frag in region.over(&fragment).unrolled() {
                    let mut acc_f = acc_p.at(&frag);
                    acc_f.mma(&a_p.at(&frag), &b_p.at(&frag));
                }
            }
        });
    });
    acc.drained_into(&c);
}

/// [`cmma_matmul_three_levels_planes_fragments`] contracting each plane's whole partition in one
/// call: the grid walks its fragment level itself.
#[cube(launch)]
fn cmma_matmul_partition_in_one_call<E: Numeric>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] stage: Level,
    #[comptime] plane: Level,
    #[comptime] fragment: Level,
    #[comptime] depth: usize,
    #[comptime] fragments: FragmentLoads,
    #[define(E)] _dtype: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    let acc = c.accumulator::<E>(&a, &b, Semiring::SumProd);
    let walk = space.over(&stage);
    let mut stages = Stages::smem(
        &walk,
        &a,
        &b,
        comptime!(StageStorage::Tiled {
            block: Partitioning::new(
                Space::merge(&[&a.space(), &b.space()]),
                vec![stage.clone(), plane.clone(), fragment.clone()]
            )
            .leaf()
            .extents()
            .collect(),
            chunks: RowChunks::InOrder,
            order: StageOrder::AsSource,
        }),
        comptime!(crate::support::in_flight(depth)),
        None,
    );
    stages.walk(walk, |slot, region| {
        let acc_o = acc.at(region);
        slot.consume(|a_s, b_s| {
            for region in region.over(&plane) {
                let mut acc_p = acc_o.at(&region);
                acc_p.mma_loading(&a_s.at(&region), &b_s.at(&region), fragments);
            }
        });
    });
    acc.drained_into(&c);
}

/// A register budget as a level structure: a staged K walk (`depth` in flight), the plane
/// split, a windowing-only step walk, an N walk loading one B fragment per step beside the A
/// column loaded once above, and an M-only fragment walk; both fragment walks unroll (they select).
#[cube(launch)]
fn cmma_matmul_five_levels<E: Numeric>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] stage: Level,
    #[comptime] plane: Level,
    #[comptime] step: Level,
    #[comptime] col: Level,
    #[comptime] row: Level,
    #[comptime] depth: usize,
    #[define(E)] _dtype: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    let acc = c.accumulator::<E>(&a, &b, Semiring::SumProd);
    let walk = space.over(&stage);
    let mut stages = Stages::smem(
        &walk,
        &a,
        &b,
        comptime!(StageStorage::Tiled {
            block: Partitioning::new(
                Space::merge(&[&a.space(), &b.space()]),
                vec![
                    stage.clone(),
                    plane.clone(),
                    step.clone(),
                    col.clone(),
                    row.clone()
                ]
            )
            .leaf()
            .extents()
            .collect(),
            chunks: RowChunks::InOrder,
            order: StageOrder::AsSource,
        }),
        comptime!(crate::support::in_flight(depth)),
        None,
    );
    stages.walk(walk, |slot, region| {
        let acc_o = acc.at(region);
        slot.consume(|a_s, b_s| {
            for region in region.over(&plane) {
                let acc_p = acc_o.at(&region);
                let a_p = a_s.at(&region);
                let b_p = b_s.at(&region);
                for step in region.over(&step) {
                    let acc_k = acc_p.at(&step);
                    let a_k = a_p.at(&step);
                    let b_k = b_p.at(&step);
                    for col in step.over(&col).unrolled() {
                        let mut acc_n = acc_k.at(&col);
                        acc_n.mma(&a_k.at(&col), &b_k.at(&col));
                    }
                }
            }
        });
    });
    acc.drained_into(&c);
}

// ---- quantized operands through the register leaf --------------------------------

// ---- one level, both operands staged ---------------------------------------------

#[test]
fn matmul_sequential_single_cube() {
    check_matmul(
        8,
        8,
        8,
        Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
            .walk_every(&[M, N, K])
            .cubes(&[]),
        1,
    );
}

#[test]
fn matmul_one_tile_per_cube() {
    check_matmul(
        8,
        8,
        8,
        Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
            .walk_every(&[K])
            .cubes(&[M, N]),
        1,
    );
}

/// Cubes distributed their boxes in a swizzled order whose strips the grid does not divide: a 3x5
/// grid in strips of 2 and of 4 along either dimension, the last strip narrower than the rest. Each
/// box must still go to exactly one cube: one distributed twice doubles its product, one
/// distributed to no cube keeps the poison `c` came in with.
#[test]
fn matmul_ragged_swizzle_distributes_every_box_once() {
    for order in [
        CubeOrder::SwizzleRow(2),
        CubeOrder::SwizzleCol(2),
        CubeOrder::SwizzleRow(4),
        CubeOrder::SwizzleCol(4),
    ] {
        check_matmul(
            12,
            20,
            8,
            Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
                .walk_every(&[K])
                .cubes(&[M, N])
                .ordered(order),
            1,
        );
    }
}

/// The kernel owns the init: `c` comes out as `a·b`, whatever it held going in.
///
/// The whole contraction lands at the leaf here, so a single region writes each cell; the poison
/// the harness filled `c` with must be gone all the same.
#[test]
fn matmul_whole_k_at_the_leaf() {
    check_matmul(
        8,
        8,
        4,
        Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
            .walk_every(&[M, N, K])
            .cubes(&[]),
        1,
    );
}

#[test]
fn matmul_contiguous_m_across_cubes() {
    check_matmul(
        16,
        8,
        8,
        Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
            .walk_every(&[N, K])
            .walk(&[(M, 2)])
            .cubes(&[M]),
        1,
    );
}

#[test]
fn matmul_interleaved_m_across_cubes() {
    check_matmul(
        16,
        8,
        8,
        Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
            .walk_every(&[N, K])
            .cubes(&[M])
            .across(M, 2)
            .interleaved(M),
        1,
    );
}

/// A count the tile grid does not divide: four tiles across three cubes are runs of two, two
/// and nothing; distributed three each they are a run of three and a run of one; in turns they are
/// two, one and one. Every tile is visited once either way, none twice.
#[test]
fn matmul_m_across_cubes_that_do_not_divide() {
    check_matmul(
        16,
        8,
        8,
        Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
            .walk_every(&[N, K])
            .cubes(&[M])
            .across(M, 3),
        1,
    );
}

#[test]
fn matmul_m_three_each_across_cubes_leaves_a_short_run() {
    // The second cube's run goes two tiles past the space: a layout the launcher does not bind yet.
    // Nothing masks those tiles, so the buffers hold them too, 24 rows for the 16 of the space.
    check_matmul_bound(
        16,
        24,
        8,
        8,
        Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
            .walk_every(&[N, K])
            .walk(&[(M, 3)])
            .cubes(&[M]),
        1,
        Binding::Stated,
    );
}

#[test]
fn matmul_m_in_turns_across_cubes_that_do_not_divide() {
    check_matmul(
        16,
        8,
        8,
        Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
            .walk_every(&[N, K])
            .cubes(&[M])
            .across(M, 3)
            .interleaved(M),
        1,
    );
}

#[test]
fn matmul_double_buffered() {
    check_matmul(
        8,
        8,
        8,
        Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
            .walk_every(&[M, N, K])
            .cubes(&[]),
        2,
    );
}

/// `c == a·b` for tiled `arange` operands.
fn assert_tiled_matmul(
    client: &Client,
    handle: TensorHandle,
    m: usize,
    n: usize,
    k: usize,
    tile_edge: usize,
) {
    let output = HostData::from_tensor_handle(client, handle, HostDataType::F32);
    let expected = references::tiled_matmul(m, n, k, tile_edge);
    let (_, expected) = TestInput::builder(
        client.clone(),
        shape![m / tile_edge, n / tile_edge, tile_edge, tile_edge],
    )
    .custom(expected)
    .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

/// How a test binds an input stored in tiles of the leaf.
#[derive(Clone, Copy)]
enum Binding {
    /// Through the launch, which derives the operand's spec.
    Launch,
    /// By the input's own statement: its stored tiles read through one projection, unchecked,
    /// the launch's units stated on it. For the two layouts the launcher refuses although this
    /// reads them in bounds: a run of tiles that goes past the space, over a buffer that holds it
    /// whole (the launcher masks the dimension, and nothing is masked inside a storage tile), and
    /// lines narrower than a stored tile. Bind those through the launch once the launcher reads
    /// them.
    Stated,
}

impl Binding {
    /// `input`, stored in tiles once, as an operand of `launcher` bound `width` wide.
    fn arg(self, input: &TileInput, launcher: &Launcher, width: usize) -> TileTensorLaunch {
        match self {
            Binding::Launch => input.arg(launcher, width),
            Binding::Stated => {
                let space = input.space();
                let dimensions: Vec<Dimension> =
                    (0..space.rank()).map(|i| space.dimension_at(i)).collect();
                let pieces: Vec<(Dimension, usize)> = [0, 1]
                    .into_iter()
                    .flat_map(|piece| dimensions.iter().map(move |&d| (d, piece)))
                    .collect();
                let spec = TileSpec::new(Projection::tiled(&dimensions, &pieces))
                    .cube_units(launcher.cube_dim().num_elems() as usize);
                TileTensorLaunch::new(input.tensor_arg(1), input.handle().dtype, width, spec)
            }
        }
    }
}

/// Drives [`matmul_smem_ring_scheduled`] for `C = A @ B` over `tiling`, whose last level is the
/// walk it stages, `depth` regions in flight, on a cube of `units` units reading
/// every operand in lines `width` wide, bound as `binding` says.
#[allow(clippy::too_many_arguments)]
fn check_matmul_scheduled(
    m: usize,
    n: usize,
    k: usize,
    tiling: Levels,
    depth: usize,
    units: u32,
    width: usize,
    unrolled: bool,
    binding: Binding,
) {
    let client = cubecl::test_device().client();
    let levels = tiling.build();
    let tile_edge = leaf_edge(&levels, M);
    let streamed = k > leaf_edge(&levels, K);
    let space = Space::new(&[(M, m), (N, n), (K, k)]);
    let partitioning = Partitioning::new(space.clone(), levels);
    let grid = Grid::Stated {
        cube_count: partitioning.cube_count(),
        cube_dim: CubeDim::new_1d(units),
    };
    let launcher = Launcher::new(&client, partitioning, &space, grid).unwrap();
    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .tile(&[tile_edge, tile_edge])
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .tile(&[tile_edge, tile_edge])
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .tile(&[tile_edge, tile_edge])
        .uniform(7, -100.0, 100.0);
    // Either binding states the cube's units on each operand: a stage fetched into registers
    // distributes its lines over them at expansion.
    let bound = |input: &TileInput| binding.arg(input, &launcher, width);
    matmul_smem_ring_scheduled::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        bound(&a),
        bound(&b),
        bound(&c),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        launcher.partitioning().level(1),
        depth,
        unrolled,
        streamed,
    );
    assert_tiled_matmul(&client, c.handle(), m, n, k, tile_edge);
}

/// One stage in flight, and two and three held in registers, over a `K` walk of four regions a
/// cube and of one: the last region prefetches nothing, and a
/// walk of one region is its prologue alone. Read in scalars and in lines four wide, on one unit,
/// on a few units of one plane, and on a cube of 70 units over stages of 256 elements, whose lines
/// they do not divide: every unit fills its share and the last one contracts, so a missing or
/// misplaced barrier lets it read what units of other planes have not written, or overwrite what
/// it has not read. A case whose cube the device cannot hold is not run: a CPU runtime's cube
/// holds as many units as the host has cores, and a small CI runner has four.
#[test]
fn a_register_staged_ring_matches_a_slot_ahead_ring() {
    // A leaf `edge` wide on every dimension, walked along `K`.
    let tiling = |edge: usize| {
        Levels::leaf(&[(M, edge), (N, edge), (K, edge)])
            .walk_every(&[K])
            .cubes(&[M, N])
    };
    // (units, width, problem edge, leaf edge, the `K`s, binding): lines four wide in tiles
    // sixteen wide are a layout the launcher does not bind yet.
    let cases = [
        (1u32, 1, 8, 4, [16, 4], Binding::Launch),
        (3, 1, 8, 4, [16, 4], Binding::Launch),
        (1, 4, 8, 4, [16, 4], Binding::Launch),
        (70, 1, 32, 16, [64, 16], Binding::Launch),
        (70, 4, 32, 16, [64, 16], Binding::Stated),
    ];
    let max_units = cubecl::test_device()
        .client()
        .properties()
        .hardware
        .max_units_per_cube;
    for (units, width, edge, leaf, ks, binding) in cases {
        if units > max_units {
            continue;
        }
        for k in ks {
            for depth in [1, 2, 3] {
                check_matmul_scheduled(
                    edge,
                    edge,
                    k,
                    tiling(leaf),
                    depth,
                    units,
                    width,
                    false,
                    binding,
                );
            }
        }
    }
}

/// Every walk of one to seven regions with one to four stages in flight, walked at runtime and
/// unrolled: a ring runs the laps whose every region has the one ahead of it to fill with no
/// branch around the fill, then the laps where the walk runs out with it. Walks shorter than the
/// ring, one region past it, and ones whose last laps are two all land here, and past two in
/// flight a lap brings several register buffers round.
#[test]
fn every_walk_length_matches_the_whole_under_both_schedules() {
    let tiling = || {
        Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
            .walk_every(&[K])
            .cubes(&[M, N])
    };
    for regions in 1..=7 {
        for depth in 1..=4 {
            for unrolled in [false, true] {
                check_matmul_scheduled(
                    8,
                    8,
                    4 * regions,
                    tiling(),
                    depth,
                    3,
                    1,
                    unrolled,
                    Binding::Launch,
                );
            }
        }
    }
}

/// Drives [`matmul_smem_ring`] for `C = A @ B`: the cube level over the walk it stages, through
/// a run of boxes where `tiling` states one, both inputs staged, `depth` regions in flight.
fn check_matmul(m: usize, n: usize, k: usize, tiling: Levels, depth: usize) {
    check_matmul_bound(m, m, n, k, tiling, depth, Binding::Launch)
}

/// [`check_matmul`] with every operand bound as `binding` says, over buffers of `held_m` rows, as
/// many as the walk covers.
fn check_matmul_bound(
    m: usize,
    held_m: usize,
    n: usize,
    k: usize,
    tiling: Levels,
    depth: usize,
    binding: Binding,
) {
    let client = cubecl::test_device().client();
    let levels = tiling.build();
    let tile_edge = leaf_edge(&levels, M);
    let launcher = implied(
        &client,
        Partitioning::new(Space::new(&[(M, m), (N, n), (K, k)]), levels),
        Form::Static,
    );
    let (runs, steps) = runs_and_steps(&launcher);

    let held = Space::new(&[(M, held_m), (N, n), (K, k)]);
    let a = TileInput::builder(&client, held.subspace(&[M, K]))
        .tile(&[tile_edge, tile_edge])
        .arange();
    let b = TileInput::builder(&client, held.subspace(&[K, N]))
        .tile(&[tile_edge, tile_edge])
        .arange();
    // Poisoned, not zeroed: the kernel owns the init, so anything `c` held must be gone from the
    // result.
    let c = TileInput::builder(&client, held.subspace(&[M, N]))
        .tile(&[tile_edge, tile_edge])
        .uniform(7, -100.0, 100.0);

    matmul_smem_ring::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        binding.arg(&a, &launcher, 1),
        binding.arg(&b, &launcher, 1),
        binding.arg(&c, &launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        runs,
        steps,
        depth,
    );
    assert_tiled_matmul(&client, c.handle(), held_m, n, k, tile_edge);
}

/// `mma` never takes the init from the caller: the accumulating kernel adds onto what `c`
/// holds, where the plain one would overwrite.
#[test]
fn mma_adds_onto_what_c_holds() {
    let client = cubecl::test_device().client();
    let (m, n, k, tile_edge) = (8usize, 8usize, 4usize, 4usize);
    // The whole contraction lands at the leaf, where `c = a·b` would overwrite.
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, tile_edge), (N, tile_edge), (K, k)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .tile(&[tile_edge, tile_edge])
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .tile(&[tile_edge, tile_edge])
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .tile(&[tile_edge, tile_edge])
        .arange();

    matmul_smem_ring_accumulate::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        1,
    );

    let output = HostData::from_tensor_handle(&client, c.handle(), HostDataType::F32);
    // `c` held the same arange the buffer was filled with, cell for cell.
    let expected: Vec<f32> = references::tiled_matmul(m, n, k, tile_edge)
        .into_iter()
        .enumerate()
        .map(|(i, product)| product + i as f32)
        .collect();
    let (_, expected) = TestInput::builder(
        client,
        shape![m / tile_edge, n / tile_edge, tile_edge, tile_edge],
    )
    .custom(expected)
    .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

// ---- batches and broadcasts ----------------------------------------------------------

#[test]
fn matmul_batched_walked() {
    check_matmul_batched(3, 8, 8, 8, 4, 1);
}

#[test]
fn matmul_batched_in_sub_tile() {
    check_matmul_batched(4, 8, 8, 8, 4, 4);
}

#[test]
fn matmul_batched_split() {
    check_matmul_batched(4, 8, 8, 8, 4, 2);
}

fn check_matmul_batched(
    b: usize,
    m: usize,
    n: usize,
    k: usize,
    tile_edge: usize,
    batch_edge: usize,
) {
    let client = cubecl::test_device().client();
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(B, b), (M, m), (N, n), (K, k)]),
            Levels::leaf(&[
                (B, batch_edge),
                (M, tile_edge),
                (N, tile_edge),
                (K, tile_edge),
            ])
            .walk_every(&[B, M, N, K])
            .build(),
        ),
        Form::Static,
    );
    let a = TileInput::builder(&client, launcher.space().subspace(&[B, M, K]))
        .tile(&[batch_edge, tile_edge, tile_edge])
        .arange();
    let rhs = TileInput::builder(&client, launcher.space().subspace(&[B, K, N]))
        .tile(&[batch_edge, tile_edge, tile_edge])
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[B, M, N]))
        .tile(&[batch_edge, tile_edge, tile_edge])
        .zeros();

    matmul_smem_ring::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        rhs.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        one_cube(),
        None,
        launcher.partitioning().level(0),
        1,
    );

    let output = HostData::from_tensor_handle(&client, c.handle(), HostDataType::F32);
    let expected = references::batched_tiled_matmul(b, m, n, k, tile_edge, batch_edge);
    let (grid_m, grid_n) = (m / tile_edge, n / tile_edge);
    let (_, expected) = TestInput::builder(
        client,
        shape![
            b / batch_edge,
            grid_m,
            grid_n,
            batch_edge,
            tile_edge,
            tile_edge
        ],
    )
    .custom(expected)
    .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

/// Selective batch broadcast over two batch dimensions `B0 = b0`, `B1 = b1`: `lhs` carries
/// `B0` (and broadcasts `B1`), `rhs` carries `B1` (and broadcasts `B0`). The merge
/// rebuilds the full `{B0, B1}` output batch so every operand reads the right slice.
#[test]
fn matmul_broadcast_two_batch_dimensions() {
    check_matmul_broadcast(
        4,
        3,
        4,
        &Levels::leaf(&[(B0, 1), (B1, 1), (M, 4), (N, 4), (K, 4)])
            .walk_every(&[B0, B1, M, N, K])
            .build(),
    );
}

#[test]
fn matmul_broadcast_lhs_only() {
    // rhs broadcasts nothing (b0 = 1 makes B0 degenerate); lhs still broadcasts B1.
    check_matmul_broadcast(
        1,
        5,
        4,
        &Levels::leaf(&[(B0, 1), (B1, 1), (M, 4), (N, 4), (K, 4)])
            .walk_every(&[B0, B1, M, N, K])
            .build(),
    );
}

/// Both batch dimensions ride cube-Z at once: `B0` and `B1` are `Spatial { Cube(Z) }`, so the
/// launch puts their *product* on Z and the walk decodes one cube's `CUBE_POS_Z` back into `(b0,
/// b1)`. Same broadcast result as the sequential variants; this lets `CpuGemm` parallelise a batch
/// on Z.
#[test]
fn matmul_broadcast_two_batch_dimensions_on_z() {
    check_matmul_broadcast(
        4,
        3,
        4,
        &Levels::leaf(&[(B0, 1), (B1, 1), (M, 4), (N, 4), (K, 4)])
            .walk_every(&[M, N, K])
            .cubes(&[B0, B1])
            .build(),
    );
}

/// The two-dimension broadcast tiled across *two* levels: L0 walks the batch (`batch_edge = 1`) and
/// stages the whole `4×4` matrix, then L1 tiles that matrix into `2×2` final tiles. The broadcast
/// (omitted) batch dimensions must stay correct through both `divide`s; the result is the same
/// matmul.
#[test]
fn matmul_broadcast_multilevel() {
    check_matmul_broadcast(
        4,
        3,
        4,
        &Levels::leaf(&[(B0, 1), (B1, 1), (M, 2), (N, 2), (K, 2)])
            .walk(&[(B0, 1), (B1, 1), (M, 2), (N, 2), (K, 2)])
            .walk_every(&[B0, B1, M, N, K])
            .build(),
    );
}

/// `C = A @ B` where the batch is two independent dimensions `B0`, `B1` and each operand carries
/// only one: `lhs ∈ {B0, M, K}`, `rhs ∈ {B1, K, N}`, `out ∈ {B0, B1, M, N}`. Each operand omits the
/// batch dimension it broadcasts, and the kernel's `Space::merge` fills the omitted dimension back
/// wholesale.
///
/// Single tile per matrix (`t³`) with `batch_edge = 1`, so each output batch element is its own
/// walk point. Every level stages, whatever the caller stacked.
fn check_matmul_broadcast(b0: usize, b1: usize, t: usize, levels: &[Level]) {
    let client = cubecl::test_device().client();

    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(B0, b0), (B1, b1), (M, t), (N, t), (K, t)]),
            levels.to_vec(),
        ),
        Form::Static,
    );
    let out = launcher.space().subspace(&[B0, B1, M, N]);
    let lhs = TileInput::builder(&client, launcher.space().subspace(&[B0, M, K]))
        .tile(&[1, t, t])
        .arange();
    let rhs = TileInput::builder(&client, launcher.space().subspace(&[B1, K, N]))
        .tile(&[1, t, t])
        .arange();
    let acc = TileInput::builder(&client, out.clone())
        .tile(&[1, 1, t, t])
        .zeros();

    let cube_count = launcher.cube_count();
    let cube_dim = launcher.cube_dim();
    match levels.len() {
        1 => matmul_smem_ring::launch(
            &client,
            cube_count,
            cube_dim,
            lhs.arg(&launcher, 1),
            rhs.arg(&launcher, 1),
            acc.arg(&launcher, 1),
            launcher.partitioning_arg(),
            one_cube(),
            None,
            launcher.partitioning().level(0),
            1,
        ),
        2 => matmul_two_levels_smem_then_smem::launch(
            &client,
            cube_count,
            cube_dim,
            lhs.arg(&launcher, 1),
            rhs.arg(&launcher, 1),
            acc.arg(&launcher, 1),
            launcher.partitioning_arg(),
            launcher.partitioning().level(0),
            launcher.partitioning().level(1),
            StageStorage::STRIDED,
            1,
            1,
        ),
        depth => panic!("check_matmul_broadcast: no kernel walks {depth} levels"),
    }

    let output = HostData::from_tensor_handle(&client, acc.handle(), HostDataType::F32);
    let expected = references::broadcast_matmul(b0, b1, t);
    let (_, expected) = TestInput::builder(client, shape![b0, b1, 1, 1, 1, 1, t, t])
        .custom(expected)
        .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

// ---- one level, every operand where it lies ---------------------------------------

#[test]
fn matmul_cpu_sequential() {
    check_matmul_cpu(
        8,
        8,
        8,
        Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
            .walk_every(&[M, N, K])
            .cubes(&[])
            .build(),
    );
}

#[test]
fn matmul_cpu_big_k() {
    check_matmul_cpu(
        8,
        8,
        16,
        Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
            .walk_every(&[M, N, K])
            .cubes(&[])
            .build(),
    );
}

#[test]
fn matmul_cpu_cores_split_m() {
    check_matmul_cpu(
        16,
        8,
        8,
        Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
            .walk_every(&[N, K])
            .walk(&[(M, 2)])
            .cubes(&[M])
            .build(),
    );
}

/// Each plane walks a run of two tiles: the planes are as many as `m` holds such runs.
#[test]
fn matmul_cpu_cores_split_m_planes() {
    let (m, tiles_each) = (16usize, 2usize);
    check_matmul_cpu(
        m,
        8,
        8,
        Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
            .walk_every(&[N, K])
            .walk(&[(M, tiles_each)])
            .planes(&[(M, m / (4 * tiles_each))])
            .build(),
    );
}

// Short runs across a cube's planes (four tiles over three planes, three each, in turns) cannot be
// stated any more: a plane level says how many planes take one tile each, and a run of tiles is a
// walk below it, taken whole by every plane; only a cube level distributes runs (`Levels::across`).

/// The register leaf reads both operands where they lie: nothing is materialized and the walk is
/// the plain loop. `levels` is the worker level over the walk, with a run of boxes between them
/// where the tiling states one.
fn check_matmul_cpu(m: usize, n: usize, k: usize, levels: Vec<Level>) {
    let client = cubecl::test_device().client();
    let tile_edge = leaf_edge(&levels, M);
    let launcher = implied(
        &client,
        Partitioning::new(Space::new(&[(M, m), (N, n), (K, k)]), levels),
        Form::Static,
    );
    let (runs, inner) = runs_and_steps(&launcher);

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .tile(&[tile_edge, tile_edge])
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .tile(&[tile_edge, tile_edge])
        .arange();
    // Poisoned, not zeroed: the kernel owns `out = A·B` whatever the buffer held.
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .tile(&[tile_edge, tile_edge])
        .uniform(4242, 10., 100.);

    matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        runs,
        inner,
        SOFTWARE_MATMUL,
        Semiring::SumProd,
        f32::elem_type_native(),
    );
    assert_tiled_matmul(&client, c.handle(), m, n, k, tile_edge);
}

/// The "global matmul" shape: M and N stay comptime (`Static`) and only K is `Dynamic`, resolved
/// from the tensor at runtime while M/N evaluate and unroll: the mixed `merged_space`/`Extents`
/// path that `all_dynamic` skips. Allocation uses the concrete nest, the kernel the K-dynamic one.
#[test]
fn matmul_cpu_dynamic_k() {
    let client = cubecl::test_device().client();
    let (m, n, k, edge) = (8usize, 8usize, 16usize, 4usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, edge), (N, edge), (K, edge)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .tile(&[edge, edge])
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .tile(&[edge, edge])
        .arange();
    // Poisoned, not zeroed: the kernel owns `out = A·B` whatever the buffer held.
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .tile(&[edge, edge])
        .uniform(4242, 10., 100.);

    let dynamic_k = uncut(
        &client,
        &launcher.space().clone().with_dynamic(&[K]),
        launcher.space(),
    );
    matmul_in_place::launch(
        &client,
        dynamic_k.cube_count(),
        dynamic_k.cube_dim(),
        a.arg(&dynamic_k, 1),
        b.arg(&dynamic_k, 1),
        c.arg(&dynamic_k, 1),
        dynamic_k.partitioning_arg(),
        one_cube(),
        None,
        launcher.partitioning().level(0),
        SOFTWARE_MATMUL,
        Semiring::SumProd,
        f32::elem_type_native(),
    );
    assert_tiled_matmul(&client, c.handle(), m, n, k, edge);
}

/// N spread across a plane's units (`ComputeScope::Unit`): each unit owns a disjoint column of the
/// register-leaf output and contracts all of K in registers: the one-row product's perpendicular
/// mapping. `plane_size == 1` on CPU is one unit doing all of N (still correct); the win is on
/// GPU's units.
///
/// A bare `units()` declares the split without the unit count; [`Space::resolve_units`] (the
/// launch's stamping pass) fills it from the hardware `plane_size`, so the Unit dimension rides the
/// warp's units on the cube's X axis.
#[test]
fn register_matmul_unit_spread_n() {
    let client = cubecl::test_device().client();
    let plane_size = client.properties().hardware.plane_size_max as usize;

    let (m, k, nr) = (4usize, 8usize, 2usize);
    let n = plane_size * nr;
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(N, nr)]).units(&[(N, plane_size)]).build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .zeros();

    matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        one_cube(),
        None,
        launcher.partitioning().level(0),
        SOFTWARE_MATMUL,
        Semiring::SumProd,
        f32::elem_type_native(),
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

// ---- padded stages ----------------------------------------------------------------

/// A scalar `K×N` source whose `N = 3` rows cannot be vectorized globally is padded into
/// four-wide shared-memory lines. The register gather scatters those units back into the scalar
/// `M×N` sink; the fourth unit is padding and must not consume the next row's first live value.
#[test]
fn matmul_padded_rhs_stage_into_scalar_sink() {
    check_padded_rhs_stage((2, 3, 2), vec![3.0, 4.0, 5.0, 9.0, 14.0, 19.0]);
}

/// The single-row shape, where a block column overhanging `N` has nowhere legal to land: with no
/// row after it, `block::commit`'s masked units are all that keeps the write inside the output.
#[test]
fn matmul_padded_rhs_stage_single_row_sink() {
    check_padded_rhs_stage((1, 3, 2), vec![3.0, 4.0, 5.0]);
}

/// A scalar `K×N` source with `N = 5` spanning two 4-wide shared-memory lines (total 8 units, 3
/// padding). Exercises non-multiple tail across multi-line stages.
#[test]
fn matmul_padded_rhs_stage_multi_line() {
    check_padded_rhs_stage(
        (2, 5, 2),
        vec![5.0, 6.0, 7.0, 8.0, 9.0, 15.0, 20.0, 25.0, 30.0, 35.0],
    );
}

fn check_padded_rhs_stage((m, n, k): (usize, usize, usize), expected: Vec<f32>) {
    let client = cubecl::test_device().client();
    let launch = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, m), (N, n), (K, k)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );
    let a = TileInput::builder(&client, launch.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launch.space().subspace(&[K, N]))
        .untiled()
        .arange();
    let c = TileInput::builder(&client, launch.space().subspace(&[M, N]))
        .untiled()
        .zeros();
    let launcher = implied(
        &client,
        Partitioning::new(
            launch.space().clone(),
            launch.partitioning().levels().to_vec(),
        ),
        Form::Dynamic,
    );
    let a_op = launcher
        .arg(a.handle().binding(), f32::elem_type_native())
        .dimensions(&[M, K])
        .build()
        .unwrap();
    let b_op = launcher
        .arg(b.handle().binding(), f32::elem_type_native())
        .dimensions(&[K, N])
        .build()
        .unwrap();
    let c_op = launcher
        .arg(c.handle().binding(), f32::elem_type_native())
        .dimensions(&[M, N])
        .build()
        .unwrap();

    matmul_padded_rhs_stage::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a_op.arg(),
        b_op.arg(),
        c_op.arg(),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        4,
    );

    let output = HostData::from_tensor_handle(&client, c.handle(), HostDataType::F32);
    let (_, expected) = TestInput::builder(client, shape![m, n])
        .custom(expected)
        .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

/// A scalar `M×K` source with `K = 3` passes an outer level read where it lies before the inner
/// one pads it into one four-wide line per row. Unlike the padded-rhs cases above, a scalar rhs
/// and sink keep it on the direct 2-D path; its partial last lhs line must add exactly 3 K values.
#[test]
fn matmul_padded_lhs_stage_direct_tail() {
    let client = cubecl::test_device().client();
    let (m, n, k) = (2usize, 2usize, 3usize);
    let launch = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, m), (N, n), (K, k)])
                .walk(&[(M, 1), (N, 1), (K, 1)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );
    let a = TileInput::builder(&client, launch.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launch.space().subspace(&[K, N]))
        .untiled()
        .arange();
    let c = TileInput::builder(&client, launch.space().subspace(&[M, N]))
        .untiled()
        .zeros();
    let launcher = implied(
        &client,
        Partitioning::new(
            launch.space().clone(),
            launch.partitioning().levels().to_vec(),
        ),
        Form::Dynamic,
    );
    let a_op = launcher
        .arg(a.handle().binding(), f32::elem_type_native())
        .dimensions(&[M, K])
        .build()
        .unwrap();
    let b_op = launcher
        .arg(b.handle().binding(), f32::elem_type_native())
        .dimensions(&[K, N])
        .build()
        .unwrap();
    let c_op = launcher
        .arg(c.handle().binding(), f32::elem_type_native())
        .dimensions(&[M, N])
        .build()
        .unwrap();

    matmul_padded_lhs_stage_two_levels::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a_op.arg(),
        b_op.arg(),
        c_op.arg(),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        launcher.partitioning().level(1),
        4,
    );

    let output = HostData::from_tensor_handle(&client, c.handle(), HostDataType::F32);
    let (_, expected) = TestInput::builder(client, shape![m, n])
        .custom(vec![10.0, 13.0, 28.0, 40.0])
        .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

// ---- two levels ------------------------------------------------------------------

/// Two levels stacked: the outer stages `4×4×4` blocks, the inner walks `2×2×2` final tiles
/// of the stage where they lie.
#[test]
fn matmul_multilevel_staged_then_direct() {
    let client = cubecl::test_device().client();
    let (m, n, k, final_edge) = (8usize, 8usize, 8usize, 2usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, 2), (N, 2), (K, 2)])
                .walk(&[(M, 2), (N, 2), (K, 2)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );
    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .tile(&[final_edge, final_edge])
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .tile(&[final_edge, final_edge])
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .tile(&[final_edge, final_edge])
        .zeros();
    matmul_two_levels_smem_then_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        launcher.partitioning().level(1),
        StageStorage::STRIDED,
        1,
    );
    assert_tiled_matmul(&client, c.handle(), m, n, k, final_edge);
}

#[test]
fn matmul_multilevel_staged_then_staged() {
    check_matmul_multilevel(8, 8, 8, StageLayout::Strided, Inner::Staged(1), 1);
}

/// Double buffering at the higher level.
#[test]
fn matmul_multilevel_double_then_direct() {
    check_matmul_multilevel(8, 8, 8, StageLayout::Strided, Inner::Direct, 2);
}

/// Double buffering at the lower level.
#[test]
fn matmul_multilevel_staged_then_double() {
    check_matmul_multilevel(8, 8, 8, StageLayout::Strided, Inner::Staged(2), 1);
}

/// A storage-tiled stage on a register leaf: the stage layout knob off its default,
/// on any backend (each 4×4 stage cut into contiguous 2×2 blocks).
#[test]
fn matmul_multilevel_tiled_stage() {
    check_matmul_multilevel(8, 8, 8, StageLayout::Tiled, Inner::Direct, 1);
}

/// What the inner of two levels does with the outer stage: read its final tiles where they lie,
/// or restage them through stages this deep.
#[derive(Clone, Copy)]
enum Inner {
    Direct,
    Staged(usize),
}

/// Drives the two-level kernels over `[4×4×4, 2×2×2]`: the outer level stages both operands laid
/// out as `storage`, `depth_outer` regions in flight; `inner` says what the second level does.
/// How a test's stages lay their buffers out, resolved against the space the test builds.
#[derive(Clone, Copy)]
enum StageLayout {
    Tiled,
    Strided,
}

impl StageLayout {
    fn storage(self, launcher: &Launcher) -> StageStorage {
        match self {
            StageLayout::Tiled => StageStorage::Tiled {
                block: launcher.partitioning().leaf().extents().collect(),
                chunks: RowChunks::InOrder,
                order: StageOrder::AsSource,
            },
            StageLayout::Strided => StageStorage::STRIDED,
        }
    }
}

fn check_matmul_multilevel(
    m: usize,
    n: usize,
    k: usize,
    layout: StageLayout,
    inner: Inner,
    depth_outer: usize,
) {
    let client = cubecl::test_device().client();
    let final_edge = 2usize;
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, 2), (N, 2), (K, 2)])
                .walk(&[(M, 2), (N, 2), (K, 2)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );
    let storage = layout.storage(&launcher);

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .tile(&[final_edge, final_edge])
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .tile(&[final_edge, final_edge])
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .tile(&[final_edge, final_edge])
        .zeros();

    match inner {
        Inner::Direct => matmul_two_levels_smem_then_in_place::launch(
            &client,
            launcher.cube_count(),
            launcher.cube_dim(),
            a.arg(&launcher, 1),
            b.arg(&launcher, 1),
            c.arg(&launcher, 1),
            launcher.partitioning_arg(),
            launcher.partitioning().level(0),
            launcher.partitioning().level(1),
            storage,
            depth_outer,
        ),
        Inner::Staged(depth_inner) => matmul_two_levels_smem_then_smem::launch(
            &client,
            launcher.cube_count(),
            launcher.cube_dim(),
            a.arg(&launcher, 1),
            b.arg(&launcher, 1),
            c.arg(&launcher, 1),
            launcher.partitioning_arg(),
            launcher.partitioning().level(0),
            launcher.partitioning().level(1),
            storage,
            depth_outer,
            depth_inner,
        ),
    }
    assert_tiled_matmul(&client, c.handle(), m, n, k, final_edge);
}

/// A staged level whose walk leaves the lhs unchanged (an N-only walk at L1): the
/// invariant operand fills its slot once, above the loop.
#[test]
fn matmul_staged_invariant_lhs() {
    let client = cubecl::test_device().client();
    let (m, n, k) = (8usize, 8usize, 8usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, 4), (N, 2), (K, 4)])
                .walk(&[(M, 1), (N, 2), (K, 1)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .zeros();

    matmul_two_levels_smem_then_smem::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        launcher.partitioning().level(1),
        StageStorage::STRIDED,
        1,
        1,
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

/// A level whose edges equal the extents handed to it partitions nothing, and the build keeps it
/// all the same: the kernel walks exactly the levels stated, and a one-region level evaluates to no
/// loop at all. The two-level kernel over it computes what the one-level one does.
#[test]
fn matmul_a_level_that_cuts_nothing_is_kept() {
    let client = cubecl::test_device().client();
    let (m, n, k) = (8usize, 8usize, 8usize);
    let plain = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );
    // The second level's edges are the first's: every dimension's count is 1.
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, 4), (N, 4), (K, 4)])
                .walk(&[(M, 1), (N, 1), (K, 1)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );
    assert_eq!(plain.partitioning().levels().len(), 1);
    assert_eq!(launcher.partitioning().levels().len(), 2);
    assert_ne!(
        launcher.partitioning().levels(),
        plain.partitioning().levels()
    );
    assert_eq!(launcher.cube_dim(), plain.cube_dim());

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .zeros();

    matmul_two_levels_smem_then_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        launcher.partitioning().level(1),
        StageStorage::STRIDED,
        1,
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

// A contraction cut at cube scope leaves each cube holding a slice of every output cell, and
// nothing combines them: a register accumulator drains by storing, so the last cube to arrive
// erases the others, and one accumulating in place reads, adds and writes back: a lost update.
//
// Both are refused (`SplitShare::validate`), and the decline is unit-tested where it can be
// observed, `space::base`. Not here, for the reason `blocked.rs` gives: this one fires inside the
// kernel, on a worker thread, where `#[should_panic]` never sees it and the launch returns zeros.

// ---- vectorized operands through the stages -------------------------------------------

/// Vectorized operands (2-wide lines) through the in-place path: gmem-only line-unit
/// addressing. Regression for the line-vs-scalar unit bug (worked on cubecl-cpu only).
#[test]
fn matmul_direct_vectorized() {
    let client = cubecl::test_device().client();
    let (m, n, k, edge) = (8usize, 8usize, 8usize, 4usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, edge), (N, edge), (K, edge)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );
    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .zeros();
    matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 2),
        b.arg(&launcher, 2),
        c.arg(&launcher, 2),
        launcher.partitioning_arg(),
        one_cube(),
        None,
        launcher.partitioning().level(0),
        SOFTWARE_MATMUL,
        Semiring::SumProd,
        f32::elem_type_native(),
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

/// The same walk with the operands staged instead: the cooperative fill moves lines through smem.
/// Regression for the line-vs-scalar unit bug.
#[test]
fn matmul_staged_vectorized() {
    check_matmul_vectorized((8, 8, 8), StagedOperands::Both, 1);
}

/// The same operands through a depth-2 stages: each region's fill overlaps the previous region's
/// compute. Depth is the only difference from the staged case above.
#[test]
fn matmul_double_buffered_vectorized() {
    check_matmul_vectorized((8, 8, 8), StagedOperands::Both, 2);
}

/// Depth 3: two fills in flight over one compute. Regression for stages whose drain leaves more
/// than one slot outstanding.
#[test]
fn matmul_triple_buffered_vectorized() {
    check_matmul_vectorized((8, 8, 8), StagedOperands::Both, 3);
}

/// A depth deeper than the walk has regions: the prologue runs out of regions to prime and every
/// consume drains. Regression for the stages' `region < total` guards. Nine slots over eight
/// regions: two operands per slot, and Metal caps a kernel's threadgroup arguments at 31.
#[test]
fn matmul_buffered_deeper_than_the_walk() {
    check_matmul_vectorized((8, 8, 8), StagedOperands::Both, 9);
}

/// A depth-2 stages whose walk cuts only `M`: `rhs` spans `K`/`N` alone, so the walk never moves
/// its window. It is filled once above the loop and its buffer serves both slots, `Refill::Shared`:
/// the one sound way for two slots to share a buffer, and why a stage count is derived, not stated.
#[test]
fn matmul_double_buffered_with_a_fixed_operand() {
    check_matmul_vectorized((8, 4, 4), StagedOperands::Both, 2);
}

/// The same fixed operand three slots deep, so two slots reuse the first slot's buffer.
#[test]
fn matmul_triple_buffered_with_a_fixed_operand() {
    check_matmul_vectorized((8, 4, 4), StagedOperands::Both, 3);
}

/// One operand staged beside one read where it lies, at depth 2: the slot rendezvouses for the
/// staged one alone while the other is read where it lies, in every slot of the stages.
#[test]
fn matmul_double_buffered_lhs_staged_vectorized() {
    check_matmul_vectorized((8, 8, 8), StagedOperands::Lhs, 2);
}

/// [`matmul_double_buffered_lhs_staged_vectorized`] with the rhs staged instead.
#[test]
fn matmul_double_buffered_rhs_staged_vectorized() {
    check_matmul_vectorized((8, 8, 8), StagedOperands::Rhs, 2);
}

/// One operand read where it lies beside a stage filled and read in turn.
#[test]
fn matmul_single_buffered_mixed_residence_vectorized() {
    check_matmul_vectorized((8, 8, 8), StagedOperands::Rhs, 1);
}

/// Double buffering with only the lhs staged, on tiled buffers: `a` takes a shared stage while
/// `b` is read straight from global memory, in one slot, on a level that prefetches.
#[test]
fn matmul_double_buffered_with_only_the_lhs_staged() {
    let client = cubecl::test_device().client();
    let (m, n, k, tile_edge) = (8usize, 8usize, 8usize, 4usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, tile_edge), (N, tile_edge), (K, tile_edge)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .tile(&[tile_edge, tile_edge])
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .tile(&[tile_edge, tile_edge])
        .arange();
    // Poisoned, not zeroed: the kernel owns the init.
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .tile(&[tile_edge, tile_edge])
        .uniform(7, -100.0, 100.0);

    matmul_smem_ring_staging::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        StagedOperands::Lhs,
        2,
    );
    assert_tiled_matmul(&client, c.handle(), m, n, k, tile_edge);
}

fn check_matmul_vectorized((m, n, k): (usize, usize, usize), staged: StagedOperands, depth: usize) {
    let client = cubecl::test_device().client();
    let (edge, v) = (4usize, 2usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, edge), (N, edge), (K, edge)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .zeros();

    matmul_smem_ring_staging::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, v),
        b.arg(&launcher, v),
        c.arg(&launcher, v),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        staged,
        depth,
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

// ---- the promoted register block ---------------------------------------------------

/// The register leaf contracts through a promoted block rather than through the output, so a
/// deep `K` keeps its partials in the accumulate element instead of round-tripping them
/// through the sink's on every visit.
#[test]
fn register_matmul_promoted_accumulator() {
    let client = cubecl::test_device().client();
    // One block per instance (a 1x1 partition at the leaf), K walked in four steps: every
    // step returns to the same promoted accumulator, which is the round trip this removes.
    let (m, n, k, edge) = (4usize, 4usize, 16usize, 4usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, edge), (N, edge), (K, edge)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    // Poisoned: the kernel owns `out = A·B` whatever the buffer held.
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    let dtype = f32::elem_type_native();
    promoted_matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        SOFTWARE_MATMUL,
        Semiring::SumProd,
        dtype,
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

/// Min-plus in place: the memory nest seeds `+∞`, forms `a + b` and reduces under `min`, all of it
/// off the semiring the contraction was handed. Random operands, so the winning `p` differs cell
/// by cell and a leaf that kept the ordinary `fma` cannot land on these numbers.
#[test]
fn tropical_matmul_in_place() {
    let client = cubecl::test_device().client();
    let (m, n, k, edge) = (4usize, 4usize, 8usize, 4usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, edge), (N, edge), (K, edge)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .uniform(7, 1., 9.);
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .uniform(13, 1., 9.);
    // Poisoned: the kernel owns the init under this algebra too, and its identity is not zero.
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        one_cube(),
        None,
        launcher.partitioning().level(0),
        SOFTWARE_MATMUL,
        Semiring::MinSum,
        f32::elem_type_native(),
    );

    let lhs = HostData::from_tensor_handle(&client, a.handle(), HostDataType::F32);
    let rhs = HostData::from_tensor_handle(&client, b.handle(), HostDataType::F32);
    let output = HostData::from_tensor_handle(&client, c.handle(), HostDataType::F32);
    let expected: Vec<f32> = (0..m * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            (0..k)
                .map(|p| lhs.get_f32(&[i, p]) + rhs.get_f32(&[p, j]))
                .fold(f32::INFINITY, f32::min)
        })
        .collect();
    let (_, expected) = TestInput::builder(client, shape![m, n])
        .custom(expected)
        .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

/// Max-plus through a promoted block: the register accumulator is built under `Max`, so it starts
/// at the lowest value, steps with `+`, and drains its units under the same monoid.
#[test]
fn tropical_matmul_promoted() {
    let client = cubecl::test_device().client();
    let (m, n, k, edge) = (4usize, 4usize, 8usize, 4usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, edge), (N, edge), (K, edge)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .uniform(11, 1., 9.);
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .uniform(17, 1., 9.);
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    let dtype = f32::elem_type_native();
    promoted_matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        SOFTWARE_MATMUL,
        Semiring::MaxSum,
        dtype,
    );

    let lhs = HostData::from_tensor_handle(&client, a.handle(), HostDataType::F32);
    let rhs = HostData::from_tensor_handle(&client, b.handle(), HostDataType::F32);
    let output = HostData::from_tensor_handle(&client, c.handle(), HostDataType::F32);
    let expected: Vec<f32> = (0..m * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            (0..k)
                .map(|p| lhs.get_f32(&[i, p]) + rhs.get_f32(&[p, j]))
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .collect();
    let (_, expected) = TestInput::builder(client, shape![m, n])
        .custom(expected)
        .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

/// The promoted register accumulator under the two-level cube/plane nest a real staged matmul
/// composes, with **vectorized** operands (rhs and output in 2-wide lines).
///
/// This once failed to compile on the CPU backend, when the block was allocated scalar and
/// re-viewed as lines; the block is now allocated at its vector element (`Array<Vector<T, RA>>`),
/// so the store is a real vector write and the numbers are right on every runtime.
#[test]
fn register_matmul_promoted_cube_plane() {
    let client = cubecl::test_device().client();
    let (m, n, k) = (4usize, 4usize, 16usize);
    let (leaf_m, leaf_n, leaf_k) = (2usize, 2usize, 4usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, leaf_m), (N, leaf_n), (K, leaf_k)])
                .walk_every(&[K])
                .planes(&[(M, m / leaf_m), (N, n / leaf_n)])
                .cubes(&[M, N])
                .build(),
        ),
        Form::Static,
    );

    let dtype = f32::elem_type_native();
    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    promoted_matmul_two_levels_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        // Rhs and output vectorized along N, as a real launch does: the tensor args stay
        // scalar-unit and each arg states the width its buffer is bound at.
        a.arg(&launcher, 1),
        b.arg(&launcher, 2),
        c.arg(&launcher, 2),
        launcher.partitioning_arg(),
        SOFTWARE_MATMUL,
        dtype,
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

/// Each plane stages its own rows of `a` and walks `K` alone: planes on different rows fill
/// different stages, so a stage the cube shared, or a fill spread over every unit of the cube,
/// would hand one plane the other's rows.
#[test]
fn a_plane_stages_its_own_walk() {
    let client = cubecl::test_device().client();
    let (m, n, k) = (8usize, 4usize, 32usize);
    let (leaf_m, leaf_n, leaf_k) = (4usize, 4usize, 4usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, leaf_m), (N, leaf_n), (K, leaf_k)])
                .walk_every(&[K])
                .planes(&[(M, m / leaf_m)])
                .cubes(&[M, N])
                .build(),
        ),
        Form::Static,
    );
    let dtype = f32::elem_type_native();
    for depth in [1, 2] {
        let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
            .untiled()
            .arange();
        let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
            .untiled()
            .arange();
        let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
            .untiled()
            .uniform(4242, 10., 100.);
        plane_staged_matmul::launch(
            &client,
            launcher.cube_count(),
            launcher.cube_dim(),
            a.arg(&launcher, 1),
            b.arg(&launcher, 1),
            c.arg(&launcher, 1),
            launcher.partitioning_arg(),
            depth,
            dtype,
        );
        assert_matmul_arange(&client, c.handle(), m, n, k);
    }
}

/// A register block opened per plane and contracted along the plane's own `K` walk, both
/// operands staged by the plane alone: the walk sits under the plane level, so the stages are the
/// plane's own copy, filled by its units and met on `sync_plane`, and no other plane waits on them.
#[cube(launch)]
fn plane_staged_matmul<E: Numeric>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] depth: usize,
    #[define(E)] _dtype: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    for cube in space {
        for plane in cube {
            let c_p = c.at(&plane);
            let a_p = a.at(&plane);
            let b_p = b.at(&plane);
            let acc = c_p.register_accumulator::<E>(
                &a_p,
                &b_p,
                comptime!(SOFTWARE_MATMUL),
                Semiring::SumProd,
            );
            let walk = plane.walk();
            let mut stages = Stages::smem(
                &walk,
                &a_p,
                &b_p,
                StageStorage::STRIDED,
                comptime!(crate::support::in_flight(depth)),
                None,
            );
            stages.walk(walk, |slot, step| {
                let mut acc_s = acc.at(step);
                slot.consume(|a_s, b_s| {
                    acc_s.mma(a_s, b_s);
                });
            });
            acc.drained_into(&c_p);
        }
    }
}

/// One body, whatever a plane sums into: a register block of `registers`, or the matrix
/// instruction the device offers where `None`, picked by [`Tile::accumulator`].
///
/// Past the accumulator it matches on nothing: the register form reads its operands out of the
/// tiles it was handed and the matrix forms load fragments, and that difference is the engine's.
#[cube(launch)]
fn matmul_on_either_sum<EA: Numeric>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] registers: Option<SoftwareMatmul>,
    #[define(EA)] _acc_dtype: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    for cube in space {
        for plane in cube {
            let c_p = c.at(&plane);
            let a_p = a.at(&plane);
            let b_p = b.at(&plane);
            let acc = match registers {
                Some(config) => {
                    c_p.register_accumulator::<EA>(&a_p, &b_p, config, Semiring::SumProd)
                }
                None => c_p.accumulator::<EA>(&a_p, &b_p, Semiring::SumProd),
            };
            for step in plane {
                let mut acc_s = acc.at(&step);
                acc_s.mma(&a_p.at(&step), &b_p.at(&step));
            }
            acc.drained_into(&c_p);
        }
    }
}

/// The register form of [`matmul_on_either_sum`], which every device runs.
///
/// What it proves is that the body is form-blind on the side that asks nothing of the hardware:
/// `operand` hands a register block the tile it was given, so a kernel written for a fragment
/// form runs unchanged without one.
#[test]
fn one_body_runs_in_registers() {
    let client = cubecl::test_device().client();
    let (m, n, k) = (4usize, 4usize, 16usize);
    let (leaf_m, leaf_n, leaf_k) = (2usize, 2usize, 4usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, leaf_m), (N, leaf_n), (K, leaf_k)])
                .walk_every(&[K])
                .planes(&[(M, m / leaf_m), (N, n / leaf_n)])
                .cubes(&[M, N])
                .build(),
        ),
        Form::Static,
    );

    let dtype = f32::elem_type_native();
    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    matmul_on_either_sum::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        Some(SOFTWARE_MATMUL),
        dtype,
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

/// A buffered level that *cuts* a promoted (fragment) accumulator: each region selects its own
/// block, so the stages' walk has to unroll and hand every region comptime coordinates.
///
/// The regression this guards is silent in both directions: `#[unroll(flag)]` rolls the loop
/// without complaint unless the macro sees `flag` as a comptime binding, and the lap arithmetic
/// must be constants or the coordinates come out runtime even unrolled. Either slip panics in
/// `Tile::at`.
///
/// The other unrolled shape, a fragment stage, needs a fragment leaf and so only runs on
/// tensor-core hardware ([`cmma_matmul_staged_n_walk_partition`]); this one runs everywhere.
#[test]
fn matmul_buffered_walk_cutting_a_fragment_accumulator_unrolls() {
    let client = cubecl::test_device().client();
    let (m, n, k) = (4usize, 4usize, 8usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, 2), (N, 2), (K, 2)])
                .walk(&[(M, 2), (N, 2), (K, 2)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    // Poisoned, not zeroed: the kernel zeroes the promoted accumulator.
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    block_matmul_two_levels_smem_below::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        launcher.partitioning().level(1),
        f32::elem_type_native(),
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

// ---- lined lhs: the (line, component) K walk --------------------------------------

/// A single-level nest whose leaf takes the whole problem, the shape the lined-lhs and summing
/// tests drive.
fn lined_lhs_space(m: usize, n: usize, k: usize) -> Launcher {
    implied(
        &cubecl::test_device().client(),
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, m), (N, n), (K, k)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    )
}

/// The memory-backed leaf with the lhs lined 2-wide along `K`: two units per K-line, each
/// reaching its element by a comptime `extract` rather than a dynamic one.
#[test]
fn register_matmul_lined_lhs() {
    let client = cubecl::test_device().client();
    let (m, n, k) = (4usize, 4usize, 8usize);
    let launcher = lined_lhs_space(m, n, k);

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    // Poisoned, not zeroed: the kernel owns `out = A·B` whatever the buffer held.
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 2),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        one_cube(),
        None,
        launcher.partitioning().level(0),
        SOFTWARE_MATMUL,
        Semiring::SumProd,
        f32::elem_type_native(),
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

/// [`register_matmul_lined_lhs`] through the promoted block: same walk, same units, but the
/// accumulator never round-trips to the output between `K` steps.
#[test]
fn register_matmul_promoted_lined_lhs() {
    let client = cubecl::test_device().client();
    let (m, n, k) = (4usize, 4usize, 8usize);
    let launcher = lined_lhs_space(m, n, k);

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    let dtype = f32::elem_type_native();
    promoted_matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        // Lhs 2-wide along K, rhs and output 2-wide along N: both the unit fan-out and the
        // block's own line width are off their scalar case at once.
        a.arg(&launcher, 2),
        b.arg(&launcher, 2),
        c.arg(&launcher, 2),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        SOFTWARE_MATMUL,
        Semiring::SumProd,
        dtype,
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

/// The promoted block with the lhs's rows innermost, read a value at a time and in lines that each
/// serve four rows, in a block as deep as it has rows and in one that is not.
#[test]
fn register_matmul_promoted_lhs_rows_innermost() {
    for rows in [4, 8] {
        for lhs_width in [1, 4] {
            check_promoted_lhs_rows_innermost(rows, lhs_width);
        }
    }
}

/// The promoted block with the lhs's rows between two contracted dimensions, the block as deep in
/// the inner one as it has rows.
#[test]
fn register_matmul_promoted_lhs_rows_between_contracted_dimensions() {
    let client = cubecl::test_device().client();
    let (m, n, outer, inner) = (4usize, 4usize, 2usize, 4usize);
    let space = Space::new(&[(M, m), (N, n), (K, outer), (K2, inner)]);
    let launcher = implied(
        &client,
        Partitioning::new(
            space,
            Levels::leaf(&[(M, m), (N, n), (K, outer), (K2, inner)])
                .walk_every(&[M, N, K, K2])
                .build(),
        ),
        Form::Static,
    );
    let operand = |dimensions: &[Dimension]| {
        TileInput::builder(&client, launcher.space().subspace(dimensions))
            .untiled()
            .arange()
    };
    let a = operand(&[K, M, K2]);
    let b = operand(&[K, K2, N]);
    // Poisoned, not zeroed: the kernel owns the output whatever the buffer held.
    let c = operand(&[M, N]);

    promoted_matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 4),
        c.arg(&launcher, 4),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        SoftwareMatmul::with_register_budget(m * n),
        Semiring::SumProd,
        f32::elem_type_native(),
    );

    let product = (0..m * n)
        .map(|cell| {
            let (i, j) = (cell / n, cell % n);
            (0..outer * inner)
                .map(|p| {
                    let (p0, p1) = (p / inner, p % inner);
                    (((p0 * m + i) * inner + p1) * (p * n + j)) as f32
                })
                .sum()
        })
        .collect();
    let output = HostData::from_tensor_handle(&client, c.handle(), HostDataType::F32);
    let (_, expected) = TestInput::builder(client, shape![m, n])
        .custom(product)
        .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

fn check_promoted_lhs_rows_innermost(m: usize, lhs_width: usize) {
    let client = cubecl::test_device().client();
    let (n, k, depth) = (4usize, 8usize, 4usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, m), (N, n), (K, depth)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[K, M]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    // Poisoned, not zeroed: the kernel owns `out = Aᵀ·B` whatever the buffer held.
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .arange();

    promoted_matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, lhs_width),
        b.arg(&launcher, 4),
        c.arg(&launcher, 4),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        SoftwareMatmul::with_register_budget(m * n),
        Semiring::SumProd,
        f32::elem_type_native(),
    );

    let product = (0..m * n)
        .map(|cell| {
            let (i, j) = (cell / n, cell % n);
            (0..k).map(|p| ((p * m + i) * (p * n + j)) as f32).sum()
        })
        .collect();
    let output = HostData::from_tensor_handle(&client, c.handle(), HostDataType::F32);
    let (_, expected) = TestInput::builder(client, shape![m, n])
        .custom(product)
        .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

// ---- summing step: both operands lined along K --------------------------------

/// `A·Bᵀ` off row-major `arange` operands: `lhs(i, p) = i·k + p`, `rhs(j, p) = j·k + p`.
fn summing_step_matmul_reference(m: usize, n: usize, k: usize) -> Vec<f32> {
    (0..m * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            (0..k).map(|p| ((i * k + p) * (j * k + p)) as f32).sum()
        })
        .collect()
}

/// Both operands lined along `K` with a scalar output: a step consumes a whole line, the block's
/// units are `K`-partials of one cell, and one horizontal sum collapses them. The rhs is declared
/// `[N, K]`, which puts its line on the contracted dimension.
///
/// `budget` sizes the block: too small for the shape and the rolled body runs, indexing its local
/// arrays at runtime.
fn check_summing_step(launcher: Launcher, (m, n, k): (usize, usize, usize), budget: usize) {
    let client = cubecl::test_device().client();
    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[N, K]))
        .untiled()
        .arange();
    // Poisoned, not zeroed: the kernel owns `out = A·Bᵀ` whatever the buffer held.
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 4),
        b.arg(&launcher, 4),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        one_cube(),
        None,
        launcher.partitioning().level(0),
        SoftwareMatmul::with_register_budget(budget),
        Semiring::SumProd,
        f32::elem_type_native(),
    );

    let output = HostData::from_tensor_handle(&client, c.handle(), HostDataType::F32);
    let (_, expected) = TestInput::builder(client, shape![m, n])
        .custom(summing_step_matmul_reference(m, n, k))
        .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

/// The 2-D nest at a summing step: four contracted values per `fma` instead of one.
#[test]
fn register_matmul_summing_step() {
    check_summing_step(lined_lhs_space(4, 4, 8), (4, 4, 8), 64);
}

/// [`register_matmul_folded_step`] with the block too big for the register budget: the same
/// numbers off the rolled body, whose local arrays are indexed at runtime.
#[test]
fn register_matmul_summing_step_rolled() {
    check_summing_step(lined_lhs_space(4, 4, 8), (4, 4, 8), 8);
}

/// The summing step through a promoted block. The rhs lines along `K`, so the block's lines are
/// one cell's partials, collapsed on drain rather than committed per visit; the sum never meets
/// the output between regions, hence [`a_promoted_folded_step_sums_wider_than_its_output`].
#[test]
fn register_matmul_promoted_summing_step() {
    check_promoted_summing_step(SoftwareMatmul::with_register_budget(64));
}

/// [`register_matmul_promoted_summing_step`] with the block opened for partials: each cell a line
/// of the run's products, a lane each, summed once at the drain rather than every step.
#[test]
fn register_matmul_promoted_partials_step() {
    check_promoted_summing_step(SoftwareMatmul::with_register_budget(64).partials());
}

/// A promoted block under `config` contracting two operands lined along `K` into a scalar output.
fn check_promoted_summing_step(config: SoftwareMatmul) {
    let client = cubecl::test_device().client();
    let (m, n, k) = (4usize, 4usize, 8usize);
    let launcher = lined_lhs_space(m, n, k);

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[N, K]))
        .untiled()
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    let dtype = f32::elem_type_native();
    promoted_matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 4),
        b.arg(&launcher, 4),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        config,
        Semiring::SumProd,
        dtype,
    );

    let output = HostData::from_tensor_handle(&client, c.handle(), HostDataType::F32);
    let (_, expected) = TestInput::builder(client, shape![m, n])
        .custom(summing_step_matmul_reference(m, n, k))
        .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

/// A half-precision output summing a long contraction a line a step: `4096` products of one. Summed
/// in its own element the cell stops at `2048`, where one more product falls under half its spacing
/// and rounds away; carried in `f32` across the walk and cast once on drain, it lands `4096`.
///
/// The property a weight stored along `K` needs from a register block, the summing step being
/// the only way such a weight contracts.
#[test]
fn a_promoted_summing_step_sums_wider_than_its_output() {
    check_a_promoted_step_sums_wider_than_its_output(SoftwareMatmul::with_register_budget(64));
}

/// [`a_promoted_summing_step_sums_wider_than_its_output`] with the block opened for partials: the
/// lanes are summed at the drain in `f32`, before the cast down to the output's `f16`.
#[test]
fn a_promoted_partials_step_sums_wider_than_its_output() {
    check_a_promoted_step_sums_wider_than_its_output(
        SoftwareMatmul::with_register_budget(64).partials(),
    );
}

/// A `1x1` cell of an `f16` output summing `4096` products of one in `f32` under `config`.
fn check_a_promoted_step_sums_wider_than_its_output(config: SoftwareMatmul) {
    let client = cubecl::test_device().client();
    let (m, n, k) = (1usize, 1usize, 4096usize);
    let launcher = lined_lhs_space(m, n, k);
    let out = f16::elem_type_native();
    let acc = f32::elem_type_native();

    let ones = vec![1.0f32; k];
    let (a, _) = TestInput::builder(client.clone(), shape![m, k])
        .dtype(out)
        .custom(ones.clone())
        .generate_with_f32_host_data();
    let (b, _) = TestInput::builder(client.clone(), shape![n, k])
        .dtype(out)
        .custom(ones)
        .generate_with_f32_host_data();
    let c = TestInput::builder(client.clone(), shape![m, n])
        .dtype(out)
        .zeros()
        .generate_without_host_data();

    promoted_matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        TileTensorLaunch::new(
            a.binding().into_tensor_arg(),
            out,
            4,
            TileSpec::direct(&[M, K]),
        ),
        TileTensorLaunch::new(
            b.binding().into_tensor_arg(),
            out,
            4,
            TileSpec::direct(&[N, K]),
        ),
        TileTensorLaunch::new(
            c.clone().binding().into_tensor_arg(),
            out,
            1,
            TileSpec::direct(&[M, N]),
        ),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        config,
        Semiring::SumProd,
        acc,
    );

    let got = HostData::from_tensor_handle(&client, c, HostDataType::F32);
    let have = got.get_f32(&[0, 0]);
    assert!(
        have == k as f32,
        "an f16 cell summed in f32 holds {k}, got {have}"
    );
}

/// The N-D nest at a summing step: two contracted dimensions, both operands lined along the faster
/// of them. The reduce nest steps by the served width, so each step lands on a line start.
#[test]
fn register_matmul_summing_step_two_contracted_dimensions() {
    let client = cubecl::test_device().client();
    let (m, n, k1, k2) = (4usize, 4usize, 2usize, 4usize);
    let k = k1 * k2;
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k1), (K2, k2)]),
            Levels::leaf(&[(M, m), (N, n), (K, k1), (K2, k2)])
                .walk_every(&[M, N, K, K2])
                .build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K, K2]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[N, K, K2]))
        .untiled()
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 4),
        b.arg(&launcher, 4),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        one_cube(),
        None,
        launcher.partitioning().level(0),
        SoftwareMatmul::with_register_budget(64),
        Semiring::SumProd,
        f32::elem_type_native(),
    );

    let output = HostData::from_tensor_handle(&client, c.handle(), HostDataType::F32);
    let (_, expected) = TestInput::builder(client, shape![m, n])
        .custom(summing_step_matmul_reference(m, n, k))
        .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

// ---- the sub-plane reduction: UnitShare::Group --------------------------------------

/// The nest a rows-in-flight one-row product cuts: the plane splits into aligned groups of
/// `group_units`, each group owning one output row and its units interleaving `K` between them.
/// Every unit holds a *partial* of the row, so the drain is a segmented reduction:
/// `UnitShare::Group`, not `Plane`.
///
/// `groups == 1` is the same nest at `UnitShare::Plane`, which is the case already covered; the
/// point here is a plane carrying several cells at once.
fn unit_group_reduce_space(
    plane_size: usize,
    group_units: usize,
    edge: usize,
    n: usize,
) -> Launcher {
    let groups = plane_size / group_units;
    implied(
        &cubecl::test_device().client(),
        Partitioning::new(
            Space::new(&[(M, groups), (N, n), (K, group_units * edge)]),
            Levels::leaf(&[(M, 1), (K, edge)])
                .units(&[(M, groups), (K, group_units)])
                .interleaved(K)
                .build(),
        ),
        Form::Static,
    )
}

/// The memory-backed leaf over the segmented reduction, the control for
/// [`register_matmul_promoted_unit_group_fold`]. If this one fails the space itself is wrong and
/// the promoted result proves nothing.
#[test]
fn register_matmul_unit_group_reduce() {
    let client = cubecl::test_device().client();
    let plane_units = client.properties().hardware.plane_size_max as usize;
    let (group_units, edge, n) = (8usize, 4usize, 1usize);
    // A reduction over unit groups needs a plane that holds at least one whole group.
    if skip_unless_plane_holds(&client, group_units as u32) {
        return;
    }
    let (groups, k) = (plane_units / group_units, group_units * edge);
    let m = groups;
    let launcher = unit_group_reduce_space(plane_units, group_units, edge, n);

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        one_cube(),
        None,
        launcher.partitioning().level(0),
        SoftwareMatmul::with_register_budget(edge * n),
        Semiring::SumProd,
        f32::elem_type_native(),
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

/// The same segmented reduction through a **promoted** accumulator.
///
/// The case no other test covers: every promoted test here reduces either nothing (`Whole`) or the
/// whole plane (`Plane`). A plane carrying one cell per group has to reduce within each group and
/// let each group's first unit write *its own row*.
///
/// The rows a group owns are what the `M` cut hands it, which a block built before the walk
/// descends has to be told rather than assume.
#[test]
fn register_matmul_promoted_unit_group_reduce() {
    let client = cubecl::test_device().client();
    let plane_units = client.properties().hardware.plane_size_max as usize;
    let (group_units, edge, n) = (8usize, 4usize, 1usize);
    // A reduction over unit groups needs a plane that holds at least one whole group.
    if skip_unless_plane_holds(&client, group_units as u32) {
        return;
    }
    let (groups, k) = (plane_units / group_units, group_units * edge);
    let (m, dtype) = (groups, f32::elem_type_native());
    let launcher = unit_group_reduce_space(plane_units, group_units, edge, n);

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    promoted_matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        SoftwareMatmul::with_register_budget(edge * n),
        Semiring::SumProd,
        dtype,
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

/// The one-row product's own layout, promoted: a plane split into groups, each owning a row, its
/// units interleaving `K`, and the weight stored along `K` lining both operands along the
/// contraction. Every unit's block is one line of partials, so the drain reduces line then group
/// and writes once.
///
/// The memory-backed leaf does both reductions per visit and rounds the cell at each; a
/// half-precision cell rounds away the walk that way, so this is the block a half-precision one-row
/// product runs in.
#[test]
fn register_matmul_promoted_summing_step_unit_group_reduce() {
    let client = cubecl::test_device().client();
    let plane_units = client.properties().hardware.plane_size_max as usize;
    let (group_units, edge, n) = (8usize, 4usize, 1usize);
    // A reduction over unit groups needs a plane that holds at least one whole group.
    if skip_unless_plane_holds(&client, group_units as u32) {
        return;
    }
    let (groups, k) = (plane_units / group_units, group_units * edge);
    let (m, dtype) = (groups, f32::elem_type_native());
    let launcher = unit_group_reduce_space(plane_units, group_units, edge, n);

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[N, K]))
        .untiled()
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    promoted_matmul_in_place::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, edge),
        b.arg(&launcher, edge),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        SoftwareMatmul::with_register_budget(edge * n),
        Semiring::SumProd,
        dtype,
    );

    let output = HostData::from_tensor_handle(&client, c.handle(), HostDataType::F32);
    let (_, expected) = TestInput::builder(client, shape![m, n])
        .custom(summing_step_matmul_reference(m, n, k))
        .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

// ---- the cmma K walk ----------------------------------------------------------------

/// A matmul through tensor cores with a K walk: the kernel opens the accumulator fragment, the
/// staged K regions accumulate into it, and the drain to gmem is the epilogue. Tensor-core
/// only: run with `cargo test-metal`.
#[test]
fn cmma_matmul_staged_k_walk() {
    check_cmma_matmul_k_walk(16, 1, 1, StageLayout::Tiled);
}

/// The double-buffered variant: four K regions rotating through two smem slots, the
/// accumulator fragment resident across all of them.
#[test]
fn cmma_matmul_double_buffered_k_walk() {
    check_cmma_matmul_k_walk(32, 2, 1, StageLayout::Tiled);
}

/// An odd region total (three K stages): the loop leaves the last region primed in slot 0;
/// the epilogue must publish and consume it.
#[test]
fn cmma_matmul_double_buffered_odd_k_walk() {
    check_cmma_matmul_k_walk(24, 2, 1, StageLayout::Tiled);
}

/// The K walk staged into a plain strided stage:
/// the cmma window transport reads through the layout stack either way.
#[test]
fn cmma_matmul_staged_k_walk_strided_stage() {
    check_cmma_matmul_k_walk(16, 1, 1, StageLayout::Strided);
}

/// The staged cmma K walk with operands served in 2-wide lines: the cooperative fill
/// moves lines, the cmma transport addresses the scalar buffer underneath.
#[test]
fn cmma_matmul_staged_k_walk_vectorized() {
    check_cmma_matmul_k_walk(16, 1, 2, StageLayout::Tiled);
}

/// The staged cmma K walk with the rhs stored `{N, K}`: the stage keeps that order and the `B`
/// fragment loads col-major off it, so a weight contiguous along the contraction is staged in
/// its own lines. Double-buffered, so the stages' prefetch moves that order too.
#[test]
fn cmma_matmul_double_buffered_k_walk_transposed_rhs() {
    check_cmma_matmul_k_walk_with(32, 2, 1, StageLayout::Tiled, Transposed::Rhs);
}

/// The staged cmma K walk with the lhs stored `{K, M}`: the `A` fragment loads col-major off a
/// stage whose trailing dimension is its rows, as a score kept keys first is read by a product
/// whose rows are the queries.
#[test]
fn cmma_matmul_double_buffered_k_walk_transposed_lhs() {
    check_cmma_matmul_k_walk_with(32, 2, 1, StageLayout::Tiled, Transposed::Lhs);
}

/// Both operands stored along the output's dimensions, `{K, M}` and `{N, K}`, as a weight
/// gradient's are: a strided stage read straight by the `A` and `B` fragments, both col-major.
#[test]
fn cmma_matmul_staged_k_walk_transposed_operands() {
    check_cmma_matmul_k_walk_with(16, 1, 1, StageLayout::Strided, Transposed::Both);
}

/// A plane holding a tile wider than any instruction, its nest stating no instruction: the tile
/// cuts the plane's `16 × 32` into the calls of the instruction it picks (`8 × 8` cells on Metal),
/// and the drain lays each cell where it lies.
#[test]
fn a_plane_tile_wider_than_its_instruction_is_cut_by_the_tile() {
    let client = cubecl::test_device().client();
    if !require_cmma_8x8x8_f32(&client) {
        return;
    }

    let (m, n, k) = (16usize, 32usize, 32usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, m), (N, n), (K, 8)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );
    for layout in [StageLayout::Strided, StageLayout::Tiled] {
        for v in [1, 4] {
            let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
                .untiled()
                .arange();
            let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
                .untiled()
                .arange();
            // Poisoned, not zeroed: the kernel zeroes the accumulator.
            let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
                .untiled()
                .uniform(4242, 10., 100.);
            cmma_matmul_k_walk::launch(
                &client,
                launcher.cube_count(),
                launcher.cube_dim(),
                a.arg(&launcher, v),
                b.arg(&launcher, v),
                c.arg(&launcher, v),
                launcher.partitioning_arg(),
                launcher.partitioning().level(0),
                layout.storage(&launcher),
                1,
                f32::elem_type_native(),
            );
            assert_matmul_arange(&client, c.handle(), m, n, k);
        }
    }
}

/// A plane holding a tile deeper than any instruction, its nest stating no step of `K`: the tile
/// walks the plane's `32` of `K` in the steps of the instruction it picks (`8` deep on Metal, in
/// `f32`, which no fragment loads deeper) and cuts its `16 × 32` into that one's cells.
#[test]
fn a_plane_tile_deeper_than_its_instruction_is_walked_by_the_tile() {
    let client = cubecl::test_device().client();
    if !require_cmma_8x8x8_f32(&client) {
        return;
    }

    let (m, n, k) = (16usize, 32usize, 32usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, m), (N, n), (K, k)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );
    for layout in [StageLayout::Strided, StageLayout::Tiled] {
        for v in [1, 4] {
            let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
                .untiled()
                .arange();
            let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
                .untiled()
                .arange();
            // Poisoned, not zeroed: the kernel zeroes the accumulator.
            let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
                .untiled()
                .uniform(4242, 10., 100.);
            cmma_matmul_k_walk::launch(
                &client,
                launcher.cube_count(),
                launcher.cube_dim(),
                a.arg(&launcher, v),
                b.arg(&launcher, v),
                c.arg(&launcher, v),
                launcher.partitioning_arg(),
                launcher.partitioning().level(0),
                layout.storage(&launcher),
                1,
                f32::elem_type_native(),
            );
            assert_matmul_arange(&client, c.handle(), m, n, k);
        }
    }
}

/// The one level always stages, whatever its depth: a cmma leaf cannot consume the global inputs
/// directly, so the kernel first materializes them in shared memory.
fn check_cmma_matmul_k_walk(k: usize, depth: usize, v: usize, layout: StageLayout) {
    check_cmma_matmul_k_walk_with(k, depth, v, layout, Transposed::Neither)
}

/// Which operand of [`check_cmma_matmul_k_walk_with`] is stored with its axes swapped.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Transposed {
    Neither,
    /// The lhs stored `{K, M}`.
    Lhs,
    /// The rhs stored `{N, K}`.
    Rhs,
    /// The lhs stored `{K, M}` and the rhs `{N, K}`.
    Both,
}

/// [`check_cmma_matmul_k_walk`], one operand stored with its axes swapped as `transposed` says,
/// against the reference each storage order states over the same arange.
fn check_cmma_matmul_k_walk_with(
    k: usize,
    depth: usize,
    v: usize,
    layout: StageLayout,
    transposed: Transposed,
) {
    let client = cubecl::test_device().client();
    if !require_cmma_8x8x8_f32(&client) {
        return;
    }

    let (m, n, edge) = (8usize, 8usize, 8usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, edge), (N, edge), (K, edge)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );
    let storage = layout.storage(&launcher);

    let a_dimensions: &[Dimension] = match transposed {
        Transposed::Lhs | Transposed::Both => &[K, M],
        Transposed::Neither | Transposed::Rhs => &[M, K],
    };
    let a = TileInput::builder(&client, launcher.space().subspace(a_dimensions))
        .untiled()
        .arange();
    let b_dimensions: &[Dimension] = match transposed {
        Transposed::Rhs | Transposed::Both => &[N, K],
        Transposed::Neither | Transposed::Lhs => &[K, N],
    };
    let b = TileInput::builder(&client, launcher.space().subspace(b_dimensions))
        .untiled()
        .arange();
    // Poisoned, not zeroed: the kernel zeroes the accumulator fragment.
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    cmma_matmul_k_walk::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, v),
        b.arg(&launcher, v),
        c.arg(&launcher, v),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        storage,
        depth,
        f32::elem_type_native(),
    );
    let reference = match transposed {
        Transposed::Neither => return assert_matmul_arange(&client, c.handle(), m, n, k),
        Transposed::Rhs => summing_step_matmul_reference(m, n, k),
        // `a[i, p]` is the arange at `p * m + i`, `b[p, j]` at `p * n + j`.
        Transposed::Lhs => (0..m * n)
            .map(|idx| {
                let (i, j) = (idx / n, idx % n);
                (0..k).map(|p| ((p * m + i) * (p * n + j)) as f32).sum()
            })
            .collect(),
        // `a[i, p]` is the arange at `p * m + i`, `b[p, j]` at `j * k + p`.
        Transposed::Both => (0..m * n)
            .map(|idx| {
                let (i, j) = (idx / n, idx % n);
                (0..k).map(|p| ((p * m + i) * (j * k + p)) as f32).sum()
            })
            .collect(),
    };
    let output = HostData::from_tensor_handle(&client, c.handle(), HostDataType::F32);
    let (_, expected) = TestInput::builder(client, shape![m, n])
        .custom(reference)
        .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

/// [`cmma_matmul_k_walk`] as one body, launched at a register block of `registers` and, where
/// `None`, at the matrix instruction [`Tile::accumulator`] picks.
///
/// The whole of the difference between the two is the accumulator. Nothing below matches on it:
/// `mma` reads the staged operands the way that accumulator wants them.
#[cube(launch)]
fn staged_matmul_on_either_sum<E: Numeric>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    #[comptime] storage: StageStorage,
    #[comptime] depth: usize,
    #[comptime] registers: Option<SoftwareMatmul>,
    #[define(E)] _dtype: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    let acc = match registers {
        Some(config) => c.register_accumulator::<E>(&a, &b, config, Semiring::SumProd),
        None => c.accumulator::<E>(&a, &b, Semiring::SumProd),
    };
    let walk = space.over(&level);
    let mut stages = Stages::smem(
        &walk,
        &a,
        &b,
        storage,
        comptime!(crate::support::in_flight(depth)),
        None,
    );
    stages.walk(walk, |slot, region| {
        let mut acc_r = acc.at(region);
        slot.consume(|a_s, b_s| {
            acc_r.mma(a_s, b_s);
        });
    });
    acc.drained_into(&c);
}

/// A grid of manual-mma fragments over `f16` operands, the instruction a `16×8` leaf gets,
/// contracted out of a shared stage a slice of
/// `K` at a time: each slice loads the grid's `B` fragments once, two to one `ldmatrix`, beside
/// the `A` column. `B` is stored `{K, N}`, its fragments neighbours along the stage's columns, or
/// `{N, K}`, neighbours along its rows; both read back the host's product, small integers summed
/// exactly in `f32`.
#[test]
fn mma_grid_loads_b_fragments_two_at_a_time() {
    check_b_fragments_two_at_a_time(16);
}

/// The same at `16x8x8`, whose `B` fragment is one matrix, so a pair is an x2 load that the
/// plane's last sixteen units still hand an address to.
#[test]
fn mma_grid_loads_b_fragments_of_one_matrix_two_at_a_time() {
    check_b_fragments_two_at_a_time(8);
}

/// [`mma_grid_loads_b_fragments_two_at_a_time`] at an instruction `depth` deep along `K`.
fn check_b_fragments_two_at_a_time(depth: usize) {
    let client = cubecl::test_device().client();
    let (f16_ty, f32_ty) = (f16::elem_type_native(), f32::elem_type_native());
    let supported = client.properties().features.matmul.mma.iter().any(|cfg| {
        cfg.a_type == f16_ty
            && cfg.b_type == f16_ty
            && cfg.cd_type == f32_ty
            && (cfg.m, cfg.n, cfg.k as usize) == (16, 8, depth)
    }) && client
        .properties()
        .features
        .matmul
        .ldmatrix
        .contains(&f16_ty);
    if !supported {
        ValidationResult::Skipped(format!(
            "device offers no 16x8x{depth} f16 manual mma read by ldmatrix"
        ))
        .enforce();
        return;
    }

    let (m, n, k) = (32usize, 32usize, 32usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, 16), (N, 8), (K, depth)])
                .walk(&[(M, m / 16), (N, n / 8)])
                .walk(&[(K, k / depth)])
                .build(),
        ),
        Form::Static,
    );
    let a_at = |i: usize, p: usize| ((i * 3 + p) % 7) as f32 - 3.0;
    let b_at = |p: usize, j: usize| ((p * 5 + j) % 9) as f32 - 4.0;
    let operand =
        |shape: [usize; 2], dimensions: &[Dimension], value: &dyn Fn(usize, usize) -> f32| {
            let values = (0..shape[0] * shape[1])
                .map(|at| value(at / shape[1], at % shape[1]))
                .collect();
            let handle = TestInput::builder(client.clone(), shape![shape[0], shape[1]])
                .dtype(f16_ty)
                .custom(values)
                .generate_without_host_data();
            launcher
                .arg(handle.binding(), f16_ty)
                .dimensions(dimensions)
                .vectorize(1)
                .build()
                .unwrap_or_else(|decline| panic!("the operand binds: {decline}"))
                .arg()
        };
    let expected: Vec<f32> = (0..m * n)
        .map(|at| (0..k).map(|p| a_at(at / n, p) * b_at(p, at % n)).sum())
        .collect();
    for b_rows_along_k in [true, false] {
        let a = operand([m, k], &[M, K], &a_at);
        let b = match b_rows_along_k {
            true => operand([k, n], &[K, N], &b_at),
            false => operand([n, k], &[N, K], &|j, p| b_at(p, j)),
        };
        // Poisoned, not zeroed: the kernel zeroes the accumulator fragments.
        let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
            .untiled()
            .uniform(4242, 10., 100.);
        staged_matmul_on_either_sum::launch(
            &client,
            launcher.cube_count(),
            launcher.cube_dim(),
            a,
            b,
            c.arg(&launcher, 1),
            launcher.partitioning_arg(),
            launcher.partitioning().level(0),
            StageStorage::STRIDED,
            1,
            None,
            f32_ty,
        );
        let output = HostData::from_tensor_handle(&client, c.handle(), HostDataType::F32);
        let (_, reference) = TestInput::builder(client.clone(), shape![m, n])
            .custom(expected.clone())
            .generate_with_f32_host_data();
        assert_equals_approx(&output, &reference, 0.0).enforce();
    }
}

/// [`staged_matmul_on_either_sum`] with the stages' fill decoding packed operands into `decoded`.
#[cube(launch)]
fn staged_matmul_over_a_decoded_stage<E: Numeric>(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    #[comptime] decoded: Option<ElemType>,
    #[define(E)] _dtype: ElemType,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    let acc = c.accumulator::<E>(&a, &b, Semiring::SumProd);
    let walk = space.over(&level);
    let mut stages = Stages::smem(
        &walk,
        &a,
        &b,
        StageStorage::STRIDED,
        Pipelining::SINGLE,
        decoded,
    );
    stages.walk(walk, |slot, region| {
        let mut acc_r = acc.at(region);
        slot.consume(|a_s, b_s| {
            acc_r.mma(a_s, b_s);
        });
    });
    acc.drained_into(&c);
}

/// `A · Bᵀ` with `B` in `e4m3`, its rows contiguous along `K` and read sixteen at a time, decoded
/// by the stage's fill into `f16`: a stage line holds more cells than a fragment steps along `K`,
/// and every step reads its own cells of it.
#[test]
fn a_decoded_stage_wider_than_one_step_loads_every_step() {
    let client = cubecl::test_device().client();
    let (f16_ty, f32_ty) = (f16::elem_type_native(), f32::elem_type_native());
    let offers = |k: u32| {
        client.properties().features.matmul.mma.iter().any(|cfg| {
            cfg.a_type == f16_ty
                && cfg.b_type == f16_ty
                && cfg.cd_type == f32_ty
                && (cfg.m, cfg.n, cfg.k) == (16, 8, k)
        })
    };
    // A 16-deep instruction loads the leaf in one step, which starts on a line.
    if !offers(8) || offers(16) {
        ValidationResult::Skipped("device offers no 16x8x8 f16 manual mma alone".to_string())
            .enforce();
        return;
    }
    let lines = 16;
    if client.properties().hardware.max_vector_size < lines {
        ValidationResult::Skipped(format!("device vectors cap below {lines} values")).enforce();
        return;
    }

    let (m, n, k) = (32usize, 32usize, 32usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, 16), (N, 8), (K, 16)])
                .walk(&[(M, m / 16), (N, n / 8)])
                .walk(&[(K, k / 16)])
                .build(),
        ),
        Form::Static,
    );
    // Small integers and halves, every one exact in `e4m3`, so the sums are exact in `f32`.
    let a_at = |i: usize, p: usize| ((i * 3 + p) % 7) as f32 - 3.0;
    let b_at = |j: usize, p: usize| (((p * 5 + j) % 9) as f32 - 4.0) / 2.0;
    let a_values = (0..m * k).map(|at| a_at(at / k, at % k)).collect();
    let a = TestInput::builder(client.clone(), shape![m, k])
        .dtype(f16_ty)
        .custom(a_values)
        .generate_without_host_data();
    let bytes: Vec<u8> = (0..n * k)
        .map(|at| cubecl_common::e4m3::from_f32(b_at(at / k, at % k)).to_bits())
        .collect();
    let words: Vec<u32> = bytes
        .chunks(4)
        .map(|word| {
            word.iter()
                .enumerate()
                .fold(0u32, |acc, (j, &byte)| acc | (u32::from(byte) << (j * 8)))
        })
        .collect();
    let b = TensorHandle::new_contiguous(
        vec![n, k],
        client.create(cubecl::bytes::Bytes::from_elems(words)),
        u32::elem_type_native(),
    );
    let a = launcher
        .arg(a.binding(), f16_ty)
        .dimensions(&[M, K])
        .vectorize(1)
        .build()
        .unwrap_or_else(|decline| panic!("the operand binds: {decline}"));
    let b = launcher
        .arg(b.binding(), u32::elem_type_native())
        .dimensions(&[N, K])
        .packed(cubecl::ir::FloatKind::E4M3)
        .vectorize(lines)
        .build()
        .unwrap_or_else(|decline| panic!("the operand binds: {decline}"));
    // Poisoned, not zeroed: the kernel zeroes the accumulator fragments.
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);
    staged_matmul_over_a_decoded_stage::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(),
        b.arg(),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        Some(f16_ty),
        f32_ty,
    );
    let output = HostData::from_tensor_handle(&client, c.handle(), HostDataType::F32);
    let expected: Vec<f32> = (0..m * n)
        .map(|at| (0..k).map(|p| a_at(at / n, p) * b_at(at % n, p)).sum())
        .collect();
    let (_, reference) = TestInput::builder(client.clone(), shape![m, n])
        .custom(expected)
        .generate_with_f32_host_data();
    assert_equals_approx(&output, &reference, 0.0).enforce();
}

/// The staged body at a register block, which every device runs.
#[test]
fn one_staged_body_at_a_software_matmul() {
    check_staged_matmul_on_either_sum(Some(SOFTWARE_MATMUL));
}

/// The same body at the matrix instruction the accumulator picks, cmma on a device that offers
/// `8x8x8`.
///
/// The pair of tests is the claim: a kernel is written once, whatever its sum holds. Two tests
/// rather than one loop, so a device without tensor cores reports the cmma leg as skipped instead
/// of quietly running half the claim.
#[test]
fn one_staged_body_at_cmma() {
    let client = cubecl::test_device().client();
    if !require_cmma_8x8x8_f32(&client) {
        return;
    }
    check_staged_matmul_on_either_sum(None);
}

/// [`staged_matmul_on_either_sum`] against the arange reference, at whichever form.
fn check_staged_matmul_on_either_sum(registers: Option<SoftwareMatmul>) {
    let client = cubecl::test_device().client();
    let (m, n, k, edge) = (8usize, 8usize, 16usize, 8usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, edge), (N, edge), (K, edge)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );
    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    staged_matmul_on_either_sum::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        StageLayout::Tiled.storage(&launcher),
        1,
        registers,
        f32::elem_type_native(),
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

/// The multi-plane cmma stage: a double-buffered K walk fills a shared `16×8`/`8×16` stage
/// cooperatively (cyclic across the cube's 128 units), and a plane-partitioned inner level hands
/// each of the 4 planes an `8×8` fragment resident across all four K steps. Tensor-core only.
#[test]
fn cmma_matmul_plane_partitioned_stage() {
    let client = cubecl::test_device().client();
    if !require_cmma_8x8x8_f32(&client) {
        return;
    }

    let (m, n, k, edge) = (16usize, 16usize, 32usize, 8usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, edge), (N, edge), (K, edge)])
                .planes(&[(M, m / edge), (N, n / edge)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    // Poisoned, not zeroed: the kernel zeroes the accumulator fragment.
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    cmma_matmul_two_levels_planes::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        launcher.partitioning().level(1),
        2,
        f32::elem_type_native(),
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

/// [`cmma_matmul_plane_partitioned_stage`] over a `12×12` output its four `8×8` fragments overhang,
/// every operand bound through the launch, which masks the dimensions its tiles reach past: each
/// plane's fragment bounces through the plane's own window of scratch to land masked, the plane
/// meeting only itself at the bounce's barriers. Tensor-core only.
#[test]
fn cmma_matmul_plane_partitioned_stage_bounces_where_it_overhangs() {
    let client = cubecl::test_device().client();
    if !require_cmma_8x8x8_f32(&client) {
        return;
    }

    let (m, n, k, edge) = (12usize, 12usize, 32usize, 8usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, edge), (N, edge), (K, edge)])
                .planes(&[(M, m.div_ceil(edge)), (N, n.div_ceil(edge))])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    // Poisoned, not zeroed: the kernel zeroes the accumulator fragment, and a cell past the edge
    // written through would land on a cell of the next row.
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);
    let bind = |input: &TileInput, dimensions: &[Dimension]| {
        launcher
            .arg(input.handle().binding(), f32::elem_type_native())
            .dimensions(dimensions)
            .build()
            .unwrap()
    };
    let (a_op, b_op, c_op) = (bind(&a, &[M, K]), bind(&b, &[K, N]), bind(&c, &[M, N]));

    cmma_matmul_two_levels_planes::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a_op.arg(),
        b_op.arg(),
        c_op.arg(),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        launcher.partitioning().level(1),
        2,
        f32::elem_type_native(),
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

/// [`cmma_matmul_plane_partitioned_stage_bounces_where_it_overhangs`] at `16×16×16` `f16`
/// fragments summed in `f32`, the shape CUDA's tensor cores offer: a `24×24` output its four
/// planes' fragments overhang along `M`, `N` or both. Tensor-core only.
#[test]
fn cmma_matmul_plane_partitioned_stage_overhangs_at_f16_fragments() {
    let client = cubecl::test_device().client();
    let (operands, sum) = (f16::elem_type_native(), f32::elem_type_native());
    let offered = client.properties().features.matmul.cmma.iter().any(|cfg| {
        cfg.a_type == operands
            && cfg.b_type == operands
            && cfg.cd_type == sum
            && (cfg.m, cfg.n, cfg.k) == (16, 16, 16)
    });
    if !offered {
        ValidationResult::Skipped(
            "device has no 16x16x16 f16 cmma fragment summed in f32".to_string(),
        )
        .enforce();
        return;
    }

    let (m, n, k, edge) = (24usize, 24usize, 32usize, 16usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, edge), (N, edge), (K, edge)])
                .planes(&[(M, m.div_ceil(edge)), (N, n.div_ceil(edge))])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );

    // Small integers, exact in `f16`.
    let lhs: Vec<f32> = (0..m * k).map(|i| (i % 7) as f32 - 3.0).collect();
    let rhs: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 - 2.0).collect();
    let expected: Vec<f32> = (0..m * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            (0..k).map(|p| lhs[i * k + p] * rhs[p * n + j]).sum()
        })
        .collect();
    let (a, _) = TestInput::builder(client.clone(), shape![m, k])
        .dtype(operands)
        .custom(lhs)
        .generate_with_f32_host_data();
    let (b, _) = TestInput::builder(client.clone(), shape![k, n])
        .dtype(operands)
        .custom(rhs)
        .generate_with_f32_host_data();
    // Poisoned, not zeroed: the kernel zeroes the accumulator fragment, and a cell past the edge
    // written through would land on a cell of the next row.
    let (c, _) = TestInput::builder(client.clone(), shape![m, n])
        .uniform(4242, 10., 100.)
        .generate_with_f32_host_data();
    let bind = |handle: &TensorHandle, element, dimensions: &[Dimension]| {
        launcher
            .arg(handle.clone().binding(), element)
            .dimensions(dimensions)
            .build()
            .unwrap()
    };
    let (a_op, b_op, c_op) = (
        bind(&a, operands, &[M, K]),
        bind(&b, operands, &[K, N]),
        bind(&c, sum, &[M, N]),
    );

    cmma_matmul_two_levels_planes::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a_op.arg(),
        b_op.arg(),
        c_op.arg(),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        launcher.partitioning().level(1),
        2,
        sum,
    );
    let output = HostData::from_tensor_handle(&client, c, HostDataType::F32);
    let (_, expected) = TestInput::builder(client, shape![m, n])
        .custom(expected)
        .generate_with_f32_host_data();
    assert_equals_approx(&output, &expected, 1e-3).enforce()
}

/// The multi-fragment partition: each of the 4 planes owns a 2×2 partition of 8³ fragments,
/// resident across a double-buffered K walk; the fragment level reads the stage where it lies, so
/// the unrolled walk reloads operand fragments per execute (no restaging). Tensor-core only.
#[test]
fn cmma_matmul_multi_fragment_partition() {
    let client = cubecl::test_device().client();
    if !require_cmma_8x8x8_f32(&client) {
        return;
    }

    let (m, n, k) = (32usize, 32usize, 32usize);
    let (part, i, stage_k) = (16usize, 8usize, 16usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, i), (N, i), (K, i)])
                .walk(&[(M, part / i), (N, part / i), (K, stage_k / i)])
                .planes(&[(M, m / part), (N, n / part)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    // Poisoned, not zeroed: the kernel zeroes the accumulator fragments.
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    cmma_matmul_three_levels_planes_fragments::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        launcher.partitioning().level(1),
        launcher.partitioning().level(2),
        2,
        f32::elem_type_native(),
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

/// A plane's 2×2 partition contracted in one call matches walking its fragments by hand: the grid
/// walks the level below it, which steps `K` as well as the cells. Tensor-core only.
#[test]
fn cmma_matmul_partition_contracts_in_one_call() {
    check_cmma_matmul_partition_in_one_call(32, 16, FragmentLoads::Whole);
}

/// A plane's partition of one fragment contracted in one call steps `K` as a grid does: one
/// `8x8x8` fragment under a walk of two steps of `K`, never one fragment `16` deep, which a device
/// offering only `8x8x8` (Metal) fails to compile. Tensor-core only.
#[test]
fn cmma_matmul_one_fragment_partition_steps_k() {
    check_cmma_matmul_partition_in_one_call(16, 8, FragmentLoads::Whole);
}

/// **A walk of `K` steps under fragments loaded ahead is fenced step by step and sums the same.**
/// The partitions above, each step's instruction fenced from the next.
#[test]
fn cmma_matmul_steps_fenced_ahead_contract_the_same() {
    let ahead = FragmentLoads::Ahead { steps_ahead: 0 };
    check_cmma_matmul_partition_in_one_call(32, 16, ahead);
    check_cmma_matmul_partition_in_one_call(16, 8, ahead);
}

/// [`cmma_matmul_partition_in_one_call`] on an `m × m` output, `k = 32` staged `16` at a time,
/// each plane's partition `part` square, of `8x8x8` fragments, loaded as `fragments` says.
fn check_cmma_matmul_partition_in_one_call(m: usize, part: usize, fragments: FragmentLoads) {
    let client = cubecl::test_device().client();
    if !require_cmma_8x8x8_f32(&client) {
        return;
    }

    let (n, k) = (m, 32usize);
    let (i, stage_k) = (8usize, 16usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, i), (N, i), (K, i)])
                .walk(&[(M, part / i), (N, part / i), (K, stage_k / i)])
                .planes(&[(M, m / part), (N, n / part)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    // Poisoned, not zeroed: the kernel zeroes the accumulator fragments.
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    cmma_matmul_partition_in_one_call::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        launcher.partitioning().level(1),
        launcher.partitioning().level(2),
        2,
        fragments,
        f32::elem_type_native(),
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

/// A register budget as a level structure: a contraction-step walk (windowing only), an
/// N-walk loading one B fragment per step while the A column loads once above it, and an M-only
/// fragment walk below: sub-block partition selection and unrolled fragment walks. Tensor-core only
#[test]
fn cmma_matmul_staged_n_walk_partition() {
    let client = cubecl::test_device().client();
    if !require_cmma_8x8x8_f32(&client) {
        return;
    }

    let (m, n, k) = (32usize, 32usize, 32usize);
    let (part, i, stage_k) = (16usize, 8usize, 16usize);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, i), (N, i), (K, i)])
                .walk(&[(M, part / i), (N, 1), (K, 1)])
                .walk(&[(M, 1), (N, part / i), (K, 1)])
                .walk(&[(M, 1), (N, 1), (K, stage_k / i)])
                .planes(&[(M, m / part), (N, n / part)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );

    let a = TileInput::builder(&client, launcher.space().subspace(&[M, K]))
        .untiled()
        .arange();
    let b = TileInput::builder(&client, launcher.space().subspace(&[K, N]))
        .untiled()
        .arange();
    // Poisoned, not zeroed: the kernel zeroes the accumulator fragments.
    let c = TileInput::builder(&client, launcher.space().subspace(&[M, N]))
        .untiled()
        .uniform(4242, 10., 100.);

    cmma_matmul_five_levels::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a.arg(&launcher, 1),
        b.arg(&launcher, 1),
        c.arg(&launcher, 1),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        launcher.partitioning().level(1),
        launcher.partitioning().level(2),
        launcher.partitioning().level(3),
        launcher.partitioning().level(4),
        2,
        f32::elem_type_native(),
    );
    assert_matmul_arange(&client, c.handle(), m, n, k);
}

// ---- the quantized cmma K walk ----------------------------------------------------

// ---- Quantized A through the register (plain-ALU) leaf --------------------------------
//
// Every other quant matmul above runs on tensor cores and skips where cmma is absent, which is
// everywhere the memory-bound one-row product actually lives. These pin the other leaf.
//
// The staged kernel stages `A`'s *packed storage words* into smem, and the software instruction
// dequantizes each read out of smem: no f32 inflation of the stage, no promotion, no cmma, no
// i8 needed for the packed cases (the binding is a `u32`).

// ---- Quantized B (RHS) through the register leaf ---------------------------------------
//
// The one-row product's production shape: the *weight* is the streamed RHS at `(K, N) = (d_in,
// d_out)`, packed along `d_out` (the innermost dimension) with one scale per `(k, N-group)` block
// (`[1, bn]`); A stays float. The RHS's served width drives the accumulator's line width, so `C`
// launches at that width.

/// Software matmul with `split_edge: true`, `K` split across the plane's units, and overhanging `K`
/// so some lanes are in bounds while others are at the edge: `seed` and `commit` must remain
/// converged outside the edge-split branch.
#[cube(launch)]
fn unit_split_overhang_matmul_kernel(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let mut c = c.tile_mut(&space);
    c.zero();
    for region in space.over(&level) {
        let mut c_region = c.at(&region).accumulating(
            comptime!(SoftwareMatmul::with_register_budget(16).split_edge()),
            Semiring::SumProd,
        );
        c_region.mma(&a.at(&region), &b.at(&region));
    }
}

#[test]
fn unit_split_overhang_matmul_converges_across_edge_split() {
    let client = cubecl::test_device().client();
    let plane_size = client.properties().hardware.plane_size_max as usize;
    let (m, n, kr) = (2usize, 2usize, 2usize);
    // The first half of the units' `kr`-long runs lie in bounds, the next straddles the edge and
    // the rest lie past it, at a plane of 32 and of 64 alike.
    let k = (plane_size / 2) * kr + 1;

    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(K, kr)]).units(&[(K, plane_size)]).build(),
        ),
        Form::Static,
    );

    let f32_ty = f32::elem_type_native();
    let (a_handle, a_data) = TestInput::builder(client.clone(), shape![m, k])
        .dtype(f32_ty)
        .uniform(11, -1.0, 1.0)
        .generate_with_f32_host_data();
    let (b_handle, b_data) = TestInput::builder(client.clone(), shape![k, n])
        .dtype(f32_ty)
        .uniform(13, -1.0, 1.0)
        .generate_with_f32_host_data();
    let c_handle = TestInput::builder(client.clone(), shape![m, n])
        .dtype(f32_ty)
        .zeros()
        .generate_without_host_data();

    let a_bound = launcher
        .arg(a_handle.binding(), f32_ty)
        .dimensions(&[M, K])
        .vectorize(1)
        .build()
        .unwrap();
    let b_bound = launcher
        .arg(b_handle.binding(), f32_ty)
        .dimensions(&[K, N])
        .vectorize(1)
        .build()
        .unwrap();
    let c_bound = launcher
        .arg(c_handle.clone().binding(), f32_ty)
        .dimensions(&[M, N])
        .vectorize(1)
        .build()
        .unwrap();

    unit_split_overhang_matmul_kernel::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a_bound.arg(),
        b_bound.arg(),
        c_bound.arg(),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
    );

    let got = HostData::from_tensor_handle(&client, c_handle, HostDataType::F32);
    for i in 0..m {
        for j in 0..n {
            let want: f32 = (0..k)
                .map(|p| a_data.get_f32(&[i, p]) * b_data.get_f32(&[p, j]))
                .sum();
            assert!(
                (got.get_f32(&[i, j]) - want).abs() < 1e-3,
                "mismatch at ({i}, {j}): got {}, want {want}",
                got.get_f32(&[i, j])
            );
        }
    }
}
