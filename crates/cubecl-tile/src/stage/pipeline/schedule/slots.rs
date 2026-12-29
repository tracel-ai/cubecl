//! [`SlotWalker`]: every waiting stage in a slot of its own.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::stage::pipeline::slot::slot_before;
use cubecl::prelude::*;

use super::laps::{lap_count, run_laps, steady_laps};
use super::slot_filler::{Reach, SlotFiller, SlotFillerExpand};
use crate::space::region::Region;
use crate::space::walk::base::Walk;
use crate::stage::pipeline::base::Stages;
use crate::stage::pipeline::payload::base::Payload;
use crate::stage::pipeline::slot::{FIRST_SLOT, Slot};

/// Walks stages whose every waiting stage sits in a slot of its own, each filled `in_flight - 1`
/// regions ahead of the region that reads it: a prologue, laps prefetching one region ahead, and
/// the last laps draining, publishing.
pub struct SlotWalker;

#[cube]
impl SlotWalker {
    /// Walk `walk`'s regions over `stages`, each slot filled by `filler`, `compute` consuming
    /// each region from its slot.
    pub fn walk<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: Walk,
        mut compute: impl FnMut(&mut Slot<P>, &Region),
    ) {
        let depth = stages.depth();
        let total = walk.total();

        SlotWalker::fill_fixed_operands::<P>(&walk, stages);

        #[unroll]
        for slot in 0..comptime!(depth - 1) {
            if slot < total {
                SlotWalker::fill_ahead::<P, F>(stages, filler, &walk, slot);
            }
        }

        let laps = lap_count(total, depth);
        // Over a run ([`Walk::run`]) the steady laps leave its last region to the last laps and
        // fill unchecked.
        let run = walk.run();
        let held_back = comptime!(run.map_or(0usize, |_| 1usize));
        let reach = comptime!(run.map_or(Reach::Walked, |_| Reach::InsideRuns));
        let steady = SlotWalker::steady_ahead_laps::<P, F>(
            stages,
            filler,
            &walk,
            total,
            held_back,
            reach,
            &mut compute,
        );
        run_laps(steady, laps, walk.unroll(), |lap| {
            SlotWalker::last_lap::<P, F>(stages, filler, &walk, total, lap, &mut compute)
        });
    }

    /// Fill every slot's fixed operands from the walk's first region, where any has one.
    fn fill_fixed_operands<P: Payload<P> + Clone + CubeType<ExpandType: Clone>>(
        walk: &Walk,
        stages: &mut Stages<P>,
    ) {
        let fixed = stages.has_fixed();
        if comptime!(fixed) {
            SlotWalker::fill_fixed_from_first::<P>(walk, stages);
        }
    }

    /// Fill every slot's fixed operands from the walk's first region.
    fn fill_fixed_from_first<P: Payload<P> + Clone + CubeType<ExpandType: Clone>>(
        walk: &Walk,
        stages: &mut Stages<P>,
    ) {
        let first = walk.region(FIRST_SLOT);
        #[unroll]
        for slot in 0..stages.depth() {
            stages.fill_fixed(slot, &first);
        }
    }

    /// Fill slot `slot` with the walk's region `slot`, before the first lap.
    fn fill_ahead<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        #[comptime] slot: usize,
    ) {
        let region = walk.region(slot);
        filler.fill(stages, slot, &region, Reach::Walked);
    }

    /// The laps whose every region has the one `depth - 1` ahead to fill, `held_back` regions
    /// short of the walk's end, run with no branch around the fill, so what it computes that no
    /// lap changes (each unit's place in the stage) leaves the loop; the last laps keep the
    /// branches and the regions held back. One slot fills the region it contracts, so it has
    /// steady laps only where a region is held back. How many ran.
    fn steady_ahead_laps<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        total: usize,
        #[comptime] held_back: usize,
        #[comptime] reach: Reach,
        compute: impl FnMut(&mut Slot<P>, &Region),
    ) -> usize {
        let depth = stages.depth();
        let ahead = comptime!(depth - 1 + held_back);
        if ahead == 0 {
            0usize.runtime()
        } else {
            SlotWalker::steady_ahead::<P, F>(stages, filler, walk, total, ahead, reach, compute)
        }
    }

    /// [`steady_ahead_laps`](SlotWalker::steady_ahead_laps) where a region is `ahead` of the one
    /// contracted.
    fn steady_ahead<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        total: usize,
        #[comptime] ahead: usize,
        #[comptime] reach: Reach,
        mut compute: impl FnMut(&mut Slot<P>, &Region),
    ) -> usize {
        let depth = stages.depth();
        let steady = steady_laps(total, ahead, depth);
        run_laps(0usize, steady, walk.unroll(), |lap| {
            SlotWalker::steady_lap::<P, F>(stages, filler, walk, lap, reach, &mut compute)
        });
        steady
    }

    /// Steady lap `lap`: each region fills the one `depth - 1` ahead, unchecked, then contracts.
    fn steady_lap<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        lap: usize,
        #[comptime] reach: Reach,
        mut compute: impl FnMut(&mut Slot<P>, &Region),
    ) {
        let depth = stages.depth();
        #[unroll]
        for j in 0..depth {
            let region_idx = lap.times(depth).plus(j);
            let prefetch = walk.region(region_idx.plus(comptime!(depth - 1)));
            filler.fill(stages, comptime!(slot_before(j, depth)), &prefetch, reach);
            // One slot: the fill is the region contracted next, published before it is read.
            if comptime!(depth == 1) {
                stages.publish_slot(FIRST_SLOT);
            }
            let region = walk.region(region_idx);
            compute(stages.placed_slot(j, &region), &region);
        }
    }

    /// Last lap `lap`, where the walk runs out under it: each region of one slot filled where it
    /// is contracted, of a ring filled `depth - 1` ahead where the walk holds that one.
    fn last_lap<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        total: usize,
        lap: usize,
        mut compute: impl FnMut(&mut Slot<P>, &Region),
    ) {
        let depth = stages.depth();
        #[unroll]
        for j in 0..depth {
            let region_idx = lap.times(depth).plus(j);
            if comptime!(depth == 1) {
                SlotWalker::one_slot_step::<P, F>(stages, filler, walk, region_idx, &mut compute);
            } else {
                SlotWalker::ring_step::<P, F>(
                    stages,
                    filler,
                    walk,
                    j,
                    region_idx,
                    total,
                    &mut compute,
                );
            }
        }
    }

    /// One region of a last lap over one slot: fill it, publish it, then contract it.
    fn one_slot_step<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        region_idx: usize,
        mut compute: impl FnMut(&mut Slot<P>, &Region),
    ) {
        let region = walk.region(region_idx);
        filler.fill(stages, FIRST_SLOT, &region, Reach::Walked);
        stages.publish_slot(FIRST_SLOT);
        compute(stages.placed_slot(FIRST_SLOT, &region), &region);
    }

    /// Region `region_idx`, read from slot `j`, of a last lap over a ring of slots: fill the
    /// region `depth - 1` ahead where the walk holds it, else publish slot `j`, then contract the
    /// region where the walk of `total` holds it.
    fn ring_step<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        #[comptime] j: usize,
        region_idx: usize,
        total: usize,
        mut compute: impl FnMut(&mut Slot<P>, &Region),
    ) {
        let depth = stages.depth();
        let ahead = region_idx.plus(comptime!(depth - 1));
        let prefetching = ahead < total;
        let in_walk = region_idx < total;
        SlotWalker::prefetch_or_publish::<P, F>(
            stages,
            filler,
            walk,
            j,
            ahead,
            prefetching,
            in_walk,
        );
        // Compute is emitted once, after the fill branch, keeping its accumulator live.
        if in_walk {
            SlotWalker::contract_region::<P>(stages, walk, j, region_idx, &mut compute);
        }
    }

    /// Fill region `ahead` into the slot before `j` where `prefetching`; else, draining, no fill
    /// follows, so publish slot `j` where the walk holds its region.
    #[allow(clippy::too_many_arguments)]
    fn prefetch_or_publish<
        P: Payload<P> + Clone + CubeType<ExpandType: Clone>,
        F: SlotFiller<P>,
    >(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        #[comptime] j: usize,
        ahead: usize,
        prefetching: bool,
        in_walk: bool,
    ) {
        if prefetching {
            SlotWalker::prefetch::<P, F>(stages, filler, walk, j, ahead);
        } else {
            SlotWalker::publish_in_walk::<P>(stages, j, in_walk);
        }
    }

    /// Fill region `ahead` into the slot before `j`.
    fn prefetch<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        #[comptime] j: usize,
        ahead: usize,
    ) {
        let depth = stages.depth();
        let prefetch = walk.region(ahead);
        filler.fill(
            stages,
            comptime!(slot_before(j, depth)),
            &prefetch,
            Reach::Walked,
        );
    }

    /// Publish slot `j` where `in_walk`.
    fn publish_in_walk<P: Payload<P> + Clone + CubeType<ExpandType: Clone>>(
        stages: &mut Stages<P>,
        #[comptime] j: usize,
        in_walk: bool,
    ) {
        if in_walk {
            stages.publish_slot(j);
        }
    }

    /// Contract region `region_idx` out of slot `j`.
    fn contract_region<P: Payload<P> + Clone + CubeType<ExpandType: Clone>>(
        stages: &mut Stages<P>,
        walk: &Walk,
        #[comptime] j: usize,
        region_idx: usize,
        mut compute: impl FnMut(&mut Slot<P>, &Region),
    ) {
        let region = walk.region(region_idx);
        compute(stages.placed_slot(j, &region), &region);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    extern crate cubecl as cubecl_runtime;
    use cubecl::ir::TargetProperties;

    use crate::space::dimension::Dimension;
    use crate::space::partition::base::Partitioning;
    use crate::space::partition::levels::Levels;
    use crate::stage::base::StageStorage;
    use crate::stage::pipeline::pipelining::Pipelining;
    use crate::{Grid, Launcher, Space, TileTensor};

    const Q: Dimension = Dimension(0);
    const S: Dimension = Dimension(1);

    const TILE_S: usize = 16;
    const CUBES_S: usize = 4;
    const CAPACITY_S: usize = 256;
    const POISON: f32 = 10_000.0;

    #[cube(launch, create_dummy_kernel)]
    fn interleaved_staged_sum(
        input: &TileTensor<'_>,
        partials: &mut [f32],
        space: Partitioning,
        attended: usize,
        #[comptime] pipelining: Pipelining,
        #[comptime] over_run: bool,
    ) {
        let input = input.tile(&space).within(S, 0usize, attended);
        let root_walk = space.walk();
        let walk = match over_run {
            true => root_walk.over_run(S),
            false => root_walk,
        };
        let total_tiles = attended.div_ceil(TILE_S);
        let slot = CUBE_POS_Y as usize;
        let visible_steps = if slot < total_tiles {
            (total_tiles - 1 - slot) / CUBES_S + 1
        } else {
            0usize
        };
        let walk = walk.range(0usize, visible_steps);
        let mut stages =
            Stages::smem_single(&walk, &input, StageStorage::STRIDED, pipelining, None);
        let mut sum = 0.0f32;
        stages.walk(walk, |slot, _region| {
            let staged = slot.data();
            let view = staged.fragment_matrix_packed::<f32, Const<1>>(1usize, TILE_S);
            if UNIT_POS == 0 {
                for i in 0..TILE_S {
                    sum += view.read((0u32, i as u32)).extract(0usize);
                }
            }
        });
        if UNIT_POS == 0 {
            let q = CUBE_POS_X as usize;
            partials[q * CUBES_S + slot] = sum;
        }
    }

    fn interleaved_launcher(client: &Client, rows: usize, units: u32) -> Launcher {
        let space = Space::new(&[(Q, rows), (S, CAPACITY_S)]);
        let levels = Levels::leaf(&[(Q, 1), (S, TILE_S)])
            .cubes(&[Q, S])
            .across(S, CUBES_S)
            .interleaved(S)
            .build();
        let partitioning = Partitioning::new(space.clone(), levels);
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: CubeDim::new_1d(units),
        };
        Launcher::new(client, partitioning, &space, grid).unwrap()
    }

    fn run_interleaved_case(attended: usize, pipelining: Pipelining, over_run: bool) -> Vec<f32> {
        let client = cubecl_runtime::test_device().client();
        let rows = 2usize;
        let mut host = vec![POISON; rows * CAPACITY_S];
        for q in 0..rows {
            for s in 0..attended {
                host[q * CAPACITY_S + s] = ((q + 1) * 1000 + s + 1) as f32;
            }
        }
        let input = cubecl_runtime::std::tensor::TensorHandle::new(
            client.create_from_slice(f32::as_bytes(&host)),
            vec![rows, CAPACITY_S],
            vec![CAPACITY_S, 1],
            f32::elem_type_native(),
        );
        let out_handle = client.empty(rows * CUBES_S * core::mem::size_of::<f32>());

        let launcher = interleaved_launcher(&client, rows, 16);
        let input_arg = launcher
            .arg(input.binding(), f32::elem_type_native())
            .dimensions(&[Q, S])
            .vectorize(1)
            .build()
            .unwrap()
            .arg();

        interleaved_staged_sum::launch(
            &client,
            launcher.cube_count(),
            launcher.cube_dim(),
            input_arg,
            unsafe { BufferArg::from_raw_parts(out_handle.clone(), rows * CUBES_S) },
            launcher.partitioning_arg(),
            attended,
            pipelining,
            over_run,
        );

        let bytes = client.read_one(out_handle).expect("read output");
        f32::from_bytes(&bytes).to_vec()
    }

    fn expected_interleaved_partials(rows: usize, attended: usize) -> Vec<f32> {
        let mut expected = vec![0.0f32; rows * CUBES_S];
        for q in 0..rows {
            for s in 0..attended {
                let tile = s / TILE_S;
                let slot = tile % CUBES_S;
                expected[q * CUBES_S + slot] += ((q + 1) * 1000 + s + 1) as f32;
            }
        }
        expected
    }

    #[test]
    fn interleaved_over_run_matches_exact_sums_for_multiple_and_tail_extents() {
        let extents = [0, 5, 16, 21, 64, 70, 128, 135, 256];
        for pipelining in [Pipelining::SINGLE, Pipelining::DOUBLE, Pipelining::TRIPLE] {
            for attended in extents {
                let actual = run_interleaved_case(attended, pipelining, true);
                let expected = expected_interleaved_partials(2, attended);
                assert_eq!(
                    actual, expected,
                    "interleaved over_run mismatch for attended={attended}, pipelining={pipelining:?}"
                );
            }
        }
    }

    #[test]
    fn interleaved_over_run_emits_unchecked_steady_fill_and_checked_tail() {
        let client = cubecl_runtime::test_device().client();
        let rows = 2usize;
        let input = cubecl_runtime::std::tensor::TensorHandle::new(
            client.empty(rows * CAPACITY_S * core::mem::size_of::<f32>()),
            vec![rows, CAPACITY_S],
            vec![CAPACITY_S, 1],
            f32::elem_type_native(),
        );
        let out_handle = client.empty(rows * CUBES_S * core::mem::size_of::<f32>());
        let launcher = interleaved_launcher(&client, rows, 16);

        let expand = |over_run: bool| {
            let input_arg = launcher
                .arg(input.clone().binding(), f32::elem_type_native())
                .dimensions(&[Q, S])
                .vectorize(1)
                .build()
                .unwrap()
                .arg();
            let kernel = interleaved_staged_sum::create_dummy_kernel(
                Arc::new(client.properties().clone()),
                Arc::new(TargetProperties::default()),
                launcher.cube_count(),
                launcher.cube_dim(),
                input_arg,
                unsafe { BufferArg::from_raw_parts(out_handle.clone(), rows * CUBES_S) },
                launcher.partitioning_arg(),
                135usize,
                Pipelining::DOUBLE,
                over_run,
            );
            kernel.define().body.to_string()
        };

        let walked_ir = expand(false);
        let over_run_ir = expand(true);
        // `over_run` holds back the last step to the checked tail and removes the `Boundary::Zero`
        // guard (`select`) from the steady-lap fills.
        assert_ne!(walked_ir, over_run_ir);
        assert!(
            over_run_ir.matches("select").count() < walked_ir.matches("select").count(),
            "expected over_run to drop steady-lap bounds checks: over_run={}, walked={}",
            over_run_ir.matches("select").count(),
            walked_ir.matches("select").count(),
        );
    }
}
