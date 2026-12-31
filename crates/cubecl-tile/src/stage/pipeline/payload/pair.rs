//! The two-operand payload: what a contraction's slots hold.

use cubecl::prelude::*;

use crate::space::partition::level::Level;
use crate::space::region::Region;
use crate::stage::pipeline::plan::Refill;
use crate::stage::pipeline::room::RingFill;
use crate::stage::rendezvous::base::Meeting;
use crate::tile::base::Tile;
use crate::tile::kind::base::TileKindExpand;
use crate::tile::kind::memory::stage::StageOwner;

use super::base::{
    Payload, PayloadExpand, StageOperand, StageRequest, StageSpec, bring_if_refilled,
    moved_by_lowering, stage_bytes_of, stage_one,
};
use crate::stage::pipeline::base::ring_fill_of;

/// Which operands of a contraction its slots stage. One not staged is read where it lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StagedOperands {
    Both,
    Lhs,
    Rhs,
}

impl StagedOperands {
    /// Whether the lhs is staged.
    pub fn lhs(self) -> bool {
        match self {
            Self::Both | Self::Lhs => true,
            Self::Rhs => false,
        }
    }

    /// Whether the rhs is staged.
    pub fn rhs(self) -> bool {
        match self {
            Self::Both | Self::Rhs => true,
            Self::Lhs => false,
        }
    }
}

/// Two operands a walk takes together, each staged or read where it lies; `Clone` duplicates
/// handles, not buffers.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct OperandPair {
    pub lhs: Tile,
    pub rhs: Tile,
    #[cube(comptime)]
    pub staged: StagedOperands,
}

/// `operand` in a slot whose refill of it is `refill`: a stage of its own, the one `first` slot
/// holds, or the operand itself, read where it lies.
#[cube]
fn staged_operand(
    operand: &Tile,
    first: &Tile,
    #[comptime] spec: StageSpec,
    #[comptime] refill: Refill,
) -> Tile {
    match refill {
        Refill::EveryRegion | Refill::Once => stage_one(operand, spec),
        Refill::Shared => first.clone(),
        Refill::InPlace => operand.clone(),
    }
}

/// `held` as its reader takes it at `region`, `src` the operand it was made from.
#[cube]
fn operand_at(held: &Tile, src: &Tile, region: &Region, #[comptime] refill: Refill) -> Tile {
    match refill {
        Refill::EveryRegion | Refill::Once | Refill::Shared => held.clone(),
        Refill::InPlace => src.at(region),
    }
}

/// `operand`, where it is `staged`: the operand a slot's refills stage.
fn operand_where_staged(staged: bool, operand: StageOperand) -> Option<StageOperand> {
    if staged { Some(operand) } else { None }
}

/// `operand` moved by the engine the Lowering chooses, where it is `staged`.
#[cube]
fn moved_if_staged(
    operand: &Tile,
    #[comptime] staged: bool,
    #[comptime] level: &Level,
    #[comptime] request: &StageRequest,
    #[comptime] owner: StageOwner,
) -> Tile {
    if staged {
        moved_by_lowering(operand, level, request, owner)
    } else {
        operand.clone()
    }
}

/// What the units hold of `stage`'s fill from `src` ([`ring_fill_of`]); a copy where the operand
/// is not `staged`, which leaves the other operand's fill the slot's.
#[cube]
fn fill_or_unstaged(
    stage: &Tile,
    src: &Tile,
    #[comptime] staged: bool,
) -> comptime_type!(RingFill) {
    if staged {
        ring_fill_of(stage, src)
    } else {
        comptime!(RingFill::Copied)
    }
}

/// The bytes `stage` takes where it is `staged`.
#[cube]
fn bytes_if_staged(stage: &Tile, #[comptime] staged: bool) -> comptime_type!(usize) {
    if staged {
        stage_bytes_of(stage)
    } else {
        comptime!(0usize)
    }
}

/// Whether `lhs` and `rhs` are memory tiles paged through the same global page table binding and
/// logical paging geometry, so `rhs` can reuse `lhs`'s pinned [`PageEntry`](crate::layout::PageEntry).
#[cube]
pub(crate) fn share_page_table(lhs: &Tile, rhs: &Tile) -> comptime_type!(bool) {
    intrinsic!(|_| {
        let (TileKindExpand::Memory(lhs), TileKindExpand::Memory(rhs)) = (lhs.kind(), rhs.kind())
        else {
            return false;
        };
        match (&lhs.layout().paging, &rhs.layout().paging) {
            (ComptimeOptionExpand::Some(l), ComptimeOptionExpand::Some(r)) => {
                l.shared_table_key().is_some() && l.shared_table_key() == r.shared_table_key()
            }
            _ => false,
        }
    })
}

/// Free `operand`'s stage where it is `staged`.
#[cube]
fn free_if_staged(operand: &Tile, #[comptime] staged: bool) {
    if staged {
        operand.free_stage();
    }
}

#[cube]
impl Payload<OperandPair> for OperandPair {
    fn operands(&self) -> comptime_type!(Vec<Option<StageOperand>>) {
        let lhs = self.lhs.stage_operand();
        let rhs = self.rhs.stage_operand();
        // The scales a stage keeps beside its values come after both operands, so each operand
        // keeps its place in the slot's refills.
        let lhs_scales = self.lhs.scale_operands();
        let rhs_scales = self.rhs.scale_operands();
        comptime!({
            let values = [
                operand_where_staged(self.staged.lhs(), lhs),
                operand_where_staged(self.staged.rhs(), rhs),
            ];
            let lhs_scales = lhs_scales.into_iter().filter(|_| self.staged.lhs());
            let rhs_scales = rhs_scales.into_iter().filter(|_| self.staged.rhs());
            let scales = lhs_scales.chain(rhs_scales).map(Some);
            values.into_iter().chain(scales).collect()
        })
    }

    fn staged(
        &self,
        first: &OperandPair,
        #[comptime] spec: StageSpec,
        #[comptime] refills: Vec<Refill>,
    ) -> OperandPair {
        let rhs_spec = comptime!(StageSpec {
            request: spec.request.for_rhs(),
            ..spec.clone()
        });
        OperandPair {
            lhs: staged_operand(&self.lhs, &first.lhs, spec, refills[0]),
            rhs: staged_operand(&self.rhs, &first.rhs, rhs_spec, refills[1]),
            staged: comptime!(self.staged),
        }
    }

    fn free(&self) {
        free_if_staged(&self.lhs, comptime!(self.staged.lhs()));
        free_if_staged(&self.rhs, comptime!(self.staged.rhs()));
    }

    fn moved_by_lowering(
        &self,
        #[comptime] level: Level,
        #[comptime] request: StageRequest,
        #[comptime] owner: StageOwner,
    ) -> OperandPair {
        let rhs_request = comptime!(request.for_rhs());
        OperandPair {
            lhs: moved_if_staged(
                &self.lhs,
                comptime!(self.staged.lhs()),
                &level,
                &request,
                owner,
            ),
            rhs: moved_if_staged(
                &self.rhs,
                comptime!(self.staged.rhs()),
                &level,
                &rhs_request,
                owner,
            ),
            staged: comptime!(self.staged),
        }
    }

    fn ring_fill(&self, src: &OperandPair) -> comptime_type!(RingFill) {
        let lhs = fill_or_unstaged(&self.lhs, &src.lhs, comptime!(self.staged.lhs()));
        let rhs = fill_or_unstaged(&self.rhs, &src.rhs, comptime!(self.staged.rhs()));
        comptime!(lhs.beside(rhs))
    }

    fn stage_bytes(&self) -> comptime_type!(usize) {
        let lhs = bytes_if_staged(&self.lhs, comptime!(self.staged.lhs()));
        let rhs = bytes_if_staged(&self.rhs, comptime!(self.staged.rhs()));
        comptime!(lhs + rhs)
    }

    fn placed_at(
        &self,
        src: &OperandPair,
        region: &Region,
        #[comptime] refills: Vec<Refill>,
    ) -> OperandPair {
        OperandPair {
            lhs: operand_at(&self.lhs, &src.lhs, region, refills[0]),
            rhs: operand_at(&self.rhs, &src.rhs, region, refills[1]),
            staged: comptime!(self.staged),
        }
    }

    fn inside_runs(&self) -> OperandPair {
        OperandPair {
            lhs: self.lhs.inside_run(),
            rhs: self.rhs.inside_run(),
            staged: comptime!(self.staged),
        }
    }

    fn bring(
        &mut self,
        src: &OperandPair,
        meeting: &Meeting,
        region: &Region,
        #[comptime] refills: Vec<Refill>,
        #[comptime] only: Refill,
    ) {
        let refill_lhs = comptime!(refills[0] == only);
        let refill_rhs = comptime!(refills[1] == only);
        let shared = share_page_table(&src.lhs, &src.rhs);
        if comptime!(refill_lhs && refill_rhs && shared) {
            bring_shared_page_pair(
                &mut self.lhs,
                &mut self.rhs,
                &src.lhs,
                &src.rhs,
                meeting,
                region,
            );
        } else {
            bring_separate_pair(
                &mut self.lhs,
                &mut self.rhs,
                &src.lhs,
                &src.rhs,
                meeting,
                region,
                refill_lhs,
                refill_rhs,
            );
        }
    }
}

/// Fill both operands of a pair sharing one global page table, reusing `lhs`'s pinned entry on
/// `rhs`.
#[cube]
fn bring_shared_page_pair(
    dst_lhs: &mut Tile,
    dst_rhs: &mut Tile,
    src_lhs: &Tile,
    src_rhs: &Tile,
    meeting: &Meeting,
    region: &Region,
) {
    let lhs = src_lhs.at(region);
    let entry = lhs.pinned_page_entry();
    meeting.fill(dst_lhs, &lhs);
    meeting.fill(dst_rhs, &src_rhs.with_page_entry(&entry).at(region));
}

/// Fill each operand of a pair independently according to its refill flag.
#[cube]
fn bring_separate_pair(
    dst_lhs: &mut Tile,
    dst_rhs: &mut Tile,
    src_lhs: &Tile,
    src_rhs: &Tile,
    meeting: &Meeting,
    region: &Region,
    #[comptime] refill_lhs: bool,
    #[comptime] refill_rhs: bool,
) {
    bring_if_refilled(dst_lhs, src_lhs, meeting, region, refill_lhs);
    bring_if_refilled(dst_rhs, src_rhs, meeting, region, refill_rhs);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    extern crate cubecl as cubecl_runtime;
    use cubecl::ir::TargetProperties;

    use crate::Indexing;
    use crate::space::dimension::Dimension;
    use crate::space::partition::base::Partitioning;
    use crate::space::partition::levels::Levels;
    use crate::stage::base::StageStorage;
    use crate::stage::pipeline::base::Stages;
    use crate::stage::pipeline::pipelining::Pipelining;
    use crate::{Grid, Launcher, Space, TileSpec, TileTensor, TileTensorLaunch};

    const B: Dimension = Dimension(0);
    const S: Dimension = Dimension(1);
    const F: Dimension = Dimension(2);

    const SEQS: usize = 2;
    const PAGES_PER_SEQ: usize = 3;
    const PAGE_SIZE: usize = 8;
    const POOL_PAGES: usize = 6;
    const FEATURES: usize = 4;
    const STEP_S: usize = 8;

    #[cube(launch, create_dummy_kernel)]
    fn paged_pair_staged_sum(
        lhs: &TileTensor<'_>,
        rhs: &TileTensor<'_>,
        out: &mut [f32],
        space: Partitioning,
        #[comptime] seq_level: Level,
        #[comptime] expect_shared: bool,
    ) {
        let lhs = lhs.tile(&space);
        let rhs = rhs.tile(&space);
        let shared = share_page_table(&lhs, &rhs);
        comptime!(assert_eq!(
            shared, expect_shared,
            "OperandPair page-table sharing should match whether both operands share one table"
        ));
        for seq in space.over(&seq_level) {
            let walk = seq.walk();
            let mut stages = Stages::smem(
                &walk,
                &lhs,
                &rhs,
                StageStorage::STRIDED,
                Pipelining::DOUBLE,
                None,
            );
            let mut sum = 0.0f32;
            stages.walk(walk, |slot, _region| {
                let pair = slot.data();
                let lhs_tile = pair.lhs.restricted(B, 0usize);
                let rhs_tile = pair.rhs.restricted(B, 0usize);
                let lhs_view = lhs_tile.fragment_matrix_packed::<f32, Const<1>>(STEP_S, FEATURES);
                let rhs_view = rhs_tile.fragment_matrix_packed::<f32, Const<1>>(STEP_S, FEATURES);
                if UNIT_POS == 0 {
                    for s in 0..STEP_S {
                        for f in 0..FEATURES {
                            let l = lhs_view.read((s as u32, f as u32)).extract(0usize);
                            let r = rhs_view.read((s as u32, f as u32)).extract(0usize);
                            sum += l * r;
                        }
                    }
                }
            });
            if UNIT_POS == 0 {
                out[seq.coord(B)] = sum;
            }
        }
    }

    fn make_pool(
        client: &Client,
        base: f32,
    ) -> (cubecl_runtime::std::tensor::TensorHandle, Vec<f32>) {
        let data: Vec<f32> = (0..POOL_PAGES * PAGE_SIZE * FEATURES)
            .map(|i| base + (i % 29) as f32 * 0.25)
            .collect();
        let handle = cubecl_runtime::std::tensor::TensorHandle::new(
            client.create_from_slice(f32::as_bytes(&data)),
            vec![POOL_PAGES, PAGE_SIZE, FEATURES],
            vec![PAGE_SIZE * FEATURES, FEATURES, 1],
            f32::elem_type_native(),
        );
        (handle, data)
    }

    fn make_table(client: &Client, entries: &[u32]) -> cubecl_runtime::std::tensor::TensorHandle {
        cubecl_runtime::std::tensor::TensorHandle::new(
            client.create_from_slice(u32::as_bytes(entries)),
            vec![SEQS, PAGES_PER_SEQ],
            vec![PAGES_PER_SEQ, 1],
            u32::elem_type_native(),
        )
    }

    fn page_table_launch(handle: cubecl_runtime::std::tensor::TensorHandle) -> TileTensorLaunch {
        TileTensorLaunch::new(
            handle.binding().into_tensor_arg(),
            u32::elem_type_native(),
            1,
            TileSpec::direct(&[B, S]),
        )
    }

    fn expected_pair_dot(
        lhs_pool: &[f32],
        rhs_pool: &[f32],
        lhs_table: &[u32],
        rhs_table: &[u32],
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; SEQS];
        for b in 0..SEQS {
            let mut sum = 0.0f32;
            for col in 0..PAGES_PER_SEQ {
                let lp = lhs_table[b * PAGES_PER_SEQ + col] as usize;
                let rp = rhs_table[b * PAGES_PER_SEQ + col] as usize;
                for row in 0..PAGE_SIZE {
                    for f in 0..FEATURES {
                        let li = (lp * PAGE_SIZE + row) * FEATURES + f;
                        let ri = (rp * PAGE_SIZE + row) * FEATURES + f;
                        sum += lhs_pool[li] * rhs_pool[ri];
                    }
                }
            }
            out[b] = sum;
        }
        out
    }

    fn run_paged_pair(shared_table: bool) {
        let client = cubecl_runtime::test_device().client();
        let f32_ty = f32::elem_type_native();
        let space = Space::new(&[(B, SEQS), (S, PAGES_PER_SEQ * PAGE_SIZE), (F, FEATURES)]);
        let levels = Levels::leaf(&[(B, 1), (S, STEP_S), (F, FEATURES)])
            .walk_every(&[S])
            .walk_every(&[B])
            .build();
        let partitioning = Partitioning::new(space.clone(), levels);
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: CubeDim::new_1d(16),
        };
        let launcher = Launcher::new(&client, partitioning, &space, grid).unwrap();
        let seq_level = launcher.partitioning().level(0);

        let (lhs_handle, lhs_data) = make_pool(&client, 1.0);
        let (rhs_handle, rhs_data) = make_pool(&client, 2.0);
        let table_a_entries = [4u32, 1, 5, 2, 0, 3];
        let table_b_entries = [0u32, 3, 2, 5, 4, 1];
        let table_a = make_table(&client, &table_a_entries);
        let table_b = make_table(&client, &table_b_entries);
        let rhs_table = if shared_table {
            table_a.clone()
        } else {
            table_b
        };
        let rhs_entries = if shared_table {
            &table_a_entries
        } else {
            &table_b_entries
        };

        let bind = |pool: cubecl_runtime::std::tensor::TensorHandle,
                    table: cubecl_runtime::std::tensor::TensorHandle| {
            launcher
                .arg(pool.binding(), f32_ty)
                .dimensions(&[B, S, F])
                .vectorize(1)
                .build()
                .unwrap()
                .arg()
                .indexed(page_table_launch(table), Indexing::Coordinate(B))
                .unwrap()
        };

        let out_handle = client.empty(SEQS * core::mem::size_of::<f32>());
        paged_pair_staged_sum::launch(
            &client,
            launcher.cube_count(),
            launcher.cube_dim(),
            bind(lhs_handle.clone(), table_a.clone()),
            bind(rhs_handle.clone(), rhs_table.clone()),
            unsafe { BufferArg::from_raw_parts(out_handle.clone(), SEQS) },
            launcher.partitioning_arg(),
            seq_level.clone(),
            shared_table,
        );

        let bytes = client.read_one(out_handle.clone()).expect("read output");
        let actual = f32::from_bytes(&bytes);
        let expected = expected_pair_dot(&lhs_data, &rhs_data, &table_a_entries, rhs_entries);
        assert_eq!(actual, expected.as_slice());

        // Check that sharing deduplicates the page table kernel binding in the expanded IR.
        let kernel = paged_pair_staged_sum::create_dummy_kernel(
            Arc::new(client.properties().clone()),
            Arc::new(TargetProperties::default()),
            launcher.cube_count(),
            launcher.cube_dim(),
            bind(lhs_handle, table_a),
            bind(rhs_handle, rhs_table),
            unsafe { BufferArg::from_raw_parts(out_handle, SEQS) },
            launcher.partitioning_arg(),
            seq_level,
            shared_table,
        );
        let ir = kernel.define().body.to_string();
        if shared_table {
            // 4 buffers: lhs pool, shared page table, rhs pool, out (no 5th binding).
            assert!(
                !ir.contains("Global<4>"),
                "shared table should reuse binding:\n{ir}"
            );
        } else {
            // 5 buffers: lhs pool, lhs table, rhs pool, rhs table, out.
            assert!(
                ir.contains("Global<4>"),
                "distinct tables should keep distinct bindings:\n{ir}"
            );
        }
    }

    #[test]
    fn operand_pair_shares_page_entry_when_page_table_matches() {
        run_paged_pair(true);
    }

    #[test]
    fn operand_pair_keeps_distinct_lookups_for_distinct_page_tables() {
        run_paged_pair(false);
    }
}
