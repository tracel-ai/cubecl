use alloc::vec::Vec;
use cubecl_ir::{
    AddressSpace,
    dialect::{
        OperationPtrExt,
        memory::{CopyOp, LoadOp, StoreOp},
    },
    interfaces::{
        TypeExt,
        aliasing::{AliasingOp, PointerExt},
        side_effects::Extent,
    },
    prelude::{AnalysisManager, Context, Operation, PassResult, Ptr, Result, pass_name},
    rewrite::WALKCONFIG_ANY,
};
use pliron::{
    basic_block::BasicBlock,
    graph::{
        dominance::DomInfo,
        find_ancestor_op_of_op_in_region,
        walkers::{IRNode, uninterruptible::immutable::walk_op},
    },
    irbuild::IRStatus,
    linked_list::ContainsLinkedList,
    opts::mem2reg::PromotableAllocationInterface,
    pass::Pass,
    r#type::Typed,
    utils::table::HMap,
    value::{DefiningEntity, Value},
};

use crate::analyses::{
    alias_analysis::{self, AliasAnalysisStack, AliasResult},
    liveness::PointerLiveness,
};

/// Eliminates moves between stack variables. A move requires the following:
/// * The source is dead after the read
/// * The store dominates all accesses of the destination root
/// * The entire allocation is accessed
pub struct RemoveStackMoves;

#[pass_name]
impl Pass for RemoveStackMoves {
    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let mut liveness = analyses.get_analysis_mut::<PointerLiveness>(op, ctx)?;
        let aa = alias_analysis::default_stack();
        let mut dom_info = DomInfo::default();
        let op_positions = index_op_positions(ctx, op);

        let mut to_erase = Vec::new();
        walk_op(
            ctx,
            &mut (
                &aa,
                &mut liveness,
                &mut dom_info,
                &op_positions,
                &mut to_erase,
            ),
            &WALKCONFIG_ANY,
            op,
            |ctx, (aa, liveness, dom_info, op_positions, to_erase), node| {
                let IRNode::Operation(op) = node else {
                    return;
                };
                if op.deref(ctx).num_regions() > 0 {
                    return;
                }
                if let Some((read, from, to)) = op_as_copy(ctx, aa, op) {
                    if liveness.is_live_after(ctx, read, from) {
                        return;
                    }
                    let mut uses_to_check = to.uses(ctx);
                    while let Some(r#use) = uses_to_check.pop() {
                        let user = r#use.user_op();
                        if user == op {
                            continue;
                        }
                        let root_doms =
                            value_strictly_dominates_op(dom_info, op_positions, ctx, from, user);
                        if let Some(aliasing) = user.cast::<dyn AliasingOp>(ctx)
                            && root_doms
                        {
                            let transitive = aliasing
                                .dest_ptr(ctx)
                                .into_iter()
                                .flat_map(|ptr| ptr.uses(ctx));
                            uses_to_check.extend(transitive);
                            continue;
                        }
                        let store_doms =
                            op_strictly_dominates_op(dom_info, op_positions, ctx, op, user);
                        if !root_doms || !store_doms {
                            return;
                        }
                    }
                    to.replace_all_uses_with(ctx, &from);
                    liveness.merge_replaced_root(ctx, to, from);
                    to_erase.push(op);
                }
            },
        );

        let mut res = PassResult::default();
        for op in to_erase {
            Operation::erase(op, ctx);
            res.ir_changed |= IRStatus::Changed;
        }

        Ok(res)
    }
}

fn op_as_copy(
    ctx: &Context,
    aa: &AliasAnalysisStack,
    op: Ptr<Operation>,
) -> Option<(Ptr<Operation>, Value, Value)> {
    let (read, from, to) = if let Some(copy) = op.as_op::<CopyOp>(ctx)
        && copy.len(ctx).0 == 1
    {
        (op, copy.source(ctx), copy.destination(ctx))
    } else if let Some(store) = op.as_op::<StoreOp>(ctx)
        && let Some(value_def) = store.value(ctx).defining_op()
        && let Some(load) = value_def.as_op::<LoadOp>(ctx)
        && store.ptr(ctx).get_type(ctx).as_ptr(ctx).address_space == AddressSpace::Local
        && load.ptr(ctx).get_type(ctx).as_ptr(ctx).address_space == AddressSpace::Local
    {
        (value_def, load.ptr(ctx), store.ptr(ctx))
    } else {
        return None;
    };
    let from_root = from.get_root_ptr(ctx);
    let to_root = to.get_root_ptr(ctx);

    if !is_from_promotable_alloc(ctx, from_root) || !is_from_promotable_alloc(ctx, to_root) {
        return None;
    }

    let must_alias = |ptr, root| {
        aa.alias(
            ctx,
            (ptr, Extent::ExactPointer),
            (root, Extent::ExactPointer),
        ) == AliasResult::MustAlias
    };

    if must_alias(from, from_root) && must_alias(to, to_root) {
        Some((read, from_root, to_root))
    } else {
        None
    }
}

/// Indexes each operation's parent block and ordinal position within that block.
fn index_op_positions(
    ctx: &Context,
    root: Ptr<Operation>,
) -> HMap<Ptr<Operation>, (Ptr<BasicBlock>, u32)> {
    let mut positions = HMap::default();
    walk_op(
        ctx,
        &mut positions,
        &WALKCONFIG_ANY,
        root,
        |ctx, positions, node| {
            let IRNode::BasicBlock(block) = node else {
                return;
            };
            for (idx, op) in block.deref(ctx).iter(ctx).enumerate() {
                positions.insert(op, (block, idx as u32));
            }
        },
    );
    positions
}

/// Checks whether operation `a` strictly dominates operation `b` using pre-indexed intra-block
/// positions to avoid linear linked-list scans.
///
/// # Assumptions
///
/// Every entry in `positions` maps its operation to its current parent block and ordinal position
/// within that block, with no operation inserted, moved, or removed since `positions` was built.
fn op_strictly_dominates_op(
    dom_info: &mut DomInfo,
    positions: &HMap<Ptr<Operation>, (Ptr<BasicBlock>, u32)>,
    ctx: &Context,
    a: Ptr<Operation>,
    b: Ptr<Operation>,
) -> bool {
    let Some(&(block_a, pos_a)) = positions.get(&a) else {
        return dom_info.op_strictly_dominates_op(ctx, a, b);
    };
    let region_a = block_a
        .deref(ctx)
        .get_parent_region()
        .expect("a block should belong to a region");
    let Some(b_in_region) = find_ancestor_op_of_op_in_region(ctx, b, region_a) else {
        return false;
    };
    let Some(&(block_b, pos_b)) = positions.get(&b_in_region) else {
        return dom_info.op_strictly_dominates_op(ctx, a, b_in_region);
    };
    if block_a == block_b {
        // No check that `positions` still matches the block's current operation order:
        // this is a hot path, a per-use dominance query.
        return !region_a.deref(ctx).has_ssa_dominance(ctx) || pos_a < pos_b;
    }
    dom_info
        .get_dom_tree(ctx, region_a)
        .dominates(&block_a, &block_b)
}

/// Checks whether value `a` strictly dominates operation `b` using pre-indexed intra-block
/// positions.
///
/// # Assumptions
///
/// Every entry in `positions` maps its operation to its current parent block and ordinal position
/// within that block, with no operation inserted, moved, or removed since `positions` was built.
fn value_strictly_dominates_op(
    dom_info: &mut DomInfo,
    positions: &HMap<Ptr<Operation>, (Ptr<BasicBlock>, u32)>,
    ctx: &Context,
    a: Value,
    b: Ptr<Operation>,
) -> bool {
    match a.defining_entity() {
        DefiningEntity::Op(op) => op_strictly_dominates_op(dom_info, positions, ctx, op, b),
        DefiningEntity::Block(_) => dom_info.value_strictly_dominates_op(ctx, a, b),
    }
}

fn is_from_promotable_alloc(ctx: &Context, ptr: Value) -> bool {
    ptr.defining_op()
        .is_some_and(|op| op.impls::<dyn PromotableAllocationInterface>(ctx))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pliron::{
        irfmt::parsers::spaced, operation::verify_operation, parsable::parse_from_str,
        result::ExpectOk,
    };

    fn parse_func(ctx: &mut Context, input: &str) -> Result<Ptr<Operation>> {
        let root = parse_from_str(spaced(Operation::top_level_parser()), ctx, input).expect_ok(ctx);
        verify_operation(root, ctx)?;
        Ok(root)
    }

    const NESTED_IF_FUNC: &str = r#"
      builtin.func @f: builtin.function <(cube.bool) -> (cube.index)> [] {
        ^entry(cond: cube.bool):
          a = memory.declare_variable cube.index Local, align = 4, init = cube.index 1;
          r = scf.if cond : cube.index then {
            ^then():
              v = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              branch.yield (v)
          } else {
            ^else():
              v_else = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              branch.yield (v_else)
          };
          b = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          branch.return b
      }
    "#;

    #[test]
    fn indexed_dominance_orders_same_block_ops() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <() -> (cube.index)> [] {
            ^entry():
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 1;
              b = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              branch.return b
          }
        "#;
        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let positions = index_op_positions(ctx, root);
        let mut dom_info = DomInfo::default();

        assert!(op_strictly_dominates_op(
            &mut dom_info,
            &positions,
            ctx,
            ops[0],
            ops[1],
        ));
        assert!(!op_strictly_dominates_op(
            &mut dom_info,
            &positions,
            ctx,
            ops[1],
            ops[0],
        ));
        assert!(!op_strictly_dominates_op(
            &mut dom_info,
            &positions,
            ctx,
            ops[0],
            ops[0],
        ));
        Ok(())
    }

    #[test]
    fn indexed_dominance_lifts_nested_op_to_enclosing_region() -> Result<()> {
        let ctx = &mut Context::new();
        let root = parse_func(ctx, NESTED_IF_FUNC)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let then_block = ops[1]
            .deref(ctx)
            .get_region(0)
            .deref(ctx)
            .get_head()
            .unwrap();
        let inner_load = then_block.deref(ctx).get_head().unwrap();
        let positions = index_op_positions(ctx, root);
        let mut dom_info = DomInfo::default();

        assert!(op_strictly_dominates_op(
            &mut dom_info,
            &positions,
            ctx,
            ops[0],
            inner_load,
        ));
        assert!(!op_strictly_dominates_op(
            &mut dom_info,
            &positions,
            ctx,
            ops[2],
            inner_load,
        ));
        Ok(())
    }

    #[test]
    fn indexed_dominance_rejects_nested_op_dominating_outer_op() -> Result<()> {
        let ctx = &mut Context::new();
        let root = parse_func(ctx, NESTED_IF_FUNC)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let then_block = ops[1]
            .deref(ctx)
            .get_region(0)
            .deref(ctx)
            .get_head()
            .unwrap();
        let inner_load = then_block.deref(ctx).get_head().unwrap();
        let positions = index_op_positions(ctx, root);
        let mut dom_info = DomInfo::default();

        assert!(!op_strictly_dominates_op(
            &mut dom_info,
            &positions,
            ctx,
            inner_load,
            ops[2],
        ));
        Ok(())
    }
}
