//! Structured control flow lowering.

use crate::prelude::*;
#[cfg(feature = "nvptx")]
use crate::shared::loop_hints::LoopHint;
#[cfg(feature = "nvptx")]
use cubecl_core::ir::dialect::memory::{DeclareVariableOp, IndexOp, LoadOp};
#[cfg(feature = "nvptx")]
use cubecl_core::ir::dialect::tma::TmaLoadOp;
use cubecl_core::ir::dialect::{
    BlockPtrExt,
    branch::{self, ConditionOp, IsExitTerminator},
    cmp::{SLessThanOp, ULessThanOp},
    general::CastOp,
    math::IAddOp,
    scf::{ForOp, IfOp, SwitchOp, WhileOp},
};
#[cfg(feature = "nvptx")]
use cubecl_core::ir::attributes::IndexAttr;
#[cfg(feature = "nvptx")]
use cubecl_core::ir::interfaces::aliasing::PointerExt;
#[cfg(feature = "nvptx")]
use pliron::linked_list::ContainsLinkedList;
use pliron::region::Region;
#[cfg(feature = "nvptx")]
use std::collections::HashSet;

#[op_interface]
pub trait LowerCpuCF {
    verify_op_succ!();
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()>;
}

#[op_interface_impl]
impl LowerCpuCF for IfOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let op = self.get_operation();
        let then_block = self.then_block(ctx);
        let else_block = self.else_block(ctx);
        let then_region = self.then_region(ctx);
        let else_region = self.else_region(ctx);
        let then_term = terminator(ctx, then_block);
        let else_term = terminator(ctx, else_block);

        let (pre, merge) = split_join_block(ctx, rewriter, op, "if_merge");

        rewriter.set_insertion_point_to_block_end(pre);
        let cond = self.condition(ctx);
        let cond_br = llvm::CondBrOp::new(ctx, cond, then_block, vec![], else_block, vec![]);
        rewriter.append_op(ctx, &cond_br);

        branch_to_yielded(ctx, rewriter, then_term, merge);
        branch_to_yielded(ctx, rewriter, else_term, merge);

        rewriter.inline_region(ctx, then_region, BlockInsertionPoint::AfterBlock(pre));
        rewriter.inline_region(
            ctx,
            else_region,
            BlockInsertionPoint::AfterBlock(then_block),
        );

        let results = merge.arguments(ctx);
        rewriter.replace_operation_with_values(ctx, op, results);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerCpuCF for WhileOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let op = self.get_operation();
        let init = self.initial_carried_values(ctx);
        let before_block = self.before_block(ctx);
        let before_region = self.before_region(ctx);
        let after_block = self.after_block(ctx);
        let after_region = self.after_region(ctx);
        let before_term = terminator(ctx, before_block);
        let after_term = terminator(ctx, after_block);

        let (pre, exit) = split_join_block(ctx, rewriter, op, "while_exit");

        rewriter.set_insertion_point_to_block_end(pre);
        let br_to_before = llvm::BrOp::new(ctx, before_block, init);
        rewriter.append_op(ctx, &br_to_before);

        if let Some(condition) = before_term.as_op::<ConditionOp>(ctx) {
            let cond = condition.condition(ctx);
            let forwarded = condition.forward_values(ctx);
            rewriter.set_insertion_point_before_operation(before_term);
            let cond_br =
                llvm::CondBrOp::new(ctx, cond, after_block, forwarded.clone(), exit, forwarded);
            rewriter.append_op(ctx, &cond_br);
            rewriter.erase_operation(ctx, before_term);
        } else {
            assert!(
                before_term.impls::<dyn IsExitTerminator>(ctx),
                "`while` condition must be terminated with `branch.condition`"
            );
        }

        branch_to_yielded(ctx, rewriter, after_term, before_block);

        rewriter.inline_region(ctx, before_region, BlockInsertionPoint::AfterBlock(pre));
        rewriter.inline_region(
            ctx,
            after_region,
            BlockInsertionPoint::AfterBlock(before_block),
        );

        let results = exit.arguments(ctx);
        rewriter.replace_operation_with_values(ctx, op, results);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerCpuCF for ForOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let op = self.get_operation();
        let start = self.start(ctx);
        let end = self.end(ctx);
        let step = self.step(ctx);
        let init = self.initial_carried_values(ctx);
        let body_block = self.loop_body(ctx);
        let body_region = self.loop_region(ctx);
        let body_term = terminator(ctx, body_block);

        #[cfg(feature = "nvptx")]
        let shape = LoopShape::new(ctx, op, start, end, step);

        let signed = type_cast::<dyn ScalarType>(&*end.get_type(ctx).deref(ctx))
            .map(|ty| ty.elem_type(ctx).is_signed_int())
            .unwrap_or(false);

        let (pre, exit) = split_join_block(ctx, rewriter, op, "for_exit");

        let header_args = body_block
            .arguments(ctx)
            .into_iter()
            .map(|arg| arg.get_type(ctx))
            .collect();
        let header = rewriter.create_block(
            ctx,
            BlockInsertionPoint::AfterBlock(pre),
            Some("for_header".try_into().unwrap()),
            header_args,
        );

        rewriter.set_insertion_point_to_block_end(pre);
        let mut entry_args = vec![start];
        entry_args.extend(init);
        let br_to_header = llvm::BrOp::new(ctx, header, entry_args);
        rewriter.append_op(ctx, &br_to_header);

        rewriter.set_insertion_point_to_block_end(header);
        let header_args = header.arguments(ctx);
        let cond = less_than(ctx, rewriter, signed, header_args[0], end);
        let cond_br = llvm::CondBrOp::new(
            ctx,
            cond,
            body_block,
            header_args.clone(),
            exit,
            header_args[1..].to_vec(),
        );
        rewriter.append_op(ctx, &cond_br);

        if !body_term.impls::<dyn IsExitTerminator>(ctx) {
            rewriter.set_insertion_point_before_operation(body_term);
            let next = IAddOp::new(ctx, self.iter_var(ctx), step);
            rewriter.append_op(ctx, &next);
            let mut back_args = vec![next.get_result(ctx)];
            back_args.extend(body_term.operands(ctx));
            let back_edge = llvm::BrOp::new(ctx, header, back_args);
            rewriter.append_op(ctx, &back_edge);
            #[cfg(feature = "nvptx")]
            shape.mark(ctx, back_edge.get_operation());
            rewriter.erase_operation(ctx, body_term);
        }

        rewriter.inline_region(ctx, body_region, BlockInsertionPoint::AfterBlock(header));

        let results = exit.arguments(ctx);
        rewriter.replace_operation_with_values(ctx, op, results);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerCpuCF for SwitchOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let op = self.get_operation();
        let value = self.value(ctx);
        let default_block = self.default_block(ctx);
        let default_region = self.default_region(ctx);
        let cases = self.cases(ctx);

        let elem = type_cast::<dyn ScalarType>(&*value.get_type(ctx).deref(ctx))
            .expect("switch value must be a scalar type")
            .elem_type(ctx);
        let int_ty = elem.to_type(ctx);

        let (pre, merge) = split_join_block(ctx, rewriter, op, "switch_merge");

        let case_regions: Vec<Ptr<Region>> = (0..cases.len())
            .map(|i| op.deref(ctx).get_region(i + 1))
            .collect();

        let default_term = terminator(ctx, default_block);
        branch_to_yielded(ctx, rewriter, default_term, merge);

        let mut switch_cases = Vec::with_capacity(cases.len());
        for (const_val, block) in &cases {
            let term = terminator(ctx, *block);
            branch_to_yielded(ctx, rewriter, term, merge);
            let i32_ty = IntegerType::get(ctx, 32, Signedness::Signless);
            let value = IntegerAttr::new(i32_ty, const_val.value());
            switch_cases.push(llvm::SwitchCase {
                value,
                dest: *block,
                dest_opds: vec![],
            });
        }

        rewriter.set_insertion_point_to_block_end(pre);
        let cond_int = CastOp::new(ctx, int_ty, value);
        rewriter.append_op(ctx, &cond_int);
        let switch = llvm::SwitchOp::new(
            ctx,
            cond_int.get_result(ctx),
            default_block,
            vec![],
            switch_cases,
        );
        rewriter.append_op(ctx, &switch);

        rewriter.inline_region(ctx, default_region, BlockInsertionPoint::AfterBlock(pre));
        let mut prev = default_block;
        for (region, (_, block)) in case_regions.into_iter().zip(cases.iter()) {
            rewriter.inline_region(ctx, region, BlockInsertionPoint::AfterBlock(prev));
            prev = *block;
        }

        let results = merge.arguments(ctx);
        rewriter.replace_operation_with_values(ctx, op, results);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerCpuCF for branch::ReturnOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let value = self.get_operation().operands(ctx).into_iter().next();
        let ret = llvm::ReturnOp::new(ctx, value);
        rewriter.append_op(ctx, &ret);
        rewriter.replace_operation(ctx, self.get_operation(), ret.get_operation());
        Ok(())
    }
}

#[op_interface_impl]
impl LowerCpuCF for branch::UnreachableOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let unreachable = llvm::UnreachableOp::new(ctx);
        rewriter.append_op(ctx, &unreachable);
        rewriter.replace_operation(ctx, self.get_operation(), unreachable.get_operation());
        Ok(())
    }
}

fn terminator(ctx: &Context, block: Ptr<BasicBlock>) -> Ptr<Operation> {
    block
        .deref(ctx)
        .get_terminator(ctx)
        .expect("structured region blocks must be terminated")
}

fn split_join_block(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    op: Ptr<Operation>,
    label: &str,
) -> (Ptr<BasicBlock>, Ptr<BasicBlock>) {
    let pre = op
        .deref(ctx)
        .get_parent_block()
        .expect("structured op must be in a block");
    let join = rewriter.split_block(
        ctx,
        pre,
        OpInsertionPoint::BeforeOperation(op),
        Some(label.try_into().unwrap()),
    );
    for ty in op.result_types(ctx) {
        BasicBlock::push_argument(join, ctx, ty);
    }
    (pre, join)
}

/// What a loop's structure says about how it should be unrolled, which LLVM's cost model
/// cannot see once the loop is lowered. Only NVPTX asks for a loop hint, so only a build with
/// that target reads the shape.
#[cfg(feature = "nvptx")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LoopShape {
    /// A trip count known at compile time, and a body indexing a local array at an index that
    /// can differ between turns.
    ConstantOverLocalArray,
    /// A body issuing bulk tensor copies: a pipeline's walk, which waits on each copy it issues
    /// a lap later.
    IssuesBulkCopies,
    Other,
}

#[cfg(feature = "nvptx")]
impl LoopShape {
    /// What this loop's target should be asked for, or `None` to leave it to LLVM's cost model.
    ///
    /// A loop of a constant trip count that steps through a local array is worth unrolling
    /// completely on NVPTX, as NVVM does: once the index is a constant, a local array indexed by
    /// constants alone becomes registers instead of local memory. LLVM's NVPTX cost
    /// model stops short of that for a loop of more than a handful of steps (a top-k accumulator's
    /// 64, say), and the array it leaves in local memory costs several times the loop. AMDGPU's
    /// cost model already raises its threshold for a loop that touches a private array, so it needs
    /// no hint.
    ///
    /// A loop issuing bulk tensor copies is left a loop: its body already unrolls the ring it fills
    /// by hand, a slot a copy, and a walk of a constant number of laps unrolled completely only
    /// grows the code the instruction cache holds. On an RTX PRO 6000 a filling plane's walk of
    /// forty stages, unrolled, took a block-scaled product's kernel from two thousand instructions
    /// to nine and a half, and its time up by seven percent.
    fn hint(self, target: LlvmTarget) -> Option<LoopHint> {
        match (self, target) {
            (LoopShape::IssuesBulkCopies, LlvmTarget::Nvptx) => Some(LoopHint::UnrollDisable),
            (LoopShape::ConstantOverLocalArray, LlvmTarget::Nvptx) => Some(LoopHint::UnrollFull),
            _ => None,
        }
    }

    /// Gives the loop `latch` closes the hint its target wants.
    fn mark(self, ctx: &Context, latch: Ptr<Operation>) {
        if let Some(hint) = self.hint(ctx.target()) {
            hint.attach(ctx, latch);
        }
    }

    /// The bounds are checked first: they are read off their definitions, where the array
    /// check walks the body.
    fn new(ctx: &Context, op: Ptr<Operation>, start: Value, end: Value, step: Value) -> Self {
        if issues_bulk_copies(ctx, op) {
            LoopShape::IssuesBulkCopies
        } else if within_full_unroll_budget(ctx, op, start, end, step)
            && steps_through_local_array(ctx, op)
        {
            LoopShape::ConstantOverLocalArray
        } else {
            LoopShape::Other
        }
    }
}

/// Hard cap on constant trip count for forced `llvm.loop.unroll.full` on NVPTX.
/// Covers small local-array loops (e.g. a 64-step top-k accumulator) while preventing
/// multi-thousand-turn loops from exploding LLVM's `LoopFullUnrollPass` (#2514).
#[cfg(feature = "nvptx")]
const MAX_FULL_UNROLL_TRIPS: u64 = 256;

/// Hard cap on `trip_count * body_op_count` for forced `llvm.loop.unroll.full` on NVPTX.
#[cfg(feature = "nvptx")]
const MAX_FULL_UNROLL_OPS: u64 = 4096;

/// Extracts a constant integer bound from a `ConstantOp` defining `value`.
#[cfg(feature = "nvptx")]
fn constant_int_bound(ctx: &Context, value: Value) -> Option<i128> {
    let def = value.defining_op()?;
    let constant = Operation::get_op::<ConstantOp>(def, ctx)?;
    let attr = constant.get_value(ctx);
    let attr: &dyn pliron::attribute::Attribute = &*attr;
    if let Some(int) = attr.downcast_ref::<IntegerAttr>() {
        if int.get_type().deref(ctx).signedness() == Signedness::Signed {
            Some(i128::from(int.value().to_i64()))
        } else {
            Some(i128::from(int.value().to_u64()))
        }
    } else {
        attr.downcast_ref::<IndexAttr>().map(|idx| idx.0 as i128)
    }
}

/// Computes the constant trip count of a `for` loop when `start`, `end`, and `step` are known
/// constants and `step > 0`.
#[cfg(feature = "nvptx")]
fn constant_trip_count(start: i128, end: i128, step: i128) -> Option<u64> {
    if step <= 0 {
        return None;
    }
    if end <= start {
        return Some(0);
    }
    let span = end.checked_sub(start)? as u128;
    let trips = span.div_ceil(step as u128);
    u64::try_from(trips).ok()
}

/// Returns `true` when the loop has a constant trip count and `trip_count * body_ops` fits
/// within the forced full-unroll budget.
#[cfg(feature = "nvptx")]
fn within_full_unroll_budget(
    ctx: &Context,
    looped: Ptr<Operation>,
    start: Value,
    end: Value,
    step: Value,
) -> bool {
    let Some(trips) = constant_int_bound(ctx, start)
        .zip(constant_int_bound(ctx, end))
        .zip(constant_int_bound(ctx, step))
        .and_then(|((s, e), step)| constant_trip_count(s, e, step))
    else {
        return false;
    };
    if trips == 0 || trips > MAX_FULL_UNROLL_TRIPS {
        return false;
    }
    let max_ops = MAX_FULL_UNROLL_OPS / trips;
    body_ops_within(ctx, looped, max_ops)
}

/// Counts operations strictly inside `looped`, stopping early once the count exceeds `limit`.
#[cfg(feature = "nvptx")]
fn body_ops_within(ctx: &Context, looped: Ptr<Operation>, limit: u64) -> bool {
    use pliron::graph::walkers::{
        IRNode, WALKCONFIG_PREORDER_FORWARD,
        interruptible::{immutable::walk_op, walk_advance, walk_break},
    };

    let mut state = (looped, limit, 0u64);
    !walk_op(
        ctx,
        &mut state,
        &WALKCONFIG_PREORDER_FORWARD,
        looped,
        |_ctx, (looped, limit, count), node| {
            let IRNode::Operation(op) = node else {
                return walk_advance();
            };
            if op == *looped {
                return walk_advance();
            }
            *count += 1;
            if *count > *limit {
                walk_break(())
            } else {
                walk_advance()
            }
        },
    )
    .is_break()
}

/// Whether the body of `looped` issues a bulk tensor copy, stopping at the first.
#[cfg(feature = "nvptx")]
fn issues_bulk_copies(ctx: &Context, looped: Ptr<Operation>) -> bool {
    use pliron::graph::walkers::{
        IRNode, WALKCONFIG_PREORDER_FORWARD,
        interruptible::{immutable::walk_op, walk_advance, walk_break},
    };

    walk_op(
        ctx,
        &mut (),
        &WALKCONFIG_PREORDER_FORWARD,
        looped,
        |ctx, _, node| match node {
            IRNode::Operation(op) if op.is_op::<TmaLoadOp>(ctx) => walk_break(()),
            _ => walk_advance(),
        },
    )
    .is_break()
}

/// Whether the body of `looped` indexes a local array at an index that can differ between its
/// turns, stopping at the first that does.
#[cfg(feature = "nvptx")]
fn steps_through_local_array(ctx: &Context, looped: Ptr<Operation>) -> bool {
    use pliron::graph::walkers::{
        IRNode, WALKCONFIG_PREORDER_FORWARD,
        interruptible::{immutable::walk_op, walk_advance, walk_break},
    };

    walk_op(
        ctx,
        &mut (looped, HashSet::new()),
        &WALKCONFIG_PREORDER_FORWARD,
        looped,
        |ctx, (looped, seen), node| {
            let IRNode::Operation(op) = node else {
                return walk_advance();
            };
            let steps = op.as_op::<IndexOp>(ctx).is_some_and(|index| {
                index
                    .base(ctx)
                    .get_root_ptr_defining_op(ctx)
                    .and_then(|def| Operation::get_op::<DeclareVariableOp>(def, ctx))
                    .is_some_and(|declare| declare.addr_space(ctx).0 == AddressSpace::Local)
                    && varies_per_turn(ctx, index.index(ctx), *looped, seen)
            });
            if steps {
                walk_break(())
            } else {
                walk_advance()
            }
        },
    )
    .is_break()
}

/// Whether `value` can differ between the turns of the loop `looped`. A load ends the search:
/// unrolling does not make what memory holds a constant. A nested loop's counter depends only on
/// its bounds; any other value defined by a structured op inside `looped` depends on everything
/// that op reads or yields.
#[cfg(feature = "nvptx")]
fn varies_per_turn(
    ctx: &Context,
    value: Value,
    looped: Ptr<Operation>,
    seen: &mut HashSet<Value>,
) -> bool {
    if !seen.insert(value) {
        return false;
    }
    let Some(source) = value
        .defining_op()
        .or_else(|| value.defining_block()?.deref(ctx).get_parent_op(ctx))
    else {
        return false;
    };
    if source == looped {
        return true;
    }
    if !looped.is_ancestor_of(ctx, source) || source.is_op::<LoadOp>(ctx) {
        return false;
    }
    if let Some(nested) = source.as_op::<ForOp>(ctx)
        && value == nested.iter_var(ctx)
    {
        return [nested.start(ctx), nested.end(ctx), nested.step(ctx)]
            .into_iter()
            .any(|bound| varies_per_turn(ctx, bound, looped, seen));
    }
    let yielded = source
        .regions(ctx)
        .into_iter()
        .flat_map(|region| region.deref(ctx).iter(ctx).collect::<Vec<_>>())
        .filter_map(|block| block.deref(ctx).get_terminator(ctx))
        .flat_map(|terminator| terminator.operands(ctx));
    source
        .operands(ctx)
        .into_iter()
        .chain(yielded)
        .any(|operand| varies_per_turn(ctx, operand, looped, seen))
}

fn branch_to_yielded(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    terminator: Ptr<Operation>,
    dest: Ptr<BasicBlock>,
) {
    if terminator.impls::<dyn IsExitTerminator>(ctx) {
        return;
    }
    let args = terminator.operands(ctx);
    rewriter.set_insertion_point_before_operation(terminator);
    let br = llvm::BrOp::new(ctx, dest, args);
    rewriter.append_op(ctx, &br);
    rewriter.erase_operation(ctx, terminator);
}

fn less_than(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    signed: bool,
    lhs: Value,
    rhs: Value,
) -> Value {
    if signed {
        let op = SLessThanOp::new(ctx, lhs, rhs);
        rewriter.append_op(ctx, &op);
        op.get_result(ctx)
    } else {
        let op = ULessThanOp::new(ctx, lhs, rhs);
        rewriter.append_op(ctx, &op);
        op.get_result(ctx)
    }
}

pub type SCFToLlvmCf = DialectConversionPass<CfToLlvmConversion>;

#[derive(Default, NamedRewrite)]
pub struct CfToLlvmConversion;

impl DialectConversion for CfToLlvmConversion {
    fn can_convert_op(&self, ctx: &Context, op: Ptr<Operation>) -> bool {
        op.impls::<dyn LowerCpuCF>(ctx)
    }

    fn rewrite(
        &mut self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        op: Ptr<Operation>,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        op_cast::<dyn LowerCpuCF>(&*op.dyn_op(ctx))
            .unwrap()
            .rewrite(ctx, rewriter, operands_info)
    }
}

#[cfg(all(test, feature = "nvptx"))]
mod tests {
    use super::*;

    #[test]
    fn only_nvptx_is_asked_to_unroll_a_constant_loop_over_a_local_array() {
        let asked = |target| LoopShape::ConstantOverLocalArray.hint(target);
        assert_eq!(asked(LlvmTarget::Nvptx), Some(LoopHint::UnrollFull));
        // AMDGPU's own cost model already unrolls these, and the CPU has no such loop hint.
        #[cfg(feature = "amdgpu")]
        assert_eq!(asked(LlvmTarget::AmdGpu), None);
        #[cfg(feature = "cpu")]
        assert_eq!(asked(LlvmTarget::Cpu), None);
    }

    #[test]
    fn only_nvptx_is_asked_to_keep_a_loop_issuing_bulk_copies() {
        let asked = |target| LoopShape::IssuesBulkCopies.hint(target);
        assert_eq!(asked(LlvmTarget::Nvptx), Some(LoopHint::UnrollDisable));
        #[cfg(feature = "amdgpu")]
        assert_eq!(asked(LlvmTarget::AmdGpu), None);
        #[cfg(feature = "cpu")]
        assert_eq!(asked(LlvmTarget::Cpu), None);
    }

    #[test]
    fn any_other_loop_is_left_to_the_cost_model() {
        let targets: &[LlvmTarget] = &[
            LlvmTarget::Nvptx,
            #[cfg(feature = "amdgpu")]
            LlvmTarget::AmdGpu,
            #[cfg(feature = "cpu")]
            LlvmTarget::Cpu,
        ];
        for &target in targets {
            assert_eq!(LoopShape::Other.hint(target), None, "{target:?}");
        }
    }

    #[test]
    fn constant_trip_count_respects_bounds() {
        assert_eq!(constant_trip_count(0, 64, 1), Some(64));
        assert_eq!(constant_trip_count(0, 65, 2), Some(33));
        assert_eq!(constant_trip_count(10, 10, 1), Some(0));
        assert_eq!(constant_trip_count(10, 5, 1), Some(0));
        assert_eq!(constant_trip_count(0, 4096, 1), Some(4096));
        assert_eq!(constant_trip_count(0, 10, 0), None);
        assert_eq!(constant_trip_count(10, 0, -1), None);
    }

    #[test]
    fn full_unroll_budget_rejects_large_trip_counts() {
        assert!(64 <= MAX_FULL_UNROLL_TRIPS);
        assert!(4096 > MAX_FULL_UNROLL_TRIPS);
        assert!(MAX_FULL_UNROLL_OPS / 64 >= 64);
    }
}
