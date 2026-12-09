//! `tile.level`: the tiles one instance takes at a level distributed over a scope.

use cubecl::ir::{OpInserter, Scope};
use cubecl_ir::{
    RecursiveMemoryEffects, RecursiveSideEffects, RecursivelySpeculatable,
    dialect::branch::YieldOp, interfaces::LowerInterface, prelude::*,
};
use pliron::{
    basic_block::BasicBlock, derive::op_interface_impl, irbuild::inserter::OpInsertionPoint,
    linked_list::ContainsLinkedList, value::Value,
};

/// The tiles one instance takes at a level distributed over a scope: which tile is whose.
///
/// Its region computes them from the instance's position in the launch, as tracing wrote it, and
/// yields the ones known only at runtime; its results stand for them. Its lowering inlines the
/// region; a backend that runs the level's instances another way lowers it its own way.
///
/// With the test-only `sequential-levels` feature, it lowers instead to a loop over the level's
/// instances, run by the first.
#[pliron_op(
    name = "tile.level",
    format = "`: ` types(CharSpace(`,`)) ` ` region($0)",
    verifier = "succ"
)]
#[op_interfaces(NOpdsInterface<0>, OneRegionInterface, SingleBlockRegionInterface)]
#[op_traits(RecursiveMemoryEffects, RecursiveSideEffects, RecursivelySpeculatable)]
pub struct LevelOp;

impl LevelOp {
    /// Traces `body` inside a `tile.level` op, yielding the runtime `Value`s it returns and
    /// returning the traced carrier beside the op's corresponding result `Value`s in order.
    pub(crate) fn trace<T>(
        scope: &Scope,
        body: impl FnOnce(&Scope) -> (T, Vec<Value>),
    ) -> (T, Vec<Value>) {
        let block = BasicBlock::new(scope.ctx_mut(), None, vec![]);
        let child = scope.branch_child(OpInserter::new_at_block_end(block));
        let (traced, yielded) = body(&child);

        let ctx = scope.ctx_mut();
        let types = yielded.iter().map(|v| v.get_type(ctx)).collect();
        let yield_op = Operation::new(
            ctx,
            YieldOp::get_concrete_op_info(),
            vec![],
            yielded,
            vec![],
            0,
        );
        yield_op.insert_at_back(block, ctx);

        let op = Operation::new(ctx, Self::get_concrete_op_info(), types, vec![], vec![], 1);
        block.insert_at_front(op.deref(ctx).get_region(0), ctx);
        scope.register(&LevelOp { op });

        let results = (0..op.deref(scope.ctx()).get_num_results())
            .map(|i| op.deref(scope.ctx()).get_result(i))
            .collect();
        (traced, results)
    }

    /// Moves the region's code before the op, and the values it yields in place of the results.
    fn inline(&self, ctx: &mut Context, rewriter: &mut dyn Rewriter) {
        let op = self.get_operation();
        let block = self.get_body(ctx, 0);
        let ops = block.deref(ctx).iter(ctx).collect::<Vec<_>>();
        let (terminator, body) = ops.split_last().expect("a level's region ends in a yield");
        for &inner in body {
            rewriter.move_operation(ctx, inner, OpInsertionPoint::BeforeOperation(op));
        }
        let yielded = terminator.deref(ctx).operands().collect::<Vec<_>>();
        for (i, value) in yielded.into_iter().enumerate() {
            let result = op.deref(ctx).get_result(i);
            rewriter.replace_value_uses_with(ctx, result, value);
        }
        rewriter.erase_operation(ctx, op);
    }
}

/// The code the region holds, in the op's place: what tracing wrote before the op existed.
#[op_interface_impl]
impl LowerInterface for LevelOp {
    fn lower(&self, ctx: &mut Context, rewriter: &mut MatchRewriter) -> Result<()> {
        #[cfg(feature = "sequential-levels")]
        super::sequential::run_on_first_instance(ctx, rewriter, self)?;
        self.inline(ctx, rewriter);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_scope::test_scope;
    use cubecl::ir::{ElemType, ExpandValue, IntKind};

    #[test]
    fn trace_yields_and_returns_results_for_runtime_values() {
        let scope = test_scope();
        let (carrier, empty_results) = LevelOp::trace(&scope, |_| (42usize, Vec::new()));
        assert_eq!(carrier, 42);
        assert!(empty_results.is_empty());

        let (tag, results) = LevelOp::trace(&scope, |child| {
            let ty = ElemType::Int(IntKind::I32);
            let a = ExpandValue::constant(1i32.into(), ty).value(child);
            let b = ExpandValue::constant(2i32.into(), ty).value(child);
            ("two", vec![a, b])
        });
        assert_eq!(tag, "two");
        assert_eq!(results.len(), 2);
    }
}
