//! `&&` and `||` over a comptime left operand pick their value on the host: they emit no `and`,
//! no `or` and no branch, and the comparison on their right only when it decides the value.

use cubecl::prelude::*;
use cubecl_core as cubecl;
use cubecl_core::ir::{
    AddressType,
    dialect::branch::{IfOp, RangeLoopOp, WhileOp},
    pliron::irbuild::inserter::OpInsertionPoint,
    pliron::{
        builtin::attributes::UnitAttr, context::Ptr, ident, linked_list::ContainsLinkedList,
        op::Op, operation::Operation,
    },
    prelude::OperationPtrExt,
    settings::{Dim3, ExecutionMode, KernelSettings},
};

#[cube]
fn and_below(tile: u32, tiles: u32, #[comptime] reversed: bool) -> bool {
    reversed && tile < tiles
}

#[cube]
fn or_below(tile: u32, tiles: u32, #[comptime] reversed: bool) -> bool {
    reversed || tile < tiles
}

#[cube]
fn pick_below(tile: u32, tiles: u32, #[comptime] reversed: bool) -> u32 {
    if reversed && tile < tiles {
        tile
    } else {
        tiles
    }
}

#[cube]
fn pick_below_likely_uniform(tile: u32, tiles: u32) -> u32 {
    #[likely_uniform]
    if tile < tiles { tile } else { tiles }
}

#[test]
fn likely_uniform_if_marks_branch_op() {
    expand_counting(|scope, tile, tiles| {
        pick_below_likely_uniform::expand(scope, tile, tiles);
        let ctx = scope.ctx();
        let block = scope.state().entry_func.get_entry_block(ctx);
        let branch = block
            .deref(ctx)
            .iter(ctx)
            .find(|op| op.is_op::<IfOp>(ctx))
            .unwrap();
        assert!(
            branch
                .get_attr::<UnitAttr>(ctx, &ident!("likely_uniform"))
                .is_some()
        );
    });
}

#[cube]
fn sum_range_likely_uniform(tile: u32, tiles: u32) -> u32 {
    let mut sum = 0u32;
    #[likely_uniform]
    for i in tile..tiles {
        for j in 0..i {
            sum += j;
        }
    }
    sum
}

#[cube]
fn sum_range_until_likely_uniform(tile: u32, tiles: u32) -> u32 {
    let mut sum = 0u32;
    #[likely_uniform]
    for i in tile..tiles {
        if sum > tiles {
            break;
        }
        sum += i;
    }
    sum
}

#[cube]
fn count_while_likely_uniform(tile: u32, tiles: u32) -> u32 {
    let mut i = tile;
    #[likely_uniform]
    while i < tiles {
        i += 1;
    }
    i
}

#[cube]
fn count_loop_likely_uniform(tile: u32, tiles: u32) -> u32 {
    let mut i = tile;
    #[likely_uniform]
    loop {
        if i >= tiles {
            break;
        }
        i += 1;
    }
    i
}

#[cube]
fn sum_range_return_likely_uniform(tile: u32, tiles: u32) -> u32 {
    let mut sum = 0u32;
    #[likely_uniform]
    for i in tile..tiles {
        if sum > tiles {
            return i;
        }
        sum += i;
    }
    sum
}

#[cube]
fn sum_range_terminate_likely_uniform(tile: u32, tiles: u32) {
    let mut sum = 0u32;
    #[likely_uniform]
    for i in tile..tiles {
        if sum > tiles {
            terminate!();
        }
        sum += i;
    }
}

#[cube]
fn sum_stepped_likely_uniform(tile: u32, tiles: u32) -> u32 {
    let mut sum = 0u32;
    #[likely_uniform]
    for i in range_stepped(tile, tiles, 2u32) {
        sum += i;
    }
    sum
}

#[cube]
fn sum_sequence_likely_uniform(tile: u32, tiles: u32) -> u32 {
    let mut items = Sequence::<u32>::new();
    items.push(tile);
    items.push(tiles);
    let mut sum = 0u32;
    #[likely_uniform]
    for item in items {
        for i in 0..item {
            sum += i;
        }
    }
    sum
}

#[cube]
fn sum_range(tile: u32, tiles: u32) -> u32 {
    let mut sum = 0u32;
    for i in tile..tiles {
        sum += i;
    }
    sum
}

/// Expands to no ops at all.
struct Nothing;

impl Iterable for Nothing {
    type Item = ();

    fn expand(self, _scope: &Scope, _body: &mut dyn FnMut(&Scope, ())) {}

    fn expand_unroll(self, _scope: &Scope, _body: &mut dyn FnMut(&Scope, ())) {}
}

/// The single op of type `T` in the kernel's entry block.
fn entry_op<T: Op>(scope: &Scope) -> Ptr<Operation> {
    let ctx = scope.ctx();
    let block = scope.state().entry_func.get_entry_block(ctx);
    let mut ops = block.deref(ctx).iter(ctx).filter(|op| op.is_op::<T>(ctx));
    let op = ops.next().unwrap();
    assert!(ops.next().is_none());
    op
}

fn is_likely_uniform(scope: &Scope, op: Ptr<Operation>) -> bool {
    op.get_attr::<UnitAttr>(scope.ctx(), &ident!("likely_uniform"))
        .is_some()
}

#[test]
fn likely_uniform_for_marks_only_its_loop() {
    expand_counting(|scope, tile, tiles| {
        sum_range_likely_uniform::expand(scope, tile, tiles);
        let outer = entry_op::<RangeLoopOp>(scope);
        assert!(is_likely_uniform(scope, outer));

        let ctx = scope.ctx();
        let body = outer
            .deref(ctx)
            .get_region(0)
            .deref(ctx)
            .get_head()
            .unwrap();
        let inner = body
            .deref(ctx)
            .iter(ctx)
            .find(|op| op.is_op::<RangeLoopOp>(ctx))
            .unwrap();
        assert!(!is_likely_uniform(scope, inner));
    });
}

#[test]
fn likely_uniform_for_with_break_marks_its_while_loop() {
    expand_counting(|scope, tile, tiles| {
        sum_range_until_likely_uniform::expand(scope, tile, tiles);
        assert!(is_likely_uniform(scope, entry_op::<WhileOp>(scope)));
    });
}

#[test]
fn likely_uniform_while_marks_loop() {
    expand_counting(|scope, tile, tiles| {
        count_while_likely_uniform::expand(scope, tile, tiles);
        assert!(is_likely_uniform(scope, entry_op::<WhileOp>(scope)));
    });
}

#[test]
fn likely_uniform_loop_marks_loop() {
    expand_counting(|scope, tile, tiles| {
        count_loop_likely_uniform::expand(scope, tile, tiles);
        let op = entry_op::<WhileOp>(scope);
        assert!(is_likely_uniform(scope, op));
    });
}

#[test]
fn likely_uniform_for_with_return_marks_its_while_loop() {
    expand_counting(|scope, tile, tiles| {
        sum_range_return_likely_uniform::expand(scope, tile, tiles);
        assert!(is_likely_uniform(scope, entry_op::<WhileOp>(scope)));
    });
}

#[test]
fn likely_uniform_for_with_terminate_marks_its_while_loop() {
    expand_counting(|scope, tile, tiles| {
        sum_range_terminate_likely_uniform::expand(scope, tile, tiles);
        assert!(is_likely_uniform(scope, entry_op::<WhileOp>(scope)));
    });
}

#[test]
fn likely_uniform_for_stepped_marks_its_loop() {
    expand_counting(|scope, tile, tiles| {
        sum_stepped_likely_uniform::expand(scope, tile, tiles);
        assert!(is_likely_uniform(scope, entry_op::<RangeLoopOp>(scope)));
    });
}

#[test]
fn likely_uniform_for_over_sequence_leaves_body_loops_unmarked() {
    expand_counting(|scope, tile, tiles| {
        sum_sequence_likely_uniform::expand(scope, tile, tiles);
        let ctx = scope.ctx();
        let block = scope.state().entry_func.get_entry_block(ctx);
        let loops: Vec<_> = block
            .deref(ctx)
            .iter(ctx)
            .filter(|op| op.is_op::<RangeLoopOp>(ctx))
            .collect();
        assert_eq!(loops.len(), 2);
        assert!(loops.iter().all(|op| !is_likely_uniform(scope, *op)));
    });
}

#[test]
fn likely_uniform_for_over_nothing_leaves_existing_loops_unmarked() {
    expand_counting(|scope, tile, tiles| {
        sum_range::expand(scope, tile, tiles);
        let existing = entry_op::<RangeLoopOp>(scope);
        scope
            .inserter()
            .set_insertion_point(OpInsertionPoint::BeforeOperation(existing));

        for_expand_with_likely_uniform(scope, Nothing, false, true, |_, _| {});
        assert!(!is_likely_uniform(scope, existing));
    });
}

/// The number of ops in the kernel's entry block.
fn op_count(scope: &Scope) -> usize {
    let ctx = scope.ctx();
    let block = scope.state().entry_func.get_entry_block(ctx);
    block.deref(ctx).iter(ctx).count()
}

/// Runs `expand` over two runtime `u32` values on a new kernel scope, and returns its value and
/// the number of ops it inserted.
fn expand_counting<T>(
    expand: impl FnOnce(&Scope, NativeExpand<u32>, NativeExpand<u32>) -> T,
) -> (T, usize) {
    let scope = Scope::root(KernelSettings::new(
        Dim3::new_single(),
        ExecutionMode::Checked,
        AddressType::U32,
    ));
    let runtime = |value: u32| {
        value
            .into_expand(&scope)
            .create_mut_place(&scope)
            .__expand_deref_method(&scope)
    };
    let (tile, tiles) = (runtime(1), runtime(2));
    let before = op_count(&scope);
    let value = expand(&scope, tile, tiles);
    let inserted = op_count(&scope) - before;
    (value, inserted)
}

fn comptime_bool(value: &NativeExpand<bool>) -> Option<bool> {
    value.expand.as_const().map(|it| it.as_bool())
}

#[test]
fn comptime_false_and_emits_nothing() {
    let (value, inserted) =
        expand_counting(|scope, tile, tiles| and_below::expand(scope, tile, tiles, false));
    assert_eq!(comptime_bool(&value), Some(false));
    assert_eq!(inserted, 0);
}

#[test]
fn comptime_true_and_is_its_right_operand() {
    let (value, inserted) =
        expand_counting(|scope, tile, tiles| and_below::expand(scope, tile, tiles, true));
    assert_eq!(comptime_bool(&value), None);
    // The comparison alone: no `and` and no branch.
    assert_eq!(inserted, 1);
}

#[test]
fn comptime_true_or_emits_nothing() {
    let (value, inserted) =
        expand_counting(|scope, tile, tiles| or_below::expand(scope, tile, tiles, true));
    assert_eq!(comptime_bool(&value), Some(true));
    assert_eq!(inserted, 0);
}

#[test]
fn comptime_false_or_is_its_right_operand() {
    let (value, inserted) =
        expand_counting(|scope, tile, tiles| or_below::expand(scope, tile, tiles, false));
    assert_eq!(comptime_bool(&value), None);
    assert_eq!(inserted, 1);
}

#[test]
fn comptime_false_and_collapses_the_if() {
    let (kept_else, inserted) = expand_counting(|scope, tile, tiles| {
        let expected = tiles.expand;
        pick_below::expand(scope, tile, tiles, false).expand == expected
    });
    assert!(kept_else, "the `if` should take its else value as is");
    assert_eq!(inserted, 0);
}
