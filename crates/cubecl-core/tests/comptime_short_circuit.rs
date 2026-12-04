//! `&&` and `||` over a comptime left operand pick their value on the host: they emit no `and`,
//! no `or` and no branch, and the comparison on their right only when it decides the value.

use cubecl::prelude::*;
use cubecl_core as cubecl;
use cubecl_core::ir::{
    AddressType,
    dialect::branch::IfOp,
    pliron::{builtin::attributes::UnitAttr, ident, linked_list::ContainsLinkedList},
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
fn pick_below_no_speculate(tile: u32, tiles: u32) -> u32 {
    #[no_speculate]
    if tile < tiles { tile } else { tiles }
}

#[test]
fn no_speculate_if_marks_branch_op() {
    expand_counting(|scope, tile, tiles| {
        pick_below_no_speculate::expand(scope, tile, tiles);
        let ctx = scope.ctx();
        let block = scope.state().entry_func.get_entry_block(ctx);
        let branch = block
            .deref(ctx)
            .iter(ctx)
            .find(|op| op.is_op::<IfOp>(ctx))
            .unwrap();
        assert!(
            branch
                .get_attr::<UnitAttr>(ctx, &ident!("no_speculate"))
                .is_some()
        );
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
