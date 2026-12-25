use cubecl::prelude::*;
use cubecl_core as cubecl;
use cubecl_core::ir::{
    AddressType,
    dialect::{OperationPtrExt, branch::IfOp, memory::StoreOp},
    pliron::{builtin::attributes::UnitAttr, ident, op::Op, value::Value},
    settings::{Dim3, ExecutionMode, KernelSettings},
};
use pliron::linked_list::ContainsLinkedList;

#[derive(CubeType)]
#[allow(dead_code, reason = "the test inspects the expanded fields")]
struct Pair {
    first: u32,
    second: u32,
}

#[cube]
fn select_pair(flag: bool, a: u32, b: u32) -> Pair {
    if flag {
        Pair {
            first: a,
            second: b,
        }
    } else {
        Pair {
            second: a,
            first: b,
        }
    }
}

#[derive(CubeType, CubeTypeMut)]
#[allow(dead_code, reason = "the test inspects the expanded fields")]
struct Inner {
    x: u32,
}

#[derive(CubeType, CubeTypeMut)]
#[allow(dead_code, reason = "the test inspects the expanded fields")]
struct Outer {
    inner: Inner,
}

#[cube]
fn select_nested(flag: bool, a: Inner, b: Inner) -> Outer {
    if flag {
        Outer { inner: a }
    } else {
        Outer { inner: b }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Mode {
    Fast,
}

#[derive(CubeType, CubeTypeMut)]
#[allow(dead_code, reason = "the test inspects the expanded fields")]
struct Tagged {
    x: u32,
    #[cube(comptime)]
    size: usize,
    #[cube(comptime)]
    mode: Mode,
}

#[cube]
fn select_tagged(
    flag: bool,
    a: u32,
    b: u32,
    #[comptime] size: usize,
    #[comptime] mode: Mode,
) -> Tagged {
    #[likely_uniform]
    if flag {
        Tagged {
            x: a,
            size,
            mode: mode.clone(),
        }
    } else {
        Tagged { x: b, size, mode }
    }
}

fn test_scope() -> Scope {
    Scope::root(KernelSettings::new(
        Dim3::new_single(),
        ExecutionMode::Checked,
        AddressType::U32,
    ))
}

/// Both arms of the only `if` in the entry block store to `slot`, in order `a`, `b`.
fn assert_arms_store(scope: &Scope, slot: Value, a: Value, b: Value) -> IfOp {
    let ctx = scope.ctx();
    let entry = scope.state().entry_func.get_entry_block(ctx);
    let definition = slot.defining_op().expect("the field has a parent slot");
    assert_eq!(definition.deref(ctx).get_parent_block(), Some(entry));
    let branch = entry
        .deref(ctx)
        .iter(ctx)
        .find_map(|op| op.as_op::<IfOp>(ctx))
        .expect("the runtime condition emits an if");
    for (block, value) in [(branch.then_block(ctx), a), (branch.else_block(ctx), b)] {
        let stores: Vec<_> = block
            .deref(ctx)
            .iter(ctx)
            .filter_map(|op| op.as_op::<StoreOp>(ctx))
            .map(|store| (store.ptr(ctx), store.value(ctx)))
            .collect();
        assert_eq!(stores, [(slot, value)]);
    }
    branch
}

#[test]
fn nested_struct_fields_write_to_the_same_parent_slot() {
    let scope = test_scope();
    let flag = false
        .into_expand(&scope)
        .create_mut_place(&scope)
        .read_value(&scope);
    let a = 1u32.into_expand(&scope).value(&scope);
    let b = 2u32.into_expand(&scope).value(&scope);
    let result = select_nested::expand(
        &scope,
        flag.into(),
        InnerExpand { x: a.into() },
        InnerExpand { x: b.into() },
    );

    assert_arms_store(&scope, result.inner.x.value(&scope), a, b);
}

#[test]
fn comptime_fields_and_likely_uniform_are_kept() {
    let scope = test_scope();
    let flag = false
        .into_expand(&scope)
        .create_mut_place(&scope)
        .read_value(&scope);
    let a = 1u32.into_expand(&scope).value(&scope);
    let b = 2u32.into_expand(&scope).value(&scope);
    let result = select_tagged::expand(&scope, flag.into(), a.into(), b.into(), 3, Mode::Fast);

    assert_eq!(result.size, 3);
    assert_eq!(result.mode, Mode::Fast);
    let branch = assert_arms_store(&scope, result.x.value(&scope), a, b);
    let marker = branch
        .get_operation()
        .get_attr::<UnitAttr>(scope.ctx(), &ident!("likely_uniform"));
    assert!(marker.is_some());
}

#[test]
fn reordered_fields_write_to_the_same_parent_slots() {
    let scope = test_scope();
    let flag = false
        .into_expand(&scope)
        .create_mut_place(&scope)
        .read_value(&scope);
    let a = 1u32.into_expand(&scope).value(&scope);
    let b = 2u32.into_expand(&scope).value(&scope);
    let result = select_pair::expand(&scope, flag.into(), a.into(), b.into());

    let first = result.first.value(&scope);
    let second = result.second.value(&scope);
    assert_ne!(first, second);
    let ctx = scope.ctx();
    let entry = scope.state().entry_func.get_entry_block(ctx);
    for slot in [first, second] {
        let definition = slot.defining_op().expect("the field has a parent slot");
        assert_eq!(definition.deref(ctx).get_parent_block(), Some(entry));
    }
    let branch = entry
        .deref(ctx)
        .iter(ctx)
        .find_map(|op| op.as_op::<IfOp>(ctx))
        .expect("the runtime condition emits an if");
    assert_eq!(branch.condition(ctx), flag);

    for (block, first_value, second_value) in [
        (branch.then_block(ctx), a, b),
        (branch.else_block(ctx), b, a),
    ] {
        let stores: Vec<_> = block
            .deref(ctx)
            .iter(ctx)
            .filter_map(|op| op.as_op::<StoreOp>(ctx))
            .map(|store| (store.ptr(ctx), store.value(ctx)))
            .collect();
        assert_eq!(stores.len(), 2);
        assert!(stores.contains(&(first, first_value)));
        assert!(stores.contains(&(second, second_value)));
    }
}
