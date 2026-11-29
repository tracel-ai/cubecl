use cubecl::prelude::*;
use cubecl_core as cubecl;
use cubecl_core::ir::{
    AddressType,
    dialect::{OperationPtrExt, branch::IfOp, memory::StoreOp},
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

#[test]
fn reordered_fields_write_to_the_same_parent_slots() {
    let scope = Scope::root(KernelSettings::new(
        Dim3::new_single(),
        ExecutionMode::Checked,
        AddressType::U32,
    ));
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
