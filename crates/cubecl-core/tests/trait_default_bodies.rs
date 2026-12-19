#![allow(clippy::bool_assert_comparison)]

use cubecl::prelude::*;
use cubecl_core as cubecl;
use cubecl_core::ir::{
    AddressType,
    settings::{Dim3, ExecutionMode, KernelSettings},
};
use cubecl_ir::interfaces::TypedExt;

fn test_scope() -> Scope {
    Scope::root(KernelSettings::new(
        Dim3::new_single(),
        ExecutionMode::Checked,
        AddressType::U32,
    ))
}

#[cube]
trait Layout {
    fn is_contiguous(&self) -> bool;

    fn is_final(&self) -> bool {
        self.is_contiguous()
    }

    fn check(layout: &Self) -> bool {
        layout.is_final()
    }
}

#[derive(CubeType)]
struct Inherited {
    contiguous: bool,
}

#[cube]
impl Layout for Inherited {
    fn is_contiguous(&self) -> bool {
        self.contiguous
    }
}

#[derive(CubeType)]
struct Overridden {
    contiguous: bool,
}

#[cube]
impl Layout for Overridden {
    fn is_contiguous(&self) -> bool {
        self.contiguous
    }

    fn is_final(&self) -> bool {
        false
    }
}

#[cube]
fn check_layout<L: Layout>(layout: &L) -> bool {
    L::check(layout)
}

#[test]
fn trait_default_bodies() {
    let scope = Scope::root(KernelSettings::new(
        Dim3::new_single(),
        ExecutionMode::Checked,
        AddressType::U32,
    ));

    let contiguous = true
        .into_expand(&scope)
        .create_mut_place(&scope)
        .__expand_deref_method(&scope);

    let inherited = InheritedExpand { contiguous };
    let overridden = OverriddenExpand { contiguous };

    // The inherited default forwards the runtime value.
    let result = check_layout::expand::<Inherited>(&scope, &inherited);
    assert_eq!(result.expand, contiguous.expand);

    // The same default associated function dispatches to the override.
    let result = check_layout::expand::<Overridden>(&scope, &overridden);
    assert_eq!(result.expand.as_const().unwrap().as_bool(), false);
}

#[cube]
trait Bounds {
    fn is_final(&self) -> bool {
        false
    }

    fn rank() -> u32 {
        1
    }
}

#[derive(CubeType)]
struct DefaultBounds {
    #[allow(unused)]
    len: u32,
}

#[cube]
impl Bounds for DefaultBounds {}

#[derive(CubeType)]
struct MatrixBounds {
    #[allow(unused)]
    len: u32,
}

#[cube(force_expand)]
impl Bounds for MatrixBounds {
    fn rank() -> u32 {
        2
    }
}

#[cube]
fn check_bounds<B: Bounds>(bounds: &B) -> bool {
    bounds.is_final()
}

#[cube]
fn check_rank<B: Bounds>() -> u32 {
    B::rank()
}

#[test]
fn trait_inherits_all_defaults() {
    let scope = test_scope();
    let bounds = DefaultBoundsExpand {
        len: 16u32.into_expand(&scope),
    };

    let result = check_bounds::expand::<DefaultBounds>(&scope, &bounds);
    assert!(!result.expand.as_const().unwrap().as_bool());

    let rank = check_rank::expand::<DefaultBounds>(&scope);
    assert_eq!(rank.expand.as_const().unwrap().as_u32(), 1);
}

#[test]
fn trait_inherits_all_methods_but_overrides_associated_function() {
    let scope = test_scope();
    let bounds = MatrixBoundsExpand {
        len: 16u32.into_expand(&scope),
    };

    let result = check_bounds::expand::<MatrixBounds>(&scope, &bounds);
    assert!(!result.expand.as_const().unwrap().as_bool());

    let rank = check_rank::expand::<MatrixBounds>(&scope);
    assert_eq!(rank.expand.as_const().unwrap().as_u32(), 2);
}

#[cube]
trait StaticOnly {
    fn identity(value: u32) -> u32 {
        value
    }
}

#[derive(CubeType)]
struct StaticIdentity;

#[cube]
impl StaticOnly for StaticIdentity {}

#[cube]
fn static_identity(value: u32) -> u32 {
    StaticIdentity::identity(value)
}

#[test]
fn trait_static_only_without_cube_type() {
    let scope = test_scope();
    let value = 42u32.into_expand(&scope);

    let result = static_identity::expand(&scope, value);
    assert_eq!(result.expand, value.expand);
}

#[cube]
trait Snapshot: Sized {
    fn get(&self) -> u32;

    fn snapshot(self) -> Self {
        self
    }

    fn into_value(self) -> u32 {
        self.get()
    }
}

#[derive(CubeType)]
struct Counter {
    value: u32,
}

#[cube]
impl Snapshot for Counter {
    fn get(&self) -> u32 {
        self.value
    }
}

#[cube]
fn take_snapshot<T: Snapshot>(input: T) -> T {
    input.snapshot()
}

#[cube]
fn consume_snapshot<T: Snapshot>(input: T) -> u32 {
    input.into_value()
}

#[test]
fn trait_default_owned_receiver_reads_place() {
    let scope = test_scope();
    let value = 42u32.into_expand(&scope).create_mut_place(&scope);

    let result = take_snapshot::expand::<Counter>(&scope, CounterExpand { value });

    assert!(value.value(&scope).is_ptr(scope.ctx()));
    assert!(!result.value.value(&scope).is_ptr(scope.ctx()));
    assert_ne!(result.value.expand, value.expand);
}

#[test]
fn trait_default_owned_receiver_calls_required_method() {
    let scope = test_scope();
    let value = 42u32.into_expand(&scope).create_mut_place(&scope);

    let result = consume_snapshot::expand::<Counter>(&scope, CounterExpand { value });

    assert!(value.value(&scope).is_ptr(scope.ctx()));
    assert!(!result.value(&scope).is_ptr(scope.ctx()));
}
