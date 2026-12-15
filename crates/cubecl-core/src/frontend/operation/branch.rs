use cubecl_ir::{ExpandValue, dialect::general::SelectOp};
use cubecl_macros::intrinsic;
use variadics_please::all_tuples_enumerated;

use crate as cubecl;
use crate::prelude::{CubePrimitive, Vector};
use crate::{ir::Scope, prelude::*};

/// Types that can be chosen by [`select()`].
///
/// Implemented for all [`CubePrimitive`] values as well as tuples up to arity 12 whose elements
/// also implement `CubeSelect`, including heterogeneous and nested tuples.
pub trait CubeSelect: CubeType<ExpandType: SelectExpand> {}

/// Expansion-side counterpart of [`CubeSelect`], performing elementwise selection on expanded
/// IR values.
pub trait SelectExpand: Sized {
    /// Selects between `then` and `or_else` using `condition` inside `scope`.
    fn __expand_select(
        scope: &Scope,
        condition: NativeExpand<bool>,
        then: Self,
        or_else: Self,
    ) -> Self;
}

impl<C: CubePrimitive> CubeSelect for C {}

impl<C: CubePrimitive> SelectExpand for NativeExpand<C> {
    fn __expand_select(
        scope: &Scope,
        condition: NativeExpand<bool>,
        then: Self,
        or_else: Self,
    ) -> Self {
        if let ExpandValue::Constant { value, .. } = condition.expand {
            return if value.as_bool() { then } else { or_else };
        }

        let condition = condition.read_value(scope);
        let then = then.read_value(scope);
        let or_else = or_else.read_value(scope);

        let [condition, then, or_else] =
            normalize_same_vectorization(scope, [condition, then, or_else]);
        let select = SelectOp::new(scope.ctx_mut(), condition, then, or_else);
        scope.register_with_result(&select).into()
    }
}

macro_rules! tuple_select {
    ($(($n:tt, $P:ident)),*) => {
        impl<$($P: CubeSelect),*> CubeSelect for ($($P,)*) {}

        impl<$($P: SelectExpand),*> SelectExpand for ($($P,)*) {
            fn __expand_select(
                scope: &Scope,
                condition: NativeExpand<bool>,
                then: Self,
                or_else: Self,
            ) -> Self {
                if let ExpandValue::Constant { value, .. } = condition.expand {
                    return if value.as_bool() { then } else { or_else };
                }

                // Read `condition` once so every element shares the same SSA value.
                let condition = condition.read_value(scope);
                ($(
                    $P::__expand_select(scope, condition.into(), then.$n, or_else.$n),
                )*)
            }
        }
    };
}

all_tuples_enumerated!(tuple_select, 1, 12, P);

/// Executes both branches, *then* selects a value based on the condition. This *should* be
/// branchless, but might depend on the compiler.
///
/// # Safety
///
/// Since both branches are *evaluated* regardless of the condition, both branches must be *valid*
/// regardless of the condition. Illegal memory accesses should not be done in either branch.
pub fn select<C: CubeSelect>(condition: bool, then: C, or_else: C) -> C {
    if condition { then } else { or_else }
}

/// Same as [`select()`] but with vectors instead.
#[cube]
pub fn select_many<C: Scalar, N: Size>(
    condition: Vector<bool, N>,
    then: Vector<C, N>,
    or_else: Vector<C, N>,
) -> Vector<C, N> {
    intrinsic!(|scope| select::expand(scope, condition.expand.into(), then, or_else))
}

pub mod select {
    use super::*;

    pub fn expand<C: CubePrimitive>(
        scope: &Scope,
        condition: NativeExpand<bool>,
        then: NativeExpand<C>,
        or_else: NativeExpand<C>,
    ) -> NativeExpand<C> {
        NativeExpand::<C>::__expand_select(scope, condition, then, or_else)
    }

    pub fn expand_select<S: SelectExpand>(
        scope: &Scope,
        condition: NativeExpand<bool>,
        then: S,
        or_else: S,
    ) -> S {
        S::__expand_select(scope, condition, then, or_else)
    }
}
