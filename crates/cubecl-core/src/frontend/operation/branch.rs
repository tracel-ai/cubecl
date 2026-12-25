use cubecl_common::{e2m1, e2m1x2, e2m3, e3m2, e4m3, e5m2, flex32, tf32, ue8m0};
use cubecl_ir::{ExpandValue, dialect::general::SelectOp};
use cubecl_macros::intrinsic;
use half::{bf16, f16};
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

/// Argument wrapper for [`select::expand`].
///
/// Wrapping the expanded value in a local newtype lets `#[cube]`'s normal `(#arg).into()` call
/// expansion convert both primitive values/literals and tuples (including literal tuples like
/// `(1, 2)`) without hitting Rust's orphan rules or needing special-casing in `cubecl-macros`.
pub struct SelectArg<C: CubeSelect>(pub C::ExpandType);

impl<C: CubePrimitive> CubeSelect for C {}

impl<C: CubePrimitive> From<NativeExpand<C>> for SelectArg<C> {
    fn from(value: NativeExpand<C>) -> Self {
        Self(value)
    }
}

macro_rules! from_select_const {
    ($($lit:ty),* $(,)?) => {
        $(
            impl From<$lit> for SelectArg<$lit> {
                fn from(value: $lit) -> Self {
                    Self(value.into())
                }
            }
        )*
    };
}

from_select_const!(
    u8,
    u16,
    u32,
    u64,
    usize,
    isize,
    i8,
    i16,
    i32,
    i64,
    f16,
    bf16,
    flex32,
    tf32,
    f32,
    f64,
    e2m1,
    e2m1x2,
    e2m3,
    e3m2,
    e4m3,
    e5m2,
    ue8m0,
    bool,
    num_complex::Complex<f32>,
    num_complex::Complex<f64>,
);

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
    ($(($n:tt, $P:ident, $A:ident)),*) => {
        impl<$($P: CubeSelect),*> CubeSelect for ($($P,)*) {}

        impl<$($P: CubeSelect, $A: Into<SelectArg<$P>>),*> From<($($A,)*)>
            for SelectArg<($($P,)*)>
        {
            fn from(value: ($($A,)*)) -> Self {
                Self(($(value.$n.into().0,)*))
            }
        }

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

all_tuples_enumerated!(tuple_select, 1, 12, P, A);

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
    intrinsic!(|scope| select::expand(scope, condition.expand.into(), then.into(), or_else.into()))
}

pub mod select {
    use super::*;

    pub fn expand<C: CubeSelect>(
        scope: &Scope,
        condition: NativeExpand<bool>,
        then: SelectArg<C>,
        or_else: SelectArg<C>,
    ) -> C::ExpandType {
        C::ExpandType::__expand_select(scope, condition, then.0, or_else.0)
    }
}
