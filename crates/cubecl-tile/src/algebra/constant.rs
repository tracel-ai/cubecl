//! Integer arithmetic on kernel values that evaluates constants at expand time.

use cubecl::ir::{
    ConstantValue, ExpandValue, Scope,
    interfaces::{ScalarType, TypedExt},
    try_cast_ty,
};
use cubecl::prelude::*;
use cubecl::unexpanded;

/// Arithmetic on an integer kernel value that a constant survives.
pub trait Integer: Sized {
    /// `self + rhs`; `x + 0` passes through.
    fn plus(self, _rhs: Self) -> Self {
        unexpanded!()
    }
    /// `self - rhs`; `x - 0` passes through.
    fn minus(self, _rhs: Self) -> Self {
        unexpanded!()
    }
    /// `self * rhs`; `x * 1` passes through, `x * 0` is `0`.
    fn times(self, _rhs: Self) -> Self {
        unexpanded!()
    }
    /// `self / rhs`; `x / 1` passes through.
    fn divided_by(self, _rhs: Self) -> Self {
        unexpanded!()
    }
    /// `self % rhs`; `x % 1` is `0`.
    fn remainder(self, _rhs: Self) -> Self {
        unexpanded!()
    }
    /// The smaller of the two; two constants give a constant.
    fn min_with(self, _rhs: Self) -> Self {
        unexpanded!()
    }
    /// The larger of the two; two constants give a constant.
    fn max_with(self, _rhs: Self) -> Self {
        unexpanded!()
    }
    /// The value re-typed to `To`, a constant staying constant.
    fn cast<To: Int>(self) -> To {
        unexpanded!()
    }
    /// The comptime constant this value holds, if any.
    fn constant(self) -> Option<u64> {
        unexpanded!()
    }
}

impl Integer for u32 {}
impl Integer for usize {}
impl Integer for i32 {}

/// Constant-keeping sums over the elements at comptime `picks`.
pub trait IntegerSeq<C: Int>: Sized {
    /// Sum of the picked elements (empty picks give `0`).
    fn sum(&self, _picks: Vec<usize>) -> C {
        unexpanded!()
    }
}

impl<C: Int + Integer> IntegerSeq<C> for Sequence<C> {}

/// The constant a non-negative integer expand element holds, if any.
pub fn constant<C: Int>(e: &NativeExpand<C>) -> Option<u64> {
    match e.expand.as_const() {
        Some(ConstantValue::UInt(v)) => Some(v),
        Some(ConstantValue::Int(v)) if v >= 0 => Some(v as u64),
        _ => None,
    }
}

fn constant_like<C: Int>(scope: &Scope, v: u64, e: &NativeExpand<C>) -> NativeExpand<C> {
    let ty = match e.expand {
        ExpandValue::Value(val) => value_elem_type(scope, val),
        ExpandValue::Constant { ty, .. } => ty,
    };
    ExpandValue::constant(v.into(), ty).into()
}

/// The element type of the scalar value `val`.
fn value_elem_type(scope: &Scope, val: cubecl::ir::pliron::value::Value) -> ElemType {
    let ctx = scope.ctx();
    let scalar = val.try_get_scalar_elem_ty(ctx).unwrap().deref(ctx);
    try_cast_ty!(scalar, ctx, dyn ScalarType).elem_type(ctx)
}

pub fn simplified_add<C: Int>(
    scope: &Scope,
    lhs: NativeExpand<C>,
    rhs: NativeExpand<C>,
) -> NativeExpand<C> {
    match (constant(&lhs), constant(&rhs)) {
        // Guard against overflow and keep positive sums within `i32::MAX`, as `C` may be `i32`.
        (Some(a), Some(b)) if a.checked_add(b).is_some_and(|s| s <= i32::MAX as u64) => {
            constant_like(scope, a + b, &lhs)
        }
        (Some(0), None) => rhs,
        (None, Some(0)) => lhs,
        _ => AddExpand::__expand_add_method(lhs, scope, rhs),
    }
}

fn simplified_sub<C: Int>(
    scope: &Scope,
    lhs: NativeExpand<C>,
    rhs: NativeExpand<C>,
) -> NativeExpand<C> {
    match (constant(&lhs), constant(&rhs)) {
        (Some(a), Some(b)) if a >= b => constant_like(scope, a - b, &lhs),
        (None, Some(0)) => lhs,
        _ => SubExpand::__expand_sub_method(lhs, scope, rhs),
    }
}

pub fn simplified_mul<C: Int>(
    scope: &Scope,
    lhs: NativeExpand<C>,
    rhs: NativeExpand<C>,
) -> NativeExpand<C> {
    match (constant(&lhs), constant(&rhs)) {
        // A wrapped (negative) coefficient is never folded: its product would not wrap. The same
        // guard keeps positive products within `i32::MAX`, as `C` may be `i32`.
        (Some(a), Some(b)) if a.checked_mul(b).is_some_and(|p| p <= i32::MAX as u64) => {
            constant_like(scope, a * b, &lhs)
        }
        (Some(0), None) | (None, Some(0)) => constant_like(scope, 0, &lhs),
        (Some(1), None) => rhs,
        (None, Some(1)) => lhs,
        _ => MulExpand::__expand_mul_method(lhs, scope, rhs),
    }
}

fn simplified_div<C: Int>(
    scope: &Scope,
    lhs: NativeExpand<C>,
    rhs: NativeExpand<C>,
) -> NativeExpand<C> {
    match (constant(&lhs), constant(&rhs)) {
        (Some(a), Some(b)) if b != 0 => constant_like(scope, a / b, &lhs),
        (None, Some(1)) => lhs,
        // A divisor here is an extent, never 0.
        (Some(0), None) => constant_like(scope, 0, &lhs),
        _ => DivExpand::__expand_div_method(lhs, scope, rhs),
    }
}

fn simplified_rem<C: Int>(
    scope: &Scope,
    lhs: NativeExpand<C>,
    rhs: NativeExpand<C>,
) -> NativeExpand<C> {
    match (constant(&lhs), constant(&rhs)) {
        (Some(a), Some(b)) if b != 0 => constant_like(scope, a % b, &lhs),
        (None, Some(1)) | (Some(0), None) => constant_like(scope, 0, &lhs),
        _ => RemExpand::__expand_rem_method(lhs, scope, rhs),
    }
}

fn simplified_min<C: Int>(
    scope: &Scope,
    lhs: NativeExpand<C>,
    rhs: NativeExpand<C>,
) -> NativeExpand<C> {
    match (constant(&lhs), constant(&rhs)) {
        (Some(a), Some(b)) => constant_like(scope, a.min(b), &lhs),
        _ => C::__expand_min(scope, lhs, rhs),
    }
}

fn simplified_max<C: Int>(
    scope: &Scope,
    lhs: NativeExpand<C>,
    rhs: NativeExpand<C>,
) -> NativeExpand<C> {
    match (constant(&lhs), constant(&rhs)) {
        (Some(a), Some(b)) => constant_like(scope, a.max(b), &lhs),
        _ => C::__expand_max(scope, lhs, rhs),
    }
}

/// Expand twin of [`Integer`]; blanket on integer expand elements.
pub trait IntegerExpand<C: Int>: Sized {
    fn __expand_plus_method(self, scope: &Scope, rhs: Self) -> Self;
    fn __expand_minus_method(self, scope: &Scope, rhs: Self) -> Self;
    fn __expand_times_method(self, scope: &Scope, rhs: Self) -> Self;
    fn __expand_divided_by_method(self, scope: &Scope, rhs: Self) -> Self;
    fn __expand_remainder_method(self, scope: &Scope, rhs: Self) -> Self;
    fn __expand_min_with_method(self, scope: &Scope, rhs: Self) -> Self;
    fn __expand_max_with_method(self, scope: &Scope, rhs: Self) -> Self;
    fn __expand_cast_method<To: Int>(self, scope: &Scope) -> NativeExpand<To>;
    fn __expand_constant_method(self, scope: &Scope) -> Option<u64>;
}

impl<C: Int> IntegerExpand<C> for NativeExpand<C> {
    fn __expand_plus_method(self, scope: &Scope, rhs: Self) -> Self {
        simplified_add(scope, self, rhs)
    }
    fn __expand_minus_method(self, scope: &Scope, rhs: Self) -> Self {
        simplified_sub(scope, self, rhs)
    }
    fn __expand_times_method(self, scope: &Scope, rhs: Self) -> Self {
        simplified_mul(scope, self, rhs)
    }
    fn __expand_divided_by_method(self, scope: &Scope, rhs: Self) -> Self {
        simplified_div(scope, self, rhs)
    }
    fn __expand_remainder_method(self, scope: &Scope, rhs: Self) -> Self {
        simplified_rem(scope, self, rhs)
    }
    fn __expand_min_with_method(self, scope: &Scope, rhs: Self) -> Self {
        simplified_min(scope, self, rhs)
    }
    fn __expand_max_with_method(self, scope: &Scope, rhs: Self) -> Self {
        simplified_max(scope, self, rhs)
    }
    fn __expand_cast_method<To: Int>(self, scope: &Scope) -> NativeExpand<To> {
        match constant(&self) {
            Some(v) => ExpandValue::constant(v.into(), To::elem_type(scope)).into(),
            None => To::__expand_cast_from(scope, self),
        }
    }
    fn __expand_constant_method(self, _scope: &Scope) -> Option<u64> {
        constant(&self)
    }
}

/// Expand twin of [`IntegerSeq`]; blanket on integer sequences.
pub trait IntegerSeqExpand<C: Int>: Sized {
    fn __expand_sum_method(&self, scope: &Scope, picks: Vec<usize>) -> NativeExpand<C>;
}

impl<C: Int> IntegerSeqExpand<C> for SequenceExpand<C> {
    fn __expand_sum_method(&self, scope: &Scope, picks: Vec<usize>) -> NativeExpand<C> {
        let mut acc: NativeExpand<C> =
            ExpandValue::constant(0u64.into(), C::elem_type(scope)).into();
        for i in picks {
            let e = *self.__expand_index_method(scope, NativeExpand::from_lit(scope, i));
            acc = simplified_add(scope, acc, e);
        }
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_scope::test_scope;

    fn u32_constant(scope: &Scope, value: u64) -> NativeExpand<u32> {
        ExpandValue::constant(value.into(), u32::elem_type(scope)).into()
    }

    /// Two constants whose sum passes `i32::MAX` stay an addition: folded, the sum would not fit
    /// an `i32` operand.
    #[test]
    fn a_sum_past_i32_max_is_not_folded() {
        let scope = test_scope();
        let half = 1u64 << 30;
        let sum = simplified_add(
            &scope,
            u32_constant(&scope, half),
            u32_constant(&scope, half),
        );
        assert_eq!(constant(&sum), None);
    }

    /// Two constants whose sum fits an `i32` fold into one.
    #[test]
    fn a_sum_within_i32_max_is_folded() {
        let scope = test_scope();
        let sum = simplified_add(&scope, u32_constant(&scope, 2), u32_constant(&scope, 3));
        assert_eq!(constant(&sum), Some(5));
    }
}
