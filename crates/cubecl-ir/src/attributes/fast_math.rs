use pliron::{
    builtin::op_interfaces::OneResultInterface,
    context::{Context, Ptr},
    derive::pliron_attr,
    dict_key,
    operation::Operation,
};

use crate::{EnumSet, FastMath, dialect::OperationPtrExt, interfaces::TypedExt};

dict_key!(
    /// The [`FastMath`] flags a float operation was expanded with. Absent without any.
    ATTR_FAST_MATH,
    "fast_math"
);

/// A set of [`FastMath`] flags, as [`EnumSet::as_u64`].
#[pliron_attr(name = "cube.fast_math", format = "$0", verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Copy, Debug, Hash)]
pub struct FastMathAttr(u64);

/// The [`FastMath`] flags that apply to `op`.
pub fn fast_math(ctx: &Context, op: Ptr<Operation>) -> EnumSet<FastMath> {
    op.get_attr::<FastMathAttr>(ctx, &ATTR_FAST_MATH)
        .map(|attr| EnumSet::from_u64_truncated(attr.0))
        .unwrap_or_default()
}

/// Keep `flags` on `op` if it computes a float, or a vector of them.
pub(crate) fn set_fast_math(ctx: &Context, op: &dyn OneResultInterface, flags: EnumSet<FastMath>) {
    let scalar = op.get_result(ctx).try_get_scalar_elem_ty(ctx);
    if scalar.is_some_and(|ty| ty.is_float(ctx)) {
        let attr = FastMathAttr(flags.as_u64());
        op.get_operation().set_attr(ctx, &ATTR_FAST_MATH, attr);
    }
}
