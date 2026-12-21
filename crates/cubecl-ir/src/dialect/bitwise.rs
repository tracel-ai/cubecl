#![allow(clippy::redundant_guards, reason = "-1 is bugged with the macro")]

use cubecl_macros_internal::{const_eval, simplify};
use pliron::{
    builtin::{
        attributes::IntegerAttr,
        types::{IntegerType, Signedness},
    },
    r#type::TypedHandle,
    utils::apint::{APInt, bw},
};

use crate::{
    Commutative, ConstantValue,
    attributes::{IndexAttr, IntAttrExt},
    dialect::{
        cmp::{is_max_uint, width},
        math::int_attr,
    },
    interfaces::TypedExt,
    prelude::*,
};
use crate::{
    dialect::{pure_binop, pure_unop},
    types::VectorType,
};

pure_binop!("bitwise.and", BitwiseAndOp);
Commutative!(BitwiseAndOp);
const_eval!(BitwiseAndOp, {
    [IndexAttr, IntegerAttr(u8, u16, u32, u64)]: |lhs, rhs| lhs & rhs,
    // x & 0 -> 0; 0 & x -> 0;
    custom: |lhs, rhs| match lhs.or(rhs)?.as_int(ctx)?.is_zero() {
        true => Some(int_attr(ctx, self.result_type(ctx), 0)),
        false => None
    }
});
simplify!(BitwiseAndOp, {
    // -1 & x -> x
    |lhs, _| match lhs?.as_const_val(ctx)? {
        ConstantValue::Int(val) if val == -1 => {
            Some(self.rhs(ctx))
        }
        ConstantValue::UInt(val) if is_max_uint(ctx, lhs?.get_type(ctx), val) => {
            Some(self.rhs(ctx))
        }
        _ => None?,
    },
    // x & -1 -> x
    |_, rhs| match rhs?.as_const_val(ctx)? {
        ConstantValue::Int(val) if val == -1 => {
            Some(self.lhs(ctx))
        }
        ConstantValue::UInt(val) if is_max_uint(ctx, rhs?.get_type(ctx), val) => {
            Some(self.lhs(ctx))
        }
        _ => None?,
    },
    // x & x -> x
    |_, _| match self.lhs(ctx) == self.rhs(ctx) {
        true => Some(self.lhs(ctx)),
        false => None
    }
});

pure_binop!("bitwise.or", BitwiseOrOp);
Commutative!(BitwiseOrOp);
const_eval!(BitwiseOrOp, {
    [IndexAttr, IntegerAttr(u8, u16, u32, u64)]: |lhs, rhs| lhs | rhs
});
simplify!(BitwiseOrOp, {
    // 0 | x -> x
    |lhs, _| match lhs?.as_int(ctx)?.is_zero() {
        true => Some(self.rhs(ctx)),
        false => None?,
    },
    // x | 0 -> x
    |_, rhs| match rhs?.as_int(ctx)?.is_zero() {
        true => Some(self.lhs(ctx)),
        false => None?,
    },
    // x | x -> x
    |_, _| match self.lhs(ctx) == self.rhs(ctx) {
        true => Some(self.lhs(ctx)),
        false => None
    }
});

pure_binop!("bitwise.xor", BitwiseXorOp);
Commutative!(BitwiseXorOp);
const_eval!(BitwiseXorOp, {
    [IndexAttr, IntegerAttr(u8, u16, u32, u64)]: |lhs, rhs| lhs ^ rhs,
    // x ^ x -> 0. Only for one lane: `int_attr` carries no vectorization.
    custom: |_, _| {
        let result = self.get_result(ctx);
        if self.lhs(ctx) == self.rhs(ctx) && result.vector_size(ctx) == 1 {
            Some(int_attr(ctx, result.get_type(ctx), 0))
        } else {
            None
        }
    }
});
simplify!(BitwiseXorOp, {
    |lhs, _| match lhs?.as_int(ctx)?.is_zero() {
        true => Some(self.rhs(ctx)),
        false => None,
    },
    |_, rhs| match rhs?.as_int(ctx)?.is_zero() {
        true => Some(self.lhs(ctx)),
        false => None,
    }
});

pure_binop!("bitwise.shl", ShiftLeftOp);
const_eval!(ShiftLeftOp, {
    [IndexAttr, IntegerAttr(u8, u16, u32, u64)]: |lhs, rhs| lhs << rhs,
    // 0 << x -> 0
    custom: |lhs, _| match lhs?.as_int(ctx)?.is_zero() {
        true => Some(int_attr(ctx, lhs?.get_type(ctx), 0)),
        false => None
    },
    // x << width -> 0
    custom: |_, rhs| {
        let ty = self.lhs(ctx).get_type(ctx);
        let width = width(ctx, ty);
        Some(match rhs?.as_const_val(ctx)? {
            ConstantValue::Int(val) if val > 0 && width <= val as usize => int_attr(ctx, ty, 0),
            ConstantValue::UInt(val) if width <= val as usize => int_attr(ctx, ty, 0),
            _ => None?
        })
    }
});
simplify!(ShiftLeftOp, {
    |_, rhs| match rhs?.as_int(ctx)?.is_zero() {
        true => Some(self.lhs(ctx)),
        false => None,
    }
});

pure_binop!("bitwise.shr", ShiftRightOp);
const_eval!(ShiftRightOp, {
    [IndexAttr, IntegerAttr(u8, u16, u32, u64)]: |lhs, rhs| lhs >> rhs,
    // 0 >> x -> 0
    custom: |lhs, _| match lhs?.as_int(ctx)?.is_zero() {
        true => Some(int_attr(ctx, lhs?.get_type(ctx), 0)),
        false => None
    },
    // x >> width -> 0
    custom: |_, rhs| {
        let ty = self.lhs(ctx).get_type(ctx);
        let width = width(ctx, ty);
        Some(match rhs?.as_const_val(ctx)? {
            ConstantValue::Int(val) if val > 0 && width <= val as usize => int_attr(ctx, ty, 0),
            ConstantValue::UInt(val) if width <= val as usize => int_attr(ctx, ty, 0),
            _ => None?
        })
    }
});
simplify!(ShiftRightOp, {
    |_, rhs| match rhs?.as_int(ctx)?.is_zero() {
        true => Some(self.lhs(ctx)),
        false => None,
    }
});

pure_unop!("bitwise.not", BitwiseNotOp);
const_eval!(BitwiseNotOp, {
    [IndexAttr, IntegerAttr(u8, u16, u32, u64)]: |inp| !inp
});

macro_rules! pure_unop_u32 {
    ($name: literal, $ty: ident) => {
        #[cubecl_macros_internal::cube_op(name = $name)]
        #[result_ty(from_inputs = |ctx, input| u32_maybe_vec(ctx, input))]
        #[$crate::prelude::op_interfaces(SameOperandsType, $crate::interfaces::TriviallyUnrollable)]
        #[$crate::prelude::op_traits(
            $crate::CanMaterialize,
            $crate::Pure,
            $crate::PropagatesUniformity
        )]
        pub struct $ty {
            pub input: Value,
        }
    };
}

fn u32_maybe_vec(ctx: &Context, value: &Value) -> TypeHandle {
    let u32 = IntegerType::get(ctx, 32, Signedness::Unsigned).to_handle();
    if value.vector_size(ctx) > 1 {
        VectorType::get(ctx, u32, value.vector_size(ctx)).to_handle()
    } else {
        u32
    }
}

fn u32_ty(ctx: &Context) -> TypedHandle<IntegerType> {
    IntegerType::get(ctx, 32, Signedness::Unsigned)
}

pure_unop_u32!("bitwise.count_ones", CountOnesOp);
const_eval!(CountOnesOp, {
    [IndexAttr, IntegerAttr(u8, u16, u32, u64)]: |inp| -> IntegerAttr {
        IntegerAttr::new(u32_ty(ctx), APInt::from_u32(inp.count_ones(), bw(32)))
    },
});

pure_unop!("bitwise.reverse_bits", ReverseBitsOp);
const_eval!(ReverseBitsOp, {
    [IndexAttr, IntegerAttr(u8, u16, u32, u64)]: |inp| inp.reverse_bits()
});

pure_unop_u32!("bitwise.leading_zeros", LeadingZerosBitsOp);
const_eval!(LeadingZerosBitsOp, {
    [IndexAttr, IntegerAttr(u8, u16, u32, u64)]: |inp| -> IntegerAttr {
        IntegerAttr::new(u32_ty(ctx), APInt::from_u32(inp.leading_zeros(), bw(32)))
    },
});

pure_unop_u32!("bitwise.trailing_zeros", TrailingZerosBitsOp);
const_eval!(TrailingZerosBitsOp, {
    [IndexAttr, IntegerAttr(u8, u16, u32, u64)]: |inp| -> IntegerAttr {
        IntegerAttr::new(u32_ty(ctx), APInt::from_u32(inp.trailing_zeros(), bw(32)))
    },
});

pure_unop_u32!("bitwise.find_first_set", FindFirstSetOp);
const_eval!(FindFirstSetOp, {
    [IndexAttr, IntegerAttr(u8, u16, u32, u64)]: |inp| -> IntegerAttr {
        let out = if inp == 0 { 0 } else { inp.trailing_zeros() + 1 };
        IntegerAttr::new(u32_ty(ctx), APInt::from_u32(out, bw(32)))
    },
});

/// Four bytes picked out of the eight of `low` and `high`: byte `i` of `selectors` names the one
/// byte `i` of the result is, `0..4` those of `low` and `4..8` those of `high`. A selector is below
/// 8.
#[cubecl_macros_internal::cube_op(name = "bitwise.byte_permute")]
#[result_ty(same_as = low)]
#[crate::prelude::op_interfaces(
    SameOperandsType,
    SameOperandsAndResultType,
    crate::interfaces::TriviallyUnrollable
)]
#[crate::prelude::op_traits(crate::CanMaterialize, crate::Pure, crate::PropagatesUniformity)]
pub struct BytePermuteOp {
    pub low: Value,
    pub high: Value,
    pub selectors: Value,
}
const_eval!(BytePermuteOp, {
    IntegerAttr(u32): |low, high, selectors| permuted_bytes(low, high, selectors),
});

fn permuted_bytes(low: u32, high: u32, selectors: u32) -> u32 {
    let bytes = (u64::from(high) << 32 | u64::from(low)).to_le_bytes();
    u32::from_le_bytes(selectors.to_le_bytes().map(|at| bytes[at as usize]))
}

#[cfg(test)]
mod tests {
    use super::permuted_bytes;

    #[test]
    fn a_selector_below_four_names_a_byte_of_low_and_any_other_one_of_high() {
        assert_eq!(
            permuted_bytes(0x4433_2211, 0x8877_6655, 0x0700_0403),
            0x8811_5544
        );
    }
}
