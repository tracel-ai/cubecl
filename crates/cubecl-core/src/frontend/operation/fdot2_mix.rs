use half::f16;

use crate::{prelude::*, unexpanded};

/// Mixed-precision dot product accumulate: `c + a.x * b.x + a.y * b.y` for two `f16` pairs and an
/// `f32` accumulator.
///
/// On Vulkan/SPIR-V with `VK_VALVE_shader_mixed_float_dot_product` this lowers to
/// `OpFDot2MixAcc32VALVE`. Other backends widen to `f32` and use two fused multiply-adds.
#[allow(unused_variables)]
pub fn fdot2_mix(a: Vector<f16, Const<2>>, b: Vector<f16, Const<2>>, c: f32) -> f32 {
    unexpanded!()
}

/// Expand method of [`fdot2_mix()`].
pub mod fdot2_mix {
    use super::*;
    use cubecl_ir::{Scope, dialect::math::FDot2MixOp};

    pub fn expand(
        scope: &Scope,
        a: NativeExpand<Vector<f16, Const<2>>>,
        b: NativeExpand<Vector<f16, Const<2>>>,
        c: NativeExpand<f32>,
    ) -> NativeExpand<f32> {
        let a = a.read_value(scope);
        let b = b.read_value(scope);
        let c = c.read_value(scope);
        let op = FDot2MixOp::new(scope.ctx_mut(), a, b, c);
        scope.register_with_result(&op).into()
    }
}
