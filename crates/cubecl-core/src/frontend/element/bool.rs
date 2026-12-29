use cubecl_ir::{ConstantValue, Scope, types::scalar::BoolType};
use pliron::r#type::TypeHandle;

use crate::prelude::*;
use crate::{
    self as cubecl,
    compute::{KernelBuilder, KernelLauncher},
    ir::ElemType,
    prelude::Const,
};

use super::{IntoRuntime, NativeAssign, NativeExpand};

/// Extension trait for [bool].
pub trait BoolOps {
    #[allow(clippy::new_ret_no_self)]
    fn new(value: bool) -> bool {
        value
    }
    fn __expand_new(_scope: &Scope, value: NativeExpand<bool>) -> NativeExpand<bool> {
        ElemType::Bool
            .constant(value.expand.as_const().unwrap())
            .into()
    }
}

impl BoolOps for bool {}

impl CubeType for bool {
    type ExpandType = NativeExpand<Self>;
}

impl CubeDebug for bool {}
impl Scalar for bool {
    fn elem_type_native() -> ElemType {
        ElemType::Bool
    }
}
impl CubePrimitive for bool {
    type Scalar = Self;
    type Size = Const<1>;
    type WithScalar<S: Scalar> = S;

    fn from_const_value(value: ConstantValue) -> Self {
        let ConstantValue::Bool(value) = value else {
            unreachable!()
        };
        value
    }
}

impl ConstantTyped for bool {
    fn __expand_as_type(scope: &Scope) -> TypeHandle {
        BoolType::get(scope.ctx()).into()
    }
}

impl IntoRuntime for bool {
    fn __expand_runtime_method(self, _scope: &Scope) -> NativeExpand<Self> {
        self.into()
    }
}

impl IntoExpand for bool {
    type Expand = NativeExpand<bool>;

    fn into_expand(self, _: &Scope) -> Self::Expand {
        self.into()
    }
}

impl NativeAssign for bool {}

#[cube]
fn holds(word: u32) -> bool {
    word != 0
}

/// A truth is launched as a `u32`, one where it holds, since a kernel has no scalar of truths.
impl LaunchArg for bool {
    type RuntimeArg = bool;
    type CompilationArg = ();

    fn register(arg: bool, launcher: &mut KernelLauncher) {
        launcher.register_scalar(u32::from(arg));
    }

    fn expand(_: &(), builder: &mut KernelBuilder) -> NativeExpand<bool> {
        let word = u32::expand_scalar(builder);
        holds::expand(&builder.scope, word)
    }
}
