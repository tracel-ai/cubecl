use alloc::vec;

use alloc::string::String;
use cubecl_ir::{
    AddressSpace, NamedRewrite, Scope,
    attributes::{ATTR_BUFFER_BINDING, BufferBindingAttr, FuncInterface},
    dialect::{general::BufferLenOp, memory::IndexOp},
    interfaces::TypedExt,
    prelude::*,
    settings::ExecutionMode,
    types::{PointerType, RuntimeArrayType},
};
use pliron::builtin::ops::FuncOp;

use crate as cubecl;
use crate::io::*;
use crate::prelude::*;

pub type CheckedIoPass = MatchRewritePass<CheckedIo>;

/// Keeps every checked index into a buffer of `entry_func` inside that buffer, unless `mode` is
/// [`ExecutionMode::Unchecked`].
///
/// It leaves [`BufferLenOp`]s behind, so it runs before the pass that lowers them.
#[derive(new, NamedRewrite)]
pub struct CheckedIo {
    entry_func: FuncOp,
    mode: ExecutionMode,
    kernel_name: String,
}

impl MatchRewrite for CheckedIo {
    fn r#match(&mut self, ctx: &Context, op: Ptr<Operation>) -> bool {
        self.mode != ExecutionMode::Unchecked
            && Operation::get_op::<IndexOp>(op, ctx)
                .is_some_and(|it| it.checked(ctx) && buffer_pos(ctx, it.base(ctx)).is_some())
    }

    fn rewrite(
        &mut self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        op: Ptr<Operation>,
    ) -> Result<()> {
        let index_op = Operation::get_op::<IndexOp>(op, ctx).unwrap();
        let (list, index) = (index_op.base(ctx), index_op.index(ctx));

        let scope = Scope::from_context_and_inserter(ctx, rewriter);
        let len = self.expand_len(&scope, list);

        let new_value = match self.mode {
            ExecutionMode::Checked => expand_checked_index(&scope, list, index, len),
            ExecutionMode::Validate => {
                expand_validate_index(&scope, list, index, len, &self.kernel_name)
            }
            ExecutionMode::Unchecked => unreachable!("an unchecked kernel should match no index"),
        };
        rewriter.replace_operation_with_values(ctx, op, vec![new_value]);
        Ok(())
    }
}

impl CheckedIo {
    /// The elements in `list`, a view of a buffer.
    fn expand_len(&self, scope: &Scope, list: Value) -> Value {
        let ctx = scope.ctx();
        let buffer_pos = buffer_pos(ctx, list).expect("Should be a view of a buffer");
        let bound = self.bound_buffer(ctx, buffer_pos);
        let bound_len = BufferLenOp::new(scope.ctx_mut(), buffer_pos);
        let bound_len = scope.register_with_result(&bound_len);
        if bound.get_type(ctx) == list.get_type(ctx) {
            return bound_len;
        }

        let (bound_size, size) = (bound.vector_size(ctx), list.vector_size(ctx));
        revectorized_len::expand(scope, bound_len.into(), bound_size, size).value(scope)
    }

    /// The buffer at `buffer_pos` as the launch binds it, whose elements its length counts.
    fn bound_buffer(&self, ctx: &Context, buffer_pos: usize) -> Value {
        let entry_block = self.entry_func.get_entry_block(ctx).deref(ctx);
        entry_block
            .arguments()
            .enumerate()
            .find(|(arg, _)| {
                self.entry_func
                    .get_arg_attr::<BufferBindingAttr>(ctx, *arg, &ATTR_BUFFER_BINDING)
                    .is_some_and(|binding| binding.buffer_pos == buffer_pos)
            })
            .map(|(_, buffer)| buffer)
            .expect("Should be bound by the launch")
    }
}

/// The length in vectors of `vector_size` of a buffer of `bound_len` vectors of `bound_size`.
#[cube]
fn revectorized_len(
    bound_len: usize,
    #[comptime] bound_size: usize,
    #[comptime] vector_size: usize,
) -> usize {
    bound_len * bound_size / vector_size
}

/// The position of the buffer `list` points to, or `None` when it points to an array of a fixed
/// length or to memory of the kernel's own.
fn buffer_pos(ctx: &Context, list: Value) -> Option<usize> {
    let ty = list.get_type(ctx).deref(ctx);
    let ptr = ty.downcast_ref::<PointerType>()?;
    let is_buffer = ptr.inner.deref(ctx).is::<RuntimeArrayType>();
    match ptr.address_space {
        AddressSpace::Global(buffer_pos) => is_buffer.then_some(buffer_pos),
        AddressSpace::Shared | AddressSpace::Local => None,
    }
}
