//! AMDGPU kernel arguments.

use crate::{
    amdgpu::builtins::AmdGpuDispatch,
    prelude::*,
    shared::{builtins::InsertGpuBuiltinsPass, metadata::rebuild_func_type},
};
use cubecl_core::ir::{
    AddressSpace, amd::AmdMatrixCore, attributes::IndexAttr, dialect::memory::DeclareVariableOp,
};
use cubecl_opt::passes::{alloc_shared_memory::AllocateSharedMemoryBlockPass, pre::SSCMPre};

const GLOBAL_ADDRESS_SPACE: u32 = 1;

#[derive(Debug, Default)]
pub struct KernargArgs;

impl EntryArgLayout for KernargArgs {
    fn present_args(
        &self,
        ctx: &mut Context,
        func: FuncOp,
        buffers: &[(usize, usize, Value)],
        shared: SharedDeclarations,
    ) {
        debug_assert!(
            shared.is_empty(),
            "shared memory should have been lowered to LDS by AllocateSharedMemoryBlockPass"
        );

        // Kernel arguments must follow buffer binding order.
        debug_assert!(
            buffers
                .iter()
                .enumerate()
                .all(|(n, (_, buffer_pos, _))| n == *buffer_pos),
            "buffer arguments are not in binding order: {:?}",
            buffers.iter().map(|(i, p, _)| (*i, *p)).collect::<Vec<_>>()
        );

        let global_ptr = LlvmPointerType::get(ctx, GLOBAL_ADDRESS_SPACE).into();
        let entry = func.get_entry_block(ctx);
        for (arg_idx, _, _) in buffers {
            let arg = entry.deref(ctx).get_argument(*arg_idx);
            arg.set_type(ctx, global_ptr);
        }
        let info_idx = entry.deref(ctx).get_num_arguments() - 1;
        let info_arg = entry.deref(ctx).get_argument(info_idx);
        info_arg.set_type(ctx, global_ptr);

        rebuild_func_type(ctx, func);
    }
}

pub struct AlignSharedMemoryPass;

#[pass_name]
impl Pass for AlignSharedMemoryPass {
    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        _analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let mut changed = false;
        visit_all_ops_of_type::<DeclareVariableOp, _>(
            ctx,
            &mut changed,
            op,
            |ctx, changed, decl| {
                if decl.addr_space(ctx).0 == AddressSpace::Shared && decl.alignment(ctx).0 < 16 {
                    decl.set_alignment(ctx, IndexAttr(16));
                    *changed = true;
                }
            },
        );

        let mut result = PassResult::default();
        if changed {
            result.ir_changed = IRStatus::Changed;
        }
        Ok(result)
    }
}

pub struct AmdGpuLowering {
    /// Device wavefront width.
    pub plane_dim: u32,
    /// The part's matrix core, `None` on a part without one.
    pub matrix: Option<AmdMatrixCore>,
}

impl TargetLowering for AmdGpuLowering {
    fn prologue(&self, passes: &mut OpPass<FuncOp, Passes>) {
        passes.add_pass(AlignSharedMemoryPass);
        passes.add_pass(AllocateSharedMemoryBlockPass);
    }

    fn epilogue(&self, passes: &mut OpPass<FuncOp, Passes>) {
        passes.add_pass(InsertGpuBuiltinsPass::new(
            Box::new(AmdGpuDispatch),
            self.plane_dim,
        ));
    }

    fn arg_layout(&self) -> Box<dyn EntryArgLayout> {
        Box::new(KernargArgs)
    }

    fn pre(&self, passes: &mut OpPass<ModuleOp, Passes>) {
        passes.add_pass(SSCMPre);
    }

    fn codec_passes(&self, passes: &mut OpPass<FuncOp, Passes>) {
        crate::shared::native_decode::add_codec_passes(
            crate::amdgpu::fp8::native_decodes(self.matrix),
            true,
            passes,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_core::ir::{
        AddressType,
        dialect::memory::DeclareVariableOp,
        settings::{ExecutionMode, KernelSettings},
        types::{VectorType, scalar::Float16Type},
    };

    #[test]
    fn shared_lds_alignment_is_raised_without_reducing_explicit_alignment() {
        let settings =
            KernelSettings::new(Dim3::new_1d(1), ExecutionMode::Checked, AddressType::U32);
        let scope = Scope::root(settings);
        let element = Float16Type::get(scope.ctx()).to_handle();
        let vec2 = VectorType::get(scope.ctx(), element, 2);
        let weak = scope.create_shared(vec2, Some(4));
        let strong = scope.create_shared(vec2, Some(32));
        let weak_op = weak.defining_op().expect("shared declaration");
        let strong_op = strong.defining_op().expect("shared declaration");
        let function = scope.state().entry_func;
        let mut ctx = scope.into_context().expect("root scope context");

        AlignSharedMemoryPass
            .run(
                function.get_operation(),
                &mut ctx,
                &mut AnalysisManager::default(),
            )
            .expect("align shared declarations");

        let weak = Operation::get_op::<DeclareVariableOp>(weak_op, &ctx).unwrap();
        let strong = Operation::get_op::<DeclareVariableOp>(strong_op, &ctx).unwrap();
        assert_eq!(weak.alignment(&ctx).0, 16);
        assert_eq!(strong.alignment(&ctx).0, 32);
    }
}
