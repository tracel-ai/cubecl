use crate::{
    CollectVerCapExtPass, ConvertArgsPass, PARAMS_NAME, SpirvKernel,
    lower::LowerOpsSpirvPass,
    ops::{
        branch::SCFToSpirvConversionPass, builtin::LowerBuiltinsPass, memory::lower_shared,
        to_spirv_dialect::ToSpirvDialectPass,
    },
    params_storage_class,
};
use cubecl_common::backtrace::BackTrace;
use cubecl_core::{
    Compiler, WgpuCompilationOptions,
    codegen::KernelDump,
    ir::{
        ContextExt, attributes::FuncInterface, features::EnumSet, metadata::Info,
        rewrite::SimplifyOpsPass,
    },
    post_processing::{
        bf16::LowerWideBf16CastPass,
        bitwise::PromoteBitwisePass,
        checked_io::{CheckedIo, CheckedIoPass},
        minifloat::{
            Fp8Container, LowerMinifloatCast, LowerMinifloatCastPass, LowerMinifloatCompare,
            LowerMinifloatComparePass,
        },
        saturating::LowerSaturatingArithmeticPass,
        unroll::UnrollPass,
    },
    prelude::{KernelDefinition, Visibility},
};
use cubecl_ir::{
    attributes::{ATTR_BUFFER_IO, BufferIOAttr, EntrypointInterface},
    dialect::{math, scf::BranchToSCFPass, ssa_matrix::MatrixToSSAPass},
    prelude::{OperationPtrExt, SingleBlockRegionInterface, SymbolOpInterface},
    rewrite::{
        CanonicalizePass, InheritLocationPass, LowerOpsPass, visit_all_ops_of_type,
        visit_all_ops_of_type_mut,
    },
    settings::FloatContraction,
    settings::{DebugInfo, Dim3, KernelSettings},
};
use cubecl_opt::passes::{
    alloc_shared_memory::AllocateSharedMemoryBlockPass,
    annotate_buffer_visibility::AnnotateGlobalVisibilityPass,
    inst_combine::InstCombinePass,
    mem2reg::Mem2RegPass,
    pre::SSCMPre,
    sccp::SCCPPass,
    simple_cse::SimpleCSEPass,
    sroa::SROAPass,
    stack_move::RemoveStackMoves,
    uniformity::{DYNAMICALLY_UNIFORM_ATTR, MarkDynamicallyUniformPass, UniformAttr},
};
use cubecl_runtime::compiler::CompilationError;
use pliron::{
    basic_block::BasicBlock,
    builtin::{
        attributes::UnitAttr,
        op_interfaces::OneRegionInterface,
        ops::{ConstantOp, FuncOp, ModuleOp},
    },
    context::{Context, Ptr},
    dict_key,
    graph::walkers::{IRNode, WALKCONFIG_PREORDER_FORWARD, uninterruptible::immutable::walk_op},
    ident,
    identifier::Identifier,
    irbuild::{
        inserter::BlockInsertionPoint,
        listener::DummyListener,
        rewriter::{IRRewriter, Rewriter},
    },
    op::{Op, op_cast},
    operation::{Operation, verify_operation},
    opts::{dce::DCEPass, simplify_cfg::SimplifyCFGPass},
    pass::{AnalysisManager, NestedOpsPass, OpPass, Pass, Passes},
    printable::Printable,
    r#type::Typed,
};
use pliron_spirv::{
    ToSpirvOp,
    attrs::{FPFastMathModeAttr, VerCapExtAttr},
    decorations::{
        DecoratableOp, get_decoration_fp_fast_math_mode, set_decoration_fp_fast_math_mode,
        set_decoration_no_contraction, set_decoration_uniform, set_decoration_uniform_id,
    },
    ops::{
        EntryPointOp, ExecutionModeOp, FAddOp, FMulOp, FSubOp, GlobalVariableOp, IsNanOp,
        SpirvModuleOp,
    },
    types::{FloatType, VectorType},
};
use rspirv::{
    binary::Assemble,
    dr::Module,
    spirv::{
        AddressingModel, Capability, ExecutionMode, ExecutionModel, FPFastMathMode, MemoryModel,
        Scope, StorageClass,
    },
};
use std::{fmt::Debug, sync::Arc};

pub struct KernelInfo {
    pub cube_dim: Dim3,
}

#[derive(Clone, Copy, Default)]
pub struct SpirvCompiler;

impl Compiler for SpirvCompiler {
    type Representation = SpirvKernel;
    type CompilationOptions = WgpuCompilationOptions;

    fn buffer_io(repr: &Self::Representation) -> Option<Vec<BufferIOAttr>> {
        repr.io.clone()
    }

    fn compile(
        &mut self,
        value: KernelDefinition,
        compilation_options: &Self::CompilationOptions,
    ) -> Result<Self::Representation, CompilationError> {
        let errors = value.body.pop_errors();
        if !errors.is_empty() {
            let mut reason = "Can't compile spirv kernel".to_string();
            for error in errors {
                reason += error.as_str();
                reason += "\n";
            }

            return Err(CompilationError::Validation {
                reason,
                backtrace: BackTrace::capture(),
            });
        }

        let dump = KernelDump::new(&value.settings.kernel_name);

        let entry_func = value.body.state().entry_func;
        let module = value.body.state().module;

        let mut ctx = value.body.into_context().expect("Should be unique");
        ctx.set_aux_ty::<Info>(value.info);
        ctx.set_aux_ty::<WgpuCompilationOptions>(*compilation_options);
        ctx.set_aux_ty::<KernelInfo>(KernelInfo {
            cube_dim: value.settings.cube_dim,
        });

        let (mut module, bindings, io, shared_size) =
            self.compile_kernel(&mut ctx, module, entry_func, value.settings, &dump)?;
        declare_strict_f64_default(&mut module);

        let info_visibility = Visibility::Read;
        let immediate_size = match params_storage_class(&ctx, bindings.len()) {
            StorageClass::PushConstant => Some((bindings.len() + 1) * size_of::<u64>()),
            _ => None,
        };

        let kernel = SpirvKernel {
            assembled_module: module.assemble(),
            module: Some(Arc::new(module)),
            bindings,
            io: Some(io),
            shared_size,
            immediate_size,
            info_visibility,
        };

        dump.write("module.spv", || {
            let words = &kernel.assembled_module;
            words
                .iter()
                .flat_map(|it| it.to_le_bytes())
                .collect::<Vec<_>>()
        });

        Ok(kernel)
    }

    fn extension(&self) -> &'static str {
        "spv"
    }

    fn lang_tag(&self) -> &'static str {
        "spirv"
    }
}

impl Debug for SpirvCompiler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("spirv")
    }
}

impl SpirvCompiler {
    pub fn compile_kernel(
        &mut self,
        ctx: &mut Context,
        module: ModuleOp,
        entry_func: FuncOp,
        settings: KernelSettings,
        dump: &KernelDump,
    ) -> Result<(Module, Vec<Visibility>, Vec<BufferIOAttr>, usize), CompilationError> {
        let entry = entry_func.get_entry_block(ctx);
        let comp_opts = ctx.aux_ty::<WgpuCompilationOptions>();
        let module_op = module.get_operation();

        dump.write("initial.plir", || module_op.disp(ctx).to_string());

        verify_operation(module.get_operation(), ctx)?;

        let mut analyses = AnalysisManager::default();
        analyses.set_config(dump.pass_config());

        let mut passes = OpPass::<ModuleOp, Passes>::default();

        let mut func_passes = OpPass::<FuncOp, Passes>::default();
        func_passes.add_pass(LowerOpsPass::default());
        func_passes.add_pass(SROAPass);
        func_passes.add_pass(CheckedIoPass::new(CheckedIo::new(
            entry_func,
            settings.execution_mode,
            settings.kernel_name,
        )));
        func_passes.add_pass(UnrollPass::new(comp_opts.vulkan.max_vector_size));
        func_passes.add_pass(AllocateSharedMemoryBlockPass);
        func_passes.add_pass(LowerSaturatingArithmeticPass::default());
        // The two the extension actually provides, named rather than `EnumSet::all()`: `ue8m0`
        // is also an `Fp8Format`, and `VK_EXT_shader_float8` does not cover it. Claiming it here
        // would emit a conversion the driver has no encoding for.
        let native_fp8 = match comp_opts.vulkan.supports_float8 {
            true => {
                cubecl_core::ir::types::Fp8Format::E4M3 | cubecl_core::ir::types::Fp8Format::E5M2
            }
            false => EnumSet::empty(),
        };
        func_passes.add_pass(LowerWideBf16CastPass::default());
        func_passes.add_pass(LowerMinifloatCastPass::new(LowerMinifloatCast::new(
            native_fp8,
            false,
            Fp8Container::Bytes,
        )));
        func_passes.add_pass(LowerMinifloatComparePass::new(LowerMinifloatCompare::new(
            Fp8Container::Bytes,
        )));
        func_passes.add_pass(BranchToSCFPass::default());
        func_passes.add_pass(MatrixToSSAPass::default());

        passes.add_pass(NestedOpsPass::new(func_passes));
        passes.add_pass(MarkDynamicallyUniformPass);
        passes.add_pass(LowerBuiltinsPass);

        let mut func_passes = OpPass::<FuncOp, Passes>::default();
        func_passes.add_pass(SCCPPass);
        func_passes.add_pass(InstCombinePass::default());
        func_passes.add_pass(SimpleCSEPass::without_memory());
        func_passes.add_pass(SimplifyOpsPass::default());
        func_passes.add_pass(PromoteBitwisePass);
        func_passes.add_pass(LowerOpsSpirvPass::default());
        // Polyfills such as powi can introduce loops after the initial branch conversion.
        func_passes.add_pass(BranchToSCFPass::default());
        func_passes.add_pass(DCEPass);
        func_passes.add_pass(Mem2RegPass);
        func_passes.add_pass(RemoveStackMoves);
        func_passes.add_pass(DCEPass);
        func_passes.add_pass(SROAPass);

        func_passes.add_pass(Mem2RegPass);
        func_passes.add_pass(SROAPass);
        func_passes.add_pass(Mem2RegPass);
        func_passes.add_pass(DCEPass);

        passes.add_pass(NestedOpsPass::new(func_passes));
        passes.add_pass(SSCMPre);

        let mut func_passes = OpPass::<FuncOp, Passes>::default();
        func_passes.add_pass(SCCPPass);
        func_passes.add_pass(SimplifyOpsPass::default());
        func_passes.add_pass(DCEPass);
        func_passes.add_pass(CanonicalizePass::default());
        func_passes.add_pass(DCEPass);

        passes.add_pass(NestedOpsPass::new(func_passes));
        passes.add_pass(AnnotateGlobalVisibilityPass);

        passes.run(module_op, ctx, &mut analyses)?;

        let bindings = (0..entry.deref(ctx).get_num_arguments()).map(|i| {
            let io = entry_func.get_arg_attr::<BufferIOAttr>(ctx, i, &ATTR_BUFFER_IO);
            match io.expect("Should have IO attr").is_writable() {
                false => Visibility::Read,
                true => Visibility::ReadWrite,
            }
        });
        let bindings: Vec<Visibility> = bindings.collect();
        // The four-state answer, by buffer position, before anything widens
        // or collapses it: what the launch path's taint bookkeeping consumes.
        let io = cubecl_core::ir::attributes::buffer_io_by_position(ctx, entry_func)
            .into_iter()
            .collect::<Vec<BufferIOAttr>>();

        verify_operation(module_op, ctx)?;

        let mut passes = OpPass::<ModuleOp, Passes>::default();
        let mut func_passes = OpPass::<FuncOp, Passes>::default();

        func_passes.add_pass(SCFToSpirvConversionPass::default());
        func_passes.add_pass(Mem2RegPass);
        func_passes.add_pass(DCEPass);
        func_passes.add_pass(SCCPPass);
        func_passes.add_pass(SimplifyCFGPass);
        func_passes.add_pass(DCEPass);

        passes.add_pass(NestedOpsPass::new(func_passes));
        passes.run(module_op, ctx, &mut analyses)?;

        verify_operation(module_op, ctx)?;

        let spirv_module = insert_spirv_module(ctx, module);
        let spirv_module_op = spirv_module.get_operation();

        let mut passes = OpPass::<SpirvModuleOp, Passes>::default();
        let mut func_passes = OpPass::<FuncOp, Passes>::default();

        func_passes.add_pass(DCEPass);
        func_passes.add_pass(ToSpirvDialectPass::default());

        passes.add_pass(ConvertArgsPass);
        passes.add_pass(NestedOpsPass::new(func_passes));
        // Some passes insert ops without a location. They get the location of the op before them.
        if settings.debug_info != DebugInfo::None {
            passes.add_pass(InheritLocationPass);
        }

        // The conversion pass reports ops it must not compile (e.g.
        // cube.poison) as errors, not bugs; surface them as a compilation
        // error instead of panicking the device thread.
        passes.run(spirv_module_op, ctx, &mut analyses)?;

        let (shared_size, shared_args) = lower_shared(ctx, spirv_module);
        declare_entry_point(ctx, spirv_module, shared_args);
        hoist_constants(ctx, spirv_module);

        // Make sure this is the last pass so it catches all ops
        collect_requirements(ctx, spirv_module, &mut analyses);

        // Something weird with the validation rules, can't be bothered to debug for the MVP.
        // Try to figure this out later.
        // verify_operation(module_op, ctx).expect("Failed to verify after passes");

        let mut builder = crate::debug_info::builder(ctx, settings.debug_info);
        spirv_module.to_spirv(ctx, &mut builder)?;
        let module = builder.module();

        Ok((module, bindings, io, shared_size))
    }
}

fn insert_spirv_module(ctx: &mut Context, module: ModuleOp) -> SpirvModuleOp {
    let mut rewriter = IRRewriter::<DummyListener>::default();
    let comp_opts = ctx.aux_ty::<WgpuCompilationOptions>().vulkan;

    let spirv_module = SpirvModuleOp::new(
        ctx,
        ident!("kernel"),
        AddressingModel::PhysicalStorageBuffer64,
        MemoryModel::Vulkan,
    );
    rewriter.inline_region(
        ctx,
        module.get_region(ctx),
        BlockInsertionPoint::AtRegionStart(spirv_module.get_region(ctx)),
    );
    let module_body = BasicBlock::new(ctx, None, vec![]);
    module_body.insert_at_front(module.get_region(ctx), ctx);
    spirv_module
        .get_operation()
        .insert_at_front(module_body, ctx);
    let vce = VerCapExtAttr::new(
        comp_opts.max_spirv_version,
        vec![Capability::Shader],
        vec![],
    );
    spirv_module.set_attr_spirv_module_vce(ctx, vce);
    spirv_module
}

/// Moves each constant to the start of its function's entry block. A SPIR-V constant is a global,
/// so the builder gives it the ID of the first equal constant it emitted. A use that it emits
/// before the constant, such as a phi on a loop's back edge, has a new ID that nothing defines.
fn hoist_constants(ctx: &mut Context, module: SpirvModuleOp) {
    let mut funcs = vec![];
    visit_all_ops_of_type_mut::<FuncOp, _>(
        ctx,
        &mut funcs,
        module.get_operation(),
        |_, funcs, func| {
            funcs.push(func);
        },
    );
    for func in funcs {
        let entry = func.get_entry_block(ctx);
        let mut constants = vec![];
        visit_all_ops_of_type::<ConstantOp, _>(
            ctx,
            &mut constants,
            func.get_operation(),
            |_, constants, constant| constants.push(constant.get_operation()),
        );
        for constant in constants {
            constant.unlink(ctx);
            constant.insert_at_front(entry, ctx);
        }
    }
}

fn declare_entry_point(ctx: &mut Context, module: SpirvModuleOp, shared_args: Vec<Identifier>) {
    let op = module.get_operation();
    let preserve_f16 = ctx
        .aux_ty::<WgpuCompilationOptions>()
        .vulkan
        .supports_signed_zero_inf_nan_preserve_f16
        && checks_f16_for_nan(ctx, op);
    // The builtins are the `Input` variables (see `LowerBuiltinsPass`).
    let mut inputs = vec![];
    visit_all_ops_of_type::<GlobalVariableOp, _>(ctx, &mut inputs, op, |ctx, inputs, var| {
        let storage_class = var.get_attr_spirv_global_variable_storage_class(ctx);
        if storage_class.is_some_and(|class| class.0 == StorageClass::Input) {
            inputs.push(var.get_symbol_name(ctx));
        }
    });
    visit_all_ops_of_type_mut::<FuncOp, _>(
        ctx,
        &mut (module, shared_args, inputs, preserve_f16),
        op,
        |ctx, (module, shared_args, inputs, preserve_f16), func| {
            let Some(entry) = func.get_entrypoint_abi(ctx) else {
                return;
            };
            let block = module.get_body(ctx, 0);
            let func_name = func.get_symbol_name(ctx);
            let mut interface = vec![PARAMS_NAME.clone()];
            interface.extend(inputs.clone());
            interface.extend(shared_args.clone());
            let entry_point = EntryPointOp::new(
                ctx,
                ExecutionModel::GLCompute,
                func_name.clone(),
                func_name.to_string(),
                interface,
            );
            entry_point.get_operation().insert_at_front(block, ctx);
            let (x, y, z) = entry.cube_dim.into();
            if *preserve_f16 {
                let preserve = ExecutionModeOp::new(
                    ctx,
                    func_name.clone(),
                    ExecutionMode::SignedZeroInfNanPreserve,
                    vec![16],
                );
                preserve.get_operation().insert_at_front(block, ctx);
            }
            let execution_mode =
                ExecutionModeOp::new(ctx, func_name, ExecutionMode::LocalSize, vec![x, y, z]);
            execution_mode.get_operation().insert_at_front(block, ctx);
        },
    );
}

/// Collects the version, capabilities and extensions the module needs.
fn collect_requirements(ctx: &mut Context, module: SpirvModuleOp, analyses: &mut AnalysisManager) {
    let op = module.get_operation();
    let mut collect = OpPass::<SpirvModuleOp, CollectVerCapExtPass>::default();
    if uses_fast_math_decoration(ctx, module) {
        // Decorations are not walked by the pass, so the capability is declared here. The pass then
        // adds the extension and version it needs.
        module.insert_capability(ctx, Capability::FloatControls2);
    }
    collect.run(op, ctx, analyses).unwrap();
    if preserve_f64_special_values(ctx, module) {
        // The execution mode needs a capability of its own.
        collect.run(op, ctx, analyses).unwrap();
    }
}

/// Whether any operation of the module carries an `FPFastMathMode` decoration.
fn uses_fast_math_decoration(ctx: &Context, module: SpirvModuleOp) -> bool {
    let mut found = false;
    walk_op(
        ctx,
        &mut found,
        &WALKCONFIG_PREORDER_FORWARD,
        module.get_operation(),
        |ctx, found, node| {
            if let IRNode::Operation(op) = node {
                let op = op.dyn_op(ctx);
                let Some(decoratable) = op_cast::<dyn DecoratableOp>(&*op) else {
                    return;
                };
                *found |= get_decoration_fp_fast_math_mode(decoratable, ctx).is_some();
            }
        },
    );
    found
}

/// A driver may assume that no signed zero, infinity or NaN reaches a float operation, and fold a
/// NaN test away, unless the kernel says otherwise. With `SPV_KHR_float_controls2`, the emulation
/// says so through `FPFastMathMode` and `FPFastMathDefault`, and this mode, which that extension
/// deprecates, is not used. Without it, a kernel that uses f64 declares `SignedZeroInfNanPreserve`
/// where the device can honor it. Returns whether the mode was added.
fn preserve_f64_special_values(ctx: &mut Context, module: SpirvModuleOp) -> bool {
    let options = ctx.aux_ty::<WgpuCompilationOptions>().vulkan;
    let supported =
        options.supports_f64_signed_zero_inf_nan_preserve && !options.supports_fp_fast_math;
    let uses_f64 = module
        .get_vce(ctx)
        .capabilities
        .contains(&Capability::Float64);
    if !(supported && uses_f64) {
        return false;
    }

    let mut entry_points = vec![];
    visit_all_ops_of_type::<FuncOp, _>(
        ctx,
        &mut entry_points,
        module.get_operation(),
        |ctx, names, func| {
            if func.get_entrypoint_abi(ctx).is_some() {
                names.push(func.get_symbol_name(ctx));
            }
        },
    );
    let block = module.get_body(ctx, 0);
    for name in entry_points {
        let mode =
            ExecutionModeOp::new(ctx, name, ExecutionMode::SignedZeroInfNanPreserve, vec![64]);
        mode.get_operation().insert_at_front(block, ctx);
    }
    true
}

dict_key!(
    /// Marks a float operation that the driver must run as written: it may neither fuse it with
    /// another operation nor assume that its operands are free of NaN, infinity and signed zero.
    /// Error-free transformations and the special-value handling of the f64 emulation depend on it.
    STRICT_FLOAT_ATTR,
    "spirv_strict_float"
);

/// Makes `to` strict when `from`, the op it replaces, is marked with [`STRICT_FLOAT_ATTR`].
///
/// With `SPV_KHR_float_controls2`, `to` gets an empty `FPFastMathMode`: the driver may assume
/// nothing. A driver can ignore that on a single operation, so [`declare_strict_f64_default`] adds
/// the f64 default for the kernel as well. Without float controls 2, `to` gets `NoContraction` if
/// it is arithmetic, and a comparison relies on the `SignedZeroInfNanPreserve` execution mode.
pub(crate) fn decorate_strict_float(ctx: &Context, from: Ptr<Operation>, to: Ptr<Operation>) {
    if from.get_attr::<UnitAttr>(ctx, &STRICT_FLOAT_ATTR).is_none() {
        return;
    }
    let to_op = to.dyn_op(ctx);
    let Some(decoratable) = op_cast::<dyn DecoratableOp>(&*to_op) else {
        return;
    };
    if ctx
        .aux_ty::<WgpuCompilationOptions>()
        .vulkan
        .supports_fp_fast_math
    {
        set_decoration_fp_fast_math_mode(
            decoratable,
            ctx,
            FPFastMathModeAttr::new(FPFastMathMode::NONE),
        );
    } else if is_float_arithmetic(ctx, from) {
        set_decoration_no_contraction(decoratable, ctx);
    }
}

/// Float arithmetic, the operations `NoContraction` applies to.
pub(crate) fn is_float_arithmetic(ctx: &Context, op: Ptr<Operation>) -> bool {
    op.as_op::<math::FAddOp>(ctx).is_some()
        || op.as_op::<math::FSubOp>(ctx).is_some()
        || op.as_op::<math::FMulOp>(ctx).is_some()
        || op.as_op::<math::FDivOp>(ctx).is_some()
        || op.as_op::<math::FNegOp>(ctx).is_some()
}

/// Whether the module calls `OpIsNan` on an `f16` or a vector of them.
///
/// Without `SignedZeroInfNanPreserve`, the driver may assume `f16` arithmetic never produces NaN
/// and fold `isnan` of a computed value to false. The mode applies to all `f16` arithmetic in the
/// kernel and limits what the driver may optimize, so it is only declared for kernels that check
/// for NaN.
fn checks_f16_for_nan(ctx: &Context, root: Ptr<Operation>) -> bool {
    let mut found = false;
    visit_all_ops_of_type::<IsNanOp, _>(ctx, &mut found, root, |ctx, found, is_nan| {
        let ty = is_nan
            .get_operation()
            .operand(ctx, 0)
            .get_type(ctx)
            .deref(ctx);
        let scalar = match ty.downcast_ref::<VectorType>() {
            Some(vector) => vector.element_type.deref(ctx),
            None => ty,
        };
        if scalar
            .downcast_ref::<FloatType>()
            .is_some_and(|float| float.width == 16 && float.encoding.is_none())
        {
            *found = true;
        }
    });
    found
}

/// Keeps the driver from fusing a float add, subtract or multiply into a multiply-add, when the
/// kernel turned [float contraction](FloatContraction) off.
pub(crate) fn decorate_contraction(ctx: &Context, op: Ptr<Operation>) {
    if ctx.float_contraction() == FloatContraction::Allowed {
        return;
    }
    let is_float_arith = op.as_op::<FAddOp>(ctx).is_some()
        || op.as_op::<FSubOp>(ctx).is_some()
        || op.as_op::<FMulOp>(ctx).is_some();
    if !is_float_arith {
        return;
    }
    if let Some(can_decorate) = op_cast::<dyn DecoratableOp>(&*op.dyn_op(ctx)) {
        set_decoration_no_contraction(can_decorate, ctx);
    }
}

pub(crate) fn decorate_uniform(ctx: &Context, op: Ptr<Operation>, uniformity: Option<UniformAttr>) {
    let Some(uniformity) = uniformity else {
        return;
    };
    let props = ctx.aux_ty::<WgpuCompilationOptions>().vulkan;
    if let Some(can_decorate) = op_cast::<dyn DecoratableOp>(&*op.dyn_op(ctx)) {
        if props.max_spirv_version >= (1, 4) {
            // The spec theoretically allows any but Vulkan has a hardcoded set of just `Workgroup`
            // and `Subgroup` for the allowed values
            let scope = match uniformity {
                UniformAttr::Device | UniformAttr::Cube => Scope::Workgroup,
                UniformAttr::Plane => Scope::Subgroup,
            };
            set_decoration_uniform_id(can_decorate, ctx, scope.into());
        } else {
            set_decoration_uniform(can_decorate, ctx);
        }
    } else {
        op.set_attr(ctx, &DYNAMICALLY_UNIFORM_ATTR, uniformity);
    }
}

/// Makes f64 strict by default in a kernel whose emulated f64 math carries `FPFastMathMode`.
///
/// NVIDIA ignores the `FPFastMathMode` of a single operation: it contracts and reassociates them,
/// and assumes no NaN or infinity, whatever they say. It does honor `FPFastMathDefault`, so a kernel
/// that uses the emulation also declares an empty default for f64, which keeps the emulation exact.
/// A kernel without the emulation is left as it was.
///
/// An entry point with `FPFastMathDefault` may not declare `SignedZeroInfNanPreserve`, so a kernel
/// that declared it for f16 gets an empty default for f16 instead.
fn declare_strict_f64_default(module: &mut Module) {
    use rspirv::{
        dr::{Instruction, Operand},
        spirv::{Decoration, Op},
    };

    let decorated = module.annotations.iter().any(|inst| {
        inst.class.opcode == Op::Decorate
            && inst.operands.get(1) == Some(&Operand::Decoration(Decoration::FPFastMathMode))
    });
    let find_type = |module: &Module, opcode: Op, operands: &[Operand]| {
        module
            .types_global_values
            .iter()
            .find(|inst| inst.class.opcode == opcode && inst.operands.starts_with(operands))
            .and_then(|inst| inst.result_id)
    };
    let (true, Some(f64_ty)) = (
        decorated,
        find_type(module, Op::TypeFloat, &[Operand::LiteralBit32(64)]),
    ) else {
        return;
    };
    // Matched on all the operands: bf16 is also 16 bits wide, with an encoding.
    let f16_ty = module
        .types_global_values
        .iter()
        .find(|inst| {
            inst.class.opcode == Op::TypeFloat && inst.operands == [Operand::LiteralBit32(16)]
        })
        .and_then(|inst| inst.result_id);

    let mut bound = module.header.as_ref().map_or(1, |header| header.bound);
    let mut new_id = || {
        bound += 1;
        bound - 1
    };
    let u32_operands = [Operand::LiteralBit32(32), Operand::LiteralBit32(0)];
    let u32_ty = find_type(module, Op::TypeInt, &u32_operands).unwrap_or_else(|| {
        let id = new_id();
        module.types_global_values.push(Instruction::new(
            Op::TypeInt,
            None,
            Some(id),
            u32_operands.to_vec(),
        ));
        id
    });
    let none = new_id();
    module.types_global_values.push(Instruction::new(
        Op::Constant,
        Some(u32_ty),
        Some(none),
        vec![Operand::LiteralBit32(FPFastMathMode::NONE.bits())],
    ));

    let entry_points = module
        .entry_points
        .iter()
        .filter_map(|inst| match inst.operands.get(1) {
            Some(Operand::IdRef(id)) => Some(*id),
            _ => None,
        })
        .collect::<Vec<_>>();
    for entry in entry_points {
        let preserve_f16 = [
            Operand::IdRef(entry),
            Operand::ExecutionMode(ExecutionMode::SignedZeroInfNanPreserve),
            Operand::LiteralBit32(16),
        ];
        let declared = module.execution_modes.len();
        module
            .execution_modes
            .retain(|inst| inst.operands != preserve_f16);
        let replaced_f16 = module.execution_modes.len() < declared;

        let strict_types = [Some(f64_ty), f16_ty.filter(|_| replaced_f16)];
        for ty in strict_types.into_iter().flatten() {
            module.execution_modes.push(Instruction::new(
                Op::ExecutionModeId,
                None,
                None,
                vec![
                    Operand::IdRef(entry),
                    Operand::ExecutionMode(ExecutionMode::FPFastMathDefault),
                    Operand::IdRef(ty),
                    Operand::IdRef(none),
                ],
            ));
        }
    }
    if let Some(header) = module.header.as_mut() {
        header.bound = bound;
    }
}
