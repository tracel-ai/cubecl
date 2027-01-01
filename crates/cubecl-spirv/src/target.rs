use cubecl_core::{
    WgpuCompilationOptions,
    ir::{
        ExpandValue, Scope, UIntKind,
        attributes::{ATTR_BUFFER_BINDING, BufferBindingAttr, EntrypointInterface, FuncInterface},
        ident,
        interfaces::TypedExt,
        metadata::Info,
        prelude::*,
    },
};
use cubecl_ir::{
    attributes::{ATTR_BUFFER_IO, BufferIOAttr},
    dialect::BlockPtrExt,
};
use pliron::{
    builtin::ops::{ConstantOp, FuncOp},
    graph::walkers::uninterruptible::immutable::walk_op,
    identifier::Identifier,
    irbuild::{inserter::Inserter, listener::DummyListener, match_rewrite::apply_match_rewrite},
    printable::Printable,
    std_deps::sync::LazyLock,
};
use pliron_spirv::{
    decorations::{DecoratableOp, DecorationInfo},
    interfaces::{VerCapExtOpInterface, VerCapExtTypeInterface},
    ops::{
        AddressOfOp, CopyObjectOp, FunctionCallOp, GlobalVariableOp, InBoundsAccessChainOp, LoadOp,
        PtrAccessChainOp, SelectOp, SpirvModuleOp,
    },
    types::{ArrayType, PointerType, RuntimeArrayType, StructType},
};
use rspirv::{
    dr::Operand,
    spirv::{Capability, Decoration, MemoryAccess, StorageClass},
};

use crate::types::ty_to_spirv_dialect_explicit_layout;

pub static PARAMS_NAME: LazyLock<Identifier> = LazyLock::new(|| ident("_spirv_params"));

/// Lower op that depends on info struct
#[op_interface]
pub trait LowerInfoOp {
    verify_op_succ!();
    fn lower(&self, ctx: &mut Context, rewriter: &mut MatchRewriter, info_st: Value) -> Value;
}

/// Run on: `SpirvModuleOp`
pub struct ConvertArgsPass;

#[pass_name]
impl Pass for ConvertArgsPass {
    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        _analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let mut module = op
            .as_op::<SpirvModuleOp>(ctx)
            .expect("Should run on SPIR-V module");
        visit_all_ops_of_type_mut::<FuncOp, _>(ctx, &mut module, op, |ctx, module, func| {
            if func.get_entrypoint_abi(ctx).is_some() {
                Self::convert_func(ctx, *module, func).unwrap();
            }
        });
        let mut res = PassResult::default();
        res.ir_changed = IRStatus::Changed;
        Ok(res)
    }
}

impl ConvertArgsPass {
    pub fn convert_func(ctx: &mut Context, module: SpirvModuleOp, func: FuncOp) -> Result<()> {
        let func_op = func.get_operation();
        let info = ctx.aux_ty::<Info>().clone();
        let entry = func.get_entry_block(ctx);
        let module_body = module.get_body(ctx, 0);
        let args = entry.arguments(ctx);
        let mut buffers = vec![];

        for (i, arg) in args.iter().enumerate() {
            let binding = func.get_arg_attr::<BufferBindingAttr>(ctx, i, &ATTR_BUFFER_BINDING);
            let io = func.get_arg_attr::<BufferIOAttr>(ctx, i, &ATTR_BUFFER_IO);

            if let Some(binding) = binding {
                let io = io.expect("Buffers should have IO attribute");
                buffers.insert(binding.buffer_pos, (*arg, buffer_ty(ctx, *arg, *io)));
            } else {
                panic!("Expected all kernel inputs to be bindings")
            }
        }

        let mut addr_struct = StructType::default();
        addr_struct.decorate_type(DecorationInfo::unit(Decoration::Block));

        for (i, (_, ty)) in buffers.iter().copied().enumerate() {
            addr_struct.field_types.push(ty);
            addr_struct.offsets.push((i * size_of::<u64>()) as u32);
        }

        if info.has_info() {
            let offset = buffers.len() * size_of::<u64>();
            addr_struct.field_types.push(info_ty(ctx));
            addr_struct.offsets.push(offset as u32);
        }

        let addr_struct = Type::instantiate(addr_struct, ctx).to_handle();
        let storage_class = params_storage_class(ctx, buffers.len());
        let addr_struct_ptr = PointerType::get(ctx, addr_struct, storage_class).into();
        let ptrs_var =
            GlobalVariableOp::new(ctx, addr_struct, storage_class, PARAMS_NAME.clone(), None);
        ptrs_var.get_operation().insert_at_front(module_body, ctx);

        if !matches!(storage_class, StorageClass::PushConstant) {
            ptrs_var.set_decoration_descriptor_set(ctx, 0.into());
            ptrs_var.set_decoration_binding(ctx, 0.into());
        }

        let mut rewriter = IRRewriter::<DummyListener>::default();
        rewriter.set_insertion_point_to_block_start(entry);
        let scope = Scope::from_context_and_inserter(ctx, &mut rewriter);
        let ptrs = scope.register_with_result(&AddressOfOp::new(
            ctx,
            addr_struct_ptr,
            PARAMS_NAME.clone(),
        ));

        for (i, (buffer, ..)) in buffers.iter().enumerate() {
            load_buffer_array(ctx, &scope, ptrs, i, *buffer, storage_class);
        }

        if info.has_info() {
            let info = load_buffer(ctx, &scope, ptrs, buffers.len(), storage_class);
            apply_match_rewrite(ctx, &mut LowerInfoOps(info), Default::default(), func_op)?;
        }

        let num_args = entry.deref(ctx).get_num_arguments();

        for _ in 0..num_args {
            func.pop_argument(ctx);
        }
        Ok(())
    }
}

fn buffer_ty(ctx: &Context, buffer: Value, io: BufferIOAttr) -> TypeHandle {
    // The runtime array's own element, which can itself be an array or struct.
    let ty = {
        let list = buffer.unwrap_ptr(ctx).deref(ctx);
        list.downcast_ref::<cubecl_ir::types::RuntimeArrayType>()
            .expect("a buffer should be a runtime array")
            .inner
    };
    let ty_size = ty.size(ctx);
    let ty = ty_to_spirv_dialect_explicit_layout(ctx, ty);
    let array = RuntimeArrayType::get(ctx, ty, Some(ty_size as u32));

    let mut struct_ = StructType::default();
    struct_.decorate_type(DecorationInfo::unit(Decoration::Block));
    struct_.field_types.push(array.into());
    struct_.offsets.push(0);
    if !io.is_readable() {
        struct_.decorate_member(0, DecorationInfo::unit(Decoration::NonReadable));
    }
    if !io.is_writable() {
        struct_.decorate_member(0, DecorationInfo::unit(Decoration::NonWritable));
    }

    let struct_ = Type::instantiate(struct_, ctx).to_handle();
    PointerType::get(ctx, struct_, StorageClass::PhysicalStorageBuffer).into()
}

fn info_ty(ctx: &Context) -> TypeHandle {
    let address_ty = ctx.address_type();
    let info = ctx.aux_ty::<Info>().clone();

    let mut struct_ = StructType::default();
    struct_
        .type_decorations
        .push(DecorationInfo::unit(Decoration::Block));

    for scalar in info.scalars {
        let ty = ty_to_spirv_dialect_explicit_layout(ctx, scalar.ty.to_type(ctx));
        let ty_size = scalar.ty.expand_size(ctx.address_type()) as u32;
        let array = ArrayType::get(ctx, scalar.count as u32, ty, Some(ty_size));
        struct_.field_types.push(array.into());
        struct_.offsets.push(scalar.offset as u32);
    }

    if let Some(field) = info.sized_meta {
        let ty = ty_to_spirv_dialect_explicit_layout(ctx, field.ty.to_type(ctx));
        let ty_size = field.ty.expand_size(ctx.address_type()) as u32;
        let array = ArrayType::get(ctx, field.count as u32, ty, Some(ty_size));
        struct_.field_types.push(array.into());
        struct_.offsets.push(field.offset as u32);
    }

    if info.has_dynamic_meta {
        let address_ty =
            ty_to_spirv_dialect_explicit_layout(ctx, address_ty.unsigned_type().to_type(ctx));
        let ty_size = address_ty.size(ctx) as u32;
        let array = RuntimeArrayType::get(ctx, address_ty, Some(ty_size));
        struct_.field_types.push(array.into());
        struct_.offsets.push(info.dynamic_meta_offset as u32);
    }

    // Info is only ever read.
    for i in 0..struct_.field_types.len() {
        struct_.decorate_member(i, DecorationInfo::unit(Decoration::NonWritable));
    }

    let struct_ = Type::instantiate(struct_, ctx).to_handle();
    PointerType::get(ctx, struct_, StorageClass::PhysicalStorageBuffer).into()
}

fn load_buffer_array(
    ctx: &mut Context,
    scope: &Scope,
    ptrs: Value,
    idx: usize,
    cube_buffer: Value,
    storage_class: StorageClass,
) {
    let buffer = load_buffer(ctx, scope, ptrs, idx, storage_class);
    let buffer_ty = TypedHandle::<PointerType>::from_handle(buffer.get_type(ctx), ctx).unwrap();
    let buffer_ty =
        TypedHandle::<StructType>::from_handle(buffer_ty.deref(ctx).element_type, ctx).unwrap();
    let array_ty = buffer_ty.deref(ctx).field_types[0];
    let array_ptr_ty = PointerType::get(ctx, array_ty, StorageClass::PhysicalStorageBuffer);

    let zero = ExpandValue::constant(0.into(), UIntKind::U32).value(scope);
    let array = InBoundsAccessChainOp::new(ctx, array_ptr_ty.into(), buffer, vec![zero]);
    let array = scope.register_with_result(&array);
    cube_buffer.replace_all_uses_with(ctx, &array);
}

fn load_buffer(
    ctx: &mut Context,
    scope: &Scope,
    ptrs: Value,
    idx: usize,
    storage_class: StorageClass,
) -> Value {
    let struct_ptr = TypedHandle::<PointerType>::from_handle(ptrs.get_type(ctx), ctx).unwrap();
    let struct_ =
        TypedHandle::<StructType>::from_handle(struct_ptr.deref(ctx).element_type, ctx).unwrap();
    let buffer_ty = struct_.deref(ctx).field_types[idx];
    let buffer_ptr_ty = PointerType::get(ctx, buffer_ty, storage_class);

    let idx = ExpandValue::constant(idx.into(), UIntKind::U32).value(scope);
    let buffer_ptr = InBoundsAccessChainOp::new(ctx, buffer_ptr_ty.into(), ptrs, vec![idx]);
    let buffer_ptr = scope.register_with_result(&buffer_ptr);
    let load = LoadOp::new(ctx, buffer_ty, buffer_ptr, MemoryAccess::NONE, None);
    scope.register_with_result(&load)
}

pub fn params_storage_class(ctx: &Context, num_buffers: usize) -> StorageClass {
    let num_addresses = match ctx.aux_ty::<Info>().has_info() {
        true => num_buffers + 1,
        false => num_buffers,
    };
    let comp_options = &ctx.aux_ty::<WgpuCompilationOptions>().vulkan;
    if num_addresses > comp_options.push_constant_size / size_of::<u64>() {
        StorageClass::Uniform
    } else {
        StorageClass::PushConstant
    }
}

struct LowerInfoOps(Value);

impl MatchRewrite for LowerInfoOps {
    fn r#match(&mut self, ctx: &Context, op: Ptr<Operation>) -> bool {
        op.impls::<dyn LowerInfoOp>(ctx)
    }

    fn rewrite(
        &mut self,
        ctx: &mut Context,
        rewriter: &mut MatchRewriter,
        op: Ptr<Operation>,
    ) -> Result<()> {
        let dyn_op = op.dyn_op(ctx);
        let lower_info = op_cast::<dyn LowerInfoOp>(&*dyn_op).unwrap();
        let value = lower_info.lower(ctx, rewriter, self.0);
        rewriter.replace_operation_with_values(ctx, op, vec![value]);
        Ok(())
    }
}

#[derive(Default)]
pub struct CollectVerCapExtPass;

#[pass_name]
impl Pass for CollectVerCapExtPass {
    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        _analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let mut res = PassResult::default();
        res.ir_changed = IRStatus::Changed;
        let mut module = op.as_op::<SpirvModuleOp>(ctx).unwrap();
        let conf = &WALKCONFIG_PREORDER_FORWARD;
        walk_op(ctx, &mut module, conf, op, update_ver_cap_ext);
        while update_capability_requirements_recursive(ctx, module) {}
        Ok(res)
    }
}

#[op_interface]
pub trait CustomCapabilitiesOp {
    fn custom_capabilities(&self, ctx: &Context) -> Vec<Capability>;
    fn verify(_op: &dyn Op, _ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }
}

// These are restricted to OpenCL so remove from consideration
#[rustfmt::skip]
const EXCLUDED_CAPS: &[Capability] = {
    use Capability::*;
    &[Kernel, Vector16, Float16Buffer, ImageBasic, ImageReadWrite, ImageMipmap, Pipes,
    DeviceEnqueue, LiteralSampler, SubgroupDispatch, NamedBarrier, PipeStorage]
};
const PREFERRED_CAPS: &[Capability] = &[
    Capability::GroupNonUniformArithmetic,
    Capability::DotProductFloat16AccFloat32VALVE,
];
const PREFERRED_EXTS: &[&str] = &[
    "SPV_KHR_physical_storage_buffer",
    "SPV_NV_cooperative_matrix2", // Migrate to shared one eventually
];

/// Capabilities can require other capabilities which require other capabilities, and each can
/// require extensions/a minimum version. So add them all recursively.
fn update_capability_requirements_recursive(ctx: &Context, module: SpirvModuleOp) -> bool {
    let op = module.get_operation();
    let caps_start = module.get_vce(ctx).capabilities;
    for cap in caps_start.iter().copied().map(Operand::from) {
        let min_version = cap.minimum_version();
        let extensions = cap.required_extensions();
        let caps = cap.required_capabilities();
        update_ver_cap_ext_impl(ctx, module, min_version, extensions, caps, op);
    }
    module.get_vce(ctx).capabilities != caps_start
}

fn update_ver_cap_ext(ctx: &Context, module: &mut SpirvModuleOp, node: IRNode) {
    match node {
        IRNode::BasicBlock(block) => {
            let args = block.arguments(ctx);
            for arg in args {
                // Block arguments become OpPhi results, so merging logical pointers needs
                // variable-pointer support.
                require_variable_pointer(ctx, *module, arg.get_type(ctx));
                let ty = arg.get_type(ctx).deref(ctx);
                if let Some(ver_cap_ext) = type_cast(&*ty) {
                    update_ver_cap_ext_ty(ctx, module, ver_cap_ext);
                }
            }
        }
        IRNode::Operation(op) => {
            let dyn_op = op.dyn_op(ctx);
            // Variable-pointer producers from the SPIR-V specification.
            // OpPhi is handled by block arguments above. Any ConstantOp returning a pointer
            // can be assumed to be null, covering OpConstantNull.
            if op.is_op::<SelectOp>(ctx)
                || op.is_op::<FunctionCallOp>(ctx)
                || op.is_op::<PtrAccessChainOp>(ctx)
                || op.is_op::<CopyObjectOp>(ctx)
                || op.is_op::<LoadOp>(ctx)
                || op.is_op::<ConstantOp>(ctx)
            {
                for result in op.results(ctx) {
                    require_variable_pointer(ctx, *module, result.get_type(ctx));
                }
            }
            if let Some(custom) = op_cast::<dyn CustomCapabilitiesOp>(&*dyn_op) {
                for cap in custom.custom_capabilities(ctx) {
                    module.insert_capability(ctx, cap);
                }
            }
            if let Some(ver_cap_ext) = op_cast(&*dyn_op) {
                update_ver_cap_ext_op(ctx, module, ver_cap_ext);
            }
            for res in op.results(ctx) {
                let ty = res.get_type(ctx).deref(ctx);
                if let Some(ver_cap_ext) = type_cast(&*ty) {
                    update_ver_cap_ext_ty(ctx, module, ver_cap_ext);
                }
            }
        }
        _ => {}
    }
}

fn require_variable_pointer(ctx: &Context, module: SpirvModuleOp, ty: TypeHandle) {
    if let Some(pointer) = ty.deref(ctx).downcast_ref::<PointerType>()
        && matches!(
            pointer.storage_class,
            StorageClass::Workgroup | StorageClass::StorageBuffer
        )
    {
        // Using VariablePointersStorageBuffer would require proving that merged
        // pointers originate from the same storage-buffer block.
        module.insert_capability(ctx, Capability::VariablePointers);
    }
}

fn update_ver_cap_ext_op(ctx: &Context, module: &mut SpirvModuleOp, op: &dyn VerCapExtOpInterface) {
    let min_version = op.min_version(ctx);
    let extensions = op.required_extensions(ctx);
    let caps = op.required_capabilities(ctx);
    let op = op.get_operation();
    update_ver_cap_ext_impl(ctx, *module, min_version, extensions, caps, op);
}

fn update_ver_cap_ext_ty(
    ctx: &Context,
    module: &mut SpirvModuleOp,
    ty: &dyn VerCapExtTypeInterface,
) {
    let min_version = ty.min_version(ctx);
    let extensions = ty.required_extensions(ctx);
    let caps = ty.required_capabilities(ctx);
    let ty = ty.get_self_handle(ctx);
    update_ver_cap_ext_impl(ctx, *module, min_version, extensions, caps, ty);
}

fn update_ver_cap_ext_impl(
    ctx: &Context,
    module: SpirvModuleOp,
    min_version: Option<(u8, u8)>,
    extensions: Vec<Vec<&'static str>>,
    caps: Vec<Vec<Capability>>,
    obj: impl Printable,
) {
    let max_ver = ctx
        .aux_ty::<WgpuCompilationOptions>()
        .vulkan
        .max_spirv_version;
    let extensions = if min_version.is_some_and(|ver| ver <= max_ver) {
        vec![]
    } else {
        extensions
    };

    for mut cap_set in caps.into_iter().filter(|set| !set.is_empty()) {
        cap_set.retain(|cap| !EXCLUDED_CAPS.contains(cap));
        if cap_set.len() == 1 {
            module.insert_capability(ctx, cap_set[0]);
        } else if cap_set.iter().any(|cap| module.has_capability(ctx, cap)) {
            continue;
        } else if let Some(preferred) = cap_set.iter().find(|cap| PREFERRED_CAPS.contains(cap)) {
            module.insert_capability(ctx, *preferred);
        } else {
            panic!(
                "Need custom rule for multi-capability node {}, lists capabilities: {:?}",
                obj.disp(ctx),
                cap_set
            );
        }
    }

    for ext_set in extensions.into_iter().filter(|set| !set.is_empty()) {
        if ext_set.len() == 1 {
            module.insert_extension(ctx, ext_set[0]);
        } else if ext_set.iter().any(|ext| module.has_extension(ctx, *ext)) {
            continue;
        } else if let Some(preferred) = ext_set.iter().find(|cap| PREFERRED_EXTS.contains(cap)) {
            module.insert_extension(ctx, *preferred);
        } else {
            panic!(
                "Need custom rule for multi-extension node {}, lists extensions: {:?}",
                obj.disp(ctx),
                ext_set
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_core::{
        self as cubecl, Compiler, ir::features::TypeUsage, prelude::*,
        runtime_tests::offline::offline_device_properties,
    };
    use cubecl_runtime::kernel::CubeKernel;
    use pliron::{
        basic_block::BasicBlock,
        builtin::types::{IntegerType, Signedness},
    };
    use rspirv::spirv::{AddressingModel, MemoryModel};

    /// Each of the 32 units writes the sum of two shared values to its slot in `output`.
    /// The two 32-element arrays are live together and can reuse the freed 48-element
    /// array's storage. The different lengths keep the optimizer from merging the arrays.
    #[cube(launch)]
    fn shared_memory_copy(output: &mut [u32]) {
        let unit = UNIT_POS as usize;
        let mut shared = Shared::<[u32]>::new_slice(48usize);
        shared[unit] = UNIT_POS;
        sync_cube();
        let passed = shared[0];
        // SAFETY: Every unit frees the array and passes the barrier before reusing it.
        unsafe { shared.free() };
        sync_cube();

        let mut second = Shared::<[u32]>::new_slice(32usize);
        let mut third = Shared::<[u32]>::new_slice(32usize);
        second[unit] = passed;
        third[unit] = UNIT_POS;
        sync_cube();
        output[unit] = second[0] + third[1];
    }

    enum SharedMemoryLayout {
        Explicit,
        Implicit,
    }

    fn compile_shared_memory_copy(layout: SharedMemoryLayout) -> crate::SpirvKernel {
        let mut properties = offline_device_properties(32);
        properties.register_address_type(AddressType::U32);
        properties.register_type_usage(ElemType::Index, TypeUsage::all());
        properties.register_type_usage(u32::elem_type_native(), TypeUsage::all());
        properties.register_type_usage(ElemType::Bool, TypeUsage::all());
        let kernel = shared_memory_copy::SharedMemoryCopy::new(
            KernelSettings::new(
                *CubeDim::new_1d(32),
                ExecutionMode::Checked,
                AddressType::U32,
            ),
            properties.into(),
            Default::default(),
            BufferCompilationArg { inplace: None },
        );
        let options = WgpuCompilationOptions {
            vulkan: cubecl_core::VulkanCompilationOptions {
                supports_explicit_smem: matches!(layout, SharedMemoryLayout::Explicit),
                max_spirv_version: (1, 6),
                max_vector_size: 4,
                ..Default::default()
            },
            ..Default::default()
        };
        crate::SpirvCompiler
            .compile(kernel.define(), &options)
            .unwrap()
    }

    #[test]
    fn explicit_workgroup_layout_counts_reused_bytes_once() {
        let explicit = compile_shared_memory_copy(SharedMemoryLayout::Explicit);
        let implicit = compile_shared_memory_copy(SharedMemoryLayout::Implicit);
        let bytes = size_of::<u32>();
        assert_eq!(explicit.shared_size, (32 + 32) * bytes);
        assert_eq!(implicit.shared_size, (48 + 32 + 32) * bytes);
    }

    #[test]
    fn ordinary_memory_access_does_not_request_variable_pointers() {
        let module = compile_shared_memory_copy(SharedMemoryLayout::Implicit)
            .module
            .unwrap();
        let has_capability = |capability| {
            module
                .capabilities
                .iter()
                .any(|op| op.operands.contains(&Operand::Capability(capability)))
        };
        assert!(!has_capability(Capability::VariablePointers));
        assert!(!has_capability(Capability::VariablePointersStorageBuffer));
    }

    fn context() -> (Context, SpirvModuleOp) {
        let mut ctx = Context::default();
        ctx.set_aux_ty(WgpuCompilationOptions {
            vulkan: cubecl_core::VulkanCompilationOptions {
                max_spirv_version: (1, 6),
                ..Default::default()
            },
            ..Default::default()
        });
        let module = SpirvModuleOp::new(
            &mut ctx,
            ident("capabilities"),
            AddressingModel::PhysicalStorageBuffer64,
            MemoryModel::Vulkan,
        );
        module.insert_capability(&ctx, Capability::Shader);
        (ctx, module)
    }

    fn pointer_selection_requests_variable_pointers(storage: StorageClass) -> bool {
        let (mut ctx, mut module) = context();
        let scalar = IntegerType::get(&ctx, 32, Signedness::Signless).to_handle();
        let pointer = PointerType::get(&ctx, scalar, storage).to_handle();
        let boolean = IntegerType::get(&ctx, 1, Signedness::Signless).to_handle();
        let block = BasicBlock::new(&mut ctx, None, vec![boolean, pointer, pointer]);
        let [condition, first, second] = block.arguments(&ctx).try_into().unwrap();
        let select = SelectOp::new(&mut ctx, pointer, condition, first, second);
        update_ver_cap_ext(&ctx, &mut module, IRNode::Operation(select.get_operation()));
        module.has_capability(&ctx, &Capability::VariablePointers)
    }

    #[test]
    fn physical_pointer_selection_does_not_request_variable_pointers() {
        assert!(!pointer_selection_requests_variable_pointers(
            StorageClass::PhysicalStorageBuffer
        ));
    }

    #[test]
    fn shared_pointer_selection_requests_variable_pointers() {
        assert!(pointer_selection_requests_variable_pointers(
            StorageClass::Workgroup
        ));
    }

    #[test]
    fn storage_buffer_pointer_selection_requests_variable_pointers() {
        assert!(pointer_selection_requests_variable_pointers(
            StorageClass::StorageBuffer
        ));
    }

    #[test]
    fn shared_pointer_merge_requests_variable_pointers() {
        let (mut ctx, mut module) = context();
        let scalar = IntegerType::get(&ctx, 32, Signedness::Signless).to_handle();
        let pointer = PointerType::get(&ctx, scalar, StorageClass::Workgroup).to_handle();
        let merge = BasicBlock::new(&mut ctx, None, vec![pointer]);
        update_ver_cap_ext(&ctx, &mut module, IRNode::BasicBlock(merge));
        assert!(module.has_capability(&ctx, &Capability::VariablePointers));
    }
}
