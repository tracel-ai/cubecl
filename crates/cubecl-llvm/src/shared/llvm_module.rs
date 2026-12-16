//! The LLVM module and target machine the pliron conversion hands its output to: parsed,
//! finalized, optimized and emitted here, each handle owned and disposed on drop.
//!
//! All targets optimize with a target machine; GPU targets also finalize entry points
//! and emit object code here.

use cubecl_runtime::config::compilation::OptimizationLevel;
#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
use llvm_sys::{
    LLVMAttributeFunctionIndex, LLVMTypeKind,
    core::{
        LLVMAddAttributeAtIndex, LLVMCountParams, LLVMCreateEnumAttribute,
        LLVMCreateStringAttribute, LLVMGetEnumAttributeKindForName, LLVMGetNamedFunction,
        LLVMGetParam, LLVMGetTypeKind, LLVMSetFunctionCallConv, LLVMTypeOf,
    },
};
use llvm_sys::{
    core::{
        LLVMContextCreate, LLVMContextDispose, LLVMCreateMemoryBufferWithMemoryRangeCopy,
        LLVMDisposeMemoryBuffer, LLVMDisposeMessage, LLVMDisposeModule, LLVMGetBufferSize,
        LLVMGetBufferStart, LLVMGetFirstFunction, LLVMGetGlobalParent, LLVMGetNextFunction,
        LLVMPrintModuleToString, LLVMSetTarget,
    },
    error::{LLVMDisposeErrorMessage, LLVMErrorRef, LLVMGetErrorMessage},
    ir_reader::LLVMParseIRInContext2,
    prelude::{LLVMContextRef, LLVMModuleRef, LLVMValueRef},
    target::{LLVMDisposeTargetData, LLVMSetModuleDataLayout},
    target_machine::{
        LLVMCodeGenFileType, LLVMCodeGenOptLevel, LLVMCodeModel, LLVMCreateTargetDataLayout,
        LLVMCreateTargetMachine, LLVMDisposeTargetMachine, LLVMGetDefaultTargetTriple,
        LLVMGetHostCPUFeatures, LLVMGetHostCPUName, LLVMGetTargetFromTriple, LLVMRelocMode,
        LLVMTargetMachineEmitToMemoryBuffer, LLVMTargetMachineRef,
    },
    transforms::pass_builder::{
        LLVMCreatePassBuilderOptions, LLVMDisposePassBuilderOptions, LLVMRunPasses,
    },
};
use std::ffi::{CStr, CString};
#[cfg(feature = "amdgpu")]
use std::marker::PhantomData;

/// Raw LLVM module and context handles owned directly by [`LlvmModule`].
struct RawLlvmHandles {
    module: LLVMModuleRef,
    ctx: LLVMContextRef,
}

impl Drop for RawLlvmHandles {
    fn drop(&mut self) {
        // SAFETY: both handles are owned by `self`, the module before its context.
        unsafe {
            LLVMDisposeModule(self.module);
            LLVMContextDispose(self.ctx);
        }
    }
}

/// Ownership backing for an [`LlvmModule`].
///
/// Fields drop in declaration order, so in `Pliron` the module is always disposed before its
/// context.
enum ModuleOwner {
    Raw {
        _handles: RawLlvmHandles,
    },
    Pliron {
        _module: pliron_llvm::llvm_sys::core::LLVMModule,
        _ctx: pliron_llvm::llvm_sys::core::LLVMContext,
    },
}

/// An LLVM module in a context of its own, either parsed from textual IR or adopted directly from
/// `pliron_llvm`.
pub(crate) struct LlvmModule {
    module: LLVMModuleRef,
    _owner: ModuleOwner,
}

impl LlvmModule {
    /// Parses the textual IR `ir` into a context of its own.
    ///
    /// # Errors
    /// The message LLVM's parser gives, when `ir` is not valid LLVM IR.
    pub(crate) fn new(ir: &str) -> Result<Self, String> {
        // SAFETY: the context is fresh, and `LLVMParseIRInContext2` does not consume the
        // buffer, so it is disposed here once parsing is done, on either path.
        unsafe {
            let ctx = LLVMContextCreate();
            let buffer = LLVMCreateMemoryBufferWithMemoryRangeCopy(
                ir.as_ptr() as *const _,
                ir.len(),
                c"kernel".as_ptr(),
            );
            let mut module = std::ptr::null_mut();
            let mut error = std::ptr::null_mut();
            let failed = LLVMParseIRInContext2(ctx, buffer, &mut module, &mut error) != 0;
            LLVMDisposeMemoryBuffer(buffer);
            if failed {
                LLVMContextDispose(ctx);
                return Err(take_message(error));
            }
            Ok(Self {
                module,
                _owner: ModuleOwner::Raw {
                    _handles: RawLlvmHandles { module, ctx },
                },
            })
        }
    }

    /// Adopts a `pliron_llvm` module and its context directly without printing and re-parsing
    /// textual IR.
    ///
    /// Falls back to textual parsing only for an empty module that defines neither a function nor
    /// a global from which its raw handles can be recovered through `pliron_llvm`'s public API.
    ///
    /// # Errors
    /// The message LLVM's parser gives when the empty-module fallback parses invalid IR.
    pub(crate) fn from_pliron(
        ctx: pliron_llvm::llvm_sys::core::LLVMContext,
        module: pliron_llvm::llvm_sys::core::LLVMModule,
    ) -> Result<Self, String> {
        let anchor = pliron_llvm::llvm_sys::core::llvm_get_first_function(&module)
            .or_else(|| pliron_llvm::llvm_sys::core::llvm_get_first_global(&module));
        let Some(anchor) = anchor else {
            return Self::new(&module.to_string());
        };
        let anchor_ref: LLVMValueRef = anchor.into();
        // SAFETY: `anchor` is a function or global owned by `module`, which lives in `ctx`.
        // `ModuleOwner::Pliron` keeps both alive at the same underlying C++ addresses and drops
        // `_module` before `_ctx`.
        let module_ref = unsafe { LLVMGetGlobalParent(anchor_ref) };
        Ok(Self {
            module: module_ref,
            _owner: ModuleOwner::Pliron {
                _module: module,
                _ctx: ctx,
            },
        })
    }

    #[cfg(any(
        feature = "amdgpu",
        feature = "nvptx",
        cubecl_frame_pointers,
        feature = "jitdump"
    ))]
    fn ctx(&self) -> LLVMContextRef {
        // SAFETY: the module is live for `self`'s lifetime.
        unsafe { llvm_sys::core::LLVMGetModuleContext(self.module) }
    }

    #[cfg(any(feature = "amdgpu", feature = "nvptx"))]
    pub(crate) fn raw(&self) -> LLVMModuleRef {
        self.module
    }

    /// Adds the string attribute `key=value` to each function that the module defines.
    #[cfg(cubecl_frame_pointers)]
    pub(crate) fn add_function_attribute(&self, key: &str, value: &str) {
        // SAFETY: the attribute belongs to the context of the module, and both strings are read
        // for the lengths given.
        unsafe {
            self.add_to_defined_functions(llvm_sys::core::LLVMCreateStringAttribute(
                self.ctx(),
                key.as_ptr().cast(),
                u32::try_from(key.len()).expect("the attribute key fits in u32"),
                value.as_ptr().cast(),
                u32::try_from(value.len()).expect("the attribute value fits in u32"),
            ));
        }
    }

    /// Adds the enum attribute `name(value)` to each function that the module defines.
    #[cfg(feature = "jitdump")]
    pub(crate) fn add_function_enum_attribute(&self, name: &str, value: u64) {
        use llvm_sys::core::{LLVMCreateEnumAttribute, LLVMGetEnumAttributeKindForName};

        // SAFETY: the attribute belongs to the context of the module, and `name` is read for the
        // length given.
        unsafe {
            let kind = LLVMGetEnumAttributeKindForName(name.as_ptr().cast(), name.len());
            self.add_to_defined_functions(LLVMCreateEnumAttribute(self.ctx(), kind, value));
        }
    }

    /// Adds `attribute` to each function that the module defines.
    ///
    /// # Safety
    /// `attribute` must belong to the context of the module.
    #[cfg(any(cubecl_frame_pointers, feature = "jitdump"))]
    unsafe fn add_to_defined_functions(&self, attribute: llvm_sys::prelude::LLVMAttributeRef) {
        use llvm_sys::{
            LLVMAttributeFunctionIndex,
            core::{LLVMAddAttributeAtIndex, LLVMIsDeclaration},
        };

        // SAFETY: the module is live, the functions belong to it, and the caller's contract.
        unsafe {
            functions(self.module)
                .filter(|&func| LLVMIsDeclaration(func) == 0)
                .for_each(|func| {
                    LLVMAddAttributeAtIndex(func, LLVMAttributeFunctionIndex, attribute);
                });
        }
    }

    /// # Errors
    /// The message of LLVM's verifier, when the module is not valid.
    #[cfg(any(test, debug_assertions))]
    pub(crate) fn verify(&self) -> Result<(), String> {
        use llvm_sys::analysis::{LLVMVerifierFailureAction, LLVMVerifyModule};

        let mut message = std::ptr::null_mut();
        // SAFETY: the module is live, and the message is ours to free.
        unsafe {
            let failed = LLVMVerifyModule(
                self.module,
                LLVMVerifierFailureAction::LLVMReturnStatusAction,
                &raw mut message,
            ) != 0;
            let message = take_message(message);
            if failed { Err(message) } else { Ok(()) }
        }
    }

    pub(crate) fn set_triple(&self, triple: &CStr) {
        // SAFETY: the module is live for `self`'s lifetime.
        unsafe { LLVMSetTarget(self.module, triple.as_ptr()) }
    }

    /// The function `name` defines, which a kernel's entry point must be.
    ///
    /// # Errors
    /// When the module defines no such function, or `name` contains a NUL.
    #[cfg(any(feature = "amdgpu", feature = "nvptx"))]
    pub(crate) fn entry_point(&self, name: &str) -> Result<EntryFunction<'_>, String> {
        let c_name =
            CString::new(name).map_err(|_| format!("kernel name '{name}' contains a NUL"))?;
        // SAFETY: the module is live for `self`'s lifetime.
        let func = unsafe { LLVMGetNamedFunction(self.module, c_name.as_ptr()) };
        if func.is_null() {
            return Err(format!("entry point '{name}' is not defined in the module"));
        }
        Ok(EntryFunction { module: self, func })
    }

    /// Adds the module flag `key = value`, which a module linked into this one must agree
    /// with.
    #[cfg(feature = "amdgpu")]
    pub(crate) fn add_module_flag(&self, key: &str, value: u32) {
        use llvm_sys::LLVMModuleFlagBehavior;
        use llvm_sys::core::{
            LLVMAddModuleFlag, LLVMConstInt, LLVMInt32TypeInContext, LLVMValueAsMetadata,
        };

        // SAFETY: the module and its context are live, and `key` is read for the length given.
        unsafe {
            let value = LLVMConstInt(LLVMInt32TypeInContext(self.ctx()), value as u64, 0);
            LLVMAddModuleFlag(
                self.module,
                LLVMModuleFlagBehavior::LLVMModuleFlagBehaviorError,
                key.as_ptr() as *const _,
                key.len(),
                LLVMValueAsMetadata(value),
            );
        }
    }

    /// The metadata kind `name` names in this module's context.
    #[cfg(feature = "amdgpu")]
    fn metadata_kind(&self, name: &str) -> u32 {
        use llvm_sys::core::LLVMGetMDKindIDInContext;

        // SAFETY: the context is live and `name` is read for the length given.
        unsafe {
            LLVMGetMDKindIDInContext(self.ctx(), name.as_ptr() as *const _, name.len() as u32)
        }
    }

    /// Runs the pass pipeline `pipeline`, with `machine`'s cost model when there is one.
    ///
    /// # Errors
    /// The message LLVM gives, when it cannot parse or run the pipeline.
    pub(crate) fn run_passes(
        &self,
        pipeline: &CStr,
        machine: &TargetMachine,
    ) -> Result<(), String> {
        // SAFETY: the module and the target machine are live for the call.
        unsafe {
            let options = LLVMCreatePassBuilderOptions();
            let error = LLVMRunPasses(self.module, pipeline.as_ptr(), machine.0, options);
            LLVMDisposePassBuilderOptions(options);
            error_message(error)
        }
    }

    pub(crate) fn print(&self) -> String {
        // SAFETY: the module is live, and the printed string is ours to free.
        unsafe { take_message(LLVMPrintModuleToString(self.module)) }
    }
}

/// The LLVM pass pipeline for `level`.
pub(crate) fn pass_pipeline(level: OptimizationLevel) -> &'static CStr {
    match level {
        OptimizationLevel::O0 => c"default<O0>",
        OptimizationLevel::O1 => c"default<O1>",
        OptimizationLevel::O2 => c"default<O2>",
        OptimizationLevel::O3 => c"default<O3>",
    }
}

/// The LLVM backend codegen optimization level for `level`.
fn codegen_opt_level(level: OptimizationLevel) -> LLVMCodeGenOptLevel {
    match level {
        OptimizationLevel::O0 => LLVMCodeGenOptLevel::LLVMCodeGenLevelNone,
        OptimizationLevel::O1 => LLVMCodeGenOptLevel::LLVMCodeGenLevelLess,
        OptimizationLevel::O2 => LLVMCodeGenOptLevel::LLVMCodeGenLevelDefault,
        OptimizationLevel::O3 => LLVMCodeGenOptLevel::LLVMCodeGenLevelAggressive,
    }
}

/// Whether compilation logging or environment recording asks for each kernel's textual LLVM IR.
#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
pub(crate) fn needs_ir_text() -> bool {
    use cubecl_environment::records::{self, RecordLevel};
    use cubecl_runtime::config::{
        CubeClRuntimeConfig, RuntimeConfig, compilation::CompilationLogLevel,
    };

    matches!(
        CubeClRuntimeConfig::get().compilation.logger.level,
        CompilationLogLevel::Full
    ) || records::level() == RecordLevel::Full
}

/// A kernel's entry point in an [`LlvmModule`], and what finalizing a kernel does to it.
#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
pub(crate) struct EntryFunction<'m> {
    module: &'m LlvmModule,
    func: LLVMValueRef,
}

#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
impl<'m> EntryFunction<'m> {
    pub(crate) fn set_calling_convention(&self, convention: u32) {
        // SAFETY: the function is live for the module's lifetime.
        unsafe { LLVMSetFunctionCallConv(self.func, convention) }
    }

    /// Adds the string attributes `key=value` to the function.
    pub(crate) fn add_attributes(&self, attributes: &[(&str, &str)]) {
        for (key, value) in attributes {
            // SAFETY: the function belongs to the module's context, and both strings are read
            // for the lengths given.
            unsafe {
                let attribute = LLVMCreateStringAttribute(
                    self.module.ctx(),
                    key.as_ptr() as *const _,
                    key.len() as u32,
                    value.as_ptr() as *const _,
                    value.len() as u32,
                );
                LLVMAddAttributeAtIndex(self.func, LLVMAttributeFunctionIndex, attribute);
            }
        }
    }

    fn param_count(&self) -> u32 {
        // SAFETY: the function is live.
        unsafe { LLVMCountParams(self.func) }
    }

    /// The parameters before the last `trailing`, then the last `trailing`, each in declaration
    /// order: the entry ABI puts the buffers first and appends what the target passes after
    /// them.
    pub(crate) fn split_params(
        &self,
        trailing: u32,
    ) -> (
        impl Iterator<Item = Param> + use<>,
        impl Iterator<Item = Param> + use<>,
    ) {
        let count = self.param_count();
        let first_trailing = count.saturating_sub(trailing);
        (
            (0..first_trailing).map(Param),
            (first_trailing..count).map(Param),
        )
    }

    /// The parameter at `index`, in declaration order.
    #[cfg(feature = "nvptx")]
    pub(crate) fn param(&self, index: u32) -> Param {
        debug_assert!(
            index < self.param_count(),
            "the function has no parameter {index}"
        );
        Param(index)
    }

    /// Adds the string attribute `key=value` to `param`.
    #[cfg(feature = "nvptx")]
    pub(crate) fn add_param_string_attribute(&self, param: Param, key: &str, value: &str) {
        // SAFETY: the function belongs to the module's context, a `Param` names one of its
        // parameters, and both strings are read for the lengths given.
        unsafe {
            let attribute = LLVMCreateStringAttribute(
                self.module.ctx(),
                key.as_ptr() as *const _,
                key.len() as u32,
                value.as_ptr() as *const _,
                value.len() as u32,
            );
            LLVMAddAttributeAtIndex(self.func, param.attribute_index(), attribute);
        }
    }

    /// The parameter the entry ABI lowering appended last, or `None` for a function with none.
    #[cfg(feature = "nvptx")]
    pub(crate) fn last_param(&self) -> Option<Param> {
        self.split_params(1).1.next()
    }

    pub(crate) fn param_is_pointer(&self, param: Param) -> bool {
        // SAFETY: the function is live, and a `Param` names one of its parameters.
        unsafe {
            LLVMGetTypeKind(LLVMTypeOf(LLVMGetParam(self.func, param.0)))
                == LLVMTypeKind::LLVMPointerTypeKind
        }
    }

    /// Adds the enum attribute `name`, with `value`, to `param`. Returns `false` when this LLVM
    /// has no such attribute.
    #[must_use]
    pub(crate) fn add_param_attribute(&self, param: Param, name: &str, value: u64) -> bool {
        let Some(kind) = enum_attribute_kind(name) else {
            return false;
        };
        // SAFETY: the function belongs to the module's context, and a `Param` names one of its
        // parameters.
        unsafe {
            let attribute = LLVMCreateEnumAttribute(self.module.ctx(), kind, value);
            LLVMAddAttributeAtIndex(self.func, param.attribute_index(), attribute);
        }
        true
    }

    /// Declares `param` a by-value block of `bytes` bytes. Returns `false` when this LLVM has no
    /// `byval` attribute.
    #[cfg(feature = "nvptx")]
    #[must_use]
    pub(crate) fn add_param_byval(&self, param: Param, bytes: u64) -> bool {
        use llvm_sys::core::{LLVMArrayType2, LLVMCreateTypeAttribute, LLVMInt8TypeInContext};

        let Some(byval) = enum_attribute_kind("byval") else {
            return false;
        };
        // SAFETY: as for `add_param_attribute`; the block type lives in the module's context.
        unsafe {
            let block = LLVMArrayType2(LLVMInt8TypeInContext(self.module.ctx()), bytes);
            let attribute = LLVMCreateTypeAttribute(self.module.ctx(), byval, block);
            LLVMAddAttributeAtIndex(self.func, param.attribute_index(), attribute);
        }
        true
    }

    /// Attaches the metadata `kind`, a tuple of 32-bit integers, to the function.
    #[cfg(feature = "amdgpu")]
    pub(crate) fn set_metadata(&self, kind: &str, values: &[u32]) {
        use llvm_sys::core::{
            LLVMConstInt, LLVMGlobalSetMetadata, LLVMInt32TypeInContext, LLVMMDNodeInContext2,
            LLVMValueAsMetadata,
        };

        let kind = self.module.metadata_kind(kind);
        // SAFETY: the constants and the node live in the module's context, and the function is
        // live.
        unsafe {
            let i32_ty = LLVMInt32TypeInContext(self.module.ctx());
            let mut operands: Vec<_> = values
                .iter()
                .map(|value| LLVMValueAsMetadata(LLVMConstInt(i32_ty, *value as u64, 0)))
                .collect();
            let node =
                LLVMMDNodeInContext2(self.module.ctx(), operands.as_mut_ptr(), operands.len());
            LLVMGlobalSetMetadata(self.func, kind, node);
        }
    }

    /// Attaches the metadata `kind` to `inst`, one of this function's instructions, as an empty
    /// node: a flag that holds by being present.
    #[cfg(feature = "amdgpu")]
    pub(crate) fn set_flag_metadata(&self, inst: &Instruction<'_>, kind: &str) {
        use llvm_sys::core::{LLVMMDNodeInContext2, LLVMMetadataAsValue, LLVMSetMetadata};

        let kind = self.module.metadata_kind(kind);
        // SAFETY: the node lives in the module's context, and the instruction is live.
        unsafe {
            let empty = LLVMMDNodeInContext2(self.module.ctx(), std::ptr::null_mut(), 0);
            LLVMSetMetadata(
                inst.inst,
                kind,
                LLVMMetadataAsValue(self.module.ctx(), empty),
            );
        }
    }

    /// The function's instructions, block by block.
    #[cfg(feature = "amdgpu")]
    pub(crate) fn instructions(&self) -> impl Iterator<Item = Instruction<'m>> + use<'m> {
        use llvm_sys::core::{
            LLVMGetFirstBasicBlock, LLVMGetFirstInstruction, LLVMGetNextBasicBlock,
            LLVMGetNextInstruction,
        };

        // SAFETY: the function, its blocks and their instructions are live for the module's
        // lifetime, and the walk only reads the links between them.
        let mut block = unsafe { LLVMGetFirstBasicBlock(self.func) };
        let mut inst = if block.is_null() {
            std::ptr::null_mut()
        } else {
            unsafe { LLVMGetFirstInstruction(block) }
        };
        std::iter::from_fn(move || unsafe {
            while inst.is_null() {
                if block.is_null() {
                    return None;
                }
                block = LLVMGetNextBasicBlock(block);
                if block.is_null() {
                    return None;
                }
                inst = LLVMGetFirstInstruction(block);
            }
            let current = inst;
            inst = LLVMGetNextInstruction(inst);
            Some(Instruction {
                inst: current,
                module: PhantomData,
            })
        })
    }
}

/// An instruction of an [`EntryFunction`].
#[cfg(feature = "amdgpu")]
pub(crate) struct Instruction<'m> {
    inst: LLVMValueRef,
    module: PhantomData<&'m LlvmModule>,
}

#[cfg(feature = "amdgpu")]
impl Instruction<'_> {
    /// The operation of an `atomicrmw`, or `None` for any other instruction.
    pub(crate) fn atomic_rmw_op(&self) -> Option<llvm_sys::LLVMAtomicRMWBinOp> {
        use llvm_sys::core::{LLVMGetAtomicRMWBinOp, LLVMIsAAtomicRMWInst};

        // SAFETY: the instruction is live, and only an `atomicrmw` is asked for its operation.
        unsafe {
            (!LLVMIsAAtomicRMWInst(self.inst).is_null()).then(|| LLVMGetAtomicRMWBinOp(self.inst))
        }
    }

    /// Whether this is an atomic or a fence that synchronizes at the system's scope, LLVM's
    /// unnamed one, which reaches the host and peer devices.
    pub(crate) fn is_system_scope(&self) -> bool {
        use llvm_sys::LLVMAtomicOrdering::LLVMAtomicOrderingNotAtomic;
        use llvm_sys::core::{
            LLVMGetAtomicSyncScopeID, LLVMGetOrdering, LLVMIsAAtomicCmpXchgInst,
            LLVMIsAAtomicRMWInst, LLVMIsAFenceInst, LLVMIsALoadInst, LLVMIsAStoreInst,
        };
        /// `llvm::SyncScope::System`: the one id LLVM fixes besides `SingleThread`'s 0.
        const SYSTEM: u32 = 1;
        // SAFETY: the instruction is live, and only atomics and fences are asked for their
        // scope: a load or store is one only when it has an ordering.
        unsafe {
            let synchronizes = !LLVMIsAFenceInst(self.inst).is_null()
                || !LLVMIsAAtomicRMWInst(self.inst).is_null()
                || !LLVMIsAAtomicCmpXchgInst(self.inst).is_null()
                || ((!LLVMIsALoadInst(self.inst).is_null()
                    || !LLVMIsAStoreInst(self.inst).is_null())
                    && LLVMGetOrdering(self.inst) != LLVMAtomicOrderingNotAtomic);
            synchronizes && LLVMGetAtomicSyncScopeID(self.inst) == SYSTEM
        }
    }
}

/// One parameter of an [`EntryFunction`], which is the only thing that hands one out: an index
/// of its own would name a parameter the function may not have.
#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Param(u32);

#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
impl Param {
    /// Its attribute index: 0 is the return value, the parameters follow.
    fn attribute_index(self) -> u32 {
        self.0 + 1
    }
}

#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
fn enum_attribute_kind(name: &str) -> Option<u32> {
    // SAFETY: `name` is read for the length given.
    let kind = unsafe { LLVMGetEnumAttributeKindForName(name.as_ptr() as *const _, name.len()) };
    (kind != 0).then_some(kind)
}

/// What a target machine is built from.
pub(crate) struct TargetSpec<'a> {
    pub triple: &'a CStr,
    /// The architecture, as the target names it: `sm_60`, `gfx1201`.
    pub cpu: &'a str,
    pub features: &'a CStr,
    pub reloc: LLVMRelocMode,
    pub code_model: LLVMCodeModel,
    pub opt_level: OptimizationLevel,
}

/// An LLVM target machine.
pub(crate) struct TargetMachine(LLVMTargetMachineRef);

impl TargetMachine {
    /// Builds a machine for the host CPU and all its detected features, with `code_model` and
    /// `opt_level`, and sets the module's target triple and data layout. The native target must
    /// be initialized.
    pub(crate) fn native(
        module: &LlvmModule,
        code_model: LLVMCodeModel,
        opt_level: OptimizationLevel,
    ) -> Result<Self, String> {
        // SAFETY: host queries return owned LLVM messages, consumed exactly once.
        let (triple, cpu, features) = unsafe {
            (
                take_message(LLVMGetDefaultTargetTriple()),
                take_message(LLVMGetHostCPUName()),
                take_message(LLVMGetHostCPUFeatures()),
            )
        };
        let triple = CString::new(triple).map_err(|err| err.to_string())?;
        let features = CString::new(features).map_err(|err| err.to_string())?;
        let machine = Self::new(&TargetSpec {
            triple: &triple,
            cpu: &cpu,
            features: &features,
            reloc: LLVMRelocMode::LLVMRelocPIC,
            code_model,
            opt_level,
        })?;
        module.set_triple(&triple);
        machine.set_data_layout(module);
        Ok(machine)
    }

    /// The target `spec` names must have been initialized.
    ///
    /// # Errors
    /// When LLVM has no such target, cannot build a machine for it, or the architecture
    /// contains a NUL.
    pub(crate) fn new(spec: &TargetSpec<'_>) -> Result<Self, String> {
        let cpu =
            CString::new(spec.cpu).map_err(|_| format!("arch '{}' contains a NUL", spec.cpu))?;
        // SAFETY: every string outlives the calls, and a failed lookup hands back a message
        // we own.
        unsafe {
            let mut target = std::ptr::null_mut();
            let mut error = std::ptr::null_mut();
            if LLVMGetTargetFromTriple(spec.triple.as_ptr(), &mut target, &mut error) != 0 {
                return Err(take_message(error));
            }
            let tm = LLVMCreateTargetMachine(
                target,
                spec.triple.as_ptr(),
                cpu.as_ptr(),
                spec.features.as_ptr(),
                codegen_opt_level(spec.opt_level),
                spec.reloc,
                spec.code_model,
            );
            if tm.is_null() {
                return Err(format!("no target machine for '{}'", spec.cpu));
            }
            Ok(Self(tm))
        }
    }

    pub(crate) fn set_data_layout(&self, module: &LlvmModule) {
        // SAFETY: both are live, and the module copies the layout it is given.
        unsafe {
            let layout = LLVMCreateTargetDataLayout(self.0);
            LLVMSetModuleDataLayout(module.module, layout);
            LLVMDisposeTargetData(layout);
        }
    }

    /// Emission changes the module, so a module emits once.
    ///
    /// # Errors
    /// The message LLVM gives, when it cannot emit this module for this machine.
    pub(crate) fn emit(
        &self,
        module: LlvmModule,
        kind: LLVMCodeGenFileType,
    ) -> Result<Vec<u8>, String> {
        // SAFETY: both are live, and the buffer handed back is ours to read and free.
        unsafe {
            let mut buffer = std::ptr::null_mut();
            let mut error = std::ptr::null_mut();
            if LLVMTargetMachineEmitToMemoryBuffer(
                self.0,
                module.module,
                kind,
                &mut error,
                &mut buffer,
            ) != 0
            {
                return Err(take_message(error));
            }
            let start = LLVMGetBufferStart(buffer) as *const u8;
            let len = LLVMGetBufferSize(buffer);
            let bytes = std::slice::from_raw_parts(start, len).to_vec();
            LLVMDisposeMemoryBuffer(buffer);
            Ok(bytes)
        }
    }
}

impl Drop for TargetMachine {
    fn drop(&mut self) {
        // SAFETY: the target machine is owned by `self`.
        unsafe { LLVMDisposeTargetMachine(self.0) }
    }
}

/// The functions of `module`, in order.
///
/// # Safety
/// `module` must be a live LLVM module while the iterator is used, and no function may be deleted
/// from it while the iterator is used.
pub(crate) unsafe fn functions(module: LLVMModuleRef) -> impl Iterator<Item = LLVMValueRef> {
    let non_null = |func: LLVMValueRef| (!func.is_null()).then_some(func);
    // SAFETY: the caller's contract.
    let first = unsafe { LLVMGetFirstFunction(module) };
    core::iter::successors(non_null(first), move |&func| {
        // SAFETY: `func` belongs to `module`, which is live, by the caller's contract.
        non_null(unsafe { LLVMGetNextFunction(func) })
    })
}

/// `Ok` for a null `error`, else its message. The error is consumed.
pub(crate) fn error_message(error: LLVMErrorRef) -> Result<(), String> {
    if error.is_null() {
        return Ok(());
    }
    // SAFETY: a non-null error is live and ours to consume, and so is its message.
    unsafe {
        let c_msg = LLVMGetErrorMessage(error);
        let message = CStr::from_ptr(c_msg).to_string_lossy().into_owned();
        LLVMDisposeErrorMessage(c_msg);
        Err(message)
    }
}

/// # Safety
/// `message` must be a NUL-terminated string LLVM allocated for the caller to dispose.
unsafe fn take_message(message: *mut std::ffi::c_char) -> String {
    // SAFETY: the caller's contract.
    unsafe {
        let owned = CStr::from_ptr(message).to_string_lossy().into_owned();
        LLVMDisposeMessage(message);
        owned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_pliron_adopts_live_module_without_round_trip() {
        let ir = r#"
define void @k(ptr addrspace(1) %out) {
entry:
  store i32 42, ptr addrspace(1) %out, align 4
  ret void
}
"#;
        let ctx = pliron_llvm::llvm_sys::core::LLVMContext::default();
        let pliron_mod =
            pliron_llvm::llvm_sys::core::LLVMModule::from_ir_in_str(&ctx, ir, Some("adopted"))
                .unwrap();

        let adopted = LlvmModule::from_pliron(ctx, pliron_mod).unwrap();
        assert!(matches!(adopted._owner, ModuleOwner::Pliron { .. }));
        adopted.verify().unwrap();
        let printed = adopted.print();
        assert!(printed.contains("define void @k"), "{printed}");
        assert!(printed.contains("store i32 42"), "{printed}");
    }

    #[test]
    fn from_pliron_handles_empty_module() {
        let ctx = pliron_llvm::llvm_sys::core::LLVMContext::default();
        let pliron_mod = pliron_llvm::llvm_sys::core::LLVMModule::new("empty", &ctx);

        let adopted = LlvmModule::from_pliron(ctx, pliron_mod).unwrap();
        adopted.verify().unwrap();
    }

    #[test]
    fn optimization_levels_map_to_pipelines_and_codegen_levels() {
        assert_eq!(pass_pipeline(OptimizationLevel::O0), c"default<O0>");
        assert_eq!(pass_pipeline(OptimizationLevel::O1), c"default<O1>");
        assert_eq!(pass_pipeline(OptimizationLevel::O2), c"default<O2>");
        assert_eq!(pass_pipeline(OptimizationLevel::O3), c"default<O3>");

        assert_eq!(
            codegen_opt_level(OptimizationLevel::O0),
            LLVMCodeGenOptLevel::LLVMCodeGenLevelNone
        );
        assert_eq!(
            codegen_opt_level(OptimizationLevel::O1),
            LLVMCodeGenOptLevel::LLVMCodeGenLevelLess
        );
        assert_eq!(
            codegen_opt_level(OptimizationLevel::O2),
            LLVMCodeGenOptLevel::LLVMCodeGenLevelDefault
        );
        assert_eq!(
            codegen_opt_level(OptimizationLevel::O3),
            LLVMCodeGenOptLevel::LLVMCodeGenLevelAggressive
        );
    }
}
