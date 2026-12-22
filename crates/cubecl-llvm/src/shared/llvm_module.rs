//! The LLVM module the pliron conversion hands its output to: parsed, adopted, finalized, and
//! optimized here, each handle owned and disposed on drop.

use crate::shared::target_machine::TargetMachine;
#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
use cubecl_core::{codegen::KernelDump, ir::settings::DebugInfo};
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
        LLVMDisposeMemoryBuffer, LLVMDisposeMessage, LLVMDisposeModule, LLVMGetFirstFunction,
        LLVMGetGlobalParent, LLVMGetModuleContext, LLVMGetNextFunction, LLVMGetTypeContext,
        LLVMPrintModuleToString, LLVMSetTarget,
    },
    error::{LLVMDisposeErrorMessage, LLVMErrorRef, LLVMGetErrorMessage},
    ir_reader::LLVMParseIRInContext2,
    prelude::{LLVMContextRef, LLVMModuleRef, LLVMTypeRef, LLVMValueRef},
    transforms::pass_builder::{
        LLVMCreatePassBuilderOptions, LLVMDisposePassBuilderOptions, LLVMRunPasses,
    },
};
use std::ffi::CStr;
#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
use std::ffi::CString;
#[cfg(feature = "amdgpu")]
use std::marker::PhantomData;

/// Target-independent code generation options for GPU emitters.
#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
#[derive(Clone, Copy, Debug)]
pub struct EmitOptions<'a> {
    pub debug_info: DebugInfo,
    pub opt_level: OptimizationLevel,
    pub keep_ir: bool,
    /// The kernel's dump.
    pub dump: &'a KernelDump,
}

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
pub struct LlvmModule {
    module: LLVMModuleRef,
    _owner: ModuleOwner,
}

impl LlvmModule {
    /// Parses the textual IR `ir` into a context of its own.
    ///
    /// # Errors
    /// The message LLVM's parser gives, when `ir` is not valid LLVM IR.
    pub fn new(ir: &str) -> Result<Self, String> {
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
                return Err(Self::take_message(error));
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
    /// # Assumptions
    /// - `module` was created in `ctx`.
    ///
    /// # Errors
    /// The message of LLVM's verifier when the adopted module is not valid, or of LLVM's parser
    /// when the empty-module fallback parses invalid IR.
    ///
    /// # Panics
    /// When `module` does not belong to `ctx`.
    pub fn from_pliron(
        ctx: pliron_llvm::llvm_sys::core::LLVMContext,
        module: pliron_llvm::llvm_sys::core::LLVMModule,
    ) -> Result<Self, String> {
        let anchor = pliron_llvm::llvm_sys::core::llvm_get_first_function(&module)
            .or_else(|| pliron_llvm::llvm_sys::core::llvm_get_first_global(&module));
        let Some(anchor) = anchor else {
            return Self::new(&module.to_string());
        };
        let anchor_ref: LLVMValueRef = anchor.into();
        let void_ty: LLVMTypeRef =
            pliron_llvm::llvm_sys::core::llvm_void_type_in_context(&ctx).into();
        // SAFETY: `anchor_ref` belongs to `module` and `void_ty` belongs to `ctx`, both live for
        // this call. Checking that their contexts match guarantees `ModuleOwner::Pliron` drops
        // `_module` before the context that actually owns it.
        let (module_ref, module_ctx, expected_ctx) = unsafe {
            let module_ref = LLVMGetGlobalParent(anchor_ref);
            (
                module_ref,
                LLVMGetModuleContext(module_ref),
                LLVMGetTypeContext(void_ty),
            )
        };
        assert_eq!(
            module_ctx, expected_ctx,
            "LLVM module should belong to the provided LLVM context"
        );
        let adopted = Self {
            module: module_ref,
            _owner: ModuleOwner::Pliron {
                _module: module,
                _ctx: ctx,
            },
        };
        // Parsing printed IR used to reject an invalid module; the verifier keeps that check.
        adopted.verify()?;
        Ok(adopted)
    }

    /// The raw LLVM module handle owned by `self`.
    pub fn raw(&self) -> LLVMModuleRef {
        self.module
    }

    /// Adds the string attribute `key=value` to each function that the module defines.
    #[cfg(cubecl_frame_pointers)]
    pub fn add_function_attribute(&self, key: &str, value: &str) {
        // SAFETY: the attribute belongs to the context of the module, and both strings are read
        // for the lengths given.
        unsafe {
            self.add_to_defined_functions(llvm_sys::core::LLVMCreateStringAttribute(
                self.ctx(),
                key.as_ptr().cast(),
                u32::try_from(key.len()).expect("the attribute key should fit in u32"),
                value.as_ptr().cast(),
                u32::try_from(value.len()).expect("the attribute value should fit in u32"),
            ));
        }
    }

    /// Adds the enum attribute `name(value)` to each function that the module defines.
    #[cfg(feature = "jitdump")]
    pub fn add_function_enum_attribute(&self, name: &str, value: u64) {
        use llvm_sys::core::{LLVMCreateEnumAttribute, LLVMGetEnumAttributeKindForName};

        // SAFETY: the attribute belongs to the context of the module, and `name` is read for the
        // length given.
        unsafe {
            let kind = LLVMGetEnumAttributeKindForName(name.as_ptr().cast(), name.len());
            self.add_to_defined_functions(LLVMCreateEnumAttribute(self.ctx(), kind, value));
        }
    }

    /// # Errors
    /// The message of LLVM's verifier, when the module is not valid.
    pub fn verify(&self) -> Result<(), String> {
        use llvm_sys::analysis::{LLVMVerifierFailureAction, LLVMVerifyModule};

        let mut message = std::ptr::null_mut();
        // SAFETY: the module is live, and the message is ours to free.
        unsafe {
            let failed = LLVMVerifyModule(
                self.module,
                LLVMVerifierFailureAction::LLVMReturnStatusAction,
                &raw mut message,
            ) != 0;
            let message = Self::take_message(message);
            if failed { Err(message) } else { Ok(()) }
        }
    }

    pub fn set_triple(&self, triple: &CStr) {
        // SAFETY: the module is live for `self`'s lifetime.
        unsafe { LLVMSetTarget(self.module, triple.as_ptr()) }
    }

    /// The function `name` defines, which a kernel's entry point must be.
    ///
    /// # Errors
    /// When the module defines no such function, or `name` contains a NUL.
    #[cfg(any(feature = "amdgpu", feature = "nvptx"))]
    pub fn entry_point(&self, name: &str) -> Result<EntryFunction<'_>, String> {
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
    pub fn add_module_flag(&self, key: &str, value: u32) {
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

    /// Runs the LLVM optimization pass pipeline for `opt_level` using `machine`'s cost model.
    ///
    /// # Errors
    /// The message LLVM gives, when it cannot parse or run the pipeline.
    pub fn optimize(
        &self,
        opt_level: OptimizationLevel,
        machine: &TargetMachine,
    ) -> Result<(), String> {
        self.run_passes(pass_pipeline(opt_level), machine)
    }

    pub fn print(&self) -> String {
        // SAFETY: the module is live, and the printed string is ours to free.
        unsafe { Self::take_message(LLVMPrintModuleToString(self.module)) }
    }

    /// Renders textual LLVM IR when `keep_ir` is true or `dump` is enabled.
    #[cfg(any(feature = "amdgpu", feature = "nvptx"))]
    pub fn print_if_needed(&self, keep_ir: bool, dump: &KernelDump) -> Option<String> {
        (keep_ir || dump.is_enabled()).then(|| self.print())
    }

    /// Copies and frees an LLVM-allocated message string.
    ///
    /// # Safety
    /// `message` must be a NUL-terminated string LLVM allocated for the caller to dispose.
    pub unsafe fn take_message(message: *mut std::ffi::c_char) -> String {
        // SAFETY: the caller's contract.
        unsafe {
            let owned = CStr::from_ptr(message).to_string_lossy().into_owned();
            LLVMDisposeMessage(message);
            owned
        }
    }
}

impl LlvmModule {
    #[cfg(any(
        feature = "amdgpu",
        feature = "nvptx",
        cubecl_frame_pointers,
        feature = "jitdump"
    ))]
    fn ctx(&self) -> LLVMContextRef {
        // SAFETY: the module is live for `self`'s lifetime.
        unsafe { LLVMGetModuleContext(self.module) }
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

    /// The metadata kind `name` names in this module's context.
    #[cfg(feature = "amdgpu")]
    fn metadata_kind(&self, name: &str) -> u32 {
        use llvm_sys::core::LLVMGetMDKindIDInContext;

        // SAFETY: the context is live and `name` is read for the length given.
        unsafe {
            LLVMGetMDKindIDInContext(self.ctx(), name.as_ptr() as *const _, name.len() as u32)
        }
    }

    /// Runs the pass pipeline `pipeline`, with `machine`'s cost model.
    fn run_passes(&self, pipeline: &CStr, machine: &TargetMachine) -> Result<(), String> {
        // SAFETY: the module and the target machine are live for the call.
        unsafe {
            let options = LLVMCreatePassBuilderOptions();
            let error = LLVMRunPasses(self.module, pipeline.as_ptr(), machine.raw(), options);
            LLVMDisposePassBuilderOptions(options);
            error_message(error)
        }
    }
}

/// The LLVM pass pipeline for `level`.
fn pass_pipeline(level: OptimizationLevel) -> &'static CStr {
    match level {
        OptimizationLevel::O0 => c"default<O0>",
        OptimizationLevel::O1 => c"default<O1>",
        OptimizationLevel::O2 => c"default<O2>",
        OptimizationLevel::O3 => c"default<O3>",
    }
}

/// A kernel's entry point in an [`LlvmModule`], and what finalizing a kernel does to it.
#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
pub struct EntryFunction<'m> {
    module: &'m LlvmModule,
    func: LLVMValueRef,
}

#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
impl<'m> EntryFunction<'m> {
    pub fn set_calling_convention(&self, convention: u32) {
        // SAFETY: the function is live for the module's lifetime.
        unsafe { LLVMSetFunctionCallConv(self.func, convention) }
    }

    /// Adds the string attributes `key=value` to the function.
    pub fn add_attributes(&self, attributes: &[(&str, &str)]) {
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

    /// The parameters before the last `trailing`, then the last `trailing`, each in declaration
    /// order: the entry ABI puts the buffers first and appends what the target passes after
    /// them.
    pub fn split_params(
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
    pub fn param(&self, index: u32) -> Param {
        debug_assert!(
            index < self.param_count(),
            "the function has no parameter {index}"
        );
        Param(index)
    }

    /// Adds the string attribute `key=value` to `param`.
    #[cfg(feature = "nvptx")]
    pub fn add_param_string_attribute(&self, param: Param, key: &str, value: &str) {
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
    pub fn last_param(&self) -> Option<Param> {
        self.split_params(1).1.next()
    }

    pub fn param_is_pointer(&self, param: Param) -> bool {
        // SAFETY: the function is live, and a `Param` names one of its parameters.
        unsafe {
            LLVMGetTypeKind(LLVMTypeOf(LLVMGetParam(self.func, param.0)))
                == LLVMTypeKind::LLVMPointerTypeKind
        }
    }

    /// Adds the enum attribute `name`, with `value`, to `param`. Returns `false` when this LLVM
    /// has no such attribute.
    #[must_use]
    pub fn add_param_attribute(&self, param: Param, name: &str, value: u64) -> bool {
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
    pub fn add_param_byval(&self, param: Param, bytes: u64) -> bool {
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
    pub fn set_metadata(&self, kind: &str, values: &[u32]) {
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
    pub fn set_flag_metadata(&self, inst: &Instruction<'_>, kind: &str) {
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
    pub fn instructions(&self) -> impl Iterator<Item = Instruction<'m>> + use<'m> {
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

#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
impl EntryFunction<'_> {
    fn param_count(&self) -> u32 {
        // SAFETY: the function is live.
        unsafe { LLVMCountParams(self.func) }
    }
}

/// An instruction of an [`EntryFunction`].
#[cfg(feature = "amdgpu")]
pub struct Instruction<'m> {
    inst: LLVMValueRef,
    module: PhantomData<&'m LlvmModule>,
}

#[cfg(feature = "amdgpu")]
impl Instruction<'_> {
    /// The operation of an `atomicrmw`, or `None` for any other instruction.
    pub fn atomic_rmw_op(&self) -> Option<llvm_sys::LLVMAtomicRMWBinOp> {
        use llvm_sys::core::{LLVMGetAtomicRMWBinOp, LLVMIsAAtomicRMWInst};

        // SAFETY: the instruction is live, and only an `atomicrmw` is asked for its operation.
        unsafe {
            (!LLVMIsAAtomicRMWInst(self.inst).is_null()).then(|| LLVMGetAtomicRMWBinOp(self.inst))
        }
    }

    /// Whether this is an atomic or a fence that synchronizes at the system's scope, LLVM's
    /// unnamed one, which reaches the host and peer devices.
    pub fn is_system_scope(&self) -> bool {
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
pub struct Param(u32);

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

/// The functions of `module`, in order.
///
/// # Safety
/// `module` must be a live LLVM module while the iterator is used, and no function may be deleted
/// from it while the iterator is used.
pub unsafe fn functions(module: LLVMModuleRef) -> impl Iterator<Item = LLVMValueRef> {
    let non_null = |func: LLVMValueRef| (!func.is_null()).then_some(func);
    // SAFETY: the caller's contract.
    let first = unsafe { LLVMGetFirstFunction(module) };
    core::iter::successors(non_null(first), move |&func| {
        // SAFETY: `func` belongs to `module`, which is live, by the caller's contract.
        non_null(unsafe { LLVMGetNextFunction(func) })
    })
}

/// `Ok` for a null `error`, else its message. The error is consumed.
pub fn error_message(error: LLVMErrorRef) -> Result<(), String> {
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
    fn from_pliron_adopts_global_only_module() {
        let ir = "@g = global i32 7, align 4\n";
        let ctx = pliron_llvm::llvm_sys::core::LLVMContext::default();
        let pliron_mod =
            pliron_llvm::llvm_sys::core::LLVMModule::from_ir_in_str(&ctx, ir, Some("globals"))
                .unwrap();

        let adopted = LlvmModule::from_pliron(ctx, pliron_mod).unwrap();
        assert!(matches!(adopted._owner, ModuleOwner::Pliron { .. }));
        adopted.verify().unwrap();
        let printed = adopted.print();
        assert!(printed.contains("@g = global i32 7"), "{printed}");
    }

    #[test]
    #[should_panic(expected = "should belong to the provided LLVM context")]
    fn from_pliron_panics_on_mismatched_context() {
        let ir = "define void @k() { ret void }\n";
        let ctx_a = pliron_llvm::llvm_sys::core::LLVMContext::default();
        let ctx_b = pliron_llvm::llvm_sys::core::LLVMContext::default();
        let pliron_mod =
            pliron_llvm::llvm_sys::core::LLVMModule::from_ir_in_str(&ctx_a, ir, Some("mismatch"))
                .unwrap();

        let _ = LlvmModule::from_pliron(ctx_b, pliron_mod);
    }

    #[test]
    fn from_pliron_handles_empty_module() {
        let ctx = pliron_llvm::llvm_sys::core::LLVMContext::default();
        let pliron_mod = pliron_llvm::llvm_sys::core::LLVMModule::new("empty", &ctx);

        let adopted = LlvmModule::from_pliron(ctx, pliron_mod).unwrap();
        assert!(matches!(adopted._owner, ModuleOwner::Raw { .. }));
        adopted.verify().unwrap();
    }

    #[test]
    fn from_pliron_rejects_an_invalid_module() {
        // A block without a terminator parses but does not verify.
        let ctx = pliron_llvm::llvm_sys::core::LLVMContext::default();
        let pliron_mod = pliron_llvm::llvm_sys::core::LLVMModule::new("invalid", &ctx);
        let void = pliron_llvm::llvm_sys::core::llvm_void_type_in_context(&ctx);
        let fn_ty = pliron_llvm::llvm_sys::core::llvm_function_type(void, &[], false);
        let func = pliron_llvm::llvm_sys::core::llvm_add_function(&pliron_mod, "k", fn_ty);
        pliron_llvm::llvm_sys::core::llvm_append_basic_block_in_context(&ctx, func, "entry");

        assert!(LlvmModule::from_pliron(ctx, pliron_mod).is_err());
    }

    #[test]
    fn optimization_levels_map_to_pass_pipelines() {
        assert_eq!(pass_pipeline(OptimizationLevel::O0), c"default<O0>");
        assert_eq!(pass_pipeline(OptimizationLevel::O1), c"default<O1>");
        assert_eq!(pass_pipeline(OptimizationLevel::O2), c"default<O2>");
        assert_eq!(pass_pipeline(OptimizationLevel::O3), c"default<O3>");
    }
}
