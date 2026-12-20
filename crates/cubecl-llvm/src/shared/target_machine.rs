//! LLVM target machine creation and code emission.

use crate::shared::llvm_module::LlvmModule;
use cubecl_runtime::config::compilation::OptimizationLevel;
#[cfg(feature = "cpu")]
use llvm_sys::target_machine::{
    LLVMGetDefaultTargetTriple, LLVMGetHostCPUFeatures, LLVMGetHostCPUName,
};
use llvm_sys::{
    core::{LLVMDisposeMemoryBuffer, LLVMGetBufferSize, LLVMGetBufferStart},
    target::{LLVMDisposeTargetData, LLVMSetModuleDataLayout},
    target_machine::{
        LLVMCodeGenFileType, LLVMCodeGenOptLevel, LLVMCodeModel, LLVMCreateTargetDataLayout,
        LLVMCreateTargetMachine, LLVMDisposeTargetMachine, LLVMGetTargetFromTriple, LLVMRelocMode,
        LLVMTargetMachineEmitToMemoryBuffer, LLVMTargetMachineRef,
    },
};
use std::ffi::{CStr, CString};

/// What a target machine is built from.
pub struct TargetSpec<'a> {
    pub triple: &'a CStr,
    /// The architecture, as the target names it: `sm_60`, `gfx1201`.
    pub cpu: &'a str,
    pub features: &'a CStr,
    pub reloc: LLVMRelocMode,
    pub code_model: LLVMCodeModel,
    pub opt_level: OptimizationLevel,
}

/// An LLVM target machine.
pub struct TargetMachine(LLVMTargetMachineRef);

impl TargetMachine {
    /// Builds a machine for the host CPU and all its detected features, with `code_model` and
    /// `opt_level`, and sets the module's target triple and data layout.
    ///
    /// # Assumptions
    ///
    /// - The native LLVM target has been initialized.
    ///
    /// # Errors
    ///
    /// When LLVM has no target for the host triple, cannot build a machine for it, or host target
    /// strings contain a NUL byte.
    #[cfg(feature = "cpu")]
    pub fn native(
        module: &LlvmModule,
        code_model: LLVMCodeModel,
        opt_level: OptimizationLevel,
    ) -> Result<Self, String> {
        // SAFETY: host queries return owned LLVM messages, consumed exactly once.
        let (triple, cpu, features) = unsafe {
            (
                LlvmModule::take_message(LLVMGetDefaultTargetTriple()),
                LlvmModule::take_message(LLVMGetHostCPUName()),
                LlvmModule::take_message(LLVMGetHostCPUFeatures()),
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

    /// Builds a target machine from `spec`.
    ///
    /// # Assumptions
    ///
    /// - The target `spec` names has been initialized.
    ///
    /// # Errors
    ///
    /// When LLVM has no such target, cannot build a machine for it, or the architecture
    /// contains a NUL.
    pub fn new(spec: &TargetSpec<'_>) -> Result<Self, String> {
        let cpu =
            CString::new(spec.cpu).map_err(|_| format!("arch '{}' contains a NUL", spec.cpu))?;
        // SAFETY: every string outlives the calls, and a failed lookup hands back a message
        // we own.
        unsafe {
            let mut target = std::ptr::null_mut();
            let mut error = std::ptr::null_mut();
            if LLVMGetTargetFromTriple(spec.triple.as_ptr(), &mut target, &mut error) != 0 {
                return Err(LlvmModule::take_message(error));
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

    /// The raw LLVM target machine handle owned by `self`.
    pub fn raw(&self) -> LLVMTargetMachineRef {
        self.0
    }

    /// Sets `module`'s data layout to match this target machine.
    pub fn set_data_layout(&self, module: &LlvmModule) {
        // SAFETY: both are live, and the module copies the layout it is given.
        unsafe {
            let layout = LLVMCreateTargetDataLayout(self.0);
            LLVMSetModuleDataLayout(module.raw(), layout);
            LLVMDisposeTargetData(layout);
        }
    }

    /// Emits `module` as `kind`. Emission mutates the module, so `module` is consumed.
    ///
    /// # Errors
    ///
    /// The message LLVM gives, when it cannot emit this module for this machine.
    pub fn emit(&self, module: LlvmModule, kind: LLVMCodeGenFileType) -> Result<Vec<u8>, String> {
        // SAFETY: both are live, and the buffer handed back is ours to read and free.
        unsafe {
            let mut buffer = std::ptr::null_mut();
            let mut error = std::ptr::null_mut();
            if LLVMTargetMachineEmitToMemoryBuffer(
                self.0,
                module.raw(),
                kind,
                &mut error,
                &mut buffer,
            ) != 0
            {
                return Err(LlvmModule::take_message(error));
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

/// The LLVM backend codegen optimization level for `level`.
fn codegen_opt_level(level: OptimizationLevel) -> LLVMCodeGenOptLevel {
    match level {
        OptimizationLevel::O0 => LLVMCodeGenOptLevel::LLVMCodeGenLevelNone,
        OptimizationLevel::O1 => LLVMCodeGenOptLevel::LLVMCodeGenLevelLess,
        OptimizationLevel::O2 => LLVMCodeGenOptLevel::LLVMCodeGenLevelDefault,
        OptimizationLevel::O3 => LLVMCodeGenOptLevel::LLVMCodeGenLevelAggressive,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimization_levels_map_to_codegen_levels() {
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
