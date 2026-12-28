use llvm_sys::prelude::LLVMModuleRef;
use std::{
    collections::HashMap,
    ffi::{CStr, c_char},
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

/// The bitcode library at `path`, read once per process: a library is linked into every kernel
/// that calls into it, and its file does not change while a program runs.
pub(crate) fn read_library(path: &Path) -> Result<&'static [u8], String> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, &'static [u8]>>> = OnceLock::new();
    let mut cache = CACHE
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(bitcode) = cache.get(path) {
        return Ok(bitcode);
    }

    let bitcode = std::fs::read(path).map_err(|err| format!("{}: {err}", path.display()))?;
    let bitcode: &'static [u8] = Vec::leak(bitcode);
    cache.insert(path.to_path_buf(), bitcode);
    Ok(bitcode)
}

/// Link into `module` the definitions it calls from the bitcode library `bitcode`, and no others.
///
/// # Safety
/// `module` must be a live LLVM module.
pub(crate) unsafe fn link_bitcode(module: LLVMModuleRef, bitcode: &[u8]) -> Result<(), String> {
    // SAFETY: `module` is live, and the shim only reads `bitcode` for the length given.
    let err = unsafe { cubecl_link_device_bitcode(module, bitcode.as_ptr().cast(), bitcode.len()) };
    if err.is_null() {
        return Ok(());
    }
    // SAFETY: the shim returns a NUL-terminated `malloc`'d string we now own, freed once here.
    unsafe {
        let message = CStr::from_ptr(err).to_string_lossy().into_owned();
        cubecl_free_message(err);
        Err(message)
    }
}

unsafe extern "C" {
    /// Returns null on success or an owned error message.
    fn cubecl_link_device_bitcode(
        dest: LLVMModuleRef,
        data: *const c_char,
        len: usize,
    ) -> *mut c_char;

    fn cubecl_free_message(message: *mut c_char);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::llvm_module::LlvmModule;
    use llvm_sys::{
        bit_writer::LLVMWriteBitcodeToMemoryBuffer,
        core::{LLVMDisposeMemoryBuffer, LLVMGetBufferSize, LLVMGetBufferStart},
    };

    fn bitcode_of(ir: &str) -> Vec<u8> {
        let module = LlvmModule::new(ir).unwrap();
        // SAFETY: `module` is live and the returned memory buffer is disposed after copying.
        unsafe {
            let buffer = LLVMWriteBitcodeToMemoryBuffer(module.raw());
            let start = LLVMGetBufferStart(buffer).cast::<u8>();
            let len = LLVMGetBufferSize(buffer);
            let bytes = std::slice::from_raw_parts(start, len).to_vec();
            LLVMDisposeMemoryBuffer(buffer);
            bytes
        }
    }

    #[test]
    fn lazy_link_materializes_needed_definitions_and_skips_unused_ones() {
        let lib_ir = r#"
define internal float @helper_used(float %x) {
entry:
  %y = fmul float %x, 2.0
  ret float %y
}

define float @__ocml_fake_op_f32(float %x) {
entry:
  %y = call float @helper_used(float %x)
  %z = fadd float %y, 1.0
  ret float %z
}

define float @unused_library_fn(float %x) {
entry:
  %y = fsub float %x, 3.0
  ret float %y
}
"#;
        let bitcode = bitcode_of(lib_ir);

        let dest_ir = r#"
declare float @__ocml_fake_op_f32(float)

define void @k(ptr addrspace(1) %out, float %x) {
entry:
  %r = call float @__ocml_fake_op_f32(float %x)
  store float %r, ptr addrspace(1) %out, align 4
  ret void
}
"#;
        let dest = LlvmModule::new(dest_ir).unwrap();
        // SAFETY: `dest` is live for the call.
        unsafe { link_bitcode(dest.raw(), &bitcode) }.unwrap();
        dest.verify().unwrap();

        let linked = dest.print();
        assert!(
            linked.contains("define float @__ocml_fake_op_f32"),
            "needed definition should be materialized:\n{linked}"
        );
        assert!(
            linked.contains("define internal float @helper_used"),
            "transitive helper should be materialized:\n{linked}"
        );
        assert!(
            !linked.contains("unused_library_fn"),
            "unreferenced definition should not be linked:\n{linked}"
        );
    }
}
