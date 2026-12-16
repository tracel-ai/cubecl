//! AMDGPU code object linking.

use crate::shared::llvm_options::reset_by;
use std::{
    ffi::{CString, c_char},
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
};

unsafe extern "C" {
    fn cubecl_lld_elf_link(argv: *const *const c_char, argc: usize) -> bool;
}

/// Unique identifiers for temporary files.
static CALL_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Links an AMDGPU object into a loadable code object.
pub fn link_relocatable(object: &[u8], name: &str) -> Result<Vec<u8>, String> {
    let unique = CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir();
    let obj_path = dir.join(format!("cubecl-lld-{pid}-{unique}.o"));
    let out_path = dir.join(format!("cubecl-lld-{pid}-{unique}.hsaco"));
    let result = link_files(&obj_path, &out_path, object, name);
    let _ = std::fs::remove_file(&obj_path);
    let _ = std::fs::remove_file(&out_path);
    result
}

fn link_files(
    obj_path: &Path,
    out_path: &Path,
    object: &[u8],
    name: &str,
) -> Result<Vec<u8>, String> {
    std::fs::write(obj_path, object).map_err(|e| format!("write object: {e}"))?;

    let out_arg = CString::new(out_path.to_string_lossy().as_ref())
        .map_err(|e| format!("output path contains a NUL: {e}"))?;
    let obj_arg = CString::new(obj_path.to_string_lossy().as_ref())
        .map_err(|e| format!("object path contains a NUL: {e}"))?;
    let argv: [*const c_char; 6] = [
        c"ld.lld".as_ptr(),
        c"--shared".as_ptr(),
        c"--threads=1".as_ptr(),
        c"-o".as_ptr(),
        out_arg.as_ptr(),
        obj_arg.as_ptr(),
    ];

    // LLD uses global state and requires serialized access, which `reset_by` gives.
    // SAFETY: `out_arg`, `obj_arg`, and the static C strings outlive `argv`, which outlives the call.
    let ok = reset_by(|| unsafe { cubecl_lld_elf_link(argv.as_ptr(), argv.len()) });

    if ok {
        std::fs::read(out_path).map_err(|e| format!("read code object: {e}"))
    } else {
        Err(format!("lld failed to link '{name}'; see stderr above"))
    }
}
