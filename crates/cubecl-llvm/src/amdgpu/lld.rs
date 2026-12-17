//! AMDGPU code object linking.

use crate::shared::llvm_options::reset_by;
use std::{
    ffi::{CString, c_char},
    path::{Path, PathBuf},
    sync::{
        OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

unsafe extern "C" {
    fn cubecl_lld_elf_link(argv: *const *const c_char, argc: usize) -> bool;
}

/// Unique identifiers for temporary files within this process's scratch directory.
static CALL_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Per-process temporary directory holding transient object and code-object files for `ld.lld`.
static SCRATCH_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Links relocatable AMDGPU object files into loadable code objects through `ld.lld`.
pub struct LldLinker;

impl LldLinker {
    /// Links an AMDGPU relocatable `object` into a loadable `ET_DYN` code object.
    ///
    /// # Errors
    /// When creating the temporary directory or files fails, a path contains a NUL byte, or
    /// `ld.lld` fails to link `object`.
    pub fn link(&self, object: &[u8], name: &str) -> Result<Vec<u8>, String> {
        let dir = scratch_dir()?;
        let unique = CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
        let obj_path = dir.join(format!("{unique}.o"));
        let out_path = dir.join(format!("{unique}.hsaco"));
        let result = link_files(&obj_path, &out_path, object, name);
        let _ = std::fs::remove_file(&obj_path);
        let _ = std::fs::remove_file(&out_path);
        result
    }
}

fn scratch_dir() -> Result<&'static Path, String> {
    if let Some(dir) = SCRATCH_DIR.get() {
        return Ok(dir.as_path());
    }
    let dir = std::env::temp_dir().join(format!("cubecl-lld-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| format!("create temp dir: {e}"))?;
    Ok(SCRATCH_DIR.get_or_init(|| dir).as_path())
}

fn path_to_cstring(path: &Path, label: &str) -> Result<CString, String> {
    #[cfg(unix)]
    let bytes = std::os::unix::ffi::OsStrExt::as_bytes(path.as_os_str());
    #[cfg(not(unix))]
    let owned = path.to_string_lossy();
    #[cfg(not(unix))]
    let bytes = owned.as_bytes();
    CString::new(bytes).map_err(|e| format!("{label} path contains a NUL: {e}"))
}

fn link_files(
    obj_path: &Path,
    out_path: &Path,
    object: &[u8],
    name: &str,
) -> Result<Vec<u8>, String> {
    std::fs::write(obj_path, object).map_err(|e| format!("write object: {e}"))?;

    let out_arg = path_to_cstring(out_path, "output")?;
    let obj_arg = path_to_cstring(obj_path, "object")?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::amdgpu::codegen::{Assembly, compile_to_object};
    use cubecl_core::ir::amd::GfxArch;

    #[test]
    fn rejects_invalid_object() {
        let err = LldLinker.link(b"", "empty").unwrap_err();
        assert!(err.contains("empty"), "{err}");
    }

    #[test]
    fn links_valid_relocatable_object_to_shared_object() {
        let ir = r#"
target triple = "amdgcn-amd-amdhsa"

define amdgpu_kernel void @k(ptr addrspace(1) %out) #0 {
entry:
  store i32 7, ptr addrspace(1) %out, align 4
  ret void
}

attributes #0 = { "target-cpu"="gfx1201" "amdgpu-flat-work-group-size"="64,64" }
!llvm.module.flags = !{!0}
!0 = !{i32 1, !"amdhsa_code_object_version", i32 500}
"#;
        let (object, _) =
            compile_to_object(ir, &GfxArch::parse("gfx1201"), Assembly::Skip).unwrap();
        let code = LldLinker.link(&object, "k").unwrap();
        assert_eq!(&code[..4], b"\x7fELF");
        assert_eq!(u16::from_le_bytes([code[16], code[17]]), 3);
    }
}
