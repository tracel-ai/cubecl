//! AMDGPU code object linking.

use crate::shared::llvm_options::reset_by;
use std::{
    ffi::{CString, c_char},
    fs::{File, OpenOptions},
    io::Write,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
};

unsafe extern "C" {
    fn cubecl_lld_elf_link(argv: *const *const c_char, argc: usize) -> bool;
}

/// Unique identifiers for this process's temporary files.
static CALL_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Links relocatable AMDGPU object files into loadable code objects through `ld.lld`.
pub struct LldLinker;

impl LldLinker {
    /// Links an AMDGPU relocatable `object` into a loadable `ET_DYN` code object.
    ///
    /// # Guarantees
    /// - Each call links through its own pair of temporary files, created exclusively and named
    ///   by the process id read at the call, so concurrent calls, forked processes and other
    ///   processes never read or write each other's files. Both files are removed before
    ///   returning.
    ///
    /// # Errors
    /// When creating the temporary files fails, a path contains a NUL byte, or `ld.lld` fails to
    /// link `object`.
    pub fn link(&self, object: &[u8], name: &str) -> Result<Vec<u8>, String> {
        let stem = format!(
            "cubecl-lld-{}-{}",
            std::process::id(),
            CALL_COUNTER.fetch_add(1, Ordering::Relaxed)
        );
        let dir = std::env::temp_dir();
        let obj_path = dir.join(format!("{stem}.o"));
        let out_path = dir.join(format!("{stem}.hsaco"));
        let result = link_files(&obj_path, &out_path, object, name);
        let _ = std::fs::remove_file(&obj_path);
        let _ = std::fs::remove_file(&out_path);
        result
    }
}

/// Creates `path`, failing when it already exists, readable and writable only by its owner.
fn create_exclusive(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)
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
    create_exclusive(obj_path)
        .and_then(|mut file| file.write_all(object))
        .map_err(|e| format!("write object: {e}"))?;
    // Reserve the output name so no other process can plant a file `ld.lld` would read back.
    create_exclusive(out_path).map_err(|e| format!("create code object: {e}"))?;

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

    #[test]
    fn rejects_invalid_object() {
        let err = LldLinker.link(b"", "empty").unwrap_err();
        assert!(err.contains("empty"), "{err}");
    }
}
