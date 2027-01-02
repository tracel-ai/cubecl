use cubecl_ir::settings::KernelSettings;
use cubecl_runtime::config::{CubeClRuntimeConfig, RuntimeConfig};
use pliron::pass::PMConfig;

/// The compiler dump of one kernel: its IR after every pass, plus the files each compiler adds.
///
/// Enabled when `compilation.dump_dir` (or `CUBECL_DEBUG_PLIRON`) is set. Otherwise every method
/// is a no-op, so compilers call them unconditionally.
#[derive(Clone, Debug, Default)]
pub struct KernelDump {
    #[cfg(feature = "std")]
    dir: Option<std::path::PathBuf>,
}

impl KernelDump {
    /// The dump of `kernel_name`, in a subdirectory of the configured dump directory.
    #[must_use]
    #[cfg_attr(not(feature = "std"), allow(unused_variables))]
    pub fn new(kernel_name: &str) -> Self {
        Self {
            #[cfg(feature = "std")]
            dir: kernel_dir(kernel_name),
        }
    }

    /// The dump of the kernel `settings` describe, filed under their
    /// [`dump_name`](KernelSettings::dump_name), which is unique per variant in every naming mode.
    #[must_use]
    pub fn of(settings: &KernelSettings) -> Self {
        Self::new(settings.dump_name())
    }

    /// Whether this kernel is dumped.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        #[cfg(feature = "std")]
        return self.dir.is_some();
        #[cfg(not(feature = "std"))]
        false
    }

    /// Writes `file_name` to the dump. `contents` runs only when the dump is enabled.
    #[cfg_attr(not(feature = "std"), allow(unused_variables))]
    pub fn write<C: AsRef<[u8]>>(&self, file_name: &str, contents: impl FnOnce() -> C) {
        #[cfg(feature = "std")]
        if let Some(dir) = &self.dir {
            let path = dir.join(file_name);
            if let Err(err) = std::fs::write(&path, contents()) {
                log::warn!("Can't write the dump file {}: {err}", path.display());
            }
        }
    }

    /// Pass manager settings: print the IR after each pass to the dump, and time the passes
    /// when `compilation.time_passes` is set.
    #[must_use]
    pub fn pass_config(&self) -> PMConfig {
        PMConfig {
            print_after_all: self.is_enabled(),
            #[cfg(feature = "std")]
            ir_printing_dir: self.dir.clone(),
            time_all_passes: CubeClRuntimeConfig::get().compilation.time_passes,
            ..Default::default()
        }
    }
}

/// Creates and returns the dump directory of `kernel_name`, if dumps are enabled.
#[cfg(feature = "std")]
fn kernel_dir(kernel_name: &str) -> Option<std::path::PathBuf> {
    let root = CubeClRuntimeConfig::get().compilation.dump_dir.clone()?;
    create_kernel_dir(&root, kernel_name)
}

#[cfg(feature = "std")]
fn create_kernel_dir(root: &std::path::Path, kernel_name: &str) -> Option<std::path::PathBuf> {
    let dir = root.join(dir_name(kernel_name));
    match std::fs::create_dir_all(&dir) {
        Ok(()) => Some(dir),
        Err(err) => {
            log::warn!("Can't create the dump directory {}: {err}", dir.display());
            None
        }
    }
}

/// The longest dump directory name: well under `NAME_MAX` (255 bytes on the usual Linux file
/// systems), as the CUDA PTX dump does.
#[cfg(feature = "std")]
const DIR_NAME_MAX_BYTES: usize = 180;

/// How much of its end a shortened directory name keeps.
#[cfg(feature = "std")]
const DIR_NAME_END_BYTES: usize = 80;

/// `kernel_name` as a directory name. A long name loses its middle and keeps its start and its
/// end, where an entry point has the hash that tells the variants of a kernel apart.
#[cfg(feature = "std")]
fn dir_name(kernel_name: &str) -> alloc::string::String {
    let name = match kernel_name.len() <= DIR_NAME_MAX_BYTES {
        true => kernel_name.into(),
        false => {
            let start =
                kernel_name.floor_char_boundary(DIR_NAME_MAX_BYTES - DIR_NAME_END_BYTES - 1);
            let end = kernel_name.ceil_char_boundary(kernel_name.len() - DIR_NAME_END_BYTES);
            alloc::format!("{}_{}", &kernel_name[..start], &kernel_name[end..])
        }
    };
    let options = sanitize_filename::Options {
        replacement: "_",
        ..Default::default()
    };
    sanitize_filename::sanitize_with_options(name, options)
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn disabled_dump_builds_no_contents() {
        KernelDump::default().write("never.txt", || -> &[u8] {
            panic!("contents must not be built")
        });
    }

    #[test]
    fn enabled_dump_writes_to_a_sanitized_kernel_dir() {
        let root = std::env::temp_dir().join(alloc::format!("cubecl-dump-{}", std::process::id()));
        let dump = KernelDump {
            dir: create_kernel_dir(&root, "matmul<f32>/tile"),
        };
        dump.write("module.cpp", || "kernel");

        let dir = root.join("matmul_f32__tile");
        assert_eq!(
            std::fs::read_to_string(dir.join("module.cpp")).unwrap(),
            "kernel"
        );
        let config = dump.pass_config();
        assert!(config.print_after_all);
        assert_eq!(config.ir_printing_dir, Some(dir));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_long_name_keeps_the_hash_that_tells_variants_apart() {
        let long = "m".repeat(229);
        let [first, second] = ["0000000a", "0000000b"]
            .map(|hash| dir_name(&alloc::format!("my_crate_{long}_my_kernel_f_f32_{hash}")));

        assert_ne!(first, second);
        assert!(first.starts_with("my_crate_mmm"), "{first}");
        assert!(first.ends_with("mmm_my_kernel_f_f32_0000000a"), "{first}");
        assert!(first.len() <= DIR_NAME_MAX_BYTES && second.len() <= DIR_NAME_MAX_BYTES);
        // It is cut between characters.
        assert!(dir_name(&"é".repeat(150)).len() <= DIR_NAME_MAX_BYTES);
    }
}
