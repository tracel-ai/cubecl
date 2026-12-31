fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-env-changed=DOCS_RS");
    // docs.rs does not need native LLVM setup.
    // https://docs.rs/about/builds#detecting-docsrs
    if std::env::var_os("DOCS_RS").is_some() {
        return Ok(());
    }
    println!("cargo::rerun-if-env-changed=LLVM_SYS_231_PREFIX");

    // C++ shims for the LLVM APIs that the C API does not bind, and the features that need them.
    let shims: Vec<&str> = [
        (
            cfg!(any(feature = "amdgpu", feature = "nvptx")),
            &[
                "src/shared/cpp_shims/bitcode.cpp",
                "src/shared/cpp_shims/options.cpp",
            ][..],
        ),
        (
            cfg!(feature = "amdgpu"),
            &[
                "src/amdgpu/cpp_shims/lld.cpp",
                "src/amdgpu/cpp_shims/printf.cpp",
            ],
        ),
        (
            cfg!(feature = "jitdump"),
            &["src/cpu/cpp_shims/perf_support.cpp"],
        ),
    ]
    .into_iter()
    .filter(|(enabled, _)| *enabled)
    .flat_map(|(_, files)| files.iter().copied())
    .collect();

    if !shims.is_empty() {
        let llvm = Llvm::resolve()?;
        let mut shim = cc::Build::new();
        shim.cpp(true);
        for file in &shims {
            println!("cargo::rerun-if-changed={file}");
            shim.file(file);
        }

        shim.flags(llvm.cxxflags()?);

        // The LLVM headers have multiple warning under `cc`'s default `-Wall -Wextra`
        shim.warnings(false);
        shim.opt_level(3);
        shim.compile("cubecl_llvm_shim");
    }

    #[cfg(feature = "amdgpu")]
    {
        // lld ships in the LLVM install's lib directory; llvm-sys only links
        // the libraries its own llvm-config reports for LLVM itself.
        let libdir = std::env::var_os("DEP_LLVM_23_LIBDIR").ok_or_else(no_llvm)?;
        println!(
            "cargo:rustc-link-search=native={}",
            std::path::Path::new(&libdir).display()
        );
        println!("cargo:rustc-link-lib=static=lldELF");
        println!("cargo:rustc-link-lib=static=lldCommon");
    }

    // JIT code keeps frame pointers when the host code does, so `perf --call-graph fp` can walk
    // through kernel frames.
    println!("cargo::rustc-check-cfg=cfg(cubecl_frame_pointers)");
    println!("cargo::rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    if forces_frame_pointers(&std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default()) {
        println!("cargo:rustc-cfg=cubecl_frame_pointers");
    }

    Ok(())
}

/// The LLVM install llvm-sys resolved and linked, as exported by its build
/// script to direct dependents through `links = "llvm-23"` metadata.
///
/// cubecl-llvm emits no link directives of its own: rustc bundles `static`
/// native libraries into the rlib of the crate whose build script emitted
/// them, which put the LLVM archives before the crates (pliron-llvm, llvm-sys)
/// that reference their symbols, and the linker never scans an archive twice.
/// llvm-sys sits deepest in the graph, so its rlib is scanned last and
/// everything resolves there. Compiling the shims against the install llvm-sys
/// exports keeps headers and linked libraries consistent by construction.
struct Llvm {
    /// The `llvm-config` binary llvm-sys resolved.
    config: std::ffi::OsString,
}

impl Llvm {
    fn resolve() -> Result<Self, Box<dyn std::error::Error>> {
        // Emitted on llvm-sys's linking path only: when it resolved no LLVM,
        // its own compile_error fires and this message carries the exact fix.
        let config = std::env::var_os("DEP_LLVM_23_CONFIG_PATH").ok_or_else(no_llvm)?;
        Ok(Self { config })
    }

    /// The C++ flags of the install, as individual compiler arguments.
    fn cxxflags(&self) -> Result<Vec<std::ffi::OsString>, Box<dyn std::error::Error>> {
        let includedir = self.query("--includedir")?;
        let flags = self.query("--cxxflags")?;
        Ok(split_flags(&flags, &includedir))
    }

    fn query(&self, arg: &str) -> Result<String, Box<dyn std::error::Error>> {
        let output = std::process::Command::new(&self.config).arg(arg).output()?;
        if !output.status.success() {
            return Err(std::io::Error::other(format!(
                "`{} {arg}` exited with {}: {}",
                std::path::Path::new(&self.config).display(),
                output.status,
                String::from_utf8_lossy(&output.stderr),
            ))
            .into());
        }
        Ok(String::from_utf8(output.stdout)?.trim().to_string())
    }
}

/// The error carried when llvm-sys resolved no LLVM install.
fn no_llvm() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::NotFound,
        "llvm-sys resolved no LLVM install: set LLVM_SYS_231_PREFIX to an LLVM 23.1 \
         prefix, or put its bin/ on PATH",
    )
}

/// Splits a raw `llvm-config --cxxflags` output into individual compiler
/// arguments, keeping `-I<includedir>` a single argument even when the path
/// contains spaces.
fn split_flags(flags: &str, includedir: &str) -> Vec<std::ffi::OsString> {
    let include_flag = format!("-I{includedir}");
    let mut args = vec![std::ffi::OsString::from(&include_flag)];
    args.extend(
        flags
            .replace(&include_flag, " ")
            .split_whitespace()
            .map(std::ffi::OsString::from),
    );
    args
}

include!("build/frame_pointers.rs");
