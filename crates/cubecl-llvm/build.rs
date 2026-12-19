fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-env-changed=DOCS_RS");
    // docs.rs does not need native LLVM setup.
    // https://docs.rs/about/builds#detecting-docsrs
    if std::env::var_os("DOCS_RS").is_some() {
        return Ok(());
    }
    println!("cargo::rerun-if-env-changed=LLVM_SYS_231_PREFIX");

    // The install llvm-sys resolves and links. cubecl-llvm emits no link
    // directives of its own: rustc bundles `static` native libraries into the
    // rlib of the crate whose build script emitted them, which put the LLVM
    // archives before the crates (pliron-llvm, llvm-sys) that reference their
    // symbols, and the linker never scans an archive twice. llvm-sys sits
    // deepest in the graph, so its rlib is scanned last and everything
    // resolves there.
    let prefix = llvm_prefix()?;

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
        let mut shim = cc::Build::new();
        shim.cpp(true);
        for file in &shims {
            println!("cargo::rerun-if-changed={file}");
            shim.file(file);
        }

        shim.flags(tracel_llvm_bundler::config::get_cxxflags_args(Some(
            &prefix,
        ))?);

        // The LLVM headers have multiple warning under `cc`'s default `-Wall -Wextra`
        shim.warnings(false);
        shim.opt_level(3);
        shim.compile("cubecl_llvm_shim");
    }

    #[cfg(feature = "amdgpu")]
    {
        // lld ships in the LLVM install's lib directory; llvm-sys only links
        // the libraries its own llvm-config reports for LLVM itself.
        let libdir = tracel_llvm_bundler::config::get_libdir(Some(&prefix))?;
        println!("cargo:rustc-link-search=native={libdir}");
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

/// The LLVM install prefix llvm-sys will resolve, in its own order:
/// `LLVM_SYS_231_PREFIX` (the variable llvm-sys 231 reads), else the
/// `llvm-config` on `PATH`, else the bundled toolchain. In the last case
/// llvm-sys cannot find an LLVM on its own, so warn with the exact fix; the
/// C++ shims are compiled against the bundled headers meanwhile.
fn llvm_prefix() -> Result<std::ffi::OsString, Box<dyn std::error::Error>> {
    if let Some(prefix) = std::env::var_os("LLVM_SYS_231_PREFIX") {
        return Ok(prefix);
    }
    let llvm_config = if cfg!(target_os = "windows") {
        "llvm-config.exe"
    } else {
        "llvm-config"
    };
    if let Some(prefix) = std::process::Command::new(llvm_config)
        .arg("--prefix")
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
    {
        return Ok(std::ffi::OsString::from(prefix.trim()));
    }
    let bundled = tracel_llvm_bundler::config::llvm_path()?.into_os_string();
    println!(
        "cargo:warning=llvm-sys links LLVM itself and found none: set LLVM_SYS_231_PREFIX={} or put its bin/ on PATH",
        std::path::Path::new(&bundled).display()
    );
    Ok(bundled)
}

include!("build/frame_pointers.rs");
