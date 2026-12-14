use std::{env, ffi::OsString, path::Path, process::Command};

/// Names the LLVM install to build against: the directory that holds `bin/llvm-config`.
const LLVM_PREFIX: &str = "CUBECL_LLVM_PREFIX";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-env-changed=DOCS_RS");
    // docs.rs does not need native LLVM setup.
    // https://docs.rs/about/builds#detecting-docsrs
    if env::var_os("DOCS_RS").is_some() {
        return Ok(());
    }

    let llvm = Llvm::resolve()?;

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
            &llvm.prefix,
        ))?);

        // The LLVM headers have multiple warning under `cc`'s default `-Wall -Wextra`
        shim.warnings(false);
        shim.opt_level(3);
        shim.compile("cubecl_llvm_shim");
    }

    #[cfg(feature = "amdgpu")]
    {
        println!("cargo:rustc-link-lib=static=lldELF");
        println!("cargo:rustc-link-lib=static=lldCommon");
    }

    llvm.link()?;

    // JIT code keeps frame pointers when the host code does, so `perf --call-graph fp` can walk
    // through kernel frames.
    println!("cargo::rustc-check-cfg=cfg(cubecl_frame_pointers)");
    println!("cargo::rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    if forces_frame_pointers(&std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default()) {
        println!("cargo:rustc-cfg=cubecl_frame_pointers");
    }

    Ok(())
}

/// The LLVM installation the compiler links against.
struct Llvm {
    /// The install prefix: the directory that holds `bin/llvm-config`.
    prefix: OsString,
    /// How its libraries are linked.
    linking: Linking,
}

/// How an LLVM install's libraries are linked.
enum Linking {
    /// The bundled install, whose link line `tracel-llvm-bundler` emits.
    Bundled,
    /// An install with a shared `libLLVM`, linked from its own `llvm-config`.
    System,
}

impl Llvm {
    /// The LLVM named by [`LLVM_PREFIX`], else the `llvm-config` on `PATH` at the bundled
    /// LLVM's version, else the bundled LLVM.
    fn resolve() -> Result<Self, Box<dyn std::error::Error>> {
        println!("cargo::rerun-if-env-changed={LLVM_PREFIX}");
        if let Some(prefix) = env::var_os(LLVM_PREFIX) {
            return Self::named(prefix);
        }
        if let Some(detected) = Self::detected() {
            return Ok(detected);
        }
        Ok(Llvm {
            prefix: tracel_llvm_bundler::config::llvm_path()?.into_os_string(),
            linking: Linking::Bundled,
        })
    }

    /// The LLVM at `prefix`, linked the way its `llvm-config` describes it.
    ///
    /// # Errors
    /// When the install provides no shared library: a static install's component
    /// archives would be linked before the wrappers that reference them.
    fn named(prefix: OsString) -> Result<Self, Box<dyn std::error::Error>> {
        let shared = llvm_config(Some(&prefix), &["--shared-mode"])
            .is_some_and(|mode| mode == "shared")
            || llvm_config(Some(&prefix), &["--link-shared", "--libs"]).is_some();
        if !shared {
            return Err(failure(&format!(
                "{} has no shared LLVM; unset {LLVM_PREFIX} to use the bundled LLVM",
                Path::new(&prefix).display()
            ))
            .into());
        }
        Ok(Llvm {
            prefix,
            linking: Linking::System,
        })
    }

    /// The LLVM of the `llvm-config` on `PATH`, when its version matches the bundled LLVM's
    /// major.minor and it can give a shared link line.
    ///
    /// LLVM is ABI-compatible within a minor release, and `llvm-sys` checks the version it is
    /// built against. A `llvm-config` of another version is ignored: the bundled LLVM is the
    /// one this crate is known to work with. A static-only install is ignored too: its
    /// component archives would be linked before the wrappers that reference them.
    fn detected() -> Option<Self> {
        let version = llvm_config(None, &["--version"])?;
        let bundled = tracel_llvm_bundler::config::TRACEL_LLVM_VERSION;
        if major_minor(&version) != major_minor(bundled) {
            return None;
        }
        let prefix = OsString::from(llvm_config(None, &["--prefix"])?);
        // `--libs` reports an error for each library the install is missing.
        llvm_config(Some(&prefix), &["--link-shared", "--libs"])?;
        #[cfg(feature = "amdgpu")]
        {
            let libdir = llvm_config(Some(&prefix), &["--libdir"])?;
            if !Path::new(&libdir).join("liblldELF.a").exists() {
                return None;
            }
        }
        Some(Llvm {
            prefix,
            linking: Linking::System,
        })
    }

    /// Emits the link configuration for this LLVM.
    fn link(&self) -> Result<(), Box<dyn std::error::Error>> {
        match self.linking {
            Linking::Bundled => Ok(tracel_llvm_bundler::llvm_sys::link()?),
            Linking::System => self.link_system(),
        }
    }

    /// Links the shared library of the system install at `prefix`, and compiles the wrappers
    /// for the target initializers that `llvm-c/Target.h` defines as `static inline`.
    fn link_system(&self) -> Result<(), Box<dyn std::error::Error>> {
        let includedir = tracel_llvm_bundler::config::get_includedir(Some(&self.prefix))?;
        let wrapper_source = "src/shared/cpp_shims/target_wrappers.c";
        println!("cargo::rerun-if-changed={wrapper_source}");
        let mut wrappers = cc::Build::new();
        wrappers.file(wrapper_source);
        wrappers.include(includedir);
        wrappers.opt_level(3);
        // The link directives are emitted below, with the modifiers they need.
        wrappers.cargo_metadata(false);
        wrappers.compile("cubecl_llvm_target_wrappers");
        let out_dir = env::var_os("OUT_DIR").ok_or_else(|| failure("OUT_DIR is not set"))?;
        println!(
            "cargo:rustc-link-search=native={}",
            Path::new(&out_dir).display()
        );
        // The wrappers define symbols that another crate's rlib references, and the linker
        // scans the rlibs and their libraries in an order that puts this one before the
        // reference. `-bundle` keeps the library on the final link line, and
        // `+whole-archive` takes every wrapper object whether or not a reference has been
        // seen yet.
        println!("cargo:rustc-link-lib=static:+whole-archive,-bundle=cubecl_llvm_target_wrappers");

        let mode = "--link-shared";
        let libdir = llvm_config(Some(&self.prefix), &["--libdir"])
            .ok_or_else(|| failure("llvm-config did not report a library directory"))?;
        println!("cargo:rustc-link-search=native={libdir}");
        let _ = tracel_llvm_bundler::config::set_homebrew_library_path();

        let libs = llvm_config(Some(&self.prefix), &[mode, "--libs"])
            .ok_or_else(|| failure("llvm-config did not report the libraries to link"))?;
        for library in link_names(&libs) {
            println!("cargo:rustc-link-lib=dylib={library}");
        }

        let system_libs =
            llvm_config(Some(&self.prefix), &[mode, "--system-libs"]).unwrap_or_default();
        for library in link_names(&system_libs) {
            println!("cargo:rustc-link-lib=dylib={library}");
        }

        // LLVM is C++, so whatever it was built against has to come along.
        if let Some(libcpp) = tracel_llvm_bundler::config::get_system_libcpp() {
            println!("cargo:rustc-link-lib=dylib={libcpp}");
        }
        Ok(())
    }
}

fn failure(message: &str) -> std::io::Error {
    std::io::Error::other(message.to_string())
}

/// Runs `llvm-config` of `prefix` (or the one on `PATH` when `None`) with `arguments`.
fn llvm_config(prefix: Option<&OsString>, arguments: &[&str]) -> Option<String> {
    let llvm_config = if cfg!(target_os = "windows") {
        "llvm-config.exe"
    } else {
        "llvm-config"
    };
    let program = match prefix {
        Some(prefix) => Path::new(prefix).join("bin").join(llvm_config),
        None => llvm_config.into(),
    };
    let output = Command::new(program).args(arguments).output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout)
        .ok()
        .map(|out| out.trim().to_string())
}

/// The major and minor of a version such as `23.1.4`.
fn major_minor(version: &str) -> Option<(u32, u32)> {
    let mut parts = version.trim().split('.');
    Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
}

/// The library names in the `-l` flags of an `llvm-config` output.
fn link_names(flags: &str) -> impl Iterator<Item = String> + '_ {
    flags.split_whitespace().filter_map(|flag| {
        let name = flag.trim().trim_matches('"');
        let name = name.strip_prefix("-l").unwrap_or(name);
        if name.is_empty() || name.starts_with('-') {
            return None;
        }
        if name.contains('\\') || name.contains('/') || name.ends_with(".lib") {
            Path::new(name)
                .file_stem()
                .and_then(|stem| stem.to_str())
                .map(str::to_string)
        } else {
            Some(name.to_string())
        }
    })
}

include!("build/frame_pointers.rs");
