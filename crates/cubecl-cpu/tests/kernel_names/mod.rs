//! What each `kernel_names_*` binary checks, in the mode it configures. The mode is read once per
//! process, so each mode has a binary of its own.

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_cpu::CpuRuntime;
use cubecl_server::config::compilation::{CompilationConfig, KernelNames};
use cubecl_server::config::{CubeClRuntimeConfig, RuntimeConfig};
use cubecl_server::id::entrypoint_base;
use cubecl_server::runtime::Runtime;
use std::path::{Path, PathBuf};
use std::sync::Once;

#[cube(launch)]
pub fn my_kernel<F: Float>(output: &mut [F], #[comptime] value: u32) {
    if UNIT_POS == 0 {
        output[0] = F::new(comptime!(value as f64));
    }
}

/// Rust identifiers may hold characters no backend takes in a symbol.
mod café {
    use super::*;

    #[cube(launch)]
    pub fn my_kernel<F: Float>(output: &mut [F]) {
        if UNIT_POS == 0 {
            output[0] = F::new(1.0);
        }
    }
}

/// Launched by the cache test alone, so its dumps don't add to the ones the variants test counts.
#[cfg(compilation_cache)]
#[cube(launch)]
pub fn my_cached_kernel<F: Float>(output: &mut [F], #[comptime] value: u32) {
    if UNIT_POS == 0 {
        output[0] = F::new(comptime!(value as f64));
    }
}

fn scratch(names: KernelNames) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("kernel_names")
        .join(names.as_str())
}

/// Has this process name entry points as `names` does, and dump and cache every kernel it compiles.
fn configure(names: KernelNames) {
    static CONFIG: Once = Once::new();
    CONFIG.call_once(|| {
        let scratch = scratch(names);
        let _ = std::fs::remove_dir_all(&scratch);
        CubeClRuntimeConfig::set(CubeClRuntimeConfig {
            compilation: CompilationConfig {
                kernel_names: names,
                dump_dir: Some(scratch.join("dumps")),
                cache: true,
                ..Default::default()
            },
            ..Default::default()
        });
        cubecl_environment::environment::set_root(scratch.join("environment"));
    });
}

/// The entry point base of `kernel`, defined in this module: the module path and its name.
fn base(kernel: &str) -> String {
    format!("{}_{kernel}", entrypoint_base(module_path!()))
}

/// Whether `name` is the entry point `names` gives a kernel based `plain`, or `typed` with its
/// type suffixes. The full name ends with an eight-digit hash.
fn is_named(names: KernelNames, name: &str, plain: &str, typed: &str) -> bool {
    match names {
        KernelNames::Full => name
            .strip_prefix(typed)
            .and_then(|rest| rest.strip_prefix('_'))
            .is_some_and(|hash| hash.len() == 8 && hash.chars().all(|c| c.is_ascii_hexdigit())),
        KernelNames::Typed => name == typed,
        KernelNames::Plain => name == plain,
    }
}

/// Two variants that differ in a comptime argument each run their own code, and each has a dump
/// of its own, filed under its full name, that defines the entry point the mode names.
pub fn variants_run_and_are_dumped_apart(names: KernelNames) {
    configure(names);
    let client = CpuRuntime::client(&Default::default());
    for value in [1, 2] {
        let handle = client.create_from_slice(f32::as_bytes(&[0.0]));
        my_kernel::launch::<f32>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            unsafe { BufferArg::from_raw_parts(handle.clone(), 1) },
            value,
        );
        assert_eq!(
            f32::from_bytes(&client.read_one_unchecked(handle))[0],
            value as f32
        );
    }

    let (plain, typed) = (base("my_kernel"), base("my_kernel_f_f32"));
    let dumps = scratch(names).join("dumps");
    let dirs: Vec<String> = std::fs::read_dir(&dumps)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|dir| dir.starts_with(&plain))
        .collect();
    assert_eq!(dirs.len(), 2, "one dump per variant: {dirs:?}");
    for dir in &dirs {
        assert!(is_named(KernelNames::Full, dir, &plain, &typed), "{dir}");
        let entry = match names {
            KernelNames::Full => dir,
            KernelNames::Typed => &typed,
            KernelNames::Plain => &plain,
        };
        let ir = std::fs::read_to_string(dumps.join(dir).join("llvm.ll")).unwrap();
        assert!(
            ir.contains(&format!("@{entry}(")),
            "{dir} defines no `{entry}`"
        );
    }
}

/// A kernel in a module named with characters beyond ASCII runs.
pub fn a_kernel_in_a_non_ascii_module_runs(names: KernelNames) {
    configure(names);
    let client = CpuRuntime::client(&Default::default());
    let handle = client.create_from_slice(f32::as_bytes(&[0.0]));
    café::my_kernel::launch::<f32>(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(handle.clone(), 1) },
    );
    assert_eq!(f32::from_bytes(&client.read_one_unchecked(handle))[0], 1.0);
}

/// A compiled kernel is stored, with the entry point name the mode gives it, in the namespace of
/// the mode alone.
#[cfg(compilation_cache)]
pub fn kernels_are_cached_apart_by_mode(names: KernelNames) {
    use cubecl_common::device::DeviceId;
    use cubecl_cpu::compute::{cache::CpuCacheEntry, server::CpuServer};
    use cubecl_environment::persistence::{CacheOption, Namespace, Store, StoreOptions};
    use cubecl_server::compiler::{ArtifactRoot, KernelCacheKey};

    configure(names);
    let client = Client::load::<CpuServer>(DeviceId::new(0, 30));
    let handle = client.create_from_slice(f32::as_bytes(&[0.0]));
    my_cached_kernel::launch::<f32>(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(handle.clone(), 1) },
        3,
    );
    assert_eq!(f32::from_bytes(&client.read_one_unchecked(handle))[0], 3.0);
    let fingerprint = client.properties().identity.fingerprint.clone();
    drop(client);

    let stored = |names: KernelNames| {
        let namespace = Namespace::scoped(
            ArtifactRoot::Cpu.as_str(),
            names.tag_namespace(&fingerprint),
        );
        let mut store: Store<KernelCacheKey, CpuCacheEntry> = Store::new(
            StoreOptions::new()
                .storage(namespace)
                .cache(CacheOption::Lazy),
        );
        let mut found = Vec::new();
        store.scan(|_, entry| found.push(entry.entrypoint_name.clone()));
        found
    };

    let (plain, typed) = (base("my_cached_kernel"), base("my_cached_kernel_f_f32"));
    let own: Vec<String> = stored(names)
        .into_iter()
        .filter(|name| name.starts_with(&plain))
        .collect();
    assert!(!own.is_empty(), "nothing stored for {names:?}");
    for name in &own {
        let named = is_named(names, name, &plain, &typed);
        assert!(named, "{name} stored for {names:?}");
    }
    for other in [KernelNames::Full, KernelNames::Typed, KernelNames::Plain] {
        if other != names {
            let found = stored(other);
            assert!(found.is_empty(), "{names:?} stored {found:?} for {other:?}");
        }
    }
}
