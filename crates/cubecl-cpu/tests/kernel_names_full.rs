//! `compilation.kernel_names = "full"`.

use cubecl_server::config::compilation::KernelNames;

mod kernel_names;

#[test]
fn variants_run_and_are_dumped_apart() {
    kernel_names::variants_run_and_are_dumped_apart(KernelNames::Full);
}

#[cfg(compilation_cache)]
#[test]
fn kernels_are_cached_apart_by_mode() {
    kernel_names::kernels_are_cached_apart_by_mode(KernelNames::Full);
}
