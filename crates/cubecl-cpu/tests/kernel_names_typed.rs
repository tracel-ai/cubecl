//! `compilation.kernel_names = "typed"`.

use cubecl_server::config::compilation::KernelNames;

mod kernel_names;

#[test]
fn variants_run_and_are_dumped_apart() {
    kernel_names::variants_run_and_are_dumped_apart(KernelNames::Typed);
}

#[test]
fn a_kernel_in_a_non_ascii_module_runs() {
    kernel_names::a_kernel_in_a_non_ascii_module_runs(KernelNames::Typed);
}

#[cfg(compilation_cache)]
#[test]
fn kernels_are_cached_apart_by_mode() {
    kernel_names::kernels_are_cached_apart_by_mode(KernelNames::Typed);
}
