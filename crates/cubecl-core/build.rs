fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    // Cargo sets `DEBUG` from the `debug` key of the profile this crate is built with, matching
    // `cubecl-runtime`'s `PROFILE_DEBUG_INFO`.
    println!("cargo::rustc-check-cfg=cfg(cubecl_debug_info)");
    if std::env::var("DEBUG").is_ok_and(|debug| debug == "true") {
        println!("cargo:rustc-cfg=cubecl_debug_info");
    }
}
