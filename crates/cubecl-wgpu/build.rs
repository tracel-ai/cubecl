use cfg_aliases::cfg_aliases;
use std::env;

fn main() {
    // Setup cfg aliases
    cfg_aliases! {
        apple_silicon: { all(target_os = "macos", target_arch = "aarch64") },
        // Renderdoc adds a compile time error on MacOS and iOS
        renderdoc: { all(feature = "renderdoc", not(any(target_os = "macos", target_os = "ios"))) },
        // wgpu's Vulkan backend, whose memory budget `memory_available` reads: everywhere but
        // the web and Apple, and on Apple through MoltenVK when `spirv` asks for it.
        vulkan_memory: { any(feature = "spirv", all(not(target_family = "wasm"), not(target_vendor = "apple"))) }
    }

    println!("cargo:rerun-if-env-changed=CUBECL_VULKAN_VALIDATE");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_STD");

    if env::var("CUBECL_VULKAN_VALIDATE").is_ok() {
        println!("cargo:rustc-cfg=feature=\"vulkan-validate\"");
    }

    if env::var("CUBECL_ENABLE_RENDERDOC").is_ok() {
        println!("cargo:rustc-cfg=feature=\"renderdoc\"");
    }

    // Check if we are on macOS
    // Errors out on MacOS when the "spirv" feature is enabled and the Vulkan SDK is not installed.
    // To install Vulkan SDK visit https://vulkan.lunarg.com/sdk/home#mac
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_SPIRV");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_OS");

    let is_macos = env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos");
    if is_macos {
        println!("cargo:rustc-cfg=feature=\"vulkan-portability\"");
    }
    let spirv_feature_enabled = env::var("CARGO_FEATURE_SPIRV").is_ok();
    let vulkan_sdk_installed = env::var("VULKAN_SDK").is_ok();
    if is_macos && spirv_feature_enabled && !vulkan_sdk_installed {
        let msg = "The Vulkan SDK is required on macOS when the 'spirv' feature is enabled. Install the Vulkan SDK and make sure the VULKAN_SDK environment variable is set. Visit https://vulkan.lunarg.com/sdk/home#mac to learn how to install it.";
        println!("cargo:warning={msg}");
        panic!("{msg}");
    }
}
