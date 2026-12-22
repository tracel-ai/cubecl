# Installation

Installing CubeCL is straightforward. It’s available as a Rust crate, and you can add it to your
project by updating your Cargo.toml:

```toml
[dependencies]
cubecl = {
    version = "0.11.0",  # Replace with the latest version from crates.io
    features = ["wgpu"]  # The runtimes to link (e.g., wgpu, cuda, hip)
}
```

The features pick the runtimes your binary links. A kernel library turns none of them on and
compiles against no runtime at all.

`Device::default()` then picks the most capable of them that this machine can actually run, so a
binary built with both `cuda` and `wgpu` still works on a machine with no NVIDIA card.

The more challenging aspect is ensuring that you have the necessary drivers to run the selected
runtime.

CubeCL supports multiple GPU and CPU runtimes, each requiring specific drivers or frameworks. Enable
the appropriate feature flag on `cubecl` in Cargo.toml and ensure the corresponding drivers are
installed.

| Platform | Device Type | Runtime  | Supported OS                | Requirements                                            | Installation/Notes                                                                                       | Feature Flag |
| -------- | ----------- | -------- | --------------------------- | ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- | ------------ |
| WebGPU   | GPU         | wgpu     | Linux, Windows, macOS, wasm | Vulkan drivers (typically pre-installed on modern OSes) | On linux install the vulkan driver.                                                                      | wgpu         |
| CUDA     | GPU         | CUDA     | Linux, Windows              | NVIDIA CUDA drivers and toolkit                         | Download and install from the NVIDIA CUDA Downloads page. Verify installation with nvidia-smi.           | cuda         |
| ROCm     | GPU         | HIP      | Linux, Windows              | AMD ROCm framework                                      | Linux: Follow the ROCm Linux Quick Start. Windows: See the ROCm Windows Installation Guide.              | hip          |
| Metal    | GPU         | wgpu     | macOS                       | Apple device with Metal support (macOS 10.13 or later)  | No additional drivers needed; Metal is built into macOS.                                                 | wgpu-msl     |
| Vulkan   | GPU         | wgpu     | Linux, Windows              | Vulkan drivers                                          | On linux install via package manager, on windows it is typically included with GPU drivers (NVIDIA/AMD). | wgpu-spirv   |
| LLVM     | CPU         | Rust Std | LLVM supported targets      | LLVM 23.1                                          | Install LLVM 23.1 (the [tracel-llvm bundle](https://github.com/tracel-ai/tracel-llvm/releases) or a distro package); discovered via `llvm-config` on `PATH` or `LLVM_SYS_231_PREFIX`. | cpu          |
