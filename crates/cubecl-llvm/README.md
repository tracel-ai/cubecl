# LLVM Compiler

Pliron-based LLVM compiler for CubeCL. It takes a `KernelDefinition`, runs it
through the lowering and optimization passes down to the LLVM dialect, and
converts that to LLVM IR. Where it goes from there is the target it was built
for:

| Target               | Produces                                                        |
| -------------------- | --------------------------------------------------------------- |
| `LlvmTarget::Cpu`    | a `PlironEngine`, JIT-compiled with ORC/LLJIT                    |
| `LlvmTarget::AmdGpu` | an `AmdGpuModule`, a linked code object for `hipModuleLoadData`  |
| `LlvmTarget::Nvptx`  | an `NvptxModule`, PTX text for `cuModuleLoadData`                |

Each one arrives as a `PlironArtifact`, which a runtime calls into.

LLVM is vendored through `tracel-llvm-bundler` by this crate's `build.rs`, so
there is no system LLVM to install.

The build links a system LLVM instead when `CUBECL_LLVM_PREFIX` names one
(the directory holding `bin/llvm-config`), or when the `llvm-config` on `PATH`
points at a shared install of the bundled LLVM's major.minor version, the one
`llvm-sys` accepts. The install is linked the way its `llvm-config` reports it.
Without `CUBECL_LLVM_PREFIX`, a `llvm-config` of another version, or a
static-only one, is ignored, and the bundled LLVM is the fallback.

## Layout

| Module             | What it does                                                                  |
| ------------------ | ----------------------------------------------------------------------------- |
| `shared`           | `PlironCompiler`, the `Compiler` impl and the pass pipeline                   |
| `shared::to_llvm`  | Lowering of each CubeCL operation to the LLVM dialect                         |
| `shared::polyfill` | Operations with no direct LLVM equivalent: math, complex, `sync_cube`         |
| `shared::metadata` | The entry-point ABI: the metadata table and the target's argument layout      |
| `cpu`              | The CPU target: grid emulation, the pointer-table ABI, shared memory          |
| `cpu::jit`         | LLVM IR conversion, the `default<O3>` pipeline and LLJIT                      |
| `amdgpu`           | The AMDGPU target: hardware builtins, plane, matrix, LDS, the kernarg ABI     |
| `amdgpu::codegen`  | LLVM IR to an AMD code object, through the AMDGPU backend and LLD             |
| `nvptx`            | The NVPTX target: special registers, `shfl.sync`, `wmma`/`mma.sync`, libdevice |
| `nvptx::codegen`   | LLVM IR to PTX, at the PTX version the installed driver loads                 |
| `shared::llvm_module` | The LLVM module and target machine every target parses, optimizes and emits with |
| `shared::lowered_features` | `restrict_features`: a device's features narrowed to what its GPU target lowers |
| `shared::builtins` | The launch values each target reads, and every builtin derived from them       |
| `shared::loop_hints` | What the lowering asks LLVM for on a loop its cost model would decide differently |

The GPU targets reach parts of LLVM that have no C API: the bitcode linker's
`--only-needed` mode and the command-line option registry (`shared/cpp_shims/`), and for
AMDGPU also LLD's ELF driver and the `printf` emitter (`amdgpu/cpp_shims/`). `build.rs`
compiles them alongside the crate.

## Debugging the compiler

When a kernel miscompiles or you are modifying the lowering passes, set
`CUBECL_DEBUG_PLIRON` to a directory to dump every intermediate representation
the compiler goes through. Each kernel writes a subfolder named after itself:

```bash
CUBECL_DEBUG_PLIRON=./debug cargo test -p cubecl-cpu
```

Use any binary, test, or example that launches a kernel. Per kernel you get:

| File                    | What it is                                | Target |
| ----------------------- | ----------------------------------------- | ------ |
| `N-after-<pass>.plir`   | Pliron IR after each pass, in order       | both   |
| `llvm.ll`               | LLVM IR straight out of the conversion    | CPU    |
| `llvm.opt.ll`           | LLVM IR after the `default<O3>` pipeline  | CPU    |
| `amdgpu.ll`             | LLVM IR stamped for the HSA target        | AMDGPU |
| `amdgpu.s`              | AMDGPU assembly, HSA metadata included    | AMDGPU |
| `nvptx.ll`              | LLVM IR stamped for the PTX target        | NVPTX  |
| `nvptx.ptx`             | The PTX handed to the driver              | NVPTX  |

Diffing `N-after-<pass>.plir` against `N+1-after-<next>.plir` is usually the
fastest way to find the pass that broke a kernel. If both the `.plir` and the
LLVM IR look right, the bug is in LLVM. On AMDGPU, `amdgpu.s` is the last stop
before the hardware: it carries the `amdhsa.kernels` metadata the loader reads,
so a launch the driver rejects usually disagrees with something there.

### Checking a lowering without a device

`amdgpu/offline_tests.rs` and `nvptx/offline_tests.rs` compile real `#[cube]` kernels
(`shared/offline_kernels.rs`) through the whole pipeline and assert on the assembly, so a
lowering change can be checked on the instructions it produces on a machine with neither GPU:

```bash
cargo test -p cubecl-llvm --features nvptx,amdgpu
```

### Timing the passes

Set `CUBECL_TIME_PASSES=1` to log how long each pass takes, at the `info` level.

The dumps and the timing need no rebuild. The `pliron-dump` feature has no effect and is kept only
for compatibility.
