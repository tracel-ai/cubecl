# Configuration

CubeCL provides a flexible and powerful configuration system to control logging, autotuning and
compilation behaviors.

## Overview

By default, CubeCL loads its configuration from a TOML file (`cubecl.toml` or `CubeCL.toml`) located
in your current directory or any parent directory. If no configuration file is found, CubeCL falls
back to sensible defaults.

You can also override configuration options using environment variables, which is useful for CI,
debugging, or deployment scenarios.

## Configuration File Structure

A typical `cubecl.toml` file might look like this:

```toml
[autotune]
level = "balanced"
logger = { level = "minimal", stdout = true }

[compilation]
logger = { level = "basic", file = "cubecl.log", append = true }
```

Each section configures a different aspect of CubeCL:

- **autotune**: Configures the autotuning system, which benchmarks and selects optimal kernel
  parameters.
- **compilation**: Manages kernel compilation logging and cache.

## Configuration Options

### Autotune

The `[autotune]` section configures how aggressively CubeCL autotunes kernels and where it stores
autotune results.

**Autotune Levels:**

- `minimal`: Fastest, least thorough.
- `balanced`: Good trade-off (default).
- `extensive`: More thorough.
- `full`: Most thorough, slowest.

**Log Levels:**

- `disabled`, `minimal`, `full`

**Example:**

```toml
[autotune]
level = "balanced"
logger = { level = "minimal", stdout = true }
```

**Cache Location (if enabled):**

- `local`: Current directory
- `target`: Project's `target` directory (default)
- `global`: System config directory
- `file`: Custom path

### Compilation

The `[compilation]` section manages logging and caching for kernel compilation.

**Persistent compilation cache** (`cache`, off by default). Set `cache = true` to reuse
compiled artifacts across runs on supported native backends. Enable the `persistence`
feature on `cubecl` when building your application. If the server lacks persistence,
it warns once when a backend first tries to open the requested store. Compiled kernels
remain cached in memory for the current run.

**Log Levels:**

- `disabled`: No logs.
- `basic`: Logs when kernels are compiled.
- `full`: Logs full details, including source code.

**f16 evaluation** (`f16_evaluation`, CPU runtime only): how far an f16 intermediate is carried in
f32 before it is rounded back. Unset, it is `per-operation` on a host with f16 arithmetic of its
own and `chain` elsewhere.

- `per-operation`: round after every operation, as a GPU does.
- `chain`: round where a value is stored or read by anything but arithmetic.
- `accumulators`: also hold a private f16 variable in f32 where that removes converts.

**Compiler dumps** (`dump_dir`): a directory where each compiled kernel gets a subdirectory with
its IR after every compiler pass and its final source (C++, SPIR-V, LLVM IR, PTX or assembly).
Use it to see what the compiler did to a kernel. Unset, nothing is written.

**Kernel names** (`kernel_names`): how a `#[cube(launch)]` kernel names its entry point, the
symbol a profiler shows. Each name starts with the kernel's module path. For `fn my_kernel<F:
Float>` in module `my_crate::ops`, launched with `f32`: `full` (default) gives
`my_crate_ops_my_kernel_f_f32_1a2b3c4d`, `typed` gives `my_crate_ops_my_kernel_f_f32` and `plain`
gives `my_crate_ops_my_kernel`. A character beyond ASCII becomes `_u`, its code point in hex and
`_`, so module `café` gives `caf_ue9_`. Dumps keep the `full` name, and each mode caches compiled
kernels apart.

**Debug info** (`debug_info`): the most source-level debug data a kernel may carry. Kernels carry
line tables when the cargo profile sets `debug` (`dev` does by default), and full debug data when
`#[cube(debug_symbols)]` is set. This key can only lower that level, for example to measure
compilation time without debug data.

- `none`: no debug data.
- `line-tables`: source lines, with each inlined `#[cube]` function as its own frame.
- `full`: line tables and the embedded source text.

**SPIR-V debug format** (`spirv_debug_format`, Vulkan only): the format of the debug data in a
SPIR-V kernel. A kernel without debug data ignores it.

- `auto` (default): `non-semantic` when the device supports it, else `op-line`.
- `op-line`: core `OpLine`. It gives the line of the innermost `#[cube]` function only.
- `non-semantic`: `NonSemantic.Shader.DebugInfo.100`. Each inlined `#[cube]` function is a
  separate frame. A device without support gets `op-line`.

**Source cache** (`source_cache`): a directory for the source files of kernels with `full` debug
data. When CubeCL does not find the source tree of a kernel, it writes the source text into this
directory, and the debug data points to it (see
[Profiling Kernels](./profiling.md#source-files)). Unset, nothing is written.

**Pass timing** (`time_passes`): log how long each compiler pass takes, at the `info` level. Use
it to find where kernel compilation time goes.

**Register spills** (`refuse_register_spills`, default `false`): a kernel whose compiled code
spills registers to scratch memory fails to compile with a register spill error, for every launch.
An autotune drops such a candidate, as it drops any candidate that fails to compile. A plain launch
of the kernel fails, so it stays off by default: a kernel with no candidate that fits its registers
would fail where it now runs slowly. HIP reports spills from the code object, and CUDA from the
assembler's log, both for their LLVM and C++ backends. wgpu, Metal and the CPU runtime report
none, so they never refuse a kernel. Autotune results measured with spills refused are stored
apart from the others, so turning the option on retunes rather than serving a winner that spills.

**Register spills in races** (`refuse_register_spills_in_races`, default `true`): the same
refusal, only for an autotune race's warmup of a candidate, the run that loads its kernels before
the race measures it. The kernel loads and is stored all the same, so it never compiles twice, and
every other launch of it, a plain launch or a measured sample, runs it with its spills. The race
places the refused candidate again by its priority lowered for the spill, an estimated slowdown of
5% for a few spilled values up to 15% at 128 bytes a unit and 15% more for each doubling past
that, then measures it: a candidate that fits is measured first, and a spilling one only where the
race still reaches it. A race whose every candidate spills measures them all and keeps the fastest
like any winner. This option does not store its autotune results apart.

**Example:**

```toml
[compilation]
logger = { level = "basic", file = "cubecl.log", append = true }
f16_evaluation = "chain"
dump_dir = "target/cubecl-dump"
time_passes = true
```

### Streaming

The `[streaming]` section manages logging and stream configurations.

**Log Levels:**

- `disabled`: No logs.
- `basic`: Basic streaming information is logged such as when streams are merged.
- `full`: Full streaming details are logged.

**Example:**

```toml
[streaming]
logger = { level = "basic", file = "cubecl.log", append = true }
max_stream_count = 4
```

### Memory

The `[memory]` section controls memory-related logging, the persistent-memory policy, and the CUDA allocator.

**Log Levels:**

- `disabled`: No logs.
- `basic`: Basic memory events, such as creating memory pages and manual cleanups.
- `full`: Detailed memory information.

**Persistent memory** (`persistent_memory`): controls the pool used for long-lived allocations
such as model weights.

- `enabled` (default): used only when explicitly requested (e.g.
  `Client::memory_persistent_allocation`).
- `size-match`: like `enabled`, and automatic allocations whose size matches an existing
  persistent bucket are served from the persistent pool too.
  A good fit for training, less so for inference.
- `disabled`: requests to switch to persistent allocation are ignored.
- `enforced`: every allocation is persistent. May cause out-of-memory errors when tensor sizes
  vary.

**Example:**

```toml
[memory]
logger = { level = "basic", stdout = true }
persistent_memory = "enabled"
```

The memory pools have no entry in the config file.
The memory management lays them out from the allocations it serves, see
[Memory pools](#memory-pools) below.
A leftover `pools` entry in `[memory]` is a load error.

### Transport

The `[transport]` section sets whether a runtime loads its transport between devices.

- `auto` (default): NCCL on CUDA or RCCL on HIP, where it is installed.
- `off`: none. Transfers between devices go through the host, and no collective group forms, so
  a caller such as Burn emulates its collectives. Use it to rule out or work around a fault in
  NCCL or RCCL.

**Example:**

```toml
[transport]
device = "off"
```

The `[transport.provider]` section sets how NCCL or RCCL sets up a communicator.

- `min_channels` (default `16`): the fewest channels a communicator runs a collective on. The
  provider may pick more; this only raises a low pick, as its topology search makes over PCI
  Express. `NCCL_MIN_CTAS` overrides it. Each channel holds its own buffers. Read by RCCL 2.17
  and later; NCCL does not read it yet.

**Example:**

```toml
[transport.provider]
min_channels = 1
```

## Environment Variable Overrides

CubeCL supports several environment variables to override configuration at runtime:

- `CUBECL_DEBUG_LOG`: Controls logging output.
  - `"stdout"`: Log to stdout.
  - `"stderr"`: Log to stderr.
  - `"1"`/`"true"`: Log to `/tmp/cubecl.log`.
  - `"0"`/`"false"`: Disable logging.
  - Any other value: Treated as a file path.
- `CUBECL_DEBUG_OPTION`: Sets log verbosity.
  - `"debug"`, `"debug-full"`: Full compilation and autotune logs.
- `CUBECL_AUTOTUNE_LEVEL`: Sets autotune level.
  - `"minimal"`/`"0"`
  - `"balanced"`/`"1"`
  - `"extensive"`/`"2"`
  - `"full"`/`"3"`
- `CUBECL_CPU_F16_EVAL`: Sets `compilation.f16_evaluation`.
  - `"per-operation"`, `"chain"`, `"accumulators"`
- `CUBECL_DEBUG_PLIRON`: Sets `compilation.dump_dir` to the given directory.
- `CUBECL_DEBUG_INFO`: Sets `compilation.debug_info`.
  - `"none"`, `"line-tables"`, `"full"`
- `CUBECL_SPIRV_DEBUG_FORMAT`: Sets `compilation.spirv_debug_format`.
  - `"auto"`, `"op-line"`, `"non-semantic"`
- `CUBECL_KERNEL_NAMES`: Sets `compilation.kernel_names`.
  - `"full"`, `"typed"`, `"plain"`
- `CUBECL_TIME_PASSES`: Sets `compilation.time_passes`.
  - `"1"`/`"true"`/`"on"`, `"0"`/`"false"`/`"off"`
- `CUBECL_REFUSE_REGISTER_SPILLS`: Sets `compilation.refuse_register_spills`.
  - `"1"`/`"true"`/`"on"`, `"0"`/`"false"`/`"off"`
- `CUBECL_REFUSE_REGISTER_SPILLS_IN_RACES`: Sets `compilation.refuse_register_spills_in_races`.
  - `"1"`/`"true"`/`"on"`, `"0"`/`"false"`/`"off"`
- `CUBECL_JIT_SYMBOLS`: The profiler symbol files of the `cpu` runtime (see
  [Profiling Kernels](./profiling.md)).
  - `"perf"`, `"perfmap"`, `"jitdump"`
- `CUBECL_SOURCE_ROOT`: The directory that the relative paths of the kernel source files start
  from (see [Profiling Kernels](./profiling.md#source-files)). CubeCL searches it first, then the
  working directory and its parents.
- `CUBECL_SOURCE_CACHE`: Sets `compilation.source_cache` to the given directory.
- `CUBECL_CUDA_DUMP_PTX`: The `cuda` runtime writes the PTX of each kernel it loads to the given
  directory, one `<entry point>.ptx` file per kernel. The file name ends with a hash of the
  kernel id, so each comptime variant of a kernel gets its own file.
- `CUBECL_ENVIRONMENT`: Sets `environment.name`, the environment to activate.
- `CUBECL_ENVIRONMENT_RECORDS`: Sets `environment.records.level`, how much the
  environment records of its own build.
  - `"off"`/`"0"`
  - `"basic"`/`"1"`
  - `"full"`/`"2"`: also each compiled kernel's IR and source.
- `CUBECL_DEVICE_TRANSPORT`: Sets `transport.device`.
  - `"auto"`, `"off"`

**Example (Linux/macOS):**

```sh
export CUBECL_DEBUG_LOG=stdout
export CUBECL_AUTOTUNE_LEVEL=full
```

## Programmatic Configuration

You can also set the global configuration from Rust code before CubeCL is initialized:

```rust
use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};

// Seed from `cubecl.toml` and `CUBECL_*` env vars, then override in code.
let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
config.autotune.level = cubecl::config::autotune::AutotuneLevel::Extensive;
CubeClRuntimeConfig::set(config);
```

> **Note:** You must call `CubeClRuntimeConfig::set` before any CubeCL operations, and only once
> per process.

Two sharp edges:

- `set` panics if the configuration was already loaded.
  It must run before any CubeCL call that touches a client, autotune, or logging.
- Seeding with `from_current_dir().override_from_env()` as above keeps `cubecl.toml` and
  `CUBECL_*` env vars in effect.
  Starting from `CubeClRuntimeConfig::default()` discards them.

## Memory pools

The pools of a runtime's main GPU memory lay themselves out.
Nothing is measured or tuned per workload.

- Small allocations share a sliced pool of their own.
- Everything else is carved from pages sized to the largest allocation served so far.
- When an allocation outgrows the pages, pages of the new size take over.
  The old ones are returned as they empty.
- When memory runs low, or too many page sizes pile up, what lives on the old pages is relocated
  onto the new ones so they can be returned sooner.
- `memory_cleanup` relocates first, then returns every page nothing uses.

A runtime can instead give every allocation its own page, in size buckets.
Choose it by setting `memory_config` to `MemoryConfiguration::ExclusivePages` in the runtime's
`RuntimeOptions`.
A build with the `exclusive-memory-only` feature, and every wasm target, always does this.

To see what the pools hold, ask the client for a report:

```rust
use cubecl::MemoryScope;

let report = client.memory_report(MemoryScope::Device);
println!("{}", report.usage());
for stream in &report.streams {
    for pool in &stream.pools.dynamic {
        println!("{:?}: {} pages", pool.kind, pool.pages);
    }
}
```

`MemoryScope::CurrentStream` limits the report to the stream the client issues on.

## Logging

CubeCL supports logging to multiple destinations simultaneously:

- File (with append/overwrite)
- Stdout
- Stderr
- Rust `log` crate (for integration with other logging frameworks)

You can configure these in the `logger` field for each section.

## Saving the Default Configuration

To generate a default configuration file:

```rust
use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};

CubeClRuntimeConfig::save_default("cubecl.toml").unwrap();
```

## Example: Full Configuration

```toml
[autotune]
level = "extensive"
logger = { level = "full", file = "autotune.log", append = false }

[compilation]
logger = { level = "full", file = "compile.log", append = true }
```
