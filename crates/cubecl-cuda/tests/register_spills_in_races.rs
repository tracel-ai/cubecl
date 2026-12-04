#![cfg(any(target_os = "linux", target_os = "windows"))]

//! With a spilling kernel refused to a race's first launch alone, a candidate raced after a
//! refused one is measured and picked. A binary of its own: the test sets the process's configuration.

type TestRuntime = cubecl_cuda::CudaRuntime;

cubecl_core::testgen_register_spills_in_races!();
