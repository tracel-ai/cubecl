use cubecl::prelude::*;
use cubecl_core as cubecl;

#[derive(CubeType)]
#[cube(runtime_variants)]
#[repr(i32)]
enum WithPayload {
    Empty,
    Value(f32),
}

fn main() {}
