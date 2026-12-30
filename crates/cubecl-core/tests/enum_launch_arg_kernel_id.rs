use cubecl::prelude::*;
use cubecl_core as cubecl;

#[derive(CubeLaunch, CubeType)]
pub enum Alike {
    Unit,
    OtherUnit,
    Tuple(u32),
    OtherTuple(u32),
    Named { x: u32 },
    OtherNamed { x: u32 },
}

fn every_variant() -> [AlikeCompilationArg; 6] {
    [
        AlikeCompilationArg::Unit,
        AlikeCompilationArg::OtherUnit,
        AlikeCompilationArg::Tuple(()),
        AlikeCompilationArg::OtherTuple(()),
        AlikeCompilationArg::Named { x: () },
        AlikeCompilationArg::OtherNamed { x: () },
    ]
}

fn kernel_id(arg: AlikeCompilationArg) -> KernelId {
    KernelId::new::<Alike>().with_info(arg)
}

#[test]
fn variants_with_alike_fields_have_distinct_stable_hashes() {
    let ids = every_variant().map(kernel_id);

    for (position, id) in ids.iter().enumerate() {
        for other in &ids[position + 1..] {
            assert_ne!(id.stable_hash(), other.stable_hash(), "{id:?} {other:?}");
        }
    }
}

#[test]
fn equal_enum_arguments_have_one_stable_hash() {
    let first = every_variant().map(kernel_id);
    let second = every_variant().map(kernel_id);

    for (first, second) in first.iter().zip(&second) {
        assert_eq!(first.stable_hash(), second.stable_hash(), "{first:?}");
    }
}
