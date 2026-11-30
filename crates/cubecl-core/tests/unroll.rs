use cubecl_core::{
    ir::{
        AddressType, Scope,
        dialect::{
            general::{CastOp, CopyOp},
            memory::LoadOp,
            vector::{CompositeConstructOp, CompositeExtractOp},
        },
        interfaces::TypedExt,
        prelude::*,
        settings::{Dim3, ExecutionMode, KernelSettings},
        types::{
            VectorType,
            scalar::{Float4E2M1x2Type, Float16Type, Float32Type},
        },
    },
    post_processing::unroll::UnrollPass,
};
use pliron::{
    basic_block::BasicBlock, linked_list::ContainsLinkedList, operation::verify_operation,
};
use std::collections::HashMap;

fn cast_widths(ctx: &Context, entry: Ptr<BasicBlock>) -> Vec<(usize, usize)> {
    entry
        .deref(ctx)
        .iter(ctx)
        .filter_map(|op| op.as_op::<CastOp>(ctx))
        .map(|cast| {
            (
                cast.input(ctx).vector_size(ctx),
                cast.get_result(ctx).vector_size(ctx),
            )
        })
        .collect()
}

fn run_cast_pass(
    types: impl FnOnce(&Context) -> (TypeHandle, TypeHandle),
    add_consumer: bool,
) -> (Context, Ptr<BasicBlock>, Value) {
    run_cast_pass_with_max(types, add_consumer, 4)
}

fn run_cast_pass_with_max(
    types: impl FnOnce(&Context) -> (TypeHandle, TypeHandle),
    add_consumer: bool,
    max: usize,
) -> (Context, Ptr<BasicBlock>, Value) {
    run_cast_case(types, add_consumer, false, max)
}

fn run_cast_case(
    types: impl FnOnce(&Context) -> (TypeHandle, TypeHandle),
    add_consumer: bool,
    consume_lanes: bool,
    max: usize,
) -> (Context, Ptr<BasicBlock>, Value) {
    let scope = Scope::root(KernelSettings::new(
        Dim3::new_single(),
        ExecutionMode::Checked,
        AddressType::U32,
    ));
    let (input_ty, output_ty) = types(scope.ctx());
    let input_ptr = scope.create_local_mut(input_ty, None);
    let load = LoadOp::new(scope.ctx_mut(), input_ptr);
    let input = scope.register_with_result(&load);
    let cast = CastOp::new(scope.ctx_mut(), output_ty, input);
    let result = cast.get_result(scope.ctx());
    scope.register(&cast);
    if add_consumer {
        scope.register(&CopyOp::new(scope.ctx_mut(), result));
    }

    if consume_lanes {
        for index in 0..result.vector_size(scope.ctx()) {
            let lane = if result.is_vector(scope.ctx()) {
                let extract = CompositeExtractOp::new(scope.ctx_mut(), result, index);
                scope.register_with_result(&extract)
            } else {
                result
            };
            scope.register(&CopyOp::new(scope.ctx_mut(), lane));
        }
    }

    let func = scope.state().entry_func;
    let mut ctx = scope
        .into_context()
        .expect("the root scope owns its context");
    UnrollPass::new(max)
        .run(
            func.get_operation(),
            &mut ctx,
            &mut AnalysisManager::default(),
        )
        .expect("unroll pass should run");
    verify_operation(func.get_operation(), &ctx).expect("unrolled IR should verify");
    let entry = func.get_entry_block(&ctx);
    (ctx, entry, input)
}

/// Packed casts preserve logical element counts while changing physical lane counts.
#[test]
fn cast_from_e2m1x2_splits_packed_input_with_output() {
    let (ctx, entry, _) = run_cast_pass(
        |ctx| {
            let packed = Float4E2M1x2Type::get(ctx).to_handle();
            let f16 = Float16Type::get(ctx).to_handle();
            (
                VectorType::get(ctx, packed, 4).to_handle(),
                VectorType::get(ctx, f16, 8).to_handle(),
            )
        },
        false,
    );

    let casts = entry
        .deref(&ctx)
        .iter(&ctx)
        .filter_map(|op| op.as_op::<CastOp>(&ctx))
        .collect::<Vec<_>>();
    assert_eq!(casts.len(), 2, "vec8 output should become two vec4 casts");

    let first_input = casts[0].input(&ctx);
    let second_input = casts[1].input(&ctx);
    assert_eq!(first_input.vector_size(&ctx), 2);
    assert_eq!(second_input.vector_size(&ctx), 2);
    assert_ne!(
        first_input, second_input,
        "casts must use distinct input chunks"
    );
    assert_eq!(casts[0].get_result(&ctx).vector_size(&ctx), 4);
    assert_eq!(casts[1].get_result(&ctx).vector_size(&ctx), 4);
}

#[test]
fn cast_broadcasts_scalar_to_each_output_piece() {
    let (ctx, entry, input) = run_cast_pass(
        |ctx| {
            let f32 = Float32Type::get(ctx).to_handle();
            let f16 = Float16Type::get(ctx).to_handle();
            (f32, VectorType::get(ctx, f16, 8).to_handle())
        },
        false,
    );

    let casts = entry
        .deref(&ctx)
        .iter(&ctx)
        .filter_map(|op| op.as_op::<CastOp>(&ctx))
        .collect::<Vec<_>>();
    assert_eq!(casts.len(), 2);
    for cast in casts {
        assert_eq!(cast.input(&ctx), input);
        assert_eq!(cast.get_result(&ctx).vector_size(&ctx), 4);
    }
}

#[test]
fn cast_with_wide_input_reconstructs_fitting_packed_output() {
    let (ctx, entry, _) = run_cast_pass(
        |ctx| {
            let f16 = Float16Type::get(ctx).to_handle();
            let packed = Float4E2M1x2Type::get(ctx).to_handle();
            (
                VectorType::get(ctx, f16, 8).to_handle(),
                VectorType::get(ctx, packed, 4).to_handle(),
            )
        },
        true,
    );

    assert_eq!(cast_widths(&ctx, entry), vec![(4, 2), (4, 2)]);
    let consumer = entry
        .deref(&ctx)
        .iter(&ctx)
        .find_map(|op| op.as_op::<CopyOp>(&ctx))
        .expect("the cast should retain its consumer");
    let joined = consumer
        .value(&ctx)
        .defining_op()
        .unwrap()
        .as_op::<CompositeConstructOp>(&ctx)
        .expect("the fitting output should be reconstructed");
    assert_eq!(consumer.value(&ctx), joined.get_result(&ctx));
    assert_eq!(joined.get_result(&ctx).vector_size(&ctx), 4);
}

#[test]
fn non_power_of_two_limits_use_smaller_power_of_two_pieces() {
    for (width, max, piece, count) in [(8, 6, 4, 2), (12, 5, 4, 3), (8, 3, 2, 4), (16, 7, 4, 4)] {
        let (ctx, entry, _) = run_cast_pass_with_max(
            |ctx| {
                (
                    VectorType::get(ctx, Float32Type::get(ctx).to_handle(), width).to_handle(),
                    VectorType::get(ctx, Float16Type::get(ctx).to_handle(), width).to_handle(),
                )
            },
            false,
            max,
        );
        assert_eq!(cast_widths(&ctx, entry), vec![(piece, piece); count]);
        let loaded = entry
            .deref(&ctx)
            .iter(&ctx)
            .filter_map(|op| op.as_op::<LoadOp>(&ctx))
            .map(|load| load.get_result(&ctx).vector_size(&ctx))
            .collect::<Vec<_>>();
        assert_eq!(loaded, vec![piece; count]);
        assert_eq!(loaded.iter().sum::<usize>(), width);
    }
}

#[test]
fn non_dividing_widths_are_rejected_instead_of_dropping_lanes() {
    // Cover memory declarations and casts whose input fits the division but output does not.
    for (packed_in, packed_out, input, output, max, piece, bad_width) in [
        (false, false, 6, 6, 4, 4, 6),
        (false, false, 6, 6, 6, 4, 6),
        (false, false, 5, 5, 4, 4, 5),
        (false, true, 12, 6, 4, 4, 6),
    ] {
        let panic = std::panic::catch_unwind(|| {
            check_lane_order(packed_in, packed_out, input, output, max);
        })
        .expect_err("incompatible widths must be rejected");
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap();
        assert!(
            message.contains(&format!("{bad_width}-lane value into {piece}-lane pieces")),
            "{message}"
        );
    }
}

/// Regression for [#1503](https://github.com/tracel-ai/cubecl/issues/1503).
#[test]
fn equal_width_f32_to_f16_cast_unrolls() {
    let (ctx, entry, _) = run_cast_pass(
        |ctx| {
            (
                VectorType::get(ctx, Float32Type::get(ctx).to_handle(), 8).to_handle(),
                VectorType::get(ctx, Float16Type::get(ctx).to_handle(), 8).to_handle(),
            )
        },
        false,
    );
    assert_eq!(cast_widths(&ctx, entry), vec![(4, 4), (4, 4)]);
}

// Track logical lane identities through the generated casts and vector operations. Native cast
// arithmetic is unchanged; this checks that unrolling preserves every value and its position.
fn logical_lanes(ctx: &Context, value: Value, memo: &mut HashMap<Value, Vec<usize>>) -> Vec<usize> {
    if let Some(lanes) = memo.get(&value) {
        return lanes.clone();
    }
    let op = value.defining_op().expect("operation result");
    let lanes = if let Some(cast) = op.as_op::<CastOp>(ctx) {
        let input = logical_lanes(ctx, cast.input(ctx), memo);
        let count = value.vector_size(ctx) * value.packing_factor(ctx);
        if input.len() == 1 {
            vec![input[0]; count]
        } else {
            assert_eq!(input.len(), count, "cast must preserve logical lane count");
            input
        }
    } else if let Some(construct) = op.as_op::<CompositeConstructOp>(ctx) {
        construct
            .values(ctx)
            .into_iter()
            .flat_map(|value| logical_lanes(ctx, value, memo))
            .collect()
    } else if let Some(extract) = op.as_op::<CompositeExtractOp>(ctx) {
        let input = logical_lanes(ctx, extract.composite(ctx), memo);
        let pack = value.packing_factor(ctx);
        let start = extract.index(ctx).0 * pack;
        input[start..start + pack].to_vec()
    } else {
        panic!("unexpected operation in cast lane dataflow")
    };
    memo.insert(value, lanes.clone());
    lanes
}

fn check_lane_order(
    input_packed: bool,
    output_packed: bool,
    input_lanes: usize,
    output_lanes: usize,
    max: usize,
) {
    let (ctx, entry, _) = run_cast_case(
        |ctx| {
            let ty = |packed, lanes| {
                let scalar = if packed {
                    Float4E2M1x2Type::get(ctx).to_handle()
                } else {
                    Float16Type::get(ctx).to_handle()
                };
                if lanes == 1 {
                    scalar
                } else {
                    VectorType::get(ctx, scalar, lanes).to_handle()
                }
            };
            (
                ty(input_packed, input_lanes),
                ty(output_packed, output_lanes),
            )
        },
        false,
        true,
        max,
    );
    let mut memo = HashMap::new();
    let mut next = 0;
    let mut consumers = Vec::new();
    for op in entry.deref(&ctx).iter(&ctx) {
        for value in op.operands(&ctx).into_iter().chain(op.results(&ctx)) {
            assert!(
                value.vector_size(&ctx) <= max,
                "generated value exceeds maximum"
            );
        }
        if let Some(load) = op.as_op::<LoadOp>(&ctx) {
            let value = load.get_result(&ctx);
            let count = value.vector_size(&ctx) * value.packing_factor(&ctx);
            memo.insert(value, (next..next + count).collect());
            next += count;
        }
        if let Some(copy) = op.as_op::<CopyOp>(&ctx) {
            consumers.push(copy.value(&ctx));
        }
    }
    assert_eq!(next, input_lanes * if input_packed { 2 } else { 1 });
    let actual = consumers
        .into_iter()
        .flat_map(|value| logical_lanes(&ctx, value, &mut memo))
        .collect::<Vec<_>>();
    let expected = if next == 1 {
        vec![0; output_lanes * if output_packed { 2 } else { 1 }]
    } else {
        (0..next).collect()
    };
    assert_eq!(
        actual, expected,
        "max={max}, input={input_lanes}, output={output_lanes}"
    );
}

#[test]
fn packed_casts_preserve_lane_order_for_supported_widths() {
    for (max, piece) in [(2, 2), (3, 2), (4, 4), (5, 4), (6, 4), (7, 4), (8, 8)] {
        for count in [1usize, 2, 3, 4, 6, 8, 12, 16] {
            let fits = |width: usize| width <= piece || width.is_multiple_of(piece);
            if fits(count) && fits(count * 2) {
                check_lane_order(true, false, count, count * 2, max);
                check_lane_order(false, true, count * 2, count, max);
            }
            if fits(count) {
                check_lane_order(false, false, count, count, max);
            }
        }
    }
}

#[test]
fn logical_scalar_broadcast_preserves_every_output_lane() {
    for (max, piece) in [(2, 2), (3, 2), (4, 4), (6, 4)] {
        for count in [1usize, 2, 3, 4, 6, 8, 12] {
            if count <= piece || count.is_multiple_of(piece) {
                check_lane_order(false, false, 1, count, max);
                check_lane_order(false, true, 1, count, max);
            }
        }
    }
}

#[test]
#[should_panic(expected = "only a single logical input value can be broadcast")]
fn packed_scalar_is_not_an_implicit_broadcast() {
    run_cast_pass(
        |ctx| {
            (
                Float4E2M1x2Type::get(ctx).to_handle(),
                VectorType::get(ctx, Float16Type::get(ctx).to_handle(), 16).to_handle(),
            )
        },
        false,
    );
}

#[test]
fn function_parameters_use_the_effective_width() {
    for (width, max, expected) in [(8, 4, 4), (12, 6, 4), (3, 4, 3), (8, 3, 2)] {
        let scope = Scope::root(KernelSettings::new(
            Dim3::new_single(),
            ExecutionMode::Checked,
            AddressType::U32,
        ));
        let func = scope.state().entry_func;
        let ty = VectorType::get(
            scope.ctx(),
            Float32Type::get(scope.ctx()).to_handle(),
            width,
        )
        .to_handle();
        func.push_argument(scope.ctx(), ty);
        let mut ctx = scope.into_context().unwrap();
        UnrollPass::new(max)
            .run(
                func.get_operation(),
                &mut ctx,
                &mut AnalysisManager::default(),
            )
            .unwrap();
        verify_operation(func.get_operation(), &ctx).expect("function parameter types must match");
        let entry = func.get_entry_block(&ctx);
        assert_eq!(
            entry.deref(&ctx).get_argument(0).vector_size(&ctx),
            expected
        );
    }
}

#[test]
#[should_panic(expected = "6-lane value into 4-lane pieces")]
fn unused_function_parameter_cannot_bypass_divisibility_check() {
    let scope = Scope::root(KernelSettings::new(
        Dim3::new_single(),
        ExecutionMode::Checked,
        AddressType::U32,
    ));
    let func = scope.state().entry_func;
    let ty = VectorType::get(scope.ctx(), Float32Type::get(scope.ctx()).to_handle(), 6).to_handle();
    func.push_argument(scope.ctx(), ty);
    let mut ctx = scope.into_context().unwrap();
    UnrollPass::new(6)
        .run(
            func.get_operation(),
            &mut ctx,
            &mut AnalysisManager::default(),
        )
        .unwrap();
}
