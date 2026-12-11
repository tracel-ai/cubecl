use cubecl_ir::{
    CanMaterialize, HasSideEffects, NoSideEffects,
    dialect::{memory::MemoryScopeAttr, scf::BranchToSCFPass},
    interfaces::{
        Deterministic,
        side_effects::{MemoryEffect, MemoryEffectsOp},
    },
    prelude::*,
};
use cubecl_opt::{
    analyses::dataflow_solver::pre::{AnticipatedMode, InsertMode},
    passes::pre::run_pre,
};
use expect_test::expect;
use pliron::{
    basic_block::BasicBlock, builtin::attributes::UnitAttr, common_traits::Named,
    graph::walkers::uninterruptible::immutable::walk_op, ident, init_env_logger_for_tests,
    irfmt::parsers::spaced, operation::verify_operation, parsable::parse_from_str,
    result::ExpectOk,
};

#[pliron_op(name = "pre.black_box", format = "$0", verifier = "succ")]
#[op_traits(HasSideEffects)]
pub struct BlackBox;

fn run_pre_on_text(
    input: &str,
    antic: AnticipatedMode,
    insert: InsertMode,
) -> Result<(IRStatus, String)> {
    init_env_logger_for_tests!();
    let ctx = &mut Context::new();
    let op = parse_from_str(spaced(Operation::top_level_parser()), ctx, input).expect_ok(ctx);

    verify_operation(op, ctx)?;

    let status = run_pre(ctx, op, antic, insert)?;
    let after = Operation::get_op_dyn(op, ctx).disp(ctx).to_string();

    Ok((status, after))
}

fn run_lcm_on_text(input: &str) -> Result<(IRStatus, String)> {
    run_pre_on_text(input, AnticipatedMode::Classical, InsertMode::Lazy)
}

fn run_scm_on_text(input: &str) -> Result<(IRStatus, String)> {
    run_pre_on_text(input, AnticipatedMode::Classical, InsertMode::Sparse)
}

fn run_sscm_on_text(input: &str) -> Result<(IRStatus, String)> {
    run_pre_on_text(input, AnticipatedMode::Speculative, InsertMode::Sparse)
}

// Example from the Branch Divergence Reduction Based on Code Motion paper to validate the different
// insertion strategies
fn sscm_paper_example() -> &'static str {
    r#"
    builtin.module @module {
      ^module_block():
      builtin.func @f: builtin.function <(
          builtin.integer i64, builtin.integer i64, cube.bool, cube.index
      ) -> (builtin.integer i64)>
          [entry_point: cube.entrypoint_abi <cube_dim: (1, 1, 1)>] {
        ^entry(a: builtin.integer i64, b: builtin.integer i64, outer_cond: cube.bool, lo: cube.index):
          result = scf.if outer_cond : builtin.integer i64 then {
            ^outer_then():
              stride = builtin.constant <cube.index 1> : cube.index;
              hi = cube.read_builtin (UnitPos) : cube.index;

              scf.for lo to hi step stride iter_args() {
                ^loop_body(iv: builtin.integer i64):
                  x = math.i_add (a, b) [] []:
                      <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)>;
                  uses_x = math.i_add (x, x) [] []:
                    <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)>;
                  pre.black_box uses_x;
                  branch.yield ()
              };
              branch.yield (a)
          } else {
            ^outer_else():
              inner_cond = plane.elect () [] []: <() -> (cube.bool)>;

              inner = scf.if inner_cond : builtin.integer i64 then {
                ^inner_then():
                  y = math.i_add (a, b) [] []:
                      <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)>;
                  branch.yield (y)
              } else {
                ^inner_else():
                  branch.yield (a)
              };

              z = math.i_add (a, b) [] []:
                  <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)>;
              branch.yield (z)
          };

          branch.return result
      }
    }
    "#
}

#[test]
fn insert_paper_example_lcm() -> Result<()> {
    let input = sscm_paper_example();
    let (status, actual) = run_lcm_on_text(input)?;

    assert_eq!(status, IRStatus::Changed);
    expect![[r#"
        builtin.module @module 
        {
          ^module_block_block1v1() !0:
            builtin.func @f: builtin.function <(builtin.integer i64, builtin.integer i64, cube.bool , cube.index ) -> (builtin.integer i64)> 
              [entry_point: cube.entrypoint_abi <cube_dim: (1, 1, 1)>]
            {
              ^entry_block2v1(a_v0: builtin.integer i64, b_v1: builtin.integer i64, outer_cond_v2: cube.bool , lo_v3: cube.index ) !1:
                result_v13 = scf.if outer_cond_v2 : builtin.integer i64 then 
                {
                  ^outer_then_block3v1() !2:
                    stride_v4 = builtin.constant <cube.index 1> : cube.index  !3;
                    hi_v5 = cube.read_builtin (UnitPos) : cube.index  !4;
                    scf.for lo_v3 to hi_v5 step stride_v4 
                    {
                      ^loop_body_block4v1(iv_v6: builtin.integer i64) !5:
                        x_v7 = math.i_add (a_v0, b_v1) [] []: <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)> !6;
                        uses_x_v8 = math.i_add (x_v7, x_v7) [] []: <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)> !7;
                        pre.black_box uses_x_v8 !8;
                        branch.yield () !9
                    } !10;
                    branch.yield (a_v0) !11
                } else 
                {
                  ^outer_else_block5v1() !12:
                    inner_cond_v9 = plane.elect () [] []: <() -> (cube.bool )> !13;
                    inner_v11, v15 = scf.if inner_cond_v9 : builtin.integer i64, builtin.integer i64 then 
                    {
                      ^inner_then_block6v1() !14:
                        y_v10 = math.i_add (a_v0, b_v1) [] []: <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)> !15;
                        branch.yield (y_v10, y_v10) !16
                    } else 
                    {
                      ^inner_else_block7v1() !17:
                        z_v14 = math.i_add (a_v0, b_v1) [] []: <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)> !18;
                        branch.yield (a_v0, z_v14) !19
                    } !20;
                    branch.yield (v15) !21
                } !22;
                branch.return result_v13 !23
            } !24
        }"#]].assert_eq(&actual);

    Ok(())
}

#[test]
fn insert_paper_example_scm() -> Result<()> {
    let input = sscm_paper_example();
    let (status, actual) = run_scm_on_text(input)?;

    assert_eq!(status, IRStatus::Changed);
    expect![[r#"
        builtin.module @module 
        {
          ^module_block_block1v1() !0:
            builtin.func @f: builtin.function <(builtin.integer i64, builtin.integer i64, cube.bool , cube.index ) -> (builtin.integer i64)> 
              [entry_point: cube.entrypoint_abi <cube_dim: (1, 1, 1)>]
            {
              ^entry_block2v1(a_v0: builtin.integer i64, b_v1: builtin.integer i64, outer_cond_v2: cube.bool , lo_v3: cube.index ) !1:
                result_v13 = scf.if outer_cond_v2 : builtin.integer i64 then 
                {
                  ^outer_then_block3v1() !2:
                    stride_v4 = builtin.constant <cube.index 1> : cube.index  !3;
                    hi_v5 = cube.read_builtin (UnitPos) : cube.index  !4;
                    scf.for lo_v3 to hi_v5 step stride_v4 
                    {
                      ^loop_body_block4v1(iv_v6: builtin.integer i64) !5:
                        x_v7 = math.i_add (a_v0, b_v1) [] []: <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)> !6;
                        uses_x_v8 = math.i_add (x_v7, x_v7) [] []: <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)> !7;
                        pre.black_box uses_x_v8 !8;
                        branch.yield () !9
                    } !10;
                    branch.yield (a_v0) !11
                } else 
                {
                  ^outer_else_block5v1() !12:
                    z_v14 = math.i_add (a_v0, b_v1) [] []: <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)> !13;
                    branch.yield (z_v14) !14
                } !15;
                branch.return result_v13 !16
            } !17
        }"#]].assert_eq(&actual);

    Ok(())
}

#[test]
fn insert_paper_example_sscm() -> Result<()> {
    let input = sscm_paper_example();
    let (status, actual) = run_sscm_on_text(input)?;

    assert_eq!(status, IRStatus::Changed);
    expect![[r#"
        builtin.module @module 
        {
          ^module_block_block1v1() !0:
            builtin.func @f: builtin.function <(builtin.integer i64, builtin.integer i64, cube.bool , cube.index ) -> (builtin.integer i64)> 
              [entry_point: cube.entrypoint_abi <cube_dim: (1, 1, 1)>]
            {
              ^entry_block2v1(a_v0: builtin.integer i64, b_v1: builtin.integer i64, outer_cond_v2: cube.bool , lo_v3: cube.index ) !1:
                z_v14 = math.i_add (a_v0, b_v1) [] []: <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)> !2;
                result_v13 = scf.if outer_cond_v2 : builtin.integer i64 then 
                {
                  ^outer_then_block3v1() !3:
                    stride_v4 = builtin.constant <cube.index 1> : cube.index  !4;
                    hi_v5 = cube.read_builtin (UnitPos) : cube.index  !5;
                    uses_x_v15 = math.i_add (z_v14, z_v14) [] []: <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)> !6;
                    scf.for lo_v3 to hi_v5 step stride_v4 
                    {
                      ^loop_body_block4v1(iv_v6: builtin.integer i64) !7:
                        pre.black_box uses_x_v15 !8;
                        branch.yield () !9
                    } !10;
                    branch.yield (a_v0) !11
                } else 
                {
                  ^outer_else_block5v1() !12:
                    branch.yield (z_v14) !13
                } !14;
                branch.return result_v13 !15
            } !16
        }"#]].assert_eq(&actual);

    Ok(())
}

fn assert_pre_result(
    input: &str,
    antic: AnticipatedMode,
    insert: InsertMode,
    expected_status: IRStatus,
    check: impl FnOnce(&Context, Ptr<Operation>),
) -> Result<()> {
    init_env_logger_for_tests!();

    let ctx = &mut Context::new();
    let op = parse_from_str(spaced(Operation::top_level_parser()), ctx, input).expect_ok(ctx);
    verify_operation(op, ctx)?;

    let before = op.dyn_op(ctx).disp(ctx).to_string();
    let status = run_pre(ctx, op, antic, insert)?;

    verify_operation(op, ctx)?;

    let after = op.dyn_op(ctx).disp(ctx).to_string();
    assert_eq!(status, expected_status, "After PRE:\n{after}");

    if expected_status == IRStatus::Unchanged {
        assert_eq!(after, before);
    }

    check(ctx, op);
    Ok(())
}

fn assert_lcm_result(
    input: &str,
    expected_status: IRStatus,
    check: impl FnOnce(&Context, Ptr<Operation>),
) -> Result<()> {
    assert_pre_result(
        input,
        AnticipatedMode::Classical,
        InsertMode::Lazy,
        expected_status,
        check,
    )
}

fn assert_sscm_result(
    input: &str,
    expected_status: IRStatus,
    check: impl FnOnce(&Context, Ptr<Operation>),
) -> Result<()> {
    assert_pre_result(
        input,
        AnticipatedMode::Speculative,
        InsertMode::Sparse,
        expected_status,
        check,
    )
}

fn find_ops(ctx: &Context, root: Ptr<Operation>, name: &str) -> Vec<Ptr<Operation>> {
    let mut found = Vec::new();
    walk_op(
        ctx,
        &mut (&mut found, name),
        &WALKCONFIG_PREORDER_FORWARD,
        root,
        |ctx, (found, name), node| {
            if let IRNode::Operation(op) = node
                && &Operation::get_opid(op, ctx).to_string() == name
            {
                found.push(op);
            }
        },
    );
    found
}

fn find_block(ctx: &Context, root: Ptr<Operation>, name: &str) -> Ptr<BasicBlock> {
    let mut found = None;
    walk_op(
        ctx,
        &mut (&mut found, name),
        &WALKCONFIG_PREORDER_FORWARD,
        root,
        |ctx, (found, name), node| {
            if let IRNode::BasicBlock(block) = node
                && block.given_name(ctx).is_some_and(|it| &it.as_ref() == name)
            {
                assert!(found.is_none(), "Duplicate block name: {name}");
                **found = Some(block);
            }
        },
    );
    found.unwrap_or_else(|| panic!("Missing block: {name}"))
}

fn find_ops_in(
    ctx: &Context,
    root: Ptr<Operation>,
    block_name: &str,
    op_name: &str,
) -> Vec<Ptr<Operation>> {
    let block = find_block(ctx, root, block_name);
    find_ops(ctx, root, op_name)
        .into_iter()
        .filter(|op| op.deref(ctx).get_parent_block() == Some(block))
        .collect()
}

#[track_caller]
fn find_single_op(ctx: &Context, root: Ptr<Operation>, name: &str) -> Ptr<Operation> {
    let ops = find_ops(ctx, root, name);
    assert_eq!(ops.len(), 1, "Expected one {name}");
    ops[0]
}

#[track_caller]
fn find_single_op_in(
    ctx: &Context,
    root: Ptr<Operation>,
    block_name: &str,
    op_name: &str,
) -> Ptr<Operation> {
    let ops = find_ops_in(ctx, root, block_name, op_name);
    assert_eq!(ops.len(), 1, "Expected one {op_name} in {block_name}");
    ops[0]
}

// Keep every expression observable so that DCE alone cannot satisfy the test.
#[test]
fn pre_no_redundancy_is_unchanged() -> Result<()> {
    let input = r#"
    builtin.func @f: builtin.function <(
        builtin.integer ui32, builtin.integer ui32, builtin.integer ui32
    ) -> (builtin.integer ui32)> [] {
      ^entry(a: builtin.integer ui32, b: builtin.integer ui32, c: builtin.integer ui32):
        ab = math.i_add (a, b) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        ac = math.i_add (a, c) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        pre.black_box ab;
        pre.black_box ac;
        branch.return ac
    }
    "#;

    assert_lcm_result(input, IRStatus::Unchanged, |ctx, op| {
        assert_eq!(find_ops(ctx, op, "math.i_add").len(), 2);
        assert_eq!(find_ops(ctx, op, "pre.black_box").len(), 2);
    })
}

#[test]
fn pre_eliminates_commutative_and_dependent_duplicates() -> Result<()> {
    let input = r#"
    builtin.func @f: builtin.function <(
        builtin.integer ui32, builtin.integer ui32, builtin.integer ui32
    ) -> (builtin.integer ui32)> [] {
      ^entry(a: builtin.integer ui32, b: builtin.integer ui32, c: builtin.integer ui32):
        ab = math.i_add (a, b) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        abc = math.i_add (ab, c) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        ba = math.i_add (b, a) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        bac = math.i_add (ba, c) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        pre.black_box ab;
        pre.black_box abc;
        pre.black_box ba;
        pre.black_box bac;
        branch.return bac
    }
    "#;

    let (_, text) = run_lcm_on_text(input)?;
    expect![[r#"
        builtin.func @f: builtin.function <(builtin.integer ui32, builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> 
        {
          ^entry_block1v1(a_v0: builtin.integer ui32, b_v1: builtin.integer ui32, c_v2: builtin.integer ui32) !0:
            ab_v3 = math.i_add (a_v0, b_v1) [] []: <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> !1;
            abc_v4 = math.i_add (ab_v3, c_v2) [] []: <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> !2;
            pre.black_box ab_v3 !3;
            pre.black_box abc_v4 !4;
            pre.black_box ab_v3 !5;
            pre.black_box abc_v4 !6;
            branch.return abc_v4 !7
        }"#]].assert_eq(&text);
    Ok(())
}

#[test]
fn pre_preserves_non_commutative_operand_order() -> Result<()> {
    let input = r#"
    builtin.func @f: builtin.function <(
        builtin.integer ui32, builtin.integer ui32
    ) -> (builtin.integer ui32)> [] {
      ^entry(a: builtin.integer ui32, b: builtin.integer ui32):
        ab = math.u_div (a, b) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        ba = math.u_div (b, a) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        again = math.u_div (a, b) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        pre.black_box ab;
        pre.black_box ba;
        pre.black_box again;
        branch.return again
    }
    "#;

    let (_, text) = run_lcm_on_text(input)?;
    expect![[r#"
        builtin.func @f: builtin.function <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> 
        {
          ^entry_block1v1(a_v0: builtin.integer ui32, b_v1: builtin.integer ui32) !0:
            ab_v2 = math.u_div (a_v0, b_v1) [] []: <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> !1;
            ba_v3 = math.u_div (b_v1, a_v0) [] []: <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> !2;
            pre.black_box ab_v2 !3;
            pre.black_box ba_v3 !4;
            pre.black_box ab_v2 !5;
            branch.return ab_v2 !6
        }"#]].assert_eq(&text);
    Ok(())
}

#[test]
fn pre_cfg_full_redundancy_adds_merge_argument() -> Result<()> {
    let input = r#"
    builtin.func @f: builtin.function <(
        cube.bool, builtin.integer ui32, builtin.integer ui32
    ) -> (builtin.integer ui32)> [] {
      ^entry(cond: cube.bool, a: builtin.integer ui32, b: builtin.integer ui32):
        cf.branch_conditional if cond ^left() else ^right()

      ^left():
        left_sum = math.i_add (a, b) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        pre.black_box left_sum;
        cf.branch ^merge()

      ^right():
        right_sum = math.i_add (b, a) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        pre.black_box right_sum;
        cf.branch ^merge()

      ^merge():
        again = math.i_add (a, b) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        branch.return again
    }
    "#;

    let (_, text) = run_lcm_on_text(input)?;
    expect![[r#"
        builtin.func @f: builtin.function <(cube.bool , builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> 
        {
          ^entry_block1v1(cond_v0: cube.bool , a_v1: builtin.integer ui32, b_v2: builtin.integer ui32) !0:
            cf.branch_conditional if cond_v0 ^left_block4v1() else ^right_block5v1() !1

          ^left_block4v1() !2:
            left_sum_v3 = math.i_add (a_v1, b_v2) [] []: <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> !3;
            pre.black_box left_sum_v3 !4;
            cf.branch ^merge_block3v3(left_sum_v3) !5

          ^right_block5v1() !6:
            right_sum_v4 = math.i_add (b_v2, a_v1) [] []: <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> !7;
            pre.black_box right_sum_v4 !8;
            cf.branch ^merge_block3v3(right_sum_v4) !9

          ^merge_block3v3(v6: builtin.integer ui32) !10:
            branch.return v6 !11
        }"#]].assert_eq(&text);
    Ok(())
}

#[test]
fn pre_cfg_partial_redundancy_inserts_dependent_expressions() -> Result<()> {
    let input = r#"
    builtin.func @f: builtin.function <(
        cube.bool, builtin.integer ui32, builtin.integer ui32, builtin.integer ui32
    ) -> (builtin.integer ui32)> [] {
      ^entry(cond: cube.bool, a: builtin.integer ui32, b: builtin.integer ui32, c: builtin.integer ui32):
        cf.branch_conditional if cond ^left() else ^right()

      ^left():
        ab = math.i_add (a, b) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        abc = math.i_add (ab, c) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        pre.black_box abc;
        cf.branch ^merge(a)

      ^right():
        cf.branch ^merge(b)

      ^merge(saved: builtin.integer ui32):
        pre.black_box saved;
        ab_again = math.i_add (a, b) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        abc_again = math.i_add (ab_again, c) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        branch.return abc_again
    }
    "#;

    let (_, text) = run_lcm_on_text(input)?;
    expect![[r#"
        builtin.func @f: builtin.function <(cube.bool , builtin.integer ui32, builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> 
        {
          ^entry_block1v1(cond_v0: cube.bool , a_v1: builtin.integer ui32, b_v2: builtin.integer ui32, c_v3: builtin.integer ui32) !0:
            cf.branch_conditional if cond_v0 ^left_block4v1() else ^right_block5v1() !1

          ^left_block4v1() !2:
            ab_v4 = math.i_add (a_v1, b_v2) [] []: <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> !3;
            abc_v5 = math.i_add (ab_v4, c_v3) [] []: <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> !4;
            pre.black_box abc_v5 !5;
            cf.branch ^merge_block3v3(a_v1, abc_v5) !6

          ^right_block5v1() !7:
            ab_again_v9 = math.i_add (a_v1, b_v2) [] []: <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> !8;
            abc_again_v10 = math.i_add (ab_again_v9, c_v3) [] []: <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> !9;
            cf.branch ^merge_block3v3(b_v2, abc_again_v10) !10

          ^merge_block3v3(saved_v6: builtin.integer ui32, v11: builtin.integer ui32) !11:
            pre.black_box saved_v6 !12;
            branch.return v11 !13
        }"#]].assert_eq(&text);
    Ok(())
}

#[test]
fn pre_region_partial_redundancy_preserves_existing_result() -> Result<()> {
    let input = r#"
    builtin.func @f: builtin.function <(
        cube.bool, builtin.integer ui32, builtin.integer ui32
    ) -> (builtin.integer ui32)> [] {
      ^entry(cond: cube.bool, a: builtin.integer ui32, b: builtin.integer ui32):
        selected = scf.if cond : builtin.integer ui32 then {
          ^then():
            sum = math.i_add (a, b) [] []:
                <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
            pre.black_box sum;
            branch.yield (a)
        } else {
          ^else():
            branch.yield (b)
        };
        pre.black_box selected;
        again = math.i_add (a, b) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        branch.return again
    }
    "#;

    let (_, text) = run_lcm_on_text(input)?;
    expect![[r#"
        builtin.func @f: builtin.function <(cube.bool , builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> 
        {
          ^entry_block1v1(cond_v0: cube.bool , a_v1: builtin.integer ui32, b_v2: builtin.integer ui32) !0:
            selected_v4, v7 = scf.if cond_v0 : builtin.integer ui32, builtin.integer ui32 then 
            {
              ^then_block2v1() !1:
                sum_v3 = math.i_add (a_v1, b_v2) [] []: <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> !2;
                pre.black_box sum_v3 !3;
                branch.yield (a_v1, sum_v3) !4
            } else 
            {
              ^else_block3v1() !5:
                again_v6 = math.i_add (a_v1, b_v2) [] []: <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> !6;
                branch.yield (b_v2, again_v6) !7
            } !8;
            pre.black_box selected_v4 !9;
            branch.return v7 !10
        }"#]].assert_eq(&text);

    Ok(())
}

#[test]
fn pre_nested_regions_link_new_results() -> Result<()> {
    let input = r#"
    builtin.func @f: builtin.function <(
        cube.bool, cube.bool,
        builtin.integer ui32, builtin.integer ui32, builtin.integer ui32
    ) -> (builtin.integer ui32)> [] {
      ^entry(outer_cond: cube.bool, inner_cond: cube.bool, a: builtin.integer ui32, b: builtin.integer ui32, c: builtin.integer ui32):
        outer = scf.if outer_cond : builtin.integer ui32 then {
          ^outer_then():
            inner = scf.if inner_cond : builtin.integer ui32 then {
              ^inner_then():
                sum = math.i_add (a, b) [] []:
                    <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
                pre.black_box sum;
                branch.yield (a)
            } else {
              ^inner_else():
                branch.yield (b)
            };
            pre.black_box inner;
            branch.yield (inner)
        } else {
          ^outer_else():
            branch.yield (c)
        };
        pre.black_box outer;
        again = math.i_add (a, b) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        branch.return again
    }
    "#;

    let (_, text) = run_lcm_on_text(input)?;
    expect![[r#"
        builtin.func @f: builtin.function <(cube.bool , cube.bool , builtin.integer ui32, builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> 
        {
          ^entry_block1v1(outer_cond_v0: cube.bool , inner_cond_v1: cube.bool , a_v2: builtin.integer ui32, b_v3: builtin.integer ui32, c_v4: builtin.integer ui32) !0:
            outer_v7, v11 = scf.if outer_cond_v0 : builtin.integer ui32, builtin.integer ui32 then 
            {
              ^outer_then_block2v1() !1:
                inner_v6, v12 = scf.if inner_cond_v1 : builtin.integer ui32, builtin.integer ui32 then 
                {
                  ^inner_then_block3v1() !2:
                    sum_v5 = math.i_add (a_v2, b_v3) [] []: <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> !3;
                    pre.black_box sum_v5 !4;
                    branch.yield (a_v2, sum_v5) !5
                } else 
                {
                  ^inner_else_block4v1() !6:
                    again_v9 = math.i_add (a_v2, b_v3) [] []: <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> !7;
                    branch.yield (b_v3, again_v9) !8
                } !9;
                pre.black_box inner_v6 !10;
                branch.yield (inner_v6, v12) !11
            } else 
            {
              ^outer_else_block5v1() !12:
                again_v10 = math.i_add (a_v2, b_v3) [] []: <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> !13;
                branch.yield (c_v4, again_v10) !14
            } !15;
            pre.black_box outer_v7 !16;
            branch.return v11 !17
        }"#]].assert_eq(&text);
    Ok(())
}

#[test]
fn pre_reuses_dominating_expression_across_loop() -> Result<()> {
    let input = r#"
    builtin.func @f: builtin.function <(
        cube.index, cube.index, cube.index,
        builtin.integer i64, builtin.integer i64
    ) -> ()>
        [entry_point: cube.entrypoint_abi <cube_dim: (1, 1, 1)>] {
      ^entry(start: cube.index, end: cube.index, step: cube.index, a: builtin.integer i64, b: builtin.integer i64):
        before = math.i_add (a, b) [] []:
            <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)>;
        pre.black_box before;
        scf.for start to end step step iter_args() {
          ^body(iv: cube.index):
            inside = math.i_add (a, b) [] []:
                <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)>;
            pre.black_box inside;
            branch.yield ()
        };
        after = math.i_add (a, b) [] []:
            <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)>;
        pre.black_box after;
        branch.return
    }
    "#;

    assert_lcm_result(input, IRStatus::Changed, |ctx, op| {
        let sum = find_single_op_in(ctx, op, "entry", "math.i_add").result(ctx);
        assert_eq!(find_ops(ctx, op, "math.i_add").len(), 1);
        assert_eq!(find_ops(ctx, op, "scf.for").len(), 1);

        let uses = find_ops(ctx, op, "pre.black_box");
        assert_eq!(uses.len(), 3);
        for use_op in uses {
            assert_eq!(use_op.operand(ctx, 0), sum);
        }
    })
}

#[test]
fn pre_loop_carried_expression_stays_in_loop() -> Result<()> {
    let input = r#"
    builtin.func @f: builtin.function <(
        cube.index, cube.index, builtin.integer ui32, builtin.integer ui32
    ) -> (builtin.integer ui32)>
        [entry_point: cube.entrypoint_abi <cube_dim: (1, 1, 1)>] {
      ^entry(start: cube.index, step: cube.index, init: builtin.integer ui32, b: builtin.integer ui32):
        end = cube.read_builtin (UnitPos) : cube.index;
        result = scf.for start to end step step iter_args(init) {
          ^body(iv: cube.index, acc: builtin.integer ui32):
            first = math.i_add (acc, b) [] []:
                <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
            second = math.i_add (acc, b) [] []:
                <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
            pre.black_box first;
            pre.black_box second;
            branch.yield (second)
        };
        branch.return result
    }
    "#;

    let (_, text) = run_lcm_on_text(input)?;
    expect![[r#"
        builtin.func @f: builtin.function <(cube.index , cube.index , builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> 
          [entry_point: cube.entrypoint_abi <cube_dim: (1, 1, 1)>]
        {
          ^entry_block1v1(start_v0: cube.index , step_v1: cube.index , init_v2: builtin.integer ui32, b_v3: builtin.integer ui32) !0:
            end_v4 = cube.read_builtin (UnitPos) : cube.index  !1;
            result_v5 = scf.for start_v0 to end_v4 step step_v1 iter_args(init_v2) 
            {
              ^body_block2v1(iv_v6: cube.index , acc_v7: builtin.integer ui32) !2:
                first_v8 = math.i_add (acc_v7, b_v3) [] []: <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)> !3;
                pre.black_box first_v8 !4;
                pre.black_box first_v8 !5;
                branch.yield (first_v8) !6
            } !7;
            branch.return result_v5 !8
        }"#]].assert_eq(&text);
    Ok(())
}

// Function arguments are uniform because this is an entry point.
// plane.elect supplies an explicitly divergent condition.
fn pre_branch_motion_input(divergent: bool, then_body: &str) -> String {
    let condition_setup = if divergent {
        "cond = plane.elect () [] []: <() -> (cube.bool)>;"
    } else {
        ""
    };
    let condition = if divergent { "cond" } else { "uniform_cond" };

    format!(
        r#"
  builtin.module @module {{
    ^module_block():
    builtin.func @f: builtin.function <(
        cube.bool, builtin.integer ui32, builtin.integer ui32
    ) -> (builtin.integer ui32)>
        [entry_point: cube.entrypoint_abi <cube_dim: (1, 1, 1)>] {{
      ^entry(uniform_cond: cube.bool, a: builtin.integer ui32, b: builtin.integer ui32):
        {condition_setup}
        result = scf.if {condition} : builtin.integer ui32 then {{
          ^then():
            {then_body}
            branch.yield (value)
        }} else {{
          ^else():
            branch.yield (a)
        }};
        branch.return result
    }}
  }}
    "#
    )
}

fn pre_branch_add_body() -> &'static str {
    r#"
    value = math.i_add (a, b) [] []:
        <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
    "#
}

#[test]
fn pre_uniform_branch_does_not_speculate() -> Result<()> {
    let input = pre_branch_motion_input(false, pre_branch_add_body());

    assert_sscm_result(&input, IRStatus::Unchanged, |ctx, op| {
        assert_eq!(find_ops(ctx, op, "math.i_add").len(), 1);
        assert!(find_ops_in(ctx, op, "entry", "math.i_add").is_empty());

        let sum = find_single_op_in(ctx, op, "then", "math.i_add").result(ctx);
        assert_eq!(
            find_single_op_in(ctx, op, "then", "branch.yield").operands(ctx),
            vec![sum],
        );
    })
}

#[test]
fn pre_divergent_branch_requires_speculative_mode() -> Result<()> {
    let input = pre_branch_motion_input(true, pre_branch_add_body());

    // Classical lazy motion must retain the computation in the taken branch.
    assert_lcm_result(&input, IRStatus::Unchanged, |ctx, op| {
        assert_eq!(find_ops(ctx, op, "math.i_add").len(), 1);
        assert_eq!(find_ops_in(ctx, op, "then", "math.i_add").len(), 1);
        assert!(find_ops_in(ctx, op, "entry", "math.i_add").is_empty());
    })?;

    // Speculative sparse motion may compute it before divergent control flow.
    assert_sscm_result(&input, IRStatus::Changed, |ctx, op| {
        let sum = find_single_op_in(ctx, op, "entry", "math.i_add").result(ctx);
        assert_eq!(find_ops(ctx, op, "math.i_add").len(), 1);
        assert!(find_ops_in(ctx, op, "then", "math.i_add").is_empty());
        assert_eq!(
            find_single_op_in(ctx, op, "then", "branch.yield").operands(ctx),
            vec![sum],
        );

        let entry = find_block(ctx, op, "entry");
        assert_eq!(
            find_single_op_in(ctx, op, "else", "branch.yield").operands(ctx),
            vec![entry.deref(ctx).get_argument(1)],
        );
        assert_eq!(
            find_single_op(ctx, op, "branch.return").operand(ctx, 0),
            find_single_op(ctx, op, "scf.if").result(ctx),
        );
    })
}

#[test]
fn pre_likely_uniform_branch_keeps_shape_conditional() -> Result<()> {
    let input = r#"
    builtin.module @module {
      ^module_block():
      builtin.func @f: builtin.function <(cube.index) -> (cube.index)>
          [entry_point: cube.entrypoint_abi <cube_dim: (1, 1, 1)>] {
        ^entry(dim: cube.index):
          cond = plane.elect () [] []: <() -> (cube.bool)>;
          result = scf.if cond : cube.index then {
            ^then():
              shape = cube.shape (dim) [] [cube_shape_buffer_idx: cube.index 0]: <(cube.index) -> (cube.index)>;
              branch.yield (shape)
          } else {
            ^else():
              branch.yield (dim)
          };
          branch.return result
      }
    }
    "#;

    for marked in [false, true] {
        let ctx = &mut Context::new();
        let root = parse_from_str(spaced(Operation::top_level_parser()), ctx, input).expect_ok(ctx);
        let branch = find_single_op(ctx, root, "scf.if");
        if marked {
            branch.set_attr(ctx, &ident!("likely_uniform"), UnitAttr::new());
        }

        verify_operation(root, ctx)?;
        run_pre(ctx, root, AnticipatedMode::Speculative, InsertMode::Sparse)?;
        verify_operation(root, ctx)?;

        assert_eq!(find_ops(ctx, root, "cube.shape").len(), 1);
        assert_eq!(
            find_ops_in(ctx, root, "entry", "cube.shape").len(),
            usize::from(!marked),
            "marked: {marked}",
        );
        assert_eq!(
            find_ops_in(ctx, root, "then", "cube.shape").len(),
            usize::from(marked),
            "marked: {marked}",
        );
    }
    Ok(())
}

#[test]
fn pre_likely_uniform_for_keeps_work_in_loop() -> Result<()> {
    let input = pre_loop_motion_input(true);

    for marked in [false, true] {
        let ctx = &mut Context::new();
        let root =
            parse_from_str(spaced(Operation::top_level_parser()), ctx, &input).expect_ok(ctx);
        if marked {
            find_single_op(ctx, root, "scf.for").set_attr(
                ctx,
                &ident!("likely_uniform"),
                UnitAttr::new(),
            );
        }

        verify_operation(root, ctx)?;
        run_pre(ctx, root, AnticipatedMode::Speculative, InsertMode::Sparse)?;
        verify_operation(root, ctx)?;

        assert_eq!(find_ops(ctx, root, "math.i_add").len(), 1);
        assert_eq!(
            find_ops_in(ctx, root, "entry", "math.i_add").len(),
            usize::from(!marked),
            "marked: {marked}",
        );
        assert_eq!(
            find_ops_in(ctx, root, "body", "math.i_add").len(),
            usize::from(marked),
            "marked: {marked}",
        );
    }
    Ok(())
}

#[test]
fn branch_to_scf_preserves_likely_uniform() -> Result<()> {
    let input = r#"
    builtin.module @module {
      ^module_block():
      builtin.func @f: builtin.function <(
          cube.bool, builtin.integer ui32, builtin.integer ui32, builtin.integer ui32
      ) -> ()> {
        ^entry(cond: cube.bool, start: builtin.integer ui32, end: builtin.integer ui32, step: builtin.integer ui32):
          branch.if cond then {
            ^then():
              branch.yield ()
          } else {
            ^else():
              branch.yield ()
          };
          branch.range_loop (start, end, step) [] []:
              <(builtin.integer ui32, builtin.integer ui32, builtin.integer ui32) -> ()> {
            ^body(iv: builtin.integer ui32):
              branch.yield ()
          };
          branch.while while {
            ^before():
              branch.condition (cond)
          } do {
            ^after():
              branch.yield ()
          };
          branch.return
      }
    }
    "#;
    let ctx = &mut Context::new();
    let root = parse_from_str(spaced(Operation::top_level_parser()), ctx, input).expect_ok(ctx);
    let marker = ident!("likely_uniform");
    for name in ["branch.if", "branch.range_loop", "branch.while"] {
        find_single_op(ctx, root, name).set_attr(ctx, &marker, UnitAttr::new());
    }

    BranchToSCFPass::default().run(root, ctx, &mut AnalysisManager::default())?;
    verify_operation(root, ctx)?;

    for name in ["scf.if", "scf.for", "scf.while"] {
        assert!(
            find_single_op(ctx, root, name)
                .get_attr::<UnitAttr>(ctx, &marker)
                .is_some(),
            "{name}",
        );
    }
    Ok(())
}

#[test]
fn pre_does_not_speculate_division_or_its_dependents() -> Result<()> {
    let input = pre_branch_motion_input(
        true,
        r#"
        quotient = math.u_div (a, b) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        value = math.i_add (quotient, a) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        "#,
    );

    // b is unknown and may be zero. Neither the division nor an expression
    // depending on its result may be speculated onto the other branch.
    assert_sscm_result(&input, IRStatus::Unchanged, |ctx, op| {
        let division = find_single_op_in(ctx, op, "then", "math.u_div");
        let sum = find_single_op_in(ctx, op, "then", "math.i_add");

        assert_eq!(find_ops(ctx, op, "math.u_div").len(), 1);
        assert_eq!(find_ops(ctx, op, "math.i_add").len(), 1);
        assert!(find_ops_in(ctx, op, "entry", "math.u_div").is_empty());
        assert!(find_ops_in(ctx, op, "entry", "math.i_add").is_empty());
        assert_eq!(sum.operand(ctx, 0), division.result(ctx));
        assert_eq!(
            find_single_op_in(ctx, op, "then", "branch.yield").operands(ctx),
            vec![sum.result(ctx)],
        );
    })
}

fn pre_loop_motion_input(divergent: bool) -> String {
    let bound_setup = if divergent {
        "end = cube.read_builtin (UnitPos) : cube.index;"
    } else {
        ""
    };
    let end = if divergent { "end" } else { "uniform_end" };

    format!(
        r#"
  builtin.module @module {{
    ^module_block():
    builtin.func @f: builtin.function <(
        cube.index, cube.index, cube.index,
        builtin.integer i64, builtin.integer i64
    ) -> ()>
        [entry_point: cube.entrypoint_abi <cube_dim: (1, 1, 1)>] {{
      ^entry(start: cube.index, uniform_end: cube.index, step: cube.index, a: builtin.integer i64, b: builtin.integer i64):
        {bound_setup}
        scf.for start to {end} step step iter_args() {{
          ^body(iv: cube.index):
            value = math.i_add (a, b) [] []:
                <(builtin.integer i64, builtin.integer i64) -> (builtin.integer i64)>;
            pre.black_box value;
            branch.yield ()
        }};
        branch.return
    }}
  }}
    "#
    )
}

#[test]
fn pre_loop_speculation_depends_on_bound_uniformity() -> Result<()> {
    for divergent in [false, true] {
        let input = pre_loop_motion_input(divergent);
        let expected = if divergent {
            IRStatus::Changed
        } else {
            IRStatus::Unchanged
        };

        assert_sscm_result(&input, expected, |ctx, op| {
            assert_eq!(find_ops(ctx, op, "math.i_add").len(), 1);
            assert_eq!(find_ops(ctx, op, "scf.for").len(), 1);

            let expected_block = if divergent { "entry" } else { "body" };
            let sum = find_single_op_in(ctx, op, expected_block, "math.i_add").result(ctx);
            assert_eq!(
                find_single_op_in(ctx, op, "body", "pre.black_box").operand(ctx, 0),
                sum,
            );

            let other_block = if divergent { "body" } else { "entry" };
            assert!(find_ops_in(ctx, op, other_block, "math.i_add").is_empty());
        })?;
    }
    Ok(())
}

// Memory fixtures follow the address-space fixtures in pre_analyses.rs.
// The read explicitly implements Deterministic so value numbering can merge
// reads of the same memory version. Writes remain observable side effects.

#[pliron_op(
    name = "pre.test_read",
    format = "attr($read_address_space, $MemoryScopeAttr) `:` type($0)",
    interfaces = [NOpdsInterface<0>, OneResultInterface, NRegionsInterface<0>],
    verifier = "succ",
    attributes = (read_address_space: MemoryScopeAttr)
)]
#[op_interfaces(Deterministic)]
#[op_traits(CanMaterialize, NoSideEffects)]
pub struct PreTestRead;

#[op_interface_impl]
impl MemoryEffectsOp for PreTestRead {
    fn memory_effects(&self, ctx: &Context) -> Vec<MemoryEffect> {
        let space = self.get_attr_read_address_space(ctx).unwrap().0;
        vec![MemoryEffect::Read(space.into())]
    }
}

#[pliron_op(
    name = "pre.test_write",
    format = "attr($write_address_space, $MemoryScopeAttr)",
    interfaces = [NOpdsInterface<0>, NResultsInterface<0>, NRegionsInterface<0>],
    verifier = "succ",
    attributes = (write_address_space: MemoryScopeAttr)
)]
#[op_traits(HasSideEffects)]
pub struct PreTestWrite;

#[op_interface_impl]
impl MemoryEffectsOp for PreTestWrite {
    fn memory_effects(&self, ctx: &Context) -> Vec<MemoryEffect> {
        let space = self.get_attr_write_address_space(ctx).unwrap().0;
        vec![MemoryEffect::Write(space.into())]
    }
}

fn pre_memory_input(write_space: &str) -> String {
    format!(
        r#"
    builtin.func @f: builtin.function <(
        builtin.integer ui32
    ) -> (builtin.integer ui32)> [] {{
      ^entry(a: builtin.integer ui32):
        before = pre.test_read Shared : builtin.integer ui32;
        before_sum = math.i_add (before, a) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        pre.test_write {write_space};
        after = pre.test_read Shared : builtin.integer ui32;
        after_sum = math.i_add (after, a) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        pre.black_box before_sum;
        pre.black_box after_sum;
        branch.return after_sum
    }}
    "#
    )
}

#[test]
fn pre_reuses_reads_and_dependents_across_non_aliasing_write() -> Result<()> {
    let input = pre_memory_input("Local");

    assert_lcm_result(&input, IRStatus::Changed, |ctx, op| {
        let read = find_single_op(ctx, op, "pre.test_read");
        let sum = find_single_op(ctx, op, "math.i_add");
        assert_eq!(find_ops(ctx, op, "pre.test_write").len(), 1);
        assert_eq!(sum.operand(ctx, 0), read.result(ctx));

        let uses = find_ops(ctx, op, "pre.black_box");
        assert_eq!(uses.len(), 2);
        for use_op in uses {
            assert_eq!(use_op.operand(ctx, 0), sum.result(ctx));
        }
        assert_eq!(
            find_single_op(ctx, op, "branch.return").operand(ctx, 0),
            sum.result(ctx),
        );
    })
}

#[test]
fn pre_aliasing_write_preserves_reads_and_dependents() -> Result<()> {
    let input = pre_memory_input("Shared");

    assert_lcm_result(&input, IRStatus::Unchanged, |ctx, op| {
        let reads = find_ops(ctx, op, "pre.test_read");
        let sums = find_ops(ctx, op, "math.i_add");
        let uses = find_ops(ctx, op, "pre.black_box");

        assert_eq!(reads.len(), 2);
        assert_eq!(sums.len(), 2);
        assert_eq!(uses.len(), 2);
        assert_eq!(find_ops(ctx, op, "pre.test_write").len(), 1);

        for i in 0..2 {
            assert_eq!(sums[i].operand(ctx, 0), reads[i].result(ctx));
            assert_eq!(uses[i].operand(ctx, 0), sums[i].result(ctx));
        }
        assert_ne!(uses[0].operand(ctx, 0), uses[1].operand(ctx, 0));
        assert_eq!(
            find_single_op(ctx, op, "branch.return").operand(ctx, 0),
            sums[1].result(ctx),
        );
    })
}

#[test]
fn pre_speculates_an_expression_only_with_its_operands() -> Result<()> {
    // `index_again` equals `index` but uses a division computed after the inner branch, which
    // makes `index` not speculatable above the outer branch. `offset` uses `index`, so it must
    // not be hoisted there either, where `index` would have no leader.
    let input = r#"
  builtin.module @module {
    ^module_block():
    builtin.func @f: builtin.function <(
        builtin.integer ui32, builtin.integer ui32
    ) -> (builtin.integer ui32)>
        [entry_point: cube.entrypoint_abi <cube_dim: (1, 1, 1)>] {
      ^entry(a: builtin.integer ui32, b: builtin.integer ui32):
        outer_cond = plane.elect () [] []: <() -> (cube.bool)>;
        inner_cond = plane.elect () [] []: <() -> (cube.bool)>;
        quotient = math.u_div (a, b) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        result = scf.if outer_cond : builtin.integer ui32 then {
          ^outer_then():
            inner = scf.if inner_cond : builtin.integer ui32 then {
              ^inner_then():
                index = math.i_add (quotient, a) [] []:
                    <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
                offset = math.i_mul (index, b) [] []:
                    <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
                pre.black_box offset;
                branch.yield (a)
            } else {
              ^inner_else():
                branch.yield (a)
            };
            again = math.u_div (a, b) [] []:
                <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
            index_again = math.i_add (again, a) [] []:
                <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
            pre.black_box index_again;
            branch.yield (inner)
        } else {
          ^outer_else():
            branch.yield (a)
        };
        branch.return result
    }
  }
    "#;

    assert_sscm_result(input, IRStatus::Changed, |ctx, op| {
        let quotient = find_single_op_in(ctx, op, "entry", "math.u_div").result(ctx);
        let index = find_single_op_in(ctx, op, "outer_then", "math.i_add");
        let offset = find_single_op_in(ctx, op, "outer_then", "math.i_mul");

        assert_eq!(find_ops(ctx, op, "math.u_div").len(), 1);
        assert_eq!(find_ops(ctx, op, "math.i_add").len(), 1);
        assert_eq!(find_ops(ctx, op, "math.i_mul").len(), 1);
        assert_eq!(index.operand(ctx, 0), quotient);
        assert_eq!(offset.operand(ctx, 0), index.result(ctx));
    })
}

#[test]
fn pre_is_idempotent_after_speculative_insertion() -> Result<()> {
    init_env_logger_for_tests!();

    let ctx = &mut Context::new();
    let op = parse_from_str(
        spaced(Operation::top_level_parser()),
        ctx,
        sscm_paper_example(),
    )
    .expect_ok(ctx);
    verify_operation(op, ctx)?;

    let first = run_pre(ctx, op, AnticipatedMode::Speculative, InsertMode::Sparse)?;
    assert_eq!(first, IRStatus::Changed);
    verify_operation(op, ctx)?;
    let once = op.dyn_op(ctx).disp(ctx).to_string();

    let second = run_pre(ctx, op, AnticipatedMode::Speculative, InsertMode::Sparse)?;
    assert_eq!(second, IRStatus::Unchanged);
    verify_operation(op, ctx)?;

    let twice = op.dyn_op(ctx).disp(ctx).to_string();
    assert_eq!(twice, once);

    Ok(())
}

#[test]
fn pre_skips_dead_region_when_computing_leaders() -> Result<()> {
    let input = r#"
    builtin.func @f: builtin.function <(
        builtin.integer ui32, builtin.integer ui32
    ) -> (builtin.integer ui32)> [] {
      ^entry(a: builtin.integer ui32, b: builtin.integer ui32):
        cond = builtin.constant <cube.bool false> : cube.bool;
        result = scf.if cond : builtin.integer ui32 then {
          ^dead():
            dead_sum = math.i_add (a, a) [] []:
                <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
            pre.black_box dead_sum;
            branch.yield (dead_sum)
        } else {
          ^live():
            first = math.i_add (a, b) [] []:
                <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
            second = math.i_add (a, b) [] []:
                <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
            pre.black_box first;
            branch.yield (second)
        };
        branch.return result
    }
    "#;

    // The dense driver does not populate Available for ^dead.
    // Leader computation must skip it without affecting optimization of ^live.
    assert_lcm_result(input, IRStatus::Changed, |ctx, op| {
        let sum = find_single_op_in(ctx, op, "live", "math.i_add").result(ctx);

        assert_eq!(
            find_single_op_in(ctx, op, "live", "pre.black_box").operand(ctx, 0),
            sum,
        );
        assert_eq!(
            find_single_op_in(ctx, op, "live", "branch.yield").operands(ctx),
            vec![sum],
        );
    })
}

#[test]
fn pre_while_condition_stays_in_before_region() -> Result<()> {
    let input = r#"
    builtin.func @f: builtin.function <(
        builtin.integer si32, builtin.integer si32,
        builtin.integer si32, cube.bool
    ) -> (builtin.integer si32)> {
      ^entry(init: builtin.integer si32, limit: builtin.integer si32, step: builtin.integer si32, enabled: cube.bool):
        result = scf.while init : builtin.integer si32 {
          ^before(iv: builtin.integer si32):
            below_limit = cmp.s_less_than (iv, limit) [] []:
                <(builtin.integer si32, builtin.integer si32) -> (cube.bool)>;
            keep_going = cube.bool_and (below_limit, enabled) [] []:
                <(cube.bool, cube.bool) -> (cube.bool)>;
            branch.condition (keep_going, iv)
        } do {
          ^body(current: builtin.integer si32):
            next = math.i_add (current, step) [] []:
                <(builtin.integer si32, builtin.integer si32) -> (builtin.integer si32)>;
            branch.yield (next)
        };
        branch.return result
    }
    "#;

    // The backedge has the previous condition available, but its expressions
    // depend on the header argument and cannot be inserted before the while.
    assert_lcm_result(input, IRStatus::Unchanged, |ctx, op| {
        let before = find_block(ctx, op, "before");
        let iv = before.deref(ctx).get_argument(0);

        let comparison = find_single_op_in(ctx, op, "before", "cmp.s_less_than");
        let conjunction = find_single_op_in(ctx, op, "before", "cube.bool_and");

        assert_eq!(comparison.operand(ctx, 0), iv);
        assert_eq!(conjunction.operand(ctx, 0), comparison.result(ctx),);
    })
}

// Leaders are not tracked in dead regions so checking `pre.black_box second;` for redundancy
// would crash
#[test]
fn pre_skips_redundant_value_uses_in_nested_dead_regions() -> Result<()> {
    let input = r#"
    builtin.func @f: builtin.function <(
        builtin.integer ui32, builtin.integer ui32
    ) -> (builtin.integer ui32)> [] {
      ^entry(a: builtin.integer ui32, b: builtin.integer ui32):
        first = math.i_add (a, b) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        second = math.i_add (a, b) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        dead = builtin.constant <cube.bool false> : cube.bool;
        dummy1 = scf.if dead : cube.bool then {
          ^dead_outer():
            dummy2 = scf.if dead : cube.bool then {
              ^dead_inner():
                pre.black_box second;
                branch.yield (dead)
            } else {
              ^dead_inner_else():
                branch.yield (dead)
            };
            branch.yield (dead)
        } else {
          ^live():
            branch.yield (dead)
        };
        branch.return second
    }
    "#;

    assert_lcm_result(input, IRStatus::Changed, |ctx, op| {
        // The second sum remains referenced by the untouched dead use.
        let sums = find_ops_in(ctx, op, "entry", "math.i_add");
        assert_eq!(sums.len(), 2);
        let first = sums[0].result(ctx);
        let second = sums[1].result(ctx);

        assert_eq!(
            find_single_op_in(ctx, op, "entry", "branch.return").operand(ctx, 0),
            first,
        );
        assert_eq!(
            find_single_op_in(ctx, op, "dead_inner", "pre.black_box").operand(ctx, 0),
            second,
        );
    })
}

#[test]
fn pre_does_not_speculate_users_of_loop_results() -> Result<()> {
    let input = r#"
    builtin.func @f: builtin.function <(
        builtin.integer ui32, builtin.integer ui32
    ) -> (builtin.integer ui32)>
        [entry_point: cube.entrypoint_abi <cube_dim: (32, 1, 1)>] {
      ^entry(init: builtin.integer ui32, factor: builtin.integer ui32):
        start = builtin.constant <cube.index 0> : cube.index;
        step = builtin.constant <cube.index 1> : cube.index;
        end = cube.read_builtin (UnitPos) : cube.index;

        result = scf.for start to end step step iter_args(init) {
          ^body(iv: cube.index, acc: builtin.integer ui32):
            next = math.i_add (acc, factor) [] []:
                <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
            branch.yield (next)
        };

        product = math.i_mul (result, factor) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        branch.return product
    }
    "#;

    // The divergent bound enables speculative motion, but `product`
    // cannot move before the operation defining `result`.
    assert_sscm_result(input, IRStatus::Unchanged, |ctx, op| {
        let loop_op = find_single_op(ctx, op, "scf.for");
        let product = find_single_op_in(ctx, op, "entry", "math.i_mul");

        assert_eq!(product.operand(ctx, 0), loop_op.result(ctx));
    })
}

#[test]
fn pre_does_not_speculate_users_of_non_deterministic_results() -> Result<()> {
    let input = r#"
    builtin.func @f: builtin.function <(
        cube.f32, builtin.integer ui32, cube.index
    ) -> (cube.f32)> [] {
      ^entry(a: cube.f32, mask: builtin.integer ui32, end: cube.index):
        start = builtin.constant <cube.index 0> : cube.index;
        step = builtin.constant <cube.index 1> : cube.index;

        looped = scf.for start to end step step iter_args(a) {
          ^body(iv: cube.index, acc: cube.f32):
            next = cmp.f_max_nan (acc, a) [] []: <(cube.f32, cube.f32) -> (cube.f32)>;
            branch.yield (next)
        };

        shuffled = plane.shuffle_xor (a, mask) [] []:
            <(cube.f32, builtin.integer ui32) -> (cube.f32)>;
        max = cmp.f_max_nan (a, shuffled) [] []: <(cube.f32, cube.f32) -> (cube.f32)>;
        sum = math.f_add (max, looped) [] []: <(cube.f32, cube.f32) -> (cube.f32)>;
        branch.return sum
    }
    "#;

    // `max` is anticipated above the loop only if `shuffled` is, and a shuffle is never moved:
    // `max` stays below the shuffle it reads.
    assert_sscm_result(input, IRStatus::Unchanged, |ctx, op| {
        let shuffle = find_single_op_in(ctx, op, "entry", "plane.shuffle_xor");
        let max = find_ops_in(ctx, op, "entry", "cmp.f_max_nan");

        assert_eq!(max.len(), 1);
        assert_eq!(max[0].operand(ctx, 1), shuffle.result(ctx));
    })
}

#[pliron_op(
    name = "pre.opaque_read",
    format = "`:` type($0)",
    interfaces = [NOpdsInterface<0>, OneResultInterface, NRegionsInterface<0>],
    verifier = "succ"
)]
#[op_traits(CanMaterialize, HasSideEffects)]
pub struct PreOpaqueRead;
// Deliberately no Deterministic interface: the result must be opaque.

#[test]
fn pre_keeps_opaque_read_and_dependents_in_polling_loop() -> Result<()> {
    let input = r#"
    builtin.func @f: builtin.function <() -> ()> [] {
      ^entry():
        zero = builtin.constant <builtin.integer <0: ui32>> : builtin.integer ui32;
        scf.while : {
          ^before():
            current = pre.opaque_read : builtin.integer ui32;
            keep_polling = cmp.i_not_equal (current, zero) [] []:
                <(builtin.integer ui32, builtin.integer ui32) -> (cube.bool)>;
            branch.condition (keep_polling)
        } do {
          ^body():
            branch.yield ()
        };
        branch.return
    }
    "#;

    assert_lcm_result(input, IRStatus::Unchanged, |ctx, op| {
        assert_eq!(find_ops(ctx, op, "pre.opaque_read").len(), 1);
        assert_eq!(find_ops(ctx, op, "cmp.i_not_equal").len(), 1);

        let read = find_single_op_in(ctx, op, "before", "pre.opaque_read");
        let comparison = find_single_op_in(ctx, op, "before", "cmp.i_not_equal");
        let condition = find_single_op_in(ctx, op, "before", "branch.condition");

        assert_eq!(comparison.operand(ctx, 0), read.result(ctx));
        assert_eq!(condition.operand(ctx, 0), comparison.result(ctx));
    })
}

// Panics on unwrap in the analysis if it fails
#[test]
fn pre_speculative_switch_with_unreachable_default() -> Result<()> {
    let input = r#"
    builtin.func @f: builtin.function <() -> ()>
        [entry_point: cube.entrypoint_abi <cube_dim: (32, 1, 1)>] {
      ^entry():
        lane = cube.read_builtin (UnitPos) : cube.index;
        selector = cube.cast (lane) [] []:
            <(cube.index) -> (builtin.integer si32)>;

        scf.switch (selector) []
            [scf_switch_cases: cube.integer_vec [<0: ui32>]]:
            <(builtin.integer si32) -> ()>
        {
          ^default():
            branch.unreachable
        }
        {
          ^case():
            branch.yield ()
        };

        branch.return
    }
    "#;

    run_sscm_on_text(input)?;
    Ok(())
}

#[test]
fn elect_cfg_loop() -> Result<()> {
    let input = r#"
 builtin.func @f: builtin.function <() -> ()> [] {
  ^entry():
   cf.branch ^header()
  ^header():
   current = plane.elect () [] []: <() -> (cube.bool)>;
   cf.branch_conditional if current ^exit() else ^body()
  ^body():
   cf.branch ^header()
  ^exit():
   branch.return
 }
 "#;

    assert_lcm_result(input, IRStatus::Unchanged, |ctx, op| {
        assert_eq!(find_ops(ctx, op, "plane.elect").len(), 1);

        let elect = find_single_op_in(ctx, op, "header", "plane.elect");
        let condition = find_single_op_in(ctx, op, "header", "cf.branch_conditional");

        assert_eq!(condition.operand(ctx, 0), elect.result(ctx));
    })?;

    assert_sscm_result(input, IRStatus::Unchanged, |ctx, op| {
        assert_eq!(find_ops(ctx, op, "plane.elect").len(), 1);

        let elect = find_single_op_in(ctx, op, "header", "plane.elect");
        let condition = find_single_op_in(ctx, op, "header", "cf.branch_conditional");

        assert_eq!(condition.operand(ctx, 0), elect.result(ctx));
    })?;

    Ok(())
}
