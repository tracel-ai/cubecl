use cubecl_ir::{dialect::memory::StoreOp, prelude::*};
use cubecl_opt::passes::stack_move::RemoveStackMoves;
use pliron::{
    graph::walkers::{IRNode, WALKCONFIG_PREORDER_FORWARD, uninterruptible::immutable::walk_op},
    irfmt::parsers::spaced,
    operation::verify_operation,
    parsable::parse_from_str,
    pass::Pass,
    result::ExpectOk,
};

fn parse_func(ctx: &mut Context, input: &str) -> Result<Ptr<Operation>> {
    let root = parse_from_str(spaced(Operation::top_level_parser()), ctx, input).expect_ok(ctx);
    verify_operation(root, ctx)?;
    Ok(root)
}

fn count_stores(ctx: &Context, root: Ptr<Operation>) -> usize {
    let mut count = 0usize;
    walk_op(
        ctx,
        &mut count,
        &WALKCONFIG_PREORDER_FORWARD,
        root,
        |ctx, count, node| {
            if let IRNode::Operation(op) = node
                && Operation::is_op::<StoreOp>(op, ctx)
            {
                *count += 1;
            }
        },
    );
    count
}

#[test]
fn remove_stack_moves_eliminates_chained_dead_moves() -> Result<()> {
    let input = r#"
      builtin.func @f: builtin.function <(cube.index) -> (cube.index)> [] {
        ^entry(x: cube.index):
          a = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          c = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          memory.store (a, x) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
          v1 = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          memory.store (b, v1) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
          v2 = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          memory.store (c, v2) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
          v3 = memory.load (c) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          branch.return v3
      }
    "#;

    let ctx = &mut Context::new();
    let root = parse_func(ctx, input)?;
    let mut analyses = AnalysisManager::default();
    RemoveStackMoves.run(root, ctx, &mut analyses)?;
    verify_operation(root, ctx)?;
    // Only the initial `memory.store (a, x)` remains; both stack moves are eliminated.
    assert_eq!(count_stores(ctx, root), 1);
    Ok(())
}

#[test]
fn remove_stack_moves_preserves_second_copy_when_merged_root_stays_live() -> Result<()> {
    let input = r#"
      builtin.func @f: builtin.function <(cube.index) -> (cube.index)> [] {
        ^entry(x: cube.index):
          a = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          c = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          memory.store (a, x) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
          v1 = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          memory.store (b, v1) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
          v2 = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          memory.store (c, v2) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
          vb = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          vc = memory.load (c) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          sum = math.i_add (vb, vc) [] []: <(cube.index, cube.index) -> (cube.index)>;
          branch.return sum
      }
    "#;

    let ctx = &mut Context::new();
    let root = parse_func(ctx, input)?;
    let mut analyses = AnalysisManager::default();
    RemoveStackMoves.run(root, ctx, &mut analyses)?;
    verify_operation(root, ctx)?;
    // `a -> b` is eliminated, while `b -> c` must remain because `b` (now `a`) is still read.
    assert_eq!(count_stores(ctx, root), 2);
    Ok(())
}

#[test]
fn remove_stack_moves_preserves_loop_copy_after_pre_loop_merge() -> Result<()> {
    let input = r#"
      builtin.func @f: builtin.function <(cube.index, cube.index, cube.index) -> (cube.index)> [] {
        ^entry(start: cube.index, end: cube.index, step: cube.index):
          a = memory.declare_variable cube.index Local, align = 4, init = cube.index 1;
          b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          c = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          v1 = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          memory.store (b, v1) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
          scf.for start to end step step iter_args() {
            ^body(i: cube.index):
              v2 = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              memory.store (c, v2) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
              memory.store (c, i) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
              branch.yield ()
          };
          vc = memory.load (c) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          branch.return vc
      }
    "#;

    let ctx = &mut Context::new();
    let root = parse_func(ctx, input)?;
    let mut analyses = AnalysisManager::default();
    RemoveStackMoves.run(root, ctx, &mut analyses)?;
    verify_operation(root, ctx)?;
    // Pre-loop `a -> b` is eliminated; the two stores inside the loop must remain.
    assert_eq!(count_stores(ctx, root), 2);
    Ok(())
}

#[test]
fn remove_stack_moves_respects_aliased_use_after_merge() -> Result<()> {
    let input = r#"
      builtin.func @f: builtin.function <(cube.index) -> (cube.index)> [] {
        ^entry(x: cube.index):
          a = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          c = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          memory.store (a, x) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
          v1 = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          memory.store (b, v1) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
          alias = cube.copy (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.ptr <cube.index, Local>)>;
          v2 = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          memory.store (c, v2) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
          va = memory.load (alias) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          vc = memory.load (c) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          sum = math.i_add (va, vc) [] []: <(cube.index, cube.index) -> (cube.index)>;
          branch.return sum
      }
    "#;

    let ctx = &mut Context::new();
    let root = parse_func(ctx, input)?;
    let mut analyses = AnalysisManager::default();
    RemoveStackMoves.run(root, ctx, &mut analyses)?;
    verify_operation(root, ctx)?;
    // `a -> b` is eliminated; `b -> c` must remain because `alias` keeps `b` (now `a`) live.
    assert_eq!(count_stores(ctx, root), 2);
    Ok(())
}

#[test]
fn chained_stack_moves_across_segments_eliminate_cleanly() -> Result<()> {
    let stages = 6usize;
    let chain_len = 2usize;
    let total_vars = stages * chain_len + 1;

    let mut body = String::new();
    for idx in 0..total_vars {
        body += &format!(
            "v{idx} = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;\n"
        );
    }
    body += "memory.store (v0, x) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;\n";

    let mut cur = 0usize;
    for stage in 0..stages {
        for _ in 0..chain_len {
            let next = cur + 1;
            body += &format!(
                "t{cur} = memory.load (v{cur}) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;\n\
                 memory.store (v{next}, t{cur}) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;\n"
            );
            cur = next;
        }
        body += &format!(
            "r{stage} = scf.if cond : cube.index then {{\n\
               ^then{stage}():\n\
                 branch.yield (x)\n\
             }} else {{\n\
               ^else{stage}():\n\
                 branch.yield (x)\n\
             }};\n"
        );
    }

    let last = total_vars - 1;
    let input = format!(
        "builtin.func @f: builtin.function <(cube.bool, cube.index) -> (cube.index)> [] {{\n\
           ^entry(cond: cube.bool, x: cube.index):\n\
             {body}\
             out = memory.load (v{last}) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;\n\
             branch.return out\n\
         }}"
    );

    let ctx = &mut Context::new();
    let root = parse_func(ctx, &input)?;
    let mut analyses = AnalysisManager::default();
    RemoveStackMoves.run(root, ctx, &mut analyses)?;
    verify_operation(root, ctx)?;
    assert_eq!(count_stores(ctx, root), 1);
    Ok(())
}
