use cubecl_ir::{dialect::memory::StoreOp, prelude::*};
use cubecl_opt::{
    analyses::{
        dataflow_solver::{
            DataflowSolver, ProgramPoint, SolverConfig,
            pointer_liveness::{LivenessLattice, PointerLivenessAnalysis},
        },
        liveness::PointerLiveness,
        slices::get_value_transitive_users,
    },
    passes::stack_move::RemoveStackMoves,
};
use pliron::{
    graph::walkers::{IRNode, WALKCONFIG_PREORDER_FORWARD, uninterruptible::immutable::walk_op},
    irfmt::parsers::spaced,
    linked_list::ContainsLinkedList,
    operation::verify_operation,
    parsable::parse_from_str,
    pass::{Analysis, Pass},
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
fn straight_line_liveness_distinguishes_before_and_after_last_use() -> Result<()> {
    let input = r#"
      builtin.func @f: builtin.function <(cube.index) -> (cube.index)> [] {
        ^entry(x: cube.index):
          a = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          memory.store (a, x) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
          va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          memory.store (b, va) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
          vb = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          branch.return vb
      }
    "#;

    let ctx = &mut Context::new();
    let root = parse_func(ctx, input)?;
    let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
    let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
    let a = ops[0].deref(ctx).get_result(0);
    let b = ops[1].deref(ctx).get_result(0);
    let store_a = ops[2];
    let load_a = ops[3];
    let store_b = ops[4];
    let load_b = ops[5];

    let liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
    assert!(liveness.is_live_after(ctx, store_a, a));
    assert!(!liveness.is_live_after(ctx, load_a, a));
    assert!(liveness.is_live_after(ctx, load_a, b));
    assert!(liveness.is_live_after(ctx, store_b, b));
    assert!(!liveness.is_live_after(ctx, load_b, b));
    Ok(())
}

#[test]
fn scf_if_propagates_post_branch_liveness_without_leaking_between_arms() -> Result<()> {
    let input = r#"
      builtin.func @f: builtin.function <(cube.bool, cube.index) -> (cube.index)> [] {
        ^entry(cond: cube.bool, x: cube.index):
          a = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          c = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          memory.store (a, x) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
          memory.store (c, x) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
          r = scf.if cond : cube.index then {
            ^then():
              va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              memory.store (b, va) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
              vb = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              branch.yield (vb)
          } else {
            ^else():
              va_else = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              branch.yield (va_else)
          };
          vc = memory.load (c) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          sum = math.i_add (r, vc) [] []: <(cube.index, cube.index) -> (cube.index)>;
          branch.return sum
      }
    "#;

    let ctx = &mut Context::new();
    let root = parse_func(ctx, input)?;
    let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
    let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
    let a = ops[0].deref(ctx).get_result(0);
    let c = ops[2].deref(ctx).get_result(0);
    let if_op = ops[5];
    let then_block = if_op
        .deref(ctx)
        .get_region(0)
        .deref(ctx)
        .get_head()
        .unwrap();
    let then_load_a = then_block.deref(ctx).iter(ctx).next().unwrap();

    let liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
    assert!(!liveness.is_live_after(ctx, then_load_a, a));
    assert!(liveness.is_live_after(ctx, then_load_a, c));
    assert!(!liveness.is_live_after(ctx, if_op, a));
    assert!(liveness.is_live_after(ctx, if_op, c));
    Ok(())
}

#[test]
fn scf_for_keeps_loop_carried_source_live_across_iterations() -> Result<()> {
    let input = r#"
      builtin.func @f: builtin.function <(cube.index, cube.index, cube.index) -> (cube.index)> [] {
        ^entry(start: cube.index, end: cube.index, step: cube.index):
          a = memory.declare_variable cube.index Local, align = 4, init = cube.index 7;
          b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          scf.for start to end step step iter_args() {
            ^body(i: cube.index):
              va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              memory.store (b, va) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
              memory.store (b, i) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
              branch.yield ()
          };
          vb = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          branch.return vb
      }
    "#;

    let ctx = &mut Context::new();
    let root = parse_func(ctx, input)?;
    let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
    let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
    let a = ops[0].deref(ctx).get_result(0);
    let for_op = ops[2];
    let body = for_op
        .deref(ctx)
        .get_region(0)
        .deref(ctx)
        .get_head()
        .unwrap();
    let load_a = body.deref(ctx).iter(ctx).next().unwrap();

    let liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
    assert!(liveness.is_live_after(ctx, load_a, a));

    let mut analyses = AnalysisManager::default();
    RemoveStackMoves.run(root, ctx, &mut analyses)?;
    assert_eq!(count_stores(ctx, root), 2);
    Ok(())
}

#[test]
fn scf_while_keeps_condition_pointer_live_across_body() -> Result<()> {
    let input = r#"
      builtin.func @f: builtin.function <(cube.bool, cube.index) -> (cube.index)> [] {
        ^entry(cond: cube.bool, x: cube.index):
          a = memory.declare_variable cube.index Local, align = 4, init = cube.index 1;
          b = memory.declare_variable cube.index Local, align = 4, init = cube.index 2;
          y = scf.while x : cube.index {
            ^before(v: cube.index):
              va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              sum = math.i_add (v, va) [] []: <(cube.index, cube.index) -> (cube.index)>;
              branch.condition (cond, sum)
          } do {
            ^after(v2: cube.index):
              memory.store (b, v2) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
              vb = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              branch.yield (vb)
          };
          branch.return y
      }
    "#;

    let ctx = &mut Context::new();
    let root = parse_func(ctx, input)?;
    let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
    let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
    let a = ops[0].deref(ctx).get_result(0);
    let while_op = ops[2];
    let after_block = while_op
        .deref(ctx)
        .get_region(1)
        .deref(ctx)
        .get_head()
        .unwrap();
    let after_store_b = after_block.deref(ctx).iter(ctx).next().unwrap();

    let liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
    assert!(liveness.is_live_after(ctx, after_store_b, a));
    Ok(())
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
fn update_in_place_propagates_new_use_across_segments_and_branches() -> Result<()> {
    let input = r#"
      builtin.func @f: builtin.function <(cube.bool) -> (cube.index)> [] {
        ^entry(cond: cube.bool):
          a = memory.declare_variable cube.index Local, align = 4, init = cube.index 1;
          b = memory.declare_variable cube.index Local, align = 4, init = cube.index 2;
          r = scf.if cond : cube.index then {
            ^then():
              vb = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              branch.yield (vb)
          } else {
            ^else():
              c0 = builtin.constant <cube.index 0> : cube.index;
              branch.yield (c0)
          };
          branch.return r
      }
    "#;

    let ctx = &mut Context::new();
    let root = parse_func(ctx, input)?;
    let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
    let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
    let a = ops[0].deref(ctx).get_result(0);
    let b = ops[1].deref(ctx).get_result(0);
    let decl_b = ops[1];

    let mut liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
    assert!(!liveness.is_live_after(ctx, decl_b, a));

    let affected = get_value_transitive_users(ctx, b);
    b.replace_all_uses_with(ctx, &a);
    liveness.update_in_place(ctx, affected);
    assert!(liveness.is_live_after(ctx, decl_b, a));
    Ok(())
}

#[test]
fn large_chained_stack_moves_across_segments_eliminate_cleanly() -> Result<()> {
    let stages = 16usize;
    let chain_len = 128usize;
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

#[test]
fn pointer_liveness_omits_interior_segment_lattices() -> Result<()> {
    let input = r#"
      builtin.func @f: builtin.function <(cube.index) -> (cube.index)> [] {
        ^entry(x: cube.index):
          a = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
          memory.store (a, x) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
          va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          memory.store (b, va) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
          vb = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
          branch.return vb
      }
    "#;

    let ctx = &mut Context::new();
    let root = parse_func(ctx, input)?;
    let mut solver = DataflowSolver::new(SolverConfig::default());
    solver.load(PointerLivenessAnalysis::default());
    solver.initialize_and_run(ctx, root)?;

    let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
    let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
    assert!(
        solver
            .lookup_state::<LivenessLattice>(ProgramPoint::at_block_start(ctx, entry))
            .is_some()
    );
    assert!(
        solver
            .lookup_state::<LivenessLattice>(ProgramPoint::at_block_end(ctx, entry))
            .is_some()
    );
    for &op in &ops[1..] {
        assert!(
            solver
                .lookup_state::<LivenessLattice>(ProgramPoint::before_op(ctx, op))
                .is_none()
        );
    }
    Ok(())
}
