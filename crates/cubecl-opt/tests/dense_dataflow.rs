use std::{cell::Cell, collections::HashSet};

use cubecl_ir::prelude::*;
use cubecl_opt::analyses::dataflow_solver::{
    ChangeResult, DataflowSolver, ProgramPoint, ReadRef, SolverConfig, WriteRef,
    dead_code::DeadCodeAnalysis,
    dense::{DenseBackward, DenseBackwardDataflowAnalysis, DenseLattice, LatticeValue},
};
use pliron::{
    irfmt::parsers::spaced, linked_list::ContainsLinkedList, operation::verify_operation,
    parsable::parse_from_str, printable::Printable, result::ExpectOk,
};

#[derive(Default, PartialEq)]
struct ReachesAdd(bool);

impl Printable for ReachesAdd {
    fn fmt(
        &self,
        _: &Context,
        _: &pliron::printable::State,
        f: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl LatticeValue for ReachesAdd {
    fn meet(&mut self, other: &Self) -> ChangeResult {
        if !self.0 && other.0 {
            self.0 = true;
            ChangeResult::Changed
        } else {
            ChangeResult::Unchanged
        }
    }
}

struct ReachesAddBackward;

impl DenseBackwardDataflowAnalysis for ReachesAddBackward {
    type LatticeValue = ReachesAdd;

    fn visit_operation(
        _: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        op: Ptr<Operation>,
        after: &ReadRef<DenseLattice<ReachesAdd>>,
        before: &WriteRef<DenseLattice<ReachesAdd>>,
    ) -> Result<()> {
        let reaches_add = Operation::is_op::<cubecl_ir::dialect::math::IAddOp>(op, ctx)
            || (after != before && after.deref().value().0);
        solver.update_state(ctx, before, |state| state.meet(&ReachesAdd(reaches_add)));
        Ok(())
    }

    fn set_to_exit_state(
        _: &DenseBackward<Self>,
        _: &DataflowSolver,
        _: &Context,
        _: &WriteRef<DenseLattice<ReachesAdd>>,
    ) {
    }
}

/// The adds reachable from a point.
#[derive(Default, PartialEq)]
struct ReachedAdds(HashSet<Ptr<Operation>>);

impl Printable for ReachedAdds {
    fn fmt(
        &self,
        _: &Context,
        _: &pliron::printable::State,
        f: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result {
        write!(f, "{} adds", self.0.len())
    }
}

impl LatticeValue for ReachedAdds {
    fn meet(&mut self, other: &Self) -> ChangeResult {
        let len = self.0.len();
        self.0.extend(other.0.iter().copied());
        match self.0.len() == len {
            true => ChangeResult::Unchanged,
            false => ChangeResult::Changed,
        }
    }
}

#[derive(Default)]
struct ReachedAddsBackward {
    visits: Cell<usize>,
}

impl DenseBackwardDataflowAnalysis for ReachedAddsBackward {
    type LatticeValue = ReachedAdds;

    fn visit_operation(
        this: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        op: Ptr<Operation>,
        after: &ReadRef<DenseLattice<ReachedAdds>>,
        before: &WriteRef<DenseLattice<ReachedAdds>>,
    ) -> Result<()> {
        this.visits.set(this.visits.get() + 1);
        let mut reached = match after == before {
            true => HashSet::new(),
            false => after.deref().value().0.clone(),
        };
        if Operation::is_op::<cubecl_ir::dialect::math::IAddOp>(op, ctx) {
            reached.insert(op);
        }
        solver.update_state(ctx, before, |state| state.meet(&ReachedAdds(reached)));
        Ok(())
    }

    fn set_to_exit_state(
        _: &DenseBackward<Self>,
        _: &DataflowSolver,
        _: &Context,
        _: &WriteRef<DenseLattice<ReachedAdds>>,
    ) {
    }
}

/// A function whose entry block holds `branches` branches in a row, each adding in its `then`.
fn branches_in_a_row(branches: usize) -> String {
    let index = "cube.index";
    let add = format!("[] []: <({index}, {index}) -> ({index})>");
    let mut body = format!(
        "cond = cmp.u_less_than (arg, other) [] []: <({index}, {index}) -> (cube.bool)>;\n"
    );
    for branch in 0..branches {
        body += &format!(
            "r{branch} = scf.if cond : {index} then {{
               ^then{branch}():
                 sum{branch} = math.i_add (arg, other) {add};
                 branch.yield (sum{branch})
             }} else {{
               ^else{branch}():
                 branch.yield (arg)
             }};\n"
        );
    }
    let last = branches - 1;
    format!(
        "builtin.func @f: builtin.function <({index}, {index}) -> ({index})> [] {{
           ^entry(arg: {index}, other: {index}):
             {body}
             branch.return r{last}
         }}"
    )
}

#[test]
fn dense_backward_visits_each_op_once_when_no_loop_feeds_it() -> Result<()> {
    let branches = 64;
    let input = branches_in_a_row(branches);
    let ctx = &mut Context::new();
    let root = parse_from_str(spaced(Operation::top_level_parser()), ctx, &input).expect_ok(ctx);
    verify_operation(root, ctx)?;
    // The function, the comparison, each branch's add and two yields, and the return.
    let ops = 1 + 1 + 3 * branches + 1;

    // Liveness converges first, as PRE runs it, so no block turning live wakes the analysis.
    let mut solver = DataflowSolver::new(SolverConfig::default());
    solver.load(DeadCodeAnalysis::default());
    solver.initialize_and_run(ctx, root)?;
    solver.load(DenseBackward::new(ReachedAddsBackward::default()));
    solver.initialize_filtered_and_run(ctx, root, |analysis| {
        analysis.is::<DenseBackward<ReachedAddsBackward>>()
    })?;

    let analysis = solver
        .get_analysis::<DenseBackward<ReachedAddsBackward>>()
        .expect("the analysis should be loaded");
    assert_eq!(analysis.visits.get(), ops);
    Ok(())
}

#[test]
fn dense_backward_revisits_a_branch_when_its_region_becomes_executable() -> Result<()> {
    let input = r#"
      builtin.func @f: builtin.function <(cube.index, cube.index) -> (cube.index)> [] {
        ^entry(arg: cube.index, other: cube.index):
          cond = cmp.u_less_than (arg, other) [] []: <(cube.index, cube.index) -> (cube.bool)>;
          result = scf.if cond : cube.index then {
            ^then():
              sum = math.i_add (arg, arg) [] []: <(cube.index, cube.index) -> (cube.index)>;
              branch.yield (sum)
          } else {
            ^else():
              branch.yield (arg)
          };
          branch.return result
      }
    "#;
    let ctx = &mut Context::new();
    let root = parse_from_str(spaced(Operation::top_level_parser()), ctx, input).expect_ok(ctx);
    verify_operation(root, ctx)?;
    let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
    let branch = entry.deref(ctx).iter(ctx).nth(1).unwrap();
    let before_branch = ProgramPoint::before_op(ctx, branch);

    let mut solver = DataflowSolver::new(SolverConfig::default());
    solver.load(DenseBackward::new(ReachesAddBackward));
    solver.initialize_and_run(ctx, root)?;

    let lattice = solver
        .lookup_state::<DenseLattice<ReachesAdd>>(before_branch)
        .unwrap();
    assert!(lattice.deref().value().0);
    Ok(())
}
