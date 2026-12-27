use cubecl_ir::{
    dialect::{OperationPtrExt, matrix},
    prelude::*,
};
use cubecl_opt::passes::sink_loads::SinkMatrixLoadsPass;
use pliron::{
    irbuild::IRStatus,
    irfmt::parsers::spaced,
    linked_list::ContainsLinkedList,
    operation::verify_operation,
    parsable::parse_from_str,
    pass::{AnalysisManager, Pass},
    result::ExpectOk,
};

const LINE: &str = "vector.vector <8 x cube.bf16>";
const FRAGMENT: &str = "cube.matrix A<Plane, cube.bf16, 8x8x8, RowMajor>";
const SUM: &str = "cube.matrix Accumulator<Plane, cube.f32, 8x8x8, RowMajor>";

fn declare_fragment(name: &str) -> String {
    format!("{name} = memory.declare_variable {FRAGMENT} Local, align = 2, init = ;")
}

fn load(fragment: &str, from: &str) -> String {
    format!(
        "matrix.load ({fragment}, {from}, stride) [] [matrix_load_layout: matrix.layout RowMajor]: \
         <(cube.ptr <{FRAGMENT}, Local>, cube.ptr <{LINE}, Shared>, builtin.integer ui32) -> ()>;"
    )
}

fn product(lhs: &str, rhs: &str) -> String {
    format!(
        "matrix.multiply_accumulate ({lhs}, {rhs}, sum, sum) [] []: \
         <(cube.ptr <{FRAGMENT}, Local>, cube.ptr <{FRAGMENT}, Local>, \
         cube.ptr <{SUM}, Local>, cube.ptr <{SUM}, Local>) -> ()>;"
    )
}

fn store(to: &str) -> String {
    format!("memory.store ({to}, line) [] []: <(cube.ptr <{LINE}, Shared>, {LINE}) -> ()>;")
}

fn sync(scope: &str) -> String {
    format!("sync.sync () [] [sync_sync_scope: cube.sync_scope {scope}]: <() -> ()>;")
}

/// The block's ops after the pass ran over `body`, and whether the pass said it changed them. The
/// body follows the declarations of two stages, of a line in each, of three fragments and a sum.
fn sink(ctx: &mut Context, body: &str) -> (Vec<Ptr<Operation>>, IRStatus) {
    let stage = |name: &str| {
        format!(
            "{name} = memory.declare_variable cube.array [{LINE}; 512] Shared, align = 128, init = ;"
        )
    };
    let line_of = |name: &str, stage: &str, at: &str| {
        format!("{name} = memory.index {stage}[{at}] : cube.ptr <{LINE}, Shared>;")
    };
    let input = [
        format!(
            "builtin.module @root {{ ^module_block():
             builtin.func @callee: builtin.function <() -> ()> [] {{ ^entry(): branch.return }};
             builtin.func @kernel: builtin.function
               <(cube.bool, cube.index, cube.index, builtin.integer ui32, cube.f32, {LINE}) -> ()> [] {{
             ^entry(cond: cube.bool, here: cube.index, there: cube.index,
                    stride: builtin.integer ui32, value: cube.f32, line: {LINE}):"
        ),
        stage("staged"),
        stage("other_stage"),
        line_of("source", "staged", "here"),
        line_of("same_stage_line", "staged", "there"),
        line_of("other_stage_line", "other_stage", "here"),
        declare_fragment("lhs"),
        declare_fragment("rhs"),
        declare_fragment("unrelated"),
        format!("sum = memory.declare_variable {SUM} Local, align = 4, init = ;"),
        body.to_string(),
        "branch.return } }".to_string(),
    ]
    .join("\n");
    let module = parse_from_str(spaced(Operation::top_level_parser()), ctx, &input).expect_ok(ctx);
    verify_operation(module, ctx).expect_ok(ctx);
    let changed = SinkMatrixLoadsPass
        .run(module, ctx, &mut AnalysisManager::default())
        .expect_ok(ctx)
        .ir_changed;
    verify_operation(module, ctx).expect_ok(ctx);
    let functions = block_ops(ctx, module);
    (block_ops(ctx, functions[1]), changed)
}

fn block_ops(ctx: &Context, op: Ptr<Operation>) -> Vec<Ptr<Operation>> {
    let block = op.deref(ctx).get_region(0).deref(ctx).get_head();
    block.expect("a block").deref(ctx).iter(ctx).collect()
}

fn is_product(ctx: &Context, op: &Ptr<Operation>) -> bool {
    op.is_op::<matrix::MultiplyAccumulateOp>(ctx)
}

/// Whether the load of `lhs` ends up right before the first of the two products that read it, with
/// `between` written between the two.
fn sinks_past(between: &str) -> bool {
    let ctx = &mut Context::default();
    let body = [
        load("lhs", "source"),
        between.into(),
        product("lhs", "rhs"),
        product("lhs", "rhs"),
    ];
    let (ops, _) = sink(ctx, &body.join("\n"));
    let load = ops.iter().position(|op| op.is_op::<matrix::LoadOp>(ctx));
    let last_product = ops.iter().rposition(|op| is_product(ctx, op));
    load.map(|at| at + 2) == last_product
}

#[test]
fn a_load_sinks_past_a_product_over_other_fragments() {
    assert!(sinks_past(&product("unrelated", "rhs")));
}

#[test]
fn a_load_sinks_past_a_store_to_another_stage() {
    assert!(sinks_past(&store("other_stage_line")));
}

#[test]
fn a_load_sinks_past_a_declaration() {
    assert!(sinks_past(&declare_fragment("late")));
}

#[test]
fn a_load_stays_above_a_store_to_the_line_it_reads() {
    assert!(!sinks_past(&store("source")));
}

/// The two lines are at runtime offsets of one stage, which may be the same.
#[test]
fn a_load_stays_above_a_store_elsewhere_in_its_stage() {
    assert!(!sinks_past(&store("same_stage_line")));
}

#[test]
fn a_load_stays_above_a_cube_barrier() {
    assert!(!sinks_past(&sync("Cube")));
}

#[test]
fn a_load_stays_above_a_plane_barrier() {
    assert!(!sinks_past(&sync("Plane")));
}

#[test]
fn a_load_stays_above_a_scheduler_fence() {
    assert!(!sinks_past("sync.schedule_barrier () [] []: <() -> ()>;"));
}

#[test]
fn a_load_stays_above_a_call() {
    assert!(!sinks_past("branch.call @callee () : () -> ();"));
}

#[test]
fn a_load_stays_above_a_branch_that_touches_nothing() {
    assert!(!sinks_past(
        "unused = scf.if cond : cube.index then { ^then(): branch.yield (here) }
         else { ^else(): branch.yield (there) };"
    ));
}

#[test]
fn a_load_stays_above_what_overwrites_its_fragment() {
    let fill = format!(
        "matrix.fill (lhs, value) [] []: <(cube.ptr <{FRAGMENT}, Local>, cube.f32) -> ()>;"
    );
    assert!(!sinks_past(&fill));
}

/// A fragment one product reads is held across no other wherever it loads.
#[test]
fn a_load_one_op_reads_changes_nothing() {
    let ctx = &mut Context::default();
    let (_, changed) = sink(
        ctx,
        &[
            load("lhs", "source"),
            product("unrelated", "rhs"),
            product("lhs", "rhs"),
        ]
        .join("\n"),
    );
    assert_eq!(changed, IRStatus::Unchanged);
}

#[test]
fn a_load_no_op_reads_changes_nothing() {
    let ctx = &mut Context::default();
    let (_, changed) = sink(
        ctx,
        &[load("lhs", "source"), product("rhs", "unrelated")].join("\n"),
    );
    assert_eq!(changed, IRStatus::Unchanged);
}

#[test]
fn a_load_next_to_its_reader_changes_nothing() {
    let ctx = &mut Context::default();
    let (_, changed) = sink(
        ctx,
        &[
            load("lhs", "source"),
            product("lhs", "rhs"),
            product("lhs", "rhs"),
        ]
        .join("\n"),
    );
    assert_eq!(changed, IRStatus::Unchanged);
}

#[test]
fn loads_with_one_first_reader_keep_their_order() {
    let ctx = &mut Context::default();
    let (ops, _) = sink(
        ctx,
        &[
            load("lhs", "source"),
            load("rhs", "other_stage_line"),
            product("unrelated", "unrelated"),
            product("lhs", "rhs"),
            product("lhs", "rhs"),
        ]
        .join("\n"),
    );
    let last_product = ops.iter().rposition(|op| is_product(ctx, op));
    let first_reader = last_product.expect("a product") - 1;
    let product = ops[first_reader].as_op::<matrix::MultiplyAccumulateOp>(ctx);
    let product = product.expect("a product");
    let loaded: Vec<_> = ops[first_reader - 2..first_reader]
        .iter()
        .map(|op| op.as_op::<matrix::LoadOp>(ctx).map(|load| load.matrix(ctx)))
        .collect();
    assert_eq!(loaded, [Some(product.mat_a(ctx)), Some(product.mat_b(ctx))]);
}
