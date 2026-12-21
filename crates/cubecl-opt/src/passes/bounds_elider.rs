use alloc::{string::String, vec::Vec};
use cubecl_ir::{dialect::memory::IndexOp, prelude::*, settings::ExecutionMode};
use pliron::{
    builtin::ops::FuncOp,
    graph::walkers::{IRNode, uninterruptible::immutable::walk_op},
    opts::dce::DCEPass,
    pass::{OpPass, Passes},
};

use super::mem2reg::Mem2RegPass;
use crate::analyses::integer_range::{BoundsDiagnostic, BoundsProver, BoundsVerdict};

/// Clears the `checked` flag of indices into runtime arrays that are provably in bounds, and
/// reports indices that are provably out of bounds.
///
/// # Guarantees
/// Never fails on a provable out of bounds index and never clears the flag of an index that is
/// not provably in bounds.
pub struct BoundsElider {
    kernel_name: String,
    diagnostics: Vec<BoundsDiagnostic>,
}

impl BoundsElider {
    pub fn new(kernel_name: String) -> Self {
        Self {
            kernel_name,
            diagnostics: Vec::new(),
        }
    }

    pub fn diagnostics(&self) -> &[BoundsDiagnostic] {
        &self.diagnostics
    }

    /// Registers the elider in `passes`, to be followed by the pass that inserts bounds checks;
    /// it only runs for `Checked` and `Validate` since `Unchecked` inserts none. Locals are
    /// promoted first, because the analysis cannot see through stack slots.
    pub fn add_to(passes: &mut OpPass<FuncOp, Passes>, mode: ExecutionMode, kernel_name: String) {
        if mode != ExecutionMode::Unchecked {
            Self::add_promoted(passes, kernel_name)
        }
    }
}

impl BoundsElider {
    fn add_promoted(passes: &mut OpPass<FuncOp, Passes>, kernel_name: String) {
        passes.add_pass(Mem2RegPass);
        passes.add_pass(DCEPass);
        passes.add_pass(Self::new(kernel_name));
    }

    fn elide(ctx: &Context, prover: &mut BoundsProver, index_op: Ptr<Operation>) -> IRStatus {
        let index = index_op.as_op::<IndexOp>(ctx).expect("should be an index");
        let provable = prover.prove(ctx, index_op) == BoundsVerdict::InBounds
            && index.checked(ctx)
            && BoundsProver::indexes_runtime_array(ctx, index_op);
        match provable {
            true => Self::clear_checked(ctx, &index),
            false => IRStatus::Unchanged,
        }
    }

    fn clear_checked(ctx: &Context, index: &IndexOp) -> IRStatus {
        index.remove_checked(ctx);
        IRStatus::Changed
    }

    fn report(&mut self, ctx: &Context, prover: &mut BoundsProver, index_op: Ptr<Operation>) {
        let Some(diagnostic) = prover.diagnose(ctx, index_op) else {
            return;
        };
        log::warn!("{}", diagnostic.to_message(&self.kernel_name));
        self.diagnostics.push(diagnostic);
    }

    fn index_ops(ctx: &Context, root: Ptr<Operation>) -> Vec<Ptr<Operation>> {
        let mut ops = Vec::new();
        walk_op(ctx, &mut ops, &WALKCONFIG_ANY, root, |ctx, ops, node| {
            if let IRNode::Operation(op) = node
                && op.is_op::<IndexOp>(ctx)
            {
                ops.push(op);
            }
        });
        ops
    }
}

#[pass_name]
impl Pass for BoundsElider {
    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        _analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let mut res = PassResult::default();
        let mut prover = BoundsProver::new(ctx, op)?;
        for index_op in Self::index_ops(ctx, op) {
            res.ir_changed |= Self::elide(ctx, &mut prover, index_op);
            self.report(ctx, &mut prover, index_op);
        }
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyses::integer_range::test_support::*;
    use alloc::{boxed::Box, format};
    use cubecl_ir::{
        AddressType,
        attributes::{
            ATTR_BUFFER_BINDING, BufferBindingAttr, EntrypointAbiAttr, EntrypointInterface,
            FuncInterface,
        },
        contract::{ContractFact, LaunchContract},
        settings::Dim3,
    };
    use pliron::{
        builtin::ops::FuncOp, irfmt::parsers::spaced, operation::verify_operation,
        parsable::parse_from_str, result::ExpectOk,
    };

    const OTHER_BUFFER: &str = "cube.ptr <cube.runtime_array [cube.f32], Global <1>>";
    const CUBE_DIM: Dim3 = Dim3::new_1d(64);
    const LENGTH_OPS: &str = r#"len = cube.buffer_len buffer_0 : cube.index;
              other_len = cube.buffer_len buffer_1 : cube.index;"#;

    /// Runs the elider on a function whose first argument is buffer binding 0, with every index
    /// flagged as checked, and returns whether each index is still checked.
    fn checked_after(body: &str) -> Result<Vec<bool>> {
        run_checked(body, false)
    }

    /// Same as `checked_after`, with locals promoted first like `BoundsElider::add_to` does.
    fn checked_after_promotion(body: &str) -> Result<Vec<bool>> {
        run_checked(body, true)
    }

    fn run_checked(body: &str, promote_locals: bool) -> Result<Vec<bool>> {
        run_under(body, promote_locals, None)
    }

    /// Same as `checked_after`, for a kernel launched under a contract of `facts`.
    fn checked_under(body: &str, facts: Vec<ContractFact>) -> Result<Vec<bool>> {
        run_under(body, false, Some(LaunchContract::checked(facts)))
    }

    /// Same as `checked_under`, for a kernel that never reads the length of a buffer.
    fn checked_without_lengths(body: &str, facts: Vec<ContractFact>) -> Result<Vec<bool>> {
        run_with(
            body,
            KEEP_LOCALS,
            Some(LaunchContract::checked(facts)),
            NO_LENGTH_OPS,
        )
    }

    const KEEP_LOCALS: bool = false;
    const NO_LENGTH_OPS: &str = "";

    fn run_under(
        body: &str,
        promote_locals: bool,
        contract: Option<LaunchContract>,
    ) -> Result<Vec<bool>> {
        run_with(body, promote_locals, contract, LENGTH_OPS)
    }

    fn run_with(
        body: &str,
        promote_locals: bool,
        contract: Option<LaunchContract>,
        lengths: &str,
    ) -> Result<Vec<bool>> {
        let input = format!(
            r#"
          builtin.func @f: builtin.function <({BUFFER}, cube.index, {OTHER_BUFFER}, cube.index, cube.index, cube.index, cube.index) -> ()> [] {{
            ^entry(buf: {BUFFER}, idx: cube.index, other: {OTHER_BUFFER}, ex0: cube.index, ex1: cube.index, ex2: cube.index, ex3: cube.index):
              {lengths}
              {body}
              branch.return
          }}
        "#
        );
        let ctx = &mut Context::new();
        ctx.set_address_type(AddressType::U32);
        let root =
            parse_from_str(spaced(Operation::top_level_parser()), ctx, &input).expect_ok(ctx);
        verify_operation(root, ctx)?;
        let func = root.as_op::<FuncOp>(ctx).expect("should be a function");
        func.set_arg_attr(
            ctx,
            0,
            &ATTR_BUFFER_BINDING,
            Box::new(BufferBindingAttr::new(0, None)),
        );
        func.set_arg_attr(
            ctx,
            2,
            &ATTR_BUFFER_BINDING,
            Box::new(BufferBindingAttr::new(1, None)),
        );
        func.set_entrypoint_abi(
            ctx,
            EntrypointAbiAttr::new(CUBE_DIM, None, None, contract.filter(|it| !it.is_empty())),
        );
        let indices = BoundsElider::index_ops(ctx, root);
        for index in &indices {
            index
                .as_op::<IndexOp>(ctx)
                .expect("should be an index")
                .set_checked(ctx);
        }

        let analyses = &mut AnalysisManager::default();
        if promote_locals {
            Mem2RegPass.run(root, ctx, analyses)?;
        }
        BoundsElider::new(String::from("k")).run(root, ctx, analyses)?;

        Ok(indices
            .iter()
            .map(|index| {
                index
                    .as_op::<IndexOp>(ctx)
                    .expect("should be an index")
                    .checked(ctx)
            })
            .collect())
    }

    const BUFFER_0_NON_EMPTY: ContractFact = ContractFact::BufferNonEmpty { binding: 0 };
    const BUFFER_1_NON_EMPTY: ContractFact = ContractFact::BufferNonEmpty { binding: 1 };

    fn absolute_position_index() -> String {
        format!(
            r#"pos = cube.read_builtin (AbsolutePos) : cube.index;
              p = memory.index buf[pos] : {ELEMENT};"#
        )
    }

    #[test]
    fn elides_abs_pos_index_with_buffer_covers_grid_contract() -> Result<()> {
        let body = absolute_position_index();
        let covers = |binding| vec![ContractFact::BufferCoversGrid { binding }];
        assert_eq!(checked_under(&body, covers(0))?, [false]);
        assert_eq!(checked_under(&body, covers(1))?, [true]);
        assert_eq!(checked_after(&body)?, [true]);
        Ok(())
    }

    #[test]
    fn elides_abs_pos_index_without_a_length_op_under_covers_grid() -> Result<()> {
        let body = absolute_position_index();
        let covers = |binding| vec![ContractFact::BufferCoversGrid { binding }];
        assert_eq!(checked_without_lengths(&body, covers(0))?, [false]);
        Ok(())
    }

    #[test]
    fn keeps_abs_pos_plus_one_checked_under_covers_grid() -> Result<()> {
        let body = format!(
            r#"pos = cube.read_builtin (AbsolutePos) : cube.index;
              one = builtin.constant <cube.index 1> : cube.index;
              next = math.i_add (pos, one) [] []: {INDEX_PAIR_TO_INDEX};
              p = memory.index buf[next] : {ELEMENT};"#
        );
        let covers = vec![ContractFact::BufferCoversGrid { binding: 0 }];
        assert_eq!(checked_without_lengths(&body, covers.clone())?, [true]);
        assert_eq!(checked_under(&body, covers)?, [true]);
        Ok(())
    }

    #[test]
    fn keeps_abs_pos_index_checked_when_contract_covers_another_binding_without_a_length_op()
    -> Result<()> {
        let body = absolute_position_index();
        let covers_other = vec![ContractFact::BufferCoversGrid { binding: 1 }];
        assert_eq!(checked_without_lengths(&body, covers_other)?, [true]);
        Ok(())
    }

    fn keeps_position_index_checked_under_covers_grid_contract(position: &str) -> Result<()> {
        let body = format!(
            r#"pos = cube.read_builtin ({position}) : cube.index;
              p = memory.index buf[pos] : {ELEMENT};"#
        );
        let covers = vec![ContractFact::BufferCoversGrid { binding: 0 }];
        assert_eq!(checked_without_lengths(&body, covers)?, [true]);
        Ok(())
    }

    #[test]
    fn keeps_unit_pos_index_checked_under_covers_grid_contract() -> Result<()> {
        keeps_position_index_checked_under_covers_grid_contract("UnitPos")
    }

    #[test]
    fn keeps_cube_pos_index_checked_under_covers_grid_contract() -> Result<()> {
        keeps_position_index_checked_under_covers_grid_contract("CubePos")
    }

    #[test]
    fn keeps_narrowed_abs_pos_index_checked_under_covers_grid_contract() -> Result<()> {
        let body = format!(
            r#"pos = cube.read_builtin (AbsolutePos) : cube.index;
              narrow = cube.cast (pos) [] []: <(cube.index) -> (builtin.integer ui8)>;
              back = cube.cast (narrow) [] []: <(builtin.integer ui8) -> (cube.index)>;
              p = memory.index buf[back] : {ELEMENT};"#
        );
        let covers = vec![ContractFact::BufferCoversGrid { binding: 0 }];
        assert_eq!(checked_without_lengths(&body, covers)?, [true]);
        Ok(())
    }

    #[test]
    fn elides_constant_index_below_len_at_least_without_a_length_op() -> Result<()> {
        let body = constant_three_index();
        let at_least = |binding, min_len| vec![ContractFact::BufferLenAtLeast { binding, min_len }];
        assert_eq!(checked_without_lengths(&body, at_least(0, 4))?, [false]);
        assert_eq!(checked_without_lengths(&body, at_least(1, 4))?, [true]);
        Ok(())
    }

    #[test]
    fn keeps_constant_index_at_len_at_least_checked_without_a_length_op() -> Result<()> {
        let body = constant_three_index();
        let at_least = vec![ContractFact::BufferLenAtLeast {
            binding: 0,
            min_len: 3,
        }];
        assert_eq!(checked_without_lengths(&body, at_least)?, [true]);
        Ok(())
    }

    fn constant_three_index() -> String {
        format!(
            r#"three = builtin.constant <cube.index 3> : cube.index;
              p = memory.index buf[three] : {ELEMENT};"#
        )
    }

    #[test]
    fn elides_abs_pos_x_index_with_buffer_covers_grid_contract() -> Result<()> {
        let body = format!(
            r#"pos = cube.read_builtin (AbsolutePosX) : cube.index;
              p = memory.index buf[pos] : {ELEMENT};"#
        );
        let covers = vec![ContractFact::BufferCoversGrid { binding: 0 }];
        assert_eq!(checked_under(&body, covers)?, [false]);
        assert_eq!(checked_after(&body)?, [true]);
        Ok(())
    }

    #[test]
    fn keeps_abs_pos_index_checked_when_contract_covers_another_binding() -> Result<()> {
        let body = absolute_position_index();
        let covers_other = vec![ContractFact::BufferCoversGrid { binding: 1 }];
        assert_eq!(checked_under(&body, covers_other)?, [true]);
        Ok(())
    }

    #[test]
    fn keeps_index_checked_when_buffer_len_at_least_is_below_the_index_bound() -> Result<()> {
        let body = format!(
            r#"three = builtin.constant <cube.index 3> : cube.index;
              p = memory.index buf[three] : {ELEMENT};"#
        );
        let at_least = |min_len| {
            vec![ContractFact::BufferLenAtLeast {
                binding: 0,
                min_len,
            }]
        };
        assert_eq!(checked_under(&body, at_least(3))?, [true]);
        assert_eq!(checked_under(&body, at_least(4))?, [false]);
        Ok(())
    }

    #[test]
    fn elides_select_index_with_buffer_non_empty_contract() -> Result<()> {
        let body = select_guarded_index();
        assert_eq!(checked_under(&body, vec![BUFFER_0_NON_EMPTY])?, [false]);
        assert_eq!(checked_under(&body, vec![BUFFER_1_NON_EMPTY])?, [true]);
        assert_eq!(checked_after(&body)?, [true]);
        Ok(())
    }

    #[test]
    fn elides_const_index_with_buffer_len_at_least_contract() -> Result<()> {
        let body = format!(
            r#"three = builtin.constant <cube.index 3> : cube.index;
              p = memory.index buf[three] : {ELEMENT};"#
        );
        let at_least = |binding, min_len| vec![ContractFact::BufferLenAtLeast { binding, min_len }];
        assert_eq!(checked_under(&body, at_least(0, 4))?, [false]);
        assert_eq!(checked_under(&body, at_least(0, 3))?, [true]);
        assert_eq!(checked_under(&body, at_least(1, 4))?, [true]);
        assert_eq!(checked_after(&body)?, [true]);
        Ok(())
    }

    #[test]
    fn elides_paired_buffer_index_with_buffer_len_equal_contract() -> Result<()> {
        let body = format!(
            r#"inside = cmp.u_less_than (idx, other_len) [] []: {INDEX_PAIR_TO_BOOL};
              branch.if inside then {{
                ^then():
                  p = memory.index buf[idx] : {ELEMENT};
                  branch.yield ()
              }} else {{
                ^else():
                  branch.yield ()
              }};"#
        );
        let equal = |lhs_binding, rhs_binding| {
            vec![ContractFact::BufferLenEqual {
                lhs_binding,
                rhs_binding,
            }]
        };
        assert_eq!(checked_under(&body, equal(0, 1))?, [false]);
        assert_eq!(checked_under(&body, equal(1, 0))?, [false]);
        assert_eq!(checked_under(&body, equal(0, 2))?, [true]);
        assert_eq!(checked_after(&body)?, [true]);
        Ok(())
    }

    #[test]
    fn elides_checked_flag_on_range_loop_over_buffer_len() -> Result<()> {
        let checked = checked_after(&format!(
            r#"start = builtin.constant <cube.index 0> : cube.index;
              step = builtin.constant <cube.index 1> : cube.index;
              scf.for start to len step step iter_args() {{
                ^body(i: cube.index):
                  p = memory.index buf[i] : {ELEMENT};
                  branch.yield ()
              }};"#
        ))?;
        assert_eq!(checked, [false]);
        Ok(())
    }

    #[test]
    fn elides_checked_flag_on_index_guarded_by_buffer_len() -> Result<()> {
        let checked = checked_after(&format!(
            r#"cond = cmp.u_less_than (idx, len) [] []: <(cube.index, cube.index) -> (cube.bool)>;
              branch.if cond then {{
                ^then():
                  p = memory.index buf[idx] : {ELEMENT};
                  branch.yield ()
              }} else {{
                ^else():
                  branch.yield ()
              }};"#
        ))?;
        assert_eq!(checked, [false]);
        Ok(())
    }

    #[test]
    fn elides_checked_flag_when_guard_and_index_load_the_same_local() -> Result<()> {
        let body = format!(
            r#"slot = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              memory.store (slot, idx) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
              checked_load = memory.load (slot) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              held = memory.load (slot) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              cond = cmp.u_less_than (checked_load, len) [] []: <(cube.index, cube.index) -> (cube.bool)>;
              branch.if cond then {{
                ^then():
                  p = memory.index buf[held] : {ELEMENT};
                  branch.yield ()
              }} else {{
                ^else():
                  branch.yield ()
              }};"#
        );
        assert_eq!(checked_after(&body)?, [true]);
        assert_eq!(checked_after_promotion(&body)?, [false]);
        Ok(())
    }

    const BOOL_INDEX_INDEX: &str = "<(cube.bool, cube.index, cube.index) -> (cube.index)>";
    const INDEX_PAIR_TO_INDEX: &str = "<(cube.index, cube.index) -> (cube.index)>";
    const INDEX_PAIR_TO_BOOL: &str = "<(cube.index, cube.index) -> (cube.bool)>";

    /// Runs `body` where `len >= 1` holds, the fact a buffer contract would give.
    fn when_len_positive(body: &str) -> String {
        format!(
            r#"one = builtin.constant <cube.index 1> : cube.index;
              nonempty = cmp.u_greater_than_or_equal (len, one) [] []: {INDEX_PAIR_TO_BOOL};
              branch.if nonempty then {{
                ^nonempty_then():
                  {body}
                  branch.yield ()
              }} else {{
                ^nonempty_else():
                  branch.yield ()
              }};"#
        )
    }

    fn select_guarded_index() -> String {
        format!(
            r#"zero = builtin.constant <cube.index 0> : cube.index;
              inside = cmp.u_less_than (idx, len) [] []: {INDEX_PAIR_TO_BOOL};
              safe = cube.select (inside, idx, zero) [] []: {BOOL_INDEX_INDEX};
              p = memory.index buf[safe] : {ELEMENT};"#
        )
    }

    #[test]
    fn elides_select_guarded_index_when_len_positive() -> Result<()> {
        let checked = checked_after(&when_len_positive(&select_guarded_index()))?;
        assert_eq!(checked, [false]);
        Ok(())
    }

    #[test]
    fn keeps_select_guarded_index_checked_when_len_may_be_zero() -> Result<()> {
        let checked = checked_after(&select_guarded_index())?;
        assert_eq!(checked, [true]);
        Ok(())
    }

    #[test]
    fn elides_zero_masked_index_when_len_positive() -> Result<()> {
        let checked = checked_after(&when_len_positive(&format!(
            r#"inside = cmp.u_less_than (idx, len) [] []: {INDEX_PAIR_TO_BOOL};
                  mask = cube.cast (inside) [] []: <(cube.bool) -> (cube.index)>;
                  safe = math.i_mul (idx, mask) [] []: {INDEX_PAIR_TO_INDEX};
                  p = memory.index buf[safe] : {ELEMENT};"#
        )))?;
        assert_eq!(checked, [false]);
        Ok(())
    }

    #[test]
    fn elides_min_clamped_index_when_len_positive() -> Result<()> {
        let clamp = format!(
            r#"one_less = builtin.constant <cube.index 1> : cube.index;
              last = math.i_sub (len, one_less) [] []: {INDEX_PAIR_TO_INDEX};
              safe = cmp.u_min (idx, last) [] []: {INDEX_PAIR_TO_INDEX};
              p = memory.index buf[safe] : {ELEMENT};"#
        );
        assert_eq!(checked_after(&when_len_positive(&clamp))?, [false]);
        assert_eq!(checked_after(&clamp)?, [true]);
        Ok(())
    }

    #[test]
    fn elides_conjunction_guarded_index() -> Result<()> {
        let checked = checked_after(&format!(
            r#"zero = builtin.constant <cube.index 0> : cube.index;
              inside = cmp.u_less_than (idx, len) [] []: {INDEX_PAIR_TO_BOOL};
              not_below = cmp.u_greater_than_or_equal (len, zero) [] []: {INDEX_PAIR_TO_BOOL};
              both = cube.bool_and (not_below, inside) [] []: <(cube.bool, cube.bool) -> (cube.bool)>;
              branch.if both then {{
                ^then():
                  p = memory.index buf[idx] : {ELEMENT};
                  branch.yield ()
              }} else {{
                ^else():
                  branch.yield ()
              }};"#
        ))?;
        assert_eq!(checked, [false]);
        Ok(())
    }

    fn combined_guard(combine: &str, then_body: &str, else_body: &str) -> String {
        format!(
            r#"zero = builtin.constant <cube.index 0> : cube.index;
              inside = cmp.u_less_than (idx, len) [] []: {INDEX_PAIR_TO_BOOL};
              not_below = cmp.u_greater_than_or_equal (len, zero) [] []: {INDEX_PAIR_TO_BOOL};
              both = {combine} (not_below, inside) [] []: <(cube.bool, cube.bool) -> (cube.bool)>;
              branch.if both then {{
                ^then():
                  {then_body}
                  branch.yield ()
              }} else {{
                ^else():
                  {else_body}
                  branch.yield ()
              }};"#
        )
    }

    fn indexed() -> String {
        format!("p = memory.index buf[idx] : {ELEMENT};")
    }

    #[test]
    fn keeps_index_checked_in_else_arm_of_conjunction() -> Result<()> {
        let source = combined_guard("cube.bool_and", "", &indexed());
        assert_eq!(checked_after(&source)?, [true]);
        Ok(())
    }

    #[test]
    fn keeps_index_checked_in_then_arm_of_disjunction() -> Result<()> {
        let source = combined_guard("cube.bool_or", &indexed(), "");
        assert_eq!(checked_after(&source)?, [true]);
        Ok(())
    }

    #[test]
    fn keeps_swapped_select_checked_even_when_len_positive() -> Result<()> {
        let swapped = format!(
            r#"zero = builtin.constant <cube.index 0> : cube.index;
              outside = cmp.u_greater_than_or_equal (idx, len) [] []: {INDEX_PAIR_TO_BOOL};
              unsafe_pick = cube.select (outside, idx, zero) [] []: {BOOL_INDEX_INDEX};
              p = memory.index buf[unsafe_pick] : {ELEMENT};"#
        );
        assert_eq!(checked_after(&when_len_positive(&swapped))?, [true]);
        Ok(())
    }

    #[test]
    fn leaves_unknown_index_checked() -> Result<()> {
        let checked = checked_after(&format!("p = memory.index buf[idx] : {ELEMENT};"))?;
        assert_eq!(checked, [true]);
        Ok(())
    }

    #[test]
    fn leaves_view_of_binding_checked() -> Result<()> {
        let checked = checked_after(&format!(
            r#"view = cube.reinterpret_cast (buf) [] []: <({BUFFER}) -> ({BUFFER})>;
              cond = cmp.u_less_than (idx, len) [] []: <(cube.index, cube.index) -> (cube.bool)>;
              branch.if cond then {{
                ^then():
                  p = memory.index view[idx] : {ELEMENT};
                  branch.yield ()
              }} else {{
                ^else():
                  branch.yield ()
              }};"#
        ))?;
        assert_eq!(checked, [true]);
        Ok(())
    }

    #[test]
    fn records_warning_diagnostic_on_provable_oob() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <() -> ()> [] {
            ^entry():
              arr = memory.declare_variable cube.array [cube.f32; 2] Local, align = 4, init = cube.zero <cube.array [cube.f32; 2]>;
              c1 = builtin.constant <cube.index 1> : cube.index;
              c5 = builtin.constant <cube.index 5> : cube.index;
              p1 = memory.index arr[c1] : cube.ptr <cube.f32, Local>;
              p5 = memory.index arr[c5] : cube.ptr <cube.f32, Local>;
              branch.return
          }
        "#;
        let ctx = &mut Context::new();
        ctx.set_address_type(AddressType::U32);
        let root = parse_from_str(spaced(Operation::top_level_parser()), ctx, input).expect_ok(ctx);
        verify_operation(root, ctx)?;

        let mut elider = BoundsElider::new(String::from("k"));
        let res = elider.run(root, ctx, &mut AnalysisManager::default())?;

        assert_eq!(res.ir_changed, IRStatus::Unchanged);
        assert_eq!(elider.diagnostics().len(), 1);
        assert_eq!(elider.diagnostics()[0].length, Some(2));
        Ok(())
    }

    const ZERO: &str = "zero";
    const STEP: &str = "step";
    const MODULUS: &str = "modulus";
    const OFFSET: &str = "offset";
    const REM: &str = "rem";
    const DIVISIBLE: &str = "divisible";
    const I: &str = "i";
    const EX2: &str = "ex2";
    const EX3: &str = "ex3";
    const EX0: &str = "ex0";
    const EX1: &str = "ex1";
    const TEN: &str = "ten";
    const IDX: &str = "idx";
    const BACK: &str = "back";
    const VALUE_4: i128 = 4;

    /// `for i in 0..len step 4 { buf[i + offset] }` where `len` is a multiple of `length_modulus`.
    fn vectorized_loop(length_modulus: i128, offset: i128) -> String {
        let setup = [
            constant(ZERO, VALUE_0),
            constant(STEP, VALUE_4),
            constant(MODULUS, length_modulus),
            constant(OFFSET, offset),
            arithmetic(REM, U_REM, LEN, MODULUS),
            compare(DIVISIBLE, I_EQUAL, REM, ZERO),
        ]
        .join("\n");
        let looped = format!(
            r#"scf.for zero to len step step iter_args() {{
                ^body(i: cube.index):
                  {}
                  p = memory.index buf[at] : {ELEMENT};
                  branch.yield ()
              }};"#,
            arithmetic(AT, I_ADD, I, OFFSET)
        );
        format!("{setup}\n{}", guarded(&["divisible"], &looped))
    }

    #[test]
    fn elides_vectorized_loop_offset_using_divisibility() -> Result<()> {
        assert_eq!(checked_after(&vectorized_loop(LANES, LAST_LANE))?, [false]);
        Ok(())
    }

    #[test]
    fn keeps_vectorized_loop_offset_checked_when_length_is_not_divisible() -> Result<()> {
        assert_eq!(
            checked_after(&vectorized_loop(HALF_LANES, LAST_LANE))?,
            [true]
        );
        assert_eq!(checked_after(&vectorized_loop(LANES, NEXT_LANE))?, [true]);
        Ok(())
    }

    #[test]
    fn elides_2d_tiled_index_with_shape_bounds() -> Result<()> {
        assert_eq!(
            checked_after(&tiled_index(U_LESS_THAN, [EX0, EX1, EX2, EX3]))?,
            [false]
        );
        Ok(())
    }

    #[test]
    fn keeps_2d_tiled_index_checked_when_col_may_reach_stride() -> Result<()> {
        assert_eq!(
            checked_after(&tiled_index(U_LESS_THAN_OR_EQUAL, [EX0, EX1, EX2, EX3]))?,
            [true]
        );
        Ok(())
    }

    #[test]
    fn keeps_wrapping_affine_index_checked() -> Result<()> {
        let back = [
            compare(BELOW, U_LESS_THAN, EX0, LEN),
            arithmetic(BACK, I_SUB, EX0, EX1),
        ]
        .join("\n");
        let read = |index: &str| format!("p = memory.index buf[{index}] : {ELEMENT};");
        let source = format!("{back}\n{}", guarded(&[BELOW], &read(BACK)));
        assert_eq!(checked_after(&source)?, [true]);
        let shifted = [
            constant(TEN, VALUE_10),
            arithmetic(SHIFTED, I_ADD, EX0, TEN),
            compare(BELOW, U_LESS_THAN, SHIFTED, LEN),
        ]
        .join("\n");
        let source = format!("{shifted}\n{}", guarded(&[BELOW], &read(EX0)));
        assert_eq!(checked_after(&source)?, [true]);
        Ok(())
    }

    #[test]
    fn keeps_index_checked_under_signed_guard_on_unsigned_values() -> Result<()> {
        let source = format!(
            "{}\n{}",
            compare(BELOW, S_LESS_THAN, IDX, LEN),
            guarded(&[BELOW], &indexed())
        );
        assert_eq!(checked_after(&source)?, [true]);
        Ok(())
    }
}
