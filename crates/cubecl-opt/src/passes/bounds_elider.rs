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
    use alloc::{boxed::Box, format};
    use cubecl_ir::{
        AddressType,
        attributes::{ATTR_BUFFER_BINDING, BufferBindingAttr, FuncInterface},
    };
    use pliron::{
        builtin::ops::FuncOp, irfmt::parsers::spaced, operation::verify_operation,
        parsable::parse_from_str, result::ExpectOk,
    };

    const BUFFER: &str = "cube.ptr <cube.runtime_array [cube.f32], Global <0>>";
    const ELEMENT: &str = "cube.ptr <cube.f32, Global <0>>";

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
        let input = format!(
            r#"
          builtin.func @f: builtin.function <({BUFFER}, cube.index) -> ()> [] {{
            ^entry(buf: {BUFFER}, idx: cube.index):
              len = cube.buffer_len buffer_0 : cube.index;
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
              other = cmp.u_greater_than_or_equal (len, zero) [] []: {INDEX_PAIR_TO_BOOL};
              both = cube.bool_and (other, inside) [] []: <(cube.bool, cube.bool) -> (cube.bool)>;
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
              other = cmp.u_greater_than_or_equal (len, zero) [] []: {INDEX_PAIR_TO_BOOL};
              both = {combine} (other, inside) [] []: <(cube.bool, cube.bool) -> (cube.bool)>;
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
}
