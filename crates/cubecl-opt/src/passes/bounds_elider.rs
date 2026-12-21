use alloc::{string::String, vec::Vec};
use cubecl_ir::{dialect::memory::IndexOp, prelude::*};
use pliron::graph::walkers::{IRNode, uninterruptible::immutable::walk_op};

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
}

impl BoundsElider {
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
            let index = index_op.as_op::<IndexOp>(ctx).expect("should be an index");
            let provable = prover.prove(ctx, index_op) == BoundsVerdict::InBounds;
            if provable && index.checked(ctx) && BoundsProver::indexes_runtime_array(ctx, index_op)
            {
                index.remove_checked(ctx);
                res.ir_changed |= IRStatus::Changed;
            }
            if let Some(diagnostic) = prover.diagnose(ctx, index_op) {
                log::warn!("{}", diagnostic.to_message(&self.kernel_name));
                self.diagnostics.push(diagnostic);
            }
        }
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_ir::AddressType;
    use pliron::{
        irfmt::parsers::spaced, operation::verify_operation, parsable::parse_from_str,
        result::ExpectOk,
    };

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
