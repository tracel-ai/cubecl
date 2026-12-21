use alloc::{format, string::String, vec::Vec};
use cubecl_ir::{
    attributes::{ATTR_BUFFER_BINDING, BufferBindingAttr, FuncInterface},
    dialect::{OperationPtrExt, general::BufferLenOp, memory::IndexOp},
    interfaces::{
        TypedExt,
        aliasing::{AliasingOp, PointerExt},
    },
    prelude::*,
    types::{ArrayType, RuntimeArrayType},
};
use pliron::{
    builtin::ops::FuncOp,
    graph::walkers::{IRNode, uninterruptible::immutable::walk_op},
    location::Location,
    printable::Printable,
};

use super::{
    analyzer::{IntegerRangeAnalysis, IntegerRangeAnalyzer},
    domain::{IntDomain, IntRange},
    refiner::PredicateRefiner,
};
use crate::analyses::dataflow_solver::{DataflowSolver, SolverConfig, dead_code::Executable};

/// What the analysis proves about an index into an array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundsVerdict {
    /// Every value the index can take is below the length.
    InBounds,
    /// Every value the index can take is outside the array.
    OutOfBounds,
    Unknown,
}

/// A provable out-of-bounds index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundsDiagnostic {
    pub index: IntRange,
    /// The length of the array, or `None` when it is only known at runtime.
    pub length: Option<usize>,
    /// Where the index is in the source, when the kernel carries debug info.
    pub location: Option<String>,
}

/// Proves indices of `memory.index` ops against the length of the array they index.
///
/// Runtime arrays are compared with the length of their binding, as `CheckedIo` does. Static
/// arrays are compared with the length in their type, and only when the base is the allocation
/// itself.
pub struct BoundsProver {
    solver: DataflowSolver,
    refiner: PredicateRefiner,
    lengths: Vec<(usize, Value)>,
}

#[derive(Clone, Copy, Debug)]
enum ArrayLength {
    Static(usize),
    Runtime { binding: usize },
}

impl BoundsVerdict {
    /// The verdict for an index in `index` into an array whose length is in `length`.
    pub fn of_ranges(index: &IntRange, length: &IntRange) -> Self {
        match (
            index.min >= 0 && index.max < length.min,
            index.max < 0 || index.min >= length.max,
        ) {
            (true, _) => Self::InBounds,
            (_, true) => Self::OutOfBounds,
            _ => Self::Unknown,
        }
    }

    /// The verdict both agree on, `Unknown` when they differ.
    pub fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unknown, verdict) | (verdict, Self::Unknown) => verdict,
            (left, right) if left == right => left,
            _ => Self::Unknown,
        }
    }
}

impl BoundsDiagnostic {
    pub fn to_message(&self, kernel_name: &str) -> String {
        let length = match self.length {
            Some(length) => format!("length {length}"),
            None => String::from("its runtime length"),
        };
        let location = match &self.location {
            Some(location) => format!(" at {location}"),
            None => String::new(),
        };
        format!(
            "index in [{}, {}] is out of bounds for an array of {length} in kernel {kernel_name}{location}",
            self.index.min, self.index.max
        )
    }
}

impl BoundsProver {
    /// Runs the range analysis over everything under `root`.
    pub fn new(ctx: &Context, root: Ptr<Operation>) -> Result<Self> {
        let mut solver = DataflowSolver::new(SolverConfig::default());
        solver.load(IntegerRangeAnalysis::default());
        solver.initialize_and_run(ctx, root)?;
        let mut refiner = PredicateRefiner::default();
        refiner.collect(ctx, root, &|value| {
            IntegerRangeAnalyzer::domain_of(&solver, ctx, value)
        });
        Ok(Self {
            solver,
            refiner,
            lengths: Self::buffer_lengths(ctx, root),
        })
    }

    pub fn prove(&mut self, ctx: &Context, op: Ptr<Operation>) -> BoundsVerdict {
        self.assess(ctx, op)
            .map_or(BoundsVerdict::Unknown, |(verdict, _)| verdict)
    }

    /// The diagnostic of `op` when it is a reachable index that is provably out of bounds.
    pub fn diagnose(&mut self, ctx: &Context, op: Ptr<Operation>) -> Option<BoundsDiagnostic> {
        let (verdict, diagnostic) = self.assess(ctx, op)?;
        (verdict == BoundsVerdict::OutOfBounds).then_some(diagnostic)
    }

    /// Whether `op` indexes a runtime array, whose check `CheckedIo` would otherwise insert.
    pub fn indexes_runtime_array(ctx: &Context, op: Ptr<Operation>) -> bool {
        op.as_op::<IndexOp>(ctx).is_some_and(|index| {
            matches!(
                Self::array_length(ctx, index.base(ctx)),
                Some(ArrayLength::Runtime { .. })
            )
        })
    }
}

impl BoundsProver {
    fn assess(
        &mut self,
        ctx: &Context,
        op: Ptr<Operation>,
    ) -> Option<(BoundsVerdict, BoundsDiagnostic)> {
        let index_op = op.as_op::<IndexOp>(ctx)?;
        if !self.is_reachable(ctx, op) {
            return None;
        }
        let (base, index) = (index_op.base(ctx), index_op.index(ctx));
        let domain = self.refined_domain(ctx, index, op)?;
        let (verdict, length) = match Self::array_length(ctx, base)? {
            ArrayLength::Static(length) => (Self::static_verdict(&domain, length)?, Some(length)),
            ArrayLength::Runtime { binding } => {
                (self.runtime_verdict(ctx, op, index, &domain, binding), None)
            }
        };
        let diagnostic = BoundsDiagnostic {
            index: domain.range,
            length,
            location: Self::location_of(ctx, op),
        };
        Some((verdict, diagnostic))
    }

    fn static_verdict(index: &IntDomain, length: usize) -> Option<BoundsVerdict> {
        let range = IntRange::singleton(i128::try_from(length).ok()?);
        Some(BoundsVerdict::of_ranges(&index.range, &range))
    }

    fn runtime_verdict(
        &mut self,
        ctx: &Context,
        op: Ptr<Operation>,
        index: Value,
        domain: &IntDomain,
        binding: usize,
    ) -> BoundsVerdict {
        let lengths: Vec<Value> = self
            .lengths
            .iter()
            .filter(|(known, _)| *known == binding)
            .map(|(_, length)| *length)
            .collect();
        lengths
            .into_iter()
            .fold(BoundsVerdict::Unknown, |verdict, length| {
                verdict.combine(self.against_length(ctx, op, index, domain, length))
            })
    }

    fn against_length(
        &mut self,
        ctx: &Context,
        op: Ptr<Operation>,
        index: Value,
        domain: &IntDomain,
        length: Value,
    ) -> BoundsVerdict {
        let proves_lt = self.refiner.proves_lt(ctx, index, length, op);
        let proves_ge = self.refiner.proves_ge(ctx, index, length, op);
        Self::symbolic_verdict(proves_lt, proves_ge, domain).unwrap_or_else(|| {
            IntegerRangeAnalyzer::domain_of(&self.solver, ctx, length)
                .map_or(BoundsVerdict::Unknown, |length| {
                    BoundsVerdict::of_ranges(&domain.range, &length.range)
                })
        })
    }

    /// What facts relating the index to the length prove. `idx < len` only bounds an index that
    /// cannot be negative.
    fn symbolic_verdict(
        proves_lt: bool,
        proves_ge: bool,
        index: &IntDomain,
    ) -> Option<BoundsVerdict> {
        match (proves_lt && index.range.min >= 0, proves_ge) {
            (true, _) => Some(BoundsVerdict::InBounds),
            (_, true) => Some(BoundsVerdict::OutOfBounds),
            _ => None,
        }
    }

    fn refined_domain(
        &mut self,
        ctx: &Context,
        value: Value,
        at: Ptr<Operation>,
    ) -> Option<IntDomain> {
        let Self {
            solver, refiner, ..
        } = self;
        let domain = IntegerRangeAnalyzer::domain_of(solver, ctx, value)?;
        Some(refiner.refine(ctx, value, at, domain, &|other| {
            IntegerRangeAnalyzer::domain_of(solver, ctx, other)
        }))
    }

    fn location_of(ctx: &Context, op: Ptr<Operation>) -> Option<String> {
        match op.deref(ctx).loc() {
            Location::Unknown => None,
            location => Some(format!("{}", location.disp(ctx))),
        }
    }

    fn is_reachable(&self, ctx: &Context, op: Ptr<Operation>) -> bool {
        let Some(block) = op.deref(ctx).get_parent_block() else {
            return false;
        };
        self.solver
            .lookup_state::<Executable>(block.into())
            .is_some_and(|executable| executable.deref().is_live())
    }

    fn array_length(ctx: &Context, base: Value) -> Option<ArrayLength> {
        let ty = base.unwrap_ptr(ctx).deref(ctx);
        if let Some(array) = ty.downcast_ref::<ArrayType>() {
            return Self::is_allocation(ctx, base).then_some(ArrayLength::Static(array.length));
        }
        ty.downcast_ref::<RuntimeArrayType>()?;
        if base.defining_op().is_some() {
            return None;
        }
        Self::binding_of(ctx, base).map(|binding| ArrayLength::Runtime { binding })
    }

    /// Whether `base` is the array itself and not a view into another one.
    fn is_allocation(ctx: &Context, base: Value) -> bool {
        base.defining_op()
            .is_none_or(|def| !def.impls::<dyn AliasingOp>(ctx))
    }

    fn binding_of(ctx: &Context, base: Value) -> Option<usize> {
        let block = base.get_root_ptr_defining_block(ctx)?;
        let position = base.find_root_index(ctx);
        let func = block.deref(ctx).get_parent_op(ctx)?.as_op::<FuncOp>(ctx)?;
        let binding =
            func.get_arg_attr::<BufferBindingAttr>(ctx, position, &ATTR_BUFFER_BINDING)?;
        Some(binding.buffer_pos)
    }

    fn buffer_lengths(ctx: &Context, root: Ptr<Operation>) -> Vec<(usize, Value)> {
        let mut lengths = Vec::new();
        walk_op(
            ctx,
            &mut lengths,
            &WALKCONFIG_ANY,
            root,
            |ctx, lengths, node| {
                if let IRNode::Operation(op) = node
                    && let Some(length) = op.as_op::<BufferLenOp>(ctx)
                {
                    lengths.push((length.buffer_idx(ctx).0, length.get_result(ctx)));
                }
            },
        );
        lengths
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyses::integer_range::analyzer::IntegerRangeAnalyzer;
    use crate::analyses::integer_range::refiner::PredicateKind;
    use cubecl_ir::{AddressType, Builtin, settings::Dim3};
    use pliron::{
        irfmt::parsers::spaced, linked_list::ContainsLinkedList, operation::verify_operation,
        parsable::parse_from_str, result::ExpectOk,
    };

    fn range(min: i128, max: i128) -> IntRange {
        IntRange::new(min, max)
    }

    fn length(value: i128) -> IntRange {
        IntRange::singleton(value)
    }

    #[test]
    fn prove_in_bounds_range_loop_index() {
        let counter = IntDomain::induction(
            &IntDomain::singleton(0, 32, false),
            &IntDomain::singleton(10, 32, false),
            &IntDomain::singleton(1, 32, false),
        );
        assert_eq!(
            BoundsVerdict::of_ranges(&counter.range, &length(10)),
            BoundsVerdict::InBounds
        );
    }

    #[test]
    fn prove_in_bounds_after_guard_narrowing() {
        let index = IntDomain::top(32, false);
        let bound = IntDomain::singleton(10, 32, false);
        let guarded = PredicateKind::Lt.narrow(&index, &bound);
        assert_eq!(
            BoundsVerdict::of_ranges(&guarded.range, &length(10)),
            BoundsVerdict::InBounds
        );
    }

    #[test]
    fn prove_out_of_bounds_negative_index() {
        assert_eq!(
            BoundsVerdict::of_ranges(&range(-3, -1), &length(10)),
            BoundsVerdict::OutOfBounds
        );
    }

    #[test]
    fn prove_out_of_bounds_past_static_array_len() {
        assert_eq!(
            BoundsVerdict::of_ranges(&range(10, 12), &length(10)),
            BoundsVerdict::OutOfBounds
        );
    }

    #[test]
    fn prove_unknown_unguarded_dynamic_index() {
        let index = IntDomain::top(32, false).range;
        assert_eq!(
            BoundsVerdict::of_ranges(&index, &length(10)),
            BoundsVerdict::Unknown
        );
    }

    #[test]
    fn prove_unknown_when_length_is_unknown() {
        let unknown_length = IntDomain::top(32, false).range;
        assert_eq!(
            BoundsVerdict::of_ranges(&range(0, 5), &unknown_length),
            BoundsVerdict::Unknown
        );
    }

    #[test]
    fn prove_builtin_unit_pos_bounded_by_cube_dim() {
        let bounds = IntegerRangeAnalyzer::builtin_bounds(Builtin::UnitPosX, Dim3::new_1d(8));
        let index = bounds.map(|(min, max)| range(i128::from(min), i128::from(max)));
        assert_eq!(
            index.map(|index| BoundsVerdict::of_ranges(&index, &length(8))),
            Some(BoundsVerdict::InBounds)
        );
    }

    #[test]
    fn signed_possibly_negative_index_is_not_proved_by_lt() {
        let signed = IntDomain::top(32, true);
        let unsigned = IntDomain::top(32, false);
        assert_eq!(BoundsProver::symbolic_verdict(true, false, &signed), None);
        assert_eq!(
            BoundsProver::symbolic_verdict(true, false, &unsigned),
            Some(BoundsVerdict::InBounds)
        );
        assert_eq!(
            BoundsProver::symbolic_verdict(false, true, &signed),
            Some(BoundsVerdict::OutOfBounds)
        );
    }

    #[test]
    fn combine_keeps_agreement_and_drops_conflict() {
        let (inside, outside) = (BoundsVerdict::InBounds, BoundsVerdict::OutOfBounds);
        assert_eq!(BoundsVerdict::Unknown.combine(inside), inside);
        assert_eq!(inside.combine(inside), inside);
        assert_eq!(inside.combine(outside), BoundsVerdict::Unknown);
    }

    #[test]
    fn diagnostic_message_names_kernel_and_ranges() {
        let diagnostic = BoundsDiagnostic {
            index: range(10, 12),
            length: Some(10),
            location: Some(String::from("kernel.rs:7")),
        };
        let message = diagnostic.to_message("k");
        assert!(message.contains("[10, 12]") && message.contains("length 10"));
        assert!(message.contains("kernel k") && message.contains("at kernel.rs:7"));
    }

    fn prover_on(input: &str) -> Result<(Context, Ptr<Operation>, BoundsProver)> {
        let mut ctx = Context::new();
        ctx.set_address_type(AddressType::U32);
        let root =
            parse_from_str(spaced(Operation::top_level_parser()), &mut ctx, input).expect_ok(&ctx);
        verify_operation(root, &ctx)?;
        let prover = BoundsProver::new(&ctx, root)?;
        Ok((ctx, root, prover))
    }

    fn index_ops(ctx: &Context, root: Ptr<Operation>) -> Vec<Ptr<Operation>> {
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        entry
            .deref(ctx)
            .iter(ctx)
            .filter(|op| op.is_op::<IndexOp>(ctx))
            .collect()
    }

    #[test]
    fn prove_static_array_indices_in_ir() -> Result<()> {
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
        let (ctx, root, mut prover) = prover_on(input)?;
        let ops = index_ops(&ctx, root);
        assert_eq!(prover.prove(&ctx, ops[0]), BoundsVerdict::InBounds);
        assert_eq!(prover.prove(&ctx, ops[1]), BoundsVerdict::OutOfBounds);
        let diagnostic = prover
            .diagnose(&ctx, ops[1])
            .expect("should be out of bounds");
        assert_eq!(diagnostic.length, Some(2));
        assert_eq!(prover.diagnose(&ctx, ops[0]), None);
        assert!(!BoundsProver::indexes_runtime_array(&ctx, ops[0]));
        Ok(())
    }
}
