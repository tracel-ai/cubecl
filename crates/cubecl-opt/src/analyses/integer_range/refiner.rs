use alloc::vec::Vec;
use cubecl_ir::{
    dialect::{
        OperationPtrExt,
        branch::{self, IsExitTerminator},
        cf::BranchConditionalOp,
        cmp::{
            IEqualOp, INotEqualOp, SGreaterThanOp, SGreaterThanOrEqualOp, SLessThanOp,
            SLessThanOrEqualOp, UGreaterThanOp, UGreaterThanOrEqualOp, ULessThanOp,
            ULessThanOrEqualOp,
        },
        general::{BoolAndOp, BoolNotOp, BoolOrOp},
        math::{SRemOp, URemOp},
        scf,
    },
    interfaces::{ConstantAttr, control_flow::LoopBoundsInterface},
    prelude::*,
};
use pliron::{
    attribute::attr_cast,
    basic_block::BasicBlock,
    graph::{
        dominance::DomInfo,
        find_ancestor_op_of_op_in_region,
        walkers::{IRNode, uninterruptible::immutable::walk_op},
    },
    region::Region,
    value::DefiningEntity,
};

use super::{
    analyzer::IntegerRangeAnalyzer,
    domain::{Congruence, IntDomain, IntRange},
};

/// Relation between two integer values, or divisibility of the first by the second.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PredicateKind {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    Divisible,
}

/// A fact `lhs kind rhs` about two values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Predicate {
    pub kind: PredicateKind,
    pub lhs: Value,
    pub rhs: Value,
}

/// Deepest chain of boolean operations followed to find predicates in a condition.
const MAX_BOOL_DEPTH: u8 = 4;
const SIGNED: bool = true;
const UNSIGNED: bool = false;

/// The condition of an `if` and its `(region, block)` arms, then first.
type IfArms = (Value, [(Ptr<Region>, Ptr<BasicBlock>); 2]);

#[derive(Clone, Copy, Debug)]
enum Scope {
    /// Everywhere in the kernel: a fact about values that never change during a launch.
    Always,
    Region(Ptr<Region>),
    StrictlyAfter(Ptr<Operation>),
    Subtree(Ptr<BasicBlock>),
}

#[derive(Clone, Copy, Debug)]
struct Fact {
    predicate: Predicate,
    scope: Scope,
}

/// Narrows the range of a value with the conditions that dominate a use of it.
///
/// A condition holds in the arm it guards, and after an `if` whose other arm never continues.
#[derive(Default)]
pub struct PredicateRefiner {
    facts: Vec<Fact>,
    dom_info: DomInfo,
}

impl PredicateKind {
    /// The relation `op` tests. A signed or unsigned comparison only counts when its first
    /// operand has that signedness, since the same bits order differently otherwise.
    pub fn of_op(ctx: &Context, op: Ptr<Operation>) -> Option<Self> {
        let id = op.dyn_op(ctx).get_opid();
        let table = [
            (SLessThanOp::get_opid_static(), Self::Lt, Some(SIGNED)),
            (ULessThanOp::get_opid_static(), Self::Lt, Some(UNSIGNED)),
            (
                SLessThanOrEqualOp::get_opid_static(),
                Self::Le,
                Some(SIGNED),
            ),
            (
                ULessThanOrEqualOp::get_opid_static(),
                Self::Le,
                Some(UNSIGNED),
            ),
            (SGreaterThanOp::get_opid_static(), Self::Gt, Some(SIGNED)),
            (UGreaterThanOp::get_opid_static(), Self::Gt, Some(UNSIGNED)),
            (
                SGreaterThanOrEqualOp::get_opid_static(),
                Self::Ge,
                Some(SIGNED),
            ),
            (
                UGreaterThanOrEqualOp::get_opid_static(),
                Self::Ge,
                Some(UNSIGNED),
            ),
            (IEqualOp::get_opid_static(), Self::Eq, None),
            (INotEqualOp::get_opid_static(), Self::Ne, None),
        ];
        table
            .into_iter()
            .find(|(known, _, _)| *known == id)
            .filter(|(_, _, family)| Self::has_signedness(ctx, op, *family))
            .map(|(_, kind, _)| kind)
    }

    /// The relation that holds when this one does not, if it can be stated.
    pub fn negate(&self) -> Option<Self> {
        match self {
            Self::Lt => Some(Self::Ge),
            Self::Le => Some(Self::Gt),
            Self::Gt => Some(Self::Le),
            Self::Ge => Some(Self::Lt),
            Self::Eq => Some(Self::Ne),
            Self::Ne => Some(Self::Eq),
            Self::Divisible => None,
        }
    }

    /// The relation seen from the other operand.
    pub fn mirror(&self) -> Option<Self> {
        match self {
            Self::Lt => Some(Self::Gt),
            Self::Le => Some(Self::Ge),
            Self::Gt => Some(Self::Lt),
            Self::Ge => Some(Self::Le),
            Self::Eq => Some(Self::Eq),
            Self::Ne => Some(Self::Ne),
            Self::Divisible => None,
        }
    }

    /// Whether `lhs kind rhs` holds for every pair of values, or for none.
    pub fn decide(&self, lhs: &IntDomain, rhs: &IntDomain) -> Option<bool> {
        match self {
            Self::Lt => Self::strictly_below(lhs, rhs),
            Self::Gt => Self::strictly_below(rhs, lhs),
            Self::Le => Self::weakly_below(lhs, rhs),
            Self::Ge => Self::weakly_below(rhs, lhs),
            Self::Eq => Self::equal(lhs, rhs),
            Self::Ne => Self::equal(lhs, rhs).map(|equal| !equal),
            Self::Divisible => None,
        }
    }

    /// `subject` restricted to the values that satisfy `subject kind bound`.
    pub fn narrow(&self, subject: &IntDomain, bound: &IntDomain) -> IntDomain {
        let range = subject
            .range
            .intersect(&self.allowed(subject, bound))
            .unwrap_or(subject.range);
        let constant = bound.range.as_constant();
        let range = match (self, constant) {
            (Self::Ne, Some(value)) => range.excluding(value),
            _ => range,
        };
        let congruence = match (self, constant.map(u128::try_from)) {
            (Self::Divisible, Some(Ok(modulus @ 1..)))
                if subject.congruence == Congruence::any() =>
            {
                Congruence::multiple_of(modulus)
            }
            _ => subject.congruence,
        };
        IntDomain {
            range,
            congruence,
            ..*subject
        }
        .normalize()
    }
}

impl PredicateKind {
    fn has_signedness(ctx: &Context, op: Ptr<Operation>, family: Option<bool>) -> bool {
        family.is_none_or(|signed| {
            IntegerRangeAnalyzer::is_signed(ctx, op.operand(ctx, 0)) == Some(signed)
        })
    }

    fn allowed(&self, subject: &IntDomain, bound: &IntDomain) -> IntRange {
        let (min, max) = (subject.type_min(), subject.type_max());
        match self {
            Self::Lt => IntRange {
                min,
                max: bound.range.max.saturating_sub(1),
            },
            Self::Le => IntRange {
                min,
                max: bound.range.max,
            },
            Self::Gt => IntRange {
                min: bound.range.min.saturating_add(1),
                max,
            },
            Self::Ge => IntRange {
                min: bound.range.min,
                max,
            },
            Self::Eq => bound.range,
            Self::Ne | Self::Divisible => IntRange { min, max },
        }
    }

    fn strictly_below(lhs: &IntDomain, rhs: &IntDomain) -> Option<bool> {
        match (
            lhs.range.max < rhs.range.min,
            lhs.range.min >= rhs.range.max,
        ) {
            (true, _) => Some(true),
            (_, true) => Some(false),
            _ => None,
        }
    }

    fn weakly_below(lhs: &IntDomain, rhs: &IntDomain) -> Option<bool> {
        match (
            lhs.range.max <= rhs.range.min,
            lhs.range.min > rhs.range.max,
        ) {
            (true, _) => Some(true),
            (_, true) => Some(false),
            _ => None,
        }
    }

    fn equal(lhs: &IntDomain, rhs: &IntDomain) -> Option<bool> {
        let same_constant =
            lhs.range.as_constant().is_some() && lhs.range.as_constant() == rhs.range.as_constant();
        match (same_constant, lhs.range.intersect(&rhs.range).is_none()) {
            (true, _) => Some(true),
            (_, true) => Some(false),
            _ => None,
        }
    }
}

impl Predicate {
    pub fn negate(&self) -> Option<Self> {
        self.kind.negate().map(|kind| Self { kind, ..*self })
    }

    /// Whether this predicate states `value kind bound`.
    pub fn states(&self, value: Value, kind: PredicateKind, bound: Value) -> bool {
        self.constraint_on(value) == Some((kind, bound))
    }

    /// The relation this predicate states about `value`, and the value it is related to.
    pub fn constraint_on(&self, value: Value) -> Option<(PredicateKind, Value)> {
        match (self.lhs == value, self.rhs == value) {
            (true, _) => Some((self.kind, self.rhs)),
            (_, true) => self.kind.mirror().map(|kind| (kind, self.lhs)),
            _ => None,
        }
    }
}

impl PredicateRefiner {
    /// Gathers the conditions of every `if`, conditional branch and loop under `root`. A loop
    /// only contributes when `domains` shows its step is positive.
    pub fn collect(
        &mut self,
        ctx: &Context,
        root: Ptr<Operation>,
        domains: &dyn Fn(Value) -> Option<IntDomain>,
    ) {
        let mut state = (Vec::new(), domains);
        walk_op(
            ctx,
            &mut state,
            &WALKCONFIG_ANY,
            root,
            |ctx, (found, domains), node| {
                if let IRNode::Operation(op) = node {
                    found.extend(Self::facts_of(ctx, op, *domains));
                }
            },
        );
        self.facts.extend(state.0);
    }

    /// `domain`, the range of `value`, narrowed by the facts that hold at `at`. `domains`
    /// gives the range of the other value of a fact.
    pub fn refine(
        &mut self,
        ctx: &Context,
        value: Value,
        at: Ptr<Operation>,
        domain: IntDomain,
        domains: &dyn Fn(Value) -> Option<IntDomain>,
    ) -> IntDomain {
        let Self { facts, dom_info } = self;
        facts
            .iter()
            .filter_map(|fact| fact.predicate.constraint_on(value).map(|c| (fact, c)))
            .filter(|(fact, _)| Self::holds_at(dom_info, ctx, fact.scope, at))
            .fold(domain, |current, (_, (kind, other))| match domains(other) {
                Some(bound) => kind.narrow(&current, &bound),
                None => current,
            })
    }

    /// Takes `predicates` as true everywhere in the kernel. They must hold for the whole launch,
    /// like the facts of its launch contract.
    pub fn assume(&mut self, predicates: &[Predicate]) {
        self.facts
            .extend(Self::facts_for(predicates, Scope::Always));
    }

    /// The predicates that hold when `condition` evaluates to `holds`, whatever the code around.
    pub fn predicates_when(ctx: &Context, condition: Value, holds: bool) -> Vec<Predicate> {
        Self::predicates_of(ctx, condition, holds, 0)
    }

    /// The predicates of the facts that hold at `at`.
    pub fn predicates_at<'a>(
        &'a mut self,
        ctx: &'a Context,
        at: Ptr<Operation>,
    ) -> impl Iterator<Item = Predicate> + 'a {
        let Self { facts, dom_info } = self;
        facts
            .iter()
            .filter(move |fact| Self::holds_at(dom_info, ctx, fact.scope, at))
            .map(|fact| fact.predicate)
    }

    /// Whether a fact states `value < bound` at `at`.
    pub fn proves_lt(
        &mut self,
        ctx: &Context,
        value: Value,
        bound: Value,
        at: Ptr<Operation>,
    ) -> bool {
        self.proves(ctx, value, PredicateKind::Lt, bound, at)
    }

    /// Whether a fact states `value >= bound` at `at`.
    pub fn proves_ge(
        &mut self,
        ctx: &Context,
        value: Value,
        bound: Value,
        at: Ptr<Operation>,
    ) -> bool {
        self.proves(ctx, value, PredicateKind::Ge, bound, at)
    }
}

impl PredicateRefiner {
    fn proves(
        &mut self,
        ctx: &Context,
        value: Value,
        kind: PredicateKind,
        bound: Value,
        at: Ptr<Operation>,
    ) -> bool {
        let bounds = self.equal_values(bound);
        let Self { facts, dom_info } = self;
        facts.iter().any(|fact| {
            let states = bounds
                .iter()
                .any(|equal| fact.predicate.states(value, kind, *equal));
            states && Self::holds_at(dom_info, ctx, fact.scope, at)
        })
    }

    /// `value` and the values assumed equal to it everywhere, which any fact about one states
    /// about the others.
    fn equal_values(&self, value: Value) -> Vec<Value> {
        let assumed = self
            .facts
            .iter()
            .filter(|fact| matches!(fact.scope, Scope::Always))
            .filter_map(|fact| fact.predicate.constraint_on(value))
            .filter_map(|(kind, other)| (kind == PredicateKind::Eq).then_some(other));
        core::iter::once(value).chain(assumed).collect()
    }

    fn facts_of(
        ctx: &Context,
        op: Ptr<Operation>,
        domains: &dyn Fn(Value) -> Option<IntDomain>,
    ) -> Vec<Fact> {
        let mut facts = Self::loop_facts(ctx, op, domains);
        facts.extend(Self::if_facts(ctx, op));
        facts.extend(Self::branch_facts(ctx, op));
        facts
    }

    fn loop_facts(
        ctx: &Context,
        op: Ptr<Operation>,
        domains: &dyn Fn(Value) -> Option<IntDomain>,
    ) -> Vec<Fact> {
        let Some(bounds) = op.cast::<dyn LoopBoundsInterface>(ctx) else {
            return Vec::new();
        };
        if !Self::is_positive(domains(bounds.step(ctx)).as_ref()) {
            return Vec::new();
        }
        let induction = bounds.induction_var(ctx);
        let DefiningEntity::Block(body) = induction.defining_entity() else {
            return Vec::new();
        };
        let Some(region) = body.deref(ctx).get_parent_region() else {
            return Vec::new();
        };
        let predicates = [
            Predicate {
                kind: PredicateKind::Lt,
                lhs: induction,
                rhs: bounds.end(ctx),
            },
            Predicate {
                kind: PredicateKind::Ge,
                lhs: induction,
                rhs: bounds.start(ctx),
            },
        ];
        Self::facts_for(&predicates, Scope::Region(region))
    }

    fn is_positive(step: Option<&IntDomain>) -> bool {
        step.is_some_and(|step| step.range.min > 0)
    }

    fn if_facts(ctx: &Context, op: Ptr<Operation>) -> Vec<Fact> {
        let Some((condition, arms)) = Self::arms_of(ctx, op) else {
            return Vec::new();
        };
        let mut facts = Vec::new();
        for (index, (region, block)) in arms.into_iter().enumerate() {
            let holds_in_arm = index == 0;
            let in_arm = Self::predicates_of(ctx, condition, holds_in_arm, 0);
            facts.extend(Self::facts_for(&in_arm, Scope::Region(region)));
            let survives = Self::exits(ctx, block);
            let after = Self::predicates_of(ctx, condition, !holds_in_arm, 0);
            facts.extend(Self::guard_facts(&after, survives, op));
        }
        facts
    }

    fn branch_facts(ctx: &Context, op: Ptr<Operation>) -> Vec<Fact> {
        if !op.is_op::<BranchConditionalOp>(ctx) {
            return Vec::new();
        }
        let condition = op.operand(ctx, 0);
        let mut facts = Vec::new();
        for index in 0..2 {
            let successor = op.deref(ctx).get_successor(index);
            let holds_in_successor = index == 0;
            let predicates = Self::predicates_of(ctx, condition, holds_in_successor, 0);
            let single_entry = successor.uses(ctx).len() == 1;
            facts.extend(match single_entry {
                true => Self::facts_for(&predicates, Scope::Subtree(successor)),
                false => Vec::new(),
            });
        }
        facts
    }

    /// Facts for the code after `op`, from the predicates of the arm that does not exit.
    fn guard_facts(predicates: &[Predicate], exits: bool, op: Ptr<Operation>) -> Vec<Fact> {
        match exits {
            true => Self::facts_for(predicates, Scope::StrictlyAfter(op)),
            false => Vec::new(),
        }
    }

    fn facts_for(predicates: &[Predicate], scope: Scope) -> Vec<Fact> {
        predicates
            .iter()
            .map(|predicate| Fact {
                predicate: *predicate,
                scope,
            })
            .collect()
    }

    /// The condition of a structured `if` and its `(region, block)` arms, then first.
    fn arms_of(ctx: &Context, op: Ptr<Operation>) -> Option<IfArms> {
        if let Some(if_op) = op.as_op::<scf::IfOp>(ctx) {
            return Some((
                if_op.condition(ctx),
                [
                    (if_op.then_region(ctx), if_op.then_block(ctx)),
                    (if_op.else_region(ctx), if_op.else_block(ctx)),
                ],
            ));
        }
        let if_op = op.as_op::<branch::IfOp>(ctx)?;
        Some((
            if_op.condition(ctx),
            [
                (if_op.then_region(ctx), if_op.then_block(ctx)),
                (if_op.else_region(ctx), if_op.else_block(ctx)),
            ],
        ))
    }

    /// The predicates that hold when `condition` evaluates to `holds`: its comparison, the
    /// divisibility it states when it tests a remainder against zero, and what the `and` that
    /// holds or the `or` that does not hold (De Morgan) both state.
    fn predicates_of(ctx: &Context, condition: Value, holds: bool, depth: u8) -> Vec<Predicate> {
        let Some(def) = condition.defining_op().filter(|_| depth < MAX_BOOL_DEPTH) else {
            return Vec::new();
        };
        let operands = || [def.operand(ctx, 0), def.operand(ctx, 1)];
        let both = |holds: bool| {
            operands()
                .into_iter()
                .flat_map(|operand| Self::predicates_of(ctx, operand, holds, depth + 1))
                .collect()
        };
        match (
            holds,
            def.is_op::<BoolAndOp>(ctx),
            def.is_op::<BoolOrOp>(ctx),
        ) {
            (_, false, false) if def.is_op::<BoolNotOp>(ctx) => {
                Self::predicates_of(ctx, def.operand(ctx, 0), !holds, depth + 1)
            }
            (true, true, _) | (false, _, true) => both(holds),
            (_, false, false) => Self::comparison_predicates(ctx, def, holds),
            _ => Vec::new(),
        }
    }

    fn comparison_predicates(ctx: &Context, def: Ptr<Operation>, holds: bool) -> Vec<Predicate> {
        let Some(kind) = PredicateKind::of_op(ctx, def) else {
            return Vec::new();
        };
        let (lhs, rhs) = (def.operand(ctx, 0), def.operand(ctx, 1));
        let stated = Predicate { kind, lhs, rhs };
        match holds {
            true => [Some(stated), Self::divisibility(ctx, def, kind)]
                .into_iter()
                .flatten()
                .collect(),
            false => stated.negate().into_iter().collect(),
        }
    }

    fn divisibility(
        ctx: &Context,
        comparison: Ptr<Operation>,
        kind: PredicateKind,
    ) -> Option<Predicate> {
        let rem = comparison.operand(ctx, 0).defining_op()?;
        let is_rem = rem.is_op::<SRemOp>(ctx) || rem.is_op::<URemOp>(ctx);
        let zero = const_operands(ctx, comparison).pop()??;
        let tests_zero = attr_cast::<dyn ConstantAttr>(&*zero)?
            .as_int(ctx)
            .is_some_and(|int| int.is_zero());
        (is_rem && tests_zero && kind == PredicateKind::Eq).then(|| Predicate {
            kind: PredicateKind::Divisible,
            lhs: rem.operand(ctx, 0),
            rhs: rem.operand(ctx, 1),
        })
    }

    /// Whether control never leaves `block` for the code that follows it.
    fn exits(ctx: &Context, block: Ptr<BasicBlock>) -> bool {
        block
            .deref(ctx)
            .get_terminator(ctx)
            .is_some_and(|terminator| terminator.impls::<dyn IsExitTerminator>(ctx))
    }

    fn holds_at(dom_info: &mut DomInfo, ctx: &Context, scope: Scope, at: Ptr<Operation>) -> bool {
        match scope {
            Scope::Always => true,
            Scope::Region(region) => find_ancestor_op_of_op_in_region(ctx, at, region).is_some(),
            Scope::StrictlyAfter(op) => {
                !op.is_ancestor_of(ctx, at) && dom_info.op_strictly_dominates_op(ctx, op, at)
            }
            Scope::Subtree(block) => Self::in_subtree(dom_info, ctx, block, at),
        }
    }

    fn in_subtree(
        dom_info: &mut DomInfo,
        ctx: &Context,
        root: Ptr<BasicBlock>,
        at: Ptr<Operation>,
    ) -> bool {
        let Some(region) = root.deref(ctx).get_parent_region() else {
            return false;
        };
        let Some(block) = find_ancestor_op_of_op_in_region(ctx, at, region)
            .and_then(|ancestor| ancestor.deref(ctx).get_parent_block())
        else {
            return false;
        };
        dom_info.get_dom_tree(ctx, region).dominates(&root, &block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use cubecl_ir::AddressType;
    use pliron::{
        irfmt::parsers::spaced, linked_list::ContainsLinkedList, operation::verify_operation,
        parsable::parse_from_str, result::ExpectOk,
    };

    const U32_BITS: u8 = 32;
    const UNSIGNED: bool = false;

    fn u32_domain(min: i128, max: i128) -> IntDomain {
        IntDomain::with_range(IntRange::new(min, max), U32_BITS, UNSIGNED)
    }

    fn constant(value: i128) -> IntDomain {
        IntDomain::singleton(value, U32_BITS, UNSIGNED)
    }

    /// The predicates of `a < b` combined with `a >= c` by the boolean op `combine`, when the
    /// combination evaluates to `holds`.
    fn combined_kinds(combine: &str, holds: bool) -> Result<Vec<PredicateKind>> {
        let input = format!(
            r#"
          builtin.func @f: builtin.function <(cube.index, cube.index, cube.index) -> ()> [] {{
            ^entry(a: cube.index, b: cube.index, c: cube.index):
              lt = cmp.u_less_than (a, b) [] []: <(cube.index, cube.index) -> (cube.bool)>;
              ge = cmp.u_greater_than_or_equal (a, c) [] []: <(cube.index, cube.index) -> (cube.bool)>;
              both = {combine} (lt, ge) [] []: <(cube.bool, cube.bool) -> (cube.bool)>;
              branch.return
          }}
        "#
        );
        let ctx = &mut Context::new();
        ctx.set_address_type(AddressType::U32);
        let root =
            parse_from_str(spaced(Operation::top_level_parser()), ctx, &input).expect_ok(ctx);
        verify_operation(root, ctx)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let combined = entry
            .deref(ctx)
            .iter(ctx)
            .find(|op| op.is_op::<BoolAndOp>(ctx) || op.is_op::<BoolOrOp>(ctx))
            .expect("should hold a boolean op")
            .result(ctx);
        Ok(PredicateRefiner::predicates_when(ctx, combined, holds)
            .iter()
            .map(|predicate| predicate.kind)
            .collect())
    }

    #[test]
    fn refine_and_conjunction_extracts_both_predicates() -> Result<()> {
        assert_eq!(
            combined_kinds("cube.bool_and", true)?,
            [PredicateKind::Lt, PredicateKind::Ge]
        );
        assert!(combined_kinds("cube.bool_and", false)?.is_empty());
        Ok(())
    }

    #[test]
    fn refine_or_in_else_extracts_both_negations() -> Result<()> {
        assert_eq!(
            combined_kinds("cube.bool_or", false)?,
            [PredicateKind::Ge, PredicateKind::Lt]
        );
        assert!(combined_kinds("cube.bool_or", true)?.is_empty());
        Ok(())
    }

    #[test]
    fn refine_lt_tightens_upper_bound() {
        let narrowed = PredicateKind::Lt.narrow(&u32_domain(0, 100), &u32_domain(0, 10));
        assert_eq!(narrowed.range, IntRange::new(0, 9));
    }

    #[test]
    fn refine_ge_tightens_lower_bound() {
        let narrowed = PredicateKind::Ge.narrow(&u32_domain(0, 100), &u32_domain(5, 50));
        assert_eq!(narrowed.range, IntRange::new(5, 100));
    }

    #[test]
    fn refine_eq_narrows_to_singleton() {
        let narrowed = PredicateKind::Eq.narrow(&u32_domain(0, 100), &constant(7));
        assert_eq!(narrowed, constant(7));
    }

    #[test]
    fn refine_ne_trims_an_end() {
        let narrowed = PredicateKind::Ne.narrow(&u32_domain(0, 5), &constant(0));
        assert_eq!(narrowed.range, IntRange::new(1, 5));
    }

    #[test]
    fn refine_divisible_updates_congruence() {
        let narrowed = PredicateKind::Divisible.narrow(&u32_domain(0, 100), &constant(8));
        assert_eq!(narrowed.congruence, Congruence::multiple_of(8));
        assert_eq!(narrowed.range, IntRange::new(0, 96));
    }

    #[test]
    fn refine_unreachable_guard_keeps_negated_predicate() {
        assert_eq!(PredicateKind::Lt.negate(), Some(PredicateKind::Ge));
        assert_eq!(PredicateKind::Ne.negate(), Some(PredicateKind::Eq));
        assert_eq!(PredicateKind::Divisible.negate(), None);
        let guarded = PredicateKind::Lt.negate().and_then(|kind| kind.negate());
        assert_eq!(guarded, Some(PredicateKind::Lt));
    }

    #[test]
    fn loop_facts_need_a_positive_step() {
        assert!(PredicateRefiner::is_positive(Some(&u32_domain(1, 4))));
        assert!(!PredicateRefiner::is_positive(Some(&u32_domain(0, 4))));
        assert!(!PredicateRefiner::is_positive(None));
    }

    #[test]
    fn decide_reports_only_certain_outcomes() {
        let (low, high) = (u32_domain(0, 3), u32_domain(4, 9));
        assert_eq!(PredicateKind::Lt.decide(&low, &high), Some(true));
        assert_eq!(PredicateKind::Ge.decide(&low, &high), Some(false));
        assert_eq!(PredicateKind::Eq.decide(&low, &high), Some(false));
        assert_eq!(PredicateKind::Lt.decide(&low, &u32_domain(2, 9)), None);
        assert_eq!(
            PredicateKind::Eq.decide(&constant(5), &constant(5)),
            Some(true)
        );
    }
}
