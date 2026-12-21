use alloc::{vec, vec::Vec};
use cubecl_ir::{
    dialect::{
        OperationPtrExt,
        math::{IAddOp, IMulOp, ISubOp},
    },
    prelude::*,
};

use super::{
    analyzer::IntegerRangeAnalyzer,
    domain::{Congruence, IntDomain, IntRange},
    refiner::{Predicate, PredicateKind, PredicateRefiner},
};
use crate::analyses::dataflow_solver::DataflowSolver;

/// Most distinct values in one linear form. A larger form is not tracked.
const MAX_TERMS: usize = 8;
/// Most inequalities tried to eliminate one value.
const MAX_CONSTRAINTS: usize = 32;
/// Most eliminations chained to prove one inequality.
const MAX_ELIM_VARS: usize = 4;
/// Most dominating predicates turned into inequalities.
const MAX_PREDICATES: usize = 64;
/// Most inequalities visited by one proof attempt.
const MAX_SEARCH_STEPS: usize = 256;
/// Deepest chain of arithmetic followed to build a linear form.
const MAX_UNFOLD_DEPTH: usize = 4;
/// `lhs - rhs <= LESS_THAN` states `lhs < rhs`.
const LESS_THAN: i128 = -1;
const AT_MOST: i128 = 0;
const FIRST_COEFFICIENT: i128 = 1;
const NO_COEFFICIENT: i128 = 0;
/// Smallest modulus that can snap a bound.
const MIN_SNAP_MODULUS: i128 = 1;
const MIN_REDUCING_DIVISOR: i128 = 1;

/// `coefficient * value`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearTerm {
    pub value: Value,
    pub coefficient: i128,
}

/// `constant + sum of terms`, over the integers.
///
/// # Guarantees
/// No term has a zero coefficient, a value appears once, and there are at most `MAX_TERMS` terms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearExpr {
    pub constant: i128,
    /// Position Usage: the terms in the order they were first met.
    pub terms: Vec<LinearTerm>,
}

/// The fact `sum of terms <= bound`, over the integers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearInequality {
    /// Position Usage: the terms in the order they were first met.
    pub terms: Vec<LinearTerm>,
    pub bound: i128,
}

impl LinearTerm {
    /// The congruence of this term when `atom` is the congruence of its value.
    pub fn congruence(&self, atom: &Congruence) -> Congruence {
        Congruence::constant(self.coefficient).mul(atom)
    }
}

impl LinearExpr {
    pub fn constant(constant: i128) -> Self {
        Self {
            constant,
            terms: Vec::new(),
        }
    }

    pub fn variable(value: Value) -> Self {
        Self {
            constant: NO_COEFFICIENT,
            terms: vec![LinearTerm {
                value,
                coefficient: FIRST_COEFFICIENT,
            }],
        }
    }

    /// `None` when a coefficient overflows or the sum has more than `MAX_TERMS` terms.
    pub fn add(&self, other: &Self) -> Option<Self> {
        Some(Self {
            constant: self.constant.checked_add(other.constant)?,
            terms: Self::merged(&self.terms, &other.terms, FIRST_COEFFICIENT)?,
        })
    }

    /// `None` when a coefficient overflows or the difference has more than `MAX_TERMS` terms.
    pub fn sub(&self, other: &Self) -> Option<Self> {
        Some(Self {
            constant: self.constant.checked_sub(other.constant)?,
            terms: Self::merged(&self.terms, &other.terms, -FIRST_COEFFICIENT)?,
        })
    }

    pub fn scale(&self, factor: i128) -> Option<Self> {
        let terms = self
            .terms
            .iter()
            .map(|term| {
                Some(LinearTerm {
                    value: term.value,
                    coefficient: term.coefficient.checked_mul(factor)?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            constant: self.constant.checked_mul(factor)?,
            terms: Self::finished(terms)?,
        })
    }

    /// The congruence of this form when `atoms[k]` is the congruence of the value of term `k`.
    pub fn congruence(&self, atoms: &[Congruence]) -> Congruence {
        self.terms
            .iter()
            .zip(atoms)
            .fold(Congruence::constant(self.constant), |sum, (term, atom)| {
                sum.add(&term.congruence(atom))
            })
    }
}

impl LinearExpr {
    fn merged(left: &[LinearTerm], right: &[LinearTerm], sign: i128) -> Option<Vec<LinearTerm>> {
        let terms = right.iter().try_fold(left.to_vec(), |terms, term| {
            Self::with_term(terms, term.value, term.coefficient.checked_mul(sign)?)
        })?;
        Self::finished(terms)
    }

    fn with_term(
        terms: Vec<LinearTerm>,
        value: Value,
        coefficient: i128,
    ) -> Option<Vec<LinearTerm>> {
        match terms.iter().position(|term| term.value == value) {
            Some(index) => Self::bumped(terms, index, coefficient),
            None => Some(Self::appended(terms, value, coefficient)),
        }
    }

    fn appended(mut terms: Vec<LinearTerm>, value: Value, coefficient: i128) -> Vec<LinearTerm> {
        terms.push(LinearTerm { value, coefficient });
        terms
    }

    fn bumped(
        mut terms: Vec<LinearTerm>,
        index: usize,
        coefficient: i128,
    ) -> Option<Vec<LinearTerm>> {
        terms[index].coefficient = terms[index].coefficient.checked_add(coefficient)?;
        Some(terms)
    }

    /// `terms` without the zero coefficients, `None` when more than `MAX_TERMS` remain.
    fn finished(terms: Vec<LinearTerm>) -> Option<Vec<LinearTerm>> {
        let live: Vec<LinearTerm> = terms
            .into_iter()
            .filter(|term| term.coefficient != NO_COEFFICIENT)
            .collect();
        (live.len() <= MAX_TERMS).then_some(live)
    }
}

impl LinearInequality {
    /// The inequalities that state `lhs kind rhs`, none for a relation that is not an order.
    pub fn from_predicate(kind: PredicateKind, lhs: &LinearExpr, rhs: &LinearExpr) -> Vec<Self> {
        match kind {
            PredicateKind::Lt => Self::difference(lhs, rhs, LESS_THAN).into_iter().collect(),
            PredicateKind::Le => Self::difference(lhs, rhs, AT_MOST).into_iter().collect(),
            PredicateKind::Gt => Self::difference(rhs, lhs, LESS_THAN).into_iter().collect(),
            PredicateKind::Ge => Self::difference(rhs, lhs, AT_MOST).into_iter().collect(),
            PredicateKind::Eq => Self::both_ways(lhs, rhs),
            PredicateKind::Ne | PredicateKind::Divisible => Vec::new(),
        }
    }

    /// `expr <= target` with the constant moved to the bound.
    pub fn from_expr(expr: &LinearExpr, target: i128) -> Option<Self> {
        Some(Self {
            terms: expr.terms.clone(),
            bound: target.checked_sub(expr.constant)?,
        })
    }

    /// The same inequality over the least integer coefficients, rounding the bound down.
    pub fn reduce(&self) -> Self {
        let divisor = self.terms.iter().fold(0u128, |divisor, term| {
            Self::gcd(divisor, term.coefficient.unsigned_abs())
        });
        match i128::try_from(divisor) {
            Ok(divisor) if divisor > MIN_REDUCING_DIVISOR => self.divided_by(divisor),
            _ => self.clone(),
        }
    }

    /// Lowers the bound to the largest value the congruence of the sum allows, where `atoms[k]`
    /// is the congruence of the value of term `k`: `L <= B` and `L = r (mod m)` give
    /// `L <= B - ((B - r) mod m)`. The bound stays when the arithmetic overflows.
    pub fn tighten(&self, atoms: &[Congruence]) -> Self {
        Self {
            terms: self.terms.clone(),
            bound: Self::snapped(self.bound, &self.as_expr().congruence(atoms)),
        }
    }

    /// The inequality that follows from this one and `other` once `variable` cancels, when both
    /// bound it from the same side. `None` on overflow or when it cannot cancel.
    pub fn eliminate(&self, other: &Self, variable: Value) -> Option<Self> {
        let (own, theirs) = (
            self.coefficient_of(variable),
            other.coefficient_of(variable),
        );
        let same_side = own != NO_COEFFICIENT && own.signum() == theirs.signum();
        let (scale_own, scale_theirs) = (theirs.checked_abs()?, own.checked_abs()?);
        let combined = self
            .as_expr()
            .scale(scale_own)?
            .sub(&other.as_expr().scale(scale_theirs)?)?;
        let bound = scale_own
            .checked_mul(self.bound)?
            .checked_sub(scale_theirs.checked_mul(other.bound)?)?;
        same_side.then_some(Self {
            terms: combined.terms,
            bound,
        })
    }

    pub fn coefficient_of(&self, value: Value) -> i128 {
        self.terms
            .iter()
            .find(|term| term.value == value)
            .map_or(NO_COEFFICIENT, |term| term.coefficient)
    }
}

impl LinearInequality {
    fn difference(lhs: &LinearExpr, rhs: &LinearExpr, target: i128) -> Option<Self> {
        Self::from_expr(&lhs.sub(rhs)?, target)
    }

    fn both_ways(lhs: &LinearExpr, rhs: &LinearExpr) -> Vec<Self> {
        [
            Self::difference(lhs, rhs, AT_MOST),
            Self::difference(rhs, lhs, AT_MOST),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    fn as_expr(&self) -> LinearExpr {
        LinearExpr {
            constant: NO_COEFFICIENT,
            terms: self.terms.clone(),
        }
    }

    fn divided_by(&self, divisor: i128) -> Self {
        Self {
            terms: self
                .terms
                .iter()
                .map(|term| LinearTerm {
                    value: term.value,
                    coefficient: term.coefficient / divisor,
                })
                .collect(),
            bound: self.bound.div_euclid(divisor),
        }
    }

    fn snapped(bound: i128, congruence: &Congruence) -> i128 {
        i128::try_from(congruence.modulus)
            .ok()
            .filter(|modulus| *modulus > MIN_SNAP_MODULUS)
            .and_then(|modulus| {
                let slack = bound.checked_sub(congruence.remainder)?.rem_euclid(modulus);
                bound.checked_sub(slack)
            })
            .unwrap_or(bound)
    }

    fn gcd(left: u128, right: u128) -> u128 {
        match right {
            0 => left,
            _ => Self::gcd(right, left % right),
        }
    }
}

/// An integer operation that unfolds into a linear form when it cannot wrap.
#[derive(Clone, Copy, Debug)]
enum Arithmetic {
    Add(Value, Value),
    Sub(Value, Value),
    Mul(Value, Value),
}

/// An arithmetic operation whose exact result fits its type, with the domains of its operands.
#[derive(Clone, Copy, Debug)]
struct ExactArithmetic {
    pub operation: Arithmetic,
    pub lhs: IntDomain,
    pub rhs: IntDomain,
}

/// An index `outer * stride + inner`.
#[derive(Clone, Copy, Debug)]
struct BilinearIndex {
    pub outer: Value,
    pub stride: Value,
    pub inner: Value,
}

impl Arithmetic {
    fn of_op(ctx: &Context, def: Ptr<Operation>) -> Option<Self> {
        Self::add(ctx, def)
            .or_else(|| Self::sub(ctx, def))
            .or_else(|| Self::mul(ctx, def))
    }

    fn add(ctx: &Context, def: Ptr<Operation>) -> Option<Self> {
        let op = def.as_op::<IAddOp>(ctx)?;
        Some(Self::Add(op.lhs(ctx), op.rhs(ctx)))
    }

    fn sub(ctx: &Context, def: Ptr<Operation>) -> Option<Self> {
        let op = def.as_op::<ISubOp>(ctx)?;
        Some(Self::Sub(op.lhs(ctx), op.rhs(ctx)))
    }

    fn mul(ctx: &Context, def: Ptr<Operation>) -> Option<Self> {
        let op = def.as_op::<IMulOp>(ctx)?;
        Some(Self::Mul(op.lhs(ctx), op.rhs(ctx)))
    }

    fn operands(&self) -> (Value, Value) {
        match *self {
            Self::Add(lhs, rhs) | Self::Sub(lhs, rhs) | Self::Mul(lhs, rhs) => (lhs, rhs),
        }
    }

    fn sum_operands(&self) -> Option<(Value, Value)> {
        match *self {
            Self::Add(lhs, rhs) => Some((lhs, rhs)),
            Self::Sub(..) | Self::Mul(..) => None,
        }
    }

    fn product_operands(&self) -> Option<(Value, Value)> {
        match *self {
            Self::Mul(lhs, rhs) => Some((lhs, rhs)),
            Self::Add(..) | Self::Sub(..) => None,
        }
    }

    /// The factor that is not `stride`, when `stride` is one of the two.
    fn other_factor(&self, stride: Value) -> Option<Value> {
        let (lhs, rhs) = self.product_operands()?;
        match (lhs == stride, rhs == stride) {
            (_, true) => Some(lhs),
            (true, _) => Some(rhs),
            _ => None,
        }
    }

    /// Whether the exact integer result lies inside the type of `result`, so the operation
    /// does not wrap.
    fn fits(&self, lhs: &IntDomain, rhs: &IntDomain, result: &IntDomain) -> bool {
        self.exact_range(&lhs.range, &rhs.range)
            .is_some_and(|range| range.min >= result.type_min() && range.max <= result.type_max())
    }

    /// The linear form of the result, given those of the operands. A product only unfolds when
    /// one factor is a constant.
    fn combine(
        &self,
        lhs: &LinearExpr,
        rhs: &LinearExpr,
        domains: (&IntDomain, &IntDomain),
    ) -> Option<LinearExpr> {
        match self {
            Self::Add(..) => lhs.add(rhs),
            Self::Sub(..) => lhs.sub(rhs),
            Self::Mul(..) => Self::scaled(lhs, rhs, domains),
        }
    }
}

impl Arithmetic {
    fn exact_range(&self, lhs: &IntRange, rhs: &IntRange) -> Option<IntRange> {
        let candidates = match self {
            Self::Add(..) => vec![lhs.min.checked_add(rhs.min), lhs.max.checked_add(rhs.max)],
            Self::Sub(..) => vec![lhs.min.checked_sub(rhs.max), lhs.max.checked_sub(rhs.min)],
            Self::Mul(..) => vec![
                lhs.min.checked_mul(rhs.min),
                lhs.min.checked_mul(rhs.max),
                lhs.max.checked_mul(rhs.min),
                lhs.max.checked_mul(rhs.max),
            ],
        };
        let values = candidates.into_iter().collect::<Option<Vec<i128>>>()?;
        Some(IntRange {
            min: *values.iter().min()?,
            max: *values.iter().max()?,
        })
    }

    fn scaled(
        lhs: &LinearExpr,
        rhs: &LinearExpr,
        (left, right): (&IntDomain, &IntDomain),
    ) -> Option<LinearExpr> {
        match (left.range.as_constant(), right.range.as_constant()) {
            (_, Some(factor)) => lhs.scale(factor),
            (Some(factor), _) => rhs.scale(factor),
            _ => None,
        }
    }
}

/// Proves that one integer value is below another from the facts that dominate a point of the
/// kernel, over linear forms of the values.
///
/// Proofs are exact integer arguments: an addition, subtraction or product by a constant is read
/// as its linear form only when the range analysis shows its result fits its type, so wrapping
/// operations stay opaque values. Facts come only from the predicate refiner. It is incomplete
/// and never unsound: a cap hit, an overflow or an unknown domain make a query answer `false`.
pub struct LinearChecker<'a> {
    ctx: &'a Context,
    solver: &'a DataflowSolver,
    refiner: &'a mut PredicateRefiner,
    at: Ptr<Operation>,
    /// Arrival Usage: the predicates that hold at `at`, in the order the refiner found them.
    predicates: Vec<Predicate>,
    /// Arrival Usage: the inequalities the predicates state, in the order of the predicates.
    constraints: Vec<LinearInequality>,
    steps: usize,
}

impl<'a> LinearChecker<'a> {
    /// A checker for the facts that hold at `at`.
    pub fn new(
        ctx: &'a Context,
        solver: &'a DataflowSolver,
        refiner: &'a mut PredicateRefiner,
        at: Ptr<Operation>,
    ) -> Self {
        let predicates: Vec<Predicate> = refiner.predicates_at(ctx, at).collect();
        let mut checker = Self {
            ctx,
            solver,
            refiner,
            at,
            predicates,
            constraints: Vec::new(),
            steps: 0,
        };
        checker.constraints = checker.collect_constraints();
        checker
    }

    /// Whether `index < length` holds at the point of the checker, comparing the values as
    /// integers.
    pub fn check_lt(&mut self, index: Value, length: Value) -> bool {
        self.proves_difference(index, length, LESS_THAN) || self.check_bilinear(index, length)
    }

    /// Whether `value >= 0` holds at the point of the checker.
    pub fn check_non_negative(&mut self, value: Value) -> bool {
        self.domain(value)
            .is_some_and(|domain| domain.range.min >= NO_COEFFICIENT)
    }
}

impl LinearChecker<'_> {
    /// The domain of `value` narrowed by the facts that hold at the point of the checker.
    fn domain(&mut self, value: Value) -> Option<IntDomain> {
        let (ctx, solver) = (self.ctx, self.solver);
        let raw = IntegerRangeAnalyzer::domain_of(solver, ctx, value)?;
        Some(self.refiner.refine(ctx, value, self.at, raw, &|other| {
            IntegerRangeAnalyzer::domain_of(solver, ctx, other)
        }))
    }

    fn collect_constraints(&mut self) -> Vec<LinearInequality> {
        let predicates: Vec<Predicate> = self
            .predicates
            .iter()
            .take(MAX_PREDICATES)
            .copied()
            .collect();
        predicates
            .iter()
            .flat_map(|predicate| self.inequalities_of(predicate))
            .collect()
    }

    fn inequalities_of(&mut self, predicate: &Predicate) -> Vec<LinearInequality> {
        let lhs = self.unfold(predicate.lhs, 0);
        let rhs = self.unfold(predicate.rhs, 0);
        LinearInequality::from_predicate(predicate.kind, &lhs, &rhs)
            .into_iter()
            .map(|inequality| self.normalized(inequality))
            .collect()
    }

    fn normalized(&mut self, inequality: LinearInequality) -> LinearInequality {
        let reduced = inequality.reduce();
        let atoms = self.atom_congruences(&reduced.terms);
        reduced.tighten(&atoms)
    }

    fn atom_congruences(&mut self, terms: &[LinearTerm]) -> Vec<Congruence> {
        terms
            .iter()
            .map(|term| {
                self.domain(term.value)
                    .map_or_else(Congruence::any, |domain| domain.congruence)
            })
            .collect()
    }

    /// The linear form of `value`, the value itself when it cannot be unfolded.
    fn unfold(&mut self, value: Value, depth: usize) -> LinearExpr {
        self.try_unfold(value, depth)
            .unwrap_or_else(|| LinearExpr::variable(value))
    }

    fn try_unfold(&mut self, value: Value, depth: usize) -> Option<LinearExpr> {
        let domain = self.domain(value)?;
        match domain.range.as_constant() {
            Some(constant) => Some(LinearExpr::constant(constant)),
            None => self.unfold_arithmetic(value, depth),
        }
    }

    fn unfold_arithmetic(&mut self, value: Value, depth: usize) -> Option<LinearExpr> {
        let exact = self
            .exact_arithmetic(value)
            .filter(|_| depth < MAX_UNFOLD_DEPTH)?;
        let (lhs, rhs) = exact.operation.operands();
        let (left, right) = (self.unfold(lhs, depth + 1), self.unfold(rhs, depth + 1));
        exact
            .operation
            .combine(&left, &right, (&exact.lhs, &exact.rhs))
    }

    /// The arithmetic that defines `value`, when it cannot wrap.
    fn exact_arithmetic(&mut self, value: Value) -> Option<ExactArithmetic> {
        self.exact_arithmetic_at(value, 0)
    }

    fn exact_arithmetic_at(&mut self, value: Value, depth: usize) -> Option<ExactArithmetic> {
        let operation = Arithmetic::of_op(self.ctx, value.defining_op()?)?;
        let (lhs, rhs) = operation.operands();
        let (lhs, rhs) = (
            self.tight_domain(lhs, depth)?,
            self.tight_domain(rhs, depth)?,
        );
        let result = self.domain(value)?;
        operation
            .fits(&lhs, &rhs, &result)
            .then_some(ExactArithmetic {
                operation,
                lhs,
                rhs,
            })
    }

    /// The domain of `value`, its range cut to the exact range of the arithmetic that defines
    /// it when that cannot wrap, so a product of bounded values is bounded.
    fn tight_domain(&mut self, value: Value, depth: usize) -> Option<IntDomain> {
        let domain = self.domain(value)?;
        let range = self
            .exact_range_of(value, depth)
            .and_then(|exact| domain.range.intersect(&exact))
            .unwrap_or(domain.range);
        Some(IntDomain { range, ..domain }.normalize())
    }

    fn exact_range_of(&mut self, value: Value, depth: usize) -> Option<IntRange> {
        (depth < MAX_UNFOLD_DEPTH).then_some(())?;
        let exact = self.exact_arithmetic_at(value, depth + 1)?;
        exact
            .operation
            .exact_range(&exact.lhs.range, &exact.rhs.range)
    }

    fn proves_difference(&mut self, lhs: Value, rhs: Value, target: i128) -> bool {
        let (left, right) = (self.unfold(lhs, 0), self.unfold(rhs, 0));
        let goal = left
            .sub(&right)
            .and_then(|difference| LinearInequality::from_expr(&difference, target));
        self.restart();
        goal.is_some_and(|goal| self.derives(goal, 0))
    }

    fn restart(&mut self) {
        self.steps = 0;
    }

    fn spend_step(&mut self) -> bool {
        self.steps += 1;
        self.steps <= MAX_SEARCH_STEPS
    }

    fn derives(&mut self, goal: LinearInequality, depth: usize) -> bool {
        self.spend_step() && self.settles(goal, depth)
    }

    fn settles(&mut self, goal: LinearInequality, depth: usize) -> bool {
        let goal = self.normalized(goal);
        self.holds_by_intervals(&goal)
            || (depth < MAX_ELIM_VARS && self.derives_by_elimination(&goal, depth))
    }

    fn holds_by_intervals(&mut self, goal: &LinearInequality) -> bool {
        self.upper_bound(&goal.terms)
            .is_some_and(|upper| upper <= goal.bound)
    }

    /// The largest value the sum of `terms` can take, from the domains of its values.
    fn upper_bound(&mut self, terms: &[LinearTerm]) -> Option<i128> {
        terms.iter().try_fold(NO_COEFFICIENT, |sum, term| {
            let domain = self.domain(term.value)?;
            let extreme = match term.coefficient.signum() {
                FIRST_COEFFICIENT => domain.range.max,
                _ => domain.range.min,
            };
            sum.checked_add(term.coefficient.checked_mul(extreme)?)
        })
    }

    fn derives_by_elimination(&mut self, goal: &LinearInequality, depth: usize) -> bool {
        goal.terms
            .iter()
            .any(|term| self.derives_through(goal, term.value, depth))
    }

    fn derives_through(&mut self, goal: &LinearInequality, variable: Value, depth: usize) -> bool {
        let candidates = self.constraints_with(variable);
        candidates
            .iter()
            .filter_map(|constraint| goal.eliminate(constraint, variable))
            .any(|next| self.derives(next, depth + 1))
    }

    fn constraints_with(&self, variable: Value) -> Vec<LinearInequality> {
        self.constraints
            .iter()
            .filter(|constraint| constraint.coefficient_of(variable) != NO_COEFFICIENT)
            .take(MAX_CONSTRAINTS)
            .cloned()
            .collect()
    }
}

impl LinearChecker<'_> {
    /// `index = outer * stride + inner < length` when `0 <= outer < A`, `0 <= inner < stride`
    /// and `A * stride <= length`, none of the products and sums wrapping: the largest index is
    /// `(A - 1) * stride + stride - 1 = A * stride - 1`.
    fn check_bilinear(&mut self, index: Value, length: Value) -> bool {
        self.bilinear_shapes(index)
            .iter()
            .any(|shape| self.bilinear_in_bounds(shape, length))
    }

    fn bilinear_shapes(&mut self, index: Value) -> Vec<BilinearIndex> {
        let operands = self
            .exact_arithmetic(index)
            .and_then(|exact| exact.operation.sum_operands());
        operands
            .into_iter()
            .flat_map(|(lhs, rhs)| [(lhs, rhs), (rhs, lhs)])
            .flat_map(|(product, inner)| self.shapes_with(product, inner))
            .collect()
    }

    fn shapes_with(&mut self, product: Value, inner: Value) -> Vec<BilinearIndex> {
        let factors = self
            .exact_arithmetic(product)
            .and_then(|exact| exact.operation.product_operands());
        factors
            .into_iter()
            .flat_map(|(lhs, rhs)| [(lhs, rhs), (rhs, lhs)])
            .map(|(outer, stride)| BilinearIndex {
                outer,
                stride,
                inner,
            })
            .collect()
    }

    fn bilinear_in_bounds(&mut self, shape: &BilinearIndex, length: Value) -> bool {
        self.check_non_negative(shape.outer)
            && self.check_non_negative(shape.inner)
            && self.proves_difference(shape.inner, shape.stride, LESS_THAN)
            && self
                .outer_bounds(length, shape.stride)
                .into_iter()
                .any(|bound| self.proves_difference(shape.outer, bound, LESS_THAN))
    }

    /// The values `A` such that `A * stride` cannot wrap and is at most `length`.
    fn outer_bounds(&mut self, length: Value, stride: Value) -> Vec<Value> {
        self.products_below(length)
            .into_iter()
            .filter_map(|product| self.outer_of(product, stride))
            .collect()
    }

    fn outer_of(&mut self, product: Value, stride: Value) -> Option<Value> {
        self.exact_arithmetic(product)?
            .operation
            .other_factor(stride)
    }

    /// `length` and the values a predicate states are at most `length`.
    fn products_below(&self, length: Value) -> Vec<Value> {
        core::iter::once(length)
            .chain(
                self.predicates
                    .iter()
                    .flat_map(|predicate| Self::values_below(predicate, length)),
            )
            .collect()
    }

    fn values_below(predicate: &Predicate, length: Value) -> Vec<Value> {
        [predicate.lhs, predicate.rhs]
            .into_iter()
            .filter(|value| Self::states_at_most(predicate, *value, length))
            .collect()
    }

    fn states_at_most(predicate: &Predicate, value: Value, length: Value) -> bool {
        matches!(
            predicate.constraint_on(value),
            Some((PredicateKind::Lt | PredicateKind::Le | PredicateKind::Eq, other)) if other == length
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyses::integer_range::prover::{BoundsProver, BoundsVerdict};
    use crate::analyses::integer_range::test_support::*;
    use alloc::{boxed::Box, format, string::String};
    use cubecl_ir::{
        AddressType,
        attributes::{ATTR_BUFFER_BINDING, BufferBindingAttr, FuncInterface},
    };
    use pliron::{
        builtin::ops::FuncOp, irfmt::parsers::spaced, linked_list::ContainsLinkedList,
        operation::verify_operation, parsable::parse_from_str, result::ExpectOk,
    };

    const K1000: &str = "k1000";
    const K100: &str = "k100";
    const BASE_SMALL: &str = "base_small";
    const V0: &str = "v0";
    const TILE_SMALL: &str = "tile_small";
    const V2: &str = "v2";
    const OFF_SMALL: &str = "off_small";
    const V1: &str = "v1";
    const OFF_VS_TILE: &str = "off_vs_tile";
    const LIMIT: &str = "limit";
    const LIMIT_FITS: &str = "limit_fits";
    const FIRST: &str = "first";
    const SECOND: &str = "second";
    const THIRD: &str = "third";
    const K_INDEX: &str = "k_index";
    const K_LENGTH: &str = "k_length";
    const K0: &str = "k0";
    const K_OFFSET: &str = "k_offset";
    const INDEX_REM: &str = "index_rem";
    const INDEX_DIVISIBLE: &str = "index_divisible";
    const LENGTH_REM: &str = "length_rem";
    const LENGTH_DIVISIBLE: &str = "length_divisible";
    const K10: &str = "k10";
    const FAR: &str = "far";
    const U_GREATER_THAN_OR_EQUAL: &str = "u_greater_than_or_equal";
    const NEAR: &str = "near";
    const V3: &str = "v3";
    const VALUE_1000: i128 = 1000;
    const VALUE_100: i128 = 100;
    const VALUE_1: i128 = 1;

    /// The verdict on each index of `body`, a kernel over the buffer `buf`, its length `len`
    /// and the index arguments `v0` to `v3`.
    fn verdicts(body: &str) -> Result<Vec<BoundsVerdict>> {
        let input = format!(
            r#"
          builtin.func @f: builtin.function <({BUFFER}, cube.index, cube.index, cube.index, cube.index) -> ()> [] {{
            ^entry(buf: {BUFFER}, v0: cube.index, v1: cube.index, v2: cube.index, v3: cube.index):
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
        let mut prover = BoundsProver::new(ctx, root)?;
        Ok(index_ops(ctx, root)
            .into_iter()
            .map(|op| prover.prove(ctx, op))
            .collect())
    }

    fn verdict(body: &str) -> Result<BoundsVerdict> {
        Ok(verdicts(body)?[0])
    }

    /// `count` distinct values.
    fn values(count: usize) -> Result<(Context, Vec<Value>)> {
        let constants: String = (0..count)
            .map(|n| constant(&format!("k{n}"), n as i128))
            .collect();
        let input = format!(
            r#"
          builtin.func @f: builtin.function <() -> ()> [] {{
            ^entry():
              {constants}
              branch.return
          }}
        "#
        );
        let mut ctx = Context::new();
        ctx.set_address_type(AddressType::U32);
        let root =
            parse_from_str(spaced(Operation::top_level_parser()), &mut ctx, &input).expect_ok(&ctx);
        verify_operation(root, &ctx)?;
        let entry = root
            .deref(&ctx)
            .get_region(0)
            .deref(&ctx)
            .get_head()
            .unwrap();
        let found: Vec<Value> = entry
            .deref(&ctx)
            .iter(&ctx)
            .take(count)
            .map(|op| op.result(&ctx))
            .collect();
        Ok((ctx, found))
    }

    fn term(value: Value, coefficient: i128) -> LinearTerm {
        LinearTerm { value, coefficient }
    }

    fn multiple_of(modulus: u128) -> Congruence {
        Congruence::multiple_of(modulus)
    }

    /// Facts for `off < tile`, `base + tile <= len` and the ranges that keep sums from wrapping.
    fn base_offset_facts(offset_vs_tile: &str) -> String {
        [
            constant(K1000, VALUE_1000),
            constant(K100, VALUE_100),
            compare(BASE_SMALL, U_LESS_THAN, V0, K1000),
            compare(TILE_SMALL, U_LESS_THAN, V2, K100),
            compare(OFF_SMALL, U_LESS_THAN, V1, K100),
            compare(OFF_VS_TILE, offset_vs_tile, V1, V2),
            arithmetic(LIMIT, I_ADD, V0, V2),
            compare(LIMIT_FITS, U_LESS_THAN_OR_EQUAL, LIMIT, LEN),
            arithmetic(AT, I_ADD, V0, V1),
        ]
        .join("\n")
    }

    const BASE_OFFSET_GUARDS: [&str; 5] =
        [BASE_SMALL, TILE_SMALL, OFF_SMALL, OFF_VS_TILE, LIMIT_FITS];

    #[test]
    fn cancel_common_base_proves_offset_lt() -> Result<()> {
        let facts = base_offset_facts(U_LESS_THAN);
        let body = format!("{facts}\n{}", guarded(&BASE_OFFSET_GUARDS, &read("at")));
        assert_eq!(verdict(&body)?, BoundsVerdict::InBounds);
        Ok(())
    }

    #[test]
    fn keeps_offset_unknown_when_offset_may_equal_tile() -> Result<()> {
        let facts = base_offset_facts(U_LESS_THAN_OR_EQUAL);
        let body = format!("{facts}\n{}", guarded(&BASE_OFFSET_GUARDS, &read("at")));
        assert_eq!(verdict(&body)?, BoundsVerdict::Unknown);
        Ok(())
    }

    #[test]
    fn keeps_offset_unknown_when_a_constraint_does_not_dominate_the_index() -> Result<()> {
        let facts = base_offset_facts(U_LESS_THAN);
        let outside = &BASE_OFFSET_GUARDS[..4];
        let body = format!("{facts}\n{}", guarded(outside, &read("at")));
        assert_eq!(verdict(&body)?, BoundsVerdict::Unknown);
        Ok(())
    }

    fn chain_facts(links: [&str; 3]) -> String {
        [
            compare(FIRST, links[0], V0, V1),
            compare(SECOND, links[1], V1, V2),
            compare(THIRD, links[2], V2, LEN),
        ]
        .join("\n")
    }

    #[test]
    fn transitivity_chain_proves_lt() -> Result<()> {
        let facts = chain_facts([U_LESS_THAN, U_LESS_THAN_OR_EQUAL, U_LESS_THAN]);
        let body = format!("{facts}\n{}", guarded(&[FIRST, SECOND, THIRD], &read(V0)));
        assert_eq!(verdict(&body)?, BoundsVerdict::InBounds);
        Ok(())
    }

    #[test]
    fn keeps_chain_of_weak_links_unknown() -> Result<()> {
        let weak = U_LESS_THAN_OR_EQUAL;
        let facts = chain_facts([weak, weak, weak]);
        let body = format!("{facts}\n{}", guarded(&[FIRST, SECOND, THIRD], &read(V0)));
        assert_eq!(verdict(&body)?, BoundsVerdict::Unknown);
        Ok(())
    }

    #[test]
    fn keeps_broken_chain_unknown() -> Result<()> {
        let facts = chain_facts([U_LESS_THAN, U_LESS_THAN, U_LESS_THAN]);
        let body = format!("{facts}\n{}", guarded(&["first", "third"], &read("v0")));
        assert_eq!(verdict(&body)?, BoundsVerdict::Unknown);
        Ok(())
    }

    /// `v0 + offset < len` where `v0 < len`, `v0` is a multiple of `index_modulus` and `len` of
    /// `length_modulus`.
    fn vector_load(index_modulus: i128, length_modulus: i128, offset: i128) -> String {
        let facts = [
            constant(K_INDEX, index_modulus),
            constant(K_LENGTH, length_modulus),
            constant(K0, VALUE_0),
            constant(K_OFFSET, offset),
            compare(BELOW, U_LESS_THAN, V0, LEN),
            arithmetic(INDEX_REM, U_REM, V0, K_INDEX),
            compare(INDEX_DIVISIBLE, I_EQUAL, INDEX_REM, K0),
            arithmetic(LENGTH_REM, U_REM, LEN, K_LENGTH),
            compare(LENGTH_DIVISIBLE, I_EQUAL, LENGTH_REM, K0),
            arithmetic(AT, I_ADD, V0, K_OFFSET),
        ]
        .join("\n");
        let guards = [BELOW, INDEX_DIVISIBLE, LENGTH_DIVISIBLE];
        format!("{facts}\n{}", guarded(&guards, &read("at")))
    }

    #[test]
    fn congruence_tightening_proves_vector_load_in_bounds() -> Result<()> {
        assert_eq!(
            verdict(&vector_load(LANES, LANES, LAST_LANE))?,
            BoundsVerdict::InBounds
        );
        Ok(())
    }

    #[test]
    fn keeps_vector_load_unknown_when_offset_reaches_the_next_vector() -> Result<()> {
        assert_eq!(
            verdict(&vector_load(LANES, LANES, NEXT_LANE))?,
            BoundsVerdict::Unknown
        );
        Ok(())
    }

    #[test]
    fn keeps_vector_load_unknown_when_length_is_only_a_multiple_of_two() -> Result<()> {
        assert_eq!(
            verdict(&vector_load(LANES, HALF_LANES, LAST_LANE))?,
            BoundsVerdict::Unknown
        );
        Ok(())
    }

    #[test]
    fn keeps_vector_load_unknown_when_index_is_only_a_multiple_of_two() -> Result<()> {
        assert_eq!(
            verdict(&vector_load(HALF_LANES, LANES, LAST_LANE))?,
            BoundsVerdict::Unknown
        );
        Ok(())
    }

    #[test]
    fn wrapping_add_stays_opaque_and_unknown() -> Result<()> {
        let body = [
            compare(BELOW, U_LESS_THAN, V0, LEN),
            arithmetic(SHIFTED, I_SUB, V0, V1),
            guarded(&[BELOW], &read(SHIFTED)),
        ]
        .join("\n");
        assert_eq!(verdict(&body)?, BoundsVerdict::Unknown);
        assert_eq!(verdict(&shifted_bound(&[BELOW])?)?, BoundsVerdict::Unknown);
        Ok(())
    }

    /// `v0` is read under the fact `v0 + 10 < len`, with `guards` also holding.
    fn shifted_bound(guards: &[&str]) -> Result<String> {
        let facts = [
            constant(K10, VALUE_10),
            compare(NEAR, U_LESS_THAN, V0, K10),
            arithmetic(SHIFTED, I_ADD, V0, K10),
            compare(BELOW, U_LESS_THAN, SHIFTED, LEN),
        ]
        .join("\n");
        Ok(format!("{facts}\n{}", guarded(guards, &read(V0))))
    }

    #[test]
    fn addition_that_cannot_wrap_unfolds() -> Result<()> {
        assert_eq!(
            verdict(&shifted_bound(&[NEAR, BELOW])?)?,
            BoundsVerdict::InBounds
        );
        Ok(())
    }

    #[test]
    fn mismatched_signedness_predicate_is_ignored_by_the_checker() -> Result<()> {
        let body = [
            compare(BELOW, S_LESS_THAN, V0, LEN),
            guarded(&[BELOW], &read(V0)),
        ]
        .join("\n");
        assert_eq!(verdict(&body)?, BoundsVerdict::Unknown);
        Ok(())
    }

    #[test]
    fn subtraction_that_cannot_wrap_unfolds() -> Result<()> {
        let body = [
            constant(K10, VALUE_10),
            compare(BELOW, U_LESS_THAN, V0, LEN),
            compare(FAR, U_GREATER_THAN_OR_EQUAL, V0, K10),
            compare(NEAR, U_LESS_THAN, V1, K10),
            arithmetic(SHIFTED, I_SUB, V0, V1),
            guarded(&[BELOW, FAR, NEAR], &read(SHIFTED)),
        ]
        .join("\n");
        assert_eq!(verdict(&body)?, BoundsVerdict::InBounds);
        Ok(())
    }

    #[test]
    fn bilinear_2d_index_proves_row_stride_plus_col_in_bounds() -> Result<()> {
        assert_eq!(
            verdict(&tiled_index(U_LESS_THAN, [V0, V1, V2, V3]))?,
            BoundsVerdict::InBounds
        );
        Ok(())
    }

    #[test]
    fn bilinear_fails_closed_when_col_may_reach_stride() -> Result<()> {
        assert_eq!(
            verdict(&tiled_index(U_LESS_THAN_OR_EQUAL, [V0, V1, V2, V3]))?,
            BoundsVerdict::Unknown
        );
        Ok(())
    }

    #[test]
    fn bilinear_fails_closed_when_the_product_may_wrap() -> Result<()> {
        let unbounded = tiled_index(U_LESS_THAN, [V0, V1, V2, V3])
            .replace(&format!("{V3}, {CAP}"), &format!("{V3}, {V2}"));
        assert_eq!(verdict(&unbounded)?, BoundsVerdict::Unknown);
        Ok(())
    }

    #[test]
    fn budget_cap_returns_unknown_never_unsound() -> Result<()> {
        let (_ctx, found) = values(MAX_TERMS + 1)?;
        let sum = found[..MAX_TERMS]
            .iter()
            .try_fold(LinearExpr::constant(VALUE_0), |sum, value| {
                sum.add(&LinearExpr::variable(*value))
            });
        assert_eq!(sum.as_ref().map(|sum| sum.terms.len()), Some(MAX_TERMS));
        let over = sum.and_then(|sum| sum.add(&LinearExpr::variable(found[MAX_TERMS])));
        assert_eq!(over, None);
        let overflow = LinearExpr::constant(i128::MAX).add(&LinearExpr::constant(VALUE_1));
        assert_eq!(overflow, None);
        Ok(())
    }

    #[test]
    fn cancelling_terms_leave_the_form() -> Result<()> {
        let (_ctx, found) = values(2)?;
        let sum = LinearExpr::variable(found[0]).add(&LinearExpr::variable(found[1]));
        let back = sum.and_then(|sum| sum.sub(&LinearExpr::variable(found[1])));
        assert_eq!(back, Some(LinearExpr::variable(found[0])));
        Ok(())
    }

    #[test]
    fn tighten_snaps_the_bound_to_the_modulus() -> Result<()> {
        let (_ctx, found) = values(2)?;
        let inequality = LinearInequality {
            terms: vec![term(found[0], 1), term(found[1], -1)],
            bound: -1,
        };
        let tight = inequality.tighten(&[multiple_of(4), multiple_of(4)]);
        assert_eq!(tight.bound, -4);
        let loose = inequality.tighten(&[multiple_of(4), Congruence::any()]);
        assert_eq!(loose.bound, -1);
        let mixed = inequality.tighten(&[multiple_of(4), multiple_of(2)]);
        assert_eq!(mixed.bound, -2);
        Ok(())
    }

    #[test]
    fn reduce_divides_by_the_gcd_and_rounds_the_bound_down() -> Result<()> {
        let (_ctx, found) = values(2)?;
        let inequality = LinearInequality {
            terms: vec![term(found[0], 4), term(found[1], -6)],
            bound: -3,
        };
        let reduced = inequality.reduce();
        assert_eq!(reduced.terms, vec![term(found[0], 2), term(found[1], -3)]);
        assert_eq!(reduced.bound, -2);
        Ok(())
    }

    #[test]
    fn eliminate_needs_the_same_side_and_cancels_the_variable() -> Result<()> {
        let (_ctx, found) = values(3)?;
        let (a, b, c) = (found[0], found[1], found[2]);
        let goal = LinearInequality {
            terms: vec![term(a, 1), term(c, -1)],
            bound: -1,
        };
        let step = LinearInequality {
            terms: vec![term(a, 1), term(b, -1)],
            bound: -1,
        };
        let opposite = LinearInequality {
            terms: vec![term(a, -1), term(b, 1)],
            bound: 0,
        };
        let next = goal.eliminate(&step, a).expect("should cancel");
        assert_eq!(next.terms, vec![term(c, -1), term(b, 1)]);
        assert_eq!(next.bound, 0);
        assert_eq!(goal.eliminate(&opposite, a), None);
        assert_eq!(goal.eliminate(&step, b), None);
        Ok(())
    }
}
