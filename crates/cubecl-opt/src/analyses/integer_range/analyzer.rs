use cubecl_ir::{
    Builtin,
    attributes::{EntrypointAbiAttr, EntrypointInterface},
    dialect::{
        OperationPtrExt,
        bitwise::{ShiftLeftOp, ShiftRightOp},
        cmp::{SMaxOp, SMinOp, UMaxOp, UMinOp},
        general::{BufferLenOp, CastOp, ReadBuiltinOp, SelectOp},
        math::{IAddOp, IMulOp, ISubOp, SDivOp, SRemOp, UDivOp, URemOp},
    },
    interfaces::{
        ConstantAttr, TypedExt,
        control_flow::{LoopBoundsInterface, RegionSuccessor},
    },
    prelude::*,
    settings::Dim3,
};
use pliron::{
    attribute::attr_cast,
    builtin::{ops::ConstantOp, types::IntegerType},
    printable::Printable,
    value::DefiningEntity,
};
use smallvec::SmallVec;

use super::{
    domain::{Congruence, IntDomain, IntDomainState, IntRange},
    refiner::PredicateKind,
};
use crate::analyses::dataflow_solver::{
    DataflowSolver, ProgramPoint, ReadRef, WriteRef,
    dead_code::DeadCodeAnalysis,
    sparse::{LatticeValue, SparseForward, SparseForwardDataflowAnalysis, SparseLattice},
};

/// Updates a value tolerates before its bounds are sent to the end of their direction.
const WIDEN_THRESHOLD: u8 = 3;

const FLAG_FALSE: i128 = 0;
const FLAG_TRUE: i128 = 1;

const NO_MIN_LEN: u64 = 0;
const NO_DIVISOR: u64 = 1;

/// The type in which builtin bounds are built before converting to the builtin's own type.
const WIDEST_BIT_WIDTH: u8 = 64;
const WIDEST_SIGNED: bool = true;

/// Lattice value of an integer value: its state and how many times the state changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntRangeValue {
    pub state: IntDomainState,
    pub updates: u8,
}

/// Width and signedness of an integer typed value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IntInfo {
    bit_width: u8,
    signed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IntOpKind {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Shl,
    Shr,
    Min,
    Max,
    Select,
    Cast,
    Compare(PredicateKind),
}

/// Forward analysis of the range and congruence of every integer value.
///
/// Values of other types are unknown, and so is any integer an operation it does not model
/// produces.
#[derive(Default)]
pub struct IntegerRangeAnalyzer;

pub(crate) type IntegerRangeAnalysis = SparseForward<IntegerRangeAnalyzer>;
pub(crate) type IntegerRangeLattice = SparseLattice<IntRangeValue>;

impl IntRangeValue {
    pub fn new(state: IntDomainState) -> Self {
        Self { state, updates: 0 }
    }

    /// The join of both states, widened once the state changed more than the threshold allows.
    pub fn joined(&self, other: &Self) -> Self {
        let joined = self.state.join(&other.state);
        match joined == self.state {
            true => *self,
            false => self.updated(joined),
        }
    }
}

impl IntRangeValue {
    fn updated(&self, joined: IntDomainState) -> Self {
        let updates = self.updates.saturating_add(1);
        let state = match updates > WIDEN_THRESHOLD {
            true => self.state.widen(&joined),
            false => joined,
        };
        Self { state, updates }
    }
}

impl Printable for IntDomainState {
    fn fmt(
        &self,
        _ctx: &Context,
        _state: &pliron::printable::State,
        f: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl Printable for IntRangeValue {
    fn fmt(
        &self,
        ctx: &Context,
        state: &pliron::printable::State,
        f: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result {
        Printable::fmt(&self.state, ctx, state, f)
    }
}

impl LatticeValue for IntRangeValue {
    fn join(this: &SparseLattice<Self>, rhs: &Self) -> Self {
        this.value().joined(rhs)
    }
}

impl IntegerRangeAnalyzer {
    /// The domain `solver` computed for `value`, or `None` for a non-integer or unreached value.
    pub fn domain_of(solver: &DataflowSolver, ctx: &Context, value: Value) -> Option<IntDomain> {
        let info = Self::int_info(ctx, value)?;
        let state = solver
            .lookup_state::<IntegerRangeLattice>(value)?
            .deref()
            .value()
            .state;
        state.as_domain(info.bit_width, info.signed)
    }

    /// Whether `value` is a signed integer, `None` when it is not an integer. Indices and
    /// booleans are unsigned.
    pub fn is_signed(ctx: &Context, value: Value) -> Option<bool> {
        Self::int_info(ctx, value).map(|info| info.signed)
    }

    /// The entrypoint ABI of the function that holds `op`.
    pub fn entrypoint_abi(ctx: &Context, op: Ptr<Operation>) -> Option<EntrypointAbiAttr> {
        let mut current = Some(op);
        while let Some(candidate) = current {
            let abi = candidate
                .cast::<dyn EntrypointInterface>(ctx)
                .and_then(|entry| entry.get_entrypoint_abi(ctx));
            if let Some(abi) = abi {
                return Some(abi);
            }
            current = candidate.deref(ctx).get_parent_op(ctx);
        }
        None
    }

    /// Inclusive bounds of a builtin for a cube of `cube_dim` units, when they are known.
    pub fn builtin_bounds(builtin: Builtin, cube_dim: Dim3) -> Option<(u64, u64)> {
        let extent = |dim: u32| u64::from(dim).checked_sub(1).map(|max| (0, max));
        let units = || {
            let count = u64::from(cube_dim.x)
                .checked_mul(u64::from(cube_dim.y))?
                .checked_mul(u64::from(cube_dim.z))?;
            count.checked_sub(1).map(|max| (0, max))
        };
        match builtin {
            Builtin::CubeDimX => Some((cube_dim.x.into(), cube_dim.x.into())),
            Builtin::CubeDimY => Some((cube_dim.y.into(), cube_dim.y.into())),
            Builtin::CubeDimZ => Some((cube_dim.z.into(), cube_dim.z.into())),
            Builtin::UnitPosX => extent(cube_dim.x),
            Builtin::UnitPosY => extent(cube_dim.y),
            Builtin::UnitPosZ => extent(cube_dim.z),
            Builtin::UnitPos | Builtin::UnitPosPlane => units(),
            _ => None,
        }
    }

    /// Inclusive bounds of a builtin for a static grid of `cube_count` cubes of `cube_dim` units.
    /// Bounds are clamped to `u32`, the type of these builtins.
    pub fn grid_bounds(builtin: Builtin, cube_dim: Dim3, cube_count: Dim3) -> Option<(u64, u64)> {
        let cubes = Self::volume(cube_count);
        let units = Self::volume(cube_dim);
        match builtin {
            _ if cubes == 0 => None,
            Builtin::CubeCountX => Self::exact(cube_count.x.into()),
            Builtin::CubeCountY => Self::exact(cube_count.y.into()),
            Builtin::CubeCountZ => Self::exact(cube_count.z.into()),
            Builtin::CubeCount => Self::exact(cubes),
            Builtin::CubePosX => Self::positions(cube_count.x.into(), 1),
            Builtin::CubePosY => Self::positions(cube_count.y.into(), 1),
            Builtin::CubePosZ => Self::positions(cube_count.z.into(), 1),
            Builtin::CubePos => Self::positions(cubes, 1),
            Builtin::AbsolutePosX => Self::positions(cube_count.x.into(), cube_dim.x.into()),
            Builtin::AbsolutePosY => Self::positions(cube_count.y.into(), cube_dim.y.into()),
            Builtin::AbsolutePosZ => Self::positions(cube_count.z.into(), cube_dim.z.into()),
            Builtin::AbsolutePos => Self::positions(cubes, units),
            _ => None,
        }
    }
}

impl IntegerRangeAnalyzer {
    fn volume(dim: Dim3) -> u128 {
        u128::from(dim.x) * u128::from(dim.y) * u128::from(dim.z)
    }

    fn clamp_to_u32(value: u128) -> u64 {
        value.min(u128::from(u32::MAX)) as u64
    }

    /// The singleton `value`, `None` when it does not fit the `u32` of the builtin.
    fn exact(value: u128) -> Option<(u64, u64)> {
        let value = u64::from(u32::try_from(value).ok()?);
        Some((value, value))
    }

    /// Positions `0..count * per_cube`, `None` when empty.
    fn positions(count: u128, per_cube: u128) -> Option<(u64, u64)> {
        let max = count.saturating_mul(per_cube).checked_sub(1)?;
        Some((0, Self::clamp_to_u32(max)))
    }

    /// Bounds of `builtin` from the entrypoint ABI, the static grid included when it has one.
    fn abi_bounds(builtin: Builtin, abi: &EntrypointAbiAttr) -> Option<(u64, u64)> {
        Self::builtin_bounds(builtin, abi.cube_dim)
            .or_else(|| Self::grid_bounds(builtin, abi.cube_dim, abi.cube_count?))
    }

    /// The domain of `result` given the domains of the operands of an operation of `kind`.
    fn apply(
        kind: IntOpKind,
        operands: &[Option<IntDomain>],
        result: IntInfo,
    ) -> Option<IntDomain> {
        match (kind, operands) {
            (IntOpKind::Add, [Some(lhs), Some(rhs)]) => Some(lhs.add(rhs)),
            (IntOpKind::Sub, [Some(lhs), Some(rhs)]) => Some(lhs.sub(rhs)),
            (IntOpKind::Mul, [Some(lhs), Some(rhs)]) => Some(lhs.mul(rhs)),
            (IntOpKind::Div, [Some(lhs), Some(rhs)]) => Some(lhs.div(rhs)),
            (IntOpKind::Rem, [Some(lhs), Some(rhs)]) => Some(lhs.rem(rhs)),
            (IntOpKind::Shl, [Some(lhs), Some(rhs)]) => Some(lhs.shl(rhs)),
            (IntOpKind::Shr, [Some(lhs), Some(rhs)]) => Some(lhs.shr(rhs)),
            (IntOpKind::Min, [Some(lhs), Some(rhs)]) => Some(lhs.min(rhs)),
            (IntOpKind::Max, [Some(lhs), Some(rhs)]) => Some(lhs.max(rhs)),
            (IntOpKind::Select, [_, Some(left), Some(right)]) => Some(left.join(right)),
            (IntOpKind::Cast, [Some(input)]) => {
                Some(input.to_type(result.bit_width, result.signed))
            }
            (IntOpKind::Compare(predicate), [Some(lhs), Some(rhs)]) => {
                Some(Self::flag(predicate.decide(lhs, rhs), result))
            }
            _ => None,
        }
    }

    fn flag(decided: Option<bool>, result: IntInfo) -> IntDomain {
        let range = match decided {
            Some(holds) => IntRange::singleton(i128::from(holds)),
            None => IntRange::new(FLAG_FALSE, FLAG_TRUE),
        };
        IntDomain::with_range(range, result.bit_width, result.signed)
    }

    fn kind_of(ctx: &Context, op: Ptr<Operation>) -> Option<IntOpKind> {
        let id = op.dyn_op(ctx).get_opid();
        let table = [
            (IAddOp::get_opid_static(), IntOpKind::Add),
            (ISubOp::get_opid_static(), IntOpKind::Sub),
            (IMulOp::get_opid_static(), IntOpKind::Mul),
            (SDivOp::get_opid_static(), IntOpKind::Div),
            (UDivOp::get_opid_static(), IntOpKind::Div),
            (SRemOp::get_opid_static(), IntOpKind::Rem),
            (URemOp::get_opid_static(), IntOpKind::Rem),
            (ShiftLeftOp::get_opid_static(), IntOpKind::Shl),
            (ShiftRightOp::get_opid_static(), IntOpKind::Shr),
            (SMinOp::get_opid_static(), IntOpKind::Min),
            (UMinOp::get_opid_static(), IntOpKind::Min),
            (SMaxOp::get_opid_static(), IntOpKind::Max),
            (UMaxOp::get_opid_static(), IntOpKind::Max),
            (SelectOp::get_opid_static(), IntOpKind::Select),
            (CastOp::get_opid_static(), IntOpKind::Cast),
        ];
        table
            .into_iter()
            .find(|(known, _)| *known == id)
            .map(|(_, kind)| kind)
            .or_else(|| PredicateKind::of_op(ctx, op).map(IntOpKind::Compare))
    }

    fn int_info(ctx: &Context, value: Value) -> Option<IntInfo> {
        if value.is_index(ctx) {
            let bit_width = ctx.address_type().size_bits() as u8;
            return Some(IntInfo {
                bit_width,
                signed: false,
            });
        }
        if value.is_bool(ctx) {
            return Some(IntInfo {
                bit_width: 1,
                signed: false,
            });
        }
        let ty = value.get_type(ctx).deref(ctx);
        let int = ty.downcast_ref::<IntegerType>()?;
        let bit_width = u8::try_from(int.width())
            .ok()
            .filter(|width| *width <= 64)?;
        Some(IntInfo {
            bit_width,
            signed: int.is_signed(),
        })
    }

    fn constant(ctx: &Context, op: Ptr<Operation>, result: IntInfo) -> Option<IntDomain> {
        let constant = op.as_op::<ConstantOp>(ctx)?;
        let attr = constant.get_attr_builtin_constant_value(ctx)?;
        let value = attr_cast::<dyn ConstantAttr>(&**attr)?.as_const_val(ctx)?;
        Self::constant_domain(value, result)
    }

    fn constant_domain(value: cubecl_ir::ConstantValue, result: IntInfo) -> Option<IntDomain> {
        let (value, signed) = match value {
            cubecl_ir::ConstantValue::Int(value) => (i128::from(value), true),
            cubecl_ir::ConstantValue::UInt(value) => (i128::from(value), false),
            cubecl_ir::ConstantValue::Bool(value) => (i128::from(value), false),
            _ => return None,
        };
        Some(IntDomain::singleton(value, 64, signed).to_type(result.bit_width, result.signed))
    }

    fn builtin(ctx: &Context, op: Ptr<Operation>, result: IntInfo) -> Option<IntDomain> {
        let builtin = op.as_op::<ReadBuiltinOp>(ctx)?.builtin(ctx).0;
        let abi = Self::entrypoint_abi(ctx, op)?;
        let (min, max) = Self::abi_bounds(builtin, &abi)?;
        let range = IntRange::new(i128::from(min), i128::from(max));
        Some(
            IntDomain::with_range(range, WIDEST_BIT_WIDTH, WIDEST_SIGNED)
                .to_type(result.bit_width, result.signed),
        )
    }

    /// The length of a buffer from the launch contract: at least what its facts say, and a
    /// multiple of what they say it divides by. A minimum the type cannot hold gives no lower bound.
    /// `None` when the contract states nothing of it.
    fn buffer_len(ctx: &Context, op: Ptr<Operation>, result: IntInfo) -> Option<IntDomain> {
        let binding = op.as_op::<BufferLenOp>(ctx)?.buffer_idx(ctx).0;
        let contract = Self::entrypoint_abi(ctx, op)?.contract?;
        let (min_len, divisor) = (contract.min_len_of(binding), contract.divisor_of(binding));
        let states_nothing = min_len == NO_MIN_LEN && divisor == NO_DIVISOR;
        let top = IntDomain::top(result.bit_width, result.signed);
        let lower = Some(i128::from(min_len))
            .filter(|min| *min <= top.type_max())
            .unwrap_or(i128::from(NO_MIN_LEN));
        let range = IntRange::new(lower, top.type_max());
        let congruence = Congruence::multiple_of(u128::from(divisor));
        (!states_nothing).then(|| {
            IntDomain {
                range,
                congruence,
                ..top
            }
            .normalize()
        })
    }

    /// The state of the result of `op`, or `None` when an operand is not computed yet.
    fn transfer(
        ctx: &Context,
        op: Ptr<Operation>,
        result: IntInfo,
        operands: &[ReadRef<IntegerRangeLattice>],
    ) -> Option<IntDomainState> {
        let mut domains = SmallVec::<[Option<IntDomain>; 3]>::new();
        for (operand, lattice) in op.operands(ctx).into_iter().zip(operands) {
            domains.push(Self::operand_domain(ctx, operand, lattice)?);
        }
        let domain = Self::constant(ctx, op, result)
            .or_else(|| Self::builtin(ctx, op, result))
            .or_else(|| Self::buffer_len(ctx, op, result))
            .or_else(|| {
                let kind = Self::kind_of(ctx, op)?;
                Self::apply(kind, &domains, result)
            });
        Some(domain.map_or(IntDomainState::Top, IntDomainState::Bounded))
    }

    /// The domain of an operand: `None` when it is not computed yet, `Some(None)` when it is not
    /// an integer.
    fn operand_domain(
        ctx: &Context,
        operand: Value,
        lattice: &ReadRef<IntegerRangeLattice>,
    ) -> Option<Option<IntDomain>> {
        let Some(info) = Self::int_info(ctx, operand) else {
            return Some(None);
        };
        let state = lattice.deref().value().state;
        state.as_domain(info.bit_width, info.signed).map(Some)
    }

    fn set(
        solver: &DataflowSolver,
        ctx: &Context,
        lattice: &WriteRef<IntegerRangeLattice>,
        state: IntDomainState,
    ) {
        solver.update_state(ctx, lattice, |it| it.join(&IntRangeValue::new(state)));
    }

    fn induction(
        this: &IntegerRangeAnalysis,
        solver: &DataflowSolver,
        ctx: &Context,
        bounds: &dyn LoopBoundsInterface,
        lattice: &WriteRef<IntegerRangeLattice>,
    ) {
        let induction = bounds.induction_var(ctx);
        let (Some(info), DefiningEntity::Block(body)) =
            (Self::int_info(ctx, induction), induction.defining_entity())
        else {
            return this.set_all_to_entry_states(solver, ctx, core::slice::from_ref(lattice));
        };
        let point = ProgramPoint::at_block_start(ctx, body);
        let read = |value: Value| {
            let state = this
                .get_lattice_element_for(solver, point, value)
                .deref()
                .value()
                .state;
            let info = Self::int_info(ctx, value)?;
            state.as_domain(info.bit_width, info.signed)
        };
        let (Some(start), Some(end), Some(step)) = (
            read(bounds.start(ctx)),
            read(bounds.end(ctx)),
            read(bounds.step(ctx)),
        ) else {
            return;
        };
        let domain = IntDomain::induction(&start, &end, &step).to_type(info.bit_width, info.signed);
        Self::set(solver, ctx, lattice, IntDomainState::Bounded(domain));
    }
}

impl SparseForwardDataflowAnalysis for IntegerRangeAnalyzer {
    type LatticeValue = IntRangeValue;

    fn on_load(&self, solver: &mut DataflowSolver) {
        solver.ensure_loaded(DeadCodeAnalysis::default);
    }

    fn visit_operation(
        this: &IntegerRangeAnalysis,
        solver: &DataflowSolver,
        ctx: &Context,
        op: Ptr<Operation>,
        operands: &[ReadRef<IntegerRangeLattice>],
        results: &[WriteRef<IntegerRangeLattice>],
    ) -> Result<()> {
        let int_result = match (results, op.deref(ctx).num_regions()) {
            ([result], 0) => Self::int_info(ctx, op.result(ctx)).map(|info| (result, info)),
            _ => None,
        };
        let Some((result, info)) = int_result else {
            this.set_all_to_entry_states(solver, ctx, results);
            return Ok(());
        };
        if let Some(state) = Self::transfer(ctx, op, info, operands) {
            Self::set(solver, ctx, result, state);
        }
        Ok(())
    }

    fn visit_non_control_flow_arguments(
        this: &IntegerRangeAnalysis,
        solver: &DataflowSolver,
        ctx: &Context,
        op: Ptr<Operation>,
        _successor: RegionSuccessor,
        non_successor_inputs: &[Value],
        non_successor_input_lattices: &[WriteRef<IntegerRangeLattice>],
    ) {
        let Some(bounds) = op.cast::<dyn LoopBoundsInterface>(ctx) else {
            return this.set_all_to_entry_states(solver, ctx, non_successor_input_lattices);
        };
        let induction = bounds.induction_var(ctx);
        for (input, lattice) in non_successor_inputs
            .iter()
            .zip(non_successor_input_lattices)
        {
            match *input == induction {
                true => Self::induction(this, solver, ctx, &*bounds, lattice),
                false => this.set_all_to_entry_states(solver, ctx, core::slice::from_ref(lattice)),
            }
        }
    }

    fn set_to_entry_state(
        _this: &IntegerRangeAnalysis,
        solver: &DataflowSolver,
        ctx: &Context,
        lattice: &WriteRef<IntegerRangeLattice>,
    ) {
        Self::set(solver, ctx, lattice, IntDomainState::Top);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const U32: IntInfo = IntInfo {
        bit_width: 32,
        signed: false,
    };

    const U32_BITS: u8 = 32;
    const UNSIGNED: bool = false;

    fn u32_domain(min: i128, max: i128) -> IntDomain {
        IntDomain::with_range(IntRange::new(min, max), U32_BITS, UNSIGNED)
    }

    fn bounded(min: i128, max: i128) -> IntRangeValue {
        IntRangeValue::new(IntDomainState::Bounded(u32_domain(min, max)))
    }

    #[test]
    fn apply_add_uses_domain_transfer() {
        let sum = IntegerRangeAnalyzer::apply(
            IntOpKind::Add,
            &[Some(u32_domain(1, 5)), Some(u32_domain(10, 20))],
            U32,
        );
        assert_eq!(sum.map(|domain| domain.range), Some(IntRange::new(11, 25)));
    }

    #[test]
    fn apply_with_unknown_operand_gives_nothing() {
        let sum = IntegerRangeAnalyzer::apply(IntOpKind::Add, &[Some(u32_domain(1, 5)), None], U32);
        assert_eq!(sum, None);
    }

    #[test]
    fn apply_compare_decides_disjoint_ranges() {
        let flag = IntegerRangeAnalyzer::apply(
            IntOpKind::Compare(PredicateKind::Lt),
            &[Some(u32_domain(0, 3)), Some(u32_domain(4, 9))],
            U32,
        );
        assert_eq!(
            flag.map(|domain| domain.range),
            Some(IntRange::singleton(1))
        );
        let unknown = IntegerRangeAnalyzer::apply(
            IntOpKind::Compare(PredicateKind::Lt),
            &[Some(u32_domain(0, 5)), Some(u32_domain(4, 9))],
            U32,
        );
        assert_eq!(
            unknown.map(|domain| domain.range),
            Some(IntRange::new(0, 1))
        );
    }

    #[test]
    fn apply_cast_widens_when_value_does_not_fit() {
        let u8_result = IntInfo {
            bit_width: 8,
            signed: false,
        };
        let cast =
            IntegerRangeAnalyzer::apply(IntOpKind::Cast, &[Some(u32_domain(0, 300))], u8_result);
        assert_eq!(cast, Some(IntDomain::top(8, false)));
    }

    #[test]
    fn builtin_unit_pos_bounded_by_cube_dim() {
        let dim = Dim3::new_3d(8, 4, 2);
        assert_eq!(
            IntegerRangeAnalyzer::builtin_bounds(Builtin::UnitPosX, dim),
            Some((0, 7))
        );
        assert_eq!(
            IntegerRangeAnalyzer::builtin_bounds(Builtin::UnitPos, dim),
            Some((0, 63))
        );
        assert_eq!(
            IntegerRangeAnalyzer::builtin_bounds(Builtin::CubeDimY, dim),
            Some((4, 4))
        );
        assert_eq!(
            IntegerRangeAnalyzer::builtin_bounds(Builtin::CubePosX, dim),
            None
        );
    }

    #[test]
    fn builtin_cube_pos_and_abs_pos_bounded_by_static_cube_count() {
        let dim = Dim3::new_3d(8, 4, 2);
        let count = Dim3::new_3d(10, 5, 3);
        let bounds = |builtin| IntegerRangeAnalyzer::grid_bounds(builtin, dim, count);
        assert_eq!(bounds(Builtin::CubeCountY), Some((5, 5)));
        assert_eq!(bounds(Builtin::CubeCount), Some((150, 150)));
        assert_eq!(bounds(Builtin::CubePosX), Some((0, 9)));
        assert_eq!(bounds(Builtin::CubePos), Some((0, 149)));
        assert_eq!(bounds(Builtin::AbsolutePosX), Some((0, 79)));
        assert_eq!(bounds(Builtin::AbsolutePos), Some((0, 9599)));
    }

    #[test]
    fn grid_with_an_empty_axis_has_no_bounds() {
        let dim = Dim3::new_3d(8, 4, 2);
        let empty = Dim3::new_3d(0, 1, 1);
        assert_eq!(
            IntegerRangeAnalyzer::grid_bounds(Builtin::CubePosX, dim, empty),
            None
        );
    }

    #[test]
    fn cube_count_above_u32_is_not_an_exact_singleton() {
        let dim = Dim3::new_single();
        let huge = Dim3::new_3d(u32::MAX, 2, 1);
        let bounds = |builtin| IntegerRangeAnalyzer::grid_bounds(builtin, dim, huge);
        assert_eq!(bounds(Builtin::CubeCount), None);
        assert_eq!(bounds(Builtin::CubePos), Some((0, u64::from(u32::MAX))));
    }

    #[test]
    fn builtin_without_a_static_cube_count_stays_unbounded() {
        let abi = EntrypointAbiAttr::new(Dim3::new_3d(8, 4, 2), None, None, None);
        for builtin in [Builtin::AbsolutePosX, Builtin::CubePos, Builtin::CubeCountX] {
            assert_eq!(IntegerRangeAnalyzer::abi_bounds(builtin, &abi), None);
        }
        assert_eq!(
            IntegerRangeAnalyzer::abi_bounds(Builtin::UnitPosX, &abi),
            Some((0, 7))
        );
    }

    #[test]
    fn builtin_zero_extent_is_unknown() {
        let dim = Dim3::new_3d(0, 4, 2);
        assert_eq!(
            IntegerRangeAnalyzer::builtin_bounds(Builtin::UnitPosX, dim),
            None
        );
        assert_eq!(
            IntegerRangeAnalyzer::builtin_bounds(Builtin::UnitPos, dim),
            None
        );
    }

    #[test]
    fn constant_above_i64_max_keeps_its_value() {
        let u64_result = IntInfo {
            bit_width: 64,
            signed: false,
        };
        let value = cubecl_ir::ConstantValue::UInt(u64::MAX);
        let domain = IntegerRangeAnalyzer::constant_domain(value, u64_result);
        assert_eq!(
            domain,
            Some(IntDomain::singleton(u64::MAX as i128, 64, false))
        );
    }

    #[test]
    fn join_unchanged_keeps_update_count() {
        let value = IntRangeValue {
            updates: 2,
            ..bounded(0, 10)
        };
        assert_eq!(value.joined(&bounded(2, 5)), value);
    }

    #[test]
    fn join_widens_after_threshold() {
        let mut value = bounded(0, 0);
        for max in 1..=u8::MAX as i128 {
            value = value.joined(&bounded(0, max));
        }
        let state = IntDomainState::Bounded(u32_domain(0, u32::MAX as i128));
        assert_eq!(value.state, state);
        assert!(value.updates <= WIDEN_THRESHOLD + 1);
    }
}
