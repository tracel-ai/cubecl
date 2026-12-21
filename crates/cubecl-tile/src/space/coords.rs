//! A coordinate or extent list whose entries keep their constness.

use cubecl::ir::{ExpandValue, Scope};
use cubecl::prelude::*;
use cubecl_std::tensor::layout::CoordsDyn;

use crate::algebra::{Integer, IntegerExpand, simplified_add, simplified_mul};

/// A coordinate or extent list grown entry by entry, each entry keeping whether it is known as
/// the kernel compiles: copying into mutable slots, as `Sequence` does, would erase that.
pub struct Coords<C: Int> {
    _c: core::marker::PhantomData<C>,
}

impl<C: Int> Clone for Coords<C> {
    fn clone(&self) -> Self {
        Coords {
            _c: core::marker::PhantomData,
        }
    }
}

#[cube]
impl<C: Int> Coords<C> {
    /// An empty list.
    #[allow(clippy::new_ret_no_self, clippy::new_without_default)]
    pub fn new() -> Self {
        intrinsic!(|_| CoordsExpand { values: Vec::new() })
    }

    /// Appends `v`, keeping whether it is known as the kernel compiles.
    pub fn push(&mut self, v: C) {
        intrinsic!(|_| self.values.push(v))
    }

    /// The element at comptime `i`.
    ///
    /// # Assumptions
    ///
    /// `i` is below the list's length.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where its Assumption is broken.
    pub fn at(&self, i: usize) -> C {
        intrinsic!(|_| self.entry_at(i))
    }

    /// The comptime length.
    #[allow(clippy::len_without_is_empty)] // The length is known as the kernel compiles.
    pub fn len(&self) -> comptime_type!(usize) {
        intrinsic!(|_| self.values.len())
    }
}

#[cube]
impl<C: Int> Coords<C> {
    /// Product of the elements at comptime `picks` (empty picks give `1`).
    pub(crate) fn product(&self, #[comptime] picks: Vec<usize>) -> C {
        intrinsic!(|scope| self.folded(scope, &picks, 1, simplified_mul))
    }

    /// Sum of the elements at comptime `picks` (empty picks give `0`).
    pub(crate) fn sum(&self, #[comptime] picks: Vec<usize>) -> C {
        intrinsic!(|scope| self.folded(scope, &picks, 0, simplified_add))
    }

    /// These coordinates without the one at comptime `position`, the others in order.
    ///
    /// # Assumptions
    ///
    /// `position` is below the list's length.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where its Assumption is broken.
    pub(crate) fn without_at(&self, #[comptime] position: usize) -> Coords<C> {
        intrinsic!(|_| self.removed(position))
    }

    /// Copy these coordinates into mutable kernel registers.
    pub(crate) fn stored(&self) -> Coords<C> {
        intrinsic!(|scope| self.in_registers(scope))
    }

    /// Assign every coordinate into this carrier, produced by [`stored`](Coords::stored).
    ///
    /// # Panics
    ///
    /// As the kernel expands, where `src` is not as long as this carrier.
    pub(crate) fn store_from(&mut self, src: &Coords<C>) {
        intrinsic!(|scope| self.assign_each(scope, src))
    }
}

#[cube]
impl Coords<u32> {
    /// Re-view as boundary [`CoordsDyn`].
    pub(crate) fn to_dyn(&self) -> CoordsDyn {
        intrinsic!(|scope| self.as_sequence(scope))
    }

    /// Constant coordinates holding comptime `values`.
    // `#[unroll]` needs a range loop; an iterator has no expansion.
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn constant(#[comptime] values: Vec<usize>) -> Coords<u32> {
        let mut out = Coords::<u32>::new();

        #[unroll]
        for p in 0..values.len() {
            out.push(comptime!(values[p] as u32).runtime());
        }

        out
    }

    /// The coordinates of a flat row-major index `i` over these extents.
    ///
    /// No coordinate more significant than the first whose extents before it are all a constant
    /// one holds anything, so that one skips the modulo, and those before it are zero: a window
    /// one row high over a row of runtime length reads its index as is, with no division by the
    /// length. An index past the extents still lands outside them, on that coordinate. The last
    /// coordinate is always computed, so even a window of constant ones has one that does.
    pub(crate) fn unravel(&self, i: u32) -> Coords<u32> {
        let n = self.len();
        let mut out = Coords::<u32>::new();

        #[unroll]
        for p in 0..n {
            let earlier = self
                .product(comptime!((0..p).collect::<Vec<_>>()))
                .constant();
            let own = self.at(p).constant();
            if comptime!(p + 1 < n && earlier == Some(1) && own == Some(1)) {
                out.push(0u32);
            } else {
                out.push(self.unravelled(i, p, comptime!(earlier == Some(1))));
            }
        }

        out
    }

    /// Coordinate `p` of the flat row-major index `i`: the quotient as is where no more
    /// significant coordinate holds anything (`outermost`), its remainder by the extent otherwise.
    fn unravelled(&self, i: u32, #[comptime] p: usize, #[comptime] outermost: bool) -> u32 {
        let n = self.len();
        let quot = i.divided_by(self.product(comptime!(((p + 1)..n).collect::<Vec<_>>())));
        if outermost {
            quot
        } else {
            quot.remainder(self.at(p))
        }
    }

    /// The entries of `pos` at comptime `picks`, in that order.
    #[allow(clippy::needless_range_loop)] // `#[unroll]` requires a range loop.
    pub(crate) fn picked(pos: &CoordsDyn, #[comptime] picks: Vec<usize>) -> Coords<u32> {
        let mut out = Coords::<u32>::new();

        #[unroll]
        for i in 0..picks.len() {
            out.push(pos[comptime!(picks[i])]);
        }

        out
    }

    /// Append `other`'s coordinates after these.
    pub(crate) fn extend(&mut self, other: &Coords<u32>) {
        #[unroll]
        for p in 0..other.len() {
            self.push(other.at(p));
        }
    }

    /// Whether every coordinate of `pos` falls inside these extents.
    pub(crate) fn within(&self, pos: CoordsDyn) -> bool {
        let mut valid = true;

        #[unroll]
        for p in 0..self.len() {
            valid &= pos[p] < self.at(p);
        }

        valid
    }
}

pub struct CoordsExpand<C: Int> {
    /// The entries, appended in order and read by their comptime index.
    values: Vec<NativeExpand<C>>,
}

impl<C: Int> CubeType for Coords<C> {
    type ExpandType = CoordsExpand<C>;
}

impl<C: Int> IntoExpand for CoordsExpand<C> {
    type Expand = Self;
    fn into_expand(self, _scope: &Scope) -> Self {
        self
    }
}

/// Identity, to keep constness (see [`Coords`]).
impl<C: Int> PlaceExpand for CoordsExpand<C> {
    fn create_mut_place(self, _: &Scope) -> Self {
        self
    }
    fn read_place(self, _: &Scope) -> Self {
        self
    }
}

impl<C: Int> CubeDebug for CoordsExpand<C> {}

/// The entries go up as a sequence of scalars, one per entry, and become the list again in the
/// kernel, each entry known only at runtime.
#[cfg(test)]
impl<C: Int + LaunchArg<RuntimeArg = C>> HarnessInput for Coords<C> {
    type Carrier = Sequence<C>;
    type Host = Vec<C>;

    fn carrier_arg(host: Vec<C>) -> SequenceArg<C> {
        host.into_iter().collect()
    }

    // Hand-written: the trait declares the conversion at expand time, with no `#[cube]` form.
    fn __expand_from_carrier(_scope: &Scope, carrier: SequenceExpand<C>) -> CoordsExpand<C> {
        CoordsExpand {
            values: carrier.into_iter().collect(),
        }
    }
}

impl<C: Int> Clone for CoordsExpand<C> {
    fn clone(&self) -> Self {
        CoordsExpand {
            values: self.values.clone(),
        }
    }
}

impl<C: Int> ExpandTypeClone for CoordsExpand<C> {
    fn clone_unchecked(&self) -> Self {
        self.clone()
    }
}

impl<C: Int> AsRefExpand for CoordsExpand<C> {
    fn __expand_ref_method(&self, _scope: &Scope) -> &Self {
        self
    }
}

impl<C: Int> AsMutExpand for CoordsExpand<C> {
    fn __expand_ref_mut_method(&mut self, _scope: &Scope) -> &mut Self {
        self
    }
}

impl<C: Int> CoordsExpand<C> {
    pub fn __expand_assign_method(&mut self, _scope: &Scope, other: Self) {
        self.values = other.values;
    }
}

impl<C: Int> CoordsExpand<C> {
    /// The entries known only at runtime, in order.
    pub(crate) fn runtime_mut(&mut self) -> impl Iterator<Item = &mut NativeExpand<C>> {
        self.values
            .iter_mut()
            .filter(|v| matches!(v.expand, ExpandValue::Value(_)))
    }

    /// These entries without the one at `position`, each keeping its constness.
    fn removed(&self, position: usize) -> Self {
        assert!(
            position < self.values.len(),
            "Coords::without_at: position {position} should be below the length {}",
            self.values.len()
        );
        let mut values = self.values.clone();
        values.remove(position);
        CoordsExpand { values }
    }

    /// The non-negative comptime constant value of the entry at `i`, or `None` when runtime or
    /// negative.
    pub(crate) fn constant_at(&self, scope: &Scope, i: usize) -> Option<u64> {
        assert!(
            i < self.values.len(),
            "Coords::constant_at: position {i} should be below the length {}",
            self.values.len()
        );
        self.values[i].__expand_constant_method(scope)
    }

    /// The entry at `i`, which the kernel knows as it compiles.
    fn entry_at(&self, i: NativeExpand<usize>) -> NativeExpand<C> {
        let i = i
            .expand
            .as_const()
            .expect("Coords::at: comptime index only")
            .as_i64() as usize;
        self.values[i]
    }

    /// The entries at `picks` combined by `combine`, starting from the constant `identity`.
    fn folded(
        &self,
        scope: &Scope,
        picks: &[usize],
        identity: u64,
        combine: fn(&Scope, NativeExpand<C>, NativeExpand<C>) -> NativeExpand<C>,
    ) -> NativeExpand<C> {
        let start: NativeExpand<C> =
            ExpandValue::constant(identity.into(), C::elem_type(scope)).into();
        picks
            .iter()
            .fold(start, |acc, &i| combine(scope, acc, self.values[i]))
    }

    /// These entries, each copied into a mutable register.
    fn in_registers(&self, scope: &Scope) -> CoordsExpand<C> {
        CoordsExpand {
            values: self
                .values
                .iter()
                .map(|v| (*v).create_mut_place(scope))
                .collect(),
        }
    }

    /// Every entry of `src` assigned into the register this carrier holds at its position.
    fn assign_each(&mut self, scope: &Scope, src: &CoordsExpand<C>) {
        assert_eq!(
            self.values.len(),
            src.values.len(),
            "Coords::store_from: source and destination lengths differ"
        );
        for (dst, src) in self.values.iter_mut().zip(&src.values) {
            dst.__expand_assign_method(scope, *src);
        }
    }
}

impl CoordsExpand<u32> {
    /// These entries as a [`CoordsDyn`].
    fn as_sequence(&self, scope: &Scope) -> SequenceExpand<u32> {
        let mut out = Sequence::<u32>::__expand_new(scope);
        for &v in &self.values {
            out.__expand_push_method(scope, v);
        }
        out
    }
}
