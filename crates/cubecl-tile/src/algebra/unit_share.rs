//! What the plane's units each hold of a tile's cells once a units level is distributed
//! ([`UnitShare`]).

use cubecl::prelude::*;

use super::carrier::Carrier;
use super::monoid::Monoid;
use crate::space::base::Space;
use crate::space::partition::level::Level;
use crate::space::share::unit_share;

/// What the plane's units each hold of a tile's cells once a units level is distributed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum UnitShare {
    /// Every unit repeats the same work over the same whole cells.
    Repeated,
    /// Each unit carries cells of its own and reduces nothing.
    Whole,
    /// Every unit holds a partial of the same cell.
    Plane,
    /// Groups of units share one cell each; `unit_bits` are the unit-index bits the reduced
    /// dimensions occupy.
    Group { unit_bits: usize },
}

impl UnitShare {
    /// Combine the partials of one cell under `monoid`, leaving the total on every holder.
    /// The carrier's [`Carrier::across`].
    pub fn reduce<T: Carrier>(self, value: T, monoid: Monoid) -> T {
        T::across(value, self, monoid)
    }

    pub fn __expand_reduce_method<T: Carrier>(
        self,
        scope: &Scope,
        value: T::ExpandType,
        monoid: Monoid,
    ) -> T::ExpandType {
        T::__expand_across(scope, value, self, monoid)
    }
}

impl UnitShare {
    /// This share under `parent`'s.
    pub(crate) fn under(self, parent: UnitShare) -> UnitShare {
        match (parent, self) {
            (UnitShare::Repeated, share) | (share, UnitShare::Repeated) => share,
            (UnitShare::Whole, share) | (share, UnitShare::Whole) => share,
            (UnitShare::Group { unit_bits: a }, UnitShare::Group { unit_bits: b }) => {
                UnitShare::Group { unit_bits: a | b }
            }
            _ => {
                panic!("UnitShare::under: {self:?} under {parent:?}: nothing reduces under a plane")
            }
        }
    }

    /// What the units are to a cell of an operand spanning `spanned`, held as `self` says, once
    /// `level` deals them its work.
    pub(crate) fn dealt(self, level: &Level, spanned: &Space) -> UnitShare {
        unit_share(level, spanned).under(self)
    }

    /// Whether a cell's partials sit on several units, so a drain has to reduce.
    pub(crate) fn reduces(self) -> bool {
        matches!(self, UnitShare::Plane | UnitShare::Group { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unit shares compose across nested levels by bitwise-OR of reduced unit-index bits.
    #[test]
    fn unit_shares_compose_level_by_level() {
        let group = UnitShare::Group { unit_bits: 3 };
        assert_eq!(group.under(UnitShare::Repeated), group);
        assert_eq!(UnitShare::Whole.under(group), group);
        assert_eq!(
            UnitShare::Group { unit_bits: 12 }.under(group),
            UnitShare::Group { unit_bits: 15 }
        );
        assert_eq!(
            UnitShare::Repeated.under(UnitShare::Whole),
            UnitShare::Whole
        );
    }
}
