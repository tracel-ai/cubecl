//! Out-of-bounds handling for operand reads and writes: [`Boundary`], [`BoundaryModes`] and
//! [`BoundaryPolicy`].

use crate::algebra::monoid::Monoid;

/// Boundary handling mode for out-of-bounds reads/writes, carried by `Window`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Boundary {
    /// Out-of-bounds reads return zero; writes are skipped.
    Zero,
    /// Out-of-bounds reads return the identity of the monoid that combines the operand, so a read
    /// past the problem's edge leaves the combined value unchanged; writes are skipped.
    Identity(Monoid),
    /// Out-of-bounds reads clamp to the edge cell; an operand bound so is never written.
    Clamp,
}

impl Boundary {
    /// Whether a position past the edge is masked (read as a fill, written nowhere), as `Zero` and
    /// `Identity` mask it, rather than clamped onto the edge cell.
    pub const fn masks(self) -> bool {
        !matches!(self, Boundary::Clamp)
    }
}

/// An operand's boundary mode along each of its coordinate dimensions, as data: what its edges
/// fill past the edge.
#[derive(Clone, Copy, Debug)]
pub struct BoundaryModes<'a> {
    /// The mode of each coordinate dimension, `None` where unchecked: an Arrival Usage, read in
    /// order.
    pub modes: &'a [Option<Boundary>],
}

impl BoundaryModes<'_> {
    /// The monoid whose identity a read past the edge returns: the one an
    /// [`Identity`](Boundary::Identity) names, or `None` where every edge reads zero, the sum's
    /// identity included, or clamps.
    ///
    /// # Assumptions
    ///
    /// The modes name at most one monoid, as a servable spec's do: no edge mixes two fills.
    pub fn identity(&self) -> Option<Monoid> {
        self.filled_sum_as_zero(true)
            .find_map(|boundary| match boundary {
                Boundary::Identity(monoid) => Some(monoid),
                Boundary::Zero | Boundary::Clamp => None,
            })
    }

    /// Each stated boundary, the sum's identity spelled as [`Zero`](Boundary::Zero) where
    /// `sum_as_zero`: the value a plain operand fills past the edge, which a packed word's raw
    /// fill is not.
    pub fn filled_sum_as_zero(&self, sum_as_zero: bool) -> impl Iterator<Item = Boundary> + '_ {
        self.modes
            .iter()
            .flatten()
            .map(move |&boundary| match boundary {
                Boundary::Identity(Monoid::Sum) if sum_as_zero => Boundary::Zero,
                other => other,
            })
    }
}

/// How an operand's reads are bounds-checked, where the caller states it. An operand that states
/// none is checked with [`Boundary::Zero`] on the dimensions that can leave the buffer.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BoundaryPolicy {
    /// Unchecked; the caller guarantees every read is in bounds.
    Unchecked,
    /// Checked with this boundary on every dimension that is not provably in bounds.
    Every(Boundary),
    /// Checked with this boundary on the dimensions some extent could take it past, not only those
    /// this launch's do: every dimension whose extent the kernel leaves dynamic and a tile can cut
    /// short, beside the static ones a tile overhangs. The kernel then checks the same dimensions
    /// whatever extents a launch brings, so the one compiled for one call serves every other — what
    /// a caller that compiles its kernels ahead of the calls needs, where a call's extents fall
    /// between the ones it compiled for.
    AnyExtent(Boundary),
    /// Checked with this boundary on the dimensions this launch's tiles overhang, the ones an
    /// operand that states no policy is checked on with [`Boundary::Zero`].
    Overhanging(Boundary),
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sum's identity reads zero, so edges filled with it read no monoid's identity.
    #[test]
    fn the_sums_identity_edge_reads_no_identity() {
        let modes = [None, Some(Boundary::Identity(Monoid::Sum))];
        assert_eq!(BoundaryModes { modes: &modes }.identity(), None);
    }

    /// An edge filled with a max's identity reads it.
    #[test]
    fn a_max_identity_edge_reads_the_max() {
        let modes = [Some(Boundary::Zero), Some(Boundary::Identity(Monoid::Max))];
        assert_eq!(
            BoundaryModes { modes: &modes }.identity(),
            Some(Monoid::Max)
        );
    }

    /// A packed word's fill is not the value zero, so the sum's identity is kept as stated.
    #[test]
    fn the_sums_identity_is_kept_where_not_read_as_zero() {
        let modes = [None, Some(Boundary::Identity(Monoid::Sum))];
        let filled: Vec<Boundary> = BoundaryModes { modes: &modes }
            .filled_sum_as_zero(false)
            .collect();
        assert_eq!(filled, vec![Boundary::Identity(Monoid::Sum)]);
    }
}
