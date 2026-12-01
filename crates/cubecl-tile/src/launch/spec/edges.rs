//! What decides how a launch reads an operand's edges ([`Edges`]).

use crate::{Boundary, Decline, Delivery, Issuer, Monoid, Packing, Storage};

/// The facts of an operand's spec that decide how a launch reads its edges: the mode of each
/// coordinate dimension, and the packing, storage and delivery those edges are read through.
#[derive(Clone, Copy, Debug)]
pub struct Edges<'a> {
    /// The mode of each coordinate dimension, empty where every one is unchecked: a Position
    /// Usage, and read in order.
    pub modes: &'a [Option<Boundary>],
    pub packing: Packing,
    pub storage: Storage,
    pub delivery: Delivery,
}

impl Edges<'_> {
    /// Whether a launch can serve these edges, as
    /// [`TileSpec::servable`](crate::TileSpec) states it.
    pub fn servability(&self) -> Result<(), Decline> {
        // A plain value's sum identity is zero; a packed word's past-edge fill decodes as code
        // 0, which need not be the value 0, so it keeps the identity it states.
        let plain = matches!(self.packing, Packing::Plain);
        let read = |boundary: Boundary| {
            if plain {
                boundary.normalized()
            } else {
                boundary
            }
        };
        for &boundary in self.modes.iter().flatten() {
            self.delivery.reads_edge(read(boundary))?;
        }
        let identity = self
            .modes
            .iter()
            .flatten()
            .any(|boundary| matches!(boundary, Boundary::Identity(_)));
        if !plain && identity {
            return Err(Decline::IdentityEdgeOfPackedValues);
        }
        // A masked read fills every position past an edge with one value: zero is the sum's
        // identity.
        let mut fills =
            self.modes
                .iter()
                .flatten()
                .filter_map(|boundary| match boundary.normalized() {
                    Boundary::Zero => Some(Monoid::Sum),
                    Boundary::Identity(monoid) => Some(monoid),
                    Boundary::Clamp => None,
                });
        if let Some(first) = fills.next()
            && fills.any(|other| other != first)
        {
            return Err(Decline::MixedEdgeFills);
        }
        // A checked operand masks every window from the root down, and inside its storage tile a
        // window is read as one unmasked run, so such a launch cannot expand.
        if let Storage::Tiled(Some(level)) = self.storage
            && !self.modes.is_empty()
        {
            return Err(Decline::CheckedInsideStorageTile { level });
        }
        match self.delivery.issuer() {
            Issuer::Unit => Ok(()),
            Issuer::Cube => Err(Decline::TensorMovedAsTensorMap(self.delivery)),
        }
    }

    /// The modes these edges take once `stated` replaces them, one entry per coordinate dimension:
    /// a `Some` replaces the mode a dimension had, and a `None` keeps it.
    ///
    /// # Errors
    ///
    /// [`Decline::UncheckableVectorEdge`] where, for an operand served `vector_size` values a line
    /// with `vector_size` above one, the innermost dimension gains a check or a masking check
    /// there turns into a clamp: either could cut a line.
    pub fn with_stated(
        &self,
        stated: &[Option<Boundary>],
        vector_size: usize,
    ) -> Result<Vec<Option<Boundary>>, Decline> {
        let kept_at = |pa: usize| self.modes.get(pa).copied().flatten();
        let merged: Vec<Option<Boundary>> = stated
            .iter()
            .enumerate()
            .map(|(pa, &stated)| stated.or(kept_at(pa)))
            .collect();
        // A line of the innermost dimension is checked whole only where it masks.
        let innermost = stated.len().saturating_sub(1);
        let (was, now) = (kept_at(innermost), merged.last().copied().flatten());
        let cuts_a_line = match (was, now) {
            (None, Some(_)) => true,
            (Some(before), Some(after)) => before.masks() && !after.masks(),
            (_, None) => false,
        };
        if vector_size > 1 && cuts_a_line {
            return Err(Decline::UncheckableVectorEdge);
        }
        Ok(merged)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edges(modes: &[Option<Boundary>]) -> Edges<'_> {
        Edges {
            modes,
            packing: Packing::Plain,
            storage: Storage::Strided,
            delivery: Delivery::SyncPerUnit,
        }
    }

    /// A stated mode replaces the one a dimension had, and an unstated one keeps it.
    #[test]
    fn a_stated_mode_replaces_and_an_unstated_one_keeps() {
        let kept = [Some(Boundary::Zero), None];
        let merged = edges(&kept)
            .with_stated(&[None, Some(Boundary::Zero)], 1)
            .unwrap();
        assert_eq!(merged, [Some(Boundary::Zero), Some(Boundary::Zero)]);
    }

    /// A check added on the innermost dimension of a line wider than one could cut the line.
    #[test]
    fn a_check_added_on_a_wide_lines_innermost_dimension_is_declined() {
        let kept = [None, None];
        assert_eq!(
            edges(&kept).with_stated(&[None, Some(Boundary::Zero)], 4),
            Err(Decline::UncheckableVectorEdge)
        );
    }

    /// A masking check turned into a clamp on the innermost dimension could cut a line.
    #[test]
    fn a_mask_turned_clamp_on_a_wide_lines_innermost_dimension_is_declined() {
        let kept = [None, Some(Boundary::Zero)];
        assert_eq!(
            edges(&kept).with_stated(&[None, Some(Boundary::Clamp)], 4),
            Err(Decline::UncheckableVectorEdge)
        );
    }

    /// A packed word's past-edge fill decodes as code 0, which an index field reads as a table's
    /// first entry, not zero: packed values read no identity, the sum's included.
    #[test]
    fn packed_values_read_no_sum_identity_edge() {
        let modes = [None, Some(Boundary::Identity(Monoid::Sum))];
        let packed = Edges {
            packing: Packing::Packed {
                field: crate::Field::Index { bits: 4 },
            },
            ..edges(&modes)
        };
        assert_eq!(
            packed.servability(),
            Err(Decline::IdentityEdgeOfPackedValues)
        );
    }

    /// The sum's identity reads zero, so a delivery moving memory to memory fills it.
    #[test]
    fn a_memory_to_memory_delivery_fills_a_sum_identity_edge() {
        let modes = [None, Some(Boundary::Identity(Monoid::Sum))];
        let moved = Edges {
            delivery: Delivery::AsyncPerUnit,
            ..edges(&modes)
        };
        assert_eq!(moved.servability(), Ok(()));
    }
}
