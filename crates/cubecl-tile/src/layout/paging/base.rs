//! [`Paging`]: which dimensions of an operand a page table resolves, and what an operand read
//! through one owes.

use crate::*;

/// Which dimensions of an operand a page table resolves: `sequence` names the page a table row
/// lists, `position` a run of `page_position_count` positions within one.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Paging {
    pub sequence: Dimension,
    pub position: Dimension,
    /// Positions one page holds: the pool's extent along `position`.
    pub page_position_count: usize,
}

impl Paging {
    /// The paging of a pool of `shape`, its pages along the axis `sequence` labels and their
    /// positions along the one `position` labels, a page its extent there.
    ///
    /// # Assumptions
    ///
    /// `shape` holds an extent for every physical axis of `projection`.
    ///
    /// # Errors
    ///
    /// What [`validate`](Self::validate) refuses, and a pool of no pages.
    ///
    /// # Panics
    ///
    /// Where `shape` breaks that Assumption.
    pub fn of_pool(
        sequence: Dimension,
        position: Dimension,
        shape: &[usize],
        projection: &Projection,
        stored_tiles: &[(Dimension, usize)],
        delivery: Delivery,
    ) -> Result<Paging, Decline> {
        let unsized_paging = Paging {
            sequence,
            position,
            page_position_count: 0,
        };
        // Where the dimensions name no axes, `validate` refuses before it reads the page.
        let page_size = unsized_paging
            .axes(projection)
            .map_or(0, |(_, position)| shape[position]);
        let paging = Paging {
            page_position_count: page_size,
            ..unsized_paging
        };
        paging.validate(projection, stored_tiles, delivery)?;
        let (sequence, _) = paging.axes(projection)?;
        match shape[sequence] {
            0 => Err(Decline::PagingOfAnEmptyPool),
            _ => Ok(paging),
        }
    }

    /// The buffer axes `projection` carries the two dimensions on, `(sequence, position)`.
    ///
    /// # Errors
    ///
    /// Either dimension not one axis's identity, or both on one axis: a page is resolved coordinate
    /// by coordinate.
    pub fn axes(&self, projection: &Projection) -> Result<(usize, usize), Decline> {
        let axis = |dimension: Dimension| {
            (0..projection.physical_rank())
                .find(|&pa| {
                    projection
                        .physical_axis(pa)
                        .as_stated()
                        .is_identity(dimension)
                })
                .ok_or(Decline::PagingOfAnUnlabelledDimension(dimension))
        };
        let (sequence, position) = (axis(self.sequence)?, axis(self.position)?);
        if sequence == position {
            return Err(Decline::PagingOfOneAxis(self.sequence));
        }
        Ok((sequence, position))
    }

    /// What an operand read through a table owes, checked once for the build and the kernel both:
    /// a direct, untiled mapping over a pool of pages, moved a line at a time, its lines never
    /// along the pages. A line is whole within a page because the binding serves it whole within
    /// the axis a page spans. A packed pool is paged like a plain one: its words lie along the
    /// innermost axis, as its lines do.
    ///
    /// # Errors
    ///
    /// The [`Decline`] naming the first thing the table cannot resolve.
    pub fn validate(
        &self,
        projection: &Projection,
        stored_tiles: &[(Dimension, usize)],
        delivery: Delivery,
    ) -> Result<(), Decline> {
        if !projection.is_direct() || projection.is_tiled() || !stored_tiles.is_empty() {
            return Err(Decline::PagingOfAStatedLayout);
        }
        if delivery.issuer() != Issuer::Unit {
            return Err(Decline::PagingMovedByRuns);
        }
        let (sequence, _) = self.axes(projection)?;
        if sequence == projection.physical_rank() - 1 {
            return Err(Decline::PagesAlongALine(self.sequence));
        }
        match self.page_position_count {
            0 => Err(Decline::PagingOfAnEmptyPool),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: Dimension = Dimension(0);
    const P: Dimension = Dimension(1);
    const C: Dimension = Dimension(2);

    fn pool(
        shape: &[usize],
        stored_tiles: &[(Dimension, usize)],
        delivery: Delivery,
    ) -> Result<Paging, Decline> {
        Paging::of_pool(
            S,
            P,
            shape,
            &Projection::direct(&[S, P, C]),
            stored_tiles,
            delivery,
        )
    }

    /// A pool's pages run along its sequence axis, a page its extent along the position axis.
    #[test]
    fn a_pool_pages_its_sequence_axis() {
        let paging = pool(&[4, 16, 8], &[], Delivery::SyncPerUnit).unwrap();
        assert_eq!(paging.page_position_count, 16);
    }

    /// A pool of no pages has nothing to resolve.
    #[test]
    fn a_pool_of_no_pages_is_declined() {
        assert_eq!(
            pool(&[0, 16, 8], &[], Delivery::SyncPerUnit),
            Err(Decline::PagingOfAnEmptyPool)
        );
    }

    /// A page of no positions has nothing to resolve.
    #[test]
    fn a_page_of_no_positions_is_declined() {
        assert_eq!(
            pool(&[4, 0, 8], &[], Delivery::SyncPerUnit),
            Err(Decline::PagingOfAnEmptyPool)
        );
    }

    /// A pool stored in tiles is no layout a table resolves coordinate by coordinate.
    #[test]
    fn a_pool_stored_in_tiles_is_declined() {
        assert_eq!(
            pool(&[4, 16, 8], &[(C, 4)], Delivery::SyncPerUnit),
            Err(Decline::PagingOfAStatedLayout)
        );
    }

    /// A pool moved a box at a time is moved past the table.
    #[test]
    fn a_pool_moved_by_runs_is_declined() {
        assert_eq!(
            pool(&[4, 16, 8], &[], Delivery::Tma),
            Err(Decline::PagingMovedByRuns)
        );
    }

    /// Pages along the line axis would split a line across pages.
    #[test]
    fn pages_along_the_line_axis_are_declined() {
        let projection = Projection::direct(&[P, S]);
        assert_eq!(
            Paging::of_pool(S, P, &[16, 4], &projection, &[], Delivery::SyncPerUnit),
            Err(Decline::PagesAlongALine(S))
        );
    }

    /// A sequence and a position on one axis are no page and place within it.
    #[test]
    fn a_sequence_and_position_on_one_axis_are_declined() {
        let paging = Paging {
            sequence: S,
            position: S,
            page_position_count: 16,
        };
        assert_eq!(
            paging.axes(&Projection::direct(&[S, C])),
            Err(Decline::PagingOfOneAxis(S))
        );
    }

    /// A dimension no axis carries cannot be resolved.
    #[test]
    fn a_dimension_no_axis_carries_is_declined() {
        let paging = Paging {
            sequence: S,
            position: P,
            page_position_count: 16,
        };
        assert_eq!(
            paging.axes(&Projection::direct(&[S, C])),
            Err(Decline::PagingOfAnUnlabelledDimension(P))
        );
    }
}
