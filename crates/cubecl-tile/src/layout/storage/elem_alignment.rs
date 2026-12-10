//! A buffer layout's alignment in elements, along its innermost axis.

use super::geometry::stride_order;
use crate::algebra::division::gcd;
use crate::{Dimension, Geometry, layout::StoragePartitioning};
use cubecl::prelude::TensorBinding;

/// The alignment of a buffer's layout, counted in elements along its innermost axis: the number
/// every line width that reads the buffer's elements and no others divides.
///
/// Not a byte or address alignment: the tile launcher refuses a width that does not divide the
/// innermost extent or any coarser stride, and every width past one where the innermost stride is
/// not one. Those are all "divides", so the layout is aligned to their greatest common divisor, and
/// that is the whole of what this holds, read once off the geometry so a derivation can ask it
/// without the tensor. It is one of three things a bound width answers to: the device's ceiling,
/// this, and a kernel's own requirements ([`Vectorization`](crate::launch::Vectorization)).
///
/// A view's start is the one address it reads: a view starting partway into its buffer is aligned
/// to its offset in elements ([`at_start`](Self::at_start)), the buffer's own start being the
/// runtime's to align.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ElemAlignment(Widths);

/// The widths that read a buffer's elements and no others.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Widths {
    /// Every width dividing this one.
    Dividing(usize),
    /// This width, or one value: a storage-tiled buffer stores its read as a piece, which a reader
    /// takes whole or a value at a time.
    Exactly(usize),
}

impl ElemAlignment {
    /// A layout aligned to one element, read one element at a time: a strided or broadcast view,
    /// whose innermost axis strides past one.
    pub const ONE: Self = Self(Widths::Dividing(1));

    /// The alignment of a buffer of `shape` at `strides`, its axes taken in the order the buffer
    /// steps them, whatever order the view names them in. A width it admits is checked with
    /// [`Geometry::serves`]: on the reordered geometry and labels for an untiled buffer, on the
    /// original geometry and its physical-axis labels for a storage-tiled one.
    ///
    /// # Assumptions
    ///
    /// Every axis the alignment is read over can be reordered independently: an untiled binding
    /// with folded dimensions or fixed leading batch axes reorders only its trailing labelled
    /// axes.
    pub fn in_stride_order(shape: &[usize], strides: &[usize]) -> Self {
        let mut axes: Vec<(usize, usize)> =
            shape.iter().copied().zip(strides.iter().copied()).collect();
        axes.sort_by_key(|&axis| stride_order(axis));
        let (shape, strides): (Vec<usize>, Vec<usize>) = axes.into_iter().unzip();
        Self::new(&shape, &strides)
    }

    /// The alignment of rows of `columns` elements laid one after another: a buffer a launch
    /// allocates or copies dense. Its rows count for nothing, as only the step between them does.
    pub fn dense_rows(columns: usize) -> Self {
        Self::new(&[columns], &[1])
    }

    /// The alignment of a buffer of `shape` at `strides`, innermost last.
    ///
    /// An axis of one element steps nowhere, so its stride reads no address and aligns nothing:
    /// a view `[1, k]` swapped out of a column `[k, 1]` keeps the column's stride of one on its
    /// single row, and is as aligned as the dense row it is.
    pub fn new(shape: &[usize], strides: &[usize]) -> Self {
        let (shape, strides): (Vec<usize>, Vec<usize>) = shape
            .iter()
            .zip(strides)
            .filter(|&(&extent, _)| extent != 1)
            .unzip();
        let divides = match (shape.split_last(), strides.split_last()) {
            (Some((&extent, _)), Some((&1, coarser))) if extent > 0 => {
                coarser.iter().fold(extent, |acc, &stride| gcd(acc, stride))
            }
            _ => 1,
        };
        Self(Widths::Dividing(divides))
    }

    /// The alignment a view starting `start_bytes` into its buffer gives lines of `element_bytes`
    /// elements: the start's offset in elements, which every line's first element sits a whole
    /// number of lines past, so a width dividing it keeps each line on its own boundary. A start
    /// at no whole element is aligned to one; a view at its buffer's start, to any width.
    ///
    /// # Assumptions
    ///
    /// `element_bytes` is at least one, as every element type's size is.
    ///
    /// # Panics
    ///
    /// Where `element_bytes` breaks that Assumption at a start of zero bytes.
    pub fn at_start(start_bytes: u64, element_bytes: usize) -> Self {
        let element_bytes = element_bytes as u64;
        let divides = if start_bytes.is_multiple_of(element_bytes) {
            (start_bytes / element_bytes) as usize
        } else {
            1
        };
        Self(Widths::Dividing(divides))
    }

    /// The alignment of a buffer stored in pieces `read` elements wide, which a reader takes whole:
    /// a storage-tiled one's.
    pub const fn stored_piece(read: usize) -> Self {
        Self(Widths::Exactly(read))
    }

    /// Whether the buffer is read in the pieces it is stored in, a storage-tiled one's, rather than
    /// along rows.
    pub fn is_stored_piece(self) -> bool {
        matches!(self.0, Widths::Exactly(_))
    }

    /// Whether a line `width` wide reads this buffer's elements and no others.
    pub fn admits(self, width: usize) -> bool {
        match self.0 {
            _ if width == 1 => true,
            Widths::Exactly(read) => width == read,
            Widths::Dividing(divides) => divides.is_multiple_of(width),
        }
    }
}

impl From<&TensorBinding> for ElemAlignment {
    /// The alignment of a bound matrix operand: its geometry's, or, for a storage-tiled one, the
    /// piece its storage partitioning states as the finest along its columns, and a piece one
    /// element wide where none does: no partitioning describes it, its batch axes are not ahead,
    /// or its tiles step down a column first, which the matmul kernels refuse before reading this.
    fn from(binding: &TensorBinding) -> Self {
        if binding.tiling.is_tiled() {
            storage_tiled_alignment(binding)
        } else {
            Self::new(&binding.shape, &binding.strides)
        }
    }
}

/// The alignment of a bound storage-tiled matrix operand ([`ElemAlignment::from`]).
fn storage_tiled_alignment(binding: &TensorBinding) -> ElemAlignment {
    const ROWS: Dimension = Dimension(0);
    const COLS: Dimension = Dimension(1);
    let geometry = Geometry::from(binding);
    let labels = geometry.labels(&[ROWS, COLS]).ok();
    let storage = labels.and_then(|labels| StoragePartitioning::new(geometry.as_stated(), &labels));
    match storage.as_ref().and_then(|storage| storage.tiles().first()) {
        Some(&(COLS, read)) => ElemAlignment::stored_piece(read),
        _ => ElemAlignment::stored_piece(1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row viewed out of a column keeps the column's stride on its single row, which steps
    /// nowhere: it is as aligned as the dense row it is.
    #[test]
    fn an_axis_of_one_element_aligns_nothing() {
        let k = 8;
        let row = ElemAlignment::new(&[1, k], &[1, 1]);
        assert_eq!(row, ElemAlignment::dense_rows(k));
        assert!(ElemAlignment::in_stride_order(&[1, k], &[1, 1]).admits(k));
    }

    /// A column bound in buffer order runs its lines along the axis it steps, not along its axis of
    /// one element, which ties its stride: `[k, 1]` at strides `[1, 1]` is a dense run of `k`.
    #[test]
    fn an_axis_of_one_element_is_never_innermost_in_stride_order() {
        let k = 4;
        assert_eq!(
            ElemAlignment::in_stride_order(&[k, 1], &[1, 1]),
            ElemAlignment::dense_rows(k)
        );
        let (_, dimensions) = Geometry::new(&[(k, 1), (1, 1)])
            .as_stated()
            .in_stride_order(&[Dimension(2), Dimension(1)]);
        assert_eq!(dimensions, [Dimension(1), Dimension(2)]);
    }

    #[test]
    fn stride_order_alignment_depends_on_whether_the_axes_are_folded() {
        let k = Dimension(0);
        let n = Dimension(1);
        let geometry = Geometry::new(&[(2, 1), (3, 0)]);
        assert!(ElemAlignment::in_stride_order(geometry.shape(), geometry.strides()).admits(2));

        for (labels, expected) in [([k, n], true), ([k, k], false)] {
            let (ordered, labels) = geometry.as_stated().in_stride_order(&labels);
            assert_eq!(ordered.serves(&[(k, 2)], &labels).is_ok(), expected);
        }
    }

    #[test]
    fn an_empty_innermost_axis_admits_only_scalar_access() {
        let alignment = ElemAlignment::in_stride_order(&[3, 0], &[0, 1]);
        assert_eq!(alignment, ElemAlignment::ONE);
    }

    /// A col weight's rows run along `k`, a pitch apart, whichever way the view names them.
    #[test]
    fn a_view_is_aligned_in_the_order_its_buffer_steps() {
        let (k, n, pitch) = (64, 48, 72);
        let col = ElemAlignment::in_stride_order(&[4, k, n], &[n * pitch, 1, pitch]);
        assert!(col.admits(8) && !col.admits(16));
        assert!(ElemAlignment::in_stride_order(&[4, k, n], &[k * n, n, 1]).admits(16));
    }

    /// A view's start aligns it to its offset in elements: any width at its buffer's start, the
    /// offset's divisors partway in, one element where the start splits an element.
    #[test]
    fn a_start_is_aligned_to_its_offset_in_elements() {
        assert!(ElemAlignment::at_start(0, 2).admits(16));
        let partway = ElemAlignment::at_start(24, 2);
        assert!(partway.admits(4) && !partway.admits(8));
        assert!(!ElemAlignment::at_start(3, 2).admits(2));
    }

    #[test]
    fn a_layout_is_aligned_to_the_divisors_of_its_extent_and_strides() {
        let dense = ElemAlignment::new(&[4, 1500], &[1500, 1]);
        assert!(dense.admits(4) && !dense.admits(8));
        let pitched = ElemAlignment::new(&[4, 1504], &[1508, 1]);
        assert!(pitched.admits(4) && !pitched.admits(8));
        let col = ElemAlignment::new(&[4096, 4096], &[1, 4096]);
        assert!(col.admits(1) && !col.admits(2));
        let broadcast = ElemAlignment::new(&[8, 64], &[0, 1]);
        assert!(broadcast.admits(64));
    }
}
