//! The `ldmatrix` transport of the manual-mma encoding: a unit hands the instruction its row's
//! address, where the window's layout arranges it, so padded and swizzled stages alike are
//! read in 16-byte rows rather than a cell at a time.

use cubecl::{
    cmma::{LdMatrixForm, MatrixIdent, MatrixLayout, MmaDefinition},
    prelude::*,
};

use super::mma::key_row;

use crate::*;

/// Bytes one row of an `ldmatrix` 8×8 matrix holds, which one unit addresses.
pub const LDMATRIX_ROW_BYTES: usize = 16;

/// The row of an 8×8 matrix one unit of an `ldmatrix` addresses.
#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq, Eq)]
pub struct LdmatrixLane {
    /// Which of the instruction's matrices the row is of.
    pub matrix: u32,
    /// The row within that matrix.
    pub row: u32,
}

/// The row unit `unit` addresses of an `ldmatrix` reading `matrices` matrices: row `unit % 8` of
/// matrix `unit / 8`, wrapping onto the matrices where the plane has more units than they rows.
#[cube(harness)]
pub fn ldmatrix_lane(unit: u32, #[comptime] matrices: u32) -> LdmatrixLane {
    let row = unit % 8;
    LdmatrixLane {
        matrix: unit / 8 % matrices,
        row,
    }
}

/// `ldmatrix` load: each unit hands the instruction the address of one 16-byte row of one of the
/// fragment's 8×8 matrices, and the instruction hands every unit its cells. Unit `l` addresses
/// row `l % 8` of matrix `l / 8`, and the matrices lie where the fragment's registers do
/// ([`MmaDefinition::position_of_nth`] of unit 0), so the rows a unit addresses are the rows the
/// manual load would read its cells from, taken 16 bytes at a time.
///
/// The address is the window's own arrangement of that row ([`Masked::line_slice`]): a padded or a
/// swizzled stage is read where its fill wrote it, which a base and a row stride could not say of
/// a swizzled one. The instruction transposes where the window's order is not the one the
/// fragment's register vectors run along: a col weight bound as `{n, k}` beside a `B` whose
/// vectors run along `k` needs none.
///
/// A row is a whole number of the window's lines, and the window lies in shared memory, which a
/// stage's 16-byte alignment ([`Memory::smem_owned`]) keeps every row's address aligned in: the
/// manual-mma fragment load reads any other window a cell at a time.
#[cube]
pub fn load_ldmatrix<T: Numeric, W: Size, N: Size, A: Numeric, B: Numeric, CD: Numeric>(
    src: &Tile,
    fragment: &mut Array<Vector<T, N>>,
    def: &MmaDefinition<A, B, CD>,
    #[comptime] window: FragmentWindow,
) {
    let FragmentWindow {
        ident,
        layout,
        edges,
        k_offset,
    } = window;
    let width = src.vector_size();
    let elem_size = T::size().comptime();
    let row_cells = comptime!(LDMATRIX_ROW_BYTES / elem_size);
    let (rows, cols) = comptime!(edges);
    let col_major_window = comptime!(col_major(layout, "an ldmatrix load"));
    let view = window_view::<T, W>(src, rows, cols, col_major_window);

    let num_regs = def.vectors_per_lane(ident);
    let vector_size = def.vector_size(ident);
    let vector_layout = def.vector_layout(ident);
    // Whether the instruction transposes each 8×8 matrix on its way to the registers.
    let instruction_transposes = comptime!(vector_layout != layout);
    // Units address a matrix eight at a time, wrapping where the fragment holds fewer than four.
    let lane = ldmatrix_lane(UNIT_POS_PLANE, comptime!(num_regs as u32));
    let (row, col) = def.position_of_nth(0, lane.matrix * comptime!(vector_size as u32), ident);
    // The step this fragment loads, where the window is several instructions deep.
    let (row, col) = along_k(row, col, ident, k_offset);
    let (line_row, cell) = window_cell(row, col, col_major_window);
    let line_row = line_row + lane.row;
    let row_slice = view.line_slice(
        (line_row, cell / comptime!(width as u32)),
        (
            1u32.runtime(),
            comptime!((row_cells / width) as u32).runtime(),
        ),
    );
    let regs =
        def.load_matrix::<Vector<T, W>, N>(row_slice, ident, num_regs, instruction_transposes);
    #[unroll]
    for i in 0..num_regs {
        fragment[i] = regs[i];
    }
}

/// Whether `load`, a fragment load, reads a window laid out as `layout` col-major.
pub fn col_major(layout: MatrixLayout, load: &str) -> bool {
    match layout {
        MatrixLayout::RowMajor => false,
        MatrixLayout::ColMajor => true,
        MatrixLayout::Undefined => {
            panic!("MmaData::load: {load} reads a row- or col-major window")
        }
    }
}

/// The `rows × cols` window of `src` a fragment loads from, viewed in the window's own order:
/// transposed where it lies col-major.
#[cube]
pub fn window_view<'a, T: Numeric, W: Size>(
    src: &'a Tile,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] col_major_window: bool,
) -> MatrixView<'a, Vector<T, W>> {
    if col_major_window {
        src.fragment_matrix_packed::<T, W>(cols, rows)
    } else {
        src.fragment_matrix_packed::<T, W>(rows, cols)
    }
}

/// The line-row and cell of a window, in its own order, at the fragment's `(row, col)`: a unit's
/// row runs along the window's lines.
#[cube]
pub fn window_cell(row: u32, col: u32, #[comptime] col_major_window: bool) -> (u32, u32) {
    if col_major_window {
        (col, row)
    } else {
        (row, col)
    }
}

/// A fragment's `(rows, cols)` in the window's own order: exchanged where it lies col-major.
fn edges_in_window_order((rows, cols): (usize, usize), col_major_window: bool) -> (usize, usize) {
    if col_major_window {
        (cols, rows)
    } else {
        (rows, cols)
    }
}

/// The edge of a window two fragments loaded together lie side by side along, in the window's own
/// order: its rows, or its columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PairAxis {
    Rows,
    Cols,
}

/// [`load_ldmatrix`] of two fragments of one instruction depth that lie side by side along `along`
/// in `src`, a window over both: one `ldmatrix` reads the matrices of both, where each alone
/// would take one of half as many. Unit `l` addresses row `l % 8` of matrix `l / 8`, the first
/// fragment's matrices first, so the instruction hands `first` its registers and then `second`
/// its own. Only fragments of at most two matrices pair, as a `B` of one depth is: four is the
/// most one `ldmatrix` reads. Units past the pair's matrices wrap onto them, as in
/// [`load_ldmatrix`], since every unit hands the instruction an address it may read.
#[cube]
pub fn load_ldmatrix_pair<T: Numeric, W: Size, N: Size, A: Numeric, B: Numeric, CD: Numeric>(
    src: &Tile,
    first: &mut Array<Vector<T, N>>,
    second: &mut Array<Vector<T, N>>,
    def: &MmaDefinition<A, B, CD>,
    #[comptime] ident: MatrixIdent,
    #[comptime] layout: MatrixLayout,
    #[comptime] edges: (usize, usize),
    #[comptime] along: PairAxis,
) {
    let width = src.vector_size();
    let elem_size = T::size().comptime();
    let row_cells = comptime!(LDMATRIX_ROW_BYTES / elem_size);
    let (rows, cols) = comptime!(edges);
    let col_major_window = comptime!(col_major(layout, "an ldmatrix load"));
    // One fragment's extent in the window's own order, then the pair's.
    let (frag_rows, frag_cols) = comptime!(edges_in_window_order((rows, cols), col_major_window));
    let (pair_rows, pair_cols) = comptime!(match along {
        PairAxis::Rows => (2 * frag_rows, frag_cols),
        PairAxis::Cols => (frag_rows, 2 * frag_cols),
    });
    let view = src.fragment_matrix_packed::<T, W>(pair_rows, pair_cols);

    let num_regs = def.vectors_per_lane(ident);
    comptime!(assert!(
        2 * num_regs <= 4,
        "MmaData::load: two fragments of {num_regs} matrices each are more than one ldmatrix reads"
    ));
    let vector_size = def.vector_size(ident);
    let vector_layout = def.vector_layout(ident);
    let instruction_transposes = comptime!(vector_layout != layout);
    let lane = ldmatrix_lane(UNIT_POS_PLANE, comptime!(2 * num_regs as u32));
    // The fragment the unit's matrix is of, and which of that fragment's matrices it is.
    let fragment = lane.matrix / comptime!(num_regs as u32);
    let nth_matrix = lane.matrix % comptime!(num_regs as u32);
    let (row, col) = def.position_of_nth(0, nth_matrix * comptime!(vector_size as u32), ident);
    let (line_row, cell) = window_cell(row, col, col_major_window);
    let line_row = line_row + lane.row;
    // The second fragment lies one fragment on along the pair's edge.
    let (line_row, cell) = match along {
        PairAxis::Rows => (line_row + fragment * comptime!(frag_rows as u32), cell),
        PairAxis::Cols => (line_row, cell + fragment * comptime!(frag_cols as u32)),
    };
    let row_slice = view.line_slice(
        (line_row, cell / comptime!(width as u32)),
        (
            1u32.runtime(),
            comptime!((row_cells / width) as u32).runtime(),
        ),
    );
    let regs = def.load_matrix::<Vector<T, W>, N>(
        row_slice,
        ident,
        comptime!(2 * num_regs),
        instruction_transposes,
    );
    #[unroll]
    for i in 0..num_regs {
        first[i] = regs[i];
        second[i] = regs[comptime!(num_regs + i)];
    }
}

/// Two 8-bit `B` fragments of 32 by 8 one instruction deep, side by side along their columns in
/// `src`, a window over both whose rows are the fragments' `k`: one transposing `ldmatrix`
/// (`m16n16.trans.b8`, two matrices), each matrix 16 rows of `k` by the pair's 16 columns. Unit
/// `u` addresses the `u`th row, which lands as the `k` its four cells a register sit at; it
/// addresses the row `keys` reads there ([`key_row`]), so a `B` contracted with a run of 8-bit
/// accumulators reads its rows in the run's order at no cost. Of each matrix, the first
/// register holds the first fragment's columns and the second the second's, and the matrices are
/// the fragments' two halves of `k`.
#[cube]
pub fn load_ldmatrix_b8_pair<T: Numeric, W: Size, N: Size, A: Numeric, B: Numeric, CD: Numeric>(
    src: &Tile,
    first: &mut Array<Vector<T, N>>,
    second: &mut Array<Vector<T, N>>,
    def: &MmaDefinition<A, B, CD>,
    #[comptime] edges: (usize, usize),
    #[comptime] keys: KeyOrder,
) {
    let width = src.vector_size();
    let (k, n) = comptime!(edges);
    let view = src.fragment_matrix_packed::<T, W>(k, 2 * n);
    let row = key_row(UNIT_POS_PLANE, keys);
    let row_slice = view.line_slice(
        (row, 0u32),
        (
            1u32.runtime(),
            comptime!((LDMATRIX_ROW_BYTES / width) as u32).runtime(),
        ),
    );
    let regs = def.load_matrix_with_form::<Vector<T, W>, N>(
        row_slice,
        LdMatrixForm::M16N16B8,
        2usize,
        true,
    );
    first[0] = regs[0];
    first[1] = regs[2];
    second[0] = regs[1];
    second[1] = regs[3];
}

/// `(row, col)`, a cell of an `ident` operand one instruction deep, moved `k_offset` along `k`:
/// where it lies in a window several instructions deep, at the step `k_offset` starts.
#[cube]
pub fn along_k(
    row: u32,
    col: u32,
    #[comptime] ident: MatrixIdent,
    #[comptime] k_offset: usize,
) -> (u32, u32) {
    match ident {
        MatrixIdent::A => (row, col + comptime!(k_offset as u32)),
        MatrixIdent::B => (row + comptime!(k_offset as u32), col),
        MatrixIdent::Accumulator => (row, col),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// [`ldmatrix_lane`] as its matrix and its row.
    #[cube(harness)]
    fn ldmatrix_lane_parts(unit: u32, #[comptime] matrices: u32) -> (u32, u32) {
        let lane = ldmatrix_lane(unit, matrices);
        (lane.matrix, lane.row)
    }

    /// Every unit of a plane of 32 or 64 units addresses the row PTX's `ldmatrix` reads from it
    /// for 1, 2 or 4 matrices: thread `l` gives the address of row `l % 8` of matrix `l / 8`.
    /// PTX reads no address from the threads past the matrices' rows, which repeat the first.
    #[test]
    fn every_unit_addresses_its_ldmatrix_row() {
        for units in [32u32, 64] {
            for matrices in [1u32, 2, 4] {
                let plane = (0..units).collect::<Vec<_>>();
                for (unit, lane) in ldmatrix_lane_parts::table::<TestRuntime>(matrices, &plane) {
                    let ptx = (unit % (8 * matrices) / 8, unit % 8);
                    assert_eq!(lane, ptx, "unit {unit} of {units}, {matrices} matrices");
                }
            }
        }
    }

    /// On a plane of 32 or 64 units, every row of each of 1, 2 or 4 matrices is addressed by as
    /// many units as any other, and no unit addresses a row outside them.
    #[test]
    fn every_row_of_every_matrix_is_addressed_equally_often() {
        for units in [32u32, 64] {
            for matrices in [1u32, 2, 4] {
                let plane = (0..units).collect::<Vec<_>>();
                let mut counts = [[0u32; 8]; 4];
                for (unit, (matrix, row)) in
                    ldmatrix_lane_parts::table::<TestRuntime>(matrices, &plane)
                {
                    assert!(
                        matrix < matrices && row < 8,
                        "unit {unit} of {units} addresses row {row} of matrix {matrix} of {matrices}"
                    );
                    counts[matrix as usize][row as usize] += 1;
                }
                let each = units / (8 * matrices);
                for (matrix, rows) in counts.iter().take(matrices as usize).enumerate() {
                    assert_eq!(
                        rows, &[each; 8],
                        "matrix {matrix} of {matrices}, {units} units"
                    );
                }
            }
        }
    }
}
