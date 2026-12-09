//! Accumulator scaling, draining to memory, in-register casting, and rereading accumulators as the
//! `A` operand of a manual-mma contraction.

use cubecl::{
    cmma::{MatrixIdent, MatrixLayout, MmaDefinition},
    ir::AccumulatorAsA,
    prelude::*,
};

use super::base::{MmaData, MmaFragment, MmaFragmentExpand, MmaFragmentSpec, register_lhs_size};
use super::lane_runs::instruction_depth;
use super::widths::{NA, NL};
use crate::ops::matmul::instruction::MmaShape;
use crate::ops::matmul::mma_io::{KeyOrder, LaneVectors};
use crate::space::base::Space;
use crate::tile::cell_scales::{CellScales, HeldCell};
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::plane::cells::{laid_out, store_cells};
use crate::tile::kind::raw::{Raw, Registers};

/// Scale an accumulator fragment's cells in place, with its first cell at `origin` of the sum's
/// window.
#[cube]
pub fn scale<T: Numeric>(
    this: &mut MmaData,
    scales: &mut CellScales,
    #[comptime] origin: (usize, usize),
) {
    let spec = this.spec();
    let MmaShape { m, n, k } = spec.shape;
    let def = MmaDefinition::<T, T, T>::new(m, n, k);
    let layout = spec.layout;
    let vector_size = def.vector_size(MatrixIdent::Accumulator);
    let positions = def.element_positions(MatrixIdent::Accumulator);
    let positions =
        comptime!(positions.expect("a device with a manual mma should state its lanes' positions"));
    let acc = this.acc_registers_mut::<T>();
    #[unroll]
    for i in 0..acc.len() {
        let mut cells = Sequence::<HeldCell>::new();
        #[unroll]
        for e in 0..vector_size {
            let nth = comptime!(i * vector_size + e);
            let (row, col) =
                def.position_of_nth(UNIT_POS_PLANE, nth as u32, MatrixIdent::Accumulator);
            let (row, col) = laid_out(row, col, layout);
            cells.push(HeldCell {
                row: row + comptime!(origin.0 as u32),
                col: col + comptime!(origin.1 as u32),
                first_unit: comptime!({
                    let (row, col) = match (positions.of_nth(0, nth), layout) {
                        ((row, col), MatrixLayout::RowMajor) => (row, col),
                        ((row, col), _) => (col, row),
                    };
                    Some((row + origin.0, col + origin.1))
                }),
            });
        }
        acc[i] = scales.applied::<T, NA>(acc[i], &cells);
    }
}

/// Drain an accumulator fragment into `mem`'s window, casting down to `Out`.
#[cube]
pub fn store_cast_window<T: Numeric, Out: Numeric>(
    this: &MmaData,
    mem: &mut Memory,
    #[comptime] space: &Space,
) {
    let spec = this.spec();
    let MmaShape { m, n, k } = spec.shape;
    let layout = spec.layout;
    let def = MmaDefinition::<T, T, T>::new(m, n, k);
    match this.fragment() {
        MmaFragment::Acc(f) => {
            store_cells::<T, Out, T, T, T>(mem, f.at::<T>(), &def, layout, space)
        }
        MmaFragment::Lhs(_)
        | MmaFragment::Rhs(_)
        | MmaFragment::LhsBlockScaled(..)
        | MmaFragment::RhsBlockScaled(..) => {
            panic!("MmaData::store: only an accumulator fragment drains to memory")
        }
    }
}

/// Whether the `A` a contraction rereads this accumulator's cells of `E` as holds them in another
/// order than they lie here: an 8-bit `A` vector two accumulator vectors long, whose halves lie a
/// row of vectors apart ([`accumulators_as_a`]). An `A` vector as long as the accumulator's, as
/// RDNA4's 8-bit one is, holds its columns as they lie.
#[cube]
pub fn reorders_as_a<E: Numeric>(this: &MmaData) -> comptime_type!(bool) {
    let shape = this.spec().shape;
    let def = MmaDefinition::<E, E, E>::new(shape.m, shape.n, shape.n);
    let acc_width = def.vector_size(MatrixIdent::Accumulator);
    let a_width = def.vector_size(MatrixIdent::A);
    let bytes = E::size().comptime();
    comptime!(bytes == 1 && a_width != acc_width)
}

/// Cast every cell of an accumulator fragment to `E` in registers.
#[cube]
pub fn cast<A: Numeric, E: Numeric>(this: &MmaData) -> MmaData {
    let acc = this.acc_registers::<A>();
    let mut cast = MmaData::acc::<E>(this.spec());
    let registers = cast.acc_registers_mut::<E>();
    #[unroll]
    for i in 0..acc.len() {
        registers[i] = Vector::cast_from(acc[i]);
    }
    cast
}

/// A run of accumulators along `k`, `accs`, regrouped as the `A` operand of an `m × n × k`
/// contraction, each of them `m` high and an equal share of `k` wide: for 16-bit operands the
/// manual-mma layouts put an accumulator's cell `e` where the operand's cell `e` of the same
/// columns is, and the operand holds its columns' shares one after another, so a product
/// contracting its own output reads it without moving a cell between units, whatever widths the
/// two group their cells in (RDNA4 holds an accumulator's row a cell a vector, its `A` the same
/// row in one vector). A run of one is an accumulator as deep as it is wide; a longer run is
/// what lets the product contract on an instruction deeper than the accumulators are wide.
///
/// An 8-bit `A` holds twice an accumulator vector's cells in each of its vectors, along one row
/// as the accumulator's are: each holds two accumulators' vectors of the same row side by side,
/// so no cell moves between units, but the columns it holds at each `k` are not the instruction's.
/// The `B` it is contracted with reads its rows in that order ([`KeyOrder::AccumulatorRun`]). A
/// wider operand's `A` lays its cells otherwise (a `tf32` one along the columns first), and is
/// refused.
///
/// Where each half of the plane holds a row's columns of one parity and the `A` the whole row in
/// both ([`AccumulatorAsA::HalvesByParity`], RDNA3), each lane takes the other parity's cells from
/// the lane half a plane away, one exchange a cell.
///
/// The `A` lies row-major, as the accumulators hold their rows, whatever layout `spec` states.
///
/// # Assumptions
///
/// - The target reads an accumulator as the next product's `A` in registers
///   ([`MmaProperties::accumulator_as_a`](cubecl::ir::MmaProperties::accumulator_as_a) is
///   `Some`).
/// - Each accumulator is one instruction deep: `spec`'s `k` is its instruction's depth.
#[cube]
pub fn accumulators_as_a<L: Numeric>(
    accs: &Sequence<MmaData>,
    #[comptime] spec: MmaFragmentSpec,
) -> MmaData {
    let target = comptime::target_properties().comptime();
    match target.mma.accumulator_as_a() {
        Some(AccumulatorAsA::HalvesByParity) => {
            accumulators_across_halves_as_a::<L>(accs, spec, target.mma.const_plane_lane_count)
        }
        Some(AccumulatorAsA::AsHeld) => accumulators_held_as_a::<L>(accs, spec),
        None => panic!(
            "accumulators_as_a: the target should read an accumulator as the A operand in registers"
        ),
    }
}

/// Accumulator `j` of `accs`, the registers [`accumulators_as_a`] rereads.
#[cube]
fn accumulator_at<L: Numeric>(
    accs: &Sequence<MmaData>,
    #[comptime] j: usize,
) -> &Array<Vector<L, NA>> {
    match accs.index(j).fragment() {
        MmaFragment::Acc(acc) => acc.at::<L>(),
        MmaFragment::Lhs(_)
        | MmaFragment::Rhs(_)
        | MmaFragment::LhsBlockScaled(..)
        | MmaFragment::RhsBlockScaled(..) => {
            panic!("accumulators_as_a: only an accumulator is reread as the A operand")
        }
    }
}

/// [`accumulators_as_a`] where a lane holds its accumulators' cells as it holds them of the `A`.
#[cube]
fn accumulators_held_as_a<L: Numeric>(
    accs: &Sequence<MmaData>,
    #[comptime] spec: MmaFragmentSpec,
) -> MmaData {
    let MmaShape { m, n, k } = spec.shape;
    let depth = instruction_depth::<L>(spec.shape);
    comptime!(assert!(
        depth == k,
        "accumulators_as_a: accumulators read as the A operand are one instruction deep; a \
         {k}-deep contraction of them would hold `k` in lane runs, which their cells do not lie in"
    ));
    let count = comptime!(accs.len());
    comptime!(assert!(
        k.is_multiple_of(count),
        "accumulators_as_a: {count} accumulators share the {k} columns of the A operand unevenly"
    ));
    let width = k / count;
    let acc_def = MmaDefinition::<L, L, L>::new(m, width, width);
    let a_def = MmaDefinition::<L, L, L>::new(m, n, k);
    register_lhs_size::<L>(&a_def);
    let acc_regs = acc_def.vectors_per_lane(MatrixIdent::Accumulator);
    let acc_width = acc_def.vector_size(MatrixIdent::Accumulator);
    let a_regs = a_def.vectors_per_lane(MatrixIdent::A);
    let a_width = a_def.vector_size(MatrixIdent::A);
    let bytes = L::size().comptime();
    let order = comptime!(KeyOrder::rereading(
        bytes,
        LaneVectors {
            width: acc_width,
            count: acc_regs
        },
        LaneVectors {
            width: a_width,
            count: a_regs
        },
    ));
    comptime!(assert!(
        order.is_some(),
        "accumulators_as_a: a {bytes}-byte A of {a_regs} vectors of {a_width} lays its cells \
         otherwise than accumulators of {acc_regs} vectors of {acc_width}"
    ));
    // Accumulator vectors one `A` vector holds side by side, on the same row.
    let side_by_side = comptime!(a_width / acc_width);
    let acc_cells = comptime!(acc_regs * acc_width);
    comptime!(assert!(
        count * acc_cells == a_regs * a_width,
        "accumulators_as_a: {count} accumulators of {m}x{width} hold {} cells a unit, and the A \
         operand of an {m}x{n}x{k} contraction {}",
        count * acc_cells,
        a_regs * a_width
    ));
    let mut registers = Array::<Vector<L, NL>>::new(a_regs);
    #[unroll]
    for j in 0..count {
        let acc = accumulator_at::<L>(accs, j);
        #[unroll]
        for i in 0..acc_regs {
            #[unroll]
            for e in 0..acc_width {
                let (register, slot) = comptime!(match order {
                    Some(KeyOrder::AsLaid) =>
                        register_slot((j * acc_regs + i) * acc_width + e, a_width),
                    _ => (
                        i + acc_regs * (j / side_by_side),
                        acc_width * (j % side_by_side) + e,
                    ),
                });
                let mut vector = registers[register];
                vector.insert(slot, acc[i].extract(e));
                registers[register] = vector;
            }
        }
    }
    MmaData::from_parts(
        MmaFragment::new_Lhs(Raw::<Registers<NL>>::of::<L>(registers)),
        comptime!(MmaFragmentSpec {
            layout: MatrixLayout::RowMajor,
            ..spec
        }),
    )
}

/// [`accumulators_as_a`] across the halves of a plane of `lanes` lanes: the `n`th cell of
/// accumulator `j` a lane holds is its row's column `2n` in the first half and `2n + 1` in the
/// second, which is the `A`'s cell `j · width + 2n` or `+ 1`; each lane sends its cell to the lane
/// half a plane away and keeps the one it gets for the other parity.
#[cube]
fn accumulators_across_halves_as_a<L: Numeric>(
    accs: &Sequence<MmaData>,
    #[comptime] spec: MmaFragmentSpec,
    #[comptime] lanes: u32,
) -> MmaData {
    let MmaShape { m, n, k } = spec.shape;
    let depth = instruction_depth::<L>(spec.shape);
    comptime!(assert!(
        depth == k,
        "accumulators_as_a: accumulators read as the A operand are one instruction deep; a \
         {k}-deep contraction of them would hold `k` in lane runs, which their cells do not lie in"
    ));
    let count = comptime!(accs.len());
    comptime!(assert!(
        k.is_multiple_of(count),
        "accumulators_as_a: {count} accumulators share the {k} columns of the A operand unevenly"
    ));
    let width = k / count;
    let acc_def = MmaDefinition::<L, L, L>::new(m, width, width);
    let a_def = MmaDefinition::<L, L, L>::new(m, n, k);
    register_lhs_size::<L>(&a_def);
    let acc_regs = acc_def.vectors_per_lane(MatrixIdent::Accumulator);
    let acc_width = acc_def.vector_size(MatrixIdent::Accumulator);
    let a_regs = a_def.vectors_per_lane(MatrixIdent::A);
    let a_width = a_def.vector_size(MatrixIdent::A);
    let acc_cells = comptime!(acc_regs * acc_width);
    comptime!(assert!(
        2 * acc_cells == width && count * width == a_regs * a_width,
        "accumulators_as_a: {count} accumulators of {m}x{width} hold {acc_cells} cells a lane, \
         half of each row, and the A operand of an {m}x{n}x{k} contraction {}",
        a_regs * a_width
    ));
    let half = lanes / 2;
    let second_half = UNIT_POS_PLANE >= half;
    let mut registers = Array::<Vector<L, NL>>::new(a_regs);
    #[unroll]
    for j in 0..count {
        let acc = accumulator_at::<L>(accs, j);
        #[unroll]
        for i in 0..acc_regs {
            #[unroll]
            for e in 0..acc_width {
                let held = acc[i].extract(e);
                let sent = plane_shuffle_xor(held, half);
                let even = select(second_half, sent, held);
                let odd = select(second_half, held, sent);
                let column = comptime!(even_column_across_halves(j, width, i * acc_width + e));
                let (register, slot) = comptime!(register_slot(column, a_width));
                let mut vector = registers[register];
                vector.insert(slot, even);
                registers[register] = vector;
                let (register, slot) = comptime!(register_slot(column + 1, a_width));
                let mut vector = registers[register];
                vector.insert(slot, odd);
                registers[register] = vector;
            }
        }
    }
    MmaData::from_parts(
        MmaFragment::new_Lhs(Raw::<Registers<NL>>::of::<L>(registers)),
        comptime!(MmaFragmentSpec {
            layout: MatrixLayout::RowMajor,
            ..spec
        }),
    )
}

/// The column of the `A` that the first half of the plane's `cell` of accumulator `accumulator`
/// lands in, each accumulator `width` columns wide and each half holding every other column of a
/// row: the second half's same cell lands a column after it.
fn even_column_across_halves(accumulator: usize, width: usize, cell: usize) -> usize {
    accumulator * width + 2 * cell
}

/// The register and slot of an `A` vector `a_width` long that the operand's `cell` lands in.
fn register_slot(cell: usize, a_width: usize) -> (usize, usize) {
    (cell / a_width, cell % a_width)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::matmul::instruction::MmaOperands;
    use crate::ops::matmul::mma_io::MmaIo;
    use crate::tile::kind::plane::mma::base::register_acc_size;
    extern crate cubecl as cubecl_runtime;

    /// The `16 × 16` cells of the reread test, a side of the accumulator and of its `A`.
    const SIDE: usize = 16;

    /// Each unit's cells of the `A` that an accumulator of `SIDE × SIDE` `f16` cells is reread as,
    /// written as `(value, row, col)` triples, the accumulator's cell at `(row, col)` holding
    /// `SIDE · row + col`.
    #[cube(launch_unchecked)]
    fn reread_cells(out: &mut [f32]) {
        let spec = comptime!(MmaFragmentSpec {
            shape: MmaShape {
                m: SIDE,
                n: SIDE,
                k: SIDE,
            },
            layout: MatrixLayout::RowMajor,
            io: MmaIo::default(),
            operands: MmaOperands::Plain,
        });
        let def = MmaDefinition::<half::f16, half::f16, half::f16>::new(SIDE, SIDE, SIDE);
        register_acc_size::<half::f16>(&def);
        let acc_regs = def.vectors_per_lane(MatrixIdent::Accumulator);
        let acc_width = def.vector_size(MatrixIdent::Accumulator);
        let mut cells = Array::<Vector<half::f16, NA>>::new(acc_regs);
        #[unroll]
        for i in 0..acc_regs {
            let mut vector = Vector::<half::f16, NA>::empty();
            #[unroll]
            for e in 0..acc_width {
                let nth = comptime!((i * acc_width + e) as u32);
                let (row, col) = def.position_of_nth(UNIT_POS_PLANE, nth, MatrixIdent::Accumulator);
                vector.insert(e, half::f16::cast_from(row * comptime!(SIDE as u32) + col));
            }
            cells[i] = vector;
        }
        let mut run = Sequence::<MmaData>::new();
        run.push(MmaData::from_parts(
            MmaFragment::new_Acc(Raw::<Registers<NA>>::of::<half::f16>(cells)),
            spec,
        ));
        let a = accumulators_as_a::<half::f16>(&run, spec);
        let a_regs = def.vectors_per_lane(MatrixIdent::A);
        let a_width = def.vector_size(MatrixIdent::A);
        let a_cells = comptime!(a_regs * a_width);
        let registers = match a.fragment() {
            MmaFragment::Lhs(raw) => raw.at::<half::f16>(),
            MmaFragment::Acc(_)
            | MmaFragment::Rhs(_)
            | MmaFragment::LhsBlockScaled(..)
            | MmaFragment::RhsBlockScaled(..) => {
                panic!("reread_cells: an accumulator should be reread as an A fragment")
            }
        };
        #[unroll]
        for i in 0..a_regs {
            #[unroll]
            for e in 0..a_width {
                let nth = comptime!(i * a_width + e);
                let (row, col) = def.position_of_nth(UNIT_POS_PLANE, nth as u32, MatrixIdent::A);
                let at = (UNIT_POS_PLANE as usize * a_cells + nth) * 3;
                out[at] = f32::cast_from(registers[i].extract(e));
                out[at + 1] = f32::cast_from(row);
                out[at + 2] = f32::cast_from(col);
            }
        }
    }

    /// Every cell of the `A` an accumulator is reread as holds the accumulator's cell at the same
    /// row and column, on a device that contracts `16 × 16 × 16` `f16` sums in the manual mma and
    /// reads its accumulator as the next `A` in registers: as it lies, or across the halves of
    /// the plane on RDNA3. Elsewhere there is nothing to reread, and the test says so.
    #[test]
    fn an_accumulator_reread_as_a_holds_its_cells_where_a_does() {
        use cubecl::ir::FloatKind;
        use cubecl::ir::features::MmaConfig;

        let client = cubecl_runtime::test_device().client();
        let f16 = ElemType::Float(FloatKind::F16);
        let offered = client.features().matmul.mma.contains(&MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: f16,
            m: SIDE as u32,
            n: SIDE as u32,
            k: SIDE as u32,
        });
        let mma = &client.target_properties().mma;
        if !offered || mma.accumulator_as_a().is_none() {
            std::eprintln!(
                "skipped: the device rereads no 16x16x16 f16 manual-mma accumulator as an A"
            );
            return;
        }
        let lanes = mma.const_plane_lane_count as usize;
        let a_cells = mma.elems_per_lane(MatrixIdent::A, SIDE * SIDE);
        let count = lanes * a_cells * 3;
        let output = client.empty(count * size_of::<f32>());
        unsafe {
            reread_cells::launch_unchecked(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(lanes as u32),
                BufferArg::from_raw_parts(output.clone(), count),
            );
        }
        let got = f32::from_bytes(&client.read_one_unchecked(output)).to_vec();
        for (lane, cells) in got.chunks(a_cells * 3).enumerate() {
            for (nth, cell) in cells.chunks(3).enumerate() {
                let (value, row, col) = (cell[0], cell[1], cell[2]);
                assert_eq!(
                    value,
                    row * SIDE as f32 + col,
                    "lane {lane}, A cell {nth} at ({row}, {col})"
                );
            }
        }
    }

    /// Across the halves of a plane, an accumulator's cell `n` is its row's column `2n`, after the
    /// columns of the accumulators before it.
    #[test]
    fn a_cell_across_halves_lands_at_twice_its_place_in_its_accumulator() {
        let columns: Vec<usize> = (0..8)
            .map(|cell| even_column_across_halves(0, 16, cell))
            .collect();
        assert_eq!(columns, [0, 2, 4, 6, 8, 10, 12, 14]);
        assert_eq!(even_column_across_halves(1, 8, 3), 14);
    }
}
