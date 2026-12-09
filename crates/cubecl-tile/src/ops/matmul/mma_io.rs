//! Which transports a manual-mma tile loads through ([`MmaIo`]).

use cubecl::cmma::MatrixIdent;
use cubecl::prelude::*;

/// Which transports a manual-mma tile may load through; every unit stores its own cells, since
/// `stmatrix` does not reach a tile's memory window. `LoadMatrix` lets an operand
/// load through `ldmatrix` wherever the device offers it for the element and the stage serves it,
/// which the tile decides as it expands; `Manual` keeps every unit loading its own cells.
/// [`Default`] is what a caller with no reason to choose takes: `ldmatrix` for both operands where
/// it serves.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct MmaIo {
    pub lhs_load_method: LoadMethod,
    pub rhs_load_method: LoadMethod,
    pub acc_load_method: LoadMethod,
    /// The order the `B` fragment reads its `k` rows in, to meet its `A`.
    pub rhs_keys: KeyOrder,
}

/// The order a `B` fragment reads its `k` rows in. A run of 8-bit accumulators reread as the `A`
/// operand (`accumulators_as_a`) holds its
/// columns where its rows lie, not where the instruction puts each `k`: the `B` reads, for each
/// `k`, the row of the column the `A` holds there, and the sum over `k` is the same.
#[derive(Copy, Clone, Debug, Hash, PartialEq, Eq)]
pub enum KeyOrder {
    /// Each `k` row where it lies.
    AsLaid,
    /// The rows a run of 8-bit accumulators reread as the `A` holds at each `k`.
    AccumulatorRun,
}

/// The vectors a lane holds its cells of one operand of a call in.
#[derive(Copy, Clone, Debug, Hash, PartialEq, Eq)]
pub struct LaneVectors {
    pub width: usize,
    pub count: usize,
}

impl KeyOrder {
    /// The order the `B` reads its rows in beside an `A` of `bytes`-byte values held in `a`, when
    /// that `A` is a run of accumulators held in `acc` each. An accumulator's vectors lie along its
    /// rows, as an `A`'s do, so an `A` of vectors as long holds each `k` where it lies, and so does
    /// a 16-bit one of longer vectors. An 8-bit `A` of vectors twice as long holds two accumulators'
    /// vectors of one row side by side: the `mma.sync` layouts', two accumulator vectors a lane
    /// beside four `A` vectors. `None` for any other.
    pub(crate) fn rereading(bytes: usize, acc: LaneVectors, a: LaneVectors) -> Option<Self> {
        match (bytes, a.width / acc.width, a.width % acc.width) {
            (2, _, 0) | (1, 1, 0) => Some(KeyOrder::AsLaid),
            (1, 2, 0) if (acc.count, a.count) == (2, 4) => Some(KeyOrder::AccumulatorRun),
            _ => None,
        }
    }
}

/// The accumulator column an `A` built from a run of 8-bit accumulators holds at `k = row`
/// under [`KeyOrder::AccumulatorRun`]: each 16-wide half holds two accumulators' vectors side
/// by side, so `within = group · 4 + parity · 2 + cell` maps to `parity · 8 + group · 2 + cell`.
#[cube]
pub fn accumulator_run_row(row: u32) -> u32 {
    let within = row % 16u32;
    (row - within) + ((within >> 1u32) & 1u32) * 8u32 + (within >> 2u32) * 2u32 + (within & 1u32)
}

/// How a fragment's units move it between memory and their registers.
#[derive(Copy, Clone, Debug, Hash, PartialEq, Eq)]
pub enum LoadMethod {
    /// Each unit reads or writes the values it holds itself.
    Manual,
    /// The plane moves the fragment together with `ldmatrix`, each unit naming the rows it
    /// fetches for the others.
    LoadMatrix,
}

/// Both operands through `ldmatrix` where the device and the stage let them, the accumulator each
/// unit's own.
impl Default for MmaIo {
    fn default() -> Self {
        Self {
            lhs_load_method: LoadMethod::LoadMatrix,
            rhs_load_method: LoadMethod::LoadMatrix,
            ..Self::manual()
        }
    }
}

impl MmaIo {
    /// A config forcing the manual path for every role: what a test of that path asks for.
    pub fn manual() -> Self {
        Self {
            lhs_load_method: LoadMethod::Manual,
            rhs_load_method: LoadMethod::Manual,
            acc_load_method: LoadMethod::Manual,
            rhs_keys: KeyOrder::AsLaid,
        }
    }

    /// The transport `ident` may load through.
    pub fn load_method(&self, ident: MatrixIdent) -> LoadMethod {
        match ident {
            MatrixIdent::A => self.lhs_load_method,
            MatrixIdent::B => self.rhs_load_method,
            MatrixIdent::Accumulator => self.acc_load_method,
        }
    }
}
