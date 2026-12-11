//! The plane group MMA encoding of a plane group's tile ([`WgmmaData`]): the `64 × n` accumulator
//! the group's four planes write together, its MMAs reading both operands straight out of shared
//! memory through matrix descriptors.

use crate::tile::held::Held;
use cubecl::cmma::MatrixLayout;
use cubecl::prelude::*;
use cubecl::wgmma::{
    Accumulator, Major, MatrixDescriptor, PLANE_GROUP_M, Swizzle, WgmmaTileLayout,
};

use crate::layout::row_arrangement::base::RowArrangement;
use crate::ops::matmul::leaf::window_layouts;
use crate::space::base::Space;
use crate::space::matrix::MatrixDimensions;
use crate::space::partition::compute_scope::ComputeScope;
use crate::tile::base::Tile;
use crate::tile::kind::memory::base::Memory;

/// A plane group's accumulator, handed to the MMAs that write it until the drain waits for them.
/// `Clone` duplicates the handle, not the registers.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct WgmmaData {
    /// The accumulator handed to its MMAs, kept at [`Held`] and named at the element it holds
    /// where it is used.
    acc: Pending<Accumulator<Held>>,
    #[cube(comptime)]
    n: usize,
    /// The dimensions the tile's rows and columns lie along, which its cells drain through.
    #[cube(comptime)]
    dimensions: MatrixDimensions,
}

#[cube]
impl WgmmaData {
    /// A zeroed `m × n` accumulator, `m` the plane group's 64 rows, its rows and columns along
    /// `dimensions`.
    pub fn new<T: Numeric>(
        #[comptime] m: usize,
        #[comptime] n: usize,
        #[comptime] dimensions: MatrixDimensions,
    ) -> WgmmaData {
        comptime!(assert!(
            m == PLANE_GROUP_M,
            "WgmmaData: a plane group MMA computes {PLANE_GROUP_M} rows, and this tile has {m}; \
             give each plane group a {PLANE_GROUP_M}-row tile"
        ));
        WgmmaData {
            acc: unsafe {
                Accumulator::<T>::new(n)
                    .start()
                    .downcast_unchecked::<Held>()
            },
            n,
            dimensions,
        }
    }

    /// Zero the accumulator, once every MMA issued into it is done, for the MMAs to come.
    pub fn zero<T: Numeric>(&mut self) {
        self.acc.downcast::<T>().reset();
    }

    /// Issue `self += lhs · rhs`, `out` the tile's window, over the whole of the windows' `k`, one
    /// MMA a step. Both windows lie in shared memory, K-major along their one contracted dimension,
    /// their rows one swizzle span long.
    pub fn mma<T: Numeric, L: Numeric, R: Numeric>(
        &mut self,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] out: &Space,
    ) {
        comptime!(assert_operands_fit(
            &lhs.placement().space,
            &rhs.placement().space,
            out,
            self.n
        ));
        let (lhs_layout, rhs_layout) = comptime!(window_layouts(
            &lhs.placement().space,
            &rhs.placement().space
        ));
        comptime!(assert!(
            lhs_layout == MatrixLayout::RowMajor && rhs_layout == MatrixLayout::ColMajor,
            "WgmmaData::mma: a plane group MMA reads both operands K-major here, the lhs \
             `{{m, k}}` and the rhs `{{n, k}}`; stage them so"
        ));
        let k = comptime!(trailing_extent(&lhs.placement().space));
        let elem_size = L::size().comptime();
        let k_step = comptime!(WgmmaTileLayout::k_step(elem_size));
        comptime!(assert!(
            k.is_multiple_of(k_step),
            "WgmmaData::mma: a window of {k} along k is not a whole number of the MMA's {k_step}"
        ));
        let a = descriptor::<L>(lhs, PLANE_GROUP_M, k);
        let b = descriptor::<R>(rhs, comptime!(self.n), k);
        let mut acc = self.acc.downcast::<T>();
        #[unroll]
        for step in 0..(k / k_step) {
            let at = step * k_step;
            acc.execute(&a.at(0usize, at), &b.at(0usize, at));
        }
    }

    /// Commit the MMAs issued since the last commit, and return their completion: once it
    /// resolves, they are done reading their stage.
    pub fn commit<T: Numeric>(&mut self) -> Pending<()> {
        self.acc.downcast::<T>().commit()
    }

    /// Wait for every MMA, then drain the accumulator into `mem`'s window, cast to its element:
    /// each unit writes the cells it holds.
    pub fn store_cast_window<T: Numeric, Out: Numeric>(
        &self,
        mem: &mut Memory,
        #[comptime] space: &Space,
    ) {
        comptime!(assert!(
            mem.store().vector_size() == 1,
            "WgmmaData: an accumulator drained cell by cell writes one element at a time, and \
             its destination is bound {} wide; bind it one element wide",
            mem.store().vector_size()
        ));
        let acc = self.acc.downcast::<T>().wait();
        let unit = ComputeScope::unit(ComputeScope::MMA_PLANE_GROUP) as u32;
        let mut sink = mem.matrix_mut::<Out, Const<1>>(0usize, comptime!(self.dimensions), space);
        #[unroll]
        for nth in 0..acc.len() {
            let at = acc.position_of_nth(unit, nth as u32);
            let mut value = Vector::<Out, Const<1>>::empty();
            value.insert(0usize, Out::cast_from(acc.get(nth)));
            sink.write(at, value);
        }
    }
}

/// Panics unless `lhs` and `rhs` are the windows one plane group MMA tile of `n` columns reads into
/// `out`: one contracted dimension, the trailing one of both, which a descriptor steps along; the
/// lhs's other dimensions the plane group's rows, the rhs's its `n` columns. Where a window starts
/// is known only at run time and is not checked: the descriptor's base address takes it to start a
/// multiple of the eight rows a swizzle pattern repeats over, as a window cut whole out of its
/// stage does, being a whole number of its own rows in.
fn assert_operands_fit(lhs: &Space, rhs: &Space, out: &Space, n: usize) {
    let contracted: Vec<_> = lhs
        .dimensions()
        .filter(|&dimension| !out.contains(dimension))
        .collect();
    let k = lhs.dimension_at(lhs.rank() - 1);
    assert!(
        contracted == [k] && rhs.dimension_at(rhs.rank() - 1) == k,
        "WgmmaData::mma: a plane group MMA contracts one dimension, the trailing one of both operands; \
         these contract {contracted:?}, the lhs {lhs:?} and the rhs {rhs:?}"
    );
    let rows = |space: &Space| {
        space
            .dimensions()
            .filter(|&dimension| dimension != k)
            .map(|dimension| space.extent(dimension))
            .product::<usize>()
    };
    assert!(
        rows(lhs) == PLANE_GROUP_M && rows(rhs) == n,
        "WgmmaData::mma: a plane group MMA reads {PLANE_GROUP_M} rows of the lhs and {n} of the \
         rhs, and these windows hold {} and {}",
        rows(lhs),
        rows(rhs)
    );
}

/// The extent of `space`'s trailing dimension, the contiguous one.
fn trailing_extent(space: &Space) -> usize {
    space.extent_at(space.rank() - 1)
}

/// The descriptor of `tile`'s `rows × k` window, which starts a block of the swizzle's rows: its
/// first line sits where the stage's swizzle leaves it. The tile it describes is the stage's,
/// whose rows are one swizzle span long whatever of them the window holds: what the MMA steps
/// from the window's origin.
#[cube]
fn descriptor<E: Numeric>(
    tile: &Tile,
    #[comptime] rows: usize,
    #[comptime] k: usize,
) -> MatrixDescriptor<E> {
    let elem_size = E::size().comptime();
    let mem = tile.mem("wgmma");
    let swizzle = comptime!(stage_swizzle(&mem.layout().rows));
    let row = swizzle.width() / elem_size;
    comptime!(assert!(
        k <= row,
        "WgmmaData: a window of {k} along k runs past its stage's row of {row}"
    ));
    let layout = comptime!(WgmmaTileLayout {
        major: Major::K,
        swizzle,
        rows,
        k: row,
    });
    let size!(W) = tile.vector_size();
    let view = tile.fragment_matrix_packed::<E, W>(rows, k);
    let origin = view.line_slice(
        (0u32.runtime(), 0u32.runtime()),
        (1u32.runtime(), 1u32.runtime()),
    );
    MatrixDescriptor::<E>::new(origin, layout)
}

/// The swizzle a stage keeps its rows in, which a plane group MMA reads them under: a swizzled row
/// a TMA descriptor lands is one swizzle span long, which lies as the MMA's tile does.
fn stage_swizzle(rows: &RowArrangement) -> Swizzle {
    match rows.tma_swizzle() {
        Ok(TensorMapSwizzle::B32) => Swizzle::B32,
        Ok(TensorMapSwizzle::B64) => Swizzle::B64,
        Ok(TensorMapSwizzle::B128) => Swizzle::B128,
        Ok(other) => panic!(
            "WgmmaData: the stage keeps its rows under {other:?}, which no plane group MMA reads; \
             stage them RowChunks::Swizzled, one swizzle span a row"
        ),
        Err(why) => panic!("WgmmaData: a plane group MMA cannot read the stage: {why}"),
    }
}
