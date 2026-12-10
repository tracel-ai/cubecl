//! Sequential composition of two [`TileTransform`](super::TileTransform)s: [`ChainedTransform`].

use core::marker::PhantomData;

use cubecl::prelude::*;

use crate::launch::arg::destination::transform::TileTransform;
use crate::launch::arg::destination::transform_launch::TileTransformLaunch;
use crate::space::partition::base::Partitioning;
use crate::space::region::Region;
use crate::tile::base::Tile;

/// Composes two [`TileTransform`]s sequentially, applying `A` then `B` to every output tile with
/// no intermediate global-memory store.
///
/// # Assumptions
///
/// - `A` and `B` share the same [`Partitioning`], and `A`'s output tile meets `B`'s input
///   assumptions.
///
/// # Guarantees
///
/// - Every tile passes through `A::apply` before `B::apply`.
pub struct ChainedTransform<A, B> {
    _transforms: PhantomData<(A, B)>,
}

/// Served state of a [`ChainedTransform`].
#[derive(CubeType, Clone)]
pub struct ChainedServed<
    SA: CubeType<ExpandType: Clone> + Clone,
    SB: CubeType<ExpandType: Clone> + Clone,
> {
    first: SA,
    second: SB,
}

impl<SA: CubeType<ExpandType: Clone> + Clone, SB: CubeType<ExpandType: Clone> + Clone> Clone
    for ChainedServedExpand<SA, SB>
{
    fn clone(&self) -> Self {
        Self {
            first: self.first.clone(),
            second: self.second.clone(),
        }
    }
}

#[cube]
impl<SA: CubeType<ExpandType: Clone> + Clone, SB: CubeType<ExpandType: Clone> + Clone>
    ChainedServed<SA, SB>
{
    fn new(first: SA, second: SB) -> Self {
        ChainedServed::<SA, SB> { first, second }
    }
}

#[cube]
impl<A: TileTransform, B: TileTransform> TileTransform for ChainedTransform<A, B> {
    type Arg<E: Numeric> = (A::Arg<E>, B::Arg<E>);
    type Served<E: Numeric> = ChainedServed<A::Served<E>, B::Served<E>>;

    fn serve<E: Numeric, V: Size>(
        arg: &mut Self::Arg<E>,
        partitioning: &Partitioning,
    ) -> Self::Served<E> {
        let first = A::serve::<E, V>(&mut arg.0, partitioning);
        let second = B::serve::<E, V>(&mut arg.1, partitioning);
        ChainedServed::new(first, second)
    }

    fn apply<E: Numeric>(served: &mut Self::Served<E>, at: &Region, sum: &Tile) -> Tile {
        let mid = A::apply::<E>(&mut served.first, at, sum);
        B::apply::<E>(&mut served.second, at, &mid)
    }
}

impl<A: TileTransformLaunch, B: TileTransformLaunch> TileTransformLaunch
    for ChainedTransform<A, B>
{
    type Operand = (A::Operand, B::Operand);

    fn arg<E: Numeric>((first, second): Self::Operand) -> <Self::Arg<E> as LaunchArg>::RuntimeArg {
        (A::arg::<E>(first), B::arg::<E>(second))
    }
}
