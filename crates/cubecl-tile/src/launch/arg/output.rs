//! What a kernel leaves by: [`Output`].

use crate::launch::arg::accumulate::AccumulateArgLaunch;
use cubecl::prelude::*;

use crate::launch::arg::accumulate::AccumulateArg;
use crate::launch::binding::Bound;
use crate::{Partitioning, Tile, TileTensor};

/// The operand a kernel leaves by: a tensor read and replaced ([`TileTensor`]), or an atomic tensor
/// added into and never read ([`AccumulateArg`]).
#[derive(CubeType, CubeLaunch)]
// A kernel argument: its value is only ever expanded, never built on the host.
#[allow(clippy::large_enum_variant)]
pub enum Output<'a, E: Numeric> {
    Tensor(TileTensor<'a>),
    Atomic(AccumulateArg<'a, E>),
}

#[cube]
impl<'a, E: Numeric> Output<'a, E> {
    /// Serve this operand as a written [`Tile`] under the kernel's one `partitioning`.
    pub fn tile_mut(&mut self, partitioning: &Partitioning) -> Tile {
        match self {
            Output::Tensor(arg) => arg.tile_mut(partitioning),
            Output::Atomic(arg) => arg.tile_mut(partitioning),
        }
    }
}

pub fn output<E: Numeric>(this: Bound) -> OutputArgs<'static, E> {
    OutputArgs::Tensor(this.arg())
}

pub fn atomic<E: Numeric>(this: Bound) -> OutputArgs<'static, E> {
    let (spec, width) = (this.spec().clone(), this.vector_size());
    OutputArgs::Atomic(AccumulateArgLaunch::new(this.tensor(), width, spec))
}
