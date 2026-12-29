//! The default destination, an output buffer: [`Buffered`].

use crate::launch::arg::output::OutputArgs;
use cubecl::prelude::*;

use crate::launch::arg::destination::{Destination, DestinationLaunch};
use crate::launch::arg::output::Output;
use crate::launch::binding::Bound;
use crate::{Partitioning, Tile, kind::Write};

/// The default [`Destination`]: an [`Output`] buffer.
pub struct Buffered;

#[cube]
impl Destination for Buffered {
    type Arg<E: Numeric> = Output<'static, E>;
    type Served<E: Numeric> = Tile;

    fn serve<E: Numeric, V: Size>(arg: &mut Self::Arg<E>, partitioning: &Partitioning) -> Tile {
        arg.tile_mut(partitioning)
    }
}

/// [`Write::Replace`] binds an [`Output::Tensor`], [`Write::Accumulate`] an [`Output::Atomic`].
impl DestinationLaunch for Buffered {
    type Operand = (Bound, Write);

    /// # Assumptions
    ///
    /// The write is not [`Write::Exclusive`], and the operand meets the Assumptions of
    /// [`Bound::output`] for [`Write::Replace`] and of [`Bound::atomic`] for
    /// [`Write::Accumulate`].
    ///
    /// # Panics
    ///
    /// Where one of its Assumptions is broken.
    fn arg<E: Numeric>((bound, write): (Bound, Write)) -> OutputArgs<'static, E> {
        match write {
            Write::Replace => bound.output(),
            Write::Accumulate => bound.atomic(),
            Write::Exclusive(_) => panic!(
                "Buffered: a relayed output is opened in the kernel with `TileTensor::relay`, \
                 which takes its turn counters beside it; bind the carry as a plain `TileTensor`"
            ),
        }
    }
}
