//! The kernel-side destination traits [`ServedDestination`] and [`OpenedDestination`],
//! implemented directly by [`Tile`](super::base::Tile).

pub(crate) mod opened;
pub(crate) mod served;

pub use opened::{OpenedDestination, OpenedDestinationExpand};
pub use served::{ServedDestination, ServedDestinationExpand};
