//! The schedules that drive a walk over [`Stages`](crate::Stages): fill each slot ahead of the
//! region that reads it.

mod held;
mod laps;
mod register;
mod ring;
mod slot_filler;
mod slots;
mod steps;
mod streamed;

pub use ring::{walk_one, walk_pair};
pub use steps::StepWalker;
