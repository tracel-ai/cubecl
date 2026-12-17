//! The device memory a stream's launches read their info from — shapes,
//! strides and scalars — kept apart from the memory tensors are carved from.

mod class_slot_reserver;
#[allow(clippy::module_inception)]
mod info_memory;
mod slot_reserver;

pub use info_memory::*;
pub use slot_reserver::SlotId;
