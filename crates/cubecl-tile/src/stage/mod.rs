//! Staging an operand: storage, transports, pipelined slots and the barriers between fill and read.

pub(crate) mod base;
pub(crate) mod engine;
pub(crate) mod pipeline;
pub(crate) mod rendezvous;
pub(crate) mod staged;
pub(crate) mod transport;

pub(crate) use engine::*;
pub(crate) use pipeline::*;
pub(crate) use rendezvous::*;
pub(crate) use staged::StageElement;
pub(crate) use transport::*;

pub use base::{RowChunks, UnitRead};
pub use pipeline::async_stage::{AsyncStage, AsyncStageExpand};
pub use pipeline::base::Role;
pub use pipeline::payload::pair::{OperandPair, StagedOperands};
pub use pipeline::schedule::Prefetch;
pub use pipeline::slot::{Slot, SlotExpand};
pub use pipeline::step_contractor::{
    StageContractor, StepContractor, WholeStage, WholeStageExpand,
};
