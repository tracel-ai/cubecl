//! The client of a device, the one way into the runtime, and the collectives over several.

mod base;
mod buffer_creator;
mod call;
mod capturer;
mod collective_queuer;
mod communication_issuer;
mod exchange;
mod graph;
mod group;
mod group_queuer;
mod launcher;
#[cfg(not(target_family = "wasm"))]
mod lazy;
mod locality;
mod memory_reporter;
mod part;
mod peer_binder;
mod profiler;
mod reader;
#[cfg(all(test, multi_threading))]
mod reader_tests;
mod transferrer;

pub use base::Client;
pub use exchange::Exchange;
pub use graph::Graph;
pub use group::{ClientGroup, ClientGroupError, MemberBuffers};
pub use part::MemberPart;
pub use profiler::ProfileWindow;
pub(crate) use profiler::{Profiler, WindowStart};
