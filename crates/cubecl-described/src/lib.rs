//! Devices described from a card's report, on a machine that need not hold the card.
//!
//! [`DescribedRuntime`] describes a CUDA, HIP or Metal [`CardReport`] as a device. The
//! host's code runs as it would for the card, and no kernel is compiled or run.
//!
//! A graph is captured as on the card, its working set and outputs counted and held until it
//! is dropped. A replay runs nothing.
//!
//! It refuses reads, checks, buffer syncs, resources, profiles, collectives, and what the
//! card's limits forbid. A read of a buffer a refusal left unwritten answers that refusal, as
//! on a card.
//!
//! It differs from the card:
//!
//! - A compile failure is never found, so passing here does not prove the card accepts it.
//! - A launch a pass discards, to compile or queue its kernel, is not checked.
//! - A compiler checks a kernel's shared memory, so a hand-written kernel declaring more than
//!   the card gives is accepted.
//! - A tensor map is accepted on any card, where HIP and Metal take none.
//! - A grid read from a buffer is never read, so never checked: neither is that buffer, nor
//!   that a Metal card refuses the read while a graph records.
//! - A launch reads what its caller declared, no compiler answering it: one that only writes a
//!   buffer a refusal left unwritten is skipped, where a card runs it.
//! - A tune takes the first planned candidate that launches, with no stored tune and no
//!   throughput probe, so its kernels, temporaries and memory peak can differ from the card's.
//!   A candidate whose launch is refused stays the winner, where a card's race drops it.
//! - A sync while a graph records answers as one outside it: what a CUDA or HIP driver does
//!   with it, and so whether the graph seals, is not reproduced.
//! - A launch binding imported host memory is refused unless the buffer is declared read only,
//!   even when the kernel only reads it.
//! - No transport links it to another device, and it holds no bytes to send through the host.
//! - Refusals surface at the stream's next sync, or as the capture that records them ends.
//!   Stream ids that share a pooled stream share them: the first to sync hears them all.
//! - Memory figures are estimates: a driver reserves nothing here, and a real peak can be
//!   higher. The memory available counts what other processes hold only as far as the free
//!   figure the card was described with says; without one a HIP card answers none, as its
//!   runtime does.
//! - The memory the driver takes for a graph or for compiled code is unknown, and not counted.
//!
//! # Examples
//!
//! Buffers are counted and never filled, so reading one fails.
//!
//! ```
//! use cubecl_described::{CardReport, DescribedRuntime};
//! use cubecl_environment::future::block_on;
//! use cubecl_ir::devices::metal::MetalDeviceReport;
//! use cubecl_server::runtime::Runtime;
//!
//! let report = MetalDeviceReport {
//!     name: "Apple M5".into(),
//!     supports_apple7: true,
//!     supports_apple10: true,
//!     supports_metal4: true,
//!     unified_memory: true,
//!     max_buffer_bytes: 8 << 30,
//!     recommended_max_working_set_bytes: 11 << 30,
//!     max_shared_memory_bytes: 32 << 10,
//!     max_cube_dim: (1024, 1024, 1024),
//!     core_count: None,
//!     physical: None,
//! };
//! let device = DescribedRuntime::describe(CardReport::Metal { report }, None).unwrap();
//! let client = DescribedRuntime::client(&device);
//!
//! let buffer = client.empty(1 << 20);
//! block_on(client.sync()).expect("the card should hold the buffer");
//! # drop(buffer);
//! ```

mod card;
#[cfg(test)]
#[path = "../tests/fixtures/cards.rs"]
mod cards;
mod counter;
mod driver;
mod launch;
mod refusals;
mod registry;
mod runtime;
mod server;
mod storage;
mod stream;

pub use cubecl_ir::devices::card::CardReport;
pub use registry::DescribeError;
pub use runtime::DescribedRuntime;
