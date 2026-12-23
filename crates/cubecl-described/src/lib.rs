//! Devices described from a card's report, on a machine that need not hold the card.
//!
//! [`DescribedRuntime`] describes a CUDA, HIP or Metal [`CardReport`] as a device. The
//! host's code runs as it would for the card, and no kernel is compiled or run.
//!
//! It refuses reads, checks, buffer syncs, resources, profiles, captures, collectives, and
//! what the card's limits forbid.
//!
//! It differs from the card:
//!
//! - A compile failure is never found, so passing here does not prove the card accepts it.
//! - Refusals surface at the stream's next sync.
//! - Memory figures are estimates: a driver reserves nothing here, and a real peak can be
//!   higher.
//!
//! [`DescribedServer`] and [`CountingStorage`] are public only as the runtime's associated types.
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
//! let device = DescribedRuntime::describe(CardReport::Metal { report }).unwrap();
//! let client = DescribedRuntime::client(&device);
//!
//! let buffer = client.empty(1 << 20);
//! block_on(client.sync()).expect("the card should hold the buffer");
//! # drop(buffer);
//! ```

mod card;
mod registry;
mod relocator;
mod runtime;
mod server;
mod storage;
mod stream;

pub use cubecl_ir::devices::card::CardReport;
pub use registry::DescribeError;
pub use runtime::DescribedRuntime;
pub use server::DescribedServer;
pub use storage::CountingStorage;
