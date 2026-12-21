mod access_policy;
mod aligned;
mod base;
mod copier;
#[cfg(feature = "std")]
mod file;
#[cfg(feature = "std")]
mod file_reads;
mod heap_memory;
#[cfg(feature = "std")]
mod held_file;
mod initialized;
mod memory_facts;
mod memory_provider;
mod native;
#[cfg(feature = "std")]
mod opened_file;
mod reader;
mod shared;
#[cfg(feature = "shared-bytes")]
mod shared_bytes;
#[cfg(all(test, feature = "std"))]
mod unreadable;
mod writer;

pub use access_policy::{AccessError, AccessPolicy};
pub use base::{AllocationProperty, Bytes, SplitError, SplitPolicy, ViewError};
#[cfg(feature = "std")]
pub use file_reads::FileReads;
pub use memory_facts::{AllocationError, MemoryFacts};
pub use memory_provider::MemoryProvider;
#[cfg(feature = "std")]
pub use opened_file::OpenedFile;
pub use reader::Reader;
pub use writer::Writer;

use initialized::{as_uninit, initialized, initialized_mut};
