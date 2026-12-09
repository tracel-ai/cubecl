mod aligner;
mod backend;
mod collector;
mod event_stream;
mod multi_stream;
mod resolved;

#[cfg(test)]
mod test_backend;

pub use backend::EventStreamBackend;
pub use multi_stream::MultiStream;
pub use resolved::ResolvedStreams;

use aligner::Aligner;
use collector::GarbageCollector;
use event_stream::EventStreamCreator;
