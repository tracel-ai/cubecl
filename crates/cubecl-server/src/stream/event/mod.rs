mod backend;
mod backend_wrapper;
mod gc;
mod multi_stream;
mod resolved;
mod stream_wrapper;

pub use backend::EventStreamBackend;
pub use backend_wrapper::EventStreamBackendWrapper;
pub use gc::GcTask;
pub use multi_stream::MultiStream;
pub use resolved::ResolvedStreams;
pub use stream_wrapper::StreamWrapper;

use gc::GcThread;
use multi_stream::SharedBindingAnalysis;
