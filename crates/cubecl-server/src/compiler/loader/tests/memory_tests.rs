//! The loader's thread count against the host's real memory, read from `/proc/meminfo`.

use super::*;

/// A compiler whose compiles need more memory than any host has compiles a
/// queue on one thread, and still compiles all of it.
#[test]
#[serial_test::serial(records)]
fn a_compile_larger_than_free_memory_runs_alone() {
    let mut loader = loader(4);
    loader.target.compiler.slow = true;
    loader.target.compiler.compile_host_bytes = Some(core::num::NonZeroU64::MAX);
    let logger = ServerLogger::default();
    for number in 0..3 {
        loader.enqueue(Box::new(Numbered(number)), ());
    }

    loader.load(&Numbered(3), &id(3), &logger).unwrap();

    let threads = loader.target.compiler.threads.lock().unwrap().len();
    assert_eq!(threads, 1);
    assert_eq!(loader.target.compiler.lowered(), 4);
}
