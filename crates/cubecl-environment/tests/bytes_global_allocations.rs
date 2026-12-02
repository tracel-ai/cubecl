//! `Bytes` over memory from the global allocator or a `BufferAllocator` keeps its controller
//! inline: a buffer from a `BufferAllocator` takes nothing from the global allocator, and a native
//! buffer takes only its memory.
//!
//! A test binary of its own, since it replaces the global allocator.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

use cubecl_environment::bytes::{Bytes, FromGlobalAlloc};

/// Counts the global allocations of the current thread, so tests on other threads don't count.
struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Forwards to `System`.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        // SAFETY: The caller's guarantees.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The caller's guarantees.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// An arena outside the global allocator.
static ARENA: FromGlobalAlloc<System> = FromGlobalAlloc(System);

/// The global allocations `f` makes on this thread.
fn global_allocations(f: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    f();
    ALLOCATIONS.with(Cell::get) - before
}

#[test]
fn allocator_bytes_take_nothing_from_the_global_allocator() {
    let allocations = global_allocations(|| {
        let mut bytes = Bytes::with_capacity_in(&ARENA, 16, 8).unwrap();
        bytes.extend_from_byte_slice(&[1; 64]);
        let copy = Bytes::from_slice_in(&ARENA, &bytes, 8).unwrap();
        let clone = copy.clone();
        let like = clone.with_capacity_like(32, 8).unwrap();
        assert_eq!(&clone[..], &[1; 64]);
        assert_eq!(like.capacity(), 32);
    });
    assert_eq!(allocations, 0);
}

#[test]
fn native_bytes_take_only_their_memory() {
    let allocations = global_allocations(|| {
        let bytes = Bytes::with_capacity(64, 8).unwrap();
        assert_eq!(bytes.capacity(), 64);
    });
    assert_eq!(allocations, 1);
}
