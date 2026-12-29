//! Memory read as the bytes it holds, and bytes read as memory.

use core::mem::MaybeUninit;

/// `memory` as the bytes it holds.
///
/// # Safety
///
/// Every byte of `memory` is initialized.
pub unsafe fn initialized(memory: &[MaybeUninit<u8>]) -> &[u8] {
    // SAFETY: `MaybeUninit<u8>` and `u8` share a layout, and the caller vouches for the bytes.
    unsafe { core::slice::from_raw_parts(memory.as_ptr().cast(), memory.len()) }
}

/// `memory` as the bytes it holds, for writing.
///
/// # Safety
///
/// Every byte of `memory` is initialized, and the caller writes only initialized bytes.
pub unsafe fn initialized_mut(memory: &mut [MaybeUninit<u8>]) -> &mut [u8] {
    // SAFETY: `MaybeUninit<u8>` and `u8` share a layout, and the caller vouches for the bytes.
    unsafe { core::slice::from_raw_parts_mut(memory.as_mut_ptr().cast(), memory.len()) }
}

/// `bytes` as memory, which is read only through a shared slice.
pub fn as_uninit(bytes: &[u8]) -> &[MaybeUninit<u8>] {
    // SAFETY: `MaybeUninit<u8>` and `u8` share a layout, and a shared slice writes nothing.
    unsafe { core::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len()) }
}
