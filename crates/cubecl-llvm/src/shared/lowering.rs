//! Target-specific lowering.

use pliron::builtin::ops::ModuleOp;

use crate::{
    prelude::{EntryArgLayout, FuncOp, OpPass, Passes},
    shared::native_decode::add_codec_passes,
};

/// Target passes and kernel argument layout.
///
/// # Assumptions
///
/// - When an implementor overriding [`Self::codec_passes`] passes `fast_f16 = true`, the target
///   supports native `f16` arithmetic, comparisons, selects, and `u16`/`u32`↔`f16`, `u32`↔`f32`,
///   and `u16`↔`bf16` bitcasts, preserves `f16` subnormals across arithmetic and widening to
///   wider floats (`f32`, `f64`, `tf32`), and quiets `f16` signaling NaNs on `f16 -> f32`
///   widening when quiet `bf16` NaNs are required.
pub trait TargetLowering {
    /// Runs before shared optimizations.
    fn prologue(&self, passes: &mut OpPass<FuncOp, Passes>);

    /// Adds the preferred PRE method, which is target specific
    fn pre(&self, passes: &mut OpPass<ModuleOp, Passes>);

    /// Runs after shared optimizations and polyfill expansion.
    fn epilogue(&self, passes: &mut OpPass<FuncOp, Passes>) {
        let _ = passes;
    }

    /// Kernel argument layout.
    fn arg_layout(&self) -> Box<dyn EntryArgLayout>;

    /// Adds the target's minifloat cast-lowering passes to `passes`.
    ///
    /// Defaults to software lowering through `f32` with no native minifloat conversions.
    fn codec_passes(&self, passes: &mut OpPass<FuncOp, Passes>) {
        add_codec_passes(&[], false, passes);
    }
}
