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
/// - Implementors overriding [`Self::codec_passes`] pass `fast_f16 = true` only when the target
///   supports native `f16` arithmetic, comparisons, and selects while preserving `f16` subnormals.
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
