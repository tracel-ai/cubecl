/// Which of a runtime's backends compiles a device's kernels, since they do not lower the same
/// features.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codegen {
    /// Source handed to the vendor's C++ compiler.
    Cpp,
    /// Lowered through LLVM.
    Llvm,
}
