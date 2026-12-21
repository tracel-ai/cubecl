use crate::{
    AddressType, ElemType, FloatKind, IntKind, OpaqueType, SemanticType, Type, UIntKind,
    types::{LdMatrixForm, MatrixShape, StMatrixForm},
};
use alloc::collections::{BTreeMap, BTreeSet};
use cubecl_common::quant::scheme::{QuantValue, ScaleDtype};

use crate::EnumSetType;

pub use crate::EnumSet;

/// Features supported by a runtime
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq, Eq, Default, Hash)]
pub struct Features {
    /// Plane features supported by this runtime.
    pub plane: EnumSet<Plane>,
    /// Clustered launches and intra-cluster operations like cluster shared memory
    pub cube_cluster: bool,
    /// Enables changing the type of containers during kernel execution.
    pub memory_reinterpret: bool,
    /// Enables explicit alignment. If false, alignment still compiles, but isn't actually applied.
    pub alignment: bool,

    /// Type support
    pub types: Types,
    /// Matrix multiplication features
    pub matmul: MatmulFeatures,

    /// Whether `copy_async` is supported
    pub copy_async: bool,
    /// Whether a [`SyncScope::Device`](crate::dialect::synchronization::SyncScope::Device)
    /// synchronization is a release and an acquire at device scope, so that one cube's writes to
    /// storage are visible to another that synchronizes after it. Without it the same
    /// synchronization is a cube barrier and nothing more, which is all WebGPU's memory model
    /// promises, so a kernel whose cubes hand each other data must ask before it runs.
    pub device_memory_scope: bool,
    /// Tensor Memory Accelerator supported features
    pub tma: EnumSet<Tma>,
    /// Whether vectors can be read from / stored to addresses not aligned
    /// with the `vector_size`
    pub unaligned_io: bool,
    /// Whether the compiler addresses a binding of at most
    /// [`NarrowBindings::MAX_BYTES`](crate::settings::NarrowBindings::MAX_BYTES) with 32-bit byte
    /// offsets when a launch marks it in its
    /// [`NarrowBindings`](crate::settings::NarrowBindings). Only then do launches mark bindings.
    #[cfg_attr(feature = "serde", serde(default))]
    pub narrow_bindings: bool,
    /// Whether the device can import host memory, which a kernel then reads in place beside its
    /// device buffers. It does not say the device imports memory the host stores to meanwhile
    /// (`HostAtomicRange`): a wgpu device refuses that.
    #[cfg_attr(feature = "serde", serde(default))]
    pub host_memory_import: bool,
    /// Whether the device can import a read-only file-backed range (`HostFileRange`) directly via
    /// a clean read-only memory mapping without copying or dirtying host memory.
    #[cfg_attr(feature = "serde", serde(default))]
    pub file_memory_import: bool,
    /// Instructions the compiler lowers to a sequence of other instructions, where the device
    /// has none of its own. The instruction still works, but a caller choosing between ways to
    /// compute the same values can prefer one that does not reach for it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub emulated_instructions: EnumSet<EmulatedInstruction>,
}

/// An instruction a compiler may lower to a polyfill ([`Features::emulated_instructions`]).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, EnumSetType)]
pub enum EmulatedInstruction {
    /// `byte_permute`: four bytes picked out of two words by a selector, which CUDA's `prmt` and
    /// AMD's `v_perm_b32` run in one instruction, and other targets as shifts and masks.
    BytePermute,
}

/// Type support for a device
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq, Eq, Default, Hash)]
pub struct Types {
    /// Valid address types
    pub address: BTreeSet<AddressType>,
    /// Types supported by this runtime, and which usages they support.
    pub elem: BTreeMap<ElemType, EnumSet<TypeUsage>>,
    /// Complex-specific capability families supported by this runtime.
    pub complex: BTreeMap<ElemType, EnumSet<ComplexUsage>>,
    /// Semantic constructs supported by this runtime.
    pub semantic: BTreeSet<SemanticType>,
    /// Opaque types supported by this runtime.
    pub opaque: BTreeSet<OpaqueType>,
    /// Supported vector types for atomic ops on global memory, only specific vectorizations for
    /// specific types are supported here. Not all vector types are supported as scalars, i.e.
    /// Vulkan on Nvidia only supports vectorized `f16`, not scalar. Only use the exact
    /// vectorizations registered here.
    pub atomic: BTreeMap<Type, EnumSet<AtomicUsage>>,
    /// Supported types for atomic ops on shared memory. Devices serve the two address spaces
    /// separately: Metal and WGSL take float atomics on buffers only, and PTX's vector atomics
    /// address global memory only.
    pub shared_atomic: BTreeMap<Type, EnumSet<AtomicUsage>>,
    /// Types whose [`Conversion`](TypeUsage::Conversion) the compiler emulates in software, from
    /// their bits, rather than with an instruction of the device. A kernel that decodes such a
    /// type from its bits itself pays no more than the conversion would, and may move what the
    /// emulation spends into work it already does.
    pub emulated_conversion: BTreeSet<ElemType>,
    /// Types whose [`Arithmetic`](TypeUsage::Arithmetic) the device runs through a wider type,
    /// for example `f16` computed in `f32` on a CPU without native `f16` instructions. The type
    /// still works, but a caller that chooses a precision can prefer the wider type.
    pub emulated_arithmetic: BTreeSet<ElemType>,
}

const BASELINE_GPU_SCALAR_TYPES: [ElemType; 15] = [
    ElemType::Index,
    ElemType::UInt(UIntKind::U8),
    ElemType::UInt(UIntKind::U16),
    ElemType::UInt(UIntKind::U32),
    ElemType::UInt(UIntKind::U64),
    ElemType::Int(IntKind::I8),
    ElemType::Int(IntKind::I16),
    ElemType::Int(IntKind::I32),
    ElemType::Int(IntKind::I64),
    ElemType::Float(FloatKind::BF16),
    ElemType::Float(FloatKind::F16),
    ElemType::Float(FloatKind::F32),
    ElemType::Float(FloatKind::Flex32),
    ElemType::Float(FloatKind::F64),
    ElemType::Bool,
];

// Every target converts these, in software where it has no instruction for them: `ue8m0` is
// the block scale of MXFP4 and MXFP8, so a device without it refuses both formats.
const BASELINE_GPU_MINIFLOAT_TYPES: [FloatKind; 3] =
    [FloatKind::E4M3, FloatKind::E5M2, FloatKind::UE8M0];

const BASELINE_GPU_ATOMIC_TYPES: [ElemType; 5] = [
    ElemType::Int(IntKind::I32),
    ElemType::Int(IntKind::I64),
    ElemType::UInt(UIntKind::U32),
    ElemType::UInt(UIntKind::U64),
    ElemType::Float(FloatKind::F32),
];

impl Types {
    /// Baseline address, scalar, minifloat, and atomic type support shared by GPU backends
    /// (CUDA, HIP, Metal).
    ///
    /// # Guarantees
    ///
    /// Returns a [`Types`] containing `U32` and `U64` addresses, every [`TypeUsage`] on the
    /// baseline integer, float, index, and boolean scalars, `Conversion | Buffer` on `E4M3`,
    /// `E5M2`, and `UE8M0`, and global and shared atomics with every [`AtomicUsage`] on `I32` and
    /// `U32` and `Add | LoadStore | Exchange` on `I64`, `U64`, and `F32`.
    pub fn gpu_baseline() -> Self {
        let address = BTreeSet::from([AddressType::U32, AddressType::U64]);

        let elem = BASELINE_GPU_SCALAR_TYPES
            .into_iter()
            .map(|ty| (ty, TypeUsage::all()))
            .chain(BASELINE_GPU_MINIFLOAT_TYPES.into_iter().map(|kind| {
                (
                    ElemType::Float(kind),
                    TypeUsage::Conversion | TypeUsage::Buffer,
                )
            }))
            .collect();

        let atomic: BTreeMap<Type, EnumSet<AtomicUsage>> = BASELINE_GPU_ATOMIC_TYPES
            .into_iter()
            .map(|ty| (Type::atomic(ty), baseline_gpu_atomic_usage(ty)))
            .collect();

        Self {
            address,
            elem,
            shared_atomic: atomic.clone(),
            atomic,
            ..Self::default()
        }
    }
}

// Restricted to 32-bit integers because not every min/max/bitwise/CAS overload exists for
// 64-bit and float atomics across the C++ dialects (CUDA, HIP, Metal).
fn baseline_gpu_atomic_usage(ty: ElemType) -> EnumSet<AtomicUsage> {
    match ty {
        ElemType::Int(IntKind::I32) | ElemType::UInt(UIntKind::U32) => AtomicUsage::all(),
        _ => AtomicUsage::Add | AtomicUsage::LoadStore | AtomicUsage::Exchange,
    }
}

/// Matrix multiplication-related features
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq, Eq, Default, Hash)]
pub struct MatmulFeatures {
    /// The cmma feature enables cooperative matrix-multiply and accumulate operations.
    pub cmma: BTreeSet<MmaConfig>,
    /// Cube MMA is like cmma but at the cube level, rather than the plane level.
    /// Loading may be staged in shared memory by the driver on Vulkan - check
    /// [`cube_mma_reserved_shared_memory`](crate::HardwareProperties::cube_mma_reserved_shared_memory)
    /// to take this into account when generating a matmul config.
    pub cube_mma: BTreeSet<CubeMmaConfig>,
    /// Cube MMA reads `A` and `B` from memory as it multiplies, so `execute` passes it views of
    /// them instead of loading them first.
    pub cube_mma_in_place: bool,
    /// The manual MMA feature enables cooperative matrix-multiply with manually managed data
    /// movement
    pub mma: BTreeSet<MmaConfig>,
    /// Scaled MMA allows combining matrix multiplication with unscaling quantized values into a single
    /// instruction. Scales must fit a specific layout and block size.
    pub scaled_mma: BTreeSet<ScaledMmaConfig>,
    /// Quantized MMA multiplies operands as their quantization scheme stores them, codes under
    /// block scales, and sums each block's product into `f32` under its two scales. A device
    /// lowers it to a block-scaled instruction where it has one, and otherwise to its plain MMA
    /// over the codes, one block at a time.
    pub quantized_mma: BTreeSet<QuantizedMmaConfig>,
    /// Plane group MMA (Hopper's `wgmma.mma_async`): four planes multiply a tile of `B`, and
    /// optionally `A`, read straight from shared memory through matrix descriptors, and
    /// accumulate asynchronously in registers.
    pub wgmma: BTreeSet<WgmmaConfig>,
    /// Types supported for ldmatrix, if any
    pub ldmatrix: BTreeSet<ElemType>,
    /// Types supported by stmatrix, if any
    pub stmatrix: BTreeSet<ElemType>,
    /// Forms of ldmatrix the device executes, if any
    pub ldmatrix_forms: BTreeSet<LdMatrixForm>,
    /// Forms of stmatrix the device executes, if any
    pub stmatrix_forms: BTreeSet<StMatrixForm>,
    /// Whether tensor addressing is supported for CMMA load/store
    pub cmma_tensor_addressing: bool,
    /// Whether CMMA accumulator fragments of different element types share one register layout
    /// so `cmma::cast` casts in place, or occupy distinct layouts and must bounce through shared
    /// memory.
    #[cfg_attr(feature = "serde", serde(default))]
    pub cmma_accumulator_cast: CmmaAccumulatorCast,
}

/// How `cmma::cast` converts a cooperative-matrix accumulator fragment between distinct element
/// types ([`MatmulFeatures::cmma_accumulator_cast`]).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CmmaAccumulatorCast {
    /// Accumulator fragments of different element types at the same `(m, n)` share one per-lane
    /// register layout, so casting runs in place in registers.
    #[default]
    InPlace,
    /// Accumulator fragments of different element types occupy distinct per-lane register layouts,
    /// so cross-type casts must bounce through shared memory.
    DistinctLayouts,
}

/// Operations allowed for this type. CMMA is defined separately.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, EnumSetType)]
pub enum TypeUsage {
    /// Conversion to/from the type. All types should support this.
    Conversion,
    /// All math/logic instructions except dot product
    Arithmetic,
    /// Dot product, mainly for BF16 on Intel
    DotProduct,
    /// Whether this type can be stored in a buffer
    Buffer,
}

/// Complex capability families allowed for a complex element type.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, EnumSetType)]
pub enum ComplexUsage {
    /// Arithmetic, negation, conjugation, and real/imaginary extraction.
    Core,
    /// Equality and inequality comparisons.
    Compare,
    /// Higher-level complex math functions.
    Math,
}

impl TypeUsage {
    pub fn all() -> EnumSet<Self> {
        EnumSet::all()
    }

    pub fn no_store() -> EnumSet<Self> {
        TypeUsage::Conversion | TypeUsage::Arithmetic
    }

    pub fn maybe_store(storable: bool) -> EnumSet<Self> {
        if storable {
            EnumSet::all()
        } else {
            Self::no_store()
        }
    }
}

/// Atomic operations allowed for this type.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, EnumSetType)]
pub enum AtomicUsage {
    /// Atomic loads and stores
    LoadStore,
    /// Atomic exchange
    Exchange,
    /// Atomic add/sub
    Add,
    /// Atomic min/max
    MinMax,
    /// Atomic bitwise and/or/xor
    Bitwise,
    /// Atomic compare-and-exchange
    CompareExchange,
}

impl AtomicUsage {
    pub fn all() -> EnumSet<Self> {
        EnumSet::all()
    }
}

/// Supported plane features
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, EnumSetType)]
pub enum Plane {
    /// Basic plane-wide operations
    Ops,
    /// Plane-wide sync
    Sync,
    /// Allows using plane operations with divergent control flow.
    NonUniformControlFlow,
}

/// Shape and element types of a valid MMA configuration
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MmaConfig {
    /// Element of the A matrix
    pub a_type: ElemType,
    /// Element of the B matrix
    pub b_type: ElemType,
    /// Element of the C/D matrices
    pub cd_type: ElemType,
    /// The size of the matrix on the `m` dimension
    pub m: u32,
    /// The size of the matrix on the `n` dimension
    pub n: u32,
    /// The size of the matrix on the `k` dimension
    pub k: u32,
}

/// Shape and element types of a valid flexible MMA configuration
/// Only Vulkan for now, but this should also be usable for wgmma/xmma on datacenter CUDA.
/// Actual matrix size must be multiple of `granularity` and `<= max`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CubeMmaConfig {
    /// Element of the A matrix
    pub a_type: ElemType,
    /// Element of the B matrix
    pub b_type: ElemType,
    /// Element of the C/D matrices
    pub cd_type: ElemType,
    /// The granularity of the matrix on the `m` dimension
    pub m_granularity: u32,
    /// The maximum value for `m`
    pub m_max: u32,
    /// The size of the matrix on the `n` dimension
    pub n_granularity: u32,
    /// The maximum value for `n`
    pub n_max: u32,
    /// The size of the matrix on the `k` dimension
    pub k_granularity: u32,
    /// The maximum value for `k`
    pub k_max: u32,
    /// The number of units that must be in the cube for this configuration to be valid.
    /// `None` means it's always valid (but might still have an optimal value).
    pub units_per_block: Option<u32>,
}

/// Shape and element types of a valid plane group MMA configuration.
/// `m` and `k` are fixed by the element types, and `n` may be any multiple of `n_granularity` up
/// to `n_max`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WgmmaConfig {
    /// The element types
    pub elems: WgmmaElems,
    /// The size of the matrix on the `m` dimension
    pub m: u32,
    /// The granularity of the matrix on the `n` dimension
    pub n_granularity: u32,
    /// The maximum value for `n`
    pub n_max: u32,
    /// The size of the matrix on the `k` dimension
    pub k: u32,
}

impl WgmmaConfig {
    /// Whether `n` is a valid size for this configuration.
    pub fn supports_n(&self, n: u32) -> bool {
        n > 0 && n.is_multiple_of(self.n_granularity) && n <= self.n_max
    }

    /// Whether this configuration multiplies `elems.a` by `elems.b` into `elems.cd` with
    /// `shape`.
    pub fn matches(&self, elems: WgmmaElems, shape: MatrixShape) -> bool {
        self.elems == elems
            && self.m as usize == shape.m
            && self.k as usize == shape.k
            && u32::try_from(shape.n).is_ok_and(|n| self.supports_n(n))
    }
}

/// The element types of a plane group MMA.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WgmmaElems {
    /// Element of the A matrix
    pub a: ElemType,
    /// Element of the B matrix
    pub b: ElemType,
    /// Element of the C/D matrices
    pub cd: ElemType,
}

/// Shape and element types of a valid block-scaled MMA configuration
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ScaledMmaConfig {
    /// Element of the A matrix
    pub a_type: ElemType,
    /// Element of the B matrix
    pub b_type: ElemType,
    /// Element of the C/D matrices
    pub cd_type: ElemType,
    /// Element of the blocks scales
    pub scales_type: ElemType,
    /// The size of the matrix on the `m` dimension
    pub m: u32,
    /// The size of the matrix on the `n` dimension
    pub n: u32,
    /// The size of the matrix on the `k` dimension
    pub k: u32,
    /// Number of scales per tile row/col.
    /// A scale factor of 2 means `m x 2` scales for A and `2 x n` for B (in CUDA)
    /// Scales blocks must be organized along the natural `vector_layout` of the operation
    pub scales_factor: u32,
}

/// A quantized MMA a device lowers: an `m × n × k` tile of `a` codes by `b` codes, both under
/// block scales of `scales`, one every `block_k` values of `k`, summing in `f32`.
///
/// The tile lies within one block: `block_k` is a multiple of `k`, so a block longer than the
/// tile is several tiles under the same scales. A per-tensor scale above the block ones is the
/// caller's to apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QuantizedMmaConfig {
    /// The codes of the A matrix.
    pub a: QuantValue,
    /// The codes of the B matrix.
    pub b: QuantValue,
    /// The type both operands' block scales are stored in.
    pub scales: ScaleDtype,
    /// Values of `k` one scale covers.
    pub block_k: u32,
    /// The size of the tile on the `m` dimension.
    pub m: u32,
    /// The size of the tile on the `n` dimension.
    pub n: u32,
    /// The size of the tile on the `k` dimension.
    pub k: u32,
}

/// Atomic features that may be supported by a ``Runtime``.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, EnumSetType)]
pub enum Tma {
    /// Base feature set for tensor memory accelerator features. Includes tiling and im2col
    Base,
    /// im2colWide encoding for tensor map.
    Im2colWide,
    /// Different atomicities for 128-byte swizzle, i.e. 128-byte with 32-byte atomicity.
    SwizzleAtomicity,
}

impl Features {
    /// Whether converting `ty` is emulated in software ([`Types::emulated_conversion`]).
    pub fn conversion_is_emulated(&self, ty: ElemType) -> bool {
        self.types.emulated_conversion.contains(&ty)
    }

    /// Whether the compiler lowers `instruction` to a polyfill
    /// ([`Features::emulated_instructions`]).
    #[must_use]
    pub fn instruction_is_emulated(&self, instruction: EmulatedInstruction) -> bool {
        self.emulated_instructions.contains(instruction)
    }

    /// Whether arithmetic on `ty` is emulated through a wider type
    /// ([`Types::emulated_arithmetic`]).
    #[must_use]
    pub fn arithmetic_is_emulated(&self, ty: ElemType) -> bool {
        self.types.emulated_arithmetic.contains(&ty)
    }

    /// Get the usages for a type
    pub fn type_usage(&self, ty: ElemType) -> EnumSet<TypeUsage> {
        self.types
            .elem
            .get(&ty)
            .cloned()
            .unwrap_or_else(EnumSet::empty)
    }

    /// Get the complex capability families for a type.
    pub fn complex_usage(&self, ty: ElemType) -> EnumSet<ComplexUsage> {
        self.types
            .complex
            .get(&ty)
            .cloned()
            .unwrap_or_else(EnumSet::empty)
    }

    /// Whether a complex type supports the requested capability family.
    pub fn supports_complex_usage(&self, ty: ElemType, usage: ComplexUsage) -> bool {
        self.complex_usage(ty).contains(usage)
    }

    /// Get the usages for an atomic type on global memory
    pub fn atomic_type_usage(&self, ty: Type) -> EnumSet<AtomicUsage> {
        self.types
            .atomic
            .get(&ty)
            .cloned()
            .unwrap_or_else(EnumSet::empty)
    }

    /// Get the usages for an atomic type on shared memory
    pub fn shared_atomic_type_usage(&self, ty: Type) -> EnumSet<AtomicUsage> {
        self.types
            .shared_atomic
            .get(&ty)
            .cloned()
            .unwrap_or_else(EnumSet::empty)
    }

    /// Whether the type is supported in any way
    pub fn supports_type(&self, ty: impl Into<Type>) -> bool {
        match ty.into() {
            Type::Semantic(semantic_type) => self.types.semantic.contains(&semantic_type),
            Type::Opaque(opaque_type) => self.types.opaque.contains(&opaque_type),
            ty => self.types.elem.contains_key(&ty.elem_type()),
        }
    }

    /// Whether the address type is supported in any way
    pub fn supports_address(&self, ty: impl Into<AddressType>) -> bool {
        self.types.address.contains(&ty.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_baseline_includes_32_and_64_bit_addresses() {
        let types = Types::gpu_baseline();
        assert_eq!(
            types.address,
            BTreeSet::from([AddressType::U32, AddressType::U64])
        );
    }

    #[test]
    fn gpu_baseline_enables_all_usages_for_baseline_scalars() {
        let types = Types::gpu_baseline();
        for ty in BASELINE_GPU_SCALAR_TYPES {
            assert_eq!(types.elem.get(&ty), Some(&TypeUsage::all()), "{ty:?}");
        }
    }

    #[test]
    fn gpu_baseline_enables_conversion_and_buffer_for_minifloats_and_block_scales() {
        let types = Types::gpu_baseline();
        let expected = TypeUsage::Conversion | TypeUsage::Buffer;
        for kind in BASELINE_GPU_MINIFLOAT_TYPES {
            assert_eq!(
                types.elem.get(&ElemType::Float(kind)),
                Some(&expected),
                "{kind:?}"
            );
        }
        for scale in [
            ScaleDtype::F32,
            ScaleDtype::F16,
            ScaleDtype::BF16,
            ScaleDtype::UE8M0,
            ScaleDtype::UE4M3,
        ] {
            let usage = types
                .elem
                .get(&ElemType::from_scale_dtype(scale))
                .copied()
                .unwrap_or_else(EnumSet::empty);
            assert!(
                usage.is_superset(expected),
                "{scale:?} scales are not usable: {usage:?}"
            );
        }
    }

    #[test]
    fn gpu_baseline_registers_full_32_bit_and_reduced_64_bit_or_f32_atomics() {
        let types = Types::gpu_baseline();
        let reduced = AtomicUsage::Add | AtomicUsage::LoadStore | AtomicUsage::Exchange;
        for (ty, expected) in [
            (ElemType::Int(IntKind::I32), AtomicUsage::all()),
            (ElemType::UInt(UIntKind::U32), AtomicUsage::all()),
            (ElemType::Int(IntKind::I64), reduced),
            (ElemType::UInt(UIntKind::U64), reduced),
            (ElemType::Float(FloatKind::F32), reduced),
        ] {
            let atomic = Type::atomic(ty);
            assert_eq!(types.atomic.get(&atomic), Some(&expected), "{ty:?}");
            assert_eq!(types.shared_atomic.get(&atomic), Some(&expected), "{ty:?}");
        }
    }
}
