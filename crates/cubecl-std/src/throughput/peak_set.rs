use alloc::vec::Vec;
use cubecl_core::ir::{ElemType, FloatKind, IntKind, features::Features};
use cubecl_runtime::{
    client::Client,
    throughput::{
        CmmaDims, ComputeCmmaConfig, MemoryAccess, MemorySpec, ThroughputKey, ThroughputMode,
    },
};

use crate::throughput::{Arithmetic, cache_read, memory_probe};

/// The windows re-reads are measured at below the last-level cache, one a level of cache: each
/// serves every working set from itself up to the next, the smallest also every working set
/// below it.
const CACHE_LEVELS_BYTES: [u64; 5] = [32 << 10, 128 << 10, 1 << 20, 4 << 20, 16 << 20];

/// The tile a matrix instruction's rate is measured at where the device has it: a rate in
/// operations a second is the instruction unit's, whichever tile issues it.
const MATRIX_PEAK_TILE: CmmaDims = CmmaDims {
    m: 16,
    n: 16,
    k: 16,
};

const F32: ElemType = ElemType::Float(FloatKind::F32);
const I32: ElemType = ElemType::Int(IntKind::I32);

/// The peaks a device is measured at: the keys [`measure_device_peaks`] probes, and the key of
/// that set an estimate's key reads instead of its own.
///
/// An estimate asks for a memory rate at its problem's footprint, a re-read rate at its
/// window, plain arithmetic in its type and a matrix instruction at its tile. Past the latency
/// every working set reads at one plateau, each level of cache serves a range of windows, and an
/// instruction unit runs at one rate whatever the tile, so the set holds one key for each. What
/// changes the rate stays in the key: the type plain arithmetic runs in, and the input and
/// accumulator of a matrix instruction.
///
/// # Assumptions
///
/// - The features, the largest allocation and the last-level cache are those of the device the
///   peaks are read on.
///
/// # Guarantees
///
/// - Every key [`measured_key`](Self::measured_key) returns is one [`keys`](Self::keys) yields,
///   or one the device's features decline without a probe.
/// - [`measured_key`](Self::measured_key) returns a key [`keys`](Self::keys) yields unchanged.
/// - The key [`measured_key`](Self::measured_key) returns runs at least as fast as the one it is
///   given: a window reads the level of cache at or below it, a type the set measures no
///   arithmetic in reads the type a kernel computes it in, and a tile reads its instruction's
///   rate.
///
/// [`measure_device_peaks`]: crate::throughput::measure_device_peaks
#[derive(Debug, Clone, PartialEq)]
pub struct DevicePeakSet {
    /// The largest allocation, which caps the working set a memory plateau is probed at.
    max_page_bytes: u64,
    /// The windows re-reads are measured at: Ordered Usage, ascending, never empty.
    cache_levels: Vec<u64>,
    /// The smallest window past every level of cache, which reads the read plateau.
    past_cache_bytes: u64,
    /// The types plain arithmetic is measured in: Arrival Usage, in the features' order, and
    /// Membership Usage.
    arithmetic: Vec<ElemType>,
    /// The instruction each input and accumulator type's matrix rate is measured at: Arrival
    /// Usage, in the features' order, and Keyed Usage by both types.
    matrix: Vec<(ElemType, ComputeCmmaConfig)>,
}

impl DevicePeakSet {
    /// The set of a device with `features` that allocates at most `max_page_bytes` at once and
    /// whose last-level cache holds `last_level_cache_bytes`, where the device reports it.
    pub fn new(
        features: &Features,
        max_page_bytes: u64,
        last_level_cache_bytes: Option<u64>,
    ) -> Self {
        let (cache_levels, past_cache_bytes) = cache_windows(last_level_cache_bytes);
        let arithmetic = features
            .types
            .elem
            .keys()
            .copied()
            .filter(|dtype| measured_in(features, *dtype))
            .collect();
        let mut matrix: Vec<(ElemType, ComputeCmmaConfig)> = Vec::new();
        for (a_type, cd_type, _) in symmetric_matrix_entries(features) {
            let canonical = ComputeCmmaConfig::canonical_input(a_type);
            let listed = matrix.iter().any(|(dtype, measured)| {
                matches_matrix_pair(*dtype, measured.accumulator_type, canonical, cd_type)
            });
            if !listed {
                matrix.push(matrix_entry(features, canonical, cd_type));
            }
        }
        Self {
            max_page_bytes,
            cache_levels,
            past_cache_bytes,
            arithmetic,
            matrix,
        }
    }

    /// The set of `client`'s device, from its features, its largest allocation and its
    /// last-level cache.
    pub fn of(client: &Client) -> Self {
        let properties = client.properties();
        Self::new(
            &properties.features,
            properties.memory.max_page_size,
            properties
                .hardware
                .last_level_cache_size
                .map(|bytes| bytes as u64),
        )
    }

    /// Every key the set measures: the three memory plateaus, the re-reads at each cache
    /// level, shared-memory reads, a launch, plain arithmetic in each type it measures, packed dot
    /// products where it measures `i32`, which they sum in, and the matrix instruction of each
    /// input and accumulator type.
    pub fn keys(&self) -> impl Iterator<Item = ThroughputKey> + '_ {
        let memory = [MemoryAccess::Copy, MemoryAccess::Read, MemoryAccess::Write]
            .map(|access| self.plateau(access));
        let cache = self
            .cache_levels
            .iter()
            .map(|bytes| ThroughputMode::CacheRead { bytes: *bytes });
        let arithmetic = self
            .arithmetic
            .iter()
            .map(|dtype| ThroughputMode::ComputeDirect { dtype: *dtype });
        let packed_dot = self
            .arithmetic
            .contains(&I32)
            .then_some(ThroughputMode::ComputePackedDot);
        let matrix = self
            .matrix
            .iter()
            .map(|(dtype, config)| ThroughputMode::ComputeCmma {
                dtype: *dtype,
                config: *config,
            });

        memory
            .into_iter()
            .chain(cache)
            .chain([ThroughputMode::SharedRead, ThroughputMode::Launch])
            .chain(arithmetic)
            .chain(packed_dot)
            .chain(matrix)
            .map(|mode| ThroughputKey { mode })
    }

    /// The key of the set an estimate's `key` reads: a memory rate at its direction's plateau,
    /// a re-read at the cache level its window falls in, plain arithmetic in the type a kernel
    /// computes its type in, and a matrix instruction at the tile its input and accumulator are
    /// measured at.
    pub fn measured_key(&self, key: ThroughputKey) -> ThroughputKey {
        let mode = match key.mode {
            ThroughputMode::Memory(spec) => self.plateau(spec.access),
            ThroughputMode::CacheRead { bytes } => self.cache_level(bytes),
            ThroughputMode::ComputeDirect { dtype } => self.arithmetic_mode(dtype),
            ThroughputMode::ComputeCmma { dtype, config } => self.matrix_mode(dtype, config),
            ThroughputMode::ComputePackedDot
            | ThroughputMode::Launch
            | ThroughputMode::SharedRead => key.mode,
        };
        ThroughputKey { mode }
    }
}

impl DevicePeakSet {
    /// `access` at the largest working set the device allocates, up to the default one.
    fn plateau(&self, access: MemoryAccess) -> ThroughputMode {
        let bytes = memory_probe::working_set_cap(self.max_page_bytes, access);
        ThroughputMode::Memory(MemorySpec::new(access, bytes))
    }

    /// The level of cache that serves a window of `bytes`, or the read plateau past them all.
    fn cache_level(&self, bytes: u64) -> ThroughputMode {
        if bytes >= self.past_cache_bytes {
            return self.plateau(MemoryAccess::Read);
        }
        let level = self
            .cache_levels
            .iter()
            .copied()
            .rfind(|level| *level <= bytes)
            .unwrap_or(self.cache_levels[0]);
        ThroughputMode::CacheRead { bytes: level }
    }

    /// Plain arithmetic in `dtype` where the set measures it, else in the type a kernel
    /// computes `dtype` in.
    fn arithmetic_mode(&self, dtype: ElemType) -> ThroughputMode {
        let measured = if self.arithmetic.contains(&dtype) {
            dtype
        } else {
            computed_as(dtype)
        };
        ThroughputMode::ComputeDirect { dtype: measured }
    }

    /// The instruction the set measures `dtype` into `config`'s accumulator at; `config` as
    /// asked where it measures none, a pair the device has no matrix instruction for, which it
    /// then declines.
    fn matrix_mode(&self, dtype: ElemType, config: ComputeCmmaConfig) -> ThroughputMode {
        let canonical = ComputeCmmaConfig::canonical_input(dtype);
        let measured = self.matrix.iter().find(|(listed, measured)| {
            matches_matrix_pair(
                *listed,
                measured.accumulator_type,
                canonical,
                config.accumulator_type,
            )
        });
        match measured {
            Some((listed, measured)) => ThroughputMode::ComputeCmma {
                dtype: *listed,
                config: *measured,
            },
            None => ThroughputMode::ComputeCmma { dtype, config },
        }
    }
}

/// The windows re-reads are measured at, ascending, and the smallest window past them all, on a
/// device whose last-level cache holds `last_level_cache_bytes`.
///
/// The last level is the largest power of two the cache holds, and a window of twice the cache
/// reads from memory. A device that reports no cache, or one smaller than the smallest level,
/// keeps the fixed levels up to the largest window a re-read is probed at, so a window between
/// two levels reads at the rate of the smaller one.
fn cache_windows(last_level_cache_bytes: Option<u64>) -> (Vec<u64>, u64) {
    let Some(cache_bytes) = last_level_cache_bytes.filter(|bytes| *bytes >= CACHE_LEVELS_BYTES[0])
    else {
        return (CACHE_LEVELS_BYTES.to_vec(), cache_read::MAX_WINDOW_BYTES);
    };
    let last_level = 1u64 << cache_bytes.ilog2();
    let mut levels: Vec<u64> = CACHE_LEVELS_BYTES
        .into_iter()
        .filter(|level| *level < last_level)
        .collect();
    levels.push(last_level);
    (levels, 2 * cache_bytes)
}

/// Whether the set measures plain arithmetic in `dtype` on a device with `features`: every
/// float the device computes in but `Flex32`, which computes as `f32`, and `i32`, which every
/// integer reads.
fn measured_in(features: &Features, dtype: ElemType) -> bool {
    let measured_type =
        matches!(dtype, ElemType::Float(kind) if kind != FloatKind::Flex32) || dtype == I32;
    measured_type && Arithmetic::computed_in(features, dtype)
}

/// The type a kernel computes `dtype` in where the set measures no arithmetic in it: `f32` for
/// a float, `i32` for an integer, an index or a boolean.
fn computed_as(dtype: ElemType) -> ElemType {
    match dtype {
        ElemType::Float(_) | ElemType::Complex(_) => F32,
        ElemType::Int(_) | ElemType::UInt(_) | ElemType::Index | ElemType::Bool => I32,
    }
}

/// Whether `(dtype, accumulator)` shares the canonical input and accumulator pair
/// `(canonical, expected_acc)`.
fn matches_matrix_pair(
    dtype: ElemType,
    accumulator: ElemType,
    canonical: ElemType,
    expected_acc: ElemType,
) -> bool {
    ComputeCmmaConfig::canonical_input(dtype) == canonical && accumulator == expected_acc
}

/// Every symmetric (`a_type == b_type`), probeable matrix entry across cooperative, manual plane,
/// and block-scaled matrix families, in family preference order.
fn symmetric_matrix_entries(
    features: &Features,
) -> impl Iterator<Item = (ElemType, ElemType, CmmaDims)> + '_ {
    let unscaled = features
        .matmul
        .cmma
        .iter()
        .chain(features.matmul.mma.iter())
        .map(|it| (it.a_type, it.b_type, it.cd_type, CmmaDims::from(it)));
    let scaled = features
        .matmul
        .scaled_mma
        .iter()
        .map(|it| (it.a_type, it.b_type, it.cd_type, CmmaDims::from(it)));
    unscaled
        .chain(scaled)
        .filter(|&(a_type, b_type, _, _)| {
            a_type == b_type && a_type != ElemType::Float(FloatKind::E2M1)
        })
        .map(|(a_type, _, cd_type, dims)| (a_type, cd_type, dims))
}

/// The instruction the matrix rate of `(canonical, accumulator_type)` is measured at, on a device
/// with `features`: at [`MATRIX_PEAK_TILE`] where the device has it, else at the largest tile it
/// has (an earlier family winning ties).
fn matrix_entry(
    features: &Features,
    canonical: ElemType,
    accumulator_type: ElemType,
) -> (ElemType, ComputeCmmaConfig) {
    let tiles = symmetric_matrix_entries(features)
        .filter(|(a_type, cd_type, _)| {
            matches_matrix_pair(*a_type, *cd_type, canonical, accumulator_type)
        })
        .map(|(_, _, dims)| dims);
    let cmma_dims = peak_tile(tiles).expect("a listed matrix instruction should have a tile");
    (
        canonical,
        ComputeCmmaConfig {
            accumulator_type,
            cmma_dims,
        },
    )
}

/// The first tile at [`MATRIX_PEAK_TILE`] where `tiles` hold one, else the one of most
/// multiply-adds (keeping the earlier entry on ties).
fn peak_tile(tiles: impl Iterator<Item = CmmaDims>) -> Option<CmmaDims> {
    let mut best: Option<CmmaDims> = None;
    for dims in tiles {
        if dims == MATRIX_PEAK_TILE {
            return Some(dims);
        }
        best = Some(match best {
            Some(best_dims) if best_dims.num_elems() >= dims.num_elems() => best_dims,
            _ => dims,
        });
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::throughput::declined;
    use cubecl_core::ir::{
        UIntKind,
        features::{MmaConfig, ScaledMmaConfig, TypeUsage},
    };

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const BF16: ElemType = ElemType::Float(FloatKind::BF16);
    const FLEX32: ElemType = ElemType::Float(FloatKind::Flex32);
    const E2M1X2: ElemType = ElemType::Float(FloatKind::E2M1x2);
    const I8: ElemType = ElemType::Int(IntKind::I8);
    const U8: ElemType = ElemType::UInt(UIntKind::U8);
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    const KIB: u64 = 1 << 10;
    const PACKED_DOT: ThroughputKey = ThroughputKey {
        mode: ThroughputMode::ComputePackedDot,
    };

    fn tile(m: usize, n: usize, k: usize) -> CmmaDims {
        CmmaDims { m, n, k }
    }

    fn with_cmma(features: &mut Features, a: ElemType, cd: ElemType, dims: CmmaDims) {
        features.matmul.cmma.insert(MmaConfig {
            a_type: a,
            b_type: a,
            cd_type: cd,
            m: dims.m as u32,
            n: dims.n as u32,
            k: dims.k as u32,
        });
    }

    fn computing(features: &mut Features, dtypes: &[ElemType]) {
        for dtype in dtypes {
            features
                .types
                .elem
                .insert(*dtype, TypeUsage::Arithmetic | TypeUsage::Conversion);
        }
    }

    /// A device like a Radeon 8060S: matrix instructions in f16 and bf16 at two tiles, f16 also
    /// into f16 and i8 into i32, plain arithmetic in f16, bf16, flex32, f32, i8, u8 and i32,
    /// and a minifloat it only converts.
    fn rdna_features() -> Features {
        let mut features = Features::default();
        for dtype in [F16, BF16] {
            with_cmma(&mut features, dtype, F32, tile(16, 16, 16));
            with_cmma(&mut features, dtype, F32, tile(16, 16, 32));
        }
        with_cmma(&mut features, F16, F16, tile(16, 16, 16));
        with_cmma(&mut features, I8, I32, tile(16, 16, 16));
        computing(&mut features, &[F16, BF16, FLEX32, F32, I8, U8, I32]);
        features
            .types
            .elem
            .insert(E2M1X2, TypeUsage::Conversion | TypeUsage::Buffer);
        features
    }

    fn rdna_set() -> DevicePeakSet {
        DevicePeakSet::new(&rdna_features(), 8 * GIB, Some(32 * MIB))
    }

    fn cmma_key(dtype: ElemType, acc: ElemType, dims: CmmaDims) -> ThroughputKey {
        ThroughputKey {
            mode: ThroughputMode::ComputeCmma {
                dtype,
                config: ComputeCmmaConfig {
                    accumulator_type: acc,
                    cmma_dims: dims,
                },
            },
        }
    }

    fn compute_key(dtype: ElemType) -> ThroughputKey {
        ThroughputKey {
            mode: ThroughputMode::ComputeDirect { dtype },
        }
    }

    fn cache_key(bytes: u64) -> ThroughputKey {
        ThroughputKey {
            mode: ThroughputMode::CacheRead { bytes },
        }
    }

    /// Every key an estimate forms: memory in each direction at every working set, re-reads
    /// at every window, plain arithmetic in every type, each matrix instruction the device
    /// lists and some it does not, a launch and shared reads.
    fn estimate_keys(features: &Features) -> Vec<ThroughputKey> {
        let octaves = || (0..=40).map(|shift| 1u64 << shift);
        let memory = [MemoryAccess::Copy, MemoryAccess::Read, MemoryAccess::Write]
            .into_iter()
            .flat_map(|access| {
                octaves().map(move |bytes| ThroughputMode::Memory(MemorySpec::new(access, bytes)))
            });
        let cache = octaves()
            .chain([0, 3 * MIB, 63 * MIB])
            .map(|bytes| ThroughputMode::CacheRead { bytes });
        let arithmetic = [F16, BF16, FLEX32, F32, E2M1X2, I8, U8, I32]
            .map(|dtype| ThroughputMode::ComputeDirect { dtype });
        let listed: Vec<_> = features
            .matmul
            .cmma
            .iter()
            .map(|it| cmma_key(it.a_type, it.cd_type, CmmaDims::from(it)).mode)
            .collect();
        let unlisted = [
            cmma_key(F16, F32, tile(32, 32, 8)).mode,
            cmma_key(BF16, BF16, tile(16, 16, 16)).mode,
            cmma_key(E2M1X2, F32, tile(16, 16, 64)).mode,
        ];
        memory
            .chain(cache)
            .chain(arithmetic)
            .chain(listed)
            .chain(unlisted)
            .chain([
                ThroughputMode::ComputePackedDot,
                ThroughputMode::Launch,
                ThroughputMode::SharedRead,
            ])
            .map(|mode| ThroughputKey { mode })
            .collect()
    }

    #[test]
    fn every_estimate_key_maps_into_the_set_or_is_declined() {
        let features = rdna_features();
        for max_page_bytes in [8 * GIB, 256 * MIB] {
            for cache_bytes in [None, Some(32 * MIB), Some(128 * MIB)] {
                let set = DevicePeakSet::new(&features, max_page_bytes, cache_bytes);
                let keys: Vec<_> = set.keys().collect();
                for key in estimate_keys(&features) {
                    let measured = set.measured_key(key);
                    assert!(
                        keys.contains(&measured) || declined(&features, measured),
                        "{key:?} reads {measured:?}, which the set does not measure"
                    );
                }
            }
        }
    }

    #[test]
    fn a_measured_key_reads_itself() {
        let set = rdna_set();
        for key in set.keys() {
            assert_eq!(set.measured_key(key), key);
        }
    }

    #[test]
    fn a_radeon_like_device_measures_one_peak_a_rate() {
        let set = rdna_set();
        let memory = [MemoryAccess::Copy, MemoryAccess::Read, MemoryAccess::Write].map(|access| {
            ThroughputKey {
                mode: ThroughputMode::memory(access),
            }
        });
        let expected: Vec<ThroughputKey> = memory
            .into_iter()
            .chain([32 * KIB, 128 * KIB, MIB, 4 * MIB, 16 * MIB, 32 * MIB].map(cache_key))
            .chain(
                [ThroughputMode::SharedRead, ThroughputMode::Launch]
                    .map(|mode| ThroughputKey { mode }),
            )
            .chain([F16, BF16, F32, I32].map(compute_key))
            .chain([PACKED_DOT])
            .chain([
                cmma_key(F16, F16, tile(16, 16, 16)),
                cmma_key(F16, F32, tile(16, 16, 16)),
                cmma_key(BF16, F32, tile(16, 16, 16)),
                cmma_key(I8, I32, tile(16, 16, 16)),
            ])
            .collect();
        let keys: Vec<_> = set.keys().collect();

        assert_eq!(keys.len(), expected.len(), "{keys:?}");
        for key in expected {
            assert!(keys.contains(&key), "{key:?} is not measured");
        }
    }

    #[test]
    fn the_matrix_rate_is_measured_at_sixteen_cubed() {
        assert_eq!(
            rdna_set().measured_key(cmma_key(BF16, F32, tile(16, 16, 32))),
            cmma_key(BF16, F32, tile(16, 16, 16))
        );
    }

    #[test]
    fn the_largest_tile_is_measured_without_sixteen_cubed() {
        let mut features = Features::default();
        with_cmma(&mut features, F16, F32, tile(8, 8, 8));
        with_cmma(&mut features, F16, F32, tile(8, 8, 16));
        let set = DevicePeakSet::new(&features, 8 * GIB, None);
        assert_eq!(
            set.measured_key(cmma_key(F16, F32, tile(8, 8, 8))),
            cmma_key(F16, F32, tile(8, 8, 16))
        );
    }

    #[test]
    fn a_matrix_key_keeps_its_accumulator() {
        let key = cmma_key(F16, F16, tile(16, 16, 16));
        assert_eq!(rdna_set().measured_key(key), key);
    }

    #[test]
    fn a_matrix_key_of_a_pair_without_instructions_is_left_as_asked() {
        let key = cmma_key(BF16, BF16, tile(16, 16, 16));
        assert_eq!(rdna_set().measured_key(key), key);
    }

    #[test]
    fn a_mixed_input_instruction_has_no_matrix_key() {
        let mut features = Features::default();
        features.matmul.cmma.insert(MmaConfig {
            a_type: F16,
            b_type: BF16,
            cd_type: F32,
            m: 16,
            n: 16,
            k: 16,
        });
        let set = DevicePeakSet::new(&features, 8 * GIB, None);
        assert!(
            !set.keys()
                .any(|key| matches!(key.mode, ThroughputMode::ComputeCmma { .. }))
        );
    }

    #[test]
    fn arithmetic_in_a_type_the_device_computes_in_reads_that_type() {
        assert_eq!(rdna_set().measured_key(compute_key(F16)), compute_key(F16));
    }

    #[test]
    fn arithmetic_in_a_float_the_device_only_converts_reads_f32() {
        assert_eq!(
            rdna_set().measured_key(compute_key(E2M1X2)),
            compute_key(F32)
        );
    }

    #[test]
    fn arithmetic_in_flex32_reads_f32() {
        assert_eq!(
            rdna_set().measured_key(compute_key(FLEX32)),
            compute_key(F32)
        );
    }

    #[test]
    fn arithmetic_in_any_integer_reads_i32() {
        assert_eq!(rdna_set().measured_key(compute_key(U8)), compute_key(I32));
    }

    #[test]
    fn a_device_without_f32_arithmetic_declines_what_reads_it() {
        let mut features = Features::default();
        features
            .types
            .elem
            .insert(F32, TypeUsage::Conversion.into());
        let set = DevicePeakSet::new(&features, 8 * GIB, None);
        let measured = set.measured_key(compute_key(F16));

        assert!(!set.keys().any(|key| key == measured));
        assert!(declined(&features, measured));
    }

    #[test]
    fn a_device_without_i32_arithmetic_measures_no_packed_dot() {
        let mut features = Features::default();
        computing(&mut features, &[F32, I8]);
        let set = DevicePeakSet::new(&features, 8 * GIB, None);

        assert!(!set.keys().any(|key| key == PACKED_DOT));
        assert!(declined(&features, PACKED_DOT));
    }

    #[test]
    fn a_window_reads_the_cache_level_at_or_below_it() {
        let set = rdna_set();
        assert_eq!(set.measured_key(cache_key(4 * MIB - 1)), cache_key(MIB));
        assert_eq!(set.measured_key(cache_key(4 * MIB)), cache_key(4 * MIB));
        assert_eq!(set.measured_key(cache_key(40 * MIB)), cache_key(32 * MIB));
    }

    #[test]
    fn a_window_below_every_level_reads_the_smallest() {
        assert_eq!(
            rdna_set().measured_key(cache_key(1024)),
            cache_key(32 * KIB)
        );
    }

    #[test]
    fn a_small_working_set_reads_an_l1_cache_level() {
        let set = rdna_set();
        assert_eq!(set.measured_key(cache_key(10 * KIB)), cache_key(32 * KIB));
        assert_eq!(set.measured_key(cache_key(40 * KIB)), cache_key(32 * KIB));
        assert_eq!(set.measured_key(cache_key(128 * KIB)), cache_key(128 * KIB));
        assert_eq!(set.measured_key(cache_key(256 * KIB)), cache_key(128 * KIB));
    }

    #[test]
    fn a_window_of_twice_the_cache_reads_the_read_plateau() {
        assert_eq!(
            rdna_set().measured_key(cache_key(64 * MIB)).mode,
            ThroughputMode::memory(MemoryAccess::Read)
        );
    }

    #[test]
    fn a_large_cache_is_its_own_level() {
        let set = DevicePeakSet::new(&rdna_features(), 8 * GIB, Some(128 * MIB));
        assert_eq!(set.measured_key(cache_key(200 * MIB)), cache_key(128 * MIB));
    }

    #[test]
    fn without_a_cache_size_the_levels_reach_the_largest_window() {
        let set = DevicePeakSet::new(&rdna_features(), 8 * GIB, None);
        assert_eq!(set.measured_key(cache_key(200 * MIB)), cache_key(16 * MIB));
        assert_eq!(
            set.measured_key(cache_key(cache_read::MAX_WINDOW_BYTES))
                .mode,
            ThroughputMode::memory(MemoryAccess::Read)
        );
    }

    #[test]
    fn a_small_allocation_caps_the_memory_plateau() {
        let set = DevicePeakSet::new(&rdna_features(), 256 * MIB, None);
        let key = ThroughputKey {
            mode: ThroughputMode::memory(MemoryAccess::Copy),
        };
        assert_eq!(
            set.measured_key(key).mode,
            ThroughputMode::Memory(MemorySpec::new(MemoryAccess::Copy, 256 * MIB))
        );
    }

    fn blackwell_like_features() -> Features {
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let e5m2 = ElemType::Float(FloatKind::E5M2);
        let tf32 = ElemType::Float(FloatKind::TF32);
        let ue8m0 = ElemType::Float(FloatKind::UE8M0);

        let mut features = Features::default();
        with_cmma(&mut features, F16, F32, tile(16, 16, 16));
        with_cmma(&mut features, BF16, F32, tile(16, 16, 16));
        with_cmma(&mut features, tf32, F32, tile(16, 16, 8));
        for dtype in [F16, BF16] {
            features.matmul.mma.insert(MmaConfig {
                a_type: dtype,
                b_type: dtype,
                cd_type: F32,
                m: 16,
                n: 8,
                k: 16,
            });
        }
        for dtype in [e4m3, e5m2] {
            features.matmul.mma.insert(MmaConfig {
                a_type: dtype,
                b_type: dtype,
                cd_type: F32,
                m: 16,
                n: 8,
                k: 32,
            });
        }
        for dtype in [I8, U8] {
            features.matmul.mma.insert(MmaConfig {
                a_type: dtype,
                b_type: dtype,
                cd_type: I32,
                m: 16,
                n: 8,
                k: 32,
            });
        }
        features.matmul.scaled_mma.insert(ScaledMmaConfig {
            a_type: E2M1X2,
            b_type: E2M1X2,
            cd_type: F32,
            scales_type: ue8m0,
            m: 16,
            n: 8,
            k: 64,
            scales_factor: 2,
        });
        features.matmul.scaled_mma.insert(ScaledMmaConfig {
            a_type: E2M1X2,
            b_type: E2M1X2,
            cd_type: F32,
            scales_type: e4m3,
            m: 16,
            n: 8,
            k: 64,
            scales_factor: 4,
        });
        computing(&mut features, &[F16, BF16, F32, I32]);
        features
    }

    #[test]
    fn a_blackwell_like_device_lists_cmma_mma_and_scaled_mma_peaks() {
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let e5m2 = ElemType::Float(FloatKind::E5M2);
        let tf32 = ElemType::Float(FloatKind::TF32);
        let features = blackwell_like_features();

        let set = DevicePeakSet::new(&features, 8 * GIB, Some(96 * MIB));
        let expected_matrix = [
            cmma_key(F16, F32, tile(16, 16, 16)),
            cmma_key(BF16, F32, tile(16, 16, 16)),
            cmma_key(tf32, F32, tile(16, 16, 8)),
            cmma_key(e4m3, F32, tile(16, 8, 32)),
            cmma_key(e5m2, F32, tile(16, 8, 32)),
            cmma_key(I8, I32, tile(16, 8, 32)),
            cmma_key(U8, I32, tile(16, 8, 32)),
            cmma_key(E2M1X2, F32, tile(16, 8, 64)),
        ];
        let actual_matrix: Vec<_> = set
            .keys()
            .filter(|key| matches!(key.mode, ThroughputMode::ComputeCmma { .. }))
            .collect();
        assert_eq!(
            actual_matrix.len(),
            expected_matrix.len(),
            "{actual_matrix:?}"
        );
        for key in expected_matrix {
            assert!(actual_matrix.contains(&key), "{key:?} is not listed");
        }
    }

    #[test]
    fn e2m1_and_e2m1x2_map_to_the_single_listed_scaled_mma_peak() {
        let e2m1 = ElemType::Float(FloatKind::E2M1);
        let features = blackwell_like_features();
        let set = DevicePeakSet::new(&features, 8 * GIB, Some(96 * MIB));
        let listed = cmma_key(E2M1X2, F32, tile(16, 8, 64));

        assert_eq!(
            set.measured_key(cmma_key(e2m1, F32, tile(16, 8, 64))),
            listed
        );
        assert_eq!(
            set.measured_key(cmma_key(E2M1X2, F32, tile(16, 8, 64))),
            listed
        );
        assert_eq!(
            set.measured_key(cmma_key(e2m1, F32, tile(16, 8, 32))),
            listed
        );
    }

    #[test]
    fn asymmetric_mma_entries_do_not_produce_matrix_peaks() {
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let e5m2 = ElemType::Float(FloatKind::E5M2);
        let mut features = Features::default();
        features.matmul.mma.insert(MmaConfig {
            a_type: e4m3,
            b_type: e5m2,
            cd_type: F32,
            m: 16,
            n: 8,
            k: 32,
        });
        computing(&mut features, &[F32]);

        let set = DevicePeakSet::new(&features, 8 * GIB, Some(96 * MIB));
        let matrix_keys: Vec<_> = set
            .keys()
            .filter(|key| matches!(key.mode, ThroughputMode::ComputeCmma { .. }))
            .collect();
        assert!(matrix_keys.is_empty(), "{matrix_keys:?}");
    }
}
