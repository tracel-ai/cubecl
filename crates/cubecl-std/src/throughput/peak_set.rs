use alloc::vec::Vec;
use cubecl_core::ir::{
    ElemType, FloatKind,
    features::{Features, TypeUsage},
};
use cubecl_runtime::{
    client::Client,
    throughput::{
        CmmaDims, ComputeCmmaConfig, MemoryAccess, MemorySpec, ThroughputKey, ThroughputMode,
    },
};

use crate::throughput::memory_probe;

/// The windows re-reads are measured at, one a level of cache: each serves every working set
/// from itself up to the next, the smallest also every working set below it.
const CACHE_LEVELS_BYTES: [u64; 3] = [1 << 20, 4 << 20, 16 << 20];

/// The working set past every cache level, from which re-reads come from memory and read at
/// the read plateau.
const MEMORY_PAST_CACHE_BYTES: u64 = 64 << 20;

/// The tile a matrix instruction's rate is measured at where the device has it: a rate in
/// operations a second is the instruction unit's, whichever tile issues it.
const MATRIX_PEAK_TILE: CmmaDims = CmmaDims {
    m: 16,
    n: 16,
    k: 16,
};

const F32: ElemType = ElemType::Float(FloatKind::F32);

/// The peaks a device is measured at: the keys [`measure_device_peaks`] probes, and the key of
/// that set an estimate's key reads instead of its own.
///
/// An estimate asks for a memory rate at its problem's footprint, a re-read rate at its
/// window, plain arithmetic in its accumulator and a matrix instruction at its tile. Past the
/// latency every working set reads at one plateau, each level of cache serves a range of
/// windows, and an instruction unit runs at one rate, so the set holds one key for each and
/// maps every estimate onto it.
///
/// # Assumptions
///
/// - The features and the largest allocation are those of the device the peaks are read on.
///
/// # Guarantees
///
/// - Every key [`measured_key`](Self::measured_key) returns is one [`keys`](Self::keys) yields,
///   or one the device's features decline without a probe.
/// - [`measured_key`](Self::measured_key) returns a key [`keys`](Self::keys) yields unchanged.
///
/// [`measure_device_peaks`]: crate::throughput::measure_device_peaks
#[derive(Debug, Clone, PartialEq)]
pub struct DevicePeakSet {
    /// The largest allocation, which caps the working set a memory plateau is probed at.
    max_page_bytes: u64,
    /// The instruction each input type's matrix rate is measured at: Arrival Usage, listed in
    /// that order, and Keyed Usage by the type.
    matrix: Vec<(ElemType, ComputeCmmaConfig)>,
    /// Whether the device computes in `f32`, the one type plain arithmetic is measured in.
    vector: bool,
}

impl DevicePeakSet {
    /// The set of a device with `features` that allocates at most `max_page_bytes` at once.
    pub fn new(features: &Features, max_page_bytes: u64) -> Self {
        let mut matrix: Vec<(ElemType, ComputeCmmaConfig)> = Vec::new();
        for config in features.matmul.cmma.iter() {
            let listed = matrix.iter().any(|(dtype, _)| *dtype == config.a_type);
            if config.a_type == config.b_type && !listed {
                matrix.push((config.a_type, matrix_config(features, config.a_type)));
            }
        }
        Self {
            max_page_bytes,
            matrix,
            vector: computes_in(features, F32),
        }
    }

    /// The set of `client`'s device.
    pub fn of(client: &Client) -> Self {
        let properties = client.properties();
        Self::new(&properties.features, properties.memory.max_page_size)
    }

    /// Every key the set measures: the three memory plateaus, the re-reads at each cache
    /// level, shared-memory reads, a launch, plain arithmetic in `f32` and each input type's
    /// matrix instruction.
    pub fn keys(&self) -> impl Iterator<Item = ThroughputKey> + '_ {
        let memory = [MemoryAccess::Copy, MemoryAccess::Read, MemoryAccess::Write]
            .map(|access| self.plateau(access));
        let cache = CACHE_LEVELS_BYTES.map(|bytes| ThroughputMode::CacheRead { bytes });
        let vector = self
            .vector
            .then_some(ThroughputMode::ComputeDirect { dtype: F32 });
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
            .chain(vector)
            .chain(matrix)
            .map(|mode| ThroughputKey { mode })
    }

    /// The key of the set an estimate's `key` reads: a memory rate at its direction's plateau,
    /// a re-read at the cache level its window falls in, plain arithmetic in `f32`, and a
    /// matrix instruction at the one its input type is measured at, whatever it accumulates in.
    pub fn measured_key(&self, key: ThroughputKey) -> ThroughputKey {
        let mode = match key.mode {
            ThroughputMode::Memory(spec) => self.plateau(spec.access),
            ThroughputMode::CacheRead { bytes } => self.cache_level(bytes),
            ThroughputMode::ComputeDirect { .. } => ThroughputMode::ComputeDirect { dtype: F32 },
            ThroughputMode::ComputeCmma { dtype, config } => self.matrix_mode(dtype, config),
            ThroughputMode::Launch | ThroughputMode::SharedRead => key.mode,
        };
        ThroughputKey { mode }
    }
}

impl DevicePeakSet {
    /// `access` at the largest working set the device allocates, up to the default one.
    fn plateau(&self, access: MemoryAccess) -> ThroughputMode {
        let bytes = memory_probe::window_cap(self.max_page_bytes) * access.buffer_count();
        ThroughputMode::Memory(MemorySpec::new(access, bytes))
    }

    /// The level of cache that serves a window of `bytes`, or the read plateau past them all.
    fn cache_level(&self, bytes: u64) -> ThroughputMode {
        if bytes >= MEMORY_PAST_CACHE_BYTES {
            return self.plateau(MemoryAccess::Read);
        }
        let level = CACHE_LEVELS_BYTES
            .into_iter()
            .rfind(|level| *level <= bytes)
            .unwrap_or(CACHE_LEVELS_BYTES[0]);
        ThroughputMode::CacheRead { bytes: level }
    }

    /// The instruction the set measures `dtype`'s matrix rate at; `config` as asked where it
    /// measures none, a type the device has no matrix instruction for, which it then declines.
    fn matrix_mode(&self, dtype: ElemType, config: ComputeCmmaConfig) -> ThroughputMode {
        let measured = self.matrix.iter().find(|(listed, _)| *listed == dtype);
        ThroughputMode::ComputeCmma {
            dtype,
            config: measured.map_or(config, |(_, measured)| *measured),
        }
    }
}

/// The instruction `dtype`'s matrix rate is measured at on a device with `features`, which has
/// one on `dtype`: accumulating in `f32` where the device does, else in the first type it does,
/// at [`MATRIX_PEAK_TILE`] where the device has it, else at the largest tile it has.
fn matrix_config(features: &Features, dtype: ElemType) -> ComputeCmmaConfig {
    let on_dtype = || {
        features
            .matmul
            .cmma
            .iter()
            .filter(move |it| it.a_type == dtype && it.b_type == dtype)
    };
    let accumulator_type = on_dtype()
        .map(|it| it.cd_type)
        .find(|acc| *acc == F32)
        .or_else(|| on_dtype().map(|it| it.cd_type).next())
        .expect("a type with a matrix instruction should accumulate in some type");
    let tiles = on_dtype()
        .filter(|it| it.cd_type == accumulator_type)
        .map(|it| CmmaDims {
            m: it.m as usize,
            n: it.n as usize,
            k: it.k as usize,
        });
    let cmma_dims = peak_tile(tiles).expect("a type with a matrix instruction should have a tile");
    ComputeCmmaConfig {
        accumulator_type,
        cmma_dims,
    }
}

/// [`MATRIX_PEAK_TILE`] where `tiles` hold it, else the one of most multiply-adds.
fn peak_tile(tiles: impl Iterator<Item = CmmaDims>) -> Option<CmmaDims> {
    let mut largest = None;
    for tile in tiles {
        if tile == MATRIX_PEAK_TILE {
            return Some(tile);
        }
        largest = Some(largest.map_or(tile, |it: CmmaDims| max_tile(it, tile)));
    }
    largest
}

/// The tile of more multiply-adds.
fn max_tile(first: CmmaDims, second: CmmaDims) -> CmmaDims {
    core::cmp::max_by_key(first, second, CmmaDims::num_elems)
}

/// Whether the device of `features` does arithmetic in `dtype`, rather than only converting or
/// storing it.
fn computes_in(features: &Features, dtype: ElemType) -> bool {
    features
        .types
        .elem
        .get(&dtype)
        .is_some_and(|uses| uses.contains(TypeUsage::Arithmetic))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::throughput::declined;
    use cubecl_core::ir::{IntKind, features::MmaConfig};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const BF16: ElemType = ElemType::Float(FloatKind::BF16);
    const E2M1X2: ElemType = ElemType::Float(FloatKind::E2M1x2);
    const I8: ElemType = ElemType::Int(IntKind::I8);
    const I32: ElemType = ElemType::Int(IntKind::I32);
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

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

    /// A device like a Radeon 8060S: matrix instructions in f16 and bf16 at two tiles, f16 also
    /// into f16 and i8 into i32, plain arithmetic in f32, and a minifloat it only converts.
    fn rdna_features() -> Features {
        let mut features = Features::default();
        for dtype in [F16, BF16] {
            with_cmma(&mut features, dtype, F32, tile(16, 16, 16));
            with_cmma(&mut features, dtype, F32, tile(16, 16, 32));
        }
        with_cmma(&mut features, F16, F16, tile(16, 16, 16));
        with_cmma(&mut features, I8, I32, tile(16, 16, 16));
        for dtype in [F16, BF16, F32] {
            features
                .types
                .elem
                .insert(dtype, TypeUsage::Arithmetic | TypeUsage::Conversion);
        }
        features
            .types
            .elem
            .insert(E2M1X2, TypeUsage::Conversion | TypeUsage::Buffer);
        features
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
        let vector =
            [F16, BF16, F32, E2M1X2, I32].map(|dtype| ThroughputMode::ComputeDirect { dtype });
        let listed: Vec<_> = features
            .matmul
            .cmma
            .iter()
            .map(|it| {
                cmma_key(
                    it.a_type,
                    it.cd_type,
                    tile(it.m as usize, it.n as usize, it.k as usize),
                )
                .mode
            })
            .collect();
        let unlisted = [
            cmma_key(F16, F32, tile(32, 32, 8)).mode,
            cmma_key(E2M1X2, F32, tile(16, 16, 64)).mode,
        ];
        memory
            .chain(cache)
            .chain(vector)
            .chain(listed)
            .chain(unlisted)
            .chain([ThroughputMode::Launch, ThroughputMode::SharedRead])
            .map(|mode| ThroughputKey { mode })
            .collect()
    }

    #[test]
    fn every_estimate_key_maps_into_the_set_or_is_declined() {
        let features = rdna_features();
        for max_page_bytes in [8 * GIB, 256 * MIB] {
            let set = DevicePeakSet::new(&features, max_page_bytes);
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

    #[test]
    fn a_measured_key_reads_itself() {
        let set = DevicePeakSet::new(&rdna_features(), 8 * GIB);
        for key in set.keys() {
            assert_eq!(set.measured_key(key), key);
        }
    }

    #[test]
    fn a_radeon_like_device_measures_twelve_peaks() {
        // Three memory plateaus, three cache levels, shared reads, a launch, f32 arithmetic and
        // the matrix instructions of f16, bf16 and i8.
        let set = DevicePeakSet::new(&rdna_features(), 8 * GIB);
        assert_eq!(set.keys().count(), 12);
    }

    #[test]
    fn the_matrix_rate_is_measured_at_sixteen_cubed() {
        let set = DevicePeakSet::new(&rdna_features(), 8 * GIB);
        assert_eq!(
            set.measured_key(cmma_key(BF16, F32, tile(16, 16, 32))),
            cmma_key(BF16, F32, tile(16, 16, 16))
        );
    }

    #[test]
    fn the_largest_tile_is_measured_without_sixteen_cubed() {
        let mut features = Features::default();
        with_cmma(&mut features, F16, F32, tile(8, 8, 8));
        with_cmma(&mut features, F16, F32, tile(8, 8, 16));
        let set = DevicePeakSet::new(&features, 8 * GIB);
        assert_eq!(
            set.measured_key(cmma_key(F16, F32, tile(8, 8, 8))),
            cmma_key(F16, F32, tile(8, 8, 16))
        );
    }

    #[test]
    fn a_matrix_key_reads_its_type_whatever_it_accumulates_in() {
        let set = DevicePeakSet::new(&rdna_features(), 8 * GIB);
        assert_eq!(
            set.measured_key(cmma_key(F16, F16, tile(16, 16, 16))),
            cmma_key(F16, F32, tile(16, 16, 16))
        );
    }

    #[test]
    fn a_type_accumulating_only_in_another_is_measured_there() {
        let set = DevicePeakSet::new(&rdna_features(), 8 * GIB);
        assert!(
            set.keys()
                .any(|key| key == cmma_key(I8, I32, tile(16, 16, 16)))
        );
    }

    #[test]
    fn a_matrix_key_of_a_type_without_instructions_is_left_as_asked() {
        let set = DevicePeakSet::new(&rdna_features(), 8 * GIB);
        let key = cmma_key(E2M1X2, F32, tile(16, 16, 64));
        assert_eq!(set.measured_key(key), key);
    }

    #[test]
    fn a_float_the_device_only_converts_has_no_arithmetic_key() {
        let set = DevicePeakSet::new(&rdna_features(), 8 * GIB);
        let vector: Vec<_> = set
            .keys()
            .filter(|key| matches!(key.mode, ThroughputMode::ComputeDirect { .. }))
            .collect();
        assert_eq!(
            vector,
            [ThroughputKey {
                mode: ThroughputMode::ComputeDirect { dtype: F32 }
            }]
        );
    }

    #[test]
    fn a_window_reads_the_cache_level_at_or_below_it() {
        let set = DevicePeakSet::new(&rdna_features(), 8 * GIB);
        let read = |bytes| {
            set.measured_key(ThroughputKey {
                mode: ThroughputMode::CacheRead { bytes },
            })
            .mode
        };
        assert_eq!(read(4 * MIB - 1), ThroughputMode::CacheRead { bytes: MIB });
        assert_eq!(read(4 * MIB), ThroughputMode::CacheRead { bytes: 4 * MIB });
        assert_eq!(read(1024), ThroughputMode::CacheRead { bytes: MIB });
    }

    #[test]
    fn a_window_past_the_caches_reads_the_read_plateau() {
        let set = DevicePeakSet::new(&rdna_features(), 8 * GIB);
        let key = ThroughputKey {
            mode: ThroughputMode::CacheRead { bytes: 64 * MIB },
        };
        assert_eq!(
            set.measured_key(key).mode,
            ThroughputMode::memory(MemoryAccess::Read)
        );
    }

    #[test]
    fn a_small_allocation_caps_the_memory_plateau() {
        let set = DevicePeakSet::new(&rdna_features(), 256 * MIB);
        let key = ThroughputKey {
            mode: ThroughputMode::memory(MemoryAccess::Copy),
        };
        assert_eq!(
            set.measured_key(key).mode,
            ThroughputMode::Memory(MemorySpec::new(MemoryAccess::Copy, 256 * MIB))
        );
    }
}
