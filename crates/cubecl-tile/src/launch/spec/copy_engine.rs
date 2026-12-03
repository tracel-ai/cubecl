//! Which engine moves an operand's bytes into a stage ([`CopyEngine`]), chosen by the Lowering
//! alone ([`CopyEngine::for_stage`]). Each engine states what it is ([`Engine`]): who issues one
//! move ([`Issuer`]), the route a line takes ([`Route`]), and what the device must have; when what
//! it moved has landed ([`Landing`]) follows from those. Each engine is one file under
//! `stage/engine/`, which states its [`Engine`] and makes its move, and [`CopyEngine::engine`] is
//! the one place an engine is matched on for what it states.

use cubecl::ir::{DeviceProperties, OpaqueType};

use crate::stage::{ASYNC_PER_UNIT, SYNC_PER_UNIT, TMA};
use crate::{Boundary, Decline, Dimension, Rendezvous, Space};

/// The engine that moves an operand's bytes into a stage filled from it: a choice of the
/// Lowering's ([`for_stage`](CopyEngine::for_stage)), never of its caller's.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum CopyEngine {
    /// Every unit loads its own lines and stores them, through its registers: landed when the fill
    /// returns, and a line can be decoded on its way.
    #[default]
    Units,
    /// Every unit hands its own lines to the copy engine (`cp.async`), memory to memory: they land
    /// after the fill returns, as they lie.
    AsyncCopy,
    /// One unit hands the stage's box to the TMA engine through a tensor map
    /// (`cp.async.bulk.tensor`): it lands after the fill returns, counted in bytes.
    Tma,
}

/// What a fill does to an operand's values on their way into its stage.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum StageFill {
    /// Copies them as they are stored: values, or the words packed values are stored in.
    AsStored,
    /// Converts each value to the stage's element.
    Converted,
    /// Decodes them, from scales, a codebook or packed fields, into values `value_bits` wide.
    Decoded { value_bits: usize },
}

/// What a tensor map's descriptor needs of the binding it is built over, as the launch binds it.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct TensorMapFacts {
    /// Whether the binding spans a batch dimension the box does not cut.
    pub batched: bool,
    /// Whether the binding's innermost axis is contiguous.
    pub inner_contiguous: bool,
    /// The alignment of the binding's first byte.
    pub start_alignment_bytes: usize,
    /// The bytes between two rows of the binding.
    pub row_stride_bytes: usize,
    /// The binding's stored tiles, finest first; empty for a plain buffer.
    pub stored_tiles: Vec<(Dimension, usize)>,
}

/// What the Lowering reads of a stage's source to choose the engine that fills it
/// ([`CopyEngine::for_stage`]).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct StagedSource {
    /// What the fill does to the source's values.
    pub fill: StageFill,
    /// The bits one line of the source holds.
    pub line_bits: usize,
    /// How the source reads past its edge where it is checked: an identity edge is read only
    /// through registers.
    pub edge: Option<Boundary>,
    /// The box one fill moves.
    pub stage: Space,
    /// Whether the fill moves each source line whole into one line of the stage, as it lies:
    /// a direct, ungathered source served at the stage's own width.
    pub moves_whole_lines: bool,
    /// The facts a tensor map over the source would be built from; `None` where the source
    /// cannot be bound as one.
    pub tensor_map: Option<TensorMapFacts>,
}

/// What an engine states about itself: everything a stage, its slot and the Lowering choosing an
/// engine ask of it. One per engine, in the engine's own file.
#[derive(Clone, Copy, Debug)]
pub struct Engine {
    /// Who issues one move.
    pub issuer: Issuer,
    /// The route a line takes.
    pub route: Route,
    /// Whether a device has the engine. A landing after the fill returns also needs the barrier
    /// it lands on, which [`CopyEngine::runs_on`] asks for every engine.
    pub present: fn(&DeviceProperties) -> bool,
    /// The line lengths it moves whole, in bytes; `None` for any.
    pub line_bytes: Option<&'static [usize]>,
    /// The most cells a box it moves holds along one dimension; `None` for no bound.
    pub box_edge: Option<usize>,
    /// The byte alignment a stage it lands in starts on; `0` for none.
    pub stage_alignment: usize,
}

/// Who issues one move of an engine: the granularity it moves at. Not which units share a fill's
/// moves, which the level the stage's copies deal their lines by says
/// ([`Level::copied_by`](crate::Level::copied_by)).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Issuer {
    /// Each unit moves its own lines.
    Unit,
    /// One elected unit moves the whole stage of the cube that owns it.
    Cube,
}

/// The route a line takes from its source to its stage.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Route {
    /// Through a unit's registers, where it can be decoded, padded, scanned or summed.
    Registers,
    /// Memory to memory, as it lies, without a unit touching it.
    MemoryToMemory,
}

/// When what an engine moved has landed in its stage.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Landing {
    /// When the fill returns: the units wrote the stage themselves.
    OnReturn,
    /// After the fill returns, once each unit's committed copies arrive on the slot's barrier.
    Arrivals,
    /// After the fill returns, once the bytes the issuer announced arrive on the slot's barrier,
    /// through the async proxy.
    Bytes,
}

impl Engine {
    /// When what this engine moved has landed: when the fill returns where the units wrote it
    /// themselves; after, on what the slot's barrier counts, where it went memory to memory: each
    /// unit's arrivals where every unit issued, the bytes the one issuer announced otherwise.
    pub fn landing(&self) -> Landing {
        match (self.route, self.issuer) {
            (Route::Registers, _) => Landing::OnReturn,
            (Route::MemoryToMemory, Issuer::Unit) => Landing::Arrivals,
            (Route::MemoryToMemory, Issuer::Cube) => Landing::Bytes,
        }
    }
}

impl CopyEngine {
    /// The byte alignment a stage a [`Tma`](CopyEngine::Tma) box lands in starts on: the span a
    /// 128-byte swizzle repeats over, which the engine keys off the address, so a stage's first
    /// row takes the first key as the fragment reading it does. A launch sizing its shared memory
    /// counts what aligning a stage to it can cost.
    pub const TMA_STAGE_ALIGNMENT: usize = TMA.stage_alignment;

    /// The engine the Lowering fills a stage of `source` with on `device`, the first that holds
    /// of: the units for a fill that converts or decodes, or a source whose edge reads a monoid's
    /// identity, which only a unit's registers can land; the TMA engine where the device has it
    /// and one box of the tensor map lands the stage as it is stored; the copy engine where the
    /// device has it and it moves the source's lines whole, as they lie; the units.
    ///
    /// # Assumptions
    ///
    /// - `source.stage` is the box one fill moves.
    ///
    /// # Guarantees
    ///
    /// - [`Units`](CopyEngine::Units) for every fill but [`AsStored`](StageFill::AsStored), and
    ///   for every identity edge.
    /// - An engine that [`runs_on`](Self::runs_on) `device`.
    /// - [`Tma`](CopyEngine::Tma) only where `source.tensor_map` is stated.
    pub fn for_stage(device: &DeviceProperties, source: &StagedSource) -> CopyEngine {
        if source.fill != StageFill::AsStored || !Self::reads_edge_past_registers(source.edge) {
            return CopyEngine::Units;
        }
        if source
            .tensor_map
            .as_ref()
            .is_some_and(|facts| facts.lands(&source.stage))
            && CopyEngine::Tma.runs_on(device).is_ok()
        {
            return CopyEngine::Tma;
        }
        if source.moves_whole_lines
            && CopyEngine::AsyncCopy.runs_on(device).is_ok()
            && CopyEngine::AsyncCopy.moves_lines(source.line_bits).is_ok()
        {
            return CopyEngine::AsyncCopy;
        }
        CopyEngine::Units
    }

    /// Whether this engine moves `stage` in one transfer, and why not where it cannot.
    ///
    /// # Errors
    ///
    /// [`Decline::BoxPastDescriptor`] where an edge of `stage` is past the engine's box limit.
    pub fn moves(self, stage: &Space) -> Result<(), Decline> {
        let Some(most) = self.engine().box_edge else {
            return Ok(());
        };
        match stage.extents().find(|&(_, edge)| edge > most) {
            Some((dimension, edge)) => Err(Decline::BoxPastDescriptor {
                dimension,
                edge,
                most,
            }),
            None => Ok(()),
        }
    }

    /// Whether `device` has what this engine runs on: the engine, and the barrier what it moves
    /// lands on where that is after the fill returns.
    ///
    /// # Errors
    ///
    /// [`Decline::DeliveryNotOnDevice`] where `device` lacks either.
    pub fn runs_on(self, device: &DeviceProperties) -> Result<(), Decline> {
        if (self.engine().present)(device) && self.lands_on(device) {
            Ok(())
        } else {
            Err(Decline::DeliveryNotOnDevice(self))
        }
    }

    /// Whether this engine moves lines `bits` long whole.
    ///
    /// # Errors
    ///
    /// [`Decline::LineNotCopied`] where its engine moves no line of that length.
    pub fn moves_lines(self, bits: usize) -> Result<(), Decline> {
        match self.engine().line_bytes {
            Some(lengths) if !lengths.iter().any(|&bytes| bytes * 8 == bits) => {
                Err(Decline::LineNotCopied { bits })
            }
            Some(_) | None => Ok(()),
        }
    }
}

impl TensorMapFacts {
    /// Whether one box of a tensor map built over a binding of these facts lands `stage` as it
    /// is stored: an unbatched binding, contiguous along its innermost axis, its start and rows
    /// on 16 bytes, untiled, and every edge of `stage` within the descriptor's box limit.
    pub fn lands(&self, stage: &Space) -> bool {
        !self.batched
            && self.inner_contiguous
            && self.start_alignment_bytes.is_multiple_of(16)
            && self.row_stride_bytes.is_multiple_of(16)
            && self.stored_tiles.is_empty()
            && CopyEngine::Tma.moves(stage).is_ok()
    }
}

impl CopyEngine {
    /// What this engine states.
    pub(crate) fn engine(self) -> &'static Engine {
        match self {
            CopyEngine::Units => &SYNC_PER_UNIT,
            CopyEngine::AsyncCopy => &ASYNC_PER_UNIT,
            CopyEngine::Tma => &TMA,
        }
    }

    /// Whether this engine fills a stage from an operand whose edge reads as `boundary` says: an
    /// engine moving memory to memory fills past the edge with zero, never a monoid's identity.
    pub(crate) fn reads_edge(self, boundary: Boundary) -> Result<(), Decline> {
        match (self.route(), boundary) {
            (Route::MemoryToMemory, Boundary::Identity(_)) => {
                Err(Decline::IdentityEdgePastDelivery(self))
            }
            (Route::Registers, _) | (_, Boundary::Zero | Boundary::Clamp) => Ok(()),
        }
    }

    /// Who issues one move ([`Engine::issuer`]).
    pub(crate) fn issuer(self) -> Issuer {
        self.engine().issuer
    }

    /// The route a line takes ([`Engine::route`]).
    pub(crate) fn route(self) -> Route {
        self.engine().route
    }

    /// When what this engine moved has landed in the stage ([`Engine::landing`]).
    pub(crate) fn landing(self) -> Landing {
        self.engine().landing()
    }

    /// The synchronization required to materialize this source in a staging slot: the cube's for
    /// a stage the units wrote themselves, an mbarrier for any other.
    pub(crate) fn rendezvous(&self) -> Rendezvous {
        match self.landing() {
            Landing::OnReturn => Rendezvous::Cube,
            Landing::Arrivals | Landing::Bytes => Rendezvous::Barrier,
        }
    }

    /// Whether an engine moving memory to memory fills past an edge that reads as `edge`: every
    /// edge but a monoid's identity, which it would fill with zero.
    fn reads_edge_past_registers(edge: Option<Boundary>) -> bool {
        edge.is_none_or(|boundary| CopyEngine::AsyncCopy.reads_edge(boundary).is_ok())
    }

    /// Whether `device` has what this engine's landing waits on: a barrier, unless the copy has
    /// landed when it returns.
    fn lands_on(self, device: &DeviceProperties) -> bool {
        match self.landing() {
            Landing::OnReturn => true,
            Landing::Arrivals | Landing::Bytes => {
                device.features.types.opaque.contains(&OpaqueType::Barrier)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Monoid;
    use cubecl::ir::features::Tma;
    use cubecl::ir::{
        DeviceIdentity, HardwareProperties, MemoryDeviceProperties, VectorSize, features::Features,
    };
    use cubecl::profile::TimingMethod;

    /// A device with no copy engine, no TMA and no barrier type.
    fn bare() -> DeviceProperties {
        let hardware = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            plane_size_min: 32,
            plane_size_max: 32,
            max_bindings: 32,
            max_shared_memory_size: 65536,
            max_cube_count: (u32::MAX, u32::from(u16::MAX), u32::from(u16::MAX)),
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 1024),
            num_streaming_multiprocessors: None,
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: None,
            max_vector_size: VectorSize::MAX,
            cube_mma_reserved_shared_memory: 0,
        };
        DeviceProperties::new(
            Features::default(),
            MemoryDeviceProperties::new(u64::MAX, 256),
            hardware,
            TimingMethod::Device,
            DeviceIdentity {
                name: "test".to_string(),
                fingerprint: "test".to_string(),
                physical: None,
            },
        )
    }

    /// [`bare`] with both engines and the barrier their copies land on.
    fn engines() -> DeviceProperties {
        let mut device = bare();
        device.features.copy_async = true;
        device.features.tma.insert(Tma::Base);
        device.features.types.opaque.insert(OpaqueType::Barrier);
        device
    }

    /// Who issues a move decides who meets on the slot's barrier: every unit, or the one that
    /// announced the box's bytes.
    #[test]
    fn the_units_issue_their_own_lines_and_tma_the_whole_stage() {
        for engine in [CopyEngine::Units, CopyEngine::AsyncCopy] {
            assert_eq!(engine.issuer(), Issuer::Unit, "{engine:?}");
        }
        assert_eq!(CopyEngine::Tma.issuer(), Issuer::Cube);
    }

    /// A line through the registers lands with the fill; one moved memory to memory lands on
    /// each unit's arrivals where every unit issued, on the announced bytes where one did.
    #[test]
    fn the_landing_follows_from_the_path_and_the_issuer() {
        assert_eq!(CopyEngine::Units.landing(), Landing::OnReturn);
        assert_eq!(CopyEngine::AsyncCopy.landing(), Landing::Arrivals);
        assert_eq!(CopyEngine::Tma.landing(), Landing::Bytes);
        assert_eq!(CopyEngine::Units.rendezvous(), Rendezvous::Cube);
        assert_eq!(CopyEngine::AsyncCopy.rendezvous(), Rendezvous::Barrier);
    }

    /// A routine refused here never launches a kernel the device cannot run: an engine counts only
    /// with the barrier its copies land on.
    #[test]
    fn an_engine_runs_where_the_device_has_it_and_a_barrier() {
        let (bare, engines) = (bare(), engines());
        assert_eq!(CopyEngine::Units.runs_on(&bare), Ok(()));
        for engine in [CopyEngine::AsyncCopy, CopyEngine::Tma] {
            assert_eq!(
                engine.runs_on(&bare),
                Err(Decline::DeliveryNotOnDevice(engine))
            );
            assert_eq!(engine.runs_on(&engines), Ok(()));
        }
        let mut no_barrier = engines;
        no_barrier
            .features
            .types
            .opaque
            .remove(&OpaqueType::Barrier);
        assert_eq!(
            CopyEngine::AsyncCopy.runs_on(&no_barrier),
            Err(Decline::DeliveryNotOnDevice(CopyEngine::AsyncCopy))
        );
    }

    /// A stage filled through the registers reads the identity past the edge as the operand does;
    /// an engine moving memory to memory can only zero it.
    #[test]
    fn an_identity_edge_is_filled_only_through_the_registers() {
        let identity = Boundary::Identity(Monoid::Max);
        assert_eq!(CopyEngine::Units.reads_edge(identity), Ok(()));
        for engine in [CopyEngine::AsyncCopy, CopyEngine::Tma] {
            assert_eq!(
                engine.reads_edge(identity),
                Err(Decline::IdentityEdgePastDelivery(engine))
            );
            assert_eq!(engine.reads_edge(Boundary::Zero), Ok(()));
        }
    }

    /// A line the copy engine cannot move whole would be split into copies it does not make.
    #[test]
    fn the_copy_engine_moves_lines_of_4_8_or_16_bytes() {
        for bits in [32, 64, 128] {
            assert_eq!(CopyEngine::AsyncCopy.moves_lines(bits), Ok(()));
        }
        for bits in [8, 16, 256] {
            assert_eq!(
                CopyEngine::AsyncCopy.moves_lines(bits),
                Err(Decline::LineNotCopied { bits })
            );
            assert_eq!(CopyEngine::Units.moves_lines(bits), Ok(()));
        }
    }

    const M: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);

    /// A plain `f16` source of `[64, 32]` stages, in lines of 16 bytes, as it is stored, its
    /// edges unchecked, bound as a tensor map that lands it.
    fn source() -> StagedSource {
        StagedSource {
            fill: StageFill::AsStored,
            line_bits: 128,
            edge: None,
            stage: Space::new(&[(M, 64), (K, 32)]),
            moves_whole_lines: true,
            tensor_map: Some(facts()),
        }
    }

    /// A binding a box lands as it is stored.
    fn facts() -> TensorMapFacts {
        TensorMapFacts {
            batched: false,
            inner_contiguous: true,
            start_alignment_bytes: 256,
            row_stride_bytes: 64,
            stored_tiles: Vec::new(),
        }
    }

    /// [`source`] bound as a tensor, not a tensor map.
    fn tensor() -> StagedSource {
        StagedSource {
            tensor_map: None,
            ..source()
        }
    }

    /// A fill that decodes or converts passes each line through a unit's registers, whatever
    /// engine the device has.
    #[test]
    fn a_converting_fill_takes_the_units_on_a_tma_device() {
        for fill in [StageFill::Converted, StageFill::Decoded { value_bits: 16 }] {
            let filled = StagedSource { fill, ..source() };
            assert_eq!(
                CopyEngine::for_stage(&engines(), &filled),
                CopyEngine::Units
            );
        }
    }

    /// An engine moving memory to memory fills past the edge with zero, never an identity.
    #[test]
    fn an_identity_edge_takes_the_units() {
        let identity = StagedSource {
            edge: Some(Boundary::Identity(Monoid::Max)),
            ..source()
        };
        assert_eq!(
            CopyEngine::for_stage(&engines(), &identity),
            CopyEngine::Units
        );
        let zero = StagedSource {
            edge: Some(Boundary::Zero),
            ..source()
        };
        assert_eq!(CopyEngine::for_stage(&engines(), &zero), CopyEngine::Tma);
    }

    /// The TMA engine where one box lands the stage, the copy engine where only a tensor is bound.
    #[test]
    fn tma_where_a_box_lands_and_async_copy_for_a_tensor() {
        assert_eq!(
            CopyEngine::for_stage(&engines(), &source()),
            CopyEngine::Tma
        );
        assert_eq!(
            CopyEngine::for_stage(&engines(), &tensor()),
            CopyEngine::AsyncCopy
        );
    }

    /// Each condition a box lands under, broken, leaves the copy engine.
    #[test]
    fn a_binding_no_box_lands_takes_the_copy_engine() {
        let broken = [
            TensorMapFacts {
                batched: true,
                ..facts()
            },
            TensorMapFacts {
                inner_contiguous: false,
                ..facts()
            },
            TensorMapFacts {
                start_alignment_bytes: 8,
                ..facts()
            },
            TensorMapFacts {
                row_stride_bytes: 24,
                ..facts()
            },
            TensorMapFacts {
                stored_tiles: vec![(K, 8)],
                ..facts()
            },
        ];
        for facts in broken {
            let mapped = StagedSource {
                tensor_map: Some(facts.clone()),
                ..source()
            };
            assert_eq!(
                CopyEngine::for_stage(&engines(), &mapped),
                CopyEngine::AsyncCopy,
                "{facts:?}"
            );
        }
        let wide = StagedSource {
            stage: Space::new(&[(M, 512), (K, 32)]),
            ..source()
        };
        assert_eq!(
            CopyEngine::for_stage(&engines(), &wide),
            CopyEngine::AsyncCopy
        );
    }

    /// The copy engine moves lines of 4, 8 or 16 bytes whole, out of a source it can move them
    /// out of as they lie; any other source takes the units.
    #[test]
    fn the_copy_engine_takes_only_lines_it_moves_whole() {
        let short = StagedSource {
            line_bits: 16,
            ..tensor()
        };
        assert_eq!(CopyEngine::for_stage(&engines(), &short), CopyEngine::Units);
        let reshaped = StagedSource {
            moves_whole_lines: false,
            ..tensor()
        };
        assert_eq!(
            CopyEngine::for_stage(&engines(), &reshaped),
            CopyEngine::Units
        );
    }

    /// A device lacking every Feature an engine reads fills every source by the units.
    #[test]
    fn a_device_lacking_every_feature_fills_by_the_units() {
        let fills = [
            StageFill::AsStored,
            StageFill::Converted,
            StageFill::Decoded { value_bits: 8 },
        ];
        for fill in fills {
            for bound in [source(), tensor()] {
                let filled = StagedSource { fill, ..bound };
                assert_eq!(CopyEngine::for_stage(&bare(), &filled), CopyEngine::Units);
            }
        }
    }
}
