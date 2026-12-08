//! Which engine moves an operand's bytes from where they lie to where they are read
//! ([`CopyEngine`]), chosen by the Lowering alone, once per move ([`CopyEngine::for_move`]): a
//! move's route is its source's memory and its destination's ([`MemoryKind`]). Each engine states
//! what it is ([`Engine`]): the routes it serves, who issues one move ([`Issuer`]), the route a
//! line takes ([`Route`]), and what the device must have; when what it moved has landed
//! ([`Landing`]) follows from those. Each engine is stated in the file of its move: the stage
//! engines under `stage/engine/`, `ldmatrix` beside its load. [`CopyEngine::engine`] is the one
//! place an engine is matched on for what it states.

use cubecl::ir::features::Tma;
use cubecl::ir::{DeviceProperties, ElemType, OpaqueType};

use super::boundary::Boundary;
use super::decline::Decline;
use crate::space::base::Space;
use crate::space::dimension::Dimension;

/// The widths of one copy the async copy engine takes, in bytes: `cp.async` moves 4, 8 or 16.
pub(crate) const ASYNC_COPY_BYTES: [usize; 3] = [4, 8, 16];

/// Every route the units' own loads and stores serve: out of global or shared memory into a stage,
/// a unit's lines or a fragment.
const UNIT_ROUTES: [(MemoryKind, MemoryKind); 8] = [
    (MemoryKind::Global, MemoryKind::Shared),
    (MemoryKind::Global, MemoryKind::Registers),
    (MemoryKind::Global, MemoryKind::OperandFragment),
    (MemoryKind::Global, MemoryKind::AccumulatorFragment),
    (MemoryKind::Shared, MemoryKind::Shared),
    (MemoryKind::Shared, MemoryKind::Registers),
    (MemoryKind::Shared, MemoryKind::OperandFragment),
    (MemoryKind::Shared, MemoryKind::AccumulatorFragment),
];

/// What the units' own loads and stores state.
const SYNC_PER_UNIT: Engine = Engine {
    routes: &UNIT_ROUTES,
    issuer: Issuer::Unit,
    route: Route::Registers,
    present: |_| true,
    moves_element: |_, _| true,
    line_bytes: None,
    reads_in_order: false,
    keeps_line_width: false,
    reads_tensor_map: false,
    box_edge: None,
    stage_alignment: 0,
};

/// What the copy engine states: it reads global memory and writes shared memory, each source line
/// whole into one line of the stage.
const ASYNC_PER_UNIT: Engine = Engine {
    routes: &[(MemoryKind::Global, MemoryKind::Shared)],
    issuer: Issuer::Unit,
    route: Route::MemoryToMemory,
    present: |device: &DeviceProperties| device.features.copy_async,
    moves_element: |_, _| true,
    line_bytes: Some(&ASYNC_COPY_BYTES),
    reads_in_order: true,
    keeps_line_width: true,
    reads_tensor_map: false,
    box_edge: None,
    stage_alignment: 0,
};

/// What the TMA engine states. A box edge is at most CUDA's cap on a descriptor's box dimension,
/// and a stage starts on the span a 128-byte swizzle repeats over, which the engine keys off the
/// address, so a stage's first row takes the first key as the fragment reading it does.
const TMA: Engine = Engine {
    routes: &[(MemoryKind::Global, MemoryKind::Shared)],
    issuer: Issuer::Cube,
    route: Route::MemoryToMemory,
    present: |device: &DeviceProperties| device.features.tma.contains(Tma::Base),
    moves_element: |_, _| true,
    line_bytes: None,
    reads_in_order: false,
    keeps_line_width: false,
    reads_tensor_map: true,
    box_edge: Some(256),
    stage_alignment: 1024,
};

/// The lengths of a line `ldmatrix` reads whole, in bytes: one that divides the 16-byte row a
/// unit addresses, of 16-bit cells.
const LDMATRIX_LINE_BYTES: [usize; 4] = [2, 4, 8, 16];

/// What `ldmatrix` states: it reads shared memory into an operand fragment, 16-bit cells of lines
/// that lie in order, every row it is handed, on a device that offers it for the element.
const LOAD_MATRIX: Engine = Engine {
    routes: &[(MemoryKind::Shared, MemoryKind::OperandFragment)],
    issuer: Issuer::Plane,
    route: Route::AcrossPlane,
    present: |device: &DeviceProperties| !device.features.matmul.ldmatrix.is_empty(),
    moves_element: |device: &DeviceProperties, element: ElemType| {
        element.size() == 2 && device.features.matmul.ldmatrix.contains(&element)
    },
    line_bytes: Some(&LDMATRIX_LINE_BYTES),
    reads_in_order: true,
    keeps_line_width: false,
    reads_tensor_map: false,
    box_edge: None,
    stage_alignment: 0,
};

/// The engine that moves an operand's bytes from its source to its destination: a choice of the
/// Lowering's ([`for_move`](CopyEngine::for_move)), never of its caller's.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum CopyEngine {
    /// Every unit loads its own lines and stores them, through its registers: landed when the move
    /// returns, and a line can be decoded on its way. Serves every route.
    #[default]
    Units,
    /// Every unit hands its own lines to the copy engine (`cp.async`), memory to memory: they land
    /// after the fill returns, as they lie.
    AsyncCopy,
    /// One unit hands the stage's box to the TMA engine through a tensor map
    /// (`cp.async.bulk.tensor`): it lands after the fill returns, counted in bytes.
    Tma,
    /// The plane moves a fragment out of shared memory together (`ldmatrix`), each unit naming
    /// the row it fetches for the others: landed when the load returns.
    LoadMatrix,
}

/// The memory a move reads from or writes to.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MemoryKind {
    /// A buffer the launch binds.
    Global,
    /// A cube's shared memory: a stage.
    Shared,
    /// A unit's registers, one line each ([`StageStorage::Lines`](crate::StageStorage::Lines)).
    Registers,
    /// A plane's registers holding an operand of a matrix instruction.
    OperandFragment,
    /// A plane's registers holding the sum of a matrix instruction.
    AccumulatorFragment,
}

/// What a move does to an operand's values on their way to its destination.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MoveFill {
    /// Copies them as they are stored: values, or the words packed values are stored in.
    AsStored,
    /// Converts each value to the destination's element.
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

/// What the Lowering reads of a move's source to choose the engine that moves it
/// ([`CopyEngine::for_move`]).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct MoveSource {
    /// The memory the source lies in.
    pub memory: MemoryKind,
    /// What the move does to the source's values.
    pub fill: MoveFill,
    /// The bits one line of the source holds.
    pub line_bits: usize,
    /// How the source reads past its edge where it is checked, or past the cells it holds where it
    /// is short of the destination: an identity edge is read only through registers.
    pub edge: Option<Boundary>,
    /// Whether the source's lines are read where they lie, in order: a direct, ungathered window
    /// read through no index.
    pub lies_in_order: bool,
    /// The facts a tensor map over the source would be built from; `None` where the source
    /// cannot be bound as one.
    pub tensor_map: Option<TensorMapFacts>,
}

/// What the Lowering reads of a move's destination to choose the engine that moves into it
/// ([`CopyEngine::for_move`]).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct MoveDestination {
    /// The memory the destination lies in.
    pub memory: MemoryKind,
    /// The cells one move covers: a stage's box, or the window a fragment is loaded out of.
    pub space: Space,
    /// The bits one line of the destination holds: a stage's line, or a fragment's register.
    pub line_bits: usize,
    /// The element the destination holds.
    pub element: ElemType,
}

/// What an engine states about itself: everything a move, its stage and the Lowering choosing an
/// engine ask of it. One per engine, in the file of its move.
#[derive(Clone, Copy, Debug)]
pub struct Engine {
    /// The (source, destination) memories it moves between.
    pub routes: &'static [(MemoryKind, MemoryKind)],
    /// Who issues one move.
    pub issuer: Issuer,
    /// The route a line takes.
    pub route: Route,
    /// Whether a device has the engine. A landing after the fill returns also needs the barrier
    /// it lands on, which [`CopyEngine::runs_on`] asks for every engine.
    pub present: fn(&DeviceProperties) -> bool,
    /// Whether a device moves values of an element through it.
    pub moves_element: fn(&DeviceProperties, ElemType) -> bool,
    /// The line lengths it moves whole, in bytes; `None` for any.
    pub line_bytes: Option<&'static [usize]>,
    /// Whether it reads the source's lines where they lie, in order
    /// ([`MoveSource::lies_in_order`]).
    pub reads_in_order: bool,
    /// Whether each source line lands as one destination line, so both hold as many bits.
    pub keeps_line_width: bool,
    /// Whether it moves a box a tensor map over the source describes
    /// ([`MoveSource::tensor_map`]).
    pub reads_tensor_map: bool,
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
    /// The plane moves one fragment together.
    Plane,
    /// One elected unit moves the whole stage of the cube that owns it.
    Cube,
}

/// The route a line takes from its source to its destination.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Route {
    /// Through a unit's registers, where it can be decoded, padded, scanned or summed.
    Registers,
    /// Memory to memory, as it lies, without a unit touching it.
    MemoryToMemory,
    /// Into the plane's registers as it lies, each unit receiving cells of rows another unit
    /// named.
    AcrossPlane,
}

/// When what an engine moved has landed in its destination.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Landing {
    /// When the move returns: the units, or the plane, wrote the destination themselves.
    OnReturn,
    /// After the fill returns, once each unit's committed copies arrive on the slot's barrier.
    Arrivals,
    /// After the fill returns, once the bytes the issuer announced arrive on the slot's barrier,
    /// through the async proxy.
    Bytes,
}

impl Engine {
    /// When what this engine moved has landed: when the move returns where the units or the plane
    /// wrote it themselves; after, on what the slot's barrier counts, where it went memory to
    /// memory: each unit's arrivals where every unit issued, the bytes the one issuer announced
    /// otherwise.
    pub fn landing(&self) -> Landing {
        match (self.route, self.issuer) {
            (Route::Registers | Route::AcrossPlane, _) => Landing::OnReturn,
            (Route::MemoryToMemory, Issuer::Unit | Issuer::Plane) => Landing::Arrivals,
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

    /// The engines a move may take, in the order the Lowering prefers them: the units last, as
    /// they serve every move.
    const PREFERENCE: [CopyEngine; 4] = [
        CopyEngine::Tma,
        CopyEngine::AsyncCopy,
        CopyEngine::LoadMatrix,
        CopyEngine::Units,
    ];

    /// The engine the Lowering moves `source` into `destination` with on `device`, the first of
    /// TMA, the copy engine, `ldmatrix` and the units that serves the move: one whose routes hold
    /// the move's memories, which the device has for the destination's element, that only a unit's
    /// registers convert, decode or read a monoid's identity past an edge through, that moves the
    /// source's lines whole, that reads them in order where it asks for it, at the destination's
    /// width where it keeps it, and that lands one box of the source's tensor map where it moves
    /// one.
    ///
    /// # Guarantees
    ///
    /// - [`Units`](CopyEngine::Units) for every fill but [`AsStored`](MoveFill::AsStored), for
    ///   every identity edge, and for every move into registers.
    /// - An engine that [`runs_on`](Self::runs_on) `device`.
    /// - [`Tma`](CopyEngine::Tma) only where `source.tensor_map` is stated.
    /// - [`LoadMatrix`](CopyEngine::LoadMatrix) only from shared memory into an operand fragment,
    ///   past no edge.
    pub fn for_move(
        device: &DeviceProperties,
        source: &MoveSource,
        destination: &MoveDestination,
    ) -> CopyEngine {
        Self::PREFERENCE
            .into_iter()
            .find(|engine| engine.serves(device, source, destination))
            .unwrap_or(CopyEngine::Units)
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
            CopyEngine::LoadMatrix => &LOAD_MATRIX,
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

    /// When what this engine moved has landed ([`Engine::landing`]).
    pub(crate) fn landing(self) -> Landing {
        self.engine().landing()
    }

    /// Whether this engine moves `source` into `destination` on `device`, as
    /// [`for_move`](Self::for_move) states.
    fn serves(
        self,
        device: &DeviceProperties,
        source: &MoveSource,
        destination: &MoveDestination,
    ) -> bool {
        let engine = self.engine();
        engine.routes.contains(&(source.memory, destination.memory))
            && self.runs_on(device).is_ok()
            && (engine.moves_element)(device, destination.element)
            && self.passes_values(source.fill)
            && source.edge.is_none_or(|edge| self.fills_past(edge))
            && self.moves_lines(source.line_bits).is_ok()
            && (!engine.reads_in_order || source.lies_in_order)
            && (!engine.keeps_line_width || source.line_bits == destination.line_bits)
            && (!engine.reads_tensor_map || Self::box_lands(source, destination))
    }

    /// Whether this engine fills a destination past a source edge that reads as `boundary` says:
    /// through a unit's registers whatever it reads; memory to memory with zero, never a monoid's
    /// identity; across the plane not at all, as `ldmatrix` reads every row it is handed.
    fn fills_past(self, boundary: Boundary) -> bool {
        match (self.route(), boundary) {
            (Route::Registers, _) | (Route::MemoryToMemory, Boundary::Zero | Boundary::Clamp) => {
                true
            }
            (Route::MemoryToMemory, Boundary::Identity(_)) | (Route::AcrossPlane, _) => false,
        }
    }

    /// Whether this engine moves values `fill` changes: only through a unit's registers.
    fn passes_values(self, fill: MoveFill) -> bool {
        fill == MoveFill::AsStored || self.route() == Route::Registers
    }

    /// Whether one box of a tensor map over `source` lands `destination`.
    fn box_lands(source: &MoveSource, destination: &MoveDestination) -> bool {
        source
            .tensor_map
            .as_ref()
            .is_some_and(|facts| facts.lands(&destination.space))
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
    use crate::algebra::monoid::Monoid;
    use cubecl::ir::FloatKind;
    use cubecl::ir::features::Tma;

    /// A device with no copy engine, no TMA and no barrier type.
    fn bare() -> DeviceProperties {
        crate::test_scope::bare_device()
    }

    const HALF: ElemType = ElemType::Float(FloatKind::F16);

    /// [`bare`] with both stage engines, the barrier their copies land on, and `ldmatrix` for
    /// halves.
    fn engines() -> DeviceProperties {
        let mut device = bare();
        device.features.copy_async = true;
        device.features.tma.insert(Tma::Base);
        device.features.types.opaque.insert(OpaqueType::Barrier);
        device.features.matmul.ldmatrix.insert(HALF);
        device
    }

    /// Who issues a move decides who meets on the slot's barrier: every unit, or the one that
    /// announced the box's bytes; `ldmatrix` is the plane's.
    #[test]
    fn the_units_issue_their_own_lines_and_tma_the_whole_stage() {
        for engine in [CopyEngine::Units, CopyEngine::AsyncCopy] {
            assert_eq!(engine.issuer(), Issuer::Unit, "{engine:?}");
        }
        assert_eq!(CopyEngine::Tma.issuer(), Issuer::Cube);
        assert_eq!(CopyEngine::LoadMatrix.issuer(), Issuer::Plane);
    }

    /// A line through the registers, or across the plane, lands with the move; one moved memory to
    /// memory lands on each unit's arrivals where every unit issued, on the announced bytes where
    /// one did.
    #[test]
    fn the_landing_follows_from_the_path_and_the_issuer() {
        assert_eq!(CopyEngine::Units.landing(), Landing::OnReturn);
        assert_eq!(CopyEngine::LoadMatrix.landing(), Landing::OnReturn);
        assert_eq!(CopyEngine::AsyncCopy.landing(), Landing::Arrivals);
        assert_eq!(CopyEngine::Tma.landing(), Landing::Bytes);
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

    /// A destination filled through the registers reads the identity past the edge as the operand
    /// does; an engine moving memory to memory can only zero it, and `ldmatrix` fills nothing.
    #[test]
    fn an_identity_edge_is_filled_only_through_the_registers() {
        let identity = Boundary::Identity(Monoid::Max);
        assert!(CopyEngine::Units.fills_past(identity));
        for engine in [CopyEngine::AsyncCopy, CopyEngine::Tma] {
            assert!(!engine.fills_past(identity), "{engine:?}");
            assert!(engine.fills_past(Boundary::Zero), "{engine:?}");
        }
        assert!(!CopyEngine::LoadMatrix.fills_past(Boundary::Zero));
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

    /// A plain `f16` source in global memory, in lines of 16 bytes that lie in order, moved as it
    /// is stored, its edges unchecked, bound as a tensor map that lands [`stage`].
    fn source() -> MoveSource {
        MoveSource {
            memory: MemoryKind::Global,
            fill: MoveFill::AsStored,
            line_bits: 128,
            edge: None,
            lies_in_order: true,
            tensor_map: Some(facts()),
        }
    }

    /// A `[64, 32]` stage of `f16` in lines of 16 bytes.
    fn stage() -> MoveDestination {
        MoveDestination {
            memory: MemoryKind::Shared,
            space: Space::new(&[(M, 64), (K, 32)]),
            line_bits: 128,
            element: HALF,
        }
    }

    /// The engine the Lowering fills [`stage`] out of `source` with on `device`.
    fn staged(device: &DeviceProperties, source: &MoveSource) -> CopyEngine {
        CopyEngine::for_move(device, source, &stage())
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
    fn tensor() -> MoveSource {
        MoveSource {
            tensor_map: None,
            ..source()
        }
    }

    /// A fill that decodes or converts passes each line through a unit's registers, whatever
    /// engine the device has.
    #[test]
    fn a_converting_fill_takes_the_units_on_a_tma_device() {
        for fill in [MoveFill::Converted, MoveFill::Decoded { value_bits: 16 }] {
            let filled = MoveSource { fill, ..source() };
            assert_eq!(staged(&engines(), &filled), CopyEngine::Units);
        }
    }

    /// An engine moving memory to memory fills past the edge with zero, never an identity.
    #[test]
    fn an_identity_edge_takes_the_units() {
        let identity = MoveSource {
            edge: Some(Boundary::Identity(Monoid::Max)),
            ..source()
        };
        assert_eq!(staged(&engines(), &identity), CopyEngine::Units);
        let zero = MoveSource {
            edge: Some(Boundary::Zero),
            ..source()
        };
        assert_eq!(staged(&engines(), &zero), CopyEngine::Tma);
    }

    /// The TMA engine where one box lands the stage, the copy engine where only a tensor is bound.
    #[test]
    fn tma_where_a_box_lands_and_async_copy_for_a_tensor() {
        assert_eq!(staged(&engines(), &source()), CopyEngine::Tma);
        assert_eq!(staged(&engines(), &tensor()), CopyEngine::AsyncCopy);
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
            let mapped = MoveSource {
                tensor_map: Some(facts.clone()),
                ..source()
            };
            assert_eq!(
                staged(&engines(), &mapped),
                CopyEngine::AsyncCopy,
                "{facts:?}"
            );
        }
        let wide = MoveDestination {
            space: Space::new(&[(M, 512), (K, 32)]),
            ..stage()
        };
        assert_eq!(
            CopyEngine::for_move(&engines(), &source(), &wide),
            CopyEngine::AsyncCopy
        );
    }

    /// The copy engine moves lines of 4, 8 or 16 bytes whole, out of a source it can move them
    /// out of as they lie; any other source takes the units.
    #[test]
    fn the_copy_engine_takes_only_lines_it_moves_whole() {
        let short = MoveSource {
            line_bits: 16,
            ..tensor()
        };
        assert_eq!(staged(&engines(), &short), CopyEngine::Units);
        let gathered = MoveSource {
            lies_in_order: false,
            ..tensor()
        };
        assert_eq!(staged(&engines(), &gathered), CopyEngine::Units);
        let relined = MoveDestination {
            line_bits: 64,
            ..stage()
        };
        assert_eq!(
            CopyEngine::for_move(&engines(), &tensor(), &relined),
            CopyEngine::Units
        );
    }

    /// Only the units write a unit's registers or read a stage into another: the stage engines
    /// read global memory and write shared memory.
    #[test]
    fn a_move_off_the_stage_route_takes_the_units() {
        let lines = MoveDestination {
            memory: MemoryKind::Registers,
            ..stage()
        };
        assert_eq!(
            CopyEngine::for_move(&engines(), &tensor(), &lines),
            CopyEngine::Units
        );
        let restaged = MoveSource {
            memory: MemoryKind::Shared,
            ..tensor()
        };
        assert_eq!(staged(&engines(), &restaged), CopyEngine::Units);
    }

    /// A stage of `f16` in lines of 16 bytes, its window covering the fragment.
    fn window() -> MoveSource {
        MoveSource {
            memory: MemoryKind::Shared,
            tensor_map: None,
            ..source()
        }
    }

    /// An `A` or `B` fragment of `f16` held in 32-bit registers.
    fn operand() -> MoveDestination {
        MoveDestination {
            memory: MemoryKind::OperandFragment,
            space: Space::new(&[(M, 16), (K, 16)]),
            line_bits: 32,
            element: HALF,
        }
    }

    /// `ldmatrix` loads an operand fragment of halves out of a stage that holds them in order, in
    /// lines that divide its 16-byte row, on a device that offers it for halves.
    #[test]
    fn ldmatrix_loads_an_operand_out_of_a_stage() {
        for line_bits in [16, 32, 64, 128] {
            let lines = MoveSource {
                line_bits,
                ..window()
            };
            assert_eq!(
                CopyEngine::for_move(&engines(), &lines, &operand()),
                CopyEngine::LoadMatrix,
                "{line_bits}"
            );
        }
    }

    /// Each condition `ldmatrix` loads under, broken, leaves the units' reads.
    #[test]
    fn a_fragment_ldmatrix_cannot_read_takes_the_units() {
        let sources = [
            MoveSource {
                memory: MemoryKind::Global,
                ..window()
            },
            MoveSource {
                lies_in_order: false,
                ..window()
            },
            MoveSource {
                fill: MoveFill::Decoded { value_bits: 16 },
                ..window()
            },
            MoveSource {
                edge: Some(Boundary::Zero),
                ..window()
            },
            MoveSource {
                line_bits: 256,
                ..window()
            },
        ];
        for source in sources {
            assert_eq!(
                CopyEngine::for_move(&engines(), &source, &operand()),
                CopyEngine::Units,
                "{source:?}"
            );
        }
        let destinations = [
            MoveDestination {
                memory: MemoryKind::AccumulatorFragment,
                ..operand()
            },
            MoveDestination {
                element: ElemType::Float(FloatKind::F32),
                ..operand()
            },
        ];
        for destination in destinations {
            assert_eq!(
                CopyEngine::for_move(&engines(), &window(), &destination),
                CopyEngine::Units,
                "{destination:?}"
            );
        }
        assert_eq!(
            CopyEngine::for_move(&bare(), &window(), &operand()),
            CopyEngine::Units
        );
    }

    /// A device lacking every Feature an engine reads fills every source by the units.
    #[test]
    fn a_device_lacking_every_feature_fills_by_the_units() {
        let fills = [
            MoveFill::AsStored,
            MoveFill::Converted,
            MoveFill::Decoded { value_bits: 8 },
        ];
        for fill in fills {
            for bound in [source(), tensor()] {
                let filled = MoveSource { fill, ..bound };
                assert_eq!(staged(&bare(), &filled), CopyEngine::Units);
            }
        }
    }
}
