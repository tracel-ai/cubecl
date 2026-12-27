//! An operand as a single launch argument: its values, a buffer or a TMA tensor map, its comptime
//! [`TileSpec`], the element it serves them at, the runtime half of its projection, and what its
//! values are read through: the table that places them, the table they index and the scales they
//! are under, each a [`TileTensor`] of its own.

use crate::tile::held::Held;
use std::marker::PhantomData;
use std::sync::Arc;

use cubecl::frontend::{
    AsMutExpand, AsRefExpand, CubeDebug, ExpandTypeClone, IntoExpand, PlaceExpand,
};
use cubecl::frontend::{buffer_len::expand_buffer_length_native, slice};
use cubecl::ir::pliron::value::Value;
use cubecl::ir::{ElemType, Scope, types::VectorType};
use cubecl::prelude::*;
use cubecl_std::tensor::{
    layout::{CoordsDyn, VirtualLayout, VirtualLayoutExpand},
    view::launch::{VirtualViewLayoutCompilationArg, VirtualViewLayoutLaunch},
};

use crate::launch::arg::last_arrival;
use crate::launch::arg::last_arrival::LastArrival;
use crate::launch::arg::relay;
use crate::launch::arg::relay::Relay;
use crate::launch::arg::tma;
use crate::launch::arg::tma::{TmaBox, TmaCoordinates};
use crate::layout::paging::base::Paging;
use crate::layout::projection::base::Projection;
use crate::operand::boundary::Boundary;
use crate::operand::decline::Decline;
use crate::operand::packing::Field;
use crate::operand::packing::Packing;
use crate::space::base::Space;
use crate::space::coords::{Coords, CoordsExpand};
use crate::space::dimension::Dimension;
use crate::space::partition::base::{Partitioning, PartitioningExpand};
use crate::space::walk::portion::Portion;
use crate::spec::base::TileSpec;
use crate::spec::indexing::Indexing;
use crate::tile::base::{Tile, TileExpand};
use crate::tile::index::IndexTable;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::global::GlobalOperand;
use crate::tile::kind::memory::tma::TmaData;
use crate::tile::kind::procedural::kind::{Procedural, ProceduralExpand};
use crate::tile::placement::Placement;

/// An operand as a single launch argument: its values, a buffer or a TMA tensor map, its comptime
/// [`TileSpec`], the element its buffer holds, and the scales they are read under.
///
/// The element is data the argument carries, stated where the operand is bound
/// ([`TileTensorLaunch::new`]), not a type of the kernel's: what the buffer holds, `width` of them
/// a line. A packed buffer holds `u32` words, its spec's packing naming the fields in them; a
/// reader decodes them into the element it asks for ([`Tile::dequantized`]), or `f32` where it asks
/// for none.
///
/// Scales are levels innermost first, so each covers more than the one inside it: NVFP4's values
/// carry their block scales, which carry the per-tensor scale. A level bound as
/// [words](TileSpec::words) is words of block scales, each naming its field, which only the
/// block-scaled instruction reads whole; any other, a packed one included, is scales read as
/// numbers.
///
/// Values stored as indices ([`Field::Index`]) read through the table they index, their codebook
/// ([`TileTensorLaunch::codebook`]); a gather's runtime coefficients and offsets
/// ([`TileTensorLaunch::runtime_map`]) ride the argument too, as does the table that places their
/// windows ([`TileTensorLaunch::indexed`]), a routed product's experts or a pool's pages. A kernel
/// serves every operand the same way, with [`tile`](TileTensor::tile).
///
/// # Guarantees
///
/// Only [`tile_mut`](TileTensor::tile_mut), [`last_arrival`](TileTensor::last_arrival) and
/// [`relay`](TileTensor::relay), which take `&mut self`, hand out a writable view, and
/// [`lines`](TileTensor::lines) under its Assumption; [`tile`](TileTensor::tile) serves read-only
/// and refuses a write as the kernel expands. The launch declares written exactly the operands
/// taken by `&mut`, and a launch that fails before it runs, a kernel refused as it expands above
/// all, fails the reads of only the buffers it declares written: an output written through `&`
/// would be read back as whatever its allocation held. The tables an operand is read through,
/// its codebook and the table placing its windows, are read-only whichever way it is taken.
pub struct TileTensor<'a> {
    _values: PhantomData<&'a ()>,
}

#[cube]
impl<'a> TileTensor<'a> {
    /// The spec this operand was bound under, known as the kernel expands.
    pub fn spec(&self) -> comptime_type!(TileSpec) {
        intrinsic!(|_| self.spec.clone())
    }

    /// The element its buffer holds, known as the kernel expands: its values', or the `u32` words
    /// a packed buffer stores its fields in.
    pub fn element(&self) -> comptime_type!(ElemType) {
        intrinsic!(|_| self.element)
    }

    /// Serve the operand as a read-only [`Tile`] over the kernel's one `partitioning`, under its
    /// scales.
    pub fn tile(&self, partitioning: &Partitioning) -> Tile {
        intrinsic!(|scope| self.served(scope, partitioning, false))
    }

    /// [`tile`](TileTensor::tile), written: the operand's values and scales may be stored into.
    pub fn tile_mut(&mut self, partitioning: &Partitioning) -> Tile {
        intrinsic!(|scope| self.served(scope, partitioning, true))
    }

    /// The buffer as lines of `V` of `E`: what a write that adds into a line reads and writes it
    /// as.
    ///
    /// # Assumptions
    ///
    /// The operand is a tensor, not a tensor map, bound at the element `E` and the width `V`, and
    /// the kernel writes through these lines only where it takes the operand by `&mut`.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where its Assumption is broken.
    pub fn lines<E: Numeric, V: Size>(&self) -> &'a Tensor<Vector<E, V>> {
        intrinsic!(|scope| self.lines_of::<E, V>(scope))
    }

    /// This operand as the slots of a [`LastArrival`] at the `i`-th box `portion` touches, under
    /// `partitioning`, whose cube level shares its steps ([`shared_by`](crate::Levels::shared_by)). The
    /// operand is laid out as [`Partitioning::arrival_slots`] says for its dimensions.
    pub fn last_arrival<'t, V: Size>(
        &mut self,
        partitioning: &Partitioning,
        portion: &Portion,
        i: usize,
        arrivals: &'t [Atomic<u32>],
    ) -> LastArrival<'t> {
        last_arrival::last_arrival::<V>(self, partitioning, portion, i, arrivals)
    }

    /// This operand as the carry of a [`Relay`]: the box the cubes splitting the contraction along
    /// its [`across`](crate::Levels::across) dimension take their turns at, under `partitioning`, whose
    /// first level is the cube level. `turns` arrives holding zero and is left holding zero.
    pub fn relay<'t, V: Size>(
        &mut self,
        partitioning: &Partitioning,
        turns: &'t [Atomic<u32>],
    ) -> Relay<'t> {
        relay::relay::<V>(self, partitioning, turns)
    }
}

/// A buffer of values, served at `E`, its projection's runtime half `coefficients` and `offsets`,
/// written only where `writable`.
#[cube]
fn buffer_tile<E: Numeric>(
    tensor: &Tensor<E>,
    partitioning: &Partitioning,
    coefficients: Coords<u32>,
    offsets: Coords<i32>,
    #[comptime] spec: TileSpec,
    #[comptime] writable: bool,
) -> Tile {
    let space = comptime!(partitioning.clone());
    GlobalOperand::gathered(tensor, space.space(), spec, coefficients, offsets, writable)
        .tile::<E>(space.levels().to_vec())
}

/// A codebook's table, `entries` long along its one dimension, outside the kernel's space.
#[cube]
fn table_tile<E: Numeric>(
    tensor: &Tensor<E>,
    #[comptime] entries: usize,
    #[comptime] spec: TileSpec,
) -> Tile {
    let space = comptime!(Space::new(&[(spec.dimensions()[0], entries)]));
    GlobalOperand::tensor(tensor, space.clone(), spec).tile::<E>(comptime!(Vec::new()))
}

/// [`buffer_tile`] over a pool of pages, read as the sequences `table` names.
#[cube]
fn paged_tile<E: Numeric>(
    tensor: &Tensor<E>,
    table: &Tensor<u32>,
    partitioning: &Partitioning,
    #[comptime] spec: TileSpec,
) -> Tile {
    let space = comptime!(partitioning.clone());
    GlobalOperand::paged(tensor, table, space.space().clone(), spec)
        .tile::<E>(space.levels().to_vec())
}

/// A tensor map, served as a TMA-filled tile, stored into only where `writable`.
#[cube]
fn tensor_map_tile<E: Numeric>(
    map: TensorMap<E, Tiled>,
    layout: VirtualLayout<CoordsDyn, Sequence<i32>>,
    partitioning: &Partitioning,
    #[comptime] spec: TileSpec,
    #[comptime] width: usize,
    #[comptime] writable: bool,
) -> Tile {
    let space = comptime!(partitioning.clone());
    let own = space.space().subspace(spec.dimensions());
    let data = TmaData::from_tensor_map(map, layout, own.rank(), &spec, width, writable);
    Tile::new::<E>(
        TileKind::new_TmaGmem(data),
        comptime!(Placement::root(own.clone(), space.levels().to_vec())),
    )
}

/// The device side of a [`TileTensor`].
#[derive(Clone)]
pub struct TileTensorExpand<'a> {
    values: ValuesExpand<'a>,
    spec: TileSpec,
    /// The element the buffer holds.
    element: ElemType,
    /// What the values are multiplied by ([`Tile::mul`]), read in order from the innermost
    /// level.
    scales: Vec<TileTensorExpand<'static>>,
    /// The table that places the values' windows, and what its entry places ([`Indexing`]).
    index: Option<(Box<TileTensorExpand<'static>>, Indexing)>,
    /// The table the values index, where they are stored as indices.
    codebook: Option<Box<TileTensorExpand<'static>>>,
    /// The projection's dynamic coefficients and divisors, then its dynamic offsets.
    runtime_map: (CoordsExpand<u32>, CoordsExpand<i32>),
}

/// The device side of the values: a buffer, kept also as it was declared for
/// [`lines`](TileTensor::lines), or a tensor map and the layout landing a position in it.
#[derive(Clone)]
enum ValuesExpand<'a> {
    Tensor {
        /// The values, kept at [`Held`] and named at their element where a tile reads them.
        tensor: &'a TensorExpand<Held>,
        buffer: Value,
        meta: TensorMetaExpand,
        width: usize,
    },
    TensorMap {
        map: Value,
        layout: VirtualLayoutExpand<CoordsDyn, Sequence<i32>>,
        width: usize,
    },
    One,
    Scalar(NativeExpand<f32>),
}

impl<'a> TileTensorExpand<'a> {
    /// The spec this operand was bound under, read inside `comptime!`.
    pub fn spec(&self) -> &TileSpec {
        &self.spec
    }

    /// The element its buffer holds, read inside `comptime!`.
    pub fn element(&self) -> ElemType {
        self.element
    }
}

impl<'a> TileTensorExpand<'a> {
    /// The buffer as lines of `V` of `E`, declared for the kernel; panics where
    /// [`lines`](TileTensor::lines)' Assumption is broken.
    fn lines_of<E: Numeric, V: Size>(&self, scope: &Scope) -> &'a TensorExpand<Vector<E, V>> {
        let ValuesExpand::Tensor {
            buffer,
            meta,
            width: bound,
            ..
        } = &self.values
        else {
            panic!("TileTensor::lines: a tensor map has no lines to add into")
        };
        let named = E::elem_type(scope);
        assert_eq!(
            named, self.element,
            "TileTensor::lines: the buffer is bound at {}, not {named}",
            self.element
        );
        let width = V::__expand_value(scope);
        assert_eq!(
            width, *bound,
            "TileTensor::lines: the buffer is bound {bound} wide, not {width}"
        );
        let len = expand_buffer_length_native(scope, *buffer);
        let lines = slice::from_raw_parts::<Vector<E, V>>(
            scope,
            *buffer,
            0usize.into_expand(scope),
            len.into(),
        );
        scope.create_kernel_ref(TensorExpand::__expand_from_parts(*meta, lines))
    }

    /// The operand as a tile, its values and scales written only where `writable`.
    fn served(
        &self,
        scope: &Scope,
        partitioning: &PartitioningExpand,
        writable: bool,
    ) -> TileExpand {
        let values = self.values_tile(scope, partitioning, writable);
        let values = self.looking_up(scope, values);
        let values = self.indexing(scope, values, partitioning);
        self.scaling(scope, values, partitioning, writable)
    }

    /// The values alone, under none of their scales: read through their table where they are a
    /// pool of pages, where they lie otherwise. A pool is read-only: it is written where it lies.
    fn values_tile(
        &self,
        scope: &Scope,
        partitioning: &PartitioningExpand,
        writable: bool,
    ) -> TileExpand {
        let _held = scope.define_type::<Held>(self.element);
        match &self.values {
            ValuesExpand::Tensor { tensor, meta, .. } => {
                self.buffer_tile(scope, tensor, *meta, partitioning, writable)
            }
            ValuesExpand::TensorMap { map, layout, width } => tensor_map_tile::expand::<Held>(
                scope,
                (*map).into(),
                layout.clone(),
                partitioning,
                self.spec.clone(),
                *width,
                writable,
            ),
            ValuesExpand::One => Procedural::__expand_one_tile(scope),
            ValuesExpand::Scalar(value) => {
                ProceduralExpand::scalar_tile::<f32>(scope, value.clone())
            }
        }
    }

    /// The values of `tensor`, its metadata `meta`, read through their table where they are a
    /// pool of pages, where they lie otherwise.
    fn buffer_tile(
        &self,
        scope: &Scope,
        tensor: &TensorExpand<Held>,
        meta: TensorMetaExpand,
        partitioning: &PartitioningExpand,
        writable: bool,
    ) -> TileExpand {
        let tensor = scope.create_kernel_ref(TensorExpand::<Held>::__expand_from_parts(
            meta,
            tensor.expand.into(),
        ));
        match (&self.spec.paging(), &self.index) {
            (Some(_), Some((table, _))) => self.paged_tile(scope, tensor, table, partitioning),
            _ => self.lying_tile(scope, tensor, partitioning, writable),
        }
    }

    /// The values of `tensor` where they lie, through the runtime map.
    fn lying_tile(
        &self,
        scope: &Scope,
        tensor: &TensorExpand<Held>,
        partitioning: &PartitioningExpand,
        writable: bool,
    ) -> TileExpand {
        let (coefficients, offsets) = self.runtime_map.clone();
        buffer_tile::expand::<Held>(
            scope,
            tensor,
            partitioning,
            coefficients,
            offsets,
            self.spec.clone(),
            writable,
        )
    }

    /// The pool of pages `tensor`, read as the sequences `table` names.
    fn paged_tile(
        &self,
        scope: &Scope,
        tensor: &TensorExpand<Held>,
        table: &TileTensorExpand<'static>,
        partitioning: &PartitioningExpand,
    ) -> TileExpand {
        let ValuesExpand::Tensor {
            tensor: pages,
            meta,
            ..
        } = &table.values
        else {
            unreachable!("TileTensorLaunch::indexed binds its table as a buffer")
        };
        let pages = scope.create_kernel_ref(TensorExpand::<u32>::__expand_from_parts(
            *meta,
            pages.expand.into(),
        ));
        paged_tile::expand::<Held>(scope, tensor, pages, partitioning, self.spec.clone())
    }

    /// `values` read through the table they index, where they are stored as indices.
    fn looking_up(&self, scope: &Scope, values: TileExpand) -> TileExpand {
        let Some(table) = &self.codebook else {
            return values;
        };
        let ValuesExpand::Tensor { tensor, meta, .. } = &table.values else {
            unreachable!("TileTensorLaunch::codebook binds a buffer")
        };
        let Packing::Packed {
            field: Field::Index { bits },
        } = self.spec.packing()
        else {
            unreachable!("TileTensorLaunch::codebook binds values stored as indices")
        };
        let _held = scope.define_type::<Held>(table.element);
        let entries = scope.create_kernel_ref(TensorExpand::<Held>::__expand_from_parts(
            *meta,
            tensor.expand.into(),
        ));
        let table = table_tile::expand::<Held>(scope, entries, 1 << bits, table.spec.clone());
        values.__expand_lookup_method(scope, &table)
    }

    /// `values` carrying the table that places their windows, where the operand has one: read at
    /// the first level of `partitioning` that cuts the table's keys ([`Indexing::read_at`]), or
    /// now, at its first entry, where none does. A pool of pages reads its table as each window
    /// is cut and each line is offset ([`values_tile`](Self::values_tile)), so holds none here.
    fn indexing(
        &self,
        scope: &Scope,
        values: TileExpand,
        partitioning: &PartitioningExpand,
    ) -> TileExpand {
        let Some((table, indexing)) = &self.index else {
            return values;
        };
        if self.spec.paging().is_some() {
            return values;
        }
        let keys = table.spec.dimensions().to_vec();
        let read_at = indexing
            .read_at(&keys, partitioning.levels())
            .unwrap_or_else(|decline| panic!("{decline}"));
        let ValuesExpand::Tensor { tensor, meta, .. } = &table.values else {
            panic!("{}", Decline::IndexTableNotU32)
        };
        let entries = scope.create_kernel_ref(TensorExpand::<u32>::__expand_from_parts(
            *meta,
            tensor.expand.into(),
        ));
        let table = IndexTable::__expand_new(scope, entries, keys, indexing.clone());
        let values = values.__expand_with_index_method(scope, table);
        match read_at {
            Some(_) => values,
            None => values.__expand_indexed_whole_method(scope),
        }
    }

    /// `values` under these scales, a tile carrying its own scales in turn. A tensor map's values
    /// land in a stage as they lie, so a stage keeps the scales on them beside them, whatever the
    /// scales are: words of block scales, block scales packed in words, or each scale alone
    /// ([`Tile::scales_kept_beside`]). A scale above them leaves the operand for the sum
    /// (`Tile::factor`) before the stage is filled, and staging checks what is left.
    fn scaling(
        &self,
        scope: &Scope,
        values: TileExpand,
        partitioning: &PartitioningExpand,
        writable: bool,
    ) -> TileExpand {
        let scaled = self.scales.iter().fold(values, |values, scale| {
            values.__expand_mul_method(scope, &scale.served(scope, partitioning, writable))
        });
        match self.values {
            ValuesExpand::TensorMap { .. } => scaled.__expand_scales_kept_beside_method(scope),
            ValuesExpand::Tensor { .. } | ValuesExpand::One | ValuesExpand::Scalar(_) => scaled,
        }
    }
}

/// The host side of a [`TileTensor`]: an operand bound for one launch, with the tables and the
/// scales it is read through. The kernel compiles with the spec its launch was settled with,
/// shared rather than copied.
pub struct TileTensorLaunch {
    values: ValuesLaunch,
    spec: Arc<TileSpec>,
    element: ElemType,
    /// The levels of scales the values are read under ([`scales`](Self::scales)), added at the
    /// end and read in order from the innermost.
    scales: Vec<TileTensorLaunch>,
    index: Option<(Box<TileTensorLaunch>, Indexing)>,
    codebook: Option<Box<TileTensorLaunch>>,
    /// The projection's dynamic coefficients and divisors, then its dynamic offsets: an Arrival
    /// Usage each, handed to the kernel in order.
    runtime_map: (Vec<u32>, Vec<i32>),
    /// Whether this operand's global buffer (and any attached non-scalar scale buffers) uses
    /// evict-first streaming global loads.
    streaming: bool,
}

/// The host side of the values: a tensor and the width it is bound at, or a tensor map, boxed for
/// being several times a tensor's size, its layout and the width a stage it fills is read at.
enum ValuesLaunch {
    Tensor {
        tensor: TensorArg,
        width: usize,
    },
    TensorMap {
        map: Box<TensorMapArg<Tiled>>,
        layout: VirtualViewLayoutLaunch<CoordsDyn, Sequence<i32>, TensorMapArg<Tiled>>,
        width: usize,
    },
    One,
    Scalar(f32),
}

impl TileTensorLaunch {
    /// `tensor`, holding `element`, bound `width` wide, as `spec` reads it, under no scales.
    pub fn new(tensor: TensorArg, element: ElemType, width: usize, spec: TileSpec) -> Self {
        Self::of(ValuesLaunch::Tensor { tensor, width }, element, spec)
    }

    /// This tensor map with the stage it fills read `width` values a line: the engine lands a box
    /// as bytes, whatever the line its readers take, so a stage of a tensor map is as wide as
    /// they read it, not one value a line.
    ///
    /// # Panics
    ///
    /// On anything but a tensor map: a tensor's width is the one it is bound at
    /// ([`new`](Self::new)).
    pub fn served_wide(mut self, width: usize) -> Self {
        match &mut self.values {
            ValuesLaunch::TensorMap { width: served, .. } => *served = width,
            ValuesLaunch::Tensor { .. } | ValuesLaunch::One | ValuesLaunch::Scalar(_) => {
                panic!("TileTensorLaunch::served_wide: only a tensor map states its width")
            }
        }
        self
    }

    /// These values, stored as indices ([`Field::Index`]), read as the entries of `table` they
    /// name: a plain one-axis buffer of at least an entry per index, read one value a line.
    ///
    /// # Errors
    ///
    /// The [`Decline`] for values not stored as indices, or a table that is not a plain one-axis
    /// buffer holding an entry for every index.
    pub fn codebook(mut self, table: TileTensorLaunch) -> Result<Self, Decline> {
        let Packing::Packed {
            field: Field::Index { bits },
        } = self.spec.packing()
        else {
            return Err(Decline::CodebookOfValuesNotIndices);
        };
        let Some(tensor) = table.plain_table() else {
            return Err(Decline::CodebookTableNotPlain);
        };
        let one_axis = tensor.shape().len() == 1
            && table.spec.dimensions().len() == 1
            && table.codebook.is_none();
        if !one_axis {
            return Err(Decline::CodebookTableNotPlain);
        }
        let entries = tensor.shape()[0];
        if entries < 1 << bits {
            return Err(Decline::CodebookTableShort { entries, bits });
        }
        self.codebook = Some(Box::new(table));
        Ok(self)
    }

    /// These values read through their projection's runtime half: a value for each of its dynamic
    /// coefficients and divisors (`Scale::Dynamic`, `Divisor::Dynamic`), physical axis major, each
    /// dimension's divisor last, and for each of its dynamic offsets (`Offset::Dynamic`).
    ///
    /// # Assumptions
    ///
    /// The lengths match the projection's dynamic terms; only that is checked, as the kernel
    /// expands.
    pub fn runtime_map(mut self, coefficients: Vec<u32>, offsets: Vec<i32>) -> Self {
        self.runtime_map = (coefficients, offsets);
        self
    }

    /// This tensor map's cells read as the words `field` values are packed in, eight `e2m1` to
    /// a word: what a TMA engine moves of a packed operand, which a stage holds as it lies.
    /// The device's decode strategy for `field` is resolved during kernel lowering.
    ///
    /// # Panics
    ///
    /// On an argument that is not a tensor map of `u32` words.
    pub fn packed(mut self, field: impl Into<Field>) -> Self {
        assert!(
            matches!(self.values, ValuesLaunch::TensorMap { .. })
                && self.element == u32::elem_type_native(),
            "TileTensorLaunch::packed: a tensor map of u32 words is read as packed values, and \
             this is not one"
        );
        *Arc::make_mut(&mut self.spec).packing_mut() = Packing::Packed {
            field: field.into(),
        };
        self
    }

    /// This tensor map of `u32` words read as words (`Packing::Words`) of `field`, several to a
    /// word along the dimension they scale: what a TMA engine moves of block scales a block-scaled
    /// instruction takes a word at a time, which a stage holds as they lie.
    ///
    /// # Panics
    ///
    /// On an argument that is not a tensor map of `u32` words.
    pub fn words(mut self, field: impl Into<Field>) -> Self {
        assert!(
            matches!(self.values, ValuesLaunch::TensorMap { .. })
                && self.element == u32::elem_type_native(),
            "TileTensorLaunch::words: a tensor map of u32 words is read as words of scales, and \
             this is not one"
        );
        *Arc::make_mut(&mut self.spec).packing_mut() = Packing::Words {
            field: field.into(),
        };
        self
    }

    /// These values multiplied by `scale`, outside what they are multiplied by already
    /// ([`Tile::mul`]): words of block scales where `scale` is bound as [words](TileSpec::words),
    /// scales read as numbers otherwise. `c.scales(g).scales(t)` is `((c, g), t)`, which
    /// [`Tile::factor`] takes `t` out of, and `c.scales(g.scales(t))` is `(c, (g, t))`.
    ///
    /// # Panics
    ///
    /// Where these values are a pool of pages already and `scale` spans it unpaged: the table pages
    /// the scales stated before it.
    pub fn scales(mut self, scale: TileTensorLaunch) -> Self {
        if let Some(&paging) = self.spec.paging() {
            assert!(
                !scale.lies_unpaged((paging.sequence, paging.position)),
                "TileTensorLaunch::scales: a pool's scales are stated before its table"
            );
        }
        self.scales.push(scale);
        self
    }

    /// Mark this operand's global buffer and any attached non-scalar scale buffers for
    /// evict-first streaming global loads, avoiding cache pollution when elements are read once.
    ///
    /// Tensor maps, procedural ones, 0-dimension per-tensor scales, codebooks, and index tables
    /// remain unstreamed.
    pub fn streaming(self) -> Self {
        self.with_streaming(true)
    }

    /// [`streaming`](Self::streaming) toggled by `streaming`.
    pub fn with_streaming(mut self, streaming: bool) -> Self {
        self.streaming = streaming;
        self
    }

    /// An operand that is one everywhere, along no dimension, bound to no buffer: what values that
    /// keep every scale they carry are multiplied by, for a kernel that factors them
    /// ([`Tile::factor`]).
    pub fn one() -> Self {
        Self::of(
            ValuesLaunch::One,
            f32::elem_type_native(),
            TileSpec::direct(&[]),
        )
    }

    /// An operand that is `value` everywhere, along no dimension, passed as a runtime `f32`
    /// scalar rather than bound to a buffer: a per-operand scale whose value can vary between
    /// launches without compiling another kernel.
    pub fn scalar(value: f32) -> Self {
        Self::of(
            ValuesLaunch::Scalar(value),
            f32::elem_type_native(),
            TileSpec::direct(&[]),
        )
    }

    /// These values with their windows placed by `table`, whose axes are its keys, as `indexing`
    /// says ([`Indexing`]). The scales they carry move with them wherever they span the placed
    /// dimension; state them first, so they are checked here.
    ///
    /// A table keyed by the dimension it places and one more, `[sequence, position]` placing the
    /// sequence, reads these values as a pool of pages: the axis the sequence labels holds pages,
    /// the one the position labels a page's positions, and sequence `b`'s position `s` lies in page
    /// `table[b, s / page_size]`, `page_size` the pool's extent along the position. The operand's
    /// extents along the two dimensions are the table's, checked on every read. The table is read
    /// as each window is cut, once a page it holds. A scale spanning either dimension is a pool of
    /// its own, of the values' pages, with both keys on an axis each: one stated unplaced is paged
    /// by the same table.
    ///
    /// # Errors
    ///
    /// The [`Decline`] for a table that is not plain `u32` entries over one axis per key, or for
    /// values, or a scale level spanning the placed dimension, whose windows an entry cannot place,
    /// or a scale of a pool that another table places or whose pages are not the values'.
    ///
    /// # Panics
    ///
    /// Where a table places these values' windows already.
    pub fn indexed(self, table: TileTensorLaunch, indexing: Indexing) -> Result<Self, Decline> {
        self.placed_by(table, indexing, false)
    }

    /// [`indexed`](Self::indexed), the table a pool of pages is read through stated to cover the
    /// launch's extents along both its dimensions, so a read the launch keeps in bounds is in
    /// bounds through the table: the two dimensions are checked only where the launch overhangs, as
    /// a buffer read where it lies is. A table that stops short reads its clamped entries there:
    /// other positions of the pool, never past it.
    ///
    /// # Errors
    ///
    /// As [`indexed`](Self::indexed).
    ///
    /// # Panics
    ///
    /// As [`indexed`](Self::indexed).
    pub fn indexed_covering(
        self,
        table: TileTensorLaunch,
        indexing: Indexing,
    ) -> Result<Self, Decline> {
        self.placed_by(table, indexing, true)
    }
}

impl TileTensorLaunch {
    /// A TMA tensor map as a tile tensor over `dimensions`.
    ///
    /// # Assumptions
    ///
    /// `dimensions` are two, or three with `shape.batch` set.
    ///
    /// # Panics
    ///
    /// Where `dimensions` and `shape.batch` break that Assumption.
    pub fn tensor_map(
        tensor_map: TensorMapArg<Tiled>,
        dimensions: &[Dimension],
        shape: TmaBox,
    ) -> Self {
        tma::tensor_map(tensor_map, dimensions, shape)
    }

    /// A TMA tensor map as a tile tensor over `dimensions`, `extents` along each, whose descriptor
    /// axes are not the tile's own dimensions: each descriptor coordinate is read off a position
    /// over `dimensions` as `coordinates` says, as a block-split operand lands in a descriptor over
    /// the matrix it splits (its `KB` and `KI` one column).
    ///
    /// # Panics
    ///
    /// Where `extents` does not give one extent a dimension, or a term reads past `dimensions`.
    pub fn tensor_map_folded(
        tensor_map: TensorMapArg<Tiled>,
        dimensions: &[Dimension],
        extents: &[u32],
        coordinates: TmaCoordinates,
    ) -> Self {
        tma::tensor_map_folded(tensor_map, dimensions, extents, coordinates)
    }

    /// [`tensor_map_folded`](Self::tensor_map_folded) over an operand read through `projection`,
    /// its dimensions the tile's, `extents` along each: what a gather of the same buffer reads,
    /// stated for a descriptor. A stage of it is the compacted window the projection reads (a
    /// word of scales every few blocks, say), which the engine lands as it lies: the box must be
    /// that window, row-major.
    ///
    /// # Panics
    ///
    /// As [`tensor_map_folded`](Self::tensor_map_folded), and for a folded projection
    /// ([`Projection::flattened`]), whose windows are not boxes.
    pub fn tensor_map_with_coordinates_through(
        tensor_map: TensorMapArg<Tiled>,
        projection: Projection,
        extents: &[u32],
        coordinates: TmaCoordinates,
    ) -> Self {
        tma::tensor_map_with_coordinates_through(tensor_map, projection, extents, coordinates)
    }
}

impl TileTensorLaunch {
    /// The comptime spec the operand compiles with.
    pub(crate) fn spec(&self) -> &TileSpec {
        &self.spec
    }

    /// The tensor this launch reads where it can serve as a table: a tensor read one value a line
    /// through a direct projection, its values as stored, under no scales and placed by no table.
    fn plain_table(&self) -> Option<&TensorArg> {
        let ValuesLaunch::Tensor { tensor, width } = &self.values else {
            return None;
        };
        if *width != 1 {
            return None;
        }
        if !self.spec.packing().as_stored() {
            return None;
        }
        if !self.spec.projection().is_direct() {
            return None;
        }
        if !self.scales.is_empty() {
            return None;
        }
        if self.index.is_some() {
            return None;
        }
        Some(tensor)
    }

    /// A tensor map landing through `layout`, holding the element its descriptor moves, as `spec`
    /// reads it, under no scales.
    pub(crate) fn of_tensor_map(
        map: TensorMapArg<Tiled>,
        layout: VirtualViewLayoutLaunch<CoordsDyn, Sequence<i32>, TensorMapArg<Tiled>>,
        spec: TileSpec,
    ) -> Self {
        let element = map.metadata.elem_ty;
        let map = Box::new(map);
        Self::of(
            ValuesLaunch::TensorMap {
                map,
                layout,
                width: 1,
            },
            element,
            spec,
        )
    }

    fn of(values: ValuesLaunch, element: ElemType, spec: TileSpec) -> Self {
        assert!(
            spec.packing().as_stored() || element == u32::elem_type_native(),
            "TileTensorLaunch: a packed operand is bound at the u32 words its buffer holds, not \
             {element:?}"
        );
        Self {
            values,
            spec: Arc::new(spec),
            element,
            scales: Vec::new(),
            index: None,
            codebook: None,
            runtime_map: (Vec::new(), Vec::new()),
            streaming: false,
        }
    }

    /// [`indexed`](Self::indexed), a pool's table stated to cover the launch where `covering`.
    fn placed_by(
        self,
        table: TileTensorLaunch,
        indexing: Indexing,
        covering: bool,
    ) -> Result<Self, Decline> {
        assert!(
            self.index.is_none(),
            "TileTensorLaunch::indexed: a table already places these values' windows"
        );
        let Some(tensor) = table.plain_table() else {
            return Err(Decline::IndexTableNotU32);
        };
        if table.element != u32::elem_type_native() {
            return Err(Decline::IndexTableNotU32);
        }
        let keys = table.spec.dimensions();
        let rank = tensor.shape().len();
        if rank != keys.len() {
            return Err(Decline::IndexTableRank {
                keys: keys.len(),
                rank,
            });
        }
        match pool_keys(&indexing, keys) {
            Some((sequence, position)) => {
                self.paged_by(table, indexing, sequence, position, covering)
            }
            None => self.indexed_by(table, indexing),
        }
    }

    /// [`indexed`](Self::indexed) by a `table` that places windows rather than pages.
    fn indexed_by(mut self, table: TileTensorLaunch, indexing: Indexing) -> Result<Self, Decline> {
        indexing.validate(&self.spec, self.indexed_width()?, table.spec.dimensions())?;
        for scale in self.every_scale() {
            if scale.spec.dimensions().contains(&indexing.dimension()) {
                indexing.places(&scale.spec, scale.indexed_width()?)?;
            }
        }
        self.index = Some((Box::new(table), indexing));
        Ok(self)
    }

    /// [`indexed`](Self::indexed) by a pool's `table`, keyed `[sequence, position]`, stated to
    /// cover the launch where `covering`.
    fn paged_by(
        mut self,
        table: TileTensorLaunch,
        indexing: Indexing,
        sequence: Dimension,
        position: Dimension,
        covering: bool,
    ) -> Result<Self, Decline> {
        self.spec = Arc::new(self.paged_spec(sequence, position, covering)?);
        let pool = self.pool_extents();
        for scale in &mut self.scales {
            scale.page_as_scale(&table, &indexing, (sequence, position), pool, covering)?;
        }
        self.index = Some((Box::new(table), indexing));
        Ok(self)
    }

    /// Pages this scale, and those it is under, by the pool's `table` wherever one spans either of
    /// its `keys` and no table pages it already.
    fn page_as_scale(
        &mut self,
        table: &TileTensorLaunch,
        indexing: &Indexing,
        keys: (Dimension, Dimension),
        pool: Option<(usize, usize)>,
        covering: bool,
    ) -> Result<(), Decline> {
        if self.spans_unpaged(keys) {
            self.page_with(table, indexing, keys, pool, covering)?;
        }
        for scale in &mut self.scales {
            scale.page_as_scale(table, indexing, keys, pool, covering)?;
        }
        Ok(())
    }

    /// Whether this operand spans either of a pool's `keys` and no table pages it.
    fn spans_unpaged(&self, keys: (Dimension, Dimension)) -> bool {
        let spans = |dimension| self.spec.dimensions().contains(&dimension);
        (spans(keys.0) || spans(keys.1)) && self.spec.paging().is_none()
    }

    /// [`spans_unpaged`](Self::spans_unpaged), of this operand or a scale it is under.
    fn lies_unpaged(&self, keys: (Dimension, Dimension)) -> bool {
        self.spans_unpaged(keys) || self.every_scale().any(|scale| scale.spans_unpaged(keys))
    }

    /// The pages this pool holds and the positions of one, where it is a pool.
    fn pool_extents(&self) -> Option<(usize, usize)> {
        let paging = self.spec.paging()?;
        let ValuesLaunch::Tensor { tensor, .. } = &self.values else {
            return None;
        };
        let (sequence_axis, _) = paging.axes(self.spec.projection()).ok()?;
        Some((tensor.shape()[sequence_axis], paging.page_position_count))
    }

    /// Reads this scale as a pool of pages through a binding of its own of `table`.
    fn page_with(
        &mut self,
        table: &TileTensorLaunch,
        indexing: &Indexing,
        (sequence, position): (Dimension, Dimension),
        pool: Option<(usize, usize)>,
        covering: bool,
    ) -> Result<(), Decline> {
        if self.index.is_some() {
            return Err(Decline::ScaleOfAPoolPlacedElsewhere);
        }
        self.spec = Arc::new(self.paged_spec(sequence, position, covering)?);
        // One table reads both, so an entry must name the same page of each.
        if self.pool_extents() != pool {
            return Err(Decline::ScalePoolOfOtherPages);
        }
        self.index = Some((Box::new(table.table_again()), indexing.clone()));
        Ok(())
    }

    /// Another binding of this [plain table](Self::plain_table).
    fn table_again(&self) -> Self {
        let tensor = self
            .plain_table()
            .expect("a table should be plain, as checked before paging");
        Self {
            spec: self.spec.clone(),
            runtime_map: self.runtime_map.clone(),
            ..Self::new(tensor.clone(), self.element, 1, TileSpec::direct(&[]))
        }
    }

    /// Every operand these values are under: what they are multiplied by, and what that is
    /// multiplied by in turn.
    fn every_scale(&self) -> Box<dyn Iterator<Item = &TileTensorLaunch> + '_> {
        crate::nested::each_and_nested(&self.scales, TileTensorLaunch::every_scale)
    }

    /// This operand's spec read as a pool of pages along `sequence` and `position`: its paging, and
    /// unless the table `covering` the launch, the two dimensions checked on every read, their
    /// extents being the table's.
    fn paged_spec(
        &self,
        sequence: Dimension,
        position: Dimension,
        covering: bool,
    ) -> Result<TileSpec, Decline> {
        let ValuesLaunch::Tensor { tensor, width } = &self.values else {
            return Err(Decline::PagingMovedByRuns);
        };
        let mut spec = TileSpec::clone(&self.spec);
        let paging = Paging::of_pool(
            sequence,
            position,
            tensor.shape(),
            spec.projection(),
            spec.stored_tiles(),
        )?;
        if !covering {
            check_paged_axes(&mut spec, &paging, *width)?;
        }
        *spec.paging_mut() = Some(paging);
        spec.servable()?;
        Ok(spec)
    }

    /// The values a line of this buffer holds, where an entry may move its window: a tensor map
    /// lands boxes where they lie, and is never indexed.
    fn indexed_width(&self) -> Result<usize, Decline> {
        match &self.values {
            ValuesLaunch::Tensor { width, .. } => Ok(*width),
            ValuesLaunch::TensorMap { .. } => Err(Decline::IndexOfAStatedLayout),
            ValuesLaunch::One | ValuesLaunch::Scalar(_) => Ok(1),
        }
    }
}

/// The `[sequence, position]` keys of a table that reads a pool of pages: one keyed first by the
/// coordinate `indexing` places, then by one more.
fn pool_keys(indexing: &Indexing, keys: &[Dimension]) -> Option<(Dimension, Dimension)> {
    let (Indexing::Coordinate(sequence), &[first, position]) = (indexing, keys) else {
        return None;
    };
    if first != *sequence {
        return None;
    }
    Some((first, position))
}

/// `spec` with the two dimensions `paging` resolves checked on every read, as its first masking
/// edge reads or with [`Boundary::Zero`], their extents being the table's.
fn check_paged_axes(spec: &mut TileSpec, paging: &Paging, width: usize) -> Result<(), Decline> {
    let boundary = spec
        .boundary_modes()
        .iter()
        .flatten()
        .find(|boundary| boundary.masks())
        .copied()
        .unwrap_or(Boundary::Zero);
    let (sequence_axis, position_axis) = paging.axes(spec.projection())?;
    let mut stated = vec![None; spec.projection().coordinate_rank()];
    stated[sequence_axis] = Some(boundary);
    stated[position_axis] = Some(boundary);
    let merged = spec.edges().with_stated(&stated, width)?;
    *spec.boundary_modes_mut() = merged.into();
    Ok(())
}

/// What a [`TileTensor`] compiles to: its values', its spec, its element and its scales'.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct TileTensorCompilationArg {
    values: ValuesCompilationArg,
    spec: Arc<TileSpec>,
    element: ElemType,
    /// The compilation arguments of the levels of scales: an Arrival Usage, in the order the
    /// launch added them.
    scales: Vec<TileTensorCompilationArg>,
    index: Option<(Box<TileTensorCompilationArg>, Indexing)>,
    codebook: Option<Box<TileTensorCompilationArg>>,
    /// How many dynamic coefficients and offsets the runtime map holds.
    runtime_map: (usize, usize),
    /// Whether this operand's global buffer (and attached non-scalar scales) emits streaming
    /// global loads.
    streaming: bool,
}

/// What the values compile to: a buffer's and the width it is bound at, or a tensor map's layout.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum ValuesCompilationArg {
    Tensor {
        buffer: BufferCompilationArg,
        width: usize,
    },
    TensorMap {
        layout: VirtualViewLayoutCompilationArg<CoordsDyn, Sequence<i32>>,
        width: usize,
    },
    One,
    Scalar,
}

impl<'a> CubeType for TileTensor<'a> {
    type ExpandType = TileTensorExpand<'a>;
}

impl LaunchArg for TileTensor<'static> {
    type RuntimeArg = TileTensorLaunch;
    type CompilationArg = TileTensorCompilationArg;

    fn register(arg: Self::RuntimeArg, launcher: &mut KernelLauncher) -> Self::CompilationArg {
        register_tile_tensor(arg, false, launcher)
    }

    fn expand(
        arg: &Self::CompilationArg,
        builder: &mut KernelBuilder,
    ) -> TileTensorExpand<'static> {
        expand_tensor_arg(arg, false, builder)
    }
}

/// Register `arg` into `launcher`, deduplicating read-only tensor bindings when `share_readonly`.
fn register_tile_tensor(
    arg: TileTensorLaunch,
    share_readonly: bool,
    launcher: &mut KernelLauncher,
) -> TileTensorCompilationArg {
    let TileTensorLaunch {
        values,
        spec,
        element,
        scales,
        index,
        codebook,
        runtime_map: (coefficients, offsets),
        streaming,
    } = arg;
    let values = match values {
        ValuesLaunch::Tensor { tensor, width } => {
            register_tensor(tensor, element, width, share_readonly, launcher)
        }
        ValuesLaunch::TensorMap { map, layout, width } => {
            register_tensor_map(map, layout, element, width, launcher)
        }
        ValuesLaunch::One => ValuesCompilationArg::One,
        ValuesLaunch::Scalar(value) => register_scalar(value, launcher),
    };
    let scales = scales
        .into_iter()
        .map(|scale| register_tile_tensor(scale, false, launcher))
        .collect();
    // The tables the values are read through are never written, whichever way the operand
    // is taken: a launch refused before it runs leaves them unclaimed, and two operands sharing the
    // same page or routing table reuse one read-only binding.
    let index = index.map(|(table, indexing)| {
        let table = launcher.declaring_io(BufferIOAttr::ReadOnly, |launcher| {
            register_tile_tensor(*table, true, launcher)
        });
        (Box::new(table), indexing)
    });
    let codebook = codebook.map(|table| {
        Box::new(launcher.declaring_io(BufferIOAttr::ReadOnly, |launcher| {
            register_tile_tensor(*table, false, launcher)
        }))
    });
    for coefficient in &coefficients {
        coefficient.register(launcher);
    }
    for offset in &offsets {
        offset.register(launcher);
    }
    TileTensorCompilationArg {
        values,
        spec,
        element,
        scales,
        index,
        codebook,
        runtime_map: (coefficients.len(), offsets.len()),
        streaming,
    }
}

/// Expand `arg`, inheriting `inherited_streaming` for global value buffers and non-scalar scales.
fn expand_tensor_arg(
    arg: &TileTensorCompilationArg,
    inherited_streaming: bool,
    builder: &mut KernelBuilder,
) -> TileTensorExpand<'static> {
    let streaming = arg.streaming || inherited_streaming;
    let values = match &arg.values {
        ValuesCompilationArg::Tensor { buffer, width } => {
            expand_tensor(buffer, arg.element, *width, streaming, builder)
        }
        // The map and its layout kept apart: a tile builds the view where a box moves, at the
        // element the map serves.
        ValuesCompilationArg::TensorMap { layout, width } => ValuesExpand::TensorMap {
            layout: layout.expand(Type::new(arg.element), builder),
            map: builder.tensor_map(),
            width: *width,
        },
        ValuesCompilationArg::One => ValuesExpand::One,
        ValuesCompilationArg::Scalar => ValuesExpand::Scalar(f32::expand_scalar(builder)),
    };
    let scales = arg
        .scales
        .iter()
        .map(|scale| {
            let scale_streaming = streaming && !scale.spec.dimensions().is_empty();
            expand_tensor_arg(scale, scale_streaming, builder)
        })
        .collect();
    let index = arg.index.as_ref().map(|(table, indexing)| {
        (
            Box::new(expand_tensor_arg(table, false, builder)),
            indexing.clone(),
        )
    });
    let codebook = arg
        .codebook
        .as_ref()
        .map(|table| Box::new(expand_tensor_arg(table, false, builder)));
    let (coefficients, offsets) = arg.runtime_map;
    let mut runtime_map = (
        Coords::<u32>::__expand_new(&builder.scope),
        Coords::<i32>::__expand_new(&builder.scope),
    );
    for _ in 0..coefficients {
        let coefficient = u32::expand_scalar(builder);
        runtime_map
            .0
            .__expand_push_method(&builder.scope, coefficient);
    }
    for _ in 0..offsets {
        let offset = i32::expand_scalar(builder);
        runtime_map.1.__expand_push_method(&builder.scope, offset);
    }
    TileTensorExpand {
        values,
        spec: TileSpec::clone(&arg.spec),
        element: arg.element,
        scales,
        index,
        codebook,
        runtime_map,
    }
}

/// Register a runtime `f32` scalar operand without placing its value in the compilation key.
fn register_scalar(value: f32, launcher: &mut KernelLauncher) -> ValuesCompilationArg {
    value.register(launcher);
    ValuesCompilationArg::Scalar
}

/// Register `tensor`, holding `element`, bound `width` wide, with its rank.
fn register_tensor(
    tensor: TensorArg,
    element: ElemType,
    width: usize,
    share_readonly: bool,
    launcher: &mut KernelLauncher,
) -> ValuesCompilationArg {
    let rank = tensor.shape().len();
    let inplace = if share_readonly {
        launcher.register_shared_readonly_tensor(tensor, element, width)
    } else {
        register_unshared_tensor(tensor, element, width, launcher)
    };
    <usize as LaunchArg>::register(rank, launcher);
    ValuesCompilationArg::Tensor {
        buffer: BufferCompilationArg { inplace },
        width,
    }
}

/// Register `tensor` without read-only deduplication, returning its aliased input position if any.
fn register_unshared_tensor(
    tensor: TensorArg,
    element: ElemType,
    width: usize,
    launcher: &mut KernelLauncher,
) -> Option<usize> {
    let inplace = match &tensor {
        TensorArg::Handle { .. } => None,
        TensorArg::Alias { input_pos, .. } => Some(*input_pos),
    };
    launcher.register_tensor(tensor, element.size() * width);
    inplace
}

/// Register `map`, serving `element`, and the `layout` landing a position in it.
fn register_tensor_map(
    map: Box<TensorMapArg<Tiled>>,
    layout: VirtualViewLayoutLaunch<CoordsDyn, Sequence<i32>, TensorMapArg<Tiled>>,
    element: ElemType,
    width: usize,
    launcher: &mut KernelLauncher,
) -> ValuesCompilationArg {
    let layout = layout.register(&map, Type::new(element), launcher);
    launcher.register_tensor_map(*map, element.size());
    ValuesCompilationArg::TensorMap { layout, width }
}

/// The values `buffer` compiled to, holding `element`, bound `width` wide, as the kernel reads
/// them.
fn expand_tensor(
    buffer: &BufferCompilationArg,
    element: ElemType,
    width: usize,
    streaming: bool,
    builder: &mut KernelBuilder,
) -> ValuesExpand<'static> {
    let buffer = match buffer.inplace {
        Some(id) => builder.inplace(id),
        None => expand_buffer(element, width, streaming, builder),
    };
    let rank = <usize as LaunchArg>::expand(&(), builder);
    let scope = &builder.scope;
    let _held = scope.define_type::<Held>(element);
    // A tile reads only within its buffer, so the tensor's length is the buffer's: no view's shape
    // is counted, and a view that repeats its buffer at stride zero, whose shape counts every
    // repetition, registers nothing that can overflow.
    let len = expand_buffer_length_native(scope, buffer);
    let meta = TensorMetaExpand {
        len: len.into(),
        rank,
    };
    let values =
        slice::from_raw_parts::<Held>(scope, buffer, 0usize.into_expand(scope), len.into());
    ValuesExpand::Tensor {
        tensor: scope.create_kernel_ref(TensorExpand::__expand_from_parts(meta, values)),
        buffer,
        meta,
        width,
    }
}

/// A new buffer of lines of `width` `element`s.
fn expand_buffer(
    element: ElemType,
    width: usize,
    streaming: bool,
    builder: &mut KernelBuilder,
) -> Value {
    let scope = &builder.scope;
    let held = element.to_type(scope.ctx());
    let line = match width {
        1 => held,
        width => VectorType::get(scope.ctx(), held, width).into(),
    };
    if streaming {
        builder.streaming_tensor(line)
    } else {
        builder.tensor(line)
    }
}

impl IntoExpand for TileTensorExpand<'_> {
    type Expand = Self;
    fn into_expand(self, _: &Scope) -> Self {
        self
    }
}

impl ExpandTypeClone for TileTensorExpand<'_> {
    fn clone_unchecked(&self) -> Self {
        self.clone()
    }
}

impl PlaceExpand for TileTensorExpand<'_> {
    fn create_mut_place(self, _: &Scope) -> Self {
        self
    }
    fn read_place(self, _: &Scope) -> Self {
        self
    }
}

impl CubeDebug for TileTensorExpand<'_> {}

impl AsRefExpand for TileTensorExpand<'_> {
    fn __expand_ref_method(&self, _: &Scope) -> &Self {
        self
    }
}

impl AsMutExpand for TileTensorExpand<'_> {
    fn __expand_ref_mut_method(&mut self, _: &Scope) -> &mut Self {
        self
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::FloatKind;
    use cubecl::quant::scheme::QuantValue;
    use cubecl::zspace;

    use super::*;
    use crate::space::partition::level::Level;

    /// Queries packed end to end viewed once per sequence repeat their buffer at stride zero, so
    /// the view's shape counts `2^33` values a `u32` launch cannot hold, though its buffer holds
    /// `2^13`. Registering it sends no length, so nothing overflows.
    #[test]
    fn a_view_repeating_its_buffer_past_u32_registers() {
        let shape = zspace::Shape::new([1 << 20, 1 << 13]);
        assert_eq!(shape.iter().product::<usize>(), 1 << 33);
        let tensor = TensorArg::Alias {
            input_pos: 0,
            strides: zspace::Strides::new(&[0, 1]),
            shape,
        };
        let element = ElemType::Float(FloatKind::F32);
        let spec = TileSpec::direct(&[Dimension(0), Dimension(1)]);
        let mut launcher = KernelLauncher::new(builder_settings());
        TileTensor::register(
            TileTensorLaunch::new(tensor, element, 1, spec),
            &mut launcher,
        );
    }

    /// A packed operand is bound at the words its buffer holds: at any other element its buffer
    /// would be read as values it does not hold.
    #[test]
    #[should_panic(
        expected = "TileTensorLaunch: a packed operand is bound at the u32 words its buffer holds, \
                    not"
    )]
    fn a_packed_operand_is_bound_at_its_words() {
        let words = TensorArg::Alias {
            input_pos: 0,
            strides: zspace::Strides::new(&[1, 1]),
            shape: zspace::Shape::new([1, 1]),
        };
        let spec = TileSpec::direct(&[Dimension(0), Dimension(1)])
            .packed(crate::kind::Field::Quant(QuantValue::E2M1));
        TileTensorLaunch::new(words, ElemType::Float(FloatKind::F16), 1, spec);
    }

    /// A one-axis buffer of `f32`, expanded as a kernel argument outside any launch.
    fn expanded_f32_buffer(builder: &mut KernelBuilder) -> TileTensorExpand<'static> {
        let arg = TileTensorCompilationArg {
            values: ValuesCompilationArg::Tensor {
                buffer: BufferCompilationArg { inplace: None },
                width: 1,
            },
            spec: Arc::new(TileSpec::direct(&[Dimension(0)])),
            element: ElemType::Float(FloatKind::F32),
            scales: Vec::new(),
            index: None,
            codebook: None,
            runtime_map: (0, 0),
            streaming: false,
        };
        TileTensor::expand(&arg, builder)
    }

    fn builder_settings() -> KernelSettings {
        KernelSettings::new(
            cubecl::ir::settings::Dim3::new_single(),
            cubecl::ir::settings::ExecutionMode::Checked,
            cubecl::ir::AddressType::U32,
        )
    }

    const SEQUENCE: Dimension = Dimension(0);
    const SLOT: Dimension = Dimension(1);
    const FEATURE: Dimension = Dimension(2);

    fn buffer(element: ElemType, dimensions: &[Dimension], shape: &[usize]) -> TileTensorLaunch {
        let mut strides = vec![1; shape.len()];
        for axis in (1..shape.len()).rev() {
            strides[axis - 1] = strides[axis] * shape[axis];
        }
        let tensor = TensorArg::Alias {
            input_pos: 0,
            strides: zspace::Strides::new(&strides),
            shape: zspace::Shape::from(shape.to_vec()),
        };
        TileTensorLaunch::new(tensor, element, 1, TileSpec::direct(dimensions))
    }

    fn scale_pool(pages: usize) -> TileTensorLaunch {
        buffer(
            ElemType::Float(FloatKind::F32),
            &[SEQUENCE, SLOT],
            &[pages, 8],
        )
    }

    fn values_pool() -> TileTensorLaunch {
        buffer(
            ElemType::Float(FloatKind::F32),
            &[SEQUENCE, SLOT, FEATURE],
            &[4, 8, 2],
        )
    }

    fn pages(pool: TileTensorLaunch) -> Result<TileTensorLaunch, Decline> {
        let table = buffer(
            ElemType::UInt(cubecl::ir::UIntKind::U32),
            &[SEQUENCE, SLOT],
            &[3, 3],
        );
        pool.indexed(table, Indexing::Coordinate(SEQUENCE))
    }

    /// A scale under a coarser one that spans no key is paged as one placed by hand is.
    #[test]
    fn an_unplaced_scale_is_paged_as_a_hand_placed_one_is() {
        let tensor_scale = || buffer(ElemType::Float(FloatKind::F32), &[FEATURE], &[2]);
        let unplaced = pages(values_pool().scales(tensor_scale().scales(scale_pool(4)))).unwrap();
        let by_hand = pages(scale_pool(4)).unwrap();

        let paged = &unplaced.scales[0].scales[0];
        assert_eq!(paged.spec, by_hand.spec);
        assert!(paged.index.is_some());
        assert!(unplaced.scales[0].index.is_none());
    }

    #[test]
    fn a_scale_pool_of_other_pages_is_declined() {
        let declined = pages(values_pool().scales(scale_pool(2))).err();
        assert_eq!(declined, Some(Decline::ScalePoolOfOtherPages));
    }

    #[test]
    fn a_scale_another_table_places_is_declined() {
        let runs = buffer(ElemType::UInt(cubecl::ir::UIntKind::U32), &[SLOT], &[8]);
        let placed = scale_pool(4)
            .indexed(runs, Indexing::Coordinate(SEQUENCE))
            .unwrap();
        let declined = pages(values_pool().scales(placed)).err();
        assert_eq!(declined, Some(Decline::ScaleOfAPoolPlacedElsewhere));
    }

    #[test]
    #[should_panic(expected = "a pool's scales are stated before its table")]
    fn a_scale_stated_after_the_table_is_refused() {
        let _ = pages(values_pool()).unwrap().scales(scale_pool(4));
    }

    #[test]
    #[should_panic(expected = "TileTensor::lines: the buffer is bound at f32, not i32")]
    fn lines_refuse_a_buffer_bound_at_another_element() {
        let mut builder = KernelBuilder::new(builder_settings());
        let arg = expanded_f32_buffer(&mut builder);
        arg.__expand_lines_method::<i32, Const<1>>(&builder.scope);
    }

    /// A `[4]` `u32` table keyed by `keys`, expanded as a kernel argument outside any launch.
    fn expanded_table(
        builder: &mut KernelBuilder,
        keys: &[Dimension],
    ) -> TileTensorExpand<'static> {
        let arg = TileTensorCompilationArg {
            values: ValuesCompilationArg::Tensor {
                buffer: BufferCompilationArg { inplace: None },
                width: 1,
            },
            spec: Arc::new(TileSpec::direct(keys)),
            element: u32::elem_type_native(),
            scales: Vec::new(),
            index: None,
            codebook: None,
            runtime_map: (0, 0),
            streaming: false,
        };
        TileTensor::expand(&arg, builder)
    }

    /// The one-dimension `f32` buffer as a run keyed by `keys`, served on a bare scope under
    /// `levels` over `space`.
    fn serve_indexed(keys: &[Dimension], space: &[(Dimension, usize)], levels: Vec<Level>) {
        let mut builder = KernelBuilder::new(builder_settings());
        let mut values = expanded_f32_buffer(&mut builder);
        let table = expanded_table(&mut builder, keys);
        values.index = Some((Box::new(table), Indexing::Run(Dimension(0))));
        let scope = &builder.scope;
        let sizes = Sequence::<usize>::__expand_new(scope);
        let space = Space::__expand_with_sizes(scope, &Space::new(space), sizes);
        let partitioning = Partitioning::__expand_from_parts(scope, space, levels);
        values.__expand_tile_method(scope, &partitioning);
    }

    /// The table is read at one step, the one that cuts its keys; keys cut at two levels name no
    /// such step, and the operand is refused as it is served.
    #[test]
    #[should_panic(
        expected = "the first level cutting one of [Dimension(1), Dimension(2)] does not cut them all"
    )]
    fn keys_cut_at_two_levels_are_refused_as_the_tile_expands() {
        serve_indexed(
            &[Dimension(1), Dimension(2)],
            &[(Dimension(0), 4), (Dimension(1), 2), (Dimension(2), 2)],
            vec![
                Level::every(&[(Dimension(1), 1)]),
                Level::every(&[(Dimension(2), 1)]),
            ],
        );
    }

    /// No level cuts the key, so it is one tile, and the run is read at the table's first entry as
    /// the operand is served: a grouped product of a single group.
    #[test]
    fn a_table_no_level_cuts_is_read_as_the_tile_expands() {
        serve_indexed(
            &[Dimension(1)],
            &[(Dimension(0), 4), (Dimension(1), 1)],
            vec![Level::every(&[(Dimension(0), 2)])],
        );
    }

    #[test]
    fn lines_read_a_buffer_at_the_element_it_is_bound_at() {
        let mut builder = KernelBuilder::new(builder_settings());
        let arg = expanded_f32_buffer(&mut builder);
        arg.__expand_lines_method::<f32, Const<1>>(&builder.scope);
    }

    const S: Dimension = Dimension(0);
    const P: Dimension = Dimension(1);

    /// A pool keyed `[S, P]` over a spec whose only stated mode clamps `S`.
    fn clamped_pool() -> (TileSpec, Paging) {
        let spec = TileSpec::direct(&[S, P]).with_modes(&[Some(Boundary::Clamp), None]);
        let paging = Paging::of_pool(S, P, &[4, 8], spec.projection(), spec.stored_tiles())
            .expect("pool paging should build");
        (spec, paging)
    }

    /// The position axis is innermost, so a vectorized read could not check it.
    #[test]
    fn check_paged_axes_declines_a_vectorized_innermost_axis() {
        let (mut spec, paging) = clamped_pool();
        assert_eq!(
            check_paged_axes(&mut spec, &paging, 4),
            Err(Decline::UncheckableVectorEdge)
        );
    }

    /// A clamp masks nothing, so the paged axes read zeros past the table instead.
    #[test]
    fn check_paged_axes_checks_with_zeros_past_a_clamp() {
        let (mut spec, paging) = clamped_pool();
        check_paged_axes(&mut spec, &paging, 1).expect("scalar paged axes should be accepted");
        assert_eq!(
            spec.boundary_modes(),
            &[Some(Boundary::Zero), Some(Boundary::Zero)]
        );
    }

    fn tensor_compilation_arg(
        dimensions: &[Dimension],
        element: ElemType,
        streaming: bool,
        scales: Vec<TileTensorCompilationArg>,
    ) -> TileTensorCompilationArg {
        TileTensorCompilationArg {
            values: ValuesCompilationArg::Tensor {
                buffer: BufferCompilationArg { inplace: None },
                width: 1,
            },
            spec: Arc::new(TileSpec::direct(dimensions)),
            element,
            scales,
            index: None,
            codebook: None,
            runtime_map: (0, 0),
            streaming,
        }
    }

    #[test]
    fn streaming_builder_sets_compilation_arg_flag() {
        let alias = || TensorArg::Alias {
            input_pos: 0,
            strides: zspace::Strides::new(&[1]),
            shape: zspace::Shape::new([4]),
        };
        let spec = || TileSpec::direct(&[Dimension(0)]);
        let element = ElemType::Float(FloatKind::F32);

        let mut launcher = KernelLauncher::new(builder_settings());
        let default_arg = TileTensor::register(
            TileTensorLaunch::new(alias(), element, 1, spec()),
            &mut launcher,
        );
        let streamed_arg = TileTensor::register(
            TileTensorLaunch::new(alias(), element, 1, spec()).streaming(),
            &mut launcher,
        );
        let toggled_off = TileTensor::register(
            TileTensorLaunch::new(alias(), element, 1, spec())
                .streaming()
                .with_streaming(false),
            &mut launcher,
        );

        assert!(!default_arg.streaming);
        assert!(streamed_arg.streaming);
        assert!(!toggled_off.streaming);
    }

    #[test]
    fn streaming_expansion_marks_value_and_block_scales_only() {
        use cubecl::ir::attributes::streaming_buffer_positions;

        let f32_ty = ElemType::Float(FloatKind::F32);
        let u32_ty = u32::elem_type_native();

        let tensor_scale = tensor_compilation_arg(&[], f32_ty, false, Vec::new());
        let block_scales = tensor_compilation_arg(
            &[Dimension(0), Dimension(1)],
            f32_ty,
            false,
            vec![tensor_scale],
        );
        let mut weights = tensor_compilation_arg(
            &[Dimension(0), Dimension(1)],
            u32_ty,
            true,
            vec![block_scales],
        );
        weights.index = Some((
            Box::new(tensor_compilation_arg(
                &[Dimension(2)],
                u32_ty,
                false,
                Vec::new(),
            )),
            Indexing::Run(Dimension(0)),
        ));
        weights.codebook = Some(Box::new(tensor_compilation_arg(
            &[Dimension(3)],
            f32_ty,
            false,
            Vec::new(),
        )));

        let mut builder = KernelBuilder::new(builder_settings());
        TileTensor::expand(&weights, &mut builder);
        let scope = &builder.scope;
        // Pos 0: weights (streaming), Pos 1: 2D block_scales (inherited streaming),
        // Pos 2: 0D tensor_scale (cached), Pos 3: index table (cached), Pos 4: codebook (cached).
        assert_eq!(
            streaming_buffer_positions(scope.ctx(), scope.state().entry_func),
            vec![0, 1]
        );
    }

    #[test]
    fn non_streaming_expansion_marks_no_streaming_buffers() {
        use cubecl::ir::attributes::streaming_buffer_positions;

        let f32_ty = ElemType::Float(FloatKind::F32);
        let block_scales = tensor_compilation_arg(&[Dimension(0)], f32_ty, false, Vec::new());
        let weights = tensor_compilation_arg(&[Dimension(0)], f32_ty, false, vec![block_scales]);

        let mut builder = KernelBuilder::new(builder_settings());
        TileTensor::expand(&weights, &mut builder);
        let scope = &builder.scope;
        assert!(streaming_buffer_positions(scope.ctx(), scope.state().entry_func).is_empty());
    }

    #[test]
    fn scalar_values_share_one_compilation_arg() {
        let mut launcher = KernelLauncher::new(builder_settings());
        let first = TileTensor::register(TileTensorLaunch::scalar(4.0), &mut launcher);
        let second = TileTensor::register(TileTensorLaunch::scalar(0.25), &mut launcher);
        assert_eq!(first, second);
    }

    #[test]
    fn scalar_scale_expands_as_fetchable_whole_factor() {
        let u32_ty = u32::elem_type_native();
        let alias = TensorArg::Alias {
            input_pos: 0,
            strides: zspace::Strides::new(&[1]),
            shape: zspace::Shape::new([4]),
        };
        let block_spec = TileSpec::direct(&[Dimension(0)])
            .packed(crate::kind::Field::Fp8(cubecl::ir::types::Fp8Format::UE8M0));
        let block_scales = TileTensorLaunch::new(alias.clone(), u32_ty, 1, block_spec)
            .scales(TileTensorLaunch::scalar(2048.0));
        let values_spec = TileSpec::direct(&[Dimension(0)])
            .packed(crate::kind::Field::Quant(QuantValue::E4M3));
        let values = TileTensorLaunch::new(alias, u32_ty, 1, values_spec).scales(block_scales);

        let mut launcher = KernelLauncher::new(builder_settings());
        let compiled = TileTensor::register(values, &mut launcher);
        let mut builder = KernelBuilder::new(builder_settings());
        let expanded = TileTensor::expand(&compiled, &mut builder);
        let scope = &builder.scope;
        let sizes = Sequence::<usize>::__expand_new(scope);
        let space = Space::__expand_with_sizes(scope, &Space::new(&[(Dimension(0), 16)]), sizes);
        let partitioning = Partitioning::__expand_from_parts(scope, space, Vec::new());
        let tile = expanded.__expand_tile_method(scope, &partitioning);

        let scales = tile.carried_scales();
        assert_eq!(scales.depth(), 2);
        assert!(scales.__expand_fetches_as_stored_method(scope));
        assert!(!scales.each_alone()[1].is_one());
    }
}
