//! NVPTX barriers, and the copies that complete on them.
//!
//! A cube barrier is Hopper's `mbarrier`, one 64-bit word in shared memory. Arriving returns the
//! phase it arrived in as a token, and waiting spins on `mbarrier.try_wait` until that phase
//! completes. A phase completes once both its arrivals and the transaction bytes it expects,
//! written by TMA and bulk copies, are all in.
//!
//! `memcpy_async` copies synchronously: each unit's part of the copy is done before the unit
//! next arrives, and the release of its arrival with the acquire of the wait carries the copy to
//! the units that wait. A unit barrier only ever waits on its own unit's copies, so it has
//! nothing to wait for and its operations are dropped.

use crate::{
    nvptx::{
        address::NvptxSpace, inline_asm::InlineAsm, ptx_version::PtxVersion,
        tma::no_multicast_or_cache_hint,
    },
    prelude::*,
    shared::to_llvm::{memory::is_streaming_load, ty::pointee_size},
};
use cubecl_core::ir::{
    dialect::barrier::{
        ArriveAndExpectTxOp, ArriveAndWaitOp, ArriveOp, CommitCopyAsyncOp, CopyAsyncOp, ExpectTxOp,
        InitOp, InvalidateOp, MemCopyAsyncOp, MemCopyAsyncTxOp, WaitOp, WaitParityOp,
    },
    types::barrier::{BarrierLevel, BarrierType},
};

// LLVM has no scoped form of `init`; arrivals and transactions use the scoped forms, which
// take a count.
const INIT: &str = "llvm.nvvm.mbarrier.init.shared";
const INVAL: &str = "llvm.nvvm.mbarrier.inval.shared";
const ARRIVE_COUNT: &str = "llvm.nvvm.mbarrier.arrive.scope.cta.space.cta";
const EXPECT_TX: &str = "llvm.nvvm.mbarrier.expect.tx.scope.cta.space.cta";
const BULK_GLOBAL_TO_SHARED: &str = "llvm.nvvm.cp.async.bulk.global.to.shared.cluster";
// The form that raises the barrier's pending count before it arrives, so the copies complete on
// the phase without counting as one of its arrivals.
const COPY_ASYNC_ARRIVE: &str = "llvm.nvvm.cp.async.mbarrier.arrive.shared";
const COPY_ASYNC_WAIT_ALL: &str = "llvm.nvvm.cp.async.wait.all";

#[derive(Debug, Error)]
#[error(
    "a TMA or bulk copy completes on an `mbarrier`, which only a cube barrier in shared memory \
     is; a unit barrier has none"
)]
pub struct UnitBarrierUnsupported;

#[derive(Debug, Error)]
#[error("a copy length is an integer, not {0}")]
pub struct CopyLengthType(String);

/// What a barrier operand is on NVPTX, read off the cube type it was converted from.
pub(crate) enum Barrier {
    /// An `mbarrier`, at its address in shared memory.
    Cube(Value),
    /// A unit barrier, which guards only the unit's own synchronous copies.
    Unit,
}

impl Barrier {
    pub(crate) fn new(
        ctx: &mut Context,
        rw: &mut DialectConversionRewriter,
        info: &OperandsInfo,
        barrier: Value,
    ) -> Self {
        let level = cube_pointee(ctx, info, barrier, |inner| {
            inner.downcast_ref::<BarrierType>().map(|barrier| barrier.0)
        })
        .expect("a barrier operand points at a barrier");
        match level {
            BarrierLevel::Cube => Barrier::Cube(NvptxSpace::Shared.cast(ctx, rw, barrier)),
            BarrierLevel::Unit => Barrier::Unit,
        }
    }

    /// The `mbarrier` a copy that counts its bytes as transactions completes on. An error has
    /// the location of `op`.
    pub(crate) fn mbarrier(self, ctx: &Context, op: Ptr<Operation>) -> Result<Value> {
        match self {
            Barrier::Cube(barrier) => Ok(barrier),
            Barrier::Unit => input_err!(op.deref(ctx).loc(), UnitBarrierUnsupported),
        }
    }
}

/// How a wait names the phase it waits for.
enum Wait {
    /// The state an arrival returned.
    Token(Value),
    /// The parity of the phase.
    Parity(Value),
}

impl Wait {
    /// Spins until the phase completes. The label is scoped to the braces, so a kernel may hold
    /// any number of these, and the memory clobber keeps the reads the barrier guards after it.
    fn emit(self, ctx: &mut Context, rw: &mut DialectConversionRewriter, barrier: Value) {
        let i32_ty = i32_ty(ctx);
        let address = llvm::PtrToIntOp::new(ctx, barrier, i32_ty);
        let address = insert(ctx, rw, &address);

        let mut asm = InlineAsm::new(Vec::new()).clobbers_memory();
        let address = asm.input(address);
        let (test, phase) = match self {
            Wait::Token(token) => ("mbarrier.try_wait.shared::cta.b64", asm.input(token)),
            Wait::Parity(parity) => {
                let parity = u32_operand(ctx, rw, parity);
                (
                    "mbarrier.try_wait.parity.shared::cta.b64",
                    asm.input(parity),
                )
            }
        };
        let template = format!(
            "{{\n.reg .pred done;\nwait:\n{test} done, [{address}], {phase};\n@!done bra wait;\n}}"
        );
        asm.emit(ctx, rw, &template);
    }
}

pub(crate) fn init(
    op: &InitOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    info: &OperandsInfo,
) -> Result<()> {
    if let Barrier::Cube(barrier) = Barrier::new(ctx, rw, info, op.barrier(ctx)) {
        let count = u32_operand(ctx, rw, op.arrival_count(ctx));
        call_void(ctx, rw, INIT, vec![barrier, count]);
    }
    rw.erase_operation(ctx, op.get_operation());
    Ok(())
}

pub(crate) fn invalidate(
    op: &InvalidateOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    info: &OperandsInfo,
) -> Result<()> {
    if let Barrier::Cube(barrier) = Barrier::new(ctx, rw, info, op.barrier(ctx)) {
        call_void(ctx, rw, INVAL, vec![barrier]);
    }
    rw.erase_operation(ctx, op.get_operation());
    Ok(())
}

pub(crate) fn arrive_op(
    op: &ArriveOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    info: &OperandsInfo,
) -> Result<()> {
    let token = match Barrier::new(ctx, rw, info, op.barrier(ctx)) {
        Barrier::Cube(barrier) => arrive(ctx, rw, barrier),
        Barrier::Unit => unit_token(ctx, rw),
    };
    rw.replace_operation_with_values(ctx, op.get_operation(), vec![token]);
    Ok(())
}

/// Raises the bytes the current phase expects, then arrives `arrive_count_update` times. Two
/// instructions rather than `mbarrier.arrive.expect_tx`, which arrives only once.
pub(crate) fn arrive_and_expect_tx(
    op: &ArriveAndExpectTxOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    info: &OperandsInfo,
) -> Result<()> {
    let token = match Barrier::new(ctx, rw, info, op.barrier(ctx)) {
        Barrier::Cube(barrier) => {
            let count = u32_operand(ctx, rw, op.arrive_count_update(ctx));
            let bytes = u32_operand(ctx, rw, op.transaction_count_update(ctx));
            call_void(ctx, rw, EXPECT_TX, vec![barrier, bytes]);
            let i64_ty = i64_ty(ctx);
            call_intrinsic(ctx, rw, ARRIVE_COUNT, i64_ty, vec![barrier, count])
        }
        Barrier::Unit => unit_token(ctx, rw),
    };
    rw.replace_operation_with_values(ctx, op.get_operation(), vec![token]);
    Ok(())
}

pub(crate) fn expect_tx(
    op: &ExpectTxOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    info: &OperandsInfo,
) -> Result<()> {
    if let Barrier::Cube(barrier) = Barrier::new(ctx, rw, info, op.barrier(ctx)) {
        let bytes = u32_operand(ctx, rw, op.transaction_count_update(ctx));
        call_void(ctx, rw, EXPECT_TX, vec![barrier, bytes]);
    }
    rw.erase_operation(ctx, op.get_operation());
    Ok(())
}

pub(crate) fn wait(
    op: &WaitOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    info: &OperandsInfo,
) -> Result<()> {
    if let Barrier::Cube(barrier) = Barrier::new(ctx, rw, info, op.barrier(ctx)) {
        Wait::Token(op.token(ctx)).emit(ctx, rw, barrier);
    }
    rw.erase_operation(ctx, op.get_operation());
    Ok(())
}

pub(crate) fn wait_parity(
    op: &WaitParityOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    info: &OperandsInfo,
) -> Result<()> {
    if let Barrier::Cube(barrier) = Barrier::new(ctx, rw, info, op.barrier(ctx)) {
        Wait::Parity(op.phase(ctx)).emit(ctx, rw, barrier);
    }
    rw.erase_operation(ctx, op.get_operation());
    Ok(())
}

pub(crate) fn arrive_and_wait(
    op: &ArriveAndWaitOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    info: &OperandsInfo,
) -> Result<()> {
    if let Barrier::Cube(barrier) = Barrier::new(ctx, rw, info, op.barrier(ctx)) {
        let token = arrive(ctx, rw, barrier);
        Wait::Token(token).emit(ctx, rw, barrier);
    }
    rw.erase_operation(ctx, op.get_operation());
    Ok(())
}

/// Copies `source_length` elements of `source` to `destination`, synchronously. A cooperative
/// copy was already split into each unit's share at the cube level.
pub(crate) fn memcpy_async(
    op: &MemCopyAsyncOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    info: &OperandsInfo,
) -> Result<()> {
    debug_assert!(
        !op.cooperative(ctx).0,
        "a cooperative copy is split into each unit's share before it is lowered"
    );
    let (source, destination) = (op.source(ctx), op.destination(ctx));
    let bytes = copy_bytes(
        ctx,
        rw,
        info,
        source,
        op.source_length(ctx),
        op.get_operation(),
    )?;
    let name = format!(
        "llvm.memcpy.{}.{}.i32",
        llvm_mangled_ty(ctx, destination.get_type(ctx)),
        llvm_mangled_ty(ctx, source.get_type(ctx)),
    );
    let volatile = insert_bool_const(ctx, rw, false);
    call_void(ctx, rw, &name, vec![destination, source, bytes, volatile]);

    rw.erase_operation(ctx, op.get_operation());
    Ok(())
}

/// A one-dimensional bulk copy of `source_length` elements from global to shared memory, which
/// completes on the barrier as a transaction of the bytes it wrote.
pub(crate) fn memcpy_async_tx(
    op: &MemCopyAsyncTxOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    info: &OperandsInfo,
) -> Result<()> {
    let at = op.get_operation();
    let barrier = Barrier::new(ctx, rw, info, op.barrier(ctx)).mbarrier(ctx, at)?;
    let bytes = copy_bytes(ctx, rw, info, op.source(ctx), op.source_length(ctx), at)?;
    let destination = NvptxSpace::SharedCluster.cast(ctx, rw, op.destination(ctx));
    let source = NvptxSpace::Global.cast(ctx, rw, op.source(ctx));

    let mut args = vec![destination, barrier, source, bytes];
    args.extend(no_multicast_or_cache_hint(ctx, rw));
    call_void(ctx, rw, BULK_GLOBAL_TO_SHARED, args);

    rw.erase_operation(ctx, op.get_operation());
    Ok(())
}

/// A unit's copy of `copy_length` bytes from global to shared memory on the copy engine
/// (`cp.async`), as the C++ backend issues it: through L2 alone (`cg`) for 16 bytes, through L1
/// (`ca`) for 4 and 8. A checked copy reads `source_length` bytes and fills the rest with zeros.
/// Streaming read-only sources add an `L2::evict_first` cache policy hint when PTX >= 7.4.
/// It completes on a barrier through [`commit_copy_async`].
pub(crate) fn copy_async(
    op: &CopyAsyncOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    info: &OperandsInfo,
) -> Result<()> {
    let bytes = op.copy_length(ctx).0;
    let cache = if bytes == 16 { "cg" } else { "ca" };
    let destination = NvptxSpace::Shared.cast(ctx, rw, op.destination(ctx));
    let source = NvptxSpace::Global.cast(ctx, rw, op.source(ctx));
    if is_streaming_copy_async(ctx, info, op.source(ctx)) {
        emit_streaming_copy_async(op, ctx, rw, destination, source, cache, bytes);
    } else {
        emit_plain_copy_async(op, ctx, rw, destination, source, cache, bytes);
    }

    rw.erase_operation(ctx, op.get_operation());
    Ok(())
}

/// Whether `source` points into a read-only streaming global binding on a PTX ISA that supports
/// `createpolicy.fractional` and `cp.async ... L2::cache_hint` (PTX 7.4+).
fn is_streaming_copy_async(ctx: &Context, info: &OperandsInfo, source: Value) -> bool {
    let ptx_supported = ctx
        .try_aux_ty::<Option<PtxVersion>>()
        .and_then(|version| *version)
        .is_some_and(|version| version.number() >= 74);
    let ty = info
        .lookup_most_recent_type(source)
        .unwrap_or_else(|| source.get_type(ctx));
    ptx_supported && is_streaming_load(ctx, ty)
}

fn emit_plain_copy_async(
    op: &CopyAsyncOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    destination: Value,
    source: Value,
    cache: &str,
    bytes: usize,
) {
    let mut args = vec![destination, source];
    let read = if op.checked(ctx).0 {
        args.push(u32_operand(ctx, rw, op.source_length(ctx)));
        ".s"
    } else {
        ""
    };
    let name = format!("llvm.nvvm.cp.async.{cache}.shared.global.{bytes}{read}");
    call_void(ctx, rw, &name, args);
}

fn emit_streaming_copy_async(
    op: &CopyAsyncOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    destination: Value,
    source: Value,
    cache: &str,
    bytes: usize,
) {
    let i32_ty = i32_ty(ctx);
    let i64_ty = i64_ty(ctx);
    let dst_op = llvm::PtrToIntOp::new(ctx, destination, i32_ty);
    let dst_addr = insert(ctx, rw, &dst_op);
    let src_op = llvm::PtrToIntOp::new(ctx, source, i64_ty);
    let src_addr = insert(ctx, rw, &src_op);
    let policy_op = llvm::InlineAsmOp::new(
        ctx,
        i64_ty,
        Vec::new(),
        "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
        "=l",
        false,
    );
    let policy = insert(ctx, rw, &policy_op);

    let mut asm = InlineAsm::new(Vec::new()).clobbers_memory();
    let dst = asm.input(dst_addr);
    let src = asm.input(src_addr);
    let template = if op.checked(ctx).0 {
        streaming_copy_async_checked_template(op, ctx, rw, &mut asm, dst, src, policy, cache, bytes)
    } else {
        streaming_copy_async_unchecked_template(&mut asm, dst, src, policy, cache, bytes)
    };
    asm.emit(ctx, rw, &template);
}

#[allow(clippy::too_many_arguments)]
fn streaming_copy_async_checked_template(
    op: &CopyAsyncOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    asm: &mut InlineAsm,
    dst: String,
    src: String,
    policy: Value,
    cache: &str,
    bytes: usize,
) -> String {
    let len = u32_operand(ctx, rw, op.source_length(ctx));
    let len = asm.input(len);
    let policy = asm.input(policy);
    format!(
        "cp.async.{cache}.shared::cta.global.L2::cache_hint [{dst}], [{src}], {bytes}, {len}, {policy};"
    )
}

fn streaming_copy_async_unchecked_template(
    asm: &mut InlineAsm,
    dst: String,
    src: String,
    policy: Value,
    cache: &str,
    bytes: usize,
) -> String {
    let policy = asm.input(policy);
    format!(
        "cp.async.{cache}.shared::cta.global.L2::cache_hint [{dst}], [{src}], {bytes}, {policy};"
    )
}

/// Completes the unit's earlier [`copy_async`] copies on the barrier. A cube barrier's phase
/// waits for them; a unit barrier's wait is dropped, so the unit waits for its copies here.
pub(crate) fn commit_copy_async(
    op: &CommitCopyAsyncOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    info: &OperandsInfo,
) -> Result<()> {
    match Barrier::new(ctx, rw, info, op.barrier(ctx)) {
        Barrier::Cube(barrier) => call_void(ctx, rw, COPY_ASYNC_ARRIVE, vec![barrier]),
        Barrier::Unit => call_void(ctx, rw, COPY_ASYNC_WAIT_ALL, Vec::new()),
    }
    rw.erase_operation(ctx, op.get_operation());
    Ok(())
}

/// A `u32` operand as the 32-bit integer the instructions take.
fn u32_operand(ctx: &mut Context, rw: &mut DialectConversionRewriter, value: Value) -> Value {
    resize_int(ctx, rw, value, 32, Extension::Zero).expect("barrier counts are integers")
}

fn arrive(ctx: &mut Context, rw: &mut DialectConversionRewriter, barrier: Value) -> Value {
    let once = insert_i32_const(ctx, rw, 1);
    let i64_ty = i64_ty(ctx);
    call_intrinsic(ctx, rw, ARRIVE_COUNT, i64_ty, vec![barrier, once])
}

/// The token of an arrival on a unit barrier, which no wait reads.
fn unit_token(ctx: &mut Context, rw: &mut DialectConversionRewriter) -> Value {
    insert_int_const(ctx, rw, 64, 0)
}

/// The bytes `length` elements of what `source` points at take, as the 32-bit count the copy
/// instructions read. An error has the location of `op`.
fn copy_bytes(
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    info: &OperandsInfo,
    source: Value,
    length: Value,
    op: Ptr<Operation>,
) -> Result<Value> {
    let elem_size =
        pointee_size(ctx, info, source).expect("a copy source points at sized elements");
    let Some(length) = resize_int(ctx, rw, length, 32, Extension::Zero) else {
        let ty = length.get_type(ctx).disp(ctx).to_string();
        return input_err!(op.deref(ctx).loc(), CopyLengthType(ty));
    };
    let elem_size = insert_i32_const(ctx, rw, elem_size as i32);
    let bytes = llvm::MulOp::new_with_overflow_flag(
        ctx,
        length,
        elem_size,
        IntegerOverflowFlagsAttr::default(),
    );
    Ok(insert(ctx, rw, &bytes))
}
