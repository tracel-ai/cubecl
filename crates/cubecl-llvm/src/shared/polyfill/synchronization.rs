//! Target-specific synchronization.

use crate::prelude::*;
use cubecl_core::ir::dialect::{
    atomic::AtomicLoadOp,
    memory::LoadOp,
    plane::{AtomicUniformLoadOp, UniformLoadOp},
    synchronization::{
        FenceOp, MemoryOrder, ScheduleBarrierOp, SyncAsyncProxyOp, SyncOp, SyncPlaneStorageOp,
        SyncScope, SyncScopeAttr,
    },
};

/// Only AMDGPU's scheduler takes a fence in the IR; elsewhere the barrier is nothing.
#[op_interface_impl]
impl LowerOp for ScheduleBarrierOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        match scope.ctx().target() {
            #[cfg(feature = "amdgpu")]
            LlvmTarget::AmdGpu => crate::amdgpu::synchronization::lower_schedule_barrier(scope),
            #[cfg(feature = "cpu")]
            LlvmTarget::Cpu => {}
            #[cfg(feature = "nvptx")]
            LlvmTarget::Nvptx => {}
        }
        vec![]
    }
}

#[op_interface_impl]
impl LowerOp for SyncOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        let ctx = scope.ctx();
        let sync_scope = self.scope(ctx).0;
        let target = ctx.target();
        #[cfg(feature = "cpu")]
        let op = self.get_operation();

        match sync_scope {
            SyncScope::Unit => {}
            SyncScope::Plane => match target {
                #[cfg(feature = "cpu")]
                LlvmTarget::Cpu => {}
                #[cfg(feature = "amdgpu")]
                LlvmTarget::AmdGpu => crate::amdgpu::synchronization::lower_sync_plane(scope),
                #[cfg(feature = "nvptx")]
                LlvmTarget::Nvptx => crate::nvptx::synchronization::lower_sync_plane(scope),
            },
            SyncScope::Cube => match target {
                #[cfg(feature = "cpu")]
                LlvmTarget::Cpu => crate::cpu::synchronization::lower_sync_cube(scope, op),
                #[cfg(feature = "amdgpu")]
                LlvmTarget::AmdGpu => crate::amdgpu::synchronization::lower_sync_cube(scope),
                #[cfg(feature = "nvptx")]
                LlvmTarget::Nvptx => crate::nvptx::synchronization::lower_sync_cube(scope),
            },
            // The units of the cube meet, as at a cube barrier, and what each wrote to storage is
            // visible to every cube of the device, as what other cubes published is visible to it.
            SyncScope::Device => match target {
                #[cfg(feature = "cpu")]
                LlvmTarget::Cpu => crate::cpu::synchronization::lower_sync_cube(scope, op),
                #[cfg(feature = "amdgpu")]
                LlvmTarget::AmdGpu => crate::amdgpu::synchronization::lower_sync_storage(scope),
                #[cfg(feature = "nvptx")]
                LlvmTarget::Nvptx => crate::nvptx::synchronization::lower_sync_storage(scope),
            },
            // The same, with the release and acquire reaching the host and peer devices.
            SyncScope::System => match target {
                #[cfg(feature = "cpu")]
                LlvmTarget::Cpu => crate::cpu::synchronization::lower_sync_cube(scope, op),
                #[cfg(feature = "amdgpu")]
                LlvmTarget::AmdGpu => crate::amdgpu::synchronization::lower_sync_system(scope),
                #[cfg(feature = "nvptx")]
                LlvmTarget::Nvptx => crate::nvptx::synchronization::lower_sync_system(scope),
            },
        }
        vec![]
    }
}

/// `bar.warp.sync` orders every address space among the plane's units, storage included.
#[op_interface_impl]
impl LowerOp for SyncPlaneStorageOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        match scope.ctx().target() {
            #[cfg(feature = "cpu")]
            LlvmTarget::Cpu => {}
            #[cfg(feature = "amdgpu")]
            LlvmTarget::AmdGpu => crate::amdgpu::synchronization::lower_sync_plane_storage(scope),
            #[cfg(feature = "nvptx")]
            LlvmTarget::Nvptx => crate::nvptx::synchronization::lower_sync_plane(scope),
        }
        vec![]
    }
}

/// Only NVPTX has an async proxy to fence; elsewhere shared memory has one view and the fence is
/// nothing.
#[op_interface_impl]
impl LowerOp for SyncAsyncProxyOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        match scope.ctx().target() {
            #[cfg(feature = "nvptx")]
            LlvmTarget::Nvptx => crate::nvptx::synchronization::lower_sync_async_proxy(scope),
            #[cfg(feature = "cpu")]
            LlvmTarget::Cpu => {}
            #[cfg(feature = "amdgpu")]
            LlvmTarget::AmdGpu => {}
        }
        vec![]
    }
}

/// LLVM's `fence` at the target's syncscope for the scope.
#[op_interface_impl]
impl LowerOp for FenceOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        let ctx = scope.ctx();
        let ordering = match self.order(ctx).0 {
            MemoryOrder::Acquire => AtomicOrderingAttr::Acquire,
            MemoryOrder::Release => AtomicOrderingAttr::Release,
            MemoryOrder::AcqRel => AtomicOrderingAttr::AcqRel,
        };
        let sync_scope = ctx.target().sync_scope(self.scope(ctx).0);
        let fence = llvm::FenceOp::new(scope.ctx_mut(), ordering, sync_scope);
        scope.register(&fence);
        vec![]
    }
}

#[op_interface_impl]
impl LowerOp for UniformLoadOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        load_between_barriers(scope, |scope| {
            let ptr = self.ptr(scope.ctx());
            scope.register_with_result(&LoadOp::new(scope.ctx_mut(), ptr))
        })
    }
}

#[op_interface_impl]
impl LowerOp for AtomicUniformLoadOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        load_between_barriers(scope, |scope| {
            let ptr = self.ptr(scope.ctx());
            scope.register_with_result(&AtomicLoadOp::new(scope.ctx_mut(), ptr))
        })
    }
}

/// The second barrier keeps a unit from writing the location before every unit has read it.
fn load_between_barriers(scope: &Scope, load: impl FnOnce(&Scope) -> Value) -> Vec<Value> {
    let barrier = || {
        let scope_attr = SyncScopeAttr::new(SyncScope::Cube);
        scope.register(&SyncOp::new(scope.ctx_mut(), scope_attr));
    };
    barrier();
    let value = load(scope);
    barrier();
    vec![value]
}
