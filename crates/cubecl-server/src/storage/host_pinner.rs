use super::{HostMemoryApi, HostMemoryKind};
use crate::driver::DriverError;
use alloc::vec::Vec;
use cubecl_environment::sync::Mutex;

/// Pins host memory on its first import and unpins it on its last release, counting the imports
/// of each memory between the two.
pub struct HostPinner {
    /// Keyed by the memory's address and length: the imports the devices hold. A count of zero is
    /// memory the driver failed to unpin, which it still holds. A handful of tables at most.
    pins: Mutex<Vec<((usize, usize), usize)>>,
}

impl HostPinner {
    /// No memory pinned.
    pub const fn new() -> Self {
        Self {
            pins: Mutex::new(Vec::new()),
        }
    }

    /// Counts an import of the `len` bytes at `ptr`, pinning them as `kind` says when the driver
    /// holds no pin of them.
    pub fn pin<A: HostMemoryApi>(
        &self,
        ptr: *const u8,
        len: usize,
        kind: HostMemoryKind,
    ) -> Result<(), DriverError> {
        let key = (ptr as usize, len);
        let mut pins = self.pins.lock();
        if let Some((_, imports)) = pins.iter_mut().find(|(pinned, _)| *pinned == key) {
            *imports += 1;
            return Ok(());
        }
        // SAFETY: the import holds the memory until its last release unregisters it.
        unsafe { A::host_register(ptr, len, kind)? };
        pins.push((key, 1));
        Ok(())
    }

    /// Counts a release of the `len` bytes at `ptr`, unpinning them on the last. Memory the driver
    /// fails to unpin stays counted as pinned, since the driver still holds it.
    pub fn unpin<A: HostMemoryApi>(&self, ptr: *const u8, len: usize) -> Result<(), DriverError> {
        let key = (ptr as usize, len);
        let mut pins = self.pins.lock();
        let at = pins
            .iter()
            .position(|(pinned, imports)| *pinned == key && *imports > 0)
            .expect("a released import should have been pinned");
        pins[at].1 -= 1;
        if pins[at].1 > 0 {
            return Ok(());
        }
        // SAFETY: it pinned on its first import, and its last release runs once no device reads it.
        unsafe { A::host_unregister(ptr)? };
        pins.swap_remove(at);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::HOST_MEMORY_ALIGNMENT_BYTES;
    use crate::storage::host_memory_fake::{Fake, devices};
    use cubecl_environment::bytes::Bytes;

    fn pin(pinner: &HostPinner, memory: &Bytes) -> Result<(), DriverError> {
        pinner.pin::<Fake>(memory.as_ptr(), memory.len(), HostMemoryKind::Range)
    }

    fn unpin(pinner: &HostPinner, memory: &Bytes) -> Result<(), DriverError> {
        pinner.unpin::<Fake>(memory.as_ptr(), memory.len())
    }

    fn memory() -> Bytes {
        Bytes::zeroed_aligned(HOST_MEMORY_ALIGNMENT_BYTES, HOST_MEMORY_ALIGNMENT_BYTES).unwrap()
    }

    #[test]
    fn memory_pinned_again_is_counted_not_pinned() {
        let (driver, ..) = devices();
        let pinner = HostPinner::new();
        let memory = memory();
        pin(&pinner, &memory).unwrap();
        pin(&pinner, &memory).unwrap();
        assert_eq!(driver.pins.get(), 1);
    }

    #[test]
    fn only_the_last_unpin_unregisters() {
        let (driver, ..) = devices();
        let pinner = HostPinner::new();
        let memory = memory();
        pin(&pinner, &memory).unwrap();
        pin(&pinner, &memory).unwrap();
        unpin(&pinner, &memory).unwrap();
        assert_eq!(driver.unpins.get(), 0);
        unpin(&pinner, &memory).unwrap();
        assert_eq!(driver.unpins.get(), 1);
    }

    #[test]
    fn memory_overlapping_a_pin_pins_on_its_own() {
        let (driver, ..) = devices();
        let pinner = HostPinner::new();
        let whole =
            Bytes::zeroed_aligned(2 * HOST_MEMORY_ALIGNMENT_BYTES, HOST_MEMORY_ALIGNMENT_BYTES)
                .unwrap()
                .into_shared();
        let prefix = whole.view(0, HOST_MEMORY_ALIGNMENT_BYTES).unwrap();
        pin(&pinner, &prefix).unwrap();
        pin(&pinner, &whole).unwrap();
        assert_eq!(driver.pins.get(), 2);
    }

    #[test]
    fn a_refused_pin_counts_nothing() {
        let (driver, ..) = devices();
        let pinner = HostPinner::new();
        let memory = memory();
        driver.refuse_pin.set(true);
        assert!(pin(&pinner, &memory).is_err());
        driver.refuse_pin.set(false);
        pin(&pinner, &memory).unwrap();
        assert_eq!(driver.pins.get(), 1);
    }

    #[test]
    fn memory_that_failed_to_unpin_pins_again_without_the_driver() {
        let (driver, ..) = devices();
        let pinner = HostPinner::new();
        let memory = memory();
        pin(&pinner, &memory).unwrap();
        driver.refuse_unpin.set(true);
        assert!(unpin(&pinner, &memory).is_err());
        driver.refuse_unpin.set(false);
        pin(&pinner, &memory).unwrap();
        assert_eq!(driver.pins.get(), 1);
        unpin(&pinner, &memory).unwrap();
        assert_eq!(driver.unpins.get(), 1);
    }
}
