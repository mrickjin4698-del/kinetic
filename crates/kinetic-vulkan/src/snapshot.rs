//! Mapped staging reused by the snapshots of a model on one device.

use std::rc::Rc;

use crate::{Commands, Device, DeviceBuffer, DeviceCopy, Error, HostBuffer, Result};

// At most 16 MiB for KV and 4 MiB for recurrent matrices and tails.
const KV_WORDS: usize = 4 << 20;
const RECURRENT_VALUES: usize = 1 << 20;

/// Lazily allocated staging for KV and recurrent snapshot transfers.
pub struct SnapshotTransfer {
    device: Rc<Device>,
    kv: Option<HostBuffer<u32>>,
    recurrent: Option<HostBuffer<f32>>,
}

impl SnapshotTransfer {
    pub fn new(device: &Rc<Device>) -> Self {
        Self {
            device: device.clone(),
            kv: None,
            recurrent: None,
        }
    }

    pub(crate) fn kv(
        &mut self,
        device: &Rc<Device>,
        len: usize,
    ) -> Result<Option<&mut HostBuffer<u32>>> {
        self.check_device(device)?;
        reserve(device, &mut self.kv, len.min(KV_WORDS))
    }

    pub(crate) fn recurrent(
        &mut self,
        device: &Rc<Device>,
        len: usize,
    ) -> Result<Option<&mut HostBuffer<f32>>> {
        self.check_device(device)?;
        if len > RECURRENT_VALUES {
            return Ok(None);
        }
        reserve(device, &mut self.recurrent, len)
    }

    fn check_device(&self, device: &Rc<Device>) -> Result<()> {
        if !Rc::ptr_eq(&self.device, device) {
            return Err(Error::Shape(
                "snapshot staging belongs to another device".into(),
            ));
        }
        Ok(())
    }
}

fn reserve<'a, T: DeviceCopy>(
    device: &Rc<Device>,
    storage: &'a mut Option<HostBuffer<T>>,
    len: usize,
) -> Result<Option<&'a mut HostBuffer<T>>> {
    // Metal already has direct host copies for device buffers.
    if len == 0 || cfg!(metal_driver) {
        return Ok(None);
    }
    if storage.as_ref().is_none_or(|buffer| buffer.len() < len) {
        // Release the smaller mapping before growing it.
        *storage = None;
        // Both directions access the mapping from the CPU.
        match HostBuffer::new_readback(device, len) {
            Ok(buffer) => *storage = Some(buffer),
            Err(e) if e.does_not_fit() => return Ok(None),
            Err(e) => return Err(e),
        }
    }
    Ok(storage.as_mut())
}

#[derive(Clone, Copy)]
pub(crate) enum Direction {
    Download,
    Upload,
}

impl Direction {
    pub(crate) fn copy<T: DeviceCopy>(
        self,
        commands: &mut Commands,
        device: &DeviceBuffer<T>,
        device_at: usize,
        staging: &HostBuffer<T>,
        host_at: usize,
        len: usize,
    ) -> Result<()> {
        match self {
            Self::Download => commands.download(device, device_at, staging, host_at, len),
            Self::Upload => commands.upload(staging, host_at, device, device_at, len),
        }
    }
}
