//! Batched transfers between the device's half-precision slots and the
//! CPU's f32 snapshot. The staging buffer uses one word per pair of key
//! and value elements.

use std::ops::Range;

use half::f16;
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};

use crate::snapshot::Direction;
use crate::{Commands, DeviceBuffer, Error, HostBuffer, Result, SnapshotTransfer};

use super::KvCache;

mod convert;

use convert::{expand_packed, expand_plane, narrow_packed, narrow_plane};

impl KvCache {
    /// Captures complete rows into two planes of `len` values. Each span
    /// is a first device slot and a range in the host plane. The ranges
    /// cover the host plane in order.
    pub fn save_f32(
        &self,
        spans: &[(usize, Range<usize>)],
        len: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.save_f32_with(spans, len, &mut SnapshotTransfer::new(self.data.device()))
    }

    /// [`KvCache::save_f32`] with staging shared across snapshots.
    pub fn save_f32_with(
        &self,
        spans: &[(usize, Range<usize>)],
        len: usize,
        transfer: &mut SnapshotTransfer,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.check_spans(spans, len)?;
        let (mut k, mut v) = (vec![0.0; len], vec![0.0; len]);
        if let Some(staging) = transfer.kv(self.data.device(), len)? {
            for first in (0..len).step_by(staging.len()) {
                let host = first..(first + staging.len()).min(len);
                self.copy_snapshot(staging, spans, host.clone(), Direction::Download)?;
                let raw = &staging.as_slice()[..host.len()];
                if self.values.is_some() {
                    let (key, value) = raw.split_at(raw.len() / 2);
                    expand_plane(key, &mut k[host.clone()]);
                    expand_plane(value, &mut v[host]);
                } else {
                    expand_packed(raw, &mut k[host.clone()], &mut v[host]);
                }
            }
        } else if len > 0 {
            for (slot, host) in spans {
                let (keys, values) = self.save(*slot..*slot + host.len() / self.kv_dim())?;
                keys.reinterpret_cast::<f16>()
                    .convert_to_f32_slice(&mut k[host.clone()]);
                values
                    .reinterpret_cast::<f16>()
                    .convert_to_f32_slice(&mut v[host.clone()]);
            }
        }
        Ok((k, v))
    }

    /// Restores full rows in the layout [`KvCache::save_f32`] returns.
    pub fn load_f32(
        &mut self,
        spans: &[(usize, Range<usize>)],
        k: &[f32],
        v: &[f32],
    ) -> Result<()> {
        let mut transfer = SnapshotTransfer::new(self.data.device());
        self.load_f32_with(spans, k, v, &mut transfer)
    }

    /// [`KvCache::load_f32`] with staging shared across snapshots.
    pub fn load_f32_with(
        &mut self,
        spans: &[(usize, Range<usize>)],
        k: &[f32],
        v: &[f32],
        transfer: &mut SnapshotTransfer,
    ) -> Result<()> {
        let len = k.len();
        if len != v.len() {
            return Err(Error::Shape("snapshot key and value lengths differ".into()));
        }
        self.check_spans(spans, len)?;
        if let Some(staging) = transfer.kv(self.data.device(), len)? {
            for first in (0..len).step_by(staging.len()) {
                let host = first..(first + staging.len()).min(len);
                let raw = &mut staging.as_mut_slice()[..host.len()];
                if self.values.is_some() {
                    let (key, value) = raw.split_at_mut(raw.len() / 2);
                    narrow_plane(key, &k[host.clone()]);
                    narrow_plane(value, &v[host.clone()]);
                } else {
                    narrow_packed(raw, &k[host.clone()], &v[host.clone()]);
                }
                self.copy_snapshot(staging, spans, host, Direction::Upload)?;
            }
        } else if len > 0 {
            let bits = |input: &[f32]| {
                let mut out = vec![0u16; input.len()];
                out.reinterpret_cast_mut::<f16>()
                    .convert_from_f32_slice(input);
                out
            };
            for (slot, host) in spans {
                self.load(*slot, &bits(&k[host.clone()]), &bits(&v[host.clone()]))?;
            }
        }
        Ok(())
    }

    fn check_spans(&self, spans: &[(usize, Range<usize>)], len: usize) -> Result<()> {
        let mut at = 0;
        let row = self.kv_dim();
        for (slot, host) in spans {
            let end = slot.checked_add(host.len() / row);
            if host.start != at
                || host.end < at
                || host.end > len
                || !host.len().is_multiple_of(row)
                || end.is_none_or(|end| end > self.slots())
            {
                return Err(Error::Shape("invalid key-value snapshot span".into()));
            }
            at = host.end;
        }
        if at != len {
            return Err(Error::Shape(
                "snapshot spans must cover the host plane".into(),
            ));
        }
        Ok(())
    }

    fn copy_snapshot(
        &self,
        staging: &HostBuffer<u32>,
        spans: &[(usize, Range<usize>)],
        batch: Range<usize>,
        direction: Direction,
    ) -> Result<()> {
        let mut commands = Commands::new(self.data.device())?;
        let mut copy = |buffer: &DeviceBuffer<u32>, device_at, host_at, len| {
            direction.copy(&mut commands, buffer, device_at, staging, host_at, len)
        };
        let row = self.kv_dim();
        for (slot, host) in spans {
            let first = host.start.max(batch.start);
            let end = host.end.min(batch.end);
            if first >= end {
                continue;
            }
            let device_at = slot * row + (first - host.start);
            let host_at = first - batch.start;
            let len = end - first;
            if let Some(values) = &self.values {
                copy(&self.data, device_at / 2, host_at / 2, len / 2)?;
                copy(values, device_at / 2, (batch.len() + host_at) / 2, len / 2)?;
            } else {
                copy(&self.data, device_at, host_at, len)?;
            }
        }
        commands.submit()?;
        Ok(())
    }
}
