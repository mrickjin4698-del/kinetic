//! Batched transfers between the device's half-precision slots and the
//! CPU's f32 snapshot. The staging buffer uses one word per pair of key
//! and value elements.

use std::ops::Range;

use half::f16;
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};

use crate::{Commands, DeviceBuffer, Error, HostBuffer, Result};

use super::KvCache;

// Stage at most 16 MiB, even when a full attention cache is much longer.
const STAGING_WORDS: usize = 4 << 20;
const CONVERSION_VALUES: usize = 4096;

enum Direction {
    Download,
    Upload,
}

impl KvCache {
    /// Captures complete rows into two planes of `len` values. Each span
    /// is a first device slot and a range in the host plane. The ranges
    /// cover the host plane in order.
    pub fn save_f32(
        &self,
        spans: &[(usize, Range<usize>)],
        len: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.check_spans(spans, len)?;
        let (mut k, mut v) = (vec![0.0; len], vec![0.0; len]);
        if let Some(staging) = self.snapshot_staging(len)? {
            for first in (0..len).step_by(staging.len()) {
                let host = first..(first + staging.len()).min(len);
                self.copy_snapshot(&staging, spans, host.clone(), Direction::Download)?;
                let raw = &staging.as_slice()[..host.len()];
                if self.values.is_some() {
                    let (key, value) = raw.split_at(raw.len() / 2);
                    expand(key.iter().copied(), &mut k[host.clone()]);
                    expand(value.iter().copied(), &mut v[host]);
                } else {
                    expand(raw.iter().step_by(2).copied(), &mut k[host.clone()]);
                    expand(raw.iter().skip(1).step_by(2).copied(), &mut v[host]);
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
        let len = k.len();
        if len != v.len() {
            return Err(Error::Shape("snapshot key and value lengths differ".into()));
        }
        self.check_spans(spans, len)?;
        if let Some(mut staging) = self.snapshot_staging(len)? {
            for first in (0..len).step_by(staging.len()) {
                let host = first..(first + staging.len()).min(len);
                let raw = &mut staging.as_mut_slice()[..host.len()];
                if self.values.is_some() {
                    let (key, value) = raw.split_at_mut(raw.len() / 2);
                    narrow(key.iter_mut(), &k[host.clone()]);
                    narrow(value.iter_mut(), &v[host.clone()]);
                } else {
                    narrow(raw.iter_mut().step_by(2), &k[host.clone()]);
                    narrow(raw.iter_mut().skip(1).step_by(2), &v[host.clone()]);
                }
                self.copy_snapshot(&staging, spans, host, Direction::Upload)?;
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

    fn snapshot_staging(&self, len: usize) -> Result<Option<HostBuffer<u32>>> {
        // Metal's device buffers already support direct host copies.
        if len == 0 || cfg!(metal_driver) {
            return Ok(None);
        }
        // Both directions process the mapping on the CPU.
        match HostBuffer::new_readback(self.data.device(), len.min(STAGING_WORDS)) {
            Ok(buffer) => Ok(Some(buffer)),
            Err(e) if e.does_not_fit() => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn copy_snapshot(
        &self,
        staging: &HostBuffer<u32>,
        spans: &[(usize, Range<usize>)],
        batch: Range<usize>,
        direction: Direction,
    ) -> Result<()> {
        let mut commands = Commands::new(self.data.device())?;
        let mut copy = |buffer: &DeviceBuffer<u32>, device_at, host_at, len| match direction {
            Direction::Download => commands.download(buffer, device_at, staging, host_at, len),
            Direction::Upload => commands.upload(staging, host_at, buffer, device_at, len),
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

fn expand(mut words: impl Iterator<Item = u32>, output: &mut [f32]) {
    let mut bits = [0; CONVERSION_VALUES];
    for chunk in output.chunks_mut(CONVERSION_VALUES) {
        let bits = &mut bits[..chunk.len()];
        for (pair, word) in bits.chunks_exact_mut(2).zip(words.by_ref()) {
            pair[0] = word as u16;
            pair[1] = (word >> 16) as u16;
        }
        bits.reinterpret_cast::<f16>().convert_to_f32_slice(chunk);
    }
}

fn narrow<'a>(mut words: impl Iterator<Item = &'a mut u32>, input: &[f32]) {
    let mut bits = [0u16; CONVERSION_VALUES];
    for chunk in input.chunks(CONVERSION_VALUES) {
        let bits = &mut bits[..chunk.len()];
        bits.reinterpret_cast_mut::<f16>()
            .convert_from_f32_slice(chunk);
        for (pair, word) in bits.chunks_exact(2).zip(words.by_ref()) {
            *word = u32::from(pair[0]) | (u32::from(pair[1]) << 16);
        }
    }
}
