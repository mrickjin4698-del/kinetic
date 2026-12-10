use std::ops::Range;
use std::rc::Rc;

use crate::batch::Batch;
use crate::commands::Commands;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::gemv::GemvInput;
use crate::kernels::Kernels;
use crate::memory::DeviceBuffer;

/// The recent inputs of a causal convolution: position `p` in slot
/// `p % slots` of a ring with room for `taps - 1` positions and a pass
/// more, so neither a pass nor a rollback overwrites a position still read.
pub struct ConvRing {
    data: DeviceBuffer<f32>,
    channels: usize,
    taps: usize,
    rows: usize,
}

impl ConvRing {
    /// A ring for `channels` channels of `taps` taps run in passes of up
    /// to `rows` tokens.
    pub fn new(device: &Rc<Device>, channels: usize, taps: usize, rows: usize) -> Result<Self> {
        if taps < 2 {
            return Err(Error::Shape(format!("convolution of {taps} taps")));
        }
        Ok(ConvRing {
            data: DeviceBuffer::new(device, channels * (taps - 1 + rows))?,
            channels,
            taps,
            rows,
        })
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn taps(&self) -> usize {
        self.taps
    }

    pub fn slots(&self) -> usize {
        self.taps - 1 + self.rows
    }

    /// Every slot, `channels` values each.
    pub fn save(&self) -> Result<Vec<f32>> {
        self.data.to_vec()
    }

    /// The `taps - 1` positions before `pos` as the CPU keeps them, channel
    /// by channel: value `ch * (taps - 1) + i` is channel `ch` of position
    /// `pos - (taps - 1) + i`, zero before the start. Reads only those
    /// slots, which a ring for long passes holds few of.
    pub fn save_past(&self, pos: usize) -> Result<Vec<f32>> {
        let tail = self.tail(pos);
        let mut rows = vec![0.0; tail.len()];
        for (slot, host) in tail.spans() {
            self.data.copy_range_to(slot, &mut rows[host])?;
        }
        Ok(tail.unpack(&rows))
    }

    /// Restores the live convolution rows from [`ConvRing::save_past`].
    pub fn load_past(&mut self, pos: usize, past: &[f32]) -> Result<()> {
        let tail = self.tail(pos);
        tail.check(past)?;
        let mut rows = vec![0.0; tail.len()];
        tail.pack(past, &mut rows);
        for (slot, host) in tail.spans() {
            self.data.copy_range_from(slot, &rows[host])?;
        }
        Ok(())
    }

    /// Writes every slot, as [`ConvRing::save`] gives them.
    pub fn load(&mut self, slots: &[f32]) -> Result<()> {
        self.data.copy_from(slots)
    }

    pub(crate) fn data(&self) -> &DeviceBuffer<f32> {
        &self.data
    }

    pub(crate) fn tail(&self, pos: usize) -> ConvTail {
        let width = self.taps - 1;
        let live = pos.min(width);
        let start = (pos - live) % self.slots();
        let first = live.min(self.slots() - start);
        ConvTail {
            channels: self.channels,
            width,
            rows: [
                start * self.channels..(start + first) * self.channels,
                0..(live - first) * self.channels,
            ],
        }
    }

    /// Device bytes held.
    pub fn size_bytes(&self) -> usize {
        4 * self.data.len()
    }

    pub(crate) fn check(&self, rows: usize, channels: usize, taps: usize) -> Result<()> {
        if self.channels == channels && self.taps == taps && self.rows >= rows {
            Ok(())
        } else {
            Err(Error::Shape(format!(
                "ring of {} channels and {} taps for passes of {}",
                self.channels, self.taps, self.rows
            )))
        }
    }
}

/// Live convolution rows and their channel-major host layout.
pub(crate) struct ConvTail {
    channels: usize,
    width: usize,
    rows: [Range<usize>; 2],
}

impl ConvTail {
    pub(crate) fn len(&self) -> usize {
        self.rows[0].len() + self.rows[1].len()
    }

    pub(crate) fn spans(&self) -> impl Iterator<Item = (usize, Range<usize>)> {
        let split = self.rows[0].len();
        [
            (self.rows[0].start, 0..split),
            (self.rows[1].start, split..self.len()),
        ]
        .into_iter()
        .filter(|(_, host)| !host.is_empty())
    }

    pub(crate) fn check(&self, past: &[f32]) -> Result<()> {
        if past.len() != self.channels * self.width {
            return Err(Error::Shape(
                "convolution snapshot has the wrong length".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn unpack(&self, rows: &[f32]) -> Vec<f32> {
        let mut past = vec![0.0; self.channels * self.width];
        let channels = self.channels.max(1);
        let before = self.width - rows.len() / channels;
        for (i, row) in rows.chunks_exact(channels).enumerate() {
            for (ch, &x) in row.iter().enumerate() {
                past[ch * self.width + before + i] = x;
            }
        }
        past
    }

    pub(crate) fn pack(&self, past: &[f32], rows: &mut [f32]) {
        let channels = self.channels.max(1);
        let before = self.width - rows.len() / channels;
        for (i, row) in rows.chunks_exact_mut(channels).enumerate() {
            for (ch, x) in row.iter_mut().enumerate() {
                *x = past[ch * self.width + before + i];
            }
        }
    }
}

/// Rows of `stride` values from element `at` on: a part of each token's
/// row of a buffer.
#[derive(Clone, Copy)]
pub struct Strided<'a> {
    pub data: &'a DeviceBuffer<f32>,
    pub stride: usize,
    pub at: usize,
}

impl Strided<'_> {
    fn holds(&self, rows: usize, len: usize) -> bool {
        (rows <= 1 || self.at + len <= self.stride)
            && (rows.max(1) - 1) * self.stride + self.at + len <= self.data.len()
    }
}

impl Kernels {
    /// Records the residual short convolution of every token of the batch,
    /// `(x + c) / sqrt(k + 1)`, where `c` is the causal convolution of each
    /// channel of `x` with its `taps` weights, oldest input first, and `k`
    /// the number of taps. With `dynamic`, the rows of `x.data` also hold
    /// `taps` more weights per head of `head_len` channels at element `at`,
    /// newest input first, that add to `c` and count in `k`. With
    /// `accumulate` the result is added to `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_conv(
        &self,
        batch: &Batch,
        x: Strided,
        dynamic: Option<(usize, usize)>,
        weight: &DeviceBuffer<f32>,
        ring: &ConvRing,
        out: Strided,
        accumulate: bool,
        commands: &mut Commands,
    ) -> Result<()> {
        let (len, taps, rows) = (ring.channels, ring.taps, batch.rows());
        let (taps_at, head_len) = dynamic.unwrap_or((0, len));
        let lags = Strided { at: taps_at, ..x };
        let fits = head_len > 0
            && len.is_multiple_of(head_len)
            && weight.len() == len * taps
            && x.holds(rows, len)
            && (dynamic.is_none() || lags.holds(rows, len / head_len * taps))
            && out.holds(rows, len);
        ring.check(batch.rows(), len, taps)?;
        if !fits {
            return Err(Error::Shape(format!(
                "residual convolution of {rows} rows of {len}"
            )));
        }
        // SAFETY: matches residual_conv.wgsl: the batch, the input rows,
        // weights, ring and output at bindings 0..4, then its shape. Every
        // row the batch can name holds its parts, checked above, the ring
        // its slots; invocations past them return.
        unsafe {
            commands.dispatch(
                &self.residual_conv,
                &[
                    batch.device().allocation(),
                    x.data.allocation(),
                    weight.allocation(),
                    ring.data.allocation(),
                    out.data.allocation(),
                ],
                &[
                    len as u32,
                    taps as u32,
                    ring.slots() as u32,
                    x.stride as u32,
                    x.at as u32,
                    taps_at as u32,
                    dynamic.is_some() as u32,
                    head_len as u32,
                    out.stride as u32,
                    out.at as u32,
                    accumulate as u32,
                ],
                [len.div_ceil(256) as u32, rows as u32, 1],
            )
        };
        Ok(())
    }

    /// Records the gated short convolution of every token of the batch:
    /// a row of `bcx` holds the input gates, output gates and values,
    /// `out.width()` each; `weight` holds `taps` weights per channel, the
    /// oldest input's first.
    pub fn short_conv(
        &self,
        batch: &Batch,
        bcx: &DeviceBuffer<f32>,
        weight: &DeviceBuffer<f32>,
        ring: &ConvRing,
        out: &GemvInput,
        commands: &mut Commands,
    ) -> Result<()> {
        let (len, rows) = (out.width(), batch.rows());
        ring.check(batch.rows(), len, ring.taps)?;
        if bcx.len() < 3 * rows * len || weight.len() != len * ring.taps || out.rows() < rows {
            return Err(Error::Shape(format!(
                "short convolution of {rows} rows of {len}"
            )));
        }
        let [ox, oq, od] = out.outputs();
        // SAFETY: matches short_conv.wgsl: the batch, bcx, weights, ring and
        // the three output buffers at bindings 0..6, then length, taps and
        // slots. Every buffer holds the batch's rows and the ring its
        // slots, checked above; invocations past them return.
        unsafe {
            commands.dispatch(
                &self.short_conv,
                &[
                    batch.device().allocation(),
                    bcx.allocation(),
                    weight.allocation(),
                    ring.data.allocation(),
                    ox,
                    oq,
                    od,
                ],
                &[len as u32, ring.taps as u32, ring.slots() as u32],
                [len.div_ceil(256) as u32, rows as u32, 1],
            )
        };
        Ok(())
    }
}
