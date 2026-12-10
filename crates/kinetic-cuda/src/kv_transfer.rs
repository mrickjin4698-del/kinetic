//! Page-locked staging for large f16 key and value transfers. Each block is
//! converted while the stream copies its neighbor.

use std::cell::OnceCell;
use std::rc::Rc;

use half::f16;
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};

use crate::{Context, DeviceBuffer, Event, PinnedBuffer, Result, Stream};

// Two 4 MiB blocks per device. Small copies use the ordinary host buffers.
const BLOCK: usize = 1 << 21;

/// Reusable scratch for snapshot transfers. Allocated on the first large
/// f16 copy, when page-locked memory is available.
#[derive(Default)]
pub struct KvTransfer {
    staging: OnceCell<Option<Staging>>,
}

impl KvTransfer {
    pub(crate) fn staging(
        &mut self,
        buffer: &DeviceBuffer<u16>,
        stream: &Stream,
        len: usize,
    ) -> Option<&mut Staging> {
        let ctx = stream.context();
        if len < BLOCK / 2 || !Rc::ptr_eq(ctx, buffer.context()) {
            return None;
        }
        self.staging.get_or_init(|| Staging::new(ctx).ok());
        let staging = self.staging.get_mut()?.as_mut()?;
        Rc::ptr_eq(ctx, &staging.ctx).then_some(staging)
    }
}

pub(crate) struct Staging {
    ctx: Rc<Context>,
    blocks: [PinnedBuffer<u16>; 2],
    done: [Event; 2],
}

impl Staging {
    fn new(ctx: &Rc<Context>) -> Result<Self> {
        Ok(Self {
            ctx: ctx.clone(),
            blocks: [
                PinnedBuffer::new(ctx, BLOCK)?,
                PinnedBuffer::new(ctx, BLOCK)?,
            ],
            done: [Event::new(ctx)?, Event::new(ctx)?],
        })
    }

    pub(crate) fn capture(
        &mut self,
        src: &DeviceBuffer<u16>,
        start: usize,
        out: &mut [f32],
        stream: &Stream,
    ) -> Result<()> {
        src.check_range(start, out.len())?;
        let drain = Drain::new(stream);
        let mut pending = None;
        for (i, begin) in (0..out.len()).step_by(BLOCK).enumerate() {
            let block = i % 2;
            let end = (begin + BLOCK).min(out.len());
            // SAFETY: this block has been expanded before reuse. The guard
            // drains queued copies if this function exits early.
            unsafe { self.blocks[block].download(0, src, start + begin..start + end, stream)? };
            self.done[block].record(stream)?;
            if let Some((previous, from, to)) = pending.replace((block, begin, end)) {
                self.expand(previous, &mut out[from..to])?;
            }
        }
        if let Some((block, from, to)) = pending {
            self.expand(block, &mut out[from..to])?;
        }
        drain.complete();
        Ok(())
    }

    fn expand(&self, block: usize, out: &mut [f32]) -> Result<()> {
        self.done[block].synchronize()?;
        self.blocks[block].as_slice()[..out.len()]
            .reinterpret_cast::<f16>()
            .convert_to_f32_slice(out);
        Ok(())
    }

    pub(crate) fn restore(
        &mut self,
        dst: &mut DeviceBuffer<u16>,
        start: usize,
        input: &[f32],
        stream: &Stream,
    ) -> Result<()> {
        dst.check_range(start, input.len())?;
        let drain = Drain::new(stream);
        let mut last = None;
        for (i, chunk) in input.chunks(BLOCK).enumerate() {
            let block = i % 2;
            if i >= 2 {
                self.done[block].synchronize()?;
            }
            self.blocks[block].as_mut_slice()[..chunk.len()]
                .reinterpret_cast_mut::<f16>()
                .convert_from_f32_slice(chunk);
            // SAFETY: this block lives until the last event completes and
            // each reuse waits for the preceding copy of that block.
            unsafe { self.blocks[block].upload(0..chunk.len(), dst, start + i * BLOCK, stream)? };
            self.done[block].record(stream)?;
            last = Some(block);
        }
        if let Some(block) = last {
            self.done[block].synchronize()?;
        }
        drain.complete();
        Ok(())
    }
}

/// Keeps the caller's buffers safe on an early return or unwind after enqueue.
struct Drain<'a>(Option<&'a Stream>);

impl<'a> Drain<'a> {
    fn new(stream: &'a Stream) -> Self {
        Self(Some(stream))
    }

    fn complete(mut self) {
        self.0 = None;
    }
}

impl Drop for Drain<'_> {
    fn drop(&mut self) {
        if let Some(stream) = self.0 {
            let _ = stream.synchronize();
        }
    }
}
