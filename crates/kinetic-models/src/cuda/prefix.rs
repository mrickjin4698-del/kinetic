//! Device snapshots of the recurrent layers of a resident prompt.

use kinetic_cuda::{DeviceBuffer, Error, Result};

use super::layer::LayerState;
use super::{shape, CudaModel, CudaState};

/// A position in a CUDA sequence and the recurrent state needed to resume it.
pub struct CudaPrefixMark {
    state_id: u64,
    position: usize,
    data: DeviceBuffer<f32>,
}

impl CudaPrefixMark {
    pub fn position(&self) -> usize {
        self.position
    }

    pub fn size_bytes(&self) -> usize {
        self.data.len() * size_of::<f32>()
    }
}

impl CudaModel<'_> {
    /// Queues a device snapshot for a single-device sequence with delta-rule
    /// layers and full attention. Returns `None` when a host mark is needed
    /// for the layer layout or the available memory.
    pub fn try_mark_prefix(
        &self,
        state: &CudaState,
        byte_limit: usize,
    ) -> Result<Option<CudaPrefixMark>> {
        assert!(state.checkpoint.is_none(), "mark inside a checkpoint");
        if state.pos == 0 || self.front != 0 || !self.shards.is_empty() {
            return Ok(None);
        }

        let mut len = 0;
        for (layer, work) in self.host.layers.iter().zip(&state.work.layers) {
            match work {
                LayerState::DeltaNet(delta) => len += delta.device_snapshot_len(),
                LayerState::Attention(_) if !layer.mixer.needs_mark() => {}
                _ => return Ok(None),
            }
        }
        let bytes = len * size_of::<f32>();
        if bytes == 0 || bytes > byte_limit {
            return Ok(None);
        }
        let (free, _) = self.memory_info()?;
        if bytes > free.saturating_sub(self.gpu.reserve) {
            return Ok(None);
        }

        let mut data = match DeviceBuffer::new(&self.gpu.ctx, len) {
            Err(Error::Cuda { code: 2, .. }) => return Ok(None),
            result => result?,
        };
        let mut start = 0;
        for layer in &state.work.layers {
            if let LayerState::DeltaNet(delta) = layer {
                delta.save_device_snapshot(state.pos, &mut data, start, &self.gpu.stream)?;
                start += delta.device_snapshot_len();
            }
        }
        Ok(Some(CudaPrefixMark {
            state_id: state.id,
            position: state.pos,
            data,
        }))
    }

    /// Queues restoring `mark` in its original sequence. The caller retains
    /// the matching prompt prefix in the sequence's attention cache.
    pub fn restore_prefix_mark(&self, state: &mut CudaState, mark: &CudaPrefixMark) -> Result<()> {
        assert!(state.checkpoint.is_none(), "restore inside a checkpoint");
        if state.id != mark.state_id || mark.position > state.pos {
            return Err(shape(
                "prefix mark does not belong to the live sequence".into(),
            ));
        }
        if mark.position == state.pos {
            return Ok(());
        }

        state.mark_is_live = false;
        let mut start = 0;
        for layer in &mut state.work.layers {
            if let LayerState::DeltaNet(delta) = layer {
                delta.load_device_snapshot(mark.position, &mark.data, start, &self.gpu.stream)?;
                start += delta.device_snapshot_len();
            }
        }
        state.cut_metadata(mark.position);
        Ok(())
    }
}
