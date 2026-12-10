//! Exact host copies of device states, in the form the CPU path keeps, so
//! the warm cache can store and restore them.

use std::cell::Cell;
use std::ops::Range;

use kinetic_vulkan::{KvCache, SnapshotTransfer};

use super::layer::{LayerState, VulkanLayer};
use super::{VulkanModel, VulkanState};
use crate::device_state::window_spans;
use crate::model::Mark;
use crate::warm::Runner;
use crate::{Model, State};

type R<T> = kinetic_vulkan::Result<T>;

fn snapshot_spans(
    c: &KvCache,
    window: Option<usize>,
    pos: usize,
) -> (Vec<(usize, Range<usize>)>, usize) {
    let row = c.kv_dim();
    let len = window.map_or(pos, |w| pos.min(w)) * row;
    let Some(w) = window else {
        return (vec![(0, 0..len)], len);
    };
    let mut spans: Vec<_> = window_spans(c.slots(), w, pos, row).collect();
    spans.sort_unstable_by_key(|(_, host)| host.start);
    (spans, len)
}

fn save_cache(
    c: &KvCache,
    window: Option<usize>,
    pos: usize,
    transfer: &mut SnapshotTransfer,
) -> R<Vec<Vec<f32>>> {
    let (spans, len) = snapshot_spans(c, window, pos);
    let (k, v) = c.save_f32_with(&spans, len, transfer)?;
    Ok(vec![k, v])
}

fn load_cache(
    c: &mut KvCache,
    window: Option<usize>,
    pos: usize,
    k: &[f32],
    v: &[f32],
    transfer: &mut SnapshotTransfer,
) -> R<()> {
    let (spans, _) = snapshot_spans(c, window, pos);
    c.load_f32_with(&spans, k, v, transfer)
}

impl VulkanLayer {
    /// The state after `pos` tokens as the buffers of the CPU mixer state,
    /// in the order of `MixerState::buffers`.
    fn save(
        &self,
        state: &LayerState,
        pos: usize,
        transfer: &mut SnapshotTransfer,
    ) -> R<Vec<Vec<f32>>> {
        match state {
            LayerState::Attention(c) => save_cache(c, self.window(), pos, transfer),
            LayerState::ShortConv(ring) => Ok(vec![ring.save_past(pos)?]),
            LayerState::DeltaNet(s) => {
                let (state, past) = s.save_snapshot(pos, transfer)?;
                Ok(vec![state, past])
            }
            LayerState::Relative(s) => {
                let mut bufs = save_cache(&s.kv, self.window(), pos, transfer)?;
                for ring in &s.rings {
                    bufs.push(ring.save_past(pos)?);
                }
                Ok(bufs)
            }
        }
    }

    /// Fills `state` from buffers in the order [`VulkanLayer::save`] gives.
    fn load(
        &self,
        state: &mut LayerState,
        pos: usize,
        bufs: &[&[f32]],
        transfer: &mut SnapshotTransfer,
    ) -> R<()> {
        match state {
            LayerState::Attention(c) => {
                load_cache(c, self.window(), pos, bufs[0], bufs[1], transfer)
            }
            LayerState::ShortConv(ring) => ring.load_past(pos, bufs[0]),
            LayerState::DeltaNet(s) => s.load_snapshot(pos, bufs[0], bufs[1], transfer),
            LayerState::Relative(s) => {
                load_cache(&mut s.kv, self.window(), pos, bufs[0], bufs[1], transfer)?;
                for (ring, past) in s.rings.iter_mut().zip(&bufs[2..]) {
                    ring.load_past(pos, past)?;
                }
                Ok(())
            }
        }
    }
}

impl VulkanModel<'_> {
    /// The host form of `state`, which `model`, the model this one was
    /// uploaded from, runs on the CPU. It holds exactly the device values,
    /// so [`VulkanModel::device_state`] gives the same state back.
    pub fn host_state(&self, model: &Model, state: &VulkanState) -> R<State> {
        assert!(state.checkpoint.is_none(), "host copy inside a checkpoint");
        let mut host = model.new_state();
        host.pos = state.pos;
        let layers = self.slot_layers().zip(&state.layers).zip(&mut host.layers);
        let mut transfer = self.gpu.snapshots.borrow_mut();
        for ((layer, s), hs) in layers {
            for (dst, src) in
                hs.buffers_mut()
                    .into_iter()
                    .zip(layer.save(s, state.pos, &mut transfer)?)
            {
                *dst = src;
            }
        }
        host.marks = state.marks.clone();
        Ok(host)
    }

    /// A new device state holding `state`, the host form of one this model
    /// ran, as [`VulkanModel::host_state`] or the warm cache give it.
    pub fn device_state(&self, state: &State) -> R<VulkanState> {
        let mut dev = self.new_state()?;
        self.load_state(&mut dev, state)?;
        Ok(dev)
    }

    /// [`VulkanModel::device_state`] into the buffers of `dev`, a state of
    /// this model whose contents it replaces.
    pub fn load_state(&self, dev: &mut VulkanState, state: &State) -> R<()> {
        dev.pos = state.pos;
        dev.checkpoint = None;
        let layers = self.slot_layers().zip(&mut dev.layers).zip(&state.layers);
        let mut transfer = self.gpu.snapshots.borrow_mut();
        for ((layer, s), hs) in layers {
            layer.load(s, state.pos, &hs.buffers(), &mut transfer)?;
        }
        dev.marks = state.marks.clone();
        Ok(())
    }

    /// Keeps host copies of the layers a truncation cannot cut back in
    /// place, as [`Model::mark`] does.
    fn mark(&self, model: &Model, state: &mut VulkanState) -> R<()> {
        if state.marks.last().is_some_and(|m| m.pos == state.pos) {
            return Ok(());
        }
        let mut layers = Vec::with_capacity(self.layers.len());
        let all = self.slot_layers().zip(&state.layers).zip(&model.layers);
        let mut transfer = self.gpu.snapshots.borrow_mut();
        for ((layer, s), host) in all {
            layers.push(match host.mixer.needs_mark() {
                true => {
                    let mut hs = host.mixer.new_state();
                    for (dst, src) in
                        hs.buffers_mut()
                            .into_iter()
                            .zip(layer.save(s, state.pos, &mut transfer)?)
                    {
                        *dst = src;
                    }
                    Some(hs)
                }
                false => None,
            });
        }
        state.marks.push(Mark {
            pos: state.pos,
            layers: layers.into(),
        });
        Ok(())
    }
}

/// Runs the uncached part of warm prefills on the device: `gpu`, uploaded
/// from `model`. The first state restored reuses the buffers of `spare`.
pub struct VulkanRunner<'a, 'm> {
    pub gpu: &'a VulkanModel<'m>,
    pub model: &'a Model<'m>,
    pub spare: Cell<Option<VulkanState>>,
}

fn device<T>(r: R<T>) -> T {
    r.unwrap_or_else(|e| panic!("Vulkan: {e}"))
}

/// Panics on device failures, as [`Target`](crate::speculative::Target) does.
impl Runner for VulkanRunner<'_, '_> {
    type State = VulkanState;

    fn restore(&self, state: State) -> VulkanState {
        self.restore_ref(&state)
    }

    fn restore_ref(&self, state: &State) -> VulkanState {
        match self.spare.take() {
            Some(mut dev) => {
                device(self.gpu.load_state(&mut dev, state));
                dev
            }
            None => device(self.gpu.device_state(state)),
        }
    }

    fn len(&self, state: &VulkanState) -> usize {
        state.len()
    }

    fn forward(&self, state: &mut VulkanState, tokens: &[u32]) -> Vec<f32> {
        // a warm start runs only prompt tokens
        self.gpu.set_prompt(state, true);
        let out = self.gpu.last_logits(state, tokens);
        self.gpu.set_prompt(state, false);
        device(out)
    }

    fn mark(&self, state: &mut VulkanState) {
        device(self.gpu.mark(self.model, state));
    }

    fn restore_rate(&self) -> f64 {
        // perf: staging copies, ~1 GB/s on the RTX 3060 Laptop; the cache
        // times its own restores after the first
        1.0 / 1e9
    }
}

#[cfg(test)]
mod tests {
    use half::f16;
    use kinetic_vulkan::{AttentionGate, AttentionShape, Device};

    use super::*;
    use crate::device_state::slots_to_window;

    #[test]
    #[ignore = "needs a Vulkan device"]
    fn snapshots_preserve_bits_in_packed_and_planar_caches() {
        let devices = crate::vulkan::devices().unwrap();
        assert!(!devices.is_empty(), "a Vulkan device is required");
        let shape = AttentionShape {
            n_head: 1,
            n_head_kv: 1,
            head_dim: 256,
            rope_dims: 0,
            rope_adjacent: false,
            norm_after_rope: false,
            gate: AttentionGate::None,
            window: None,
            scale: 0.0625,
            eps: 1e-5,
        };
        for physical in devices {
            let device = Device::new(&physical).unwrap();
            let mut transfer = SnapshotTransfer::new(&device);
            println!("Testing snapshots on {}", device.info().name);
            for packed in [true, false] {
                let new = if packed {
                    KvCache::new
                } else {
                    KvCache::new_planar
                };
                for (capacity, window, heads, prefixes) in [
                    (3, Some(5), 1, &[0usize, 3][..]),
                    (32, Some(5), 1, &[3, 6, 10, 19, 26][..]),
                    // The staging boundary falls inside a row with three heads.
                    (5_477, None, 3, &[5_477][..]),
                ] {
                    let shape = AttentionShape {
                        n_head: heads,
                        n_head_kv: heads,
                        window,
                        ..shape.clone()
                    };
                    let row = shape.kv_dim();
                    let mut source = new(&device, &shape, capacity, 3).unwrap();
                    let mut restored = new(&device, &shape, capacity, 3).unwrap();
                    let slots = source.slots();
                    let data = |seed: usize| -> Vec<u16> {
                        (0..slots * row)
                            .map(|i| ((i * 487 + seed) as u16) & 0xfbff)
                            .collect()
                    };
                    let (keys, values) = (data(0), data(0x8000));
                    source.load(0, &keys, &values).unwrap();
                    restored.load(0, &data(19), &data(113)).unwrap();
                    for &pos in prefixes {
                        let capture = save_cache(&source, window, pos, &mut transfer).unwrap();
                        let w = window.unwrap_or(pos);
                        for (plane, raw) in capture.iter().zip([&keys, &values]) {
                            let expected = slots_to_window(raw, row, w, pos);
                            assert!(plane.iter().map(|x| x.to_bits()).eq(expected
                                .into_iter()
                                .map(|b| f16::from_bits(b).to_f32().to_bits())));
                        }
                        let before = restored.save(0..slots).unwrap();
                        load_cache(
                            &mut restored,
                            window,
                            pos,
                            &capture[0],
                            &capture[1],
                            &mut transfer,
                        )
                        .unwrap();
                        let after = restored.save(0..slots).unwrap();
                        let live_rows = pos.min(w);
                        let first = (pos - live_rows) % slots;
                        for slot in 0..slots {
                            let live = (slot + slots - first) % slots < live_rows;
                            let (k, v) = if live {
                                (&keys, &values)
                            } else {
                                (&before.0, &before.1)
                            };
                            let range = slot * row..(slot + 1) * row;
                            assert_eq!(after.0[range.clone()], k[range.clone()]);
                            assert_eq!(after.1[range.clone()], v[range]);
                        }
                    }
                }
            }
        }
    }
}
