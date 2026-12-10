//! Exact host copies of device states, in the form the CPU path keeps, so
//! the warm cache can store and restore them. Cached keys and values come
//! back as f32 and return unchanged; every other value is f32 already.

use std::cell::Cell;

use kinetic_cuda::{HostState, KvCache, Stream};

use super::layer::{CudaMixer, LayerState};
use super::{CudaModel, CudaState, Gpu};
use crate::blocks::MixerState;
use crate::device_state::{past_to_ring, ring_to_past, window_spans};
use crate::model::Mark;
use crate::warm::Runner;
use crate::{Model, State};

impl CudaMixer {
    /// The state after `pos` tokens as the buffers of the CPU mixer state,
    /// in the order of `MixerState::buffers`.
    fn save(
        &self,
        gpu: &Gpu,
        state: &LayerState,
        pos: usize,
    ) -> kinetic_cuda::Result<Vec<Vec<f32>>> {
        Ok(match (self, state) {
            (CudaMixer::Attention(a), LayerState::Attention(c)) => {
                let (k, v) = save_cache(gpu, c, a.window(), pos)?;
                vec![k, v]
            }
            (CudaMixer::DeltaNet(d), LayerState::DeltaNet(s)) => {
                recurrent(s.save()?, d.conv(), pos)
            }
            (CudaMixer::ShortConv(c), LayerState::ShortConv(s)) => {
                let (channels, taps) = c.conv();
                let host = s.save()?;
                vec![ring_to_past(
                    &host.ring,
                    host.ring_rows,
                    channels,
                    taps,
                    pos,
                )]
            }
            (CudaMixer::Mamba2(m), LayerState::Mamba2(s)) => recurrent(s.save()?, m.conv(), pos),
            (CudaMixer::Parallel(ms), LayerState::Parallel(ss)) => {
                let mut out = Vec::new();
                for (m, s) in ms.iter().zip(ss) {
                    out.extend(m.save(gpu, s, pos)?);
                }
                out
            }
            (CudaMixer::Relative(r), LayerState::Relative(s)) => {
                let (k, v) = save_cache(gpu, &s.kv, r.weights.window(), pos)?;
                let mut out = vec![k, v];
                for ((channels, taps), conv) in r.weights.convs().into_iter().zip(&s.convs) {
                    let host = conv.save()?;
                    out.push(ring_to_past(
                        &host.ring,
                        host.ring_rows,
                        channels,
                        taps,
                        pos,
                    ));
                }
                out
            }
            _ => unreachable!("state does not belong to this mixer"),
        })
    }

    /// Fills a fresh `state` from buffers in the order [`CudaMixer::save`]
    /// gives them, and returns the buffers it did not use.
    fn load<'b>(
        &self,
        gpu: &Gpu,
        state: &mut LayerState,
        pos: usize,
        bufs: &'b [&'b [f32]],
    ) -> kinetic_cuda::Result<&'b [&'b [f32]]> {
        let ring = |rows, (channels, taps), past| HostState {
            ring: past_to_ring(past, channels, taps, pos, rows),
            ring_rows: rows,
            state: Vec::new(),
        };
        match (self, state) {
            (CudaMixer::Attention(a), LayerState::Attention(c)) => {
                load_cache(gpu, c, a.window(), pos, bufs[0], bufs[1])?;
                Ok(&bufs[2..])
            }
            (CudaMixer::DeltaNet(d), LayerState::DeltaNet(s)) => {
                let host = ring(s.ring_rows(), d.conv(), bufs[1]);
                s.load(&HostState {
                    state: bufs[0].to_vec(),
                    ..host
                })?;
                Ok(&bufs[2..])
            }
            (CudaMixer::ShortConv(c), LayerState::ShortConv(s)) => {
                s.load(&ring(s.ring_rows(), c.conv(), bufs[0]))?;
                Ok(&bufs[1..])
            }
            (CudaMixer::Mamba2(m), LayerState::Mamba2(s)) => {
                let host = ring(s.ring_rows(), m.conv(), bufs[1]);
                s.load(&HostState {
                    state: bufs[0].to_vec(),
                    ..host
                })?;
                Ok(&bufs[2..])
            }
            (CudaMixer::Parallel(ms), LayerState::Parallel(ss)) => {
                let mut rest = bufs;
                for (m, s) in ms.iter().zip(ss) {
                    rest = m.load(gpu, s, pos, rest)?;
                }
                Ok(rest)
            }
            (CudaMixer::Relative(r), LayerState::Relative(s)) => {
                load_cache(gpu, &mut s.kv, r.weights.window(), pos, bufs[0], bufs[1])?;
                let convs = r.weights.convs().into_iter().zip(&mut s.convs);
                for ((shape, conv), past) in convs.zip(&bufs[2..6]) {
                    conv.load(&ring(conv.ring_rows(), shape, past))?;
                }
                Ok(&bufs[6..])
            }
            _ => unreachable!("state does not belong to this mixer"),
        }
    }
}

/// The CPU buffers of a recurrent state: the state, then the window.
fn recurrent(host: HostState, (channels, taps): (usize, usize), pos: usize) -> Vec<Vec<f32>> {
    let past = ring_to_past(&host.ring, host.ring_rows, channels, taps, pos);
    vec![host.state, past]
}

/// The CPU layout of a cache after `pos` tokens: every position in order,
/// or for a window the last `w` of them at index `p % w`.
fn save_cache(
    gpu: &Gpu,
    c: &KvCache,
    window: Option<usize>,
    pos: usize,
) -> kinetic_cuda::Result<(Vec<f32>, Vec<f32>)> {
    let mut transfer = gpu.kv_transfer.borrow_mut();
    let Some(w) = window else {
        return c.save_staged(0..pos, &mut transfer, &gpu.stream);
    };
    let row = c.kv_dim();
    let len = pos.min(w) * row;
    let (mut k, mut v) = (vec![0.0; len], vec![0.0; len]);
    for (slot, host) in window_spans(c.slots(), w, pos, row) {
        c.save_staged_into(
            slot,
            &mut k[host.clone()],
            &mut v[host],
            &mut transfer,
            &gpu.stream,
        )?;
    }
    Ok((k, v))
}

/// Writes a cache in the layout of [`save_cache`] back to the device.
fn load_cache(
    gpu: &Gpu,
    c: &mut KvCache,
    window: Option<usize>,
    pos: usize,
    k: &[f32],
    v: &[f32],
) -> kinetic_cuda::Result<()> {
    let mut transfer = gpu.kv_transfer.borrow_mut();
    let Some(w) = window else {
        return c.load_staged(0, k, v, &mut transfer, &gpu.stream);
    };
    for (slot, host) in window_spans(c.slots(), w, pos, c.kv_dim()) {
        c.load_staged(slot, &k[host.clone()], &v[host], &mut transfer, &gpu.stream)?;
    }
    Ok(())
}

/// Zeroes a recurrent layer's state; caches simply start over.
pub(super) fn clear_layer(state: &mut LayerState, stream: &Stream) -> kinetic_cuda::Result<()> {
    match state {
        LayerState::Attention(_) => Ok(()),
        LayerState::DeltaNet(s) => s.clear(stream),
        LayerState::ShortConv(s) => s.clear(stream),
        LayerState::Mamba2(s) => s.clear(stream),
        LayerState::Parallel(ss) => ss.iter_mut().try_for_each(|s| clear_layer(s, stream)),
        LayerState::Relative(s) => s.convs.iter_mut().try_for_each(|c| c.clear(stream)),
    }
}

impl CudaModel<'_> {
    /// The host form of `state`, which `model`, the model this one was
    /// uploaded from, runs on the CPU. It holds exactly the device values,
    /// so [`CudaModel::device_state`] gives the same state back.
    pub fn host_state(&self, model: &Model, state: &CudaState) -> kinetic_cuda::Result<State> {
        assert!(state.checkpoint.is_none(), "host copy inside a checkpoint");
        let mut host = model.new_state();
        host.pos = state.pos;
        host.layers[..self.front].clone_from_slice(&state.work.front);
        let mark = state
            .marks
            .last()
            .filter(|m| state.mark_is_live && m.pos == state.pos);
        for (i, ((gpu, layer, ls), hs)) in self
            .layer_states(&state.work)
            .zip(&mut host.layers[self.front..])
            .enumerate()
        {
            if let Some(saved) = mark.and_then(|m| m.layers[self.front + i].as_ref()) {
                *hs = saved.clone();
                continue;
            }
            let bufs = layer.mixer.save(gpu, ls, state.pos)?;
            for (dst, src) in hs.buffers_mut().into_iter().zip(bufs) {
                *dst = src;
            }
        }
        host.marks = state.marks.clone();
        Ok(host)
    }

    /// A new device state holding `state`, the host form of one this model
    /// ran, as [`CudaModel::host_state`] or the warm cache give it.
    pub fn device_state(&self, state: &State) -> kinetic_cuda::Result<CudaState> {
        let mut dev = self.new_state()?;
        self.load_state(&mut dev, state)?;
        Ok(dev)
    }

    /// [`CudaModel::device_state`] into the buffers of `dev`, a state of
    /// this model whose contents it replaces, which saves allocating them.
    pub fn load_state(&self, dev: &mut CudaState, state: &State) -> kinetic_cuda::Result<()> {
        // An imported mark can hold different values from the live layers
        // at the same length.
        dev.mark_is_live = false;
        if state.pos == 0 {
            return self.reset_state(dev);
        }
        dev.pos = state.pos;
        dev.checkpoint = None;
        dev.work.front = state.layers[..self.front].to_vec();
        for ((gpu, layer, ls), hs) in self
            .device_layers(&mut dev.work)
            .zip(&state.layers[self.front..])
        {
            layer.mixer.load(gpu, ls, state.pos, &hs.buffers())?;
        }
        dev.marks = state.marks.clone();
        Ok(())
    }

    /// Empties `dev`, a state of this model, for a new sequence in the same
    /// buffers: recurrent layers are zeroed on the device, the layers on the
    /// host start afresh, caches simply start over.
    pub fn reset_state(&self, dev: &mut CudaState) -> kinetic_cuda::Result<()> {
        if dev.pos == 0 && dev.checkpoint.is_none() {
            return Ok(());
        }
        dev.pos = 0;
        dev.checkpoint = None;
        dev.forget_marks();
        dev.work.batch.set_grid_shift(0);
        dev.work.front = self.new_front();
        self.device_layers(&mut dev.work)
            .try_for_each(|(gpu, _, s)| clear_layer(s, &gpu.stream))
    }

    /// The longest length up to `len` that [`CudaModel::truncate`] returns
    /// `state` to, as [`Model::reach`] gives it for a host state.
    pub fn reach(&self, model: &Model, state: &CudaState, len: usize) -> usize {
        model.reach_marks(state.pos, &state.marks, len)
    }

    /// Cuts `state` back to `len` tokens on the device as [`Model::truncate`]
    /// cuts a host state: to the length [`CudaModel::reach`] gives, the
    /// layers that cannot cut back in place restored from the mark there.
    /// Returns the length reached.
    pub fn truncate(
        &self,
        model: &Model,
        state: &mut CudaState,
        len: usize,
    ) -> kinetic_cuda::Result<usize> {
        assert!(state.checkpoint.is_none(), "truncate inside a checkpoint");
        let to = self.reach(model, state, len);
        if to == state.pos {
            return Ok(to);
        }
        if to == 0 {
            self.reset_state(state)?;
            return Ok(0);
        }
        state.mark_is_live = false;
        let mark = state.marks.iter().position(|m| m.pos == to);
        let saved = |i: usize| mark.and_then(|m| state.marks[m].layers[i].as_ref());
        for (i, (host, ls)) in model.layers.iter().zip(&mut state.work.front).enumerate() {
            match saved(i) {
                Some(s) => *ls = s.clone(),
                None => host.mixer.truncate(ls, to),
            }
        }
        let marks = &state.marks;
        let saved = |i: usize| mark.and_then(|m| marks[m].layers[i].as_ref());
        for (i, (gpu, layer, ls)) in self.device_layers(&mut state.work).enumerate() {
            if let Some(s) = saved(self.front + i) {
                layer.mixer.load(gpu, ls, to, &s.buffers())?;
            }
        }
        state.marks.retain(|m| m.pos <= to);
        state.pos = to;
        Ok(to)
    }

    /// Keeps host copies of the layers a truncation cannot cut back in
    /// place, as [`Model::mark`] does.
    fn mark(&self, model: &Model, state: &mut CudaState) -> kinetic_cuda::Result<()> {
        if state.marks.last().is_some_and(|m| m.pos == state.pos) {
            return Ok(());
        }
        let mut layers: Vec<Option<MixerState>> = model.layers[..self.front]
            .iter()
            .zip(&state.work.front)
            .map(|(host, ls)| host.mixer.needs_mark().then(|| ls.clone()))
            .collect();
        for ((gpu, layer, ls), host) in self
            .layer_states(&state.work)
            .zip(&model.layers[self.front..])
        {
            layers.push(match host.mixer.needs_mark() {
                true => {
                    let mut hs = host.mixer.new_state();
                    let bufs = layer.mixer.save(gpu, ls, state.pos)?;
                    for (dst, src) in hs.buffers_mut().into_iter().zip(bufs) {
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
        state.mark_is_live = state.checkpoint.is_none();
        Ok(())
    }
}

/// Runs the uncached part of warm prefills on the device: `gpu`, uploaded
/// from `model`. The first state restored reuses the buffers of `spare`.
pub struct CudaRunner<'a, 'm> {
    pub gpu: &'a CudaModel<'m>,
    pub model: &'a Model<'m>,
    pub spare: Cell<Option<CudaState>>,
}

fn device<T>(r: kinetic_cuda::Result<T>) -> T {
    r.unwrap_or_else(|e| panic!("CUDA: {e}"))
}

/// Panics on device failures, as [`Target`](crate::speculative::Target) does.
impl Runner for CudaRunner<'_, '_> {
    type State = CudaState;

    fn restore(&self, state: State) -> CudaState {
        self.restore_ref(&state)
    }

    fn restore_ref(&self, state: &State) -> CudaState {
        match self.spare.take() {
            Some(mut dev) => {
                device(self.gpu.load_state(&mut dev, state));
                dev
            }
            None => device(self.gpu.device_state(state)),
        }
    }

    fn len(&self, state: &CudaState) -> usize {
        state.len()
    }

    fn forward(&self, state: &mut CudaState, tokens: &[u32]) -> Vec<f32> {
        device(self.gpu.run(state, tokens, false)).logits
    }

    fn advance_batch(&self, state: &mut CudaState, tokens: &[u32]) {
        if !device(self.gpu.advance_prompt_state(state, tokens)) {
            drop(self.forward(state, tokens));
        }
    }

    fn mark(&self, state: &mut CudaState) {
        device(self.gpu.mark(self.model, state));
    }

    fn restore_rate(&self) -> f64 {
        // Narrowing keys and values and copying over PCIe, as measured on
        // an RTX 3060 Laptop; the cache then times its own restores.
        1.0 / 1.5e9
    }
}

#[cfg(test)]
mod tests {
    use kinetic_cuda::{AttentionShape, Context, Device, KvType};
    use kinetic_gguf::GgufFile;

    use super::*;
    use crate::device_state::slots_to_window;

    fn same_bits(a: &[f32], b: &[f32]) -> bool {
        a.iter()
            .map(|v| v.to_bits())
            .eq(b.iter().map(|v| v.to_bits()))
    }

    fn same_buffers(a: &MixerState, b: &MixerState) -> bool {
        let (a, b) = (a.buffers(), b.buffers());
        a.len() == b.len() && a.into_iter().zip(b).all(|(a, b)| same_bits(a, b))
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn window_snapshots_restore_live_rows_across_both_wraps() {
        let gpu = Gpu::new(Context::new(Device::get(0).unwrap()).unwrap()).unwrap();
        let (window, slots, row) = (5, 8, 64);
        let shape = AttentionShape {
            n_head: 1,
            n_head_kv: 1,
            head_dim: row,
            rope_dims: row,
            rope_base: 10_000.0,
            rope_adjacent: false,
            rope_mscale: 1.0,
            norm_after_rope: false,
            scale: 0.125,
            eps: 1e-5,
            window: Some(window),
            interleaved_gate: false,
            v_norm: false,
        };
        let data = |offset: usize| -> Vec<f32> {
            (0..slots * row)
                .map(|i| (1 + (i * 17 + offset) % 251) as f32 / 128.0)
                .collect()
        };
        for kind in [KvType::F16, KvType::Q8_0] {
            let mut src = KvCache::with_types(&gpu.ctx, &shape, slots, kind, kind).unwrap();
            let mut dst = KvCache::with_types(&gpu.ctx, &shape, slots, kind, kind).unwrap();
            src.load(0, &data(0), &data(113)).unwrap();
            dst.load(0, &data(27), &data(209)).unwrap();
            let (source_k, source_v) = src.save(0..slots).unwrap();
            for pos in [0usize, 3, 5, 6, 10, 19, 26] {
                let (k, v) = save_cache(&gpu, &src, Some(window), pos).unwrap();
                assert!(same_bits(&k, &slots_to_window(&source_k, row, window, pos)));
                assert!(same_bits(&v, &slots_to_window(&source_v, row, window, pos)));
                let (before_k, before_v) = dst.save(0..slots).unwrap();
                load_cache(&gpu, &mut dst, Some(window), pos, &k, &v).unwrap();
                let (after_k, after_v) = dst.save(0..slots).unwrap();
                for slot in 0..slots {
                    let live = (pos.saturating_sub(window)..pos).any(|p| p % slots == slot);
                    let (want_k, want_v) = if live {
                        (&source_k, &source_v)
                    } else {
                        (&before_k, &before_v)
                    };
                    let range = slot * row..(slot + 1) * row;
                    assert!(same_bits(&after_k[range.clone()], &want_k[range.clone()]));
                    assert!(same_bits(&after_v[range.clone()], &want_v[range]));
                }
            }
        }
    }

    #[test]
    #[ignore = "needs KINETIC_TEST_GGUF with marked layers and a CUDA device"]
    fn host_capture_checks_live_mark_provenance() {
        let path = std::env::var("KINETIC_TEST_GGUF").expect("set KINETIC_TEST_GGUF");
        let file = GgufFile::open(&path).unwrap();
        let model = crate::load(&file).unwrap();
        let gpu = CudaModel::load(&model, 16).unwrap();
        let mut state = gpu.new_state().unwrap();
        gpu.run_greedy(&mut state, &[1, 400, 1000, 23], false)
            .unwrap();
        gpu.mark(&model, &mut state).unwrap();
        let marked = gpu.host_state(&model, &state).unwrap();
        let check = |actual: &State, expected: &State| {
            assert_eq!(actual.pos, expected.pos);
            assert_eq!(actual.layers.len(), expected.layers.len());
            for (i, (a, b)) in actual.layers.iter().zip(&expected.layers).enumerate() {
                assert!(same_buffers(a, b), "layer {i} differs");
            }
        };
        state.forget_marks();
        check(&marked, &gpu.host_state(&model, &state).unwrap());
        gpu.mark(&model, &mut state).unwrap();

        let mut other = gpu.new_state().unwrap();
        gpu.run_greedy(&mut other, &[1, 400, 1000, 24], false)
            .unwrap();
        let mut imported = gpu.host_state(&model, &other).unwrap();
        imported.marks = marked.marks;
        assert!(imported.marks[0]
            .layers
            .iter()
            .zip(&imported.layers)
            .any(|(m, live)| m.as_ref().is_some_and(|s| !same_buffers(s, live))));
        gpu.load_state(&mut state, &imported).unwrap();
        // Deduplicating the imported mark at this length must preserve its provenance.
        gpu.mark(&model, &mut state).unwrap();
        check(&gpu.host_state(&model, &state).unwrap(), &imported);
    }
}
