//! What exact copies of a sequence need from each mixer: its state as plain
//! buffers in a fixed order, and cutting attention caches back in place.

#[cfg(test)]
use std::sync::Arc;

use super::conv_window::ConvWindow;
use super::{DeltaNetState, KvCache, Mamba2State, Mixer, MixerState, RelState, ShortConvState};

impl MixerState {
    /// The buffers that make up the state, in a fixed order. An open
    /// checkpoint is not part of it.
    pub fn buffers(&self) -> Vec<&[f32]> {
        match self {
            MixerState::Attention(c) => vec![&c.k, &c.v],
            MixerState::DeltaNet(s) => vec![&s.s, &s.conv.past],
            MixerState::ShortConv(s) => vec![&s.window.past],
            MixerState::Mamba2(s) => vec![&s.s, &s.conv.past],
            MixerState::Parallel(s) => s.iter().flat_map(MixerState::buffers).collect(),
            MixerState::Relative(s) => [&s.kv.k, &s.kv.v]
                .into_iter()
                .chain(s.convs.iter().map(|c| &c.past))
                .map(|b| &b[..])
                .collect(),
        }
    }

    /// The buffers of [`MixerState::buffers`], to fill in place.
    #[cfg(test)]
    pub fn buffers_mut(&mut self) -> Vec<&mut Vec<f32>> {
        match self {
            MixerState::Attention(c) => vec![&mut c.k, &mut c.v],
            MixerState::DeltaNet(s) => vec![Arc::make_mut(&mut s.s), &mut s.conv.past],
            MixerState::ShortConv(s) => vec![&mut s.window.past],
            MixerState::Mamba2(s) => vec![&mut s.s, &mut s.conv.past],
            MixerState::Parallel(s) => s.iter_mut().flat_map(MixerState::buffers_mut).collect(),
            MixerState::Relative(s) => [&mut s.kv.k, &mut s.kv.v]
                .into_iter()
                .chain(s.convs.iter_mut().map(|c| &mut c.past))
                .collect(),
        }
    }
}

impl Mixer<'_> {
    /// Takes ownership of snapshot buffers in the order of [`MixerState::buffers`].
    pub(crate) fn state_from_buffers(&self, buffers: Vec<Vec<f32>>) -> MixerState {
        let mut buffers = buffers.into_iter();
        let state = self.take_state(&mut buffers);
        assert!(buffers.next().is_none(), "extra mixer snapshot buffers");
        state
    }

    fn take_state(&self, buffers: &mut std::vec::IntoIter<Vec<f32>>) -> MixerState {
        let mut next = || buffers.next().expect("missing mixer snapshot buffer");
        match self {
            Mixer::Attention(_) => MixerState::Attention(KvCache::with_planes(next(), next())),
            Mixer::DeltaNet(d) => {
                let s = next();
                let conv = ConvWindow::with_past(d.conv_taps, next());
                MixerState::DeltaNet(DeltaNetState::with_buffers(conv, s))
            }
            Mixer::ShortConv(s) => MixerState::ShortConv(ShortConvState {
                window: ConvWindow::with_past(s.taps, next()),
            }),
            Mixer::Mamba2(m) => {
                let s = next();
                let conv = ConvWindow::with_past(m.conv_taps, next());
                MixerState::Mamba2(Mamba2State::with_buffers(conv, s))
            }
            Mixer::Parallel(ms) => {
                MixerState::Parallel(ms.iter().map(|m| m.take_state(buffers)).collect())
            }
            Mixer::Relative(a) => MixerState::Relative(Box::new(RelState {
                kv: KvCache::with_planes(next(), next()),
                convs: std::array::from_fn(|_| ConvWindow::with_past(a.taps, next())),
            })),
        }
    }

    /// The length of each buffer of a state after `pos` tokens, in the order
    /// of [`MixerState::buffers`].
    pub fn buffer_lens(&self, pos: usize) -> Vec<usize> {
        match self {
            Mixer::Attention(a) => {
                let rows = a.window.map_or(pos, |w| pos.min(w));
                vec![rows * a.n_head_kv * a.head_dim; 2]
            }
            Mixer::DeltaNet(d) => vec![
                d.n_v_heads * d.head_v_dim * d.head_k_dim,
                d.qkv.rows * (d.conv_taps - 1),
            ],
            Mixer::ShortConv(s) => vec![s.out_proj.cols * (s.taps - 1)],
            Mixer::Mamba2(m) => vec![
                m.n_head * m.head_dim * m.d_state,
                m.conv_bias.len() * (m.conv_taps - 1),
            ],
            Mixer::Parallel(ms) => ms.iter().flat_map(|m| m.buffer_lens(pos)).collect(),
            Mixer::Relative(a) => a.buffer_lens(pos),
        }
    }

    /// Whether a mark has to copy this mixer's state for a later truncation
    /// to return to it; a cache of every position can always be cut instead.
    pub fn needs_mark(&self) -> bool {
        match self {
            Mixer::Attention(a) => a.window.is_some(),
            Mixer::Parallel(ms) => ms.iter().any(Mixer::needs_mark),
            _ => true,
        }
    }

    /// Whether a state after `pos` tokens can be cut back to any shorter
    /// length in place: attention caches can, until a window ring starts
    /// overwriting old positions; recurrent states never can.
    pub fn truncates_in_place(&self, pos: usize) -> bool {
        match self {
            Mixer::Attention(a) => a.window.is_none_or(|w| pos <= w),
            Mixer::Parallel(ms) => ms.iter().all(|m| m.truncates_in_place(pos)),
            Mixer::DeltaNet(_) | Mixer::ShortConv(_) | Mixer::Mamba2(_) | Mixer::Relative(_) => {
                false
            }
        }
    }

    /// Keeps the first `len` positions of an attention cache that
    /// [`Mixer::truncates_in_place`].
    pub fn truncate(&self, state: &mut MixerState, len: usize) {
        match (self, state) {
            (Mixer::Attention(a), MixerState::Attention(c)) => {
                let n = len * a.n_head_kv * a.head_dim;
                c.k.truncate(n);
                c.v.truncate(n);
            }
            (Mixer::Parallel(ms), MixerState::Parallel(ss)) => {
                ms.iter().zip(ss).for_each(|(m, s)| m.truncate(s, len))
            }
            _ => unreachable!("only attention caches truncate in place"),
        }
    }

    /// Copies the part of an in-place attention state that survives truncation.
    pub(crate) fn copy_prefix(&self, state: &MixerState, len: usize) -> MixerState {
        match (self, state) {
            (Mixer::Attention(a), MixerState::Attention(c)) => {
                MixerState::Attention(c.copy_prefix(len * a.n_head_kv * a.head_dim))
            }
            (Mixer::Parallel(ms), MixerState::Parallel(ss)) => MixerState::Parallel(
                ms.iter()
                    .zip(ss)
                    .map(|(m, s)| m.copy_prefix(s, len))
                    .collect(),
            ),
            _ => unreachable!("only attention caches truncate in place"),
        }
    }
}
