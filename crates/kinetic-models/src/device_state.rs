//! Conversions between the state layouts GPUs keep and the CPU's, for the
//! warm cache. Every value comes back bit for bit.

use std::ops::Range;

#[cfg(feature = "vulkan")]
use half::f16;
#[cfg(feature = "vulkan")]
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};

/// The last `taps - 1` inputs per channel before `pos`, oldest first and
/// zero before the start, from a ring that holds position `p` at row
/// `p % rows`.
#[cfg(feature = "cuda")]
pub(crate) fn ring_to_past(
    ring: &[f32],
    rows: usize,
    channels: usize,
    taps: usize,
    pos: usize,
) -> Vec<f32> {
    let len = taps - 1;
    let mut past = vec![0.0; channels * len];
    for i in 0..len {
        let Some(p) = (pos + i).checked_sub(len) else {
            continue;
        };
        let row = &ring[p % rows * channels..][..channels];
        for (ch, &x) in row.iter().enumerate() {
            past[ch * len + i] = x;
        }
    }
    past
}

/// The ring `ring_to_past` reads `past` from; rows of other positions
/// are zero, which is what a fresh ring holds before the start.
pub(crate) fn past_to_ring(
    past: &[f32],
    channels: usize,
    taps: usize,
    pos: usize,
    rows: usize,
) -> Vec<f32> {
    let len = taps - 1;
    let mut ring = vec![0.0; rows * channels];
    for i in 0..len {
        let Some(p) = (pos + i).checked_sub(len) else {
            continue;
        };
        let row = &mut ring[p % rows * channels..][..channels];
        for (ch, x) in row.iter_mut().enumerate() {
            *x = past[ch * len + i];
        }
    }
    ring
}

/// Consecutive live rows that cross neither ring's wrap boundary. Each span
/// gives its first device slot and the range of values in the host window.
pub(crate) fn window_spans(
    slots: usize,
    window: usize,
    pos: usize,
    row: usize,
) -> impl Iterator<Item = (usize, Range<usize>)> {
    let mut first = pos.saturating_sub(window);
    std::iter::from_fn(move || {
        if first == pos {
            return None;
        }
        let slot = first % slots;
        let host = first % window;
        let rows = (pos - first).min(slots - slot).min(window - host);
        first += rows;
        Some((slot, host * row..(host + rows) * row))
    })
}

/// The positions a window of `window` keeps after `pos` tokens, at index
/// `p % window` as the CPU keeps them, from cache rows of `row` values that
/// hold position `p` at slot `p % slots`.
#[cfg(test)]
pub(crate) fn slots_to_window<T: Copy + Default>(
    slots: &[T],
    row: usize,
    window: usize,
    pos: usize,
) -> Vec<T> {
    let (n, count) = (pos.min(window), slots.len() / row);
    let mut out = vec![T::default(); n * row];
    for p in pos - n..pos {
        out[p % window * row..][..row].copy_from_slice(&slots[p % count * row..][..row]);
    }
    out
}

#[cfg(feature = "vulkan")]
pub(crate) fn widen(bits: &[u16], out: &mut [f32]) {
    bits.reinterpret_cast::<f16>().convert_to_f32_slice(out);
}

#[cfg(feature = "vulkan")]
pub(crate) fn narrow(x: &[f32]) -> Vec<u16> {
    let mut out = vec![0; x.len()];
    out.reinterpret_cast_mut::<f16>().convert_from_f32_slice(x);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_round_trips_through_slots() {
        let row = 2;
        for (slots, window, pos) in [(5, 3, 0usize), (4, 9, 4), (5, 3, 7), (8, 5, 26)] {
            let ring: Vec<u16> = (0..(slots * row) as u16).collect();
            let mut host = vec![u16::MAX; pos.min(window) * row];
            let mut back = vec![u16::MAX; ring.len()];
            for (slot, span) in window_spans(slots, window, pos, row) {
                host[span.clone()].copy_from_slice(&ring[slot * row..][..span.len()]);
                back[slot * row..][..span.len()].copy_from_slice(&host[span]);
            }
            assert_eq!(host, slots_to_window(&ring, row, window, pos));
            for slot in 0..slots {
                let range = slot * row..(slot + 1) * row;
                if (pos.saturating_sub(window)..pos).any(|p| p % slots == slot) {
                    assert_eq!(back[range.clone()], ring[range]);
                } else {
                    assert!(back[range].iter().all(|&x| x == u16::MAX));
                }
            }
        }
    }
}
