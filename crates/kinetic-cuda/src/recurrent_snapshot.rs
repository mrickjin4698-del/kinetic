//! Transfers just the convolution history used to resume at a position.

use std::ops::Range;

use crate::{DeviceBuffer, Error, Result};

pub(crate) fn save_past(
    ring: &DeviceBuffer<f32>,
    slots: usize,
    width: usize,
    pos: usize,
) -> Result<Vec<f32>> {
    let channels = ring.len() / slots.max(1);
    let live = pos.min(width);
    let first = (pos - live) % slots.max(1);
    let mut rows = vec![0.0; live * channels];
    for (slot, host) in row_spans(slots, channels, first, live) {
        ring.copy_range_to(slot, &mut rows[host])?;
    }
    let before = width - live;
    let mut past = vec![0.0; channels * width];
    for (i, row) in rows.chunks_exact(channels.max(1)).enumerate() {
        for (ch, &x) in row.iter().enumerate() {
            past[ch * width + before + i] = x;
        }
    }
    Ok(past)
}

pub(crate) fn load_past(
    ring: &mut DeviceBuffer<f32>,
    slots: usize,
    width: usize,
    pos: usize,
    past: &[f32],
) -> Result<()> {
    let channels = ring.len() / slots.max(1);
    if past.len() != channels * width {
        return Err(Error::Shape(
            "convolution snapshot has the wrong length".into(),
        ));
    }
    // The single-token kernels also read positions before the start from
    // the end of the ring. Overwrite those rows with zeros on reused rings.
    let before = width.saturating_sub(pos);
    let mut rows = vec![0.0; past.len()];
    for (i, row) in rows
        .chunks_exact_mut(channels.max(1))
        .enumerate()
        .skip(before)
    {
        for (ch, x) in row.iter_mut().enumerate() {
            *x = past[ch * width + i];
        }
    }
    for (slot, host) in past_spans(slots, channels, width, pos) {
        ring.copy_range_from(slot, &rows[host])?;
    }
    Ok(())
}

/// The ring ranges for the convolution window before `pos`, in row order.
pub(crate) fn past_spans(
    slots: usize,
    channels: usize,
    width: usize,
    pos: usize,
) -> impl Iterator<Item = (usize, Range<usize>)> {
    let end = pos % slots.max(1);
    let first = if end >= width {
        end - width
    } else {
        slots - (width - end)
    };
    row_spans(slots, channels, first, width)
}

fn row_spans(
    slots: usize,
    channels: usize,
    first: usize,
    rows: usize,
) -> impl Iterator<Item = (usize, Range<usize>)> {
    let split = rows.min(slots - first) * channels;
    [(first * channels, 0..split), (0, split..rows * channels)]
        .into_iter()
        .filter(|(_, host)| !host.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Context, Device};

    #[test]
    #[ignore = "needs a CUDA device"]
    fn restore_rewrites_only_the_convolution_history_including_start_padding() {
        let context = Context::new(Device::get(0).unwrap()).unwrap();
        let (slots, channels, width) = (19, 32, 3);
        let source: Vec<_> = (0..slots * channels)
            .map(|i| f32::from_bits(0x8000_0000 | i as u32))
            .collect();
        let stale = vec![42.0; source.len()];
        let src = DeviceBuffer::from_slice(&context, &source).unwrap();
        let mut dst = DeviceBuffer::from_slice(&context, &stale).unwrap();
        let bits = |xs: &[f32]| xs.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

        for pos in [0, 1, 2, 3, 17, 19, 20, 21, 40] {
            dst.copy_from(&stale).unwrap();
            let mut expected_past = vec![0.0; channels * width];
            let mut expected_ring = stale.clone();
            let mut padding = Vec::new();
            for i in 0..width {
                let p = pos as isize + i as isize - width as isize;
                let row = p.rem_euclid(slots as isize) as usize * channels;
                for ch in 0..channels {
                    let index = ch * width + i;
                    if p < 0 {
                        expected_ring[row + ch] = 0.0;
                        padding.push(index);
                    } else {
                        expected_ring[row + ch] = source[row + ch];
                        expected_past[index] = source[row + ch];
                    }
                }
            }
            let mut past = save_past(&src, slots, width, pos).unwrap();
            assert_eq!(bits(&past), bits(&expected_past), "capture at {pos}");
            for i in padding {
                past[i] = f32::NAN;
            }
            load_past(&mut dst, slots, width, pos, &past).unwrap();
            assert_eq!(
                bits(&dst.to_vec().unwrap()),
                bits(&expected_ring),
                "restore at {pos}"
            );
        }
    }
}
