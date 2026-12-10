//! The byte form of a [`State`]: little-endian words with a running
//! checksum, every length checked against the model before anything is
//! allocated. An open checkpoint is not part of it.

use std::io::{self, Read, Write};
use std::mem::size_of_val;

use half::f16;
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};

use super::{hash::Hasher, Meta};
use crate::blocks::{Mixer, MixerState};
use crate::model::Mark;
use crate::{Model, State};

/// Longest sequence a stored state may claim, far beyond any context.
pub const MAX_TOKENS: usize = 1 << 26;

const CHUNK: usize = 1 << 16;
const HALF_BUFFER: u64 = 1 << 63;

pub fn invalid(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

pub struct Writer<W> {
    inner: W,
    hash: Hasher,
    compact: bool,
}

impl<W: Write> Writer<W> {
    pub fn new(inner: W) -> Self {
        Writer {
            inner,
            hash: Hasher::default(),
            compact: false,
        }
    }

    pub fn compact(mut self) -> Self {
        self.compact = true;
        self
    }

    pub fn u64(&mut self, v: u64) -> io::Result<()> {
        self.hash.word(v);
        self.inner.write_all(&v.to_le_bytes())
    }

    pub fn u32s(&mut self, v: &[u32]) -> io::Result<()> {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: u32 has four initialized bytes and no padding.
            let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) };
            self.raw_word_bytes(bytes)
        }
        #[cfg(target_endian = "big")]
        self.words(v.len(), v.iter().copied())
    }

    pub fn f32s(&mut self, v: &[f32]) -> io::Result<()> {
        if !self.compact || v.is_empty() || !all_exact_half(v) {
            #[cfg(target_endian = "little")]
            {
                // SAFETY: f32 has four initialized bytes and no padding.
                let bytes =
                    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) };
                return self.raw_word_bytes(bytes);
            }
            #[cfg(target_endian = "big")]
            return self.words(v.len(), v.iter().map(|x| x.to_bits()));
        }

        self.u64(v.len() as u64 | HALF_BUFFER)?;
        let mut packed = vec![0u16; v.len().min(CHUNK / 2)];
        for chunk in v.chunks(CHUNK / 2) {
            let packed = &mut packed[..chunk.len()];
            packed
                .reinterpret_cast_mut::<f16>()
                .convert_from_f32_slice(chunk);
            for word in &mut *packed {
                *word = word.to_le();
            }
            // SAFETY: the packed u16s are initialized and have no padding.
            let bytes =
                unsafe { std::slice::from_raw_parts(packed.as_ptr().cast(), size_of_val(packed)) };
            self.hash.bytes(bytes);
            self.inner.write_all(bytes)?;
        }
        Ok(())
    }

    #[cfg(target_endian = "little")]
    fn raw_word_bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.u64((bytes.len() / 4) as u64)?;
        for chunk in bytes.chunks(CHUNK) {
            for &word in chunk.as_chunks::<4>().0 {
                self.hash.word(u32::from_le_bytes(word).into());
            }
            self.inner.write_all(chunk)?;
        }
        Ok(())
    }

    #[cfg(target_endian = "big")]
    fn words(&mut self, len: usize, words: impl Iterator<Item = u32>) -> io::Result<()> {
        self.u64(len as u64)?;
        let mut buf = Vec::with_capacity(CHUNK);
        for w in words {
            self.hash.word(w.into());
            buf.extend_from_slice(&w.to_le_bytes());
            if buf.len() == CHUNK {
                self.inner.write_all(&buf)?;
                buf.clear();
            }
        }
        self.inner.write_all(&buf)
    }

    /// Appends the checksum of everything written and returns the sink.
    pub fn finish(mut self) -> io::Result<W> {
        let sum = self.hash.finish();
        self.inner.write_all(&sum.to_le_bytes())?;
        Ok(self.inner)
    }
}

pub struct Reader<R> {
    inner: R,
    hash: Hasher,
    compact: bool,
    remaining: u64,
}

impl<R: Read> Reader<R> {
    pub fn new(inner: R, bytes: u64) -> Self {
        Reader {
            inner,
            hash: Hasher::default(),
            compact: false,
            remaining: bytes,
        }
    }

    pub fn enable_compact(&mut self) {
        self.compact = true;
    }

    fn raw(&mut self) -> io::Result<u64> {
        let mut b = [0; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_exact(&mut self, bytes: &mut [u8]) -> io::Result<()> {
        self.require(bytes.len() as u64)?;
        self.inner.read_exact(bytes)?;
        self.remaining -= bytes.len() as u64;
        Ok(())
    }

    fn require(&self, bytes: u64) -> io::Result<()> {
        if bytes > self.remaining {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated snapshot",
            ));
        }
        Ok(())
    }

    /// Reserves the destination once the encoded payload fits in the input.
    fn reserve_buffer<T>(&self, len: usize, keep: usize, width: usize) -> io::Result<Vec<T>> {
        let bytes = len
            .checked_mul(width)
            .ok_or_else(|| invalid("buffer is too large"))?;
        self.require(bytes as u64)?;
        let mut out = Vec::new();
        out.try_reserve_exact(keep)
            .map_err(|_| invalid("buffer is too large"))?;
        Ok(out)
    }

    pub fn u64(&mut self) -> io::Result<u64> {
        let v = self.raw()?;
        self.hash.word(v);
        Ok(v)
    }

    /// A length of at most `max`.
    pub fn len(&mut self, max: usize) -> io::Result<usize> {
        usize::try_from(self.u64()?)
            .ok()
            .filter(|&n| n <= max)
            .ok_or_else(|| invalid("length out of range"))
    }

    pub fn u32s(&mut self, max: usize) -> io::Result<Vec<u32>> {
        let len = self.len(max)?;
        self.words(len, len)
    }

    /// Exactly `len` values; anything else means the file is not for this
    /// model.
    pub fn f32s(&mut self, len: usize) -> io::Result<Vec<f32>> {
        self.f32_prefix(len, len)
    }

    /// Checksums the entire encoded buffer and decodes its first `keep` values.
    pub fn f32_prefix(&mut self, len: usize, keep: usize) -> io::Result<Vec<f32>> {
        if keep > len {
            return Err(invalid("buffer prefix is too long"));
        }
        let size = self.u64()?;
        if size == len as u64 {
            return Ok(self
                .words(len, keep)?
                .into_iter()
                .map(f32::from_bits)
                .collect());
        }
        if !self.compact || size != (len as u64 | HALF_BUFFER) {
            return Err(invalid("buffer size does not match the model"));
        }

        let mut out = self.reserve_buffer(len, keep, 2)?;
        let chunk = len.min(CHUNK / 2);
        let mut bits = vec![0u16; chunk];
        let mut read = 0;
        while read < len {
            let n = (len - read).min(chunk);
            let bits = &mut bits[..n];
            // SAFETY: each initialized u16 consists of two writable bytes,
            // and every bit pattern is valid. The byte view ends before we
            // access the words again.
            let bytes = unsafe { std::slice::from_raw_parts_mut(bits.as_mut_ptr().cast(), 2 * n) };
            self.read_exact(bytes)?;
            self.hash.bytes(bytes);
            let start = out.len();
            let retained = n.min(keep - start);
            let bits = &mut bits[..retained];
            if !bits.is_empty() {
                bits.iter_mut().for_each(|word| *word = u16::from_le(*word));
                append_half(bits, &mut out);
            }
            read += n;
        }
        Ok(out)
    }

    fn words(&mut self, len: usize, keep: usize) -> io::Result<Vec<u32>> {
        let mut out = self.reserve_buffer(len, keep, 4)?;
        let chunk = CHUNK / 4;
        for start in (0..keep).step_by(chunk) {
            let n = (keep - start).min(chunk);
            out.resize(start + n, 0);
            let words = &mut out[start..];
            // SAFETY: each initialized u32 consists of four writable bytes,
            // and every bit pattern is valid. The byte view ends before we
            // access the words again.
            let bytes = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), 4 * n) };
            self.read_exact(bytes)?;
            for word in words {
                *word = u32::from_le(*word);
                self.hash.word((*word).into());
            }
        }

        let mut remaining = len - keep;
        let mut buf = vec![0; 4 * remaining.min(chunk)];
        while remaining > 0 {
            let n = remaining.min(chunk);
            let bytes = &mut buf[..4 * n];
            self.read_exact(bytes)?;
            for &word in bytes.as_chunks::<4>().0 {
                self.hash.word(u32::from_le_bytes(word).into());
            }
            remaining -= n;
        }
        Ok(out)
    }

    /// Checks the checksum [`Writer::finish`] appended.
    pub fn finish(mut self) -> io::Result<()> {
        let want = self.hash.finish();
        if self.raw()? != want {
            return Err(invalid("checksum mismatch"));
        }
        Ok(())
    }
}

fn append_half(bits: &[u16], out: &mut Vec<f32>) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("f16c") {
        let (blocks, tail) = bits.as_chunks::<8>();
        let start = out.len();
        let count = blocks.len() * 8;
        let (dst, _) = out.spare_capacity_mut()[..count].as_chunks_mut::<8>();
        // SAFETY: the CPU supports AVX and F16C and each destination block
        // is backed by spare capacity. The conversion initializes it all.
        unsafe {
            widen_half(blocks, dst);
            out.set_len(start + count);
        }
        out.extend(tail.iter().map(|&x| f16::from_bits(x).to_f32()));
        return;
    }
    let start = out.len();
    out.resize(start + bits.len(), 0.0);
    bits.reinterpret_cast::<f16>()
        .convert_to_f32_slice(&mut out[start..]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
fn widen_half(bits: &[[u16; 8]], out: &mut [[std::mem::MaybeUninit<f32>; 8]]) {
    use std::arch::x86_64::{_mm256_cvtph_ps, _mm256_storeu_ps, _mm_loadu_si128};

    for (src, dst) in bits.iter().zip(out) {
        // SAFETY: the unaligned load reads eight initialized u16s and the
        // unaligned store writes the eight selected output elements.
        unsafe {
            let halves = _mm_loadu_si128(src.as_ptr().cast());
            _mm256_storeu_ps(dst.as_mut_ptr().cast(), _mm256_cvtph_ps(halves));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_half_eligibility_matches_scalar_in_each_lane() {
        for sign in [0, 0x8000_0000] {
            for exponent in 0..=255 {
                for fraction in [0, 1, 0x1fff, 0x2000, 0x400000, 0x7fe000, 0x7fffff] {
                    let value = f32::from_bits(sign | (exponent << 23) | fraction);
                    for lane in 0..9 {
                        let mut values = [1.0; 9];
                        values[lane] = value;
                        assert_eq!(all_exact_half(&values), exact_half(value));
                    }
                }
            }
        }
    }

    #[test]
    fn half_conversion_appends_all_bit_patterns_and_partial_vectors() {
        let mut bits: Vec<u16> = (0..=u16::MAX).collect();
        bits.extend([0x7c01, 0x8000, 0xfc79]);
        let mut expected = vec![-0.0; bits.len() + 1];
        bits.reinterpret_cast::<f16>()
            .convert_to_f32_slice(&mut expected[1..]);

        let mut out = Vec::with_capacity(expected.len());
        out.push(-0.0);
        let (first, rest) = bits.split_at(4095);
        append_half(first, &mut out);
        append_half(rest, &mut out);
        assert!(out
            .iter()
            .map(|x| x.to_bits())
            .eq(expected.iter().map(|x| x.to_bits())));
    }

    #[test]
    fn raw_reader_checks_discarded_words_after_a_block_boundary() {
        let keep = CHUNK / 4 - 1;
        let values: Vec<f32> = (0..keep + 6)
            .map(|i| f32::from_bits((i as u32).wrapping_mul(2_654_435_761)))
            .collect();
        let mut writer = Writer::new(Vec::new());
        writer.f32s(&values).unwrap();
        let mut encoded = writer.finish().unwrap();
        for damaged in [false, true] {
            if damaged {
                encoded[8 + 4 * (keep + 1)] ^= 0x80;
            }
            let mut reader = Reader::new(&encoded[..], encoded.len() as u64);
            let prefix = reader.f32_prefix(values.len(), keep).unwrap();
            assert!(prefix
                .iter()
                .map(|x| x.to_bits())
                .eq(values[..keep].iter().map(|x| x.to_bits())));
            if damaged {
                assert_eq!(
                    reader.finish().unwrap_err().kind(),
                    io::ErrorKind::InvalidData
                );
            } else {
                reader.finish().unwrap();
            }
        }
    }
}

/// Finite values whose half-precision form preserves their bits, including signed zero.
fn exact_half(value: f32) -> bool {
    let magnitude = value.to_bits() & 0x7fff_ffff;
    let exponent = magnitude >> 23;
    let discarded = match exponent {
        113..=142 => 13,             // normal f16, ten fraction bits
        103..=112 => 126 - exponent, // subnormal f16, multiples of 2^-24
        _ => return magnitude == 0,
    };
    magnitude & ((1 << discarded) - 1) == 0
}

fn all_exact_half(values: &[f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if values.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was checked at runtime.
        return unsafe { all_exact_half_avx2(values) };
    }
    values.iter().copied().all(exact_half)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn all_exact_half_avx2(values: &[f32]) -> bool {
    use std::arch::x86_64::*;

    let signless = _mm256_set1_epi32(0x7fff_ffff);
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi32(1);
    let min_exponent = _mm256_set1_epi32(102);
    let max_exponent = _mm256_set1_epi32(143);
    let mantissa_bits = _mm256_set1_epi32(13);
    let subnormal_scale = _mm256_set1_epi32(126);
    let (blocks, tail) = values.as_chunks::<8>();
    for block in blocks {
        // SAFETY: the unaligned load reads the eight initialized values.
        let words = unsafe { _mm256_loadu_si256(block.as_ptr().cast()) };
        let magnitude = _mm256_and_si256(words, signless);
        let exponent = _mm256_srli_epi32::<23>(magnitude);
        let in_range = _mm256_and_si256(
            _mm256_cmpgt_epi32(exponent, min_exponent),
            _mm256_cmpgt_epi32(max_exponent, exponent),
        );
        // Subnormal half values require more trailing zero bits than normal ones.
        let discarded =
            _mm256_max_epi32(mantissa_bits, _mm256_sub_epi32(subnormal_scale, exponent));
        let mask = _mm256_sub_epi32(_mm256_sllv_epi32(one, discarded), one);
        let exact = _mm256_cmpeq_epi32(_mm256_and_si256(magnitude, mask), zero);
        let valid = _mm256_or_si256(
            _mm256_and_si256(in_range, exact),
            _mm256_cmpeq_epi32(magnitude, zero),
        );
        if _mm256_movemask_ps(_mm256_castsi256_ps(valid)) != 0xff {
            return false;
        }
    }
    tail.iter().copied().all(exact_half)
}

pub fn write_state<W: Write>(w: &mut Writer<W>, state: &State) -> io::Result<()> {
    w.u64(state.pos as u64)?;
    for layer in &state.layers {
        write_buffers(w, layer)?;
    }
    w.u64(state.marks.len() as u64)?;
    for mark in &state.marks {
        w.u64(mark.pos as u64)?;
        for (saved, live) in mark.layers.iter().zip(&state.layers) {
            match saved {
                None => w.u64(0)?,
                Some(s) if w.compact && mark.pos == state.pos && same_buffers(s, live) => {
                    w.u64(2)?;
                }
                Some(s) => {
                    w.u64(1)?;
                    write_buffers(w, s)?;
                }
            }
        }
    }
    Ok(())
}

fn same_buffers(a: &MixerState, b: &MixerState) -> bool {
    let a = a.buffers();
    let b = b.buffers();
    a.len() == b.len()
        && a.into_iter().zip(b).all(|(x, y)| {
            std::ptr::eq(x, y)
                || (x.len() == y.len() && x.iter().zip(y).all(|(x, y)| x.to_bits() == y.to_bits()))
        })
}

fn write_buffers<W: Write>(w: &mut Writer<W>, state: &MixerState) -> io::Result<()> {
    state.buffers().into_iter().try_for_each(|b| w.f32s(b))
}

/// Reads a state and returns the requested prefix and the full expanded size.
pub fn read_state<R: Read>(
    r: &mut Reader<R>,
    model: &Model,
    meta: &Meta,
    keep: usize,
) -> io::Result<(State, usize)> {
    let len = r.len(MAX_TOKENS)?;
    if len != meta.tokens.len() || keep > len {
        return Err(invalid("state does not match its header"));
    }
    let cut_at_mark = keep < len && meta.marks.contains(&keep);
    if keep < len && !cut_at_mark && !model.layers.iter().all(|l| l.mixer.truncates_in_place(len)) {
        return Err(invalid("prefix has no checkpoint"));
    }

    let mut live_layers = Vec::with_capacity(model.layers.len());
    let mut floats = 0;
    for layer in &model.layers {
        let use_live = !cut_at_mark || !layer.mixer.needs_mark();
        let (live, count) = read_buffers(r, &layer.mixer, use_live, len, keep)?;
        live_layers.push(live);
        floats += count;
    }
    if r.len(len + 1)? != meta.marks.len() {
        return Err(invalid("state does not match its header"));
    }
    let mut marks = Vec::new();
    let mut previous = None;
    for &expected in &meta.marks {
        let pos = r.len(len)?;
        if pos != expected || previous.is_some_and(|prev| prev >= pos) {
            return Err(invalid("marks out of order"));
        }
        previous = Some(pos);
        let retain = pos <= keep;
        let mut layers = Vec::new();
        if retain {
            layers.reserve_exact(model.layers.len());
        }
        for (layer, live) in model.layers.iter().zip(&mut live_layers) {
            let needs_mark = layer.mixer.needs_mark();
            let saved = match r.u64()? {
                0 if !needs_mark => None,
                1 if needs_mark => {
                    let (saved, count) = read_buffers(r, &layer.mixer, retain, pos, pos)?;
                    floats += count;
                    saved
                }
                2 if needs_mark && r.compact && pos == len => {
                    floats += layer.mixer.buffer_lens(pos).iter().sum::<usize>();
                    if retain {
                        live.clone()
                    } else {
                        None
                    }
                }
                _ => return Err(invalid("mark does not match the model")),
            };
            if cut_at_mark && pos == keep {
                if let Some(s) = &saved {
                    *live = Some(s.clone());
                }
            }
            if retain {
                layers.push(saved);
            }
        }
        if retain {
            marks.push(Mark {
                pos,
                layers: layers.into(),
            });
        }
    }
    let layers = live_layers
        .into_iter()
        .map(|s| s.ok_or_else(|| invalid("prefix has no stored state")))
        .collect::<io::Result<Vec<_>>>()?;
    Ok((
        State::from_layers(keep, layers, marks),
        floats * size_of::<f32>(),
    ))
}

fn read_buffers<R: Read>(
    r: &mut Reader<R>,
    mixer: &Mixer,
    retain: bool,
    pos: usize,
    keep: usize,
) -> io::Result<(Option<MixerState>, usize)> {
    let lengths = mixer.buffer_lens(pos);
    let floats = lengths.iter().sum();
    if retain {
        let shortened = (keep < pos).then(|| mixer.buffer_lens(keep));
        let retained = shortened.as_deref().unwrap_or(&lengths);
        let buffers = lengths
            .iter()
            .zip(retained)
            .map(|(&len, &keep)| r.f32_prefix(len, keep))
            .collect::<io::Result<Vec<_>>>()?;
        Ok((Some(mixer.state_from_buffers(buffers)), floats))
    } else {
        for len in lengths {
            r.f32_prefix(len, 0)?;
        }
        Ok((None, floats))
    }
}

/// Bytes in the expanded snapshot, counting each mark's buffers separately.
pub fn state_bytes(state: &State) -> usize {
    let layer = |s: &MixerState| s.buffers().iter().map(|b| b.len()).sum::<usize>();
    let marks: usize = state
        .marks
        .iter()
        .flat_map(|m| m.layers.iter().flatten())
        .map(layer)
        .sum();
    4 * (state.layers.iter().map(layer).sum::<usize>() + marks)
}
