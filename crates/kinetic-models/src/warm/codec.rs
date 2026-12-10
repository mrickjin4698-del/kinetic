//! The byte form of a [`State`]: little-endian words with a running
//! checksum, every length checked against the model before anything is
//! allocated. An open checkpoint is not part of it.

use std::io::{self, Read, Write};

use half::f16;
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};

use super::hash::Hasher;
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
        self.words(v.len(), v.iter().copied())
    }

    pub fn f32s(&mut self, v: &[f32]) -> io::Result<()> {
        if !self.compact || v.is_empty() || !v.iter().copied().all(exact_half) {
            return self.words(v.len(), v.iter().map(|x| x.to_bits()));
        }

        self.u64(v.len() as u64 | HALF_BUFFER)?;
        let mut packed = vec![f16::ZERO; v.len().min(CHUNK / 2)];
        let mut bytes = Vec::with_capacity(CHUNK);
        for chunk in v.chunks(CHUNK / 2) {
            let packed = &mut packed[..chunk.len()];
            packed.convert_from_f32_slice(chunk);
            for bits in packed.reinterpret_cast() {
                bytes.extend_from_slice(&bits.to_le_bytes());
            }
            self.hash.bytes(&bytes);
            self.inner.write_all(&bytes)?;
            bytes.clear();
        }
        Ok(())
    }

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
    fn reserve_buffer<T>(&self, len: usize, width: usize) -> io::Result<Vec<T>> {
        let bytes = len
            .checked_mul(width)
            .ok_or_else(|| invalid("buffer is too large"))?;
        self.require(bytes as u64)?;
        let mut out = Vec::new();
        out.try_reserve_exact(len)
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
        self.words(len)
    }

    /// Exactly `len` values; anything else means the file is not for this
    /// model.
    pub fn f32s(&mut self, len: usize) -> io::Result<Vec<f32>> {
        let size = self.u64()?;
        if size == len as u64 {
            return Ok(self.words(len)?.into_iter().map(f32::from_bits).collect());
        }
        if !self.compact || size != (len as u64 | HALF_BUFFER) {
            return Err(invalid("buffer size does not match the model"));
        }

        let mut out = self.reserve_buffer(len, 2)?;
        let chunk = len.min(CHUNK / 2);
        let mut bytes = vec![0; 2 * chunk];
        let mut bits = vec![0u16; chunk];
        let mut values = vec![0.0; chunk];
        while out.len() < len {
            let n = (len - out.len()).min(chunk);
            let bytes = &mut bytes[..2 * n];
            let bits = &mut bits[..n];
            self.read_exact(bytes)?;
            self.hash.bytes(bytes);
            for (word, &pair) in bits.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *word = u16::from_le_bytes(pair);
            }
            let values = &mut values[..n];
            bits.reinterpret_cast::<f16>().convert_to_f32_slice(values);
            out.extend_from_slice(values);
        }
        Ok(out)
    }

    fn words(&mut self, len: usize) -> io::Result<Vec<u32>> {
        let mut out = self.reserve_buffer(len, 4)?;
        let chunk = len.min(CHUNK / 4);
        let mut buf = vec![0; 4 * chunk];
        while out.len() < len {
            let start = out.len();
            let n = (len - start).min(chunk);
            let bytes = &mut buf[..4 * n];
            self.read_exact(bytes)?;
            out.extend(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_le_bytes),
            );
            for &word in &out[start..] {
                self.hash.word(word.into());
            }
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
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| x.to_bits() == y.to_bits())
        })
}

fn write_buffers<W: Write>(w: &mut Writer<W>, state: &MixerState) -> io::Result<()> {
    state.buffers().into_iter().try_for_each(|b| w.f32s(b))
}

/// Reads a state written by [`write_state`] for the same model.
pub fn read_state<R: Read>(r: &mut Reader<R>, model: &Model) -> io::Result<State> {
    let mut state = model.new_state();
    state.pos = r.len(MAX_TOKENS)?;
    for (layer, ls) in model.layers.iter().zip(&mut state.layers) {
        read_buffers(r, &layer.mixer, ls, state.pos)?;
    }
    let n = r.len(state.pos + 1)?;
    for _ in 0..n {
        let pos = r.len(state.pos)?;
        if state.marks.last().is_some_and(|m| m.pos >= pos) {
            return Err(invalid("marks out of order"));
        }
        let mut layers = Vec::with_capacity(model.layers.len());
        for (layer, live) in model.layers.iter().zip(&state.layers) {
            let needs_mark = layer.mixer.needs_mark();
            layers.push(match r.u64()? {
                0 if !needs_mark => None,
                1 if needs_mark => {
                    let mut s = layer.mixer.new_state();
                    read_buffers(r, &layer.mixer, &mut s, pos)?;
                    Some(s)
                }
                2 if needs_mark && r.compact && pos == state.pos => Some(live.clone()),
                _ => return Err(invalid("mark does not match the model")),
            });
        }
        state.marks.push(Mark {
            pos,
            layers: layers.into(),
        });
    }
    Ok(state)
}

fn read_buffers<R: Read>(
    r: &mut Reader<R>,
    mixer: &Mixer,
    state: &mut MixerState,
    pos: usize,
) -> io::Result<()> {
    for (buf, len) in state.buffers_mut().into_iter().zip(mixer.buffer_lens(pos)) {
        *buf = r.f32s(len)?;
    }
    Ok(())
}

/// Bytes a state takes in memory, marks included.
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
