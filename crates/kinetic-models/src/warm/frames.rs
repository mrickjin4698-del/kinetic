//! Independently checked blocks of a snapshot payload. A prefix restore
//! can seek past complete blocks of data that its model state won't use.

use std::io::{self, Read, Seek, SeekFrom, Write};

use super::codec::invalid;
use super::hash::Hasher;

const DATA: usize = 64 * 1024;
const SUM: usize = size_of::<u64>();
const BLOCK: u64 = (DATA + SUM) as u64;

fn checksum(block: u64, data: &[u8]) -> [u8; SUM] {
    let mut hash = Hasher::default();
    hash.word(block);
    hash.bytes(data);
    hash.finish().to_le_bytes()
}

pub struct FrameWriter<W> {
    inner: W,
    number: u64,
    buffer: Vec<u8>,
}

impl<W: Write> FrameWriter<W> {
    pub fn new(inner: W) -> Self {
        Self {
            inner,
            number: 0,
            buffer: Vec::with_capacity(BLOCK as usize),
        }
    }

    pub fn append(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        while !bytes.is_empty() {
            let (part, rest) = bytes.split_at(bytes.len().min(DATA - self.buffer.len()));
            self.buffer.extend_from_slice(part);
            if self.buffer.len() == DATA {
                self.write_block()?;
            }
            bytes = rest;
        }
        Ok(())
    }

    fn write_block(&mut self) -> io::Result<()> {
        let sum = checksum(self.number, &self.buffer);
        self.buffer.extend(sum);
        self.inner.write_all(&self.buffer)?;
        self.buffer.clear();
        self.number += 1;
        Ok(())
    }

    pub fn finish(mut self) -> io::Result<W> {
        if !self.buffer.is_empty() {
            self.write_block()?;
        }
        Ok(self.inner)
    }
}

pub struct FrameReader<R> {
    inner: R,
    /// Position of the first block in the file.
    start: u64,
    len: u64,
    pos: u64,
    /// The next block at the physical file position.
    next: u64,
    loaded: Option<u64>,
    buffer: Vec<u8>,
    read_bytes: u64,
}

impl<R: Read + Seek> FrameReader<R> {
    /// The input is positioned after the file prologue.
    pub fn new(inner: R, start: u64, bytes: u64) -> io::Result<Self> {
        let tail = bytes % BLOCK;
        if (1..=SUM as u64).contains(&tail) {
            return Err(invalid("truncated snapshot block"));
        }
        let len = (bytes / BLOCK) * DATA as u64 + tail.saturating_sub(SUM as u64);
        Ok(Self {
            inner,
            start,
            len,
            pos: 0,
            next: 0,
            loaded: None,
            buffer: Vec::with_capacity(BLOCK as usize),
            read_bytes: start,
        })
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn read_bytes(&self) -> u64 {
        self.read_bytes
    }

    pub fn skip(&mut self, bytes: u64) {
        debug_assert!(bytes <= self.len - self.pos);
        self.pos += bytes;
    }

    fn load(&mut self, block: u64) -> io::Result<()> {
        let size = (self.len - block * DATA as u64).min(DATA as u64) as usize;
        self.buffer.resize(size + SUM, 0);
        if block != self.next {
            self.inner
                .seek(SeekFrom::Start(self.start + block * BLOCK))?;
        }
        self.inner.read_exact(&mut self.buffer)?;
        let (data, sum) = self.buffer.split_at(size);
        if checksum(block, data) != sum {
            return Err(invalid("snapshot block checksum mismatch"));
        }
        self.read_bytes += self.buffer.len() as u64;
        self.next = block + 1;
        self.loaded = Some(block);
        Ok(())
    }

    pub fn read_exact(&mut self, mut output: &mut [u8]) -> io::Result<()> {
        debug_assert!(output.len() as u64 <= self.len - self.pos);
        while !output.is_empty() {
            let block = self.pos / DATA as u64;
            if self.loaded != Some(block) {
                self.load(block)?;
            }
            let offset = (self.pos % DATA as u64) as usize;
            let count = output.len().min(self.buffer.len() - SUM - offset);
            let (part, rest) = output.split_at_mut(count);
            part.copy_from_slice(&self.buffer[offset..offset + count]);
            self.pos += count as u64;
            output = rest;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn skipping_blocks_checks_only_the_bytes_read() {
        let mut writer = FrameWriter::new(Vec::new());
        let first = vec![17; DATA];
        let second = vec![25; DATA];
        writer.append(&first).unwrap();
        writer.append(&second).unwrap();
        writer.append(b"end").unwrap();
        let mut encoded = writer.finish().unwrap();
        encoded[BLOCK as usize + 19] ^= 0x80;
        let len = encoded.len() as u64;

        let mut prefix = FrameReader::new(Cursor::new(&encoded), 0, len).unwrap();
        assert_eq!(prefix.len(), (2 * DATA + 3) as u64);
        let mut data = [0; 3];
        prefix.read_exact(&mut data).unwrap();
        assert_eq!(data, [17; 3]);
        prefix.skip((2 * DATA - 3) as u64);
        prefix.read_exact(&mut data).unwrap();
        assert_eq!(&data, b"end");
        assert_eq!(prefix.read_bytes(), BLOCK + 3 + SUM as u64);

        let mut full = FrameReader::new(Cursor::new(&encoded), 0, len).unwrap();
        let mut data = vec![0; DATA + 1];
        assert_eq!(
            full.read_exact(&mut data).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
}
