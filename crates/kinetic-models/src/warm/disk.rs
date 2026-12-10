//! Cached states on disk, one file per entry. Files are written under a
//! temporary name and renamed, so a reader never sees half a file, and any
//! of them can be deleted at any time; the oldest go first once the
//! directory outgrows its budget.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::SystemTime;

use super::codec::{self, invalid, Reader, Writer, MAX_TOKENS};
use super::{hash::Hasher, Entry, Meta, Saved};
use crate::{Model, State};

const MAGIC: u64 = u64::from_le_bytes(*b"KNWARM\0\0");
const RAW_VERSION: u64 = 1;
const COMPACT_VERSION: u64 = 2;
const EXT: &str = "kwarm";
const TEMP_EXT: &str = "kwarm-tmp";

pub struct Disk {
    dir: PathBuf,
    budget: u64,
    model_id: u64,
    /// The usable files for this model.
    pub files: Vec<Indexed>,
    /// The file being written in the background, if any.
    writing: Option<(usize, JoinHandle<Option<usize>>)>,
}

/// A cache file: where it is, what it holds and its size.
pub struct Indexed {
    pub path: PathBuf,
    pub meta: Meta,
    pub file_bytes: usize,
}

pub enum Loaded {
    Complete(Entry),
    Prefix(State),
}

impl Disk {
    /// Opens `dir`, creating it readable by the current user only, and
    /// indexes the files written for `model_id` from their headers.
    pub fn open(dir: PathBuf, budget: u64, model_id: u64) -> io::Result<Disk> {
        create_private_dir(&dir)?;
        let mut files = Vec::new();
        for (path, len, _) in cache_files(&dir)? {
            if path.extension().is_some_and(|e| e == EXT) {
                if let (Ok(file_bytes), Ok(header)) =
                    (usize::try_from(len), read_header(&path, model_id))
                {
                    files.push(Indexed {
                        path,
                        meta: header.meta,
                        file_bytes,
                    });
                }
            }
        }
        Ok(Disk {
            dir,
            budget,
            model_id,
            files,
            writing: None,
        })
    }

    /// Writes `saved`, which `meta` describes and which takes `bytes` in
    /// memory, in the background, then drops the files it covers on mark
    /// grid `grid` and trims the directory to its budget. The index
    /// takes the file at once; one whose write failed is dropped when a
    /// read of it fails.
    pub fn save(
        &mut self,
        meta: &Meta,
        saved: &Arc<Saved>,
        bytes: usize,
        grid: Option<usize>,
    ) -> io::Result<()> {
        self.wait();
        let mut key = Hasher::default();
        key.word(self.model_id);
        meta.tokens.iter().for_each(|&t| key.word(t.into()));
        let path = self.dir.join(format!("{:016x}.{EXT}", key.finish()));
        static NEXT_WRITE: AtomicU64 = AtomicU64::new(0);
        let write = NEXT_WRITE.fetch_add(1, Ordering::Relaxed);
        let temp = path.with_extension(format!("{}.{write}.{TEMP_EXT}", std::process::id()));

        let covered: Vec<_> = self
            .files
            .iter()
            .filter(|f| f.path != path && meta.covers(&f.meta, grid))
            .map(|f| f.path.clone())
            .collect();
        let (dir, budget, model_id) = (self.dir.clone(), self.budget, self.model_id);
        let (target, entry_meta, saved) = (path.clone(), meta.clone(), Arc::clone(saved));
        let writing = thread::Builder::new().spawn(move || {
            let written =
                write_entry(&temp, model_id, &entry_meta, &saved, bytes).and_then(|file_bytes| {
                    fs::rename(&temp, &target)?;
                    Ok(file_bytes)
                });
            let Ok(file_bytes) = written else {
                let _ = fs::remove_file(&temp);
                return None;
            };
            for f in covered {
                let _ = fs::remove_file(f);
            }
            let _ = trim(&dir, budget);
            Some(file_bytes)
        })?;
        self.files
            .retain(|f| f.path != path && !meta.covers(&f.meta, grid));
        let index = self.files.len();
        self.files.push(Indexed {
            path,
            meta: meta.clone(),
            file_bytes: bytes,
        });
        self.writing = Some((index, writing));
        Ok(())
    }

    /// Checks file `i` in full and restores its state or just the requested
    /// prefix if the complete entry would exceed the memory cache budget.
    /// A file that fails its checks is deleted.
    pub fn load(
        &mut self,
        i: usize,
        model: &Model,
        hit: usize,
        memory_budget: usize,
    ) -> io::Result<Loaded> {
        self.wait();
        let f = &self.files[i];
        let entry = read_entry(&f.path, self.model_id, &f.meta, model, hit, memory_budget);
        if entry.is_ok() {
            let _ = File::options()
                .write(true)
                .open(&f.path)
                .and_then(|f| f.set_modified(SystemTime::now()));
        } else {
            let _ = fs::remove_file(&f.path);
            self.files.remove(i);
        }
        entry
    }

    /// Updates the file size after a background write has finished.
    pub fn refresh(&mut self) {
        if self
            .writing
            .as_ref()
            .is_some_and(|(_, writing)| writing.is_finished())
        {
            self.wait();
        }
    }

    /// Waits for the background write, if one is running.
    fn wait(&mut self) {
        if let Some((index, writing)) = self.writing.take() {
            if let Ok(Some(bytes)) = writing.join() {
                self.files[index].file_bytes = bytes;
            }
        }
    }
}

impl Drop for Disk {
    fn drop(&mut self) {
        self.wait();
    }
}

/// Deletes the oldest cache files in `dir`, of any model, until it fits
/// `budget`.
fn trim(dir: &Path, budget: u64) -> io::Result<()> {
    let mut files = cache_files(dir)?;
    files.sort_by_key(|f| f.2);
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    for (path, len, _) in files {
        if total <= budget {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            total -= len;
        }
    }
    Ok(())
}

fn create_private_dir(dir: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(dir)
}

/// Every file this module writes, finished or not, with its size and age.
fn cache_files(dir: &Path) -> io::Result<Vec<(PathBuf, u64, SystemTime)>> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let ours = path.extension().is_some_and(|e| e == EXT || e == TEMP_EXT);
        let meta = entry.metadata()?;
        if ours && meta.is_file() {
            out.push((path, meta.len(), meta.modified()?));
        }
    }
    Ok(out)
}

fn write_entry(
    path: &Path,
    model_id: u64,
    meta: &Meta,
    saved: &Saved,
    restore_bytes: usize,
) -> io::Result<usize> {
    let mut w = Writer::new(BufWriter::new(File::create(path)?)).compact();
    for v in [MAGIC, COMPACT_VERSION, model_id, restore_bytes as u64] {
        w.u64(v)?;
    }
    w.u32s(&meta.tokens)?;
    w.u64(meta.marks.len() as u64)?;
    for &m in &meta.marks {
        w.u64(m as u64)?;
    }
    w.u64(meta.in_place.into())?;
    w.u64(meta.rate.to_bits())?;
    codec::write_state(&mut w, &saved.state)?;
    w.f32s(&saved.logits)?;
    let mut out = w.finish()?;
    io::Write::flush(&mut out)?;
    usize::try_from(out.get_ref().metadata()?.len()).map_err(|_| invalid("cache file is too large"))
}

struct Header {
    meta: Meta,
    restore_bytes: Option<usize>,
}

impl Header {
    fn expanded_bytes(&self, model: &Model) -> usize {
        self.restore_bytes.unwrap_or_else(|| {
            let len = self.meta.tokens.len();
            let marks: usize = model
                .layers
                .iter()
                .filter(|layer| layer.mixer.needs_mark())
                .flat_map(|layer| {
                    self.meta
                        .marks
                        .iter()
                        .map(move |&pos| layer.mixer.state_bytes(pos))
                })
                .sum();
            model.state_bytes(len) + marks + 4 * (len + model.n_vocab())
        })
    }
}

fn header<R: io::Read>(r: &mut Reader<R>, model_id: u64) -> io::Result<Header> {
    let magic = r.u64()?;
    let version = r.u64()?;
    if magic != MAGIC || r.u64()? != model_id {
        return Err(invalid("not a cache file for this model and version"));
    }
    let restore_bytes = match version {
        RAW_VERSION => None,
        COMPACT_VERSION => {
            r.enable_compact();
            Some(r.len(usize::MAX)?)
        }
        _ => return Err(invalid("unknown cache file version")),
    };
    let tokens = r.u32s(MAX_TOKENS)?;
    let n = r.len(tokens.len() + 1)?;
    let marks = (0..n)
        .map(|_| r.len(tokens.len()))
        .collect::<io::Result<_>>()?;
    let in_place = r.u64()? == 1;
    let rate = f64::from_bits(r.u64()?);
    Ok(Header {
        meta: Meta {
            tokens,
            marks,
            in_place,
            rate,
        },
        restore_bytes,
    })
}

fn reader(path: &Path, capacity: usize) -> io::Result<Reader<BufReader<File>>> {
    let file = File::open(path)?;
    let bytes = file.metadata()?.len();
    Ok(Reader::new(BufReader::with_capacity(capacity, file), bytes))
}

fn read_header(path: &Path, model_id: u64) -> io::Result<Header> {
    header(&mut reader(path, 1 << 13)?, model_id)
}

fn read_entry(
    path: &Path,
    model_id: u64,
    meta: &Meta,
    model: &Model,
    hit: usize,
    memory_budget: usize,
) -> io::Result<Loaded> {
    let mut r = reader(path, 1 << 20)?;
    let header = header(&mut r, model_id)?;
    if header.meta != *meta {
        return Err(invalid("file changed since it was indexed"));
    }
    let len = meta.tokens.len();
    let keep = if hit < len && header.expanded_bytes(model) > memory_budget {
        hit
    } else {
        len
    };
    let (state, state_bytes) = codec::read_state(&mut r, model, meta, keep)?;
    let logits = if keep == len {
        r.f32s(model.n_vocab())?
    } else {
        r.f32_prefix(model.n_vocab(), 0)?
    };
    r.finish()?;
    let expanded_bytes = state_bytes + 4 * (len + model.n_vocab());
    if header
        .restore_bytes
        .is_some_and(|bytes| bytes != expanded_bytes)
    {
        return Err(invalid("state size does not match its header"));
    }
    if keep == len {
        Ok(Loaded::Complete(Entry::new(header.meta, state, logits)))
    } else {
        Ok(Loaded::Prefix(state))
    }
}
