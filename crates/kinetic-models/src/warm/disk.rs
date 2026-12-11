//! Cached states on disk, one file per entry. Files are written under a
//! temporary name and renamed, so a reader never sees half a file, and any
//! of them can be deleted at any time; the oldest go first once the
//! directory outgrows its budget.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::sync::{Arc, Mutex, MutexGuard};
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
    /// The published files for this model.
    files: Arc<FileIndex>,
    writer: Mutex<Option<WriterThread>>,
}

type FileIndex = Mutex<Vec<Arc<Indexed>>>;

struct WriterThread {
    queue: SyncSender<PendingWrite>,
    thread: JoinHandle<()>,
}

struct PendingWrite {
    meta: Meta,
    saved: Arc<Saved>,
    bytes: usize,
    grid: Option<usize>,
    started: Option<Sender<()>>,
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
            if let (Ok(file_bytes), Ok(header)) =
                (usize::try_from(len), read_header(&path, model_id))
            {
                files.push(Arc::new(Indexed {
                    path,
                    meta: header.meta,
                    file_bytes,
                }));
            }
        }
        Ok(Disk {
            dir,
            budget,
            model_id,
            files: Arc::new(Mutex::new(files)),
            writer: Mutex::new(None),
        })
    }

    pub fn files(&self) -> MutexGuard<'_, Vec<Arc<Indexed>>> {
        self.files.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Queues a snapshot for the writer. The queue holds one waiting state
    /// within the memory budget. A larger state waits for the writer to take it.
    pub fn save(
        &self,
        meta: &Meta,
        saved: &Arc<Saved>,
        bytes: usize,
        grid: Option<usize>,
        memory_budget: usize,
    ) -> io::Result<()> {
        let (started, next) = if bytes > memory_budget {
            let (send, recv) = mpsc::channel();
            (Some(send), Some(recv))
        } else {
            (None, None)
        };
        self.sender()?
            .send(PendingWrite {
                meta: meta.clone(),
                saved: Arc::clone(saved),
                bytes,
                grid,
                started,
            })
            .map_err(|_| io::Error::other("cache writer stopped"))?;
        if let Some(next) = next {
            next.recv()
                .map_err(|_| io::Error::other("cache writer stopped"))?;
        }
        Ok(())
    }

    fn sender(&self) -> io::Result<SyncSender<PendingWrite>> {
        let mut writer = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        if writer.is_none() {
            let (queue, pending) = mpsc::sync_channel::<PendingWrite>(1);
            let files = Arc::clone(&self.files);
            let (dir, budget, model_id) = (self.dir.clone(), self.budget, self.model_id);
            let thread = thread::Builder::new()
                .name("kinetic-warm-writer".into())
                .spawn(move || {
                    for mut write in pending {
                        if let Some(started) = write.started.take() {
                            let _ = started.send(());
                        }
                        publish(&dir, budget, model_id, &files, write);
                    }
                })?;
            *writer = Some(WriterThread { queue, thread });
        }
        // Sending can wait for a queue slot, so callers take a sender and
        // release the writer lock first.
        Ok(writer.as_ref().unwrap().queue.clone())
    }

    /// Checks a published file in full and restores its state or the requested
    /// prefix if the complete entry would exceed the memory cache budget.
    /// A file that fails its checks is deleted.
    pub fn load(
        &self,
        indexed: &Arc<Indexed>,
        model: &Model,
        hit: usize,
        memory_budget: usize,
    ) -> io::Result<Loaded> {
        let input = {
            // Pair opening the file with publication of its index entry.
            let files = self.files();
            if !files.iter().any(|file| Arc::ptr_eq(file, indexed)) {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "snapshot was replaced",
                ));
            }
            File::options()
                .read(true)
                .write(true)
                .open(&indexed.path)
                .or_else(|_| File::open(&indexed.path))
        };
        let entry = input.and_then(|file| {
            let entry = read_entry(
                &file,
                self.model_id,
                &indexed.meta,
                model,
                hit,
                memory_budget,
            )?;
            let _ = file.set_modified(SystemTime::now());
            Ok(entry)
        });
        if let Err(error) = &entry {
            let mut files = self.files();
            if let Some(i) = files.iter().position(|file| Arc::ptr_eq(file, indexed)) {
                if matches!(
                    error.kind(),
                    io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
                ) {
                    let _ = fs::remove_file(&indexed.path);
                }
                files.remove(i);
            }
        }
        entry
    }
}

impl Drop for Disk {
    fn drop(&mut self) {
        let writer = self.writer.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Some(WriterThread { queue, thread }) = writer.take() {
            drop(queue);
            let _ = thread.join();
        }
    }
}

fn snapshot_path(dir: &Path, model_id: u64, tokens: &[u32]) -> PathBuf {
    let mut key = Hasher::default();
    key.word(model_id);
    tokens.iter().for_each(|&t| key.word(t.into()));
    dir.join(format!("{:016x}.{EXT}", key.finish()))
}

fn publish(dir: &Path, budget: u64, model_id: u64, index: &FileIndex, write: PendingWrite) {
    let PendingWrite {
        meta,
        saved,
        bytes,
        grid,
        ..
    } = write;
    let path = snapshot_path(dir, model_id, &meta.tokens);
    static NEXT_WRITE: AtomicU64 = AtomicU64::new(0);
    let write = NEXT_WRITE.fetch_add(1, Ordering::Relaxed);
    let temp = path.with_extension(format!("{}.{write}.{TEMP_EXT}", std::process::id()));
    let written = write_entry(&temp, model_id, &meta, &saved, bytes).and_then(|file_bytes| {
        let mut files = index.lock().unwrap_or_else(|e| e.into_inner());
        fs::rename(&temp, &path)?;
        let mut covered = Vec::new();
        files.retain(|file| {
            if file.path == path {
                return false;
            }
            if meta.covers(&file.meta, grid) {
                covered.push(file.path.clone());
                return false;
            }
            true
        });
        files.push(Arc::new(Indexed {
            path,
            meta,
            file_bytes,
        }));
        Ok(covered)
    });
    drop(saved);
    let Ok(covered) = written else {
        let _ = fs::remove_file(&temp);
        return;
    };
    for old in covered {
        let _ = fs::remove_file(old);
    }
    if let Ok(removed) = trim(dir, budget) {
        index
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|file| !removed.contains(&file.path));
    }
}

/// Deletes the oldest cache files in `dir`, of any model, until it fits
/// `budget`.
fn trim(dir: &Path, budget: u64) -> io::Result<Vec<PathBuf>> {
    let mut files = cache_files(dir)?;
    files.sort_by_key(|f| f.2);
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    let mut removed = Vec::new();
    for (path, len, _) in files {
        if total <= budget {
            break;
        }
        match fs::remove_file(&path) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => {}
            _ => {
                total -= len;
                removed.push(path);
            }
        }
    }
    Ok(removed)
}

fn create_private_dir(dir: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(dir)
}

/// Published cache files with their size and age.
fn cache_files(dir: &Path) -> io::Result<Vec<(PathBuf, u64, SystemTime)>> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.extension().is_some_and(|e| e == EXT) {
            continue;
        }
        let meta = match entry.metadata() {
            Ok(meta) => meta,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        if meta.is_file() {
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

fn reader(file: &File, capacity: usize) -> io::Result<Reader<BufReader<&File>>> {
    let bytes = file.metadata()?.len();
    Ok(Reader::new(BufReader::with_capacity(capacity, file), bytes))
}

fn read_header(path: &Path, model_id: u64) -> io::Result<Header> {
    let file = File::open(path)?;
    header(&mut reader(&file, 1 << 13)?, model_id)
}

fn read_entry(
    file: &File,
    model_id: u64,
    meta: &Meta,
    model: &Model,
    hit: usize,
    memory_budget: usize,
) -> io::Result<Loaded> {
    let mut r = reader(file, 1 << 20)?;
    let header = header(&mut r, model_id)?;
    if header.meta != *meta {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "snapshot changed since it was indexed",
        ));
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

#[cfg(test)]
mod tests {
    use kinetic_gguf::GgufFile;

    use super::*;

    #[test]
    #[ignore = "needs KINETIC_TEST_GGUF"]
    fn writer_drains_the_queue_and_preserves_a_snapshot_after_write_failure() {
        let path = std::env::var("KINETIC_TEST_GGUF").expect("set KINETIC_TEST_GGUF");
        let file = GgufFile::open(&path).unwrap();
        let model = crate::load(&file).unwrap();
        let mut state = model.new_state();
        let prompt = [1u32; 96];
        let mut snapshot = |len| {
            let start = state.len();
            let logits = model.forward_batch(&mut state, &prompt[start..len]);
            model.mark(&mut state);
            let meta = Meta {
                tokens: prompt[..len].to_vec(),
                marks: state.marks().collect(),
                in_place: model.layers.iter().all(|l| l.mixer.truncates_in_place(len)),
                rate: 0.0,
            };
            Entry::new(meta, state.clone(), logits)
        };
        let (short, long, fails) = (snapshot(32), snapshot(64), snapshot(96));
        let now = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap();
        let dir = std::env::temp_dir().join(format!(
            "kinetic-warm-queue-{}-{}",
            std::process::id(),
            now.as_nanos()
        ));
        let budget = 1 << 30;
        let disk = Disk::open(dir.clone(), budget, 0).unwrap();
        let files = Arc::clone(&disk.files);
        // Block publication so the second save must use the pending slot.
        let guard = files.lock().unwrap();
        for entry in [&short, &long] {
            disk.save(
                &entry.meta,
                &entry.saved,
                entry.expanded_bytes,
                None,
                budget as usize,
            )
            .unwrap();
        }
        assert!(guard.is_empty());
        drop(guard);
        drop(disk);

        let disk = Disk::open(dir.clone(), budget, 0).unwrap();
        assert_eq!(disk.files().len(), 1);
        assert_eq!(disk.files()[0].meta.tokens.len(), long.meta.tokens.len());
        fs::create_dir(snapshot_path(&dir, 0, &fails.meta.tokens)).unwrap();
        disk.save(
            &fails.meta,
            &fails.saved,
            fails.expanded_bytes,
            None,
            budget as usize,
        )
        .unwrap();
        drop(disk);

        let disk = Disk::open(dir.clone(), budget, 0).unwrap();
        assert_eq!(disk.files().len(), 1);
        let indexed = Arc::clone(&disk.files()[0]);
        let Loaded::Complete(restored) = disk.load(&indexed, &model, 64, budget as usize).unwrap()
        else {
            panic!("the queued snapshot must be restored in full");
        };
        assert_eq!(restored.meta.tokens, long.meta.tokens);
        assert!(restored.saved.logits.iter().map(|x| x.to_bits()).eq(long
            .saved
            .logits
            .iter()
            .map(|x| x.to_bits())));
        assert!(fs::read_dir(&dir).unwrap().all(|entry| entry
            .unwrap()
            .path()
            .extension()
            .is_none_or(|e| e != TEMP_EXT)));
        drop(disk);
        fs::remove_dir_all(dir).unwrap();
    }
}
