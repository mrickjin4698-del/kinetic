//! Warm starts: prompts that begin like an earlier one resume from that
//! one's exact state and run only their new tokens.
//!
//! Agents and chat clients resend the same system prompt, tools and history
//! with every request. [`Warm`] keeps the states those prompts left behind,
//! in memory under a byte budget and optionally on disk, and starts each
//! new prompt from the longest cached prefix it can return to exactly.
//! Attention caches cut back to any length; recurrent layers only to the
//! marks taken every few hundred tokens, where prompts part and where they
//! resume, and to the end of each kept prompt, where the next request of an
//! agent loop resumes.
//!
//! A restored state is bit for bit the one its run left behind, so a warm
//! prefill gives exactly the logits of a cold one on models whose results
//! do not depend on how a prompt is split into batches, as the speculative
//! decoder already requires of every block. Otherwise it matches a cold run
//! with the same batch boundaries, and a single batch up to rounding;
//! [`Warm::aligned`] makes those boundaries the same by construction.

mod codec;
mod disk;
mod frames;
mod hash;
#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::fs::File;
use std::io::{self, Read};
use std::mem::size_of_val;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};

use crate::blocks::MixerState;
use crate::{Model, Seat, State};
use disk::{Disk, Indexed};
use hash::Hasher;

/// Marks are taken at multiples of this many tokens, or of a larger
/// multiple of it when a mark is expensive next to the cache it saves;
/// see [`Warm::marks_every`].
const GRID: usize = 256;
/// The widest spacing of marks.
pub const MAX_GRID: usize = 8192;

/// What runs prompts for a [`Warm`] cache: the [`Model`] itself, or a copy
/// of it on a device whose states have an exact host form.
pub trait Runner {
    /// A sequence's state where it runs.
    type State;
    /// The runner's copy of a host state.
    fn restore(&self, state: State) -> Self::State;
    /// Restores a complete cached state from a read-only host snapshot.
    fn restore_ref(&self, state: &State) -> Self::State {
        self.restore(state.clone())
    }
    /// Number of tokens `state` has run.
    fn len(&self, state: &Self::State) -> usize;
    /// Runs `tokens` and returns the logits after the last one.
    fn forward(&self, state: &mut Self::State, tokens: &[u32]) -> Vec<f32>;
    /// Runs an intermediate prompt batch when only its state is needed.
    fn advance_batch(&self, state: &mut Self::State, tokens: &[u32]) {
        drop(self.forward(state, tokens));
    }
    /// Saves what a later truncation needs to return to the current length,
    /// as [`Model::mark`] does.
    fn mark(&self, state: &mut Self::State);
    /// Seconds per byte of live host state that [`Runner::restore`] is
    /// expected to take before any restore has been timed.
    fn restore_rate(&self) -> f64;
}

impl Runner for Model<'_> {
    type State = State;

    fn restore(&self, state: State) -> State {
        state
    }

    fn len(&self, state: &State) -> usize {
        state.len()
    }

    fn forward(&self, state: &mut State, tokens: &[u32]) -> Vec<f32> {
        self.forward_batch(state, tokens)
    }

    fn advance_batch(&self, state: &mut State, tokens: &[u32]) {
        self.advance_prompt(state, tokens, false);
    }

    fn mark(&self, state: &mut State) {
        Model::mark(self, state);
    }

    fn restore_rate(&self) -> f64 {
        // A clone, at the speed of a memory copy.
        1.0 / 8e9
    }
}

/// What a prefill reused and what it cost.
pub struct Prefill<S = State> {
    /// The state after the whole prompt, ready to decode from.
    pub state: S,
    /// Logits after the last prompt token.
    pub logits: Vec<f32>,
    /// Prompt tokens restored from the cache rather than run.
    pub hit: usize,
    pub elapsed: Duration,
    /// Estimated time running the restored tokens would have taken, from
    /// the speed measured when they first ran.
    pub saved: Duration,
}

/// Lookup and state restoration in a warm prefill, before running uncached tokens.
#[derive(Debug, Default)]
pub struct PrefillProfile {
    pub common_prefix_tokens: usize,
    pub lookup_restore: Duration,
}

/// What an entry holds, without its state: enough to rank it for a prompt.
#[derive(Clone, PartialEq)]
struct Meta {
    tokens: Vec<u32>,
    marks: Vec<usize>,
    /// Whether the state cuts back to any shorter length in place.
    in_place: bool,
    /// Seconds per token of the prefill that produced it.
    rate: f64,
}

impl Meta {
    /// The longest length up to `len` the entry's state returns to exactly,
    /// as [`Model::reach`] gives it.
    fn reach(&self, len: usize) -> usize {
        let len = len.min(self.tokens.len());
        if len == self.tokens.len() || self.in_place {
            return len;
        }
        self.marks
            .iter()
            .copied()
            .filter(|&m| m <= len)
            .max()
            .unwrap_or(0)
    }

    /// Whether every length `old` returns to is also reachable from here,
    /// but for off-grid marks that marks here replace; see [`replaced`].
    fn covers(&self, old: &Meta, grid: Option<usize>) -> bool {
        let n = old.tokens.len();
        self.tokens.starts_with(&old.tokens)
            && (self.in_place || !old.in_place)
            && self.reach(n) == n
            && old
                .marks
                .iter()
                .all(|&m| self.reach(m) == m || replaced(&self.marks, m, grid))
    }

    fn matches_disk_prefix(&self, full: &Meta, keep: usize) -> bool {
        if keep == full.tokens.len() {
            return self == full;
        }
        self.tokens == full.tokens[..keep]
            && self.rate == full.rate
            && (self.in_place || !full.in_place)
            && self.marks.iter().copied().eq(full
                .marks
                .iter()
                .copied()
                .take_while(|&pos| pos <= keep))
    }

    /// Returns the aligned reusable length and the common prefix length.
    /// A prefill that needs logits has to run at least one token unless the
    /// entry supplies the whole prompt's logits. A state-only resume can
    /// also use a checkpoint at the end of its prompt.
    fn hit(
        &self,
        prompt: &[u32],
        align: usize,
        has_logits: bool,
        need_logits: bool,
    ) -> (usize, usize) {
        let common = common_prefix(&self.tokens, prompt);
        if (has_logits || !need_logits)
            && common == prompt.len()
            && self.tokens.len() == prompt.len()
        {
            return (common, common);
        }
        let mut len = common.min(prompt.len() - usize::from(need_logits));
        loop {
            let reached = self.reach(len / align * align);
            if reached.is_multiple_of(align) {
                return (reached, common);
            }
            len = reached;
        }
    }
}

struct Entry {
    meta: Meta,
    /// Shared with a disk write still running.
    saved: Arc<Saved>,
    /// Size of the expanded snapshot in its disk header, counting every marked buffer.
    expanded_bytes: usize,
    used: u64,
}

struct Saved {
    state: State,
    /// Logits after the last token. A prefix decoded from a longer file has none.
    logits: Vec<f32>,
}

/// Snapshot, reusable tokens, and seconds per token of its original prefill.
type CacheHit = (Arc<Saved>, usize, f64);

/// How a draft can read the warm cache during this batch.
pub enum DraftCache {
    /// Read a disk hit before returning to the caller.
    Inline,
    /// Hand a disk hit back to a caller that can release its inference slot.
    Deferred,
    /// Use memory and the result of a deferred read, if it succeeded.
    Memory(Option<PreparedDraft>),
}

/// A disk hit selected for a draft, with everything needed to read it on
/// the host while the inference slot is free.
pub struct DraftRead {
    model_addr: usize,
    memory: Arc<Mutex<Memory>>,
    budget: usize,
    grid: Option<usize>,
    disk: Arc<Disk>,
    file: Arc<Indexed>,
    hit: usize,
}

/// A decoded snapshot awaiting adoption by an idle slot.
pub struct PreparedDraft {
    read: DraftRead,
    saved: Arc<Saved>,
    measured_rate: Option<f64>,
}

impl DraftRead {
    /// Reads and verifies the snapshot using the same model as the slot.
    pub fn load(self, model: &Model<'_>) -> Option<PreparedDraft> {
        if self.model_addr != std::ptr::from_ref(model).addr() {
            return None;
        }
        let mut measured_rate = None;
        let saved = self
            .file
            .read_shared(model, self.hit, self.budget, |keep| {
                // Another slot may have filled memory after our lookup.
                let meta = &self.file.header.meta;
                let cached = self
                    .memory
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .entries
                    .iter()
                    .find(|entry| {
                        entry.meta.matches_disk_prefix(meta, keep)
                            && (keep < meta.tokens.len() || !entry.saved.logits.is_empty())
                    })
                    .map(|entry| Arc::clone(&entry.saved));
                if cached.is_some() {
                    return cached;
                }

                let start = Instant::now();
                let (entry, read_bytes) = self.disk.load(&self.file, model, keep).ok()?;
                measured_rate = Some(start.elapsed().as_secs_f64() / read_bytes.max(1) as f64);
                let saved = Arc::clone(&entry.saved);
                keep_entry(&self.memory, self.budget, self.grid, entry, false);
                Some(saved)
            })?;
        Some(PreparedDraft {
            read: self,
            saved,
            measured_rate,
        })
    }
}

struct Lookup {
    memory: Option<CacheHit>,
    disk: Option<DraftRead>,
    common: usize,
}

impl Entry {
    fn new(meta: Meta, state: State, logits: Vec<f32>) -> Entry {
        let expanded_bytes = codec::state_bytes(&state) + 4 * (logits.len() + meta.tokens.len());
        Entry {
            meta,
            saved: Arc::new(Saved { state, logits }),
            expanded_bytes,
            used: 0,
        }
    }
}

fn resident_bytes(entries: &[Entry]) -> usize {
    let mut seen = HashSet::new();
    let mut bytes = 0;
    for entry in entries {
        bytes += size_of_val(&entry.meta.tokens[..]) + size_of_val(&entry.saved.logits[..]);
        let state = &entry.saved.state;
        let marked = state.marks.iter().flat_map(|m| m.layers.iter().flatten());
        for buffer in state
            .layers
            .iter()
            .chain(marked)
            .flat_map(MixerState::buffers)
        {
            // Each slice covers a whole float buffer. The entries keep those
            // allocations alive for this calculation, including shared marks.
            if !buffer.is_empty() && seen.insert(buffer.as_ptr().addr()) {
                bytes += size_of_val(buffer);
            }
        }
    }
    bytes
}

/// Seconds per byte of reading a cached state from disk before any read
/// has been timed.
const LOAD_RATE: f64 = 1.0 / 5e8;

/// A prefix cache of exact model states for one model.
/// Clones share the snapshots and budgets. Each clone measures the speed of
/// the runner that uses it.
#[derive(Clone)]
pub struct Warm<'m> {
    model: &'m Model<'m>,
    model_id: u64,
    grid: Option<usize>,
    /// Batches start at multiples of this, and so do warm starts.
    align: usize,
    /// Aligned batches a runner is handed at once.
    batches_per_call: usize,
    budget: usize,
    memory: Arc<Mutex<Memory>>,
    disk: Option<Arc<Disk>>,
    /// Seconds per token of the latest prefill.
    rate: f64,
    /// Measured seconds per live byte for a complete restore and for one
    /// that first copies a shorter prefix.
    restore_rate: Option<f64>,
    prefix_restore_rate: Option<f64>,
    /// Measured seconds per encoded byte for loading a file from disk.
    load_rate: f64,
}

#[derive(Default)]
struct Memory {
    clock: u64,
    entries: Vec<Entry>,
}

impl<'m> Warm<'m> {
    /// An empty cache for `model` holding up to `memory_bytes` of states.
    /// `model_id` must identify the model file and the code that runs it;
    /// see [`model_id`].
    pub fn new(model: &'m Model<'m>, model_id: u64, memory_bytes: usize) -> Warm<'m> {
        Warm {
            model,
            model_id,
            grid: grid(model, GRID),
            align: 1,
            batches_per_call: 1,
            budget: memory_bytes,
            memory: Arc::new(Mutex::new(Memory::default())),
            disk: None,
            rate: 0.0,
            restore_rate: None,
            prefix_restore_rate: None,
            load_rate: LOAD_RATE,
        }
    }

    /// Also keeps every inserted entry in `dir`, up to `budget` bytes, and
    /// finds those of earlier runs there. See [`default_dir`].
    pub fn with_disk(mut self, dir: impl Into<PathBuf>, budget: u64) -> io::Result<Self> {
        self.disk = Some(Arc::new(Disk::open(dir.into(), budget, self.model_id)?));
        Ok(self)
    }

    /// Runs prompts in batches of at most `tokens` that start at multiples
    /// of it, and resumes only at such multiples or from an identical
    /// prompt. A warm start then runs exactly the batches of a cold run cut
    /// at those multiples, so it gives the same results on every model,
    /// including those whose results depend on where batches start.
    pub fn aligned(mut self, tokens: usize) -> Self {
        self.align = tokens.max(1);
        self.grid = self.grid.map(|g| g.next_multiple_of(self.align));
        self
    }

    /// Hands the runner up to `batches` aligned batches in one call rather
    /// than one, for runners that cut a call into the same batches and can
    /// overlap them, such as a model split over several GPUs.
    pub fn batches_per_call(mut self, batches: usize) -> Self {
        self.batches_per_call = batches.max(1);
        self
    }

    /// Bytes in the cached state, token and logit buffers. Shared float buffers count once.
    pub fn memory_bytes(&self) -> usize {
        resident_bytes(&self.memory().entries)
    }

    fn memory(&self) -> MutexGuard<'_, Memory> {
        self.memory.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The number of positions between the marks of a recurrent model, or
    /// `None` when its caches cut back anywhere.
    pub fn grid(&self) -> Option<usize> {
        self.grid
    }

    /// Takes marks every `tokens` tokens rather than every 256, or every
    /// larger multiple of it when a mark is expensive next to the cache it
    /// saves, rounded up to the alignment. Closer marks resume more prompts
    /// and take more memory.
    pub fn marks_every(mut self, tokens: usize) -> Self {
        let base = tokens.clamp(1, MAX_GRID);
        self.grid = grid(self.model, base).map(|g| g.next_multiple_of(self.align));
        self
    }

    /// Runs `prompt` from the longest cached prefix it can resume exactly,
    /// marking the state on the grid as it goes and where the prompt leaves
    /// the cached ones, so that the next prompt sharing that prefix resumes
    /// at its end. The cache is not changed; hand the state to
    /// [`Warm::insert`] when it is worth keeping, after the prompt or after
    /// the reply.
    pub fn prefill(&mut self, prompt: &[u32]) -> Prefill {
        let model = self.model;
        self.prefill_on(model, prompt)
    }

    /// [`Warm::prefill`] with the uncached tokens run by `runner`, whose
    /// states must give the same results as the ones cached here, which
    /// is what [`device_id`] keeps apart.
    pub fn prefill_on<R: Runner>(&mut self, runner: &R, prompt: &[u32]) -> Prefill<R::State> {
        self.prefill_on_if_faster(runner, prompt, 0, None)
            .expect("an empty resident prefix always runs a prefill")
    }

    /// [`Warm::prefill_on`] with separate lookup and restore timings.
    pub fn prefill_on_profiled<R: Runner>(
        &mut self,
        runner: &R,
        prompt: &[u32],
        profile: &mut PrefillProfile,
    ) -> Prefill<R::State> {
        self.prefill_on_if_faster(runner, prompt, 0, Some(profile))
            .expect("an empty resident prefix always runs a prefill")
    }

    /// Runs [`Warm::prefill_on`] when starting from an empty state. With
    /// `resident` reusable tokens already on the runner, compares their cost
    /// with restoring a snapshot from memory or disk. Returns `None` when
    /// keeping the resident sequence, leaving its state available to the caller.
    pub fn prefill_on_if_faster<R: Runner>(
        &mut self,
        runner: &R,
        prompt: &[u32],
        resident: usize,
        profile: Option<&mut PrefillProfile>,
    ) -> Option<Prefill<R::State>> {
        self.prefill_on_with_seat(runner, prompt, resident, profile, None)
    }

    /// [`Warm::prefill_on_if_faster`] with a device seat that releases the
    /// device while reading and decoding a disk snapshot on the host.
    pub fn prefill_on_with_seat<R: Runner>(
        &mut self,
        runner: &R,
        prompt: &[u32],
        resident: usize,
        profile: Option<&mut PrefillProfile>,
        seat: Option<&Seat<'_>>,
    ) -> Option<Prefill<R::State>> {
        assert!(!prompt.is_empty(), "empty prompt");
        let start = Instant::now();
        let (selected, common) = self.find(prompt, runner.restore_rate(), resident, seat, true);
        if resident > 0 && selected.is_none() {
            return None;
        }
        let branch = common / self.align * self.align;
        let (mut state, hit, cached, rate) = self.restore(runner, Some(prompt.len()), selected);
        if let Some(profile) = profile {
            profile.common_prefix_tokens = common;
            profile.lookup_restore = start.elapsed();
        }
        let logits = match cached {
            Some(logits) => logits,
            None => {
                let run = Instant::now();
                if hit > 0 && self.grid.is_some() {
                    // Lets the entry this one grows from be dropped as covered.
                    runner.mark(&mut state);
                }
                let logits = self.run(runner, &mut state, &prompt[hit..], branch);
                self.rate = run.elapsed().as_secs_f64() / (prompt.len() - hit) as f64;
                logits
            }
        };
        Some(Prefill {
            state,
            logits,
            hit,
            elapsed: start.elapsed(),
            saved: Duration::from_secs_f64(rate * hit as f64),
        })
    }

    /// The state after the longest prefix of `prompt` the cache returns to
    /// exactly, restored on `runner`, and that prefix's length: a multiple
    /// of the alignment unless it is all of `prompt`, and zero with a new
    /// state when nothing pays off. [`Warm::prefill_on`] without running
    /// the rest, for callers that run it in batches of their own.
    pub fn resume_on<R: Runner>(&mut self, runner: &R, prompt: &[u32]) -> (R::State, usize) {
        self.resume_on_with_seat(runner, prompt, None)
    }

    /// [`Warm::resume_on`] with a device seat that releases the device while
    /// reading and decoding a disk snapshot on the host.
    pub fn resume_on_with_seat<R: Runner>(
        &mut self,
        runner: &R,
        prompt: &[u32],
        seat: Option<&Seat<'_>>,
    ) -> (R::State, usize) {
        self.resume_on_if_faster(runner, prompt, 0, seat)
            .expect("an empty resident prefix always resumes")
    }

    /// Resumes the state only, when a snapshot saves more time than keeping
    /// `resident` tokens. With an empty resident prefix, creates a state
    /// even on a cache miss. A positive resident prefix stays with the caller
    /// when the result is `None`.
    pub fn resume_on_if_faster<R: Runner>(
        &mut self,
        runner: &R,
        prompt: &[u32],
        resident: usize,
        seat: Option<&Seat<'_>>,
    ) -> Option<(R::State, usize)> {
        self.resume_draft(runner, prompt, resident, seat, DraftCache::Inline)
            .unwrap_or_else(|_| unreachable!("inline cache read"))
    }

    /// Checks the cache for a draft, optionally handing a disk hit back for
    /// the caller to load. A loaded hit is ranked again against the current
    /// resident prefix and any other memory hits.
    pub fn resume_draft<R: Runner>(
        &mut self,
        runner: &R,
        prompt: &[u32],
        resident: usize,
        seat: Option<&Seat<'_>>,
        cache: DraftCache,
    ) -> Result<Option<(R::State, usize)>, DraftRead> {
        assert!(!prompt.is_empty(), "empty prompt");
        let rate = runner.restore_rate();
        let selected = match cache {
            DraftCache::Inline => self.find(prompt, rate, resident, seat, false).0,
            DraftCache::Deferred => {
                let lookup = self.rank(prompt, rate, resident, false, true, None);
                if let Some(read) = lookup.disk {
                    return Err(read);
                }
                self.touch(lookup.memory)
            }
            DraftCache::Memory(prepared) => {
                let prepared = prepared.filter(|p| {
                    Arc::ptr_eq(&p.read.memory, &self.memory)
                        && p.read.model_addr == std::ptr::from_ref(self.model).addr()
                        && self
                            .disk
                            .as_ref()
                            .is_some_and(|d| Arc::ptr_eq(&p.read.disk, d))
                });
                if let Some(ready) = &prepared {
                    self.note_read(ready);
                }
                let lookup = self.rank(prompt, rate, resident, false, false, prepared);
                self.touch(lookup.memory)
            }
        };
        if resident > 0 && selected.is_none() {
            return Ok(None);
        }
        let (state, hit, _, _) = self.restore(runner, None, selected);
        Ok(Some((state, hit)))
    }

    /// The restored state, its length, the logits requested at `logits_at`
    /// when this hit reaches them, and seconds per token of its original run.
    fn restore<R: Runner>(
        &mut self,
        runner: &R,
        logits_at: Option<usize>,
        selected: Option<CacheHit>,
    ) -> (R::State, usize, Option<Vec<f32>>, f64) {
        let Some((saved, hit, rate)) = selected else {
            return (runner.restore(self.model.new_state()), 0, None, 0.0);
        };
        let wants_logits = logits_at == Some(hit);
        debug_assert!(!wants_logits || !saved.logits.is_empty());
        let saved = match Arc::try_unwrap(saved) {
            // A disk hit can serve this request even when it did not fit in
            // the memory cache. Its owned state can be cut back in place.
            Ok(Saved { mut state, logits }) => {
                let reached = self.model.truncate(&mut state, hit);
                debug_assert_eq!(reached, hit);
                let logits = wants_logits.then_some(logits);
                return (runner.restore(state), hit, logits, rate);
            }
            Err(shared) => shared,
        };

        let restore = Instant::now();
        let cached = &saved.state;
        let logits = wants_logits.then(|| saved.logits.clone());
        let shortened = hit < cached.len();
        let state = if !shortened && !cached.has_checkpoint() {
            runner.restore_ref(cached)
        } else {
            let state = self.model.copy_prefix(cached, hit);
            debug_assert_eq!(state.len(), hit);
            runner.restore(state)
        };
        let elapsed = restore.elapsed().as_secs_f64();
        let measured = elapsed / self.model.state_bytes(hit).max(1) as f64;
        let estimate = if shortened {
            &mut self.prefix_restore_rate
        } else {
            &mut self.restore_rate
        };
        *estimate = Some(average(*estimate, measured));
        (state, hit, logits, rate)
    }

    /// Whether keeping the state after the first `tokens` tokens of a
    /// prompt is expected to pay off: a later prompt that resumes from it
    /// must save more prefill time than restoring and saving it cost. Until
    /// a prefill has been timed, every state is worth keeping.
    pub fn worth_keeping<R: Runner>(&self, runner: &R, tokens: usize) -> bool {
        let bytes = self.model.state_bytes(tokens);
        let restore = self.restore_rate.unwrap_or_else(|| runner.restore_rate());
        tokens as f64 * self.rate >= 2.0 * bytes as f64 * restore
    }

    /// Keeps a copy of `state`, which `tokens` produced and whose next-token
    /// logits are `logits`, with its marks off the grid thinned out as
    /// [`replaced`] says. Entries it makes redundant are dropped, and the
    /// least recently used ones go once memory is over budget. An entry
    /// that exceeds the memory budget can still be written to disk. Disk
    /// writes run in the background, and an error means the writer could not
    /// accept the snapshot.
    pub fn insert(&mut self, tokens: &[u32], state: &State, logits: &[f32]) -> io::Result<()> {
        self.insert_owned(tokens.to_vec(), state.clone(), logits.to_vec())
    }

    /// Keeps an owned snapshot. See [`Warm::insert`] for mark selection,
    /// eviction, and disk writing.
    pub fn insert_owned(
        &mut self,
        tokens: Vec<u32>,
        mut state: State,
        logits: Vec<f32>,
    ) -> io::Result<()> {
        assert_eq!(tokens.len(), state.len(), "tokens do not match the state");
        assert_eq!(
            logits.len(),
            self.model.n_vocab(),
            "logits of another model"
        );
        let marks: Vec<usize> = state.marks().collect();
        state.marks.retain(|m| !replaced(&marks, m.pos, self.grid));
        let in_place = self
            .model
            .layers
            .iter()
            .all(|l| l.mixer.truncates_in_place(state.len()));
        let meta = Meta {
            tokens,
            marks: state.marks().collect(),
            in_place,
            rate: self.rate,
        };
        let entry = Entry::new(meta, state, logits);
        let saved = self.disk.as_ref().map_or(Ok(()), |d| {
            d.save(
                &entry.meta,
                &entry.saved,
                entry.expanded_bytes,
                self.grid,
                self.budget,
            )
        });

        self.keep(entry, true);
        saved
    }

    fn keep(&self, entry: Entry, drop_covered: bool) {
        keep_entry(&self.memory, self.budget, self.grid, entry, drop_covered);
    }

    fn note_read(&mut self, ready: &PreparedDraft) {
        if let Some(measured) = ready.measured_rate {
            self.load_rate = average(Some(self.load_rate), measured);
        }
    }

    /// Finds the hit expected to save the most time over the resident prefix
    /// and the longest matching prefix for placing a mark. A disk restore pays
    /// for reading and checking the requested state as well as restoring it.
    fn find(
        &mut self,
        prompt: &[u32],
        initial_rate: f64,
        resident: usize,
        seat: Option<&Seat<'_>>,
        need_logits: bool,
    ) -> (Option<CacheHit>, usize) {
        let lookup = self.rank(prompt, initial_rate, resident, need_logits, true, None);
        if let Some(read) = lookup.disk {
            let load = || read.load(self.model);
            let ready = match seat {
                Some(seat) => seat.away(load),
                None => load(),
            };
            if let Some(ready) = ready {
                self.note_read(&ready);
                let hit = (
                    ready.saved,
                    ready.read.hit,
                    ready.read.file.header.meta.rate,
                );
                return (Some(hit), lookup.common);
            }
        }
        (self.touch(lookup.memory), lookup.common)
    }

    fn rank(
        &self,
        prompt: &[u32],
        initial_rate: f64,
        resident: usize,
        need_logits: bool,
        allow_disk: bool,
        prepared: Option<PreparedDraft>,
    ) -> Lookup {
        let rate = self.rate;
        let align = self.align;
        let load_rate = self.load_rate;
        let prefix_rate = self.prefix_restore_rate.unwrap_or(initial_rate);
        // A measured prefix restore also pays for a host copy. Use it to
        // refine the starting estimate before timing a complete restore.
        let complete_rate = self
            .restore_rate
            .unwrap_or_else(|| prefix_rate.min(initial_rate));
        // An exact memory entry supplies a rate for this prompt. A sibling's
        // rate may have been measured only on its uncached suffix.
        let memory = self.memory();
        let exact_rate = memory
            .entries
            .iter()
            .find(|e| e.meta.tokens == prompt)
            .map(|e| if e.meta.rate > 0.0 { e.meta.rate } else { rate });
        let mut common = 0;
        let mut gain = |m: &Meta, has_logits: bool, file: Option<&Indexed>| {
            let (hit, prefix) = m.hit(prompt, align, has_logits, need_logits);
            common = common.max(prefix);
            if hit <= resident {
                return (0, 0.0);
            }
            let per_token = exact_rate.unwrap_or(if m.rate > 0.0 { m.rate } else { rate });
            // An untimed snapshot can start a cold prompt. A replacement
            // needs a prefill rate that justifies the transfer.
            let saved = if per_token > 0.0 {
                (hit - resident) as f64 * per_token
            } else if resident == 0 {
                f64::INFINITY
            } else {
                0.0
            };
            let restore_rate = if hit < m.tokens.len() {
                prefix_rate
            } else {
                complete_rate
            };
            let restore_cost = self.model.state_bytes(hit) as f64 * restore_rate;
            let load_cost = file.map_or(0.0, |disk| {
                disk.estimated_read_bytes(self.model, hit, self.budget) as f64 * load_rate
            });
            (hit, saved - load_cost - restore_cost)
        };
        let best = |gains: &mut dyn Iterator<Item = (usize, f64)>| {
            gains
                .enumerate()
                .filter(|&(_, (hit, gain))| hit > 0 && gain > 0.0)
                .max_by(|(_, (a_hit, a_gain)), (_, (b_hit, b_gain))| {
                    a_gain.total_cmp(b_gain).then_with(|| a_hit.cmp(b_hit))
                })
                .map(|(i, (hit, gain))| (i, hit, gain))
        };
        let mut in_memory = best(
            &mut memory
                .entries
                .iter()
                .map(|entry| gain(&entry.meta, !entry.saved.logits.is_empty(), None)),
        )
        .map(|(i, hit, gain)| {
            let entry = &memory.entries[i];
            (Arc::clone(&entry.saved), hit, entry.meta.rate, gain)
        });
        // A candidate owns its snapshot while another slot updates the cache.
        drop(memory);
        if let Some(ready) = prepared {
            let meta = &ready.read.file.header.meta;
            let (hit, gain) = gain(meta, !ready.saved.logits.is_empty(), None);
            if hit == ready.read.hit && gain > 0.0 && in_memory.as_ref().is_none_or(|m| gain > m.3)
            {
                in_memory = Some((ready.saved, hit, meta.rate, gain));
            }
        }
        let disk = self.disk.as_ref().filter(|_| allow_disk).and_then(|disk| {
            let files = disk.files();
            let (i, hit, _) = best(&mut files.iter().map(|f| gain(&f.header.meta, true, Some(f))))
                .filter(|&(_, _, disk_gain)| in_memory.as_ref().is_none_or(|m| disk_gain > m.3))?;
            Some(DraftRead {
                model_addr: std::ptr::from_ref(self.model).addr(),
                memory: Arc::clone(&self.memory),
                budget: self.budget,
                grid: self.grid,
                disk: Arc::clone(disk),
                file: Arc::clone(&files[i]),
                hit,
            })
        });
        Lookup {
            memory: in_memory.map(|(saved, hit, rate, _)| (saved, hit, rate)),
            disk,
            common,
        }
    }

    fn touch(&self, selected: Option<CacheHit>) -> Option<CacheHit> {
        if let Some((saved, _, _)) = &selected {
            let mut memory = self.memory();
            if let Some(i) = memory
                .entries
                .iter()
                .position(|e| Arc::ptr_eq(&e.saved, saved))
            {
                memory.clock += 1;
                memory.entries[i].used = memory.clock;
            }
        }
        selected
    }

    /// Runs `tokens` in batches that end on the grid, at length `branch`
    /// and at multiples of the alignment, up to `batches_per_call` of
    /// those at a time, marking the state on the grid and
    /// at `branch`, and returns the logits after the last token. Models whose
    /// caches cut back anywhere need no marks.
    fn run<R: Runner>(
        &self,
        runner: &R,
        state: &mut R::State,
        tokens: &[u32],
        branch: usize,
    ) -> Vec<f32> {
        let next = |len: usize, step: usize| len + step - len % step;
        let mut logits = Vec::new();
        let mut rest = tokens;
        while !rest.is_empty() {
            let len = runner.len(state);
            let mark = self.grid.map(|g| match next(len, g) {
                on_grid if branch > len => on_grid.min(branch),
                on_grid => on_grid,
            });
            let cut = match self.align {
                1 => usize::MAX,
                align => next(len, align) + (self.batches_per_call - 1) * align,
            };
            let stop = mark.unwrap_or(usize::MAX).min(cut);
            let (batch, tail) = rest.split_at((stop - len).min(rest.len()));
            if tail.is_empty() {
                logits = runner.forward(state, batch);
            } else {
                runner.advance_batch(state, batch);
            }
            if Some(runner.len(state)) == mark {
                runner.mark(state);
            }
            rest = tail;
        }
        logits
    }
}

fn keep_entry(
    cache: &Mutex<Memory>,
    budget: usize,
    grid: Option<usize>,
    mut entry: Entry,
    drop_covered: bool,
) {
    if budget == 0
        || (entry.expanded_bytes > budget && resident_bytes(std::slice::from_ref(&entry)) > budget)
    {
        return;
    }
    let mut memory = cache.lock().unwrap_or_else(|e| e.into_inner());
    if entry.saved.logits.is_empty()
        && memory.entries.iter().any(|existing| {
            existing.meta.covers(&entry.meta, None)
                || (existing.meta.tokens == entry.meta.tokens && !existing.saved.logits.is_empty())
        })
    {
        return;
    }
    memory.entries.retain(|e| {
        !(drop_covered || entry.meta.tokens == e.meta.tokens) || !entry.meta.covers(&e.meta, grid)
    });
    memory.clock += 1;
    entry.used = memory.clock;
    memory.entries.push(entry);
    // The expanded sizes give a quick upper bound before checking sharing.
    while memory
        .entries
        .iter()
        .map(|e| e.expanded_bytes)
        .sum::<usize>()
        > budget
        && resident_bytes(&memory.entries) > budget
    {
        let oldest = (0..memory.entries.len())
            .min_by_key(|&i| memory.entries[i].used)
            .expect("over budget with no entries");
        memory.entries.swap_remove(oldest);
    }
}

/// Mark spacing for `model`, a multiple of `base`: none if every layer cuts
/// back in place, otherwise wide enough that a mark costs about as much
/// memory as the attention cache of the tokens between two marks.
fn grid(model: &Model, base: usize) -> Option<usize> {
    let bytes = |pos: usize, marked: bool| -> usize {
        model
            .layers
            .iter()
            .filter(|l| l.mixer.needs_mark() == marked)
            .flat_map(|l| l.mixer.buffer_lens(pos))
            .sum()
    };
    let mark = bytes(usize::MAX, true);
    if mark == 0 {
        return None;
    }
    let per_token = bytes(1, false).max(1);
    Some(
        (mark / per_token)
            .next_multiple_of(base)
            .clamp(base, MAX_GRID),
    )
}

/// Whether mark `m` off the grid gives way to off-grid `marks` on both
/// sides of it before the next grid point. Keeping only the first and the
/// last between two grid points, usually where conversations part from a
/// shared prefix and where the previous request ended, holds off-grid marks
/// to twice as many as the grid has, so they never crowd out the grid marks
/// long prompts resume from.
fn replaced(marks: &[usize], m: usize, grid: Option<usize>) -> bool {
    let Some(g) = grid.filter(|&g| !m.is_multiple_of(g)) else {
        return false;
    };
    let near = || {
        marks
            .iter()
            .filter(|&&k| k / g == m / g && !k.is_multiple_of(g))
    };
    near().any(|&k| k < m) && near().any(|&k| k > m)
}

/// `measured` folded into the running average `old`.
fn average(old: Option<f64>, measured: f64) -> f64 {
    old.map_or(measured, |old| 0.5 * (old + measured))
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// Identifies the model file at `path` together with this build of the
/// code that runs it: its size, modification time and leading megabyte,
/// and the crate version. A new file or a new release starts a new cache.
pub fn model_id(path: impl AsRef<Path>) -> io::Result<u64> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    let modified = meta
        .modified()?
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default();
    let mut head = Vec::new();
    file.take(1 << 20).read_to_end(&mut head)?;
    let mut h = Hasher::default();
    h.word(meta.len());
    h.word(modified.as_nanos() as u64);
    h.bytes(&head);
    h.bytes(env!("CARGO_PKG_VERSION").as_bytes());
    Ok(h.finish())
}

/// `model_id` for states that `device`, such as "cuda", ran: devices round
/// differently, so each resumes only from states it produced itself.
pub fn device_id(model_id: u64, device: &str) -> u64 {
    let mut h = Hasher::default();
    h.word(model_id);
    h.bytes(device.as_bytes());
    h.finish()
}

/// `kinetic/warm` in the user's cache directory: `%LOCALAPPDATA%` on
/// Windows, `~/Library/Caches` on macOS, `$XDG_CACHE_HOME` or `~/.cache`
/// elsewhere.
pub fn default_dir() -> Option<PathBuf> {
    let var = |name| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let base = if cfg!(windows) {
        var("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        var("HOME").map(|h| h.join("Library").join("Caches"))
    } else {
        var("XDG_CACHE_HOME").or_else(|| var("HOME").map(|h| h.join(".cache")))
    }?;
    Some(base.join("kinetic").join("warm"))
}
