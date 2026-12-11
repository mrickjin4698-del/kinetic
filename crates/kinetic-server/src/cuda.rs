//! Generation on a CUDA GPU.

use std::cell::Cell;
use std::sync::Arc;
use std::time::Instant;

use kinetic_cuda::MAX_BATCH;
use kinetic_models::cuda::{
    CudaModel, CudaPrefixMark, CudaRunner, CudaState, Placement, PREFILL_GRID,
};
use kinetic_models::speculative::{Decoder, Ensemble, Policy};
use kinetic_models::warm::{DraftCache, DraftRead, PrefillProfile, Runner, Warm};
use kinetic_models::{LoadError, Model, Seat, State};

use crate::backend::{image_inputs_in, Backend, BackendProfile, Job, PromptImage, Timings};
use crate::cpu::CpuBackend;
use crate::drafter::{self, Source};
use crate::sequence::{self, DraftProgress, DraftRevision, Run, Sequence};
use crate::visual_prefix::{Plan, VisualPrefix};
use crate::ImageKey;

/// Runs a model on the first CUDA device with the guarantees of
/// [`CpuBackend`]: speculative decoding that changes no token, greedy or
/// seeded, reuse of the last sequence when a prompt extends it and, with a
/// [`Warm`] cache, warm starts that give exactly the output of a cold run.
/// Image prompts run on the device when all layers fit there. Backends made
/// with [`CudaBackend::slot`] share the device and its
/// weights, run requests at once and share passes over the weights.
pub struct CudaBackend<'a> {
    gpu: Arc<CudaModel<'a>>,
    model: &'a Model<'a>,
    decoder: Decoder<Ensemble<Source<CudaModel<'a>>>>,
    cached: Option<Sequence<CudaState>>,
    visual: Option<CudaVisualPrefix>,
    /// Fixed by model placement before its slots begin sharing the device.
    takes_images: bool,
    ahead: Option<DraftProgress>,
    /// Where the reply that ends `cached` starts to hold the sums of decode
    /// steps, while it does: a point on the grid that the state is exact
    /// up to, or comes back to; see [`CudaBackend::settle`].
    unsettled: Option<usize>,
    warm: Option<Warm<'a>>,
    cpu: CpuBackend<'a>,
    device: String,
    /// Most draft tokens per step when the device runs only this request.
    max_draft: usize,
}

struct CudaVisualPrefix {
    prefix: VisualPrefix,
    marks: Vec<CudaPrefixMark>,
}

/// A prompt's state to keep in the warm cache once the reply is out.
pub(crate) struct Keep {
    tokens: Vec<u32>,
    state: State,
    logits: Vec<f32>,
}

// SAFETY: `CudaModel` and the states made from it are not `Send` only
// because they share their context through `Rc`. Every one of those
// resources, and so every `Rc` to the context, belongs to this backend or
// to the slots made from it, which share the model itself through an
// `Arc`. A backend touches the device only in `generate`, and there only
// while it holds a seat of the model; seats let one thread at a time drive
// the device, ordered by the lock they take, so no two threads ever use
// those resources or their `Rc` counts at once. Each driver call makes the
// context current on the calling thread first.
unsafe impl Send for CudaBackend<'_> {}

/// Device memory a slot must leave free; every buffer is made up front, so
/// this only covers recorded passes and the driver.
const SLOT_RESERVE: usize = 256 << 20;
/// Resident image checkpoints per slot, above the model's device reserve.
const VISUAL_MARK_BYTES: usize = 128 << 20;

fn cuda_error(e: kinetic_cuda::Error) -> LoadError {
    LoadError(format!("CUDA: {e}"))
}

impl<'a> CudaBackend<'a> {
    /// Uploads `model` to the first CUDA device for sequences of up to
    /// `context` tokens, with the layers that do not fit on the CPU. Fails
    /// when no device is usable or when not even one layer and the caches
    /// of one sequence fit in its memory.
    pub fn new(model: &'a Model<'a>, context: usize) -> Result<Self, LoadError> {
        CudaBackend::with_placement(model, context, Placement::default())
    }

    /// [`CudaBackend::new`] within the limits of `placement`.
    pub fn with_placement(
        model: &'a Model<'a>,
        context: usize,
        placement: Placement,
    ) -> Result<Self, LoadError> {
        let ordinals = match placement.devices.as_slice() {
            [] => vec![0],
            d => d.to_vec(),
        };
        let names = ordinals
            .iter()
            .map(|&d| {
                kinetic_cuda::Device::get(d)
                    .and_then(|d| d.info())
                    .map(|i| i.name)
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(cuda_error)?;
        // slots on other threads share it, see the SAFETY note on Send
        #[allow(clippy::arc_with_non_send_sync)]
        let gpu = Arc::new(CudaModel::load_with(model, context, placement)?);
        let name = match gpu.device_split().as_slice() {
            [_] => names[0].clone(),
            split => names
                .iter()
                .zip(split)
                .map(|(name, n)| format!("{name} ({n} layers)"))
                .collect::<Vec<_>>()
                .join(" + "),
        };
        let device = match gpu.host_layers() {
            0 => name,
            host => format!(
                "{name}, {} of {} layers, the rest on the CPU",
                model.n_layers() - host,
                model.n_layers()
            ),
        };
        let state = gpu.new_state().map_err(cuda_error)?;
        // The drafter's cache comes out of the same memory; finding out here
        // keeps a full device from failing the first request instead.
        drop(gpu.new_mtp_state().map_err(cuda_error)?);
        let mut decoder = drafter::decoder(&*gpu);
        decoder.max_draft = gpu.verify_rows() - 1;
        Ok(CudaBackend {
            max_draft: decoder.max_draft,
            decoder,
            cached: Some(Sequence {
                state,
                tokens: Vec::new(),
            }),
            visual: None,
            takes_images: gpu.takes_images(),
            ahead: None,
            unsettled: None,
            warm: None,
            cpu: CpuBackend::new(model),
            model,
            device,
            gpu,
        })
    }

    /// [`CudaBackend::new`] that never drafts, so every token costs one
    /// forward pass, as benchmarks want.
    pub fn plain(model: &'a Model<'a>, context: usize) -> Result<Self, LoadError> {
        CudaBackend::new(model, context).map(Self::without_drafts)
    }

    /// Turns RAD-1 off, also for the slots made from this backend after.
    pub fn without_drafts(mut self) -> Self {
        self.decoder.max_draft = 0;
        CudaBackend {
            max_draft: 0,
            cpu: self.cpu.without_drafts(),
            ..self
        }
    }

    /// Starts every new sequence from the longest prefix `warm` holds, and
    /// keeps each new prompt's state there. `warm` must hold only states
    /// this device made; see [`kinetic_models::warm::device_id`]. Warm
    /// starts resume where a cold prefill cuts its batches, so they give
    /// exactly its output.
    pub fn with_warm(mut self, warm: Warm<'a>) -> Self {
        let batch = self.gpu.prefill_batch();
        let batches = self.prefill_call() / batch;
        self.warm = Some(warm.aligned(batch).batches_per_call(batches));
        self
    }

    /// Most prompt tokens to hand the model at once: several batches when
    /// it is split over GPUs, which overlap them, and one batch otherwise,
    /// so a model on one GPU cuts its prompts as it always has.
    fn prefill_call(&self) -> usize {
        match self.gpu.device_split().len() {
            1 => self.gpu.prefill_batch(),
            _ => self.gpu.prefill_call(),
        }
    }

    /// Another backend on the same device and weights, with a sequence and
    /// drafts of its own, so that requests on the two run at once. A Warm
    /// Start cache attached before making slots is shared by them. Fails
    /// when the device has no room for the slot's caches and
    /// [`SLOT_RESERVE`] more.
    pub fn slot(&self) -> Result<Self, LoadError> {
        let _seat = self.gpu.seat();
        let state = self.gpu.new_state().map_err(cuda_error)?;
        drop(self.gpu.new_mtp_state().map_err(cuda_error)?);
        let (free, _) = self.gpu.memory_info().map_err(cuda_error)?;
        if free < SLOT_RESERVE {
            return Err(LoadError(format!(
                "the GPU has no room for the caches of another sequence, {} MiB left",
                free >> 20
            )));
        }
        let mut decoder = drafter::decoder(&*self.gpu);
        decoder.max_draft = self.max_draft;
        Ok(CudaBackend {
            gpu: Arc::clone(&self.gpu),
            model: self.model,
            decoder,
            cached: Some(Sequence {
                state,
                tokens: Vec::new(),
            }),
            visual: None,
            takes_images: self.takes_images,
            warm: self.warm.clone(),
            cpu: match self.max_draft {
                0 => CpuBackend::new(self.model).without_drafts(),
                _ => CpuBackend::new(self.model),
            },
            device: self.device.clone(),
            max_draft: self.max_draft,
            ahead: None,
            unsettled: None,
        })
    }

    /// The name of the device the model runs on.
    pub fn device(&self) -> &str {
        &self.device
    }

    /// The cached sequence when `prompt` extends it, else that one cut back
    /// to where they part or a new one, run up to the end of `prompt` with
    /// the token after it chosen; the number of tokens reused; and the state
    /// to keep warm, if any.
    fn prefill(
        &mut self,
        prompt: &[u32],
        policy: &mut impl Policy<CudaModel<'a>>,
        mut profile: Option<&mut BackendProfile>,
        seat: &Seat<'_>,
    ) -> (Sequence<CudaState>, usize, Option<Keep>) {
        self.clear_visual();
        if let Some(p) = profile.as_deref_mut() {
            p.resident_prefix_tokens = Some(
                self.cached
                    .as_ref()
                    .map_or(0, |seq| sequence::common_prefix(&seq.tokens, prompt)),
            );
            p.resident_reusable_tokens = Some(self.reuses(prompt));
        }
        self.settle_for(prompt);
        if let Some(from) = self.unsettled.take() {
            self.cut(prompt, from);
        }
        self.rewind(prompt);
        self.cut(prompt, usize::MAX);
        // The batches a cold prefill runs before its last one.
        let batch = self.gpu.prefill_batch();
        let head = &prompt[..(prompt.len() - 1) / batch * batch];
        if let Some(p) = profile.as_deref_mut() {
            p.cache_source = Some("cold");
            p.cache_miss = Some(if self.warm.is_none() {
                "warm_disabled"
            } else if head.is_empty() {
                "below_warm_batch"
            } else {
                "no_usable_checkpoint"
            });
        }
        let mut old = self.cached.take();
        let resident = old
            .as_ref()
            .filter(|seq| seq.continues(prompt))
            .map_or(0, |seq| seq.tokens.len());
        let warmed = if let Some(warm) = self.warm.as_mut().filter(|_| resident < head.len()) {
            // The restored state takes the old sequence's buffers only
            // after the cache has found a faster starting point.
            let (spare, tokens) = old
                .take()
                .map_or((None, Vec::new()), |seq| (Some(seq.state), seq.tokens));
            let runner = CudaRunner {
                gpu: &self.gpu,
                model: self.model,
                spare: Cell::new(spare),
            };
            let mut warm_profile = PrefillProfile::default();
            let selected = warm.prefill_on_with_seat(
                &runner,
                head,
                resident,
                profile.as_ref().map(|_| &mut warm_profile),
                Some(seat),
            );
            if let Some(p) = selected {
                if let Some(profile) = profile.as_deref_mut() {
                    profile.warm_head_tokens = Some(head.len());
                    profile.warm_prefix_tokens = Some(warm_profile.common_prefix_tokens);
                    profile.warm_lookup_restore = Some(warm_profile.lookup_restore);
                    if p.hit > 0 {
                        profile.cache_source = Some("warm");
                        profile.cache_miss = None;
                    } else if warm_profile.common_prefix_tokens == 0 {
                        profile.cache_miss = Some("no_matching_warm_prefix");
                    }
                }
                let worth = p.hit < head.len() && warm.worth_keeping(&runner, head.len());
                let keep = worth.then(|| Keep {
                    tokens: head.to_vec(),
                    state: device(self.gpu.host_state(self.model, &p.state)),
                    logits: p.logits,
                });
                let seq = Sequence {
                    state: p.state,
                    tokens: head.to_vec(),
                };
                Some((seq, p.hit, keep))
            } else {
                old = runner
                    .spare
                    .into_inner()
                    .map(|state| Sequence { state, tokens });
                None
            }
        } else {
            None
        };
        let (mut seq, reused, keep) = match (warmed, old) {
            (Some(warmed), _) => {
                self.decoder.reset(&self.gpu);
                warmed
            }
            (None, Some(seq)) if seq.continues(prompt) => {
                let reused = seq.tokens.len();
                if let Some(p) = profile.filter(|_| reused > 0) {
                    p.cache_source = Some("resident");
                    p.cache_miss = None;
                }
                (seq, reused, None)
            }
            (None, old) => {
                self.decoder.reset(&self.gpu);
                let seq = Sequence {
                    state: self.empty_state(old.map(|s| s.state)),
                    tokens: Vec::new(),
                };
                (seq, 0, None)
            }
        };
        self.extend(&mut seq, prompt, policy);
        (seq, reused, keep)
    }

    /// Runs the tokens of `prompt` after `seq`, which ends on the grid, as a
    /// cold run cuts them, and chooses the token after them; a mark where
    /// the last batch starts lets [`CudaBackend::settle`] run the reply again.
    fn extend(
        &mut self,
        seq: &mut Sequence<CudaState>,
        prompt: &[u32],
        policy: &mut impl Policy<CudaModel<'a>>,
    ) {
        let start = seq.tokens.len();
        let rest = prompt.len() - start;
        // a cold run cuts off its last tokens past the grid only when too
        // few for a batch of their own; see `PREFILL_GRID`
        let step = match rest % PREFILL_GRID {
            0 => self.gpu.prefill_batch(),
            _ => PREFILL_GRID,
        };
        let last = start + (rest - 1) / step * step;
        let call = self.prefill_call();
        for batch in prompt[start..last].chunks(call) {
            self.decoder.feed(&*self.gpu, &mut seq.state, batch);
        }
        seq.tokens.extend_from_slice(&prompt[start..last]);
        seq.state.forget_marks();
        if last > 0 {
            self.runner(None).mark(&mut seq.state);
        }
        sequence::extend(
            &*self.gpu,
            &mut self.decoder,
            policy,
            seq,
            prompt,
            self.gpu.prefill_batch(),
        );
    }

    /// Runs the reply in `seq` again as a cold prompt runs it, from `from`,
    /// the mark [`CudaBackend::extend`] left or a point an earlier call got
    /// to, up to the last point on the grid, so that a longer prompt
    /// continues it exactly: decode steps sum unlike prompt batches. With
    /// `most`, runs only up to that many tokens further, and returns where
    /// the reply is settled from on, if not yet to its end. Results do not
    /// depend on where the grid cuts the reply.
    fn settle(
        &mut self,
        seq: &mut Sequence<CudaState>,
        from: usize,
        most: Option<usize>,
    ) -> Option<usize> {
        let Sequence { state, tokens } = seq;
        // only a state past `from` has the reply's decode steps to undo
        let from = device(self.gpu.truncate(self.model, state, from));
        let end = settled_end(from, tokens.len());
        let to = most.map_or(end, |most| end.min(from + most));
        self.decoder.reset(&*self.gpu);
        let call = self.prefill_call();
        for batch in tokens[from..to].chunks(call) {
            self.decoder.feed(&*self.gpu, state, batch);
        }
        if to < end {
            return Some(to);
        }
        tokens.truncate(end);
        None
    }

    /// The tokens of the cached sequence that a request may continue: once
    /// its reply is settled, those up to the last point on the grid.
    fn settled_tokens(&self) -> &[u32] {
        let Some(seq) = &self.cached else {
            return &[];
        };
        match self.unsettled {
            Some(from) => &seq.tokens[..settled_end(from, seq.tokens.len())],
            None => &seq.tokens,
        }
    }

    /// Settles the reply that ends the cached sequence, if it is not yet,
    /// when `prompt` continues the sequence: the reply runs again only
    /// before a request that goes on from it, not before the response ends.
    /// A sequence that `prompt` leaves is cut back to before its reply,
    /// which could not be continued exactly; one `prompt` stops short in
    /// waits for the next.
    fn settle_for(&mut self, prompt: &[u32]) {
        let Some(from) = self.unsettled else {
            return;
        };
        let settled = self.settled_tokens();
        let goes_on = prompt.starts_with(settled);
        if !goes_on && settled.starts_with(prompt) {
            return;
        }
        self.unsettled = None;
        if !goes_on {
            self.cut(prompt, from);
            return;
        }
        let mut seq = self.cached.take().expect("an unsettled sequence");
        self.settle(&mut seq, from, None);
        self.cached = Some(seq);
    }

    /// The length the cached sequence `seq` cuts back to for `prompt`, which
    /// leaves it: its latest mark on the grid at or before both where the
    /// two part and `most`, from which `prompt` runs exactly as it runs
    /// cold; zero when there is none.
    fn cut_point(&self, seq: &Sequence<CudaState>, prompt: &[u32], most: usize) -> usize {
        let common = sequence::common_prefix(&seq.tokens, prompt);
        let len = common.min(prompt.len() - 1).min(most) / PREFILL_GRID * PREFILL_GRID;
        let to = self.gpu.reach(self.model, &seq.state, len);
        match to.is_multiple_of(PREFILL_GRID) {
            true => to,
            false => 0,
        }
    }

    /// Cuts the cached sequence back to [`CudaBackend::cut_point`] when
    /// `prompt` leaves it.
    fn cut(&mut self, prompt: &[u32], most: usize) {
        let Some(seq) = self.cached.as_ref().filter(|s| !s.continues(prompt)) else {
            return;
        };
        let to = self.cut_point(seq, prompt, most);
        let seq = self.cached.as_mut().expect("a cached sequence");
        device(self.gpu.truncate(self.model, &mut seq.state, to));
        seq.tokens.truncate(to);
        self.decoder.reset(&*self.gpu);
    }

    fn clear_visual(&mut self) {
        if self.visual.take().is_some() {
            if let Some(seq) = self.cached.as_mut() {
                device(self.gpu.reset_state(&mut seq.state));
                seq.tokens.clear();
            }
            self.decoder.reset(&*self.gpu);
        }
    }

    /// Prefills a text and image sequence from a matched image boundary.
    fn prefill_images(
        &mut self,
        prompt: &[u32],
        images: &[PromptImage],
        keys: &[ImageKey],
        policy: &mut impl Policy<CudaModel<'a>>,
        profile: Option<&mut BackendProfile>,
    ) -> (Sequence<CudaState>, usize) {
        self.decoder.reset(&*self.gpu);
        self.ahead = None;
        self.unsettled = None;
        let visual = self.visual.take().filter(|_| !keys.is_empty());
        let plan = visual
            .as_ref()
            .zip(self.cached.as_ref())
            .map_or_else(Plan::default, |(visual, seq)| {
                visual.prefix.plan(&seq.tokens, prompt, keys)
            });
        let mut marks = visual.map_or_else(Vec::new, |visual| visual.marks);
        let old = self.cached.take().map(|s| s.state);
        let mut state = match old {
            Some(mut state) if plan.reuse > 0 => {
                if let Some(mark) = marks.iter().find(|mark| mark.position() == plan.reuse) {
                    device(self.gpu.restore_prefix_mark(&mut state, mark));
                } else {
                    let at = device(self.gpu.truncate(self.model, &mut state, plan.reuse));
                    assert_eq!(at, plan.reuse);
                }
                state
            }
            old => {
                marks.clear();
                self.empty_state(old)
            }
        };
        state.retain_marks(&plan.checkpoints);
        marks.retain(|mark| {
            mark.position() <= plan.reuse && plan.checkpoints.contains(&mark.position())
        });
        let mut bytes = marks.iter().map(CudaPrefixMark::size_bytes).sum();
        let last = prompt.len() - 1;
        {
            let runner = self.runner(None);
            for (range, save) in plan.suffix(last) {
                device(
                    self.gpu
                        .run_inputs(&mut state, &image_inputs_in(prompt, images, range)),
                );
                if save {
                    let limit = VISUAL_MARK_BYTES.saturating_sub(bytes);
                    if let Some(mark) = device(self.gpu.try_mark_prefix(&state, limit)) {
                        bytes += mark.size_bytes();
                        marks.push(mark);
                    } else {
                        runner.mark(&mut state);
                    }
                }
            }
        }
        self.decoder
            .prefill(&*self.gpu, policy, &mut state, prompt, last);
        plan.report(profile);
        self.visual = (!keys.is_empty()).then(|| CudaVisualPrefix {
            prefix: VisualPrefix::new(keys, plan.checkpoints),
            marks,
        });
        (
            Sequence {
                state,
                tokens: prompt.to_vec(),
            },
            plan.reuse,
        )
    }

    /// An empty state, in the buffers of `old` when there is one.
    fn empty_state(&self, old: Option<CudaState>) -> CudaState {
        match old {
            Some(mut state) => {
                device(self.gpu.reset_state(&mut state));
                state
            }
            None => device(self.gpu.new_state()),
        }
    }

    fn runner(&self, spare: Option<CudaState>) -> CudaRunner<'_, 'a> {
        CudaRunner {
            gpu: &self.gpu,
            model: self.model,
            spare: Cell::new(spare),
        }
    }

    /// Cuts the cached sequence back to where a request for `prompt` would
    /// continue it from, once it ran ahead along text `prompt` leaves.
    fn rewind(&mut self, prompt: &[u32]) -> bool {
        let (Some(ahead), Some(seq)) = (self.ahead, self.cached.as_mut()) else {
            return false;
        };
        if seq.continues(prompt) {
            return false;
        }
        let Some(to) = sequence::rewind_to(&seq.tokens, ahead.base, prompt, PREFILL_GRID) else {
            return false;
        };
        // marks sit only at batch edges after `base`
        let reached = device(self.gpu.truncate(self.model, &mut seq.state, to));
        seq.tokens.truncate(reached);
        self.decoder.reset(&self.gpu);
        true
    }

    /// Starts a draft from the current sequence or a faster cached prefix.
    fn start_draft(
        &mut self,
        prompt: &[u32],
        follows: bool,
        seat: &Seat<'_>,
        cache: DraftCache,
    ) -> Result<bool, DraftRead> {
        let head = &prompt[..sequence::ahead_end(0, prompt.len(), self.gpu.prefill_batch())];
        if !follows && head.is_empty() {
            return Ok(false);
        }
        let resident = self.cached.as_ref().map_or(0, |seq| {
            if follows || seq.continues(prompt) {
                seq.tokens.len()
            } else {
                self.cut_point(seq, prompt, usize::MAX)
            }
        });
        if let Some(warm) = self.warm.as_mut().filter(|_| resident < head.len()) {
            let (spare, tokens) = self
                .cached
                .take()
                .map_or((None, Vec::new()), |seq| (Some(seq.state), seq.tokens));
            let runner = CudaRunner {
                gpu: &self.gpu,
                model: self.model,
                spare: Cell::new(spare),
            };
            match warm.resume_draft(&runner, head, resident, Some(seat), cache) {
                Ok(Some((state, hit))) => {
                    self.decoder.reset(&self.gpu);
                    self.ahead = None;
                    self.cached = Some(Sequence {
                        state,
                        tokens: head[..hit].to_vec(),
                    });
                    return Ok(true);
                }
                pending => {
                    self.cached = runner
                        .spare
                        .into_inner()
                        .map(|state| Sequence { state, tokens });
                    pending?;
                }
            }
        }
        if !follows {
            self.cut(prompt, usize::MAX);
            self.ahead = None;
        }
        if self.cached.is_none() {
            self.decoder.reset(&self.gpu);
            self.cached = Some(Sequence {
                state: self.empty_state(None),
                tokens: Vec::new(),
            });
        }
        Ok(true)
    }

    fn ahead_of(
        &mut self,
        prompt: &[u32],
        revision: DraftRevision,
        cache: DraftCache,
    ) -> Result<usize, DraftRead> {
        let gpu = Arc::clone(&self.gpu);
        let seat = gpu.seat();
        self.clear_visual();
        self.settle_for(prompt);
        let rewound = self.rewind(prompt);
        let fresh = self.warm.is_some();
        let cached = self.cached.as_ref();
        let follows = cached
            .is_some_and(|s| prompt.starts_with(&s.tokens) && !(s.tokens.is_empty() && fresh));
        // a stale draft the sequence already covers must not throw it away
        let covers = cached.is_some_and(|s| s.tokens.starts_with(prompt));
        if !follows && covers {
            return Ok(prompt.len());
        }
        let check_cache = !follows
            || rewound
            || self.ahead.is_none_or(|a| a.revision != revision)
            || matches!(&cache, DraftCache::Memory(Some(_)));
        if check_cache && !self.start_draft(prompt, follows, &seat, cache)? {
            return Ok(0);
        }
        let grid = self.warm.as_ref().and_then(Warm::grid);
        let mut seq = self.cached.take().expect("a cached sequence");
        let base = match self.ahead {
            Some(ahead) => ahead.base,
            None => {
                // a mark here lets edits cut back to where the request
                // would have started
                seq.state.forget_marks();
                if !seq.tokens.is_empty() {
                    self.runner(None).mark(&mut seq.state);
                }
                seq.tokens.len()
            }
        };
        self.ahead = Some(DraftProgress { base, revision });
        let ran = sequence::feed_ahead(
            &*self.gpu,
            &mut self.decoder,
            &mut seq,
            base,
            prompt,
            self.gpu.prefill_batch(),
            PREFILL_GRID,
        );
        if ran && grid.is_some_and(|g| (seq.tokens.len() - base).is_multiple_of(g)) {
            self.runner(None).mark(&mut seq.state);
        }
        let len = seq.tokens.len();
        self.cached = Some(seq);
        Ok(len)
    }
}

/// The most tokens of a reply [`Backend::settle_some`] runs again at once,
/// which a request that comes meanwhile waits for.
const SETTLE_PIECE: usize = 2 * PREFILL_GRID;

/// Where settling a reply that a sequence of `len` tokens ends, from `mark`
/// on, leaves the sequence: at the last point on the grid.
fn settled_end(mark: usize, len: usize) -> usize {
    mark + (len - mark) / PREFILL_GRID * PREFILL_GRID
}

fn device<T>(r: kinetic_cuda::Result<T>) -> T {
    r.unwrap_or_else(|e| panic!("CUDA: {e}"))
}

impl<'a> Run<CudaModel<'a>> for CudaBackend<'a> {
    type Output = Timings;

    fn run<P: Policy<CudaModel<'a>>>(
        &mut self,
        prompt: &[u32],
        job: &Job,
        images: &[ImageKey],
        policy: &mut P,
        emit: &mut dyn FnMut(&[u32]) -> bool,
        mut profile: Option<&mut BackendProfile>,
    ) -> Self::Output {
        let gpu = Arc::clone(&self.gpu);
        let queued = profile.as_ref().map(|_| Instant::now());
        let seat = gpu.seat();
        if let Some((p, queued)) = profile.as_deref_mut().zip(queued) {
            p.device_wait = Some(queued.elapsed());
        }
        // drafts shrink so every seat's rows fit one shared GEMV
        let rows = match gpu.seats() {
            1 => gpu.verify_rows(),
            seats => MAX_BATCH / seats,
        };
        self.decoder.max_draft = self.max_draft.min(rows.saturating_sub(1));

        let start = Instant::now();
        let visual_prompt = !images.is_empty() || !job.images.is_empty();
        let (mut seq, cached_tokens, keep) = if !visual_prompt {
            self.prefill(prompt, policy, profile, &seat)
        } else {
            let (seq, reused) = self.prefill_images(prompt, job.images, images, policy, profile);
            (seq, reused, None)
        };
        let prefill = start.elapsed();

        let start = Instant::now();
        let generated =
            sequence::decode(&*gpu, &mut self.decoder, policy, &mut seq, job, &mut |t| {
                seat.away(|| emit(t))
            });
        let decode = start.elapsed();
        self.cached = (!visual_prompt || self.visual.is_some()).then_some(seq);
        // settled when a request goes on from it, which spares the others,
        // or while the backend is idle
        let mark = (prompt.len() - 1) / PREFILL_GRID * PREFILL_GRID;
        self.unsettled = (!visual_prompt).then_some(mark);
        self.ahead = None;
        // Queuing a host snapshot can wait for the disk writer.
        drop(seat);
        if let (Some(warm), Some(k)) = (self.warm.as_mut(), keep) {
            let _ = warm.insert_owned(k.tokens, k.state, k.logits);
        }
        Timings {
            prompt_tokens: prompt.len(),
            cached_tokens,
            prefill,
            generated,
            decode,
        }
    }
}

impl CudaBackend<'_> {
    fn generate_inner(
        &mut self,
        prompt: &[u32],
        job: &Job,
        images: &[ImageKey],
        emit: &mut dyn FnMut(&[u32]) -> bool,
        profile: Option<&mut BackendProfile>,
    ) -> Timings {
        if !job.images.is_empty() && !self.takes_images {
            if let Some(profile) = profile {
                profile.cache_source = Some("uncached");
                profile.cache_miss = Some("image_prompt");
            }
            return self.cpu.generate(prompt, job, emit);
        }
        sequence::generate(self, prompt, job, images, emit, profile)
    }
}

impl Backend for CudaBackend<'_> {
    fn generate(
        &mut self,
        prompt: &[u32],
        job: &Job,
        emit: &mut dyn FnMut(&[u32]) -> bool,
    ) -> Timings {
        self.generate_inner(prompt, job, &[], emit, None)
    }

    fn generate_profiled(
        &mut self,
        prompt: &[u32],
        job: &Job,
        emit: &mut dyn FnMut(&[u32]) -> bool,
        profile: &mut BackendProfile,
    ) -> Timings {
        self.generate_inner(prompt, job, &[], emit, Some(profile))
    }

    fn generate_prepared(
        &mut self,
        prompt: &[u32],
        job: &Job,
        images: &[ImageKey],
        emit: &mut dyn FnMut(&[u32]) -> bool,
        profile: Option<&mut BackendProfile>,
    ) -> Timings {
        self.generate_inner(prompt, job, images, emit, profile)
    }

    fn logits(&mut self, tokens: &[u32], all_rows: bool) -> Result<Vec<f32>, String> {
        let gpu = Arc::clone(&self.gpu);
        let _seat = gpu.seat();
        let mut state = gpu.new_state().map_err(|e| format!("CUDA: {e}"))?;
        gpu.run(&mut state, tokens, all_rows)
            .map(|f| f.logits)
            .map_err(|e| format!("CUDA: {e}"))
    }

    fn reuses(&self, prompt: &[u32]) -> usize {
        if self.visual.is_some() {
            return 0;
        }
        let tokens = self.settled_tokens();
        if prompt.len() > tokens.len() && prompt.starts_with(tokens) {
            return tokens.len();
        }
        let most = self.unsettled.unwrap_or(usize::MAX);
        self.cached
            .as_ref()
            .map_or(0, |seq| self.cut_point(seq, prompt, most))
    }

    fn reuses_image_prefix(&self, prompt: &[u32], images: &[ImageKey]) -> usize {
        if !self.takes_images {
            return 0;
        }
        self.visual
            .as_ref()
            .zip(self.cached.as_ref())
            .map_or(0, |(visual, seq)| {
                visual.prefix.reuses(&seq.tokens, prompt, images)
            })
    }

    fn run_ahead(&mut self, prompt: &[u32]) -> usize {
        self.ahead_of(
            prompt,
            DraftRevision::Length(prompt.len()),
            DraftCache::Inline,
        )
        .unwrap_or_else(|_| unreachable!("inline draft cache read"))
    }

    fn run_ahead_for(&mut self, prompt: &[u32], revision: u64) -> usize {
        self.run_draft_step(prompt, revision, DraftCache::Inline)
            .unwrap_or_else(|_| unreachable!("inline draft cache read"))
    }

    fn run_draft_step(
        &mut self,
        prompt: &[u32],
        revision: u64,
        cache: DraftCache,
    ) -> Result<usize, DraftRead> {
        self.ahead_of(prompt, DraftRevision::Request(revision), cache)
    }

    fn unsettled(&self) -> bool {
        self.unsettled.is_some()
    }

    fn settle_some(&mut self) {
        let Some(from) = self.unsettled.take() else {
            return;
        };
        let mut seq = self.cached.take().expect("an unsettled sequence");
        let gpu = Arc::clone(&self.gpu);
        let _seat = gpu.seat();
        self.unsettled = self.settle(&mut seq, from, Some(SETTLE_PIECE));
        self.cached = Some(seq);
    }
}
