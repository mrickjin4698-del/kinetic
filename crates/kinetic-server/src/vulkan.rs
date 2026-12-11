//! Generation on a Vulkan GPU.

use std::cell::Cell;
use std::time::Instant;

use kinetic_models::speculative::{Decoder, Ensemble, Policy};
use kinetic_models::vulkan::{VulkanModel, VulkanRunner, VulkanState};
use kinetic_models::warm::{DraftCache, DraftRead, Runner, Warm};
use kinetic_models::{LoadError, Model, State};

use crate::backend::{image_inputs_in, Backend, BackendProfile, Job, PromptImage, Timings};
use crate::drafter::{self, Source};
use crate::sequence::{self, DraftProgress, DraftRevision, Run, Sequence, PREFILL_CHUNK};
use crate::visual_prefix::{Plan, VisualPrefix};
use crate::ImageKey;

/// Runs a model on a Vulkan GPU (AMD, Intel or NVIDIA) with the guarantees
/// of [`crate::CpuBackend`]: speculative decoding that changes no token, greedy or
/// seeded, reuse of the last sequence when a prompt extends it and, with a
/// [`Warm`] cache, warm starts that give exactly the output of a cold run.
/// With prompt passes on the matrix units, a continuation keeps the saved
/// prompt and runs the reply as prompt, as in a cold run.
/// Image embeddings enter the same device prompt path as text embeddings.
pub struct VulkanBackend<'a> {
    gpu: VulkanModel<'a>,
    model: &'a Model<'a>,
    decoder: Decoder<Ensemble<Source<VulkanModel<'a>>>>,
    cached: Option<Sequence<VulkanState>>,
    visual: Option<VisualPrefix>,
    ahead: Option<DraftProgress>,
    /// Spacing for host marks that let edited drafts reuse recurrent state.
    draft_grid: Option<usize>,
    /// Where `cached` starts holding matrix-incompatible decode steps.
    reply_start: Option<usize>,
    warm: Option<Warm<'a>>,
    device: String,
    /// Whether the matrix path was asked for but left off for memory.
    matrix_dropped: bool,
}

/// A prompt's state to keep in the warm cache once the reply is out.
struct Keep {
    tokens: Vec<u32>,
    state: State,
    logits: Vec<f32>,
}

// SAFETY: `VulkanModel` and the states made from it are not `Send` only
// because they share their device through `Rc`. Every one of those
// resources, and so every `Rc` to the device, is owned by this backend and
// never handed out, so they all move between threads together; `Backend`
// takes `&mut self`, so one thread drives the device at a time.
unsafe impl Send for VulkanBackend<'_> {}

fn vulkan_error(e: kinetic_vulkan::Error) -> LoadError {
    LoadError(format!("Vulkan: {e}"))
}

impl<'a> VulkanBackend<'a> {
    /// Uploads `model` to the first Vulkan device that can run it, for
    /// sequences of up to `context` tokens, with prompt passes on its matrix
    /// units if `matrix` and it has them; see [`VulkanModel::matrix`].
    /// Their states take more memory: where it runs short, or a buffer is
    /// larger than the device allows, the model runs without them; see [`VulkanBackend::matrix_dropped`]. Fails when no
    /// device is usable or the model needs something the Vulkan kernels
    /// lack.
    pub fn new(model: &'a Model<'a>, context: usize, matrix: bool) -> Result<Self, LoadError> {
        let mut gpu = VulkanModel::load(model, context, matrix)?;
        if let Some(line) = gpu.host_weights() {
            eprintln!("kinetic: {line}");
        }
        // the drafter's cache shares the memory, so a full device fails here
        // and not on the first request
        let states = |gpu: &VulkanModel| -> kinetic_vulkan::Result<VulkanState> {
            let state = gpu.new_state()?;
            drop(gpu.new_mtp_state()?);
            Ok(state)
        };
        let (state, matrix_dropped) = match states(&gpu) {
            Ok(state) => (state, false),
            Err(e) if e.does_not_fit() && gpu.matrix() => {
                gpu.without_matrix();
                (states(&gpu).map_err(vulkan_error)?, true)
            }
            Err(e) => return Err(vulkan_error(e)),
        };
        eprintln!("kinetic: {}", gpu.memory_line(&state));
        Ok(VulkanBackend {
            decoder: drafter::decoder(&gpu),
            cached: Some(Sequence {
                state,
                tokens: Vec::new(),
            }),
            visual: None,
            ahead: None,
            draft_grid: Warm::new(model, 0, 0).aligned(PREFILL_CHUNK).grid(),
            reply_start: None,
            warm: None,
            // receipts class devices by this name, so it says which path
            // gives the prompt's bits
            device: match gpu.matrix() {
                true => format!(
                    "{} ({}, cooperative matrices)",
                    gpu.device_name(),
                    kinetic_vulkan::API
                ),
                false => format!("{} ({})", gpu.device_name(), kinetic_vulkan::API),
            },
            matrix_dropped,
            model,
            gpu,
        })
    }

    /// [`VulkanBackend::new`] that never drafts, so every token costs one
    /// forward pass, as benchmarks want.
    pub fn plain(model: &'a Model<'a>, context: usize, matrix: bool) -> Result<Self, LoadError> {
        VulkanBackend::new(model, context, matrix).map(Self::without_drafts)
    }

    /// Whether prompt passes run on the device's matrix units; see
    /// [`VulkanModel::matrix`].
    pub fn matrix(&self) -> bool {
        self.gpu.matrix()
    }

    /// Whether prompt passes on the matrix units were asked for and the
    /// device has them, but their states did not fit in its memory or its
    /// buffer limit, so the model runs without them.
    pub fn matrix_dropped(&self) -> bool {
        self.matrix_dropped
    }

    /// The kernel path that decides the bits, for keying warm states:
    /// `vulkan`, or `vulkan-coopmat` and the device's name where prompt
    /// passes run on the matrix units, whose sums may differ between
    /// GPUs.
    pub fn class(&self) -> String {
        match self.gpu.matrix() {
            // a driver update can change how the matrix products sum
            true => format!(
                "vulkan-coopmat {} {}",
                self.gpu.device_name(),
                self.gpu.driver()
            ),
            false => "vulkan".into(),
        }
    }

    /// Turns RAD-1 off: every token costs one forward pass.
    pub fn without_drafts(mut self) -> Self {
        self.decoder.max_draft = 0;
        self.decoder.drafter = Ensemble::new(Vec::new());
        self
    }

    /// Starts every new sequence from the longest prefix `warm` holds, and
    /// keeps each new prompt's state there. `warm` must hold only states
    /// this device made; see [`kinetic_models::warm::device_id`].
    pub fn with_warm(mut self, warm: Warm<'a>) -> Self {
        let batches = self.prefill_chunk() / PREFILL_CHUNK;
        let warm = warm.aligned(PREFILL_CHUNK).batches_per_call(batches);
        self.draft_grid = warm.grid();
        self.warm = Some(warm);
        self
    }

    /// The name of the device the model runs on, marked as run through
    /// Vulkan.
    pub fn device(&self) -> &str {
        &self.device
    }

    fn prefill_chunk(&self) -> usize {
        self.gpu.prefill_batch().max(PREFILL_CHUNK)
    }

    fn empty_state(&self, old: Option<VulkanState>) -> VulkanState {
        match old {
            Some(mut state) => {
                device(self.gpu.reset(&mut state));
                state
            }
            None => device(self.gpu.new_state()),
        }
    }

    fn exact_prefix(&self, prompt: &[u32]) -> Option<usize> {
        let seq = self.cached.as_ref()?;
        (self.reply_start.is_none() && prompt.starts_with(&seq.tokens)).then_some(seq.tokens.len())
    }

    /// The prompt kept before a reply, when the next request continues it.
    fn reply_prefix(&self, prompt: &[u32]) -> Option<usize> {
        let start = self.reply_start?;
        let seq = self.cached.as_ref()?;
        // The template may render the end of the previous prompt
        // differently once it includes that prompt's reply.
        let common = sequence::common_prefix(&seq.tokens[..start], prompt);
        let to = common.min(prompt.len().saturating_sub(1));
        let reached = self.gpu.reach(self.model, &seq.state, to);
        (reached > 0).then_some(reached)
    }

    fn rewind_reply(&mut self, prompt: &[u32]) -> bool {
        let Some(to) = self.reply_prefix(prompt) else {
            return false;
        };
        let seq = self.cached.as_mut().expect("a sequence with a reply");
        let reached = device(self.gpu.truncate(self.model, &mut seq.state, to));
        debug_assert_eq!(reached, to);
        seq.tokens.truncate(reached);
        self.reply_start = None;
        self.decoder.reset(&self.gpu);
        true
    }

    /// Where an edited draft can return to for these tokens.
    fn draft_cut(&self, prompt: &[u32]) -> Option<usize> {
        let ahead = self.ahead?;
        let seq = self.cached.as_ref()?;
        let len = sequence::rewind_to(&seq.tokens, ahead.base, prompt, PREFILL_CHUNK)?;
        let to = self.gpu.reach(self.model, &seq.state, len);
        (to >= ahead.base && to < seq.tokens.len()).then_some(to)
    }

    fn rewind_draft(&mut self, prompt: &[u32]) -> bool {
        if self
            .exact_prefix(prompt)
            .is_some_and(|len| len < prompt.len())
        {
            return false;
        }
        let Some(to) = self.draft_cut(prompt) else {
            return false;
        };
        let seq = self.cached.as_mut().expect("a drafted sequence");
        let reached = device(self.gpu.truncate(self.model, &mut seq.state, to));
        seq.tokens.truncate(reached);
        self.decoder.reset(&self.gpu);
        true
    }

    /// Starts a draft from a resident or Warm Start prefix.
    fn start_draft(&mut self, prompt: &[u32], cache: DraftCache) -> Result<bool, DraftRead> {
        let head = &prompt[..sequence::ahead_end(0, prompt.len(), PREFILL_CHUNK)];
        let prefix = self.exact_prefix(prompt);
        if prefix.is_none() && head.is_empty() {
            return Ok(false);
        }
        let resident = prefix.unwrap_or(0);
        let restored = if let Some(warm) = self.warm.as_mut().filter(|_| resident < head.len()) {
            let (spare, tokens) = self
                .cached
                .take()
                .map_or((None, Vec::new()), |seq| (Some(seq.state), seq.tokens));
            let runner = VulkanRunner {
                gpu: &self.gpu,
                model: self.model,
                spare: Cell::new(spare),
            };
            match warm.resume_draft(&runner, head, resident, None, cache) {
                Ok(Some((state, hit))) => Some(Sequence {
                    state,
                    tokens: head[..hit].to_vec(),
                }),
                pending => {
                    self.cached = runner
                        .spare
                        .into_inner()
                        .map(|state| Sequence { state, tokens });
                    pending?;
                    None
                }
            }
        } else {
            None
        };
        if let Some(seq) = restored.or_else(|| {
            prefix.is_none().then(|| {
                let old = self.cached.take().map(|seq| seq.state);
                Sequence {
                    state: self.empty_state(old),
                    tokens: Vec::new(),
                }
            })
        }) {
            self.cached = Some(seq);
            self.decoder.reset(&self.gpu);
            self.ahead = None;
            self.reply_start = None;
        }
        Ok(true)
    }

    fn ahead_of(
        &mut self,
        prompt: &[u32],
        revision: DraftRevision,
        cache: DraftCache,
    ) -> Result<usize, DraftRead> {
        self.clear_visual();
        let rewound = self.rewind_draft(prompt) || self.rewind_reply(prompt);
        let check_cache = rewound
            || self.exact_prefix(prompt).is_none()
            || self.ahead.is_none_or(|ahead| ahead.revision != revision)
            || matches!(&cache, DraftCache::Memory(Some(_)));
        if check_cache && !self.start_draft(prompt, cache)? {
            return Ok(0);
        }
        let chunk = self.prefill_chunk();
        let seq = self.cached.as_mut().expect("a cached sequence");
        let start = seq.tokens.len();
        let base = self.ahead.map_or(start, |ahead| ahead.base);
        if start >= sequence::ahead_end(base, prompt.len(), PREFILL_CHUNK) {
            return Ok(start);
        }
        let runner = VulkanRunner {
            gpu: &self.gpu,
            model: self.model,
            spare: Cell::new(None),
        };
        if self.ahead.is_none() {
            seq.state.forget_marks();
            if base > 0 && self.draft_grid.is_some() {
                runner.mark(&mut seq.state);
            }
        }
        sequence::feed_ahead(
            &self.gpu,
            &mut self.decoder,
            seq,
            base,
            prompt,
            chunk,
            PREFILL_CHUNK,
        );
        let len = seq.tokens.len();
        if self
            .draft_grid
            .is_some_and(|spacing| (len - base) / spacing > (start - base) / spacing)
        {
            runner.mark(&mut seq.state);
        }
        self.ahead = Some(DraftProgress { base, revision });
        self.reply_start = None;
        Ok(len)
    }

    /// The cached sequence when `prompt` extends it, else a new one, run up
    /// to the end of `prompt` with the token after it chosen; the number of
    /// tokens reused; and the state to keep warm, if any.
    fn prefill(
        &mut self,
        prompt: &[u32],
        policy: &mut impl Policy<VulkanModel<'a>>,
        mark_reply: bool,
    ) -> (Sequence<VulkanState>, usize, Option<Keep>) {
        self.clear_visual();
        self.rewind_draft(prompt);
        self.rewind_reply(prompt);
        self.ahead = None;
        // the empty sequence made at load time leaves warm starts their go
        let fresh = |s: &Sequence<VulkanState>| s.tokens.is_empty() && self.warm.is_some();
        // prompt passes on the matrix units sum unlike decode steps, so a
        // reply's tokens would get other bits than a cold run gives them
        // as prompt
        let exact = self.reply_start.take().is_none();
        let old = match self.cached.take() {
            Some(mut seq) if seq.continues(prompt) && exact && !fresh(&seq) => {
                let reused = seq.tokens.len();
                self.extend_prompt(&mut seq, prompt, policy, mark_reply);
                return (seq, reused, None);
            }
            old => old,
        };
        self.decoder.reset(&self.gpu);
        // Warm entries end on the cache alignment.
        let head = &prompt[..(prompt.len() - 1) / PREFILL_CHUNK * PREFILL_CHUNK];
        let (mut seq, reused, keep) = match self.warm.as_mut().filter(|_| !head.is_empty()) {
            Some(warm) => {
                let runner = VulkanRunner {
                    gpu: &self.gpu,
                    model: self.model,
                    spare: Cell::new(old.map(|s| s.state)),
                };
                let mut p = warm.prefill_on(&runner, head);
                if mark_reply {
                    runner.mark(&mut p.state);
                }
                let keep = (p.hit < head.len()).then(|| Keep {
                    tokens: head.to_vec(),
                    state: device(self.gpu.host_state(self.model, &p.state)),
                    logits: p.logits,
                });
                let seq = Sequence {
                    state: p.state,
                    tokens: head.to_vec(),
                };
                (seq, p.hit, keep)
            }
            None => {
                let seq = Sequence {
                    state: self.empty_state(old.map(|s| s.state)),
                    tokens: Vec::new(),
                };
                (seq, 0, None)
            }
        };
        self.extend_prompt(&mut seq, prompt, policy, mark_reply);
        (seq, reused, keep)
    }

    fn extend_prompt(
        &mut self,
        seq: &mut Sequence<VulkanState>,
        prompt: &[u32],
        policy: &mut impl Policy<VulkanModel<'a>>,
        mark_reply: bool,
    ) {
        let chunk = self.prefill_chunk();
        let head = sequence::ahead_end(0, prompt.len(), PREFILL_CHUNK);
        let start = seq.tokens.len();
        if mark_reply && head > 0 && start <= head {
            for batch in prompt[start..head].chunks(chunk) {
                self.decoder.feed(&self.gpu, &mut seq.state, batch);
            }
            seq.tokens.extend_from_slice(&prompt[start..head]);
            // Leave a checkpoint before the last prompt batch, which can
            // contain template tokens that change between conversation turns.
            let runner = VulkanRunner {
                gpu: &self.gpu,
                model: self.model,
                spare: Cell::new(None),
            };
            runner.mark_prefix(&mut seq.state);
        }
        sequence::extend(&self.gpu, &mut self.decoder, policy, seq, prompt, chunk);
    }

    fn clear_visual(&mut self) {
        if self.visual.take().is_some() {
            if let Some(seq) = self.cached.as_mut() {
                device(self.gpu.reset(&mut seq.state));
                seq.tokens.clear();
            }
            self.decoder.reset(&self.gpu);
        }
    }

    fn prefill_images(
        &mut self,
        prompt: &[u32],
        images: &[PromptImage],
        keys: &[ImageKey],
        policy: &mut impl Policy<VulkanModel<'a>>,
        profile: Option<&mut BackendProfile>,
    ) -> (Sequence<VulkanState>, usize) {
        self.ahead = None;
        self.reply_start = None;
        self.decoder.reset(&self.gpu);
        let plan = self
            .visual
            .take()
            .filter(|_| !keys.is_empty())
            .zip(self.cached.as_ref())
            .map_or_else(Plan::default, |(visual, seq)| {
                visual.plan(&seq.tokens, prompt, keys)
            });
        let old = self.cached.take().map(|sequence| sequence.state);
        let mut state = match old {
            Some(mut state) if plan.reuse > 0 => {
                let at = device(self.gpu.truncate(self.model, &mut state, plan.reuse));
                assert_eq!(at, plan.reuse);
                state
            }
            old => self.empty_state(old),
        };
        state.retain_marks(&plan.checkpoints);
        let runner = VulkanRunner {
            gpu: &self.gpu,
            model: self.model,
            spare: Cell::new(None),
        };
        for (range, save) in plan.suffix(prompt.len() - 1) {
            device(
                self.gpu
                    .run_inputs(&mut state, &image_inputs_in(prompt, images, range)),
            );
            if save {
                runner.mark(&mut state);
            }
        }
        self.decoder
            .prefill(&self.gpu, policy, &mut state, prompt, prompt.len() - 1);
        plan.report(profile);
        self.visual = (!keys.is_empty()).then(|| VisualPrefix::new(keys, plan.checkpoints));
        (
            Sequence {
                state,
                tokens: prompt.to_vec(),
            },
            plan.reuse,
        )
    }
}

fn device<T>(r: kinetic_vulkan::Result<T>) -> T {
    r.unwrap_or_else(|e| panic!("Vulkan: {e}"))
}

impl<'a> Run<VulkanModel<'a>> for VulkanBackend<'a> {
    type Output = Timings;

    fn run<P: Policy<VulkanModel<'a>>>(
        &mut self,
        prompt: &[u32],
        job: &Job,
        images: &[ImageKey],
        policy: &mut P,
        emit: &mut dyn FnMut(&[u32]) -> bool,
        profile: Option<&mut BackendProfile>,
    ) -> Timings {
        let start = Instant::now();
        let matrix = self.gpu.matrix();
        let mark_reply = matrix && job.max_tokens > 1 && self.draft_grid.is_some();
        let visual_prompt = !images.is_empty() || !job.images.is_empty();
        let (mut seq, cached_tokens, keep) = if !visual_prompt {
            self.prefill(prompt, policy, mark_reply)
        } else {
            let (seq, reused) = self.prefill_images(prompt, job.images, images, policy, profile);
            (seq, reused, None)
        };
        let prefill = start.elapsed();

        let start = Instant::now();
        let generated = sequence::decode(&self.gpu, &mut self.decoder, policy, &mut seq, job, emit);
        let decode = start.elapsed();
        if let (Some(warm), Some(k)) = (self.warm.as_mut(), keep) {
            let _ = warm.insert_owned(k.tokens, k.state, k.logits);
        }
        if !visual_prompt {
            // The token chosen last is never run.
            self.reply_start = (matrix && seq.tokens.len() > prompt.len()).then_some(prompt.len());
        } else if self.visual.is_none() {
            // Direct backend callers can submit images without identities.
            self.decoder.reset(&self.gpu);
            device(self.gpu.reset(&mut seq.state));
            seq.tokens.clear();
        }
        self.cached = Some(seq);
        // where an offloaded model's time went, beside the run's summary
        if let Some(report) = self.gpu.expert_report() {
            eprintln!("[{report}]");
            self.gpu.reset_expert_report();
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

impl Backend for VulkanBackend<'_> {
    fn generate(
        &mut self,
        prompt: &[u32],
        job: &Job,
        emit: &mut dyn FnMut(&[u32]) -> bool,
    ) -> Timings {
        sequence::generate(self, prompt, job, &[], emit, None)
    }

    fn generate_prepared(
        &mut self,
        prompt: &[u32],
        job: &Job,
        images: &[ImageKey],
        emit: &mut dyn FnMut(&[u32]) -> bool,
        profile: Option<&mut BackendProfile>,
    ) -> Timings {
        sequence::generate(self, prompt, job, images, emit, profile)
    }

    fn logits(&mut self, tokens: &[u32], all_rows: bool) -> Result<Vec<f32>, String> {
        let mut state = self.gpu.new_state().map_err(|e| format!("Vulkan: {e}"))?;
        // a request runs its prompt as one
        self.gpu.set_prompt(&mut state, true);
        self.gpu
            .run(&mut state, tokens, all_rows)
            .map(|f| f.logits)
            .map_err(|e| format!("Vulkan: {e}"))
    }

    fn reuses(&self, prompt: &[u32]) -> usize {
        if self.visual.is_some() {
            return 0;
        }
        self.exact_prefix(prompt)
            .filter(|&len| len < prompt.len())
            .or_else(|| self.reply_prefix(prompt))
            .or_else(|| self.draft_cut(prompt))
            .unwrap_or(0)
    }

    fn reuses_image_prefix(&self, prompt: &[u32], images: &[ImageKey]) -> usize {
        self.visual
            .as_ref()
            .zip(self.cached.as_ref())
            .map_or(0, |(visual, seq)| {
                visual.reuses(&seq.tokens, prompt, images)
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
}
