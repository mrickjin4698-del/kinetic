//! The seam between text handling and whatever runs the model.

use std::time::Duration;

use kinetic_grammar::{Grammar, Vocabulary};
use kinetic_models::warm::{DraftCache, DraftRead};
use kinetic_models::Input;
use kinetic_vision::Embeddings;

use crate::{Logprobs, Sampling};

/// One generation request, in tokens.
pub struct Job<'j> {
    pub sampling: &'j Sampling,
    /// Most tokens to generate.
    pub max_tokens: usize,
    /// Generation ends after any of these.
    pub stop_tokens: &'j [u32],
    /// Output must match this grammar over this vocabulary.
    pub grammar: Option<(&'j Grammar, &'j Vocabulary)>,
    /// Images in the prompt, in order.
    pub images: &'j [PromptImage],
    /// Records the log-probability of every chosen token.
    pub logprobs: Option<&'j Logprobs>,
}

/// An encoded image whose rows take the place of the prompt's placeholder
/// tokens from `at` on, one token per row.
pub struct PromptImage {
    pub at: usize,
    pub image: Embeddings,
}

/// The entries of `prompt` up to its last token, which must be text, with
/// image rows in place of their placeholder tokens.
pub fn image_inputs<'p>(prompt: &'p [u32], images: &'p [PromptImage]) -> Vec<Input<'p>> {
    let mut inputs = Vec::with_capacity(2 * images.len() + 1);
    let mut at = 0;
    for p in images {
        inputs.push(Input::Tokens(&prompt[at..p.at]));
        inputs.push(Input::Image {
            rows: &p.image.rows,
            width: p.image.width,
            height: p.image.height,
        });
        at = p.at + p.image.len();
    }
    inputs.push(Input::Tokens(&prompt[at..prompt.len() - 1]));
    inputs
}

/// Where the time of one generation went.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timings {
    pub prompt_tokens: usize,
    /// Leading prompt tokens already in the cache from the previous request.
    pub cached_tokens: usize,
    pub prefill: Duration,
    pub generated: usize,
    pub decode: Duration,
}

/// Cache decisions and device waiting recorded by an opted-in generation.
#[derive(Debug, Default)]
pub struct BackendProfile {
    pub device_wait: Option<Duration>,
    pub resident_prefix_tokens: Option<usize>,
    pub resident_reusable_tokens: Option<usize>,
    pub warm_head_tokens: Option<usize>,
    pub warm_prefix_tokens: Option<usize>,
    pub warm_lookup_restore: Option<Duration>,
    pub cache_source: Option<&'static str>,
    pub cache_miss: Option<&'static str>,
}

/// Runs a model on some device. Implementations keep whatever per-sequence
/// state they like between calls, such as the cache of the last prompt.
pub trait Backend: Send {
    /// Runs `prompt` and generates after it, handing each batch of new tokens
    /// to `emit`. Stops after a stop token, after `max_tokens`, or when
    /// `emit` returns false.
    fn generate(
        &mut self,
        prompt: &[u32],
        job: &Job,
        emit: &mut dyn FnMut(&[u32]) -> bool,
    ) -> Timings;

    /// The same generation with optional device and cache diagnostics.
    fn generate_profiled(
        &mut self,
        prompt: &[u32],
        job: &Job,
        emit: &mut dyn FnMut(&[u32]) -> bool,
        _profile: &mut BackendProfile,
    ) -> Timings {
        self.generate(prompt, job, emit)
    }

    /// How many leading tokens of `prompt` this backend has run already and
    /// would not run again. Of several free backends, a request goes to
    /// the one that reuses the most.
    fn reuses(&self, _prompt: &[u32]) -> usize {
        0
    }

    /// The model's raw logits after `tokens`, from this backend's device,
    /// as a sampling request reads them: the row after the last token, or
    /// with `all_rows` one row per token, one `n_vocab`-value row apiece.
    /// Runs `tokens` on a fresh state, which gives the same bits a
    /// request's batches give and disturbs nothing of the warm cache.
    fn logits(&mut self, tokens: &[u32], all_rows: bool) -> Result<Vec<f32>, String>;

    /// Runs the next batch of `prompt` that a request for it, or for any
    /// longer prompt starting with it, would run first, so that request
    /// starts further in and generates exactly what it would have; returns
    /// how many leading tokens of `prompt` are run. The same count again
    /// means nothing is left to run ahead.
    fn run_ahead(&mut self, _prompt: &[u32]) -> usize {
        0
    }

    /// Runs one batch for a draft request. Its revision stays the same
    /// across batches, including when another request runs between them.
    fn run_ahead_for(&mut self, prompt: &[u32], _revision: u64) -> usize {
        self.run_ahead(prompt)
    }

    /// Runs one draft batch or returns a disk read for the scheduler to
    /// finish before trying the batch again.
    fn run_draft_step(
        &mut self,
        prompt: &[u32],
        revision: u64,
        _cache: DraftCache,
    ) -> Result<usize, DraftRead> {
        Ok(self.run_ahead_for(prompt, revision))
    }

    /// Whether the last request left work that the next one to continue
    /// its sequence would otherwise run first; see [`Backend::settle_some`].
    fn unsettled(&self) -> bool {
        false
    }

    /// Runs a short piece of the work [`Backend::unsettled`] tells of, so
    /// that a request that comes while the backend is idle need not wait
    /// for it all. What a request generates is the same either way.
    fn settle_some(&mut self) {}
}
