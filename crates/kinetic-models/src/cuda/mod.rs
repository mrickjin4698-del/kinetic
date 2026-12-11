//! Whole models on a CUDA GPU.
//!
//! [`CudaModel::load`] uploads the weights of a loaded [`Model`] once; a
//! [`CudaState`] holds a sequence's caches and working buffers on the
//! device. Only token ids go in and greedy tokens, hidden states and, when
//! asked for, logits come out.
//!
//! Every kernel computes a token's result the same way whatever else shares
//! its batch of up to [`MAX_BATCH`] tokens, so a verified speculative draft
//! yields exactly the tokens plain decoding would. One-token steps are
//! recorded into a CUDA graph the first time and replayed after.
//!
//! Longer runs outside a checkpoint, such as a prompt, go through in batches
//! of up to [`CudaModel::prefill_batch`] tokens on matrix-product, flash-attention and
//! chunked-recurrence kernels. They are as accurate as the decode kernels,
//! but their sums run in another order, so their results differ slightly
//! from token-by-token decoding; they do not depend on where a prompt is cut
//! into batches, as long as the cuts fall on [`PREFILL_GRID`].

mod attention;
mod delta_net;
mod expand;
mod experts;
mod ffn;
mod fold;
mod host;
mod image;
mod lanes;
mod layer;
mod mamba2;
mod mtp;
mod network;
mod pass;
mod per_layer;
#[cfg(test)]
mod pieces;
mod prefix;
mod relative;
mod scratch;
mod short_conv;
mod split;
mod staging;
mod target;

use std::cell::{Cell, RefCell};
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

use kinetic_cuda::{
    Batch, Context, Device, DeviceBuffer, DeviceMatrix, Event, Graph, Kernels, KvTransfer, KvType,
    PinnedBuffer, Stream, MAX_BATCH,
};

use crate::blocks::{Folding, Moe};
use crate::convoy::Convoy;
use crate::model::Mark;
use crate::offload::budget::{BudgetSearch, MOST_PLACEMENTS};
use crate::{Forward, LoadError, Model};
use expand::{Expanded, Use};
use experts::{CudaExperts, ExpertWork, Offload};
use fold::CudaFolding;
use kinetic_cuda::Flow;
use layer::{copy_lent, CudaLayer, LayerState, Routed};
use network::CudaNetwork;
use pass::{PassRows, PASS_ROWS};
use per_layer::{CudaLayerInput, CudaPerLayer};
use scratch::{Scratch, Spare, Work};
use staging::Staging;

pub use experts::{Plan, PoolPlan, Stats};
pub use host::CudaRunner;
pub use lanes::{Ran, Run};
pub use mtp::CudaMtpState;
pub use prefix::CudaPrefixMark;
pub use split::Placement;

/// Most tokens one prefill pass runs on GPUs with tensor cores; a state
/// keeps buffers for this many.
const PREFILL_BATCH: usize = 512;

/// The same on GPUs without tensor cores, whose passes pay a fixed cost per
/// layer large enough that longer batches are worth their buffers.
const PREFILL_BATCH_WIDE: usize = 1024;

/// Batches a server hands a model split over several GPUs at once while
/// running a prompt, so that the first GPU runs the next batch while the
/// last finishes this one; see [`CudaModel::prefill_call`].
const PREFILL_CALL_BATCHES: usize = 8;

/// Prompt runs give the same bits wherever they are cut on multiples of
/// this many tokens: every kernel sums a token's terms in an order that does
/// not depend on the batch, and the chunked recurrence starts its chunks on
/// it.
pub const PREFILL_GRID: usize = 32;

/// Fewest tokens that run as a prefill pass rather than in steps of
/// [`MAX_BATCH`], where the larger kernels become the faster choice.
const PREFILL_FROM: usize = 2 * MAX_BATCH;

/// Most rows a pass that verifies a draft runs on paths that run it whole;
/// see [`CudaModel::verify_rows`].
const WIDE_VERIFY: usize = 128;

/// The device, its kernels and the stream all work is queued on.
struct Gpu {
    ctx: Rc<Context>,
    kernels: Kernels,
    stream: Stream,
    /// Runs small independent products beside the main stream's large
    /// ones, which fills the device while those start and drain.
    side: Stream,
    fork: Event,
    join: Event,
    /// Recorded where this device hands its work over to another, which
    /// waits for it.
    handoff: Event,
    /// Recorded once this device has copied what another handed it over,
    /// which that device waits for before it overwrites the source.
    copied: Event,
    /// How attention caches store keys and values.
    cache: [KvType; 2],
    /// Host scratch for snapshots and checkpoint restores on this device.
    kv_transfer: RefCell<KvTransfer>,
    /// The weights uploaded expanded, for the line said after loading.
    expanded: Expanded,
    /// Device bytes the planner leaves free.
    reserve: usize,
}

/// Layers that run on a further device, after those of the device before.
/// The batch, the stream and its norm come over from that device; the last
/// shard's normalized stream goes back to the main device for the head.
struct Shard {
    gpu: Gpu,
    layers: Vec<CudaLayer>,
    /// The input norm of this shard's first layer, on the device before,
    /// whose last layer applies it.
    entry_norm: Option<DeviceBuffer<f32>>,
    /// The output norm, on this device, which the last shard's last layer
    /// applies.
    output_norm: DeviceBuffer<f32>,
}

impl Gpu {
    fn new(ctx: Rc<Context>) -> kinetic_cuda::Result<Gpu> {
        Ok(Gpu {
            kernels: Kernels::load(&ctx)?,
            stream: Stream::new(&ctx)?,
            side: Stream::new(&ctx)?,
            fork: Event::new(&ctx)?,
            join: Event::new(&ctx)?,
            handoff: Event::new(&ctx)?,
            copied: Event::new(&ctx)?,
            cache: [KvType::F16; 2],
            kv_transfer: RefCell::default(),
            expanded: Expanded::default(),
            reserve: 0,
            ctx,
        })
    }

    /// Lets work queued on `side` from now on start on what `stream` has
    /// queued so far.
    fn fork(&self) -> kinetic_cuda::Result<()> {
        self.fork.record(&self.stream)?;
        self.side.wait(&self.fork)
    }

    /// Makes work queued on `stream` from now on wait for `side`.
    fn join(&self) -> kinetic_cuda::Result<()> {
        self.join.record(&self.side)?;
        self.stream.wait(&self.join)
    }

    /// Uploads `m`, expanded on the host when no GEMV kernel reads its type.
    fn matrix(&self, m: &kinetic_quant::Matrix) -> kinetic_cuda::Result<DeviceMatrix> {
        if expand::device_type(m.ty, Use::Matrix) == m.ty || !expand::expandable(m.ty) {
            return DeviceMatrix::upload(&self.ctx, m);
        }
        let bytes = expand::matrix(m);
        self.expanded
            .add(m.ty, bytes.len() as isize - m.data.len() as isize);
        let wide = kinetic_quant::Matrix::new(expand::EXPANDED, &bytes, m.rows, m.cols);
        DeviceMatrix::upload(&self.ctx, &wide)
    }

    fn vector(&self, v: &[f32]) -> kinetic_cuda::Result<DeviceBuffer<f32>> {
        DeviceBuffer::from_slice(&self.ctx, v)
    }
}

/// A model whose weights live on a CUDA device.
///
/// The routed experts of a mixture-of-experts model stay in the model file
/// and run from a device cache of them or on the host; see
/// [`CudaModel::plan`].
///
/// Its own methods report device failures as errors. Driven through
/// [`Target`](crate::speculative::Target), which has no error path, a device
/// failure panics. While a state records its decode graph, the first time it
/// runs a single token, synchronous copies from other threads into the same
/// device fail, so a process should drive the device from one thread, or
/// from threads that each hold a [`CudaModel::seat`] for all of their use.
pub struct CudaModel<'m> {
    gpu: Gpu,
    /// Most tokens a state holds.
    context: usize,
    n_embd: usize,
    eps: f32,
    embd: Embeddings,
    embd_scale: f32,
    /// The output head, or `None` when it shares the embedding table.
    output: Option<DeviceMatrix>,
    head_folding: Option<CudaFolding>,
    embd_folding: Option<CudaFolding>,
    /// Whether any weight was stored folded.
    folded: bool,
    output_norm: DeviceBuffer<f32>,
    layers: Vec<CudaLayer>,
    /// Runs `layers` in a model whose layers do not run one after another.
    network: Option<CudaNetwork>,
    /// The layers after `layers`, on further devices in turn.
    shards: Vec<Shard>,
    per_layer: Option<CudaPerLayer>,
    /// Most tokens one pass runs.
    rows: usize,
    /// Most tokens one prefill pass runs, before the context limits it.
    prefill: usize,
    mtp: Option<mtp::CudaMtp>,
    /// The routed experts and their cache, in a mixture-of-experts model.
    offload: Option<RefCell<Offload<'m>>>,
    /// The model uploaded, which runs the first `front` layers on the host.
    host: &'m Model<'m>,
    front: usize,
    /// Gathers the runs of seated sequences into shared passes.
    convoy: Convoy<lanes::Job, Ran>,
    /// Full prefill buffers shared by every state, unless states keep their
    /// own.
    spare: Option<RefCell<Spare>>,
    /// The state the expert cache was placed around, which the first
    /// [`CudaModel::new_state`] hands out.
    planned: RefCell<Option<CudaState>>,
    /// The last shared one-token pass recorded, and the states it runs.
    shared_step: RefCell<Option<(Vec<u64>, Graph)>>,
    /// See [`Placement::eager`].
    eager: bool,
    /// Set when a decode step over several devices could not be recorded;
    /// steps then run kernel by kernel.
    unrecorded: Cell<bool>,
    /// Where the hidden rows of prompt passes over several devices go on
    /// their way to the host; made by the first such pass.
    staging: RefCell<Option<Staging>>,
}

/// The token embedding table: on the device, or, in a model whose device
/// memory is worth more as layers or expert cache, read on the host a row
/// per token.
enum Embeddings {
    Device(DeviceMatrix),
    Host,
}

/// A sequence's caches and buffers on the device.
pub struct CudaState {
    pos: usize,
    /// The cumulative rotary shift after each completed image grid.
    image_shifts: Vec<(usize, usize)>,
    checkpoint: Option<usize>,
    work: Work,
    /// The recorded one-token step, made on first use.
    step: Option<Step>,
    /// Tells states apart in the recorded shared passes.
    id: u64,
    /// Host copies of recurrent layers at earlier lengths, for the warm
    /// cache; see [`Model::mark`].
    marks: Vec<Mark>,
    /// The last mark was copied from the live buffers and they still match it.
    mark_is_live: bool,
}

impl CudaState {
    /// Number of tokens processed so far.
    pub fn len(&self) -> usize {
        self.pos
    }

    pub fn is_empty(&self) -> bool {
        self.pos == 0
    }

    /// Drops every mark, as [`State::forget_marks`] does.
    pub fn forget_marks(&mut self) {
        self.marks.clear();
        self.mark_is_live = false;
    }

    /// Keeps only the checkpoints at `positions`.
    pub fn retain_marks(&mut self, positions: &[usize]) {
        self.marks.retain(|mark| positions.contains(&mark.pos));
        self.mark_is_live &= self.marks.last().is_some_and(|mark| mark.pos == self.pos);
    }
}

/// A recorded one-token step and the host buffers it leaves its greedy
/// token and hidden state in.
struct Step {
    /// One graph on one device; over several devices, one per device in
    /// turn and the head's last, which [`CudaModel::launch_step`] runs with
    /// the hand-overs between them. A graph never spans devices: drivers
    /// may deadlock destroying one that does.
    graphs: Vec<Graph>,
    greedy: PinnedBuffer<u32>,
    hidden: PinnedBuffer<f32>,
}

/// What a run produces besides the state it advances.
struct Output {
    /// The greedy token after each row given to the head.
    greedy: Vec<u32>,
    /// The normalized final hidden state of every token.
    hidden: Vec<f32>,
    /// Logits of each row given to the head, when asked for.
    logits: Vec<f32>,
}

fn cuda_error(e: kinetic_cuda::Error) -> LoadError {
    match e {
        kinetic_cuda::Error::Unsupported(ty) => LoadError(format!(
            "CUDA has no kernel for {ty}, a weight type this model uses; it runs on \
             the CPU (--device cpu), and K-quants such as Q4_K_M have CUDA kernels"
        )),
        e => LoadError(format!("CUDA: {e}")),
    }
}

impl<'m> CudaModel<'m> {
    /// Uploads `model` to the first CUDA device, for sequences of up to
    /// `context` tokens. Routed experts become a cache in the device memory
    /// left once one state fits; the rest run from the model file. Without
    /// routed experts, layers that do not fit run on the host.
    pub fn load(model: &'m Model<'m>, context: usize) -> Result<CudaModel<'m>, LoadError> {
        CudaModel::load_with(model, context, Placement::default())
    }

    /// [`CudaModel::load`] within the limits of `placement`. A model with
    /// routed experts keeps all its layers on the device.
    pub fn load_with(
        model: &'m Model<'m>,
        context: usize,
        placement: Placement,
    ) -> Result<CudaModel<'m>, LoadError> {
        let count = Device::count().map_err(cuda_error)?;
        let device = |d: usize| -> Result<Gpu, LoadError> {
            if d >= count {
                return Err(LoadError(format!(
                    "no CUDA device {d}: this computer has {count}, numbered from 0"
                )));
            }
            let ctx = Context::new(Device::get(d).map_err(cuda_error)?).map_err(cuda_error)?;
            let mut gpu = Gpu::new(ctx).map_err(cuda_error)?;
            gpu.cache = [placement.cache_k, placement.cache_v];
            let (_, total) = gpu.ctx.memory_info().map_err(cuda_error)?;
            gpu.reserve = placement
                .device_reserve
                .unwrap_or_else(|| experts::device_reserve(total));
            Ok(gpu)
        };
        let gpu = device(placement.devices.first().copied().unwrap_or(0))?;
        let (start, _) = gpu.ctx.memory_info().map_err(cuda_error)?;
        // Each further device with the free memory it had before the model.
        let others = placement
            .devices
            .iter()
            .skip(1)
            .map(|&d| {
                let g = device(d)?;
                let (free, _) = g.ctx.memory_info().map_err(cuda_error)?;
                Ok((g, free))
            })
            .collect::<Result<Vec<_>, LoadError>>()?;
        let moes = routed_experts(model)?;
        if !others.is_empty() {
            check_splits(model, moes.is_some())?;
        }
        let tied = std::ptr::eq(model.output.data, model.embd.data);
        let output = (!tied)
            .then(|| gpu.matrix(&model.output))
            .transpose()
            .map_err(cuda_error)?;
        let output_norm = gpu.vector(&model.output_norm).map_err(cuda_error)?;
        let table = || gpu.matrix(&model.embd).map_err(cuda_error);
        // uploaded first, so the layers that fit are counted without it
        let per_layer = model
            .per_layer
            .as_ref()
            .map(|p| CudaPerLayer::upload(&gpu, p, model.eps))
            .transpose()?;
        // A prediction block with routed experts of its own is left out;
        // speculative decoding then drafts from lookups. Over several
        // devices the block goes to the main one before the layers, so that
        // they are placed beside it.
        let upload_mtp = || {
            model
                .mtp
                .as_ref()
                .filter(|m| m.layer.experts.is_none())
                .map(|m| mtp::CudaMtp::upload(&gpu, m, model.eps))
                .transpose()
        };
        let early_mtp = match others.is_empty() {
            true => None,
            false => upload_mtp()?,
        };
        // every device runs the same passes, so the least capable decides
        let prefill = others
            .iter()
            .map(|(g, _)| prefill_batch(&g.kernels))
            .fold(prefill_batch(&gpu.kernels), usize::min);
        let rows = others
            .iter()
            .map(|(g, _)| batch_rows(&g.kernels, context, prefill))
            .fold(batch_rows(&gpu.kernels, context, prefill), usize::min);
        let mut shard_layers = Vec::new();
        let mut network = None;
        let (embd, front, layers) = match moes {
            Some(_) => {
                let layers = match &model.network {
                    Some(net) => {
                        let (layers, net) = network::upload(&gpu, model, net)?;
                        network = Some(net);
                        layers
                    }
                    None => upload_experts_layers(&gpu, model)?,
                };
                // A tied head or a prediction block reads the table.
                let device = tied
                    || model
                        .mtp
                        .as_ref()
                        .is_some_and(|m| m.layer.experts.is_none());
                let embd = match device {
                    true => Embeddings::Device(table()?),
                    false => Embeddings::Host,
                };
                (embd, 0, layers)
            }
            None => {
                let vocab = model.output.rows;
                let embd = Embeddings::Device(table()?);
                let fit = split::Fit {
                    model,
                    context,
                    rows,
                    cap: placement.device_bytes.unwrap_or(usize::MAX),
                };
                let others: Vec<(&Gpu, usize)> = others.iter().map(|(g, f)| (g, *f)).collect();
                let split = || split::upload_split(&gpu, start, &others, &fit, vocab, &placement);
                let mut placed = split()?;
                let embd = if placed.front == 0 || tied {
                    embd
                } else {
                    // Layers stay on the host: the table goes there too, to
                    // make room for more.
                    drop((embd, placed));
                    placed = split()?;
                    Embeddings::Host
                };
                shard_layers = placed.shards;
                (embd, placed.front, placed.main)
            }
        };
        let shards = make_shards(&gpu, others, shard_layers, model)?;
        let mut layers = layers;
        if let Some(p) = &model.per_layer {
            if front > 0 {
                return Err(LoadError(
                    "per-layer inputs need every layer on the device".into(),
                ));
            }
            for (i, (layer, input)) in layers.iter_mut().zip(&p.layers).enumerate() {
                layer.input = Some(CudaLayerInput::upload(&gpu, input, i, p.layers.len())?);
            }
        }
        // Nor does a block follow layers on the host.
        let mtp = match (front, early_mtp) {
            (0, Some(m)) => Some(m),
            (0, None) if shards.is_empty() => upload_mtp()?,
            _ => None,
        };
        let fold = |f: &Option<Arc<Folding>>| {
            f.as_deref()
                .map(|f| CudaFolding::upload(&gpu, f))
                .transpose()
        };
        let mut cuda = CudaModel {
            context,
            n_embd: model.n_embd,
            eps: model.eps,
            embd,
            embd_scale: model.embd_scale.unwrap_or(1.0),
            output,
            output_norm,
            head_folding: fold(&model.head_folding)?,
            embd_folding: fold(&model.embd_folding)?,
            folded: model.folded,
            layers,
            network,
            shards,
            per_layer,
            rows,
            prefill,
            mtp,
            gpu,
            offload: None,
            host: model,
            front,
            convoy: Convoy::for_device(MAX_BATCH),
            spare: None,
            planned: RefCell::new(None),
            shared_step: RefCell::new(None),
            eager: placement.eager,
            unrecorded: Cell::new(false),
            staging: RefCell::new(None),
        };
        if let Some(moes) = moes {
            cuda.offload = Some(RefCell::new(cuda.plan_offload(
                moes,
                &expert_visits(model),
                placement.expert_cache,
            )?));
            if cuda.routes_on_host() {
                model.page_in_experts();
            }
        } else if cuda.batch_rows() > MAX_BATCH {
            // perf: one set of full-batch buffers instead of one per
            // sequence; with 512-token batches, ~230 MB each on Qwen3.5-4B,
            // that let --parallel 4 fit in 6 GB
            let spare = cuda.new_work(cuda.batch_rows()).map_err(cuda_error)?;
            cuda.spare = Some(RefCell::new(Spare::new(spare)));
            if let Some(spare) = cuda.new_mtp_work(cuda.batch_rows()).map_err(cuda_error)? {
                let mtp = cuda.mtp.as_mut().expect("a prediction block");
                mtp.spare = Some(RefCell::new(Spare::new(spare)));
            }
        }
        if let Some(line) = cuda.gpu.expanded.report() {
            eprintln!("{line}");
        }
        Ok(cuda)
    }

    /// Gives the routed experts the device memory left after the weights,
    /// one state and a reserve. The state is made first and kept for the
    /// first sequence, so the cache is placed around what it really takes.
    fn plan_offload(
        &self,
        moes: Vec<Moe<'m>>,
        visits: &[usize],
        cache: Option<usize>,
    ) -> Result<Offload<'m>, LoadError> {
        let (before, _) = self.gpu.ctx.memory_info().map_err(cuda_error)?;
        let mut state = self.new_dense_state().map_err(cuda_error)?;
        state.work.experts = Some(self.expert_work(&moes).map_err(cuda_error)?);
        state.work.pass = Some(PassRows::new(&self.gpu, self.n_embd).map_err(cuda_error)?);
        self.gpu.stream.synchronize().map_err(cuda_error)?;
        let (free, _) = self.gpu.ctx.memory_info().map_err(cuda_error)?;
        // many small buffers take more than their bytes
        let state_bytes = state.work.size_bytes().max(before.saturating_sub(free));
        let need = self.gpu.reserve;
        let mut budget = free.saturating_sub(need);
        let mut search = BudgetSearch::new(need);
        let mut placed = 0;
        loop {
            placed += 1;
            let off = Offload::new(
                &self.gpu,
                moes.clone(),
                visits,
                budget,
                cache,
                self.weight_bytes() + state_bytes,
            )?;
            // the desktop may have taken memory meanwhile: check what is left
            let (left, _) = self.gpu.ctx.memory_info().map_err(cuda_error)?;
            match search.next(budget, left, off.plan.cache_bytes()) {
                Some(next) if placed < MOST_PLACEMENTS => {
                    drop(off);
                    if left < need && placed == 1 {
                        eprintln!(
                            "kinetic: the GPU has {} MiB less free than planned; the expert cache shrinks to fit",
                            (need - left) >> 20
                        );
                    }
                    budget = next;
                }
                _ => {
                    eprintln!(
                        "kinetic: the model takes {} MiB of the GPU with one sequence; {} MiB stay free",
                        (self.weight_bytes() + state_bytes + free.saturating_sub(left)) >> 20,
                        left >> 20
                    );
                    *self.planned.borrow_mut() = Some(state);
                    return Ok(off);
                }
            }
        }
    }

    fn expert_work(&self, moes: &[Moe]) -> kinetic_cuda::Result<ExpertWork> {
        let dims = experts::ExpertDims {
            d: self.n_embd,
            rows: PASS_ROWS,
            picks: moes[0].n_used,
            n_ff: moes.iter().map(|m| m.gate.rows).max().unwrap_or(0),
            scores: self
                .layers
                .iter()
                .filter_map(|l| l.experts.as_ref())
                .chain(self.network.iter().flat_map(CudaNetwork::experts))
                .map(CudaExperts::score_rows)
                .max()
                .unwrap_or(0),
        };
        ExpertWork::new(&self.gpu, &dims)
    }

    /// Whether a mixture-of-experts model routes its tokens on the host,
    /// reading the routing of every layer back: when some experts live off
    /// the device.
    fn routes_on_host(&self) -> bool {
        self.offload
            .as_ref()
            .is_some_and(|o| !o.borrow().is_resident())
    }

    /// Where the routed experts of a mixture-of-experts model live.
    pub fn plan(&self) -> Option<Plan> {
        self.offload.as_ref().map(|o| o.borrow().plan.clone())
    }

    /// What the routed experts did since load or the last reset.
    pub fn stats(&self) -> Option<Stats> {
        self.offload.as_ref().map(|o| o.borrow().stats)
    }

    pub fn reset_stats(&self) {
        if let Some(o) = &self.offload {
            o.borrow_mut().stats = Stats::default();
        }
    }

    pub fn n_vocab(&self) -> usize {
        self.head().rows()
    }

    pub fn n_embd(&self) -> usize {
        self.n_embd
    }

    /// Device bytes taken by the weights, over every device.
    pub fn weight_bytes(&self) -> usize {
        let shards = self.shards.iter().flat_map(|s| &s.layers);
        let layers: usize = self
            .layers
            .iter()
            .chain(shards)
            .map(CudaLayer::size_bytes)
            .sum();
        let mtp = self.mtp.as_ref().map_or(0, mtp::CudaMtp::size_bytes);
        let output = self.output.as_ref().map_or(0, DeviceMatrix::size_bytes);
        let embd = match &self.embd {
            Embeddings::Device(t) => t.size_bytes(),
            Embeddings::Host => 0,
        };
        let per_layer = self.per_layer.as_ref().map_or(0, CudaPerLayer::size_bytes);
        let network = self.network.as_ref().map_or(0, CudaNetwork::size_bytes);
        embd + output + layers + mtp + per_layer + network
    }

    /// Free and total device memory in bytes.
    pub fn memory_info(&self) -> kinetic_cuda::Result<(usize, usize)> {
        self.gpu.ctx.memory_info()
    }

    /// An empty state for a new sequence.
    pub fn new_state(&self) -> kinetic_cuda::Result<CudaState> {
        if let Some(state) = self.planned.borrow_mut().take() {
            return Ok(state);
        }
        let mut state = self.new_dense_state()?;
        if let Some(off) = &self.offload {
            state.work.experts = Some(self.expert_work(&off.borrow().moes)?);
            state.work.pass = Some(PassRows::new(&self.gpu, self.n_embd)?);
        }
        // a state past the reserve would spill out of the GPU's own memory
        let (free, _) = self.gpu.ctx.memory_info()?;
        if free < self.gpu.reserve / 2 {
            return Err(shape(format!(
                "no room on the GPU for another sequence: {} MiB left",
                free >> 20
            )));
        }
        Ok(state)
    }

    fn new_dense_state(&self) -> kinetic_cuda::Result<CudaState> {
        let mut work = self.new_work(self.state_rows())?;
        work.front = self.new_front();
        Ok(CudaState {
            pos: 0,
            image_shifts: Vec::new(),
            checkpoint: None,
            work,
            step: None,
            id: lanes::next_id(),
            marks: Vec::new(),
            mark_is_live: false,
        })
    }

    fn new_work(&self, rows: usize) -> kinetic_cuda::Result<Work> {
        let layers: Vec<&CudaLayer> = self.layers.iter().collect();
        let (d, vocab) = (self.n_embd, self.n_vocab());
        let mut work = Work::new(
            &self.gpu,
            &layers,
            d,
            self.context,
            rows,
            vocab,
            0,
            self.folded,
        )?;
        if let Some(net) = &self.network {
            work.net = Some(net.buffers(&self.gpu, &self.layers, rows)?);
        }
        for shard in &self.shards {
            let layers: Vec<&CudaLayer> = shard.layers.iter().collect();
            // no head there; the batch comes over whole, grid and all
            let w = Work::new(
                &shard.gpu,
                &layers,
                d,
                self.context,
                rows,
                0,
                0,
                self.folded,
            )?;
            work.shards.push(w);
        }
        if self.host.grid_rope {
            work.batch.use_grid();
        }
        Ok(work)
    }

    /// Rows a state keeps buffers for; longer batches borrow the spare.
    fn state_rows(&self) -> usize {
        match self.spare {
            Some(_) => MAX_BATCH,
            None => self.batch_rows(),
        }
    }

    fn batch_rows(&self) -> usize {
        self.rows
    }

    /// Most tokens one prefill pass runs: 1024 on GPUs without tensor
    /// cores, whose passes pay a fixed cost per layer that longer batches
    /// pay less often, and 512 on the others, where longer ones only take
    /// memory. Over several GPUs, the smallest of theirs.
    pub fn prefill_batch(&self) -> usize {
        self.prefill
    }

    /// Most tokens a server hands a model split over several GPUs at once
    /// while running a prompt: several batches, so that the first GPU runs
    /// the next batch while the last finishes this one. The model cuts them
    /// into the batches separate calls would run, so the results are the
    /// same; the host holds their hidden rows meanwhile.
    pub fn prefill_call(&self) -> usize {
        PREFILL_CALL_BATCHES * self.prefill
    }

    /// Device bytes held by `state`.
    pub fn state_bytes(&self, state: &CudaState) -> usize {
        state.work.size_bytes()
    }

    /// Runs `tokens` in order. With `all_logits` the logits after every
    /// token are returned, `tokens.len()` rows of [`CudaModel::n_vocab`]
    /// values; otherwise only those after the last one.
    pub fn run(
        &self,
        state: &mut CudaState,
        tokens: &[u32],
        all_logits: bool,
    ) -> kinetic_cuda::Result<Forward> {
        let out = self.forward(state, tokens, all_logits, true)?;
        Ok(Forward {
            logits: out.logits,
            hidden: out.hidden,
        })
    }

    /// Runs `tokens` like [`CudaModel::run`] but returns only the greedy
    /// token after every row (with `all_rows`) or after the last, and the
    /// normalized final hidden states; logits never leave the device.
    pub fn run_greedy(
        &self,
        state: &mut CudaState,
        tokens: &[u32],
        all_rows: bool,
    ) -> kinetic_cuda::Result<(Vec<u32>, Vec<f32>)> {
        let out = self.forward(state, tokens, all_rows, false)?;
        Ok((out.greedy, out.hidden))
    }

    /// Most tokens that may run between a [`CudaModel::checkpoint`] and its
    /// rollback, and so the most rows a pass that verifies a draft takes.
    ///
    /// Paths whose every kernel gives a row the bits it has alone at any
    /// width run such a pass whole, its routed experts once for all rows,
    /// with weight products kept in GEMV launches of [`MAX_BATCH`]: a
    /// network on one device, every layer on it. Others run it in steps of
    /// [`MAX_BATCH`] and take no more.
    pub fn verify_rows(&self) -> usize {
        match self.network.is_some() && self.front == 0 && self.shards.is_empty() {
            true => wide_verify(self.batch_rows()),
            false => MAX_BATCH,
        }
    }

    /// Marks the current length so a later [`CudaModel::rollback`] can
    /// return to any point after it. At most [`CudaModel::verify_rows`]
    /// tokens may run between the two.
    pub fn checkpoint(&self, state: &mut CudaState) -> kinetic_cuda::Result<()> {
        if let Some(start) = state.checkpoint {
            self.rollback(state, state.pos - start)?;
        }
        state.mark_is_live = false;
        state.checkpoint = Some(state.pos);
        self.checkpoint_front(&mut state.work);
        Ok(())
    }

    /// Keeps the first `keep` tokens run since the checkpoint and discards
    /// the rest, leaving the state exactly as if they had never run.
    pub fn rollback(&self, state: &mut CudaState, keep: usize) -> kinetic_cuda::Result<()> {
        let start = state
            .checkpoint
            .take()
            .expect("rollback without a checkpoint");
        assert!(
            start + keep <= state.pos,
            "cannot keep more tokens than were run"
        );
        for (gpu, layer, s) in self.device_layers(&mut state.work) {
            layer.replay(gpu, s, keep)?;
        }
        self.rollback_front(&mut state.work, keep);
        state.pos = start + keep;
        Ok(())
    }

    fn head(&self) -> &DeviceMatrix {
        match (&self.output, &self.embd) {
            (Some(head), _) | (None, Embeddings::Device(head)) => head,
            (None, Embeddings::Host) => {
                unreachable!("a tied head keeps its table on the device")
            }
        }
    }

    /// Writes the embeddings of `tokens`, which the batch of `work` holds,
    /// after any layers on the host, into its scratch.
    fn embed(&self, work: &mut Work, tokens: &[u32]) -> kinetic_cuda::Result<()> {
        match self.front {
            0 => self.embed_rows(&work.batch, tokens, &mut work.scratch.x),
            _ => self.embed_front(work, tokens),
        }
    }

    /// Writes the embeddings of `tokens`, which `batch` holds, into `x`.
    fn embed_rows(
        &self,
        batch: &Batch,
        tokens: &[u32],
        x: &mut DeviceBuffer<f32>,
    ) -> kinetic_cuda::Result<()> {
        match &self.embd {
            Embeddings::Device(table) => {
                let (k, stream) = (&self.gpu.kernels, &self.gpu.stream);
                k.embed(table, self.embd_scale, batch, x, stream)?;
                match &self.embd_folding {
                    Some(f) => f.restore(&self.gpu, x, self.n_embd, tokens.len()),
                    None => Ok(()),
                }
            }
            // Ordered after the work queued so far, like every synchronous
            // copy.
            Embeddings::Host => x.copy_range_from(0, &self.host.embed(tokens)),
        }
    }

    fn check_tokens(&self, tokens: &[u32]) -> kinetic_cuda::Result<()> {
        let vocab = self.n_vocab();
        match tokens.iter().find(|&&t| t as usize >= vocab) {
            _ if tokens.is_empty() => Err(shape("empty batch".into())),
            Some(t) => Err(shape(format!("token {t} is not below {vocab}"))),
            None => Ok(()),
        }
    }

    fn forward(
        &self,
        state: &mut CudaState,
        tokens: &[u32],
        all_rows: bool,
        logits: bool,
    ) -> kinetic_cuda::Result<Output> {
        self.with_prefill_work(state, tokens.len(), |state| {
            self.forward_rows(state, tokens, all_rows, logits)
        })
    }

    /// Lends the wide scratch to one sequence for prefill.
    fn with_prefill_work<R>(
        &self,
        state: &mut CudaState,
        len: usize,
        run: impl FnOnce(&mut CudaState) -> R,
    ) -> R {
        let Some(spare) = self.spare.as_ref().filter(|_| len > MAX_BATCH) else {
            return run(state);
        };
        let mut spare = spare.borrow_mut();
        // the decode graph reads the state's own buffers
        let step = state.step.take();
        let shift = state.work.batch.grid_shift();
        spare.swap(&mut state.work);
        state.work.batch.set_grid_shift(shift);
        let out = run(state);
        spare.swap(&mut state.work);
        state.step = step;
        out
    }

    /// Advances a leading prompt on a single GPU without reading outputs.
    /// Returns false when the sequence needs the regular forward path.
    fn advance_prompt_state(
        &self,
        state: &mut CudaState,
        tokens: &[u32],
    ) -> kinetic_cuda::Result<bool> {
        if self.front != 0
            || !self.shards.is_empty()
            || self.offload.is_some()
            || state.checkpoint.is_some()
        {
            return Ok(false);
        }
        self.check_forward(state, tokens)?;
        self.with_prefill_work(state, tokens.len(), |state| {
            for chunk in batches(tokens, state.pos, true, self.batch_rows()) {
                self.queue_prompt_tokens(state, chunk)?;
                self.gpu.stream.synchronize()?;
            }
            Ok(true)
        })
    }

    /// Queues a prepared text chunk on a single GPU, keeping only its state.
    fn queue_prompt_tokens(
        &self,
        state: &mut CudaState,
        tokens: &[u32],
    ) -> kinetic_cuda::Result<()> {
        state.mark_is_live = false;
        state.work.batch.set(state.pos, tokens, &self.gpu.stream)?;
        self.embed(&mut state.work, tokens)?;
        self.queue_main(&mut state.work, Flow::Commit, true)?;
        state.pos += tokens.len();
        Ok(())
    }

    fn check_forward(
        &self,
        state: &CudaState,
        tokens: &[u32],
    ) -> kinetic_cuda::Result<Option<usize>> {
        self.check_tokens(tokens)?;
        if state.pos + tokens.len() > self.context {
            return Err(shape(format!(
                "{} tokens past a context of {}",
                state.pos + tokens.len(),
                self.context
            )));
        }
        let since = state.checkpoint.map(|start| state.pos - start);
        let most = self.verify_rows();
        if since.is_some_and(|s| s + tokens.len() > most) {
            return Err(shape(format!(
                "more than {most} tokens between a checkpoint and its rollback"
            )));
        }
        Ok(since)
    }

    fn forward_rows(
        &self,
        state: &mut CudaState,
        tokens: &[u32],
        all_rows: bool,
        logits: bool,
    ) -> kinetic_cuda::Result<Output> {
        let since = self.check_forward(state, tokens)?;
        state.mark_is_live = false;
        let whole = since.is_some() && self.verify_rows() > MAX_BATCH;
        let _exact = whole.then(|| ExactRows::on(&self.gpu.kernels));
        let d = self.n_embd;
        let mut out = Output {
            greedy: Vec::new(),
            hidden: vec![0.0; tokens.len() * d],
            logits: Vec::new(),
        };
        let passes = self.routes_on_host() && self.network.is_none();
        if passes && since.is_none() && !all_rows && tokens.len() > MAX_BATCH {
            self.forward_passes(state, tokens, logits, &mut out)?;
            return Ok(out);
        }
        let mut staging = self.staging.borrow_mut();
        if let Some(s) = staging.as_mut() {
            s.reset()?;
        }
        let mut done = 0;
        let chunks: Vec<&[u32]> = match whole {
            true => vec![tokens],
            false => batches(tokens, state.pos, since.is_none(), self.batch_rows()).collect(),
        };
        for chunk in chunks {
            let n = chunk.len();
            let last = done + n == tokens.len();
            let head = match (all_rows, last) {
                (true, _) => Some(0..n),
                (false, true) => Some(n - 1..n),
                (false, false) => None,
            };
            let flow = match state.checkpoint {
                None => Flow::Commit,
                Some(start) => Flow::Record {
                    first: state.pos - start,
                },
            };
            state.work.batch.set(state.pos, chunk, &self.gpu.stream)?;
            // Experts routed on the host read their routing back, which a
            // graph cannot; embeddings read on the host are copied before.
            let recorded = flow == Flow::Commit
                && n == 1
                && head.is_some()
                && !self.routes_on_host()
                && !self.eager
                && !self.unrecorded.get();
            let embed_on_device = self.front == 0 && matches!(self.embd, Embeddings::Device(_));
            if recorded && state.step.is_none() {
                match self.record_step(&mut state.work, chunk, embed_on_device) {
                    Ok(step) => state.step = Some(step),
                    // perf: a driver that cannot record across devices
                    // still runs the step, a launch per kernel
                    Err(e) if !self.shards.is_empty() => {
                        eprintln!(
                            "kinetic: recording decode steps across GPUs failed ({e}); running them kernel by kernel"
                        );
                        self.unrecorded.set(true);
                    }
                    Err(e) => return Err(e),
                }
            }
            if recorded && state.step.is_some() {
                if !embed_on_device {
                    self.embed(&mut state.work, chunk)?;
                }
                if let Some(step) = &state.step {
                    self.launch_step(step, &mut state.work)?;
                    self.gpu.stream.synchronize()?;
                    out.greedy.extend_from_slice(step.greedy.as_slice());
                    out.hidden[done * d..][..d].copy_from_slice(step.hidden.as_slice());
                }
                if logits {
                    let start = out.logits.len();
                    out.logits.resize(start + self.n_vocab(), 0.0);
                    state
                        .work
                        .scratch
                        .logits
                        .copy_range_to(0, &mut out.logits[start..])?;
                    self.host.cap(&mut out.logits[start..]);
                }
            } else if head.is_none() && !self.shards.is_empty() {
                // The rows go to the host from the last shard, and the main
                // device moves on to the next pass.
                self.embed(&mut state.work, chunk)?;
                self.queue_main(&mut state.work, flow, false)?;
                for k in 0..self.shards.len() {
                    self.hand_to_shard(&mut state.work, k)?;
                    self.queue_shard(&mut state.work, k, flow)?;
                }
                let (last, w) = match (self.shards.last(), state.work.shards.last()) {
                    (Some(s), Some(w)) => (s, w),
                    _ => unreachable!("a work per shard"),
                };
                let len = self.batch_rows() * d;
                if staging.as_ref().is_none_or(|s| s.len() < len) {
                    *staging = Some(Staging::new(&last.gpu.ctx, len)?);
                }
                let s = staging.as_mut().expect("made above");
                let range = done * d..(done + n) * d;
                s.stage(
                    w.scratch.h.values(),
                    range,
                    &mut out.hidden,
                    &last.gpu.stream,
                )?;
            } else {
                self.queue(&mut state.work, chunk, flow)?;
                // after queuing, so the devices are busy while the host waits
                if let Some(s) = staging.as_mut() {
                    s.drain(&mut out.hidden)?;
                }
                for rows in head.iter().flat_map(|r| slices(r.clone())) {
                    let m = rows.len();
                    self.queue_head(&mut state.work.scratch, rows)?;
                    self.read_head(&state.work.scratch, m, logits, &mut out)?;
                }
                let hidden = &mut out.hidden[done * d..][..n * d];
                state.work.scratch.h.values().copy_range_to(0, hidden)?;
            }
            state.pos += n;
            done += n;
        }
        if let Some(s) = staging.as_mut() {
            s.drain(&mut out.hidden)?;
        }
        Ok(out)
    }

    /// Records the one-token step over the batch in `work`, which holds
    /// `token`, from its embedding on the device or from the embedding in
    /// the scratch.
    fn record_step(
        &self,
        work: &mut Work,
        token: &[u32],
        embed_on_device: bool,
    ) -> kinetic_cuda::Result<Step> {
        let stream = &self.gpu.stream;
        let mut greedy = PinnedBuffer::new(&self.gpu.ctx, 1)?;
        let mut hidden = PinnedBuffer::new(&self.gpu.ctx, self.n_embd)?;
        let mut head = |work: &mut Work| {
            let s = &mut work.scratch;
            self.queue_head(s, 0..1)?;
            // SAFETY: the step owns both buffers with its graphs, and they
            // are read only after the stream has passed each launch.
            unsafe {
                greedy.download(0, s.greedy.best(), 0..1, stream)?;
                hidden.download(0, s.h.values(), 0..self.n_embd, stream)
            }
        };
        if self.shards.is_empty() {
            let graph = stream.capture(|| {
                if embed_on_device {
                    self.embed(work, token)?;
                }
                self.queue_layers(work, Flow::Commit)?;
                head(work)
            })?;
            return Ok(Step {
                graphs: vec![graph],
                greedy,
                hidden,
            });
        }
        let mut graphs = vec![stream.capture(|| {
            if embed_on_device {
                self.embed(work, token)?;
            }
            self.queue_main(work, Flow::Commit, false)
        })?];
        for (k, shard) in self.shards.iter().enumerate() {
            // queued now, outside the graph, so the shard's batch holds this
            // step's one token when its launches are recorded
            self.hand_to_shard(work, k)?;
            graphs.push(
                shard
                    .gpu
                    .stream
                    .capture(|| self.queue_shard(work, k, Flow::Commit))?,
            );
        }
        self.hand_back(work)?;
        graphs.push(stream.capture(|| head(work))?);
        Ok(Step {
            graphs,
            greedy,
            hidden,
        })
    }

    /// Replays `step` on the batch in `work`: its graphs in turn, with the
    /// hand-overs between devices queued between them.
    fn launch_step(&self, step: &Step, work: &mut Work) -> kinetic_cuda::Result<()> {
        let stream = &self.gpu.stream;
        let [main, rest @ ..] = step.graphs.as_slice() else {
            unreachable!("a step has a graph")
        };
        main.launch(stream)?;
        let Some((head, shards)) = rest.split_last() else {
            return Ok(());
        };
        for (k, graph) in shards.iter().enumerate() {
            self.hand_to_shard(work, k)?;
            graph.launch(&self.shards[k].gpu.stream)?;
        }
        self.hand_back(work)?;
        head.launch(stream)
    }

    /// Runs `tokens` in passes of up to [`PASS_ROWS`] and the head on the
    /// last of them.
    fn forward_passes(
        &self,
        state: &mut CudaState,
        tokens: &[u32],
        logits: bool,
        out: &mut Output,
    ) -> kinetic_cuda::Result<()> {
        let (d, vocab) = (self.n_embd, self.n_vocab());
        for (i, pass) in tokens.chunks(PASS_ROWS).enumerate() {
            let hidden = &mut out.hidden[i * PASS_ROWS * d..][..pass.len() * d];
            self.queue_pass(&mut state.work, state.pos, pass, hidden)?;
            state.pos += pass.len();
        }
        let last = (tokens.len() - 1) % MAX_BATCH;
        let s = &mut state.work.scratch;
        let (k, stream) = (&self.gpu.kernels, &self.gpu.stream);
        let h = match &self.head_folding {
            Some(f) => f.fold(&self.gpu, &s.h, &mut s.folded, last + 1)?,
            None => &s.h,
        };
        k.gemv_rows(self.head(), vocab, h, last..last + 1, &mut s.logits, stream)?;
        k.argmax(&s.logits, vocab, 1, &mut s.greedy, stream)?;
        out.greedy = vec![0];
        s.greedy.best().copy_range_to(0, &mut out.greedy)?;
        if logits {
            out.logits = vec![0.0; vocab];
            s.logits.copy_range_to(0, &mut out.logits)?;
            self.host.cap(&mut out.logits);
        }
        Ok(())
    }

    /// Appends the greedy tokens, and with `logits` the logits, of the
    /// `rows` rows the head last ran on.
    fn read_head(
        &self,
        s: &Scratch,
        rows: usize,
        logits: bool,
        out: &mut Output,
    ) -> kinetic_cuda::Result<()> {
        let mut greedy = vec![0; rows];
        s.greedy.best().copy_range_to(0, &mut greedy)?;
        out.greedy.extend(greedy);
        if logits {
            let start = out.logits.len();
            out.logits.resize(start + rows * self.n_vocab(), 0.0);
            s.logits.copy_range_to(0, &mut out.logits[start..])?;
            self.host.cap(&mut out.logits[start..]);
        }
        Ok(())
    }

    /// Queues the output head and its greedy tokens over `rows` rows of the
    /// last pass, at most [`MAX_BATCH`].
    fn queue_head(&self, s: &mut Scratch, rows: Range<usize>) -> kinetic_cuda::Result<()> {
        let (k, stream) = (&self.gpu.kernels, &self.gpu.stream);
        let (m, vocab) = (rows.len(), self.n_vocab());
        let h = match &self.head_folding {
            Some(f) => f.fold(&self.gpu, &s.h, &mut s.folded, rows.end)?,
            None => &s.h,
        };
        k.gemv_rows(self.head(), vocab, h, rows, &mut s.logits, stream)?;
        k.argmax(&s.logits, vocab, m, &mut s.greedy, stream)
    }

    /// Queues one pass over the batch in `work`, which holds `tokens`.
    fn queue(&self, work: &mut Work, tokens: &[u32], flow: Flow) -> kinetic_cuda::Result<()> {
        self.embed(work, tokens)?;
        self.queue_layers(work, flow)
    }

    /// Queues the layers over the batch in `work`, whose embeddings are in
    /// the scratch: those of the main device, then those of each shard, the
    /// stream handed from device to device and its norm back for the head.
    fn queue_layers(&self, work: &mut Work, flow: Flow) -> kinetic_cuda::Result<()> {
        self.queue_main(work, flow, false)?;
        for k in 0..self.shards.len() {
            self.hand_to_shard(work, k)?;
            self.queue_shard(work, k, flow)?;
        }
        self.hand_back(work)
    }

    /// Queues the main device's layers over the batch in `work`.
    fn queue_main(
        &self,
        work: &mut Work,
        flow: Flow,
        state_only: bool,
    ) -> kinetic_cuda::Result<()> {
        if let Some(net) = &self.network {
            let offload = self.offload.as_ref().expect("a network has experts");
            let output_norm = &self.output_norm;
            // the network takes no part in a flow: a draft's pass records too
            let record = work.batch.len() <= MAX_BATCH && !self.eager;
            return net.queue(
                &self.gpu,
                &self.layers,
                work,
                &mut offload.borrow_mut(),
                output_norm,
                record,
            );
        }
        let n = work.batch.len();
        let s = &mut work.scratch;
        if let Some(p) = &self.per_layer {
            p.queue(&self.gpu, s, &work.batch)?;
        }
        self.layers[0].input(&self.gpu, &s.x, &mut s.h, n)?;
        let last = match self.shards.first() {
            Some(next) => next.entry_norm.as_ref(),
            None => Some(&self.output_norm),
        };
        self.queue_run(&self.gpu, &self.layers, work, flow, last, state_only)
    }

    /// Queues the copies of the batch, the stream and its norm from the
    /// device before shard `k` to the shard's buffers in `work`.
    fn hand_to_shard(&self, work: &mut Work, k: usize) -> kinetic_cuda::Result<()> {
        let n = work.batch.len();
        let (before, after) = work.shards.split_at_mut(k);
        let (from, batch, src) = match before.last() {
            Some(w) => (&self.shards[k - 1].gpu, &w.batch, &w.scratch),
            None => (&self.gpu, &work.batch, &work.scratch),
        };
        hand_over(
            from,
            &self.shards[k].gpu,
            n,
            self.n_embd,
            batch,
            src,
            &mut after[0],
        )
    }

    /// Queues shard `k`'s layers over its batch in `work`.
    fn queue_shard(&self, work: &mut Work, k: usize, flow: Flow) -> kinetic_cuda::Result<()> {
        let shard = &self.shards[k];
        let last = match self.shards.get(k + 1) {
            Some(next) => next.entry_norm.as_ref(),
            None => Some(&shard.output_norm),
        };
        self.queue_run(
            &shard.gpu,
            &shard.layers,
            &mut work.shards[k],
            flow,
            last,
            false,
        )
    }

    /// Queues the copy of the last shard's normalized stream back to the
    /// main device, for the head; nothing without shards.
    fn hand_back(&self, work: &mut Work) -> kinetic_cuda::Result<()> {
        let (Some(shard), Some(w)) = (self.shards.last(), work.shards.last()) else {
            return Ok(());
        };
        let n = work.batch.len();
        shard.gpu.handoff.record(&shard.gpu.stream)?;
        self.gpu.stream.wait(&shard.gpu.handoff)?;
        work.scratch
            .h
            .copy_rows_from(0, &w.scratch.h, 0..n, &self.gpu.stream)
    }

    /// Queues `layers` on `gpu` over the batch in `work`, whose `h` holds
    /// the input of the first, normalized. The last layer either applies
    /// `last` afterward or stops once it has written its state.
    fn queue_run(
        &self,
        gpu: &Gpu,
        layers: &[CudaLayer],
        work: &mut Work,
        flow: Flow,
        last: Option<&DeviceBuffer<f32>>,
        state_only: bool,
    ) -> kinetic_cuda::Result<()> {
        let s = &mut work.scratch;
        let mut offload = self.offload.as_ref().map(RefCell::borrow_mut);
        let mut moe_layer = 0;
        for (i, layer) in layers.iter().enumerate() {
            if let Some(from) = layer.kv_source {
                copy_lent(gpu, &mut work.layers, from, i, &work.batch)?;
            }
            let state = &mut work.layers[i];
            let next = match layers.get(i + 1) {
                Some(l) => l.mixer_norm.as_ref(),
                None if state_only => return layer.advance_state(gpu, s, state, flow, &work.batch),
                None => last,
            };
            let routed = match (offload.as_deref_mut(), work.experts.as_mut()) {
                (Some(offload), Some(work)) if layer.experts.is_some() => {
                    moe_layer += 1;
                    Some(Routed {
                        layer: moe_layer - 1,
                        work,
                        offload,
                    })
                }
                _ => None,
            };
            layer.forward(gpu, s, state, flow, &work.batch, next, routed)?;
        }
        Ok(())
    }

    /// Every layer on a device with its device and its state in `work`, in
    /// the order they run.
    fn device_layers<'a>(
        &'a self,
        work: &'a mut Work,
    ) -> impl Iterator<Item = (&'a Gpu, &'a CudaLayer, &'a mut LayerState)> + use<'a, 'm> {
        let main = self.layers.iter().zip(work.layers.iter_mut());
        let shards = self.shards.iter().zip(work.shards.iter_mut());
        main.map(|(l, s)| (&self.gpu, l, s))
            .chain(shards.flat_map(|(sh, w)| {
                sh.layers
                    .iter()
                    .zip(w.layers.iter_mut())
                    .map(|(l, s)| (&sh.gpu, l, s))
            }))
    }

    /// [`CudaModel::device_layers`] to read.
    fn layer_states<'a>(
        &'a self,
        work: &'a Work,
    ) -> impl Iterator<Item = (&'a Gpu, &'a CudaLayer, &'a LayerState)> + use<'a, 'm> {
        let shards = self.shards.iter().zip(&work.shards);
        self.layers
            .iter()
            .zip(&work.layers)
            .map(|(layer, state)| (&self.gpu, layer, state))
            .chain(shards.flat_map(|(sh, w)| {
                sh.layers
                    .iter()
                    .zip(&w.layers)
                    .map(|(layer, state)| (&sh.gpu, layer, state))
            }))
    }

    /// Layers on each device in turn, the main one first; one entry when
    /// the model runs on one device.
    pub fn device_split(&self) -> Vec<usize> {
        std::iter::once(self.layers.len())
            .chain(self.shards.iter().map(|s| s.layers.len()))
            .collect()
    }
}

/// Queues on `to` copies of `batch` and of the stream and its norm in `src`
/// into `dst`, once `from` has queued what writes them; what `from` queues
/// later waits for the copies, not for the rest of `to`'s work.
fn hand_over(
    from: &Gpu,
    to: &Gpu,
    n: usize,
    d: usize,
    batch: &Batch,
    src: &Scratch,
    dst: &mut Work,
) -> kinetic_cuda::Result<()> {
    from.handoff.record(&from.stream)?;
    to.stream.wait(&from.handoff)?;
    dst.batch.copy_from(batch, &to.stream)?;
    dst.scratch
        .x
        .copy_from_device(0, &src.x, 0..n * d, &to.stream)?;
    dst.scratch.h.copy_rows_from(0, &src.h, 0..n, &to.stream)?;
    to.copied.record(&to.stream)?;
    from.stream.wait(&to.copied)
}

/// Fails for what cannot yet run over several devices.
fn check_splits(model: &Model, experts: bool) -> Result<(), LoadError> {
    let why = if experts {
        "mixture-of-experts models"
    } else if model.per_layer.is_some() {
        "models with per-layer inputs"
    } else if model.layers.iter().any(|l| l.mixer.kv_source().is_some()) {
        "models whose layers share attention caches"
    } else {
        return Ok(());
    };
    Err(LoadError(format!(
        "{why} run on one GPU for now; name one in --gpus"
    )))
}

/// The shards on `others` of `layers`, each lot on its device, with the
/// norms they hand over and peer access between neighbours where the
/// devices have it.
fn make_shards(
    main: &Gpu,
    others: Vec<(Gpu, usize)>,
    layers: Vec<Vec<CudaLayer>>,
    model: &Model,
) -> Result<Vec<Shard>, LoadError> {
    let mut shards: Vec<Shard> = Vec::new();
    for ((gpu, _), layers) in others.into_iter().zip(layers) {
        let prev = shards.last().map_or(main, |s| &s.gpu);
        let entry_norm = layers[0]
            .mixer_norm
            .as_ref()
            .map(|w| w.to_vec().and_then(|v| prev.vector(&v)))
            .transpose()
            .map_err(cuda_error)?;
        for (a, b) in [(prev, &gpu), (&gpu, prev), (main, &gpu), (&gpu, main)] {
            a.ctx.enable_peer_access(&b.ctx).map_err(cuda_error)?;
        }
        let output_norm = gpu.vector(&model.output_norm).map_err(cuda_error)?;
        shards.push(Shard {
            gpu,
            layers,
            entry_norm,
            output_norm,
        });
    }
    Ok(shards)
}

/// Uploads every layer of a model with routed experts, each scoring the
/// next layer's router too.
fn upload_experts_layers(gpu: &Gpu, model: &Model) -> Result<Vec<CudaLayer>, LoadError> {
    model
        .layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let experts = l
                .experts
                .as_ref()
                .map(|moe| {
                    let next = model.layers.get(i + 1).and_then(|n| n.experts.as_ref());
                    CudaExperts::upload(gpu, moe, next.map(|n| &n.router), l.ffn.is_some())
                })
                .transpose()?;
            CudaLayer::upload(gpu, l, experts, model.eps)
        })
        .collect()
}

/// Most tokens a prefill pass on a device with `kernels` runs.
fn prefill_batch(kernels: &Kernels) -> usize {
    match kernels.tensor_cores() {
        true => PREFILL_BATCH,
        false => PREFILL_BATCH_WIDE,
    }
}

/// Tokens a pass runs at most: a prefill batch of `prefill`, or the whole
/// context when that is shorter; a step on devices without large-batch
/// kernels.
fn batch_rows(kernels: &Kernels, context: usize, prefill: usize) -> usize {
    if !kernels.large_batches() {
        return MAX_BATCH;
    }
    prefill.min(context).max(MAX_BATCH)
}

/// Splits `tokens`, which follow `pos` others, into the batches a run
/// takes: with `prefill`, runs of at least [`PREFILL_FROM`] tokens go in
/// full batches of `rows` and the rest, since the matrix products work in
/// tiles of many tokens and a full batch leaves none of a tile empty;
/// anything else in steps of [`MAX_BATCH`]. A run's last tokens after the
/// [`PREFILL_GRID`] that are too few for a batch of their own go in steps
/// too, as a run of only them would take them.
fn batches(tokens: &[u32], pos: usize, prefill: bool, rows: usize) -> impl Iterator<Item = &[u32]> {
    let tail = (pos + tokens.len() - 1) % PREFILL_GRID + 1;
    let head = match prefill && tokens.len() >= PREFILL_FROM {
        true if tail < PREFILL_FROM => tokens.len() - tail,
        true => tokens.len(),
        false => 0,
    };
    let (head, tail) = tokens.split_at(head);
    head.chunks(rows).chain(tail.chunks(MAX_BATCH))
}

/// Most rows a pass that verifies a draft runs whole on a device that runs
/// batches of up to `rows`.
fn wide_verify(rows: usize) -> usize {
    WIDE_VERIFY.min(rows)
}

/// Keeps weight products in GEMV launches until dropped; see
/// [`Kernels::set_exact_rows`].
struct ExactRows<'k>(&'k Kernels);

impl<'k> ExactRows<'k> {
    fn on(kernels: &'k Kernels) -> Self {
        kernels.set_exact_rows(true);
        ExactRows(kernels)
    }
}

impl Drop for ExactRows<'_> {
    fn drop(&mut self) {
        self.0.set_exact_rows(false);
    }
}

/// `rows` in runs of at most [`MAX_BATCH`].
fn slices(rows: Range<usize>) -> impl Iterator<Item = Range<usize>> {
    let end = rows.end;
    rows.step_by(MAX_BATCH)
        .map(move |start| start..(start + MAX_BATCH).min(end))
}

/// The routed experts of the layers that have them, in order; the dense
/// layers come before them (LFM2 MoE).
/// How many times a token runs each layer [`routed_experts`] gives: once,
/// or in a network, once for every step that runs it.
fn expert_visits(model: &Model) -> Vec<usize> {
    let Some(net) = &model.network else {
        return vec![1; model.layers.iter().filter(|l| l.experts.is_some()).count()];
    };
    let mut visits = vec![0; net.wiring.len()];
    for step in net.steps() {
        if let crate::arch::inkling2_steps::Step::Layer { layer, .. } = step {
            visits[layer] += 1;
        }
    }
    visits
}

fn routed_experts<'m>(model: &Model<'m>) -> Result<Option<Vec<Moe<'m>>>, LoadError> {
    // later passes of a loop route to the experts of their physical layer
    if let Some(net) = &model.network {
        let physical = &model.layers[..net.wiring.len()];
        return Ok(physical.iter().map(|l| l.experts.clone()).collect());
    }
    let moes: Vec<Moe<'m>> = model
        .layers
        .iter()
        .filter_map(|l| l.experts.clone())
        .collect();
    match moes.len() {
        0 => Ok(None),
        n if model.layers[model.layers.len() - n..]
            .iter()
            .all(|l| l.experts.is_some()) =>
        {
            Ok(Some(moes))
        }
        _ => Err(LoadError(
            "routed experts between dense layers are not supported on CUDA yet".into(),
        )),
    }
}

fn shape(msg: String) -> kinetic_cuda::Error {
    kinetic_cuda::Error::Shape(msg)
}
