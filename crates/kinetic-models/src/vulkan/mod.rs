//! Whole models on a Vulkan GPU: AMD, Intel or NVIDIA.
//!
//! [`VulkanModel::load`] uploads the weights of a loaded [`Model`] once; a
//! [`VulkanState`] holds a sequence's caches and working buffers on the
//! device. Token embeddings and rotary angles are computed on the host,
//! exactly as the CPU path computes them; greedy tokens, hidden states and,
//! when asked for, logits come back.
//!
//! A state records its pass once, as a command buffer replayed for every
//! batch of up to [`MAX_BATCH`] tokens: the kernels read how many tokens run
//! and where from a small buffer the host fills before each run. Every
//! kernel computes a token's result the same way whatever else shares its
//! batch, so a verified speculative draft yields exactly the tokens plain
//! decoding would. Attention caches and convolution rings are indexed by
//! position, so a rollback has nothing to undo there; delta-rule layers
//! leave their state alone after a checkpoint and replay the kept tokens
//! from a journal on rollback.

mod attention;
mod delta_net;
mod ffn;
mod forms;
mod host;
mod layer;
mod moe;
mod mtp;
mod network;
mod offload;
mod relative;
mod rope;
mod short_conv;
mod target;
mod work;

use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;

use kinetic_quant::{dequantize_row, Matrix, TensorType};
use kinetic_vulkan::{
    Batch, Commands, DeltaPromptScratch, DeltaState, Device, DeviceBuffer, DeviceMatrix, Graph,
    HostBuffer, Instance, Kernels, Out, PhysicalDevice, PlanarKvScratch, Rows, SnapshotTransfer,
    SplitKvScratch,
};
use rayon::prelude::*;

use crate::blocks::Mixer;
use crate::model::{embed_into, Mark};
use crate::{Forward, Input, LoadError, Model};
use forms::{expanded, on_vulkan, Form, HostWeights};
use layer::{LayerState, VulkanLayer};
use mtp::VulkanMtp;
use network::VulkanNetwork;
pub use offload::{ExpertReport, Times};
use offload::{Segments, VulkanOffload};

pub use host::VulkanRunner;
pub use mtp::VulkanMtpState;
use rope::RopeTables;
use work::Work;

/// Most tokens one pass runs, prompt passes apart, and most that may run
/// between a checkpoint and its rollback.
pub const MAX_BATCH: usize = 16;

/// Fewest tokens worth a prompt pass: below, the kernels a token is
/// decoded with are the faster ones.
const PROMPT_MIN: usize = 4;

/// Rows of the smaller prompt pass, for the short prompts and prompt ends
/// that would leave most of a full pass's rows idle: every kernel of a
/// pass runs its full rows, those past its tokens returning at once.
const PROMPT_SHORT: usize = 64;
/// Large committed passes on devices with planar matrix attention.
const PROMPT_WIDE: usize = 2048;

/// A long-context model can use split attention for every decoder path.
const SPLIT_KV_MIN_CONTEXT: usize = 4096;
const PLANAR_KV_MIN_CONTEXT: usize = 2048;
// First query position that uses planar attention. Keep the cutoff fixed
// across prompt cuts, independently of the context needed for scratch.
const PLANAR_KV_START: usize = 1023;

/// The device and its kernels.
struct Gpu {
    device: Rc<Device>,
    kernels: Kernels,
    snapshots: RefCell<SnapshotTransfer>,
    /// Matrices of types without kernels, uploaded expanded.
    expanded: RefCell<HostWeights>,
}

impl Gpu {
    fn matrix(&self, m: &Matrix) -> Result<DeviceMatrix, LoadError> {
        if on_vulkan(m.ty) == Form::Kernel {
            return DeviceMatrix::upload(&self.device, m).map_err(vulkan_error);
        }
        let f32s = expanded(m);
        self.expanded
            .borrow_mut()
            .add(m.ty, m.data.len(), f32s.len());
        let wide = Matrix::new(TensorType::F32, &f32s, m.rows, m.cols);
        DeviceMatrix::upload(&self.device, &wide).map_err(vulkan_error)
    }

    fn vector(&self, v: &[f32]) -> Result<DeviceBuffer<f32>, LoadError> {
        DeviceBuffer::from_slice(&self.device, v).map_err(vulkan_error)
    }
}

fn vulkan_error(e: kinetic_vulkan::Error) -> LoadError {
    match e {
        kinetic_vulkan::Error::Unsupported(ty) => {
            let api = kinetic_vulkan::API;
            LoadError(format!(
                "{api} has no kernel for {ty}, a weight type this model uses; it runs on \
                 the CPU (--device cpu), and K-quants such as Q4_K_M have {api} kernels"
            ))
        }
        e => LoadError(format!("Vulkan: {e}")),
    }
}

/// The Vulkan devices that can run models, discrete GPUs first.
pub fn devices() -> kinetic_vulkan::Result<Vec<PhysicalDevice>> {
    let mut devices = Instance::new()?.physical_devices()?;
    devices.retain(|d| d.info().missing().is_none());
    Ok(devices)
}

/// A model whose weights live on a Vulkan device.
///
/// Its own methods report device failures as errors. Driven through
/// [`Target`](crate::speculative::Target), which has no error path, a
/// device failure panics.
pub struct VulkanModel<'m> {
    gpu: Gpu,
    name: String,
    /// The driver's name, version string and version number.
    driver: String,
    /// Most tokens a state holds.
    context: usize,
    n_embd: usize,
    eps: f32,
    grid_rope: bool,
    embd: Matrix<'m>,
    embd_scale: Option<f32>,
    /// Soft-caps the logits; see `Model::cap`.
    logit_cap: Option<f32>,
    output: DeviceMatrix,
    /// The output head as the model file holds it, for drafts.
    output_rows: Matrix<'m>,
    output_norm: DeviceBuffer<f32>,
    layers: Vec<VulkanLayer>,
    /// The layer of each state slot: each layer's own, or for a network
    /// the physical layer a pass of its core runs.
    slots: Vec<usize>,
    network: Option<VulkanNetwork>,
    /// Runs on the CPU the routed experts that do not fit on the device.
    offload: Option<VulkanOffload<'m>>,
    /// Synchronous command graphs share these attention partials across states.
    split_kv: Option<Rc<SplitKvScratch>>,
    planar_kv: Option<Rc<PlanarKvScratch>>,
    mtp: Option<VulkanMtp>,
    ropes: RopeTables,
    /// Most tokens a prompt pass runs: what the device's kernels ask for,
    /// or [`MAX_BATCH`] if it has none of its own for such passes.
    prompt_batch: usize,
    /// Support a larger prompt pass when its per-state allocations fit.
    wide_prompt: bool,
    /// Whether prompt passes run on the matrix units, which give other
    /// bits than the kernels tokens are decoded with.
    matrix: bool,
}

/// A sequence's caches and buffers on the device.
pub struct VulkanState {
    pos: usize,
    /// The cumulative rotary shift after each image on grid rotary models.
    image_shifts: Vec<(usize, usize)>,
    checkpoint: Option<usize>,
    /// Whether the tokens being run are a prompt's; see
    /// [`VulkanModel::set_prompt`].
    prompt: bool,
    decode: Pass,
    layers: Vec<LayerState>,
    /// Prompt passes, which the device may run with kernels written for
    /// many tokens at once, by rows, fewest first; none where it has no
    /// such kernels. Each has buffers of its own: a pass costs a little by
    /// the rows its buffers hold, which would slow every token decoded.
    prompt_passes: Vec<Pass>,
    /// Shared by the recurrent layers, counted once in the state's size.
    delta_prompt: Option<Rc<DeltaPromptScratch>>,
    /// What a rollback runs, when a layer needs it.
    replay: Option<Graph>,
    /// Host copies of recurrent layers at earlier lengths, for the warm
    /// cache; see [`Model::mark`].
    marks: Vec<Mark>,
    /// The last mark came from the current live buffers on this device.
    mark_is_live: bool,
}

impl VulkanState {
    /// Number of tokens processed so far.
    pub fn len(&self) -> usize {
        self.pos
    }

    pub fn is_empty(&self) -> bool {
        self.pos == 0
    }

    fn rope_shift(&self) -> usize {
        self.image_shifts.last().map_or(0, |&(_, shift)| shift)
    }

    /// Drops every mark, as [`crate::State::forget_marks`] does.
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

/// A pass's buffers and recordings for its possible outputs.
struct Pass {
    work: Work,
    regular: PassGraphs,
    long: Option<PassGraphs>,
    mixed_prefix: bool,
}

struct PassGraphs {
    /// Command graphs up to each expert layer executed on the host.
    segments: Option<Segments>,
    state: Graph,
    hidden: Graph,
    last_logits: Graph,
    last_greedy: Option<Graph>,
    /// The last-token recordings reuse the decoder's work buffers.
    last_uses_decode: bool,
    greedy: Graph,
    /// Downloads the rows after the first, indexed by head row count minus two.
    logits_tail: Vec<Option<Graph>>,
    logits: Graph,
}

impl PassGraphs {
    fn launch_logits(
        &mut self,
        work: &Work,
        device: &Rc<Device>,
        vocab: usize,
        rows: usize,
    ) -> kinetic_vulkan::Result<()> {
        if rows == 1 {
            return self.logits.launch();
        }
        let tail = &mut self.logits_tail[rows - 2];
        let copy = match tail {
            Some(copy) => copy,
            None => {
                let mut commands = Commands::new(device)?;
                commands.download(
                    &work.logits,
                    vocab,
                    &work.logits_host,
                    vocab,
                    (rows - 1) * vocab,
                )?;
                tail.insert(commands.finish()?)
            }
        };
        self.logits.launch_then(copy)
    }
}

#[derive(Clone, Copy)]
enum AttentionPass<'a> {
    Standard,
    Split(&'a Rc<SplitKvScratch>),
    Planar(&'a Rc<PlanarKvScratch>),
    Mixed(&'a Rc<PlanarKvScratch>),
}

impl AttentionPass<'_> {
    fn configure(self, commands: &mut Commands) {
        match self {
            Self::Standard => (),
            Self::Split(scratch) => commands.set_split_kv(Rc::clone(scratch)),
            Self::Planar(scratch) => commands.set_planar_kv(Rc::clone(scratch)),
            Self::Mixed(scratch) => {
                commands.set_mixed_planar_kv(Rc::clone(scratch), PLANAR_KV_START as u32)
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Head {
    None,
    Greedy,
    Logits,
}

/// What a run produces besides the state it advances.
struct Output {
    /// The greedy token after each row given to the head.
    greedy: Vec<u32>,
    /// The logit of each greedy token.
    top: Vec<f32>,
    /// The normalized final hidden state of every token.
    hidden: Vec<f32>,
    /// Logits of each row given to the head, when asked for.
    logits: Vec<f32>,
}

impl<'m> VulkanModel<'m> {
    /// Uploads `model` to the first Vulkan device that can run it, for
    /// sequences of up to `context` tokens. With `matrix`, prompt passes run
    /// on the device's matrix units where it has them; see
    /// [`VulkanModel::matrix`].
    pub fn load(
        model: &Model<'m>,
        context: usize,
        matrix: bool,
    ) -> Result<VulkanModel<'m>, LoadError> {
        let physical = devices()
            .map_err(vulkan_error)?
            .into_iter()
            .next()
            .ok_or_else(|| LoadError("no Vulkan device can run models".into()))?;
        VulkanModel::load_on(model, context, &physical, matrix)
    }

    /// Uploads `model` to `physical` for sequences of up to `context` tokens;
    /// `matrix` as for [`VulkanModel::load`].
    pub fn load_on(
        model: &Model<'m>,
        context: usize,
        physical: &PhysicalDevice,
        matrix: bool,
    ) -> Result<VulkanModel<'m>, LoadError> {
        VulkanModel::load_capped(model, context, physical, matrix, None)
    }

    /// [`VulkanModel::load_on`] with at most `experts` device bytes for the
    /// routed experts; the experts of layers past them run on the CPU.
    pub fn load_capped(
        model: &Model<'m>,
        context: usize,
        physical: &PhysicalDevice,
        matrix: bool,
        experts: Option<usize>,
    ) -> Result<VulkanModel<'m>, LoadError> {
        if model.folded {
            return Err(LoadError(
                "weights stored folded are not supported on Vulkan yet".into(),
            ));
        }
        if model.per_layer.is_some() {
            return Err(LoadError(
                "per-layer inputs are not supported on Vulkan yet".into(),
            ));
        }
        let e = &model.embd;
        dequantize_row(e.ty, e.data, 0, &mut vec![0.0; e.cols])
            .map_err(|_| LoadError(format!("{} embeddings are not supported", e.ty)))?;
        let device = Device::new(physical).map_err(vulkan_error)?;
        let gpu = Gpu {
            kernels: Kernels::load_with(&device, matrix).map_err(vulkan_error)?,
            snapshots: RefCell::new(SnapshotTransfer::new(&device)),
            device,
            expanded: RefCell::default(),
        };
        let prompt_batch = gpu.kernels.prompt_batch().max(MAX_BATCH);
        let wide_prompt = gpu.kernels.planar_attention()
            && context >= 2 * PROMPT_WIDE
            && model.network.is_none()
            && model.layers.iter().all(|layer| {
                layer.experts.is_none()
                    && match &layer.mixer {
                        Mixer::Attention(attention) => attention.window.is_none(),
                        Mixer::DeltaNet(delta) => delta.conv_taps == 4,
                        _ => false,
                    }
            });
        let mut ropes = RopeTables::new(if wide_prompt {
            PROMPT_WIDE
        } else {
            prompt_batch
        });
        let network = model
            .network
            .as_ref()
            .map(|n| VulkanNetwork::upload(&gpu, n, model.n_embd))
            .transpose()?;
        let slots = match &network {
            Some(n) => n.slots(),
            None => (0..model.layers.len()).collect(),
        };
        let uploaded = slots.iter().max().map_or(0, |&s| s + 1);
        let mut layers = model.layers[..uploaded]
            .iter()
            .map(|l| VulkanLayer::upload(&gpu, l, &mut ropes, false))
            .collect::<Result<Vec<_>, _>>()?;
        // how many times a token runs each layer
        let mut runs = vec![0; layers.len()];
        slots.iter().for_each(|&l| runs[l] += 1);
        // state_bytes counts f32; the device keeps its caches in f16
        let elsewhere = model.output.data.len() + model.state_bytes(context) / 2;
        let offload = offload::place(&gpu, model, &mut layers, &runs, elsewhere, experts)?;
        let split_kv =
            if context >= SPLIT_KV_MIN_CONTEXT && gpu.kernels.matrix() && offload.is_none() {
                let heads = layers
                    .iter()
                    .map(VulkanLayer::split_kv_heads)
                    .max()
                    .unwrap_or(0);
                if heads == 0 {
                    None
                } else {
                    let grouped = layers.iter().any(VulkanLayer::supports_grouped_split);
                    match gpu
                        .kernels
                        .long_decode_scratch(&gpu.device, MAX_BATCH, heads, grouped)
                    {
                        Ok(scratch) => Some(Rc::new(scratch)),
                        Err(error) if error.out_of_memory() => None,
                        Err(error) => return Err(vulkan_error(error)),
                    }
                }
            } else {
                None
            };
        let planar_kv = if context >= PLANAR_KV_MIN_CONTEXT
            && gpu.kernels.planar_attention()
            && network.is_none()
            && offload.is_none()
        {
            let width = layers
                .iter()
                .map(VulkanLayer::planar_kv_width)
                .max()
                .unwrap_or(0);
            if width == 0 {
                None
            } else {
                match PlanarKvScratch::new(&gpu.device, context, width) {
                    Ok(scratch) => Some(Rc::new(scratch)),
                    Err(error) if error.out_of_memory() => None,
                    Err(error) => return Err(vulkan_error(error)),
                }
            }
        } else {
            None
        };
        let mtp = model
            .mtp
            .as_ref()
            .map(|m| VulkanMtp::upload(&gpu, m, &mut ropes))
            .transpose()?;
        Ok(VulkanModel {
            name: physical.info().name.clone(),
            driver: {
                let info = physical.info();
                format!(
                    "{} {} ({:#x})",
                    info.driver_name, info.driver_info, info.driver_version
                )
            },
            context,
            n_embd: model.n_embd,
            eps: model.eps,
            grid_rope: model.grid_rope,
            embd: model.embd,
            embd_scale: model.embd_scale,
            logit_cap: model.logit_cap,
            output: gpu.matrix(&model.output)?,
            output_rows: model.output,
            mtp,
            output_norm: gpu.vector(&model.output_norm)?,
            layers,
            slots,
            network,
            offload,
            split_kv,
            wide_prompt: wide_prompt && planar_kv.is_some(),
            planar_kv,
            ropes,
            prompt_batch,
            matrix: gpu.kernels.matrix(),
            gpu,
        })
    }

    /// Whether prompt passes run on the matrix units. Their products are
    /// sums of f16 terms, close to the decode kernels' but not equal, so a
    /// prompt's state differs slightly from the same tokens decoded one at
    /// a time. Decode steps and draft checks never run there, so drafts
    /// still give exactly the tokens plain decoding would; and every token
    /// marked as a prompt's runs there, so where a prompt is cut changes no
    /// bit.
    pub fn matrix(&self) -> bool {
        self.matrix
    }

    /// Turns [`VulkanModel::matrix`] off, along with the prompt passes it
    /// takes, for states made from now on: they need far less memory.
    pub fn without_matrix(&mut self) {
        if self.matrix {
            self.matrix = false;
            self.prompt_batch = MAX_BATCH;
            self.wide_prompt = false;
            self.split_kv = None;
            self.planar_kv = None;
        }
    }

    /// Marks the tokens `state` runs from now on as a prompt's (`true`) or
    /// as decoded ones. With [`VulkanModel::matrix`], prompt tokens all run
    /// in prompt passes, however few, as long as no checkpoint is set.
    pub fn set_prompt(&self, state: &mut VulkanState, prompt: bool) {
        state.prompt = prompt;
    }

    /// The model's preferred size for a prompt pass.
    pub fn prefill_batch(&self) -> usize {
        if self.wide_prompt {
            PROMPT_WIDE
        } else {
            self.prompt_batch
        }
    }

    /// The name of the device the model runs on.
    pub fn device_name(&self) -> &str {
        &self.name
    }

    /// The device's driver: its name, version string and version number.
    pub fn driver(&self) -> &str {
        &self.driver
    }

    pub fn n_vocab(&self) -> usize {
        self.output.rows()
    }

    pub fn n_embd(&self) -> usize {
        self.n_embd
    }

    /// Device bytes taken by the weights and shared attention scratch.
    pub fn weight_bytes(&self) -> usize {
        let layers: usize = self.layers.iter().map(VulkanLayer::size_bytes).sum();
        let mtp = self.mtp.as_ref().map_or(0, VulkanMtp::size_bytes);
        let split = self
            .split_kv
            .as_deref()
            .map_or(0, SplitKvScratch::size_bytes);
        let planar = self
            .planar_kv
            .as_deref()
            .map_or(0, PlanarKvScratch::size_bytes);
        layers + mtp + self.output.size_bytes() + split + planar
    }

    /// An empty state for a new sequence.
    pub fn new_state(&self) -> kinetic_vulkan::Result<VulkanState> {
        if self.wide_prompt {
            match self.new_state_with_batch(PROMPT_WIDE) {
                Err(error) if error.does_not_fit() => {}
                result => return result,
            }
        }
        self.new_state_with_batch(self.prompt_batch)
    }

    fn new_state_with_batch(&self, prompt_rows: usize) -> kinetic_vulkan::Result<VulkanState> {
        let dev = &self.gpu.device;
        let wide = prompt_rows == PROMPT_WIDE;
        let delta_prompt = if self.wide_prompt {
            let shapes = self.layers.iter().filter_map(VulkanLayer::delta_shape);
            DeltaPromptScratch::new(dev, prompt_rows, shapes)?.map(Rc::new)
        } else {
            None
        };
        let new_work = |rows, head_rows| {
            let batch = Batch::new(dev, rows, head_rows, self.context, self.ropes.words())?;
            let net = self.network.as_ref();
            Work::new(
                &self.gpu,
                &self.layers,
                net,
                self.n_embd,
                batch,
                self.n_vocab(),
                wide,
            )
        };
        let work = new_work(MAX_BATCH, MAX_BATCH)?;
        let layers = self
            .slot_layers()
            .map(|l| l.new_state(dev, self.context, prompt_rows, delta_prompt.as_ref()))
            .collect::<kinetic_vulkan::Result<Vec<_>>>()?;
        let replay = match self.layers.iter().any(VulkanLayer::replays) {
            true => Some(self.record_replay(&work, &layers)?),
            false => None,
        };
        let decode = self.record_pass(work, &layers, None)?;
        // A prompt pass wants the logits of its last token at most.
        let mut sizes = vec![prompt_rows];
        if prompt_rows > PROMPT_SHORT {
            sizes.insert(0, PROMPT_SHORT);
        }
        let prompt_passes = match prompt_rows > MAX_BATCH && self.offload.is_none() {
            true => sizes
                .into_iter()
                .map(|rows| self.record_pass(new_work(rows, 1)?, &layers, Some(&decode.work)))
                .collect::<kinetic_vulkan::Result<Vec<_>>>()?,
            false => Vec::new(),
        };
        Ok(VulkanState {
            pos: 0,
            image_shifts: Vec::new(),
            checkpoint: None,
            prompt: false,
            decode,
            prompt_passes,
            delta_prompt,
            replay,
            layers,
            marks: Vec::new(),
            mark_is_live: false,
        })
    }

    /// Empties `state` for a new sequence, keeping its buffers.
    pub fn reset(&self, state: &mut VulkanState) -> kinetic_vulkan::Result<()> {
        state.mark_is_live = false;
        // A new sequence overwrites its KV cache and convolution slots
        // before reading them. Only the recurrent matrices need clearing.
        let recurrent = state.layers.iter_mut().filter_map(|layer| match layer {
            LayerState::DeltaNet(state) => Some(state),
            _ => None,
        });
        DeltaState::clear_all(&self.gpu.device, recurrent)?;
        state.pos = 0;
        state.image_shifts.clear();
        state.checkpoint = None;
        state.prompt = false;
        state.marks.clear();
        Ok(())
    }

    /// Device bytes held by `state`.
    pub fn state_bytes(&self, state: &VulkanState) -> usize {
        let layers: usize = state.layers.iter().map(LayerState::size_bytes).sum();
        let prompt: usize = state
            .prompt_passes
            .iter()
            .map(|p| p.work.size_bytes())
            .sum();
        let delta_prompt = state
            .delta_prompt
            .as_deref()
            .map_or(0, DeltaPromptScratch::size_bytes);
        state.decode.work.size_bytes() + prompt + layers + delta_prompt
    }

    fn record_pass(
        &self,
        work: Work,
        states: &[LayerState],
        decode: Option<&Work>,
    ) -> kinetic_vulkan::Result<Pass> {
        let mixed = self.planar_kv.as_ref().filter(|_| {
            decode.is_some()
                && work.batch.rows() > PROMPT_SHORT
                && self.gpu.kernels.mixed_planar_attention()
        });
        let regular = self.record_pass_graphs(
            &work,
            states,
            decode,
            mixed.map_or(AttentionPass::Standard, AttentionPass::Mixed),
        )?;
        let attention = if decode.is_some() {
            self.planar_kv.as_ref().map(AttentionPass::Planar)
        } else {
            self.split_kv.as_ref().map(AttentionPass::Split)
        };
        let long = attention
            .map(|attention| self.record_pass_graphs(&work, states, decode, attention))
            .transpose()?;
        Ok(Pass {
            work,
            regular,
            long,
            mixed_prefix: mixed.is_some(),
        })
    }

    fn record_pass_graphs(
        &self,
        work: &Work,
        states: &[LayerState],
        decode: Option<&Work>,
        attention: AttentionPass<'_>,
    ) -> kinetic_vulkan::Result<PassGraphs> {
        let prompt = decode.is_some();
        let last = self.layers.len() - 1;
        let defer_output = self.network.is_none() && self.offload.is_none();
        let defer_queries = defer_output && prompt && work.batch.rows() > PROMPT_SHORT;
        let head_decode =
            decode.filter(|_| defer_queries && matches!(&states[last], LayerState::Attention(_)));
        let complete_layer = |work: &Work, c: &mut Commands| {
            if !defer_output {
                return Ok(());
            }
            c.set_prompt(prompt);
            attention.configure(c);
            let layer = &self.layers[last];
            if defer_queries {
                layer.record_queries(&self.gpu, work, &states[last], c)?;
            }
            layer.record_output(
                &self.gpu,
                work,
                &states[last],
                &self.output_norm,
                self.eps,
                None,
                c,
            )
        };
        let mut hidden = Commands::new(&self.gpu.device)?;
        complete_layer(work, &mut hidden)?;
        hidden.download(
            work.h.values(),
            0,
            &work.hidden,
            0,
            work.batch.rows() * self.n_embd,
        )?;
        let scored = head_decode.unwrap_or(work);
        let record_last = |head, c: &mut Commands| {
            if let Some(decode) = head_decode {
                // The state recording has filled the cache for every token.
                // Complete the final layer for the one token being scored.
                decode.batch.record_upload(c)?;
                self.gpu.kernels.copy_head_input(
                    &work.batch,
                    &work.x,
                    &work.h,
                    &decode.x,
                    &decode.h,
                    c,
                )?;
            }
            complete_layer(scored, c)?;
            self.record_head(scored, head, c)
        };

        let mut last_logits = Commands::new(&self.gpu.device)?;
        record_last(Head::Logits, &mut last_logits)?;
        last_logits.download(&scored.logits, 0, &work.logits_host, 0, self.n_vocab())?;
        let last_greedy = head_decode
            .map(|_| {
                let mut c = Commands::new(&self.gpu.device)?;
                record_last(Head::Greedy, &mut c)?;
                c.download(&scored.best, 0, &work.greedy, 0, 2)?;
                c.finish()
            })
            .transpose()?;
        // The recordings share their prefixes up to the same expert cuts.
        let cuts = || self.segments_for(work);
        let mut segments = cuts()?;
        let state = self.record(
            work,
            states,
            Head::None,
            prompt,
            defer_queries,
            attention,
            None,
            cuts()?.as_mut(),
        )?;
        let greedy = self.record(
            work,
            states,
            Head::Greedy,
            prompt,
            false,
            attention,
            None,
            segments.as_mut(),
        )?;
        let logits = self.record(
            work,
            states,
            Head::Logits,
            prompt,
            false,
            attention,
            None,
            cuts()?.as_mut(),
        )?;
        Ok(PassGraphs {
            state,
            hidden: hidden.finish()?,
            last_logits: last_logits.finish()?,
            last_greedy,
            last_uses_decode: head_decode.is_some(),
            greedy,
            logits,
            segments,
            logits_tail: (1..work.batch.head_rows()).map(|_| None).collect(),
        })
    }

    /// Records the layers, the selected head output and the readback.
    #[allow(clippy::too_many_arguments)]
    fn record(
        &self,
        w: &Work,
        states: &[LayerState],
        head: Head,
        prompt: bool,
        defer_queries: bool,
        attention: AttentionPass<'_>,
        trace: Option<&HostBuffer<f32>>,
        cuts: Option<&mut Segments>,
    ) -> kinetic_vulkan::Result<Graph> {
        let d = self.n_embd;
        let mut c = Commands::new(&self.gpu.device)?;
        c.set_prompt(prompt);
        attention.configure(&mut c);
        let rows = w.batch.rows();
        c.independent(|c| {
            w.batch.record_upload(c)?;
            c.upload(&w.embedded, 0, &w.x, 0, rows * d)
        })?;
        match &self.network {
            Some(n) => n.record(
                &self.gpu,
                &self.layers,
                w,
                states,
                &self.output_norm,
                trace,
                cuts,
                &mut c,
            )?,
            None => self.record_layers(
                w,
                states,
                head == Head::None && self.offload.is_none(),
                defer_queries,
                cuts,
                &mut c,
            )?,
        }
        if head == Head::None {
            return c.finish();
        }
        self.record_head(w, head, &mut c)?;
        let vocab = self.n_vocab();
        c.independent(|c| {
            c.download(w.h.values(), 0, &w.hidden, 0, rows * d)?;
            match head {
                Head::None => Ok(()),
                Head::Greedy => c.download(&w.best, 0, &w.greedy, 0, w.greedy.len()),
                Head::Logits => c.download(&w.logits, 0, &w.logits_host, 0, vocab),
            }
        })?;
        c.finish()
    }

    fn record_head(&self, w: &Work, head: Head, c: &mut Commands) -> kinetic_vulkan::Result<()> {
        let k = &self.gpu.kernels;
        let vocab = self.n_vocab();
        let out = Out {
            stride: vocab,
            offset: 0,
        };
        k.gemv_rows(&self.output, &w.h, &w.logits, out, Rows::Head, &w.batch, c)?;
        if head == Head::Greedy {
            k.argmax(&w.batch, &w.logits, vocab, self.logit_cap, &w.best, c)?;
        }
        Ok(())
    }

    /// Records the layers of a model on one residual stream, from the
    /// embeddings in `w.x` to the input of the head in `w.h`, cut where
    /// `cuts` says.
    fn record_layers(
        &self,
        w: &Work,
        states: &[LayerState],
        state_only: bool,
        defer_queries: bool,
        mut cuts: Option<&mut Segments>,
        c: &mut Commands,
    ) -> kinetic_vulkan::Result<()> {
        fn norm(l: &VulkanLayer) -> &DeviceBuffer<f32> {
            let norm = l.mixer_norm.as_ref();
            norm.expect("layers of a stream have input norms")
        }
        let k = &self.gpu.kernels;
        k.norm(
            &w.batch,
            &w.x,
            None,
            norm(&self.layers[0]),
            self.eps,
            &w.h,
            c,
        )?;
        for (i, (layer, state)) in self.layers.iter().zip(states).enumerate() {
            let next = self.layers.get(i + 1);
            if state_only && next.is_none() {
                layer.record_state(&self.gpu, w, state, defer_queries, c)?;
            } else {
                let norm = next.map_or(&self.output_norm, norm);
                let cut = cuts.as_deref_mut().map(|s| (s, i));
                layer.record(&self.gpu, w, state, norm, self.eps, cut, c)?;
            }
        }
        Ok(())
    }

    /// The layer of each state slot.
    fn slot_layers(&self) -> impl Iterator<Item = &VulkanLayer> {
        self.slots.iter().map(|&i| &self.layers[i])
    }

    /// [Model::trace_layers] on the device: the stream after each layer a
    /// network runs, for `tokens` from an empty state.
    pub fn trace_layers(&self, tokens: &[u32]) -> kinetic_vulkan::Result<Vec<Vec<f32>>> {
        let Some(network) = &self.network else {
            return Ok(Vec::new());
        };
        let mut state = self.new_state()?;
        self.check(&state, tokens)?;
        let (n, d) = (tokens.len(), self.n_embd);
        let w = &mut state.decode.work;
        let len = w.batch.rows() * d;
        let layers = network.layer_steps();
        let trace = HostBuffer::new(&self.gpu.device, layers * len)?;
        w.batch.set(n, 0, n - 1..n, None)?;
        self.ropes.fill(&mut w.batch, 0, n);
        embed_into(
            &self.embd,
            self.embd_scale,
            tokens,
            &mut w.embedded.as_mut_slice()[..n * d],
        );
        let mut cuts = self.segments_for(w)?;
        let graph = self.record(
            w,
            &state.layers,
            Head::None,
            false,
            false,
            AttentionPass::Standard,
            Some(&trace),
            cuts.as_mut(),
        )?;
        if let (Some(o), Some(s)) = (&self.offload, &mut cuts) {
            o.run(&self.gpu, &self.layers, s, w, n)?;
        }
        graph.launch()?;
        let all = trace.as_slice();
        Ok((0..layers)
            .map(|i| all[i * len..][..n * d].to_vec())
            .collect())
    }

    /// Records what a rollback runs: every layer's replay of the tokens it
    /// keeps.
    fn record_replay(&self, w: &Work, states: &[LayerState]) -> kinetic_vulkan::Result<Graph> {
        let mut c = Commands::new(&self.gpu.device)?;
        w.batch.record_upload(&mut c)?;
        for (layer, state) in self.slot_layers().zip(states) {
            layer.record_replay(&self.gpu, w, state, &mut c)?;
        }
        c.finish()
    }

    /// Runs `tokens` in order. With `all_logits` the logits after every
    /// token are returned, `tokens.len()` rows of [`VulkanModel::n_vocab`]
    /// values; otherwise only those after the last one.
    pub fn run(
        &self,
        state: &mut VulkanState,
        tokens: &[u32],
        all_logits: bool,
    ) -> kinetic_vulkan::Result<Forward> {
        let out = self.forward(state, tokens, all_logits, Head::Logits, true)?;
        Ok(Forward {
            logits: out.logits,
            hidden: out.hidden,
        })
    }

    /// Prefills text tokens and image embeddings without scoring them. The
    /// text that follows an image uses the positions after its grid.
    pub fn run_inputs(
        &self,
        state: &mut VulkanState,
        inputs: &[Input<'_>],
    ) -> kinetic_vulkan::Result<()> {
        if state.checkpoint.is_some() {
            return Err(kinetic_vulkan::Error::Shape(
                "mixed prompt inputs cannot run inside a checkpoint".into(),
            ));
        }
        let mut count = 0usize;
        for input in inputs {
            let len = match *input {
                Input::Tokens(tokens) => {
                    self.check_tokens(tokens)?;
                    tokens.len()
                }
                Input::Image {
                    rows,
                    width,
                    height,
                } => width
                    .checked_mul(height)
                    .filter(|&n| n > 0 && n.checked_mul(self.n_embd) == Some(rows.len()))
                    .ok_or_else(|| {
                        kinetic_vulkan::Error::Shape(format!(
                            "image grid {width}x{height} does not match {} embedding values",
                            rows.len()
                        ))
                    })?,
            };
            count = count.saturating_add(len);
        }
        self.check_length(state, count)?;

        let was_prompt = state.prompt;
        state.prompt = true;
        let result = inputs
            .iter()
            .copied()
            .filter(|i| !i.is_empty())
            .try_for_each(|input| {
                self.forward_input(state, input, false, Head::None, false)
                    .map(drop)
            });
        state.prompt = was_prompt;
        result
    }

    /// Runs `tokens` like [`VulkanModel::run`] but returns only the greedy
    /// token after every row (with `all_rows`) or after the last, and the
    /// normalized final hidden states; logits never leave the device.
    pub fn run_greedy(
        &self,
        state: &mut VulkanState,
        tokens: &[u32],
        all_rows: bool,
    ) -> kinetic_vulkan::Result<(Vec<u32>, Vec<f32>)> {
        let out = self.forward(state, tokens, all_rows, Head::Greedy, true)?;
        Ok((out.greedy, out.hidden))
    }

    /// [`VulkanModel::run`] for a choice that needs only the largest logit
    /// of each row: rows hold that logit at its greedy token and negative
    /// infinity elsewhere, so only a token and a float per row leave the
    /// device.
    pub fn run_top1(
        &self,
        state: &mut VulkanState,
        tokens: &[u32],
        all_rows: bool,
    ) -> kinetic_vulkan::Result<Forward> {
        self.top1(state, tokens, all_rows, true)
    }

    fn top1(
        &self,
        state: &mut VulkanState,
        tokens: &[u32],
        all_rows: bool,
        read_hidden: bool,
    ) -> kinetic_vulkan::Result<Forward> {
        let out = self.forward(state, tokens, all_rows, Head::Greedy, read_hidden)?;
        let vocab = self.n_vocab();
        let mut logits = vec![f32::NEG_INFINITY; out.greedy.len() * vocab];
        for (row, (&t, &v)) in out.greedy.iter().zip(&out.top).enumerate() {
            logits[row * vocab + t as usize] = v;
        }
        Ok(Forward {
            logits,
            hidden: out.hidden,
        })
    }

    /// Advances the sequence and returns the normalized hidden state of every token.
    pub fn advance(
        &self,
        state: &mut VulkanState,
        tokens: &[u32],
    ) -> kinetic_vulkan::Result<Vec<f32>> {
        Ok(self.forward(state, tokens, false, Head::None, true)?.hidden)
    }

    /// Advances the sequence, leaving its outputs on the device.
    pub fn advance_state(
        &self,
        state: &mut VulkanState,
        tokens: &[u32],
    ) -> kinetic_vulkan::Result<()> {
        self.forward(state, tokens, false, Head::None, false)
            .map(|_| ())
    }

    fn last_logits(
        &self,
        state: &mut VulkanState,
        tokens: &[u32],
    ) -> kinetic_vulkan::Result<Vec<f32>> {
        Ok(self
            .forward(state, tokens, false, Head::Logits, false)?
            .logits)
    }

    /// Marks the current length so a later [`VulkanModel::rollback`] can
    /// return to any point after it. At most [`MAX_BATCH`] tokens may run
    /// between the two.
    pub fn checkpoint(&self, state: &mut VulkanState) -> kinetic_vulkan::Result<()> {
        state.mark_is_live = false;
        if let Some(start) = state.checkpoint {
            self.rollback(state, state.pos - start)?;
        }
        state.checkpoint = Some(state.pos);
        Ok(())
    }

    /// Keeps the first `keep` tokens run since the checkpoint and discards
    /// the rest, leaving the state exactly as if they had never run.
    pub fn rollback(&self, state: &mut VulkanState, keep: usize) -> kinetic_vulkan::Result<()> {
        let start = state
            .checkpoint
            .take()
            .expect("rollback without a checkpoint");
        assert!(
            start + keep <= state.pos,
            "cannot keep more tokens than were run"
        );
        if let Some(replay) = state.replay.as_ref().filter(|_| keep > 0) {
            state.decode.work.batch.set_replay(start, start + keep)?;
            replay.launch()?;
        }
        state.pos = start + keep;
        Ok(())
    }

    fn check(&self, state: &VulkanState, tokens: &[u32]) -> kinetic_vulkan::Result<()> {
        if tokens.is_empty() {
            return Err(kinetic_vulkan::Error::Shape("empty batch".into()));
        }
        self.check_tokens(tokens)?;
        self.check_length(state, tokens.len())
    }

    fn check_tokens(&self, tokens: &[u32]) -> kinetic_vulkan::Result<()> {
        let vocab = self.n_vocab();
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(kinetic_vulkan::Error::Shape(format!(
                "token {t} is not below {vocab}"
            )));
        }
        Ok(())
    }

    fn check_length(&self, state: &VulkanState, count: usize) -> kinetic_vulkan::Result<()> {
        let since = state.checkpoint.map(|start| state.pos - start);
        let msg = if state.pos.saturating_add(count) > self.context {
            format!(
                "{} tokens past a context of {}",
                state.pos.saturating_add(count),
                self.context
            )
        } else if since.is_some_and(|s| s + count > MAX_BATCH) {
            format!("more than {MAX_BATCH} tokens between a checkpoint and its rollback")
        } else {
            return Ok(());
        };
        Err(kinetic_vulkan::Error::Shape(msg))
    }

    fn forward(
        &self,
        state: &mut VulkanState,
        tokens: &[u32],
        all_rows: bool,
        output: Head,
        read_hidden: bool,
    ) -> kinetic_vulkan::Result<Output> {
        self.check(state, tokens)?;
        self.forward_input(state, Input::Tokens(tokens), all_rows, output, read_hidden)
    }

    fn forward_input(
        &self,
        state: &mut VulkanState,
        input: Input<'_>,
        all_rows: bool,
        output: Head,
        read_hidden: bool,
    ) -> kinetic_vulkan::Result<Output> {
        state.mark_is_live = false;
        let count = input.len();
        let (d, vocab) = (self.n_embd, self.n_vocab());
        let mut out = Output {
            greedy: Vec::new(),
            top: Vec::new(),
            hidden: Vec::with_capacity(if read_hidden { count * d } else { 0 }),
            logits: Vec::new(),
        };
        let shift = state.rope_shift();
        let rope_start = state.pos - shift;
        let mut offset = 0;
        while offset < count {
            let remaining = count - offset;
            // Tokens whose rows are not each wanted, and that no draft may
            // be rolled back over, are prompt processing, which takes them
            // in passes as large as it can. Prompt passes on the matrix
            // units give their own bits, so there every token of a prompt
            // takes one, and only those; a prompt whose every row is wanted
            // takes one pass per token, since a prompt pass keeps the head
            // rows of its last token only.
            let prompt = !state.prompt_passes.is_empty()
                && state.checkpoint.is_none()
                && match self.matrix {
                    true => state.prompt,
                    false => !all_rows && remaining >= PROMPT_MIN,
                };
            let mut n = remaining.min(match (prompt, all_rows) {
                (true, true) => 1,
                (true, false) => state
                    .prompt_passes
                    .last()
                    .expect("prompt is enabled")
                    .work
                    .batch
                    .rows(),
                (false, _) => MAX_BATCH,
            });
            let (long_at, has_long) = if prompt {
                (PLANAR_KV_START, self.planar_kv.is_some())
            } else {
                (SPLIT_KV_MIN_CONTEXT - 1, state.decode.long.is_some())
            };
            if has_long && state.pos < long_at {
                // Drafts follow the same graph boundary as single-token
                // decoding. A mixed prompt graph can score both ranges.
                let before = long_at - state.pos;
                if n > before {
                    let mixed = prompt
                        && state
                            .prompt_passes
                            .iter()
                            .find(|p| p.work.batch.rows() >= n)
                            .is_some_and(|p| p.mixed_prefix);
                    if !mixed {
                        n = before;
                    }
                }
            }
            let end = offset + n;
            let head: Range<usize> = match (output, all_rows, end == count) {
                (Head::None, _, _) | (_, false, false) => n..n,
                (_, true, _) => 0..n,
                (_, false, true) => n - 1..n,
            };
            // the smallest prompt pass that holds them
            let pass = prompt
                .then(|| {
                    state
                        .prompt_passes
                        .iter_mut()
                        .find(|p| p.work.batch.rows() >= n)
                })
                .flatten();
            let (pass, head_batch) = match pass {
                Some(pass) => (pass, Some(&mut state.decode.work.batch)),
                None => (&mut state.decode, None),
            };
            let Pass {
                work: w,
                regular,
                long,
                ..
            } = pass;
            let graphs = if state.pos >= long_at {
                long.as_mut().unwrap_or(regular)
            } else {
                regular
            };
            w.batch.set(n, state.pos, head.clone(), state.checkpoint)?;
            match input {
                Input::Image { width, .. } if self.grid_rope => {
                    self.ropes
                        .fill_image(&mut w.batch, rope_start, width, offset, n);
                }
                _ => self.ropes.fill(&mut w.batch, rope_start + offset, n),
            }
            let x = &mut w.embedded.as_mut_slice()[..n * d];
            match input {
                Input::Tokens(tokens) if prompt && n > PROMPT_SHORT => {
                    const TOKENS_PER_JOB: usize = 16;
                    let (embedding, scale) = (&self.embd, self.embd_scale);
                    tokens[offset..end]
                        .par_chunks(TOKENS_PER_JOB)
                        .zip(x.par_chunks_mut(TOKENS_PER_JOB * d))
                        .for_each(|(tokens, values)| embed_into(embedding, scale, tokens, values));
                }
                Input::Tokens(tokens) => {
                    embed_into(&self.embd, self.embd_scale, &tokens[offset..end], x);
                }
                Input::Image { rows, .. } => x.copy_from_slice(&rows[offset * d..end * d]),
            }
            if let (Some(o), Some(s)) = (&self.offload, &mut graphs.segments) {
                o.run(&self.gpu, &self.layers, s, w, n)?;
            }
            let last_graph = match (head.len(), output, read_hidden) {
                (1, Head::Greedy, false) => graphs.last_greedy.as_ref(),
                (1, Head::Logits, false) => Some(&graphs.last_logits),
                _ => None,
            };
            if let Some(graph) = last_graph {
                if let Some(batch) = head_batch.filter(|_| graphs.last_uses_decode) {
                    let pos = state.pos + head.start;
                    batch.set(1, pos, 0..1, None)?;
                    self.ropes.fill(batch, pos - shift, 1);
                }
                graphs.state.launch_then(graph)?;
            } else {
                match (head.len(), output, read_hidden) {
                    (0, _, false) => graphs.state.launch()?,
                    (0, _, true) => graphs.state.launch_then(&graphs.hidden)?,
                    (rows, Head::Logits, _) => {
                        graphs.launch_logits(w, &self.gpu.device, vocab, rows)?
                    }
                    _ => graphs.greedy.launch()?,
                }
            }

            if output == Head::Greedy {
                for pair in w.greedy.as_slice()[..2 * head.len()].chunks_exact(2) {
                    out.greedy.push(pair[0]);
                    out.top.push(f32::from_bits(pair[1]));
                }
            }
            if read_hidden {
                out.hidden.extend_from_slice(&w.hidden.as_slice()[..n * d]);
            }
            if output == Head::Logits {
                let rows = &w.logits_host.as_slice()[..head.len() * vocab];
                out.logits.extend_from_slice(rows);
            }
            state.pos += n;
            offset = end;
        }
        if let Input::Image { width, height, .. } = input {
            if self.grid_rope {
                state
                    .image_shifts
                    .push((state.pos, shift + count - width.max(height)));
            }
        }
        Ok(out)
    }
}
