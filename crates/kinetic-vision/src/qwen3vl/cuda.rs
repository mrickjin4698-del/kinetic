//! The Qwen3-VL vision transformer on a CUDA device: the same steps as on
//! the CPU, with matrix products and attention on the device.

use std::{collections::VecDeque, rc::Rc};

use kinetic_cuda::{
    Context, Device, DeviceBuffer, DeviceMatrix, Graph, Kernels, Stream, VisionInput,
    VisionKernels, VisionOp,
};
use kinetic_quant::Matrix;

use super::{Qwen3Vl, ROPE_BASE};
use crate::device::{cuda_error, f16_matrix, to_f32, upload_matrix};
use crate::ops::{add, patches, LayerNorm, Linear};
use crate::{CudaProjector, Embeddings, Error, Pixels, Projector};

/// Keep a workspace for the frame and another for its crop when both fit.
/// Larger images can use a temporary workspace.
const MAX_WORKSPACES: usize = 2;
const MAX_WORKSPACE_BYTES: usize = 384 * 1024 * 1024;

struct DeviceLinear {
    w: DeviceMatrix,
    b: DeviceBuffer<f32>,
}

impl DeviceLinear {
    fn upload(ctx: &Rc<Context>, w: &Matrix, b: &[f32]) -> Result<Self, Error> {
        Ok(Self {
            w: upload_matrix(ctx, w)?,
            b: DeviceBuffer::from_slice(ctx, b).map_err(cuda_error)?,
        })
    }

    /// Extends the feed-forward pair with zero channels to align its
    /// activations for CUDA, keeping the existing weight representation.
    fn upload_padded(
        ctx: &Rc<Context>,
        layer: &Linear,
        rows: usize,
        cols: usize,
    ) -> Result<Self, Error> {
        let w = &layer.w;
        if (rows, cols) == (w.rows, w.cols) {
            return Self::upload(ctx, w, &layer.b);
        }

        let row_bytes = cols / w.ty.block_len() * w.ty.block_bytes();
        let mut weights = vec![0; rows * row_bytes];
        for (row, source) in weights
            .chunks_exact_mut(row_bytes)
            .zip(w.data.chunks_exact(w.row_bytes()))
        {
            row[..source.len()].copy_from_slice(source);
        }
        let mut bias = layer.b.clone();
        bias.resize(rows, 0.0);
        Self::upload(ctx, &Matrix::new(w.ty, &weights, rows, cols), &bias)
    }
}

struct DeviceNorm {
    w: DeviceBuffer<f32>,
    b: DeviceBuffer<f32>,
    eps: f32,
}

impl DeviceNorm {
    fn apply<'a>(&'a self, x: &'a DeviceBuffer<f32>) -> VisionOp<'a> {
        VisionOp::LayerNorm {
            x,
            weight: &self.w,
            bias: &self.b,
            eps: self.eps,
        }
    }
}

struct DeviceBlock {
    norm1: DeviceNorm,
    qkv: DeviceLinear,
    out: DeviceLinear,
    norm2: DeviceNorm,
    up: DeviceLinear,
    down: DeviceLinear,
}

struct CudaQwen3Vl<'a> {
    workspaces: VecDeque<ImageWork>,
    host: Qwen3Vl<'a>,
    ctx: Rc<Context>,
    stream: Stream,
    kernels: Kernels,
    vision: VisionKernels,
    /// Both temporal slices of the patch embedding summed: a still image
    /// feeds them the same pixels.
    patch: DeviceMatrix,
    blocks: Vec<DeviceBlock>,
    post_norm: DeviceNorm,
    merger: [DeviceLinear; 2],
}

enum Replay {
    Unrecorded,
    Ready(Graph),
    Unavailable,
}

struct ImageWork {
    // Drop recorded work before the buffers it references.
    replay: Replay,
    size: (usize, usize),
    grid: Vec<(usize, usize)>,
    extra: DeviceBuffer<f32>,
    rotary_positions: DeviceBuffer<u32>,
    residual: DeviceBuffer<f32>,
    // Each projection consumes the previous activation before the
    // next one is written. Both allocations keep stable graph addresses.
    activation: VisionInput,
    projected: DeviceBuffer<f32>,
}

impl ImageWork {
    fn new(model: &CudaQwen3Vl<'_>, size: (usize, usize)) -> kinetic_cuda::Result<Self> {
        let (ctx, host) = (&model.ctx, &model.host);
        let ff = model.blocks[0].up.w.rows();
        let weights = std::iter::once(&model.patch)
            .chain(
                model
                    .blocks
                    .iter()
                    .flat_map(|b| [&b.qkv.w, &b.out.w, &b.up.w, &b.down.w]),
            )
            .chain(model.merger.iter().map(|m| &m.w));
        let (width, height) = size;
        let (p, d) = (host.patch, host.n_embd);
        let grid = host.patch_grid(width, height);
        let n = grid.len();
        let columns = width / p;
        let positions = host.positions(columns, height / p);
        let mut extra = vec![0.0; n * d];
        for (row, &(x, y)) in extra.chunks_exact_mut(d).zip(&grid) {
            row.copy_from_slice(&positions[(y * columns + x) * d..][..d]);
            add(row, &host.patch_bias);
        }
        let rotary: Vec<u32> = grid
            .iter()
            .flat_map(|&(x, y)| [y as u32, x as u32])
            .collect();
        let tokens = n / (host.merge * host.merge);

        Ok(Self {
            replay: Replay::Unrecorded,
            size,
            grid,
            extra: DeviceBuffer::from_slice(ctx, &extra)?,
            rotary_positions: DeviceBuffer::from_slice(ctx, &rotary)?,
            residual: DeviceBuffer::new(ctx, n * d)?,
            // The merger folds adjacent patches into wider rows, keeping
            // the same n * d values. QKV needs three times that many.
            activation: VisionInput::new(ctx, n * ff.max(d).max(3 * p * p), weights)?,
            projected: DeviceBuffer::new(ctx, (n * ff.max(3 * d)).max(tokens * host.n_embd_out()))?,
        })
    }

    fn size_bytes(&self) -> usize {
        let floats = self.extra.len() + self.residual.len() + self.projected.len();
        floats * size_of::<f32>()
            + self.rotary_positions.len() * size_of::<u32>()
            + self.activation.size_bytes()
    }
}

/// Uploads `host` to the first CUDA device.
pub fn upload(host: Qwen3Vl<'_>) -> Result<Box<dyn CudaProjector + '_>, Error> {
    let ctx = Context::new(Device::get(0).map_err(cuda_error)?).map_err(cuda_error)?;
    let vector = |v: &[f32]| DeviceBuffer::from_slice(&ctx, v).map_err(cuda_error);
    let linear = |l: &Linear| DeviceLinear::upload(&ctx, &l.w, &l.b);
    let norm = |n: &LayerNorm| -> Result<DeviceNorm, Error> {
        Ok(DeviceNorm {
            w: vector(&n.w)?,
            b: vector(&n.b)?,
            eps: n.eps,
        })
    };
    let [p0, p1] = &host.patch_embd;
    let mut summed = to_f32(p0)?;
    add(&mut summed, &to_f32(p1)?);
    let patch = f16_matrix(&ctx, &summed, p0.rows, p0.cols)?;
    let blocks = host
        .blocks
        .iter()
        .map(|b| {
            // GemvInput requires rows of activations to be a multiple of 32.
            let ff = b.up.w.rows.next_multiple_of(32);
            Ok(DeviceBlock {
                norm1: norm(&b.norm1)?,
                qkv: linear(&b.qkv)?,
                out: linear(&b.out)?,
                norm2: norm(&b.norm2)?,
                up: DeviceLinear::upload_padded(&ctx, &b.up, ff, b.up.w.cols)?,
                down: DeviceLinear::upload_padded(&ctx, &b.down, b.down.w.rows, ff)?,
            })
        })
        .collect::<Result<_, Error>>()?;
    let post_norm = norm(&host.post_norm)?;
    let merger = [linear(&host.merger[0])?, linear(&host.merger[1])?];
    Ok(Box::new(CudaQwen3Vl {
        host,
        stream: Stream::new(&ctx).map_err(cuda_error)?,
        kernels: Kernels::load(&ctx).map_err(cuda_error)?,
        vision: VisionKernels::load(&ctx).map_err(cuda_error)?,
        patch,
        blocks,
        post_norm,
        merger,
        workspaces: VecDeque::new(),
        ctx,
    }))
}

impl CudaProjector for CudaQwen3Vl<'_> {
    fn encode(&mut self, pixels: &Pixels) -> Result<Embeddings, Error> {
        let token = self.host.patch * self.host.merge;
        if !pixels.width.is_multiple_of(token) || !pixels.height.is_multiple_of(token) {
            return Err(Error(format!(
                "image of {}x{} is not a multiple of {token} pixels a side",
                pixels.width, pixels.height
            )));
        }
        let size = (pixels.width, pixels.height);
        let (mut work, reused) = self.workspace(size).map_err(cuda_error)?;
        let image = self.run(pixels, &mut work, reused).map_err(cuda_error)?;
        self.retain_workspace(work);
        Ok(image)
    }
}

impl CudaQwen3Vl<'_> {
    fn workspace(&mut self, size: (usize, usize)) -> kinetic_cuda::Result<(ImageWork, bool)> {
        if let Some(index) = self.workspaces.iter().position(|work| work.size == size) {
            return Ok((
                self.workspaces.remove(index).expect("cached workspace"),
                true,
            ));
        }
        let work = match ImageWork::new(self, size) {
            Err(kinetic_cuda::Error::Cuda { code: 2, .. }) if !self.workspaces.is_empty() => {
                // CUDA_ERROR_OUT_OF_MEMORY: free retained arrays and retry
                // with only the workspace the current image needs.
                self.workspaces.clear();
                ImageWork::new(self, size)?
            }
            result => result?,
        };
        Ok((work, false))
    }

    fn retain_workspace(&mut self, work: ImageWork) {
        let bytes = work.size_bytes();
        if bytes > MAX_WORKSPACE_BYTES {
            return;
        }
        let mut retained: usize = self.workspaces.iter().map(ImageWork::size_bytes).sum();
        while self.workspaces.len() >= MAX_WORKSPACES || retained + bytes > MAX_WORKSPACE_BYTES {
            let oldest = self.workspaces.pop_front().expect("workspace to evict");
            retained -= oldest.size_bytes();
        }
        self.workspaces.push_back(work);
    }

    fn run(
        &self,
        pixels: &Pixels,
        work: &mut ImageWork,
        reused: bool,
    ) -> kinetic_cuda::Result<Embeddings> {
        let s = &self.stream;
        let rows = patches(pixels, self.host.patch, &work.grid);
        work.activation.upload(&self.kernels, &rows, s)?;
        if reused && matches!(work.replay, Replay::Unrecorded) {
            // Only a recurring grid merits capture. Uploads stay outside
            // the graph and replace the pixels in the same input buffer.
            work.replay = match s.capture(|| self.queue(work)) {
                Ok(graph) => Replay::Ready(graph),
                Err(_) => Replay::Unavailable,
            };
        }
        match &work.replay {
            Replay::Ready(graph) => graph.launch(s)?,
            _ => self.queue(work)?,
        }
        s.synchronize()?;
        let token = self.host.patch * self.host.merge;
        let (width, height) = (pixels.width / token, pixels.height / token);
        let mut rows = vec![0.0; width * height * self.host.n_embd_out()];
        work.projected.copy_range_to(0, &mut rows)?;
        Ok(Embeddings {
            rows,
            width,
            height,
        })
    }

    fn queue(&self, work: &mut ImageWork) -> kinetic_cuda::Result<()> {
        let host = &self.host;
        let (k, v, s) = (&self.kernels, &self.vision, &self.stream);
        let (d, heads) = (host.n_embd, host.n_head);
        let hd = d / heads;
        let n = work.grid.len();

        let input = &mut work.activation;
        let x = &mut work.residual;
        let y = &mut work.projected;
        v.project(k, input, VisionOp::Patches, &self.patch, n, x, s)?;
        v.residual(x, Some(&work.extra), None, (n * d, d), s)?;
        for b in &self.blocks {
            v.project(k, input, b.norm1.apply(x), &b.qkv.w, n, y, s)?;
            v.residual(y, None, Some(&b.qkv.b), (n * 3 * d, 3 * d), s)?;
            v.rope_2d(
                y,
                &work.rotary_positions,
                (n, heads, hd),
                ROPE_BASE,
                false,
                s,
            )?;
            v.project(k, input, VisionOp::Attention { heads }, &b.out.w, n, y, s)?;
            v.residual(x, Some(y), Some(&b.out.b), (n * d, d), s)?;

            v.project(k, input, b.norm2.apply(x), &b.up.w, n, y, s)?;
            v.project(
                k,
                input,
                VisionOp::Gelu { bias: &b.up.b },
                &b.down.w,
                n,
                y,
                s,
            )?;
            v.residual(x, Some(y), Some(&b.down.b), (n * d, d), s)?;
        }

        let [m0, m1] = &self.merger;
        let tokens = n / (host.merge * host.merge);
        v.project(k, input, self.post_norm.apply(x), &m0.w, tokens, y, s)?;
        v.project(
            k,
            input,
            VisionOp::Gelu { bias: &m0.b },
            &m1.w,
            tokens,
            y,
            s,
        )?;
        let n_out = m1.w.rows();
        v.residual(y, None, Some(&m1.b), (tokens * n_out, n_out), s)
    }
}
