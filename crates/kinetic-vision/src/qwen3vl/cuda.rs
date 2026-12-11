//! The Qwen3-VL vision transformer on a CUDA device: the same steps as on
//! the CPU, with matrix products and attention on the device.

use std::{collections::VecDeque, rc::Rc};

use kinetic_cuda::{
    Context, Device, DeviceBuffer, DeviceMatrix, GemvInput, Graph, Kernels, Stream, VisionKernels,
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
    input: GemvInput,
    residual: DeviceBuffer<f32>,
    normalized: GemvInput,
    activated: GemvInput,
    qkv: DeviceBuffer<f32>,
    projected: DeviceBuffer<f32>,
    merged: GemvInput,
    merger_hidden: DeviceBuffer<f32>,
    output: DeviceBuffer<f32>,
}

impl ImageWork {
    fn new(
        ctx: &Rc<Context>,
        host: &Qwen3Vl<'_>,
        size: (usize, usize),
        ff: usize,
    ) -> kinetic_cuda::Result<Self> {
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
        let merge = host.merge * host.merge;
        let (tokens, merged) = (n / merge, d * merge);

        Ok(Self {
            replay: Replay::Unrecorded,
            size,
            grid,
            extra: DeviceBuffer::from_slice(ctx, &extra)?,
            rotary_positions: DeviceBuffer::from_slice(ctx, &rotary)?,
            input: GemvInput::batch(ctx, 3 * p * p, n)?,
            residual: DeviceBuffer::new(ctx, n * d)?,
            normalized: GemvInput::batch(ctx, d, n)?,
            activated: GemvInput::batch(ctx, ff, n)?,
            qkv: DeviceBuffer::new(ctx, n * 3 * d)?,
            projected: DeviceBuffer::new(ctx, n * ff.max(d))?,
            merged: GemvInput::batch(ctx, merged, tokens)?,
            merger_hidden: DeviceBuffer::new(ctx, tokens * merged)?,
            output: DeviceBuffer::new(ctx, tokens * host.n_embd_out())?,
        })
    }

    fn size_bytes(&self) -> usize {
        let floats = [
            &self.extra,
            &self.residual,
            &self.qkv,
            &self.projected,
            &self.merger_hidden,
            &self.output,
        ]
        .iter()
        .map(|buffer| buffer.len())
        .sum::<usize>();
        floats * size_of::<f32>()
            + self.rotary_positions.len() * size_of::<u32>()
            + self.input.size_bytes()
            + self.normalized.size_bytes()
            + self.activated.size_bytes()
            + self.merged.size_bytes()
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
        let allocate =
            |this: &Self| ImageWork::new(&this.ctx, &this.host, size, this.blocks[0].up.w.rows());
        let work = match allocate(self) {
            Err(kinetic_cuda::Error::Cuda { code: 2, .. }) if !self.workspaces.is_empty() => {
                // CUDA_ERROR_OUT_OF_MEMORY: free retained arrays and retry
                // with only the workspace the current image needs.
                self.workspaces.clear();
                allocate(self)?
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
        work.input.upload(&self.kernels, &rows, s)?;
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
        Ok(Embeddings {
            rows: work.output.to_vec()?,
            width: pixels.width / token,
            height: pixels.height / token,
        })
    }

    fn queue(&self, work: &mut ImageWork) -> kinetic_cuda::Result<()> {
        let host = &self.host;
        let (k, v, s) = (&self.kernels, &self.vision, &self.stream);
        let (d, heads) = (host.n_embd, host.n_head);
        let hd = d / heads;
        let n = work.grid.len();

        k.gemv_rows(&self.patch, d, &work.input, 0..n, &mut work.residual, s)?;
        v.residual(&mut work.residual, Some(&work.extra), None, (n * d, d), s)?;
        for b in &self.blocks {
            v.layer_norm(
                k,
                &work.residual,
                (&b.norm1.w, &b.norm1.b),
                b.norm1.eps,
                (n, d),
                &mut work.normalized,
                s,
            )?;
            v.matmul(k, &b.qkv.w, &work.normalized, n, &mut work.qkv, s)?;
            v.residual(&mut work.qkv, None, Some(&b.qkv.b), (n * 3 * d, 3 * d), s)?;
            v.rope_2d(
                &mut work.qkv,
                &work.rotary_positions,
                (n, heads, hd),
                ROPE_BASE,
                false,
                s,
            )?;
            v.attention(k, &work.qkv, (n, heads, hd), &mut work.normalized, s)?;
            v.matmul(k, &b.out.w, &work.normalized, n, &mut work.projected, s)?;
            v.residual(
                &mut work.residual,
                Some(&work.projected),
                Some(&b.out.b),
                (n * d, d),
                s,
            )?;

            v.layer_norm(
                k,
                &work.residual,
                (&b.norm2.w, &b.norm2.b),
                b.norm2.eps,
                (n, d),
                &mut work.normalized,
                s,
            )?;
            v.matmul(k, &b.up.w, &work.normalized, n, &mut work.projected, s)?;
            v.bias(k, &work.projected, &b.up.b, true, n, &mut work.activated, s)?;
            v.matmul(k, &b.down.w, &work.activated, n, &mut work.projected, s)?;
            v.residual(
                &mut work.residual,
                Some(&work.projected),
                Some(&b.down.b),
                (n * d, d),
                s,
            )?;
        }

        let norm = &self.post_norm;
        let tokens = work.merged.capacity();
        v.layer_norm(
            k,
            &work.residual,
            (&norm.w, &norm.b),
            norm.eps,
            (n, d),
            &mut work.merged,
            s,
        )?;
        let [m0, m1] = &self.merger;
        v.matmul(k, &m0.w, &work.merged, tokens, &mut work.merger_hidden, s)?;
        v.bias(
            k,
            &work.merger_hidden,
            &m0.b,
            true,
            tokens,
            &mut work.merged,
            s,
        )?;
        let n_out = m1.w.rows();
        v.matmul(k, &m1.w, &work.merged, tokens, &mut work.output, s)?;
        v.residual(
            &mut work.output,
            None,
            Some(&m1.b),
            (tokens * n_out, n_out),
            s,
        )
    }
}
