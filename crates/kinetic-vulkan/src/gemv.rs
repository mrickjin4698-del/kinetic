use std::rc::Rc;

use kinetic_quant::{Matrix, TensorType};

use crate::batch::Batch;
use crate::commands::Commands;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::kernels::{Kernels, MAX_GROUPS};
use crate::layout::device_layout;
use crate::matrix_scratch::MatrixScratch;
#[cfg(not(metal_driver))]
use crate::matrix_tile::{MATRIX_NARROW_TILE, MATRIX_TILE, MATRIX_WIDE_TILE};
use crate::memory::{Allocation, DeviceBuffer};
use crate::pipeline::Kernel;

/// Rows per workgroup; each row gets one subgroup of 32.
#[cfg(not(metal_driver))]
const ROWS_PER_GROUP: usize = 4;
/// Rows per workgroup of the GEMV kernels in `shaders/metal`: four
/// subgroups of 32, each taking a tile of four rows.
#[cfg(metal_driver)]
const ROWS_PER_GROUP: usize = 16;
/// Rows per workgroup of the GEMV kernels of the other types, which take a
/// row per subgroup on Metal too.
#[cfg(metal_driver)]
const ONE_ROW_PER_GROUP: usize = 4;
/// Rows per workgroup of the kernels for many tokens in `shaders/metal`:
/// four subgroups of two rows.
#[cfg(metal_driver)]
const MANY_ROWS_PER_GROUP: usize = 8;
/// Rows per workgroup of experts.wgsl, on every driver.
const ROWS_PER_EXPERT_GROUP: usize = 4;
/// Elements per scale in the int8 copy of the input.
const Q8_BLOCK: usize = 32;
/// Invocations per workgroup of quantize_q8.wgsl, one per block of 32.
const QUANTIZE_THREADS: usize = 64;
/// Invocations per workgroup of head_input.wgsl.
const HEAD_INPUT_THREADS: usize = 128;

/// Elements per kernel block for each type with a GEMV kernel.
pub(crate) fn block_len(ty: TensorType) -> Option<usize> {
    Some(match ty {
        TensorType::F32 => 4,
        TensorType::F16 => 8,
        TensorType::Q8_0 | TensorType::IQ4NL => 32,
        TensorType::NVFP4 => 64,
        TensorType::Q3K
        | TensorType::Q4K
        | TensorType::Q5K
        | TensorType::Q6K
        | TensorType::IQ2XS
        | TensorType::IQ2S
        | TensorType::IQ3XXS
        | TensorType::IQ3S => 256,
        _ => return None,
    })
}

/// Whether weights of type `ty` have GEMV and expert kernels.
pub fn has_kernel(ty: TensorType) -> bool {
    block_len(ty).is_some()
}

/// A weight matrix in device memory, laid out for the GEMV kernels.
pub struct DeviceMatrix {
    pub(crate) ty: TensorType,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) bytes: usize,
    pub(crate) data: DeviceBuffer<u8>,
}

impl DeviceMatrix {
    /// Copies `m` to the device. Fails for types without a GEMV kernel and
    /// for row lengths that are not a multiple of 32.
    pub fn upload(device: &Rc<Device>, m: &Matrix) -> Result<DeviceMatrix> {
        let Some(block) = block_len(m.ty) else {
            return Err(Error::Unsupported(m.ty));
        };
        let blocks = m.rows.checked_mul(m.cols / block);
        if !m.cols.is_multiple_of(Q8_BLOCK) || blocks.is_none_or(|b| u32::try_from(b).is_err()) {
            return Err(Error::Shape(format!(
                "{}x{} matrix: columns must be a multiple of {Q8_BLOCK} and blocks fit in 32 bits",
                m.rows, m.cols
            )));
        }
        let mut data = device_layout(m).into_owned();
        // Kernels read whole 16-byte words, also of the last plane.
        data.resize(data.len().next_multiple_of(16), 0);
        Ok(DeviceMatrix {
            ty: m.ty,
            rows: m.rows,
            cols: m.cols,
            bytes: m.data.len(),
            data: DeviceBuffer::from_slice(device, &data)?,
        })
    }

    pub fn ty(&self) -> TensorType {
        self.ty
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Bytes of weights, which a GEMV reads once.
    pub fn size_bytes(&self) -> usize {
        self.bytes
    }
}

/// Rows of GEMV input vectors, kept both as f32 for float weights and
/// quantized to int8 in blocks of 32 for quantized weights.
pub struct GemvInput {
    width: usize,
    x: DeviceBuffer<f32>,
    qs: DeviceBuffer<i8>,
    ds: DeviceBuffer<f32>,
}

impl GemvInput {
    /// One input of `len` elements; `len` must be a multiple of 32.
    pub fn new(device: &Rc<Device>, len: usize) -> Result<GemvInput> {
        GemvInput::batch(device, len, 1)
    }

    /// `rows` inputs of `width` elements each; `width` must be a multiple
    /// of 32.
    pub fn batch(device: &Rc<Device>, width: usize, rows: usize) -> Result<GemvInput> {
        let len = width
            .checked_mul(rows)
            .filter(|&l| u32::try_from(l).is_ok());
        let Some(len) = len.filter(|_| width.is_multiple_of(Q8_BLOCK)) else {
            return Err(Error::Shape(format!(
                "GEMV input of {rows} rows of {width} is not a 32-bit multiple of {Q8_BLOCK}"
            )));
        };
        Ok(GemvInput {
            width,
            x: DeviceBuffer::new(device, len)?,
            qs: DeviceBuffer::new(device, len)?,
            ds: DeviceBuffer::new(device, 2 * len / Q8_BLOCK)?,
        })
    }

    /// Elements of one input.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Inputs held.
    pub fn rows(&self) -> usize {
        self.x.len() / self.width.max(1)
    }

    /// All elements of all rows.
    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// The f32 values, row after row.
    pub fn values(&self) -> &DeviceBuffer<f32> {
        &self.x
    }

    /// The three buffers a kernel writes the input to, at consecutive
    /// bindings in this order.
    pub(crate) fn outputs(&self) -> [&Rc<Allocation>; 3] {
        [
            self.x.allocation(),
            self.qs.allocation(),
            self.ds.allocation(),
        ]
    }

    /// Copies `x` to the device now and records its quantization in
    /// `commands`, which runs at submit: a second upload before then
    /// replaces the first.
    pub fn upload(&mut self, kernels: &Kernels, x: &[f32], commands: &mut Commands) -> Result<()> {
        self.x.copy_from(x)?;
        self.record_quantize(kernels, commands)
    }

    /// Records the quantization of every row from the f32 values.
    pub fn record_quantize(&self, kernels: &Kernels, commands: &mut Commands) -> Result<()> {
        let blocks = self.x.len() / Q8_BLOCK;
        let groups = blocks.div_ceil(QUANTIZE_THREADS);
        if groups > MAX_GROUPS as usize {
            return Err(Error::Shape(format!(
                "GEMV input of {} elements is too long to quantize",
                self.x.len()
            )));
        }
        // SAFETY: matches quantize_q8.wgsl: x, qs and ds at bindings 0..2
        // and the block count; it touches `blocks` blocks of each.
        unsafe {
            commands.dispatch(
                &kernels.quantize_q8,
                &[
                    self.x.allocation(),
                    self.qs.allocation(),
                    self.ds.allocation(),
                ],
                &[blocks as u32],
                [groups as u32, 1, 1],
            )
        };
        Ok(())
    }

    /// The int8 values: element `i` is `quantized[i] * d` of its block.
    pub fn quantized(&self) -> &DeviceBuffer<i8> {
        &self.qs
    }

    /// Per block of 32, interleaved: the scale `d` and `d` times the sum of
    /// the block's int8 values.
    pub fn block_scales(&self) -> &DeviceBuffer<f32> {
        &self.ds
    }
}

/// Which input rows a batched GEMV multiplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    /// Every token of the batch.
    Tokens,
    /// The rows the output head runs on; see [`Batch::set`].
    Head,
}

/// Where a batched GEMV writes: output row `t` starts at element
/// `t * stride + offset` of the output buffer.
#[derive(Clone, Copy, Debug)]
pub struct Out {
    pub stride: usize,
    pub offset: usize,
}

impl Kernels {
    /// Copies a batch's single head row to row zero of smaller buffers.
    /// Both the residual and the three normalized input planes keep their bits.
    pub fn copy_head_input(
        &self,
        batch: &Batch,
        residual: &DeviceBuffer<f32>,
        input: &GemvInput,
        out_residual: &DeviceBuffer<f32>,
        out: &GemvInput,
        commands: &mut Commands,
    ) -> Result<()> {
        let width = input.width();
        let fits = width != 0
            && out.width() == width
            && input.rows() >= batch.rows()
            && residual.len() / width >= batch.rows()
            && out.rows() != 0
            && out_residual.len() >= width
            && width.div_ceil(HEAD_INPUT_THREADS) <= MAX_GROUPS as usize;
        let [x, qs, ds] = input.outputs();
        let [ox, oqs, ods] = out.outputs();
        let src = [residual.allocation(), x, qs, ds];
        let dst = [out_residual.allocation(), ox, oqs, ods];
        let distinct = dst
            .iter()
            .enumerate()
            .all(|(i, &a)| !src.iter().chain(&dst[..i]).any(|&b| Rc::ptr_eq(a, b)));
        if !fits || !distinct {
            return Err(Error::Shape(format!(
                "head input of {width} elements and {} rows",
                batch.rows()
            )));
        }
        commands.independent(|commands| {
            for (i, [first, second]) in [[width, width], [width / 4, width / Q8_BLOCK * 2]]
                .into_iter()
                .enumerate()
            {
                let at = i * 2;
                // SAFETY: the batch selects a row within its checked capacity.
                // Each dispatch copies two planes into distinct destination
                // buffers, with lengths in four-byte words.
                unsafe {
                    commands.dispatch(
                        &self.head_input,
                        &[
                            batch.device().allocation(),
                            src[at],
                            src[at + 1],
                            dst[at],
                            dst[at + 1],
                        ],
                        &[first as u32, second as u32],
                        [first.max(second).div_ceil(HEAD_INPUT_THREADS) as u32, 1, 1],
                    )
                };
            }
            Ok(())
        })
    }

    /// Records `y = w x` in `commands`.
    pub fn gemv(
        &self,
        w: &DeviceMatrix,
        x: &GemvInput,
        y: &DeviceBuffer<f32>,
        commands: &mut Commands,
    ) -> Result<()> {
        if x.len() != w.cols || y.len() != w.rows {
            return Err(Error::Shape(format!(
                "GEMV of a {}x{} matrix with {} inputs into {} outputs",
                w.rows,
                w.cols,
                x.len(),
                y.len()
            )));
        }
        let out = Out {
            stride: w.rows,
            offset: 0,
        };
        // SAFETY: the shapes were checked above, and the batch of one
        // input selects its only row either way.
        unsafe { self.record_gemv(w, x, y, out, false, false, &self.single, commands) }
    }

    /// Records `y = w x` for the rows of `x` that `batch` and `rows`
    /// choose, written as `out` says.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_rows(
        &self,
        w: &DeviceMatrix,
        x: &GemvInput,
        y: &DeviceBuffer<f32>,
        out: Out,
        rows: Rows,
        batch: &Batch,
        commands: &mut Commands,
    ) -> Result<()> {
        let capacity = match rows {
            Rows::Tokens => batch.rows(),
            Rows::Head => batch.head_rows(),
        };
        Self::check_projection(w, x, y, out, capacity, batch)?;
        self.record_rows(w, x, y, out, rows, batch, None, commands)
    }

    /// Records projections of the token rows of `x` into disjoint slices
    /// of each output row. With scratch, long matrix passes pack `x` once
    /// for all the projections that run on the matrix units.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_projections(
        &self,
        projections: &[(&DeviceMatrix, usize)],
        x: &GemvInput,
        y: &DeviceBuffer<f32>,
        stride: usize,
        batch: &Batch,
        scratch: Option<&MatrixScratch>,
        commands: &mut Commands,
    ) -> Result<()> {
        if projections.is_empty() {
            return Ok(());
        }
        let capacity = batch.rows();
        for (i, &(w, offset)) in projections.iter().enumerate() {
            Self::check_projection(w, x, y, Out { stride, offset }, capacity, batch)?;
            let end = offset + w.rows;
            if projections[i + 1..]
                .iter()
                .any(|&(other, at)| at < end && offset < at.saturating_add(other.rows))
            {
                return Err(Error::Shape("overlapping projection outputs".into()));
            }
        }

        #[cfg(not(metal_driver))]
        let prepared = match (&self.mm_pack, scratch) {
            (Some(kernel), Some(scratch))
                if commands.prompt()
                    && capacity > MATRIX_TILE.1
                    && capacity <= MAX_GROUPS as usize
                    && capacity * (x.width() / 2) <= scratch.values.len()
                    && 2 * capacity <= scratch.scales.len()
                    && projections
                        .iter()
                        .any(|(w, _)| self.matrix_kernels(w.ty).is_some()) =>
            {
                self.pack_input(kernel, x, batch, scratch, commands);
                Some(scratch)
            }
            _ => None,
        };
        #[cfg(metal_driver)]
        let prepared = {
            let _ = scratch;
            None
        };

        commands.independent(|commands| {
            for &(w, offset) in projections {
                self.record_rows(
                    w,
                    x,
                    y,
                    Out { stride, offset },
                    Rows::Tokens,
                    batch,
                    prepared,
                    commands,
                )?;
            }
            Ok(())
        })
    }

    #[cfg(not(metal_driver))]
    fn pack_input(
        &self,
        kernel: &Rc<Kernel>,
        input: &GemvInput,
        batch: &Batch,
        scratch: &MatrixScratch,
        commands: &mut Commands,
    ) {
        // SAFETY: the caller checked the input and scratch shapes. The
        // shader reads the batch count and stops after the active rows.
        unsafe {
            commands.dispatch(
                kernel,
                &[
                    batch.device().allocation(),
                    input.x.allocation(),
                    input.ds.allocation(),
                    scratch.values.allocation(),
                    scratch.scales.allocation(),
                ],
                &[(input.width() / 32) as u32],
                [batch.rows() as u32, 1, 1],
            )
        };
    }

    /// Records the dense feed-forward on the matrix units with packed
    /// activations. Returns false if the shapes need the ordinary path.
    #[allow(clippy::too_many_arguments)]
    pub fn matrix_swiglu(
        &self,
        batch: &Batch,
        gate: &DeviceMatrix,
        up: &DeviceMatrix,
        down: &DeviceMatrix,
        input: &GemvInput,
        projections: &DeviceBuffer<f32>,
        activated: &GemvInput,
        output: &DeviceBuffer<f32>,
        output_stride: usize,
        scratch: Option<&MatrixScratch>,
        commands: &mut Commands,
    ) -> Result<bool> {
        #[cfg(metal_driver)]
        {
            let _ = (
                batch,
                gate,
                up,
                down,
                input,
                projections,
                activated,
                output,
                output_stride,
                scratch,
                commands,
            );
            Ok(false)
        }
        #[cfg(not(metal_driver))]
        {
            use crate::cooperative_matrix2::{NARROW_TILE_INNER, NARROW_TILE_ROWS, TILE};
            let Some((scratch, input_pack)) = scratch.zip(self.mm_pack.as_ref()) else {
                return Ok(false);
            };
            let capacity = batch.rows();
            let width = gate.rows;
            if !commands.prompt()
                || !capacity.is_multiple_of(TILE.1)
                || capacity > MAX_GROUPS as usize
                || up.ty != gate.ty
                || up.rows != width
                || up.cols != gate.cols
                || width / NARROW_TILE_ROWS > MAX_GROUPS as usize
                || !width.is_multiple_of(NARROW_TILE_ROWS)
                || !gate.cols.is_multiple_of(NARROW_TILE_INNER)
                || activated.width() != width
                || self.matrix_kernels(down.ty).is_none()
                || capacity
                    .checked_mul(gate.cols.max(width) / 2)
                    .is_none_or(|cells| cells > scratch.values.len())
                || 2 * capacity > scratch.scales.len()
            {
                return Ok(false);
            }
            let out = Out {
                stride: output_stride,
                offset: 0,
            };
            Self::check_projection(down, activated, output, out, capacity, batch)?;
            match gate.ty {
                TensorType::Q4K => {
                    let Some((fused, activation_pack)) = &self.mm_swiglu else {
                        return Ok(false);
                    };
                    let gl = Out {
                        stride: width,
                        offset: 0,
                    };
                    Self::check_projection(gate, input, activated.values(), gl, capacity, batch)?;
                    self.pack_input(input_pack, input, batch, scratch, commands);
                    // SAFETY: the gate and up matrices have the same shape.
                    // Their tiles fit both the input and activation buffers.
                    unsafe {
                        self.record_matrix(
                            fused,
                            gate,
                            [
                                up.data.allocation(),
                                scratch.values.allocation(),
                                scratch.scales.allocation(),
                            ],
                            activated.values(),
                            gl,
                            capacity,
                            (NARROW_TILE_ROWS, TILE.1),
                            capacity as u32,
                            batch,
                            commands,
                        )
                    };
                    self.pack_input(activation_pack, activated, batch, scratch, commands);
                }
                TensorType::Q8_0 => {
                    let Some(pack) = &self.mm_pack_glu else {
                        return Ok(false);
                    };
                    self.gemv_projections(
                        &[(gate, 0), (up, width)],
                        input,
                        projections,
                        2 * width,
                        batch,
                        Some(scratch),
                        commands,
                    )?;
                    // SAFETY: the gate and up occupy consecutive slices of
                    // every token row. The checked scratch holds their product.
                    unsafe {
                        commands.dispatch(
                            pack,
                            &[
                                batch.device().allocation(),
                                projections.allocation(),
                                activated.ds.allocation(),
                                scratch.values.allocation(),
                                scratch.scales.allocation(),
                            ],
                            &[(width / 32) as u32],
                            [capacity as u32, 1, 1],
                        )
                    };
                }
                _ => return Ok(false),
            }
            // The down product consumes the packed values and inverse
            // scales. Both paths already prepared them for the batch.
            self.record_rows(
                down,
                activated,
                output,
                out,
                Rows::Tokens,
                batch,
                Some(scratch),
                commands,
            )?;
            Ok(true)
        }
    }

    fn check_projection(
        w: &DeviceMatrix,
        x: &GemvInput,
        y: &DeviceBuffer<f32>,
        out: Out,
        capacity: usize,
        batch: &Batch,
    ) -> Result<()> {
        let end = out.offset.checked_add(w.rows);
        let needed = (capacity.max(1) - 1)
            .checked_mul(out.stride)
            .and_then(|start| end.and_then(|end| start.checked_add(end)));
        if x.width() != w.cols
            || x.rows() < batch.rows()
            || needed.is_none_or(|n| n > y.len() || u32::try_from(n).is_err())
            || (capacity > 1 && end.is_some_and(|end| out.stride < end))
        {
            return Err(Error::Shape(format!(
                "GEMV of a {}x{} matrix on {} rows of {} into {} outputs at stride {} offset {}",
                w.rows,
                w.cols,
                x.rows(),
                x.width(),
                y.len(),
                out.stride,
                out.offset
            )));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_rows(
        &self,
        w: &DeviceMatrix,
        x: &GemvInput,
        y: &DeviceBuffer<f32>,
        out: Out,
        rows: Rows,
        batch: &Batch,
        prepared: Option<&MatrixScratch>,
        commands: &mut Commands,
    ) -> Result<()> {
        // A pass of many prompt tokens runs every row of the batch.
        let many = rows == Rows::Tokens && commands.prompt();
        #[cfg(metal_driver)]
        let _ = prepared;
        #[cfg(not(metal_driver))]
        if many {
            if let Some(kernels) = self.matrix_kernels(w.ty) {
                let capacity = batch.rows();
                let (kernel, tile, packed_rows, input) = match prepared {
                    Some(scratch) => {
                        use crate::cooperative_matrix2::TILE;
                        let cm2 = self.mm_cm2.iter().find(|entry| {
                            entry.ty == w.ty
                                && w.rows.is_multiple_of(entry.rows)
                                && w.cols.is_multiple_of(entry.inner)
                        });
                        let narrow =
                            self.mm_packed_narrow
                                .as_ref()
                                .and_then(|kernels| match w.ty {
                                    TensorType::Q8_0 => Some(&kernels[0]),
                                    TensorType::Q4K => Some(&kernels[1]),
                                    _ => None,
                                });
                        let (kernel, tile, packed_rows) = match (cm2, narrow) {
                            (Some(entry), _)
                                if capacity.is_multiple_of(TILE.1)
                                    && out.offset.is_multiple_of(4) =>
                            {
                                (&entry.kernel, (entry.rows, TILE.1), capacity as u32)
                            }
                            (_, Some(narrow)) if w.rows <= 32 => (narrow, MATRIX_NARROW_TILE, 0),
                            _ => (&kernels[2], MATRIX_WIDE_TILE, 0),
                        };
                        (
                            kernel,
                            tile,
                            packed_rows,
                            [
                                x.x.allocation(),
                                scratch.values.allocation(),
                                scratch.scales.allocation(),
                            ],
                        )
                    }
                    None if capacity > MATRIX_TILE.1 => {
                        (&kernels[1], MATRIX_WIDE_TILE, 0, x.outputs())
                    }
                    None => (&kernels[0], MATRIX_TILE, 0, x.outputs()),
                };
                // SAFETY: as below, with f16 blocks and per-token scales when
                // prepare wrote them, and the original input buffers otherwise.
                unsafe {
                    self.record_matrix(
                        kernel,
                        w,
                        input,
                        y,
                        out,
                        capacity,
                        tile,
                        packed_rows,
                        batch,
                        commands,
                    )
                };
                return Ok(());
            }
        }
        // SAFETY: checked above: `x` holds every row the batch can name and
        // `y` every output row it can ask for.
        unsafe {
            self.record_gemv(
                w,
                x,
                y,
                out,
                rows == Rows::Head,
                many,
                batch.device(),
                commands,
            )
        }
    }

    /// # Safety
    ///
    /// `x` must hold every input row and `y` every output row that the
    /// words in `batch` select.
    #[allow(clippy::too_many_arguments)]
    unsafe fn record_gemv(
        &self,
        w: &DeviceMatrix,
        x: &GemvInput,
        y: &DeviceBuffer<f32>,
        out: Out,
        head: bool,
        many: bool,
        batch: &DeviceBuffer<u32>,
        commands: &mut Commands,
    ) -> Result<()> {
        let block = block_len(w.ty).ok_or(Error::Unsupported(w.ty))?;
        let (kernel, rows_per_group) = self.gemv_kernel(w.ty, many);
        #[cfg(not(metal_driver))]
        let (kernel, rows_per_group) = match self.gemv_q8_coalesced.as_ref() {
            Some(coalesced)
                if w.ty == TensorType::Q8_0
                    && !commands.prompt()
                    && w.rows.is_multiple_of(8)
                    && w.cols.is_multiple_of(16 * block) =>
            {
                (coalesced, 8)
            }
            _ => (kernel, rows_per_group),
        };
        let groups = w.rows.div_ceil(rows_per_group);
        let wide = groups.min(MAX_GROUPS as usize);
        let tall = groups.div_ceil(wide.max(1));
        // SAFETY: matches gemv.wgsl: weights, x, qs, ds, y and the batch at
        // bindings 0..5, then rows, blocks per row, output stride and
        // offset, and the choice of rows. The kernel reads `rows * cols`
        // weights and the input rows the batch selects and writes the
        // output rows it selects, which the caller vouches for; workgroups
        // past the last row return early.
        unsafe {
            commands.dispatch(
                kernel,
                &[
                    w.data.allocation(),
                    x.x.allocation(),
                    x.qs.allocation(),
                    x.ds.allocation(),
                    y.allocation(),
                    batch.allocation(),
                ],
                &[
                    w.rows as u32,
                    (w.cols / block) as u32,
                    out.stride as u32,
                    out.offset as u32,
                    head as u32,
                ],
                [wide as u32, tall as u32, 1],
            )
        };
        Ok(())
    }

    /// Whether prompt passes with weights of type `ty` give every token the
    /// bits of the GEMV, which they don't where they run on the matrix units.
    pub fn exact_prompt(&self, ty: TensorType) -> bool {
        #[cfg(not(metal_driver))]
        {
            self.matrix_kernels(ty).is_none()
        }
        #[cfg(metal_driver)]
        {
            let _ = ty;
            true
        }
    }

    /// Matrix kernels for regular, wide and wide packed-input tiles of type `ty`.
    #[cfg(not(metal_driver))]
    fn matrix_kernels(&self, ty: TensorType) -> Option<&[Rc<Kernel>; 3]> {
        self.mm
            .iter()
            .find(|(t, _)| *t == ty)
            .map(|(_, kernels)| kernels)
    }

    /// Records a product on the matrix units with the kernel's output tile.
    ///
    /// # Safety
    ///
    /// As [`Self::record_gemv`].
    #[cfg(not(metal_driver))]
    #[allow(clippy::too_many_arguments)]
    unsafe fn record_matrix(
        &self,
        kernel: &Rc<Kernel>,
        w: &DeviceMatrix,
        input: [&Rc<Allocation>; 3],
        y: &DeviceBuffer<f32>,
        out: Out,
        capacity: usize,
        tile: (usize, usize),
        packed_rows: u32,
        batch: &Batch,
        commands: &mut Commands,
    ) {
        let block = block_len(w.ty).expect("matrix kernels take types with GEMV kernels");
        // SAFETY: the matrix kernels share the GEMV bindings. In a CM2
        // pass the last word is the padded input row count. The caller
        // checked that the tile fits it and the output base is aligned.
        let mut groups = [
            w.rows.div_ceil(tile.0) as u32,
            capacity.max(1).div_ceil(tile.1) as u32,
            1,
        ];
        if packed_rows != 0 {
            // Neighboring token tiles tend to read the same weight rows.
            groups.swap(0, 1);
        }
        unsafe {
            commands.dispatch(
                kernel,
                &[
                    w.data.allocation(),
                    input[0],
                    input[1],
                    input[2],
                    y.allocation(),
                    batch.device().allocation(),
                ],
                &[
                    w.rows as u32,
                    (w.cols / block) as u32,
                    out.stride as u32,
                    out.offset as u32,
                    packed_rows,
                ],
                groups,
            )
        };
    }

    /// Records the expert products of a mixture-of-experts layer: `w` holds
    /// `count` experts of equal shape one after another, and for each token
    /// of the batch and each of its `used` picks in `picks` (see
    /// [`Kernels::route`]), job `j` multiplies the picked expert with input
    /// row `j / per_input` of `x` and writes output row `j` as `out` says,
    /// times the entry of `scales` its pick names, if given.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_experts(
        &self,
        w: &DeviceMatrix,
        count: usize,
        used: usize,
        picks: &DeviceBuffer<u32>,
        x: &GemvInput,
        per_input: usize,
        scales: Option<&DeviceBuffer<f32>>,
        y: &DeviceBuffer<f32>,
        out: Out,
        batch: &Batch,
        commands: &mut Commands,
    ) -> Result<()> {
        let block = block_len(w.ty).ok_or(Error::Unsupported(w.ty))?;
        let rows = w.rows / count.max(1);
        let jobs = batch.rows() * used;
        let needed = (jobs.max(1) - 1)
            .checked_mul(out.stride)
            .and_then(|end| end.checked_add(out.offset + rows));
        if count == 0
            || !w.rows.is_multiple_of(count)
            || per_input == 0
            || x.width() != w.cols
            || x.rows() < jobs.div_ceil(per_input)
            || picks.len() < 2 * jobs
            || scales.is_some_and(|s| s.len() < count)
            || out.stride < out.offset + rows
            || needed.is_none_or(|n| n > y.len() || u32::try_from(n).is_err())
            || jobs > MAX_GROUPS as usize
            || rows.div_ceil(ROWS_PER_EXPERT_GROUP) > MAX_GROUPS as usize
        {
            return Err(Error::Shape(format!(
                "expert GEMV of {count} experts of a {}x{} matrix, {used} per token, on {} rows \
                 of {} into {} outputs at stride {} offset {}",
                w.rows,
                w.cols,
                x.rows(),
                x.width(),
                y.len(),
                out.stride,
                out.offset
            )));
        }
        let kernel = match w.ty {
            TensorType::F32 => &self.experts_f32,
            TensorType::F16 => &self.experts_f16,
            TensorType::Q8_0 => &self.experts_q8_0,
            TensorType::Q4K => &self.experts_q4_k,
            TensorType::Q5K => &self.experts_q5_k,
            TensorType::Q6K => &self.experts_q6_k,
            TensorType::IQ4NL => &self.experts_iq4_nl,
            TensorType::NVFP4 => &self.experts_nvfp4,
            TensorType::IQ3XXS => &self.experts_iq3_xxs,
            TensorType::IQ2XS => &self.experts_iq2_xs,
            TensorType::Q3K => &self.experts_q3_k,
            TensorType::IQ3S => &self.experts_iq3_s,
            TensorType::IQ2S => &self.experts_iq2_s,
            _ => unreachable!("block_len admits only types with kernels"),
        };
        // SAFETY: matches experts.wgsl: weights, x, qs, ds, y, the batch and
        // the picks at bindings 0..6, then the rows of an expert, blocks per
        // row, experts, picks per token, jobs per input row, output stride
        // and offset, the scales at 7 and whether to read them. Checked
        // above: the picks, input rows and output rows of every job the
        // batch can hold, and a scale per expert; jobs of experts past the
        // last are skipped.
        unsafe {
            commands.dispatch(
                kernel,
                &[
                    w.data.allocation(),
                    x.x.allocation(),
                    x.qs.allocation(),
                    x.ds.allocation(),
                    y.allocation(),
                    batch.device().allocation(),
                    picks.allocation(),
                    scales.unwrap_or(y).allocation(),
                ],
                &[
                    rows as u32,
                    (w.cols / block) as u32,
                    count as u32,
                    used as u32,
                    per_input as u32,
                    out.stride as u32,
                    out.offset as u32,
                    scales.is_some() as u32,
                ],
                [rows.div_ceil(ROWS_PER_EXPERT_GROUP) as u32, jobs as u32, 1],
            )
        };
        Ok(())
    }

    /// The kernel for weights of type `ty` and the rows one of its
    /// workgroups takes; with `many`, the one written for a pass of many
    /// tokens, where the driver has it.
    fn gemv_kernel(&self, ty: TensorType, many: bool) -> (&Rc<Kernel>, usize) {
        #[cfg(metal_driver)]
        if many {
            match ty {
                TensorType::Q4K => return (&self.gemv_q4_k_many, MANY_ROWS_PER_GROUP),
                TensorType::Q5K => return (&self.gemv_q5_k_many, MANY_ROWS_PER_GROUP),
                TensorType::Q6K => return (&self.gemv_q6_k_many, MANY_ROWS_PER_GROUP),
                _ => {}
            }
        }
        #[cfg(not(metal_driver))]
        let _ = many;
        let kernel = match ty {
            TensorType::F32 => &self.gemv_f32,
            TensorType::F16 => &self.gemv_f16,
            TensorType::Q8_0 => &self.gemv_q8_0,
            TensorType::Q4K => &self.gemv_q4_k,
            TensorType::Q5K => &self.gemv_q5_k,
            TensorType::Q6K => &self.gemv_q6_k,
            TensorType::IQ4NL => &self.gemv_iq4_nl,
            TensorType::NVFP4 => &self.gemv_nvfp4,
            TensorType::IQ3XXS => &self.gemv_iq3_xxs,
            TensorType::IQ2XS => &self.gemv_iq2_xs,
            TensorType::Q3K => &self.gemv_q3_k,
            TensorType::IQ3S => &self.gemv_iq3_s,
            TensorType::IQ2S => &self.gemv_iq2_s,
            _ => unreachable!("block_len admits only types with kernels"),
        };
        #[cfg(metal_driver)]
        if !matches!(
            ty,
            TensorType::F32
                | TensorType::F16
                | TensorType::Q8_0
                | TensorType::Q4K
                | TensorType::Q5K
                | TensorType::Q6K
        ) {
            return (kernel, ONE_ROW_PER_GROUP);
        }
        (kernel, ROWS_PER_GROUP)
    }
}
