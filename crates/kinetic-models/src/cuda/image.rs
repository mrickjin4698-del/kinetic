//! Prompts with image rows on the device.

use kinetic_cuda::{Flow, MAX_BATCH};

use super::{batches, shape, CudaModel, CudaState};
use crate::Input;

#[derive(Default)]
struct GridBatch<'a> {
    tokens: Vec<u32>,
    grid: Vec<[u32; 3]>,
    images: Vec<(usize, &'a [f32])>,
    // Publish an image's shift only when its final rows reach the device.
    shifts: Vec<(usize, usize)>,
}

impl GridBatch<'_> {
    fn end(&self, state: &CudaState) -> usize {
        state.pos + self.tokens.len()
    }

    fn shift(&self, state: &CudaState) -> usize {
        self.shifts
            .last()
            .map_or_else(|| state.work.batch.grid_shift(), |&(_, shift)| shift)
    }
}

impl CudaModel<'_> {
    /// Whether [`CudaModel::run_inputs`] takes images, which it does when
    /// every layer runs on the device.
    pub fn takes_images(&self) -> bool {
        self.front == 0 && !self.routes_on_host()
    }

    /// Runs `inputs` in order as [`Model::run_inputs`](crate::Model::run_inputs)
    /// does, outside any checkpoint.
    pub fn run_inputs(&self, state: &mut CudaState, inputs: &[Input]) -> kinetic_cuda::Result<()> {
        if !self.takes_images() || state.checkpoint.is_some() {
            return Err(shape(
                "images need every layer on the device and no checkpoint".into(),
            ));
        }
        if self.host.grid_rope && self.shards.is_empty() && self.offload.is_none() {
            return self.run_grid_inputs(state, inputs);
        }
        for input in inputs {
            match *input {
                Input::Tokens([]) => {}
                Input::Tokens(tokens) => {
                    if !self.advance_prompt_state(state, tokens)? {
                        self.forward(state, tokens, false, false)?;
                    }
                }
                Input::Image {
                    rows,
                    width,
                    height,
                } => self.run_image(state, rows, width, height)?,
            }
        }
        Ok(())
    }

    /// Packs consecutive steps that already use the short-batch kernels.
    /// Wide passes keep their original boundaries and arithmetic.
    fn run_grid_inputs(&self, state: &mut CudaState, inputs: &[Input]) -> kinetic_cuda::Result<()> {
        let mut batch = GridBatch::default();
        for input in inputs {
            let pos = batch.end(state);
            match *input {
                Input::Tokens([]) => {}
                Input::Tokens(tokens) => {
                    self.check_tokens(tokens)?;
                    if tokens.len() > self.context - pos {
                        return Err(shape(format!(
                            "{} tokens past a context of {}",
                            pos + tokens.len(),
                            self.context
                        )));
                    }
                    for chunk in batches(tokens, pos, true, self.batch_rows()) {
                        if chunk.len() > MAX_BATCH {
                            self.flush_grid_batch(state, &mut batch)?;
                            self.with_prefill_work(state, chunk.len(), |state| {
                                self.queue_prompt_tokens(state, chunk)
                            })?;
                        } else {
                            let mut rest = chunk;
                            while !rest.is_empty() {
                                let len = rest.len().min(self.grid_batch_room(state, &mut batch)?);
                                let start = batch.end(state) - batch.shift(state);
                                batch.tokens.extend_from_slice(&rest[..len]);
                                batch
                                    .grid
                                    .extend((start..start + len).map(|p| [p as u32; 3]));
                                rest = &rest[len..];
                            }
                        }
                    }
                }
                Input::Image {
                    rows,
                    width,
                    height,
                } => {
                    let n = self.image_len(pos, rows, width, height)?;
                    if n > MAX_BATCH {
                        self.flush_grid_batch(state, &mut batch)?;
                        self.run_image(state, rows, width, height)?;
                        continue;
                    }
                    let shift = batch.shift(state);
                    let t = (pos - shift) as u32;
                    let mut first = 0;
                    while first < n {
                        let len = (n - first).min(self.grid_batch_room(state, &mut batch)?);
                        let at = batch.tokens.len();
                        let end = first + len;
                        batch
                            .images
                            .push((at, &rows[first * self.n_embd..end * self.n_embd]));
                        batch.tokens.resize(at + len, 0);
                        batch.grid.extend(
                            (first..end)
                                .map(|i| [t, t + (i / width) as u32, t + (i % width) as u32]),
                        );
                        first = end;
                    }
                    batch.shifts.push((pos + n, shift + n - width.max(height)));
                }
            }
        }
        self.flush_grid_batch(state, &mut batch)
    }

    fn grid_batch_room(
        &self,
        state: &mut CudaState,
        batch: &mut GridBatch,
    ) -> kinetic_cuda::Result<usize> {
        if batch.tokens.len() == MAX_BATCH {
            self.flush_grid_batch(state, batch)?;
        }
        Ok(MAX_BATCH - batch.tokens.len())
    }

    fn flush_grid_batch(
        &self,
        state: &mut CudaState,
        batch: &mut GridBatch,
    ) -> kinetic_cuda::Result<()> {
        let len = batch.tokens.len();
        if len == 0 {
            return Ok(());
        }
        state.mark_is_live = false;
        let work = &mut state.work;
        work.batch
            .set_with_grid(state.pos, &batch.tokens, &batch.grid, &self.gpu.stream)?;
        let image_values: usize = batch.images.iter().map(|(_, rows)| rows.len()).sum();
        if image_values < len * self.n_embd {
            self.embed(work, &batch.tokens)?;
        }
        // These synchronous copies follow lookup on the blocking stream.
        for &(at, rows) in &batch.images {
            work.scratch.x.copy_range_from(at * self.n_embd, rows)?;
        }
        self.queue_main(work, Flow::Commit, true)?;
        state.pos += len;
        if let Some(&(_, shift)) = batch.shifts.last() {
            work.batch.set_grid_shift(shift);
        }
        state.image_shifts.append(&mut batch.shifts);
        batch.tokens.clear();
        batch.grid.clear();
        batch.images.clear();
        Ok(())
    }

    fn image_len(
        &self,
        pos: usize,
        rows: &[f32],
        width: usize,
        height: usize,
    ) -> kinetic_cuda::Result<usize> {
        width
            .checked_mul(height)
            .filter(|&n| {
                n > 0 && n <= self.context - pos && n.checked_mul(self.n_embd) == Some(rows.len())
            })
            .ok_or_else(|| {
                shape(format!(
                    "image of {width}x{height} with {} embedding values at {pos} of {}",
                    rows.len(),
                    self.context
                ))
            })
    }

    fn run_image(
        &self,
        state: &mut CudaState,
        rows: &[f32],
        width: usize,
        height: usize,
    ) -> kinetic_cuda::Result<()> {
        let n = self.image_len(state.pos, rows, width, height)?;
        state.mark_is_live = false;
        let grid_rope = self.host.grid_rope;
        let shift = state.work.batch.grid_shift();
        let t = (state.pos - shift) as u32;
        let grid: Vec<[u32; 3]> = (0..height as u32)
            .flat_map(|r| (0..width as u32).map(move |c| [t, t + r, t + c]))
            .collect();
        match self.spare.as_ref().filter(|_| n > MAX_BATCH) {
            Some(spare) => {
                let mut spare = spare.borrow_mut();
                let step = state.step.take();
                spare.swap(&mut state.work);
                state.work.batch.set_grid_shift(shift);
                let out = self.queue_image(state, rows, &grid, self.batch_rows());
                spare.swap(&mut state.work);
                state.step = step;
                out?;
            }
            None => self.queue_image(state, rows, &grid, self.state_rows())?,
        }
        if grid_rope {
            // the image spans as many positions as its longer side
            let shift = shift + n - width.max(height);
            state.work.batch.set_grid_shift(shift);
            state.image_shifts.push((state.pos, shift));
        }
        Ok(())
    }

    fn queue_image(
        &self,
        state: &mut CudaState,
        rows: &[f32],
        grid: &[[u32; 3]],
        chunk: usize,
    ) -> kinetic_cuda::Result<()> {
        let stream = &self.gpu.stream;
        for (rows, grid) in rows.chunks(chunk * self.n_embd).zip(grid.chunks(chunk)) {
            let work = &mut state.work;
            match self.host.grid_rope {
                true => work.batch.set_grid(state.pos, grid, stream)?,
                false => work.batch.set(state.pos, &vec![0; grid.len()], stream)?,
            }
            work.scratch.x.copy_range_from(0, rows)?;
            if self.shards.is_empty() && self.offload.is_none() {
                self.queue_main(work, Flow::Commit, true)?;
            } else {
                self.queue_layers(work, Flow::Commit)?;
            }
            state.pos += grid.len();
        }
        Ok(())
    }
}
