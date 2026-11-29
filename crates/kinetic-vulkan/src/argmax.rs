use crate::batch::Batch;
use crate::commands::Commands;
use crate::error::{Error, Result};
use crate::kernels::Kernels;
use crate::memory::DeviceBuffer;

impl Kernels {
    /// Records the greedy token of each row the output head ran on: the
    /// index of the largest of its `vocab` logits, the lowest among equals,
    /// followed by the bits of that logit: two words per row. With `cap`,
    /// the logits are first soft-capped in place to `cap * tanh(l / cap)`.
    pub fn argmax(
        &self,
        batch: &Batch,
        logits: &DeviceBuffer<f32>,
        vocab: usize,
        cap: Option<f32>,
        best: &DeviceBuffer<u32>,
        commands: &mut Commands,
    ) -> Result<()> {
        let rows = batch.head_rows();
        if vocab == 0 || logits.len() < rows * vocab || best.len() < 2 * rows {
            return Err(Error::Shape(format!(
                "argmax of {rows} rows of {vocab} logits"
            )));
        }
        let cap = cap.unwrap_or(0.0);
        let push = [vocab as u32, cap.to_bits()];
        // Uncapped heads only read logits, with no soft-capping branch
        // inside the vocabulary scan.
        let (kernel, shape) = if cap > 0.0 {
            (&self.argmax_capped, &push[..])
        } else {
            (&self.argmax, &push[..1])
        };
        // SAFETY: both argmax kernels bind the batch, logits and output at
        // 0..2 and take the vocabulary size, followed by the cap in the
        // capped kernel. Both buffers hold the head's rows, checked above.
        unsafe {
            commands.dispatch(
                kernel,
                &[
                    batch.device().allocation(),
                    logits.allocation(),
                    best.allocation(),
                ],
                shape,
                [rows.max(1) as u32, 1, 1],
            )
        };
        Ok(())
    }
}
