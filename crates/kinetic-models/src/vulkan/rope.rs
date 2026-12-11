use kinetic_vulkan::Batch;

use crate::blocks::Rope;
use crate::LoadError;

/// The rotary angles of each distinct rotary embedding of a model, which
/// the host computes for every pass exactly as the CPU path does and
/// writes to the batch tables.
pub(super) struct RopeTables {
    ropes: Vec<RopeTable>,
    rows: usize,
    words: usize,
}

struct RopeTable {
    rope: Rope,
    at: usize,
    frequencies: Vec<f32>,
}

impl RopeTables {
    /// Tables for passes of up to `rows` tokens.
    pub fn new(rows: usize) -> RopeTables {
        RopeTables {
            ropes: Vec::new(),
            rows,
            words: 0,
        }
    }

    /// The table word where the angles of `rope` start; a rope equal to an
    /// earlier one shares its table.
    pub fn table(&mut self, rope: &Rope) -> Result<usize, LoadError> {
        if rope.dims == 0 || !rope.dims.is_multiple_of(2) {
            return Err(LoadError(format!(
                "rotary embedding of {} values",
                rope.dims
            )));
        }
        let same = |r: &Rope| {
            r.dims == rope.dims
                && r.base.to_bits() == rope.base.to_bits()
                && r.layout == rope.layout
                && r.factors == rope.factors
                && r.mscale.to_bits() == rope.mscale.to_bits()
        };
        if let Some(table) = self.ropes.iter().find(|table| same(&table.rope)) {
            return Ok(table.at);
        }
        let at = self.words;
        self.words += self.rows * rope.dims;
        let copy = Rope {
            dims: rope.dims,
            base: rope.base,
            factors: rope.factors.clone(),
            layout: rope.layout,
            mscale: rope.mscale,
        };
        self.ropes.push(RopeTable {
            rope: copy,
            at,
            frequencies: (0..rope.dims / 2)
                .map(|pair| rope.frequency(pair))
                .collect(),
        });
        Ok(at)
    }

    /// Words all tables take.
    pub fn words(&self) -> usize {
        self.words
    }

    /// Writes the angles of `n` tokens from position `pos`: for token `t`,
    /// the cosine and sine of pair `i` at words `2i` and `2i + 1` of row
    /// `t` of each table.
    pub fn fill(&self, batch: &mut Batch, pos: usize, n: usize) {
        self.fill_at(batch, n, |t| [pos + t; 3]);
    }

    /// Fills positions for a run of rows within a row-major image grid.
    pub fn fill_image(
        &self,
        batch: &mut Batch,
        start: usize,
        width: usize,
        offset: usize,
        n: usize,
    ) {
        self.fill_at(batch, n, |t| {
            let patch = offset + t;
            [start, start + patch / width, start + patch % width]
        });
    }

    fn fill_at(&self, batch: &mut Batch, n: usize, position: impl Fn(usize) -> [usize; 3]) {
        let words = batch.tables_mut();
        for table in &self.ropes {
            let width = table.rope.dims;
            for (t, row) in words[table.at..][..n * width]
                .chunks_exact_mut(width)
                .enumerate()
            {
                let pos = position(t);
                for (i, pair) in row.chunks_exact_mut(2).enumerate() {
                    let (sin, cos) = table.rope.pair_angle(i, pos[i % 3], table.frequencies[i]);
                    pair.copy_from_slice(&[cos.to_bits(), sin.to_bits()]);
                }
            }
        }
    }
}
