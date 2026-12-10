use std::ops::Range;
use std::rc::Rc;

use crate::batch::{Batch, BATCH_HEADER};
use crate::commands::Commands;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::gemv::GemvInput;
use crate::kernels::{Kernels, MAX_GROUPS};
use crate::memory::DeviceBuffer;

mod snapshot;

/// How an attention layer gates its output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionGate {
    None,
    /// Each query head is followed by `head_dim` gate values whose sigmoid
    /// multiplies the head's output value by value.
    PerValue,
    /// After the values come one gate value per head, whose sigmoid
    /// multiplies the head's output.
    PerHead,
}

/// The shape of one attention layer.
#[derive(Clone, Debug)]
pub struct AttentionShape {
    pub n_head: usize,
    pub n_head_kv: usize,
    /// 64, 128 or 256.
    pub head_dim: usize,
    /// Leading values of each head that rotate.
    pub rope_dims: usize,
    /// Whether rotary pairs are adjacent values rather than `i` and
    /// `i + rope_dims / 2`.
    pub rope_adjacent: bool,
    /// Whether the query and key norms follow the rotation.
    pub norm_after_rope: bool,
    pub gate: AttentionGate,
    /// Past positions a token sees, its own included, when not all.
    pub window: Option<usize>,
    /// Multiplies query-key scores.
    pub scale: f32,
    pub eps: f32,
}

impl AttentionShape {
    /// Values of one query head, gate included.
    pub fn q_head_len(&self) -> usize {
        match self.gate {
            AttentionGate::PerValue => 2 * self.head_dim,
            _ => self.head_dim,
        }
    }

    /// Values of keys, or of values, per token.
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Values per token row of the projections attention reads: every
    /// query head, then every key head, then every value head, then any
    /// per-head gates.
    pub fn qkv_len(&self) -> usize {
        self.gate_at()
            + if self.gate == AttentionGate::PerHead {
                self.n_head
            } else {
                0
            }
    }

    /// Where the per-head gates start in a token row.
    pub fn gate_at(&self) -> usize {
        self.n_head * self.q_head_len() + 2 * self.kv_dim()
    }

    /// Whether four query heads can share a workgroup in split attention.
    pub fn supports_grouped_split(&self) -> bool {
        self.head_dim == 256
            && self.window.is_none()
            && self.n_head_kv != 0
            && self.n_head.is_multiple_of(self.n_head_kv)
            && (self.n_head / self.n_head_kv).is_multiple_of(GQA_HEADS_PER_GROUP)
    }

    pub(crate) fn check(&self) -> Result<()> {
        let fits = matches!(self.head_dim, 64 | 128 | 256)
            && self.n_head_kv > 0
            && self.n_head.is_multiple_of(self.n_head_kv)
            && self.rope_dims.is_multiple_of(2)
            && self.rope_dims <= self.head_dim
            && self.window.is_none_or(|w| w > 0);
        if fits {
            Ok(())
        } else {
            Err(Error::Shape(format!("attention of shape {self:?}")))
        }
    }
}

// Match the split-attention variants in build.rs.
const KV_SPLITS: usize = 4;
const LONG_KV_SPLITS: usize = 32;
#[cfg(not(metal_driver))]
const GQA_KV_SPLITS: usize = 128;
const GQA_HEADS_PER_GROUP: usize = 4;

/// Device storage for the partials of each head in packed 256-wide attention.
pub struct SplitKvScratch {
    partials: DeviceBuffer<f32>,
    splits: usize,
}

impl SplitKvScratch {
    fn words(rows: usize, heads: usize, splits: usize) -> Option<usize> {
        rows.checked_mul(heads)?
            .checked_mul(splits * (256 + 2))
            .filter(|&n| n != 0 && u32::try_from(n).is_ok())
    }

    /// Holds four partials for each query and head.
    pub fn new(device: &Rc<Device>, rows: usize, heads: usize) -> Result<Self> {
        Self::with_splits(device, rows, heads, KV_SPLITS)
    }

    /// Holds the 32 partials used by the long-context decoder.
    pub fn for_long_decode(device: &Rc<Device>, rows: usize, heads: usize) -> Result<Self> {
        Self::with_splits(device, rows, heads, LONG_KV_SPLITS)
    }

    fn with_splits(device: &Rc<Device>, rows: usize, heads: usize, splits: usize) -> Result<Self> {
        let words = Self::words(rows, heads, splits)
            .ok_or_else(|| Error::Shape("split attention scratch size".into()))?;
        Ok(Self {
            partials: DeviceBuffer::new(device, words)?,
            splits,
        })
    }

    /// Device bytes held.
    pub fn size_bytes(&self) -> usize {
        self.partials.len() * size_of::<f32>()
    }
}

/// Flat f16 key and value planes reused by the prompt command graphs.
pub struct PlanarKvScratch {
    keys: DeviceBuffer<u32>,
    values: DeviceBuffer<u32>,
}

impl PlanarKvScratch {
    fn words(positions: usize, width: usize) -> Option<usize> {
        positions
            .checked_next_multiple_of(64)?
            .checked_mul(width / 2)
            .filter(|&n| n != 0 && u32::try_from(n).is_ok())
    }

    /// Reserves both planes and padding for the last key tile.
    pub fn new(device: &Rc<Device>, positions: usize, width: usize) -> Result<Self> {
        let words = Self::words(positions, width)
            .ok_or_else(|| Error::Shape("planar attention scratch size".into()))?;
        Ok(Self {
            keys: DeviceBuffer::new(device, words)?,
            values: DeviceBuffer::new(device, words)?,
        })
    }

    /// Device bytes held.
    pub fn size_bytes(&self) -> usize {
        (self.keys.len() + self.values.len()) * size_of::<u32>()
    }
}

/// Keys and values of one attention layer, as f16: every position, or for
/// a window the last ones in a ring with room for a batch more, so a pass
/// and a rollback never overwrite a position still seen.
pub struct KvCache {
    // Without a separate values buffer, data holds (key, value) word pairs.
    data: DeviceBuffer<u32>,
    values: Option<DeviceBuffer<u32>>,
    positions: usize,
    pub(crate) rows: usize,
    slots: usize,
}

impl KvCache {
    /// A cache for `positions` positions run in passes of up to `rows`.
    pub fn new(
        device: &Rc<Device>,
        shape: &AttentionShape,
        positions: usize,
        rows: usize,
    ) -> Result<KvCache> {
        Self::with_layout(device, shape, positions, rows, !cfg!(metal_driver))
    }

    /// A cache with separate key and value buffers for relative attention.
    pub fn new_planar(
        device: &Rc<Device>,
        shape: &AttentionShape,
        positions: usize,
        rows: usize,
    ) -> Result<KvCache> {
        Self::with_layout(device, shape, positions, rows, false)
    }

    fn with_layout(
        device: &Rc<Device>,
        shape: &AttentionShape,
        positions: usize,
        rows: usize,
        allow_packed: bool,
    ) -> Result<KvCache> {
        shape.check()?;
        let slots = shape
            .window
            .map_or(positions, |w| (w + rows).min(positions))
            .max(1);
        let words = slots
            .checked_mul(shape.kv_dim() / 2)
            .ok_or_else(|| Error::Shape("attention cache is too large".into()))?;
        let packed_words = words.checked_mul(2).filter(|&count| {
            allow_packed
                && shape.head_dim == 256
                && count as u64 <= device.info().max_buffer_bytes / 4
        });
        let packed = match packed_words
            .map(|n| DeviceBuffer::new(device, n))
            .transpose()
        {
            Ok(data) => data,
            Err(e) if e.out_of_memory() => None,
            Err(e) => return Err(e),
        };
        let (data, values) = match packed {
            Some(data) => (data, None),
            None => (
                DeviceBuffer::new(device, words)?,
                Some(DeviceBuffer::new(device, words)?),
            ),
        };
        Ok(KvCache {
            data,
            values,
            positions,
            rows,
            slots,
        })
    }

    pub(crate) fn planar_buffers(&self) -> Option<(&DeviceBuffer<u32>, &DeviceBuffer<u32>)> {
        self.values.as_ref().map(|values| (&self.data, values))
    }

    pub fn positions(&self) -> usize {
        self.positions
    }

    /// Positions stored at once.
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Key or value elements per slot.
    pub fn kv_dim(&self) -> usize {
        let words = self.data.len() / self.slots;
        match &self.values {
            Some(_) => 2 * words,
            None => words,
        }
    }

    /// The keys and values of slots `slots`, as f16 bits.
    pub fn save(&self, slots: Range<usize>) -> Result<(Vec<u16>, Vec<u16>)> {
        let row = self.data.len() / self.slots;
        let unpack = |word: u32| [word as u16, (word >> 16) as u16];
        let read = |buf: &DeviceBuffer<u32>| -> Result<Vec<u32>> {
            let mut words = vec![0; slots.len() * row];
            buf.copy_range_to(slots.start * row, &mut words)?;
            Ok(words)
        };
        let words = read(&self.data)?;
        if let Some(values) = &self.values {
            let k = words.into_iter().flat_map(unpack).collect();
            let v = read(values)?.into_iter().flat_map(unpack).collect();
            return Ok((k, v));
        }
        let mut k = Vec::with_capacity(words.len());
        let mut v = Vec::with_capacity(words.len());
        for pair in words.chunks_exact(2) {
            k.extend(unpack(pair[0]));
            v.extend(unpack(pair[1]));
        }
        Ok((k, v))
    }

    /// Writes keys and values as [`KvCache::save`] gives them from slot `at`.
    pub fn load(&mut self, at: usize, k: &[u16], v: &[u16]) -> Result<()> {
        let start = at * (self.data.len() / self.slots);
        let pack = |p: &[u16]| u32::from(p[0]) | (u32::from(p[1]) << 16);
        if let Some(values) = &mut self.values {
            let words = |x: &[u16]| x.chunks_exact(2).map(pack).collect::<Vec<_>>();
            self.data.copy_range_from(start, &words(k))?;
            return values.copy_range_from(start, &words(v));
        }
        let (nk, nv) = (k.len() / 2, v.len() / 2);
        let mut words = vec![0; 2 * nk.max(nv)];
        if nk != nv {
            // Preserve any keys or values outside the shorter write.
            self.data.copy_range_to(start, &mut words)?;
        }
        for (i, values) in [k, v].into_iter().enumerate() {
            for (pair, p) in words.chunks_exact_mut(2).zip(values.chunks_exact(2)) {
                pair[i] = pack(p);
            }
        }
        self.data.copy_range_from(start, &words)
    }

    /// Device bytes held.
    pub fn size_bytes(&self) -> usize {
        4 * (self.data.len() + self.values.as_ref().map_or(0, DeviceBuffer::len))
    }
}

/// Which projections to ready for attention.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum QkvPart {
    All,
    Queries,
    Cache,
}

/// Weights that ready queries and keys, inside one buffer: per-head norms
/// of `head_dim` values and a bias of one value per projected value, each
/// at an element offset.
pub struct QkvConsts<'a> {
    pub data: &'a DeviceBuffer<f32>,
    pub q_norm: Option<usize>,
    pub k_norm: Option<usize>,
    pub bias: Option<usize>,
}

impl Kernels {
    /// Allocates split attention partials for all eligible layers of a model.
    pub fn long_decode_scratch(
        &self,
        device: &Rc<Device>,
        rows: usize,
        heads: usize,
        grouped: bool,
    ) -> Result<SplitKvScratch> {
        #[cfg(not(metal_driver))]
        if grouped
            && self.attend_256_split_gqa.is_some()
            && SplitKvScratch::words(rows, heads, GQA_KV_SPLITS).is_some()
        {
            match SplitKvScratch::with_splits(device, rows, heads, GQA_KV_SPLITS) {
                Err(error) if error.does_not_fit() => {}
                result => return result,
            }
        }
        #[cfg(metal_driver)]
        let _ = grouped;
        SplitKvScratch::for_long_decode(device, rows, heads)
    }

    /// Records attention for every token of the batch. `qkv` holds each
    /// token's projections as [`AttentionShape::qkv_len`] says; their
    /// queries and keys are readied in place, keys and values stored in
    /// `cache` at the tokens' positions, and the gated outputs written to
    /// `out`, head after head. The rotary angles of token `t` are words
    /// `2i` and `2i + 1` of row `t` of the batch table that starts at
    /// table word `rope_table`, with rows of `rope_dims` words.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        batch: &Batch,
        shape: &AttentionShape,
        qkv: &DeviceBuffer<f32>,
        consts: &QkvConsts,
        rope_table: usize,
        cache: &KvCache,
        out: &GemvInput,
        commands: &mut Commands,
    ) -> Result<()> {
        self.record_attention(
            batch,
            shape,
            qkv,
            Some((consts, rope_table, QkvPart::All)),
            cache,
            Some(out),
            commands,
        )
    }

    /// Readies the queries and writes the batch's keys and values to the cache.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_attention(
        &self,
        batch: &Batch,
        shape: &AttentionShape,
        qkv: &DeviceBuffer<f32>,
        consts: &QkvConsts,
        rope_table: usize,
        cache: &KvCache,
        commands: &mut Commands,
    ) -> Result<()> {
        self.prepare_attention_part(
            batch,
            shape,
            qkv,
            consts,
            rope_table,
            cache,
            QkvPart::All,
            commands,
        )
    }

    /// Readies the queries, writes the cache, or does both for this batch.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_attention_part(
        &self,
        batch: &Batch,
        shape: &AttentionShape,
        qkv: &DeviceBuffer<f32>,
        consts: &QkvConsts,
        rope_table: usize,
        cache: &KvCache,
        part: QkvPart,
        commands: &mut Commands,
    ) -> Result<()> {
        self.record_attention(
            batch,
            shape,
            qkv,
            Some((consts, rope_table, part)),
            cache,
            None,
            commands,
        )
    }

    /// Writes the outputs of attention using queries and cache entries from
    /// prepare_attention for the same batch.
    pub fn attend_prepared(
        &self,
        batch: &Batch,
        shape: &AttentionShape,
        qkv: &DeviceBuffer<f32>,
        cache: &KvCache,
        out: &GemvInput,
        commands: &mut Commands,
    ) -> Result<()> {
        self.record_attention(batch, shape, qkv, None, cache, Some(out), commands)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_attention(
        &self,
        batch: &Batch,
        shape: &AttentionShape,
        qkv: &DeviceBuffer<f32>,
        prepare: Option<(&QkvConsts, usize, QkvPart)>,
        cache: &KvCache,
        out: Option<&GemvInput>,
        commands: &mut Commands,
    ) -> Result<()> {
        shape.check()?;
        let rows = batch.rows();
        let hd = shape.head_dim;
        let fits = qkv.len() >= rows * shape.qkv_len()
            && cache.positions >= batch.positions()
            && cache.rows >= rows
            && cache.size_bytes() == 4 * cache.slots * shape.kv_dim()
            && out.is_none_or(|out| out.width() == shape.n_head * hd && out.rows() >= rows)
            && prepare.is_none_or(|(consts, rope_table, _)| {
                let within =
                    |at: Option<usize>, len: usize| at.is_none_or(|a| a + len <= consts.data.len());
                rope_table + rows * shape.rope_dims <= batch.table_words()
                    && within(consts.q_norm, hd)
                    && within(consts.k_norm, hd)
                    && within(consts.bias, shape.qkv_len())
            });
        if !fits {
            return Err(Error::Shape(format!(
                "attention of {rows} rows of shape {shape:?}"
            )));
        }
        let packed = cache.values.is_none();
        let values = cache.values.as_ref().unwrap_or(&self.single).allocation();
        let batch_words = batch.device().allocation();
        if let Some((consts, rope_table, part)) = prepare {
            let (first, heads) = match part {
                QkvPart::All => (0, shape.n_head + 2 * shape.n_head_kv),
                QkvPart::Queries => (0, shape.n_head),
                QkvPart::Cache => (shape.n_head, 2 * shape.n_head_kv),
            };
            let flag = |on: bool, bit: u32| if on { bit } else { 0 };
            let flags = flag(shape.rope_adjacent, 1)
                | flag(shape.norm_after_rope, 2)
                | flag(consts.bias.is_some(), 4)
                | flag(consts.q_norm.is_some(), 8)
                | flag(consts.k_norm.is_some(), 16);
            let word = |at: Option<usize>| at.unwrap_or(0) as u32;
            // SAFETY: matches rope.wgsl. The token rows, constants, tables,
            // and cache slots all fit the checked buffers. The shader skips
            // the separate values binding for a packed cache.
            unsafe {
                commands.dispatch(
                    &self.rope,
                    &[
                        batch_words,
                        qkv.allocation(),
                        consts.data.allocation(),
                        cache.data.allocation(),
                        values,
                    ],
                    &[
                        shape.n_head as u32,
                        shape.n_head_kv as u32,
                        hd as u32,
                        shape.q_head_len() as u32,
                        shape.qkv_len() as u32,
                        shape.rope_dims as u32,
                        (BATCH_HEADER + rope_table) as u32,
                        flags,
                        shape.eps.to_bits(),
                        word(consts.bias),
                        word(consts.q_norm),
                        word(consts.k_norm),
                        cache.slots as u32,
                        packed as u32,
                        first as u32,
                    ],
                    [heads as u32, rows as u32, 1],
                )
            };
        }
        if let Some(out) = out {
            let gate = match shape.gate {
                AttentionGate::None => 0,
                AttentionGate::PerValue => 1,
                AttentionGate::PerHead => 2,
            };
            let (planar, index) = match hd {
                64 => (&self.attend_64, 0),
                128 => (&self.attend_128, 1),
                _ => (&self.attend_256, 2),
            };
            let single = if packed {
                &self
                    .attend_packed
                    .as_ref()
                    .expect("packed Vulkan attention")[index]
            } else {
                planar
            };
            let grouped = if packed {
                self.attend_256_packed_grouped.as_ref()
            } else {
                self.attend_256_grouped.as_ref()
            };
            // Pair consecutive query heads within each KV head.
            let wide_prompt = hd == 256 && commands.prompt();
            let pair_heads = wide_prompt && (shape.n_head / shape.n_head_kv).is_multiple_of(2);
            let pair_tokens = packed
                && wide_prompt
                && rows > 64
                && shape.window.is_none()
                && cache.slots >= batch.positions();
            let (attend, heads, tokens) = match self
                .attend_256_paired_tokens
                .as_ref()
                .filter(|_| pair_tokens)
            {
                Some(kernels) => {
                    let heads = if pair_heads { 2 } else { 1 };
                    (&kernels[heads - 1], heads, 2)
                }
                None => grouped
                    .filter(|_| pair_heads)
                    .map_or((single, 1, 1), |k| (k, 2, 1)),
            };
            let (attend, heads, tokens) = self
                .attend_256_quad_tokens
                .as_ref()
                .filter(|_| pair_tokens)
                .map_or((attend, heads, tokens), |k| (k, 1, 4));
            let [ox, oq, od] = out.outputs();
            let constants = [
                shape.n_head as u32,
                shape.n_head_kv as u32,
                shape.qkv_len() as u32,
                shape.q_head_len() as u32,
                shape.scale.to_bits(),
                gate,
                shape.gate_at() as u32,
                shape.window.map_or(u32::MAX, |w| w as u32),
                cache.slots as u32,
            ];
            #[cfg(not(metal_driver))]
            if packed
                && wide_prompt
                && shape.window.is_none()
                && cache.slots >= batch.positions()
                && rows.is_multiple_of(16)
            {
                let planar = commands
                    .planar_kv()
                    .map(|(scratch, end)| (Rc::clone(scratch), end))
                    .zip(self.attend_256_planar.as_ref());
                if let Some(((scratch, prefix_end), (pack, flash, query_rows))) = planar {
                    let row_width = shape.kv_dim();
                    if let Some(words) = PlanarKvScratch::words(cache.slots, row_width)
                        .filter(|&words| words <= scratch.keys.len())
                    {
                        let groups = words.div_ceil(128) as u32;
                        let x = groups.min(MAX_GROUPS);
                        let keys = scratch.keys.allocation();
                        let values = scratch.values.allocation();
                        let mixed = prefix_end.zip(self.attend_256_planar_mixed.as_ref());
                        let mut bounds = constants;
                        if let Some((end, _)) = mixed {
                            // The mixed shaders use the unused window word as a boundary.
                            bounds[7] = end;
                        }
                        let pack_cache = |commands: &mut Commands| {
                            // SAFETY: the checked scratch covers the full packed
                            // cache, including padding for the last key tile.
                            unsafe {
                                commands.dispatch(
                                    pack,
                                    &[cache.data.allocation(), keys, values, batch_words],
                                    &[(row_width / 2) as u32],
                                    [x, groups.div_ceil(x), 1],
                                );
                            }
                        };
                        let flash = if let Some((end, [prefix, suffix])) = mixed {
                            commands.independent(|commands| {
                                pack_cache(commands);
                                // SAFETY: the quad shader reads the checked packed
                                // cache and writes only the prefix output rows.
                                unsafe {
                                    commands.dispatch(
                                        prefix,
                                        &[
                                            batch_words,
                                            qkv.allocation(),
                                            cache.data.allocation(),
                                            self.single.allocation(),
                                            ox,
                                            oq,
                                            od,
                                        ],
                                        &bounds,
                                        [
                                            shape.n_head as u32,
                                            rows.min(end as usize).div_ceil(4) as u32,
                                            1,
                                        ],
                                    );
                                }
                                Ok(())
                            })?;
                            suffix
                        } else {
                            pack_cache(commands);
                            flash
                        };
                        // SAFETY: the suffix reads the packed planes after
                        // they are ready and writes only the remaining rows.
                        unsafe {
                            commands.dispatch(
                                flash,
                                &[batch_words, qkv.allocation(), keys, values, ox, oq, od],
                                &bounds,
                                [shape.n_head as u32, rows.div_ceil(*query_rows) as u32, 1],
                            );
                        }
                        return Ok(());
                    }
                }
            }

            let split = commands.split_kv().cloned().and_then(|scratch| {
                if !packed
                    || hd != 256
                    || shape.window.is_some()
                    || cache.slots < batch.positions()
                    || commands.prompt()
                {
                    return None;
                }
                let variant = if scratch.splits >= LONG_KV_SPLITS {
                    (&self.attend_256_split_wide, LONG_KV_SPLITS, 1)
                } else {
                    (&self.attend_256_split, KV_SPLITS, 1)
                };
                #[cfg(not(metal_driver))]
                let variant = if self.attend_256_split_gqa.is_some()
                    && scratch.splits >= GQA_KV_SPLITS
                    && shape.supports_grouped_split()
                {
                    (
                        &self.attend_256_split_gqa,
                        GQA_KV_SPLITS,
                        GQA_HEADS_PER_GROUP,
                    )
                } else {
                    variant
                };
                let (kernels, splits, heads_per_group) = variant;
                let scan_groups = (shape.n_head / heads_per_group) * splits;
                let words = SplitKvScratch::words(rows, shape.n_head, splits)?;
                if scan_groups > MAX_GROUPS as usize || scratch.partials.len() < words {
                    return None;
                }
                Some((scratch, kernels.as_ref()?, scan_groups as u32))
            });
            if let Some((scratch, [scan, merge], scan_groups)) = split {
                let common = [
                    batch_words,
                    qkv.allocation(),
                    cache.data.allocation(),
                    scratch.partials.allocation(),
                ];
                let grid = [shape.n_head as u32, rows as u32, 1];
                // SAFETY: shapes, outputs and scratch cover the recorded batch.
                // The scan writes disjoint partials and the merge reads them in order.
                unsafe {
                    commands.dispatch(scan, &common, &constants, [scan_groups, grid[1], 1]);
                    commands.dispatch(
                        merge,
                        &[common[0], common[1], common[2], common[3], ox, oq, od],
                        &constants,
                        grid,
                    );
                }
                return Ok(());
            }
            // SAFETY: matches attend_grouped.wgsl. The batch reads from the checked
            // cache and writes each head into its checked output row.
            unsafe {
                commands.dispatch(
                    attend,
                    &[
                        batch_words,
                        qkv.allocation(),
                        cache.data.allocation(),
                        values,
                        ox,
                        oq,
                        od,
                    ],
                    &constants,
                    [
                        (shape.n_head / heads) as u32,
                        rows.div_ceil(tokens) as u32,
                        1,
                    ],
                )
            };
        }
        Ok(())
    }
}
