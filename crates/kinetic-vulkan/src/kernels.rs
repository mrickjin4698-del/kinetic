use std::rc::Rc;

#[cfg(not(metal_driver))]
use kinetic_quant::TensorType;

use crate::commands::Commands;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::memory::DeviceBuffer;
use crate::pipeline::Kernel;

/// A kernel as build.rs wrote it for the driver: SPIR-V for Vulkan, for
/// subgroups of 32 and of 64, Metal shader source for Metal.
#[cfg(not(metal_driver))]
macro_rules! spirv {
    ($name:literal) => {
        [
            include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")).as_slice(),
            include_bytes!(concat!(env!("OUT_DIR"), "/", $name, "_64.spv")).as_slice(),
        ]
    };
}
#[cfg(not(metal_driver))]
macro_rules! matrix_spirv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))
    };
}
#[cfg(metal_driver)]
macro_rules! spirv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".metal"))
    };
}

const READ_SUM_THREADS: u64 = 256;
/// 16-byte words each read_sum invocation reads, at least; more workgroups
/// would only add scheduling overhead.
const READ_SUM_WORDS_PER_THREAD: u64 = 16;
/// The dispatch size every device supports in each dimension.
pub(crate) const MAX_GROUPS: u32 = 65535;

#[cfg(not(metal_driver))]
pub(crate) struct WorkgroupProjection {
    pub(crate) ty: TensorType,
    pub(crate) kernel: Rc<Kernel>,
    pub(crate) rows: usize,
    pub(crate) inner: usize,
}

/// The crate's kernels, built for one device.
pub struct Kernels {
    pub(crate) gemv_f32: Rc<Kernel>,
    pub(crate) gemv_f16: Rc<Kernel>,
    pub(crate) gemv_q8_0: Rc<Kernel>,
    #[cfg(not(metal_driver))]
    pub(crate) gemv_q8_coalesced: Option<Rc<Kernel>>,
    pub(crate) gemv_q4_k: Rc<Kernel>,
    /// The same sums for a pass of many tokens; see `shaders/metal`.
    #[cfg(metal_driver)]
    pub(crate) gemv_q4_k_many: Rc<Kernel>,
    #[cfg(metal_driver)]
    pub(crate) gemv_q5_k_many: Rc<Kernel>,
    #[cfg(metal_driver)]
    pub(crate) gemv_q6_k_many: Rc<Kernel>,
    pub(crate) gemv_q5_k: Rc<Kernel>,
    pub(crate) gemv_q6_k: Rc<Kernel>,
    pub(crate) gemv_iq4_nl: Rc<Kernel>,
    pub(crate) gemv_nvfp4: Rc<Kernel>,
    pub(crate) gemv_iq3_xxs: Rc<Kernel>,
    pub(crate) gemv_iq2_xs: Rc<Kernel>,
    pub(crate) gemv_q3_k: Rc<Kernel>,
    pub(crate) gemv_iq3_s: Rc<Kernel>,
    pub(crate) gemv_iq2_s: Rc<Kernel>,
    /// Products of prompt passes on the matrix units, on devices with
    /// cooperative f16 matrices (`Features::matrix_f16`).
    #[cfg(not(metal_driver))]
    pub(crate) mm: Vec<(TensorType, [Rc<Kernel>; 3])>,
    #[cfg(not(metal_driver))]
    pub(crate) mm_packed_narrow: Option<[Rc<Kernel>; 2]>,
    #[cfg(not(metal_driver))]
    pub(crate) mm_cm2: Vec<WorkgroupProjection>,
    #[cfg(not(metal_driver))]
    pub(crate) mm_pack: Option<Rc<Kernel>>,
    #[cfg(not(metal_driver))]
    pub(crate) mm_swiglu: Option<(Rc<Kernel>, Rc<Kernel>)>,
    #[cfg(not(metal_driver))]
    pub(crate) mm_pack_glu: Option<Rc<Kernel>>,
    pub(crate) experts_f32: Rc<Kernel>,
    pub(crate) experts_f16: Rc<Kernel>,
    pub(crate) experts_q8_0: Rc<Kernel>,
    pub(crate) experts_q4_k: Rc<Kernel>,
    pub(crate) experts_q5_k: Rc<Kernel>,
    pub(crate) experts_q6_k: Rc<Kernel>,
    pub(crate) experts_iq4_nl: Rc<Kernel>,
    pub(crate) experts_nvfp4: Rc<Kernel>,
    pub(crate) experts_iq3_xxs: Rc<Kernel>,
    pub(crate) experts_iq2_xs: Rc<Kernel>,
    pub(crate) experts_q3_k: Rc<Kernel>,
    pub(crate) experts_iq3_s: Rc<Kernel>,
    pub(crate) experts_iq2_s: Rc<Kernel>,
    pub(crate) route: Rc<Kernel>,
    pub(crate) mix_experts: Rc<Kernel>,
    pub(crate) quantize_q8: Rc<Kernel>,
    pub(crate) norm: Rc<Kernel>,
    pub(crate) head_input: Rc<Kernel>,
    pub(crate) swiglu: Rc<Kernel>,
    pub(crate) argmax: Rc<Kernel>,
    pub(crate) argmax_capped: Rc<Kernel>,
    pub(crate) rope: Rc<Kernel>,
    pub(crate) relative: Rc<Kernel>,
    pub(crate) residual_conv: Rc<Kernel>,
    pub(crate) depth: Rc<Kernel>,
    pub(crate) join_norm: Rc<Kernel>,
    pub(crate) control: Rc<Kernel>,
    pub(crate) short_conv: Rc<Kernel>,
    pub(crate) delta_conv: Rc<Kernel>,
    pub(crate) delta_conv_4: Option<Rc<Kernel>>,
    pub(crate) delta_conv_prompt: Option<(Rc<Kernel>, Rc<Kernel>)>,
    pub(crate) delta_prepare_norms: Rc<Kernel>,
    pub(crate) delta_rule: Rc<Kernel>,
    pub(crate) delta_rule_masked: Rc<Kernel>,
    // Clustered recurrence with separate or inline query/key normalization.
    pub(crate) delta_rule_clustered: Option<(Rc<Kernel>, Option<Rc<Kernel>>)>,
    pub(crate) delta_rule_tiled: Option<(Rc<Kernel>, usize)>,
    pub(crate) gated_norm: Rc<Kernel>,
    pub(crate) attend_64: Rc<Kernel>,
    pub(crate) attend_128: Rc<Kernel>,
    pub(crate) attend_256: Rc<Kernel>,
    pub(crate) attend_relative: [Rc<Kernel>; 3],
    pub(crate) attend_256_grouped: Option<Rc<Kernel>>,
    pub(crate) attend_packed: Option<[Rc<Kernel>; 3]>,
    pub(crate) attend_256_packed_grouped: Option<Rc<Kernel>>,
    pub(crate) attend_256_quad_tokens: Option<Rc<Kernel>>,
    pub(crate) attend_256_paired_tokens: Option<[Rc<Kernel>; 2]>,
    pub(crate) attend_256_split: Option<[Rc<Kernel>; 2]>,
    pub(crate) attend_256_split_wide: Option<[Rc<Kernel>; 2]>,
    #[cfg(not(metal_driver))]
    pub(crate) attend_256_split_gqa: Option<[Rc<Kernel>; 2]>,
    #[cfg(not(metal_driver))]
    // KV pack, Flash Attention, and query rows per workgroup.
    pub(crate) attend_256_planar: Option<(Rc<Kernel>, Rc<Kernel>, usize)>,
    #[cfg(not(metal_driver))]
    pub(crate) attend_256_planar_mixed: Option<[Rc<Kernel>; 2]>,
    read_sum: Rc<Kernel>,
    /// The batch words of a pass of one token, for GEMVs outside a model.
    pub(crate) single: DeviceBuffer<u32>,
}

/// The weight types with kernels on the matrix units, and those kernels,
/// as build.rs compiles them: for subgroups of 32 alone, which
/// `Features::matrix_f16` asks for.
#[cfg(not(metal_driver))]
const MATRIX_TYPES: [(TensorType, &str, [&[u8]; 3]); 4] = [
    (
        TensorType::Q8_0,
        "mm_q8_0",
        [
            matrix_spirv!("mm_q8_0"),
            matrix_spirv!("mm_q8_0_wide"),
            matrix_spirv!("mm_q8_0_packed"),
        ],
    ),
    (
        TensorType::Q4K,
        "mm_q4_k",
        [
            matrix_spirv!("mm_q4_k"),
            matrix_spirv!("mm_q4_k_wide"),
            matrix_spirv!("mm_q4_k_packed"),
        ],
    ),
    (
        TensorType::Q5K,
        "mm_q5_k",
        [
            matrix_spirv!("mm_q5_k"),
            matrix_spirv!("mm_q5_k_wide"),
            matrix_spirv!("mm_q5_k_packed"),
        ],
    ),
    (
        TensorType::Q6K,
        "mm_q6_k",
        [
            matrix_spirv!("mm_q6_k"),
            matrix_spirv!("mm_q6_k_wide"),
            matrix_spirv!("mm_q6_k_packed"),
        ],
    ),
];

/// Most tokens of a prompt pass on the matrix units; every state holds
/// buffers for as many.
#[cfg(not(metal_driver))]
const MATRIX_PROMPT_BATCH: usize = 512;

impl Kernels {
    /// Builds the pipelines for the kernels embedded in this crate.
    pub fn load(device: &Rc<Device>) -> Result<Kernels> {
        Kernels::load_with(device, true)
    }

    /// [`Kernels::load`], with prompt passes on the matrix units only if
    /// `matrix` and the device has them; see [`Kernels::matrix`].
    pub fn load_with(device: &Rc<Device>, matrix: bool) -> Result<Kernels> {
        let gemv = |name: &str, spirv| Kernel::new(device, name, spirv, 6, 5);
        let attend = |name, spirv| Kernel::new(device, name, spirv, 7, 9);
        let attend_relative = |name, spirv| Kernel::new(device, name, spirv, 8, 13);
        let experts = |name, spirv| Kernel::new(device, name, spirv, 8, 8);
        let matrix = cfg!(not(metal_driver)) && matrix && device.info().features.matrix_f16;
        Ok(Kernels {
            gemv_f32: gemv("gemv_f32", spirv!("gemv_f32"))?,
            gemv_f16: gemv("gemv_f16", spirv!("gemv_f16"))?,
            gemv_q8_0: gemv("gemv_q8_0", spirv!("gemv_q8_0"))?,
            #[cfg(not(metal_driver))]
            gemv_q8_coalesced: (device.info().vendor_id == 0x10de
                && device.info().features.subgroup_width() == 32)
                .then(|| {
                    let shader = matrix_spirv!("gemv_q8_coalesced").as_slice();
                    gemv("gemv_q8_coalesced", [shader; 2]).ok()
                })
                .flatten(),
            gemv_q4_k: gemv("gemv_q4_k", spirv!("gemv_q4_k"))?,
            #[cfg(metal_driver)]
            gemv_q4_k_many: gemv(
                "gemv_q4_k_many",
                include_bytes!("../shaders/metal/gemv_q4_k_many.metal"),
            )?,
            #[cfg(metal_driver)]
            gemv_q5_k_many: gemv(
                "gemv_q5_k_many",
                include_bytes!("../shaders/metal/gemv_q5_k_many.metal"),
            )?,
            #[cfg(metal_driver)]
            gemv_q6_k_many: gemv(
                "gemv_q6_k_many",
                include_bytes!("../shaders/metal/gemv_q6_k_many.metal"),
            )?,
            gemv_q5_k: gemv("gemv_q5_k", spirv!("gemv_q5_k"))?,
            gemv_q6_k: gemv("gemv_q6_k", spirv!("gemv_q6_k"))?,
            gemv_iq4_nl: gemv("gemv_iq4_nl", spirv!("gemv_iq4_nl"))?,
            gemv_nvfp4: gemv("gemv_nvfp4", spirv!("gemv_nvfp4"))?,
            gemv_iq3_xxs: gemv("gemv_iq3_xxs", spirv!("gemv_iq3_xxs"))?,
            gemv_iq2_xs: gemv("gemv_iq2_xs", spirv!("gemv_iq2_xs"))?,
            gemv_q3_k: gemv("gemv_q3_k", spirv!("gemv_q3_k"))?,
            gemv_iq3_s: gemv("gemv_iq3_s", spirv!("gemv_iq3_s"))?,
            gemv_iq2_s: gemv("gemv_iq2_s", spirv!("gemv_iq2_s"))?,
            #[cfg(not(metal_driver))]
            mm: match matrix {
                true => MATRIX_TYPES
                    .iter()
                    .map(|&(ty, name, [regular, wide, packed])| {
                        Ok((
                            ty,
                            [
                                gemv(name, [regular; 2])?,
                                gemv(&format!("{name}_wide"), [wide; 2])?,
                                gemv(&format!("{name}_packed"), [packed; 2])?,
                            ],
                        ))
                    })
                    .collect::<Result<_>>()?,
                false => Vec::new(),
            },
            #[cfg(not(metal_driver))]
            mm_packed_narrow: matrix
                .then(|| -> Result<_> {
                    Ok([
                        gemv("mm_q8_0_packed_narrow", [matrix_spirv!("mm_q8_0_packed_narrow").as_slice(); 2])?,
                        gemv("mm_q4_k_packed_narrow", [matrix_spirv!("mm_q4_k_packed_narrow").as_slice(); 2])?,
                    ])
                })
                .transpose()?,
            #[cfg(not(metal_driver))]
            // Prefer the narrow tile. Unsupported shapes fall back through
            // the wider CM2 and KHR paths.
            mm_cm2: if matrix && device.matrix2() {
                use crate::cooperative_matrix2::{
                    NARROW_TILE_INNER, NARROW_TILE_ROWS, Q8_NARROW_TILE_INNER, TILE, TILE_INNER,
                };
                let q8_tile = device.matrix_q8_narrow_tile().then(|| {
                    let shader = include_bytes!("../shaders/mm_q8_0_cm2_narrow32.spv").as_slice();
                    gemv("mm_q8_0_cm2_narrow32", [shader; 2])
                        .ok()
                        .map(|kernel| WorkgroupProjection {
                            ty: TensorType::Q8_0,
                            kernel,
                            rows: NARROW_TILE_ROWS,
                            inner: Q8_NARROW_TILE_INNER,
                        })
                }).flatten();
                let shaders = [
                    (
                        TensorType::Q8_0,
                        "mm_q8_0_cm2",
                        include_bytes!("../shaders/mm_q8_0_cm2.spv").as_slice(),
                        "mm_q8_0_cm2_narrow",
                        include_bytes!("../shaders/mm_q8_0_cm2_narrow.spv").as_slice(),
                    ),
                    (
                        TensorType::Q4K,
                        "mm_q4_k_cm2",
                        include_bytes!("../shaders/mm_q4_k_cm2.spv").as_slice(),
                        "mm_q4_k_cm2_narrow",
                        include_bytes!("../shaders/mm_q4_k_cm2_narrow.spv").as_slice(),
                    ),
                    (
                        TensorType::Q6K,
                        "mm_q6_k_cm2",
                        include_bytes!("../shaders/mm_q6_k_cm2.spv").as_slice(),
                        "mm_q6_k_cm2_narrow",
                        include_bytes!("../shaders/mm_q6_k_cm2_narrow.spv").as_slice(),
                    ),
                ];
                let legacy = shaders.into_iter().flat_map(|(ty, wide_name, wide, narrow_name, narrow)| {
                    let narrow = device.matrix_narrow_tile().then(|| {
                        gemv(narrow_name, [narrow; 2]).ok().map(|kernel| WorkgroupProjection {
                            ty, kernel, rows: NARROW_TILE_ROWS, inner: NARROW_TILE_INNER,
                        })
                    }).flatten();
                    let wide = gemv(wide_name, [wide; 2]).ok().map(|kernel| WorkgroupProjection {
                        ty, kernel, rows: TILE.0, inner: TILE_INNER,
                    });
                    narrow.into_iter().chain(wide)
                });
                q8_tile.into_iter().chain(legacy).collect()
            } else {
                Vec::new()
            },
            #[cfg(not(metal_driver))]
            mm_pack: matrix
                .then(|| Kernel::new(device, "mm_pack", [matrix_spirv!("mm_pack").as_slice(); 2], 5, 1))
                .transpose()?,
            #[cfg(not(metal_driver))]
            mm_swiglu: if matrix && device.matrix_narrow_tile() {
                let shader = include_bytes!("../shaders/mm_q4_k_cm2_swiglu.spv").as_slice();
                gemv("mm_q4_k_cm2_swiglu", [shader; 2]).ok().and_then(|swiglu| {
                    let pack = [matrix_spirv!("mm_pack_float").as_slice(); 2];
                    Kernel::new(device, "mm_pack_float", pack, 5, 1).ok().map(|pack| (swiglu, pack))
                })
            } else {
                None
            },
            #[cfg(not(metal_driver))]
            mm_pack_glu: matrix
                .then(|| {
                    let spv = [matrix_spirv!("mm_pack_glu").as_slice(); 2];
                    Kernel::new(device, "mm_pack_glu", spv, 5, 1).ok()
                })
                .flatten(),
            experts_f32: experts("experts_f32", spirv!("experts_f32"))?,
            experts_f16: experts("experts_f16", spirv!("experts_f16"))?,
            experts_q8_0: experts("experts_q8_0", spirv!("experts_q8_0"))?,
            experts_q4_k: experts("experts_q4_k", spirv!("experts_q4_k"))?,
            experts_q5_k: experts("experts_q5_k", spirv!("experts_q5_k"))?,
            experts_q6_k: experts("experts_q6_k", spirv!("experts_q6_k"))?,
            experts_iq4_nl: experts("experts_iq4_nl", spirv!("experts_iq4_nl"))?,
            experts_nvfp4: experts("experts_nvfp4", spirv!("experts_nvfp4"))?,
            experts_iq3_xxs: experts("experts_iq3_xxs", spirv!("experts_iq3_xxs"))?,
            experts_iq2_xs: experts("experts_iq2_xs", spirv!("experts_iq2_xs"))?,
            experts_q3_k: experts("experts_q3_k", spirv!("experts_q3_k"))?,
            experts_iq3_s: experts("experts_iq3_s", spirv!("experts_iq3_s"))?,
            experts_iq2_s: experts("experts_iq2_s", spirv!("experts_iq2_s"))?,
            route: Kernel::new(device, "route", spirv!("route"), 4, 4)?,
            mix_experts: Kernel::new(device, "mix_experts", spirv!("mix_experts"), 5, 3)?,
            quantize_q8: Kernel::new(device, "quantize_q8", spirv!("quantize_q8"), 3, 1)?,
            norm: Kernel::new(device, "norm", spirv!("norm"), 8, 4)?,
            head_input: Kernel::new(device, "head_input", spirv!("head_input"), 5, 2)?,
            swiglu: Kernel::new(device, "swiglu", spirv!("swiglu"), 5, 4)?,
            argmax: Kernel::new(device, "argmax", spirv!("argmax"), 3, 1)?,
            argmax_capped: Kernel::new(device, "argmax_capped", spirv!("argmax_capped"), 3, 2)?,
            rope: Kernel::new(device, "rope", spirv!("rope"), 5, 15)?,
            relative: Kernel::new(device, "relative", spirv!("relative"), 5, 16)?,
            residual_conv: Kernel::new(device, "residual_conv", spirv!("residual_conv"), 5, 11)?,
            depth: Kernel::new(device, "depth", spirv!("depth"), 5, 4)?,
            join_norm: Kernel::new(device, "join_norm", spirv!("join_norm"), 6, 2)?,
            control: Kernel::new(device, "control", spirv!("control"), 5, 1)?,
            short_conv: Kernel::new(device, "short_conv", spirv!("short_conv"), 7, 3)?,
            delta_conv: Kernel::new(device, "delta_conv", spirv!("delta_conv"), 6, 8)?,
            delta_conv_4: matrix
                .then(|| Kernel::new(device, "delta_conv_4", spirv!("delta_conv_4"), 6, 8))
                .transpose()?,
            delta_conv_prompt: (matrix && !cfg!(metal_driver))
                .then(|| -> Result<_> {
                    Ok((
                        Kernel::new(device, "delta_conv_prompt", spirv!("delta_conv_prompt"), 6, 8)?,
                        Kernel::new(device, "delta_conv_tail", spirv!("delta_conv_tail"), 3, 3)?,
                    ))
                })
                .transpose()?,
            delta_prepare_norms: Kernel::new(
                device,
                "delta_prepare_norms",
                spirv!("delta_prepare_norms"),
                2,
                4,
            )?,
            delta_rule: Kernel::new(device, "delta_rule", spirv!("delta_rule"), 4, 9)?,
            delta_rule_masked: Kernel::new(
                device,
                "delta_rule_masked",
                spirv!("delta_rule_masked"),
                4,
                9,
            )?,
            delta_rule_clustered: (matrix && device.info().vendor_id == 0x10de && !cfg!(metal_driver))
                .then(|| {
                    let shader = include_bytes!("../shaders/delta_rule_clustered.spv").as_slice();
                    Kernel::new(device, "delta_rule_clustered", [shader; 2], 4, 9).ok().map(|rule| {
                        let shader = include_bytes!("../shaders/delta_rule_clustered_inline.spv")
                            .as_slice();
                        let inline =
                            Kernel::new(device, "delta_rule_clustered_inline", [shader; 2], 4, 9)
                                .ok();
                        (rule, inline)
                    })
                })
                .flatten(),
            delta_rule_tiled: matrix
                .then(|| {
                    let (name, shader, rows) = if device.info().vendor_id == 0x10de && !cfg!(metal_driver) {
                        let shader = include_bytes!("../shaders/delta_rule_quad.spv").as_slice();
                        ("delta_rule_quad", [shader; 2], 16)
                    } else {
                        ("delta_rule_paired", spirv!("delta_rule_paired"), 8)
                    };
                    Kernel::new(device, name, shader, 4, 9).map(|kernel| (kernel, rows))
                })
                .transpose()?,
            gated_norm: Kernel::new(device, "gated_norm", spirv!("gated_norm"), 7, 5)?,
            attend_64: attend("attend_64", spirv!("attend_64"))?,
            attend_128: attend("attend_128", spirv!("attend_128"))?,
            attend_256: attend("attend_256", spirv!("attend_256"))?,
            attend_relative: [
                attend_relative("attend_relative_64", spirv!("attend_relative_64"))?,
                attend_relative("attend_relative_128", spirv!("attend_relative_128"))?,
                attend_relative("attend_relative_256", spirv!("attend_relative_256"))?,
            ],
            attend_256_grouped: matrix
                .then(|| attend("attend_256_grouped", spirv!("attend_256_grouped")))
                .transpose()?,
            attend_packed: (!cfg!(metal_driver))
                .then(|| -> Result<_> {
                    Ok([
                        attend("attend_64_packed", spirv!("attend_64_packed"))?,
                        attend("attend_128_packed", spirv!("attend_128_packed"))?,
                        attend("attend_256_packed", spirv!("attend_256_packed"))?,
                    ])
                })
                .transpose()?,
            attend_256_packed_grouped: matrix
                .then(|| {
                    attend(
                        "attend_256_packed_grouped",
                        spirv!("attend_256_packed_grouped"),
                    )
                })
                .transpose()?,
            attend_256_split: matrix
                .then(|| -> Result<_> {
                    Ok([
                        Kernel::new(device, "attend_256_split", spirv!("attend_256_split"), 4, 9)?,
                        attend("attend_256_split_merge", spirv!("attend_256_split_merge"))?,
                    ])
                })
                .transpose()?,
            #[cfg(not(metal_driver))]
            attend_256_split_gqa: (matrix && device.matrix2())
                .then(|| -> Result<_> {
                    Ok([
                        Kernel::new(
                            device,
                            "attend_256_split_gqa",
                            [matrix_spirv!("attend_256_split_gqa").as_slice(); 2],
                            4,
                            9,
                        )?,
                        attend(
                            "attend_256_split_merge_gqa",
                            [matrix_spirv!("attend_256_split_merge_gqa").as_slice(); 2],
                        )?,
                    ])
                })
                .and_then(Result::ok),
            attend_256_split_wide: matrix
                .then(|| -> Result<_> {
                    Ok([
                        Kernel::new(
                            device,
                            "attend_256_split_wide",
                            spirv!("attend_256_split_wide"),
                            4,
                            9,
                        )?,
                        attend("attend_256_split_merge_wide", spirv!("attend_256_split_merge_wide"))?,
                    ])
                })
                .transpose()?,
            #[cfg(not(metal_driver))]
            attend_256_planar: if matrix && device.matrix2() {
                let workgroup = device.matrix_flash().then(|| {
                    let shader = include_bytes!("../shaders/attend_flash_planar_cm2.spv").as_slice();
                    attend("attend_256_planar_cm2", [shader; 2])
                        .ok()
                        .map(|flash| (flash, crate::cooperative_matrix2::FLASH_QUERY_ROWS))
                }).flatten();
                let flash = workgroup.or_else(|| {
                    let shader = include_bytes!("../shaders/attend_flash_planar.spv").as_slice();
                    attend("attend_256_planar", [shader; 2]).ok().map(|flash| (flash, 16))
                });
                flash
                    .map(|(flash, rows)| {
                        Kernel::new(device, "attend_planar_pack", spirv!("attend_planar_pack"), 4, 1)
                            .map(|pack| (pack, flash, rows))
                    })
                    .transpose()?
            } else {
                None
            },
            #[cfg(not(metal_driver))]
            attend_256_planar_mixed: (matrix && device.matrix_flash())
                .then(|| {
                    let suffix =
                        include_bytes!("../shaders/attend_flash_planar_cm2_suffix.spv").as_slice();
                    Some([
                        attend(
                            "attend_256_quad_tokens_prefix",
                            spirv!("attend_256_quad_tokens_prefix"),
                        )
                        .ok()?,
                        attend("attend_256_planar_cm2_suffix", [suffix; 2]).ok()?,
                    ])
                })
                .flatten(),
            attend_256_quad_tokens: (matrix && device.info().vendor_id == 0x10de)
                .then(|| attend("attend_256_quad_tokens", spirv!("attend_256_quad_tokens")))
                .transpose()?,
            attend_256_paired_tokens: matrix
                .then(|| -> Result<_> {
                    Ok([
                        attend(
                            "attend_256_paired_tokens",
                            spirv!("attend_256_paired_tokens"),
                        )?,
                        attend(
                            "attend_256_paired_tokens_grouped",
                            spirv!("attend_256_paired_tokens_grouped"),
                        )?,
                    ])
                })
                .transpose()?,
            read_sum: Kernel::new(device, "read_sum", spirv!("read_sum"), 2, 1)?,
            single: DeviceBuffer::from_slice(device, &[1, 0, 0, 1])?,
        })
    }

    /// Whether prompt passes run their products on the matrix units, in
    /// f16 terms: close to the GEMV's sums, not equal; see
    /// [`Kernels::exact_prompt`].
    pub fn matrix(&self) -> bool {
        #[cfg(metal_driver)]
        return false;
        #[cfg(not(metal_driver))]
        !self.mm.is_empty()
    }

    /// Whether the device has the planar matrix-attention kernels.
    pub fn planar_attention(&self) -> bool {
        #[cfg(metal_driver)]
        return false;
        #[cfg(not(metal_driver))]
        self.attend_256_planar.is_some()
    }

    /// Whether a prompt pass can straddle the packed to planar boundary.
    pub fn mixed_planar_attention(&self) -> bool {
        #[cfg(metal_driver)]
        return false;
        #[cfg(not(metal_driver))]
        {
            self.attend_256_planar_mixed.is_some()
                && self.attend_256_planar.as_ref().is_some_and(|(_, _, rows)| {
                    *rows == crate::cooperative_matrix2::FLASH_QUERY_ROWS
                })
        }
    }

    /// Most tokens worth running as one prompt pass, or 0 where the device
    /// has no kernels of its own for such passes; see
    /// [`Commands::set_prompt`].
    pub fn prompt_batch(&self) -> usize {
        #[cfg(metal_driver)]
        return 64;
        #[cfg(not(metal_driver))]
        match self.mm.is_empty() {
            false => MATRIX_PROMPT_BATCH,
            true => 0,
        }
    }

    /// Reads all of `data` once and adds its sum as 32-bit words to `out[0]`.
    ///
    /// The sum is meaningless; the kernel's throughput is the achievable
    /// read bandwidth of device memory, the ceiling for memory-bound kernels.
    /// `data.len()` must be a multiple of 16.
    pub fn read_sum(
        &self,
        data: &DeviceBuffer<u8>,
        out: &DeviceBuffer<u32>,
        commands: &mut Commands,
    ) -> Result<()> {
        if !data.len().is_multiple_of(16) || out.is_empty() {
            return Err(Error::Shape(format!(
                "read_sum needs a multiple of 16 bytes and one output, got {} and {}",
                data.len(),
                out.len()
            )));
        }
        let words = (data.len() / 16) as u64;
        let groups = words
            .div_ceil(READ_SUM_THREADS * READ_SUM_WORDS_PER_THREAD)
            .clamp(1, MAX_GROUPS.into()) as u32;
        // SAFETY: matches read_sum.wgsl: `data` and `out` at bindings 0 and
        // 1 and the word count, which fits in 32 bits because buffers are
        // capped at the device's storage buffer range.
        unsafe {
            commands.dispatch(
                &self.read_sum,
                &[data.allocation(), out.allocation()],
                &[words as u32],
                [groups, 1, 1],
            )
        };
        Ok(())
    }
}
