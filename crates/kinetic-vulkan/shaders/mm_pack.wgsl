// Pack one contiguous f16 row per token. Workgroup matrix loads can read
// each K tile directly, using the input width as the row stride.
struct Shape {
    blocks: u32,
}

var<immediate> shape: Shape;
@group(0) @binding(0) var<storage, read> batch: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> xd: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> packed: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> inv_scale: array<vec2<f32>>;

const THREADS: u32 = 128u;
var<workgroup> count: u32;
var<workgroup> peaks: array<f32, 4>;

fn gated(g: f32, u: f32) -> f32 {
    return g / (1.0 + exp(-g)) * u;
}

fn activation(row: u32, i: u32, width: u32) -> vec4<f32> {
    if PACK_GLU {
        let g = x[2u * row * width + i];
        let u = x[(2u * row + 1u) * width + i];
        return vec4<f32>(gated(g.x, u.x), gated(g.y, u.y), gated(g.z, u.z), gated(g.w, u.w));
    }
    return x[row * width + i];
}

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_id) slot: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    if tid == 0u {
        count = batch[0];
    }
    let tokens = workgroupUniformLoad(&count);
    let row = group.x;
    if row >= tokens {
        return;
    }
    let steps = shape.blocks;
    let width = steps * 8u;
    var peak = 0.0;
    if PACK_FLOAT || PACK_GLU {
        for (var i = tid; i < width; i += THREADS) {
            let v = activation(row, i, width);
            let a = abs(v);
            peak = max(peak, max(max(a.x, a.y), max(a.z, a.w)));
            packed[row * width + i] = vec4<f16>(v);
        }
        // Match the power-of-two scale derived from the max of the q8 scales.
        peak /= 127.0;
    } else {
        for (var b = tid; b < steps; b += THREADS) {
            peak = max(peak, xd[row * steps + b].x);
        }
    }
    let maximum = subgroupMax(peak);
    if lane == 0u {
        peaks[slot] = maximum;
    }
    workgroupBarrier();
    let top = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
    let sx = matrix_input_scale(top * 127.0);
    if tid == 0u {
        inv_scale[row] = vec2<f32>(1.0 / sx, 0.0);
    }
    // The floating-point paths already wrote the common unscaled case.
    // Only tokens that need scaling are packed again.
    if (PACK_FLOAT || PACK_GLU) && sx == 1.0 {
        return;
    }
    for (var i = tid; i < width; i += THREADS) {
        packed[row * width + i] = vec4<f16>(activation(row, i, width) * sx);
    }
}
