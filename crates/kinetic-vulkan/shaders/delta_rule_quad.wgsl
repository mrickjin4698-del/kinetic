const LANES: u32 = DK / 4u;
const SUBGROUPS: u32 = 4u;
const TILE_STEPS: u32 = 8u;
const ROWS_PER_SUBGROUP: u32 = 4u;

var<workgroup> pass_words: vec4<u32>;
var<workgroup> queries: array<vec4<f32>, TILE_STEPS * LANES>;
var<workgroup> keys: array<vec4<f32>, TILE_STEPS * LANES>;
var<workgroup> values: array<vec4<f32>, TILE_STEPS * SUBGROUPS>;
var<workgroup> coefficients: array<vec2<f32>, TILE_STEPS>;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_id) slot: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    // All sixteen state rows belong to one value head. Its query and key
    // vectors and coefficients can be staged once for the whole group.
    let row0 = group.x * (SUBGROUPS * ROWS_PER_SUBGROUP);
    let row = row0 + slot * ROWS_PER_SUBGROUP;
    let dv = shape.head_v_dim;
    let vh = row0 / dv;
    let kh = vh % shape.n_k_heads;
    let key_dim = shape.n_k_heads * DK;
    let value_dim = shape.n_v_heads * dv;
    let query_at = kh * LANES + lane;
    let key_at = key_dim / 4u + query_at;
    let value_at = (2u * key_dim + row0) / 4u;
    let factors_at = (shape.channels + 2u * vh) / 4u;
    let high_pair = vh % 2u != 0u;
    let jstride = shape.journal_stride / 4u;
    let q_scale = 1.0 / sqrt(f32(DK));

    // All subgroups must visit the same tiles, including any checkpoint prefix.
    if tid == 0u {
        pass_words = vec4<u32>(batch[4], batch[1], batch[1] + batch[0], batch[5]);
    }
    let span = workgroupUniformLoad(&pass_words);
    let pos0 = span.y;
    let end = span.z;

    let at = row * LANES + lane;
    var s = state[at];
    var s1 = state[at + LANES];
    var s2 = state[at + 2u * LANES];
    var s3 = state[at + 3u * LANES];
    for (var start = span.x; start < end;) {
        let count = min(TILE_STEPS, end - start);
        for (var step = slot; step < count; step += SUBGROUPS) {
            let base = ((start + step) & (shape.journal_slots - 1u)) * jstride;
            let scales = journal[base + jstride - shape.n_k_heads + kh].xy;
            let shared_at = step * LANES + lane;
            queries[shared_at] = journal[base + query_at] * scales.x * q_scale;
            keys[shared_at] = journal[base + key_at] * scales.y;
            if lane < SUBGROUPS {
                values[step * SUBGROUPS + lane] = journal[base + value_at + lane];
            }
            if lane == 0u {
                let word = journal[base + factors_at];
                coefficients[step] = select(word.xy, word.zw, high_pair);
            }
        }
        workgroupBarrier();

        for (var step = 0u; step < count; step++) {
            let shared_at = step * LANES + lane;
            let q = queries[shared_at];
            let k = keys[shared_at];
            let v = values[step * SUBGROUPS + slot];
            let factors = coefficients[step];
            s = update(s, k, v.x, factors.x, factors.y);
            s1 = update(s1, k, v.y, factors.x, factors.y);
            s2 = update(s2, k, v.z, factors.x, factors.y);
            s3 = update(s3, k, v.w, factors.x, factors.y);

            let p = start + step;
            if p >= pos0 {
                let o = subgroupAdd(dot(s, q));
                let o1 = subgroupAdd(dot(s1, q));
                let o2 = subgroupAdd(dot(s2, q));
                let o3 = subgroupAdd(dot(s3, q));
                if lane == 0u {
                    let out_at = (p - pos0) * value_dim + row;
                    out[out_at] = o;
                    out[out_at + 1u] = o1;
                    out[out_at + 2u] = o2;
                    out[out_at + 3u] = o3;
                }
            }
        }
        start += count;
        // Keep the tile available until every subgroup finishes reading it.
        workgroupBarrier();
    }

    if span.w != 0u {
        state[at] = s;
        state[at + LANES] = s1;
        state[at + 2u * LANES] = s2;
        state[at + 3u * LANES] = s3;
    }
}
