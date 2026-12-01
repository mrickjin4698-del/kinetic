// Four consecutive queries of the same head share a scan of the KV cache.
const TOKEN_ROWS: u32 = 4u;
const_assert HEADS == 1u;

@compute @workgroup_size(THREADS)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(subgroup_id) slot: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let t0 = group.y * TOKEN_ROWS;
    // In the prefix variant this slot holds the absolute boundary.
    // Both quad variants require an unwindowed cache.
    let end = shape.window;
    let prefix = end - min(batch[1], end);
    let count = select(batch[0], min(batch[0], prefix), LIMIT_PREFIX);
    if t0 >= count {
        return;
    }
    let t_last = min(t0 + TOKEN_ROWS - 1u, count - 1u);
    let head = group.x;
    let head_offset = head * shape.q_head_len;
    let kv_head = head / (shape.n_head / shape.n_kv);
    let row_words = shape.n_kv * HD / 2u;
    let first = kv_head * HD / 2u + lane;


    var queries: array<array<vec2<f32>, PAIRS>, TOKEN_ROWS>;
    var acc: array<array<vec2<f32>, PAIRS>, TOKEN_ROWS>;
    var m = vec4<f32>(LOWEST);
    var l = vec4<f32>(0.0);
    for (var q = 0u; q < TOKEN_ROWS; q++) {
        let base = min(t0 + q, t_last) * shape.stride + head_offset;
        for (var k = 0u; k < PAIRS; k++) {
            let e = base + 2u * (lane + 32u * k);
            queries[q][k] = vec2<f32>(qkv[e], qkv[e + 1u]) * shape.scale;
        }
    }

    let len = batch[1] + t0 + 1u;
    var p = slot;
    for (; p < len; p += SUBGROUPS) {
        let row = p * row_words + first;
        var qk = vec4<f32>(0.0);
        var values: array<u32, PAIRS>;
        for (var k = 0u; k < PAIRS; k++) {
            let pair = load_for_score(row + 32u * k);
            let key = unpack2x16float(pair.x);
            qk += vec4<f32>(
                dot(queries[0][k], key),
                dot(queries[1][k], key),
                dot(queries[2][k], key),
                dot(queries[3][k], key),
            );
            values[k] = pair.y;
        }
        let score = vec4<f32>(subgroupAdd(qk.x), subgroupAdd(qk.y), subgroupAdd(qk.z), subgroupAdd(qk.w));
        let next = max(m, score);
        let c = exp(m - next);
        let e = exp(score - next);
        l = l * c + e;
        for (var k = 0u; k < PAIRS; k++) {
            let v = unpack2x16float(values[k]);
            acc[0][k] = acc[0][k] * c.x + e.x * v;
            acc[1][k] = acc[1][k] * c.y + e.y * v;
            acc[2][k] = acc[2][k] * c.z + e.z * v;
            acc[3][k] = acc[3][k] * c.w + e.w * v;
        }
        m = next;
    }

    // Each query visits the same positions, in the same subgroup and
    // order, as a single-token scan. Only their causal tails differ.
    let last = t_last - t0;
    if p < len + last {
        let row = p * row_words + first;
        var keys: array<vec2<f32>, PAIRS>;
        var values: array<u32, PAIRS>;
        for (var k = 0u; k < PAIRS; k++) {
            let pair = load_for_score(row + 32u * k);
            keys[k] = unpack2x16float(pair.x);
            values[k] = pair.y;
        }
        for (var q = p - len + 1u; q <= last; q++) {
            var qk = 0.0;
            for (var k = 0u; k < PAIRS; k++) {
                qk += dot(queries[q][k], keys[k]);
            }
            let score = subgroupAdd(qk);
            let next = max(m[q], score);
            let c = exp(m[q] - next);
            let e = exp(score - next);
            l[q] = l[q] * c + e;
            for (var k = 0u; k < PAIRS; k++) {
                acc[q][k] = acc[q][k] * c + e * unpack2x16float(values[k]);
            }
            m[q] = next;
        }
    }

    for (var q = 0u; q <= last; q++) {
        save_partial(q * SUBGROUPS, slot, lane, m[q], l[q], acc[q]);
    }
    workgroupBarrier();
    for (var t = t0; t <= t_last; t++) {
        let part = (t - t0) * SUBGROUPS;
        write_output(t, head, t * shape.stride + head_offset, part, local, lane);
    }
}
