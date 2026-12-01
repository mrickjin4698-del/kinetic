const TOKEN_ROWS: u32 = 1u;
var<workgroup> weights: array<f32, KV_SPLITS>;
var<workgroup> group_peaks: array<f32, SUBGROUPS>;
var<workgroup> group_masses: array<f32, SUBGROUPS>;

fn merge_wide(t: u32, head: u32, local: u32, subgroup: u32, lane: u32) {
    let present = local < KV_SPLITS;
    let part = split_kv[split_at(t, head, min(local, KV_SPLITS - 1u))];
    let peak = subgroupMax(select(LOWEST, part.x, present));
    if lane == 0u {
        group_peaks[subgroup] = peak;
    }
    workgroupBarrier();
    var top = group_peaks[0];
    for (var i = 1u; i < SUBGROUPS; i++) {
        top = max(top, group_peaks[i]);
    }
    let weight = select(0.0, exp(part.x - top), present);
    let mass = subgroupAdd(part.y * weight);
    if present {
        weights[local] = weight;
    }
    if lane == 0u {
        group_masses[subgroup] = mass;
    }
    workgroupBarrier();
    var denom = group_masses[0];
    for (var i = 1u; i < SUBGROUPS; i++) {
        denom += group_masses[i];
    }
    let qb = t * shape.stride + head * shape.q_head_len;
    let out = (t * shape.n_head + head) * HD;
    for (var e = local; e < HD; e += THREADS) {
        var sum = 0.0;
        for (var part = 0u; part < KV_SPLITS; part++) {
            let pair = split_kv[split_at(t, head, part) + 1u + e / 2u];
            sum += pair[e % 2u] * weights[part];
        }
        var value = sum / denom;
        if shape.gate == 1u {
            value /= 1.0 + exp(-qkv[qb + HD + e]);
        } else if shape.gate == 2u {
            value /= 1.0 + exp(-qkv[t * shape.stride + shape.gate_at + head]);
        }
        put_q8(out + e, value, lane);
    }
}

@compute @workgroup_size(THREADS)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(subgroup_id) slot: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let t = group.y;
    if t >= batch[0] {
        return;
    }
    merge_wide(t, group.x, local, slot, lane);
}
