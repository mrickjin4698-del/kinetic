// Four query heads sharing packed KV rows run in the same workgroup.
const TOKEN_ROWS: u32 = 1u;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(subgroup_id) warp: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let t = group.y;
    if t >= batch[0] {
        return;
    }
    let head_groups = shape.n_head / SUBGROUPS;
    let head = (group.x % head_groups) * SUBGROUPS + warp;
    let slot = group.x / head_groups;
    let p = scan(t, head, slot, lane, true);
    let at = split_at(t, head, slot);
    if lane == 0u {
        split_kv[at] = vec2<f32>(p.top, p.total);
    }
    for (var k = 0u; k < PAIRS; k++) {
        split_kv[at + 1u + lane + 32u * k] = p.values[k];
    }
}
