// Planar f16 keys and values for the matrix-attention loader. The
// last tile is padded so masked value products read zeros.
var<immediate> pairs_per_position: u32;
@group(0) @binding(0) var<storage, read> packed: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> keys: array<u32>;
@group(0) @binding(2) var<storage, read_write> values: array<u32>;
@group(0) @binding(3) var<storage, read> batch: array<u32>;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let i = (group.y * groups.x + group.x) * 128u + lane;
    let end = batch[1] + batch[0];
    let used = end * pairs_per_position;
    let padded = ((end + 63u) / 64u) * 64u * pairs_per_position;
    if i >= padded {
        return;
    }
    var pair = vec2<u32>(0u);
    if i < used {
        pair = packed[i];
    }
    keys[i] = pair.x;
    values[i] = pair.y;
}
