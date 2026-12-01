// Commit the live inputs after the convolution has finished reading the
// previous tail, which can occupy the same slots in a small ring.
struct Shape {
    channels: u32,
    stride: u32,
    slots: u32,
}

var<immediate> shape: Shape;
@group(0) @binding(0) var<storage, read> batch: array<u32>;
@group(0) @binding(1) var<storage, read> proj: array<f32>;
@group(0) @binding(2) var<storage, read_write> ring: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let ch = id.x;
    let back = id.y + 1u;
    if ch >= shape.channels || back > batch[0] || batch[5] == 0u {
        return;
    }
    let t = batch[0] - back;
    let slot = (batch[1] + t) % shape.slots;
    ring[slot * shape.channels + ch] = proj[t * shape.stride + ch];
}
