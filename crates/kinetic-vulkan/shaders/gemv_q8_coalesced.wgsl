// Two rows of the interleaved Q8 weight layout share a warp. The two
// accumulators keep the parts of the original 32-lane reduction separate
// until the last add, including for a batch of four input rows.
@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(subgroup_id) slot: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let row = (group.y * groups.x + group.x) * 8u + slot * 2u + (lane / 2u) % 2u;
    if row >= shape.rows {
        return;
    }
    let part = lane % 2u;
    let first = lane / 4u;
    let n = shape.blocks_per_row;
    let weights = weight_row(row, shape.rows, n);
    let half_step = 16u * weights.y;
    let total = shape.rows * n;
    let start = select(0u, batch[2], shape.head != 0u);
    let count = select(batch[0], batch[3], shape.head != 0u);
    let out = shape.offset + row;

    var token = 0u;
    for (; token + 4u <= count; token += 4u) {
        let xb = (start + token) * n;
        let xs = vec4<u32>(xb, xb + n, xb + 2u * n, xb + 3u * n);
        var a = vec4<f32>(0.0);
        var b = vec4<f32>(0.0);
        var k = first;
        for (; k + 16u < n; k += 32u) {
            let i = weights.x + k * weights.y;
            let j = i + 8u * weights.y;
            a += dot4(total, i, xs + k, part) + dot4(total, i + half_step, xs + k + 16u, part);
            b += dot4(total, j, xs + k + 8u, part) + dot4(total, j + half_step, xs + k + 24u, part);
        }
        if k < n {
            let i = weights.x + k * weights.y;
            a += dot4(total, i, xs + k, part);
            b += dot4(total, i + 8u * weights.y, xs + k + 8u, part);
        }
        for (var offset = 1u; offset <= 16u; offset *= 2u) {
            // Offset 2 addresses the other output row.
            if offset != 2u {
                a += subgroupShuffleXor(a, offset);
                b += subgroupShuffleXor(b, offset);
            }
        }
        if first == 0u && part == 0u {
            let values = a + b;
            for (var i = 0u; i < 4u; i++) {
                y[(token + i) * shape.stride + out] = values[i];
            }
        }
    }
    for (; token < count; token++) {
        let xb = (start + token) * n;
        var a = 0.0;
        var b = 0.0;
        var k = first;
        for (; k + 16u < n; k += 32u) {
            let i = weights.x + k * weights.y;
            let j = i + 8u * weights.y;
            a += block_dot(total, i, xb + k, part)
                + block_dot(total, i + half_step, xb + k + 16u, part);
            b += block_dot(total, j, xb + k + 8u, part)
                + block_dot(total, j + half_step, xb + k + 24u, part);
        }
        if k < n {
            let i = weights.x + k * weights.y;
            a += block_dot(total, i, xb + k, part);
            b += block_dot(total, i + 8u * weights.y, xb + k + 8u, part);
        }
        for (var offset = 1u; offset <= 16u; offset *= 2u) {
            if offset != 2u {
                a += subgroupShuffleXor(a, offset);
                b += subgroupShuffleXor(b, offset);
            }
        }
        if first == 0u && part == 0u {
            y[token * shape.stride + out] = a + b;
        }
    }
}
