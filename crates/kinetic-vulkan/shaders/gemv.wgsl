// Shared part of every GEMV kernel; build.rs appends one weight format to it,
// which defines `LANES` and `block_dot`.
//
// y = W x for some rows x of the input, with one subgroup of 32 invocations
// per row of W (the host pins the subgroup size). `LANES` consecutive
// invocations share a weight block, so a subgroup covers 32 / LANES blocks
// per step. `block_dot` returns one invocation's share of a block; `blk`
// indexes the block in the whole matrix and `b` the block of the input, and
// `total` is the matrix's block count, which planar layouts need to find
// their planes.
//
// The batch says which input rows: with `head` zero, its first `batch[0]`
// rows; otherwise `batch[3]` rows from row `batch[2]`. Output row t of y
// starts at `t * stride + offset`. Each row's sums run in the same order
// whatever else is in the batch.

const ROWS_PER_GROUP: u32 = 4u;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(subgroup_id) slot: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let row = (group.y * groups.x + group.x) * ROWS_PER_GROUP + slot;
    if row >= shape.rows {
        return;
    }
    let part = lane % LANES;
    let total = shape.rows * shape.blocks_per_row;
    let weights = weight_row(row, shape.rows, shape.blocks_per_row);
    var start = 0u;
    var count = batch[0];
    if shape.head != 0u {
        start = batch[2];
        count = batch[3];
    }

    let n = shape.blocks_per_row;
    let step = 32u / LANES;
    let weight_step = step * weights.y;
    let out = shape.offset + row;
    var t = 0u;
    // four tokens at a time share each weight load; every token's sum runs
    // in the same order as alone, so batching never changes a result
    for (; t + 4u <= count; t += 4u) {
        let xb = (start + t) * n;
        let xs = vec4<u32>(xb, xb + n, xb + 2u * n, xb + 3u * n);
        var sum = vec4<f32>(0.0);
        var b = lane / LANES;
        for (; b + step < n; b += 2u * step) {
            let block = weights.x + b * weights.y;
            sum += dot4(total, block, xs + b, part)
                + dot4(total, block + weight_step, xs + b + step, part);
        }
        if b < n {
            sum += dot4(total, weights.x + b * weights.y, xs + b, part);
        }
        let all = vec4<f32>(subgroupAdd(sum.x), subgroupAdd(sum.y), subgroupAdd(sum.z), subgroupAdd(sum.w));
        if lane == 0u {
            for (var j = 0u; j < 4u; j++) {
                y[(t + j) * shape.stride + out] = all[j];
            }
        }
    }
    for (; t < count; t++) {
        let xb = (start + t) * n;
        var sum = 0.0;
        var b = lane / LANES;
        // two blocks per step keep two weight loads in flight
        for (; b + step < n; b += 2u * step) {
            let block = weights.x + b * weights.y;
            sum += block_dot(total, block, xb + b, part)
                + block_dot(total, block + weight_step, xb + b + step, part);
        }
        if b < n {
            sum += block_dot(total, weights.x + b * weights.y, xb + b, part);
        }
        sum = subgroupAdd(sum);
        if lane == 0u {
            y[t * shape.stride + out] = sum;
        }
    }
}
