struct Shape {
    vocab: u32,
    cap: f32,
}

var<immediate> shape: Shape;
@group(0) @binding(1) var<storage, read_write> logits: array<f32>;

// The logits read back by the host are capped as well.
fn read_logit(i: u32) -> f32 {
    let l = shape.cap * tanh(logits[i] / shape.cap);
    logits[i] = l;
    return l;
}
