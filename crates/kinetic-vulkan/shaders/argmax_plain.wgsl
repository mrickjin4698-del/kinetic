struct Shape {
    vocab: u32,
}

var<immediate> shape: Shape;
@group(0) @binding(1) var<storage, read> logits: array<f32>;

fn read_logit(i: u32) -> f32 {
    return logits[i];
}
