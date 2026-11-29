struct Shape {
    vocab: u32,
    cap: f32,
}

var<immediate> shape: Shape;
@group(0) @binding(1) var<storage, read_write> logits: array<f32>;

// The logits read back by the host are capped as well.
fn scan_logits(base: u32, tid: u32) -> Pick {
    var value = -3.4e38;
    var index = 0xFFFFFFFFu;
    for (var i = tid; i < shape.vocab; i += THREADS) {
        let at = base + i;
        let logit = shape.cap * tanh(logits[at] / shape.cap);
        logits[at] = logit;
        if logit > value {
            value = logit;
            index = i;
        }
    }
    return Pick(value, index);
}
