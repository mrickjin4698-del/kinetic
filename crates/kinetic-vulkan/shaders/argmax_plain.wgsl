struct Shape {
    vocab: u32,
}

var<immediate> shape: Shape;
@group(0) @binding(1) var<storage, read> logits: array<f32>;

fn scan_logits(base: u32, tid: u32) -> Pick {
    var value = -3.4e38;
    var index = 0xFFFFFFFFu;
    var i = tid;
    // Issue two independent reads before the comparisons. The two values
    // still compete in the same order as in the strided scan.
    let end = shape.vocab / (2u * THREADS) * (2u * THREADS);
    for (; i < end; i += 2u * THREADS) {
        let first = logits[base + i];
        let second = logits[base + i + THREADS];
        if first > value {
            value = first;
            index = i;
        }
        if second > value {
            value = second;
            index = i + THREADS;
        }
    }
    for (; i < shape.vocab; i += THREADS) {
        let logit = logits[base + i];
        if logit > value {
            value = logit;
            index = i;
        }
    }
    return Pick(value, index);
}
