//! The tensor-core vision kernels against plain host sums.

mod common;

use common::{gpu, Lcg};
use half::f16;
use kinetic_cuda::{DeviceBuffer, DeviceMatrix, GemvInput, VisionInput, VisionKernels, VisionOp};
use kinetic_quant::{Matrix, TensorType};

#[test]
fn matmul_matches_the_host() {
    let Some(gpu) = gpu() else { return };
    let vision = VisionKernels::load(&gpu.ctx).unwrap();
    // Neither shape fills whole blocks, and they use different tile sizes.
    for (n, rows, k) in [(150, 134, 96), (2561, 18, 64)] {
        let mut rng = Lcg(5);
        let w: Vec<f16> = (0..rows * k).map(|_| f16::from_f32(rng.f32())).collect();
        let x: Vec<f32> = (0..n * k).map(|_| rng.f32() * 50.0).collect();
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dw =
            DeviceMatrix::upload(&gpu.ctx, &Matrix::new(TensorType::F16, &bytes, rows, k)).unwrap();
        let mut dx = GemvInput::batch(&gpu.ctx, k, n).unwrap();
        dx.upload(&gpu.kernels, &x, &gpu.stream).unwrap();
        let mut y = DeviceBuffer::new(&gpu.ctx, n * rows).unwrap();
        vision
            .matmul(&gpu.kernels, &dw, &dx, n, &mut y, &gpu.stream)
            .unwrap();
        gpu.stream.synchronize().unwrap();
        let got = y.to_vec().unwrap();
        for t in 0..n {
            for r in 0..rows {
                let terms = (0..k).map(|i| x[t * k + i] as f64 * w[r * k + i].to_f64());
                let (want, size) = terms.fold((0.0, 0.0), |(s, a), v| (s + v, a + v.abs()));
                let g = got[t * rows + r] as f64;
                // the inputs' two f16 parts keep ~22 bits, the sums are f32
                let bound = size * 4e-6;
                assert!((g - want).abs() < bound, "input {t} row {r}: {g} vs {want}");
            }
        }
    }
}

#[test]
fn projection_reuses_inputs_and_keeps_quantized_weights_working() {
    let Some(gpu) = gpu() else { return };
    let (ctx, k, s) = (&gpu.ctx, &gpu.kernels, &gpu.stream);
    let v = VisionKernels::load(ctx).unwrap();
    let mut rng = Lcg(37);
    let (n, width, hidden) = (33, 128, 64);
    let data: Vec<_> = (0..n * width).map(|_| rng.f32()).collect();
    let source = DeviceBuffer::from_slice(ctx, &data).unwrap();
    let floats: Vec<u8> = (0..width * hidden)
        .flat_map(|_| f16::from_f32(rng.f32()).to_le_bytes())
        .collect();
    let mut blocks = vec![0; hidden * width / 32 * TensorType::Q8_0.block_bytes()];
    for block in blocks.chunks_exact_mut(TensorType::Q8_0.block_bytes()) {
        block[..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
        for q in &mut block[2..] {
            *q = rng.next() as u8;
        }
    }
    let up =
        DeviceMatrix::upload(ctx, &Matrix::new(TensorType::F16, &floats, hidden, width)).unwrap();
    let down =
        DeviceMatrix::upload(ctx, &Matrix::new(TensorType::Q8_0, &blocks, width, hidden)).unwrap();
    let gain = DeviceBuffer::from_slice(ctx, &[1.0; 32]).unwrap();
    let shift = DeviceBuffer::from_slice(ctx, &[0.25; 32]).unwrap();
    let bias = DeviceBuffer::from_slice(ctx, &[0.125; 64]).unwrap();
    let mut normalized = GemvInput::batch(ctx, width, n).unwrap();
    let mut activated = GemvInput::batch(ctx, hidden, n).unwrap();
    let mut reference = DeviceBuffer::new(ctx, n * width).unwrap();
    v.layer_norm(
        k,
        &source,
        (&gain, &shift),
        1e-6,
        (4 * n, 32),
        &mut normalized,
        s,
    )
    .unwrap();
    v.matmul(k, &up, &normalized, n, &mut reference, s).unwrap();
    s.synchronize().unwrap();
    let mut intermediate = vec![0.0; n * hidden];
    reference.copy_range_to(0, &mut intermediate).unwrap();
    v.bias(k, &reference, &bias, true, n, &mut activated, s)
        .unwrap();
    v.matmul(k, &down, &activated, n, &mut reference, s)
        .unwrap();

    let mut y = DeviceBuffer::new(ctx, n * width).unwrap();
    let mut float = VisionInput::new(ctx, n * width, [&up]).unwrap();
    let mut mixed = VisionInput::new(ctx, n * width, [&up, &down]).unwrap();
    assert_eq!(float.size_bytes(), n * width * size_of::<f32>());
    assert_eq!(mixed.size_bytes(), normalized.size_bytes());
    assert!(float.upload(k, &data[..33], s).is_err());
    for input in [&mut float, &mut mixed] {
        let op = VisionOp::LayerNorm {
            x: &source,
            weight: &gain,
            bias: &shift,
            eps: 1e-6,
        };
        v.project(k, input, op, &up, n, &mut y, s).unwrap();
        s.synchronize().unwrap();
        let mut got = vec![0.0; n * hidden];
        y.copy_range_to(0, &mut got).unwrap();
        assert_eq!(got, intermediate);
    }
    // An omitted quantized matrix must never launch with null scales.
    assert!(v
        .project(
            k,
            &mut float,
            VisionOp::Gelu { bias: &bias },
            &down,
            n,
            &mut y,
            s
        )
        .is_err());
    v.project(
        k,
        &mut mixed,
        VisionOp::Gelu { bias: &bias },
        &down,
        n,
        &mut y,
        s,
    )
    .unwrap();
    s.synchronize().unwrap();
    assert_eq!(y.to_vec().unwrap(), reference.to_vec().unwrap());
}

#[test]
fn attention_matches_the_host() {
    let Some(gpu) = gpu() else { return };
    let vision = VisionKernels::load(&gpu.ctx).unwrap();
    let (n, heads, hd) = (100, 2, 64);
    let width = heads * hd;
    let mut rng = Lcg(8);
    let qkv: Vec<f32> = (0..n * 3 * width).map(|_| rng.f32() * 2.0).collect();
    let dqkv = DeviceBuffer::from_slice(&gpu.ctx, &qkv).unwrap();
    let mut out = GemvInput::batch(&gpu.ctx, width, n).unwrap();
    vision
        .attention(&gpu.kernels, &dqkv, (n, heads, hd), &mut out, &gpu.stream)
        .unwrap();
    gpu.stream.synchronize().unwrap();
    let got = out.values().to_vec().unwrap();
    let at = |t: usize, part: usize, h: usize| &qkv[t * 3 * width + part * width + h * hd..][..hd];
    for t in 0..n {
        for h in 0..heads {
            let s: Vec<f64> = (0..n)
                .map(|j| {
                    let dot: f64 = at(t, 0, h)
                        .iter()
                        .zip(at(j, 1, h))
                        .map(|(a, b)| *a as f64 * *b as f64)
                        .sum();
                    dot / (hd as f64).sqrt()
                })
                .collect();
            let max = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = s.iter().map(|v| (v - max).exp()).collect();
            let sum: f64 = e.iter().sum();
            for d in 0..hd {
                let want: f64 = (0..n).map(|j| e[j] / sum * at(j, 2, h)[d] as f64).sum();
                let g = got[t * width + h * hd + d] as f64;
                assert!(
                    (g - want).abs() < 5e-3,
                    "token {t} head {h} dim {d}: {g} vs {want}"
                );
            }
        }
    }
}
