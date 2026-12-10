//! GEMV kernels against `kinetic_quant::dequantize` and an f64 dot product,
//! on every Vulkan device that can run them. Each test passes with a message
//! when there is none.

use std::rc::Rc;

use half::f16;
use kinetic_quant::{dequantize, Matrix, TensorType};
use kinetic_vulkan::{
    AttentionGate, AttentionShape, Batch, Commands, DeltaShape, DeltaState, DeltaWeights, Device,
    DeviceBuffer, DeviceMatrix, Error, Gating, GemvInput, Glu, HostBuffer, Instance, Kernels,
    KvCache, MatrixScratch, Out, QkvConsts, Rows, SnapshotTransfer, SplitKvScratch,
};

struct Gpu {
    device: Rc<Device>,
    kernels: Kernels,
}

fn gpus() -> Vec<Gpu> {
    let physical = match Instance::new().and_then(|i| i.physical_devices()) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("skipped: {e}");
            return Vec::new();
        }
    };
    let gpus: Vec<Gpu> = physical
        .iter()
        .filter_map(|p| match Device::new(p) {
            Ok(device) => {
                let kernels = Kernels::load(&device).unwrap();
                Some(Gpu { device, kernels })
            }
            Err(e @ Error::DeviceUnsupported(_)) => {
                eprintln!("skipped {}: {e}", p.info().name);
                None
            }
            Err(e) => panic!("{}: {e}", p.info().name),
        })
        .collect();
    if gpus.is_empty() {
        eprintln!("skipped: no Vulkan device can run the kernels");
    }
    gpus
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }

    fn f32(&mut self) -> f32 {
        self.next() as f32 / u32::MAX as f32 * 2.0 - 1.0
    }
}

/// Random blocks with sane f16 scales at the positions each format uses;
/// float types get values in [-1, 1].
fn random_matrix(ty: TensorType, rows: usize, cols: usize, rng: &mut Lcg) -> Vec<u8> {
    let blocks = rows * cols / ty.block_len();
    match ty {
        TensorType::F32 => (0..blocks).flat_map(|_| rng.f32().to_le_bytes()).collect(),
        TensorType::F16 => (0..blocks)
            .flat_map(|_| f16::from_f32(rng.f32()).to_le_bytes())
            .collect(),
        _ => {
            let size = ty.block_bytes();
            let scale_offsets: &[usize] = match ty {
                TensorType::Q4K | TensorType::Q5K => &[0, 2],
                TensorType::Q6K => &[208],
                TensorType::Q8_0
                | TensorType::IQ4NL
                | TensorType::IQ2XS
                | TensorType::IQ2S
                | TensorType::IQ3XXS
                | TensorType::IQ3S => &[0],
                TensorType::Q3K => &[108],
                TensorType::NVFP4 => &[],
                _ => unreachable!(),
            };
            let mut data: Vec<u8> = (0..blocks * size).map(|_| rng.next() as u8).collect();
            if ty == TensorType::NVFP4 {
                // E4M3 scales between 2^-4 and 2^-2
                for blk in data.chunks_exact_mut(size) {
                    blk[..4]
                        .iter_mut()
                        .for_each(|s| *s = 0x18 + (rng.next() % 16) as u8);
                }
                return data;
            }
            for blk in data.chunks_exact_mut(size) {
                for &o in scale_offsets {
                    let v = f16::from_f32(0.001 + rng.f32().abs() * 0.01);
                    blk[o..o + 2].copy_from_slice(&v.to_le_bytes());
                }
            }
            data
        }
    }
}

/// The input the kernel actually multiplies with: `x` itself for float
/// weights, its int8 copy for quantized ones.
fn effective_input(ty: TensorType, x: &[f32], input: &GemvInput) -> Vec<f32> {
    if matches!(ty, TensorType::F32 | TensorType::F16) {
        return x.to_vec();
    }
    let qs = input.quantized().to_vec().unwrap();
    let ds = input.block_scales().to_vec().unwrap();
    qs.iter()
        .enumerate()
        .map(|(i, &q)| q as f32 * ds[2 * (i / 32)])
        .collect()
}

fn check(ty: TensorType, rows: usize, cols: usize) {
    for gpu in gpus() {
        let mut rng = Lcg(ty as u64 + 1);
        let data = random_matrix(ty, rows, cols, &mut rng);
        let m = Matrix::new(ty, &data, rows, cols);
        let x: Vec<f32> = (0..cols).map(|_| rng.f32() * 3.0).collect();

        let w = DeviceMatrix::upload(&gpu.device, &m).unwrap();
        let mut input = GemvInput::new(&gpu.device, cols).unwrap();
        let y = DeviceBuffer::new(&gpu.device, rows).unwrap();
        let mut commands = Commands::new(&gpu.device).unwrap();
        input.upload(&gpu.kernels, &x, &mut commands).unwrap();
        gpu.kernels.gemv(&w, &input, &y, &mut commands).unwrap();
        commands.submit().unwrap();
        let y = y.to_vec().unwrap();

        let name = &gpu.device.info().name;
        let xe = effective_input(ty, &x, &input);
        let mut row = vec![0.0; cols];
        for (r, &got) in y.iter().enumerate() {
            dequantize(ty, m.row(r), &mut row).unwrap();
            let exact: f64 = row
                .iter()
                .zip(&xe)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            let magnitude: f64 = row
                .iter()
                .zip(&xe)
                .map(|(&a, &b)| (a as f64 * b as f64).abs())
                .sum();
            let tol = 1e-5 * magnitude + 1e-6;
            assert!(
                (got as f64 - exact).abs() <= tol,
                "{name}: {ty} row {r}: got {got}, expected {exact}"
            );
        }
    }
}

// 37 rows leave the last workgroup partly empty; 5 K-quant blocks per row
// leave some invocation groups without a block on the second step.

/// A pass recorded as one of many prompt tokens, which a driver may run
/// with kernels written for many tokens: every output has the bits the
/// same pass has without that, at the stride and offset asked for, and the
/// slots between the rows stay as they were. Passes on the matrix units
/// are checked by [`check_matrix_pass`] instead.
fn check_prompt_pass(ty: TensorType, rows: usize, cols: usize, held: usize, tokens: usize) {
    for gpu in gpus() {
        if !gpu.kernels.exact_prompt(ty) {
            eprintln!(
                "skipped {}: {ty} prompt passes run on the matrix units",
                gpu.device.info().name
            );
            continue;
        }
        let mut rng = Lcg(ty as u64 + 11 + rows as u64);
        let data = random_matrix(ty, rows, cols, &mut rng);
        let m = Matrix::new(ty, &data, rows, cols);
        let x: Vec<f32> = (0..held * cols).map(|_| rng.f32() * 3.0).collect();
        let out = Out {
            stride: rows + 8,
            offset: 3,
        };
        let w = DeviceMatrix::upload(&gpu.device, &m).unwrap();
        let mut input = GemvInput::batch(&gpu.device, cols, held).unwrap();
        let mut batch = Batch::new(&gpu.device, held, 1, 64, 0).unwrap();
        batch.set(tokens, 0, 0..0, None).unwrap();
        let mut run = |prompt: bool| {
            let y =
                DeviceBuffer::from_slice(&gpu.device, &vec![-7.5f32; held * out.stride]).unwrap();
            let mut commands = Commands::new(&gpu.device).unwrap();
            commands.set_prompt(prompt);
            batch.record_upload(&mut commands).unwrap();
            input.upload(&gpu.kernels, &x, &mut commands).unwrap();
            gpu.kernels
                .gemv_rows(&w, &input, &y, out, Rows::Tokens, &batch, &mut commands)
                .unwrap();
            commands.submit().unwrap();
            y.to_vec().unwrap()
        };
        let (alone, many) = (run(false), run(true));
        let name = &gpu.device.info().name;
        for t in 0..held {
            for i in 0..out.stride {
                let (a, b) = (alone[t * out.stride + i], many[t * out.stride + i]);
                let written = t < tokens && (out.offset..out.offset + rows).contains(&i);
                if !written {
                    assert_eq!(b, -7.5, "{name}: {ty} token {t} slot {i} was written");
                }
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{name}: {ty} token {t} slot {i}: {a} alone, {b} in a prompt pass"
                );
            }
        }
        // And the pass is not all zeros or the test above says little.
        assert!(many.iter().any(|v| *v != 0.0 && *v != -7.5));
    }
}

// 37 rows leave the last workgroup of either kernel partly empty; 21 tokens
// of 32 leave the second run over the weights partly empty.
#[test]
fn q4_k_prompt_pass_has_the_same_bits() {
    check_prompt_pass(TensorType::Q4K, 37, 5 * 256, 32, 21);
    check_prompt_pass(TensorType::Q4K, 128, 3 * 256, 64, 64);
    check_prompt_pass(TensorType::Q4K, 3, 256, 16, 1);
}

#[test]
fn q6_k_prompt_pass_has_the_same_bits() {
    check_prompt_pass(TensorType::Q6K, 37, 5 * 256, 32, 21);
    check_prompt_pass(TensorType::Q6K, 128, 3 * 256, 64, 64);
    check_prompt_pass(TensorType::Q6K, 3, 256, 16, 1);
}

#[test]
fn q5_k_prompt_pass_has_the_same_bits() {
    check_prompt_pass(TensorType::Q5K, 37, 5 * 256, 32, 21);
    check_prompt_pass(TensorType::Q5K, 128, 3 * 256, 64, 64);
    check_prompt_pass(TensorType::Q5K, 3, 256, 16, 1);
}

// Types without a kernel for many tokens take the one they always take.
#[test]
fn q8_0_prompt_pass_has_the_same_bits() {
    check_prompt_pass(TensorType::Q8_0, 37, 2 * 256, 32, 21);
}

#[test]
fn q4_k_matches_reference() {
    check(TensorType::Q4K, 37, 5 * 256);
}

#[test]
fn q5_k_matches_reference() {
    check(TensorType::Q5K, 37, 5 * 256);
}

#[test]
fn q6_k_matches_reference() {
    check(TensorType::Q6K, 37, 5 * 256);
}

#[test]
fn q8_0_matches_reference() {
    check(TensorType::Q8_0, 37, 41 * 32);
}

#[test]
fn nvfp4_matches_reference() {
    check(TensorType::NVFP4, 37, 21 * 64);
}

#[test]
fn iq2_s_matches_reference() {
    check(TensorType::IQ2S, 37, 5 * 256);
}

#[test]
fn iq3_s_matches_reference() {
    check(TensorType::IQ3S, 37, 5 * 256);
}

#[test]
fn q3_k_matches_reference() {
    check(TensorType::Q3K, 37, 5 * 256);
}

#[test]
fn iq2_xs_matches_reference() {
    check(TensorType::IQ2XS, 37, 5 * 256);
}

#[test]
fn iq3_xxs_matches_reference() {
    check(TensorType::IQ3XXS, 37, 5 * 256);
}

#[test]
fn iq4_nl_matches_reference() {
    check(TensorType::IQ4NL, 37, 41 * 32);
}

#[test]
fn f16_matches_reference() {
    check(TensorType::F16, 37, 41 * 32);
}

#[test]
fn f32_matches_reference() {
    check(TensorType::F32, 37, 41 * 32);
}

/// More than 65535 workgroups of rows, so the dispatch spans two dimensions.
#[test]
fn tall_matrix_matches_reference() {
    check(TensorType::Q8_0, 4 * 65535 + 9, 32);
}

/// Expert products: each job of a pass of `tokens` tokens against the f64
/// reference of its expert and input row, and with the bits it has when its
/// token runs alone.
fn check_experts(ty: TensorType, rows: usize, cols: usize) {
    let (count, used, tokens) = (3, 2, 5);
    for gpu in gpus() {
        let mut rng = Lcg(ty as u64 + 21);
        let data = random_matrix(ty, count * rows, cols, &mut rng);
        let m = Matrix::new(ty, &data, count * rows, cols);
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.f32() * 3.0).collect();
        let experts: Vec<u32> = (0..tokens * used).map(|_| rng.next() % 3).collect();
        let picks: Vec<u32> = experts.iter().flat_map(|&e| [e, 0]).collect();
        let out = Out {
            stride: rows + 4,
            offset: 2,
        };
        let w = DeviceMatrix::upload(&gpu.device, &m).unwrap();
        let picks = DeviceBuffer::from_slice(&gpu.device, &picks).unwrap();
        let mut input = GemvInput::batch(&gpu.device, cols, tokens).unwrap();
        let mut batch = Batch::new(&gpu.device, tokens, 1, 64, 0).unwrap();
        let mut run = |n: usize| {
            batch.set(n, 0, 0..0, None).unwrap();
            let y = DeviceBuffer::new(&gpu.device, tokens * used * out.stride).unwrap();
            let mut commands = Commands::new(&gpu.device).unwrap();
            batch.record_upload(&mut commands).unwrap();
            input.upload(&gpu.kernels, &x, &mut commands).unwrap();
            gpu.kernels
                .gemv_experts(
                    &w,
                    count,
                    used,
                    &picks,
                    &input,
                    used,
                    None,
                    &y,
                    out,
                    &batch,
                    &mut commands,
                )
                .unwrap();
            commands.submit().unwrap();
            y.to_vec().unwrap()
        };
        let (alone, all) = (run(1), run(tokens));
        let name = &gpu.device.info().name;
        let xe = effective_input(ty, &x, &input);
        let mut row = vec![0.0; cols];
        for (job, &e) in experts.iter().enumerate() {
            let xs = &xe[job / used * cols..][..cols];
            for r in 0..rows {
                dequantize(ty, m.row(e as usize * rows + r), &mut row).unwrap();
                let exact: f64 = row.iter().zip(xs).map(|(&a, &b)| a as f64 * b as f64).sum();
                let magnitude: f64 = row
                    .iter()
                    .zip(xs)
                    .map(|(&a, &b)| (a as f64 * b as f64).abs())
                    .sum();
                let got = all[job * out.stride + out.offset + r];
                assert!(
                    (got as f64 - exact).abs() <= 1e-5 * magnitude + 1e-6,
                    "{name}: {ty} job {job} row {r}: got {got}, expected {exact}"
                );
                if job < used {
                    let one = alone[job * out.stride + out.offset + r];
                    assert_eq!(one.to_bits(), got.to_bits(), "{name}: {ty} job {job} alone");
                }
            }
        }
    }
}

#[test]
fn experts_match_reference() {
    check_experts(TensorType::Q4K, 37, 5 * 256);
    check_experts(TensorType::Q5K, 37, 3 * 256);
    check_experts(TensorType::Q6K, 37, 5 * 256);
    check_experts(TensorType::Q8_0, 37, 41 * 32);
    check_experts(TensorType::IQ4NL, 37, 41 * 32);
    check_experts(TensorType::NVFP4, 37, 21 * 64);
    check_experts(TensorType::IQ3XXS, 37, 5 * 256);
    check_experts(TensorType::IQ2XS, 37, 5 * 256);
    check_experts(TensorType::Q3K, 37, 5 * 256);
    check_experts(TensorType::IQ3S, 37, 5 * 256);
    check_experts(TensorType::IQ2S, 37, 5 * 256);
    check_experts(TensorType::F16, 37, 41 * 32);
    check_experts(TensorType::F32, 37, 41 * 32);
}

/// Routing against the same choice made on the host: the experts exactly,
/// their weights within rounding.
#[test]
fn routing_picks_what_the_host_picks() {
    let (experts, used, tokens) = (40, 4, 6);
    for gpu in gpus() {
        for gating in [Gating::Softmax, Gating::Sigmoid] {
            let mut rng = Lcg(5);
            let mut logits: Vec<f32> = (0..tokens * experts).map(|_| rng.f32() * 4.0).collect();
            // A tie, which the lower index wins.
            logits[3] = logits[7];
            let bias: Vec<f32> = match gating {
                Gating::Softmax => vec![0.0; experts],
                Gating::Sigmoid => (0..experts).map(|_| rng.f32() * 0.1).collect(),
            };
            let device_logits = DeviceBuffer::from_slice(&gpu.device, &logits).unwrap();
            let device_bias = DeviceBuffer::from_slice(&gpu.device, &bias).unwrap();
            let picks = DeviceBuffer::new(&gpu.device, 2 * tokens * used).unwrap();
            let mut batch = Batch::new(&gpu.device, tokens, 1, 64, 0).unwrap();
            batch.set(tokens, 0, 0..0, None).unwrap();
            let mut commands = Commands::new(&gpu.device).unwrap();
            batch.record_upload(&mut commands).unwrap();
            gpu.kernels
                .route(
                    &batch,
                    gating,
                    &device_logits,
                    &device_bias,
                    experts,
                    used,
                    1.0,
                    &picks,
                    &mut commands,
                )
                .unwrap();
            commands.submit().unwrap();
            let picks = picks.to_vec().unwrap();
            let name = &gpu.device.info().name;
            for (t, row) in logits.chunks_exact(experts).enumerate() {
                let probs: Vec<f32> = match gating {
                    Gating::Sigmoid => row.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect(),
                    Gating::Softmax => {
                        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let e: Vec<f32> = row.iter().map(|&x| (x - max).exp()).collect();
                        let sum: f32 = e.iter().sum();
                        e.iter().map(|v| v / sum).collect()
                    }
                };
                let score = |e: usize| probs[e] + bias[e];
                let mut order: Vec<usize> = (0..experts).collect();
                order.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
                let sum: f32 = order[..used].iter().map(|&e| probs[e]).sum();
                for (s, &e) in order[..used].iter().enumerate() {
                    let at = 2 * (t * used + s);
                    let weight = f32::from_bits(picks[at + 1]);
                    assert_eq!(picks[at], e as u32, "{name}: {gating:?} token {t} pick {s}");
                    assert!(
                        (weight - probs[e] / sum).abs() < 1e-5,
                        "{name}: {gating:?} token {t} pick {s} weight {weight}"
                    );
                }
            }
        }
    }
}

/// The SiTU product against the same formula on the host.
#[test]
fn situ_matches_the_host() {
    let (len, tokens, beta, linear) = (64, 3, 4.0f32, 25.0f32);
    for gpu in gpus() {
        let mut rng = Lcg(9);
        let gu: Vec<f32> = (0..2 * tokens * len).map(|_| rng.f32() * 40.0).collect();
        let device_gu = DeviceBuffer::from_slice(&gpu.device, &gu).unwrap();
        let out = GemvInput::batch(&gpu.device, len, tokens).unwrap();
        let mut batch = Batch::new(&gpu.device, tokens, 1, 64, 0).unwrap();
        batch.set(tokens, 0, 0..0, None).unwrap();
        let mut commands = Commands::new(&gpu.device).unwrap();
        batch.record_upload(&mut commands).unwrap();
        let glu = Glu::Situ { beta, linear };
        gpu.kernels
            .swiglu(&batch, 1, glu, &device_gu, &out, &mut commands)
            .unwrap();
        commands.submit().unwrap();
        let got = out.values().to_vec().unwrap();
        for (i, &v) in got.iter().enumerate() {
            let (g, u) = (
                gu[2 * (i / len) * len + i % len],
                gu[(2 * (i / len) + 1) * len + i % len],
            );
            let u = linear * (u / linear).tanh();
            let want = beta * (g / beta).tanh() / (1.0 + (-g).exp()) * u;
            assert!(
                (v - want).abs() <= 1e-5 * want.abs().max(1.0),
                "{i}: {v} against {want}"
            );
        }
    }
}

#[test]
fn argmax_only_caps_positive_limits() {
    let vocab = 1000;
    for gpu in gpus() {
        let mut rng = Lcg(13);
        let mut logits: Vec<f32> = (0..2 * vocab).map(|_| rng.f32() * 80.0).collect();
        // Ties across lanes, both paired reads, and the scalar tail.
        for i in [7, 258, 263, 775] {
            logits[i] = 128.0;
        }
        logits[2 * vocab - 1] = 128.0;
        let best = DeviceBuffer::new(&gpu.device, 4).unwrap();
        let mut batch = Batch::new(&gpu.device, 2, 2, 64, 0).unwrap();
        batch.set(2, 0, 0..2, None).unwrap();
        for cap in [None, Some(0.0), Some(-1.0), Some(30.0)] {
            let device_logits = DeviceBuffer::from_slice(&gpu.device, &logits).unwrap();
            let mut commands = Commands::new(&gpu.device).unwrap();
            batch.record_upload(&mut commands).unwrap();
            gpu.kernels
                .argmax(&batch, &device_logits, vocab, cap, &best, &mut commands)
                .unwrap();
            commands.submit().unwrap();
            let (scored, best) = (device_logits.to_vec().unwrap(), best.to_vec().unwrap());
            for (i, (&l, &s)) in logits.iter().zip(&scored).enumerate() {
                if let Some(cap) = cap.filter(|&cap| cap > 0.0) {
                    let want = cap * (l / cap).tanh();
                    assert!((s - want).abs() <= 1e-5 * cap, "{i}: {s} against {want}");
                } else {
                    assert_eq!(s.to_bits(), l.to_bits());
                }
            }
            for (row, l) in scored.chunks_exact(vocab).enumerate() {
                let top = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let at = l.iter().position(|&v| v == top).unwrap();
                assert_eq!(
                    (best[2 * row], best[2 * row + 1]),
                    (at as u32, top.to_bits())
                );
            }
        }
    }
}

#[test]
fn quantized_input_is_within_half_a_step() {
    for gpu in gpus() {
        let mut rng = Lcg(7);
        let mut x: Vec<f32> = (0..1024).map(|_| rng.f32() * 5.0).collect();
        x[32..64].fill(0.0);
        let mut input = GemvInput::new(&gpu.device, x.len()).unwrap();
        let mut commands = Commands::new(&gpu.device).unwrap();
        input.upload(&gpu.kernels, &x, &mut commands).unwrap();
        commands.submit().unwrap();
        let qs = input.quantized().to_vec().unwrap();
        let ds = input.block_scales().to_vec().unwrap();
        for (b, (xs, q)) in x.chunks(32).zip(qs.chunks(32)).enumerate() {
            let (d, sum) = (ds[2 * b], ds[2 * b + 1]);
            let qsum: i32 = q.iter().map(|&v| v as i32).sum();
            assert_eq!(sum, d * qsum as f32, "block {b} sum");
            for (&v, &q) in xs.iter().zip(q) {
                assert!(
                    (v - q as f32 * d).abs() <= d * 0.5001,
                    "block {b}: {v} vs {q} * {d}"
                );
            }
        }
    }
}

#[test]
fn buffers_round_trip_through_staging() {
    for gpu in gpus() {
        // Larger than one 64 MiB staging chunk.
        let data: Vec<u32> = (0..(17 << 20)).collect();
        let buf = DeviceBuffer::from_slice(&gpu.device, &data).unwrap();
        assert!(buf.to_vec().unwrap() == data);
    }
}

#[test]
fn read_sum_adds_every_word() {
    for gpu in gpus() {
        let data: Vec<u8> = (0..1 << 20).map(|i| (i * 7 + 3) as u8).collect();
        let expected = data
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .fold(0u32, u32::wrapping_add);
        let buf = DeviceBuffer::from_slice(&gpu.device, &data).unwrap();
        let out = DeviceBuffer::<u32>::new(&gpu.device, 1).unwrap();
        let mut commands = Commands::new(&gpu.device).unwrap();
        gpu.kernels.read_sum(&buf, &out, &mut commands).unwrap();
        commands.submit().unwrap();
        assert_eq!(out.to_vec().unwrap(), [expected]);
    }
}

#[test]
fn commands_publish_writes_across_graphs_and_submits() {
    for gpu in gpus() {
        let dev = &gpu.device;
        let first_input = DeviceBuffer::from_slice(dev, &[1, 0, 0, 0].repeat(4)).unwrap();
        let copied = DeviceBuffer::<u8>::new(dev, 16).unwrap();
        let sum_a = DeviceBuffer::<u32>::new(dev, 1).unwrap();
        let sum_b = DeviceBuffer::<u32>::new(dev, 1).unwrap();
        let mut upload = HostBuffer::<u8>::new(dev, 16).unwrap();
        upload
            .as_mut_slice()
            .copy_from_slice(&[2, 0, 0, 0].repeat(4));
        let result = HostBuffer::<u32>::new_readback(dev, 2).unwrap();

        let mut first = Commands::new(dev).unwrap();
        first
            .independent(|commands| {
                commands.upload(&upload, 0, &copied, 0, 16)?;
                gpu.kernels.read_sum(&first_input, &sum_a, commands)
            })
            .unwrap();
        let first = first.finish().unwrap();

        let mut second = Commands::new(dev).unwrap();
        gpu.kernels.read_sum(&copied, &sum_b, &mut second).unwrap();
        second.download(&sum_a, 0, &result, 0, 1).unwrap();
        second.download(&sum_b, 0, &result, 1, 1).unwrap();
        first.launch_then(&second.finish().unwrap()).unwrap();
        assert_eq!(result.as_slice(), [4, 8]);

        let mut direct = Commands::new(dev).unwrap();
        direct.copy_buffer(&first_input, 0, &copied, 0, 16).unwrap();
        gpu.kernels.read_sum(&copied, &sum_b, &mut direct).unwrap();
        direct.download(&sum_b, 0, &result, 1, 1).unwrap();
        direct.submit().unwrap();
        // read_sum accumulates into the device value from the preceding graph.
        assert_eq!(result.as_slice(), [4, 12]);
    }
}

#[test]
fn mismatched_shapes_are_rejected() {
    for gpu in gpus() {
        let data = vec![0u8; 4 * 64 * 4];
        let w =
            DeviceMatrix::upload(&gpu.device, &Matrix::new(TensorType::F32, &data, 4, 64)).unwrap();
        let input = GemvInput::new(&gpu.device, 32).unwrap();
        let y = DeviceBuffer::new(&gpu.device, 4).unwrap();
        let mut commands = Commands::new(&gpu.device).unwrap();
        let result = gpu.kernels.gemv(&w, &input, &y, &mut commands);
        assert!(matches!(result, Err(Error::Shape(_))));
    }
}

/// A prompt pass on the matrix units, where the device has them, against
/// the f64 products of the dequantized weights and the f32 inputs: each
/// term rounds to f16 twice, so every output is within a few parts in ten
/// thousand of its terms' magnitude; and the slots between rows stay as
/// they were. With `big`, every third token's inputs go past what f16
/// holds.
fn check_matrix_pass(
    gpus: &[Gpu],
    ty: TensorType,
    rows: usize,
    cols: usize,
    held: usize,
    tokens: usize,
    big: bool,
) {
    for gpu in gpus {
        let name = &gpu.device.info().name;
        if !gpu.device.info().features.matrix_f16 {
            eprintln!("skipped {name}: no cooperative f16 matrices");
            continue;
        }
        let mut rng = Lcg(ty as u64 + 23 + rows as u64);
        let data = random_matrix(ty, rows, cols, &mut rng);
        let m = Matrix::new(ty, &data, rows, cols);
        let x: Vec<f32> = (0..held * cols)
            .map(|i| match big && (i / cols) % 3 == 1 {
                true => rng.f32() * 3.0e5,
                false => rng.f32() * 3.0,
            })
            .collect();
        let out = Out {
            stride: rows + 8,
            offset: 3,
        };
        let w = DeviceMatrix::upload(&gpu.device, &m).unwrap();
        let mut input = GemvInput::batch(&gpu.device, cols, held).unwrap();
        let mut batch = Batch::new(&gpu.device, held, 1, held, 0).unwrap();
        batch.set(tokens, 0, 0..0, None).unwrap();
        let y = DeviceBuffer::from_slice(&gpu.device, &vec![-7.5f32; held * out.stride]).unwrap();
        let mut commands = Commands::new(&gpu.device).unwrap();
        commands.set_prompt(true);
        batch.record_upload(&mut commands).unwrap();
        input.upload(&gpu.kernels, &x, &mut commands).unwrap();
        gpu.kernels
            .gemv_rows(&w, &input, &y, out, Rows::Tokens, &batch, &mut commands)
            .unwrap();
        commands.submit().unwrap();
        let y = y.to_vec().unwrap();

        if held > 64 {
            let scratch = MatrixScratch::new(&gpu.device, cols, held).unwrap();
            // The first projection is aligned for CM2 tensor stores. The
            // second exercises the unaligned fallback in the same pass.
            let offsets = [4, rows + 6];
            let stride = 2 * rows + 10;
            let grouped =
                DeviceBuffer::from_slice(&gpu.device, &vec![-7.5f32; held * stride]).unwrap();
            let mut commands = Commands::new(&gpu.device).unwrap();
            commands.set_prompt(true);
            batch.record_upload(&mut commands).unwrap();
            gpu.kernels
                .gemv_projections(
                    &offsets.map(|at| (&w, at)),
                    &input,
                    &grouped,
                    stride,
                    &batch,
                    Some(&scratch),
                    &mut commands,
                )
                .unwrap();
            commands.submit().unwrap();
            let grouped = grouped.to_vec().unwrap();
            for (t, row) in grouped.chunks_exact(stride).enumerate() {
                for (i, value) in row.iter().enumerate() {
                    let expected = offsets
                        .into_iter()
                        .find(|&at| (at..at + rows).contains(&i) && t < tokens)
                        .map_or(-7.5, |at| y[t * out.stride + out.offset + i - at]);
                    assert_eq!(
                        value.to_bits(),
                        expected.to_bits(),
                        "{name}: packed {ty} token {t} slot {i}"
                    );
                }
            }
        }

        let mut worst = 0.0f64;
        let mut row = vec![0.0; cols];
        for r in 0..rows {
            dequantize(ty, m.row(r), &mut row).unwrap();
            for t in 0..tokens {
                let xt = &x[t * cols..][..cols];
                let exact: f64 = row.iter().zip(xt).map(|(&a, &b)| a as f64 * b as f64).sum();
                let magnitude: f64 = row
                    .iter()
                    .zip(xt)
                    .map(|(&a, &b)| (a as f64 * b as f64).abs())
                    .sum();
                let got = y[t * out.stride + out.offset + r] as f64;
                let err = (got - exact).abs() / magnitude;
                worst = worst.max(err);
                assert!(
                    err <= 1e-3,
                    "{name}: {ty} token {t} row {r}: got {got}, expected {exact} of {magnitude}"
                );
            }
        }
        for t in 0..held {
            for i in 0..out.stride {
                let written = t < tokens && (out.offset..out.offset + rows).contains(&i);
                if !written {
                    assert_eq!(y[t * out.stride + i], -7.5, "{name}: token {t} slot {i}");
                }
            }
        }
        eprintln!(
            "{name}: {ty} {rows}x{cols}, {tokens} tokens: worst error {worst:.2e} of the terms"
        );
    }
}

// 37 rows and 21 tokens leave the tiles partly empty; 130 tokens take
// three tiles of tokens.
#[test]
fn q8_0_matrix_pass_matches_reference() {
    let gpus = gpus();
    check_matrix_pass(&gpus, TensorType::Q8_0, 37, 2 * 256, 32, 21, false);
    check_matrix_pass(&gpus, TensorType::Q8_0, 128, 3 * 256, 160, 130, false);
    // The CM2 workgroup path takes a partial final token tile and the same
    // power-of-two input scaling as the KHR matrix pass.
    check_matrix_pass(&gpus, TensorType::Q8_0, 128, 2048, 256, 130, true);
    // An odd number of Q8_0 blocks needs the 32-element CM2 inner tile.
    check_matrix_pass(&gpus, TensorType::Q8_0, 128, 5 * 32, 256, 130, true);
    // The packed narrow pass has partial weight and token tiles and must
    // match the wider unpacked pass, including tokens scaled to fit f16.
    check_matrix_pass(&gpus, TensorType::Q8_0, 29, 3 * 256, 160, 130, true);
}

/// Inputs past f16's range are scaled into it, not turned to infinity.
#[test]
fn matrix_passes_take_inputs_past_f16() {
    let gpus = gpus();
    for ty in [
        TensorType::Q8_0,
        TensorType::Q4K,
        TensorType::Q5K,
        TensorType::Q6K,
    ] {
        check_matrix_pass(&gpus, ty, 64, 2 * 256, 64, 40, true);
        check_matrix_pass(&gpus, ty, 65, 2 * 256, 160, 100, true);
    }
}

#[test]
fn k_quant_matrix_passes_match_reference() {
    let gpus = gpus();
    for ty in [TensorType::Q4K, TensorType::Q5K, TensorType::Q6K] {
        check_matrix_pass(&gpus, ty, 37, 5 * 256, 32, 21, false);
        check_matrix_pass(&gpus, ty, 128, 3 * 256, 160, 130, false);
        check_matrix_pass(&gpus, ty, 128, 4 * 256, 256, 130, true);
    }
    // One workgroup of the narrow CM2 tiles, and a small packed Q4_K
    // projection such as the beta/alpha matrices in Qwen3.5.
    check_matrix_pass(&gpus, TensorType::Q4K, 64, 3 * 256, 256, 130, true);
    check_matrix_pass(&gpus, TensorType::Q6K, 64, 3 * 256, 256, 130, true);
    check_matrix_pass(&gpus, TensorType::Q4K, 29, 3 * 256, 160, 130, true);
}

#[test]
fn matrix_swiglu_matches_unfused_with_partial_rows_and_scaling() {
    const WIDTH: usize = 256;
    const HELD: usize = 256;
    const TOKENS: usize = 130;
    const SENTINEL: f32 = -7.5;

    for gpu in gpus() {
        for ty in [TensorType::Q4K, TensorType::Q8_0] {
            let (device, kernels) = (&gpu.device, &gpu.kernels);
            let mut rng = Lcg(47);
            let mut matrix = || {
                let data = random_matrix(ty, WIDTH, WIDTH, &mut rng);
                DeviceMatrix::upload(device, &Matrix::new(ty, &data, WIDTH, WIDTH)).unwrap()
            };
            let (gate, up, down) = (matrix(), matrix(), matrix());
            let mut batch = Batch::new(device, HELD, 1, HELD, 0).unwrap();
            batch.set(TOKENS, 0, 0..0, None).unwrap();
            let mut input = GemvInput::batch(device, WIDTH, HELD).unwrap();
            let act = GemvInput::batch(device, WIDTH, HELD).unwrap();
            let gu = DeviceBuffer::new(device, 2 * HELD * WIDTH).unwrap();
            let scratch = MatrixScratch::new(device, WIDTH, HELD).unwrap();
            let mut x = vec![0.0; HELD * WIDTH];
            for (t, row) in x.chunks_exact_mut(WIDTH).take(TOKENS).enumerate() {
                let amplitude = match (t, t % 3) {
                    (0, _) => 80_000.0,
                    (_, 0) => 512.0,
                    _ => 1.0,
                };
                row.fill_with(|| rng.f32() * amplitude);
            }
            let blank = vec![SENTINEL; HELD * WIDTH];
            let actual = DeviceBuffer::from_slice(device, &blank).unwrap();
            let expected = DeviceBuffer::from_slice(device, &blank).unwrap();
            let mut commands = Commands::new(device).unwrap();
            commands.set_prompt(true);
            batch.record_upload(&mut commands).unwrap();
            input.upload(kernels, &x, &mut commands).unwrap();
            if !kernels
                .matrix_swiglu(
                    &batch,
                    &gate,
                    &up,
                    &down,
                    &input,
                    &gu,
                    &act,
                    &actual,
                    WIDTH,
                    Some(&scratch),
                    &mut commands,
                )
                .unwrap()
            {
                eprintln!("{}: no optimized {ty} SwiGLU kernel", device.info().name);
                continue;
            }
            kernels
                .gemv_projections(
                    &[(&gate, 0), (&up, WIDTH)],
                    &input,
                    &gu,
                    2 * WIDTH,
                    &batch,
                    Some(&scratch),
                    &mut commands,
                )
                .unwrap();
            kernels
                .swiglu(&batch, 1, Glu::Silu, &gu, &act, &mut commands)
                .unwrap();
            kernels
                .gemv_projections(
                    &[(&down, 0)],
                    &act,
                    &expected,
                    WIDTH,
                    &batch,
                    Some(&scratch),
                    &mut commands,
                )
                .unwrap();
            commands.submit().unwrap();
            let input_scales = input.block_scales().to_vec().unwrap();
            assert!(input_scales.iter().step_by(2).any(|d| d * 127.0 > 32768.0));
            let scales = act.block_scales().to_vec().unwrap();
            assert!(scales.iter().step_by(2).any(|d| d * 127.0 > 32768.0));
            let actual = actual.to_vec().unwrap();
            let expected = expected.to_vec().unwrap();
            for (i, (&got, want)) in actual.iter().zip(expected).enumerate() {
                assert!(got.is_finite(), "{ty} output {i} overflowed");
                assert_eq!(got.to_bits(), want.to_bits(), "{ty} output {i}");
            }
            assert!(actual[TOKENS * WIDTH..].iter().all(|&v| v == SENTINEL));
            eprintln!("{}: {ty} SwiGLU matched exactly", device.info().name);
        }
    }
}

/// Expert products with a scale per expert give the unscaled products
/// times their expert's scale.
#[test]
fn expert_scales_multiply_each_job() {
    let (count, used, tokens, rows, cols) = (3, 2, 2, 8, 64);
    for gpu in gpus() {
        let mut rng = Lcg(31);
        let data = random_matrix(TensorType::Q8_0, count * rows, cols, &mut rng);
        let m = Matrix::new(TensorType::Q8_0, &data, count * rows, cols);
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.f32()).collect();
        let picks: Vec<u32> = [2, 0, 1, 2].iter().flat_map(|&e| [e, 0]).collect();
        let w = DeviceMatrix::upload(&gpu.device, &m).unwrap();
        let picks = DeviceBuffer::from_slice(&gpu.device, &picks).unwrap();
        let table = [0.5f32, 2.0, -1.5];
        let scales = DeviceBuffer::from_slice(&gpu.device, &table).unwrap();
        let mut input = GemvInput::batch(&gpu.device, cols, tokens).unwrap();
        let mut batch = Batch::new(&gpu.device, tokens, 1, 64, 0).unwrap();
        batch.set(tokens, 0, 0..0, None).unwrap();
        let out = Out {
            stride: rows,
            offset: 0,
        };
        let mut run = |s: Option<&DeviceBuffer<f32>>| {
            let y = DeviceBuffer::new(&gpu.device, tokens * used * rows).unwrap();
            let mut c = Commands::new(&gpu.device).unwrap();
            batch.record_upload(&mut c).unwrap();
            input.upload(&gpu.kernels, &x, &mut c).unwrap();
            gpu.kernels
                .gemv_experts(
                    &w, count, used, &picks, &input, used, s, &y, out, &batch, &mut c,
                )
                .unwrap();
            c.submit().unwrap();
            y.to_vec().unwrap()
        };
        let (plain, scaled) = (run(None), run(Some(&scales)));
        for (j, e) in [2usize, 0, 1, 2].into_iter().enumerate() {
            for r in 0..rows {
                let i = j * rows + r;
                assert_eq!(scaled[i], plain[i] * table[e], "job {j} row {r}");
            }
        }
    }
}

#[test]
fn a_buffer_past_the_device_limit_does_not_fit() {
    for gpu in gpus() {
        let limit = gpu.device.info().max_buffer_bytes;
        let len = (limit / 4 + 1) as usize;
        match DeviceBuffer::<f32>::new(&gpu.device, len) {
            Err(e @ Error::TooLarge { .. }) => assert!(e.does_not_fit(), "{e}"),
            Err(e) => panic!("{e}"),
            Ok(_) => panic!("a buffer of {len} f32 past a limit of {limit} bytes"),
        }
        assert!(!Error::Shape("x".into()).does_not_fit());
    }
}

#[test]
fn sliding_attention_matches_contiguous_cache() {
    for gpu in gpus() {
        let positions = 20;
        let mut rng = Lcg(1);
        for (window, n_head, n_head_kv, head_dim) in [
            (1, 2, 1, 64),
            (3, 2, 1, 64),
            (6, 2, 1, 64),
            (9, 4, 2, 256),
            (6, 6, 2, 256),
        ] {
            let shape = AttentionShape {
                n_head,
                n_head_kv,
                head_dim,
                rope_dims: 0,
                rope_adjacent: false,
                norm_after_rope: false,
                gate: AttentionGate::None,
                window: Some(window),
                scale: 0.125,
                eps: 1e-5,
            };
            let ring = KvCache::new(&gpu.device, &shape, positions, 1).unwrap();
            let full = KvCache::new(&gpu.device, &shape, positions, positions).unwrap();
            assert_eq!(ring.slots(), window + 1);
            assert_eq!(full.slots(), positions);

            let mut batch = Batch::new(&gpu.device, 1, 0, positions, 0).unwrap();
            let mut qkv = DeviceBuffer::new(&gpu.device, shape.qkv_len()).unwrap();
            let constants = DeviceBuffer::from_slice(&gpu.device, &[0.0]).unwrap();
            let consts = QkvConsts {
                data: &constants,
                q_norm: None,
                k_norm: None,
                bias: None,
            };
            let out = GemvInput::batch(&gpu.device, shape.n_head * shape.head_dim, 1).unwrap();

            for pos in 0..positions {
                let input: Vec<_> = (0..shape.qkv_len()).map(|_| rng.f32()).collect();
                batch.set(1, pos, 0..0, None).unwrap();
                let mut attend = |cache, prompt| {
                    qkv.copy_from(&input).unwrap();
                    let mut commands = Commands::new(&gpu.device).unwrap();
                    commands.set_prompt(prompt);
                    batch.record_upload(&mut commands).unwrap();
                    gpu.kernels
                        .attention(&batch, &shape, &qkv, &consts, 0, cache, &out, &mut commands)
                        .unwrap();
                    commands.submit().unwrap();
                    out.values().to_vec().unwrap()
                };
                let contiguous = attend(&full, false);
                assert!(contiguous.iter().any(|&v| v != 0.0));
                for prompt in [false, true] {
                    let wrapped = attend(&ring, prompt);
                    for (i, (&a, &b)) in wrapped.iter().zip(&contiguous).enumerate() {
                        assert!(b.is_finite());
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{head_dim} wide heads, window {window}, position {pos}, prompt {prompt}, element {i}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn paired_prompt_attention_matches_single_queries() {
    for gpu in gpus() {
        if !gpu.kernels.matrix() {
            continue;
        }
        for n_head in [4, 6, 8] {
            let dev = &gpu.device;
            let rows = 80;
            let tokens = 73;
            let start = 509;
            let long_start = 4096;
            let positions = long_start + rows;
            let shape = AttentionShape {
                n_head,
                n_head_kv: 2,
                head_dim: 256,
                rope_dims: 0,
                rope_adjacent: false,
                norm_after_rope: false,
                gate: AttentionGate::PerValue,
                window: None,
                scale: 0.0625,
                eps: 1e-5,
            };
            let mut rng = Lcg(317);
            let mut cache = KvCache::new(dev, &shape, positions, rows).unwrap();
            let mut plane = || {
                (0..positions * shape.kv_dim())
                    .map(|_| f16::from_f32(rng.f32()).to_bits())
                    .collect::<Vec<_>>()
            };
            cache.load(0, &plane(), &plane()).unwrap();
            let values: Vec<f32> = (0..rows * shape.qkv_len()).map(|_| rng.f32()).collect();
            let qkv = DeviceBuffer::from_slice(dev, &values).unwrap();
            let width = shape.n_head * shape.head_dim;
            let out = GemvInput::batch(dev, width, rows).unwrap();
            let mut batch = Batch::new(dev, rows, 0, positions, 0).unwrap();
            batch.set(tokens, start, 0..0, None).unwrap();

            let split_scratch = Rc::new(SplitKvScratch::new(dev, rows, n_head).unwrap());
            let run = |batch: &Batch, shape, prompt, scratch: Option<&Rc<SplitKvScratch>>| {
                let mut commands = Commands::new(dev).unwrap();
                commands.set_prompt(prompt);
                if let Some(scratch) = scratch {
                    commands.set_split_kv(Rc::clone(scratch));
                }
                batch.record_upload(&mut commands).unwrap();
                gpu.kernels
                    .attend_prepared(batch, shape, &qkv, &cache, &out, &mut commands)
                    .unwrap();
                commands.submit().unwrap();
                out.values().to_vec().unwrap()[..tokens * width].to_vec()
            };
            let window = AttentionShape {
                window: Some(positions),
                ..shape.clone()
            };
            let single = run(&batch, &shape, false, None);
            let grouped = run(&batch, &window, true, None);
            let paired = run(&batch, &shape, true, None);
            let split = run(&batch, &shape, false, Some(&split_scratch));
            for (kind, got) in [("grouped", grouped), ("paired", paired), ("split", split)] {
                for (i, (&a, b)) in single.iter().zip(got).enumerate() {
                    assert!(a.is_finite());
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{kind} attention with {n_head} heads at element {i}"
                    );
                }
            }

            batch.set(tokens, long_start, 0..0, None).unwrap();
            let single = run(&batch, &shape, false, None);
            let wide_scratch = Rc::new(
                gpu.kernels
                    .long_decode_scratch(dev, rows, n_head, shape.supports_grouped_split())
                    .unwrap(),
            );
            let split = run(&batch, &shape, false, Some(&wide_scratch));
            for (i, (&a, b)) in single.iter().zip(split).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "long split attention with {n_head} heads at element {i}: {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn delta_journal_mask_matches_modulo_through_replay() {
    for gpu in gpus() {
        check_delta_journal_mask(&gpu, 4, 8, 30, 2);
        // Prepared prompt passes use the paired rule for power-of-two journal
        // sizes. The drafts wrap the journal and span a partial tile.
        check_delta_journal_mask(&gpu, 128, 128, 126, 7);
    }
}

#[test]
fn recurrent_snapshots_restore_only_the_live_convolution_rows() {
    let shape = DeltaShape {
        n_k_heads: 1,
        n_v_heads: 1,
        head_k_dim: 128,
        head_v_dim: 32,
        conv_taps: 4,
        eps: 1e-5,
    };
    let width = shape.conv_taps - 1;
    let channels = shape.channels();
    let bits = |a: &[f32], b: &[f32]| {
        a.iter()
            .map(|x| x.to_bits())
            .eq(b.iter().map(|x| x.to_bits()))
    };
    for gpu in gpus() {
        let dev = &gpu.device;
        let mut transfer = SnapshotTransfer::new(dev);
        let mut source = DeltaState::new(dev, &shape, 4).unwrap();
        let mut restored = DeltaState::new(dev, &shape, 4).unwrap();
        let slots = source.ring().slots();
        let mut matrices: Vec<f32> = (0..shape.head_v_dim * shape.head_k_dim)
            .map(|i| i as f32 / 512.0)
            .collect();
        matrices[0] = -0.0;
        let raw: Vec<f32> = (0..slots * channels).map(|i| i as f32 + 1.0).collect();
        source.load(&matrices).unwrap();
        source.ring_mut().load(&raw).unwrap();
        for pos in [0usize, 1, 3, 7, 8, 15] {
            let (state, past) = source.save_snapshot(pos, &mut transfer).unwrap();
            assert!(bits(&state, &matrices));
            for ch in 0..channels {
                for i in 0..width {
                    let want = (pos + i)
                        .checked_sub(width)
                        .map_or(0.0, |p| raw[(p % slots) * channels + ch]);
                    assert_eq!(past[ch * width + i].to_bits(), want.to_bits(), "at {pos}");
                }
            }
            let before = restored.ring().save().unwrap();
            restored
                .load_snapshot(pos, &state, &past, &mut transfer)
                .unwrap();
            assert!(bits(&restored.save().unwrap(), &matrices));
            let after = restored.ring().save().unwrap();
            for slot in 0..slots {
                let range = slot * channels..(slot + 1) * channels;
                let live = (pos.saturating_sub(width)..pos).any(|p| p % slots == slot);
                let expected = if live { &raw } else { &before };
                assert!(
                    bits(&after[range.clone()], &expected[range]),
                    "at {pos}, slot {slot}"
                );
            }
        }
    }
}

fn check_delta_journal_mask(gpu: &Gpu, rows: usize, slots: usize, checkpoint: usize, draft: usize) {
    let shape = DeltaShape {
        n_k_heads: 2,
        n_v_heads: 3,
        head_k_dim: 128,
        head_v_dim: 32,
        conv_taps: 3,
        eps: 1e-5,
    };
    let dev = &gpu.device;
    let k = &gpu.kernels;
    let mut batch = Batch::new(dev, rows, 0, checkpoint + rows, 0).unwrap();
    let masked = DeltaState::new(dev, &shape, slots).unwrap();
    let modulo = DeltaState::new(dev, &shape, slots + 1).unwrap();
    let mut proj = DeviceBuffer::new(dev, rows * shape.proj_len()).unwrap();
    let rec = DeviceBuffer::new(dev, rows * shape.value_dim()).unwrap();
    let out = GemvInput::batch(dev, shape.value_dim(), rows).unwrap();
    let conv =
        DeviceBuffer::from_slice(dev, &vec![0.25; shape.channels() * shape.conv_taps]).unwrap();
    let heads = DeviceBuffer::from_slice(dev, &[0.0, 0.1, 0.2, -0.05, -0.11, -0.13]).unwrap();
    let norm = DeviceBuffer::from_slice(dev, &[1.0; 32]).unwrap();
    let weights = DeltaWeights {
        conv: &conv,
        heads: &heads,
        norm: &norm,
    };
    let record = |state| {
        let mut c = Commands::new(dev).unwrap();
        c.set_prompt(true);
        batch.record_upload(&mut c).unwrap();
        k.delta_net(&batch, &shape, &proj, &weights, state, &rec, &out, &mut c)
            .unwrap();
        c.finish().unwrap()
    };
    let masked_pass = record(&masked);
    let modulo_pass = record(&modulo);
    let bits = |x: Vec<f32>| x.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let mut rng = Lcg(29);
    let mut check_pass = |pos, n, since| {
        batch.set(n, pos, 0..0, since).unwrap();
        let input: Vec<_> = (0..proj.len()).map(|_| rng.f32()).collect();
        proj.copy_from(&input).unwrap();
        masked_pass.launch().unwrap();
        let actual = bits(rec.to_vec().unwrap());
        modulo_pass.launch().unwrap();
        assert_eq!(actual, bits(rec.to_vec().unwrap()), "position {pos}");
    };
    for pos in (0..checkpoint).step_by(rows) {
        check_pass(pos, rows.min(checkpoint - pos), None);
    }
    for pos in [checkpoint, checkpoint + draft] {
        check_pass(pos, draft, Some(checkpoint));
    }
    batch
        .set_replay(checkpoint, checkpoint + draft + 1)
        .unwrap();
    for state in [&masked, &modulo] {
        let mut c = Commands::new(dev).unwrap();
        batch.record_upload(&mut c).unwrap();
        k.delta_replay(&batch, &shape, state, &rec, &mut c).unwrap();
        c.submit().unwrap();
    }
    assert_eq!(bits(masked.save().unwrap()), bits(modulo.save().unwrap()));
}

#[test]
fn packed_cache_matches_planar_with_a_different_head_width() {
    for gpu in gpus() {
        let shape = AttentionShape {
            n_head: 4,
            n_head_kv: 2,
            head_dim: 128,
            rope_dims: 0,
            rope_adjacent: false,
            norm_after_rope: false,
            gate: AttentionGate::None,
            window: None,
            scale: 0.125,
            eps: 1e-5,
        };
        let wide = AttentionShape {
            n_head: 2,
            n_head_kv: 1,
            head_dim: 256,
            ..shape.clone()
        };
        let dev = &gpu.device;
        let positions = 6;
        let pos = positions - 1;
        let mut packed = KvCache::new(dev, &wide, positions, 1).unwrap();
        let mut planar = KvCache::new(dev, &shape, positions, 1).unwrap();
        let mut rng = Lcg(38);
        let keys: Vec<_> = (0..pos * shape.kv_dim())
            .map(|_| f16::from_f32(rng.f32()).to_bits())
            .collect();
        let values: Vec<_> = (0..keys.len())
            .map(|_| f16::from_f32(rng.f32()).to_bits())
            .collect();
        let updated = [0x3c00, 0x3800];
        for cache in [&mut packed, &mut planar] {
            cache.load(0, &keys, &values).unwrap();
            assert_eq!(cache.save(0..pos).unwrap(), (keys.clone(), values.clone()));
            cache.load(1, &updated, &[]).unwrap();
            let (k, v) = cache.save(1..2).unwrap();
            let stride = shape.kv_dim();
            assert_eq!(k[..2], updated);
            assert_eq!(k[2..], keys[stride + 2..2 * stride]);
            assert_eq!(v, values[stride..2 * stride]);
        }

        let mut batch = Batch::new(dev, 1, 0, positions, 0).unwrap();
        batch.set(1, pos, 0..0, None).unwrap();
        let input: Vec<_> = (0..shape.qkv_len()).map(|_| rng.f32()).collect();
        let mut qkv = DeviceBuffer::new(dev, input.len()).unwrap();
        let constants = DeviceBuffer::from_slice(dev, &[0.0]).unwrap();
        let consts = QkvConsts {
            data: &constants,
            q_norm: None,
            k_norm: None,
            bias: None,
        };
        let out = GemvInput::batch(dev, shape.n_head * shape.head_dim, 1).unwrap();
        let mut attend = |cache| {
            qkv.copy_from(&input).unwrap();
            let mut commands = Commands::new(dev).unwrap();
            batch.record_upload(&mut commands).unwrap();
            gpu.kernels
                .attention(&batch, &shape, &qkv, &consts, 0, cache, &out, &mut commands)
                .unwrap();
            commands.submit().unwrap();
            out.values()
                .to_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        };
        assert_eq!(attend(&packed), attend(&planar));
        assert_eq!(
            packed.save(0..positions).unwrap(),
            planar.save(0..positions).unwrap()
        );
    }
}
