//! Exactness of the GPU path on a real model: batches and rollbacks must not
//! change a single bit of the logits.
//!
//! KINETIC_TEST_GGUF=model.gguf cargo test --release -p kinetic-models --features cuda -- --ignored

#![cfg(feature = "cuda")]

use std::cell::Cell;

use kinetic_gguf::GgufFile;
use kinetic_models::cuda::{CudaModel, CudaRunner, CudaState, Placement, Run};
use kinetic_models::speculative::Target;
use kinetic_models::warm::{Runner, Warm};
use kinetic_models::Input;

const PROMPT: [u32; 12] = [1, 400, 1000, 23, 5000, 77, 901, 12, 3333, 600, 45, 2024];
const NEXT: [u32; 6] = [300, 3000, 30, 7, 777, 90];

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore = "needs KINETIC_TEST_GGUF with a CUDA image-compatible model"]
fn interleaved_prefill_preserves_separate_batch_logits() {
    let path = std::env::var("KINETIC_TEST_GGUF").expect("set KINETIC_TEST_GGUF");
    let file = GgufFile::open(path).unwrap();
    let model = kinetic_models::load(&file).unwrap();
    let gpu = CudaModel::load(&model, 640).unwrap();
    let image = |width: usize, height: usize, seed: usize| -> Vec<f32> {
        (0..width * height * gpu.n_embd())
            .map(|i| ((i * 71 + seed) % 131) as f32 / 131.0 - 0.5)
            .collect()
    };
    let small = image(4, 4, 1);
    let narrow = image(2, 3, 2);
    let wide = image(9, 7, 3);
    let tokens: Vec<u32> = (0..49).map(|i| (i * 17 + 1) as u32).collect();
    let inputs = [
        Input::Tokens(&tokens[..5]),
        Input::Image {
            rows: &small,
            width: 4,
            height: 4,
        },
        Input::Tokens(&tokens[5..9]),
        Input::Image {
            rows: &narrow,
            width: 2,
            height: 3,
        },
        Input::Image {
            rows: &wide,
            width: 9,
            height: 7,
        },
        Input::Tokens(&tokens),
        Input::Image {
            rows: &narrow,
            width: 2,
            height: 3,
        },
        Input::Tokens(&tokens[..7]),
    ];
    let mut packed = gpu.new_state().unwrap();
    gpu.run_inputs(&mut packed, &inputs).unwrap();

    let mut separate = gpu.new_state().unwrap();
    for input in &inputs {
        gpu.run_inputs(&mut separate, std::slice::from_ref(input))
            .unwrap();
    }
    assert_eq!(packed.len(), separate.len());
    let expected = gpu.run(&mut separate, &NEXT, true).unwrap();
    let actual = gpu.run(&mut packed, &NEXT, true).unwrap();
    assert!(bits(&actual.logits) == bits(&expected.logits));
    assert!(bits(&actual.hidden) == bits(&expected.hidden));
}

#[test]
#[ignore = "needs KINETIC_TEST_GGUF with a CUDA image-compatible model"]
fn restore_and_truncate_preserve_image_rotary_positions() {
    let path = std::env::var("KINETIC_TEST_GGUF").expect("set KINETIC_TEST_GGUF");
    let file = GgufFile::open(path).unwrap();
    let model = kinetic_models::load(&file).unwrap();
    let gpu = CudaModel::load(&model, 256).unwrap();
    assert!(gpu.takes_images());
    let image = |width: usize, height: usize, phase: usize| -> Vec<f32> {
        (0..width * height * gpu.n_embd())
            .map(|i| ((i * 67 + phase) % 127) as f32 / 127.0 - 0.5)
            .collect()
    };
    let retained = image(13, 5, 1);
    let discarded = image(9, 7, 2);
    let replacement = image(4, 3, 3);
    let prefix = [
        Input::Tokens(&PROMPT[..4]),
        Input::Image {
            rows: &retained,
            width: 13,
            height: 5,
        },
        Input::Tokens(&PROMPT[4..]),
    ];
    let after = |state: &mut CudaState| {
        gpu.run_inputs(
            state,
            &[Input::Image {
                rows: &replacement,
                width: 4,
                height: 3,
            }],
        )
        .unwrap();
        bits(&gpu.run(state, &NEXT, false).unwrap().logits)
    };
    let runner = CudaRunner {
        gpu: &gpu,
        model: &model,
        spare: Cell::new(None),
    };
    let mut state = gpu.new_state().unwrap();
    gpu.run_inputs(&mut state, &prefix).unwrap();
    runner.mark(&mut state);
    let mark = state.len();
    assert!(gpu.try_mark_prefix(&state, 0).unwrap().is_none());
    let resident = gpu.try_mark_prefix(&state, 128 << 20).unwrap();
    let host = gpu.host_state(&model, &state).unwrap();

    gpu.run_inputs(
        &mut state,
        &[Input::Image {
            rows: &discarded,
            width: 9,
            height: 7,
        }],
    )
    .unwrap();
    gpu.run(&mut state, &NEXT, false).unwrap();
    assert_eq!(gpu.truncate(&model, &mut state, mark).unwrap(), mark);
    let truncated = after(&mut state);
    if let Some(resident) = resident {
        eprintln!(
            "checked a {}-byte resident image mark",
            resident.size_bytes()
        );
        assert_eq!(resident.position(), mark);
        gpu.restore_prefix_mark(&mut state, &resident).unwrap();
        assert_eq!(state.len(), mark);
        assert_eq!(after(&mut state), truncated);
    }

    gpu.reset_state(&mut state).unwrap();
    gpu.run_inputs(&mut state, &prefix).unwrap();
    let fresh = after(&mut state);
    assert_eq!(truncated, fresh);

    gpu.load_state(&mut state, &host).unwrap();
    assert_eq!(after(&mut state), fresh);
}

/// One test, so one model on the device: capturing the decode graph on one
/// thread forbids other threads' synchronous copies in the same context.
#[test]
#[ignore = "needs KINETIC_TEST_GGUF"]
fn batches_and_rollbacks_change_no_bit() {
    let path = std::env::var("KINETIC_TEST_GGUF").expect("set KINETIC_TEST_GGUF");
    let file = GgufFile::open(&path).unwrap();
    let model = kinetic_models::load(&file).unwrap();
    let gpu = CudaModel::load(&model, 64).unwrap();
    let whole = logits(&gpu);
    a_batch_matches_token_by_token(&gpu);
    rollback_leaves_the_state_as_if_never_run(&gpu);
    a_host_copy_restores_the_state(&gpu, &model);
    shared_passes_match_running_alone(&gpu);
    let predicted = predictions(&gpu);
    let full = gpu.weight_bytes();
    drop(gpu);

    // The layers over two devices: device 0 twice, which runs every copy
    // and hand-over between them, and devices 0 and 1 where there are two.
    let two = kinetic_cuda::Device::count().unwrap_or(0) >= 2;
    for devices in [vec![0, 0], vec![0, 1]]
        .into_iter()
        .filter(|d| two || d[1] == 0)
    {
        let placement = Placement {
            devices: devices.clone(),
            ..Placement::default()
        };
        let spread = CudaModel::load_with(&model, 64, placement).unwrap();
        assert_eq!(spread.device_split().len(), 2, "{devices:?}");
        assert_eq!(logits(&spread), whole, "{devices:?}");
        assert_eq!(predictions(&spread), predicted, "{devices:?}");
        a_batch_matches_token_by_token(&spread);
        rollback_leaves_the_state_as_if_never_run(&spread);
        a_host_copy_restores_the_state(&spread, &model);
    }

    // A prompt of several full passes, whose hidden rows come back from the
    // last device while the first goes on with the next pass.
    let single = CudaModel::load(&model, LONG + 8).unwrap();
    let whole_long = long_prompt(&single);
    state_only_prompt_preserves_logits(&single);
    drop(single);
    for devices in [vec![0, 0], vec![0, 1]]
        .into_iter()
        .filter(|d| two || d[1] == 0)
    {
        let placement = Placement {
            devices: devices.clone(),
            ..Placement::default()
        };
        let spread = CudaModel::load_with(&model, LONG + 8, placement).unwrap();
        assert!(long_prompt(&spread) == whole_long, "{devices:?}");
    }

    // Half the layers on the host, as when the device is too small.
    let layers = model.n_layers();
    let placement = Placement {
        gpu_layers: Some(layers / 2),
        ..Placement::default()
    };
    let split = CudaModel::load_with(&model, 64, placement).unwrap();
    assert_eq!(split.host_layers(), layers - layers / 2);
    a_batch_matches_token_by_token(&split);
    rollback_leaves_the_state_as_if_never_run(&split);
    a_host_copy_restores_the_state(&split, &model);
    a_reset_state_is_a_fresh_one(&split);
    drop(split);

    // A device with room for about half the weights.
    let placement = Placement {
        device_bytes: Some(full / 2),
        ..Placement::default()
    };
    let capped = CudaModel::load_with(&model, 64, placement).unwrap();
    assert!(capped.host_layers() > 0 && capped.host_layers() < layers);
    assert!(capped.weight_bytes() <= full / 2);
    a_batch_matches_token_by_token(&capped);
}

/// Tokens of the long prompt: more than two full prefill batches.
const LONG: usize = 1100;

/// The hidden rows and last logits of a long prompt, as bits.
fn long_prompt(gpu: &CudaModel) -> (Vec<u32>, Vec<u32>) {
    let tokens: Vec<u32> = (0..LONG).map(|i| (i * 7919 % 4000 + 10) as u32).collect();
    let mut state = gpu.new_state().unwrap();
    let out = gpu.run(&mut state, &tokens, false).unwrap();
    (bits(&out.hidden), bits(&out.logits))
}

/// A state-only prefix leaves later steps with the same logits and hidden rows.
fn state_only_prompt_preserves_logits(gpu: &CudaModel) {
    let prompt: Vec<u32> = (0..LONG).map(|i| (i * 7919 % 4000 + 10) as u32).collect();
    let mut full = gpu.new_state().unwrap();
    let mut prefix = gpu.new_state().unwrap();
    // Record a decode step before borrowing the wide prefill scratch.
    gpu.run_greedy(&mut full, &[1], false).unwrap();
    gpu.run_greedy(&mut prefix, &[1], false).unwrap();
    gpu.run_greedy(&mut full, &prompt, false).unwrap();
    gpu.advance_state(&mut prefix, &prompt);
    for step in NEXT.chunks(1) {
        let expected = gpu.run(&mut full, step, false).unwrap();
        let actual = gpu.run(&mut prefix, step, false).unwrap();
        assert_eq!(bits(&actual.logits), bits(&expected.logits));
        assert_eq!(bits(&actual.hidden), bits(&expected.hidden));
    }
}

/// The prediction block's output over the prompt, each position's hidden
/// state with the token after it, as bits; `None` without a block.
fn predictions(gpu: &CudaModel) -> Option<Vec<u32>> {
    let mut mtp = gpu.new_mtp_state().unwrap()?;
    let mut state = gpu.new_state().unwrap();
    let hidden = gpu.run(&mut state, &PROMPT, false).unwrap().hidden;
    let d = hidden.len() / PROMPT.len();
    let rows = &hidden[..(PROMPT.len() - 1) * d];
    Some(bits(
        &gpu.mtp_forward(&mut mtp, rows, &PROMPT[1..]).unwrap(),
    ))
}

/// The logits after a prompt and then each of a few single tokens, as bits.
fn logits(gpu: &CudaModel) -> Vec<u32> {
    let mut state = gpu.new_state().unwrap();
    let mut all = bits(&gpu.run(&mut state, &PROMPT, false).unwrap().logits);
    for &t in &NEXT {
        all.extend(bits(&gpu.run(&mut state, &[t], false).unwrap().logits));
    }
    all
}

/// A state reset after a sequence gives what a new one gives, on every
/// layer, those on the host too.
fn a_reset_state_is_a_fresh_one(gpu: &CudaModel) {
    let mut fresh = gpu.new_state().unwrap();
    let expected = gpu.run(&mut fresh, &NEXT, true).unwrap().logits;

    let mut reused = gpu.new_state().unwrap();
    gpu.run(&mut reused, &PROMPT, false).unwrap();
    gpu.reset_state(&mut reused).unwrap();
    let logits = gpu.run(&mut reused, &NEXT, true).unwrap().logits;
    assert_eq!(bits(&logits), bits(&expected));
}

fn a_batch_matches_token_by_token(gpu: &CudaModel) {
    let vocab = gpu.n_vocab();
    let mut batched = gpu.new_state().unwrap();
    gpu.run(&mut batched, &PROMPT, false).unwrap();
    let all = gpu.run(&mut batched, &NEXT, true).unwrap().logits;

    let mut single = gpu.new_state().unwrap();
    gpu.run(&mut single, &PROMPT, false).unwrap();
    for (i, &t) in NEXT.iter().enumerate() {
        let logits = gpu.run(&mut single, &[t], false).unwrap().logits;
        assert_eq!(bits(&logits), bits(&all[i * vocab..][..vocab]), "row {i}");
    }
}

fn rollback_leaves_the_state_as_if_never_run(gpu: &CudaModel) {
    let mut rolled = gpu.new_state().unwrap();
    gpu.run(&mut rolled, &PROMPT, false).unwrap();
    gpu.checkpoint(&mut rolled).unwrap();
    gpu.run(&mut rolled, &NEXT, true).unwrap();
    gpu.rollback(&mut rolled, 2).unwrap();
    let after_rollback = gpu.run(&mut rolled, &[42], false).unwrap().logits;

    let mut plain = gpu.new_state().unwrap();
    gpu.run(&mut plain, &PROMPT, false).unwrap();
    gpu.run(&mut plain, &NEXT[..2], false).unwrap();
    let expected = gpu.run(&mut plain, &[42], false).unwrap().logits;
    assert_eq!(rolled.len(), plain.len());
    assert_eq!(bits(&after_rollback), bits(&expected));
}

fn a_host_copy_restores_the_state<'m>(gpu: &CudaModel<'m>, model: &kinetic_models::Model<'m>) {
    let mut state = gpu.new_state().unwrap();
    gpu.run(&mut state, &PROMPT, false).unwrap();
    let runner = CudaRunner {
        gpu,
        model,
        spare: Cell::new(None),
    };
    runner.mark(&mut state);
    let host = gpu.host_state(model, &state).unwrap();
    let mut restored = gpu.device_state(&host).unwrap();
    let expected = gpu.run(&mut state, &NEXT, true).unwrap().logits;
    let logits = gpu.run(&mut restored, &NEXT, true).unwrap().logits;
    assert_eq!(bits(&logits), bits(&expected));
}

/// Sequences sharing passes, one of them verifying a draft inside a
/// checkpoint, get exactly what each gets alone.
fn shared_passes_match_running_alone(gpu: &CudaModel) {
    let prompts: [&[u32]; 3] = [&PROMPT, &NEXT, &PROMPT[3..]];
    let fresh = || -> Vec<CudaState> {
        prompts
            .iter()
            .map(|p| {
                let mut s = gpu.new_state().unwrap();
                gpu.run(&mut s, p, false).unwrap();
                s
            })
            .collect()
    };
    let (mut shared, mut alone) = (fresh(), fresh());
    let steps: [[&[u32]; 3]; 3] = [
        [&[42], &[7, 8, 9, 10], &[5, 6]],
        [&[43], &[11], &[600]],
        [&[44, 45], &[12, 13], &[1000]],
    ];
    for (step, tokens) in steps.iter().enumerate() {
        for (i, s) in shared.iter_mut().chain(&mut alone).enumerate() {
            if i % 3 == 1 && step == 0 {
                gpu.checkpoint(s).unwrap();
            }
        }
        let all_rows = |i: usize| i == 1;
        let mut runs: Vec<Run> = shared
            .iter_mut()
            .zip(tokens)
            .enumerate()
            .map(|(i, (state, tokens))| Run {
                state,
                tokens,
                all_rows: all_rows(i),
                logits: i != 2,
            })
            .collect();
        let got = gpu.run_many(&mut runs).unwrap();
        for (i, ((state, tokens), ran)) in alone.iter_mut().zip(tokens).zip(&got).enumerate() {
            let want = gpu.run(state, tokens, all_rows(i)).unwrap();
            assert_eq!(
                bits(&ran.forward.hidden),
                bits(&want.hidden),
                "step {step} run {i}"
            );
            if i != 2 {
                assert_eq!(
                    bits(&ran.forward.logits),
                    bits(&want.logits),
                    "step {step} run {i}"
                );
            }
            let vocab = gpu.n_vocab();
            let best: Vec<u32> = want
                .logits
                .chunks_exact(vocab)
                .map(kinetic_models::speculative::argmax)
                .collect();
            assert_eq!(ran.greedy, best, "step {step} run {i}");
        }
        if step == 0 {
            gpu.rollback(&mut shared[1], 2).unwrap();
            gpu.rollback(&mut alone[1], 2).unwrap();
        }
    }
}

/// Where a prompt is cut into batches changes no bit, as long as the cuts
/// fall on the grid.
#[test]
#[ignore = "needs KINETIC_TEST_GGUF"]
fn prompt_cuts_change_no_bit() {
    let path = std::env::var("KINETIC_TEST_GGUF").expect("set KINETIC_TEST_GGUF");
    let file = GgufFile::open(&path).unwrap();
    let model = kinetic_models::load(&file).unwrap();
    let gpu = CudaModel::load(&model, 2048).unwrap();
    let vocab = gpu.n_vocab() as u32;
    let tokens: Vec<u32> = (0..1300u32).map(|i| (100 + i * 7919) % vocab).collect();
    let run_cut = |cuts: &[usize]| {
        let mut state = gpu.new_state().unwrap();
        let mut start = 0;
        let mut logits = Vec::new();
        for &end in cuts.iter().chain([&tokens.len()]) {
            logits = gpu
                .run(&mut state, &tokens[start..end], false)
                .unwrap()
                .logits;
            start = end;
        }
        bits(&logits)
    };
    let cold = run_cut(&[]);
    for cuts in [
        &[96][..],
        &[32, 640],
        &[256, 512, 768, 1024],
        &[1024],
        &[1280],
        &[704, 1216, 1248],
    ] {
        assert_eq!(run_cut(cuts), cold, "{cuts:?}");
    }
    warm_batches_keep_last_logits_and_checkpoints(&gpu, &model, &tokens, &cold);
}

fn warm_batches_keep_last_logits_and_checkpoints<'m>(
    gpu: &CudaModel<'m>,
    model: &'m kinetic_models::Model<'m>,
    tokens: &[u32],
    expected: &[u32],
) {
    let batch = gpu.prefill_batch();
    let runner = CudaRunner {
        gpu,
        model,
        spare: Cell::new(None),
    };
    let cache = || Warm::new(model, 0, 1 << 30).aligned(batch);
    let prefill = cache().prefill_on(&runner, tokens);
    assert_eq!(bits(&prefill.logits), expected, "cold Warm Start");
    drop(prefill);

    // Untimed entries are reusable regardless of the machine's restore speed.
    let mut warm = cache();
    let mut prefix_state = gpu.new_state().unwrap();
    let prefix = &tokens[..batch];
    let logits = gpu.run(&mut prefix_state, prefix, false).unwrap().logits;
    let saved = gpu.host_state(model, &prefix_state).unwrap();
    warm.insert(prefix, &saved, &logits).unwrap();
    let mut exact = warm.prefill_on(&runner, prefix);
    assert_eq!(exact.hit, batch);
    assert_eq!(
        bits(&exact.logits),
        bits(&logits),
        "whole-prefix Warm Start"
    );
    let unrelated = (tokens[batch] + 1) % gpu.n_vocab() as u32;
    gpu.run(&mut exact.state, &[unrelated], false).unwrap();
    let mut resumed = warm.prefill_on(&runner, tokens);
    assert_eq!(resumed.hit, batch);
    assert_eq!(bits(&resumed.logits), expected, "resumed Warm Start");

    assert_eq!(
        gpu.truncate(model, &mut resumed.state, batch).unwrap(),
        batch
    );
    let replayed = gpu
        .run(&mut resumed.state, &tokens[batch..], false)
        .unwrap();
    assert_eq!(bits(&replayed.logits), expected, "truncated Warm Start");
}
