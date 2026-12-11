//! Prompts on a Vulkan GPU, on a real model: where a prompt is cut into
//! passes changes no bit of its logits, and asking for every row's logits
//! gives each row the bits of the prompt that ends there. On a GPU with
//! cooperative matrices this covers prompt passes on the matrix units.
//!
//! KINETIC_TEST_GGUF=model.gguf cargo test --release -p kinetic-models --features vulkan --test vulkan -- --ignored

#![cfg(feature = "vulkan")]

use std::cell::Cell;

use kinetic_gguf::GgufFile;
use kinetic_models::speculative::Target;
use kinetic_models::vulkan::{VulkanModel, VulkanRunner, VulkanState};
use kinetic_models::warm::{Runner, Warm};

/// Longer than a prompt pass of 512 tokens, to cut across one.
const LEN: usize = 600;

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// A prompt unlike any training data: `LEN` tokens spread over the vocabulary.
fn prompt(vocab: usize) -> Vec<u32> {
    let mut x = 12345u64;
    (0..LEN)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 33) as usize % (vocab - 2) + 1) as u32
        })
        .collect()
}

/// The logits after `tokens`, run as a prompt in pieces of `cut`.
fn run_cut(gpu: &VulkanModel, state: &mut VulkanState, tokens: &[u32], cut: usize) -> Vec<u32> {
    gpu.reset(state).unwrap();
    gpu.set_prompt(state, true);
    let mut last = Vec::new();
    for piece in tokens.chunks(cut) {
        last = gpu.run(state, piece, false).unwrap().logits;
    }
    bits(&last)
}

#[test]
#[ignore = "needs KINETIC_TEST_GGUF and a Vulkan device"]
fn borrowed_warm_restore_keeps_prompt_logits() {
    let path = std::env::var("KINETIC_TEST_GGUF").expect("set KINETIC_TEST_GGUF");
    let file = GgufFile::open(&path).unwrap();
    let model = kinetic_models::load(&file).unwrap();
    let gpu = VulkanModel::load(&model, 128, true).unwrap();
    let ids = prompt(gpu.n_vocab());
    let runner = VulkanRunner {
        gpu: &gpu,
        model: &model,
        spare: Cell::new(None),
    };
    let mut state = gpu.new_state().unwrap();
    let logits = runner.forward(&mut state, &ids[..64]);
    runner.mark(&mut state);
    let saved = gpu.host_state(&model, &state).unwrap();
    let expected = runner.forward(&mut state, &ids[64..96]);

    assert_eq!(gpu.truncate(&model, &mut state, 64).unwrap(), 64);
    assert_eq!(state.len(), 64);
    assert_eq!(
        bits(&runner.forward(&mut state, &ids[64..96])),
        bits(&expected)
    );

    let mut warm = Warm::new(&model, 0, 1 << 30).aligned(32);
    warm.insert(&ids[..64], &saved, &logits).unwrap();
    let restored = warm.prefill_on(&runner, &ids[..96]);
    assert_eq!(restored.hit, 64);
    assert_eq!(bits(&restored.logits), bits(&expected));

    let expected = run_cut(&gpu, &mut state, &ids[..96], 32);
    let mut cold = Warm::new(&model, 0, 1 << 30).aligned(32);
    let prefill = cold.prefill_on(&runner, &ids[..96]);
    assert_eq!(prefill.state.len(), 96);
    assert_eq!(bits(&prefill.logits), expected);
}

/// One test, so one model on the device.
#[test]
#[ignore = "needs KINETIC_TEST_GGUF and a Vulkan device"]
fn prompts_give_the_same_bits_however_cut() {
    let path = std::env::var("KINETIC_TEST_GGUF").expect("set KINETIC_TEST_GGUF");
    let file = GgufFile::open(&path).unwrap();
    let model = kinetic_models::load(&file).unwrap();
    let gpu = VulkanModel::load(&model, LEN + 8, true).unwrap();
    eprintln!("{}, matrix units: {}", gpu.device_name(), gpu.matrix());
    let ids = prompt(gpu.n_vocab());
    let mut state = gpu.new_state().unwrap();

    let whole = run_cut(&gpu, &mut state, &ids, ids.len());
    for cut in [1, 3, 17, 64, 65, 100, 256, 511, 512, 513] {
        assert_eq!(run_cut(&gpu, &mut state, &ids, cut), whole, "cut {cut}");
    }

    // The hidden-only prefix still feeds the drafter and the next scored pass.
    let cut = 513;
    gpu.reset(&mut state).unwrap();
    gpu.set_prompt(&mut state, true);
    let scored = gpu.run(&mut state, &ids[..cut], false).unwrap().hidden;
    gpu.reset(&mut state).unwrap();
    gpu.set_prompt(&mut state, true);
    let advanced = gpu.advance(&mut state, &ids[..cut]).unwrap();
    assert_eq!(bits(&advanced), bits(&scored));
    assert_eq!(state.len(), cut);
    assert_eq!(
        bits(&gpu.run(&mut state, &ids[cut..], false).unwrap().logits),
        whole
    );

    let runner = VulkanRunner {
        gpu: &gpu,
        model: &model,
        spare: Cell::new(None),
    };
    gpu.reset(&mut state).unwrap();
    gpu.set_prompt(&mut state, true);
    gpu.advance_state(&mut state, &ids[..cut]).unwrap();
    assert_eq!(state.len(), cut);
    assert_eq!(bits(&runner.forward(&mut state, &ids[cut..])), whole);

    gpu.reset(&mut state).unwrap();
    assert_eq!(bits(&runner.forward(&mut state, &ids)), whole);
    assert_eq!(state.len(), ids.len());

    // The top-1-only prompt path scores the last token using the filled cache.
    let cut = 512;
    gpu.reset(&mut state).unwrap();
    gpu.set_prompt(&mut state, true);
    let expected = gpu.run_top1(&mut state, &ids[..cut], false).unwrap().logits;
    gpu.reset(&mut state).unwrap();
    gpu.set_prompt(&mut state, true);
    let top = gpu.prompt_logits(&mut state, &ids[..cut], Some(1));
    assert_eq!(state.len(), cut);
    assert_eq!(bits(&top), bits(&expected));
    assert_eq!(
        bits(&gpu.run(&mut state, &ids[cut..], false).unwrap().logits),
        whole
    );

    // Keep a long committed prompt before testing the checkpointed decoder,
    // so the first draft consumes the convolution tail saved by prefill.
    // Changing the draft row count also exercises cached readbacks.
    let prefix = &ids[..128];
    let draft = &ids[128..144];
    gpu.reset(&mut state).unwrap();
    gpu.set_prompt(&mut state, true);
    gpu.advance(&mut state, prefix).unwrap();
    gpu.set_prompt(&mut state, false);
    let mut expected = Vec::new();
    for token in draft {
        expected.extend(
            gpu.run(&mut state, std::slice::from_ref(token), false)
                .unwrap()
                .logits,
        );
    }
    gpu.reset(&mut state).unwrap();
    gpu.set_prompt(&mut state, true);
    gpu.advance(&mut state, prefix).unwrap();
    gpu.set_prompt(&mut state, false);
    for n in [9, 2, 16, 4, 9] {
        gpu.checkpoint(&mut state).unwrap();
        let logits = gpu.run(&mut state, &draft[..n], true).unwrap().logits;
        assert_eq!(
            bits(&logits),
            bits(&expected[..n * gpu.n_vocab()]),
            "draft rows {n}"
        );
        gpu.rollback(&mut state, 0).unwrap();
    }

    // every row, as /logits asks for them
    let n = 80;
    gpu.reset(&mut state).unwrap();
    gpu.set_prompt(&mut state, true);
    let rows = gpu.run(&mut state, &ids[..n], true).unwrap().logits;
    let vocab = gpu.n_vocab();
    assert_eq!(rows.len(), n * vocab);
    for end in [1, 2, 33, 64, 65, n] {
        assert_eq!(
            bits(&rows[(end - 1) * vocab..end * vocab]),
            run_cut(&gpu, &mut state, &ids[..end], end),
            "row {end}"
        );
    }
}

/// A batch crossing the split threshold must agree with one-token decoding.
/// Draft verification also uses the same reduction before a rollback.
#[test]
#[ignore = "needs KINETIC_TEST_GGUF and a Vulkan device"]
fn long_decode_matches_batched_and_drafted_rows() {
    let path = std::env::var("KINETIC_TEST_GGUF").expect("set KINETIC_TEST_GGUF");
    let file = GgufFile::open(&path).unwrap();
    let model = kinetic_models::load(&file).unwrap();
    let gpu = VulkanModel::load(&model, 8192, true).unwrap();
    assert!(gpu.matrix(), "needs Vulkan cooperative matrices");
    let ids = prompt(gpu.n_vocab());
    let prefix: Vec<u32> = ids.iter().copied().cycle().take(4092).collect();
    let draft = &ids[31..47];
    let mut state = gpu.new_state().unwrap();
    let prefill = |state: &mut VulkanState| {
        gpu.reset(state).unwrap();
        gpu.set_prompt(state, true);
        gpu.advance_state(state, &prefix).unwrap();
        gpu.set_prompt(state, false);
    };

    prefill(&mut state);
    let mut expected = Vec::new();
    for token in draft {
        expected.extend(
            gpu.run(&mut state, std::slice::from_ref(token), false)
                .unwrap()
                .logits,
        );
    }
    prefill(&mut state);
    assert_eq!(
        bits(&gpu.run(&mut state, draft, true).unwrap().logits),
        bits(&expected)
    );

    prefill(&mut state);
    gpu.checkpoint(&mut state).unwrap();
    assert_eq!(
        bits(&gpu.run(&mut state, draft, true).unwrap().logits),
        bits(&expected)
    );
    gpu.rollback(&mut state, 7).unwrap();
    let resumed = gpu.run(&mut state, &draft[7..], true).unwrap().logits;
    assert_eq!(bits(&resumed), bits(&expected[7 * gpu.n_vocab()..]));
}

#[test]
#[ignore = "needs KINETIC_TEST_GGUF and a Vulkan device"]
fn long_prompt_matches_across_attention_boundary() {
    let path = std::env::var("KINETIC_TEST_GGUF").expect("set KINETIC_TEST_GGUF");
    let file = GgufFile::open(&path).unwrap();
    let model = kinetic_models::load(&file).unwrap();
    let gpu = VulkanModel::load(&model, 4096, true).unwrap();
    let tokens: Vec<u32> = prompt(gpu.n_vocab())
        .into_iter()
        .cycle()
        .take(2259)
        .collect();
    let mut state = gpu.new_state().unwrap();
    let expected = run_cut(&gpu, &mut state, &tokens, tokens.len());
    // The 209 tokens after cut 2050 land on the prompt's previous tail
    // slots when the decode ring has 19 slots.
    for cut in [512, 1022, 1023, 1024, 2047, 2050, 2058, 2190] {
        let got = run_cut(&gpu, &mut state, &tokens, cut);
        let first = got.iter().zip(&expected).position(|(a, b)| a != b);
        assert_eq!(first, None, "different logit for prompt cut {cut}");
    }

    gpu.reset(&mut state).unwrap();
    gpu.set_prompt(&mut state, true);
    let expected_top = gpu.run_top1(&mut state, &tokens, false).unwrap().logits;
    gpu.reset(&mut state).unwrap();
    gpu.set_prompt(&mut state, true);
    let top = gpu.prompt_logits(&mut state, &tokens, Some(1));
    assert_eq!(state.len(), tokens.len());
    assert_eq!(top.len(), expected_top.len());
    let first = bits(&top)
        .iter()
        .zip(bits(&expected_top))
        .position(|(&a, b)| a != b);
    assert_eq!(first, None, "different logit on the top-1 prompt path");
}
