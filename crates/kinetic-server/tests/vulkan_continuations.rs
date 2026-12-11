//! Reusing the prompt left by a Vulkan reply preserves cold scoring.

#![cfg(feature = "vulkan")]

use kinetic_gguf::GgufFile;
use kinetic_server::{Backend, Job, Logprobs, Sampling, VulkanBackend};

#[test]
#[ignore = "needs KINETIC_TEST_GGUF and a Vulkan device"]
fn matrix_reply_continuations_match_cold_scoring() {
    let path = std::env::var("KINETIC_TEST_GGUF").expect("set KINETIC_TEST_GGUF");
    let file = GgufFile::open(&path).unwrap();
    let model = kinetic_models::load(&file).unwrap();
    let mut backend = VulkanBackend::new(&model, 4096, true).unwrap();
    assert!(backend.matrix(), "the test needs cooperative matrices");
    let prompt: Vec<u32> = (0..773)
        .map(|i| ((17 + 8867 * i) % model.n_vocab()) as u32)
        .collect();
    let greedy = Sampling {
        temperature: 0.0,
        ..Sampling::default()
    };
    let seeded = Sampling {
        temperature: 0.8,
        top_k: 32,
        seed: Some(98),
        ..Sampling::default()
    };
    let mut run = |tokens: &[u32], sampling: &Sampling, max_tokens: usize, record: bool| {
        let log = record.then(|| Logprobs::new(3));
        let job = Job {
            sampling,
            max_tokens,
            stop_tokens: &[],
            grammar: None,
            images: &[],
            logprobs: log.as_ref(),
        };
        let mut output = Vec::new();
        let timings = backend.generate(tokens, &job, &mut |ids| {
            output.extend_from_slice(ids);
            true
        });
        let probabilities = log.map(|log| {
            log.range(0, output.len())
                .into_iter()
                .map(|chosen| {
                    let top = chosen
                        .top
                        .into_iter()
                        .map(|(t, p)| (t, p.to_bits()))
                        .collect::<Vec<_>>();
                    (chosen.token, chosen.logprob.to_bits(), top)
                })
                .collect::<Vec<_>>()
        });
        (timings.cached_tokens, output, probabilities)
    };

    for (sampling, record) in [(&greedy, false), (&seeded, true)] {
        let (_, reply, _) = run(&prompt, &greedy, 8, false);
        assert_eq!(reply.len(), 8);
        // A rendered assistant turn can change the end of the old prompt.
        let shared = prompt.len() - 1;
        let mut continuation = prompt[..shared].to_vec();
        continuation.push(((prompt[shared] as usize + 1) % model.n_vocab()) as u32);
        continuation.extend(reply);
        continuation.extend_from_slice(&[61, 82, 16, 9, 4, 23]);

        let (reused, warm, probabilities) = run(&continuation, sampling, 8, record);
        let head = shared / 256 * 256;
        assert!((head..=shared).contains(&reused), "reused {reused}");
        run(&[1], &greedy, 1, false);
        let (reused, cold, cold_probabilities) = run(&continuation, sampling, 8, record);
        assert_eq!(reused, 0);
        assert_eq!(warm, cold);
        assert_eq!(probabilities, cold_probabilities);
    }
}
