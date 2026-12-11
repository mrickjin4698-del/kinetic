//! A long message run ahead while it is written: the request after it
//! reuses nearly all of it and answers exactly as without Zero Wait.
//!
//! KINETIC_TEST_GGUF=LFM3-1.7B-Q4_K_M.gguf cargo test --release -p kinetic-server --test zero_wait -- --ignored
//!
//! Select the GPU with `--features cuda` and `KINETIC_TEST_DEVICE=cuda`
//! or `--features vulkan` and `KINETIC_TEST_DEVICE=vulkan`.

use kinetic_gguf::GgufFile;
use kinetic_models::Model;
use kinetic_server::{Backend, Completion, CpuBackend, Engine, Request, Sampling};
use serde_json::{json, Map, Value};

fn backend<'m>(model: &'m Model<'m>, device: &str) -> Box<dyn Backend + 'm> {
    match device {
        #[cfg(feature = "cuda")]
        "cuda" => Box::new(kinetic_server::CudaBackend::new(model, 4096).unwrap()),
        #[cfg(feature = "vulkan")]
        "vulkan" => Box::new(kinetic_server::VulkanBackend::new(model, 4096, true).unwrap()),
        "cpu" => Box::new(CpuBackend::new(model)),
        _ => panic!("test device {device:?} is unavailable"),
    }
}

/// A short first turn, then a long second message, drafted first when
/// `ahead`; returns the second answer and the number of drafted tokens.
fn second_turn(engine: &Engine, ahead: bool) -> (Completion, usize) {
    let request = Request {
        sampling: Sampling {
            temperature: 0.0,
            ..Sampling::default()
        },
        max_tokens: Some(24),
        stop: Vec::new(),
        grammar: None,
    };
    let options = Map::new();
    let complete = |messages: &[Value]| {
        let prompt = engine.chat_prompt(messages, &options).unwrap();
        engine
            .complete(&prompt, &request, &mut |_, _| true)
            .unwrap()
    };
    let mut messages = vec![json!({"role": "user", "content": "Hi, answer in one word."})];
    let first = complete(&messages);
    messages.push(json!({"role": "assistant", "content": first.content}));

    let file: String = (1..=60)
        .map(|i| format!("step {i}: read the next record, check its sum, write it out\n"))
        .collect();
    messages.push(json!({"role": "user", "content": format!("{file}What does this do?")}));
    let prepared = if ahead {
        let draft = engine.draft_prompt(&messages, &options).unwrap();
        let tokens = engine.prefill(&draft);
        assert!(tokens > 0);
        tokens
    } else {
        0
    };
    (complete(&messages), prepared)
}

#[test]
#[ignore = "needs KINETIC_TEST_GGUF"]
fn a_drafted_message_is_reused_by_its_request() {
    let path = std::env::var("KINETIC_TEST_GGUF").expect("set KINETIC_TEST_GGUF");
    let file = GgufFile::open(&path).unwrap();
    let model = kinetic_models::load(&file).unwrap();
    let device = std::env::var("KINETIC_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
    let engine = |zero_wait: bool| {
        let engine = Engine::new("m", file.header(), backend(&model, &device), 4096)
            .unwrap()
            .with_draft_model(&model);
        if zero_wait {
            engine
        } else {
            engine.without_zero_wait()
        }
    };

    let (cold, _) = second_turn(&engine(false), false);
    let (warm, prepared) = second_turn(&engine(true), true);
    assert_eq!(warm.output_ids, cold.output_ids);
    let t = &warm.timings;
    assert!(t.prompt_tokens > 900, "{t:?}");
    assert_eq!(t.cached_tokens, prepared, "{t:?}");
    // The last word, the reply header and at most one grid step.
    let tail = if device == "vulkan" { 272 } else { 48 };
    assert!(t.prompt_tokens - t.cached_tokens <= tail, "{t:?}");
}
