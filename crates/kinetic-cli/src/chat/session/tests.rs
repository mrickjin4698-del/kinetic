use clap::Parser;
use kinetic_gguf::{Gguf, Value};
use kinetic_server::{Backend, Engine, Job, Timings};
use serde_json::json;

use super::{accept_switch, GenArgs, Session};
use crate::{Cli, Command};

const TEMPLATE: &str = "{% for msg in messages %}{{ msg.content }}|{% endfor %}";

// Admission must exercise the real template and tokenizer without generating a token.
struct NoGeneration;

impl Backend for NoGeneration {
    fn generate(&mut self, _: &[u32], _: &Job, _: &mut dyn FnMut(&[u32]) -> bool) -> Timings {
        panic!("switching should not start generation")
    }

    fn logits(&mut self, _: &[u32], _: bool) -> Result<Vec<f32>, String> {
        panic!("switching should not request logits")
    }
}

fn engine(context: usize, template: Option<&str>) -> Engine<'static> {
    let tokens = ["<unk>", "<s>", "</s>", "▁", "x", ".", "|"];
    let mut metadata = vec![
        ("tokenizer.ggml.model".into(), Value::String("llama".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Value::Array(tokens.iter().map(|t| Value::String((*t).into())).collect()),
        ),
    ];
    if let Some(template) = template {
        metadata.push((
            "tokenizer.chat_template".into(),
            Value::String(template.into()),
        ));
    }
    let header = Gguf {
        version: 3,
        alignment: 32,
        data_offset: 0,
        metadata,
        tensors: Vec::new(),
    };
    Engine::new("test", &header, Box::new(NoGeneration), context).unwrap()
}

fn conversation(engine: &Engine) -> (GenArgs, Session) {
    let cli = Cli::parse_from(["kinetic", "chat", "m.gguf", "--system", "Remember the word"]);
    let Command::Chat { gen, .. } = cli.command else {
        unreachable!()
    };
    let mut session = Session::new(engine, &gen);
    session.messages.extend([
        json!({"role": "user", "content": "The word is x"}),
        json!({"role": "assistant", "content": "xxxxxxxxxxxx"}),
    ]);
    session.request.max_tokens = Some(7);
    session.raw = true;
    session.pace.generated = 12;
    (gen, session)
}

#[test]
fn missing_chat_template_keeps_the_old_conversation_until_an_override_is_loaded() {
    let base_model = engine(512, None);
    let (gen, mut state) = conversation(&engine(512, Some(TEMPLATE)));
    let history = state.messages.clone();
    let error = accept_switch(&base_model, &gen, true, &mut state).unwrap_err();
    assert!(error.to_string().contains("no chat template"), "{error}");
    assert_eq!(state.messages, history);
    assert_eq!(state.request.max_tokens, Some(7));
    assert_eq!(state.pace.generated, 12);
    assert!(state.raw);

    let override_model = base_model.with_chat_template(TEMPLATE).unwrap();
    accept_switch(&override_model, &gen, true, &mut state).unwrap();
    assert_eq!(state.messages, history[..1]);
    assert!(!state.raw);
}

#[test]
fn backend_switch_keeps_history_and_requires_room_for_the_next_reply() {
    let old_engine = engine(512, Some(TEMPLATE));
    let (gen, mut state) = conversation(&old_engine);
    let history = state.messages.clone();
    let mut next = history.clone();
    next.push(json!({"role": "user", "content": "."}));
    let prompt = old_engine.chat_prompt(&next, &Default::default()).unwrap();
    let used = old_engine.tokenizer().encode(&prompt.text, true).len();

    // The templated next prompt fits exactly, but there is no room for a reply.
    let full = engine(used, Some(TEMPLATE));
    let error = accept_switch(&full, &gen, false, &mut state).unwrap_err();
    assert!(error.to_string().contains("no room"), "{error}");
    assert_eq!(state.messages, history);
    assert_eq!(state.pace.generated, 12);
    assert_eq!(state.request.max_tokens, Some(7));

    let fits = engine(used + 1, Some(TEMPLATE));
    accept_switch(&fits, &gen, false, &mut state).unwrap();
    assert_eq!(state.messages, history);
    assert!(state.raw);
    assert_eq!(state.request.max_tokens, Some(7));
}

#[test]
fn last_receipt_uses_original_device_and_context_after_reload() {
    use crate::chat::LastAnswer;
    use kinetic_server::{receipt::Device, Completion, Finish, Receipt, Receipts};

    let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let cuda = Device::new("cuda-sm120", "GPU").with_setting("ctx-size", 8192);
    let vulkan = Device::new("vulkan-GPU", "GPU").with_setting("ctx-size", 4096);
    let old_engine = engine(8192, Some(TEMPLATE))
        .with_receipts(Receipts::new(&model, cuda.clone()).signed_with([7; 32]));
    let (gen, mut state) = conversation(&old_engine);
    let mut request = state.request.clone();
    request.sampling.seed = Some(7);
    let completion = Completion {
        content: "Hello".into(),
        reasoning: String::new(),
        tool_calls: Vec::new(),
        finish: Finish::Stop,
        prompt_tokens: 1,
        completion_tokens: 1,
        timings: Default::default(),
        prompt_ids: vec![1],
        output_ids: vec![2],
    };
    state.last = Some(LastAnswer::new(
        &old_engine,
        json!([{"role": "user", "content": "Hi"}]),
        request,
        completion,
    ));
    drop(old_engine);

    // The target fails admission. Auto restores the old model on another backend.
    assert!(accept_switch(&engine(512, None), &gen, true, &mut state).is_err());
    let restored =
        engine(4096, Some(TEMPLATE)).with_receipts(Receipts::new(&model, vulkan.clone()));
    let last = state.last.unwrap();
    let path = std::env::temp_dir().join(format!(
        "kinetic-chat-rollback-receipt-{}.json",
        std::process::id()
    ));
    last.save_receipt(Some(&path)).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let saved = Receipt::parse(&text).unwrap();
    assert_eq!(saved.device, cuda);
    assert_eq!(saved.output.tokens.ids, [2]);
    assert!(saved.check().unwrap().is_some());

    let current = restored
        .receipts()
        .unwrap()
        .make(last.input.clone(), None, &last.request, &last.completion)
        .unwrap();
    assert_eq!(current.device, vulkan);
    assert!(current.signature.is_none());
}
