//! OpenAI Responses routes over the existing chat engine.

use std::io::Write;
use std::mem;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::api::responses::{ResponsesRequest, Turn};
use crate::api::{ApiError, ChatRequest};
use crate::engine::{Completion, Engine, Finish, GenerationProfile, Prompt, Request, RequestError};
use crate::response_store::{self, ResponseStore};
use crate::server::{id_nonce, invalid, now, prefill_chat, prepare_chat, send_json, Events};
use crate::text::Split;

struct ResponseProfile {
    start: Instant,
    history: Duration,
    resolve: Duration,
    prepare: Duration,
    generation: GenerationProfile,
}

impl ResponseProfile {
    fn new() -> Self {
        Self {
            start: Instant::now(),
            history: Duration::ZERO,
            resolve: Duration::ZERO,
            prepare: Duration::ZERO,
            generation: GenerationProfile::default(),
        }
    }

    fn report(
        &self,
        response: &Value,
        completion: &Completion,
        first: Option<(&str, Duration)>,
        persisted: Option<Duration>,
        sent: bool,
    ) {
        let ms = |time: Duration| time.as_secs_f64() * 1_000.0;
        let t = &completion.timings;
        let p = &self.generation;
        let cache = &p.backend;
        let report = json!({
            "response_id": response["id"],
            "status": response["status"],
            "terminal_sent": sent,
            "continued": response["previous_response_id"].is_string(),
            "prompt_tokens": t.prompt_tokens,
            "cached_tokens": t.cached_tokens,
            "generated_tokens": t.generated,
            "first_output": first.map(|(kind, time)| json!({"kind": kind, "ms": ms(time)})),
            "cache": {
                "source": cache.cache_source, "miss": cache.cache_miss,
                "resident_prefix_tokens": cache.resident_prefix_tokens,
                "resident_reusable_tokens": cache.resident_reusable_tokens,
                "warm_head_tokens": cache.warm_head_tokens,
                "warm_prefix_tokens": cache.warm_prefix_tokens,
            },
            "ms": {
                "history": ms(self.history), "resolve": ms(self.resolve),
                "prepare": ms(self.prepare), "tokenize": ms(p.tokenize),
                "queue": ms(p.queue), "device_wait": cache.device_wait.map(ms),
                "warm_lookup_restore": cache.warm_lookup_restore.map(ms),
                "prefill": ms(t.prefill), "decode": ms(t.decode),
                "persist": persisted.map(ms), "total": ms(self.start.elapsed()),
            },
        });
        let _ = writeln!(
            std::io::stderr().lock(),
            "kinetic: responses_timing {report}"
        );
    }
}

pub(crate) fn count_input_tokens(
    engine: &Engine,
    store: Option<&ResponseStore>,
    body: ResponsesRequest,
    out: &mut impl Write,
) -> Result<(), ApiError> {
    let Turn { chat, .. } = resolve(body, store, None)?;
    let (prompt, _) = prepare(engine, &chat)?;
    let count = engine.count_prompt_tokens(&prompt).map_err(invalid)?;
    send_json(
        out,
        &json!({"object": "response.input_tokens", "input_tokens": count}),
    )
}

pub(crate) fn prefill(
    engine: &Engine,
    store: Option<&ResponseStore>,
    body: ResponsesRequest,
    out: &mut impl Write,
) -> Result<(), ApiError> {
    let Turn { chat, .. } = resolve(body, store, None)?;
    prefill_chat(engine, &chat, out)
}

pub(crate) fn retrieve(
    store: Option<&ResponseStore>,
    id: &str,
    out: &mut impl Write,
) -> Result<(), ApiError> {
    let response = store.ok_or_else(|| response_store::missing(id))?.get(id)?;
    send_json(out, &response)
}

fn resolve(
    body: ResponsesRequest,
    store: Option<&ResponseStore>,
    history_time: Option<&mut Duration>,
) -> Result<Turn, ApiError> {
    let persist = body.store.unwrap_or(store.is_some());
    if persist && store.is_none() {
        return Err(ApiError::invalid(
            "enable a Responses store to use store=true",
        ));
    }
    let started = history_time.as_ref().map(|_| Instant::now());
    let history = match &body.previous_response_id {
        Some(id) => store
            .ok_or_else(|| response_store::missing(id))?
            .history(id)?,
        None => Vec::new(),
    };
    if let Some((elapsed, start)) = history_time
        .zip(started)
        .filter(|_| body.previous_response_id.is_some())
    {
        *elapsed = start.elapsed();
    }
    let mut turn = body.into_chat(&history)?;
    turn.response["store"] = json!(persist);
    Ok(turn)
}

pub(crate) fn generate(
    engine: &Engine,
    store: Option<&ResponseStore>,
    body: ResponsesRequest,
    out: &mut impl Write,
    timing: bool,
) -> Result<(), ApiError> {
    let mut profile = timing.then(ResponseProfile::new);
    let Turn {
        chat,
        input,
        mut response,
    } = resolve(body, store, profile.as_mut().map(|p| &mut p.history))?;
    let preparation = profile.as_mut().map(|p| {
        let now = Instant::now();
        p.resolve = now.duration_since(p.start);
        now
    });
    let (prompt, request) = prepare(engine, &chat)?;
    if let Some((p, start)) = profile.as_mut().zip(preparation) {
        p.prepare = start.elapsed();
    }
    let store = store.filter(|_| response["store"] == true);
    let request_start = profile.as_ref().map(|p| p.start);
    let mut persisted = None;
    let mut persist = |response: &Value| {
        let Some(store) = store else { return Ok(()) };
        let start = request_start.map(|_| Instant::now());
        let result = store.insert(&input, response);
        persisted = start.map(|start| start.elapsed());
        result
    };
    let message_id = id("msg");
    response["id"] = json!(id("resp"));
    response["object"] = json!("response");
    response["model"] = json!(engine.name());
    response["created_at"] = json!(now());
    response["status"] = json!("in_progress");
    response["output"] = json!([]);
    response["usage"] = Value::Null;
    response["error"] = Value::Null;
    response["incomplete_details"] = Value::Null;
    response["background"] = json!(false);
    response["truncation"] = json!("disabled");
    let complete = |delta: &mut dyn FnMut(&Split, usize) -> bool,
                    profile: Option<&mut GenerationProfile>| {
        let completion = match profile {
            Some(p) => engine.complete_profiled(&prompt, &request, p, delta),
            None => engine.complete(&prompt, &request, delta),
        }?;
        if !chat.parallel_calls() && completion.tool_calls.len() > 1 {
            return Err(RequestError(
                "the model returned multiple calls with parallel_tool_calls disabled".into(),
            ));
        }
        Ok(completion)
    };
    let generation = profile.as_mut().map(|p| &mut p.generation);
    if !chat.common.stream() {
        let completion = complete(&mut |_, _| true, generation).map_err(invalid)?;
        complete_response(&mut response, &message_id, &completion);
        persist(&response)?;
        let result = send_json(out, &response);
        if let Some(p) = profile {
            let first = result.is_ok().then(|| ("json", p.start.elapsed()));
            p.report(&response, &completion, first, persisted, result.is_ok());
        }
        return result;
    }

    let mut stream = ResponseStream::new(out, response, message_id);
    let mut first = None;
    let mut emit = |part: &Split, _| {
        let sent = stream.text(&part.content);
        if let Some(start) =
            request_start.filter(|_| sent && first.is_none() && !part.content.trim_end().is_empty())
        {
            first = Some(("text", start.elapsed()));
        }
        sent
    };
    match complete(&mut emit, generation) {
        Ok(completion) => {
            let sent = stream.finish(&completion, persist);
            if let Some(p) = profile {
                if sent
                    && stream.response["status"] == "completed"
                    && !completion.tool_calls.is_empty()
                {
                    first.get_or_insert_with(|| ("tool", p.start.elapsed()));
                }
                p.report(&stream.response, &completion, first, persisted, sent);
            }
        }
        Err(error) if stream.sequence != 0 => stream.fail(error.0),
        Err(error) => return Err(invalid(error)),
    }
    Ok(())
}

fn prepare(engine: &Engine, chat: &ChatRequest) -> Result<(Prompt, Request), ApiError> {
    let (prompt, mut request) = prepare_chat(engine, chat)?;
    // In automatic mode text.format constrains the text branch, while the
    // model may still choose its normal tool syntax instead.
    if let Some(text) = &request.grammar {
        if !chat.forces_call() && !prompt.tools.is_empty() {
            let calls = engine
                .tool_grammar(&prompt, chat.parallel_calls())
                .map_err(invalid)?;
            let either = text
                .either(&calls)
                .map_err(|error| ApiError::invalid(error.to_string()))?;
            request.grammar = Some(Arc::new(either));
        }
    }
    Ok((prompt, request))
}

fn id(prefix: &str) -> String {
    format!("{prefix}_{:016x}", id_nonce())
}

fn text_part(text: &str) -> Value {
    json!({"type": "output_text", "text": text, "annotations": [], "logprobs": []})
}

fn message(id: &str, status: &str, content: &[Value]) -> Value {
    json!({
        "type": "message", "id": id, "role": "assistant", "status": status, "content": content,
    })
}

fn complete_response(response: &mut Value, message_id: &str, completion: &Completion) {
    let mut output = Vec::new();
    let status = if completion.finish == Finish::Length {
        response["incomplete_details"] = json!({"reason": "max_output_tokens"});
        "incomplete"
    } else {
        response["completed_at"] = json!(now());
        "completed"
    };
    if !completion.content.is_empty() {
        output.push(message(
            message_id,
            status,
            &[text_part(&completion.content)],
        ));
    }
    output.extend(completion.tool_calls.iter().map(|call| {
        json!({
            "type": "function_call", "id": id("fc"), "call_id": id("call"),
            "status": "completed", "name": call.name, "arguments": call.arguments,
        })
    }));
    response["output"] = json!(output);
    response["status"] = json!(status);
    response["usage"] = json!({
        "input_tokens": completion.prompt_tokens,
        "input_tokens_details": {"cached_tokens": completion.timings.cached_tokens},
        "output_tokens": completion.completion_tokens,
        "output_tokens_details": if completion.reasoning.is_empty() {
            json!({"reasoning_tokens": 0})
        } else {
            json!({})
        },
        "total_tokens": completion.prompt_tokens + completion.completion_tokens,
    });
}

struct ResponseStream<'a, W: Write> {
    events: Events<'a, W>,
    response: Value,
    message_id: String,
    sequence: usize,
    text_started: bool,
    trailing: String,
    sent_text: String,
}

impl<'a, W: Write> ResponseStream<'a, W> {
    fn new(out: &'a mut W, response: Value, message_id: String) -> Self {
        Self {
            events: Events::new(out, None),
            response,
            message_id,
            sequence: 0,
            text_started: false,
            trailing: String::new(),
            sent_text: String::new(),
        }
    }

    fn emit(&mut self, kind: &str, mut data: Value) -> bool {
        data["type"] = json!(kind);
        data["sequence_number"] = json!(self.sequence);
        self.sequence += 1;
        self.events.send_named(kind, &data)
    }

    fn start(&mut self) -> bool {
        if self.sequence != 0 {
            return self.events.is_open();
        }
        self.emit("response.created", json!({"response": self.response}))
            && self.emit("response.in_progress", json!({"response": self.response}))
    }

    fn text(&mut self, delta: &str) -> bool {
        // The engine trims whitespace before a final tool call. Hold that
        // whitespace until the next text or the generation's result.
        let visible = delta.trim_end();
        let mut text = mem::take(&mut self.trailing);
        text.push_str(visible);
        if visible.is_empty() {
            self.trailing = text;
            self.trailing.push_str(delta);
            return true;
        }
        self.trailing.push_str(&delta[visible.len()..]);
        self.emit_text(&text)
    }

    fn emit_text(&mut self, delta: &str) -> bool {
        if !self.start() {
            return false;
        }
        if !self.text_started {
            self.text_started = true;
            if !self.emit(
                "response.output_item.added",
                json!({"output_index": 0, "item": message(&self.message_id, "in_progress", &[])}),
            ) || !self.emit(
                "response.content_part.added",
                json!({"output_index": 0, "item_id": self.message_id, "content_index": 0, "part": text_part("")}),
            ) {
                return false;
            }
        }
        self.sent_text.push_str(delta);
        self.emit(
            "response.output_text.delta",
            json!({
                "output_index": 0, "item_id": self.message_id, "content_index": 0,
                "delta": delta, "logprobs": [],
            }),
        )
    }

    fn finish(
        &mut self,
        completion: &Completion,
        persist: impl FnOnce(&Value) -> Result<(), ApiError>,
    ) -> bool {
        if !self.start() {
            return false;
        }
        if completion.tool_calls.is_empty() && !self.trailing.is_empty() {
            let trailing = mem::take(&mut self.trailing);
            if !self.emit_text(&trailing) {
                return false;
            }
        }
        complete_response(&mut self.response, &self.message_id, completion);
        if let Err(error) = persist(&self.response) {
            self.fail(error.message);
            return false;
        }
        if let Some(items) = self.response["output"].as_array().cloned() {
            for (index, item) in items.into_iter().enumerate() {
                if item["type"] == "function_call" {
                    self.tool(index, item);
                } else {
                    self.text_done(item);
                }
            }
        }
        let terminal = if completion.finish == Finish::Length {
            "response.incomplete"
        } else {
            "response.completed"
        };
        self.emit(terminal, json!({"response": self.response}))
    }

    fn text_done(&mut self, item: Value) {
        let part = &item["content"][0];
        self.emit(
            "response.output_text.done",
            json!({
                "output_index": 0, "item_id": self.message_id, "content_index": 0,
                "text": part["text"], "logprobs": [],
            }),
        );
        self.emit(
            "response.content_part.done",
            json!({"output_index": 0, "item_id": self.message_id, "content_index": 0, "part": part}),
        );
        self.emit(
            "response.output_item.done",
            json!({"output_index": 0, "item": item}),
        );
    }

    fn tool(&mut self, index: usize, item: Value) {
        let mut opening = item.clone();
        opening["arguments"] = json!("");
        opening["status"] = json!("in_progress");
        self.emit(
            "response.output_item.added",
            json!({"output_index": index, "item": opening}),
        );
        self.emit(
            "response.function_call_arguments.delta",
            json!({"output_index": index, "item_id": item["id"], "delta": item["arguments"]}),
        );
        self.emit(
            "response.function_call_arguments.done",
            json!({
                "output_index": index, "item_id": item["id"],
                "name": item["name"], "arguments": item["arguments"],
            }),
        );
        self.emit(
            "response.output_item.done",
            json!({"output_index": index, "item": item}),
        );
    }

    fn fail(&mut self, error: String) {
        self.response["output"] = json!([]);
        if self.text_started {
            let item = message(
                &self.message_id,
                "incomplete",
                &[text_part(&self.sent_text)],
            );
            self.text_done(item.clone());
            self.response["output"] = json!([item]);
        }
        self.response["status"] = json!("failed");
        self.response["error"] = json!({"code": "server_error", "message": error});
        self.response["completed_at"] = Value::Null;
        self.response["incomplete_details"] = Value::Null;
        self.response["usage"] = Value::Null;
        self.emit("response.failed", json!({"response": self.response}));
    }
}
