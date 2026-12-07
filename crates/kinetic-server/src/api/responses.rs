//! Converts Responses input and history items to the server's chat request.

use std::collections::HashSet;

use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::{ApiError, ChatRequest, Common};

#[derive(Debug, Deserialize)]
pub(crate) struct ResponsesRequest {
    input: Option<Input>,
    instructions: Option<String>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    max_output_tokens: Option<i64>,
    text: Option<Text>,
    metadata: Option<Map<String, Value>>,
    pub(crate) store: Option<bool>,
    background: Option<bool>,
    pub(crate) previous_response_id: Option<String>,
    conversation: Option<Value>,
    truncation: Option<String>,
    include: Option<Vec<String>>,
    reasoning: Option<Reasoning>,
    #[serde(flatten)]
    common: Common,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Input {
    Text(String),
    Items(Vec<Value>),
}

#[derive(Debug, Deserialize)]
struct Text {
    format: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct Reasoning {
    effort: Option<String>,
    summary: Option<String>,
}

pub(crate) struct Turn {
    pub(crate) chat: ChatRequest,
    pub(crate) input: Vec<Value>,
    pub(crate) response: Value,
}

impl ResponsesRequest {
    pub(crate) fn into_chat(mut self, history: &[Value]) -> Result<Turn, ApiError> {
        self.validate_mode()?;
        let input = match self.input.take() {
            None => Vec::new(),
            Some(Input::Text(text)) => {
                vec![json!({"type": "message", "role": "user", "content": text})]
            }
            Some(Input::Items(items)) => items,
        };
        let messages = messages(history.iter().chain(&input), self.instructions.as_deref())?;
        let tools = self.tools.as_deref().map(chat_tools).transpose()?;
        let tool_choice = self.tool_choice.as_ref().map(chat_choice).transpose()?;
        let format = self.text.and_then(|text| text.format);
        self.common.response_format = format.as_ref().map(chat_format).transpose()?;
        self.common.max_completion_tokens = self.max_output_tokens;
        let parallel = self.parallel_tool_calls.unwrap_or(true);
        let metadata = json!({
            "instructions": self.instructions,
            "max_output_tokens": self.max_output_tokens,
            "metadata": self.metadata.unwrap_or_default(),
            "parallel_tool_calls": parallel,
            "previous_response_id": self.previous_response_id,
            "temperature": self.common.temperature,
            "text": {"format": format.unwrap_or_else(|| json!({"type": "text"}))},
            "tool_choice": self.tool_choice.unwrap_or_else(|| json!("auto")),
            "tools": self.tools.unwrap_or_default(),
            "top_p": self.common.top_p,
        });
        let chat = ChatRequest {
            messages,
            chat_template_kwargs: None,
            tools,
            tool_choice,
            parallel_tool_calls: Some(parallel),
            common: self.common,
        };
        if chat.forces_call() && chat.tools()?.is_none() {
            return Err(ApiError::invalid(
                "tool_choice requires at least one function",
            ));
        }
        Ok(Turn {
            chat,
            input,
            response: metadata,
        })
    }

    fn validate_mode(&self) -> Result<(), ApiError> {
        if self.conversation.is_some() || self.background == Some(true) {
            return Err(ApiError::invalid(
                "Responses do not support conversation or background mode",
            ));
        }
        if self
            .truncation
            .as_deref()
            .is_some_and(|mode| mode != "disabled")
        {
            return Err(ApiError::invalid("only truncation=disabled is supported"));
        }
        if self
            .include
            .as_ref()
            .is_some_and(|fields| !fields.is_empty())
            || self.reasoning.as_ref().is_some_and(|reasoning| {
                reasoning
                    .effort
                    .as_deref()
                    .is_some_and(|effort| effort != "none")
                    || reasoning.summary.is_some()
            })
            || self.common.logprobs()?.is_some()
            || self.common.receipt()
        {
            return Err(ApiError::invalid(
                "Responses support reasoning.effort=none and do not expose reasoning summaries, logprobs or receipts",
            ));
        }
        Ok(())
    }
}

fn messages<'a>(
    items: impl IntoIterator<Item = &'a Value>,
    instructions: Option<&str>,
) -> Result<Vec<Value>, ApiError> {
    let mut messages = Vec::new();
    if let Some(instructions) = instructions.filter(|text| !text.is_empty()) {
        push_message(&mut messages, "system", json!(instructions));
    }
    let mut calls = HashSet::new();
    let mut pending = HashSet::new();
    for item in items {
        let kind = match item.get("type") {
            None => "message",
            Some(_) => string(item, "type")?,
        };
        match kind {
            "message" => {
                let role = string(item, "role")?;
                let role = match role {
                    "system" | "developer" => "system",
                    "user" | "assistant" => role,
                    _ => return Err(ApiError::invalid("unsupported Responses message role")),
                };
                push_message(&mut messages, role, content(&item["content"])?);
            }
            "function_call" => {
                let id = string(item, "call_id")?;
                if !calls.insert(id) {
                    return Err(ApiError::invalid("duplicate function call_id"));
                }
                pending.insert(id);
                let name = string(item, "name")?;
                let arguments = string(item, "arguments")?;
                push_call(
                    &mut messages,
                    json!({
                        "id": id, "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }),
                );
            }
            "function_call_output" => {
                let id = string(item, "call_id")?;
                if !pending.remove(id) {
                    return Err(ApiError::invalid(
                        "function_call_output needs a preceding unanswered call_id",
                    ));
                }
                messages.push(json!({
                    "role": "tool", "tool_call_id": id, "content": content(&item["output"])?,
                }));
            }
            kind => return Err(ApiError::invalid(format!("unsupported input item: {kind}"))),
        }
    }
    if !pending.is_empty() {
        return Err(ApiError::invalid(
            "every input function call needs its output",
        ));
    }
    Ok(messages)
}

fn push_message(messages: &mut Vec<Value>, role: &str, content: Value) {
    // Most local templates take a single leading system message.
    if role == "system" {
        if let Some(previous) = messages.last_mut().filter(|m| m["role"] == "system") {
            if let (Some(before), Some(after)) = (previous["content"].as_str(), content.as_str()) {
                previous["content"] = json!(format!("{before}\n\n{after}"));
                return;
            }
        }
    }
    messages.push(json!({"role": role, "content": content}));
}

fn push_call(messages: &mut Vec<Value>, call: Value) {
    if let Some(assistant) = messages.last_mut().filter(|m| m["role"] == "assistant") {
        if let Some(calls) = assistant
            .get_mut("tool_calls")
            .and_then(Value::as_array_mut)
        {
            calls.push(call);
        } else {
            assistant["tool_calls"] = json!([call]);
        }
    } else {
        messages.push(json!({"role": "assistant", "content": "", "tool_calls": [call]}));
    }
}

fn content(value: &Value) -> Result<Value, ApiError> {
    let parts = match value {
        Value::String(_) => return Ok(value.clone()),
        Value::Array(parts) => parts,
        _ => return Err(ApiError::invalid("content must be text or a list of parts")),
    };
    let parts: Vec<Value> = parts
        .iter()
        .map(|part| match part["type"].as_str() {
            Some("input_text" | "output_text") if part["text"].is_string() => {
                Ok(json!({"type": "text", "text": part["text"]}))
            }
            Some("input_image") => Ok(json!({
                "type": "image_url", "image_url": {"url": string(part, "image_url")?},
            })),
            _ => Err(ApiError::invalid("unsupported Responses content part")),
        })
        .collect::<Result<_, _>>()?;
    if parts.iter().all(|part| part["type"] == "text") {
        let text: String = parts
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect();
        return Ok(json!(text));
    }
    Ok(Value::Array(parts))
}

fn string<'a>(value: &'a Value, field: &str) -> Result<&'a str, ApiError> {
    value[field]
        .as_str()
        .filter(|value| !value.is_empty())
        .ok_or_else(|| ApiError::invalid(format!("{field} must be a nonempty string")))
}

fn chat_tools(tools: &[Value]) -> Result<Vec<Value>, ApiError> {
    tools
        .iter()
        .map(|tool| {
            if tool["type"] != "function" {
                return Err(ApiError::invalid(
                    "Responses tools must be client functions",
                ));
            }
            let name = string(tool, "name")?;
            let mut function = json!({"name": name});
            for field in ["description", "parameters", "strict"] {
                if let Some(value) = tool.get(field).filter(|value| !value.is_null()) {
                    function[field] = value.clone();
                }
            }
            Ok(json!({"type": "function", "function": function}))
        })
        .collect()
}

fn chat_choice(choice: &Value) -> Result<Value, ApiError> {
    match choice.as_str() {
        Some("auto" | "none" | "required") => Ok(choice.clone()),
        _ if choice["type"] == "function" => {
            Ok(json!({"type": "function", "function": {"name": string(choice, "name")?}}))
        }
        _ => Err(ApiError::invalid("unsupported Responses tool_choice")),
    }
}

fn chat_format(format: &Value) -> Result<Value, ApiError> {
    match format["type"].as_str() {
        Some("text") => Ok(format.clone()),
        Some("json_object") => Ok(json!({
            "type": "json_schema",
            "json_schema": {"schema": {"type": "object", "additionalProperties": true}},
        })),
        Some("json_schema") if format.get("schema").is_some() => {
            Ok(json!({"type": "json_schema", "json_schema": format}))
        }
        _ => Err(ApiError::invalid(
            "text.format must be text, json_object or json_schema",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn convert(body: Value) -> Result<(ChatRequest, Value), ApiError> {
        serde_json::from_value::<ResponsesRequest>(body)
            .unwrap()
            .into_chat(&[])
            .map(|turn| (turn.chat, turn.response))
    }

    #[test]
    fn converts_instructions_and_parallel_tool_history() {
        let (request, _) = convert(json!({
            "instructions": "One rule.",
            "input": [
                {"role": "developer", "content": [{"type": "input_text", "text": "Second rule."}]},
                {"role": "user", "content": "Read both sensors."},
                {"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": "Checking."}
                ]},
                {"type": "function_call", "call_id": "call_a", "name": "read", "arguments": "{}"},
                {"type": "function_call", "call_id": "call_b", "name": "read", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_b", "output": "B"},
                {"type": "function_call_output", "call_id": "call_a", "output": "A"}
            ],
            "tools": [{"type": "function", "name": "read"}],
            "max_output_tokens": 17,
            "text": {"format": {"type": "json_schema", "name": "result", "schema": {"type": "integer"}}}
        })).unwrap();
        assert_eq!(request.messages[0]["content"], "One rule.\n\nSecond rule.");
        assert_eq!(request.messages[2]["content"], "Checking.");
        assert_eq!(request.messages[2]["tool_calls"][1]["id"], "call_b");
        assert_eq!(request.messages[3]["tool_call_id"], "call_b");
        assert_eq!(request.messages[4]["tool_call_id"], "call_a");
        assert_eq!(
            request.tools().unwrap().unwrap()[0]["function"]["name"],
            "read"
        );
        let generation = request.common.request(&Default::default()).unwrap();
        assert_eq!(generation.max_tokens, Some(17));
        let grammar = generation.grammar.unwrap();
        assert!(grammar.matches("42"));
        assert!(!grammar.matches("\"42\""));
    }

    #[test]
    fn rejects_unsupported_modes_and_unpaired_tool_results() {
        for (field, value) in [
            ("background", json!(true)),
            ("conversation", json!("conv_other")),
        ] {
            let mut body = json!({"input": "Hello"});
            body[field] = value;
            assert_eq!(convert(body).unwrap_err().status, 400, "{field}");
        }
        let error = convert(json!({
            "input": [{"type": "function_call_output", "call_id": "missing", "output": "X"}]
        }))
        .unwrap_err();
        assert!(error.message.contains("preceding unanswered call_id"));
    }
}
