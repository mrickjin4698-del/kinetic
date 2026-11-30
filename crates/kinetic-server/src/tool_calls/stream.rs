use serde_json::Value;

use super::{json_call, parameter_type, partial_suffix};

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const END_PARAMETER: &str = "</parameter>";

pub(crate) struct ToolDelta {
    pub index: usize,
    pub name: Option<String>,
    pub arguments: String,
}

#[derive(Default)]
enum Phase {
    #[default]
    Open,
    Parameters,
    StringValue {
        leading: bool,
    },
    Close,
}

/// Streams tagged calls without changing the tolerant parser for other models.
/// The caller still checks the streamed JSON against the final parsed reply.
#[derive(Default)]
pub(crate) struct ToolProgress {
    at: usize,
    index: usize,
    phase: Phase,
    name: String,
    fields: usize,
}

impl ToolProgress {
    pub fn next(&mut self, held: &str, tools: &[Value]) -> Option<ToolDelta> {
        loop {
            let rest = held.get(self.at..)?;
            let trim = |part: &str| rest.len() - part.len();
            match self.phase {
                Phase::Open => {
                    let inner = rest.trim_start().strip_prefix(OPEN)?.trim_start();
                    if let Some(header) = inner.strip_prefix("<function=") {
                        let (name, after) = header.split_once('>')?;
                        self.name = name.trim().to_owned();
                        self.fields = 0;
                        self.phase = Phase::Parameters;
                        self.at += trim(after);
                        return Some(self.delta(Some(self.name.clone()), "{".into()));
                    }
                    let (raw, after) = inner.split_once(CLOSE)?;
                    let call = json_call(&serde_json::from_str(raw).ok()?)?;
                    let delta = self.delta(Some(call.name), call.arguments);
                    self.at += trim(after);
                    self.index += 1;
                    return Some(delta);
                }
                Phase::Parameters => {
                    let tail = rest.trim_start();
                    if let Some(after) = tail.strip_prefix("</function>") {
                        self.at += trim(after);
                        self.phase = Phase::Close;
                        return Some(self.delta(None, "}".into()));
                    }
                    let (key, value) = tail.strip_prefix("<parameter=")?.split_once('>')?;
                    let key = key.trim();
                    let comma = if self.fields == 0 { "" } else { "," };
                    let field = format!("{comma}{}:", json_string(key));
                    if parameter_type(tools, &self.name, key) == Some("string") {
                        self.at += trim(value);
                        self.fields += 1;
                        self.phase = Phase::StringValue { leading: true };
                        return Some(self.delta(None, field + "\""));
                    }
                    let (raw, after) = value.split_once(END_PARAMETER)?;
                    let raw = raw.strip_prefix('\n').unwrap_or(raw);
                    let raw = raw.strip_suffix('\n').unwrap_or(raw);
                    let value =
                        serde_json::from_str::<Value>(raw).unwrap_or_else(|_| Value::from(raw));
                    self.at += trim(after);
                    self.fields += 1;
                    return Some(self.delta(None, field + &value.to_string()));
                }
                Phase::StringValue { leading } => {
                    if rest.is_empty() {
                        return None;
                    }
                    if leading {
                        self.at += usize::from(rest.starts_with('\n'));
                        self.phase = Phase::StringValue { leading: false };
                        continue;
                    }
                    if let Some((value, after)) = rest.split_once(END_PARAMETER) {
                        self.at += trim(after);
                        self.phase = Phase::Parameters;
                        let value = value.strip_suffix('\n').unwrap_or(value);
                        return Some(self.delta(None, escaped(value) + "\""));
                    }
                    // Hold a partial closing tag and the newline it might follow.
                    let safe = &rest[..rest.len() - partial_suffix(rest, END_PARAMETER)];
                    let safe = safe.strip_suffix('\n').unwrap_or(safe);
                    if safe.is_empty() {
                        return None;
                    }
                    self.at += safe.len();
                    return Some(self.delta(None, escaped(safe)));
                }
                Phase::Close => {
                    let after = rest.trim_start().strip_prefix(CLOSE)?;
                    self.at += trim(after);
                    self.index += 1;
                    self.phase = Phase::Open;
                }
            }
        }
    }

    fn delta(&self, name: Option<String>, arguments: String) -> ToolDelta {
        ToolDelta {
            index: self.index,
            name,
            arguments,
        }
    }
}

fn json_string(value: &str) -> String {
    serde_json::to_string(value).expect("a string serializes")
}

fn escaped(value: &str) -> String {
    let encoded = json_string(value);
    encoded[1..encoded.len() - 1].to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_xml_arguments_before_the_parameter_closes() {
        let tools = [serde_json::json!({"type":"function","function":{
            "name":"say","parameters":{"properties":{"text":{"type":"string"}}}
        }})];
        let pieces = [
            "<tool_call>\n<function=say>\n",
            "<parameter=text>\n前半\"",
            "后半\n</par",
            "ameter>\n</function>\n</tool_call>",
        ];
        let mut held = String::new();
        let mut stream = ToolProgress::default();
        let mut args = String::new();
        for (at, piece) in pieces.into_iter().enumerate() {
            held.push_str(piece);
            while let Some(delta) = stream.next(&held, &tools) {
                assert_eq!(delta.index, 0);
                args.push_str(&delta.arguments);
            }
            if at == 1 {
                assert!(args.contains("前半"));
            }
        }
        assert_eq!(
            serde_json::from_str::<Value>(&args).unwrap(),
            serde_json::json!({"text":"前半\"后半"})
        );
    }
}
