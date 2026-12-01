//! The device and timings for the current terminal chat.

use std::io::{self, Write};
use std::time::Duration;

use kinetic_server::Completion;

use super::keys::Key;
use super::list::wrap;
use super::paint::{Colors, Ink, Line};
use super::{frame, inner, Term};

/// Opens the engine panel over the conversation.
pub enum Action {
    Back,
    Model,
    Backend,
}

pub fn show(
    model: &str,
    backend: &str,
    device: &str,
    context: usize,
    last: Option<&Completion>,
    cursor_control: bool,
) -> crate::Result<Action> {
    if !cursor_control {
        let mut out = io::stdout().lock();
        writeln!(out, "Engine")?;
        for line in details(model, backend, device, context, last, 80) {
            writeln!(out, "{}", line.render(80, Colors::None))?;
        }
        writeln!(out, "/model NAME   /backend cuda|vulkan|cpu|auto")?;
        return Ok(Action::Back);
    }
    let mut term = Term::enter()?;
    let mut top = 0usize;
    loop {
        let (width, height) = inner(term.size());
        let rows = details(model, backend, device, context, last, width);
        let visible = height.saturating_sub(2);
        let end = rows.len().saturating_sub(visible);
        top = top.min(end);
        let keys = if end > 0 {
            "M model   B backend   ↑↓ scroll   Esc back"
        } else {
            "M model   B backend   Esc back"
        };
        let body = rows.into_iter().skip(top).take(visible).collect();
        let title = vec![Line::new(Ink::Bright, "  Engine")];
        term.draw(&frame(&term, title, body, "", keys))?;
        match term.key()? {
            Key::Char('m' | 'M') => return Ok(Action::Model),
            Key::Char('b' | 'B') => return Ok(Action::Backend),
            Key::Esc | Key::Enter | Key::Char('q') | Key::CtrlC => return Ok(Action::Back),
            Key::Up => top = top.saturating_sub(1),
            Key::Down => top = top.saturating_add(1),
            Key::PageUp => top = top.saturating_sub(visible.max(1)),
            Key::PageDown => top = top.saturating_add(visible.max(1)),
            Key::Home => top = 0,
            Key::End => top = end,
            _ => {}
        }
    }
}

fn details(
    model: &str,
    backend: &str,
    device: &str,
    context: usize,
    last: Option<&Completion>,
    width: usize,
) -> Vec<Line> {
    let mut rows = Vec::new();
    field(&mut rows, "Backend", backend, width);
    field(
        &mut rows,
        "Device",
        device.strip_prefix("the ").unwrap_or(device),
        width,
    );
    field(&mut rows, "Model", model, width);
    let capacity = match last {
        Some(last) => {
            let used = last
                .prompt_tokens
                .saturating_add(last.completion_tokens)
                .min(context);
            format!("{used} / {context} tokens")
        }
        None => format!("{context} tokens"),
    };
    field(&mut rows, "Context", &capacity, width);
    rows.push(Line::default());

    if let Some(last) = last {
        rows.push(Line::new(Ink::Bright, "  Last response"));
        let t = &last.timings;
        let reused = t.cached_tokens.min(t.prompt_tokens);
        let fresh = t.prompt_tokens - reused;
        field(
            &mut rows,
            "Prompt",
            &format!("{fresh} new · {reused} reused"),
            width,
        );
        field(&mut rows, "Prefill", &phase(fresh, t.prefill), width);
        let decode = format!(
            "{} tokens · {}",
            last.completion_tokens,
            phase(t.generated, t.decode)
        );
        field(&mut rows, "Decode", &decode, width);
    } else {
        rows.extend(
            wrap("No completed response yet", width.saturating_sub(2).max(1))
                .into_iter()
                .map(|part| Line::new(Ink::Dim, format!("  {part}"))),
        );
    }
    rows
}

fn field(rows: &mut Vec<Line>, label: &str, value: &str, width: usize) {
    const LABEL: usize = 11;
    let clean = value.replace(char::is_control, " ");
    if width < 28 {
        rows.push(Line::new(Ink::Muted, format!("  {label}")));
        for part in wrap(&clean, width.saturating_sub(4).max(1)) {
            rows.push(Line::new(Ink::Plain, format!("    {part}")));
        }
    } else {
        let mut parts = wrap(&clean, width.saturating_sub(LABEL).max(1)).into_iter();
        let mut line = Line::new(Ink::Muted, format!("  {label:<9}"));
        line.push(Ink::Plain, parts.next().unwrap_or_default());
        rows.push(line);
        for part in parts {
            rows.push(Line::new(
                Ink::Plain,
                format!("{part:>width$}", width = part.chars().count() + LABEL),
            ));
        }
    }
}

fn phase(tokens: usize, elapsed: Duration) -> String {
    if elapsed.is_zero() {
        return "—".to_owned();
    }
    let seconds = elapsed.as_secs_f64();
    let time = if seconds < 1.0 {
        format!("{:.1} ms", seconds * 1000.0)
    } else {
        format!("{seconds:.2} s")
    };
    if tokens == 0 {
        return time;
    }
    let rate = tokens as f64 / seconds;
    let rate = if rate < 0.1 {
        "<0.1".to_owned()
    } else {
        format!("{rate:.1}")
    };
    format!("{rate} t/s · {time}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use kinetic_server::{Finish, Timings};

    fn plain(rows: &[Line]) -> String {
        rows.iter()
            .map(|line| line.render(100, Colors::None))
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn timing_uses_fresh_tokens_and_keeps_cache_hits_distinct() {
        let mut last = Completion {
            content: String::new(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            finish: Finish::Stop,
            prompt_tokens: 300,
            completion_tokens: 50,
            timings: Timings {
                prompt_tokens: 300,
                cached_tokens: 200,
                prefill: Duration::from_millis(250),
                generated: 50,
                decode: Duration::from_secs(1),
            },
            prompt_ids: Vec::new(),
            output_ids: Vec::new(),
        };
        let report = plain(&details(
            "Local model",
            "Vulkan",
            "RTX 5070 Ti",
            4096,
            Some(&last),
            60,
        ));
        assert!(report.contains("350 / 4096 tokens"));
        assert!(report.contains("100 new · 200 reused"));
        assert!(report.contains("400.0 t/s · 250.0 ms"));
        assert!(report.contains("50.0 t/s · 1.00 s"));

        last.timings.cached_tokens = 300;
        last.timings.prefill = Duration::ZERO;
        let report = plain(&details(
            "Local model",
            "Vulkan",
            "RTX 5070 Ti",
            4096,
            Some(&last),
            60,
        ));
        assert!(report.contains("0 new · 300 reused"));
        assert!(report.contains("Prefill  —"));
    }

    #[test]
    fn narrow_idle_panel_keeps_device_and_capacity_without_dummy_rates() {
        let rows = details("Local model", "Vulkan", "GPU\x1b[2J", 4096, None, 22);
        assert!(rows.iter().all(|line| line.width() <= 22));
        let report = plain(&rows);
        assert!(report.contains("Vulkan"));
        assert!(report.contains("4096 tokens"));
        assert!(report
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .contains("No completed response yet"));
        assert!(!report.contains('\x1b'));
        assert!(!report.contains("t/s"));
    }
}
