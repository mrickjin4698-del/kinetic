//! Reloads the chat engine between turns, with only one model in GPU memory.

use std::io::{self, IsTerminal};
use std::path::{Path, PathBuf};

use clap::ValueEnum;
use kinetic_server::Engine;

use super::{chat, Session};
use crate::{library, tui, Device, GenArgs, Local, Result};

#[cfg(test)]
mod tests;

#[derive(Clone)]
pub(super) struct Target {
    model: Local,
    projector: Option<PathBuf>,
    device: Device,
}

pub(super) enum Change {
    Model(Local),
    Backend(Device),
}

impl Target {
    fn new(model: Local, projector: Option<PathBuf>, device: Device) -> Self {
        Self {
            projector: projector.or_else(|| model.projector.clone()),
            model,
            device,
        }
    }
}

pub(crate) fn run(model: Local, projector: Option<PathBuf>, mut gen: GenArgs) -> Result<()> {
    let mut target = Target::new(model, projector, gen.runtime.device);
    let mut previous: Option<Target> = None;
    let mut session: Option<Session> = None;
    loop {
        crate::read_ahead(&target.model.path);
        gen.runtime.device = target.device;
        let mut change = None;
        let loaded = crate::with_engine(
            &target.model,
            target.projector.as_deref(),
            &gen.runtime,
            Some(1),
            |engine, device, _, kind| {
                let state = session.get_or_insert_with(|| Session::new(engine, &gen));
                if let Some(old) = previous.as_ref() {
                    let model_changed = old.model.path != target.model.path;
                    accept_switch(engine, &gen, model_changed, state)?;
                    previous = None;
                    if model_changed {
                        println!("New conversation.");
                    }
                }
                if io::stdin().is_terminal() {
                    tui::last::remember(&target.model.path);
                }
                let backend = match kind {
                    Device::Cuda => "CUDA",
                    Device::Vulkan => crate::gpu::VULKAN,
                    _ => "CPU",
                };
                change = chat(engine, &gen, &target, backend, device, state)?;
                Ok(())
            },
        );
        if let Err(e) = loaded {
            let Some(old) = previous.take() else {
                return Err(e);
            };
            eprintln!("Switch failed: {e}\nRestoring {}...", old.model.name);
            target = old;
            continue;
        }
        let next = match change {
            None => return Ok(()),
            Some(Change::Model(model)) => Target::new(model, None, target.device),
            Some(Change::Backend(device)) => Target {
                device,
                ..target.clone()
            },
        };
        println!("Loading {}...", next.model.name);
        previous = Some(std::mem::replace(&mut target, next));
    }
}

/// Keep the old conversation and rollback target until the candidate engine
/// can render and fit a next turn, including already-attached images.
fn accept_switch(
    engine: &Engine,
    gen: &GenArgs,
    model_changed: bool,
    session: &mut Session,
) -> Result<()> {
    let fresh = model_changed.then(|| Session::new(engine, gen));
    let candidate = fresh.as_ref().unwrap_or(session);
    let mut messages = candidate.messages.clone();
    messages.push(super::user_message(".", candidate.pending.len()));
    let prompt = candidate.prompt(engine, &messages)?;
    engine.check_prompt(&prompt.text, &prompt.images)?;

    if let Some(fresh) = fresh {
        *session = fresh;
    } else {
        session.last = None;
        session.pace = Default::default();
    }
    Ok(())
}

pub(super) fn select(
    command: &str,
    argument: &str,
    target: &Target,
    backend: &str,
    interactive: bool,
) -> Result<Option<Change>> {
    match command {
        "/model" => {
            let model = if !argument.is_empty() {
                let path = Path::new(argument.trim_matches(['"', '\'']));
                let found = library::locate(path)?;
                if let Err(e) = &found.header {
                    return Err(format!("Cannot open {}: {e}", found.name).into());
                }
                if !tui::switcher::chat_model(&found) {
                    return Err(format!("{} cannot be used as a chat model.", found.name).into());
                }
                Some(found)
            } else if interactive {
                tui::switcher::model(&target.model.path)?
            } else {
                return Err("Use /model NAME or /model PATH to start a new conversation.".into());
            };
            Ok(model
                .filter(|m| !library::same_file(&target.model.path, &m.path))
                .map(Change::Model))
        }
        "/backend" => {
            let kind = if !argument.is_empty() {
                Some(Device::from_str(argument, true)?)
            } else if interactive {
                tui::switcher::backend(backend)?
            } else {
                return Err("Use /backend cuda, vulkan, cpu or auto.".into());
            };
            Ok(kind
                .filter(|&kind| kind != target.device)
                .map(Change::Backend))
        }
        _ => unreachable!("chat routes only model and backend selections here"),
    }
}
