//! Selects the model or backend for the open chat.

use std::path::Path;

use super::list::{Item, List};
use super::paint::Ink;
use super::{choose_item, folder, models, Here, Target, Term};
use crate::library::{self, Local};
use crate::{gpu, system, Device, Result};

pub fn chat_model(model: &Local) -> bool {
    model
        .header
        .as_ref()
        .is_ok_and(|h| h.support() == "yes" && !h.is_projector() && !h.mtp_only && !h.embedding)
        && !models::is_drafter(model)
}

fn model_item(model: &Local, active: bool) -> Item {
    let label = if active {
        "current"
    } else {
        model.store.label()
    };
    let mut item = Item::new(
        vec![model.name.replace(char::is_control, " "), label.into()],
        Ink::Plain,
    );
    item.key.push(' ');
    item.key.push_str(&library::model_stem(&model.path));
    item
}

pub fn model(current: &Path) -> Result<Option<Local>> {
    let mut models = library::discover();
    let active = models
        .iter()
        .position(|m| library::same_file(current, &m.path));
    let active = match active {
        Some(i) => model_item(&models.swap_remove(i), true),
        None => Item::new(
            vec![
                library::model_stem(current).replace(char::is_control, " "),
                "current".into(),
            ],
            Ink::Plain,
        ),
    };
    models.retain(chat_model);
    models.sort_by(|a, b| a.name.cmp(&b.name).then(a.path.cmp(&b.path)));
    let mut items = vec![active];
    items.extend(models.iter().map(|m| model_item(m, false)));
    let browse = items.len();
    for label in ["Browse a folder...", "Model catalog..."] {
        let mut item = Item::new(vec![label.into(), String::new()], Ink::Muted);
        item.pinned = true;
        items.push(item);
    }
    let mut list = List::new(items);
    let mut term = Term::enter()?;
    let mut note = "Changing models starts a new conversation.";
    let directory = current
        .canonicalize()
        .ok()
        .and_then(|p| p.parent().map(Path::to_owned))
        .or_else(|| std::env::current_dir().ok());
    loop {
        let path = match choose_item(&mut term, "Chat model", &mut list, note)? {
            None | Some(0) => return Ok(None),
            Some(i) if i < browse => return Ok(Some(models.swap_remove(i - 1))),
            Some(i) if i == browse => match folder::browse_from(&mut term, directory.clone()) {
                Err(e) if super::is_quit(&e) => return Ok(None),
                path => path?,
            },
            Some(_) => match models::pick(&mut term, &Here::check(), "Model catalog") {
                Err(e) if super::is_quit(&e) => return Ok(None),
                picked => match picked? {
                    None => None,
                    Some(model) => match model.target {
                        Target::Disk(path) => Some(path),
                        Target::Hub(_) => {
                            Some(term.suspend(|| super::resolve_model_file(&model))??)
                        }
                    },
                },
            },
        };
        if let Some(path) = path {
            if library::same_file(current, &path) {
                return Ok(None);
            }
            if let Some(i) = models
                .iter()
                .position(|m| library::same_file(&path, &m.path))
            {
                return Ok(Some(models.swap_remove(i)));
            }
            let found = library::locate(&path)?;
            if chat_model(&found) {
                return Ok(Some(found));
            }
            note = "Choose a supported chat model.";
        }
    }
}

pub fn backend(current: &str) -> Result<Option<Device>> {
    let (gpus, _) = system::gpus();
    let mut choices = Vec::new();
    for (device, label) in [(Device::Cuda, "CUDA"), (Device::Vulkan, gpu::VULKAN)] {
        if current.eq_ignore_ascii_case(label)
            || gpus.iter().any(|g| g.api == label && g.problem.is_none())
        {
            choices.push((device, label));
        }
    }
    choices.push((Device::Cpu, "CPU"));
    choices.sort_by_key(|(_, label)| !current.eq_ignore_ascii_case(label));
    let rows = choices
        .iter()
        .map(|(_, label)| {
            let state = if current.eq_ignore_ascii_case(label) {
                "current"
            } else {
                ""
            };
            vec![(*label).into(), state.into()]
        })
        .collect();
    let picked = super::choose("Chat backend", rows)?;
    Ok(picked.and_then(|i| {
        let (device, label) = choices[i];
        (!current.eq_ignore_ascii_case(label)).then_some(device)
    }))
}
