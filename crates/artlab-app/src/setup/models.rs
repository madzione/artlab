//! The pages of the models with sets (docs/setup-and-models.md): Image (Qwen-Image 2.1), Video (MiniMax H3), Music (ACE Music) and
//! the prompt helper. The sets as cards; the chosen set's files, where each comes from, its size and check; its
//! Standard and Fast recipe; its LoRA folder; the model's extras (downloads every set uses); the engine it runs on.

use artlab_core::model_sets::{DEFAULT, DEFAULT_HELPER_CONTEXT, DEFAULT_THINKING_BUDGET};
use artlab_core::settings::{FastWay, ModelSet, SetModel, Source, ThinkingBudget, ThinkingEffort};
use artlab_engines::catalog::{self, Check, Resolved, WeightSet};
use bevy_egui::egui;
use egui::{Margin, RichText, Sense, Stroke, vec2};

use super::{Act, Page, Pick, accent_text, card, check_mark, file_name, install_control, size_text, tilde};
use crate::state::Studio;
use crate::theme::{self, ACCENT, ACCENT_DIM, ACCENT_MID, BAD, CARD, LINE, OK, TEXT, TEXT2, TEXT3, WARN, icon};

pub(super) fn hint(m: SetModel) -> String {
    match m {
        SetModel::QwenImage => "Used by every Image tool and by 3D › Picture edits (back, sides, front, brush). A set is one way \
            to fill the model's files: Default is artlab's download, a finetune of yours is a set of its own. Pick it in any Image tool."
            .into(),
        SetModel::H3 => {
            "A set is one way to fill the model's files. Pick the set in any Video tool; it stays picked for the whole studio.".into()
        }
        SetModel::AceMusic => {
            "A set is one way to fill the model's file: Default is artlab's download. Pick it in Music › Generate.".into()
        }
        SetModel::Helper => "Improves wording, describes pictures and writes lyrics in Image, Video and Music. A set here can be \
            another language model llama.cpp runs (it should read pictures for Describe)."
            .into(),
    }
}

/// The downloads every set of a model uses (or that the model's Default is made of).
fn extras(m: SetModel) -> &'static [&'static WeightSet] {
    match m {
        SetModel::QwenImage => &[&catalog::QWEN_IMAGE_21, &catalog::QWEN_TURBO, &catalog::TAEQI, &catalog::SAM3],
        SetModel::H3 => &[
            &catalog::MINIMAX_H3,
            &catalog::MINIMAX_H3_REF,
            &catalog::MINIMAX_H3_TURBO,
            &catalog::MINIMAX_H3_REF2V_TURBO,
            &catalog::MINIMAX_H3_UPSCALER,
            &catalog::MINIMAX_H3_REGEN2K,
            &catalog::RELAYVSR,
        ],
        SetModel::AceMusic => &[
            &catalog::ACE_MUSIC,
            &catalog::BS_ROFORMER_SW,
            &catalog::SOULX_SINGER_SVC,
            &catalog::QWEN3_TTS_VOICEDESIGN,
            &catalog::MUSIC_CAPTIONER,
        ],
        SetModel::Helper => &[&catalog::HELPER],
    }
}

/// The role files of `set`, cached until the next save.
fn roles(studio: &mut Studio, m: SetModel, set: &str) -> Vec<(catalog::RoleFile, u64)> {
    let key = (m, set.to_string());
    if let Some(r) = studio.setup.roles.get(&key) {
        return r.clone();
    }
    let s = studio.setup.saved.clone().unwrap_or_else(|| studio.settings_edit.clone());
    let r = Resolved::new(&s);
    let sets = s.model_sets.get(m);
    let files = match sets.get(set) {
        Some(st) => r
            .role_files(m, st)
            .into_iter()
            .map(|f| {
                let size = f.path.as_ref().and_then(|p| std::fs::metadata(p).ok()).map(|m| m.len()).unwrap_or(0);
                (f, size)
            })
            .collect(),
        None => Vec::new(),
    };
    studio.setup.roles.insert(key, files.clone());
    files
}

/// The files a role's menu offers: those in the model folders.
fn menu_files(studio: &mut Studio, m: SetModel, role: &'static str) -> Vec<(std::path::PathBuf, u64, Check)> {
    if let Some(f) = studio.setup.menu.get(&(m, role)) {
        return f.clone();
    }
    let found = catalog::candidates(Resolved::new(&studio.settings_edit).own_weights(), m, role);
    studio.setup.menu.insert((m, role), found.clone());
    found
}

/// What a set card says under the name.
fn card_line(set: &ModelSet) -> String {
    if set.name == DEFAULT {
        let own = set.own_files();
        return match own {
            0 if set.files.values().any(|s| *s == Source::Folder) => "found in your model folders".into(),
            0 => "artlab's downloads".into(),
            n => format!("{n} file{} of your own", if n == 1 { "" } else { "s" }),
        };
    }
    match set.own_files() {
        0 if set.files.is_empty() => "as Default".into(),
        0 if set.files.values().any(|s| *s == Source::Folder) => "found in your model folders".into(),
        0 => "other sources".into(),
        n => format!("{n} file{} of your own", if n == 1 { "" } else { "s" }),
    }
}

pub(super) fn page(ui: &mut egui::Ui, studio: &mut Studio, m: SetModel, acts: &mut Vec<Act>) {
    let sets = studio.settings_edit.model_sets.get(m).clone();
    let shown = studio.setup.shown.get(&m).filter(|n| sets.get(n).is_some()).cloned().unwrap_or_else(|| sets.in_use.clone());

    super::heading(ui, "Model sets");
    let cols = 4usize;
    let w = (ui.available_width() - 10.0 * (cols as f32 - 1.0)) / cols as f32;
    let names: Vec<String> = sets.sets.iter().map(|s| s.name.clone()).collect();
    let mut clicked = None;
    let mut add = false;
    for row in 0..=names.len() / cols {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            for i in row * cols..((row + 1) * cols).min(names.len() + 1) {
                if i == names.len() {
                    let (rect, resp) = ui.allocate_exact_size(vec2(w, 84.0), Sense::click());
                    ui.painter().rect_stroke(
                        rect,
                        12,
                        Stroke::new(1.0, if resp.hovered() { *TEXT3 } else { *theme::EDGE }),
                        egui::StrokeKind::Inside,
                    );
                    ui.painter().text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        format!("{}  New set (a copy of Default)", icon::PLUS),
                        theme::medium(13.0),
                        *TEXT2,
                    );
                    if resp.clicked() {
                        add = true;
                    }
                    continue;
                }
                let set = &sets.sets[i];
                let on = set.name == shown;
                let in_use = set.name == sets.in_use;
                let (rect, resp) = ui.allocate_exact_size(vec2(w, 84.0), Sense::click());
                let fill = if on { *theme::PICKED } else { *CARD };
                ui.painter().rect_filled(rect, 12, fill);
                ui.painter().rect_stroke(
                    rect,
                    12,
                    Stroke::new(if on { 1.5 } else { 1.0 }, if on { *ACCENT } else { *LINE }),
                    egui::StrokeKind::Inside,
                );
                let x = rect.left() + 14.0;
                let p = ui.painter();
                p.text(egui::pos2(x, rect.top() + 18.0), egui::Align2::LEFT_CENTER, &set.name, theme::semibold(14.0), *TEXT);
                if in_use {
                    let badge = egui::Rect::from_min_size(egui::pos2(rect.right() - 58.0, rect.top() + 9.0), vec2(46.0, 18.0));
                    p.rect_stroke(badge, 6, Stroke::new(1.0, *ACCENT_DIM), egui::StrokeKind::Inside);
                    p.text(badge.center(), egui::Align2::CENTER_CENTER, "In use", egui::FontId::proportional(10.5), *ACCENT);
                }
                p.text(
                    egui::pos2(x, rect.top() + 42.0),
                    egui::Align2::LEFT_CENTER,
                    clip(&card_line(set), w - 28.0, 6.3),
                    egui::FontId::proportional(12.0),
                    *TEXT2,
                );
                if m.has_recipe() {
                    let rec = sets.recipe(m, set);
                    let line = if m == SetModel::Helper {
                        rec.helper.summary()
                    } else if m.has_fast() {
                        rec.fast_summary(m)
                    } else {
                        format!("{} steps", rec.standard.run_steps().unwrap_or(0))
                    };
                    p.text(
                        egui::pos2(x, rect.top() + 63.0),
                        egui::Align2::LEFT_CENTER,
                        clip(&line, w - 28.0, 6.0),
                        egui::FontId::proportional(11.5),
                        *TEXT3,
                    );
                }
                if resp.clicked() {
                    clicked = Some(set.name.clone());
                }
            }
        });
        ui.add_space(6.0);
    }
    if let Some(n) = clicked {
        studio.setup.shown.insert(m, n);
    }
    if add {
        let s = studio.settings_edit.model_sets.get_mut(m);
        let i = s.add("New set");
        let name = s.sets[i].name.clone();
        studio.setup.shown.insert(m, name.clone());
        studio.setup.rename = Some((m, name.clone(), name));
    }

    let Some(set) = studio.settings_edit.model_sets.get(m).get(&shown).cloned() else { return };
    ui.add_space(4.0);
    egui::Frame::new()
        .fill(*theme::SIDE)
        .stroke(Stroke::new(1.0, *LINE))
        .corner_radius(14)
        .inner_margin(Margin { left: 14, right: 14, top: 12, bottom: 6 })
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            set_header(ui, studio, m, &set, acts);
            ui.add_space(4.0);
            files_table(ui, studio, m, &set, acts);
        });
    if m == SetModel::Helper {
        ui.add_space(8.0);
        helper_recipe(ui, studio, &set);
    } else if m.has_recipe() {
        ui.add_space(8.0);
        recipe(ui, studio, m, &set, acts);
    }
    ui.add_space(8.0);
    lora_and_extras(ui, studio, m, &set, acts);
    ui.add_space(8.0);
    engine_line(ui, studio, m, acts);
    if m == SetModel::Helper {
        ui.add_space(8.0);
        super::instructions::on_helper_page(ui, studio, acts);
    }
}

fn set_header(ui: &mut egui::Ui, studio: &mut Studio, m: SetModel, set: &ModelSet, acts: &mut Vec<Act>) {
    let _ = acts;
    let sets = studio.settings_edit.model_sets.get(m).clone();
    let i = sets.index_of(&set.name).unwrap_or(0);
    ui.horizontal(|ui| {
        let renaming = studio.setup.rename.as_ref().filter(|(rm, n, _)| *rm == m && *n == set.name).map(|(_, _, new)| new.clone());
        if let Some(mut new) = renaming {
            let r = ui.add(egui::TextEdit::singleline(&mut new).id_salt("set-rename").desired_width(320.0).font(theme::semibold(15.0)));
            if studio.setup.rename.as_ref().is_some_and(|(_, _, n)| n != &new) {
                studio.setup.rename.as_mut().unwrap().2 = new.clone();
            }
            if !r.has_focus() && !r.lost_focus() && r.id != egui::Id::NULL {
                r.request_focus();
            }
            let done = r.lost_focus() || theme::accent_button(ui, icon::CHECK, "Done", true).clicked();
            if done {
                let s = studio.settings_edit.model_sets.get_mut(m);
                match s.rename(i, &new) {
                    Ok(()) => {
                        studio.setup.shown.insert(m, new.trim().to_string());
                        studio.setup.rename = None;
                    }
                    Err(e) if new.trim() == set.name => {
                        let _ = e;
                        studio.setup.rename = None;
                    }
                    Err(e) => studio.toast(e, true),
                }
            }
        } else {
            ui.label(RichText::new(&set.name).font(theme::semibold(16.0)).color(*TEXT));
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let in_use = sets.in_use == set.name;
            if in_use {
                ui.label(RichText::new(format!("{}  In use in {}", icon::CHECK, m.studio())).size(12.5).color(*ACCENT));
            } else if theme::accent_button(ui, "", &format!("Use in {}", m.studio()), true).clicked() {
                studio.settings_edit.model_sets.get_mut(m).in_use = set.name.clone();
            }
            if i > 0 {
                if ui.add(egui::Button::new(RichText::new("Delete").size(12.5).color(*BAD))).clicked() {
                    studio.settings_edit.model_sets.get_mut(m).delete(i);
                    studio.setup.shown.remove(&m);
                }
                if theme::button(ui, icon::COPY, "Duplicate", true).clicked() {
                    let s = studio.settings_edit.model_sets.get_mut(m);
                    let j = s.duplicate(i);
                    studio.setup.shown.insert(m, s.sets[j].name.clone());
                }
                if theme::button(ui, icon::PENCIL_SIMPLE, "Rename", true).clicked() {
                    studio.setup.rename = Some((m, set.name.clone(), set.name.clone()));
                }
            } else {
                ui.label(RichText::new("Every other set starts from Default and keeps what it doesn't change.").size(11.5).color(*TEXT3));
            }
        });
    });
}

const COLS: [f32; 5] = [150.0, 140.0, 0.0, 70.0, 170.0];

fn row_cells(ui: &mut egui::Ui, body: impl FnOnce(&mut egui::Ui, [egui::Rect; 5])) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(vec2(w, 34.0), Sense::hover());
    let mut x = rect.left();
    let name_w = w - COLS[0] - COLS[1] - COLS[3] - COLS[4] - 4.0 * 12.0;
    let mut cells = [egui::Rect::NOTHING; 5];
    for (i, cw) in COLS.iter().enumerate() {
        let cw = if i == 2 { name_w } else { *cw };
        cells[i] = egui::Rect::from_min_size(egui::pos2(x, rect.top()), vec2(cw, rect.height()));
        x += cw + 12.0;
    }
    body(ui, cells);
}

fn files_table(ui: &mut egui::Ui, studio: &mut Studio, m: SetModel, set: &ModelSet, acts: &mut Vec<Act>) {
    row_cells(ui, |ui, c| {
        for (i, t) in ["FILE", "COMES FROM", "NAME", "SIZE", "CHECK"].iter().enumerate() {
            ui.painter().text(c[i].left_center(), egui::Align2::LEFT_CENTER, *t, theme::medium(10.5), *TEXT3);
        }
    });
    let files = roles(studio, m, &set.name);
    for (f, size) in files {
        let y = ui.cursor().top();
        ui.painter().hline(ui.max_rect().x_range(), y, Stroke::new(1.0, *theme::HAIR));
        row_cells(ui, |ui, c| {
            let p = ui.painter().clone();
            p.text(c[0].left_center(), egui::Align2::LEFT_CENTER, f.role.label, egui::FontId::proportional(12.5), *TEXT);
            // The source menu.
            let own = matches!(f.source, Source::File(_)) && !f.as_default;
            let label = if f.as_default { "As Default".to_string() } else { f.source.label().to_string() };
            let mut cell = ui.new_child(egui::UiBuilder::new().max_rect(c[1]).layout(egui::Layout::left_to_right(egui::Align::Center)));
            let b = egui::Button::new(RichText::new(format!("{label}  {}", icon::CARET_DOWN)).size(12.0).color(if own {
                *ACCENT
            } else {
                *TEXT2
            }))
            .fill(*CARD)
            .stroke(Stroke::new(1.0, if own { *ACCENT_MID } else { *LINE }))
            .corner_radius(8);
            let r = cell.add(b);
            source_menu(&r, studio, m, set, f.role.key, f.as_default, acts);
            // The name: the file, and for "as Default" or "found", where it came from.
            let name = match (&f.path, &f.check) {
                (Some(path), _) if f.as_default || !matches!(f.source, Source::File(_)) => {
                    format!(
                        "{} · {}",
                        file_name(path),
                        match f.source {
                            Source::Download => "artlab's download".to_string(),
                            Source::Folder => format!("found in {}", path.parent().map(tilde).unwrap_or_default()),
                            Source::File(_) => "Default's file".into(),
                        }
                    )
                }
                (Some(path), _) => tilde(path),
                (None, c) => c.text().to_string(),
            };
            let colour = if f.path.is_none() {
                *BAD
            } else if own {
                *TEXT
            } else {
                *TEXT2
            };
            let galley = p.layout(name.clone(), egui::FontId::proportional(12.5), colour, c[2].width());
            let galley = if galley.rows.len() > 1 {
                p.layout_no_wrap(clip(&name, c[2].width(), 6.4), egui::FontId::proportional(12.5), colour)
            } else {
                galley
            };
            p.galley(egui::pos2(c[2].left(), c[2].center().y - galley.size().y / 2.0), galley, colour);
            let hover = ui.interact(c[2], ui.id().with(("name", f.role.key)), Sense::hover());
            if let Some(path) = &f.path {
                hover.on_hover_text(path.display().to_string());
            }
            p.text(c[3].left_center(), egui::Align2::LEFT_CENTER, size_text(size), egui::FontId::proportional(12.5), *TEXT2);
            let (mark, col) = check_mark(&f.check);
            let text = match &f.check {
                Check::Ok(t) => format!("{mark} {t}"),
                Check::Warn(t) => format!("{mark} {t}"),
                Check::Missing(_) => format!("{mark} missing"),
            };
            p.text(c[4].left_center(), egui::Align2::LEFT_CENTER, clip(&text, c[4].width(), 6.2), egui::FontId::proportional(12.0), col);
        });
    }
}

/// `text` cut to about `width` pixels with an ellipsis in the middle.
pub(super) fn clip(text: &str, width: f32, per_char: f32) -> String {
    let max = (width / per_char) as usize;
    let n = text.chars().count();
    if n <= max || max < 8 {
        return text.to_string();
    }
    let head = max / 3;
    let tail = max - head - 1;
    let chars: Vec<char> = text.chars().collect();
    format!("{}…{}", chars[..head].iter().collect::<String>(), chars[n - tail..].iter().collect::<String>())
}

fn source_menu(
    r: &egui::Response,
    studio: &mut Studio,
    m: SetModel,
    set: &ModelSet,
    role: &'static str,
    as_default: bool,
    acts: &mut Vec<Act>,
) {
    let is_default = set.name == DEFAULT;
    let current = set.files.get(role).cloned();
    let open = r.clicked() || egui::Popup::is_id_open(&r.ctx, egui::Popup::default_response_id(r));
    // The files are looked for only while the menu is open (and kept until the next save).
    let files = if open { menu_files(studio, m, role) } else { Vec::new() };
    let mut choice: Option<Option<Source>> = None;
    egui::Popup::menu(r).width(540.0).show(|ui| {
        ui.set_min_width(520.0);
        if !is_default && ui.selectable_label(as_default, "As Default").on_hover_text("The file Default has for this role").clicked() {
            choice = Some(None);
        }
        let on = !as_default && current.as_ref().is_none_or(|s| *s == Source::Download);
        if ui.selectable_label(on, "artlab's download").clicked() {
            choice = Some(Some(Source::Download));
        }
        if m.can_find() {
            let on = !as_default && current == Some(Source::Folder);
            let r = ui.selectable_label(on, "Automatic").on_hover_text("artlab finds the file by its name in your model folders");
            if r.clicked() {
                choice = Some(Some(Source::Folder));
            }
        }
        ui.separator();
        ui.label(RichText::new("IN YOUR MODEL FOLDERS").font(theme::medium(10.5)).color(*TEXT3));
        if files.is_empty() {
            ui.label(RichText::new("None found. Add your model folders under Folders, or choose a file.").size(12.0).color(*TEXT3));
        }
        egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
            for (p, size, check) in &files {
                let on = !as_default && matches!(&current, Some(Source::File(f)) if f == p);
                let note = match check {
                    Check::Warn(w) => format!("   ! {w}"),
                    _ => String::new(),
                };
                let text = RichText::new(format!("{}{}   {}{note}", if on { "● " } else { "" }, file_name(p), size_text(*size)))
                    .size(12.5)
                    .color(if matches!(check, Check::Warn(_)) { *WARN } else { *TEXT });
                if ui.selectable_label(on, text).on_hover_text(p.display().to_string()).clicked() {
                    choice = Some(Some(Source::File(p.clone())));
                }
            }
        });
        ui.separator();
        if ui.button(format!("{}  Choose a file…", icon::FILE)).clicked() {
            acts.push(Act::Pick(Pick::RoleFile { model: m, set: set.name.clone(), role }));
        }
    });
    if let Some(c) = choice {
        let sets = studio.settings_edit.model_sets.get_mut(m);
        if let Some(i) = sets.index_of(&set.name) {
            match c {
                // In Default, the download is stored as "nothing".
                Some(Source::Download) if is_default => {
                    sets.sets[i].files.remove(role);
                }
                Some(s) => {
                    sets.sets[i].files.insert(role.into(), s);
                }
                None => {
                    sets.sets[i].files.remove(role);
                }
            }
        }
    }
}

fn helper_recipe(ui: &mut egui::Ui, studio: &mut Studio, set: &ModelSet) {
    let sets = studio.settings_edit.model_sets.get(SetModel::Helper).clone();
    let Some(i) = sets.index_of(&set.name) else { return };
    let full = sets.recipe(SetModel::Helper, set).helper;
    let thinking_now = full.thinking.unwrap_or(false);
    let effort_now = full.effort.unwrap_or(ThinkingEffort::Auto);
    let budget_now = full.thinking_budget.unwrap_or(ThinkingBudget::Tokens(DEFAULT_THINKING_BUDGET));
    let context_now = full.context.unwrap_or(DEFAULT_HELPER_CONTEXT);
    card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Thinking & context").font(theme::semibold(13.5)).color(*TEXT));
            ui.label(RichText::new("how this set reasons and how much room it gets").size(11.5).color(*TEXT3));
        });
        let own = &mut studio.settings_edit.model_sets.get_mut(SetModel::Helper).sets[i].recipe.helper;
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Thinking").size(12.5).color(*TEXT2));
            let mut t = thinking_now;
            theme::segmented(
                ui,
                &mut t,
                &[
                    (false, "Off", "Fast answers without internal thinking (Gemma 4's default)"),
                    (true, "On", "Let the model think before answering (needed for always-thinking models such as Muse Glimmer 1.5)"),
                ],
            );
            if t != thinking_now {
                own.thinking = Some(t);
            }
            ui.add_space(12.0);
            ui.label(RichText::new("Context").size(12.5).color(*TEXT2))
                .on_hover_text("Total token window passed to llama-server (-c): prompt, pictures, thinking and answer combined.");
            let mut ctx = own.context.unwrap_or(context_now);
            if ui.add(egui::DragValue::new(&mut ctx).range(4_096..=131_072).speed(256.0).suffix(" tokens")).changed() {
                own.context = Some(ctx);
            }
        });
        if thinking_now {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Effort").size(12.5).color(*TEXT2)).on_hover_text(
                    "Sent as reasoning_effort to models whose template supports effort levels (e.g. Muse Glimmer 1.5: Low–Extra high). \
                     Leave on Model default for models without effort levels (such as Gemma 4).",
                );
                let mut eff = effort_now;
                egui::ComboBox::from_id_salt(("helper-effort", &set.name)).width(126.0).selected_text(eff.label()).show_ui(ui, |ui| {
                    for e in ThinkingEffort::ALL {
                        ui.selectable_value(&mut eff, e, e.label());
                    }
                });
                if eff != effort_now {
                    own.effort = Some(eff);
                }
                ui.add_space(12.0);
                ui.label(RichText::new("Thinking budget").size(12.5).color(*TEXT2)).on_hover_text(
                    "Maximum tokens the model may spend thinking (thinking_budget_tokens). Added on top of each task's answer length \
                     so thinking never cuts off the answer.",
                );
                let mut unlimited = matches!(budget_now, ThinkingBudget::Unlimited);
                if ui.checkbox(&mut unlimited, RichText::new("Unlimited").size(12.0)).changed() {
                    own.thinking_budget =
                        Some(if unlimited { ThinkingBudget::Unlimited } else { ThinkingBudget::Tokens(DEFAULT_THINKING_BUDGET) });
                }
                if !unlimited {
                    let mut tok = match budget_now {
                        ThinkingBudget::Tokens(n) => n,
                        ThinkingBudget::Unlimited => DEFAULT_THINKING_BUDGET,
                    };
                    if ui.add(egui::DragValue::new(&mut tok).range(0..=32_768).speed(64.0).suffix(" tokens")).changed() {
                        own.thinking_budget = Some(ThinkingBudget::Tokens(tok));
                    }
                }
            });
            if let ThinkingBudget::Tokens(tok) = budget_now
                && tok.saturating_add(6_000) > context_now
            {
                ui.label(
                    RichText::new(
                        "The thinking budget is close to the context window: raise Context (for example to 32768) so long instructions, pictures, thinking and the answer all fit.",
                    )
                    .size(11.5)
                    .color(*WARN),
                );
            }
            ui.label(
                RichText::new(
                    "The thinking budget is added on top of each task's answer length (Unlimited lets the model use the context window). \
                     Leave Effort on Model default for models without effort levels (Gemma 4); pick Low or Medium for models such as Muse Glimmer 1.5.",
                )
                .size(11.5)
                .color(*TEXT3),
            );
        } else {
            ui.label(
                RichText::new(
                    "Off gives fast replies on models that support it (Gemma 4's default). Turn On for models that always think \
                     (such as Muse Glimmer 1.5) or to let Gemma 4 reason before writing.",
                )
                .size(11.5)
                .color(*TEXT3),
            );
        }
        if !set.recipe.helper.is_empty()
            && set.name != DEFAULT
            && theme::link(ui, icon::ARROW_COUNTER_CLOCKWISE, "As Default", true).clicked()
        {
            *own = Default::default();
        }
    });
}

fn recipe(ui: &mut egui::Ui, studio: &mut Studio, m: SetModel, set: &ModelSet, acts: &mut Vec<Act>) {
    let sets = studio.settings_edit.model_sets.get(m).clone();
    let Some(i) = sets.index_of(&set.name) else { return };
    let full = sets.recipe(m, set);
    let w = if m.has_fast() { (ui.available_width() - 12.0) / 2.0 } else { ui.available_width() };
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        ui.allocate_ui_with_layout(vec2(w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
            card(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Standard").font(theme::semibold(13.5)).color(*TEXT));
                    ui.label(
                        RichText::new(match m {
                            SetModel::QwenImage => "how this set draws · Best doubles the steps",
                            SetModel::AceMusic => "how this set makes music",
                            _ => "how this set draws by default",
                        })
                        .size(11.5)
                        .color(*TEXT3),
                    );
                });
                let own = &mut studio.settings_edit.model_sets.get_mut(m).sets[i].recipe.standard;
                ui.horizontal_wrapped(|ui| {
                    num(ui, "Steps", &mut own.steps, full.standard.steps.unwrap_or(0), 1..=100);
                    if m == SetModel::QwenImage {
                        num(ui, "Edits", &mut own.edit_steps, full.standard.edit_steps.unwrap_or(12), 1..=100);
                        float(ui, "Guidance", &mut own.guidance, full.standard.guidance.unwrap_or(4.0), 0.0..=20.0);
                        sampler(ui, &mut own.sampler, full.standard.sampler.as_deref().unwrap_or("euler"));
                    }
                    if m == SetModel::H3 {
                        shift(ui, &mut own.shift, full.standard.shift);
                    }
                });
                if m != SetModel::AceMusic {
                    sigmas_row(ui, &format!("sig-{}-{}", m.key(), set.name), &mut own.sigmas);
                }
                if !set.recipe.standard.is_empty()
                    && set.name != DEFAULT
                    && theme::link(ui, icon::ARROW_COUNTER_CLOCKWISE, "As Default", true).clicked()
                {
                    *own = Default::default();
                }
            });
        });
        if m.has_fast() {
            ui.allocate_ui_with_layout(vec2(w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                card(ui, |ui| fast_card(ui, studio, m, i, set, &full, acts));
            });
        }
    });
}

fn fast_card(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    m: SetModel,
    i: usize,
    set: &ModelSet,
    full: &artlab_core::settings::Recipe,
    acts: &mut Vec<Act>,
) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Fast").font(theme::semibold(13.5)).color(*TEXT));
        ui.label(RichText::new("what \"Fast\" means in the studio").size(11.5).color(*TEXT3));
    });
    #[derive(Clone, Copy, PartialEq)]
    enum Way {
        Turbo,
        Lora,
        BuiltIn,
    }
    let way = match &full.fast.way {
        Some(FastWay::Turbo) | None => Way::Turbo,
        Some(FastWay::Lora { .. }) => Way::Lora,
        Some(FastWay::BuiltIn) => Way::BuiltIn,
    };
    let mut w = way;
    let turbo_name = if m == SetModel::QwenImage { "Turbo model" } else { "HyperFlow H3 Flash" };
    theme::segmented(ui, &mut w, &[(Way::Turbo, turbo_name, ""), (Way::Lora, "A LoRA of mine", ""), (Way::BuiltIn, "Built in", "")]);
    let own = &mut studio.settings_edit.model_sets.get_mut(m).sets[i].recipe.fast;
    if w != way {
        own.way = Some(match w {
            Way::Turbo => FastWay::Turbo,
            Way::Lora => FastWay::Lora { file: Default::default(), strength: 1.0 },
            Way::BuiltIn => FastWay::BuiltIn,
        });
    }
    match (&w, &mut own.way) {
        (Way::Turbo, _) => {
            let (ok, what) = match m {
                SetModel::QwenImage => (studio.status.iter().any(|c| c.id == catalog::QWEN_TURBO.id && c.ready), "Qwen-Image 2.1 Turbo"),
                _ => (studio.status.iter().any(|c| c.id == catalog::HYPERFLOW_H3.id && c.ready), "HyperFlow H3 Flash"),
            };
            let line = if ok {
                format!("✓ {what}, installed (Extras below)")
            } else {
                format!("✗ {what} isn't installed: download it under Extras")
            };
            ui.label(RichText::new(line).size(11.5).color(if ok { *OK } else { *WARN }));
            if m == SetModel::H3 {
                ui.label(
                    RichText::new(
                        "Its own transformers (the Fast FL2VA and Ref2VA files above), no LoRA added; its own schedules at 4, \
                         6 or 8 steps. LoRAs made for full MiniMax H3 don't fit it, LoRAs made for HyperFlow do.",
                    )
                    .size(11.5)
                    .color(*TEXT3),
                );
            }
        }
        (Way::Lora, Some(FastWay::Lora { file, strength })) => {
            ui.horizontal(|ui| {
                let name = if file.as_os_str().is_empty() { "no file yet".to_string() } else { file_name(file) };
                ui.label(RichText::new(name).size(12.0).color(if file.is_file() { *TEXT } else { *WARN }))
                    .on_hover_text(file.display().to_string());
                if theme::button(ui, icon::FOLDER_OPEN, "Pick…", true).clicked() {
                    acts.push(Act::Pick(Pick::FastLora { model: m, set: set.name.clone() }));
                }
                ui.label(RichText::new("strength").size(12.0).color(*TEXT2));
                ui.add(egui::DragValue::new(strength).range(0.0..=2.0).speed(0.01).fixed_decimals(2));
            });
            if m == SetModel::QwenImage {
                ui.label(
                    RichText::new("The LoRA has to be in the set's LoRA folder (sd-server reads LoRAs from there).")
                        .size(11.5)
                        .color(*TEXT3),
                );
            }
        }
        _ => {
            ui.label(
                RichText::new("Already few-step (a \"turbo\" merge, a distillation): fewer steps, nothing added.").size(11.5).color(*TEXT3),
            );
        }
    }
    ui.horizontal_wrapped(|ui| {
        num(ui, "Steps", &mut own.draw.steps, full.fast.draw.steps.unwrap_or(8), 1..=100);
        if m == SetModel::QwenImage {
            float(ui, "Guidance", &mut own.draw.guidance, full.fast.draw.guidance.unwrap_or(1.0), 0.0..=20.0);
        }
        if m == SetModel::H3 {
            shift(ui, &mut own.draw.shift, full.fast.draw.shift);
        }
    });
    sigmas_row(ui, &format!("fsig-{}-{}", m.key(), set.name), &mut own.draw.sigmas);
    if !set.recipe.fast.is_empty() && set.name != DEFAULT && theme::link(ui, icon::ARROW_COUNTER_CLOCKWISE, "As Default", true).clicked() {
        *own = Default::default();
    }
}

/// A whole number the set may override (shown: what it draws with now).
fn num(ui: &mut egui::Ui, label: &str, own: &mut Option<u32>, shown: u32, range: std::ops::RangeInclusive<u32>) {
    ui.label(RichText::new(label).size(12.5).color(*TEXT2));
    let mut v = own.unwrap_or(shown);
    if ui.add(egui::DragValue::new(&mut v).range(range)).changed() {
        *own = Some(v);
    }
    ui.add_space(8.0);
}

fn float(ui: &mut egui::Ui, label: &str, own: &mut Option<f32>, shown: f32, range: std::ops::RangeInclusive<f32>) {
    ui.label(RichText::new(label).size(12.5).color(*TEXT2));
    let mut v = own.unwrap_or(shown);
    if ui.add(egui::DragValue::new(&mut v).range(range).speed(0.05).fixed_decimals(1)).changed() {
        *own = Some(v);
    }
    ui.add_space(8.0);
}

fn shift(ui: &mut egui::Ui, own: &mut Option<f32>, shown: Option<f32>) {
    ui.label(RichText::new("Shift").size(12.5).color(*TEXT2));
    let mut auto = own.is_none() && shown.is_none();
    if ui.checkbox(&mut auto, RichText::new("the engine's").size(12.0)).changed() {
        *own = if auto { None } else { Some(shown.unwrap_or(12.0)) };
    }
    if !auto {
        let mut v = own.or(shown).unwrap_or(12.0);
        if ui.add(egui::DragValue::new(&mut v).range(0.5..=30.0).speed(0.1).fixed_decimals(1)).changed() {
            *own = Some(v);
        }
    }
}

fn sampler(ui: &mut egui::Ui, own: &mut Option<String>, shown: &str) {
    // A combo box doesn't move to the next line by itself: it widens the card, and with it the whole page.
    if ui.available_size_before_wrap().x < 190.0 {
        ui.end_row();
    }
    ui.label(RichText::new("Sampler").size(12.5).color(*TEXT2));
    let mut v = own.clone().unwrap_or_else(|| shown.to_string());
    egui::ComboBox::from_id_salt("set-sampler").width(110.0).selected_text(&v).show_ui(ui, |ui| {
        for s in ["euler", "euler_a", "heun", "dpm++2m", "dpm++2mv2", "lcm", "res_multistep"] {
            ui.selectable_value(&mut v, s.to_string(), s);
        }
    });
    if own.as_deref() != Some(v.as_str()) && v != shown {
        *own = Some(v);
    }
}

/// The set's own sigma schedule, as text (empty: the scheduler's).
fn sigmas_row(ui: &mut egui::Ui, id: &str, own: &mut Option<Vec<f32>>) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Schedule").size(12.5).color(*TEXT2));
        let key = egui::Id::new(id);
        let mut text: String = ui
            .data(|d| d.get_temp::<String>(key))
            .unwrap_or_else(|| own.as_ref().map(|v| v.iter().map(|x| format!("{x}")).collect::<Vec<_>>().join(", ")).unwrap_or_default());
        let r = ui.add(
            egui::TextEdit::singleline(&mut text)
                .id_salt(id)
                .desired_width(ui.available_width() - 4.0)
                .hint_text("the scheduler's · or the set's own sigmas: 1.0, 0.94, … 0.0"),
        );
        if r.changed() {
            ui.data_mut(|d| d.insert_temp(key, text.clone()));
        }
        if r.lost_focus() {
            ui.data_mut(|d| d.remove::<String>(key));
            let v: Result<Vec<f32>, _> = text.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()).map(|x| x.parse::<f32>()).collect();
            match v {
                Ok(v) if v.len() > 1 => *own = Some(v),
                Ok(v) if v.is_empty() => *own = None,
                _ => {}
            }
        }
    });
}

fn lora_and_extras(ui: &mut egui::Ui, studio: &mut Studio, m: SetModel, set: &ModelSet, acts: &mut Vec<Act>) {
    let ex = extras(m);
    let lora = matches!(m, SetModel::QwenImage | SetModel::H3);
    if !lora && ex.is_empty() {
        return;
    }
    let half = if lora && !ex.is_empty() { (ui.available_width() - 12.0) / 2.0 } else { ui.available_width() };
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        if lora {
            ui.allocate_ui_with_layout(vec2(half, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                card(ui, |ui| {
                    let sets = studio.settings_edit.model_sets.get(m).clone();
                    let i = sets.index_of(&set.name).unwrap_or(0);
                    let r = Resolved::new(&studio.settings_edit).with_set(m, Some(&set.name));
                    let dir = r.lora_dir(m);
                    let count = dir.as_ref().map(|d| artlab_pipeline::image_studio::loras_in(d).len()).unwrap_or(0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("LoRAs").font(theme::semibold(13.5)).color(*TEXT));
                        let whose = if set.lora_dir.is_some() || set.name == DEFAULT { "this set's folder" } else { "as the model's (Default's)" };
                        ui.label(RichText::new(whose).size(12.0).color(*TEXT3));
                    });
                    match &dir {
                        Some(d) => ui.label(RichText::new(format!("{} · {count} file{}", tilde(d), if count == 1 { "" } else { "s" })).size(12.0).color(*TEXT2)),
                        None => ui.label(RichText::new("No LoRA folder yet").size(12.0).color(*TEXT3)),
                    };
                    let mut own = studio.settings_edit.model_sets.get(m).sets[i].lora_dir.clone();
                    super::path_row(ui, &format!("lora-{}-{}", m.key(), set.name), &mut own, "the model's (Default's) folder", Some(Pick::LoraDir { model: m, set: set.name.clone() }), acts);
                    studio.settings_edit.model_sets.get_mut(m).sets[i].lora_dir = own;
                    if m == SetModel::H3 && set.name != DEFAULT && set.files.contains_key("fl2va") {
                        ui.label(
                            RichText::new("LoRAs made for full MiniMax H3 may not fit a finetune's layers. After a run, the version's log says how many of a LoRA's parts were used.")
                                .size(11.5)
                                .color(*WARN),
                        );
                    }
                });
            });
        }
        if !ex.is_empty() {
            ui.allocate_ui_with_layout(vec2(half, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                card(ui, |ui| {
                    ui.label(RichText::new(if m == SetModel::Helper { "artlab's download" } else { "Extras for every set" }).font(theme::semibold(13.5)).color(*TEXT));
                    for w in ex {
                        let Some(c) = studio.status.iter().find(|c| c.id == w.id).cloned() else { continue };
                        ui.horizontal(|ui| {
                            let (glyph, col) = if c.ready { ("✓", *OK) } else if c.optional { ("○", *TEXT3) } else { ("✗", *BAD) };
                            ui.label(RichText::new(glyph).color(col));
                            ui.label(RichText::new(short_label(c.label)).size(12.5).color(*TEXT)).on_hover_text(format!("{}\nLicence: {}", c.label, c.licence));
                            ui.label(RichText::new(size_text(c.bytes)).size(12.0).color(*TEXT3));
                            if !c.ready {
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| install_control(ui, studio, &c, acts));
                            }
                        });
                    }
                });
            });
        }
    });
}

/// A catalogue label up to its first bracket or semicolon: "MiniMax H3 Turbo LoRA".
fn short_label(label: &str) -> &str {
    let cut = label.find(['(', ';', ':']).unwrap_or(label.len());
    label[..cut].trim_end_matches([' ', ',', '·'])
}

fn engine_line(ui: &mut egui::Ui, studio: &mut Studio, m: SetModel, acts: &mut Vec<Act>) {
    let r = Resolved::new(&studio.settings_edit);
    let (name, path, id) = match m {
        SetModel::QwenImage => ("sd-server (stable-diffusion.cpp)", r.sd_server.clone(), catalog::SD_VULKAN.id),
        SetModel::H3 => ("sd-cli (stable-diffusion.cpp)", r.sd_cli.clone(), catalog::SD_VULKAN.id),
        SetModel::AceMusic => ("audiocpp_cli (audio.cpp)", r.audiocpp.clone(), catalog::AUDIOCPP.id),
        SetModel::Helper => ("llama-server (llama.cpp)", r.llama_server.clone(), catalog::LLAMA_VULKAN.id),
    };
    let ok = path.is_file();
    let route = studio.status.iter().find(|c| c.id == id).map(|c| c.route.clone()).unwrap_or_default();
    ui.painter().hline(ui.max_rect().x_range(), ui.cursor().top(), Stroke::new(1.0, *theme::HAIR));
    ui.add_space(8.0);
    // The link first, so a long path is what gives way.
    ui.allocate_ui_with_layout(vec2(ui.available_width(), 20.0), egui::Layout::right_to_left(egui::Align::Center), |ui| {
        if theme::link(ui, "", "Change in Engines", true).clicked() {
            acts.push(Act::Page(Page::Engines));
        }
        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
            ui.label(RichText::new(icon::CPU).size(15.0).color(*TEXT2));
            ui.label(RichText::new("Runs on").size(12.5).color(*TEXT2));
            ui.label(RichText::new(name).size(12.5).color(if ok { *TEXT } else { *BAD })).on_hover_text(route);
            ui.add(egui::Label::new(RichText::new(tilde(&path)).size(12.0).color(*TEXT3)).truncate());
        });
    });
    if m == SetModel::AceMusic {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Music by").size(12.0).color(*TEXT2));
            ui.hyperlink_to(accent_text(artlab_engines::audiocpp::ATTRIBUTION).size(12.0), artlab_engines::audiocpp::ATTRIBUTION_URL);
        });
    }
}
