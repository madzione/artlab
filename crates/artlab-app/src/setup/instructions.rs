//! Setup › Instructions (docs/prompt-helper.md#your-own-instructions): what the prompt helper is told for each task. artlab's own
//! instruction is shown as it is; the person's own sit beside it, each with a name, its text and, if they like, LoRA files that make
//! Automatic pick it. Which one runs is picked here or beside Improve wording in the studios.

use artlab_core::settings::SetModel;
use artlab_core::wording::{Choice, WordingTask, lora_name};
use artlab_engines::catalog::Resolved;
use bevy_egui::egui;
use egui::{Margin, RichText, Sense, Stroke, vec2};

use super::{Act, card, heading};
use crate::state::Studio;
use crate::theme::{self, ACCENT, BAD, CARD, LINE, TEXT, TEXT2, TEXT3, icon};

pub(super) const HINT: &str = "What the prompt helper is told for each task. artlab's own is shown as it is; write your own beside it, \
or start from artlab's and change what you need (a LoRA that wants tags, another language, a shorter prompt). Which one \
runs is picked here or beside Improve wording in each studio.";

/// artlab's instruction for `task`, read once per saved state (pictures read Qwen's rewriter file).
fn builtin(studio: &mut Studio, task: WordingTask) -> Result<String, String> {
    if let Some(t) = studio.setup.builtin.get(&task) {
        return t.clone();
    }
    let r = Resolved::new(&studio.settings_edit);
    let t = artlab_pipeline::words::builtin(&r, task).map_err(|e| format!("{e:#}"));
    studio.setup.builtin.insert(task, t.clone());
    t
}

/// The LoRA files an instruction for `task` can be linked to: those in the model's LoRA folder.
fn loras_found(studio: &Studio, task: WordingTask) -> Vec<String> {
    let m = match task {
        WordingTask::Image | WordingTask::ImageEdit => SetModel::QwenImage,
        WordingTask::Video | WordingTask::VideoEdit => SetModel::H3,
        _ => return Vec::new(),
    };
    let r = Resolved::new(&studio.settings_edit);
    r.lora_dir(m).map(|d| artlab_pipeline::image_studio::loras_in(&d).iter().map(|l| lora_name(l)).collect()).unwrap_or_default()
}

pub(super) fn page(ui: &mut egui::Ui, studio: &mut Studio, acts: &mut Vec<Act>) {
    let _ = acts;
    let task = studio.setup.wording_task;

    // One tab per task.
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
        for t in WordingTask::ALL {
            let n = studio.settings_edit.helper_instructions.of(t).count();
            let on = t == task;
            let text = if n > 0 { format!("{}  {n}", t.label()) } else { t.label().to_string() };
            let b = egui::Button::new(RichText::new(text).size(12.5).color(if on { *ACCENT } else { *TEXT2 }))
                .fill(if on { *theme::PICKED } else { *CARD })
                .stroke(Stroke::new(1.0, if on { *ACCENT } else { *LINE }))
                .corner_radius(99)
                .min_size(vec2(0.0, 28.0));
            if ui.add(b).on_hover_text(t.where_used()).clicked() && !on {
                studio.setup.wording_task = t;
                studio.setup.wording_open = None;
                studio.setup.wording_rename = None;
            }
        }
    });
    ui.add_space(6.0);

    // Where it runs, and which one does.
    let ins = studio.settings_edit.helper_instructions.clone();
    let mine: Vec<_> = ins.of(task).cloned().collect();
    ui.horizontal(|ui| {
        ui.label(RichText::new(icon::MAP_PIN).size(14.0).color(*TEXT3));
        ui.label(RichText::new(task.where_used()).size(12.5).color(*TEXT2));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let choice = ins.choice(task);
            let shown = match &choice {
                Choice::Auto => "Automatic".to_string(),
                Choice::Artlab => "artlab's".to_string(),
                Choice::Mine(n) => n.clone(),
            };
            let mut picked = None;
            egui::ComboBox::from_id_salt(("wording-use", task.key())).selected_text(shown).width(200.0).show_ui(ui, |ui| {
                let auto = if task.has_loras() { "Automatic (a LoRA's own, else artlab's)" } else { "Automatic (artlab's)" };
                if ui.selectable_label(choice == Choice::Auto, auto).clicked() {
                    picked = Some(Choice::Auto);
                }
                if ui.selectable_label(choice == Choice::Artlab, "artlab's").clicked() {
                    picked = Some(Choice::Artlab);
                }
                for i in &mine {
                    let c = Choice::Mine(i.name.clone());
                    if ui.selectable_label(choice == c, &i.name).clicked() {
                        picked = Some(c);
                    }
                }
            });
            if let Some(c) = picked {
                studio.settings_edit.helper_instructions.set_choice(task, c);
            }
            ui.label(RichText::new("Runs").size(12.5).color(*TEXT2));
        });
    });
    ui.add_space(6.0);

    // The list on the left, the open one on the right.
    let open = studio.setup.wording_open.clone().filter(|n| ins.find(task, n).is_some());
    let list_w = 230.0;
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 14.0;
        ui.allocate_ui_with_layout(vec2(list_w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
            ui.spacing_mut().item_spacing.y = 6.0;
            let in_use = ins.pick(task, &[]).name();
            let mut row = |ui: &mut egui::Ui, name: Option<&str>, line: String| {
                let on = open.as_deref() == name;
                let (rect, resp) = ui.allocate_exact_size(vec2(list_w, 54.0), Sense::click());
                ui.painter().rect_filled(rect, 10, if on { *theme::PICKED } else { *CARD });
                ui.painter().rect_stroke(
                    rect,
                    10,
                    Stroke::new(if on { 1.5 } else { 1.0 }, if on { *ACCENT } else { *LINE }),
                    egui::StrokeKind::Inside,
                );
                let x = rect.left() + 12.0;
                let title = name.unwrap_or("artlab's");
                ui.painter().text(
                    egui::pos2(x, rect.top() + 17.0),
                    egui::Align2::LEFT_CENTER,
                    super::models::clip(title, list_w - 70.0, 7.0),
                    theme::semibold(13.5),
                    *TEXT,
                );
                ui.painter().text(
                    egui::pos2(x, rect.top() + 37.0),
                    egui::Align2::LEFT_CENTER,
                    super::models::clip(&line, list_w - 24.0, 6.0),
                    egui::FontId::proportional(11.5),
                    *TEXT3,
                );
                if title == in_use {
                    let badge = egui::Rect::from_min_size(egui::pos2(rect.right() - 54.0, rect.top() + 8.0), vec2(44.0, 17.0));
                    ui.painter().rect_stroke(badge, 6, Stroke::new(1.0, *theme::ACCENT_DIM), egui::StrokeKind::Inside);
                    ui.painter().text(badge.center(), egui::Align2::CENTER_CENTER, "Runs", egui::FontId::proportional(10.5), *ACCENT);
                }
                if resp.clicked() {
                    studio.setup.wording_open = name.map(String::from);
                    studio.setup.wording_rename = None;
                }
            };
            row(ui, None, "built in · read only".into());
            for i in &mine {
                let line = if i.loras.is_empty() {
                    format!("{} words", i.text.split_whitespace().count())
                } else {
                    format!("for {}", i.loras.join(", "))
                };
                row(ui, Some(&i.name), line);
            }
            ui.add_space(4.0);
            let from = builtin(studio, task).ok();
            if theme::button(ui, icon::COPY, "New from artlab's", from.is_some())
                .on_hover_text("A copy of artlab's instruction to change")
                .on_disabled_hover_text("artlab's instruction for pictures is part of the prompt helper's download: install it first")
                .clicked()
            {
                new_one(studio, task, "Mine", from.unwrap_or_default());
            }
            if theme::button(ui, icon::PLUS, "New, empty", true).clicked() {
                new_one(studio, task, "Mine", String::new());
            }
        });
        ui.allocate_ui_with_layout(vec2(ui.available_width(), 0.0), egui::Layout::top_down(egui::Align::Min), |ui| match open {
            None => artlabs(ui, studio, task),
            Some(name) => own(ui, studio, task, &name),
        });
    });
}

fn new_one(studio: &mut Studio, task: WordingTask, name: &str, text: String) {
    let w = &mut studio.settings_edit.helper_instructions;
    let i = w.add(task, name, text);
    let name = w.mine[i].name.clone();
    studio.setup.wording_open = Some(name.clone());
    studio.setup.wording_rename = Some((name.clone(), name));
}

/// artlab's instruction, read only.
fn artlabs(ui: &mut egui::Ui, studio: &mut Studio, task: WordingTask) {
    card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("artlab's").font(theme::semibold(15.0)).color(*TEXT));
            ui.label(RichText::new("built in · read only").size(12.0).color(*TEXT3));
        });
        let note = match task {
            WordingTask::Image | WordingTask::ImageEdit => {
                "Qwen's own rewriter instruction with artlab's additions at the end. It asks for a JSON answer; yours may answer with the prompt alone."
            }
            WordingTask::Lyrics => {
                "Write lyrics, Shorten and Extend share it; the length, the language and your lines are told to the helper beside it."
            }
            WordingTask::Video => {
                "Generate, References and Extend share it; the length, the spoken lines, the sound and the clip so far are told beside it."
            }
            WordingTask::VideoEdit => "The clip's frames and what should change are told beside it.",
            WordingTask::Change => "The helper is told beside it what kind of prompt it is, what should change, and the prompt.",
            WordingTask::ChangeSeen => {
                "The result (a picture, a clip's frames and what is said in it, or what a listener wrote down about a song), what you say about it and the prompt are given beside it. Yours may answer with the prompt alone."
            }
            WordingTask::Music => "The length, vocals or not and the lyrics so far are told beside it.",
            WordingTask::Blend => "The artist style, the song's words, its length and whether it is sung are told beside it.",
            WordingTask::Cover => {
                "The title, the artist, the artist style and the songs are told beside it. The lettering is added afterwards, by artlab."
            }
            WordingTask::TrackList => "The record, its songs, the number of new ones and the form of the answer are told beside it.",
            WordingTask::Describe => "The picture is given beside it.",
            WordingTask::DescribeVideo => "The clip's frames, its sound, its length and what is said in it are given beside it.",
        };
        ui.label(RichText::new(note).size(12.0).color(*TEXT2));
        ui.add_space(4.0);
        match builtin(studio, task) {
            Ok(mut text) => {
                ui.label(RichText::new(format!("{} words", text.split_whitespace().count())).size(11.5).color(*TEXT3));
                egui::ScrollArea::vertical().id_salt(("artlab-wording", task.key())).max_height(460.0).min_scrolled_height(460.0).show(
                    ui,
                    |ui| {
                        ui.add(
                            egui::TextEdit::multiline(&mut text)
                                .id_salt(("artlab-wording-text", task.key()))
                                .font(egui::TextStyle::Monospace)
                                .desired_width(f32::INFINITY)
                                .interactive(false),
                        );
                    },
                );
            }
            Err(e) => {
                ui.label(RichText::new(e).size(12.5).color(*BAD));
            }
        }
    });
}

/// One of the person's: name, LoRAs, text.
fn own(ui: &mut egui::Ui, studio: &mut Studio, task: WordingTask, name: &str) {
    let Some(i) = studio.settings_edit.helper_instructions.index_of(task, name) else { return };
    card(ui, |ui| {
        ui.horizontal(|ui| {
            let renaming = studio.setup.wording_rename.as_ref().filter(|(n, _)| n == name).map(|(_, new)| new.clone());
            if let Some(mut new) = renaming {
                let r =
                    ui.add(egui::TextEdit::singleline(&mut new).id_salt("wording-rename").desired_width(280.0).font(theme::semibold(15.0)));
                if let Some(rn) = &mut studio.setup.wording_rename {
                    rn.1 = new.clone();
                }
                if !r.has_focus() && !r.lost_focus() {
                    r.request_focus();
                }
                if r.lost_focus() || theme::accent_button(ui, icon::CHECK, "Done", true).clicked() {
                    match studio.settings_edit.helper_instructions.rename(i, &new) {
                        Ok(()) => {
                            studio.setup.wording_open = Some(new.trim().to_string());
                            studio.setup.wording_rename = None;
                        }
                        Err(_) if new.trim() == name => studio.setup.wording_rename = None,
                        Err(e) => studio.toast(e, true),
                    }
                }
            } else {
                ui.label(RichText::new(name).font(theme::semibold(15.0)).color(*TEXT));
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add(egui::Button::new(RichText::new("Delete").size(12.5).color(*BAD))).clicked() {
                    studio.settings_edit.helper_instructions.delete(i);
                    studio.setup.wording_open = None;
                    studio.setup.wording_rename = None;
                    return;
                }
                if theme::button(ui, icon::COPY, "Duplicate", true).clicked() {
                    let text = studio.settings_edit.helper_instructions.mine[i].text.clone();
                    new_one(studio, task, name, text);
                    return;
                }
                if theme::button(ui, icon::PENCIL_SIMPLE, "Rename", true).clicked() {
                    studio.setup.wording_rename = Some((name.to_string(), name.to_string()));
                }
            });
        });
        let Some(i) = studio.settings_edit.helper_instructions.index_of(task, name) else { return };

        if task.has_loras() {
            ui.add_space(4.0);
            loras_row(ui, studio, task, i);
        }

        ui.add_space(6.0);
        let text = &mut studio.settings_edit.helper_instructions.mine[i].text;
        ui.horizontal(|ui| {
            ui.label(RichText::new("The instruction").size(12.5).color(*TEXT2));
            ui.label(RichText::new(format!("{} words", text.split_whitespace().count())).size(11.5).color(*TEXT3));
        });
        egui::ScrollArea::vertical().id_salt(("own-wording", task.key(), i)).max_height(440.0).min_scrolled_height(380.0).show(ui, |ui| {
            ui.add(
                egui::TextEdit::multiline(text)
                    .id_salt(("own-wording-text", task.key(), i))
                    .font(egui::TextStyle::Monospace)
                    .desired_rows(18)
                    .desired_width(f32::INFINITY)
                    .hint_text("What the helper should do, how it should answer, and what to keep. Answer with the prompt alone, or for pictures with Qwen's JSON."),
            );
        });
        let empty = studio.settings_edit.helper_instructions.mine[i].text.trim().is_empty();
        ui.label(
            RichText::new(if empty {
                "Empty: artlab's runs in its place until you write something."
            } else {
                "Saved when you click outside the text. The helper still gets the brief from the form beside it."
            })
            .size(11.5)
            .color(if empty { *theme::WARN } else { *TEXT3 }),
        );
    });
}

/// The LoRA files the instruction is linked to (optional), and a menu to add one.
fn loras_row(ui: &mut egui::Ui, studio: &mut Studio, task: WordingTask, i: usize) {
    let linked = studio.settings_edit.helper_instructions.mine[i].loras.clone();
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("For LoRAs").size(12.5).color(*TEXT2)).on_hover_text(
            "Optional. When one of these LoRAs is on and the wording menu says Automatic, Improve wording uses this instruction.",
        );
        let mut gone = None;
        for (k, l) in linked.iter().enumerate() {
            egui::Frame::new().fill(*CARD).stroke(Stroke::new(1.0, *LINE)).corner_radius(99).inner_margin(Margin::symmetric(9, 2)).show(
                ui,
                |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(l).size(12.0).color(*TEXT));
                        if ui.add(egui::Button::new(RichText::new(icon::X).size(11.0).color(*TEXT3)).frame(false)).clicked() {
                            gone = Some(k);
                        }
                    });
                },
            );
        }
        if let Some(k) = gone {
            studio.settings_edit.helper_instructions.mine[i].loras.remove(k);
        }
        let found: Vec<String> =
            loras_found(studio, task).into_iter().filter(|f| !linked.iter().any(|l| l.eq_ignore_ascii_case(f))).collect();
        let r = theme::link(ui, icon::PLUS, "Link a LoRA", true);
        let mut add = None;
        egui::Popup::menu(&r).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).width(300.0).show(|ui| {
            if found.is_empty() {
                ui.label(RichText::new("No LoRA files in the model's LoRA folder. Type a file name:").size(12.0).color(*TEXT3));
            } else {
                egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
                    for f in &found {
                        if ui.selectable_label(false, f).clicked() {
                            add = Some(f.clone());
                        }
                    }
                });
                ui.separator();
                ui.label(RichText::new("Or type a file name:").size(12.0).color(*TEXT3));
            }
            let te =
                ui.add(egui::TextEdit::singleline(&mut studio.setup.wording_lora).id_salt("wording-lora").hint_text("style.safetensors"));
            if te.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) && !studio.setup.wording_lora.trim().is_empty() {
                add = Some(lora_name(&studio.setup.wording_lora));
            }
            if add.is_some() {
                ui.close();
            }
        });
        if linked.is_empty() {
            ui.label(RichText::new("none: picked by hand only").size(11.5).color(*TEXT3));
        }
        if let Some(f) = add {
            studio.setup.wording_lora.clear();
            studio.settings_edit.helper_instructions.mine[i].loras.push(f);
        }
    });
}

/// A heading for the Prompt helper page: how many instructions of the person's there are, and a way there.
pub(super) fn on_helper_page(ui: &mut egui::Ui, studio: &Studio, acts: &mut Vec<Act>) {
    heading(ui, "Instructions");
    let n = studio.settings_edit.helper_instructions.mine.len();
    ui.horizontal(|ui| {
        let line = match n {
            0 => "artlab's for every task. Write your own for a LoRA that wants other wording, another language, a shorter prompt."
                .to_string(),
            n => format!("{n} of your own. Which one runs is picked beside Improve wording."),
        };
        ui.label(RichText::new(line).size(12.5).color(*TEXT2));
        if theme::link(ui, icon::NOTE_PENCIL, "Open Instructions", true).clicked() {
            acts.push(Act::Page(super::Page::Instructions));
        }
    });
}
