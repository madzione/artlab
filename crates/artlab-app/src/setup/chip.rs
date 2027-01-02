//! The model chip on every tool panel (docs/setup-and-models.md#model-sets): which set of the studio's model draws, and a menu to pick
//! another. Picking changes the set for the whole studio (Image's also for 3D › Picture edits) and is remembered at once.

use artlab_core::model_sets::Source;
use artlab_core::settings::{FastWay, ModelSet, Recipe, SetModel};
use artlab_engines::catalog::{HYPERFLOW_H3, QWEN_TURBO};
use bevy_egui::egui;
use egui::{RichText, Stroke, vec2};

use crate::state::Studio;
use crate::theme::{self, ACCENT, CARD, LINE, TEXT, TEXT2, TEXT3, icon};

impl Studio {
    /// The set in use for `m`'s studio.
    pub(crate) fn set_in_use(&self, m: SetModel) -> &ModelSet {
        self.model_sets.get(m).pick(None).0
    }

    /// The whole recipe of the set in use (its own values over Default's over the engine's).
    pub(crate) fn recipe(&self, m: SetModel) -> Recipe {
        let sets = self.model_sets.get(m);
        sets.recipe(m, sets.pick(None).0)
    }

    /// Standard's steps in the set in use (`fallback` when nothing says).
    pub(crate) fn standard_steps(&self, m: SetModel, fallback: u32) -> u32 {
        self.recipe(m).standard.run_steps().unwrap_or(fallback)
    }

    /// Whether Fast can run with the set in use, and if not, why. `references`: H3's Fast Ref2VA transformer is the one
    /// that counts (HyperFlow's, docs/video-studio.md#fast-is-hyperflow-h3-flash).
    pub(crate) fn fast_ready(&self, m: SetModel, references: bool) -> Result<(), String> {
        match self.recipe(m).fast.way {
            Some(FastWay::BuiltIn) => Ok(()),
            Some(FastWay::Lora { file, .. }) => {
                if file.is_file() {
                    Ok(())
                } else {
                    Err(format!("The set's Fast LoRA isn't there: {}", file.display()))
                }
            }
            Some(FastWay::Turbo) | None => {
                let ok = match m {
                    SetModel::QwenImage => self.ready(QWEN_TURBO.id),
                    SetModel::H3 => {
                        let sets = self.model_sets.get(m);
                        match sets.source(self.set_in_use(m), if references { "flash_ref2va" } else { "flash_fl2va" }) {
                            Source::File(p) => p.is_file(),
                            _ => self.ready(HYPERFLOW_H3.id),
                        }
                    }
                    _ => true,
                };
                if ok {
                    Ok(())
                } else {
                    Err(match m {
                        SetModel::QwenImage => "Needs Qwen-Image 2.1 Turbo, an optional download: install it in Setup › Image".into(),
                        _ => "Needs HyperFlow H3 Flash, an optional download: install it in Setup › Video".into(),
                    })
                }
            }
        }
    }

    /// What Fast means in the set in use, for a hint: "Turbo, 8 steps", "HyperFlow, 6 steps", "built in, 6 steps",
    /// "the set's LoRA, 8 steps".
    pub(crate) fn fast_words(&self, m: SetModel) -> String {
        let r = self.recipe(m);
        let n = r.fast.draw.run_steps().unwrap_or(8);
        match r.fast.way {
            Some(FastWay::BuiltIn) => format!("built in, {n} steps"),
            Some(FastWay::Lora { .. }) => format!("the set's LoRA, {n} steps"),
            _ => format!("{}, {n} steps", m.turbo_name()),
        }
    }
}

/// What a chip's menu says about the studios a pick changes.
fn note(m: SetModel) -> &'static str {
    match m {
        SetModel::QwenImage => "Picking a set here changes it for every Image tool and the 3D picture edits too.",
        SetModel::H3 => "Picking a set here changes it for every Video tool.",
        SetModel::AceMusic => "Picking a set here changes it for Music › Generate.",
        SetModel::Helper => "Picking a set here changes it everywhere the prompt helper writes.",
    }
}

/// The chip: "Qwen-Image 2.1 · <set> ▾", full width, at the top of a tool's form.
pub(crate) fn chip(ui: &mut egui::Ui, studio: &mut Studio, m: SetModel) {
    let sets = studio.model_sets.get(m).clone();
    let in_use = sets.pick(None).0.name.clone();
    let own = sets.sets.len() > 1;
    let text = format!("{}  {}", icon::CUBE_TRANSPARENT, m.label());
    let b = egui::Button::new(RichText::new(format!("{text}  ·  {in_use}  {}", icon::CARET_DOWN)).size(12.5).color(if own {
        *TEXT
    } else {
        *TEXT2
    }))
    .fill(*CARD)
    .stroke(Stroke::new(1.0, if in_use != artlab_core::model_sets::DEFAULT { *theme::ACCENT_MID } else { *LINE }))
    .corner_radius(9)
    .min_size(vec2(ui.available_width(), 30.0));
    let r = ui.add(b).on_hover_text(format!("The {} set this studio draws with. Click to pick another.", m.label()));
    let mut picked = None;
    let mut manage = false;
    egui::Popup::menu(&r).width(r.rect.width().max(300.0)).show(|ui| {
        ui.label(
            RichText::new(format!("{} · FOR ALL {} TOOLS", m.label().to_uppercase(), m.studio().to_uppercase()))
                .font(theme::medium(10.5))
                .color(*TEXT3),
        );
        ui.add_space(2.0);
        for set in &sets.sets {
            let on = set.name == in_use;
            let rec = sets.recipe(m, set);
            let line = if m == SetModel::Helper {
                rec.helper.summary()
            } else if m.has_fast() {
                rec.fast_summary(m)
            } else if m.has_recipe() {
                format!("{} steps", rec.standard.run_steps().unwrap_or(0))
            } else {
                match set.own_files() {
                    0 => "artlab's files".into(),
                    n => format!("{n} file{} of your own", if n == 1 { "" } else { "s" }),
                }
            };
            let resp = ui.add(
                egui::Button::selectable(on, egui::text::LayoutJob::simple_singleline(String::new(), egui::FontId::default(), *TEXT))
                    .min_size(vec2(ui.available_width(), 40.0)),
            );
            let p = ui.painter();
            let x = resp.rect.left() + 10.0;
            p.text(
                egui::pos2(x, resp.rect.top() + 13.0),
                egui::Align2::LEFT_CENTER,
                &set.name,
                theme::medium(13.0),
                if on { *ACCENT } else { *TEXT },
            );
            p.text(egui::pos2(x, resp.rect.top() + 29.0), egui::Align2::LEFT_CENTER, line, egui::FontId::proportional(11.5), *TEXT3);
            if on {
                p.text(
                    resp.rect.right_center() - vec2(10.0, 0.0),
                    egui::Align2::RIGHT_CENTER,
                    icon::CHECK,
                    egui::FontId::proportional(14.0),
                    *ACCENT,
                );
            }
            if resp.clicked() && !on {
                picked = Some(set.name.clone());
            }
        }
        ui.add_space(2.0);
        ui.label(RichText::new(note(m)).size(11.0).color(*TEXT3));
        ui.separator();
        if ui.button(format!("{}  Manage sets in Setup…", icon::GEAR_SIX)).clicked() {
            manage = true;
        }
    });
    if let Some(name) = picked {
        use_set(studio, m, &name);
    }
    if manage {
        super::open_at(studio, super::Page::Model(m));
    }
}

/// Make `name` the set in use for `m` and save it.
pub(crate) fn use_set(studio: &mut Studio, m: SetModel, name: &str) {
    let mut s = studio.runner.settings();
    let sets = s.model_sets.get_mut(m);
    if sets.get(name).is_none() || sets.in_use == name {
        return;
    }
    sets.in_use = name.to_string();
    match studio.runner.save_settings(s.clone()) {
        Ok(()) => {
            studio.settings_edit = s;
            crate::state::sets_changed(studio);
            studio.refresh_status();
            studio.toast(format!("{} now draws with {name}", m.studio()), false);
        }
        Err(e) => studio.toast(format!("Couldn't save the set: {e:#}"), true),
    }
}

/// New version, More like this, Use these settings: draw again with the set a version was made with, when it is
/// still there with its files (old versions name none: the set stays).
pub(crate) fn restore_set(studio: &mut Studio, m: SetModel, name: Option<&str>) {
    let Some(name) = name else { return };
    if studio.model_sets.get(m).get(name).is_none() {
        studio.toast(format!("It was made with the set {name}, which isn't there any more: {} stays", studio.set_in_use(m).name), false);
        return;
    }
    if studio.set_in_use(m).name != name {
        // Going over to a set that can't draw would only stop the next run.
        if studio.set_ready(m) && !super::set_has_files(studio, m, name) {
            studio.toast(format!("It was made with the set {name}, whose files aren't there: {} stays", studio.set_in_use(m).name), false);
            return;
        }
        use_set(studio, m, name);
    }
}
