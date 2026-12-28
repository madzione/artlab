//! The Image studio's Versions tab (docs/image-studio.md): the versions of the picture on the canvas, with what
//! they were made from. The Gallery beside it is shared with 3D (`crate::gallery`).

use std::path::PathBuf;

use artlab_core::plan::Step;
use bevy_egui::egui;
use egui::{RichText, Sense, Stroke, vec2};

use super::{show_picture, task_for};
use crate::state::Studio;
use crate::theme::{self, ACCENT, CARD, CARD_HI, LINE, TEXT, TEXT2, TEXT3, icon};
use crate::ui::{thumb, truncate};

/// The canvas picture's versions, newest first, with their tool, words and inputs.
pub(crate) fn versions(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let Some((a, pic)) = super::shown(studio) else {
        ui.label(theme::weak("Open a picture to see how it was made."));
        return;
    };
    let lib = studio.runner.library();
    let versions: Vec<(usize, PathBuf)> =
        a.step(Step::Picture).map(|s| s.versions.iter().enumerate().map(|(i, v)| (i, lib.abs(&a, v))).collect()).unwrap_or_default();
    let current = a.step(Step::Picture).and_then(|s| s.current);
    let on = pic.map(|p| p.0);
    ui.label(theme::weak(format!(
        "{}  ·  {} version{}",
        truncate(&a.name, 30),
        versions.len(),
        if versions.len() == 1 { "" } else { "s" }
    )));
    ui.add_space(4.0);
    egui::ScrollArea::vertical().id_salt("pic-history").auto_shrink([false, false]).show(ui, |ui| {
        for (i, path) in versions.iter().rev() {
            let rec = studio.meta.record(path);
            let fill = if on == Some(*i) { *CARD_HI } else { *CARD };
            let resp = egui::Frame::new()
                .fill(fill)
                .corner_radius(10)
                .stroke(Stroke::new(1.0, if on == Some(*i) { *ACCENT } else { *LINE }))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        let (tr, _) = ui.allocate_exact_size(vec2(56.0, 56.0), Sense::hover());
                        if let Some(t) = thumb(ctx, &mut studio.textures, path, 160) {
                            crate::ui::picture_in(ui, &t, tr, false);
                        }
                        ui.vertical(|ui| {
                            ui.set_max_width(ui.available_width());
                            let num = a.step(Step::Picture).map_or(i + 1, |s| s.number(*i));
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(format!("v{num}")).font(theme::semibold(13.0)).color(*TEXT));
                                if current == Some(*i) {
                                    ui.label(RichText::new(icon::STAR).size(11.0).color(*ACCENT)).on_hover_text("In use");
                                }
                            });
                            if let Some(r) = &rec {
                                ui.add(egui::Label::new(theme::weak(super::canvas::summary(&r.settings))).wrap());
                            }
                            if let Some(r) = &rec {
                                let words = r.settings["typed"].as_str().or(r.settings["prompt"].as_str()).unwrap_or("");
                                ui.add(egui::Label::new(RichText::new(truncate(words, 90)).size(11.5).color(*TEXT2)).wrap());
                                let from: Vec<String> = r.inputs.iter().map(|inp| made_from(studio, &inp.path)).collect();
                                if !from.is_empty() {
                                    ui.add(
                                        egui::Label::new(RichText::new(format!("from {}", from.join(", "))).size(11.0).color(*TEXT3))
                                            .wrap(),
                                    );
                                }
                            }
                        });
                    });
                })
                .response;
            let r = ui.interact(resp.rect, ui.id().with(("hist", i)), Sense::click());
            if r.clicked() {
                show_picture(studio, &a.id, Some(*i));
            }
            version_menu(studio, &a, *i, path, &r);
            ui.add_space(6.0);
        }
    });
}

/// An input's name: the asset it belongs to (and its version), else the file name.
fn made_from(studio: &Studio, path: &std::path::Path) -> String {
    let lib = studio.runner.library();
    for a in &studio.assets {
        let dir = lib.abs(a, std::path::Path::new(""));
        if path.starts_with(&dir) {
            return truncate(&a.name, 24);
        }
    }
    path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
}

/// A version's right-click menu (Versions tab cards, the Versions strip): open it, make a video from it, or move it to
/// the trash.
pub(crate) fn version_menu(studio: &mut Studio, a: &artlab_core::Asset, i: usize, path: &std::path::Path, r: &egui::Response) {
    let busy = task_for(studio, &a.id).is_some();
    let n = a.step(Step::Picture).map_or(i + 1, |s| s.number(i));
    let mut delete = false;
    r.context_menu(|ui| {
        if ui.button(format!("{}  Open the file", icon::ARROW_SQUARE_OUT)).clicked() {
            crate::ui::open_path(path);
            ui.close();
        }
        if ui.button(format!("{}  Make video", icon::FILM_SLATE)).on_hover_text(crate::video_studio::MAKE_VIDEO).clicked() {
            crate::video_studio::make_video(studio, path.to_path_buf());
            ui.close();
        }
        crate::merge_split::version_menu_items(ui, studio, a, i, busy);
        let hint = if busy { "Busy: wait for its run to finish (or cancel it)" } else { "Restore it from the desktop trash" };
        if ui.add_enabled(!busy, egui::Button::new(format!("{}  Move v{n} to the trash…", icon::TRASH))).on_hover_text(hint).clicked() {
            delete = true;
            ui.close();
        }
    });
    if delete {
        crate::ui::ask_delete(studio, a, Some((Step::Picture, i)));
    }
}
