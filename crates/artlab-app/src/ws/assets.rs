//! The 3D side's Versions tab (docs/studio-ui.md): every step's versions; a click uses one. The Gallery beside it is
//! shared with the Image studio (`crate::gallery`).

use artlab_core::plan::Step;
use bevy_egui::egui;
use egui::RichText;

use crate::state::Studio;
use crate::theme::{self, TEXT2, TEXT3, WARN, icon};
use crate::ui::truncate;
use crate::viewer::ViewerState;

pub fn versions(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState) {
    let Some(a) = studio.selected_asset().cloned() else {
        ui.label(theme::weak("Pick an asset."));
        return;
    };
    let lib = studio.runner.library();
    ui.horizontal(|ui| {
        ui.label(theme::bold(truncate(&a.name, 28), 14.0));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let busy = studio.active_task(&a.id).is_some();
            if ui
                .add_enabled(!busy, egui::Button::new(RichText::new(icon::TRASH).color(*TEXT3)).frame(false))
                .on_hover_text("Move the whole asset to the trash…")
                .clicked()
            {
                crate::ui::ask_delete(studio, &a, None);
            }
            if ui
                .add(egui::Button::new(RichText::new(icon::FOLDER_OPEN).color(*TEXT2)).frame(false))
                .on_hover_text("Open the asset's folder")
                .clicked()
            {
                crate::ui::open_path(&lib.dir(&a.id));
            }
        });
    });
    ui.label(theme::weak(format!("{} · made {}", a.want.label(), a.created.format("%Y-%m-%d %H:%M"))));
    if !a.prompt.is_empty() {
        egui::CollapsingHeader::new(RichText::new("Prompt sent").size(12.0).color(*TEXT2)).id_salt("prompt").show(ui, |ui| {
            ui.label(RichText::new(&a.prompt).size(11.5).color(*TEXT2));
            ui.label(theme::weak(format!("Seed {}", a.seed)));
        });
    }
    ui.add_space(4.0);
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        for step in Step::ALL {
            let Some(rec) = a.step(step).cloned().filter(|r| !r.versions.is_empty()) else { continue };
            let (glyph, colour) = crate::ui::step_state(studio, &a, step);
            ui.horizontal(|ui| {
                ui.label(RichText::new(glyph).color(colour));
                ui.label(RichText::new(step.label()).font(theme::medium(13.0)));
                if let Some(secs) = rec.seconds {
                    ui.label(theme::weak(crate::ui::duration(secs)));
                }
            });
            if let Some(st) = studio.stale(&a, step) {
                ui.label(RichText::new(crate::ui::stale_text(&a, step, st)).size(11.0).color(*WARN));
            }
            let busy = studio.active_task(&a.id).is_some();
            ui.horizontal_wrapped(|ui| {
                for (i, v) in rec.versions.iter().enumerate() {
                    let used = rec.current == Some(i);
                    let n = rec.number(i);
                    let label = if used { format!("v{n} {}", icon::STAR) } else { format!("v{n}") };
                    let p = lib.abs(&a, v);
                    let r = theme::chip(ui, &label, used).on_hover_text(if used {
                        "In use: later steps build on it. Right-click: move to the trash".to_string()
                    } else {
                        format!("Use v{n} ({}). Right-click: move to the trash", v.display())
                    });
                    let mut delete = false;
                    r.context_menu(|ui| {
                        if ui.button(format!("{}  Open", icon::ARROW_SQUARE_OUT)).clicked() {
                            crate::ui::open_path(&p);
                            ui.close();
                        }
                        if ui.add_enabled(!busy, egui::Button::new(format!("{}  Move v{n} to the trash…", icon::TRASH))).clicked() {
                            delete = true;
                            ui.close();
                        }
                    });
                    if delete {
                        crate::ui::ask_delete(studio, &a, Some((step, i)));
                    }
                    if r.clicked() && !used {
                        let mut x = a.clone();
                        match lib.use_version(&mut x, step, i) {
                            Ok(()) => {
                                if step.is_model() {
                                    viewer.show(Some(p.clone()));
                                }
                            }
                            Err(e) => studio.toast(format!("{e:#}"), true),
                        }
                        studio.refresh_assets();
                    }
                    if r.double_clicked() {
                        crate::ui::open_path(&p);
                    }
                }
            });
            ui.add_space(6.0);
        }
        ui.label(theme::weak("Older versions are kept. Right-click a version to move it to the trash; restore it from there."));
    });
}
