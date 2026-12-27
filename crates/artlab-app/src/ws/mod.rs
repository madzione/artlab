//! One module per workspace (docs/studio-ui.md): each draws its control panel, and either a canvas in
//! the middle (Create, Image, Views) or tools floating over the 3D viewer (the others).

pub mod assets;
mod create;
pub(crate) mod gameready;
pub(crate) mod image;
mod model;
mod paint;
mod rig;
mod views;

use artlab_core::Asset;
use artlab_core::plan::{Step, Want};
use artlab_pipeline::timings::Estimate;
use artlab_pipeline::{RunOptions, Subject, human_bytes};
use bevy_egui::egui;
use egui::{Align2, RichText, vec2};

use crate::state::{FilePurpose, Studio, Workspace};
use crate::theme::{self, ACCENT, TEXT, TEXT2, TEXT3, icon};
use crate::ui::count;
use crate::viewer::{Look, ViewerState};

pub fn panel(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context) {
    match studio.workspace {
        Workspace::Create => create::panel(ui, studio, viewer, ctx),
        Workspace::Image => image::panel(ui, studio, viewer, ctx),
        Workspace::Views => views::panel(ui, studio, viewer, ctx),
        Workspace::Model => model::panel(ui, studio, viewer, ctx),
        Workspace::GameReady => gameready::panel(ui, studio, viewer, ctx),
        Workspace::Paint => paint::panel(ui, studio, viewer, ctx),
        Workspace::Rig => rig::panel(ui, studio, viewer, ctx),
    }
}

pub fn canvas(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context, rect: egui::Rect) {
    match studio.workspace {
        Workspace::Create => create::canvas(ui, studio, viewer, ctx, rect),
        Workspace::Image => image::canvas(ui, studio, viewer, ctx, rect),
        Workspace::Views => views::canvas(ui, studio, viewer, ctx, rect),
        _ => {}
    }
}

/// Tools floating over the viewer: per-workspace ones at the top left and bottom, shared stats at the
/// top right and view tools on the right edge.
pub fn viewer_overlays(ctx: &egui::Context, studio: &mut Studio, viewer: &mut ViewerState, central: egui::Rect) {
    match studio.workspace {
        Workspace::Model => model::overlay(ctx, studio, viewer, central),
        Workspace::GameReady => gameready::overlay(ctx, studio, viewer, central),
        Workspace::Rig => rig::overlay(ctx, studio, viewer, central),
        Workspace::Paint => paint::overlay(ctx, studio, viewer, central),
        _ => {}
    }
    stats(ctx, viewer, central);
    view_tools(ctx, viewer, central);
    if studio.workspace == Workspace::Rig && viewer.info.as_ref().is_some_and(|i| !i.animations.is_empty()) {
        rig::playback(ctx, studio, viewer, central);
    } else {
        look_bar(ctx, studio, viewer, central);
    }
}

fn stats(ctx: &egui::Context, viewer: &ViewerState, central: egui::Rect) {
    let Some(info) = &viewer.info else { return };
    egui::Area::new("stats".into()).fixed_pos(central.right_top() + vec2(-24.0, 18.0)).pivot(Align2::RIGHT_TOP).interactable(false).show(
        ctx,
        |ui| {
            egui::Grid::new("stats-grid").num_columns(2).spacing([24.0, 5.0]).show(ui, |ui| {
                let mut row = |k: &str, v: String| {
                    ui.label(RichText::new(k).size(12.0).color(*TEXT3));
                    ui.label(RichText::new(v).size(12.0).color(*TEXT));
                    ui.end_row();
                };
                row("Triangles", count(info.triangles));
                if info.vertices > 0 {
                    row("Vertices", count(info.vertices));
                }
                row("Size", format!("{:.2} × {:.2} × {:.2}", info.size.x, info.size.y, info.size.z));
                row("File", human_bytes(info.bytes));
                if info.bones > 0 {
                    row("Bones", info.bones.to_string());
                }
                if !info.animations.is_empty() {
                    row("Moves", info.animations.len().to_string());
                }
            });
        },
    );
}

fn view_tools(ctx: &egui::Context, viewer: &mut ViewerState, central: egui::Rect) {
    if viewer.showing.is_none() {
        return;
    }
    egui::Area::new("view-tools".into()).fixed_pos(central.right_center() + vec2(-20.0, 0.0)).pivot(Align2::RIGHT_CENTER).show(ctx, |ui| {
        theme::float().inner_margin(egui::Margin::same(4)).corner_radius(18).show(ui, |ui| {
            ui.vertical(|ui| {
                if theme::icon_button(ui, icon::CROSSHAIR, false, "Point the camera at the whole model").clicked() {
                    viewer.frame = true;
                }
                if theme::icon_button(ui, icon::GRID_FOUR, !viewer.hide_grid, "Floor grid").clicked() {
                    viewer.hide_grid = !viewer.hide_grid;
                }
                if viewer.info.as_ref().is_some_and(|i| i.bones > 0)
                    && theme::icon_button(ui, icon::BONE, viewer.bones, "Show the skeleton over the model").clicked()
                {
                    viewer.bones = !viewer.bones;
                }
                if let Some(p) = viewer.showing.clone()
                    && theme::icon_button(ui, icon::FOLDER_OPEN, false, "Open the folder of the model on screen").clicked()
                {
                    crate::ui::open_path(p.parent().unwrap_or(&p));
                }
            });
        });
    });
    egui::Area::new("hint".into()).fixed_pos(central.left_bottom() + vec2(16.0, -22.0)).interactable(false).show(ctx, |ui| {
        ui.label(theme::weak("Left drag: turn · right drag: move · wheel: zoom"));
    });
}

/// Paint · Clay · Wireframe · Frame · Folder · Export, at the bottom of the viewer.
fn look_bar(ctx: &egui::Context, studio: &mut Studio, viewer: &mut ViewerState, central: egui::Rect) {
    if viewer.showing.is_none() {
        return;
    }
    egui::Area::new("look-bar".into()).fixed_pos(central.center_bottom() + vec2(0.0, -20.0)).pivot(Align2::CENTER_BOTTOM).show(ctx, |ui| {
        theme::float().corner_radius(14).inner_margin(egui::Margin::same(6)).show(ui, |ui| {
            ui.horizontal(|ui| {
                for l in Look::ALL {
                    let on = viewer.look == l;
                    let text = RichText::new(l.label()).size(13.0).color(if on { *TEXT } else { *TEXT2 });
                    let b = egui::Button::new(text).fill(if on { *theme::CARD_HI } else { egui::Color32::TRANSPARENT }).corner_radius(9);
                    if ui.add(b.min_size(vec2(0.0, 30.0))).clicked() {
                        viewer.look = l;
                    }
                }
                ui.add(egui::Separator::default().vertical());
                if ui
                    .add(egui::Button::new(RichText::new(format!("{}  Frame", icon::CORNERS_OUT)).size(13.0).color(*TEXT2)).frame(false))
                    .clicked()
                {
                    viewer.frame = true;
                }
                if let Some(p) = viewer.showing.clone() {
                    if ui
                        .add(
                            egui::Button::new(RichText::new(format!("{}  Folder", icon::FOLDER_OPEN)).size(13.0).color(*TEXT2))
                                .frame(false),
                        )
                        .clicked()
                    {
                        crate::ui::open_path(p.parent().unwrap_or(&p));
                    }
                    if theme::light_button(ui, icon::EXPORT, "Export", studio.file_pick.is_none())
                        .on_hover_text("Save a copy of the model on screen (GLB)")
                        .clicked()
                    {
                        crate::ui::pick_file(studio, FilePurpose::Export(p));
                    }
                }
            });
        });
    });
}

/// A floating box at the top left of the viewer.
pub(crate) fn top_left(ctx: &egui::Context, id: &str, central: egui::Rect, body: impl FnOnce(&mut egui::Ui)) {
    egui::Area::new(egui::Id::new(id)).fixed_pos(central.left_top() + vec2(16.0, 16.0)).show(ctx, |ui| {
        theme::float().show(ui, body);
    });
}

/// The width of a [`version_chip`] with this subtitle.
pub(crate) fn version_chip_width(sub: &str) -> f32 {
    96.0_f32.max(sub.chars().count() as f32 * 5.6 + 16.0)
}

/// The room the viewer's top-right stats take, so a strip at the top left can stop short of them.
pub(crate) const STATS_WIDTH: f32 = 250.0;

/// A version chip of the viewer's version strip.
pub(crate) fn version_chip(ui: &mut egui::Ui, on: bool, title: &str, sub: &str) -> egui::Response {
    let (rect, r) = ui.allocate_exact_size(vec2(version_chip_width(sub), 38.0), egui::Sense::click());
    if on {
        ui.painter().rect_filled(rect, 8, *theme::CARD_HI);
    } else if r.hovered() {
        ui.painter().rect_filled(rect, 8, *theme::CARD);
    }
    ui.painter().text(rect.left_top() + vec2(8.0, 6.0), Align2::LEFT_TOP, title, theme::medium(12.5), if on { *TEXT } else { *TEXT2 });
    ui.painter().text(rect.left_top() + vec2(8.0, 23.0), Align2::LEFT_TOP, sub, egui::FontId::proportional(10.5), *TEXT3);
    r
}

/// How long one step with `opts` should take (docs/studio-ui.md#run-times). `views`: the asset has a back and sides, or will by then.
pub(crate) fn estimate(studio: &Studio, step: Step, want: Want, views: bool, opts: &RunOptions) -> Estimate {
    studio.runner.estimate_step(step, Subject::new(want, views), opts)
}

/// A short line about what a run does, above its button.
pub(crate) fn footer_note(ui: &mut egui::Ui, text: &str) {
    ui.label(RichText::new(text).size(11.5).color(*TEXT3));
    ui.add_space(4.0);
}

/// "Pick something on the right first" for workspaces that need an asset.
pub(crate) fn needs_asset(ui: &mut egui::Ui, what: &str) {
    ui.add_space(20.0);
    ui.vertical_centered(|ui| {
        ui.label(RichText::new(icon::CUBE).size(34.0).color(*TEXT3));
        ui.label(theme::dim(what));
    });
}

/// The running task of a step, as a card with progress and Cancel.
pub(crate) fn task_card(ui: &mut egui::Ui, studio: &mut Studio, asset: &str, step: Step) -> bool {
    let Some((id, t)) = studio.step_task(asset, step) else { return false };
    theme::card().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(RichText::new(icon::CIRCLE_NOTCH).color(*ACCENT));
            ui.label(RichText::new(&t.label).font(theme::medium(13.0)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Cancel").clicked() {
                    studio.runner.cancel(id);
                }
            });
        });
        crate::ui::progress(ui, t.state == crate::state::TaskState::Queued, t.progress.as_ref(), ui.available_width());
    });
    true
}

/// The step's failure, when its last run stopped.
pub(crate) fn failure(ui: &mut egui::Ui, a: &Asset, step: Step) {
    if let Some(artlab_core::StepState::Failed(msg)) = a.step(step).map(|r| &r.state) {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(format!("{}  {}", icon::WARNING, msg)).size(12.0).color(*theme::BAD));
        });
    }
}
