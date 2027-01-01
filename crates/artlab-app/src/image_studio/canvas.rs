//! The picture canvas (docs/image-studio.md, "Canvas basics"): the picture on screen with scroll-to-zoom and
//! middle-drag pan, the live preview while it is being drawn, the tries strip and the action bar.

use std::path::PathBuf;

use artlab_core::Asset;
use artlab_core::plan::{Step, Want};
use bevy_egui::egui;
use egui::{Align2, Color32, Sense, Stroke, vec2};

use super::{PicTool, show_picture, shown, task_for};
use crate::state::{Mode, Studio, TaskState};
use crate::theme::{self, ACCENT, CARD, LINE, PANEL, TEXT, TEXT2, TEXT3, icon};
use crate::ui::{duration, thumb};
use crate::viewer::ViewerState;

const HEADER: f32 = 34.0;
const STRIP: f32 = 96.0;

pub(super) fn show(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context, rect: egui::Rect) {
    if studio.pics.tool == PicTool::Styles {
        super::styles_stage::stage(ui, studio, ctx, rect);
        return;
    }
    let area = rect.shrink2(vec2(20.0, 16.0));
    let Some((a, pic)) = shown(studio) else {
        if studio.pics.tool == PicTool::Generate && studio.pics.form.sketch.on {
            super::sketch::stage(ui, studio, ctx, None, None, None, area);
            return;
        }
        crate::ws::image::hint(ui, rect, "Describe a picture on the left and press Generate. Your pictures collect in the Gallery.");
        return;
    };
    if studio.pics.tool == PicTool::Extract && super::extract::results(ui, studio, ctx, area) {
        return;
    }
    let task = task_for(studio, &a.id);
    header(ui, studio, viewer, &a, pic.as_ref(), egui::Rect::from_min_size(area.min, vec2(area.width(), HEADER)));
    let stage = egui::Rect::from_min_max(area.min + vec2(0.0, HEADER + 8.0), area.max - vec2(0.0, STRIP + 12.0));
    match studio.pics.tool {
        PicTool::Compose => {
            let band = egui::Rect::from_min_size(stage.min, vec2(stage.width(), 140.0));
            super::compose::tiles(ui, studio, ctx, band);
            // Whatever is open, not only what Compose made: the Gallery stays usable while it draws
            // (docs/studio-ui.md#drawing-changing-textures).
            let rest = egui::Rect::from_min_max(stage.min + vec2(0.0, 160.0), stage.max);
            picture(ui, studio, ctx, &a, pic.as_ref(), task.as_ref(), rest);
        }
        PicTool::Edit => super::edit::stage(ui, studio, ctx, &a, pic.as_ref(), task.as_ref(), stage),
        PicTool::Inpaint => super::inpaint::stage(ui, studio, ctx, &a, pic.as_ref(), task.as_ref(), stage),
        PicTool::Extend => super::extend::stage(ui, studio, ctx, &a, pic.as_ref(), task.as_ref(), stage),
        PicTool::Extract => super::extract::stage(ui, studio, ctx, &a, pic.as_ref(), task.as_ref(), stage),
        PicTool::Styles => {}
        PicTool::Finish => super::finish::stage(ui, studio, ctx, &a, pic.as_ref(), task.as_ref(), stage),
        PicTool::Generate if studio.pics.form.sketch.on => {
            super::sketch::stage(ui, studio, ctx, Some(&a), pic.as_ref(), task.as_ref(), stage)
        }
        PicTool::Generate => picture(ui, studio, ctx, &a, pic.as_ref(), task.as_ref(), stage),
    }
    let strip = egui::Rect::from_min_max(egui::pos2(area.min.x, area.max.y - STRIP), area.max);
    tries(ui, studio, ctx, &a, pic.as_ref().map(|p| p.0), task.as_ref().map(|t| &t.1), strip);
}

/// The picture's name and settings; on the right what only applies to the picture shown: Make 3D, Make
/// video, use this version, More like this, then the view's zoom. The rail has the tools, so no second row of buttons repeats
/// them (docs/image-studio.md); "Edit this version" and the like sit on the stage (`work_on_this`).
fn header(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, a: &Asset, pic: Option<&(usize, PathBuf)>, r: egui::Rect) {
    let header_rec = pic.and_then(|(_, p)| studio.meta.record(p));
    ui.scope_builder(egui::UiBuilder::new().max_rect(r).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
        if let Some((i, path)) = pic {
            if theme::accent_button(ui, icon::CUBE, "Make 3D", true)
                .on_hover_text("A prop, prop sheet or character from this picture (3D › Create)")
                .clicked()
            {
                crate::ws::image::make_3d(studio, viewer, a, *i, path);
                studio.mode = Mode::ThreeD;
            }
            if theme::button(ui, icon::FILM_SLATE, "Make video", true).on_hover_text(crate::video_studio::MAKE_VIDEO).clicked() {
                crate::video_studio::make_video(studio, path.clone());
            }
            if a.want == Want::Picture {
                let current = a.step(Step::Picture).and_then(|r| r.current) == Some(*i);
                let hint = if current { "In use: Make 3D and the Gallery card take this one" } else { "Use this version" };
                if theme::icon_button(ui, icon::STAR, current, hint).clicked() && !current {
                    crate::ws::image::use_version(studio, a, Step::Picture, *i);
                    show_picture(studio, &a.id, None);
                }
            }
            let rec = &header_rec;
            let typed = rec.as_ref().and_then(|r| r.settings["typed"].as_str().or(r.settings["prompt"].as_str()).map(str::to_string));
            // What was taken out of a picture has a name, not a description.
            if let (Some(rec), Some(typed)) = (rec, typed.filter(|_| rec.as_ref().is_some_and(|r| r.settings["tool"] != "extract")))
                && theme::icon_button(ui, icon::SHUFFLE, false, "More like this: the same description and size, new seeds (Generate)")
                    .clicked()
            {
                more_like(studio, &rec.settings, typed, a);
            }
            ui.add_space(6.0);
            let (sep, _) = ui.allocate_exact_size(vec2(1.0, 20.0), Sense::hover());
            ui.painter().rect_filled(sep, 0, *LINE);
            ui.add_space(6.0);
        }
        let z = studio.pics.zoom;
        if theme::icon_button(ui, icon::ARROWS_OUT, z.is_none(), "Fit the picture (double-click the picture)").clicked() {
            studio.pics.zoom = None;
            studio.pics.pan = egui::Vec2::ZERO;
        }
        if theme::icon_button(ui, icon::FRAME_CORNERS, z == Some(1.0), "Actual pixels, 1:1").clicked() {
            studio.pics.zoom = Some(1.0);
            studio.pics.pan = egui::Vec2::ZERO;
        }
        if let Some(z) = z {
            ui.label(theme::weak(format!("{:.0}%", z * 100.0)));
        }
        if let Some((_, p)) = pic
            && theme::icon_button(ui, icon::ARROW_SQUARE_OUT, false, "Open the file").clicked()
        {
            crate::ui::open_path(p);
        }
        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
            ui.add(egui::Label::new(theme::bold(&a.name, 15.0)).truncate()).on_hover_text(&a.name);
            if let Some(rec) = &header_rec {
                ui.add(egui::Label::new(theme::weak(summary(&rec.settings))).truncate());
            }
        });
    });
}

/// "Generate · 1024×1024 · 20 steps · seed 42 · 1 min 45 s" from a picture's record.
pub(crate) fn summary(s: &serde_json::Value) -> String {
    let mut parts = Vec::new();
    if let Some(t) = s["tool"].as_str() {
        let mut c = t.chars();
        parts.push(c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default());
    } else if let Some(m) = s["picture_model"].as_str() {
        parts.push(m.to_string());
    }
    if s["sketch_follow"].as_str().is_some() {
        parts.push("sketch".into());
    }
    if let Some(style) = s["style_name"].as_str().filter(|n| !n.trim().is_empty()) {
        parts.push(format!("style: {style}"));
    }
    if let (Some(w), Some(h)) = (s["width"].as_u64(), s["height"].as_u64()) {
        parts.push(format!("{w}×{h}"));
    }
    if let Some(n) = s["steps"].as_u64() {
        parts.push(format!("{n} steps"));
    }
    if let Some(seed) = s["seed"].as_u64() {
        parts.push(format!("seed {seed}"));
    }
    if let Some(secs) = s["seconds_for_all"].as_f64() {
        parts.push(duration(secs));
    }
    parts.join(" · ")
}

/// A picture as the canvas painted it.
#[derive(Clone)]
struct Painted {
    tex: egui::TextureHandle,
    r: egui::Rect,
    tint: Color32,
}

/// Keeps the canvas from going black when its texture changes. bevy_egui draws nothing with a new texture until the
/// render world has it, a frame later (docs/video-studio.md#engine): for that frame the picture before it stays.
#[derive(Default)]
pub struct Steady {
    /// The texture asked for last, and the egui frame it was first asked for in.
    fresh: Option<(egui::TextureId, u64)>,
    /// The last picture painted, and in which egui frame.
    last: Option<(Painted, u64)>,
}

impl Steady {
    /// What to paint in egui frame `now` when `want` is asked for.
    fn pick(&mut self, want: Painted, now: u64) -> Painted {
        let id = want.tex.id();
        let since = match self.fresh {
            Some((t, since)) if t == id => since,
            _ => {
                self.fresh = Some((id, now));
                now
            }
        };
        // A picture from before the canvas was last open isn't brought back.
        let before = self.last.take().filter(|(p, at)| since == now && p.tex.id() != id && at + 1 >= now);
        let show = before.map_or(want, |(p, _)| p);
        self.last = Some((show.clone(), now));
        show
    }
}

/// Paint `want` on the canvas, or the picture before it while `want`'s texture is on its way to the GPU.
fn paint_steady(studio: &mut Studio, ctx: &egui::Context, painter: &egui::Painter, want: Painted) {
    let id = want.tex.id();
    let p = studio.pics.on_stage.pick(want, ctx.cumulative_frame_nr());
    if p.tex.id() != id {
        ctx.request_repaint();
    }
    painter.image(p.tex.id(), p.r, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), p.tint);
}

/// Whether the version on the canvas was picked while another one is drawn: it stays, in place of the live preview.
/// Not in the tools that work on a picture: there a pick is what they work on next, and After shows what is drawn.
fn looks_at_another(studio: &Studio) -> bool {
    matches!(studio.pics.tool, PicTool::Generate | PicTool::Compose) && studio.pics.shown.as_ref().is_some_and(|(_, v)| v.is_some())
}

/// The picture, zoomed and panned; the preview while a new one is drawn.
pub(super) fn picture(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    a: &Asset,
    pic: Option<&(usize, PathBuf)>,
    task: Option<&(artlab_pipeline::TaskId, crate::state::TaskView)>,
    stage: egui::Rect,
) {
    ui.painter().rect_filled(stage, 12, *PANEL);
    let resp = ui.interact(stage, ui.id().with("pic-stage"), Sense::click_and_drag());
    let drawing = task.filter(|(_, t)| t.state == TaskState::Running && !(pic.is_some() && looks_at_another(studio)));
    if let Some((id, _)) = drawing
        && let Some(tex) = preview(studio, ctx, *id)
    {
        // The preview (small from sd.cpp's latent projection, the picture's size from TAEQI2.1) has the new
        // picture's shape: shown at that shape, not the open picture's (or 1:1), with the progress over it.
        let size = tex.size_vec2();
        let s = (stage.width() * 0.9 / size.x).min(stage.height() * 0.9 / size.y);
        let r = egui::Rect::from_center_size(stage.center(), size * s);
        paint_steady(studio, ctx, ui.painter(), Painted { tex, r, tint: theme::PREVIEW_TINT });
        progress_over(ui, r, task.map(|t| &t.1));
        return;
    }
    let Some((_, path)) = pic else {
        let text = match task {
            Some((_, t)) if t.state == TaskState::Queued => "Waiting for the GPU …",
            Some(_) => "Starting Qwen-Image 2.1 …",
            None => "No picture yet",
        };
        if let Some((_, t)) = task {
            let (hint_rect, progress_center, base_w) = waiting_layout(stage);
            crate::ws::image::hint(ui, hint_rect, text);
            progress_at(ui, progress_center, base_w, (stage.width() - 24.0).max(180.0), Some(t));
        } else {
            crate::ws::image::hint(ui, stage, text);
        }
        return;
    };
    // The full picture up to 2048 px a side (sharp at 1:1 for Draft and Full).
    let Some(tex) = thumb(ctx, &mut studio.textures, path, 2048) else {
        crate::ws::image::hint(ui, stage, "This picture can't be read.");
        return;
    };
    let info = studio.meta.image_info(path);
    let px = info.map_or(tex.size_vec2(), |(w, h, _)| vec2(w as f32, h as f32));
    let r = view(ui, studio, &resp, stage, px);
    let clip = ui.painter().with_clip_rect(stage.shrink(1.0));
    if info.is_some_and(|(_, _, alpha)| alpha) {
        theme::checker(&clip, r.intersect(stage));
    }
    paint_steady(studio, ctx, &clip, Painted { tex, r, tint: Color32::WHITE });
    if let Some((_, t)) = task {
        // A new batch for this asset is queued: say so over the picture's corner.
        let text = if t.state == TaskState::Queued { "More pictures waiting for the GPU" } else { "Drawing more …" };
        let g = ui.painter().layout_no_wrap(text.into(), theme::medium(12.0), theme::OVER);
        let lab = egui::Rect::from_min_size(stage.min + vec2(12.0, 12.0), g.size() + vec2(16.0, 10.0));
        ui.painter().rect_filled(lab, 8, theme::shade(200));
        ui.painter().galley(lab.min + vec2(8.0, 5.0), g, theme::OVER);
    }
    let _ = a;
}

/// Scroll zooms about the pointer, middle-drag pans, double-click fits; returns where a picture of
/// `px` pixels sits on screen.
pub(super) fn view(ui: &egui::Ui, studio: &mut Studio, resp: &egui::Response, stage: egui::Rect, px: egui::Vec2) -> egui::Rect {
    let fit = (stage.width() / px.x).min(stage.height() / px.y).min(1.0);
    let zoom = studio.pics.zoom.unwrap_or(fit);
    if resp.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll != 0.0 {
            let z2 = (zoom * (scroll / 400.0).exp()).clamp(0.05, 8.0);
            if let Some(p) = resp.hover_pos() {
                let c = stage.center() + studio.pics.pan;
                studio.pics.pan += (p - c) * (1.0 - z2 / zoom);
            }
            studio.pics.zoom = Some(z2);
        }
    }
    if resp.dragged_by(egui::PointerButton::Middle) {
        studio.pics.pan += resp.drag_delta();
        studio.pics.zoom.get_or_insert(zoom);
    }
    if resp.double_clicked() {
        studio.pics.zoom = None;
        studio.pics.pan = egui::Vec2::ZERO;
    }
    let zoom = studio.pics.zoom.unwrap_or(fit);
    egui::Rect::from_center_size(stage.center() + studio.pics.pan, px * zoom)
}

/// The live preview for `task`, as a texture made once per step.
pub(super) fn preview(studio: &mut Studio, ctx: &egui::Context, task: artlab_pipeline::TaskId) -> Option<egui::TextureHandle> {
    let (t, step, png) = studio.image_preview.clone()?;
    if t != task {
        return None;
    }
    if let Some((pt, ps, tex)) = &studio.pics.preview
        && *pt == t
        && *ps == step
    {
        return Some(tex.clone());
    }
    let img = image::load_from_memory(&png).ok()?.to_rgba8();
    let size = [img.width() as usize, img.height() as usize];
    let tex = ctx.load_texture(
        format!("pic-preview-{t}"),
        egui::ColorImage::from_rgba_unmultiplied(size, img.as_raw()),
        egui::TextureOptions::LINEAR,
    );
    studio.pics.preview = Some((t, step, tex.clone()));
    Some(tex)
}

/// Places the status hint above centre and the progress box below it, so wide or short stages (ultrawide
/// monitors, Compose's shorter stage) never let the progress box cover the status text.
fn waiting_layout(stage: egui::Rect) -> (egui::Rect, egui::Pos2, f32) {
    let hint_rect = egui::Rect::from_center_size(stage.center() - vec2(0.0, 32.0), vec2(stage.width(), 24.0));
    let progress_center = stage.center() + vec2(0.0, 20.0);
    let base_w = (stage.width() * 0.5).clamp(220.0, 420.0);
    (hint_rect, progress_center, base_w)
}

/// "Drawing 9 of 20 · ~1 min left" with a bar, centred low over `r`.
fn progress_over(ui: &mut egui::Ui, r: egui::Rect, t: Option<&crate::state::TaskView>) {
    let center = egui::pos2(r.center().x, (r.max.y - 44.0).max(r.center().y));
    let base_w = (r.width() * 0.6).clamp(180.0, 420.0);
    let max_w = (r.width() - 16.0).max(180.0);
    progress_at(ui, center, base_w, max_w, t);
}

fn progress_at(ui: &mut egui::Ui, center: egui::Pos2, base_w: f32, max_w: f32, t: Option<&crate::state::TaskView>) {
    let p = t.and_then(|t| t.progress.clone());
    let f = p.as_ref().and_then(|p| p.fraction).unwrap_or(0.0);
    let text = p.as_ref().map_or_else(|| "Waiting …".to_string(), |p| format!("{} · {:.0}%", p.phase, f * 100.0));
    let galley = ui.painter().layout_no_wrap(text, theme::medium(13.0), theme::OVER);
    let w = base_w.max(galley.size().x + 32.0).min(max_w.max(base_w));
    let box_ = egui::Rect::from_center_size(center, vec2(w, 52.0));
    ui.painter().rect_filled(box_, 10, theme::shade(210));
    ui.painter().galley(
        egui::pos2(box_.center().x - galley.size().x / 2.0, box_.center().y - 9.0 - galley.size().y / 2.0),
        galley,
        theme::OVER,
    );
    let bar = egui::Rect::from_center_size(box_.center() + vec2(0.0, 12.0), vec2((w - 32.0).max(40.0), 4.0));
    ui.painter().rect_filled(bar, 2, theme::OVER_LINE);
    let mut done = bar;
    done.set_width(bar.width() * f);
    ui.painter().rect_filled(done, 2, theme::EMBER);
}

/// Generate again with a picture's description, shape and settings, from new seeds: new versions of a picture Generate
/// drew (as in Music and Video), else a new picture.
fn more_like(studio: &mut Studio, s: &serde_json::Value, typed: String, a: &Asset) {
    if a.want == Want::Picture && s["tool"].as_str() == Some(artlab_pipeline::ImageTool::Generate.key()) {
        super::generate::to_version(studio, false);
    } else {
        crate::setup::restore_set(studio, artlab_core::settings::SetModel::QwenImage, s["model_set"].as_str());
        let f = &mut studio.pics.form;
        f.as_version = false;
        f.take(s);
        f.prompt = typed;
        f.fixed_seed = false;
    }
    studio.pics.tool = PicTool::Generate;
    super::generate::run(studio);
}

/// One more try of the tool's last run, if it has one (the tiles strip's first tile).
fn one_more(studio: &Studio) -> Option<(&'static str, bool)> {
    match studio.pics.tool {
        PicTool::Edit => Some(("The same edit once more, with a new seed", !studio.pics.edit.sentence.trim().is_empty())),
        PicTool::Inpaint => Some(("The same inpaint once more, with a new seed", !studio.pics.inpaint.sentence.trim().is_empty())),
        PicTool::Compose => Some(("The same composition once more, with a new seed", super::compose::has_result(studio))),
        PicTool::Extend => Some(("The same extension once more, with a new seed", studio.pics.extend.source.is_some())),
        PicTool::Generate | PicTool::Extract | PicTool::Styles | PicTool::Finish => None,
    }
}

/// The asset's versions, newest first; the one being drawn first of all, and "one more try" before them.
fn tries(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    a: &Asset,
    on: Option<usize>,
    task: Option<&crate::state::TaskView>,
    r: egui::Rect,
) {
    ui.painter().rect_filled(r, 12, *PANEL);
    ui.painter().rect_stroke(r, 12, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
    let lib = studio.runner.library();
    let versions: Vec<(usize, PathBuf)> =
        a.step(Step::Picture).map(|s| s.versions.iter().enumerate().map(|(i, v)| (i, lib.abs(a, v))).collect()).unwrap_or_default();
    let current = a.step(Step::Picture).and_then(|s| s.current);
    let inner = r.shrink2(vec2(12.0, 10.0));
    // The label in a fixed column; the tiles in a scrolling row beside it, all inside the strip.
    let label = egui::Rect::from_min_size(inner.min, vec2(64.0, inner.height()));
    ui.painter().text(label.left_center() - vec2(0.0, 9.0), Align2::LEFT_CENTER, "Versions", theme::medium(13.0), *TEXT);
    ui.painter().text(
        label.left_center() + vec2(0.0, 10.0),
        Align2::LEFT_CENTER,
        format!("{}", versions.len()),
        egui::FontId::proportional(12.0),
        *TEXT3,
    );
    let row = egui::Rect::from_min_max(egui::pos2(label.max.x + 8.0, inner.min.y), inner.max);
    let side = row.height();
    ui.scope_builder(egui::UiBuilder::new().max_rect(row).layout(egui::Layout::left_to_right(egui::Align::Min)), |ui| {
        egui::ScrollArea::horizontal()
            .id_salt("pic-tries")
            .auto_shrink([false, false])
            .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if let Some((hint, ok)) = one_more(studio).filter(|(_, ok)| *ok) {
                        let (tr, resp) = ui.allocate_exact_size(vec2(side * 0.8, side), Sense::click());
                        let hover = ok && resp.hovered();
                        ui.painter().add(egui::Shape::dashed_line(
                            &[tr.left_top(), tr.right_top(), tr.right_bottom(), tr.left_bottom(), tr.left_top()],
                            Stroke::new(1.0, if hover { *ACCENT } else { *LINE }),
                            5.0,
                            4.0,
                        ));
                        let colour = if !ok {
                            *TEXT3
                        } else if hover {
                            *ACCENT
                        } else {
                            *TEXT2
                        };
                        ui.painter().text(
                            tr.center() - vec2(0.0, 9.0),
                            Align2::CENTER_CENTER,
                            icon::PLUS,
                            egui::FontId::proportional(18.0),
                            colour,
                        );
                        ui.painter().text(
                            tr.center() + vec2(0.0, 13.0),
                            Align2::CENTER_CENTER,
                            "One more",
                            egui::FontId::proportional(11.0),
                            colour,
                        );
                        if resp.on_hover_text(hint).clicked() && ok {
                            match studio.pics.tool {
                                PicTool::Edit => super::edit::run(studio, Some(())),
                                PicTool::Inpaint => super::inpaint::run(studio, true),
                                PicTool::Compose => super::compose::run(studio, true),
                                PicTool::Extend => super::extend::run(studio, true),
                                PicTool::Generate | PicTool::Extract | PicTool::Styles | PicTool::Finish => {}
                            }
                        }
                    }
                    if let Some(t) = task {
                        let away = looks_at_another(studio);
                        let (tr, resp) = ui.allocate_exact_size(vec2(side, side), if away { Sense::click() } else { Sense::hover() });
                        ui.painter().rect_filled(tr, 8, *CARD);
                        ui.painter().rect_stroke(tr, 8, Stroke::new(1.0, *ACCENT), egui::StrokeKind::Inside);
                        if away && resp.on_hover_text("click: watch it being drawn").clicked() {
                            studio.pics.shown = Some((a.id.clone(), None));
                        }
                        let f = t.progress.as_ref().and_then(|p| p.fraction).unwrap_or(0.0);
                        let text = if t.state == TaskState::Queued { "queued".to_string() } else { format!("{:.0}%", f * 100.0) };
                        ui.painter().text(tr.center(), Align2::CENTER_CENTER, text, theme::medium(12.0), *TEXT2);
                    }
                    for (i, path) in versions.iter().rev() {
                        let (tr, resp) = ui.allocate_exact_size(vec2(side, side), Sense::click());
                        ui.painter().rect_filled(tr, 8, *CARD);
                        if let Some(t) = thumb(ctx, &mut studio.textures, path, 160) {
                            crate::ui::picture_in(ui, &t, tr.shrink(2.0), false);
                        }
                        if on == Some(*i) {
                            ui.painter().rect_stroke(tr, 8, Stroke::new(2.0, *ACCENT), egui::StrokeKind::Inside);
                        }
                        if current == Some(*i) {
                            ui.painter().text(
                                tr.right_top() + vec2(-10.0, 10.0),
                                Align2::CENTER_CENTER,
                                icon::STAR,
                                egui::FontId::proportional(12.0),
                                *ACCENT,
                            );
                        }
                        let num = a.step(Step::Picture).map_or(i + 1, |s| s.number(*i));
                        let seed = studio.seed_of(path).map_or(format!("v{num}"), |s| format!("v{num} · seed {s}"));
                        let click = match studio.pics.tool {
                            PicTool::Generate | PicTool::Compose => "click: show it",
                            t => match t {
                                PicTool::Edit => "click: edit this one next",
                                PicTool::Inpaint => "click: inpaint this one next",
                                PicTool::Extend => "click: extend this one next",
                                PicTool::Extract => "click: take things out of this one next",
                                _ => "click: finish this one",
                            },
                        };
                        let resp = resp.on_hover_text(format!("{seed} · {click} · right-click for more"));
                        if resp.clicked() {
                            studio.pics.shown = Some((a.id.clone(), Some(*i)));
                        }
                        super::gallery::version_menu(studio, a, *i, path, &resp);
                    }
                    if versions.is_empty() && task.is_none() {
                        ui.label(theme::weak("No versions"));
                    }
                });
            });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_texture_waits_a_frame_behind_the_old_one() {
        let ctx = egui::Context::default();
        let tex = |n: &str| ctx.load_texture(n, egui::ColorImage::filled([2, 2], Color32::RED), egui::TextureOptions::LINEAR);
        let paint = |t: &egui::TextureHandle| Painted { tex: t.clone(), r: egui::Rect::ZERO, tint: Color32::WHITE };
        let (a, b) = (tex("step 1"), tex("step 2"));
        let mut s = Steady::default();
        // Nothing before it: shown at once.
        assert_eq!(s.pick(paint(&a), 10).tex.id(), a.id());
        assert_eq!(s.pick(paint(&a), 11).tex.id(), a.id());
        // The next step's preview: the one before stays for the frame it takes to reach the GPU.
        assert_eq!(s.pick(paint(&b), 12).tex.id(), a.id());
        assert_eq!(s.pick(paint(&b), 13).tex.id(), b.id());
        // Back after the canvas was away: no old picture flashes up.
        assert_eq!(s.pick(paint(&a), 50).tex.id(), a.id());
    }

    #[test]
    fn waiting_hint_and_progress_never_overlap() {
        for (w, h) in [(820.0, 726.0), (1140.0, 612.0), (1780.0, 766.0), (2660.0, 1126.0)] {
            let stage = egui::Rect::from_min_size(egui::Pos2::ZERO, vec2(w, h));
            let (hint, progress_center, bw) = waiting_layout(stage);
            let box_ = egui::Rect::from_center_size(progress_center, vec2(bw, 52.0));
            assert!(hint.max.y + 10.0 <= box_.min.y, "{w}×{h}: hint {hint:?} overlaps progress {box_:?}");
            assert!(stage.contains_rect(box_), "{w}×{h}: progress {box_:?} outside stage");
        }
    }
}
