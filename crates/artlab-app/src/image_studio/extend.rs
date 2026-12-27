//! Image › Extend (docs/image-studio.md, tool 05): draw past the edges, or zoom out. The picture sits on a bigger
//! canvas, the new border is the mask and the picture itself a small reference (docs/image-studio.md#engine: without it
//! the new sides come out brighter than the picture).

use std::path::PathBuf;

use artlab_pipeline::{ImageJob, ImageTool, Margins, image_studio};
use bevy_egui::egui;
use egui::{Align2, Color32, RichText, Sense, Stroke, pos2, vec2};

use super::{Follow, Source};
use crate::fresh::What;
use crate::state::Studio;
use crate::theme::{self, ACCENT, CARD, LINE, TEXT, TEXT2, WARN, icon};
use crate::ui::{random_seed, thumb};

/// New shapes (width : height); the last entry is Free.
pub const SHAPES: [(&str, u32, u32); 5] = [("16:9", 16, 9), ("9:16", 9, 16), ("4:3", 4, 3), ("3:2", 3, 2), ("1:1", 1, 1)];
const FREE: usize = SHAPES.len();

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum View {
    #[default]
    Frame,
    After,
    Split,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Left,
    Top,
    Right,
    Bottom,
}

#[derive(Clone)]
pub struct ExtendForm {
    pub source: Option<Source>,
    last_shown: Option<PathBuf>,
    pub zoom_out: bool,
    pub shape: usize,
    pub zoom: f32,
    /// Where the picture sits: 0, 1, 2 per axis (left/centre/right, top/middle/bottom).
    pub anchor: (u8, u8),
    /// Free margins in picture pixels.
    pub free: Margins,
    pub sentence: String,
    /// Words the new area should stay away from (None: the field is closed).
    pub negative: Option<String>,
    pub keep: bool,
    pub tries: u32,
    pub view: View,
    drag: Option<(Side, Margins)>,
    /// Start-up hook: sentence, shape key, run (`ARTLAB_EXTEND`, `ARTLAB_EXTEND_SHAPE`, `ARTLAB_RUN`).
    pub demo: Option<(String, String, bool)>,
}

impl Default for ExtendForm {
    fn default() -> Self {
        Self {
            source: None,
            last_shown: None,
            zoom_out: false,
            shape: 0,
            zoom: 1.5,
            anchor: (1, 1),
            free: Margins::default(),
            sentence: String::new(),
            negative: None,
            keep: true,
            tries: 2,
            view: View::Frame,
            drag: None,
            demo: None,
        }
    }
}

impl ExtendForm {
    /// Start over (docs/studio-ui.md#start-over) on the same picture: the words go, the shape and the settings become the defaults, or
    /// both.
    pub(crate) fn start_over(&mut self, what: What) {
        if what.inputs() {
            self.sentence.clear();
            self.negative = None;
            self.view = View::Frame;
        }
        if what.settings() {
            let old = self.clone();
            *self = Self {
                source: old.source,
                last_shown: old.last_shown,
                sentence: old.sentence,
                negative: old.negative,
                view: old.view,
                ..Default::default()
            };
        }
    }

    fn picture_size(&self) -> (u32, u32) {
        self.source.as_ref().and_then(|s| artlab_geo::picture::dimensions(&s.file).ok()).unwrap_or((1024, 1024))
    }

    fn anchor_f(&self) -> (f32, f32) {
        (self.anchor.0 as f32 / 2.0, self.anchor.1 as f32 / 2.0)
    }

    /// What is added on each side for the chosen shape, zoom or free margins.
    pub fn margins(&self) -> Margins {
        let (w, h) = self.picture_size();
        if self.zoom_out {
            let (tw, th) = ((w as f32 * self.zoom).round() as u32, (h as f32 * self.zoom).round() as u32);
            return Margins::to_size(w, h, tw, th, self.anchor_f());
        }
        if self.shape >= FREE {
            return self.free;
        }
        let (_, rw, rh) = SHAPES[self.shape];
        let (tw, th) = if (w as u64 * rh as u64) < (h as u64 * rw as u64) {
            ((h as f64 * rw as f64 / rh as f64).round() as u32, h)
        } else {
            (w, (w as f64 * rh as f64 / rw as f64).round() as u32)
        };
        Margins::to_size(w, h, tw, th, self.anchor_f())
    }

    /// The result's size (the engine grows it to a multiple of 32).
    pub fn result_size(&self) -> (u32, u32) {
        let (w, h) = self.picture_size();
        let m = self.margins();
        let up = |v: u32| v.div_ceil(32) * 32;
        (up(w + m.left + m.right), up(h + m.top + m.bottom))
    }

    fn too_big(&self) -> bool {
        let (w, h) = self.result_size();
        w as u64 * h as u64 > image_studio::MAX_PIXELS
    }

    fn empty(&self) -> bool {
        let m = self.margins();
        m.left + m.top + m.right + m.bottom == 0
    }
}

pub(super) fn sync(studio: &mut Studio) {
    let f = &studio.pics.extend;
    match super::follow(studio, f.source.as_ref(), f.last_shown.as_ref()) {
        Follow::Same => {}
        Follow::Gone => studio.pics.extend.source = None,
        Follow::Repin(src) => {
            let f = &mut studio.pics.extend;
            f.last_shown = Some(src.file.clone());
            f.source = Some(src);
            f.view = View::Frame;
            if let Some((sentence, shape, go)) = f.demo.take() {
                f.sentence = sentence;
                match shape.as_str() {
                    "zoom" => f.zoom_out = true,
                    s => f.shape = SHAPES.iter().position(|(k, _, _)| *k == s).unwrap_or(0),
                }
                if go {
                    f.tries = 1;
                    run(studio, false);
                }
            }
        }
        Follow::OtherVersion(p) => {
            studio.pics.extend.view = View::After;
            studio.pics.extend.last_shown = Some(p);
        }
        Follow::Picked(src) => {
            let f = &mut studio.pics.extend;
            f.last_shown = Some(src.file.clone());
            f.source = Some(src);
            f.view = View::Frame;
        }
        Follow::Back(p) => studio.pics.extend.last_shown = p,
    }
}

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    sync(studio);
    theme::workspace_panel(
        ui,
        studio,
        icon::CORNERS_OUT,
        "Extend",
        "Draw past the picture's edges: a new shape, or zoom out. The original pixels stay; Qwen-Image fills the new border with the picture as its guide.",
        |ui, studio| form(ui, studio, ctx),
        footer,
    );
}

fn form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    if !crate::ui::qwen_ready(studio) {
        ui.label(RichText::new(format!("{}  Qwen-Image 2.1 isn't set up (Setup)", icon::WARNING)).color(*WARN));
        ui.add_space(6.0);
    }
    crate::setup::chip(ui, studio, artlab_core::settings::SetModel::QwenImage);
    ui.add_space(6.0);
    let src = studio.pics.extend.source.clone();
    super::source_card(ui, studio, ctx, src.as_ref(), "tries become its versions", "extending makes a new one");
    if studio.pics.extend.source.is_none() {
        return;
    }
    ui.add_space(6.0);
    let f = &mut studio.pics.extend;
    theme::segmented(ui, &mut f.zoom_out, &[(false, "Extend", "a new shape"), (true, "Zoom out", "all round")]);
    ui.add_space(6.0);
    if f.zoom_out {
        theme::section(ui, "How far");
        let mut z = (f.zoom * 10.0).round() as u32;
        theme::segmented(ui, &mut z, &[(15, "1.5×", ""), (20, "2×", ""), (30, "3×", "")]);
        f.zoom = z as f32 / 10.0;
    } else {
        theme::section(ui, "New shape");
        ui.horizontal_wrapped(|ui| {
            for (i, (label, w, h)) in SHAPES.iter().enumerate() {
                if theme::shape_chip(ui, label, Some((*w, *h)), f.shape == i).clicked() {
                    f.shape = i;
                }
            }
            // Free starts from the frame as it is now.
            if theme::shape_chip(ui, "Free", Some(f.result_size()), f.shape == FREE)
                .on_hover_text("Pixels per side; or drag the frame's edges")
                .clicked()
            {
                f.free = f.margins();
                f.shape = FREE;
            }
        });
    }
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.label(theme::weak("Picture sits"));
            egui::Grid::new("extend-anchor").spacing(vec2(4.0, 4.0)).show(ui, |ui| {
                for y in 0..3u8 {
                    for x in 0..3u8 {
                        let on = f.anchor == (x, y);
                        let (r, resp) = ui.allocate_exact_size(vec2(26.0, 22.0), Sense::click());
                        ui.painter().rect_filled(r, 5, if on { *ACCENT } else { *CARD });
                        if resp.hovered() && !on {
                            ui.painter().rect_stroke(r, 5, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
                        }
                        if resp.clicked() {
                            if f.shape == FREE && !f.zoom_out {
                                // Free margins move with the anchor: the same total per axis.
                                let m = f.free;
                                let (ex, ey) = (m.left + m.right, m.top + m.bottom);
                                let left = (ex as f32 * x as f32 / 2.0).round() as u32;
                                let top = (ey as f32 * y as f32 / 2.0).round() as u32;
                                f.free = Margins { left, top, right: ex - left, bottom: ey - top };
                            }
                            f.anchor = (x, y);
                        }
                    }
                    ui.end_row();
                }
            });
        });
        ui.add_space(10.0);
        ui.vertical(|ui| {
            let mut m = f.margins();
            let free = f.shape == FREE && !f.zoom_out;
            let mut changed = false;
            egui::Grid::new("extend-margins").spacing(vec2(8.0, 4.0)).show(ui, |ui| {
                for (label, v) in [("Left", &mut m.left), ("Top", &mut m.top), ("Right", &mut m.right), ("Bottom", &mut m.bottom)] {
                    ui.label(theme::weak(label));
                    changed |= ui.add_enabled(free, egui::DragValue::new(v).range(0..=2048).speed(4.0).suffix(" px")).changed();
                    ui.end_row();
                }
            });
            if changed {
                f.free = m;
            }
        });
    });
    ui.add_space(6.0);
    theme::section(ui, "What fills the new area?");
    theme::text_box(ui, &mut f.sentence, "empty: more of the same", 2);
    // Extend draws at the studio's guidance (above 1), so Leave out always counts.
    super::leave_out(ui, &mut f.negative, true);
    ui.add_space(4.0);
    theme::toggle_row(ui, &mut f.keep, "Keep the original pixels exactly", "the picture is pasted back; only the seam blends", true);
    ui.add_space(4.0);
    let tw = theme::tile_width(ui, 2);
    let (w, h) = f.picture_size();
    let (rw, rh) = f.result_size();
    let big = f.too_big();
    ui.horizontal(|ui| {
        theme::tile(ui, tw, "Tries", |ui| theme::stepper(ui, &mut f.tries, 1..=4));
        theme::tile(ui, tw, "Result", |ui| {
            ui.label(RichText::new(format!("{rw} × {rh}")).size(12.5).color(if big { *WARN } else { *TEXT }))
        });
    });
    ui.label(theme::weak(format!("from {w} × {h} · sizes snap to 32 px")));
    if big {
        ui.label(
            RichText::new("Over 2048 × 2048 pixels: Qwen-Image doesn't draw that big. Pick less, or upscale afterwards.")
                .size(11.5)
                .color(*WARN),
        );
    }
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio) {
    let f = &studio.pics.extend;
    crate::ws::footer_note(ui, "The picture goes on a bigger canvas; the new border is drawn, with the picture as its guide");
    let est = studio.runner.estimate_image(&job(studio, String::new(), 0)).times(f.tries);
    let ready = f.source.is_some() && !f.empty() && !f.too_big() && crate::ui::qwen_ready(studio);
    let label = format!("Extend · {} tr{}", f.tries, if f.tries == 1 { "y" } else { "ies" });
    if crate::ui::run_button(ui, &label, est, ready).clicked() {
        run(studio, false);
    }
}

/// One try as a job.
fn job(studio: &Studio, words: String, seed: u64) -> ImageJob {
    let f = &studio.pics.extend;
    let (steps, _, guidance) = super::recipe_draw(studio);
    ImageJob {
        tool: ImageTool::Extend,
        prompt: words,
        negative: super::negative_words(&f.negative, true),
        steps,
        cfg_scale: guidance,
        seed: Some(seed),
        source: f.source.as_ref().map(|s| s.file.clone()),
        margins: f.margins(),
        keep_outside: f.keep,
        ..Default::default()
    }
}

pub(super) fn run(studio: &mut Studio, one: bool) {
    let f = &studio.pics.extend;
    let Some(src) = f.source.clone() else { return };
    if f.empty() || f.too_big() {
        return studio.toast("Pick how far to extend the picture first (up to 2048 × 2048 pixels).", true);
    }
    // Empty: more of the same, in the words the picture was made from when it has them.
    let words = if f.sentence.trim().is_empty() {
        let base = super::words_of(&src.file).unwrap_or_default();
        let more = "The same scene goes on naturally past the edges, in the same style and light.";
        if base.is_empty() { more.to_string() } else { format!("{}. {more}", base.trim().trim_end_matches('.')) }
    } else {
        f.sentence.trim().to_string()
    };
    let base = random_seed() % 1_000_000;
    let tries = if one { 1 } else { f.tries };
    let jobs = (0..tries as u64).map(|k| job(studio, words.clone(), base + k)).collect();
    if let Some(id) = super::queue(studio, src.into.clone(), jobs) {
        if let Some(s) = studio.pics.extend.source.as_mut() {
            s.into = Some(id);
        }
        studio.pics.extend.view = View::After;
        studio.pics.extend.last_shown = None;
    }
}

// ------------------------------------------------------------------------------------------ canvas

pub(super) fn stage(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    a: &artlab_core::Asset,
    pic: Option<&(usize, PathBuf)>,
    task: Option<&(artlab_pipeline::TaskId, crate::state::TaskView)>,
    stage: egui::Rect,
) {
    sync(studio);
    let Some(src) = studio.pics.extend.source.clone() else {
        return super::canvas::picture(ui, studio, ctx, a, pic, task, stage);
    };
    let has_after = pic.is_some_and(|(_, p)| *p != src.file) || task.is_some();
    let mut view = if has_after { studio.pics.extend.view } else { View::Frame };
    match view {
        View::After => super::canvas::picture(ui, studio, ctx, a, pic, task, stage),
        View::Split => split(ui, studio, ctx, &src, pic, stage),
        View::Frame => frame(ui, studio, ctx, &src, stage),
    }
    if has_after {
        super::stage_switch(ui, stage, &mut view, &[(View::Frame, "Frame", ""), (View::After, "After", ""), (View::Split, "Split", "")]);
        studio.pics.extend.view = view;
    }
    if view != View::Frame {
        let drawing = task.is_some_and(|(_, t)| t.state == crate::state::TaskState::Running);
        super::work_on_this(ui, studio, stage, "Extend", &src, pic, drawing);
    }
}

/// The new frame with the picture inside it; its edges drag (Free).
fn frame(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, src: &Source, stage: egui::Rect) {
    ui.painter().rect_filled(stage, 12, *theme::PANEL);
    let f = &studio.pics.extend;
    let (w, h) = f.picture_size();
    let m = f.margins();
    let (tw, th) = (w + m.left + m.right, h + m.top + m.bottom);
    let area = stage.shrink2(vec2(60.0, 60.0));
    let k = (area.width() / tw as f32).min(area.height() / th as f32).min(1.0);
    let fr = egui::Rect::from_center_size(area.center(), vec2(tw as f32, th as f32) * k);
    let pr = egui::Rect::from_min_size(fr.min + vec2(m.left as f32, m.top as f32) * k, vec2(w as f32, h as f32) * k);
    // Hatching where the new area goes.
    let p = ui.painter().with_clip_rect(fr);
    p.rect_filled(fr, 4, *theme::HATCH);
    let mut x = fr.min.x - fr.height();
    while x < fr.max.x {
        p.line_segment([pos2(x, fr.max.y), pos2(x + fr.height(), fr.min.y)], Stroke::new(6.0, *CARD));
        x += 20.0;
    }
    if let Some(t) = thumb(ctx, &mut studio.textures, &src.file, 2048) {
        p.image(t.id(), pr, egui::Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
    }
    ui.painter().rect_stroke(fr, 4, Stroke::new(2.0, *ACCENT), egui::StrokeKind::Outside);
    for (v, at) in [
        (m.left, pos2((fr.min.x + pr.min.x) / 2.0, fr.center().y)),
        (m.right, pos2((fr.max.x + pr.max.x) / 2.0, fr.center().y)),
        (m.top, pos2(fr.center().x, (fr.min.y + pr.min.y) / 2.0)),
        (m.bottom, pos2(fr.center().x, (fr.max.y + pr.max.y) / 2.0)),
    ] {
        if v > 0 {
            ui.painter().text(at, Align2::CENTER_CENTER, format!("new · {v} px"), egui::FontId::proportional(12.0), *TEXT2);
        }
    }
    // Handles on the four edges: dragging one sets free margins.
    for (side, c) in [
        (Side::Left, pos2(fr.min.x, fr.center().y)),
        (Side::Right, pos2(fr.max.x, fr.center().y)),
        (Side::Top, pos2(fr.center().x, fr.min.y)),
        (Side::Bottom, pos2(fr.center().x, fr.max.y)),
    ] {
        let hr = egui::Rect::from_center_size(c, vec2(14.0, 14.0));
        let resp = ui.interact(hr.expand(6.0), ui.id().with(("extend-edge", side as u8)), Sense::drag());
        ui.painter().rect_filled(hr, 3, if resp.hovered() || resp.dragged() { *ACCENT } else { *TEXT });
        let f = &mut studio.pics.extend;
        if resp.drag_started() {
            f.drag = Some((side, f.margins()));
            f.zoom_out = false;
            f.shape = FREE;
        }
        if resp.dragged()
            && let Some((s, start)) = f.drag
            && s == side
        {
            let d = resp.total_drag_delta().unwrap_or_default() / k;
            let add = |v: u32, by: f32| (v as f32 + by).clamp(0.0, 2048.0).round() as u32;
            let mut m = start;
            match side {
                Side::Left => m.left = add(start.left, -d.x),
                Side::Right => m.right = add(start.right, d.x),
                Side::Top => m.top = add(start.top, -d.y),
                Side::Bottom => m.bottom = add(start.bottom, d.y),
            }
            f.free = m;
        }
        if resp.drag_stopped() {
            f.drag = None;
        }
        if resp.hovered() {
            ui.ctx().set_cursor_icon(if matches!(side, Side::Left | Side::Right) {
                egui::CursorIcon::ResizeHorizontal
            } else {
                egui::CursorIcon::ResizeVertical
            });
        }
    }
    let hint = "Drag the frame's edges, or pick a shape on the left";
    let g = ui.painter().layout_no_wrap(hint.into(), egui::FontId::proportional(11.5), *TEXT2);
    ui.painter().galley(stage.left_bottom() + vec2(14.0, -24.0), g, *TEXT2);
}

/// The source left of the line, the result right of it, both at the result's frame; dragging moves the line.
fn split(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, src: &Source, pic: Option<&(usize, PathBuf)>, stage: egui::Rect) {
    ui.painter().rect_filled(stage, 12, *theme::PANEL);
    let Some((_, after)) = pic else { return };
    let Some(at) = thumb(ctx, &mut studio.textures, after, 2048) else { return };
    let (aw, ah) = artlab_geo::picture::dimensions(after).unwrap_or((1, 1));
    let area = stage.shrink(24.0);
    let k = (area.width() / aw as f32).min(area.height() / ah as f32).min(1.0);
    let r = egui::Rect::from_center_size(area.center(), vec2(aw as f32, ah as f32) * k);
    let full = egui::Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    ui.painter().image(at.id(), r, full, Color32::WHITE);
    // The source where it sits in the result (from the record's margins), left of the line.
    let rec = artlab_core::provenance::Record::read(after);
    let ml = rec.as_ref().and_then(|r| r.settings["margins"][0].as_u64()).unwrap_or(0) as f32;
    let mt = rec.as_ref().and_then(|r| r.settings["margins"][1].as_u64()).unwrap_or(0) as f32;
    if let Some(st) = thumb(ctx, &mut studio.textures, &src.file, 2048) {
        let (sw, sh) = artlab_geo::picture::dimensions(&src.file).unwrap_or((1, 1));
        let sr = egui::Rect::from_min_size(r.min + vec2(ml, mt) * k, vec2(sw as f32, sh as f32) * k);
        let resp = ui.interact(stage, ui.id().with("pic-extend-split"), Sense::click_and_drag());
        let mid = theme::split_x(&resp, r, stage, &mut studio.split);
        let left = ui.painter().with_clip_rect(egui::Rect::from_min_max(r.min, pos2(mid, r.max.y)));
        left.rect_filled(r, 0, *theme::PANEL);
        left.image(st.id(), sr, full, Color32::WHITE);
        theme::split_line(ui.painter(), r, stage, mid);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_and_zoom() {
        let mut f = ExtendForm { source: None, ..Default::default() };
        // 1024² (no source: the default size) to 16:9, centred.
        assert_eq!(f.margins(), Margins { left: 398, top: 0, right: 398, bottom: 0 });
        assert_eq!(f.result_size(), (1824, 1024));
        f.anchor = (0, 1);
        assert_eq!(f.margins(), Margins { left: 0, top: 0, right: 796, bottom: 0 });
        f.zoom_out = true;
        f.zoom = 2.0;
        f.anchor = (1, 1);
        assert_eq!(f.margins(), Margins { left: 512, top: 512, right: 512, bottom: 512 });
        assert!(!f.too_big());
        f.zoom = 3.0;
        assert!(f.too_big());
    }
}
