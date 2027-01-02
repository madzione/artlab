//! Image › Inpaint (docs/image-studio.md, tool 03): redraw only a painted area. Several named masks per picture
//! (brush, eraser, lasso, box), quick masks from a BEN3 cut-out (Subject, Background) and Invert; the mask
//! goes to the pipeline's Inpaint, which uses the brush's method (docs/image-studio.md#engine: the picture with the area
//! greyed as the reference, the picture as the start, the mask; the sentence describes what goes there).

use std::path::PathBuf;

use artlab_pipeline::{ImageJob, ImageTool, TaskId, image_studio};
use bevy_egui::egui;
use egui::{Color32, Pos2, RichText, Sense, Stroke, pos2, vec2};
use image::{GrayImage, Luma};

use super::{Follow, Source};
use crate::fresh::What;
use crate::mask_overlay::MaskOverlay;
use crate::state::{Studio, TaskState};
use crate::theme::{self, ACCENT, CARD, LINE, TEXT, TEXT2, WARN, icon};
use crate::ui::{random_seed, thumb};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MaskTool {
    #[default]
    Brush,
    Eraser,
    Lasso,
    Box,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum View {
    #[default]
    Mask,
    Before,
    After,
    Split,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Quick {
    Subject,
    Background,
}

#[derive(Clone)]
pub struct NamedMask {
    pub name: String,
    /// White where the picture is redrawn, at the picture's own size.
    pub mask: GrayImage,
    /// Where it came from ("painted", "from the cut-out", a file).
    pub from: String,
    share: Option<f32>,
    pub(super) painted: bool,
}

impl NamedMask {
    pub(super) fn new(name: impl Into<String>, mask: GrayImage, from: impl Into<String>) -> Self {
        let painted = mask.pixels().any(|p| p.0[0] > 127);
        Self { name: name.into(), mask, from: from.into(), share: (!painted).then_some(0.0), painted }
    }

    fn refresh_painted(&mut self) {
        self.painted = self.mask.pixels().any(|p| p.0[0] > 127);
        self.share = (!self.painted).then_some(0.0);
    }

    /// The share of the picture painted (cached until the mask changes).
    fn share(&mut self) -> f32 {
        *self.share.get_or_insert_with(|| {
            let n = self.mask.pixels().filter(|p| p.0[0] > 127).count();
            n as f32 / (self.mask.width() as f32 * self.mask.height() as f32).max(1.0)
        })
    }
}

/// Over the picture, so the same in both themes.
const COLOURS: [Color32; 4] = [theme::EMBER, theme::DARK.info, theme::DARK.ok, theme::DARK.warn];

#[derive(Clone)]
pub struct InpaintForm {
    pub source: Option<Source>,
    last_shown: Option<PathBuf>,
    pub sentence: String,
    /// Words the redrawn area should stay away from (None: the field is closed).
    pub negative: Option<String>,
    pub masks: Vec<NamedMask>,
    pub active: usize,
    pub tool: MaskTool,
    /// Brush radius in picture pixels.
    pub radius: f32,
    pub soft_edge: f32,
    pub strength: f32,
    /// Outside the mask: kept exactly (true) or blended in.
    pub keep: bool,
    pub tries: u32,
    pub fixed_seed: bool,
    pub seed: u64,
    /// LoRA file (relative to the LoRA folder) → strength, for the ones switched on.
    pub loras: Vec<(String, f32)>,
    pub view: View,
    /// Masks before each change (which mask, and how it was).
    undo: Vec<(usize, GrayImage)>,
    last: Option<[f32; 2]>,
    lasso: Vec<[f32; 2]>,
    corner: Option<[f32; 2]>,
    overlay: MaskOverlay,
    /// A quick mask waiting for its BEN3 matte.
    pending: Option<(TaskId, PathBuf, Quick, std::time::Instant)>,
    /// Start-up hook: a sentence, a mask file and whether to run one try (`ARTLAB_INPAINT`,
    /// `ARTLAB_INPAINT_MASK`, `ARTLAB_RUN`).
    pub demo: Option<(String, Option<PathBuf>, bool)>,
}

impl Default for InpaintForm {
    fn default() -> Self {
        Self {
            source: None,
            last_shown: None,
            sentence: String::new(),
            negative: None,
            masks: Vec::new(),
            active: 0,
            tool: MaskTool::Brush,
            radius: 24.0,
            soft_edge: 4.0,
            strength: 0.9,
            keep: true,
            tries: 2,
            fixed_seed: false,
            seed: 42,
            loras: Vec::new(),
            view: View::Mask,
            undo: Vec::new(),
            last: None,
            lasso: Vec::new(),
            corner: None,
            overlay: MaskOverlay::default(),
            pending: None,
            demo: None,
        }
    }
}

/// The brush's radius at first, for a picture this big.
fn brush_radius(w: u32, h: u32) -> f32 {
    (w.max(h) as f32 / 40.0).max(6.0)
}

impl InpaintForm {
    /// Start over (docs/studio-ui.md#start-over) on the same picture: the sentence and the masks go, the settings become the defaults, or
    /// both.
    pub(crate) fn start_over(&mut self, what: What) {
        if what.inputs() {
            let kept_radius = self.radius;
            self.sentence.clear();
            self.negative = None;
            if let Some(src) = self.source.take() {
                self.pin(src);
                if !what.settings() {
                    self.radius = kept_radius;
                }
            }
        }
        if what.settings() {
            let d = Self::default();
            let (w, h) = self.size();
            self.radius = if self.source.is_some() { brush_radius(w, h) } else { d.radius };
            (self.tool, self.soft_edge, self.strength, self.keep, self.tries, self.fixed_seed, self.seed) =
                (d.tool, d.soft_edge, d.strength, d.keep, d.tries, d.fixed_seed, d.seed);
            self.loras.clear();
        }
    }

    /// A copy to go back to: without the strokes' Undo (big), and with a texture of its own.
    pub(crate) fn kept(&self) -> Self {
        Self { undo: Vec::new(), overlay: MaskOverlay::default(), ..self.clone() }
    }

    fn pin(&mut self, src: Source) {
        let (w, h) = artlab_geo::picture::dimensions(&src.file).unwrap_or((1024, 1024));
        self.masks = vec![NamedMask::new("Mask 1", GrayImage::new(w, h), "painted")];
        // The mask that made this version, kept beside it by the pipeline (docs/image-studio.md): offered again.
        let kept = src.file.with_extension("mask.png");
        if let Ok(m) = artlab_geo::picture::open(&kept) {
            let m = image::imageops::resize(&m.to_luma8(), w, h, image::imageops::FilterType::Triangle);
            self.masks.push(NamedMask::new("Used for this version", m, "kept beside it"));
        }
        self.active = 0;
        self.radius = brush_radius(w, h);
        self.undo.clear();
        self.lasso.clear();
        (self.last, self.corner, self.pending) = (None, None, None);
        self.view = View::Mask;
        self.overlay = MaskOverlay::default();
        self.source = Some(src);
    }

    /// Work on another version of the same picture: the sentence, settings and painted masks stay when it has
    /// the same size; "Used for this version" becomes the new version's own mask.
    fn move_to(&mut self, src: Source) {
        let same = artlab_geo::picture::dimensions(&src.file).ok() == Some(self.size()) && !self.masks.is_empty();
        self.last_shown = Some(src.file.clone());
        if !same {
            return self.pin(src);
        }
        const USED: &str = "Used for this version";
        let (w, h) = self.size();
        let kept = artlab_geo::picture::open(src.file.with_extension("mask.png"))
            .ok()
            .map(|m| image::imageops::resize(&m.to_luma8(), w, h, image::imageops::FilterType::Triangle));
        match (self.masks.iter().position(|m| m.name == USED), kept) {
            (Some(i), Some(m)) => self.masks[i] = NamedMask::new(USED, m, "kept beside it"),
            (None, Some(m)) => self.masks.push(NamedMask::new(USED, m, "kept beside it")),
            (Some(i), None) => {
                self.masks.remove(i);
                if self.masks.is_empty() {
                    self.masks.push(NamedMask::new("Mask 1", GrayImage::new(w, h), "painted"));
                }
                self.active = self.active.min(self.masks.len() - 1);
                self.undo.clear();
            }
            (None, None) => {}
        }
        self.lasso.clear();
        (self.last, self.corner, self.pending) = (None, None, None);
        self.view = View::Mask;
        self.overlay.touch();
        self.source = Some(src);
    }

    fn size(&self) -> (u32, u32) {
        self.masks.first().map_or((1, 1), |m| m.mask.dimensions())
    }

    fn change(&mut self) {
        if let Some(m) = self.masks.get(self.active) {
            self.undo.push((self.active, m.mask.clone()));
            if self.undo.len() > 30 {
                self.undo.remove(0);
            }
        }
    }

    fn touched(&mut self) {
        if let Some(m) = self.masks.get_mut(self.active) {
            m.refresh_painted();
            if m.from != "painted" && !m.from.ends_with("(changed)") {
                m.from = format!("{} (changed)", m.from);
            }
        }
        self.overlay.touch();
    }

    /// Delete a mask (never the last one); the active mask stays active when it is another one.
    fn delete(&mut self, i: usize) {
        if self.masks.len() < 2 || i >= self.masks.len() {
            return;
        }
        self.masks.remove(i);
        self.undo.clear();
        if i < self.active || self.active == self.masks.len() {
            self.active -= 1;
        }
        self.overlay.touch();
    }

    fn undo(&mut self) {
        if let Some((i, m)) = self.undo.pop()
            && let Some(nm) = self.masks.get_mut(i)
        {
            nm.mask = m;
            nm.refresh_painted();
            self.active = i;
            self.overlay.touch();
        }
    }

    fn add(&mut self, m: NamedMask) {
        self.masks.push(m);
        self.active = self.masks.len() - 1;
        self.view = View::Mask;
        self.overlay.touch();
    }

    fn painted(&self) -> bool {
        self.masks.get(self.active).is_some_and(|m| m.painted)
    }

    /// The active mask as a translucent texture.
    fn overlay(&mut self, ctx: &egui::Context) -> Option<egui::TextureHandle> {
        let m = self.masks.get(self.active)?;
        let c = COLOURS[self.active % COLOURS.len()];
        self.overlay
            .show(ctx, &m.mask, self.last.is_some(), |v| Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), (v as u32 * 140 / 255) as u8))
    }
}

/// A round brush along `from` → `to`.
fn stamp(mask: &mut GrayImage, from: [f32; 2], to: [f32; 2], r: f32, value: u8) {
    let (w, h) = (mask.width() as i64, mask.height() as i64);
    let len = (to[0] - from[0]).hypot(to[1] - from[1]);
    let steps = (len / (r * 0.25).max(1.0)).ceil().max(1.0) as usize;
    for k in 0..=steps {
        let t = k as f32 / steps as f32;
        let c = [from[0] + (to[0] - from[0]) * t, from[1] + (to[1] - from[1]) * t];
        let (x0, x1) = (((c[0] - r).floor() as i64).max(0), ((c[0] + r).ceil() as i64).min(w - 1));
        let (y0, y1) = (((c[1] - r).floor() as i64).max(0), ((c[1] + r).ceil() as i64).min(h - 1));
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (dx, dy) = (x as f32 + 0.5 - c[0], y as f32 + 0.5 - c[1]);
                if dx * dx + dy * dy <= r * r {
                    mask.put_pixel(x as u32, y as u32, Luma([value]));
                }
            }
        }
    }
}

/// Fill the inside of a closed outline (even-odd rule).
pub fn fill_polygon(mask: &mut GrayImage, pts: &[[f32; 2]], value: u8) {
    if pts.len() < 3 {
        return;
    }
    let (w, h) = mask.dimensions();
    let y0 = pts.iter().map(|p| p[1]).fold(f32::MAX, f32::min).floor().max(0.0) as u32;
    let y1 = (pts.iter().map(|p| p[1]).fold(f32::MIN, f32::max).ceil() as u32).min(h.saturating_sub(1));
    for y in y0..=y1 {
        let yc = y as f32 + 0.5;
        let mut xs: Vec<f32> = Vec::new();
        for i in 0..pts.len() {
            let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
            if (a[1] <= yc) != (b[1] <= yc) {
                xs.push(a[0] + (yc - a[1]) / (b[1] - a[1]) * (b[0] - a[0]));
            }
        }
        xs.sort_by(|a, b| a.total_cmp(b));
        for pair in xs.chunks(2) {
            if let [a, b] = pair {
                let (xa, xb) = ((a - 0.5).ceil().max(0.0) as u32, ((b - 0.5).floor().max(-1.0) as i64).min(w as i64 - 1));
                for x in xa as i64..=xb {
                    mask.put_pixel(x as u32, y, Luma([value]));
                }
            }
        }
    }
}

/// Keep up with the canvas, and pick up a finished matte.
pub(super) fn sync(studio: &mut Studio) {
    let f = &studio.pics.inpaint;
    match super::follow(studio, f.source.as_ref(), f.last_shown.as_ref()) {
        Follow::Same => {}
        Follow::Gone => studio.pics.inpaint.source = None,
        Follow::Repin(src) => {
            let f = &mut studio.pics.inpaint;
            f.last_shown = Some(src.file.clone());
            f.pin(src);
            if let Some((sentence, mask, go)) = f.demo.take() {
                f.sentence = sentence;
                match mask {
                    Some(m) if m.as_os_str() == "subject" => quick(studio, Quick::Subject),
                    Some(m) => load_mask(studio, &m),
                    None => {}
                }
                if go {
                    studio.pics.inpaint.tries = 1;
                    run(studio, true);
                }
            }
        }
        Follow::OtherVersion(p) => {
            studio.pics.inpaint.view = View::After;
            studio.pics.inpaint.last_shown = Some(p);
        }
        Follow::Picked(src) => studio.pics.inpaint.move_to(src),
        Follow::Back(p) => studio.pics.inpaint.last_shown = p,
    }
    if let Some((id, out, q, since)) = studio.pics.inpaint.pending.clone() {
        let state = studio.tasks.get(&id).map(|t| t.state.clone());
        match state {
            Some(TaskState::Done) | None if out.is_file() => {
                studio.pics.inpaint.pending = None;
                apply_matte(studio, &out, q);
            }
            Some(TaskState::Failed(_) | TaskState::Cancelled) => studio.pics.inpaint.pending = None,
            Some(TaskState::Done) => {
                studio.pics.inpaint.pending = None;
                studio.toast("The cut-out made no matte.", true);
            }
            // Not known yet (the queue's event comes a frame later), or gone without a matte.
            None if since.elapsed().as_secs() > 10 => studio.pics.inpaint.pending = None,
            _ => {}
        }
    }
}

fn apply_matte(studio: &mut Studio, matte: &std::path::Path, q: Quick) {
    let f = &mut studio.pics.inpaint;
    let Ok(img) = artlab_geo::picture::open(matte) else { return };
    let (w, h) = f.size();
    let rgba = img.to_rgba8();
    let rgba = if rgba.dimensions() == (w, h) { rgba } else { image::imageops::resize(&rgba, w, h, image::imageops::FilterType::Triangle) };
    let mut m = artlab_geo::studio::alpha_mask(&rgba);
    if q == Quick::Background {
        m.pixels_mut().for_each(|p| p.0[0] = 255 - p.0[0]);
    }
    let name = if q == Quick::Subject { "Subject" } else { "Background" };
    f.add(NamedMask::new(name, m, "from the cut-out"));
}

/// A quick mask: from the matte if it is there, else a BEN3 run on the GPU queue (under a second).
fn quick(studio: &mut Studio, q: Quick) {
    let Some(src) = studio.pics.inpaint.source.clone() else { return };
    let stem = src.file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let out = studio.runner.library().dir(&src.asset).join(".work").join(format!("matte-{stem}.png"));
    let fresh = |o: &std::path::Path| {
        let t = |p: &std::path::Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
        t(o).zip(t(&src.file)).is_some_and(|(a, b)| a >= b)
    };
    if fresh(&out) {
        return apply_matte(studio, &out, q);
    }
    std::fs::create_dir_all(out.parent().unwrap()).ok();
    std::fs::remove_file(&out).ok();
    match studio.runner.matte(&src.asset, &src.file, &out) {
        Ok(id) => studio.pics.inpaint.pending = Some((id, out, q, std::time::Instant::now())),
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}

/// A mask PNG of the person's, scaled to the picture, as a new mask.
pub(super) fn load_mask(studio: &mut Studio, path: &std::path::Path) {
    let f = &mut studio.pics.inpaint;
    let (w, h) = f.size();
    match artlab_geo::picture::open(path) {
        Ok(img) => {
            let g = img.to_luma8();
            let g = if g.dimensions() == (w, h) { g } else { image::imageops::resize(&g, w, h, image::imageops::FilterType::Triangle) };
            let name = path.file_stem().map_or("Loaded".into(), |s| s.to_string_lossy().into_owned());
            f.add(NamedMask::new(crate::ui::truncate(&name, 20), g, "from a file"));
        }
        Err(e) => studio.toast(format!("Couldn't read {}: {e}", path.display()), true),
    }
}

// ------------------------------------------------------------------------------------------- panel

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    sync(studio);
    theme::workspace_panel(
        ui,
        studio,
        icon::PAINT_BRUSH_BROAD,
        "Inpaint",
        "Paint the area to redraw and say what goes there. Only the painted area changes; outside it the picture keeps its pixels.",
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
    let src = studio.pics.inpaint.source.clone();
    super::source_card(ui, studio, ctx, src.as_ref(), "tries become its versions", "inpaints make a new one");
    if studio.pics.inpaint.source.is_none() {
        return;
    }
    ui.add_space(6.0);
    theme::section(ui, "What goes in the painted area?");
    theme::text_box(ui, &mut studio.pics.inpaint.sentence, "e.g. a red leather belt with a big golden buckle", 2);
    super::helper::row(ui, studio, ctx, crate::state::HelperFor::Inpaint);
    let f = &mut studio.pics.inpaint;
    ui.label(theme::weak(
        "Describe what goes there, not what to take away: naming the old thing brings it back. Put it under Leave out instead.",
    ));
    // Inpaint draws at the studio's guidance (above 1), so Leave out always counts.
    super::leave_out(ui, &mut f.negative, true);

    ui.add_space(8.0);
    theme::section(ui, "Masks");
    let mut pick = None;
    let mut drop = None;
    let n = f.masks.len();
    for i in 0..n {
        let on = i == f.active;
        let colour = COLOURS[i % COLOURS.len()];
        let share = f.masks[i].share();
        let m = &f.masks[i];
        let mut x_left = None;
        let resp = egui::Frame::new()
            .fill(*CARD)
            .corner_radius(10)
            .stroke(Stroke::new(1.0, if on { *ACCENT } else { *LINE }))
            .inner_margin(egui::Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::hover());
                    ui.painter().rect_filled(r, 4, colour);
                    ui.label(RichText::new(&m.name).size(13.0).color(if on { *TEXT } else { *TEXT2 }));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if n > 1 {
                            let x = ui
                                .add(egui::Button::new(RichText::new(icon::X).color(*TEXT2)).frame(false))
                                .on_hover_text("Delete this mask");
                            x_left = Some(x.rect.left());
                            if x.clicked() {
                                drop = Some(i);
                            }
                        }
                        let what = if m.from == "painted" { format!("painted · {:.0} %", share * 100.0) } else { m.from.clone() };
                        ui.label(theme::weak(what));
                    });
                });
            })
            .response;
        // The row picks the mask, up to its delete button: laid over the button it would take its clicks.
        let mut row = resp.rect;
        row.max.x = x_left.unwrap_or(row.max.x);
        if ui.interact(row, ui.id().with(("mask", i)), Sense::click()).clicked() {
            pick = Some(i);
        }
        ui.add_space(4.0);
    }
    if let Some(i) = pick {
        (f.active, f.view) = (i, View::Mask);
        f.overlay.touch();
    }
    if let Some(i) = drop {
        f.delete(i);
    }
    let painted = f.painted();
    let (mut new, mut load, mut save) = (false, false, false);
    ui.horizontal(|ui| {
        new = theme::button(ui, icon::PLUS, "New mask", true).clicked();
        load =
            theme::button(ui, icon::UPLOAD_SIMPLE, "Load…", true).on_hover_text("A mask PNG: white where the picture is redrawn").clicked();
        save = theme::button(ui, icon::DOWNLOAD_SIMPLE, "Save…", painted).on_hover_text("The active mask as a PNG").clicked();
    });
    if new {
        let (w, h) = f.size();
        // The first free number: after a delete, the count alone could name two masks the same.
        let name = (1..).map(|k| format!("Mask {k}")).find(|n| f.masks.iter().all(|m| m.name != *n)).unwrap();
        f.add(NamedMask::new(name, GrayImage::new(w, h), "painted"));
    }
    if load {
        crate::ui::pick_file(studio, crate::state::FilePurpose::LoadMask);
    }
    if save {
        save_mask(studio);
    }

    ui.add_space(8.0);
    theme::section(ui, "Quick masks");
    let waiting = studio.pics.inpaint.pending.is_some();
    ui.horizontal(|ui| {
        let w = (ui.available_width() - 12.0) / 3.0;
        for (label, hint, what) in [
            ("Subject", "The main subject, found by a BEN3 cut-out", Some(Quick::Subject)),
            ("Background", "Everything but the subject", Some(Quick::Background)),
            ("Invert", "Swap painted and not painted in the active mask", None),
        ] {
            let r = ui.add_enabled(!waiting, egui::Button::new(label).min_size(vec2(w, 30.0))).on_hover_text(hint);
            if r.clicked() {
                match what {
                    Some(q) => quick(studio, q),
                    None => {
                        let f = &mut studio.pics.inpaint;
                        f.change();
                        if let Some(m) = f.masks.get_mut(f.active) {
                            m.mask.pixels_mut().for_each(|p| p.0[0] = 255 - p.0[0]);
                        }
                        f.touched();
                    }
                }
            }
        }
    });
    ui.label(theme::weak(if waiting { "Finding the subject …" } else { "From a BEN3 cut-out, under a second." }));

    ui.add_space(8.0);
    let f = &mut studio.pics.inpaint;
    let (w, h) = f.size();
    let max = (w.max(h) as f32 / 6.0).max(8.0);
    theme::slider_row(ui, "Brush size", &format!("{:.0} px", f.radius * 2.0), &mut f.radius, 3.0..=max);
    theme::slider_row(ui, "Soft edge", &format!("{:.0} px", f.soft_edge), &mut f.soft_edge, 0.0..=48.0);
    theme::slider_row(ui, "How much may change", &format!("{:.2}", f.strength), &mut f.strength, 0.3..=1.0)
        .on_hover_text("Low keeps the area's colours and shapes; 1 draws it new.");
    ui.add_space(6.0);
    theme::section(ui, "Outside the mask");
    theme::segmented(ui, &mut f.keep, &[(true, "Kept exactly", ""), (false, "Blended in", "")]);
    ui.label(theme::weak("Kept exactly pastes the original pixels back. Blended in lets Qwen-Image smooth the edge."));
    ui.add_space(6.0);
    let tw = theme::tile_width(ui, 2);
    ui.horizontal(|ui| {
        theme::tile(ui, tw, "Tries", |ui| theme::stepper(ui, &mut f.tries, 1..=4));
        super::seed_tile(ui, tw, &mut f.fixed_seed, &mut f.seed);
    });
    let (dw, dh) = artlab_geo::studio::working_size(w, h, image_studio::WORK_PIXELS);
    ui.label(theme::weak(format!("Drawn at {dw} × {dh}")));
    if theme::fold(ui, "pic-inpaint-adv", "Advanced", false) {
        super::generate::loras(ui, studio, |s| &mut s.pics.inpaint.loras);
    }
}

fn save_mask(studio: &mut Studio) {
    let f = &studio.pics.inpaint;
    let (Some(src), Some(m)) = (&f.source, f.masks.get(f.active)) else { return };
    let tmp = studio.runner.library().dir(&src.asset).join(".work").join("mask-save.png");
    std::fs::create_dir_all(tmp.parent().unwrap()).ok();
    if let Err(e) = m.mask.save(&tmp) {
        return studio.toast(format!("Couldn't write the mask: {e}"), true);
    }
    let stem = src.file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let name = format!("{stem}-{}.png", m.name.to_lowercase().replace(' ', "-"));
    crate::ui::pick_file(studio, crate::state::FilePurpose::SaveAs { src: tmp, name, filter: ("PNG", &["png"]) });
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio) {
    let f = &studio.pics.inpaint;
    let seeds = super::seed_note(f.tries, f.fixed_seed, f.seed);
    crate::ws::footer_note(ui, &format!("{seeds} · keeps the original · each try becomes a new version"));
    let est = studio.runner.estimate_image(&job(studio, None, 0)).times(f.tries);
    let ready = f.source.is_some() && f.painted() && !f.sentence.trim().is_empty() && crate::ui::qwen_ready(studio);
    let label = format!("Inpaint · {} tr{}", f.tries, if f.tries == 1 { "y" } else { "ies" });
    let r = crate::ui::run_button(ui, &label, est, ready);
    let r = if !f.painted() { r.on_hover_text("Paint the area to redraw first.") } else { r };
    if r.clicked() {
        run(studio, false);
    }
}

/// One try as a job, with the painted area as a picture (none only to ask for its time).
fn job(studio: &Studio, mask: Option<PathBuf>, seed: u64) -> ImageJob {
    let f = &studio.pics.inpaint;
    let (_, steps, guidance) = super::recipe_draw(studio);
    ImageJob {
        tool: ImageTool::Inpaint,
        prompt: f.sentence.trim().to_string(),
        negative: super::negative_words(&f.negative, true),
        steps,
        cfg_scale: guidance,
        seed: Some(seed),
        source: f.source.as_ref().map(|s| s.file.clone()),
        mask,
        strength: f.strength,
        soft_edge: f.soft_edge,
        keep_outside: f.keep,
        loras: super::generate::picked_loras(&f.loras),
        ..Default::default()
    }
}

/// Queue the tries (or one more).
pub(super) fn run(studio: &mut Studio, one: bool) {
    let f = &studio.pics.inpaint;
    let Some(src) = f.source.clone() else { return };
    let Some(m) = f.masks.get(f.active) else { return };
    if f.sentence.trim().is_empty() || !f.painted() {
        return studio.toast("Paint the area and say what goes there first.", true);
    }
    let work = studio.runner.library().dir(&src.asset).join(".work");
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis());
    let path = work.join(format!("inpaint-mask-{stamp}.png"));
    if let Err(e) = std::fs::create_dir_all(&work).map_err(anyhow::Error::from).and_then(|_| Ok(m.mask.save(&path)?)) {
        return studio.toast(format!("Couldn't save the mask: {e:#}"), true);
    }
    let seeds = super::run_seeds(f.tries, f.fixed_seed, f.seed, one, random_seed());
    let tries = seeds.len() as u64;
    let jobs = seeds.into_iter().map(|s| job(studio, Some(path.clone()), s)).collect();
    if let Some(id) = super::queue(studio, src.into.clone(), jobs) {
        if !one && studio.pics.inpaint.fixed_seed {
            studio.pics.inpaint.seed += tries;
        }
        if let Some(s) = studio.pics.inpaint.source.as_mut() {
            s.into = Some(id);
        }
        studio.pics.inpaint.view = View::After;
        studio.pics.inpaint.last_shown = None;
    }
}

// ------------------------------------------------------------------------------------------ canvas

pub(super) fn stage(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    a: &artlab_core::Asset,
    pic: Option<&(usize, PathBuf)>,
    task: Option<&(TaskId, crate::state::TaskView)>,
    stage: egui::Rect,
) {
    sync(studio);
    let Some(src) = studio.pics.inpaint.source.clone() else {
        return super::canvas::picture(ui, studio, ctx, a, pic, task, stage);
    };
    let has_after = pic.is_some_and(|(_, p)| *p != src.file) || task.is_some();
    let mut view = studio.pics.inpaint.view;
    if !has_after && matches!(view, View::After | View::Split) {
        view = View::Mask;
    }
    if view == View::After {
        super::canvas::picture(ui, studio, ctx, a, pic, task, stage);
    } else {
        ui.painter().rect_filled(stage, 12, *theme::PANEL);
        let resp = ui.interact(stage, ui.id().with("pic-inpaint-stage"), Sense::click_and_drag());
        let Some(tex) = thumb(ctx, &mut studio.textures, &src.file, 2048) else { return };
        let px = artlab_geo::picture::dimensions(&src.file).map_or(tex.size_vec2(), |(w, h)| vec2(w as f32, h as f32));
        let r = super::canvas::view(ui, studio, &resp, stage, px);
        let clip = ui.painter().with_clip_rect(stage.shrink(1.0));
        let full = egui::Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
        clip.image(tex.id(), r, full, Color32::WHITE);
        match view {
            View::Split => {
                if let Some((_, p)) = pic.filter(|(_, p)| *p != src.file)
                    && let Some(at) = thumb(ctx, &mut studio.textures, p, 2048)
                {
                    let mid = theme::split_x(&resp, r, stage, &mut studio.split);
                    clip.with_clip_rect(egui::Rect::from_min_max(pos2(mid, r.min.y), r.max).intersect(stage)).image(
                        at.id(),
                        r,
                        full,
                        Color32::WHITE,
                    );
                    theme::split_line(&clip, r, stage, mid);
                }
            }
            View::Mask => {
                if let Some(o) = studio.pics.inpaint.overlay(ctx) {
                    clip.image(o.id(), r, full, Color32::WHITE);
                }
                paint(ui, studio, &resp, r, px, &clip);
                palette(ui, studio, stage);
                let hint = "Left-drag paints · middle-drag moves · scroll zooms";
                let g = ui.painter().layout_no_wrap(hint.into(), egui::FontId::proportional(11.5), *TEXT2);
                ui.painter().galley(stage.left_bottom() + vec2(14.0, -24.0), g, *TEXT2);
            }
            _ => {}
        }
    }
    let mut choices = vec![(View::Mask, "Mask", ""), (View::Before, "Before", "")];
    if has_after {
        choices.extend([(View::After, "After", ""), (View::Split, "Split", "")]);
    }
    super::stage_switch(ui, stage, &mut view, &choices);
    studio.pics.inpaint.view = view;
    if matches!(view, View::After | View::Split) {
        let drawing = task.is_some_and(|(_, t)| t.state == TaskState::Running);
        super::work_on_this(ui, studio, stage, "Inpaint", &src, pic, drawing);
    }
}

fn paint(ui: &mut egui::Ui, studio: &mut Studio, resp: &egui::Response, r: egui::Rect, px: egui::Vec2, painter: &egui::Painter) {
    let to_px = |p: Pos2| [(p.x - r.min.x) / r.width() * px.x, (p.y - r.min.y) / r.height() * px.y];
    let to_screen = |p: [f32; 2]| pos2(r.min.x + p[0] / px.x * r.width(), r.min.y + p[1] / px.y * r.height());
    let f = &mut studio.pics.inpaint;
    let started = resp.drag_started_by(egui::PointerButton::Primary);
    let dragging = resp.dragged_by(egui::PointerButton::Primary);
    let stopped = resp.drag_stopped_by(egui::PointerButton::Primary);
    let pointer = resp.interact_pointer_pos().map(to_px);
    if started {
        f.change();
    }
    match f.tool {
        MaskTool::Brush | MaskTool::Eraser => {
            if (started || dragging)
                && let Some(here) = pointer
            {
                if f.last != Some(here) {
                    let from = f.last.unwrap_or(here);
                    let (rad, v) = (f.radius, if f.tool == MaskTool::Eraser { 0 } else { 255 });
                    if let Some(m) = f.masks.get_mut(f.active) {
                        stamp(&mut m.mask, from, here, rad, v);
                    }
                    f.last = Some(here);
                    f.touched();
                }
            } else {
                f.last = None;
            }
            if let Some(h) = resp.hover_pos() {
                painter.circle_stroke(h, f.radius / px.x * r.width(), Stroke::new(1.5, theme::OVER));
                ui.ctx().set_cursor_icon(egui::CursorIcon::None);
            }
        }
        MaskTool::Lasso => {
            if (started || dragging)
                && let Some(here) = pointer
            {
                let far = f.lasso.last().is_none_or(|l| (l[0] - here[0]).hypot(l[1] - here[1]) > 2.0 * px.x / r.width());
                if far {
                    f.lasso.push(here);
                }
            }
            if f.lasso.len() > 1 {
                let mut pts: Vec<Pos2> = f.lasso.iter().map(|p| to_screen(*p)).collect();
                pts.push(pts[0]);
                painter.add(egui::Shape::dashed_line(&pts, Stroke::new(1.5, theme::OVER), 6.0, 4.0));
            }
            if stopped {
                let pts = std::mem::take(&mut f.lasso);
                if let Some(m) = f.masks.get_mut(f.active) {
                    fill_polygon(&mut m.mask, &pts, 255);
                }
                f.touched();
            }
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        }
        MaskTool::Box => {
            if started {
                f.corner = pointer;
            }
            if let (Some(a), Some(b)) = (f.corner, pointer.filter(|_| dragging || stopped)) {
                let rect = egui::Rect::from_two_pos(to_screen(a), to_screen(b));
                painter.add(egui::Shape::dashed_line(
                    &[rect.left_top(), rect.right_top(), rect.right_bottom(), rect.left_bottom(), rect.left_top()],
                    Stroke::new(1.5, theme::OVER),
                    6.0,
                    4.0,
                ));
                if stopped {
                    let pts = [a, [b[0], a[1]], b, [a[0], b[1]]];
                    if let Some(m) = f.masks.get_mut(f.active) {
                        fill_polygon(&mut m.mask, &pts, 255);
                    }
                    f.corner = None;
                    f.touched();
                }
            }
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        }
    }
    if ui.ctx().memory(|m| m.focused().is_none()) && ui.input(|i| i.modifiers.command && i.key_pressed(egui::Key::Z)) {
        f.undo();
    }
}

fn palette(ui: &mut egui::Ui, studio: &mut Studio, stage: egui::Rect) {
    let pal = egui::Rect::from_min_size(stage.min + vec2(12.0, 60.0), vec2(46.0, 320.0));
    let mut subject = false;
    ui.scope_builder(egui::UiBuilder::new().max_rect(pal), |ui| {
        theme::float().inner_margin(egui::Margin::same(5)).corner_radius(14).show(ui, |ui| {
            ui.vertical_centered(|ui| {
                let f = &mut studio.pics.inpaint;
                for (tool, glyph, hint) in [
                    (MaskTool::Brush, icon::PAINT_BRUSH, "Brush: paint the area to redraw"),
                    (MaskTool::Eraser, icon::ERASER, "Eraser"),
                    (MaskTool::Lasso, icon::LASSO, "Lasso: draw round an area to fill it"),
                    (MaskTool::Box, icon::SELECTION, "Box: drag a rectangle"),
                ] {
                    if theme::icon_button(ui, glyph, f.tool == tool, hint).clicked() {
                        f.tool = tool;
                    }
                }
                ui.add_space(4.0);
                if theme::icon_button(ui, icon::USER_FOCUS, false, "Subject: a new mask from a BEN3 cut-out").clicked() {
                    subject = true;
                }
                if theme::icon_button(ui, icon::ARROW_COUNTER_CLOCKWISE, false, "Undo (Ctrl+Z)").clicked() {
                    f.undo();
                }
                if theme::icon_button(ui, icon::TRASH, false, "Clear the active mask").clicked() {
                    f.change();
                    if let Some(m) = f.masks.get_mut(f.active) {
                        m.mask.pixels_mut().for_each(|p| p.0[0] = 0);
                    }
                    f.touched();
                }
            });
        });
    });
    if subject && studio.pics.inpaint.pending.is_none() {
        quick(studio, Quick::Subject);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deleting_a_mask_keeps_the_active_one() {
        let mask = |n: &str| NamedMask::new(n, GrayImage::new(4, 4), "painted");
        let mut f = InpaintForm { masks: vec![mask("a"), mask("b"), mask("c")], active: 1, ..Default::default() };
        f.delete(0);
        assert_eq!((f.masks.len(), f.masks[f.active].name.as_str()), (2, "b"));
        f.delete(1);
        assert_eq!((f.masks.len(), f.masks[f.active].name.as_str()), (1, "b"));
        f.delete(0);
        assert_eq!(f.masks.len(), 1);
    }

    #[test]
    fn lasso_fills_its_inside() {
        let mut m = GrayImage::new(100, 100);
        fill_polygon(&mut m, &[[10.0, 10.0], [90.0, 10.0], [90.0, 50.0], [10.0, 50.0]], 255);
        assert_eq!(m.get_pixel(50, 30).0[0], 255);
        assert_eq!(m.get_pixel(50, 60).0[0], 0);
        assert_eq!(m.pixels().filter(|p| p.0[0] == 255).count(), 80 * 40);
        let mut t = GrayImage::new(50, 50);
        fill_polygon(&mut t, &[[0.0, 0.0], [50.0, 0.0], [0.0, 50.0]], 255);
        assert_eq!((t.get_pixel(5, 5).0[0], t.get_pixel(45, 45).0[0]), (255, 0));
    }

    #[test]
    fn an_inpaint_draws_with_its_loras() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = crate::state::tests::studio_in(dir.path());
        s.pics.inpaint.sentence = "a red belt".into();
        s.pics.inpaint.fixed_seed = true;
        s.pics.inpaint.seed = 888;
        s.pics.inpaint.loras = vec![("leather.safetensors".into(), 0.9)];
        let j = job(&s, None, 888);
        assert_eq!(j.seed, Some(888));
        assert_eq!(j.loras.iter().map(|l| (l.path.as_str(), l.multiplier)).collect::<Vec<_>>(), [("leather.safetensors", 0.9)]);
        assert_eq!(super::super::run_seeds(2, s.pics.inpaint.fixed_seed, s.pics.inpaint.seed, false, 999), vec![888, 889]);
        assert_eq!(super::super::run_seeds(2, s.pics.inpaint.fixed_seed, s.pics.inpaint.seed, true, 1_000_123), vec![123]);
        let mut inputs = s.pics.inpaint.clone();
        inputs.start_over(What::Inputs);
        assert_eq!((inputs.loras.len(), inputs.fixed_seed, inputs.seed), (1, true, 888));
        let mut settings = s.pics.inpaint.clone();
        settings.start_over(What::Settings);
        assert!(settings.loras.is_empty() && !settings.fixed_seed && settings.seed == 42);
    }
}
