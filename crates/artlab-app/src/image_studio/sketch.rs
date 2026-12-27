//! Sketch-to-image inside Image › Generate (docs/image-studio.md): draw a rough sketch right on the
//! stage (freehand pen, straight lines, boxes, ellipses, eraser, colours) or load one from a file or
//! the Library, then let Qwen-Image 2.1 render it into a finished picture matching the description.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use artlab_core::Asset;
use artlab_geo::sketch::{self, DEFAULT_WIDTH, MAX_WIDTH, MIN_WIDTH, PALETTE, PAPER, SketchDoc, SketchShape, SketchTool, Stroke};
use artlab_pipeline::{SketchFollow, image_studio};
use bevy_egui::egui;
use egui::{Color32, Pos2, Rect, RichText, Sense, Stroke as EguiStroke, pos2, vec2};

use super::generate::SHAPES;
use crate::state::{FilePurpose, Studio, TaskState};
use crate::theme::{self, ACCENT, LINE, PANEL, SKETCH_PAPER, TEXT, TEXT2, icon};
use crate::ui::{thumb, truncate};

static NEXT_SEQ: AtomicU64 = AtomicU64::new(1);

/// Quick brush sizes in the canvas toolbar (fraction of the shorter canvas side).
const SIZE_PRESETS: [(&str, f32, f32); 3] = [("Fine", 0.005, 3.0), ("Medium", 0.012, 5.5), ("Broad", 0.032, 8.5)];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SketchView {
    #[default]
    Sketch,
    Result,
    Split,
}

#[derive(Clone)]
pub struct SketchState {
    /// Whether Generate is guided by a sketch.
    pub on: bool,
    /// Drawn strokes in normalized `[0, 1] × [0, 1]` coordinates.
    pub strokes: Vec<Stroke>,
    undo: Vec<Vec<Stroke>>,
    redo: Vec<Vec<Stroke>>,
    /// Optional base sketch picture (from disk or the Library), drawn underneath `strokes`.
    pub base: Option<PathBuf>,
    pub tool: SketchTool,
    /// Active ink colour (RGB).
    pub colour: [u8; 3],
    /// Brush width as a fraction of the shorter canvas side.
    pub width: f32,
    /// Fill boxes and circles instead of stroking their outlines.
    pub filled: bool,
    /// How closely Qwen-Image 2.1 follows the sketch.
    pub follow: SketchFollow,
    /// Stroke currently being dragged out.
    drawing: Option<Stroke>,
    /// Stage view when a result exists beside the sketch.
    pub view: SketchView,
}

impl Default for SketchState {
    fn default() -> Self {
        Self {
            on: false,
            strokes: Vec::new(),
            undo: Vec::new(),
            redo: Vec::new(),
            base: None,
            tool: SketchTool::Pen,
            colour: PALETTE[0].1,
            width: DEFAULT_WIDTH,
            filled: false,
            follow: SketchFollow::Balanced,
            drawing: None,
            view: SketchView::Sketch,
        }
    }
}

impl SketchState {
    /// Whether anything has been drawn or loaded onto the sketch pad.
    pub fn has_content(&self) -> bool {
        !self.strokes.is_empty() || self.base.is_some()
    }

    /// Whether the next Generate run sends a sketch to Qwen-Image 2.1.
    pub fn active(&self) -> bool {
        self.on && self.has_content()
    }

    /// Clear drawn strokes and base picture while keeping Sketch mode and tool settings (Start over › Inputs).
    pub fn clear_inputs(&mut self) {
        self.strokes.clear();
        self.undo.clear();
        self.redo.clear();
        self.base = None;
        self.drawing = None;
    }

    /// Reset sketch tool/follow settings while keeping the drawing itself (Start over › Settings).
    pub fn reset_settings(&mut self) {
        let d = Self::default();
        self.tool = d.tool;
        self.colour = d.colour;
        self.width = d.width;
        self.filled = d.filled;
        self.follow = d.follow;
    }

    /// Load a sketch file (from disk or the Library) onto the pad.
    pub fn load_base(&mut self, path: PathBuf) {
        self.on = true;
        self.base = Some(path);
        self.strokes.clear();
        self.undo.clear();
        self.redo.clear();
        self.drawing = None;
        self.view = SketchView::Sketch;
    }

    /// Restore the sketch kept beside a generated version (New version / More like this).
    pub fn load_version(&mut self, pic_path: &Path, follow: Option<SketchFollow>) {
        let json_path = pic_path.with_extension("sketch.json");
        let png_path = pic_path.with_extension("sketch.png");
        if let Ok(bytes) = std::fs::read(&json_path)
            && let Ok(doc) = serde_json::from_slice::<SketchDoc>(&bytes)
        {
            self.on = true;
            self.strokes = doc.strokes;
            self.base = doc.base.filter(|p| p.is_file());
            if self.base.is_none() && self.strokes.is_empty() && png_path.is_file() {
                self.base = Some(png_path);
            }
            self.undo.clear();
            self.redo.clear();
            self.drawing = None;
            if let Some(f) = follow {
                self.follow = f;
            }
            return;
        }
        if png_path.is_file() {
            self.on = true;
            self.strokes.clear();
            self.base = Some(png_path);
            self.undo.clear();
            self.redo.clear();
            self.drawing = None;
            if let Some(f) = follow {
                self.follow = f;
            }
            return;
        }
        self.on = false;
        self.clear_inputs();
    }

    fn push_undo(&mut self) {
        self.undo.push(self.strokes.clone());
        if self.undo.len() > 50 {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    pub fn undo(&mut self) {
        if let Some(prev) = self.undo.pop() {
            self.redo.push(std::mem::replace(&mut self.strokes, prev));
            self.drawing = None;
        }
    }

    pub fn redo(&mut self) {
        if let Some(next) = self.redo.pop() {
            self.undo.push(std::mem::replace(&mut self.strokes, next));
            self.drawing = None;
        }
    }

    pub fn clear_strokes(&mut self) {
        if !self.strokes.is_empty() {
            self.push_undo();
            self.strokes.clear();
            self.drawing = None;
        }
    }

    /// Render the sketch to a unique PNG (and `.json` doc beside it) in `dir`, capped to ~1 MP.
    pub fn export(&self, dir: &Path, w: u32, h: u32) -> anyhow::Result<PathBuf> {
        std::fs::create_dir_all(dir)?;
        let (rw, rh) = artlab_geo::studio::working_size(w.max(256), h.max(256), image_studio::WORK_PIXELS);
        let base = match &self.base {
            Some(p) => Some(artlab_geo::picture::open(p)?.to_rgba8()),
            None => None,
        };
        let rendered = sketch::render(rw, rh, base.as_ref(), &self.strokes);
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis());
        let seq = NEXT_SEQ.fetch_add(1, Ordering::Relaxed);
        let png = dir.join(format!("sketch-{stamp}-{seq}.png"));
        rendered.save(&png)?;
        let doc = SketchDoc { base: self.base.clone(), strokes: self.strokes.clone() };
        std::fs::write(png.with_extension("json"), serde_json::to_vec_pretty(&doc)?)?;
        Ok(png)
    }

    fn summary(&self) -> String {
        let n = self.strokes.len();
        let strokes = match n {
            0 => String::new(),
            1 => "1 stroke".into(),
            _ => format!("{n} strokes"),
        };
        match (&self.base, strokes.is_empty()) {
            (Some(_), true) => "from picture".into(),
            (Some(_), false) => format!("picture + {strokes}"),
            (None, true) => "blank canvas".into(),
            (None, false) => strokes,
        }
    }
}

/// Snap Generate's Shape to the closest match for a picture's aspect ratio.
pub(crate) fn snap_shape(studio: &mut Studio, path: &Path) {
    let Some((w, h, _)) = studio.meta.image_info(path) else { return };
    if w == 0 || h == 0 {
        return;
    }
    let ratio = w as f64 / h as f64;
    if let Some(best) = (0..SHAPES.len()).min_by_key(|&i| {
        let (_, sw, sh) = SHAPES[i];
        ((sw as f64 / sh as f64 - ratio).abs() * 1000.0) as i64
    }) {
        studio.pics.form.shape = best;
    }
}

/// Load a picked sketch file into Generate and match its shape.
pub(crate) fn load_file(studio: &mut Studio, path: PathBuf) {
    snap_shape(studio, &path);
    studio.pics.form.sketch.load_base(path);
}

// ------------------------------------------------------------------------------------------- panel

/// The Sketch section inside Image › Generate's left panel.
pub(super) fn section(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    ui.add_space(6.0);
    theme::section(ui, "Sketch");
    let was_on = studio.pics.form.sketch.on;
    theme::toggle_row(ui, &mut studio.pics.form.sketch.on, "Guide with a sketch", "draw on the canvas or load a picture", true);
    if !was_on && studio.pics.form.sketch.on {
        studio.pics.form.sketch.view = SketchView::Sketch;
    }
    if !studio.pics.form.sketch.on {
        return;
    }

    ui.add_space(4.0);
    theme::segmented(
        ui,
        &mut studio.pics.form.sketch.follow,
        &[
            (SketchFollow::Loose, "Loose", "rough layout"),
            (SketchFollow::Balanced, "Balanced", "composition"),
            (SketchFollow::Close, "Close", "lines & shapes"),
        ],
    );

    ui.add_space(6.0);
    if let Some(base) = studio.pics.form.sketch.base.clone() {
        let mut clear_base = false;
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                if let Some(t) = thumb(ctx, &mut studio.textures, &base, 128) {
                    ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(38.0, 38.0)).corner_radius(6));
                }
                let name = base.file_name().map_or_else(|| "sketch".into(), |n| n.to_string_lossy().into_owned());
                ui.vertical(|ui| {
                    ui.label(RichText::new(truncate(&name, 24)).font(theme::medium(12.5)).color(*TEXT));
                    ui.label(theme::weak(studio.pics.form.sketch.summary()));
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if theme::icon_button(ui, icon::X, false, "Remove the base picture").clicked() {
                        clear_base = true;
                    }
                });
            });
        });
        if clear_base {
            studio.pics.form.sketch.base = None;
        }
        ui.add_space(4.0);
    }

    let mut save_sketch = false;
    ui.horizontal_wrapped(|ui| {
        if theme::button(ui, icon::UPLOAD_SIMPLE, "From a file…", true)
            .on_hover_text("Load a sketch or line drawing from disk (PNG, JPEG, WebP)")
            .clicked()
        {
            crate::ui::pick_file(studio, FilePurpose::LoadSketch);
        }
        let lib_btn =
            theme::button(ui, icon::IMAGES, "From Library", true).on_hover_text("Use a picture from the Library as the starting sketch");
        let lib = studio.runner.library();
        let all: Vec<(Asset, PathBuf)> = studio
            .assets
            .iter()
            .filter_map(|o| o.current(artlab_core::plan::Step::Picture).map(|r| (o.clone(), lib.abs(o, r))))
            .take(40)
            .collect();
        let mut picked: Option<PathBuf> = None;
        egui::Popup::menu(&lib_btn).show(|ui| {
            ui.set_min_width(240.0);
            egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                for (o, p) in &all {
                    let r = ui.horizontal(|ui| {
                        if let Some(t) = thumb(ctx, &mut studio.textures, p, 128) {
                            ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(24.0, 24.0)).corner_radius(4));
                        }
                        let on = studio.pics.form.sketch.base.as_ref() == Some(p);
                        ui.selectable_label(on, format!("{}  ·  {}", truncate(&o.name, 24), o.want.label()))
                    });
                    crate::ui::peek_row(&r, ctx, &mut studio.textures, p);
                    if r.inner.clicked() {
                        picked = Some(p.clone());
                    }
                }
                if all.is_empty() {
                    ui.label(theme::weak("No pictures in the Library yet"));
                }
            });
        });
        if let Some(p) = picked {
            load_file(studio, p);
        }
        if studio.pics.form.sketch.has_content() && theme::icon_button(ui, icon::FLOPPY_DISK, false, "Save the sketch as a PNG").clicked() {
            save_sketch = true;
        }
    });

    if save_sketch {
        let (w, h) = studio.pics.form.size();
        let dir = studio.runner.library().sketch_work();
        match studio.pics.form.sketch.export(&dir, w, h) {
            Ok(tmp) => crate::ui::pick_file(studio, FilePurpose::SaveAs { src: tmp, name: "sketch.png".into(), filter: ("PNG", &["png"]) }),
            Err(e) => studio.toast(format!("Couldn't render the sketch: {e:#}"), true),
        }
    }

    if !studio.pics.form.sketch.has_content() {
        ui.add_space(2.0);
        ui.label(theme::weak(
            "Draw on the canvas in the middle, or load a sketch above. Without a sketch, Generate draws from the words alone.",
        ));
    } else if studio.pics.form.sketch.base.is_none() {
        ui.add_space(2.0);
        ui.label(theme::weak(format!("{} · draw on the canvas in the middle", studio.pics.form.sketch.summary())));
    }
}

// ------------------------------------------------------------------------------------------ canvas

/// The center stage in Generate while Sketch is switched on. Works even when the Library has no
/// picture open yet (`a` is `None`).
pub(super) fn stage(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    a: Option<&Asset>,
    pic: Option<&(usize, PathBuf)>,
    task: Option<&(artlab_pipeline::TaskId, crate::state::TaskView)>,
    stage: Rect,
) {
    let has_result = a.is_some() && (pic.is_some() || task.is_some());
    let mut view = studio.pics.form.sketch.view;
    if !has_result {
        view = SketchView::Sketch;
    } else if view == SketchView::Split && pic.is_none() {
        view = SketchView::Result;
    }

    if view == SketchView::Result
        && let Some(asset) = a
    {
        super::canvas::picture(ui, studio, ctx, asset, pic, task, stage);
    } else {
        ui.painter().rect_filled(stage, 12, *PANEL);
        let resp = ui.interact(stage, ui.id().with("pic-sketch-stage"), Sense::click_and_drag());
        let (cw, ch) = studio.pics.form.size();
        let px = vec2(cw as f32, ch as f32);
        let r = super::canvas::view(ui, studio, &resp, stage, px);
        let clip = ui.painter().with_clip_rect(stage.shrink(1.0));
        // Paper sheet + crisp border.
        clip.rect_filled(r, 4, SKETCH_PAPER);
        clip.rect_stroke(r, 4, EguiStroke::new(1.0, *LINE), egui::StrokeKind::Outside);
        // Base sketch image (aspect-fitted inside the paper rect, matching `sketch::render`).
        let paper_clip = ui.painter().with_clip_rect(r.intersect(stage.shrink(1.0)));
        if let Some(base) = studio.pics.form.sketch.base.clone()
            && let Some(tex) = thumb(ctx, &mut studio.textures, &base, 2048)
        {
            let (bw, bh) = studio.meta.image_info(&base).map_or_else(
                || {
                    let s = tex.size_vec2();
                    (s.x.max(1.0), s.y.max(1.0))
                },
                |(w, h, _)| (w.max(1) as f32, h.max(1) as f32),
            );
            let scale = (r.width() / bw).min(r.height() / bh);
            let fit = Rect::from_center_size(r.center(), vec2(bw * scale, bh * scale));
            let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
            paper_clip.image(tex.id(), fit, uv, SKETCH_PAPER);
        }
        draw_strokes(&paper_clip, &studio.pics.form.sketch, r);

        if view == SketchView::Split
            && let Some((_, p)) = pic
            && let Some(at) = thumb(ctx, &mut studio.textures, p, 2048)
        {
            let mid = theme::split_x(&resp, r, stage, &mut studio.split);
            let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
            clip.with_clip_rect(Rect::from_min_max(pos2(mid, r.min.y), r.max).intersect(stage)).image(at.id(), r, uv, SKETCH_PAPER);
            theme::split_line(&clip, r, stage, mid);
        } else {
            let pal = palette_rect(stage);
            interact_draw(ui, studio, ctx, &resp, r, pal, &paper_clip);
            palette(ui, studio, pal);
            let hint = "Left-drag draws · middle-drag moves · scroll zooms · [ ] size · Ctrl+Z undo";
            let g = ui.painter().layout_no_wrap(hint.into(), egui::FontId::proportional(11.5), *TEXT2);
            ui.painter().galley(stage.left_bottom() + vec2(14.0, -24.0), g, *TEXT2);
        }

        if let Some((_, t)) = task {
            let text = if t.state == TaskState::Queued { "Waiting for the GPU" } else { "Drawing …" };
            let g = ui.painter().layout_no_wrap(text.into(), theme::medium(12.0), theme::OVER);
            let lab = Rect::from_min_size(pos2(stage.max.x - g.size().x - 28.0, stage.min.y + 12.0), g.size() + vec2(16.0, 10.0));
            ui.painter().rect_filled(lab, 8, theme::shade(200));
            ui.painter().galley(lab.min + vec2(8.0, 5.0), g, theme::OVER);
        }
    }

    if has_result {
        let mut choices = vec![(SketchView::Sketch, "Sketch", ""), (SketchView::Result, "Result", "")];
        if pic.is_some() {
            choices.push((SketchView::Split, "Split", ""));
        }
        super::stage_switch(ui, stage, &mut view, &choices);
        studio.pics.form.sketch.view = view;
    }
}

fn palette_rect(stage: Rect) -> Rect {
    Rect::from_min_size(stage.min + vec2(12.0, 56.0), vec2(58.0, 490.0))
}

fn colour32(rgb: [u8; 3]) -> Color32 {
    Color32::from_rgb(rgb[0], rgb[1], rgb[2])
}

fn to_screen(r: Rect, p: [f32; 2]) -> Pos2 {
    pos2(r.min.x + p[0] * r.width(), r.min.y + p[1] * r.height())
}

fn draw_strokes(painter: &egui::Painter, s: &SketchState, r: Rect) {
    let short = r.width().min(r.height());
    for st in s.strokes.iter().chain(s.drawing.iter()) {
        let col = colour32(st.colour);
        let lw = (st.width.clamp(MIN_WIDTH, MAX_WIDTH) * short).max(1.5);
        let stroke = EguiStroke::new(lw, col);
        match &st.shape {
            SketchShape::Pen { points } => {
                if points.len() == 1 {
                    painter.circle_filled(to_screen(r, points[0]), lw / 2.0, col);
                } else if points.len() > 1 {
                    let pts: Vec<Pos2> = points.iter().map(|p| to_screen(r, *p)).collect();
                    painter.add(egui::Shape::line(pts, stroke));
                }
            }
            SketchShape::Line { from, to } => {
                painter.line_segment([to_screen(r, *from), to_screen(r, *to)], stroke);
            }
            SketchShape::Box { a, b } => {
                let rect = Rect::from_two_pos(to_screen(r, *a), to_screen(r, *b));
                if st.filled {
                    painter.rect_filled(rect, 0, col);
                } else {
                    painter.rect_stroke(rect, 0, stroke, egui::StrokeKind::Middle);
                }
            }
            SketchShape::Circle { a, b } => {
                let pts: Vec<Pos2> = sketch::ellipse_points(*a, *b, 72).into_iter().map(|p| to_screen(r, p)).collect();
                if st.filled {
                    painter.add(egui::Shape::convex_polygon(pts, col, EguiStroke::NONE));
                } else {
                    painter.add(egui::Shape::line(pts, stroke));
                }
            }
        }
    }
}

fn interact_draw(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    resp: &egui::Response,
    r: Rect,
    pal: Rect,
    paper_clip: &egui::Painter,
) {
    let to_norm = |p: Pos2| [((p.x - r.min.x) / r.width()).clamp(0.0, 1.0), ((p.y - r.min.y) / r.height()).clamp(0.0, 1.0)];
    let s = &mut studio.pics.form.sketch;
    let pointer = resp.interact_pointer_pos();
    let started = resp.drag_started_by(egui::PointerButton::Primary);
    let dragging = resp.dragged_by(egui::PointerButton::Primary);
    let clicked = resp.clicked_by(egui::PointerButton::Primary);

    if (started || clicked)
        && let Some(p) = pointer
        && r.contains(p)
        && !pal.contains(p)
    {
        let at = to_norm(p);
        let colour = if s.tool == SketchTool::Eraser { PAPER } else { s.colour };
        let width = if s.tool == SketchTool::Eraser { (s.width * 2.0).min(MAX_WIDTH) } else { s.width };
        let shape = match s.tool {
            SketchTool::Pen | SketchTool::Eraser => SketchShape::Pen { points: vec![at] },
            SketchTool::Line => SketchShape::Line { from: at, to: at },
            SketchTool::Box => SketchShape::Box { a: at, b: at },
            SketchTool::Circle => SketchShape::Circle { a: at, b: at },
        };
        let filled = matches!(s.tool, SketchTool::Box | SketchTool::Circle) && s.filled;
        let stroke = Stroke { colour, width, filled, shape };
        if clicked && matches!(s.tool, SketchTool::Pen | SketchTool::Eraser) {
            s.push_undo();
            s.strokes.push(stroke);
        } else if started {
            s.drawing = Some(stroke);
        }
    } else if dragging && let (Some(st), Some(p)) = (&mut s.drawing, pointer) {
        let at = to_norm(p);
        match &mut st.shape {
            SketchShape::Pen { points } => {
                let last = points.last().copied().unwrap_or(at);
                // Minimum ~2 screen points between samples for smooth, compact polylines.
                let dx = (last[0] - at[0]) * r.width();
                let dy = (last[1] - at[1]) * r.height();
                if dx.hypot(dy) >= 2.0 {
                    points.push(at);
                }
            }
            SketchShape::Line { to, .. } => *to = at,
            SketchShape::Box { b, .. } | SketchShape::Circle { b, .. } => *b = at,
        }
    }

    if resp.drag_stopped_by(egui::PointerButton::Primary)
        && let Some(st) = s.drawing.take()
    {
        let keep = match &st.shape {
            SketchShape::Pen { points } => !points.is_empty(),
            SketchShape::Line { from, to } => ((from[0] - to[0]) * r.width()).hypot((from[1] - to[1]) * r.height()) >= 3.0,
            SketchShape::Box { a, b } | SketchShape::Circle { a, b } => {
                ((a[0] - b[0]).abs() * r.width()).max((a[1] - b[1]).abs() * r.height()) >= 3.0
            }
        };
        if keep {
            s.push_undo();
            s.strokes.push(st);
        }
    }

    // Keyboard shortcuts while no text box has focus.
    if ctx.memory(|m| m.focused().is_none()) {
        ctx.input(|i| {
            if i.modifiers.command && i.key_pressed(egui::Key::Z) {
                if i.modifiers.shift {
                    s.redo();
                } else {
                    s.undo();
                }
            } else if i.modifiers.command && i.key_pressed(egui::Key::Y) {
                s.redo();
            }
            if i.key_pressed(egui::Key::OpenBracket) {
                s.width = (s.width / 1.35).clamp(MIN_WIDTH, MAX_WIDTH);
            }
            if i.key_pressed(egui::Key::CloseBracket) {
                s.width = (s.width * 1.35).clamp(MIN_WIDTH, MAX_WIDTH);
            }
        });
    }

    // Brush size cursor ring over the paper.
    if resp.hovered()
        && let Some(p) = ui.input(|i| i.pointer.hover_pos())
        && r.contains(p)
        && !pal.contains(p)
    {
        ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
        if matches!(s.tool, SketchTool::Pen | SketchTool::Eraser) {
            let w = if s.tool == SketchTool::Eraser { (s.width * 2.0).min(MAX_WIDTH) } else { s.width };
            let rad = (w * r.width().min(r.height()) / 2.0).max(2.0);
            paper_clip.circle_stroke(p, rad, EguiStroke::new(1.0, *ACCENT));
        }
    }
}

/// Floating sketch toolbar at the left edge of the stage.
fn palette(ui: &mut egui::Ui, studio: &mut Studio, pal: Rect) {
    let s = &mut studio.pics.form.sketch;
    ui.scope_builder(egui::UiBuilder::new().max_rect(pal), |ui| {
        theme::float().inner_margin(egui::Margin::same(5)).corner_radius(14).show(ui, |ui| {
            ui.vertical_centered(|ui| {
                for (tool, glyph, hint) in [
                    (SketchTool::Pen, icon::PENCIL_SIMPLE, "Pen: freehand sketch"),
                    (SketchTool::Line, icon::PENCIL_LINE, "Line: drag a straight line"),
                    (SketchTool::Box, icon::FRAME_CORNERS, "Box: drag a rectangle"),
                    (SketchTool::Circle, icon::CIRCLE, "Circle: drag an ellipse"),
                    (SketchTool::Eraser, icon::ERASER, "Eraser: wipe back to white paper"),
                ] {
                    if theme::icon_button(ui, glyph, s.tool == tool, hint).clicked() {
                        s.tool = tool;
                    }
                }
                if matches!(s.tool, SketchTool::Box | SketchTool::Circle)
                    && theme::icon_button(ui, icon::SQUARE_HALF, s.filled, "Fill shape (on) or outline (off)").clicked()
                {
                    s.filled = !s.filled;
                }

                ui.add_space(4.0);
                // Three quick stroke widths (Fine, Medium, Broad).
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for (name, w, radius) in SIZE_PRESETS {
                        let (r, resp) = ui.allocate_exact_size(vec2(14.0, 20.0), Sense::click());
                        let active = (s.width - w).abs() < 0.004;
                        let col = if active { *ACCENT } else { *TEXT2 };
                        ui.painter().circle_filled(r.center(), radius * 0.65, col);
                        if resp.on_hover_text(format!("{name} stroke ([ / ] adjusts)")).clicked() {
                            s.width = w;
                        }
                    }
                });

                ui.add_space(4.0);
                // 2-column swatch grid of the 10 sketch colours.
                for pair in PALETTE.chunks(2) {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        for &(name, rgb) in pair {
                            let (r, resp) = ui.allocate_exact_size(vec2(20.0, 20.0), Sense::click());
                            ui.painter().circle_filled(r.center(), 7.0, colour32(rgb));
                            let active = s.tool != SketchTool::Eraser && s.colour == rgb;
                            let ring = if active {
                                Some(EguiStroke::new(1.5, *ACCENT))
                            } else if resp.hovered() || rgb == PAPER {
                                Some(EguiStroke::new(1.0, *LINE))
                            } else {
                                None
                            };
                            if let Some(stroke) = ring {
                                ui.painter().circle_stroke(r.center(), 8.5, stroke);
                            }
                            if resp.on_hover_text(name).clicked() {
                                s.colour = rgb;
                                if s.tool == SketchTool::Eraser {
                                    s.tool = SketchTool::Pen;
                                }
                            }
                        }
                    });
                    ui.add_space(2.0);
                }

                ui.add_space(4.0);
                if theme::icon_button(ui, icon::ARROW_U_UP_LEFT, false, "Undo (Ctrl+Z)").clicked() {
                    s.undo();
                }
                if theme::icon_button(ui, icon::ARROWS_CLOCKWISE, false, "Redo (Ctrl+Shift+Z)").clicked() {
                    s.redo();
                }
                if theme::icon_button(ui, icon::TRASH, false, "Clear drawn strokes").clicked() {
                    s.clear_strokes();
                }
            });
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undo_redo_and_export_round_trip() {
        let mut s = SketchState { on: true, ..Default::default() };
        assert!(!s.active());
        s.push_undo();
        s.strokes.push(Stroke {
            colour: PALETTE[0].1,
            width: DEFAULT_WIDTH,
            filled: false,
            shape: SketchShape::Line { from: [0.1, 0.1], to: [0.9, 0.9] },
        });
        assert!(s.active());
        s.undo();
        assert!(!s.active());
        s.redo();
        assert!(s.active());

        let dir = tempfile::tempdir().unwrap();
        let png = s.export(dir.path(), 1024, 1024).unwrap();
        assert!(png.is_file());
        assert!(png.with_extension("json").is_file());

        // Simulating kept_beside files next to a generated version:
        let ver = dir.path().join("picture-1.png");
        std::fs::copy(&png, ver.with_extension("sketch.png")).unwrap();
        std::fs::copy(png.with_extension("json"), ver.with_extension("sketch.json")).unwrap();
        let mut restored = SketchState::default();
        restored.load_version(&ver, Some(SketchFollow::Close));
        assert!(restored.active());
        assert_eq!(restored.strokes.len(), 1);
        assert_eq!(restored.follow, SketchFollow::Close);
    }
}
