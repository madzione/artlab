//! Image › Edit (docs/image-studio.md, tool 02): change a picture by a sentence, pointed at with marks drawn
//! on it (circle, arrow, free pen, text note; red, green or blue). Qwen-Image 2.1 reads the picture
//! with the marks and leaves them out (docs/image-studio.md#engine); outside the marked area the original pixels are
//! kept. Each try is a new version of the picture asset; a 3D asset's picture is never changed: its
//! edits go into a new picture asset.

use artlab_core::settings::SetModel;
use std::path::PathBuf;

use artlab_core::Asset;
use artlab_geo::marks::{self, Mark, MarkColour, Shape};
use artlab_pipeline::{ImageJob, ImageTool, StyleFollow, Transparency, image_studio};
use bevy_egui::egui;
use egui::{Color32, Pos2, RichText, Sense, Stroke, pos2, vec2};

use super::{Follow, Source};
use crate::fresh::What;
use crate::state::{Compare, Studio};
use crate::theme::{self, CARD, LINE, TEXT, WARN, icon};
use crate::ui::{random_seed, thumb, truncate};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MarkTool {
    #[default]
    Circle,
    Arrow,
    Pen,
    Note,
}

#[derive(Clone)]
pub struct EditForm {
    pub source: Option<Source>,
    pub sentence: String,
    /// Words the result should stay away from (None: the field is closed).
    pub negative: Option<String>,
    pub marks: Vec<Mark>,
    /// Marks before each change (Undo).
    undo: Vec<Vec<Mark>>,
    pub tool: MarkTool,
    pub colour: MarkColour,
    /// The mark being dragged out.
    drawing: Option<Mark>,
    /// The note being typed (index into `marks`), and whether its box still needs the focus.
    typing: Option<(usize, bool)>,
    /// Keep every pixel outside the marked area.
    pub only_marked: bool,
    pub cut_out: bool,
    /// Qwen-Image 2.1 Turbo: 8 steps, guidance 1 (docs/image-studio.md).
    pub fast: bool,
    pub tries: u32,
    pub fixed_seed: bool,
    pub seed: u64,
    pub steps: u32,
    pub guidance: f32,
    /// LoRA file (relative to the LoRA folder) → strength, for the ones switched on.
    pub loras: Vec<(String, f32)>,
    /// Pictures 2, 3 … the sentence may borrow from.
    pub borrow: Vec<PathBuf>,
    /// Optional saved art style to apply during the edit.
    pub style_id: Option<String>,
    pub style_follow: StyleFollow,
    pub compare: Compare,
    last_shown: Option<PathBuf>,
    /// Start-up hook for screenshots and checks: a sentence and marks put on the first source, and
    /// whether to run one try (`ARTLAB_EDIT`, `ARTLAB_EDIT_MARKS` as JSON, `ARTLAB_EDIT_RUN`).
    pub demo: Option<(String, Vec<Mark>, bool)>,
}

impl Default for EditForm {
    fn default() -> Self {
        Self {
            source: None,
            sentence: String::new(),
            negative: None,
            marks: Vec::new(),
            undo: Vec::new(),
            tool: MarkTool::Circle,
            colour: MarkColour::Red,
            drawing: None,
            typing: None,
            only_marked: true,
            cut_out: false,
            fast: false,
            tries: 2,
            fixed_seed: false,
            seed: 42,
            steps: image_studio::EDIT_STEPS,
            guidance: image_studio::CFG_SCALE,
            loras: Vec::new(),
            borrow: Vec::new(),
            style_id: None,
            style_follow: StyleFollow::Balanced,
            compare: Compare::Before,
            last_shown: None,
            demo: None,
        }
    }
}

impl EditForm {
    /// An empty form that edits as the set in use says.
    pub(crate) fn fresh(studio: &Studio) -> Self {
        let (_, steps, guidance) = super::recipe_draw(studio);
        Self { steps, guidance, ..Default::default() }
    }

    /// Start over (docs/studio-ui.md#start-over) on the same picture: the sentence, marks and borrowed pictures go, the settings become
    /// `fresh`'s, or both.
    pub(crate) fn start_over(&mut self, what: What, fresh: Self) {
        if what.inputs() {
            self.sentence.clear();
            self.negative = None;
            self.style_id = None;
            if let Some(src) = self.source.take() {
                self.pin(src);
            }
        }
        if what.settings() {
            let old = self.clone();
            *self = Self {
                source: old.source,
                sentence: old.sentence,
                negative: old.negative,
                marks: old.marks,
                undo: old.undo,
                drawing: old.drawing,
                typing: old.typing,
                borrow: old.borrow,
                style_id: old.style_id,
                compare: old.compare,
                last_shown: old.last_shown,
                ..fresh
            };
        }
    }

    fn change(&mut self) {
        self.undo.push(self.marks.clone());
        if self.undo.len() > 50 {
            self.undo.remove(0);
        }
    }

    fn undo(&mut self) {
        if let Some(m) = self.undo.pop() {
            self.marks = m;
            self.typing = None;
        }
    }

    fn pin(&mut self, src: Source) {
        self.source = Some(src);
        self.marks.clear();
        self.undo.clear();
        self.drawing = None;
        self.typing = None;
        self.borrow.clear();
        self.compare = Compare::Before;
    }

    /// Whether the run has a negative pass (Leave out counts): guidance above 1 and not Fast.
    fn negative_pass(&self) -> bool {
        !self.fast && self.guidance > 1.0
    }

    /// Work on another version of the same picture: the sentence, the borrowed pictures and the settings
    /// stay, and so do the marks when the new version has the same size (they are in its pixels).
    fn move_to(&mut self, src: Source) {
        let size = |s: &Source| artlab_geo::picture::dimensions(&s.file).ok();
        let same = self.source.as_ref().and_then(size).is_some_and(|d| Some(d) == size(&src));
        if !same {
            self.marks.clear();
            self.undo.clear();
        }
        self.last_shown = Some(src.file.clone());
        self.source = Some(src);
        self.drawing = None;
        self.typing = None;
        self.compare = Compare::Before;
    }

    /// "1 circle · 1 arrow · 1 note".
    fn counts(&self) -> String {
        let mut out = Vec::new();
        for (kind, word) in [("circle", "circle"), ("arrow", "arrow"), ("line", "line"), ("note", "note")] {
            let n = self.marks.iter().filter(|m| m.shape.kind() == kind).count();
            if n > 0 {
                out.push(format!("{n} {word}{}", if n == 1 { "" } else { "s" }));
            }
        }
        if out.is_empty() { "no marks yet".into() } else { out.join(" · ") }
    }
}

/// Keep the source in step with the canvas: another asset picked in the Gallery becomes the source (and
/// the marks go); a version of the same picture picked by hand becomes the source with the form kept; a
/// version a run just made is shown as After.
pub(super) fn sync(studio: &mut Studio) {
    let e = &studio.pics.edit;
    match super::follow(studio, e.source.as_ref(), e.last_shown.as_ref()) {
        Follow::Same => {}
        Follow::Gone => studio.pics.edit.source = None,
        Follow::Repin(src) => {
            let e = &mut studio.pics.edit;
            e.last_shown = Some(src.file.clone());
            e.pin(src);
            if let Some((sentence, marks, go)) = e.demo.take() {
                (e.sentence, e.marks) = (sentence, marks);
                if go {
                    e.tries = 1;
                    run(studio, None);
                }
            }
        }
        Follow::OtherVersion(f) => {
            studio.pics.edit.compare = Compare::After;
            studio.pics.edit.last_shown = Some(f);
        }
        Follow::Picked(src) => studio.pics.edit.move_to(src),
        Follow::Back(f) => studio.pics.edit.last_shown = f,
    }
}

// ------------------------------------------------------------------------------------------- panel

const IDEAS: [(&str, &str); 10] = [
    ("Remove…", "Remove the "),
    ("Replace…", "Replace the  with "),
    ("New background", "Replace the background with "),
    ("Restyle", "Redraw the whole picture in the style of "),
    ("Relight", "Relight the scene with "),
    ("Change the text", "Change the text \"\" to \"\""),
    ("New pose", "Change the pose: "),
    ("Turn to the side", "Show the same subject from the side, with the same look and clothes."),
    ("Colourize", "Colourize this picture with natural colours."),
    ("Restore", "Restore this old photo: remove scratches, dust and noise, keep the faces exactly."),
];

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    sync(studio);
    theme::workspace_panel(
        ui,
        studio,
        icon::PENCIL_SIMPLE,
        "Edit",
        "Say what should change. Draw circles, arrows, lines or notes on the picture to point at it; Qwen-Image 2.1 reads them with the picture and leaves them out of the result.",
        |ui, studio| form(ui, studio, ctx),
        footer,
    );
}

fn form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let turbo = super::fast_info(studio);
    crate::setup::chip(ui, studio, SetModel::QwenImage);
    ui.add_space(6.0);
    if !crate::ui::qwen_ready(studio) {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(format!("{}  Qwen-Image 2.1 isn't set up", icon::WARNING)).color(*WARN));
            if theme::link(ui, icon::GEAR_SIX, "Open Setup", true).clicked() {
                crate::ui::open_setup(studio);
            }
        });
        ui.add_space(6.0);
    }
    let src = studio.pics.edit.source.clone();
    super::source_card(ui, studio, ctx, src.as_ref(), "tries become its versions", "edits make a new one");
    if studio.pics.edit.source.is_none() {
        return;
    }
    ui.add_space(6.0);
    theme::section(ui, "What should change?");
    let hint = if studio.pics.edit.style_id.is_some() {
        "Optional with an art style: leave empty to restyle the picture, or describe extra changes"
    } else {
        "e.g. make the inside of the ear in the red circle light blue"
    };
    theme::words_box(ui, words_id(), &mut studio.pics.edit.sentence, hint, 3);
    picture_chips(ui, &mut studio.pics.edit);
    super::helper::row(ui, studio, ctx, crate::state::HelperFor::Edit);
    let e = &mut studio.pics.edit;
    let live = e.negative_pass();
    super::leave_out(ui, &mut e.negative, live);
    super::style_picker::section(ui, studio, ctx, super::style_picker::StyleTarget::ImageEdit);
    let e = &mut studio.pics.edit;
    ui.add_space(4.0);
    theme::section(ui, "Ideas");
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
        for (label, start) in IDEAS {
            if theme::chip(ui, label, false).on_hover_text(start.trim()).clicked() {
                let s = e.sentence.trim_end();
                e.sentence = if s.is_empty() { start.to_string() } else { format!("{s} {start}") };
            }
        }
    });

    ui.add_space(8.0);
    theme::section(ui, "Marks on the picture");
    ui.horizontal(|ui| {
        for c in MarkColour::ALL {
            colour_dot(ui, &mut e.colour, c, 11.0);
        }
        ui.add_space(6.0);
        ui.label(theme::weak(e.counts()));
    });
    ui.label(theme::weak(
        "Draw with the tools at the picture's left. Name the marks by colour in the sentence (\"the red circle\"); they are left out of the result.",
    ));
    ui.add_space(6.0);
    let has_marks = !e.marks.is_empty();
    theme::toggle_row(
        ui,
        &mut e.only_marked,
        "Change only the marked area",
        if has_marks { "everything outside it keeps its pixels" } else { "with marks drawn" },
        has_marks,
    );
    theme::toggle_row(ui, &mut e.cut_out, "Transparent result", "cut out with BEN3 after the edit", true);
    super::fast_row(ui, &mut e.fast, &turbo);
    ui.add_space(4.0);
    let dims = e.source.as_ref().and_then(|s| studio.meta.image_info(&s.file)).map(|(w, h, _)| (w, h));
    let e = &mut studio.pics.edit;
    let tw = theme::tile_width(ui, 2);
    ui.horizontal(|ui| {
        theme::tile(ui, tw, "Tries", |ui| theme::stepper(ui, &mut e.tries, 1..=4));
        super::seed_tile(ui, tw, &mut e.fixed_seed, &mut e.seed);
    });
    if let Some((w, h)) = dims {
        let (dw, dh) = artlab_geo::studio::working_size(w, h, image_studio::WORK_PIXELS);
        let text = if (dw, dh) == (w, h) { format!("Size: {w} × {h}") } else { format!("Size: {dw} × {dh}, back to {w} × {h}") };
        ui.label(theme::weak(text));
    }

    ui.add_space(8.0);
    borrow(ui, studio, ctx);

    if theme::fold(ui, "pic-edit-adv", "Advanced", false) {
        let e = &mut studio.pics.edit;
        if e.fast {
            ui.label(theme::weak(format!("Fast draws as the set says: {}.", turbo.words)));
        } else {
            let mut s = e.steps as f32;
            theme::slider_row(ui, "Steps", &format!("{}", e.steps), &mut s, 6.0..=30.0);
            e.steps = s.round() as u32;
            let mut g = e.guidance;
            theme::slider_row(ui, "Guidance", &format!("{g:.1}"), &mut g, 1.0..=8.0);
            e.guidance = (g * 10.0).round() / 10.0;
            ui.label(theme::weak("At 1 there is no negative pass: the edit is still made, in about half the time."));
        }
        ui.add_space(6.0);
        super::generate::loras(ui, studio, |s| &mut s.pics.edit.loras);
    }
}

/// The box with the sentence.
fn words_id() -> egui::Id {
    egui::Id::new("image-edit-words")
}

/// With pictures to borrow from: a chip for each and for the one being edited, which puts its name in the sentence.
fn picture_chips(ui: &mut egui::Ui, e: &mut EditForm) {
    if e.borrow.is_empty() {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
        for i in 1..=e.borrow.len() + 1 {
            let hint = if i == 1 {
                "The picture being edited: put it in the sentence, at the cursor"
            } else {
                "Put it in the sentence, at the cursor"
            };
            let name = format!("picture {i}");
            if theme::chip(ui, &name, false).on_hover_text(hint).clicked() {
                theme::put_in(ui.ctx(), words_id(), &mut e.sentence, &name);
            }
        }
    });
}

/// Pictures 2 … 10 the sentence may borrow from ("the hat from picture 2").
fn borrow(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    theme::section(ui, "Borrow from other pictures");
    let list = studio.pics.edit.borrow.clone();
    let mut drop = None;
    if !list.is_empty() {
        ui.horizontal_wrapped(|ui| {
            for (i, p) in list.iter().enumerate() {
                let (r, resp) = ui.allocate_exact_size(vec2(52.0, 52.0), Sense::click());
                ui.painter().rect_filled(r, 8, *CARD);
                if let Some(t) = thumb(ctx, &mut studio.textures, p, 128) {
                    crate::ui::picture_in(ui, &t, r.shrink(2.0), false);
                }
                let tag = egui::Rect::from_min_size(r.min + vec2(3.0, 3.0), vec2(16.0, 16.0));
                ui.painter().rect_filled(tag, 4, theme::shade(190));
                ui.painter().text(tag.center(), egui::Align2::CENTER_CENTER, format!("{}", i + 2), theme::medium(11.0), theme::OVER);
                let x = egui::Rect::from_min_size(egui::pos2(r.max.x - 19.0, r.min.y + 3.0), vec2(16.0, 16.0));
                let out = ui.interact(x, ui.id().with(("borrow-out", i)), Sense::click());
                if resp.hovered() || out.hovered() {
                    ui.painter().rect_filled(x, 4, theme::shade(190));
                    ui.painter().text(x.center(), egui::Align2::CENTER_CENTER, icon::X, egui::FontId::proportional(11.0), theme::OVER);
                }
                if out.on_hover_text("Take it out").clicked() {
                    drop = Some(i);
                }
                let name = format!("picture {}", i + 2);
                let hint = format!("Click: put \"{name}\" in the sentence, at the cursor");
                if crate::ui::peek(resp, ctx, &mut studio.textures, p, &hint, egui::RectAlign::RIGHT_START).clicked() {
                    theme::put_in(ctx, words_id(), &mut studio.pics.edit.sentence, &name);
                }
            }
        });
        ui.label(theme::weak("Click one to name it in the sentence: \"put the hat from picture 2 on her\"."));
    }
    if let Some(i) = drop {
        studio.pics.edit.borrow.remove(i);
    }
    let room = studio.pics.edit.borrow.len() < image_studio_max_borrow();
    let r = theme::button(ui, icon::PLUS, &format!("Add a picture · up to {} more", image_studio_max_borrow()), room);
    let lib = studio.runner.library();
    let src = studio.pics.edit.source.as_ref().map(|s| s.file.clone());
    let all: Vec<(Asset, PathBuf)> = studio
        .assets
        .iter()
        .filter_map(|o| o.current(artlab_core::plan::Step::Picture).map(|r| (o.clone(), lib.abs(o, r))))
        .filter(|(_, p)| p.is_file() && Some(p) != src.as_ref() && !studio.pics.edit.borrow.contains(p))
        .take(40)
        .collect();
    egui::Popup::menu(&r).show(|ui| {
        ui.set_min_width(240.0);
        egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
            for (o, p) in &all {
                let r = ui.horizontal(|ui| {
                    if let Some(t) = thumb(ctx, &mut studio.textures, p, 128) {
                        ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(24.0, 24.0)).corner_radius(4));
                    }
                    ui.selectable_label(false, format!("{}  ·  {}", truncate(&o.name, 24), o.want.label()))
                });
                crate::ui::peek_row(&r, ctx, &mut studio.textures, p);
                if r.inner.clicked() {
                    studio.pics.edit.borrow.push(p.clone());
                }
            }
            if all.is_empty() {
                ui.label(theme::weak("No other pictures in the Library"));
            }
        });
    });
}

fn image_studio_max_borrow() -> usize {
    artlab_engines::sd_server::MAX_REFERENCES - 1
}

/// One try as a job, with the marks as a picture (none only to ask for its time).
fn job(studio: &Studio, marks: Option<PathBuf>, seed: u64) -> ImageJob {
    let e = &studio.pics.edit;
    let style = super::style_picker::resolve_fields(studio, e.style_id.as_deref());
    job_with_style(e, style, marks, seed)
}

fn job_with_style(
    e: &EditForm,
    (style_id, style_name, style_description, style_negative, style_refs): (Option<String>, String, String, String, Vec<PathBuf>),
    marks: Option<PathBuf>,
    seed: u64,
) -> ImageJob {
    ImageJob {
        tool: ImageTool::Edit,
        prompt: e.sentence.trim().to_string(),
        negative: super::negative_words(&e.negative, e.negative_pass()),
        steps: e.steps,
        cfg_scale: e.guidance,
        turbo: e.fast,
        seed: Some(seed),
        transparent: if e.cut_out { Transparency::CutOut } else { Transparency::None },
        source: e.source.as_ref().map(|s| s.file.clone()),
        marks,
        mark_names: marks::names(&e.marks),
        keep_outside: e.only_marked,
        references: e.borrow.clone(),
        style_id,
        style_name,
        style_description,
        style_negative,
        style_refs,
        style_follow: e.style_follow,
        loras: super::generate::picked_loras(&e.loras),
        ..Default::default()
    }
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio) {
    let e = &studio.pics.edit;
    let seeds = super::seed_note(e.tries, e.fixed_seed, e.seed);
    let note = match &e.source {
        Some(s) if s.into.is_none() => format!("{seeds} · the 3D asset keeps its picture · tries make a new picture"),
        _ => format!("{seeds} · keeps the original · each try becomes a new version"),
    };
    crate::ws::footer_note(ui, &note);
    let ready = e.source.is_some() && (!e.sentence.trim().is_empty() || e.style_id.is_some()) && crate::ui::qwen_ready(studio);
    let label = format!("Edit · {} tr{}", e.tries, if e.tries == 1 { "y" } else { "ies" });
    let r = crate::ui::run_button(ui, &label, studio.runner.estimate_image(&job(studio, None, 0)).times(e.tries), ready);
    let r = if e.sentence.trim().is_empty() && e.style_id.is_none() {
        r.on_hover_text("Say what should change (or pick an art style) first.")
    } else {
        r
    };
    if r.clicked() {
        run(studio, None);
    }
}

/// Queue the tries (or `one` more); the tries strip and the canvas follow the picture asset they go into.
pub(super) fn run(studio: &mut Studio, one: Option<()>) {
    let e = &studio.pics.edit;
    let Some(src) = e.source.clone() else { return };
    if e.sentence.trim().is_empty() && e.style_id.is_none() {
        studio.toast("Say what should change (or pick an art style) first.", true);
        return;
    }
    let more = one.is_some();
    // The marks as the picture the model reads, and as shapes; a file per run (runs wait in the queue).
    let mut marks_png = None;
    if !e.marks.is_empty() {
        let work = studio.runner.library().dir(&src.asset).join(".work");
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis());
        let png = work.join(format!("marks-{stamp}.png"));
        let saved = (|| -> anyhow::Result<()> {
            std::fs::create_dir_all(&work)?;
            let (w, h) = artlab_geo::picture::dimensions(&src.file)?;
            marks::draw(w, h, &e.marks, theme::FIRA_MEDIUM).save(&png)?;
            std::fs::write(png.with_extension("json"), serde_json::to_vec_pretty(&e.marks)?)?;
            Ok(())
        })();
        if let Err(err) = saved {
            studio.toast(format!("Couldn't save the marks: {err:#}"), true);
            return;
        }
        marks_png = Some(png);
    }
    let e = &studio.pics.edit;
    let seeds = super::run_seeds(e.tries, e.fixed_seed, e.seed, more, random_seed());
    let tries = seeds.len() as u64;
    let jobs = seeds.into_iter().map(|s| job(studio, marks_png.clone(), s)).collect();
    if let Some(id) = super::queue(studio, src.into.clone(), jobs) {
        if !more && studio.pics.edit.fixed_seed {
            studio.pics.edit.seed += tries;
        }
        if let Some(s) = studio.pics.edit.source.as_mut() {
            s.into = Some(id);
        }
        studio.pics.edit.compare = Compare::After;
        studio.pics.edit.last_shown = None;
    }
}

// ------------------------------------------------------------------------------------------ canvas

/// The canvas in Edit: Before (the source with its marks, drawn on with the left button), After (the
/// version shown, or the live preview) or Split.
pub(super) fn stage(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    a: &Asset,
    pic: Option<&(usize, PathBuf)>,
    task: Option<&(artlab_pipeline::TaskId, crate::state::TaskView)>,
    stage: egui::Rect,
) {
    sync(studio);
    let Some(src) = studio.pics.edit.source.clone() else {
        return super::canvas::picture(ui, studio, ctx, a, pic, task, stage);
    };
    let has_after = pic.is_some_and(|(_, p)| *p != src.file) || task.is_some();
    let mut compare = if has_after { studio.pics.edit.compare } else { Compare::Before };
    if compare == Compare::After {
        super::canvas::picture(ui, studio, ctx, a, pic, task, stage);
    } else {
        ui.painter().rect_filled(stage, 12, *theme::PANEL);
        let resp = ui.interact(stage, ui.id().with("pic-edit-stage"), Sense::click_and_drag());
        let Some(tex) = thumb(ctx, &mut studio.textures, &src.file, 2048) else {
            crate::ws::image::hint(ui, stage, "This picture can't be read.");
            return;
        };
        let px = artlab_geo::picture::dimensions(&src.file).map_or(tex.size_vec2(), |(w, h)| vec2(w as f32, h as f32));
        let r = super::canvas::view(ui, studio, &resp, stage, px);
        let clip = ui.painter().with_clip_rect(stage.shrink(1.0));
        let full = egui::Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
        clip.image(tex.id(), r, full, Color32::WHITE);
        let after = pic.filter(|(_, p)| *p != src.file && compare == Compare::Split).map(|(_, p)| p.clone());
        if let Some(p) = after
            && let Some(at) = thumb(ctx, &mut studio.textures, &p, 2048)
        {
            let mid = theme::split_x(&resp, r, stage, &mut studio.split);
            clip.with_clip_rect(egui::Rect::from_min_max(pos2(mid, r.min.y), r.max).intersect(stage)).image(
                at.id(),
                r,
                full,
                Color32::WHITE,
            );
            theme::split_line(&clip, r, stage, mid);
        } else {
            draw_marks(&clip, &studio.pics.edit, r, px);
            marking(ui, studio, ctx, &resp, r, px);
            palette(ui, studio, stage);
        }
    }
    // Before · After · Split over the top of the stage.
    if has_after {
        let choices = [(Compare::Before, "Before", ""), (Compare::After, "After", ""), (Compare::Split, "Split", "")];
        super::stage_switch(ui, stage, &mut compare, &choices);
        studio.pics.edit.compare = compare;
    }
    // A result on show: one press and it is the picture edited next (the marks come back with it).
    if compare != Compare::Before {
        let drawing = task.is_some_and(|(_, t)| t.state == crate::state::TaskState::Running);
        super::work_on_this(ui, studio, stage, "Edit", &src, pic, drawing);
    }
}

/// Picture pixels → screen.
fn to_screen(r: egui::Rect, px: egui::Vec2, p: [f32; 2]) -> Pos2 {
    pos2(r.min.x + p[0] / px.x * r.width(), r.min.y + p[1] / px.y * r.height())
}

fn colour32(c: MarkColour) -> Color32 {
    let [r, g, b] = c.rgb();
    Color32::from_rgb(r, g, b)
}

fn draw_marks(painter: &egui::Painter, e: &EditForm, r: egui::Rect, px: egui::Vec2) {
    let k = r.width() / px.x;
    let lw = (marks::line_width(px.x as u32, px.y as u32) * k).max(1.5);
    let note_px = marks::note_size(px.x as u32, px.y as u32);
    for (i, m) in e.marks.iter().chain(e.drawing.iter()).enumerate() {
        let col = colour32(m.colour);
        let stroke = Stroke::new(lw, col);
        let line = |pts: &[[f32; 2]]| egui::Shape::line(pts.iter().map(|p| to_screen(r, px, *p)).collect(), stroke);
        match &m.shape {
            Shape::Circle { a, b } => {
                painter.add(line(&marks::ellipse_points(*a, *b, 96)));
            }
            Shape::Arrow { from, to } => {
                for seg in marks::arrow_lines(*from, *to, marks::line_width(px.x as u32, px.y as u32) * 5.0) {
                    painter.add(line(&seg));
                }
            }
            Shape::Pen { points } => {
                painter.add(line(points));
            }
            Shape::Note { at, text } => {
                let typing = e.typing.is_some_and(|(t, _)| t == i);
                let shown = if text.is_empty() && typing { " " } else { text.as_str() };
                let (min, max) = marks::note_box(theme::FIRA_MEDIUM, shown, *at, note_px);
                let mut rect = egui::Rect::from_min_max(to_screen(r, px, min), to_screen(r, px, max));
                let pad = note_px / 3.0 * k;
                // The label as wide as egui sets the words (its spacing differs a little from the raster's).
                let g = painter.layout_no_wrap(text.clone(), theme::medium(note_px * k), theme::OVER);
                if !typing {
                    rect.set_width(rect.width().max(g.size().x + 2.0 * pad));
                }
                painter.rect_filled(rect, note_px * k / 4.0, col);
                if !typing {
                    painter.galley(pos2(rect.min.x + pad, rect.center().y - g.size().y / 2.0), g, theme::OVER);
                }
            }
        }
    }
}

/// Drawing marks with the left button; middle-drag and scroll stay with the view.
fn marking(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, resp: &egui::Response, r: egui::Rect, px: egui::Vec2) {
    let to_px = |p: Pos2| [((p.x - r.min.x) / r.width() * px.x).clamp(0.0, px.x), ((p.y - r.min.y) / r.height() * px.y).clamp(0.0, px.y)];
    let e = &mut studio.pics.edit;
    let left = resp.dragged_by(egui::PointerButton::Primary) || resp.drag_started_by(egui::PointerButton::Primary);
    let pointer = resp.interact_pointer_pos();
    if e.tool != MarkTool::Note
        && left
        && let Some(p) = pointer
    {
        let at = to_px(p);
        match (&mut e.drawing, e.tool) {
            (None, tool) => {
                let shape = match tool {
                    MarkTool::Circle => Shape::Circle { a: at, b: at },
                    MarkTool::Arrow => Shape::Arrow { from: at, to: at },
                    _ => Shape::Pen { points: vec![at] },
                };
                e.drawing = Some(Mark { colour: e.colour, shape });
            }
            (Some(m), _) => match &mut m.shape {
                Shape::Circle { b, .. } => *b = at,
                Shape::Arrow { to, .. } => *to = at,
                Shape::Pen { points } => {
                    let last = points.last().copied().unwrap_or(at);
                    // About 2 screen points apart.
                    let min = 2.0 * px.x / r.width();
                    if (last[0] - at[0]).hypot(last[1] - at[1]) >= min {
                        points.push(at);
                    }
                }
                Shape::Note { .. } => {}
            },
        }
    }
    if resp.drag_stopped_by(egui::PointerButton::Primary)
        && let Some(m) = e.drawing.take()
    {
        let tiny = 6.0 * px.x / r.width();
        let size = match &m.shape {
            Shape::Circle { a, b } => (a[0] - b[0]).abs().max((a[1] - b[1]).abs()),
            Shape::Arrow { from, to } => (from[0] - to[0]).hypot(from[1] - to[1]),
            Shape::Pen { points } => points.len() as f32 * tiny,
            Shape::Note { .. } => tiny,
        };
        if size >= tiny {
            e.change();
            e.marks.push(m);
        }
    }
    // A note: click where it goes, then type.
    if e.tool == MarkTool::Note
        && resp.clicked_by(egui::PointerButton::Primary)
        && e.typing.is_none()
        && let Some(p) = pointer
    {
        e.change();
        e.marks.push(Mark { colour: e.colour, shape: Shape::Note { at: to_px(p), text: String::new() } });
        e.typing = Some((e.marks.len() - 1, true));
    }
    if let Some((i, focus)) = e.typing {
        let Some(Mark { shape: Shape::Note { at, text }, colour }) = e.marks.get_mut(i) else {
            e.typing = None;
            return;
        };
        let k = r.width() / px.x;
        let note_px = marks::note_size(px.x as u32, px.y as u32);
        let pos = to_screen(r, px, *at) + vec2(note_px / 3.0 * k, note_px / 3.0 * k);
        let mut done = false;
        egui::Area::new(ui.id().with("pic-note")).fixed_pos(pos).order(egui::Order::Foreground).show(ctx, |ui| {
            let t = egui::TextEdit::singleline(text)
                .font(theme::medium((note_px * k).max(11.0)))
                .text_color(theme::OVER)
                .background_color(colour32(*colour))
                .hint_text("a few words")
                .desired_width((note_px * k * 8.0).max(120.0))
                .frame(egui::Frame::NONE);
            let out = ui.add(t);
            if focus {
                out.request_focus();
            }
            done = out.lost_focus();
        });
        if focus {
            e.typing = Some((i, false));
        }
        if done {
            e.typing = None;
            if matches!(&e.marks[i].shape, Shape::Note { text, .. } if text.trim().is_empty()) {
                e.marks.remove(i);
                e.undo.pop();
            }
        }
    }
    // Ctrl+Z undoes a mark when no text box has the keyboard.
    if e.typing.is_none() && ctx.memory(|m| m.focused().is_none()) && ctx.input(|i| i.modifiers.command && i.key_pressed(egui::Key::Z)) {
        e.undo();
    }
    if resp.hovered() && e.typing.is_none() {
        ctx.set_cursor_icon(if e.tool == MarkTool::Note { egui::CursorIcon::Text } else { egui::CursorIcon::Crosshair });
    }
}

/// The mark tools at the stage's left edge.
fn palette(ui: &mut egui::Ui, studio: &mut Studio, stage: egui::Rect) {
    let pal = egui::Rect::from_min_size(stage.min + vec2(12.0, 60.0), vec2(46.0, 330.0));
    let e = &mut studio.pics.edit;
    ui.scope_builder(egui::UiBuilder::new().max_rect(pal), |ui| {
        theme::float().inner_margin(egui::Margin::same(5)).corner_radius(14).show(ui, |ui| {
            ui.vertical_centered(|ui| {
                for (tool, glyph, hint) in [
                    (MarkTool::Circle, icon::CIRCLE, "Circle: drag round what should change"),
                    (MarkTool::Arrow, icon::ARROW_UP_RIGHT, "Arrow: drag from the tail to what it points at"),
                    (MarkTool::Pen, icon::SCRIBBLE, "Free pen: draw a line or a loop"),
                    (MarkTool::Note, icon::TEXT_T, "Note: click and type a few words"),
                ] {
                    if theme::icon_button(ui, glyph, e.tool == tool, hint).clicked() {
                        e.tool = tool;
                        e.typing = None;
                    }
                }
                ui.add_space(4.0);
                for c in MarkColour::ALL {
                    colour_dot(ui, &mut e.colour, c, 8.0);
                    ui.add_space(2.0);
                }
                ui.add_space(4.0);
                if theme::icon_button(ui, icon::ARROW_COUNTER_CLOCKWISE, false, "Undo the last mark (Ctrl+Z)").clicked() {
                    e.undo();
                }
                if theme::icon_button(ui, icon::TRASH, false, "Clear the marks").clicked() && !e.marks.is_empty() {
                    e.change();
                    e.marks.clear();
                    e.typing = None;
                }
            });
        });
    });
}

fn colour_dot(ui: &mut egui::Ui, value: &mut MarkColour, c: MarkColour, radius: f32) {
    let (r, resp) = ui.allocate_exact_size(vec2(radius * 2.0 + 8.0, radius * 2.0 + 8.0), Sense::click());
    ui.painter().circle_filled(r.center(), radius, colour32(c));
    if *value == c {
        ui.painter().circle_stroke(r.center(), radius + 3.0, Stroke::new(1.5, *TEXT));
    } else if resp.hovered() {
        ui.painter().circle_stroke(r.center(), radius + 3.0, Stroke::new(1.0, *LINE));
    }
    if resp.on_hover_text(format!("Draw in {}", c.word())).clicked() {
        *value = c;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_edit_draws_with_its_loras_also_when_fast() {
        let mut e = EditForm {
            sentence: "make it ink".into(),
            fixed_seed: true,
            seed: 777,
            loras: vec![("ink.safetensors".into(), 0.75)],
            ..Default::default()
        };
        for fast in [false, true] {
            e.fast = fast;
            let j = job_with_style(&e, (None, String::new(), String::new(), String::new(), Vec::new()), None, 1);
            assert_eq!(j.loras.iter().map(|l| (l.path.as_str(), l.multiplier)).collect::<Vec<_>>(), [("ink.safetensors", 0.75)]);
        }
        assert_eq!(super::super::run_seeds(3, e.fixed_seed, e.seed, false, 999), vec![777, 778, 779]);
        assert_eq!(super::super::run_seeds(3, e.fixed_seed, e.seed, true, 1_000_555), vec![555]);
        let mut inputs = e.clone();
        inputs.start_over(What::Inputs, EditForm::default());
        assert_eq!((inputs.loras.len(), inputs.fixed_seed, inputs.seed), (1, true, 777));
        let mut settings = e;
        settings.start_over(What::Settings, EditForm::default());
        assert!(settings.loras.is_empty() && !settings.fixed_seed && settings.seed == 42);
    }
}
