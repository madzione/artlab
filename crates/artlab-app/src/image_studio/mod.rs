//! The Image studio (docs/image-studio.md): pictures with Qwen-Image 2.1, beside the 3D studio.
//! The top bar's 3D | Image switch opens it; its rail holds the seven tools, the left panel the
//! tool's form, the middle the picture canvas, the right the Gallery and Versions.
//! Every picture is a Picture version of a picture asset; the work runs on the shared GPU queue.

mod canvas;
mod compose;
mod edit;
mod extend;
mod extract;
pub(crate) mod finish;
mod gallery;
pub(crate) mod generate;
mod helper;
mod inpaint;
pub(crate) mod sketch;
pub(crate) mod style_picker;
pub(crate) mod styles;
mod styles_stage;

use artlab_core::settings::SetModel;
use std::path::PathBuf;

use artlab_core::Asset;
use artlab_core::plan::{Step, Want};
use artlab_pipeline::{ImageTool, TaskId};
use bevy_egui::egui;
use egui::{Align2, FontId, Margin, RichText, Sense, Stroke, vec2};

use crate::ui::{thumb, truncate};

use crate::state::{Mode, Studio};
use crate::theme::{self, ACCENT, BG, LINE, PANEL, TEXT, TEXT2, TEXT3, icon};
use crate::viewer::ViewerState;

pub(crate) use canvas::summary;
pub(crate) use gallery::versions;
pub(crate) use helper::{
    answer as helper_answer, describe_song, describe_video, helper_ready, row as helper_row, start as ask_helper, wording_menu,
};

pub use compose::ComposeForm;
pub use edit::EditForm;
pub use extend::ExtendForm;
pub(crate) use extract::event as extract_event;
pub use extract::{ExtractForm, Extracted};
pub use finish::FinishForm;
pub use generate::GenerateForm;
pub use inpaint::InpaintForm;
pub(crate) use style_picker::window as style_picker_window;
pub use styles::StyleForm;
pub(crate) use styles::{event as style_event, save_picture_as_style};

/// The Image studio's rail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PicTool {
    #[default]
    Generate,
    Edit,
    Inpaint,
    Compose,
    Extend,
    Extract,
    Styles,
    Finish,
}

impl PicTool {
    pub const ALL: [PicTool; 8] =
        [Self::Generate, Self::Edit, Self::Inpaint, Self::Compose, Self::Extend, Self::Extract, Self::Styles, Self::Finish];

    pub fn label(self) -> &'static str {
        match self {
            Self::Extract => "Extract",
            Self::Styles => "Styles",
            Self::Finish => "Finish",
            t => t.tool().map_or("", |t| t.label()),
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Extract => "extract",
            Self::Styles => "styles",
            Self::Finish => "finish",
            t => t.tool().map_or("", |t| t.key()),
        }
    }

    pub fn from_key(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.key() == s)
    }

    /// The pipeline's tool (Extract and Styles have runs of their own, Finish several: upscale, cut-out and save).
    pub fn tool(self) -> Option<ImageTool> {
        match self {
            Self::Generate => Some(ImageTool::Generate),
            Self::Edit => Some(ImageTool::Edit),
            Self::Inpaint => Some(ImageTool::Inpaint),
            Self::Compose => Some(ImageTool::Compose),
            Self::Extend => Some(ImageTool::Extend),
            Self::Extract | Self::Styles | Self::Finish => None,
        }
    }

    pub fn glyph(self) -> &'static str {
        match self {
            Self::Generate => icon::SPARKLE,
            Self::Edit => icon::PENCIL_SIMPLE,
            Self::Inpaint => icon::PAINT_BRUSH_BROAD,
            Self::Compose => icon::STACK,
            Self::Extend => icon::CORNERS_OUT,
            Self::Extract => icon::SELECTION_PLUS,
            Self::Styles => icon::PALETTE,
            Self::Finish => icon::MAGIC_WAND,
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Self::Generate => "Pictures from a description, sketch, or saved art style",
            Self::Edit => "Change a picture by a sentence, with marks drawn on it",
            Self::Inpaint => "Redraw only a painted area",
            Self::Compose => "Up to 10 pictures into one",
            Self::Extend => "Draw past the edges",
            Self::Extract => "Persons, animals and objects as pictures of their own",
            Self::Styles => "Art style library with generated or imported reference images",
            Self::Finish => "Bigger, cut out, saved",
        }
    }
}

/// The right panel's tabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GalleryTab {
    #[default]
    Gallery,
    Versions,
}

pub struct PicState {
    pub tool: PicTool,
    pub form: GenerateForm,
    pub edit: EditForm,
    pub inpaint: InpaintForm,
    pub compose: ComposeForm,
    pub extend: ExtendForm,
    pub extract: ExtractForm,
    /// The last Extract run and its pictures.
    pub extracted: Option<Extracted>,
    /// Extract's searches and runs, so messages of ones from before everything was cleared say nothing.
    pub extract_tasks: Vec<TaskId>,
    pub style_form: StyleForm,
    /// Saved reusable art styles cached from the library (refreshed on asset/style changes, never read per frame).
    pub styles: Vec<(artlab_core::ArtStyle, Vec<PathBuf>)>,
    /// Active art style generation / import tasks.
    pub style_tasks: Vec<TaskId>,
    /// Floating Visual Art Style Browser modal (shared with 3D › Picture too).
    pub style_picker: Option<style_picker::StylePickerModal>,
    pub finish: FinishForm,
    /// The asset whose picture is on the canvas, and the version shown (None: its current one).
    pub shown: Option<(String, Option<usize>)>,
    pub tab: GalleryTab,
    /// Canvas zoom (None: fit) and pan in screen points.
    pub zoom: Option<f32>,
    pub pan: egui::Vec2,
    /// The live preview's texture: task, step and the texture made from its PNG.
    pub preview: Option<(TaskId, u32, egui::TextureHandle)>,
    /// What the canvas showed last, so a new texture never leaves it empty for a frame.
    pub on_stage: canvas::Steady,
    /// The LoRA folder and its files (read when the Advanced fold opens).
    pub loras: Option<Option<(PathBuf, Vec<String>)>>,
}

impl PicState {
    pub fn new() -> Self {
        Self {
            tool: PicTool::Generate,
            form: GenerateForm::default(),
            edit: EditForm::default(),
            inpaint: InpaintForm::default(),
            compose: ComposeForm::default(),
            extend: ExtendForm::default(),
            extract: ExtractForm::default(),
            extracted: None,
            extract_tasks: Vec::new(),
            style_form: StyleForm::default(),
            styles: Vec::new(),
            style_tasks: Vec::new(),
            style_picker: None,
            finish: FinishForm::default(),
            shown: None,
            tab: GalleryTab::Gallery,
            zoom: None,
            pan: egui::Vec2::ZERO,
            preview: None,
            on_stage: canvas::Steady::default(),
            loras: None,
        }
    }
}

/// The picture a tool works on, and the picture asset its results go into.
#[derive(Debug, Clone)]
pub struct Source {
    /// The asset the file belongs to.
    pub asset: String,
    pub file: PathBuf,
    /// The source's own asset when it is a picture asset; for a 3D asset's picture, the picture asset its
    /// first result made (None until then: a 3D asset's picture is never changed here, docs/image-studio.md).
    pub into: Option<String>,
}

impl Source {
    pub fn of(a: &Asset, file: PathBuf) -> Self {
        Self { asset: a.id.clone(), file, into: a.want.holds_pictures().then(|| a.id.clone()) }
    }

    /// `file`, another version of `a` (this source's picture or the one its results go into): results keep
    /// going where they went.
    pub fn moved_to(&self, a: &Asset, file: PathBuf) -> Self {
        let into = if a.want.holds_pictures() { Some(a.id.clone()) } else { self.into.clone() };
        Self { asset: a.id.clone(), file, into }
    }
}

/// How a tool's source relates to the picture on the canvas now.
pub(crate) enum Follow {
    /// Nothing changed.
    Same,
    /// Another picture is on the canvas: work on it (the tool starts afresh).
    Repin(Source),
    /// Nothing to work on.
    Gone,
    /// The canvas shows another version of the same picture that a run just made: show it as After.
    OtherVersion(PathBuf),
    /// Another version of the same picture was picked (Versions strip or tab, or "… this version"): work on
    /// it from now on, keeping the tool's settings, so a picture can be changed in several rounds.
    Picked(Source),
    /// The canvas shows the source again.
    Back(Option<PathBuf>),
}

pub(crate) fn follow(studio: &Studio, src: Option<&Source>, last: Option<&PathBuf>) -> Follow {
    let Some((a, pic)) = shown(studio) else { return Follow::Same };
    let file = pic.map(|(_, p)| p);
    let keep = src.is_some_and(|s| (s.asset == a.id || s.into.as_deref() == Some(a.id.as_str())) && s.file.is_file());
    if !keep {
        return match file {
            Some(f) => Follow::Repin(Source::of(&a, f)),
            None => Follow::Gone,
        };
    }
    // A version picked by hand (the canvas names it) is what the tool works on next.
    let picked = studio.pics.shown.as_ref().is_some_and(|(_, v)| v.is_some());
    if picked
        && let (Some(s), Some(f)) = (src, &file)
        && s.file != *f
    {
        return Follow::Picked(s.moved_to(&a, f.clone()));
    }
    if file.as_ref() == last {
        return Follow::Same;
    }
    match file {
        Some(f) if src.is_some_and(|s| s.file != f) => Follow::OtherVersion(f),
        f => Follow::Back(f),
    }
}

/// Make the version on the canvas the one the tool works on ("Edit this version" and the like).
pub(crate) fn pick_shown(studio: &mut Studio) {
    if let Some((a, Some((i, _)))) = shown(studio) {
        studio.pics.shown = Some((a.id, Some(i)));
    }
}

/// The "Edit this version" button on the stage while it shows a result rather than the source; pressing it
/// makes that version the one the tool works on.
pub(crate) fn work_on_this(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    stage: egui::Rect,
    verb: &str,
    src: &Source,
    pic: Option<&(usize, PathBuf)>,
    drawing: bool,
) {
    if drawing || pic.is_none_or(|(_, p)| *p == src.file) {
        return;
    }
    let text = format!("{verb} this version");
    let w = ui.painter().layout_no_wrap(format!("{}  {text}", icon::PENCIL_SIMPLE), theme::medium(12.5), *TEXT).size().x + 24.0;
    // At the top right, in the row of the Before · After switch.
    let r = egui::Rect::from_min_size(egui::pos2(stage.max.x - 12.0 - w, stage.min.y + 10.0), vec2(w, 28.0));
    let mut go = false;
    ui.scope_builder(egui::UiBuilder::new().max_rect(r), |ui| {
        go = theme::accent_button(ui, icon::PENCIL_SIMPLE, &text, true)
            .on_hover_text(format!("{verb} this result next: it becomes the picture the tool works on; the settings stay"))
            .clicked();
    });
    if go {
        pick_shown(studio);
    }
}

/// The shared Seed tile: "random" or a DragValue, with a shuffle toggle (Generate, Edit, Inpaint, Compose).
pub(super) fn seed_tile(ui: &mut egui::Ui, tw: f32, fixed_seed: &mut bool, seed: &mut u64) {
    theme::tile(ui, tw, "Seed", |ui| {
        ui.horizontal(|ui| {
            if *fixed_seed {
                ui.add(egui::DragValue::new(seed).range(0..=u32::MAX as u64));
            } else {
                ui.label(RichText::new("random").font(theme::medium(13.0)));
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let hint = if *fixed_seed { "Pick seeds at random" } else { "Start from a seed you choose" };
                let colour = if *fixed_seed { *TEXT3 } else { *ACCENT };
                if ui.add(egui::Button::new(RichText::new(icon::SHUFFLE).color(colour)).frame(false)).on_hover_text(hint).clicked() {
                    *fixed_seed = !*fixed_seed;
                }
            });
        });
    });
}

/// The seeds for a tool press (`one_more`: "One more" always draws a single fresh seed).
pub(super) fn run_seeds(tries: u32, fixed_seed: bool, seed: u64, one_more: bool, random: u64) -> Vec<u64> {
    let base = if !one_more && fixed_seed { seed } else { random % 1_000_000 };
    let n = if one_more { 1 } else { tries.max(1) };
    (0..n as u64).map(|k| base + k).collect()
}

/// Footer seed summary ("seed 42", "seeds 42 – 43", or "random seeds").
pub(super) fn seed_note(tries: u32, fixed_seed: bool, seed: u64) -> String {
    if fixed_seed {
        if tries <= 1 { format!("seed {seed}") } else { format!("seeds {seed} – {}", seed + tries as u64 - 1) }
    } else {
        "random seeds".into()
    }
}

/// "+ Leave out": words the picture should stay away from (the negative prompt). They only count when
/// there is a negative pass, i.e. at guidance above 1 and not with Fast (Turbo).
pub(crate) fn leave_out(ui: &mut egui::Ui, negative: &mut Option<String>, live: bool) {
    let on = negative.is_some();
    ui.horizontal(|ui| {
        let r = theme::tag(ui, &format!("{} Leave out", if on { icon::MINUS } else { icon::PLUS }), on);
        let r = if live {
            r.on_hover_text("Words the picture should stay away from")
        } else {
            r.on_hover_text("Words the picture should stay away from: only used at guidance above 1, not with Fast")
        };
        if r.clicked() {
            *negative = if on { None } else { Some(String::new()) };
        }
        if on && !live {
            ui.label(theme::weak("not used at guidance 1 or with Fast"));
        }
    });
    if let Some(n) = negative {
        theme::text_box(ui, n, "e.g. text, watermark, blurry, extra fingers", 1);
    }
}

/// The words a job leaves out: none when there is no negative pass, so the record doesn't claim them.
pub(crate) fn negative_words(negative: &Option<String>, live: bool) -> String {
    negative.as_deref().filter(|_| live).map_or_else(String::new, |n| n.trim().to_string())
}

/// The person's own "Leave out" words from a provenance record, excluding any art-style negative words
/// appended automatically at generation time. Handles both new records (`typed_negative`) and older records
/// written before `typed_negative` existed.
pub(super) fn user_negative(s: &serde_json::Value) -> Option<String> {
    if let Some(typed) = s.get("typed_negative").and_then(|v| v.as_str()) {
        let t = typed.trim();
        return (!t.is_empty()).then(|| t.to_string());
    }
    let raw = s["negative_prompt"].as_str()?.trim();
    if raw.is_empty() {
        return None;
    }
    // Legacy record written before `typed_negative`: strip the built-in style's negative if it was appended.
    if let Some(style_id) = s["style_id"].as_str().filter(|id| !id.is_empty())
        && let Some(preset) = artlab_core::styles::find_preset(style_id)
    {
        let sn = preset.negative.trim();
        if !sn.is_empty() {
            if raw.eq_ignore_ascii_case(sn) {
                return None;
            }
            let suffix = format!(", {sn}");
            let split = raw.len().saturating_sub(suffix.len());
            if raw.len() > suffix.len() && raw.is_char_boundary(split) && raw[split..].eq_ignore_ascii_case(&suffix) {
                let head = raw[..split].trim();
                return (!head.is_empty()).then(|| head.to_string());
            }
        }
    }
    Some(raw.to_string())
}

/// Queue `jobs` (tries) into the picture asset `into` (or a new one made by the first), put it on the
/// canvas and keep the zoom. Returns the asset they go into.
pub(crate) fn queue(studio: &mut Studio, into: Option<String>, jobs: Vec<artlab_pipeline::ImageJob>) -> Option<String> {
    let mut into = into;
    for mut job in jobs {
        stamp(studio, &mut job);
        match studio.runner.image(into.as_deref(), job) {
            Ok((asset, _)) => into = Some(asset.id),
            Err(err) => {
                studio.toast(format!("{err:#}"), true);
                break;
            }
        }
    }
    studio.refresh_assets();
    if let Some(id) = &into {
        let keep = (studio.pics.zoom, studio.pics.pan);
        show_picture(studio, id, None);
        (studio.pics.zoom, studio.pics.pan) = keep;
    }
    into
}

/// A segmented choice floating over the top of the stage (Before · After · Split and the like).
pub(crate) fn stage_switch<T: PartialEq + Copy>(ui: &mut egui::Ui, stage: egui::Rect, value: &mut T, choices: &[(T, &str, &str)]) {
    // 76 points a choice, more for a long label ("Side by side").
    let w: f32 = choices.iter().map(|(_, l, _)| (l.chars().count() as f32 * 7.5 + 30.0).max(76.0)).sum();
    let top = egui::Rect::from_center_size(egui::pos2(stage.center().x, stage.min.y + 24.0), vec2(w, 32.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(top), |ui| {
        theme::float().inner_margin(Margin::same(2)).corner_radius(12).show(ui, |ui| {
            theme::segmented(ui, value, choices);
        });
    });
}

/// The words that drew the whole scene a picture shows, for tools that draw more of it (Extend's "more of the
/// same", Redraw details): its record's words if it was generated or composed, else those of what it was
/// made from (an edit's or inpaint's sentence names only the change).
pub(crate) fn words_of(path: &std::path::Path) -> Option<String> {
    let mut p = path.to_path_buf();
    for _ in 0..8 {
        let rec = artlab_core::provenance::Record::read(&p)?;
        let s = &rec.settings;
        if matches!(s["tool"].as_str(), None | Some("generate" | "compose")) {
            let words = s["typed"].as_str().or(s["prompt"].as_str())?;
            // Compose's words name its pictures ("@knight"): the names alone, without the keep-faces sentence.
            let words = words.replace(compose::KEEP_FACES, "").replace('@', "");
            return Some(words.trim().to_string()).filter(|w| !w.is_empty());
        }
        p = rec.inputs.first()?.path.clone();
    }
    None
}

/// Edit's and Compose's "Fast" switch, as the set in use makes it (Turbo, a LoRA, built in), off and greyed out
/// while it can't run.
pub(crate) fn fast_row(ui: &mut egui::Ui, fast: &mut bool, info: &FastInfo) {
    if !info.ready {
        *fast = false;
    }
    let sub = if info.ready { info.words.clone() } else { "can't run with this set: see Setup › Image".into() };
    theme::toggle_row(ui, fast, "Fast", &sub, info.ready).on_hover_text(info.why.as_deref().unwrap_or("The set in use's Fast recipe"));
}

/// What Fast is in Image's set in use: whether it can run (and why not), and what it is.
pub(crate) struct FastInfo {
    pub ready: bool,
    pub why: Option<String>,
    pub words: String,
}

pub(crate) fn fast_info(studio: &Studio) -> FastInfo {
    let r = studio.fast_ready(SetModel::QwenImage, false);
    FastInfo { ready: r.is_ok(), why: r.err(), words: studio.fast_words(SetModel::QwenImage) }
}

/// The set in use's Standard steps, edit steps and guidance (docs/setup-and-models.md#model-sets).
pub(crate) fn recipe_draw(studio: &Studio) -> (u32, u32, f32) {
    let r = studio.recipe(SetModel::QwenImage);
    (
        r.standard.run_steps().unwrap_or(artlab_pipeline::image_studio::DRAFT_STEPS),
        r.standard.edit_steps.unwrap_or(artlab_pipeline::image_studio::EDIT_STEPS),
        r.standard.guidance.unwrap_or(artlab_pipeline::image_studio::CFG_SCALE),
    )
}

/// A job draws with the set in use at the time it is queued.
pub(crate) fn stamp(studio: &Studio, job: &mut artlab_pipeline::ImageJob) {
    if job.set.is_none() {
        job.set = Some(studio.set_in_use(SetModel::QwenImage).name.clone());
    }
}

/// The picture a tool works on, with a menu to pick another (Gallery, a 3D asset's picture, a file).
pub(crate) fn source_card(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, src: Option<&Source>, own: &str, of_3d: &str) {
    let src = src.cloned();
    let a = src.as_ref().and_then(|s| studio.assets.iter().find(|a| a.id == s.asset).cloned());
    let r = theme::card()
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                match &src {
                    Some(s) => {
                        if let Some(t) = thumb(ctx, &mut studio.textures, &s.file, 128) {
                            ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(44.0, 44.0)).corner_radius(8));
                        }
                    }
                    None => {
                        let (r, _) = ui.allocate_exact_size(vec2(44.0, 44.0), Sense::hover());
                        ui.painter().rect_filled(r, 8, *theme::CARD_HI);
                    }
                }
                let (name, version, sub) = match (&a, &src) {
                    (Some(a), Some(s)) => {
                        let ver = a.step(artlab_core::plan::Step::Picture).and_then(|r| {
                            let lib = studio.runner.library();
                            r.versions.iter().position(|v| lib.abs(a, v) == s.file).map(|i| format!(" · v{}", r.number(i)))
                        });
                        let sub =
                            if a.want.holds_pictures() { own.to_string() } else { format!("{}'s picture · {of_3d}", a.want.label()) };
                        (a.name.clone(), ver.unwrap_or_default(), sub)
                    }
                    _ => ("No picture".into(), String::new(), "pick one in the Gallery, or a file".into()),
                };
                theme::change_words(ui, &name, &version, &sub);
            });
        })
        .response
        .interact(Sense::click());
    let r = match &src {
        Some(s) => crate::ui::peek(r, ctx, &mut studio.textures, &s.file, "", egui::RectAlign::RIGHT_START),
        None => r,
    };
    let lib = studio.runner.library();
    let all: Vec<(Asset, PathBuf)> = studio
        .assets
        .iter()
        .filter_map(|o| o.current(artlab_core::plan::Step::Picture).map(|r| (o.clone(), lib.abs(o, r))))
        .filter(|(_, p)| p.is_file())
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
                    let on = src.as_ref().is_some_and(|s| s.file == *p);
                    ui.selectable_label(on, format!("{}  ·  {}", truncate(&o.name, 24), o.want.label()))
                });
                crate::ui::peek_row(&r, ctx, &mut studio.textures, p);
                if r.inner.clicked() {
                    show_picture(studio, &o.id, None);
                }
            }
        });
        ui.separator();
        if ui
            .button(format!("{}  From a file…", icon::UPLOAD_SIMPLE))
            .on_hover_text("Bring in a picture of yours (a new picture)")
            .clicked()
        {
            crate::ui::pick_file(studio, crate::state::FilePurpose::EditPicture);
        }
    });
}

/// Show a picture asset (and a version of it) on the canvas.
pub(crate) fn show_picture(studio: &mut Studio, asset: &str, version: Option<usize>) {
    studio.pics.shown = Some((asset.to_string(), version));
    studio.pics.zoom = None;
    studio.pics.pan = egui::Vec2::ZERO;
}

/// The asset on the canvas, and the version index shown with its file.
pub(crate) fn shown(studio: &Studio) -> Option<(Asset, Option<(usize, PathBuf)>)> {
    let (id, v) = studio.pics.shown.as_ref()?;
    let a = studio.assets.iter().find(|a| &a.id == id)?.clone();
    let lib = studio.runner.library();
    let rec = a.step(Step::Picture);
    let i = v.or_else(|| rec.and_then(|r| r.current));
    let pic = i.and_then(|i| rec.and_then(|r| r.versions.get(i)).map(|rel| (i, lib.abs(&a, rel))));
    Some((a, pic))
}

/// The Image task running or waiting for `asset`, if any.
pub(crate) fn task_for(studio: &Studio, asset: &str) -> Option<(TaskId, crate::state::TaskView)> {
    studio
        .tasks
        .iter()
        .filter(|(_, t)| t.active() && t.asset.as_deref() == Some(asset) && t.step == Some(Step::Picture))
        .min_by_key(|(id, _)| **id)
        .map(|(id, t)| (*id, t.clone()))
}

// ------------------------------------------------------------------------------------- the shell

/// 3D | Image | Music | Video in the top bar; the choice is remembered for the next start.
pub(crate) fn mode_switch(ui: &mut egui::Ui, studio: &mut Studio) {
    let (rect, _) = ui.allocate_exact_size(vec2(328.0, 30.0), Sense::hover());
    ui.painter().rect_filled(rect, 15, *PANEL);
    ui.painter().rect_stroke(rect, 15, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
    let half = rect.width() / 4.0;
    for (i, (mode, glyph, text, hint)) in [
        (Mode::ThreeD, icon::CUBE, "3D", "Assets: picture, 4 views, 3D model, game-ready, rig and moves"),
        (Mode::Image, icon::IMAGE, "Image", "The Image studio: generate, edit, inpaint, compose, extend, extract and finish pictures"),
        (Mode::Music, icon::MUSIC_NOTES, "Music", "The Music studio: songs and game music with ACE Music, trimmed, looped and finished"),
        (
            Mode::Video,
            icon::FILM_SLATE,
            "Video",
            "The Video studio: video with sound from words, pictures and references, extended and finished",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let r = egui::Rect::from_min_size(rect.min + vec2(i as f32 * half, 0.0), vec2(half, rect.height())).shrink(3.0);
        let resp = ui.interact(r, ui.id().with(("mode", i)), Sense::click()).on_hover_text(hint);
        let on = studio.mode == mode;
        if on {
            ui.painter().rect_filled(r, 12, *theme::CARD_HI);
        } else if resp.hovered() {
            ui.painter().rect_filled(r, 12, *theme::CARD);
        }
        let colour = if on { *TEXT } else { *TEXT2 };
        let g = ui.painter().layout_no_wrap(format!("{glyph}  {text}"), theme::medium(13.0), colour);
        ui.painter().galley(r.center() - g.size() / 2.0, g, colour);
        if on {
            ui.painter().line_segment(
                [egui::pos2(r.center().x - 10.0, r.max.y - 1.0), egui::pos2(r.center().x + 10.0, r.max.y - 1.0)],
                Stroke::new(2.0, *ACCENT),
            );
        }
        if resp.clicked() && !on {
            set_mode(studio, mode);
        }
    }
}

pub(crate) fn set_mode(studio: &mut Studio, mode: Mode) {
    studio.mode = mode;
    crate::music_studio::remember(studio, mode);
    crate::video_studio::leave(studio, mode);
}

/// The middle of the top bar in Image: where the picture on the canvas lives.
pub(crate) fn breadcrumb(ui: &mut egui::Ui, studio: &mut Studio) {
    let Some((a, pic)) = shown(studio) else {
        ui.label(theme::dim("No picture open"));
        return;
    };
    let board = match a.want {
        Want::Picture => "Pictures",
        Want::Record => "Covers",
        _ => "3D assets",
    };
    ui.label(RichText::new(board).size(13.0).color(*TEXT3));
    ui.label(RichText::new(icon::CARET_RIGHT).size(10.0).color(*TEXT3));
    ui.label(RichText::new(crate::ui::truncate(&a.name, 40)).font(theme::semibold(14.0)).color(*TEXT));
    if let Some((i, _)) = pic {
        let rec = a.step(Step::Picture);
        let n = rec.map_or(0, |r| r.versions.len());
        if n > 1 {
            let num = rec.map_or(i + 1, |r| r.number(i));
            ui.label(RichText::new(format!("v{num} of {n}")).size(12.0).color(*TEXT3));
        }
    }
}

/// Everything below the top bar in Image mode.
pub(crate) fn show(root: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context) {
    follow_new(studio);
    rail(root, studio);
    let side = egui::Frame::new().fill(*BG).inner_margin(Margin { left: 0, right: 8, top: 8, bottom: 8 });
    egui::Panel::left("pic-tool").exact_size(340.0).resizable(false).show_separator_line(false).frame(side).show(root, |ui| {
        panel(ui, studio, ctx);
    });
    let right = egui::Frame::new().fill(*BG).inner_margin(Margin { left: 8, right: 8, top: 8, bottom: 8 });
    egui::Panel::right("pic-gallery").exact_size(320.0).resizable(false).show_separator_line(false).frame(right).show(root, |ui| {
        crate::gallery::panel(ui, studio, viewer, ctx);
    });
    let central = root.available_rect_before_wrap();
    root.scope_builder(egui::UiBuilder::new().max_rect(central), |ui| {
        ui.painter().rect_filled(central, 0, *BG);
        canvas::show(ui, studio, viewer, ctx, central);
    });
    // Picture files dropped anywhere on the window come in as picture assets.
    let dropped = crate::ui::dropped(ctx, "Drop pictures to bring them in");
    if !dropped.is_empty() {
        import(studio, &dropped);
    }
}

/// With nothing on the canvas: the newest picture asset, else none.
fn follow_new(studio: &mut Studio) {
    let gone = studio.pics.shown.as_ref().is_some_and(|(id, _)| !studio.assets.iter().any(|a| &a.id == id));
    if studio.pics.shown.is_none() || gone {
        studio.pics.shown = studio.assets.iter().find(|a| a.want == Want::Picture).map(|a| (a.id.clone(), None));
    }
}

fn rail(root: &mut egui::Ui, studio: &mut Studio) {
    let frame = egui::Frame::new().fill(*BG).inner_margin(Margin::symmetric(8, 12));
    egui::Panel::left("pic-rail").exact_size(80.0).resizable(false).show_separator_line(false).frame(frame).show(root, |ui| {
        for (i, t) in PicTool::ALL.into_iter().enumerate() {
            let (rect, r) = ui.allocate_exact_size(vec2(64.0, 62.0), Sense::click());
            let on = studio.pics.tool == t;
            if on {
                ui.painter().rect_filled(rect, 10, *PANEL);
            } else if r.hovered() {
                ui.painter().rect_filled(rect, 10, theme::faded(*PANEL, 0.6));
            }
            let (glyph, text) = if on { (*ACCENT, *TEXT) } else { (*TEXT2, *TEXT2) };
            ui.painter().text(rect.center() - vec2(0.0, 9.0), Align2::CENTER_CENTER, t.glyph(), FontId::proportional(20.0), glyph);
            ui.painter().text(rect.center() + vec2(0.0, 14.0), Align2::CENTER_CENTER, t.label(), FontId::proportional(11.0), text);
            if r.on_hover_text(t.hint()).clicked() {
                studio.pics.tool = t;
            }
            if i == 6 {
                ui.add_space(2.0);
                ui.separator();
            }
            ui.add_space(4.0);
        }
    });
}

fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    match studio.pics.tool {
        PicTool::Generate => generate::panel(ui, studio, ctx),
        PicTool::Edit => edit::panel(ui, studio, ctx),
        PicTool::Inpaint => inpaint::panel(ui, studio, ctx),
        PicTool::Compose => compose::panel(ui, studio, ctx),
        PicTool::Extend => extend::panel(ui, studio, ctx),
        PicTool::Extract => extract::panel(ui, studio, ctx),
        PicTool::Styles => styles::panel(ui, studio, ctx),
        PicTool::Finish => finish::panel(ui, studio, ctx),
    }
}

/// File dialogs answered for the Image studio (masks, Compose pictures, imports).
pub(crate) fn files_picked(studio: &mut Studio, purpose: &crate::state::FilePurpose, files: Vec<PathBuf>) {
    use crate::state::FilePurpose;
    match purpose {
        FilePurpose::LoadMask => {
            if let Some(p) = files.first() {
                inpaint::load_mask(studio, p);
            }
        }
        FilePurpose::LoadSketch => {
            if let Some(p) = files.first() {
                sketch::load_file(studio, p.clone());
            }
        }
        FilePurpose::ComposePicture => {
            if let Some(p) = files.first() {
                let name = compose::file_name(p);
                studio.pics.compose.add(p.clone(), &name);
            }
        }
        FilePurpose::ImportPictures => import(studio, &files),
        FilePurpose::SavePictures(pictures) => {
            if let Some(dir) = files.first() {
                extract::save_in(studio, pictures, dir);
            }
        }
        FilePurpose::DescribePicture => {
            if let Some(p) = files.first() {
                helper::describe(studio, p.clone());
            }
        }
        FilePurpose::DescribeStyle(target) => {
            if let Some(p) = files.first() {
                styles::describe_style(studio, p.clone(), *target);
            }
        }
        FilePurpose::StyleRef => {
            let f = &mut studio.pics.style_form;
            f.tab = styles::StyleTab::Import;
            for p in files {
                if f.import_sources.len() >= artlab_core::styles::MAX_REFS {
                    break;
                }
                let label = p.file_stem().map(|s| s.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_else(|| "Reference".into());
                if f.import_name.trim().is_empty() {
                    f.import_name = label.clone();
                }
                f.import_sources.push((p, None, label));
            }
        }
        FilePurpose::AddStyleRef(style_id) => {
            let sources: Vec<_> = files
                .into_iter()
                .map(|p| {
                    let label = p.file_stem().map(|s| s.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_else(|| "Reference".into());
                    (p, None, label)
                })
                .collect();
            styles::import_refs_into(studio, style_id.clone(), sources);
        }
        _ => {}
    }
}

/// Picture files brought in (Import, or dropped on the window) as picture assets; the last one is shown,
/// and they go on the board the Gallery shows.
pub(crate) fn import(studio: &mut Studio, files: &[PathBuf]) {
    let board = match &studio.gallery.group {
        crate::gallery::Group::Board(b) => Some(b.clone()),
        _ => None,
    };
    let mut last = None;
    for f in files {
        let ok = f
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| ["png", "jpg", "jpeg", "webp"].contains(&e.to_ascii_lowercase().as_str()));
        if !ok {
            studio.toast(format!("Not a picture: {}", f.display()), true);
            continue;
        }
        match studio.runner.import_picture(f) {
            Ok(a) => {
                if let Some(b) = &board {
                    crate::gallery::set_board(studio, &a.id, b, true);
                }
                last = Some(a.id);
            }
            Err(e) => studio.toast(format!("{e:#}"), true),
        }
    }
    studio.refresh_assets();
    if let Some(id) = last {
        show_picture(studio, &id, None);
    }
}

/// Add a picture to Compose and open it (a Gallery card's "Use in Compose").
pub(crate) fn add_to_compose(studio: &mut Studio, file: PathBuf, name: &str) {
    if studio.pics.compose.pictures.len() >= compose::MAX {
        return studio.toast(format!("Compose takes up to {} pictures.", compose::MAX), true);
    }
    studio.pics.compose.add(file, name);
    studio.pics.tool = PicTool::Compose;
}

/// Image › Generate with the form as it is (the `ARTLAB_GENERATE` start-up hook).
pub(crate) fn run_generate(studio: &mut Studio) {
    generate::run(studio);
}
