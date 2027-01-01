//! Image › Generate (docs/image-studio.md, tool 01): pictures from a description with Qwen-Image 2.1.
//! One press is one batch: one picture asset, each picture a version, seeds in a row.

use artlab_core::settings::SetModel;
use artlab_pipeline::{ImageJob, ImageTool, Lora, SketchFollow, StyleFollow, Transparency, image_studio};
use bevy_egui::egui;
use egui::RichText;
use std::path::PathBuf;

use artlab_core::Want;
use artlab_core::plan::Step;
use artlab_core::provenance::Record;

use crate::fresh::What;
use crate::state::Studio;
use crate::theme::{self, ACCENT, TEXT3, WARN, icon};
use crate::ui::random_seed;

/// Qwen-Image's own picture shapes (its model card's sizes; scaled to the chosen size).
pub const SHAPES: [(&str, u32, u32); 7] = [
    ("1:1", 1328, 1328),
    ("4:3", 1472, 1104),
    ("3:4", 1104, 1472),
    ("3:2", 1584, 1056),
    ("2:3", 1056, 1584),
    ("16:9", 1664, 928),
    ("9:16", 928, 1664),
];

/// Draft: about 1 megapixel (~1¾ min a picture); Full: about 4 (2K, ~12 min). docs/image-studio.md#times-at-about-one-megapixel.
pub const DRAFT_PIXELS: u64 = 1024 * 1024;
pub const FULL_PIXELS: u64 = 2048 * 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quality {
    /// 8 steps with Qwen-Image 2.1 Turbo (the optional download, docs/image-studio.md).
    Fast,
    Standard,
    Best,
    /// Steps set by hand in Advanced (none of the presets is lit).
    Custom,
}

impl Quality {
    /// The preset's steps with the set's (Standard, Fast) steps (Custom: none). Best doubles Standard
    /// (docs/setup-and-models.md#model-sets).
    pub fn steps(self, (standard, fast): (u32, u32)) -> Option<u32> {
        match self {
            Quality::Fast => Some(fast),
            Quality::Standard => Some(standard),
            Quality::Best => Some(standard * 2),
            Quality::Custom => None,
        }
    }

    /// The preset that draws with `steps` without Fast, else Custom.
    pub fn of_steps(steps: u32, standard: u32) -> Self {
        [Quality::Standard, Quality::Best].into_iter().find(|q| q.steps((standard, 0)) == Some(steps)).unwrap_or(Quality::Custom)
    }
}

/// The steps the slider in Advanced offers.
pub const STEP_RANGE: std::ops::RangeInclusive<u32> = 4..=60;

#[derive(Clone)]
pub struct GenerateForm {
    /// New versions of the picture on the canvas (true), or a new picture (false).
    pub as_version: bool,
    pub prompt: String,
    pub negative: Option<String>,
    pub shape: usize,
    pub full: bool,
    pub quality: Quality,
    /// Steps on the base model (Standard, Best or set by hand); Fast always draws Turbo's 8.
    pub steps: u32,
    pub transparent: Transparency,
    pub batch: u32,
    pub fixed_seed: bool,
    pub seed: u64,
    pub guidance: f32,
    /// The set in use's Standard and Fast steps (`state::follow_recipes` keeps them).
    pub set_steps: (u32, u32),
    /// LoRA file (relative to the LoRA folder) → strength, for the ones switched on.
    pub loras: Vec<(String, f32)>,
    /// Optional sketch guiding layout and shapes (drawn on the canvas or loaded from a file).
    pub sketch: super::sketch::SketchState,
    /// Optional saved art style id applied to Generate (reference images + style traits).
    pub style_id: Option<String>,
    /// How strongly Generate follows the chosen art style.
    pub style_follow: StyleFollow,
    /// The canvas's picture and version (as `PicsState::shown` names them) the form was last filled from: with New
    /// version the form follows the canvas, so picking another picture or version loads its settings.
    pub loaded: Option<(String, Option<usize>)>,
    /// A New picture draft put aside on switching to New version (a description typed but not drawn yet); back on
    /// New picture it returns, else New picture starts empty.
    pub draft: Option<Box<GenerateForm>>,
}

impl Default for GenerateForm {
    fn default() -> Self {
        Self {
            as_version: false,
            prompt: String::new(),
            negative: None,
            shape: 0,
            full: false,
            quality: Quality::Standard,
            steps: image_studio::DRAFT_STEPS,
            transparent: Transparency::None,
            batch: 2,
            fixed_seed: false,
            seed: 42,
            guidance: artlab_pipeline::image_studio::CFG_SCALE,
            set_steps: (image_studio::DRAFT_STEPS, image_studio::TURBO_STEPS),
            loras: Vec::new(),
            sketch: super::sketch::SketchState::default(),
            style_id: None,
            style_follow: StyleFollow::Balanced,
            loaded: None,
            draft: None,
        }
    }
}

/// A shape scaled to about `pixels`, both sides a multiple of 32 and the area not over `pixels`.
pub fn sized(w: u32, h: u32, pixels: u64) -> (u32, u32) {
    let k = (pixels as f64 / (w as f64 * h as f64)).sqrt();
    let s = |v: u32| (((v as f64 * k) / 32.0 + 1e-6).floor() as u32 * 32).max(256);
    (s(w), s(h))
}

impl GenerateForm {
    /// An empty form that draws as the set in use says.
    pub(crate) fn fresh(studio: &Studio) -> Self {
        let mut f = Self::default();
        f.follow(&studio.recipe(SetModel::QwenImage));
        f
    }

    /// Steps and guidance as the set's recipe says.
    pub(crate) fn follow(&mut self, r: &artlab_core::settings::Recipe) {
        let steps = r.standard.run_steps().unwrap_or(image_studio::DRAFT_STEPS);
        self.guidance = r.standard.guidance.unwrap_or(image_studio::CFG_SCALE);
        self.set_steps = (steps, r.fast.draw.run_steps().unwrap_or(image_studio::TURBO_STEPS));
        if self.quality == Quality::Custom {
            self.quality = Quality::Standard;
        }
        self.steps = steps;
    }

    /// Start over (docs/studio-ui.md#start-over): the words go (for a new picture), the settings become `fresh`'s, or both.
    pub(crate) fn start_over(&mut self, what: What, fresh: Self) {
        let old = self.clone();
        *self = match what {
            What::All => fresh,
            What::Inputs => {
                let mut sketch = old.sketch;
                sketch.clear_inputs();
                Self { as_version: false, prompt: String::new(), negative: None, sketch, style_id: None, loaded: None, draft: None, ..old }
            }
            What::Settings => {
                let mut sketch = old.sketch;
                sketch.reset_settings();
                Self {
                    as_version: old.as_version,
                    prompt: old.prompt,
                    negative: old.negative,
                    sketch,
                    style_id: old.style_id,
                    loaded: old.loaded,
                    draft: old.draft,
                    ..fresh
                }
            }
        };
    }

    /// Fill the form from a Generate picture's record (New version, More like this): description, leave out, shape,
    /// size, quality, background, LoRAs and seed. The number of pictures stays.
    pub fn take(&mut self, s: &serde_json::Value) {
        if let Some(typed) = s["typed"].as_str().or(s["prompt"].as_str()) {
            self.prompt = typed.to_string();
        }
        self.negative = super::user_negative(s);
        if let (Some(w), Some(h)) = (s["width"].as_u64(), s["height"].as_u64()) {
            let r = w as f64 / h as f64;
            self.shape = (0..SHAPES.len())
                .min_by_key(|&i| {
                    let (_, sw, sh) = SHAPES[i];
                    ((sw as f64 / sh as f64 - r).abs() * 1000.0) as i64
                })
                .unwrap_or(0);
            self.full = w * h > 2 * DRAFT_PIXELS;
        }
        if s["turbo"].as_bool() == Some(true) {
            self.quality = Quality::Fast;
        } else {
            if let Some(g) = s["cfg_scale"].as_f64() {
                self.guidance = g as f32;
            }
            if let Some(n) = s["steps"].as_u64() {
                self.steps = n as u32;
                self.quality = Quality::of_steps(self.steps, self.set_steps.0);
            }
        }
        self.transparent = match s["transparent"].as_str() {
            Some("CutOut") => Transparency::CutOut,
            Some("Qwen") => Transparency::Qwen,
            _ => Transparency::None,
        };
        self.loras = s["loras"].as_array().map_or_else(Vec::new, |l| {
            l.iter().filter_map(|l| Some((l["file"].as_str()?.to_string(), l["strength"].as_f64().unwrap_or(1.0) as f32))).collect()
        });
        if let Some(seed) = s["seed"].as_u64() {
            self.seed = seed;
        }
        if let Some(follow) = s["sketch_follow"].as_str().and_then(SketchFollow::from_key) {
            self.sketch.follow = follow;
        }
        self.style_id = s["style_id"].as_str().filter(|id| !id.is_empty()).map(str::to_string);
        self.style_follow = s["style_follow"].as_str().and_then(StyleFollow::from_key).unwrap_or(StyleFollow::Balanced);
    }

    pub fn turbo(&self) -> bool {
        self.quality == Quality::Fast
    }

    /// The steps the next run draws.
    pub fn run_steps(&self) -> u32 {
        self.quality.steps(self.set_steps).unwrap_or(self.steps)
    }

    pub fn size(&self) -> (u32, u32) {
        let (_, w, h) = SHAPES[self.shape.min(SHAPES.len() - 1)];
        sized(w, h, if self.full { FULL_PIXELS } else { DRAFT_PIXELS })
    }
}

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    theme::workspace_panel(
        ui,
        studio,
        icon::SPARKLE,
        "Generate",
        "Pictures from a description or a sketch, drawn by Qwen-Image 2.1 on this machine. Each press makes a batch: one picture in the Gallery with a version per seed.",
        |ui, studio| form(ui, studio, ctx),
        footer,
    );
}

fn form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let ready = crate::ui::qwen_ready(studio);
    if !ready {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(format!("{}  Qwen-Image 2.1 isn't set up", icon::WARNING)).color(*WARN));
            ui.label(theme::weak(
                "Point Setup at the folder that holds its files (diffusion model, VAE, text encoder and vision projector).",
            ));
            if theme::link(ui, icon::GEAR_SIX, "Open Setup", true).clicked() {
                crate::ui::open_setup(studio);
            }
        });
        ui.add_space(6.0);
    }
    crate::setup::chip(ui, studio, SetModel::QwenImage);
    ui.add_space(6.0);
    picture(ui, studio);
    ui.add_space(6.0);
    theme::section(ui, "Description");
    theme::text_box(
        ui,
        &mut studio.pics.form.prompt,
        "e.g. a cosy alchemist's workshop at night, shelves of glowing potions, warm candle light",
        4,
    );
    super::helper::row(ui, studio, ctx, crate::state::HelperFor::Generate);
    let fast = super::fast_info(studio);
    let turbo_ready = fast.ready;
    let f = &mut studio.pics.form;
    let (std, quick) = f.set_steps;
    let live = !f.turbo() && f.guidance > 1.0;
    super::leave_out(ui, &mut f.negative, live);
    super::style_picker::section(ui, studio, ctx, super::style_picker::StyleTarget::ImageGenerate);
    super::sketch::section(ui, studio, ctx);

    let f = &mut studio.pics.form;
    ui.add_space(6.0);
    let (w, h) = f.size();
    ui.horizontal(|ui| {
        theme::section(ui, "Shape");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| ui.label(theme::weak(format!("{w} × {h}"))));
    });
    ui.horizontal_wrapped(|ui| {
        for (i, (label, w, h)) in SHAPES.iter().enumerate() {
            if theme::shape_chip(ui, label, Some((*w, *h)), f.shape == i).clicked() {
                f.shape = i;
            }
        }
    });

    ui.add_space(6.0);
    theme::section(ui, "Size");
    theme::segmented(ui, &mut f.full, &[(false, "Draft", "about 1 MP"), (true, "Full 2K", "about 4 MP")]);
    ui.add_space(6.0);
    theme::section(ui, "Quality");
    if !turbo_ready && f.quality == Quality::Fast {
        f.quality = Quality::of_steps(f.steps, std);
    }
    let fast_sub = format!("{quick} steps");
    let (std_sub, best_sub) = (format!("{std} steps"), format!("{} steps", std * 2));
    let why = fast.why.clone().unwrap_or_default();
    if theme::segmented_enabled(
        ui,
        &mut f.quality,
        &[(Quality::Fast, "Fast", &fast_sub), (Quality::Standard, "Standard", &std_sub), (Quality::Best, "Best", &best_sub)],
        &|q| (q == Quality::Fast && !turbo_ready).then_some(why.as_str()),
    ) && let Some(n) = f.quality.steps(f.set_steps).filter(|_| !f.turbo())
    {
        f.steps = n;
    }
    ui.label(theme::weak(format!("From the set: Fast is {}", fast.words)));

    ui.add_space(6.0);
    theme::section(ui, "Background");
    theme::segmented(
        ui,
        &mut f.transparent,
        &[
            (Transparency::None, "Scene", ""),
            (Transparency::CutOut, "Cut out", "BEN3, crisp"),
            (Transparency::Qwen, "Drawn clear", "hair, glass"),
        ],
    );

    ui.add_space(6.0);
    let tw = theme::tile_width(ui, 2);
    ui.horizontal(|ui| {
        theme::tile(ui, tw, "Pictures", |ui| theme::stepper(ui, &mut f.batch, 1..=8));
        theme::tile(ui, tw, "Seed", |ui| {
            ui.horizontal(|ui| {
                if f.fixed_seed {
                    ui.add(egui::DragValue::new(&mut f.seed).range(0..=u32::MAX as u64));
                } else {
                    ui.label(RichText::new("random").font(theme::medium(13.0)));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let hint = if f.fixed_seed { "Pick seeds at random" } else { "Start from a seed you choose" };
                    let colour = if f.fixed_seed { *TEXT3 } else { *ACCENT };
                    if ui.add(egui::Button::new(RichText::new(icon::SHUFFLE).color(colour)).frame(false)).on_hover_text(hint).clicked() {
                        f.fixed_seed = !f.fixed_seed;
                    }
                });
            });
        });
    });

    if theme::fold(ui, "pic-gen-adv", "Advanced", false) {
        let f = &mut studio.pics.form;
        if f.turbo() {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Steps").color(*theme::TEXT));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(theme::weak(format!("{} · the set's Fast", f.set_steps.1)))
                });
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Guidance").color(*theme::TEXT));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| ui.label(theme::weak("the set's Fast")));
            });
            ui.label(theme::weak("Fast draws as the set's recipe says (Setup › Image). Pick Standard or Best to set the steps yourself."));
        } else {
            let mut s = f.steps as f32;
            let (lo, hi) = (*STEP_RANGE.start(), *STEP_RANGE.end());
            if theme::slider_row(ui, "Steps", &format!("{}", f.steps), &mut s, lo as f32..=hi as f32).changed() {
                f.steps = (s.round() as u32).clamp(lo, hi);
                f.quality = Quality::of_steps(f.steps, f.set_steps.0);
            }
            ui.label(theme::weak(format!(
                "More steps: finer detail, longer runs (time grows with them). Standard is {}, Best {}.",
                f.set_steps.0,
                f.set_steps.0 * 2
            )));
            ui.add_space(4.0);
            let mut g = f.guidance;
            theme::slider_row(ui, "Guidance", &format!("{g:.1}"), &mut g, 1.0..=8.0);
            f.guidance = (g * 10.0).round() / 10.0;
            ui.label(theme::weak("How closely the picture follows the words. Qwen-Image 2.1 likes about 4."));
        }
        ui.add_space(6.0);
        loras(ui, studio, |s| &mut s.pics.form.loras);
    }
}

/// The picture a press adds versions to: the one on the canvas, when New version is picked (never a 3D asset's
/// picture: that one stays as it is).
pub(super) fn target(studio: &Studio) -> Option<(String, String)> {
    if !studio.pics.form.as_version {
        return None;
    }
    super::shown(studio).filter(|(a, _)| a.want == Want::Picture).map(|(a, _)| (a.id, a.name))
}

/// PICTURE: a new one, or new versions of the one on the canvas. New version fills the form from the canvas's
/// picture (and follows it when another one is picked); New picture starts empty (or with the draft put aside).
fn picture(ui: &mut egui::Ui, studio: &mut Studio) {
    let open = super::shown(studio);
    let why: Option<&'static str> = match &open {
        None => Some("Open a picture first: its new versions go with it"),
        Some((a, _)) if a.want != Want::Picture => Some("A 3D asset's picture stays as it is: Generate makes a new picture"),
        _ => None,
    };
    theme::section(ui, "Picture");
    let f = &mut studio.pics.form;
    if why.is_some() {
        f.as_version = false;
    }
    let switched = theme::segmented_enabled(
        ui,
        &mut f.as_version,
        &[(false, "New picture", "its own card"), (true, "New version", "of the open picture")],
        &|v| if v { why } else { None },
    );
    if switched {
        if studio.pics.form.as_version {
            studio.pics.form.as_version = false;
            to_version(studio, true);
        } else {
            to_new(studio);
        }
    } else if studio.pics.form.as_version && studio.pics.form.loaded != studio.pics.shown {
        load_shown(studio);
    }
    if let (Some((a, _)), true) = (&open, studio.pics.form.as_version) {
        ui.add_space(4.0);
        let from = made_with(studio).map_or(" It wasn't drawn by Generate: describe the new version.".to_string(), |(n, _, _)| {
            format!(" Filled in from v{n}: change the description.")
        });
        ui.label(theme::weak(format!("Adds versions to “{}”.{from}", crate::ui::truncate(&a.name, 40))));
    }
}

/// The record of the Generate picture behind the version on the canvas, its number and file path: that version
/// when Generate drew it, else the nearest earlier one Generate drew (an edit's description is no picture's description).
fn made_with(studio: &Studio) -> Option<(usize, PathBuf, serde_json::Value)> {
    let (a, file) = super::shown(studio)?;
    let step = a.step(Step::Picture)?;
    let lib = studio.runner.library();
    let at = file?.0;
    (0..=at).rev().find_map(|i| {
        let path = lib.abs(&a, step.versions.get(i)?);
        let rec = Record::read(&path)?;
        (rec.settings["tool"].as_str() == Some(ImageTool::Generate.key())).then(|| (step.number(i), path, rec.settings))
    })
}

/// Fill the form from the canvas's picture (the seed mode stays as it is).
fn load_shown(studio: &mut Studio) {
    if let Some((_, path, s)) = made_with(studio) {
        crate::setup::restore_set(studio, SetModel::QwenImage, s["model_set"].as_str());
        studio.pics.form.take(&s);
        let follow = s["sketch_follow"].as_str().and_then(SketchFollow::from_key);
        studio.pics.form.sketch.load_version(&path, follow);
    }
    studio.pics.form.loaded = studio.pics.shown.clone();
}

/// New version, with the form filled from the canvas's picture and its seed (`same_seed`: change the description and
/// see the same picture; else new seeds). A description typed for a new picture and not drawn yet is put aside first.
pub(super) fn to_version(studio: &mut Studio, same_seed: bool) {
    if !studio.pics.form.as_version {
        let made = made_with(studio).and_then(|(_, _, s)| s["typed"].as_str().or(s["prompt"].as_str()).map(str::to_string));
        let f = &mut studio.pics.form;
        if (!f.prompt.trim().is_empty() && made.as_deref().map(str::trim) != Some(f.prompt.trim()))
            || f.sketch.active()
            || f.style_id.is_some()
        {
            f.draft = Some(Box::new(GenerateForm { draft: None, loaded: None, ..f.clone() }));
        }
    }
    load_shown(studio);
    let f = &mut studio.pics.form;
    f.as_version = true;
    f.fixed_seed = same_seed;
}

/// New picture: the draft put aside, else an empty form.
fn to_new(studio: &mut Studio) {
    let draft = studio.pics.form.draft.take();
    studio.pics.form = draft.map_or_else(|| GenerateForm::fresh(studio), |d| *d);
    let f = &mut studio.pics.form;
    f.as_version = false;
}

/// A form's LoRAs as a job takes them.
pub(super) fn picked_loras(on: &[(String, f32)]) -> Vec<Lora> {
    on.iter().map(|(path, multiplier)| Lora { path: path.clone(), multiplier: *multiplier }).collect()
}

/// The LoRAs in the LoRA folder, each with a switch and a strength; `form` holds the ones switched on (Generate's,
/// Compose's).
pub(super) fn loras(ui: &mut egui::Ui, studio: &mut Studio, form: fn(&mut Studio) -> &mut Vec<(String, f32)>) {
    let found = studio.pics.loras.get_or_insert_with(|| studio.runner.loras()).clone();
    theme::section(ui, "LoRAs");
    let Some((dir, files)) = found else {
        ui.label(theme::weak("No LoRA folder: a lora folder beside Qwen-Image's files, or one set in Setup."));
        return;
    };
    if files.is_empty() {
        ui.label(theme::weak(format!("No LoRAs in {}", dir.display())));
        return;
    }
    let picked = form(studio);
    for name in files {
        let at = picked.iter().position(|(n, _)| *n == name);
        let mut on = at.is_some();
        ui.horizontal(|ui| {
            if theme::switch(ui, &mut on, true).changed() {
                match at {
                    Some(i) if !on => {
                        picked.remove(i);
                    }
                    None if on => picked.push((name.clone(), 1.0)),
                    _ => {}
                }
            }
            ui.label(RichText::new(crate::ui::truncate(name.trim_end_matches(".safetensors"), 26)).size(12.5)).on_hover_text(&name);
            if let Some(i) = picked.iter().position(|(n, _)| *n == name) {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add(egui::DragValue::new(&mut picked[i].1).range(-2.0..=2.0).speed(0.05).fixed_decimals(2));
                });
            }
        });
    }
    if theme::link(ui, icon::ARROWS_CLOCKWISE, "Look again", true).clicked() {
        studio.pics.loras = None;
    }
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio) {
    let f = &studio.pics.form;
    let (w, h) = f.size();
    let n = f.batch;
    let steps = f.run_steps();
    let note = if f.fixed_seed {
        format!("{n} picture{} · {w}×{h} · {steps} steps · seeds {} – {}", plural(n), f.seed, f.seed + n as u64 - 1)
    } else {
        format!("{n} picture{} · {w}×{h} · {steps} steps · random seeds", plural(n))
    };
    let note = match target(studio) {
        Some((_, name)) => format!("{note} · versions of “{}”", crate::ui::truncate(&name, 20)),
        None => note,
    };
    let note = if f.sketch.active() { format!("{note} · from sketch") } else { note };
    let style_name = f.style_id.as_deref().and_then(|id| studio.pics.styles.iter().find(|(s, _)| s.id == id)).map(|(s, _)| s.name.as_str());
    let note = match style_name {
        Some(name) => format!("{note} · style “{}”", crate::ui::truncate(name, 20)),
        None => note,
    };
    crate::ws::footer_note(ui, &note);
    let ready = !f.prompt.trim().is_empty() && crate::ui::qwen_ready(studio);
    // Estimate without disk I/O: timing only needs `sketch.is_some()` when width and height are known.
    let est = studio.runner.estimate_image(&job(studio, 0, f.sketch.active().then(PathBuf::new)));
    if crate::ui::run_button(ui, &format!("Generate {n}"), est, ready).clicked() {
        run(studio);
    }
}

fn plural(n: u32) -> &'static str {
    if n == 1 { "" } else { "s" }
}

/// The form's batch as a job.
fn job(studio: &Studio, seed: u64, sketch: Option<PathBuf>) -> ImageJob {
    let f = &studio.pics.form;
    let (width, height) = f.size();
    let (style_id, style_name, style_description, style_negative, style_refs) =
        super::style_picker::resolve_fields(studio, f.style_id.as_deref());
    let mut job = ImageJob {
        tool: ImageTool::Generate,
        prompt: f.prompt.trim().to_string(),
        negative: super::negative_words(&f.negative, !f.turbo() && f.guidance > 1.0),
        width,
        height,
        steps: f.run_steps(),
        cfg_scale: f.guidance,
        turbo: f.turbo(),
        seed: Some(seed),
        batch: f.batch,
        transparent: f.transparent,
        sketch,
        sketch_follow: f.sketch.follow,
        style_id,
        style_name,
        style_description,
        style_negative,
        style_refs,
        style_follow: f.style_follow,
        loras: picked_loras(&f.loras),
        ..Default::default()
    };
    super::stamp(studio, &mut job);
    job
}

/// One batch on the GPU queue: a new picture asset, or new versions of the open picture with New version; it goes on
/// the canvas.
pub(super) fn run(studio: &mut Studio) {
    let into = target(studio).map(|(id, _)| id);
    let f = &studio.pics.form;
    let seed = if f.fixed_seed { f.seed } else { random_seed() % 1_000_000 };
    let sketch = if f.sketch.active() {
        let (w, h) = f.size();
        let dir = studio.runner.library().sketch_work();
        match f.sketch.export(&dir, w, h) {
            Ok(p) => Some(p),
            Err(e) => {
                studio.toast(format!("Couldn't render the sketch: {e:#}"), true);
                return;
            }
        }
    } else {
        None
    };
    let with_sketch = sketch.is_some();
    match studio.runner.image(into.as_deref(), job(studio, seed, sketch)) {
        Ok((asset, _)) => {
            if studio.pics.form.fixed_seed {
                studio.pics.form.seed += studio.pics.form.batch as u64;
            }
            if with_sketch {
                studio.pics.form.sketch.view = super::sketch::SketchView::Result;
            }
            studio.refresh_assets();
            super::show_picture(studio, &asset.id, None);
            // The form is what was just sent: New version mustn't refill it from the picture's current version.
            studio.pics.form.loaded = studio.pics.shown.clone();
        }
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_fill_their_size_without_going_over() {
        assert_eq!(sized(1328, 1328, DRAFT_PIXELS), (1024, 1024));
        assert_eq!(sized(1328, 1328, FULL_PIXELS), (2048, 2048));
        assert_eq!(Quality::of_steps(20, 20), Quality::Standard);
        assert_eq!(Quality::of_steps(40, 20), Quality::Best);
        assert_eq!(Quality::of_steps(28, 20), Quality::Custom);
        assert_eq!(Quality::of_steps(16, 8), Quality::Best);
        let mut f = GenerateForm { steps: 28, quality: Quality::Custom, ..Default::default() };
        assert_eq!(f.run_steps(), 28);
        f.quality = Quality::Fast;
        assert_eq!(f.run_steps(), 8, "Turbo draws its own schedule");
        for (_, w, h) in SHAPES {
            for px in [DRAFT_PIXELS, FULL_PIXELS] {
                let (a, b) = sized(w, h, px);
                assert!(a % 32 == 0 && b % 32 == 0);
                assert!((a as u64 * b as u64) <= px && (a as u64 * b as u64) > px * 9 / 10, "{w}×{h} → {a}×{b}");
            }
        }
    }

    #[test]
    fn a_generate_record_fills_the_form() {
        let rec = serde_json::json!({
            "tool": "generate", "prompt": "a long rewritten prompt", "typed": "a fox in snow",
            "negative_prompt": "blur, photorealistic, 3D shading", "typed_negative": "blur",
            "width": 1664, "height": 928, "steps": 40, "cfg_scale": 3.5, "seed": 77, "transparent": "CutOut",
            "loras": [{ "file": "ink.safetensors", "strength": 0.8 }], "turbo": false,
            "style_id": "style-ukiyo", "style_follow": "strong",
        });
        let mut f = GenerateForm { batch: 3, ..Default::default() };
        f.take(&rec);
        assert_eq!(f.prompt, "a fox in snow", "the words as typed");
        assert_eq!(f.negative.as_deref(), Some("blur"), "only user's own leave-out words, not style negatives");
        // When user left Leave out empty, a style's merged negative_prompt must not leak into the form.
        let style_only_neg = serde_json::json!({
            "tool": "generate", "typed": "a fox", "negative_prompt": "3D CGI render, photorealistic skin pores, 1980s retro grain, blurry painterly mess, western cartoon",
            "typed_negative": "", "style_id": "modern-anime",
        });
        f.take(&style_only_neg);
        assert!(f.negative.is_none());
        // Legacy record (no typed_negative) with a built-in style also strips the style's own negative suffix.
        let legacy_styled = serde_json::json!({
            "tool": "generate", "typed": "a fox",
            "negative_prompt": "watermark, 3D CGI render, photorealistic skin pores, 1980s retro grain, blurry painterly mess, western cartoon",
            "style_id": "modern-anime",
        });
        f.take(&legacy_styled);
        assert_eq!(f.negative.as_deref(), Some("watermark"));
        f.take(&rec);
        assert_eq!((SHAPES[f.shape].0, f.full), ("16:9", false));
        assert_eq!((f.quality, f.steps, f.guidance, f.seed), (Quality::Best, 40, 3.5, 77));
        assert_eq!(f.transparent, Transparency::CutOut);
        assert_eq!(f.loras, vec![("ink.safetensors".to_string(), 0.8)]);
        assert_eq!(f.style_id.as_deref(), Some("style-ukiyo"));
        assert_eq!(f.style_follow, StyleFollow::Strong);
        assert_eq!(f.batch, 3, "the number of pictures stays");
        f.take(&serde_json::json!({ "tool": "generate", "typed": "x", "width": 2048, "height": 2048, "turbo": true }));
        assert_eq!((f.quality, f.full, f.transparent, f.loras.len()), (Quality::Fast, true, Transparency::None, 0));
        assert!(f.style_id.is_none());
        assert_eq!(f.style_follow, StyleFollow::Balanced);
    }
}
