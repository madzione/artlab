//! Image › Compose (docs/image-studio.md, tool 04): one to ten pictures into one. The pictures are read in order
//! (the first leads) at 3 × 512² pixels together (docs/image-studio.md#engine); the sentence names them as `@name`,
//! sent to Qwen-Image as "picture N". Each press makes a new picture asset with a version per try.

use artlab_core::settings::SetModel;
use std::path::PathBuf;

use artlab_core::plan::Step;
use artlab_core::provenance::Record;
use artlab_core::{Asset, Want};
use artlab_pipeline::{ImageJob, ImageTool, StyleFollow, Transparency, image_studio};
use bevy_egui::egui;
use egui::{Align2, RichText, Sense, Stroke, vec2};

use super::generate::{DRAFT_PIXELS, FULL_PIXELS, SHAPES, sized};
use crate::fresh::What;
use crate::state::Studio;
use crate::theme::{self, CARD, LINE, TEXT2, TEXT3, WARN, icon};
use crate::ui::{random_seed, thumb, truncate};

pub const MAX: usize = artlab_engines::sd_server::MAX_REFERENCES;

/// Words added with "Keep faces and products as they are".
pub const KEEP_FACES: &str = "Keep the faces and the products exactly as they are in their pictures.";

#[derive(Clone)]
pub struct ComposeForm {
    /// New versions of the picture on the canvas (true), or a new picture (false).
    pub as_version: bool,
    /// The pictures in order, each with the name the sentence uses.
    pub pictures: Vec<(PathBuf, String)>,
    pub sentence: String,
    /// Words the new picture should stay away from (None: the field is closed).
    pub negative: Option<String>,
    pub keep_faces: bool,
    pub cut_out: bool,
    /// Qwen-Image 2.1 Turbo: 8 steps, guidance 1 (docs/image-studio.md).
    pub fast: bool,
    /// 0: like picture 1; else 1 + an index into Generate's shapes.
    pub shape: usize,
    pub full: bool,
    pub tries: u32,
    pub fixed_seed: bool,
    pub seed: u64,
    pub steps: u32,
    pub guidance: f32,
    /// LoRA file (relative to the LoRA folder) → strength, for the ones switched on.
    pub loras: Vec<(String, f32)>,
    /// Optional saved art style applied to the composed scene.
    pub style_id: Option<String>,
    pub style_follow: StyleFollow,
    /// The picture asset the last Compose made (One more try adds to it).
    pub into: Option<String>,
    /// The canvas's picture and version (`PicState::shown`) the form was last filled from: with New version
    /// the form follows the canvas, so picking another picture or version loads its settings.
    pub loaded: Option<(String, Option<usize>)>,
    /// A New picture draft put aside on switching to New version; back on New picture it returns, else New
    /// picture starts empty.
    pub draft: Option<Box<ComposeForm>>,
    /// Start-up hook: sentence, pictures, run (`ARTLAB_COMPOSE`, `ARTLAB_COMPOSE_PICTURES`, `ARTLAB_RUN`).
    pub demo: Option<(String, Vec<PathBuf>, bool)>,
}

impl Default for ComposeForm {
    fn default() -> Self {
        Self {
            as_version: false,
            pictures: Vec::new(),
            sentence: String::new(),
            negative: None,
            keep_faces: true,
            cut_out: false,
            fast: false,
            shape: 0,
            full: false,
            tries: 2,
            fixed_seed: false,
            seed: 42,
            steps: image_studio::DRAFT_STEPS,
            guidance: image_studio::CFG_SCALE,
            loras: Vec::new(),
            style_id: None,
            style_follow: StyleFollow::Balanced,
            into: None,
            loaded: None,
            draft: None,
            demo: None,
        }
    }
}

/// A short name for a picture: the first word of its asset's name that says something.
fn short_name(name: &str) -> String {
    let skip = ["a", "an", "the", "of", "on", "in", "small", "large", "big", "cute", "cosy"];
    name.split(|c: char| !c.is_alphanumeric())
        .map(str::to_lowercase)
        .find(|w| w.len() > 2 && !skip.contains(&w.as_str()) && !w.chars().all(|c| c.is_ascii_digit()))
        .unwrap_or_else(|| "picture".into())
}

impl ComposeForm {
    /// An empty form that draws as the set in use says.
    pub(crate) fn fresh(studio: &Studio) -> Self {
        let (steps, _, guidance) = super::recipe_draw(studio);
        Self { steps, guidance, ..Default::default() }
    }

    /// Start over (docs/studio-ui.md#start-over): the pictures and words go, the settings become `fresh`'s, or both.
    pub(crate) fn start_over(&mut self, what: What, fresh: Self) {
        let old = self.clone();
        *self = match what {
            What::All => fresh,
            What::Inputs => Self {
                as_version: false,
                pictures: Vec::new(),
                sentence: String::new(),
                negative: None,
                style_id: None,
                into: None,
                loaded: None,
                draft: None,
                ..old
            },
            What::Settings => Self {
                as_version: old.as_version,
                pictures: old.pictures,
                sentence: old.sentence,
                negative: old.negative,
                style_id: old.style_id,
                into: old.into,
                loaded: old.loaded,
                draft: old.draft,
                ..fresh
            },
        };
    }

    /// Fill the form from a Compose picture's record (New version): pictures, sentence, leave out, shape, size,
    /// quality, background, LoRAs and seed. The number of tries stays.
    pub fn take(&mut self, s: &serde_json::Value, name_of: impl Fn(&std::path::Path) -> String) {
        if let Some(typed) = s["typed"].as_str().or(s["prompt"].as_str()) {
            self.sentence = typed.replace(KEEP_FACES, "").trim().to_string();
        }
        if let Some(prompt) = s["prompt"].as_str() {
            self.keep_faces = prompt.contains(KEEP_FACES);
        }
        self.negative = super::user_negative(s);
        let style_refs: Vec<PathBuf> =
            s["style_references"].as_array().into_iter().flatten().filter_map(|v| v.as_str()).map(PathBuf::from).collect();
        if let Some(refs) = s["references"].as_array() {
            let files: Vec<PathBuf> =
                refs.iter().filter_map(|v| v.as_str()).map(PathBuf::from).filter(|p| p.is_file() && !style_refs.contains(p)).collect();
            if !files.is_empty() {
                self.pictures.clear();
                for f in files {
                    let name = name_of(&f);
                    self.add(f, &name);
                }
            }
        }
        if let (Some(w), Some(h)) = (s["width"].as_u64(), s["height"].as_u64()) {
            self.full = w * h > 2 * DRAFT_PIXELS;
            let px = if self.full { FULL_PIXELS } else { DRAFT_PIXELS };
            if self.first_size().is_some_and(|(fw, fh)| sized(fw, fh, px) == (w as u32, h as u32)) {
                self.shape = 0;
            } else {
                let r = w as f64 / h as f64;
                self.shape = (0..SHAPES.len())
                    .min_by_key(|&i| {
                        let (_, sw, sh) = SHAPES[i];
                        ((sw as f64 / sh as f64 - r).abs() * 1000.0) as i64
                    })
                    .map_or(0, |i| i + 1);
            }
        }
        self.fast = s["turbo"].as_bool() == Some(true);
        if !self.fast {
            if let Some(g) = s["cfg_scale"].as_f64() {
                self.guidance = g as f32;
            }
            if let Some(n) = s["steps"].as_u64() {
                self.steps = n as u32;
            }
        }
        self.cut_out = s["transparent"].as_str() == Some("CutOut");
        self.loras = s["loras"].as_array().map_or_else(Vec::new, |l| {
            l.iter().filter_map(|l| Some((l["file"].as_str()?.to_string(), l["strength"].as_f64().unwrap_or(1.0) as f32))).collect()
        });
        if let Some(seed) = s["seed"].as_u64() {
            self.seed = seed;
        }
        self.style_id = s["style_id"].as_str().filter(|id| !id.is_empty()).map(str::to_string);
        self.style_follow = s["style_follow"].as_str().and_then(StyleFollow::from_key).unwrap_or(StyleFollow::Balanced);
    }

    /// Add a picture (named after its asset, unique), unless it is in already or there are ten.
    pub fn add(&mut self, file: PathBuf, asset_name: &str) {
        if self.pictures.len() >= MAX || self.pictures.iter().any(|(p, _)| *p == file) {
            return;
        }
        let base = short_name(asset_name);
        let mut name = base.clone();
        let mut k = 2;
        while self.pictures.iter().any(|(_, n)| *n == name) {
            name = format!("{base}{k}");
            k += 1;
        }
        self.pictures.push((file, name));
    }

    /// The sentence as sent: each `@name` becomes "picture N" (longest names first).
    pub fn sent(&self) -> String {
        let mut s = self.sentence.trim().to_string();
        let mut order: Vec<(usize, &String)> = self.pictures.iter().enumerate().map(|(i, (_, n))| (i, n)).collect();
        order.sort_by_key(|(_, n)| std::cmp::Reverse(n.len()));
        for (i, n) in order {
            if n.is_empty() {
                continue;
            }
            s = replace_ci(&s, &format!("@{n}"), &format!("picture {}", i + 1));
        }
        if self.keep_faces && !s.is_empty() {
            let stop = if s.ends_with(['.', '!', '?']) { "" } else { "." };
            s = format!("{s}{stop} {KEEP_FACES}");
        }
        s
    }

    /// Picture 1's own width and height.
    fn first_size(&self) -> Option<(u32, u32)> {
        self.pictures.first().and_then(|(p, _)| artlab_geo::picture::dimensions(p).ok())
    }

    pub fn size(&self) -> (u32, u32) {
        let px = if self.full { FULL_PIXELS } else { DRAFT_PIXELS };
        if self.shape == 0 {
            let first = self.first_size().unwrap_or((1024, 1024));
            return sized(first.0, first.1, px);
        }
        let (_, w, h) = SHAPES[(self.shape - 1).min(SHAPES.len() - 1)];
        sized(w, h, px)
    }

    fn name(&self, i: usize) -> String {
        self.pictures.get(i).map_or_else(|| format!("picture {}", i + 1), |(_, n)| format!("@{n}"))
    }

    /// The seeds for a Compose press (`more`: "One more" always draws a fresh seed).
    fn run_seeds(&self, more: bool, random: u64) -> Vec<u64> {
        super::run_seeds(self.tries, self.fixed_seed, self.seed, more, random)
    }
}

/// `text` with every case-insensitive `from` (not followed by a letter or digit) replaced by `to`.
fn replace_ci(text: &str, from: &str, to: &str) -> String {
    if from.is_empty() {
        return text.to_string();
    }
    let needle: Vec<char> = from.chars().flat_map(char::to_lowercase).collect();
    if needle.is_empty() {
        return text.to_string();
    }
    // Map each lowercased character back to its original UTF-8 byte span in `text`.
    let mut lowered: Vec<(char, usize, usize)> = Vec::with_capacity(text.len());
    for (byte_idx, ch) in text.char_indices() {
        let byte_end = byte_idx + ch.len_utf8();
        for lc in ch.to_lowercase() {
            lowered.push((lc, byte_idx, byte_end));
        }
    }
    let mut out = String::with_capacity(text.len());
    let mut last_byte = 0usize;
    let mut i = 0usize;
    while i + needle.len() <= lowered.len() {
        let matches = (0..needle.len()).all(|k| lowered[i + k].0 == needle[k]);
        if matches {
            let start_byte = lowered[i].1;
            let end_byte = lowered[i + needle.len() - 1].2;
            // Only replace on whole original-char boundaries and when not followed by a letter or digit.
            let boundary_ok = (i == 0 || lowered[i - 1].2 == start_byte)
                && (i + needle.len() == lowered.len() || lowered[i + needle.len()].1 == end_byte);
            let word_goes_on = text[end_byte..].chars().next().is_some_and(char::is_alphanumeric);
            if boundary_ok && !word_goes_on {
                out.push_str(&text[last_byte..start_byte]);
                out.push_str(to);
                last_byte = end_byte;
                i += needle.len();
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&text[last_byte..]);
    out
}

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    start(studio);
    theme::workspace_panel(
        ui,
        studio,
        icon::STACK,
        "Compose",
        "One new picture from one to ten pictures: a character in a scene, a product on a backdrop, a group, a style or an outfit from another picture. The first picture leads.",
        |ui, studio| form(ui, studio, ctx),
        footer,
    );
}

/// The start-up hook, once the Library is read.
fn start(studio: &mut Studio) {
    let Some((sentence, files, go)) = studio.pics.compose.demo.take() else { return };
    for f in files {
        let name = asset_of(studio, &f).map_or_else(|| file_name(&f), |a| a.name);
        studio.pics.compose.add(f, &name);
    }
    studio.pics.compose.sentence = sentence;
    if go {
        studio.pics.compose.tries = 1;
        run(studio, false);
    }
}

/// A name for a file: its folder's when the file is a version ("picture-2.png"), else its own.
pub(super) fn file_name(f: &std::path::Path) -> String {
    let stem = f.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    if (stem.starts_with("picture") || stem.starts_with("cutout"))
        && let Some(dir) = f.parent().and_then(|d| d.file_name())
    {
        return dir.to_string_lossy().into_owned();
    }
    stem
}

fn asset_of(studio: &Studio, file: &std::path::Path) -> Option<Asset> {
    let lib = studio.runner.library();
    studio.assets.iter().find(|a| file.starts_with(lib.dir(&a.id))).cloned()
}

fn form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let turbo = super::fast_info(studio);
    crate::setup::chip(ui, studio, SetModel::QwenImage);
    ui.add_space(6.0);
    if !crate::ui::qwen_ready(studio) {
        ui.label(RichText::new(format!("{}  Qwen-Image 2.1 isn't set up (Setup)", icon::WARNING)).color(*WARN));
        ui.add_space(6.0);
    }
    picture(ui, studio);
    ui.add_space(6.0);
    theme::section(ui, "What should the new picture show?");
    let words = egui::Id::new("compose-words");
    theme::words_box(
        ui,
        words,
        &mut studio.pics.compose.sentence,
        "e.g. @knight sits at a table in the tavern of @tavern, eating the @ramen",
        4,
    );
    super::helper::row(ui, studio, ctx, crate::state::HelperFor::Compose);
    let f = &mut studio.pics.compose;
    let live = !f.fast && f.guidance > 1.0;
    super::leave_out(ui, &mut f.negative, live);
    super::style_picker::section(ui, studio, ctx, super::style_picker::StyleTarget::ImageCompose);
    let f = &mut studio.pics.compose;
    if !f.pictures.is_empty() {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
            for (i, (_, n)) in f.pictures.clone().iter().enumerate() {
                if theme::chip(ui, &format!("{} @{n}", i + 1), false)
                    .on_hover_text("Put this name in the sentence, at the cursor")
                    .clicked()
                {
                    theme::put_in(ui.ctx(), words, &mut f.sentence, &format!("@{n}"));
                }
            }
        });
        if f.sentence.contains('@') {
            ui.add(egui::Label::new(theme::weak(format!("Sent as: {}", truncate(&f.sent(), 220)))).wrap());
        } else {
            ui.label(theme::weak("Type @name (or press a chip) to name a picture; it is sent as \"picture N\"."));
        }
    }
    ui.add_space(4.0);
    theme::section(ui, "Ideas");
    let ideas: [(&str, String); 6] = [
        ("Character in a scene", format!("{} stands in the scene of {}, lit like the scene.", f.name(0), f.name(1))),
        ("Product on a backdrop", format!("{} on a clean studio backdrop with soft shadows, a product photo.", f.name(0))),
        ("Group picture", format!("{}, {} and {} together in one picture, side by side.", f.name(0), f.name(1), f.name(2))),
        ("Style of picture 2", format!("{} redrawn in the style of {}.", f.name(0), f.name(1))),
        ("Outfit from picture 2", format!("{} wearing the outfit from {}.", f.name(0), f.name(1))),
        ("Pose of picture 2", format!("{} in the pose of {}.", f.name(0), f.name(1))),
    ];
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
        for (label, text) in ideas {
            if theme::chip(ui, label, false).on_hover_text(&text).clicked() {
                f.sentence = text;
            }
        }
    });

    ui.add_space(8.0);
    theme::section(ui, &format!("Pictures · {} of {MAX}", f.pictures.len()));
    let mut up = None;
    let mut drop = None;
    let n = f.pictures.len();
    for i in 0..n {
        let path = f.pictures[i].0.clone();
        ui.horizontal(|ui| {
            // As high as the thumbnail beside it, so the two line up.
            let (r, _) = ui.allocate_exact_size(vec2(22.0, 30.0), Sense::hover());
            let r = egui::Rect::from_center_size(r.center(), vec2(22.0, 22.0));
            ui.painter().rect_filled(r, 5, theme::EMBER);
            ui.painter().text(r.center(), Align2::CENTER_CENTER, format!("{}", i + 1), theme::semibold(12.0), theme::ON_EMBER);
            let (r, resp) = ui.allocate_exact_size(vec2(30.0, 30.0), Sense::hover());
            ui.painter().rect_filled(r, 5, *CARD);
            if let Some(t) = thumb(ctx, &mut studio.textures, &path, 128) {
                crate::ui::picture_in(ui, &t, r.shrink(1.0), false);
            }
            crate::ui::peek(resp, ctx, &mut studio.textures, &path, "", egui::RectAlign::RIGHT_START);
            ui.add(egui::TextEdit::singleline(&mut f.pictures[i].1).desired_width(ui.available_width() - 70.0).hint_text("name"));
            if i > 0
                && ui
                    .add(egui::Button::new(RichText::new(icon::ARROW_UP).color(*TEXT2)).frame(false))
                    .on_hover_text("Earlier (the first leads)")
                    .clicked()
            {
                up = Some(i);
            }
            if ui.add(egui::Button::new(RichText::new(icon::X).color(*TEXT2)).frame(false)).on_hover_text("Take it out").clicked() {
                drop = Some(i);
            }
        });
    }
    if let Some(i) = up {
        f.pictures.swap(i - 1, i);
    }
    if let Some(i) = drop {
        f.pictures.remove(i);
    }
    for (_, n) in f.pictures.iter_mut() {
        *n = n.replace([' ', '@'], "");
    }
    add_button(ui, studio, ctx);

    ui.add_space(8.0);
    let f = &mut studio.pics.compose;
    theme::toggle_row(ui, &mut f.keep_faces, "Keep faces and products as they are", "adds a sentence that asks for it", true);
    theme::toggle_row(ui, &mut f.cut_out, "Transparent result", "drawn on plain grey, cut out with BEN3", true);
    super::fast_row(ui, &mut f.fast, &turbo);
    ui.add_space(6.0);
    let (w, h) = f.size();
    ui.horizontal(|ui| {
        theme::section(ui, "Shape");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| ui.label(theme::weak(format!("{w} × {h}"))));
    });
    ui.horizontal_wrapped(|ui| {
        if theme::shape_chip(ui, "Like 1", f.first_size(), f.shape == 0).on_hover_text("The shape of picture 1").clicked() {
            f.shape = 0;
        }
        for (i, (label, w, h)) in SHAPES.iter().enumerate() {
            if theme::shape_chip(ui, label, Some((*w, *h)), f.shape == i + 1).clicked() {
                f.shape = i + 1;
            }
        }
    });
    ui.add_space(6.0);
    theme::section(ui, "Size");
    theme::segmented(ui, &mut f.full, &[(false, "Draft", "about 1 MP"), (true, "Full 2K", "about 4 MP")]);
    ui.add_space(6.0);
    let tw = theme::tile_width(ui, 2);
    ui.horizontal(|ui| {
        theme::tile(ui, tw, "Tries", |ui| theme::stepper(ui, &mut f.tries, 1..=4));
        super::seed_tile(ui, tw, &mut f.fixed_seed, &mut f.seed);
    });
    let n = f.pictures.len().max(1) as u64;
    let per = (image_studio::COMPOSE_REF_PIXELS / n).min(1024 * 1024);
    let side = (per as f64).sqrt().round() as u32;
    ui.label(theme::weak(format!("Each picture read at about {side}²")));
    if theme::fold(ui, "pic-compose-adv", "Advanced", false) {
        if f.fast {
            ui.label(theme::weak(format!("Fast draws as the set says: {}.", turbo.words)));
        } else {
            let mut s = f.steps as f32;
            theme::slider_row(ui, "Steps", &format!("{}", f.steps), &mut s, 8.0..=40.0);
            f.steps = s.round() as u32;
            let mut g = f.guidance;
            theme::slider_row(ui, "Guidance", &format!("{g:.1}"), &mut g, 1.0..=8.0);
            f.guidance = (g * 10.0).round() / 10.0;
        }
        ui.add_space(6.0);
        super::generate::loras(ui, studio, |s| &mut s.pics.compose.loras);
    }
}

/// "+ Add a picture": the Library's pictures, the one on the canvas, or a file.
fn add_button(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let room = studio.pics.compose.pictures.len() < MAX;
    let r = theme::button(ui, icon::PLUS, &format!("Add picture {}", studio.pics.compose.pictures.len() + 1), room);
    picker(r, studio, ctx);
}

pub(super) fn picker(r: egui::Response, studio: &mut Studio, ctx: &egui::Context) {
    let lib = studio.runner.library();
    let all: Vec<(Asset, PathBuf)> = studio
        .assets
        .iter()
        .filter_map(|o| o.current(Step::Picture).map(|r| (o.clone(), lib.abs(o, r))))
        .filter(|(_, p)| p.is_file() && !studio.pics.compose.pictures.iter().any(|(q, _)| q == p))
        .take(60)
        .collect();
    egui::Popup::menu(&r).show(|ui| {
        ui.set_min_width(240.0);
        egui::ScrollArea::vertical().max_height(340.0).show(ui, |ui| {
            for (o, p) in &all {
                let r = ui.horizontal(|ui| {
                    if let Some(t) = thumb(ctx, &mut studio.textures, p, 128) {
                        ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(24.0, 24.0)).corner_radius(4));
                    }
                    ui.selectable_label(false, format!("{}  ·  {}", truncate(&o.name, 24), o.want.label()))
                });
                crate::ui::peek_row(&r, ctx, &mut studio.textures, p);
                if r.inner.clicked() {
                    studio.pics.compose.add(p.clone(), &o.name);
                }
            }
        });
        ui.separator();
        if ui.button(format!("{}  From a file…", icon::UPLOAD_SIMPLE)).clicked() {
            crate::ui::pick_file(studio, crate::state::FilePurpose::ComposePicture);
        }
    });
}

/// The picture a press adds versions to: the one on the canvas, when New version is picked (never a 3D asset's
/// picture: that one stays as it is).
pub(super) fn target(studio: &Studio) -> Option<(String, String)> {
    if !studio.pics.compose.as_version {
        return None;
    }
    super::shown(studio).filter(|(a, _)| a.want == Want::Picture).map(|(a, _)| (a.id, a.name))
}

/// PICTURE: a new one, or new versions of the one on the canvas. New version fills the form from the canvas's
/// picture when Compose drew it (and follows it when another one is picked); New picture starts empty (or with
/// the draft put aside).
fn picture(ui: &mut egui::Ui, studio: &mut Studio) {
    let open = super::shown(studio);
    let why: Option<&'static str> = match &open {
        None => Some("Open a picture first: its new versions go with it"),
        Some((a, _)) if a.want != Want::Picture => Some("A 3D asset's picture stays as it is: Compose makes a new picture"),
        _ => None,
    };
    theme::section(ui, "Picture");
    let f = &mut studio.pics.compose;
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
        if studio.pics.compose.as_version {
            studio.pics.compose.as_version = false;
            to_version(studio);
        } else {
            to_new(studio);
        }
    } else if studio.pics.compose.as_version && studio.pics.compose.loaded != studio.pics.shown {
        load_shown(studio);
    }
    if let (Some((a, _)), true) = (&open, studio.pics.compose.as_version) {
        ui.add_space(4.0);
        let from = made_with(studio)
            .map_or(" It wasn't drawn by Compose: pick pictures and describe the new version.".to_string(), |(n, _)| {
                format!(" Filled in from v{n}: change the pictures or wording.")
            });
        ui.label(theme::weak(format!("Adds versions to “{}”.{from}", truncate(&a.name, 40))));
    }
}

/// The record of the Compose picture behind the version on the canvas, and its number: that version when Compose
/// drew it, else the nearest earlier one Compose drew.
fn made_with(studio: &Studio) -> Option<(usize, serde_json::Value)> {
    let (a, file) = super::shown(studio)?;
    let step = a.step(Step::Picture)?;
    let lib = studio.runner.library();
    let at = file?.0;
    (0..=at).rev().find_map(|i| {
        let rec = Record::read(&lib.abs(&a, step.versions.get(i)?))?;
        (rec.settings["tool"].as_str() == Some(ImageTool::Compose.key())).then(|| (step.number(i), rec.settings))
    })
}

/// Fill the form from the canvas's picture.
fn load_shown(studio: &mut Studio) {
    if let Some((_, s)) = made_with(studio) {
        crate::setup::restore_set(studio, SetModel::QwenImage, s["model_set"].as_str());
        let names: Vec<(PathBuf, String)> = s["references"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str())
            .map(PathBuf::from)
            .map(|f| {
                let name = asset_of(studio, &f).map_or_else(|| file_name(&f), |a| a.name);
                (f, name)
            })
            .collect();
        studio.pics.compose.take(&s, |p| names.iter().find(|(f, _)| f == p).map_or_else(|| file_name(p), |(_, n)| n.clone()));
    }
    studio.pics.compose.loaded = studio.pics.shown.clone();
}

/// New version, with the form filled from the canvas's picture when Compose drew it. A New picture draft typed
/// or picked and not drawn yet is put aside first.
fn to_version(studio: &mut Studio) {
    if !studio.pics.compose.as_version {
        let made = made_with(studio).and_then(|(_, s)| s["typed"].as_str().or(s["prompt"].as_str()).map(str::to_string));
        let f = &mut studio.pics.compose;
        let has_draft = !f.sentence.trim().is_empty() || !f.pictures.is_empty();
        if has_draft && made.as_deref().map(str::trim) != Some(f.sentence.trim()) {
            f.draft = Some(Box::new(ComposeForm { draft: None, loaded: None, ..f.clone() }));
        }
    }
    let had_seed = made_with(studio).and_then(|(_, s)| s["seed"].as_u64()).is_some();
    load_shown(studio);
    let f = &mut studio.pics.compose;
    f.as_version = true;
    if had_seed {
        f.fixed_seed = true;
    }
}

/// New picture: the draft put aside, else an empty form.
fn to_new(studio: &mut Studio) {
    let draft = studio.pics.compose.draft.take();
    studio.pics.compose = draft.map_or_else(|| ComposeForm::fresh(studio), |d| *d);
    studio.pics.compose.as_version = false;
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio) {
    let f = &studio.pics.compose;
    let seeds = super::seed_note(f.tries, f.fixed_seed, f.seed);
    let note = match target(studio) {
        Some((_, name)) => format!("{seeds} · versions of “{}”", truncate(&name, 20)),
        None => format!("{seeds} · each press makes a new picture"),
    };
    crate::ws::footer_note(ui, &note);
    let est = studio.runner.estimate_image(&job(studio, 0)).times(f.tries);
    let ready = !f.pictures.is_empty() && !f.sentence.trim().is_empty() && crate::ui::qwen_ready(studio);
    let label = format!("Compose · {} tr{}", f.tries, if f.tries == 1 { "y" } else { "ies" });
    let r = crate::ui::run_button(ui, &label, est, ready);
    let r = if f.pictures.is_empty() { r.on_hover_text("Add the pictures first.") } else { r };
    if r.clicked() {
        run(studio, false);
    }
}

/// One try as a job.
fn job(studio: &Studio, seed: u64) -> ImageJob {
    let f = &studio.pics.compose;
    let style = super::style_picker::resolve_fields(studio, f.style_id.as_deref());
    job_with_style(f, style, seed)
}

fn job_with_style(
    f: &ComposeForm,
    (style_id, style_name, style_description, style_negative, style_refs): (Option<String>, String, String, String, Vec<PathBuf>),
    seed: u64,
) -> ImageJob {
    let (width, height) = f.size();
    ImageJob {
        tool: ImageTool::Compose,
        prompt: f.sent(),
        typed: f.sentence.trim().to_string(),
        negative: super::negative_words(&f.negative, !f.fast && f.guidance > 1.0),
        width,
        height,
        steps: f.steps,
        cfg_scale: f.guidance,
        turbo: f.fast,
        seed: Some(seed),
        transparent: if f.cut_out { Transparency::CutOut } else { Transparency::None },
        references: f.pictures.iter().map(|(p, _)| p.clone()).collect(),
        style_id,
        style_name,
        style_description,
        style_negative,
        style_refs,
        style_follow: f.style_follow,
        loras: super::generate::picked_loras(&f.loras),
        ..Default::default()
    }
}

/// Queue the tries; `more` adds one try to the last composition (or the open picture with New version).
pub(super) fn run(studio: &mut Studio, more: bool) {
    let f = &studio.pics.compose;
    if f.pictures.is_empty() || f.sentence.trim().is_empty() {
        return studio.toast("Add the pictures and say what the new picture shows first.", true);
    }
    let seeds = f.run_seeds(more, random_seed());
    let tries = seeds.len() as u64;
    let jobs = seeds.into_iter().map(|s| job(studio, s)).collect();
    let into = if more { target(studio).map(|(id, _)| id).or_else(|| f.into.clone()) } else { target(studio).map(|(id, _)| id) };
    if let Some(id) = super::queue(studio, into, jobs) {
        if !more && studio.pics.compose.fixed_seed {
            studio.pics.compose.seed += tries;
        }
        studio.pics.compose.into = Some(id);
        // The form is what was just sent: New version mustn't refill it from the picture's current version.
        studio.pics.compose.loaded = studio.pics.shown.clone();
    }
}

/// Whether "One more try" has a composition to add to.
pub(super) fn has_result(studio: &Studio) -> bool {
    !studio.pics.compose.pictures.is_empty()
        && !studio.pics.compose.sentence.trim().is_empty()
        && (target(studio).is_some() || studio.pics.compose.into.as_ref().is_some_and(|id| studio.assets.iter().any(|a| &a.id == id)))
}

/// The pictures in order, as tiles over the top of the canvas.
pub(super) fn tiles(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, band: egui::Rect) {
    let n = studio.pics.compose.pictures.len();
    let gap = 10.0;
    let w = ((band.width() - gap * 4.0) / 5.0).floor();
    let h = band.height();
    let mut drop = None;
    for i in 0..5.min(n + 1).max(1) {
        let r = egui::Rect::from_min_size(band.min + vec2(i as f32 * (w + gap), 0.0), vec2(w, h));
        if i < n {
            let (path, name) = studio.pics.compose.pictures[i].clone();
            ui.painter().rect_filled(r, 10, *CARD);
            if let Some(t) = thumb(ctx, &mut studio.textures, &path, 256) {
                crate::ui::picture_in(ui, &t, r.shrink(3.0), false);
            }
            let badge = egui::Rect::from_min_size(r.min + vec2(6.0, 6.0), vec2(20.0, 20.0));
            ui.painter().rect_filled(badge, 5, theme::EMBER);
            ui.painter().text(badge.center(), Align2::CENTER_CENTER, format!("{}", i + 1), theme::semibold(12.0), theme::ON_EMBER);
            let lab = egui::Rect::from_min_max(egui::pos2(r.min.x + 6.0, r.max.y - 26.0), egui::pos2(r.max.x - 6.0, r.max.y - 6.0));
            ui.painter().rect_filled(lab, 6, theme::shade(200));
            ui.painter().text(
                lab.left_center() + vec2(7.0, 0.0),
                Align2::LEFT_CENTER,
                format!("@{}", truncate(&name, 16)),
                theme::medium(12.0),
                theme::OVER,
            );
            let resp = ui.interact(r, ui.id().with(("compose-tile", i)), Sense::click());
            if resp.hovered() {
                let x = egui::Rect::from_min_size(egui::pos2(r.max.x - 26.0, r.min.y + 6.0), vec2(20.0, 20.0));
                ui.painter().rect_filled(x, 5, theme::shade(200));
                ui.painter().text(x.center(), Align2::CENTER_CENTER, icon::X, egui::FontId::proportional(12.0), theme::OVER);
                if resp.clicked() && resp.interact_pointer_pos().is_some_and(|p| x.contains(p)) {
                    drop = Some(i);
                }
            }
            let hint = format!("{}. @{name}  ·  {}", i + 1, path.display());
            crate::ui::peek(resp, ctx, &mut studio.textures, &path, &hint, egui::RectAlign::BOTTOM_START);
        } else {
            let resp = ui.interact(r, ui.id().with("compose-add"), Sense::click());
            ui.painter().add(egui::Shape::dashed_line(
                &[r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom(), r.left_top()],
                Stroke::new(1.0, if resp.hovered() { *TEXT3 } else { *LINE }),
                5.0,
                4.0,
            ));
            ui.painter().text(r.center() - vec2(0.0, 10.0), Align2::CENTER_CENTER, icon::PLUS, egui::FontId::proportional(20.0), *TEXT2);
            ui.painter().text(
                r.center() + vec2(0.0, 14.0),
                Align2::CENTER_CENTER,
                format!("Add picture {}", n + 1),
                theme::medium(12.0),
                *TEXT2,
            );
            if n < MAX {
                picker(resp, studio, ctx);
            }
        }
    }
    if n >= 5 {
        let more: Vec<String> =
            studio.pics.compose.pictures.iter().skip(5).enumerate().map(|(k, (_, nm))| format!("{} @{nm}", k + 6)).collect();
        if !more.is_empty() {
            let g = ui.painter().layout_no_wrap(format!("+ {}", more.join(" · ")), theme::medium(11.5), *TEXT2);
            let at = egui::pos2(band.max.x - g.size().x - 4.0, band.max.y + 4.0);
            ui.painter().galley(at, g, *TEXT2);
        }
    }
    if let Some(i) = drop {
        studio.pics.compose.pictures.remove(i);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_become_picture_numbers() {
        let mut f = ComposeForm::default();
        f.add("/a.png".into(), "a knight in armour");
        f.add("/b.png".into(), "the tavern props");
        f.add("/c.png".into(), "A bowl of ramen soup");
        f.add("/d.png".into(), "knight again");
        assert_eq!(f.pictures.iter().map(|(_, n)| n.as_str()).collect::<Vec<_>>(), ["knight", "tavern", "bowl", "knight2"]);
        f.sentence = "@Knight eats the @bowl in the @tavern, @knight2 waves".into();
        f.keep_faces = false;
        assert_eq!(f.sent(), "picture 1 eats the picture 3 in the picture 2, picture 4 waves");
        f.keep_faces = true;
        assert!(f.sent().ends_with(&format!("waves. {KEEP_FACES}")));
    }

    #[test]
    fn a_composition_draws_with_its_loras_also_when_fast() {
        let mut f = ComposeForm { loras: vec![("ink.safetensors".into(), 0.8)], ..Default::default() };
        f.add("/a.png".into(), "a knight");
        for fast in [false, true] {
            f.fast = fast;
            let j = job_with_style(&f, (None, String::new(), String::new(), String::new(), Vec::new()), 1);
            assert_eq!(j.loras.iter().map(|l| (l.path.as_str(), l.multiplier)).collect::<Vec<_>>(), [("ink.safetensors", 0.8)]);
        }
    }

    #[test]
    fn replace_ci_is_utf8_safe_and_handles_empty() {
        // İ (2 bytes -> 3 bytes lowercase) + K (3 bytes -> 1 byte lowercase) shift UTF-8 boundaries while keeping similar lengths.
        assert_eq!(replace_ci("İ @Hero K @hero2", "@hero", "picture 1"), "İ picture 1 K @hero2");
        assert_eq!(replace_ci("hello", "", "x"), "hello");
    }

    #[test]
    fn a_compose_record_fills_the_form_and_start_over_resets_version_mode() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("knight.png");
        let b = dir.path().join("tavern.png");
        image::RgbImage::new(16, 9).save(&a).unwrap();
        image::RgbImage::new(10, 10).save(&b).unwrap();
        let rec = serde_json::json!({
            "tool": "compose",
            "prompt": format!("picture 1 in picture 2. {KEEP_FACES}"),
            "typed": "@knight in @tavern",
            "negative_prompt": "blur",
            "width": 1344, "height": 768,
            "steps": 30, "cfg_scale": 3.5, "seed": 777,
            "transparent": "CutOut",
            "references": [a.display().to_string(), b.display().to_string()],
            "loras": [{ "file": "ink.safetensors", "strength": 0.7 }],
            "turbo": false,
        });
        let mut f = ComposeForm { tries: 4, fixed_seed: true, as_version: true, ..Default::default() };
        f.take(&rec, file_name);
        assert_eq!(f.sentence, "@knight in @tavern");
        assert!(f.keep_faces && f.cut_out && !f.fast);
        assert_eq!(f.negative.as_deref(), Some("blur"));
        assert_eq!(f.pictures.iter().map(|(_, n)| n.as_str()).collect::<Vec<_>>(), ["knight", "tavern"]);
        assert_eq!((f.steps, f.guidance, f.tries, f.seed), (30, 3.5, 4, 777));
        assert_eq!(f.loras, vec![("ink.safetensors".to_string(), 0.7)]);
        assert!(!f.full);
        // Start over Inputs clears as_version and inputs while keeping settings (including seed controls).
        let mut inputs = f.clone();
        inputs.start_over(What::Inputs, ComposeForm::default());
        assert!(
            !inputs.as_version
                && inputs.sentence.is_empty()
                && inputs.pictures.is_empty()
                && inputs.cut_out
                && inputs.fixed_seed
                && inputs.seed == 777
                && inputs.loras.len() == 1
        );
        // Start over Settings keeps as_version and inputs while resetting settings (including seed controls).
        let mut settings = f.clone();
        settings.start_over(What::Settings, ComposeForm::default());
        assert!(
            settings.as_version
                && settings.sentence == "@knight in @tavern"
                && settings.pictures.len() == 2
                && !settings.cut_out
                && !settings.fixed_seed
                && settings.seed == 42
                && settings.loras.is_empty()
        );
    }

    #[test]
    fn compose_seeds_follow_fixed_or_random_mode() {
        let mut f = ComposeForm { tries: 3, fixed_seed: true, seed: 100, ..Default::default() };
        assert_eq!(f.run_seeds(false, 999), vec![100, 101, 102]);
        assert_eq!(f.run_seeds(true, 1_000_555), vec![555], "One more always picks a fresh seed");
        f.fixed_seed = false;
        assert_eq!(f.run_seeds(false, 1_000_250), vec![250, 251, 252]);
    }
}
