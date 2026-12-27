//! Video › Generate, References and Extend (docs/video-studio.md): the words in H3's parts (what happens, who says what, the
//! sound, the music), a start and/or end picture or references, length, shape and quality. One press is one or more
//! tries: one video in the Gallery, each try a version, seeds in a row.

use std::path::PathBuf;

use artlab_core::settings::{FastWay, SetModel};
use artlab_engines::catalog::MINIMAX_H3;
use artlab_engines::video::{self as h3, FAST_STEPS, FULL_STEPS};
use artlab_pipeline::video::SPOKEN;
use artlab_pipeline::{RefKind, VideoJob, VideoLine, VideoTool};
use bevy_egui::egui;
use egui::{RichText, Sense, Stroke, vec2};

use super::{Slot, VideoPanel};
use crate::fresh::What;
use crate::state::{FilePurpose, HelperFor, Studio};
use crate::theme::{self, ACCENT, CARD, LINE, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::ui::{random_seed, truncate};

/// Starting points (a chip fills the words).
pub const STARTERS: [(&str, &str); 5] = [
    (
        "Idle loop",
        "A knight in worn plate armour stands guard at a castle gate, breathing slowly, cloak moving in the wind, torchlight flickering. Static camera.",
    ),
    (
        "Walk cycle",
        "A small fox character walks in place on a plain grey background, side view, full body, even steady steps. Static camera.",
    ),
    (
        "Landscape",
        "Slow aerial flight over misty pine forests and a winding river at sunrise, soft golden light, birds rising from the trees.",
    ),
    ("Dialogue", "Close-up of an old sailor in a dim harbour tavern, he leans in and speaks quietly, candlelight on his face."),
    ("Effects", "A glowing blue magic portal opens in a dark stone hall, sparks swirling, the floor lit in pulses."),
];

/// Shapes: (value, label).
pub const SHAPES: [(&str, &str); 6] =
    [("16:9", "16:9"), ("9:16", "9:16"), ("1:1", "1:1"), ("4:3", "4:3"), ("21:9", "21:9"), ("picture", "Picture's")];

#[derive(Clone)]
pub struct VideoForm {
    /// New versions of the video in the player (true), or a new video (false).
    pub as_version: bool,
    pub name: String,
    pub words: String,
    pub sound: String,
    pub music: String,
    pub lines: Vec<VideoLine>,
    pub silent: bool,
    pub seconds: f32,
    pub shape: &'static str,
    pub short: u32,
    pub fast: bool,
    pub steps: u32,
    /// The set in use's Fast steps (`state::follow_recipes` keeps them), for the estimates.
    pub fast_steps: u32,
    pub tries: u32,
    pub fixed_seed: bool,
    pub seed: u64,
    pub start: Option<PathBuf>,
    pub end: Option<PathBuf>,
    /// End on the start picture: a seamless loop.
    pub looped: bool,
    /// References with the names they go by in the words (`@name`).
    pub refs: Vec<(PathBuf, String)>,
    pub loras: Vec<(PathBuf, f32)>,
    pub upscale: bool,
    /// Extend: what happens next.
    pub next: String,
    /// The player's video and version (as `VideoState::shown` names them) the form was last filled from: with New
    /// version the form follows the player, so picking another video or version loads its settings.
    pub loaded: Option<(String, Option<usize>)>,
    /// A New video draft put aside on switching to New version (words typed but not made yet); back on New video it
    /// returns, else New video starts empty.
    pub draft: Option<Box<VideoForm>>,
}

impl Default for VideoForm {
    fn default() -> Self {
        Self {
            as_version: false,
            name: String::new(),
            words: String::new(),
            sound: String::new(),
            music: String::new(),
            lines: Vec::new(),
            silent: false,
            seconds: 5.0,
            shape: "16:9",
            short: 480,
            fast: true,
            steps: FULL_STEPS,
            fast_steps: FAST_STEPS,
            tries: 1,
            fixed_seed: false,
            seed: 42,
            start: None,
            end: None,
            looped: false,
            refs: Vec::new(),
            loras: Vec::new(),
            upscale: false,
            next: String::new(),
            loaded: None,
            draft: None,
        }
    }
}

impl VideoForm {
    /// An empty form with the set in use's steps.
    pub(crate) fn fresh(studio: &Studio) -> Self {
        let mut f = Self::default();
        f.follow(&studio.recipe(SetModel::H3));
        f
    }

    /// Steps as the set's recipe says.
    pub(crate) fn follow(&mut self, r: &artlab_core::settings::Recipe) {
        self.steps = r.standard.run_steps().unwrap_or(FULL_STEPS);
        self.fast_steps = r.fast.draw.run_steps().unwrap_or(FAST_STEPS);
    }

    /// Start over in Generate and References (docs/studio-ui.md#start-over): the words, sounds, lines, pictures and references go (for a
    /// new video), the settings become `fresh`'s, or both. What Extend has in its box stays.
    pub(crate) fn start_over(&mut self, what: What, fresh: Self) {
        let old = self.clone();
        let shape = if old.shape == "picture" { fresh.shape } else { old.shape };
        *self = match what {
            What::All => Self { next: old.next, ..fresh },
            What::Inputs => Self {
                silent: old.silent,
                seconds: old.seconds,
                shape,
                short: old.short,
                fast: old.fast,
                steps: old.steps,
                tries: old.tries,
                fixed_seed: old.fixed_seed,
                seed: old.seed,
                loras: old.loras,
                upscale: old.upscale,
                next: old.next,
                ..fresh
            },
            What::Settings => Self {
                as_version: old.as_version,
                name: old.name,
                words: old.words,
                sound: old.sound,
                music: old.music,
                lines: old.lines,
                // A picture that stays gives the video its shape, as when it was picked.
                shape: if old.start.is_some() || old.end.is_some() { "picture" } else { fresh.shape },
                start: old.start,
                end: old.end,
                looped: old.looped,
                refs: old.refs,
                next: old.next,
                loaded: old.loaded,
                draft: old.draft,
                ..fresh
            },
        };
    }

    /// Swap the settings Edit shares with Generate.
    pub(crate) fn swap_quality(&mut self, o: &mut Self) {
        use std::mem::swap;
        swap(&mut self.short, &mut o.short);
        swap(&mut self.fast, &mut o.fast);
        swap(&mut self.steps, &mut o.steps);
        swap(&mut self.tries, &mut o.tries);
        swap(&mut self.fixed_seed, &mut o.fixed_seed);
        swap(&mut self.seed, &mut o.seed);
        swap(&mut self.loras, &mut o.loras);
    }

    /// The job for one try of `tool` from `seed`.
    pub fn job(&self, tool: VideoTool, seed: u64) -> VideoJob {
        let mut j = VideoJob {
            tool,
            words: self.words.trim().to_string(),
            sound: self.sound.trim().to_string(),
            music: self.music.trim().to_string(),
            lines: self.lines.iter().filter(|l| !l.words.trim().is_empty()).cloned().collect(),
            silent: self.silent,
            seconds: self.seconds.clamp(h3::MIN_SECONDS, h3::MAX_SECONDS),
            shape: self.shape.to_string(),
            short: self.short,
            fast: self.fast,
            steps: (!self.fast).then_some(self.steps),
            seed: Some(seed),
            loras: self.loras.clone(),
            ..Default::default()
        };
        match tool {
            VideoTool::Generate => {
                j.start = self.start.clone();
                j.end = if self.looped { self.start.clone() } else { self.end.clone() };
                j.upscale = self.upscale && j.start.is_none() && j.end.is_none();
            }
            VideoTool::References => {
                let mut names = Vec::new();
                for (p, name) in &self.refs {
                    let Some(kind) = RefKind::of(p) else { continue };
                    match kind {
                        RefKind::Picture => j.pictures.push(p.clone()),
                        RefKind::Video => j.videos.push(p.clone()),
                        RefKind::Sound => j.sounds.push(p.clone()),
                    }
                    names.push((name.clone(), kind));
                }
                j.typed = j.words.clone();
                j.words = artlab_pipeline::video::tag_references(&j.words, &names);
                j.upscale = self.upscale;
            }
            VideoTool::Extend => {
                j.words = self.next.trim().to_string();
            }
            // Edit and Upscale have forms of their own.
            VideoTool::Edit | VideoTool::Upscale => {}
        }
        j
    }

    /// Fill the form from a version's job (New version, Use these settings, More like this). References come back
    /// with the names the words call them by.
    pub fn take(&mut self, job: &VideoJob) {
        self.words = if job.typed.trim().is_empty() { job.words.clone() } else { job.typed.clone() };
        self.refs = reference_names(job);
        self.sound = job.sound.clone();
        self.music = job.music.clone();
        self.lines = job.lines.clone();
        self.silent = job.silent;
        self.seconds = job.seconds;
        self.shape = SHAPES.iter().find(|(v, _)| *v == job.shape).map_or("16:9", |(v, _)| v);
        self.short = job.short;
        self.fast = job.fast;
        if let Some(s) = job.steps {
            self.steps = s;
        }
        self.start = job.start.clone();
        self.looped = job.start.is_some() && job.start == job.end;
        self.end = if self.looped { None } else { job.end.clone() };
        self.loras = job.loras.clone();
        self.upscale = job.upscale;
        if let Some(s) = job.seed {
            self.seed = s;
        }
    }

    /// Width, height and frames a try of `tool` makes.
    pub fn size(&self, tool: VideoTool) -> (u32, u32, u32) {
        let (w, h) = self.job(tool, 0).size();
        (w, h, h3::frames_for(self.seconds))
    }
}

/// The name a reference goes by: its file's stem, letters and digits only ("knight-2.png" → "knight2").
pub fn ref_name(p: &std::path::Path, taken: &[(PathBuf, String)]) -> String {
    let stem: String =
        p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default().chars().filter(|c| c.is_alphanumeric()).collect();
    let stem =
        if stem.is_empty() || stem.chars().next().is_some_and(|c| c.is_ascii_digit()) { format!("ref{stem}") } else { stem.to_lowercase() };
    let stem: String = stem.chars().take(16).collect();
    let mut name = stem.clone();
    let mut n = 2;
    while taken.iter().any(|(_, t)| *t == name) {
        name = format!("{stem}{n}");
        n += 1;
    }
    name
}

/// A References job's files with the names its words called them by: the typed words have `@name` where the sent
/// words have `<Picture n>` (or `<Video n>`, `<Audio n>`), so walking both side by side gives each tag its name.
/// A file whose name can't be found gets one from its file name.
pub fn reference_names(job: &VideoJob) -> Vec<(PathBuf, String)> {
    let mut named: Vec<(String, String)> = Vec::new();
    let (typed, sent) = (job.typed.as_str(), job.words.as_str());
    let (mut i, mut j) = (0, 0);
    while i < typed.len() && j < sent.len() {
        let (t, w) = (&typed[i..], &sent[j..]);
        if t.starts_with('@')
            && w.starts_with('<')
            && let Some(close) = w.find('>')
        {
            let tag = &w[1..close];
            let after = w[close + 1..].chars().next();
            let run: Vec<(usize, char)> = t[1..].char_indices().take_while(|(_, c)| c.is_alphanumeric()).collect();
            // The longest name after which the typed words go on as the sent ones do.
            let run_end = run.last().map_or(0, |(b, c)| b + c.len_utf8());
            let end = (1..=run.len()).rev().map(|k| run.get(k).map_or(run_end, |(b, _)| *b)).find(|&b| t[1 + b..].chars().next() == after);
            if let Some(b) = end.filter(|&b| b > 0) {
                named.push((tag.to_string(), t[1..1 + b].to_string()));
                i += 1 + b;
                j += close + 1;
                continue;
            }
        }
        let (Some(a), Some(c)) = (t.chars().next(), w.chars().next()) else { break };
        if a != c {
            break;
        }
        i += a.len_utf8();
        j += c.len_utf8();
    }
    let mut out: Vec<(PathBuf, String)> = Vec::new();
    for (files, kind) in [(&job.pictures, "Picture"), (&job.videos, "Video"), (&job.sounds, "Audio")] {
        for (n, p) in files.iter().enumerate() {
            let tag = format!("{kind} {}", n + 1);
            let name = named
                .iter()
                .find(|(t, _)| *t == tag)
                .map(|(_, name)| name.clone())
                .filter(|name| !out.iter().any(|(_, o)| o == name))
                .unwrap_or_else(|| ref_name(p, &out));
            out.push((p.clone(), name));
        }
    }
    out
}

pub(crate) fn ready(studio: &Studio) -> bool {
    studio.set_ready(SetModel::H3) && studio.ready(artlab_engines::catalog::SD_VULKAN.id)
}

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, tool: VideoPanel) {
    let ctx = ctx.clone();
    let (glyph, title, help) = match tool {
        VideoPanel::Generate => (
            icon::SPARKLE,
            "Generate",
            "Video with sound from words, made by MiniMax H3 on this machine (stable-diffusion.cpp, Vulkan). Optionally from a start picture, to an end picture, or both (the same picture: a seamless loop). Each press makes one or more tries: one video in the Gallery with a version per seed.",
        ),
        VideoPanel::References => (
            icon::IMAGES,
            "References",
            "Video from pictures, clips and sounds you name in the words (MiniMax H3 Ref2VA): the same character in a new scene, a voice or a song to follow, a clip to restyle. Up to 9 pictures, 3 clips and 3 sounds.",
        ),
        _ => (
            icon::ARROW_LINE_RIGHT,
            "Extend",
            "Continue the video in the player: a new part that starts from its last frames and sound, joined on as a new version.",
        ),
    };
    theme::workspace_panel(ui, studio, glyph, title, help, |ui, s| form(ui, s, &ctx, tool), |ui, s| footer(ui, s, tool));
}

/// What is missing in Setup, when something is.
pub(super) fn setup_card(ui: &mut egui::Ui, studio: &mut Studio) {
    if !ready(studio) {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            let what = if studio.ready(MINIMAX_H3.id) { "stable-diffusion.cpp with MiniMax H3 isn't there" } else { "MiniMax H3 isn't installed" };
            ui.label(RichText::new(format!("{}  {what}", icon::WARNING)).color(*WARN));
            ui.label(theme::weak("The Video studio needs MiniMax H3 (about 36 GB) and stable-diffusion.cpp r1254 or later. Setup shows both, their licences and where they are looked for."));
            if theme::link(ui, icon::GEAR_SIX, "Open Setup", true).clicked() {
                crate::ui::open_setup(studio);
            }
        });
        ui.add_space(6.0);
    }
}

fn form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, tool: VideoPanel) {
    setup_card(ui, studio);
    crate::setup::chip(ui, studio, SetModel::H3);
    ui.add_space(6.0);
    if tool == VideoPanel::Extend {
        extend_form(ui, studio, ctx);
        return;
    }
    target_row(ui, studio);
    if tool == VideoPanel::Generate {
        ui.add_space(6.0);
        pictures(ui, studio, ctx);
    } else {
        ui.add_space(6.0);
        references(ui, studio, ctx);
    }
    ui.add_space(6.0);
    words(ui, studio, ctx, tool);
    ui.add_space(6.0);
    sound(ui, studio);
    ui.add_space(6.0);
    shape_and_length(ui, studio, tool);
    ui.add_space(6.0);
    quality(ui, studio, tool);
    advanced(ui, studio);
}

/// VIDEO: a new one (with an optional name), or new versions of the one in the player. New version fills the form
/// from the version in the player (and follows it when another one is picked); New video starts empty (or with the
/// draft put aside).
fn target_row(ui: &mut egui::Ui, studio: &mut Studio) {
    let open = super::shown(studio);
    theme::section(ui, "Video");
    let f = &mut studio.video.form;
    if open.is_none() {
        f.as_version = false;
    }
    let switched = theme::segmented_enabled(
        ui,
        &mut f.as_version,
        &[(false, "New video", "its own card"), (true, "New version", "of the open video")],
        &|v| (v && open.is_none()).then_some("Open a video first: its new versions go with it"),
    );
    if switched {
        if studio.video.form.as_version {
            studio.video.form.as_version = false;
            to_version(studio, true);
        } else {
            to_new(studio);
        }
    } else if studio.video.form.as_version && studio.video.form.loaded != studio.video.shown {
        load_shown(studio);
    }
    ui.add_space(4.0);
    let made_from = studio.video.form.as_version.then(|| made_with(studio)).flatten().map(|(n, _)| n);
    let f = &mut studio.video.form;
    match (&open, f.as_version) {
        (Some((a, _)), true) => {
            let from = made_from.map_or(String::new(), |n| format!(" Filled in from v{n}: change the words."));
            ui.label(theme::weak(format!("Adds versions to “{}”.{from}", truncate(&a.name, 40))));
        }
        _ => {
            theme::text_line(ui, &mut f.name, "Name (optional; else the words)");
        }
    }
}

/// The Generate or References job the version in the player was made with, and that version's number: for a version
/// made by Extend, Upscale or Finish, the one it came from (their records name it, "from": "v2").
pub(super) fn made_with(studio: &Studio) -> Option<(usize, VideoJob)> {
    let (a, file) = super::shown(studio)?;
    let step = a.step(artlab_core::plan::Step::Video)?;
    let lib = studio.runner.library();
    let mut i = file?.0;
    for _ in 0..16 {
        let rec = artlab_core::provenance::Record::read(&lib.abs(&a, step.versions.get(i)?))?;
        if let Some(job) = VideoJob::from_record(&rec.settings).filter(|j| matches!(j.tool, VideoTool::Generate | VideoTool::References)) {
            return Some((step.number(i), job));
        }
        let from: usize = rec.settings["from"].as_str()?.trim_start_matches('v').parse().ok()?;
        i = (0..step.versions.len()).find(|&k| step.number(k) == from)?;
    }
    None
}

/// Fill the form from the version in the player (the seed mode stays as it is); a References take opens References,
/// a Generate take Generate.
fn load_shown(studio: &mut Studio) {
    if let Some((_, job)) = made_with(studio) {
        crate::setup::restore_set(studio, SetModel::H3, job.set.as_deref());
        studio.video.form.take(&job);
        if studio.video.tool != VideoPanel::Finish {
            studio.video.tool = if job.tool == VideoTool::References { VideoPanel::References } else { VideoPanel::Generate };
        }
    }
    studio.video.form.loaded = studio.video.shown.clone();
}

/// New version, with the form filled from the version in the player and its seed (`same_seed`: change the words and
/// see the same take; else new seeds). Words typed for a new video and not made yet are put aside first.
pub(super) fn to_version(studio: &mut Studio, same_seed: bool) {
    if !studio.video.form.as_version {
        let made = made_with(studio).map(|(_, j)| if j.typed.trim().is_empty() { j.words } else { j.typed });
        let f = &mut studio.video.form;
        if !f.words.trim().is_empty() && made.as_deref().map(str::trim) != Some(f.words.trim()) {
            f.draft = Some(Box::new(VideoForm { draft: None, loaded: None, ..f.clone() }));
        }
    }
    load_shown(studio);
    let f = &mut studio.video.form;
    f.as_version = true;
    f.fixed_seed = same_seed;
}

/// New video: the draft put aside, else an empty form.
pub(super) fn to_new(studio: &mut Studio) {
    let draft = studio.video.form.draft.take();
    studio.video.form = draft.map_or_else(|| VideoForm::fresh(studio), |d| *d);
    studio.video.form.as_version = false;
}

/// A picture slot: its thumbnail with a clear button, else From the Gallery / From a file.
fn slot(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, which: Slot, caption: &str, w: f32) {
    let file = match which {
        Slot::Start => studio.video.form.start.clone(),
        _ => studio.video.form.end.clone(),
    };
    ui.vertical(|ui| {
        ui.set_width(w);
        ui.label(RichText::new(caption).size(11.5).color(*TEXT3));
        let (r, resp) = ui.allocate_exact_size(vec2(w, w * 0.62), Sense::click());
        ui.painter().rect_filled(r, 8, *CARD);
        match file.as_ref().and_then(|p| crate::ui::thumb(ctx, &mut studio.textures, p, 256)) {
            Some(t) => {
                crate::ui::picture_in(ui, &t, r.shrink(3.0), false);
                let x = egui::Rect::from_min_size(r.right_top() + vec2(-24.0, 4.0), vec2(20.0, 20.0));
                ui.painter().circle_filled(x.center(), 10.0, theme::shade(190));
                ui.painter().text(x.center(), egui::Align2::CENTER_CENTER, icon::X, egui::FontId::proportional(12.0), theme::OVER);
                if ui.interact(x, ui.id().with(("clear", caption)), Sense::click()).on_hover_text("Leave it out").clicked() {
                    match which {
                        Slot::Start => studio.video.form.start = None,
                        _ => studio.video.form.end = None,
                    }
                }
            }
            None => {
                ui.painter().rect_stroke(r, 8, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
                ui.painter().text(
                    r.center(),
                    egui::Align2::CENTER_CENTER,
                    format!("{}  none", icon::IMAGE_SQUARE),
                    egui::FontId::proportional(12.0),
                    *TEXT3,
                );
            }
        }
        let hint = "Pick a picture from the Gallery";
        let resp = match &file {
            Some(p) => crate::ui::peek(resp, ctx, &mut studio.textures, p, hint, egui::RectAlign::RIGHT_START),
            None => resp.on_hover_text(hint),
        };
        if resp.clicked() {
            studio.video.picking = Some(which);
        }
        ui.horizontal(|ui| {
            if theme::link(ui, icon::SQUARES_FOUR, "Gallery", true).clicked() {
                studio.video.picking = Some(which);
            }
            if theme::link(ui, icon::FOLDER_OPEN, "File", true).clicked() {
                crate::ui::pick_file(studio, FilePurpose::VideoMedia(which));
            }
        });
    });
}

fn pictures(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    theme::section(ui, "Pictures");
    let w = (ui.available_width() - 10.0) / 2.0;
    ui.horizontal(|ui| {
        slot(ui, studio, ctx, Slot::Start, "Start (first frame)", w);
        ui.add_space(2.0);
        if studio.video.form.looped {
            ui.vertical(|ui| {
                ui.set_width(w);
                ui.label(RichText::new("End").size(11.5).color(*TEXT3));
                ui.add_space(20.0);
                ui.label(RichText::new(format!("{}  the start picture", icon::REPEAT)).color(*TEXT2));
            });
        } else {
            slot(ui, studio, ctx, Slot::End, "End (last frame)", w);
        }
    });
    let f = &mut studio.video.form;
    let can_loop = f.start.is_some();
    if !can_loop {
        f.looped = false;
    }
    theme::toggle_row(ui, &mut f.looped, "Seamless loop", "end on the start picture (idle animations, backgrounds)", can_loop);
    if f.start.is_none() && f.end.is_none() {
        ui.label(theme::weak("Both empty: the video is made from the words alone."));
    }
}

/// The references picked, a row each: thumbnail, `@name` (click: put it in the words), kind and file. Returns the one
/// to take out and the name to put in.
pub(super) fn reference_rows(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    refs: &[(PathBuf, String)],
) -> (Option<usize>, Option<String>) {
    let mut remove = None;
    let mut insert = None;
    for (i, (p, name)) in refs.iter().enumerate() {
        let kind = RefKind::of(p);
        ui.horizontal(|ui| {
            let (r, resp) = ui.allocate_exact_size(vec2(44.0, 44.0), Sense::hover());
            ui.painter().rect_filled(r, 6, *CARD);
            let pic = match kind {
                Some(RefKind::Picture) => Some(p.clone()),
                Some(RefKind::Video) => Some(artlab_pipeline::video::poster_of(p)).filter(|q| q.is_file()),
                _ => None,
            };
            match pic.as_ref().and_then(|q| crate::ui::thumb(ctx, &mut studio.textures, q, 96)) {
                Some(t) => {
                    crate::ui::picture_in(ui, &t, r.shrink(2.0), false);
                }
                None => {
                    let g = if kind == Some(RefKind::Sound) { icon::WAVEFORM } else { icon::FILM_STRIP };
                    ui.painter().text(r.center(), egui::Align2::CENTER_CENTER, g, egui::FontId::proportional(18.0), *TEXT2);
                }
            }
            if let Some(q) = &pic {
                crate::ui::peek(resp, ctx, &mut studio.textures, q, "", egui::RectAlign::RIGHT_START);
            }
            ui.vertical(|ui| {
                let what = match kind {
                    Some(RefKind::Picture) => "picture",
                    Some(RefKind::Video) => "clip",
                    Some(RefKind::Sound) => "sound",
                    None => "?",
                };
                if ui
                    .add(egui::Label::new(RichText::new(format!("@{name}")).font(theme::medium(13.0)).color(*ACCENT)).sense(Sense::click()))
                    .on_hover_text("Put it in the words, at the cursor")
                    .clicked()
                {
                    insert = Some(name.clone());
                }
                ui.label(
                    RichText::new(format!(
                        "{what} · {}",
                        truncate(&p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), 24)
                    ))
                    .size(11.0)
                    .color(*TEXT3),
                );
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if theme::icon_button(ui, icon::X, false, "Take it out").clicked() {
                    remove = Some(i);
                }
            });
        });
    }
    (remove, insert)
}

/// The box with the words of Generate and References.
fn words_id() -> egui::Id {
    egui::Id::new("video-words")
}

fn references(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    theme::section(ui, "References");
    let refs = studio.video.form.refs.clone();
    let (remove, insert) = reference_rows(ui, studio, ctx, &refs);
    let f = &mut studio.video.form;
    if let Some(i) = remove {
        f.refs.remove(i);
    }
    if let Some(n) = insert {
        theme::put_in(ctx, words_id(), &mut f.words, &format!("@{n}"));
    }
    let count = |k: RefKind| f.refs.iter().filter(|(p, _)| RefKind::of(p) == Some(k)).count();
    let (np, nv, ns) = (count(RefKind::Picture), count(RefKind::Video), count(RefKind::Sound));
    let room = f.refs.len() < h3::MAX_REF_FILES;
    ui.horizontal_wrapped(|ui| {
        if theme::link(ui, icon::SQUARES_FOUR, "From the Gallery", room).clicked() {
            studio.video.picking = Some(Slot::Reference);
        }
        if theme::link(ui, icon::FOLDER_OPEN, "From a file", studio.video.form.refs.len() < h3::MAX_REF_FILES).clicked() {
            crate::ui::pick_file(studio, FilePurpose::VideoMedia(Slot::Reference));
        }
    });
    let f = &studio.video.form;
    let over = np > h3::MAX_REF_PICTURES || nv > h3::MAX_REF_VIDEOS || ns > h3::MAX_REF_SOUNDS;
    let text = format!("{np} of 9 pictures · {nv} of 3 clips · {ns} of 3 sounds");
    ui.label(RichText::new(text).size(11.5).color(if over { *WARN } else { *TEXT3 }));
    if f.refs.is_empty() {
        ui.label(theme::weak(
            "Add a character, a place, a clip or a song, then name it in the words: “@knight walks into @hall, music like @theme”.",
        ));
    } else if !f.refs.iter().any(|(_, n)| f.words.contains(&format!("@{n}"))) {
        ui.label(RichText::new("Name the references in the words (click a name to put it in).").size(11.5).color(*WARN));
    }
}

fn words(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, tool: VideoPanel) {
    theme::section(ui, "What happens");
    let f = &mut studio.video.form;
    let hint = if tool == VideoPanel::References {
        "e.g. @knight walks slowly into @hall, looks up at the banners; camera follows from behind"
    } else {
        "e.g. a red fox trots through fresh snow at dawn, the camera follows low beside it"
    };
    theme::words_box(ui, words_id(), &mut f.words, hint, 5);
    if tool == VideoPanel::Generate {
        ui.horizontal_wrapped(|ui| {
            for (name, words) in STARTERS {
                if theme::chip(ui, name, f.words == words).on_hover_text(words).clicked() {
                    f.words = words.to_string();
                }
            }
        });
    }
    ui.label(theme::weak(
        "Who, what, where, how the camera moves; times like “at 3 s” are understood. Shot by shot reads best: [Shot 1] …, [Shot 2] …",
    ));
    crate::image_studio::helper_row(ui, studio, ctx, HelperFor::VideoWords);
    // Spoken lines.
    ui.add_space(4.0);
    let f = &mut studio.video.form;
    let mut remove = None;
    for (i, l) in f.lines.iter_mut().enumerate() {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut l.who).hint_text("Who (the old sailor)").desired_width(ui.available_width() - 150.0),
                );
                egui::ComboBox::from_id_salt(("say-lang", i))
                    .selected_text(if l.language.is_empty() { "English" } else { l.language.as_str() })
                    .width(100.0)
                    .show_ui(ui, |ui| {
                        for s in SPOKEN {
                            ui.selectable_value(&mut l.language, s.to_string(), *s);
                        }
                    });
                if theme::icon_button(ui, icon::X, false, "Take the line out").clicked() {
                    remove = Some(i);
                }
            });
            ui.add(
                egui::TextEdit::multiline(&mut l.words)
                    .hint_text("What they say, in that language")
                    .desired_rows(2)
                    .desired_width(f32::INFINITY),
            );
        });
    }
    if let Some(i) = remove {
        f.lines.remove(i);
    }
    if !f.silent
        && theme::link(ui, icon::CHAT_CIRCLE_TEXT, "Someone speaks…", f.lines.len() < 6)
            .on_hover_text("A spoken line, lip-synced, in one of 11 languages")
            .clicked()
    {
        f.lines.push(VideoLine { language: "English".into(), ..Default::default() });
    }
}

fn sound(ui: &mut egui::Ui, studio: &mut Studio) {
    theme::section(ui, "Sound");
    let f = &mut studio.video.form;
    theme::segmented(ui, &mut f.silent, &[(false, "With sound", "made with the picture"), (true, "Silent", "no sound")]);
    if !f.silent {
        ui.add_space(4.0);
        theme::text_line(ui, &mut f.sound, "Sounds: e.g. wind in the pines, footsteps on snow");
        ui.add_space(2.0);
        theme::text_line(ui, &mut f.music, "Music under it (optional): e.g. a quiet harp");
    }
}

fn shape_and_length(ui: &mut egui::Ui, studio: &mut Studio, tool: VideoPanel) {
    let f = &mut studio.video.form;
    ui.horizontal(|ui| {
        theme::section(ui, "Length");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(format!("{:.1} s", h3::seconds_of(h3::frames_for(f.seconds)))).color(*TEXT2))
                .on_hover_text("H3 makes 17k + 5 frames at 24 fps: the nearest length to the one asked for");
        });
    });
    let mut s = f.seconds;
    if theme::slider(ui, &mut s, h3::MIN_SECONDS..=h3::MAX_SECONDS, ui.available_width()).changed() {
        f.seconds = s.round();
    }
    ui.add_space(4.0);
    theme::section(ui, "Shape");
    let own = f.start.as_ref().or(f.end.as_ref()).and_then(|p| artlab_geo::picture::dimensions(p).ok());
    ui.horizontal_wrapped(|ui| {
        for (v, label) in SHAPES {
            let usable = v != "picture" || (tool == VideoPanel::Generate && (f.start.is_some() || f.end.is_some()));
            let outline = match v {
                "picture" => own,
                v => v.split_once(':').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))),
            };
            if !usable {
                // The row's last chip (add_enabled_ui would keep the row from wrapping).
                ui.disable();
            }
            if theme::shape_chip(ui, label, outline, f.shape == v).clicked() {
                f.shape = v;
            }
        }
    });
    if f.shape == "picture" && tool != VideoPanel::Generate {
        f.shape = "16:9";
    }
}

/// Fast, as the set in use makes it (HyperFlow H3 Flash in Default, a LoRA of the person's, or built in), off while
/// it can't run.
pub(super) fn fast_row(ui: &mut egui::Ui, studio: &mut Studio) {
    let by_references = matches!(studio.video.tool, VideoPanel::References | VideoPanel::Edit);
    let ready = studio.fast_ready(SetModel::H3, by_references);
    let words = studio.fast_words(SetModel::H3);
    let f = &mut studio.video.form;
    if ready.is_err() {
        f.fast = false;
    }
    let sub = if ready.is_ok() { words } else { "can't run with this set: see Setup › Video".into() };
    theme::toggle_row(ui, &mut f.fast, "Fast", &sub, ready.is_ok())
        .on_hover_text(ready.err().unwrap_or_else(|| "The set in use's Fast recipe".into()));
}

fn quality(ui: &mut egui::Ui, studio: &mut Studio, tool: VideoPanel) {
    let upscaler = studio.ready(artlab_engines::catalog::MINIMAX_H3_UPSCALER.id);
    theme::section(ui, "Quality");
    theme::segmented(ui, &mut studio.video.form.short, &[(480, "Draft", "480p, quicker"), (768, "Full size", "768p, H3's own")]);
    ui.add_space(4.0);
    fast_row(ui, studio);
    let f = &mut studio.video.form;
    let keyframes = tool == VideoPanel::Generate && (f.start.is_some() || f.end.is_some());
    let can = upscaler && !keyframes;
    let sub = if !upscaler {
        "install minimax-h3-upscaler in Setup"
    } else if keyframes {
        "not with start/end pictures: use Finish › Upscale after"
    } else {
        "draw at the size above, then a second pass up to 768p in the same run"
    };
    if !can {
        f.upscale = false;
    }
    theme::toggle_row(ui, &mut f.upscale, "Upscale", sub, can);
    let (w, h, frames) = f.size(match tool {
        VideoPanel::References => VideoTool::References,
        _ => VideoTool::Generate,
    });
    ui.label(theme::weak(format!("{w}×{h} · {frames} frames")));
    ui.add_space(4.0);
    tries_and_seed(ui, f);
}

pub(super) fn tries_and_seed(ui: &mut egui::Ui, f: &mut VideoForm) {
    let tw = theme::tile_width(ui, 2);
    ui.horizontal(|ui| {
        theme::tile(ui, tw, "Tries", |ui| theme::stepper(ui, &mut f.tries, 1..=4));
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
}

pub(super) fn advanced(ui: &mut egui::Ui, studio: &mut Studio) {
    if !theme::fold(ui, "video-adv", "Advanced", false) {
        return;
    }
    let standard = studio.standard_steps(SetModel::H3, FULL_STEPS);
    // Fast with HyperFlow (docs/video-studio.md#fast-is-hyperflow-h3-flash): its factored layers take LoRAs made for it, not those for
    // full H3.
    let flash = studio.video.form.fast && matches!(studio.recipe(SetModel::H3).fast.way, Some(FastWay::Turbo) | None);
    let f = &mut studio.video.form;
    if !f.fast {
        let mut s = f.steps as f32;
        if theme::slider_row(ui, "Steps", &format!("{}", f.steps), &mut s, 12.0..=50.0).changed() {
            f.steps = s.round() as u32;
        }
        ui.label(theme::weak(format!(
            "Without Fast: the set's Standard is {} steps. MiniMax's own schedule uses 50; 30 keeps most of it in well over half the time.",
            standard
        )));
        ui.add_space(4.0);
    }
    theme::section(ui, "LoRAs");
    let mut remove = None;
    for (i, (p, k)) in f.loras.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(truncate(&p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), 22)).color(*TEXT),
            );
            ui.add(egui::DragValue::new(k).range(-2.0..=2.0).speed(0.01).fixed_decimals(2));
            if theme::icon_button(ui, icon::X, false, "Take it out").clicked() {
                remove = Some(i);
            }
        });
    }
    if let Some(i) = remove {
        f.loras.remove(i);
    }
    if theme::link(ui, icon::PLUS, "Add a LoRA (.safetensors)…", f.loras.len() < 4).clicked() {
        crate::ui::pick_file(studio, FilePurpose::VideoLora);
    }
    if flash {
        let text = "Fast draws with HyperFlow H3 Flash: LoRAs made for full MiniMax H3 don't fit it, LoRAs made for \
                    HyperFlow do. Switch Fast off to use a full-H3 LoRA.";
        ui.label(if studio.video.form.loras.is_empty() { theme::weak(text) } else { RichText::new(text).size(11.5).color(*theme::WARN) });
    } else {
        ui.label(theme::weak("LoRAs made for MiniMax H3 (FL2VA), e.g. from Hugging Face or Civitai."));
    }
}

fn extend_form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let open = super::shown(studio);
    theme::section(ui, "Continue");
    match &open {
        Some((a, Some((i, _)))) => {
            let num = a.step(artlab_core::plan::Step::Video).map_or(i + 1, |r| r.number(*i));
            ui.label(theme::weak(format!(
                "“{}” v{num}: the new part starts on its last frame, in the same shot; its words and sound go on.",
                truncate(&a.name, 36)
            )));
        }
        _ => {
            ui.label(RichText::new("Open a video first (Gallery).").color(*WARN));
        }
    }
    ui.add_space(6.0);
    theme::section(ui, "What happens next");
    let f = &mut studio.video.form;
    theme::text_box(ui, &mut f.next, "e.g. the fox stops, looks back over its shoulder, then runs off into the trees", 5);
    ui.label(theme::weak("Say what changes; the place, the light and the sound carry on by themselves."));
    crate::image_studio::helper_row(ui, studio, ctx, HelperFor::VideoNext);
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        theme::section(ui, "Add");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let secs = studio.video.form.seconds;
            ui.label(RichText::new(format!("{:.1} s", h3::seconds_of(h3::frames_for(secs)))).color(*TEXT2));
        });
    });
    let f = &mut studio.video.form;
    let mut s = f.seconds;
    if theme::slider(ui, &mut s, h3::MIN_SECONDS..=10.0, ui.available_width()).changed() {
        f.seconds = s.round();
    }
    ui.add_space(4.0);
    fast_row(ui, studio);
    let drawn = extend_size(studio).filter(|(w, h, small)| *small && *w > 0 && *h > 0);
    let size = match drawn {
        Some((w, h, _)) => format!("The new part is drawn at {w}×{h} (H3's range) and scaled to the video's size."),
        None => "The size is the video's own.".into(),
    };
    ui.label(theme::weak(format!("{size} Each press adds one version: the whole video, longer.")));
}

/// The size Extend draws the open clip's new part at, and whether that isn't the clip's own.
fn extend_size(studio: &Studio) -> Option<(u32, u32, bool)> {
    let (_, file) = super::shown(studio)?;
    let s = artlab_core::provenance::Record::read(&file?.1)?.settings;
    let (w, h) = (s["width"].as_u64()? as u32, s["height"].as_u64()? as u32);
    let (ew, eh) = h3::extend_size(w, h);
    Some((ew, eh, (ew, eh) != (h3::clean_size(w), h3::clean_size(h))))
}

/// The video a press adds versions to: the one in the player, when New version is picked (always for Extend).
pub(super) fn target(studio: &Studio, tool: VideoPanel) -> Option<(String, String)> {
    if tool != VideoPanel::Extend && !studio.video.form.as_version {
        return None;
    }
    super::shown(studio).map(|(a, _)| (a.id, a.name))
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio, tool: VideoPanel) {
    let f = &studio.video.form;
    let vt = match tool {
        VideoPanel::Generate => VideoTool::Generate,
        VideoPanel::References => VideoTool::References,
        _ => VideoTool::Extend,
    };
    let n = if tool == VideoPanel::Extend { 1 } else { f.tries.max(1) };
    let secs = h3::seconds_of(h3::frames_for(f.seconds));
    let note = match tool {
        VideoPanel::Extend => format!("+{secs:.1} s · {}", if f.fast { "Fast" } else { "full steps" }),
        _ => {
            let (w, h, _) = f.size(vt);
            let seeds = if f.fixed_seed { format!("seeds {} – {}", f.seed, f.seed + n as u64 - 1) } else { "random seeds".into() };
            format!("{n} × {secs:.1} s · {w}×{h} · {seeds}")
        }
    };
    let note = match target(studio, tool) {
        Some((_, name)) if tool != VideoPanel::Extend => format!("{note} · versions of “{}”", truncate(&name, 20)),
        _ => note,
    };
    crate::ws::footer_note(ui, &note);
    ui.add_space(4.0);
    let f = &studio.video.form;
    let has_words = match tool {
        VideoPanel::Extend => !f.next.trim().is_empty() && target(studio, tool).is_some(),
        VideoPanel::References => !f.words.trim().is_empty() && !f.refs.is_empty(),
        _ => !f.words.trim().is_empty() || !f.lines.is_empty(),
    };
    let ok = has_words && ready(studio);
    let label = match (tool, n) {
        (VideoPanel::Extend, _) => "Extend".to_string(),
        (_, 1) => "Generate".to_string(),
        (_, n) => format!("Generate {n}"),
    };
    // Extend's size is already the one the new part is drawn at; how long the clip is doesn't matter.
    let clip = if tool == VideoPanel::Extend { extend_size(studio).map(|(w, h, _)| (w, h, 0)) } else { None };
    let mut job = f.job(vt, 0);
    super::stamp(studio, &mut job);
    let est = studio.runner.estimate_video(&job, clip).times(n);
    if crate::ui::run_button(ui, &label, est, ok).clicked() {
        run(studio, tool);
    }
}

/// The tries on the GPU queue, all as versions of one video (a new one, or the open one); it goes in the player.
pub(super) fn run(studio: &mut Studio, tool: VideoPanel) {
    let target = target(studio, tool).map(|(id, _)| id);
    if tool == VideoPanel::Extend && target.is_none() {
        return studio.toast("Open a video to extend.", true);
    }
    let new_video = target.is_none();
    let vt = match tool {
        VideoPanel::Generate => VideoTool::Generate,
        VideoPanel::References => VideoTool::References,
        _ => VideoTool::Extend,
    };
    let f = &studio.video.form;
    let name = f.name.trim().to_string();
    let n = if tool == VideoPanel::Extend { 1 } else { f.tries.max(1) };
    let first = if f.fixed_seed { f.seed } else { random_seed() % 1_000_000 };
    let from = (tool == VideoPanel::Extend).then(|| super::shown(studio).and_then(|(_, file)| file.map(|(i, _)| i))).flatten();
    let jobs: Vec<VideoJob> = (0..n).map(|t| VideoJob { from, ..f.job(vt, first + t as u64) }).collect();
    let mut into: Option<String> = target;
    for mut job in jobs {
        super::stamp(studio, &mut job);
        match studio.runner.video(into.as_deref(), &name, job) {
            Ok((a, _)) => into = Some(a.id),
            Err(e) => {
                studio.toast(format!("{e:#}"), true);
                break;
            }
        }
    }
    if let Some(id) = into {
        if studio.video.form.fixed_seed {
            studio.video.form.seed += n as u64;
        }
        if new_video {
            studio.video.form.name.clear();
        }
        studio.refresh_assets();
        super::show_video(studio, &id, None);
        // The form is what was just sent: New version mustn't refill it from the video's current version.
        studio.video.form.loaded = studio.video.shown.clone();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jobs_from_the_form() {
        let f = VideoForm {
            words: "@knight walks into @hall".into(),
            refs: vec![
                ("/p/knight.png".into(), "knight".into()),
                ("/p/hall.jpg".into(), "hall".into()),
                ("/s/theme.wav".into(), "theme".into()),
            ],
            ..Default::default()
        };
        let j = f.job(VideoTool::References, 5);
        assert_eq!(j.words, "<Picture 1> walks into <Picture 2>");
        assert_eq!((j.pictures.len(), j.sounds.len(), j.seed), (2, 1, Some(5)));
        let g = VideoForm { words: "x".into(), start: Some("/p/a.png".into()), looped: true, upscale: true, ..Default::default() };
        let j = g.job(VideoTool::Generate, 1);
        assert_eq!(j.end, j.start, "a loop ends on its start");
        assert!(!j.upscale, "no second pass with keyframes");
        let mut h = VideoForm::default();
        h.take(&j);
        assert!(h.looped && h.end.is_none());
        assert_eq!(ref_name(std::path::Path::new("/a/Knight-2.png"), &[]), "knight2");
        assert_eq!(ref_name(std::path::Path::new("/a/knight.png"), &[(PathBuf::new(), "knight".into())]), "knight2");
        assert_eq!(ref_name(std::path::Path::new("/a/01.png"), &[]), "ref01");
    }

    #[test]
    fn a_references_take_comes_back_with_its_names() {
        let f = VideoForm {
            words: "@knight2 bows to @knight in @hall, @hallx hums".into(),
            refs: vec![
                ("/p/knight.png".into(), "knight".into()),
                ("/p/k.png".into(), "knight2".into()),
                ("/v/hall.mp4".into(), "hall".into()),
            ],
            ..Default::default()
        };
        let j = f.job(VideoTool::References, 3);
        assert_eq!(j.words, "<Picture 2> bows to <Picture 1> in <Video 1>, <Video 1>x hums");
        let mut g = VideoForm::default();
        g.take(&j);
        assert_eq!(g.words, f.words, "the words as typed, not H3's tags");
        let names: Vec<&str> = g.refs.iter().map(|(_, n)| n.as_str()).collect();
        assert_eq!(names, ["knight", "knight2", "hall"]);
        assert_eq!(g.job(VideoTool::References, 3).words, j.words);
        // A Generate take has no references.
        g.take(&VideoForm { words: "a fox".into(), ..Default::default() }.job(VideoTool::Generate, 1));
        assert!(g.refs.is_empty());
        assert_eq!(g.words, "a fox");
    }
}
