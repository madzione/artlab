//! Video › Edit (docs/video-studio.md#edit): change one thing in the video in the player and keep the rest. The version being edited
//! stays the source while its results are looked at (Before | After over the picture), so another try starts from the
//! same clip; "Edit this version" goes on from a result. Every try is a new version.

use std::path::{Path, PathBuf};

use artlab_core::Asset;
use artlab_core::plan::Step;
use artlab_core::provenance::Record;
use artlab_engines::video as h3;
use artlab_pipeline::{VideoJob, VideoTool, video_edit};
use bevy_egui::egui;
use egui::{Rect, RichText, Sense, vec2};

use super::forms::{self, ready};
use super::{Slot, VideoPanel, shown};
use crate::fresh::What;
use crate::state::{FilePurpose, HelperFor, Studio};
use crate::theme::{self, WARN, icon};
use crate::ui::{random_seed, truncate};

/// Starting points (a chip fills the words).
const IDEAS: [(&str, &str); 7] = [
    ("Replace…", "Replace the  with "),
    ("Remove…", "Remove the "),
    ("Clothes…", "Dress the  in "),
    ("New background", "Replace the background with "),
    ("Season", "Make it autumn: all the snow is gone, the ground is covered with fallen golden leaves, golden trees, low warm sun."),
    ("Weather", "Make it rain hard, with wet ground and grey light."),
    ("Night", "Make it night, lit by the moon."),
];

#[derive(Default, Clone)]
pub struct EditForm {
    /// The asset and the version edited (its file: it stays the same one when versions come and go).
    pub source: Option<(String, PathBuf)>,
    /// The result shown as After.
    result: Option<PathBuf>,
    /// How many versions the video had when last looked: one more made from the source is shown when it arrives.
    seen: usize,
    pub words: String,
    /// Pictures of what to put in, with the names the words call them.
    pub pictures: Vec<(PathBuf, String)>,
    pub new_sound: bool,
    pub sound: String,
    pub music: String,
}

impl EditForm {
    /// Start over (docs/studio-ui.md#start-over) on the same clip: the words, pictures and sounds go, or the sound choice becomes the
    /// default (sounds that stay keep it on New), or both.
    pub(crate) fn start_over(&mut self, what: What) {
        if what.inputs() {
            self.words.clear();
            self.pictures.clear();
            self.sound.clear();
            self.music.clear();
        }
        if what.settings() {
            self.new_sound &= !(self.sound.trim().is_empty() && self.music.trim().is_empty());
        }
    }
}

/// What the form needs to know about the clip being edited.
struct Clip {
    asset: Asset,
    index: usize,
    file: PathBuf,
    number: usize,
    width: u32,
    height: u32,
    frames: u32,
    sound: bool,
}

fn files(studio: &Studio, a: &Asset) -> Vec<PathBuf> {
    let lib = studio.runner.library();
    a.step(Step::Video).map(|r| r.versions.iter().map(|v| lib.abs(a, v)).collect()).unwrap_or_default()
}

fn clip(studio: &Studio) -> Option<Clip> {
    let (id, file) = studio.video.edit.source.clone()?;
    let asset = studio.assets.iter().find(|a| a.id == id)?.clone();
    let index = files(studio, &asset).iter().position(|f| *f == file)?;
    let number = asset.step(Step::Video)?.number(index);
    let s = Record::read(&file)?.settings;
    let n = |k: &str| s[k].as_u64().map(|v| v as u32);
    let frames = n("frames").unwrap_or((s["seconds"].as_f64()? * h3::FPS as f64).round() as u32);
    let sound = s["sound"].as_bool().unwrap_or(true);
    Some(Clip { index, file, number, width: n("width")?, height: n("height")?, frames, sound, asset })
}

/// Whether the version `file` of `a` is an edit of the version `src`.
fn edit_of(a: &Asset, all: &[PathBuf], file: &Path, src: &Path) -> bool {
    let (Some(step), Some(i)) = (a.step(Step::Video), all.iter().position(|f| f == src)) else { return false };
    Record::read(file)
        .is_some_and(|r| r.settings["tool"] == "edit" && r.settings["from"].as_str() == Some(format!("v{}", step.number(i)).as_str()))
}

/// Keep the source in step with the player: another video or version picked becomes the source; a result made from
/// the source is shown as After and leaves it alone.
pub(super) fn follow(studio: &mut Studio) {
    let Some((a, Some((_, path)))) = shown(studio) else { return };
    let all = files(studio, &a);
    let src = studio.video.edit.source.clone().filter(|(id, f)| *id == a.id && all.contains(f)).map(|(_, f)| f);
    if let Some(src) = src {
        let grown = all.len() > studio.video.edit.seen;
        studio.video.edit.seen = all.len();
        if grown
            && let Some(new) = all.last()
            && edit_of(&a, &all, new, &src)
        {
            studio.video.edit.result = Some(new.clone());
            return super::show_video(studio, &a.id, Some(all.len() - 1));
        }
        if path == src {
            return;
        }
        if edit_of(&a, &all, &path, &src) {
            studio.video.edit.result = Some(path);
            return;
        }
    }
    let e = &mut studio.video.edit;
    (e.source, e.result, e.seen) = (Some((a.id, path)), None, all.len());
}

/// The version in the player becomes the one edited.
fn edit_shown(studio: &mut Studio) {
    if let Some((a, Some((_, path)))) = shown(studio) {
        let e = &mut studio.video.edit;
        (e.source, e.result) = (Some((a.id, path)), None);
    }
}

/// Open Edit on the version in the player.
pub(super) fn open(studio: &mut Studio) {
    studio.video.tool = VideoPanel::Edit;
    edit_shown(studio);
}

/// Back to the form a version was made with: its words, pictures and sound, on the version it was made from.
pub(super) fn reopen(studio: &mut Studio, a: &Asset, from: Option<&str>, job: &VideoJob) -> bool {
    let all = files(studio, a);
    let src = a.step(Step::Video).and_then(|s| (0..all.len()).find(|&i| Some(format!("v{}", s.number(i)).as_str()) == from));
    let Some(src) = src else {
        studio.toast("The version it was made from isn't there any more.", true);
        return false;
    };
    let e = &mut studio.video.edit;
    e.words = if job.typed.trim().is_empty() { job.words.clone() } else { job.typed.clone() };
    e.pictures = forms::reference_names(job);
    (e.new_sound, e.sound, e.music) = (job.new_sound, job.sound.clone(), job.music.clone());
    (e.source, e.result, e.seen) = (Some((a.id.clone(), all[src].clone())), None, all.len());
    let f = &mut studio.video.form;
    (f.short, f.fast, f.loras) = (job.short, job.fast, job.loras.clone());
    f.steps = job.steps.unwrap_or(f.steps);
    f.seed = job.seed.unwrap_or(f.seed);
    studio.video.tool = VideoPanel::Edit;
    true
}

/// Put another version in the player at the same moment, playing on if it played.
fn switch(studio: &mut Studio, asset: &str, index: usize, file: &Path) {
    super::show_video(studio, asset, Some(index));
    let p = &mut studio.video.play;
    let (at, playing) = (p.pos(), p.playing());
    p.open(file);
    p.seek(at.min(p.length()));
    if playing {
        p.toggle();
    }
}

/// Before | After over the picture, and "Edit this version" on a result.
pub(super) fn compare(ui: &mut egui::Ui, studio: &mut Studio, stage: Rect, busy: bool) {
    follow(studio);
    let Some((a, Some((_, path)))) = shown(studio) else { return };
    let Some((_, src)) = studio.video.edit.source.clone() else { return };
    let all = files(studio, &a);
    let Some(result) = studio.video.edit.result.clone().filter(|r| all.contains(r)) else { return };
    let was = path != src;
    let mut after = was;
    // The run's progress sits at the left.
    let room = if busy { Rect::from_min_max(egui::pos2(stage.center().x, stage.min.y), stage.max) } else { stage };
    crate::image_studio::stage_switch(ui, room, &mut after, &[(false, "Before", ""), (true, "After", "")]);
    if after != was {
        let to = if after { result } else { src };
        if let Some(i) = all.iter().position(|f| *f == to) {
            switch(studio, &a.id, i, &to);
        }
    }
    if was && !busy {
        let text = "Edit this version";
        let w = ui.painter().layout_no_wrap(format!("{}  {text}", icon::PENCIL_SIMPLE), theme::medium(12.5), *theme::TEXT).size().x + 24.0;
        let r = Rect::from_min_size(egui::pos2(stage.max.x - 12.0 - w, stage.min.y + 10.0), vec2(w, 28.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(r), |ui| {
            if theme::accent_button(ui, icon::PENCIL_SIMPLE, text, true)
                .on_hover_text("Change this result next: it becomes the video the tool works on")
                .clicked()
            {
                edit_shown(studio);
            }
        });
    }
}

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    follow(studio);
    let ctx = ctx.clone();
    theme::workspace_panel(
        ui,
        studio,
        icon::PENCIL_SIMPLE,
        "Edit",
        "Say what should change in the video in the player: replace or remove something, other clothes, another place, season or light. The movement, the camera and the timing stay. Clips up to 15 seconds; each try becomes a new version.",
        |ui, s| form(ui, s, &ctx),
        footer,
    );
}

/// The box with the words.
fn words_id() -> egui::Id {
    egui::Id::new("video-edit-words")
}

fn form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    forms::setup_card(ui, studio);
    crate::setup::chip(ui, studio, artlab_core::settings::SetModel::H3);
    ui.add_space(6.0);
    theme::section(ui, "Video");
    let c = clip(studio);
    match &c {
        Some(c) => source_card(ui, studio, ctx, c),
        None => {
            ui.label(RichText::new("Open a video first (Gallery).").color(*WARN));
        }
    }
    ui.add_space(6.0);
    theme::section(ui, "What should change?");
    let e = &mut studio.video.edit;
    theme::words_box(ui, words_id(), &mut e.words, "e.g. replace the fox with a grey wolf", 4);
    ui.horizontal_wrapped(|ui| {
        for (name, words) in IDEAS {
            if theme::chip(ui, name, false).on_hover_text(words).clicked() {
                e.words = words.to_string();
            }
        }
    });
    ui.label(theme::weak(
        "Name the thing and what it becomes, and what has to go (“the snow is gone”); everything you don't name stays as it is.",
    ));
    crate::image_studio::helper_row(ui, studio, ctx, HelperFor::VideoEdit);
    ui.add_space(6.0);
    pictures(ui, studio, ctx);
    ui.add_space(6.0);
    theme::section(ui, "Sound");
    let has = c.as_ref().is_none_or(|c| c.sound);
    let e = &mut studio.video.edit;
    let own = if has { "the video's own" } else { "it stays silent" };
    theme::segmented(ui, &mut e.new_sound, &[(false, "Keep", own), (true, "New", "made for the edit")]);
    if e.new_sound {
        ui.add_space(4.0);
        theme::text_line(ui, &mut e.sound, "Sounds: e.g. rain on leaves, paws in mud");
        ui.add_space(2.0);
        theme::text_line(ui, &mut e.music, "Music under it (optional): e.g. a quiet harp");
    }
    ui.add_space(6.0);
    theme::section(ui, "Quality");
    if let Some(c) = c.as_ref().filter(|c| c.width.min(c.height) > 480) {
        let full = c.width.min(c.height).min(768);
        let sub = if full == c.width.min(c.height) { "the video's own".to_string() } else { format!("{full}p") };
        theme::segmented(ui, &mut studio.video.form.short, &[(480, "Draft", "480p, quicker"), (768, "Full size", &sub)]);
        ui.add_space(4.0);
        let pictures = studio.video.edit.pictures.len() as u32;
        let k = h3::edit_size(c.width, c.height, c.frames, pictures, studio.video.form.short).kept;
        if k != (c.width, c.height) {
            let why = if studio.video.form.short > 480 && k.0.min(k.1) <= 480 { "This clip is too long for full size. " } else { "" };
            ui.label(theme::weak(format!("{why}The result is {}×{}; Finish › Upscale makes it larger.", k.0, k.1)));
        }
    }
    forms::fast_row(ui, studio);
    if studio.video.form.fast && !studio.ready(artlab_engines::catalog::MINIMAX_H3_REF2V_TURBO.id) {
        ui.label(theme::weak(
            "New leaves, sand or grass over a large area can come out as a dot pattern with Fast: install minimax-h3-ref2v-turbo in Setup, or switch Fast off for those.",
        ));
    }
    ui.add_space(4.0);
    forms::tries_and_seed(ui, &mut studio.video.form);
    forms::advanced(ui, studio);
}

fn can_edit(studio: &Studio, c: &Clip) -> anyhow::Result<()> {
    h3::editable(c.width, c.height, c.frames, studio.video.edit.pictures.len() as u32)
}

/// The clip being edited: its poster, name and version, length and size; what is in the way when it can't be.
fn source_card(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, c: &Clip) {
    theme::card().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            let (r, resp) = ui.allocate_exact_size(vec2(72.0, 44.0), Sense::hover());
            ui.painter().rect_filled(r, 6, *theme::CARD_HI);
            if let Some(p) = super::poster(&c.file)
                && let Some(t) = crate::ui::thumb(ctx, &mut studio.textures, &p, 128)
            {
                crate::ui::picture_in(ui, &t, r, false);
                crate::ui::peek(resp, ctx, &mut studio.textures, &p, "", egui::RectAlign::RIGHT_START);
            }
            ui.vertical(|ui| {
                ui.label(RichText::new(format!("{} · v{}", truncate(&c.asset.name, 20), c.number)).font(theme::medium(13.5)));
                let sound = if c.sound { "" } else { " · silent" };
                ui.label(theme::weak(format!("{:.1} s · {}×{}{sound}", h3::seconds_of(c.frames), c.width, c.height)));
            });
        });
    });
    if let Err(e) = can_edit(studio, c) {
        ui.label(RichText::new(format!("{e:#}")).size(12.0).color(*WARN));
        if c.frames > h3::FPS && theme::link(ui, icon::SCISSORS, "Trim it in Finish", true).clicked() {
            studio.video.tool = VideoPanel::Finish;
        }
    }
}

/// Pictures of what to put in, named in the words.
fn pictures(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    theme::section(ui, "Pictures to go by (optional)");
    let list = studio.video.edit.pictures.clone();
    let (remove, insert) = forms::reference_rows(ui, studio, ctx, &list);
    let e = &mut studio.video.edit;
    if let Some(i) = remove {
        e.pictures.remove(i);
    }
    if let Some(n) = insert {
        theme::put_in(ctx, words_id(), &mut e.words, &format!("@{n}"));
    }
    let room = e.pictures.len() < h3::MAX_REF_PICTURES;
    let unnamed = !e.pictures.is_empty() && !e.pictures.iter().any(|(_, n)| e.words.contains(&format!("@{n}")));
    let none = e.pictures.is_empty();
    ui.horizontal_wrapped(|ui| {
        if theme::link(ui, icon::SQUARES_FOUR, "From the Gallery", room).clicked() {
            studio.video.picking = Some(Slot::EditPicture);
        }
        if theme::link(ui, icon::FOLDER_OPEN, "From a file", room).clicked() {
            crate::ui::pick_file(studio, FilePurpose::VideoMedia(Slot::EditPicture));
        }
    });
    if none {
        ui.label(theme::weak("How the new thing looks: add a picture and name it, “the fox becomes @wolf”."));
    } else if unnamed {
        ui.label(RichText::new("Name the picture in the words (click its name to put it in).").size(11.5).color(*WARN));
    }
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio) {
    let c = clip(studio);
    let f = &studio.video.form;
    let n = f.tries.max(1);
    let note = match &c {
        Some(c) => {
            let pictures = studio.video.edit.pictures.len() as u32;
            let size = h3::edit_size(c.width, c.height, c.frames, pictures, f.short);
            let seeds = if f.fixed_seed { format!("seed {}", f.seed) } else { "random seeds".into() };
            format!("{n} × {:.1} s · {}×{} · {seeds}", h3::seconds_of(c.frames), size.kept.0, size.kept.1)
        }
        None => "No video open".into(),
    };
    let est = c.as_ref().map(|c| {
        let mut j = job(studio, c.index, 0);
        super::stamp(studio, &mut j);
        studio.runner.estimate_video(&j, Some((c.width, c.height, c.frames))).times(n)
    });
    crate::ws::footer_note(ui, &note);
    ui.add_space(4.0);
    let ok = ready(studio) && !studio.video.edit.words.trim().is_empty() && c.as_ref().is_some_and(|c| can_edit(studio, c).is_ok());
    let label = if n == 1 { "Edit".to_string() } else { format!("Edit · {n} tries") };
    let r = match est {
        Some(est) => crate::ui::run_button(ui, &label, est, ok),
        None => theme::run_button(ui, &label, "", ok),
    };
    if r.clicked() {
        run(studio);
    }
}

/// The job for one try on version `from`.
fn job(studio: &Studio, from: usize, seed: u64) -> VideoJob {
    let (e, f) = (&studio.video.edit, &studio.video.form);
    let words = e.words.trim();
    VideoJob {
        tool: VideoTool::Edit,
        words: video_edit::tag_pictures(words, &e.pictures),
        typed: words.to_string(),
        pictures: e.pictures.iter().map(|(p, _)| p.clone()).collect(),
        from: Some(from),
        new_sound: e.new_sound,
        sound: if e.new_sound { e.sound.trim().to_string() } else { String::new() },
        music: if e.new_sound { e.music.trim().to_string() } else { String::new() },
        short: f.short,
        fast: f.fast,
        steps: (!f.fast).then_some(f.steps),
        seed: Some(seed),
        loras: f.loras.clone(),
        ..Default::default()
    }
}

/// The tries on the GPU queue, each a version of the same video made from the same source.
pub(super) fn run(studio: &mut Studio) {
    follow(studio);
    let Some(c) = clip(studio) else { return studio.toast("Open a video to edit.", true) };
    let f = &studio.video.form;
    let n = f.tries.max(1) as u64;
    let first = if f.fixed_seed { f.seed } else { random_seed() % 1_000_000 };
    for t in 0..n {
        let mut j = job(studio, c.index, first + t);
        super::stamp(studio, &mut j);
        if let Err(e) = studio.runner.video(Some(&c.asset.id), "", j) {
            return studio.toast(format!("{e:#}"), true);
        }
    }
    if studio.video.form.fixed_seed {
        studio.video.form.seed += n;
    }
    studio.refresh_assets();
}
