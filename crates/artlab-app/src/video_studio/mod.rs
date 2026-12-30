//! The Video studio (docs/video-studio.md): video with sound from MiniMax H3 (run by stable-diffusion.cpp), beside
//! 3D, Image and Music. The top bar's 3D | Image | Music | Video switch opens it; its rail holds Generate, References,
//! Edit, Extend and Finish, the middle the player (picture, timeline, sound), the right the Gallery (videos only) and
//! Versions. Every clip is a Video version of a video asset; the work runs on the shared GPU queue. MiniMax H3 is
//! named in Setup (its row, licence and Acknowledgements), not on these screens (the person's choice, docs/video-studio.md).

mod edit;
pub(crate) mod films;
mod finish;
mod forms;
mod frames;
mod playback;
mod stage;

use std::path::PathBuf;

use artlab_core::Asset;
use artlab_core::plan::{Step, Want};
use artlab_pipeline::{RefKind, TaskId};
use bevy_egui::egui;
use egui::{Align2, FontId, Margin, RichText, Sense, Stroke, vec2};

pub use edit::EditForm;
pub use finish::{FinishForm, SaveKind};
pub use forms::VideoForm;
pub use playback::Playback;

use crate::image_studio::GalleryTab;
use crate::state::{Mode, Studio};
use crate::theme::{self, ACCENT, BG, CARD, CARD_HI, LINE, PANEL, TEXT, TEXT2, TEXT3, icon};
use crate::ui::truncate;
use crate::viewer::ViewerState;

/// The Video studio's rail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VideoPanel {
    #[default]
    Generate,
    References,
    Edit,
    Extend,
    Films,
    Finish,
}

impl VideoPanel {
    pub const ALL: [VideoPanel; 6] = [Self::Generate, Self::References, Self::Edit, Self::Extend, Self::Films, Self::Finish];

    pub fn label(self) -> &'static str {
        match self {
            Self::Generate => "Generate",
            Self::References => "References",
            Self::Edit => "Edit",
            Self::Extend => "Extend",
            Self::Films => "Films",
            Self::Finish => "Finish",
        }
    }

    pub fn from_key(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| {
            t.label().eq_ignore_ascii_case(s)
                || (s.eq_ignore_ascii_case("refs") && *t == Self::References)
                || (s.eq_ignore_ascii_case("film") && *t == Self::Films)
        })
    }

    fn glyph(self) -> &'static str {
        match self {
            Self::Generate => icon::SPARKLE,
            Self::References => icon::IMAGES,
            Self::Edit => icon::PENCIL_SIMPLE,
            Self::Extend => icon::ARROW_LINE_RIGHT,
            Self::Films => icon::FILM_STRIP,
            Self::Finish => icon::SCISSORS,
        }
    }

    fn hint(self) -> &'static str {
        match self {
            Self::Generate => "Video with sound from words, from a start picture, to an end picture, or a seamless loop",
            Self::References => "Video from pictures, clips and sounds you name in the words",
            Self::Edit => "Change one thing in the video in the player and keep the rest",
            Self::Extend => "Continue the video in the player",
            Self::Films => "Longer, cohesive films: shared look, @cast references, start/end frames, multiple tracks, render final video",
            Self::Finish => "Upscale, trim, loop, fades, soundtrack, loudness, save",
        }
    }
}

/// Video files the studio brings in (FFmpeg reads them; they are kept as MP4).
pub const CLIPS: [&str; 8] = ["mp4", "mov", "webm", "mkv", "avi", "m4v", "mpg", "ts"];

/// Where a picked file goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Slot {
    Start,
    End,
    Reference,
    /// A picture Edit goes by.
    EditPicture,
    Soundtrack,
}

pub struct VideoState {
    pub tool: VideoPanel,
    pub form: VideoForm,
    pub edit: EditForm,
    pub finish: FinishForm,
    pub films: films::FilmsState,
    /// The video asset in the player, and the version shown (None: its current one).
    pub shown: Option<(String, Option<usize>)>,
    pub tab: GalleryTab,
    pub play: Playback,
    /// The video being renamed in the player's header, and the name typed so far.
    pub renaming: Option<(String, String)>,
    /// The Gallery picker open for a slot.
    pub picking: Option<Slot>,
    /// `ARTLAB_RUN` at start (checks and screenshots): run the open tool once.
    pub demo_run: bool,
    pub demo_play: bool,
}

impl VideoState {
    pub fn new() -> Self {
        Self {
            tool: VideoPanel::Generate,
            form: VideoForm::default(),
            edit: EditForm::default(),
            finish: FinishForm::default(),
            films: films::FilmsState::new(),
            shown: None,
            tab: GalleryTab::Gallery,
            play: Playback::new(),
            renaming: None,
            picking: None,
            demo_run: false,
            demo_play: false,
        }
    }
}

/// Put a video asset (and a version of it) in the player.
/// A job draws with the set in use when it is queued; Standard's steps are left to the set (so its own schedule
/// applies) unless they were changed by hand.
pub(crate) fn stamp(studio: &Studio, job: &mut artlab_pipeline::VideoJob) {
    use artlab_core::settings::SetModel;
    if job.set.is_none() {
        job.set = Some(studio.set_in_use(SetModel::H3).name.clone());
    }
    if job.steps == studio.recipe(SetModel::H3).standard.run_steps() {
        job.steps = None;
    }
}

pub(crate) fn show_video(studio: &mut Studio, asset: &str, version: Option<usize>) {
    studio.video.shown = Some((asset.to_string(), version));
}

/// The asset in the player, and the version index shown with its file.
pub(crate) fn shown(studio: &Studio) -> Option<(Asset, Option<(usize, PathBuf)>)> {
    let (id, v) = studio.video.shown.as_ref()?;
    let a = studio.assets.iter().find(|a| &a.id == id)?.clone();
    let lib = studio.runner.library();
    let rec = a.step(Step::Video);
    let i = v.or_else(|| rec.and_then(|r| r.current));
    let file = i.and_then(|i| rec.and_then(|r| r.versions.get(i)).map(|rel| (i, lib.abs(&a, rel))));
    Some((a, file))
}

/// The video task running or waiting for `asset`, if any.
pub(crate) fn task_for(studio: &Studio, asset: &str) -> Option<(TaskId, crate::state::TaskView)> {
    studio.step_task(asset, Step::Video)
}

/// A version's poster (or its own frame when it has none).
pub(crate) fn poster(clip: &std::path::Path) -> Option<PathBuf> {
    Some(artlab_pipeline::video::poster_of(clip)).filter(|p| p.is_file())
}

/// Rename a video (an empty name keeps the one it has).
pub(crate) fn rename(studio: &mut Studio, asset: &str, name: &str) {
    if name.trim().is_empty() {
        return;
    }
    let lib = studio.runner.library();
    match lib.load(asset).and_then(|mut a| lib.rename(&mut a, name)) {
        Ok(()) => studio.refresh_assets(),
        Err(e) => studio.toast(format!("Couldn't rename it: {e:#}"), true),
    }
}

/// The middle of the top bar in Video: the clip in the player, or the open film.
pub(crate) fn breadcrumb(ui: &mut egui::Ui, studio: &mut Studio) {
    if studio.video.tool == VideoPanel::Films {
        ui.label(RichText::new("Video").size(13.0).color(*TEXT3));
        ui.label(RichText::new(icon::CARET_RIGHT).size(10.0).color(*TEXT3));
        ui.label(RichText::new("Films").size(13.0).color(*TEXT3));
        ui.label(RichText::new(icon::CARET_RIGHT).size(10.0).color(*TEXT3));
        let title = if studio.video.films.open.is_some() { truncate(&studio.video.films.title, 40) } else { "New film".into() };
        ui.label(RichText::new(title).font(theme::semibold(14.0)).color(*TEXT));
        return;
    }
    let Some((a, file)) = shown(studio) else {
        ui.label(theme::dim("No video open"));
        return;
    };
    ui.label(RichText::new("Video").size(13.0).color(*TEXT3));
    ui.label(RichText::new(icon::CARET_RIGHT).size(10.0).color(*TEXT3));
    ui.label(RichText::new(truncate(&a.name, 40)).font(theme::semibold(14.0)).color(*TEXT));
    if let Some((i, _)) = file {
        let rec = a.step(Step::Video);
        let n = rec.map_or(0, |r| r.versions.len());
        if n > 1 {
            let num = rec.map_or(i + 1, |r| r.number(i));
            ui.label(RichText::new(format!("v{num} of {n}")).size(12.0).color(*TEXT3));
        }
    }
}

/// Everything below the top bar in Video mode.
pub(crate) fn show(root: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context) {
    follow_new(studio);
    if studio.video.tool == VideoPanel::Films {
        films::sync(studio);
        films::maybe_save(studio, ctx);
    }
    if std::mem::take(&mut studio.video.demo_run) {
        match studio.video.tool {
            VideoPanel::Finish | VideoPanel::Films => {}
            VideoPanel::Edit => edit::run(studio),
            t => forms::run(studio, t),
        }
    }
    rail(root, studio);
    let left_w = if studio.video.tool == VideoPanel::Films { 368.0 } else { 340.0 };
    let side = egui::Frame::new().fill(*BG).inner_margin(Margin { left: 0, right: 8, top: 8, bottom: 8 });
    egui::Panel::left("video-tool").exact_size(left_w).resizable(false).show_separator_line(false).frame(side).show(
        root,
        |ui| match studio.video.tool {
            VideoPanel::Finish => finish::panel(ui, studio, ctx),
            VideoPanel::Edit => edit::panel(ui, studio, ctx),
            VideoPanel::Films => films::left_panel(ui, studio, ctx),
            t => forms::panel(ui, studio, ctx, t),
        },
    );
    let right = egui::Frame::new().fill(*BG).inner_margin(Margin { left: 8, right: 8, top: 8, bottom: 8 });
    egui::Panel::right("video-gallery").exact_size(320.0).resizable(false).show_separator_line(false).frame(right).show(root, |ui| {
        crate::gallery::panel(ui, studio, viewer, ctx);
    });
    let central = root.available_rect_before_wrap();
    root.scope_builder(egui::UiBuilder::new().max_rect(central), |ui| {
        ui.painter().rect_filled(central, 0, *BG);
        if studio.video.tool == VideoPanel::Films {
            films::stage(ui, studio, ctx, central);
        } else {
            stage::show(ui, studio, ctx, central);
        }
    });
    picker(ctx, studio);
    films::picker_window(ctx, studio);
    films::render_window(ctx, studio);
    // Clips dropped anywhere on the window come in as video assets.
    let dropped = crate::ui::dropped(ctx, "Drop videos to bring them in");
    if !dropped.is_empty() {
        import(studio, &dropped);
    }
    let typing = ctx.memory(|m| m.focused().is_some());
    if !typing && ctx.input(|i| i.key_pressed(egui::Key::Space)) {
        if studio.video.tool == VideoPanel::Films {
            studio.video.films.toggle_play();
        } else {
            studio.video.play.toggle();
        }
    }
}

/// With nothing in the player: the newest video. A clip that's gone stops playing.
fn follow_new(studio: &mut Studio) {
    let gone = studio.video.shown.as_ref().is_some_and(|(id, _)| !studio.assets.iter().any(|a| &a.id == id));
    if studio.video.shown.is_none() || gone {
        studio.video.shown = studio.assets.iter().find(|a| a.want == Want::Video).map(|a| (a.id.clone(), None));
    }
    let open = studio.video.play.frames.as_ref().map(|f| f.file.clone());
    if let Some(f) = open
        && !f.is_file()
    {
        studio.video.play.stop();
    }
}

fn rail(root: &mut egui::Ui, studio: &mut Studio) {
    let frame = egui::Frame::new().fill(*BG).inner_margin(Margin::symmetric(8, 12));
    egui::Panel::left("video-rail").exact_size(80.0).resizable(false).show_separator_line(false).frame(frame).show(root, |ui| {
        for t in VideoPanel::ALL {
            let (rect, r) = ui.allocate_exact_size(vec2(64.0, 62.0), Sense::click());
            let on = studio.video.tool == t;
            if on {
                ui.painter().rect_filled(rect, 10, *PANEL);
            } else if r.hovered() {
                ui.painter().rect_filled(rect, 10, theme::faded(*PANEL, 0.6));
            }
            let (glyph, text) = if on { (*ACCENT, *TEXT) } else { (*TEXT2, *TEXT2) };
            ui.painter().text(rect.center() - vec2(0.0, 9.0), Align2::CENTER_CENTER, t.glyph(), FontId::proportional(20.0), glyph);
            ui.painter().text(rect.center() + vec2(0.0, 14.0), Align2::CENTER_CENTER, t.label(), FontId::proportional(11.0), text);
            if r.on_hover_text(t.hint()).clicked() && studio.video.tool != t {
                if studio.video.tool == VideoPanel::Films {
                    films::keep(studio);
                    studio.video.films.stop_playback();
                    studio.video.films.release_preview();
                } else if t == VideoPanel::Films {
                    studio.video.play.pause_and_release();
                }
                studio.video.tool = t;
            }
            ui.add_space(4.0);
        }
    });
}

/// "Generate · 5.2 s · 864×480 · Fast · seed 42" (or "Finish from v1 · trimmed …") from a record.
pub(crate) fn summary(s: &serde_json::Value) -> String {
    let mut parts = Vec::new();
    match s["tool"].as_str() {
        Some("finish") => {
            parts.push(format!("Finish from {}", s["from"].as_str().unwrap_or("?")));
            if let Some(d) = s["done"].as_str().filter(|d| !d.is_empty()) {
                parts.push(d.to_string());
            }
        }
        Some("edit") => parts.push(format!("Edit of {}", s["from"].as_str().unwrap_or("?"))),
        Some("extend") => parts.push(format!("Extend {}", s["from"].as_str().unwrap_or("?"))),
        Some("upscale" | "sharpen") => parts.push(format!("Upscaled from {}", s["from"].as_str().unwrap_or("?"))),
        Some("references") => parts.push("References".into()),
        Some("import") => parts.push("Imported".into()),
        _ => parts.push("Generate".into()),
    }
    if let Some(secs) = s["seconds"].as_f64() {
        parts.push(format!("{secs:.1} s"));
    }
    if let (Some(w), Some(h)) = (s["width"].as_u64(), s["height"].as_u64()) {
        parts.push(format!("{w}×{h}"));
    }
    if !matches!(s["tool"].as_str(), Some("finish" | "import")) {
        match s["fast"].as_bool() {
            Some(true) => parts.push("Fast".into()),
            Some(false) => {
                if let Some(n) = s["steps"].as_u64() {
                    parts.push(format!("{n} steps"));
                }
            }
            None => {}
        }
        if let Some(seed) = s["seed"].as_u64() {
            parts.push(format!("seed {seed}"));
        }
    }
    if s["sound"].as_bool() == Some(false) {
        parts.push("silent".into());
    }
    parts.join(" · ")
}

/// The Versions tab in Video: every version of the clip in the player, or the open film's rendered cuts.
pub(crate) fn versions(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    if studio.video.tool == VideoPanel::Films {
        films::versions(ui, studio, ctx);
        return;
    }
    let Some((a, file)) = shown(studio) else {
        ui.label(theme::weak("Open a video to see how it was made."));
        return;
    };
    let lib = studio.runner.library();
    let versions: Vec<(usize, PathBuf)> =
        a.step(Step::Video).map(|s| s.versions.iter().enumerate().map(|(i, v)| (i, lib.abs(&a, v))).collect()).unwrap_or_default();
    let current = a.step(Step::Video).and_then(|s| s.current);
    let on = file.map(|f| f.0);
    ui.label(theme::weak(format!(
        "{}  ·  {} version{}",
        truncate(&a.name, 30),
        versions.len(),
        if versions.len() == 1 { "" } else { "s" }
    )));
    ui.add_space(4.0);
    egui::ScrollArea::vertical().id_salt("video-versions").auto_shrink([false, false]).show(ui, |ui| {
        for (i, path) in versions.iter().rev() {
            let rec = studio.meta.record(path);
            let selected = on == Some(*i);
            let resp = egui::Frame::new()
                .fill(if selected { *CARD_HI } else { *CARD })
                .corner_radius(10)
                .stroke(Stroke::new(1.0, if selected { *ACCENT } else { *LINE }))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let num = a.step(Step::Video).map_or(i + 1, |s| s.number(*i));
                    ui.horizontal(|ui| {
                        if let Some(t) = poster(path).and_then(|p| crate::ui::thumb(ctx, &mut studio.textures, &p, 128)) {
                            let (r, _) = ui.allocate_exact_size(vec2(72.0, 44.0), Sense::hover());
                            crate::ui::picture_in(ui, &t, r, false);
                        }
                        ui.label(RichText::new(format!("v{num}")).font(theme::semibold(13.0)).color(*TEXT));
                        if current == Some(*i) {
                            ui.label(RichText::new(icon::STAR).size(11.0).color(*ACCENT)).on_hover_text("In use");
                        }
                    });
                    if let Some(r) = &rec {
                        ui.add(egui::Label::new(theme::weak(summary(&r.settings))).wrap());
                        let words = serde_json::from_value::<artlab_pipeline::VideoJob>(r.settings["job"].clone())
                            .map(|j| j.typed_words())
                            .ok()
                            .filter(|w| !w.is_empty())
                            .unwrap_or_else(|| artlab_pipeline::VideoJob::readable_prompt(r.settings["prompt"].as_str().unwrap_or("")));
                        ui.add(egui::Label::new(RichText::new(truncate(&words, 110)).size(11.5).color(*TEXT2)).wrap());
                    }
                })
                .response;
            let r = ui.interact(resp.rect, ui.id().with(("video-version", i)), Sense::click());
            if r.clicked() {
                show_video(studio, &a.id, Some(*i));
            }
            version_menu(studio, &a, *i, path, &r);
            ui.add_space(6.0);
        }
    });
}

/// A version's right-click menu: open the file, use its last frame as a start picture, or move it to the trash.
pub(crate) fn version_menu(studio: &mut Studio, a: &Asset, i: usize, path: &std::path::Path, r: &egui::Response) {
    let busy = task_for(studio, &a.id).is_some();
    let n = a.step(Step::Video).map_or(i + 1, |s| s.number(i));
    let mut delete = false;
    r.context_menu(|ui| {
        if ui.button(format!("{}  Open the file", icon::ARROW_SQUARE_OUT)).clicked() {
            crate::ui::open_path(path);
            ui.close();
        }
        if ui.button(format!("{}  Edit it", icon::PENCIL_SIMPLE)).clicked() {
            show_video(studio, &a.id, Some(i));
            edit::open(studio);
            ui.close();
        }
        if ui.button(format!("{}  Start a new video from its last frame", icon::FILM_SLATE)).clicked() {
            last_frame_as_start(studio, path);
            ui.close();
        }
        crate::merge_split::version_menu_items(ui, studio, a, i, busy);
        let hint = if busy { "Busy: wait for its run to finish (or cancel it)" } else { "Restore it from the desktop trash" };
        if ui.add_enabled(!busy, egui::Button::new(format!("{}  Move v{n} to the trash…", icon::TRASH))).on_hover_text(hint).clicked() {
            delete = true;
            ui.close();
        }
    });
    if delete {
        if studio.video.play.has(path) {
            studio.video.play.stop();
        }
        crate::ui::ask_delete(studio, a, Some((Step::Video, i)));
    }
}

/// What "Make video" on a picture does.
pub(crate) const MAKE_VIDEO: &str = "A new video that starts with this picture (Video › Generate, as the first frame)";

/// "Make video" on a picture: Video › Generate opens for a new video with `picture` as its first frame, in the picture's
/// own shape. Words typed for a new video stay; with New version on they were the open video's, so they go.
pub(crate) fn make_video(studio: &mut Studio, picture: PathBuf) {
    if studio.video.form.as_version {
        forms::to_new(studio);
    }
    studio.video.form.start = Some(picture);
    studio.video.form.shape = "picture";
    studio.video.tool = VideoPanel::Generate;
    crate::image_studio::set_mode(studio, Mode::Video);
}

/// A clip's last frame becomes Generate's start picture (saved beside the clip as `<clip>-last.png`).
pub(crate) fn last_frame_as_start(studio: &mut Studio, clip: &std::path::Path) {
    let stem = clip.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let out = clip.with_file_name(format!("{stem}-last.png"));
    let inv = artlab_engines::video::ffmpeg::frame(clip, None, &out);
    match artlab_engines::video::ffmpeg::run_now(&inv) {
        Ok(()) => {
            studio.video.form.start = Some(out);
            // The frame has the clip's own shape; another one would crop it.
            studio.video.form.shape = "picture";
            studio.video.form.as_version = false;
            studio.video.tool = VideoPanel::Generate;
        }
        Err(e) => studio.toast(format!("Couldn't take the last frame: {e:#}"), true),
    }
}

/// A file for a slot (a picker or a file dialog answered).
pub(crate) fn add_media(studio: &mut Studio, slot: Slot, path: PathBuf, name: &str) {
    let f = &mut studio.video.form;
    match slot {
        // The first picture sets the shape (it is the video's frame); the person can pick another after.
        Slot::Start | Slot::End if f.start.is_none() && f.end.is_none() && f.shape == "16:9" => {
            f.shape = "picture";
            if slot == Slot::Start {
                f.start = Some(path)
            } else {
                f.end = Some(path);
                f.looped = false
            }
        }
        Slot::Start => f.start = Some(path),
        Slot::End => {
            f.end = Some(path);
            f.looped = false;
        }
        Slot::Reference => {
            let Some(kind) = RefKind::of(&path) else {
                return studio.toast(format!("Not a picture, a clip or a sound: {}", path.display()), true);
            };
            if f.refs.len() >= artlab_engines::video::MAX_REF_FILES {
                return studio.toast("MiniMax H3 reads at most 12 references.", true);
            }
            let named = if name.is_empty() { path.clone() } else { PathBuf::from(format!("{name}.x")) };
            let n = forms::ref_name(&named, &f.refs);
            let _ = kind;
            f.refs.push((path, n));
        }
        Slot::EditPicture => {
            if RefKind::of(&path) != Some(RefKind::Picture) {
                return studio.toast(format!("Not a picture: {}", path.display()), true);
            }
            let e = &mut studio.video.edit;
            if e.pictures.len() < artlab_engines::video::MAX_REF_PICTURES {
                let named = if name.is_empty() { path.clone() } else { PathBuf::from(format!("{name}.x")) };
                let n = forms::ref_name(&named, &e.pictures);
                e.pictures.push((path, n));
            }
        }
        Slot::Soundtrack => {
            let shown = if name.is_empty() {
                path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
            } else {
                name.to_string()
            };
            studio.video.finish.music = Some((path, shown));
            if studio.video.finish.track == finish::Track::Keep || studio.video.finish.track == finish::Track::Mute {
                studio.video.finish.track = finish::Track::Replace;
            }
        }
    }
}

/// File dialogs answered for the Video studio.
pub(crate) fn files_picked(studio: &mut Studio, purpose: &crate::state::FilePurpose, files: Vec<PathBuf>) {
    use crate::state::FilePurpose;
    match purpose {
        FilePurpose::VideoMedia(slot) => {
            for f in files {
                add_media(studio, *slot, f, "");
            }
        }
        FilePurpose::ImportVideos => import(studio, &files),
        FilePurpose::DescribeVideo => {
            if let Some(f) = files.into_iter().next() {
                crate::image_studio::describe_video(studio, f);
            }
        }
        FilePurpose::VideoLora => {
            for f in files {
                studio.video.form.loras.push((f, 1.0));
            }
        }
        FilePurpose::VideoSave { asset, index, kind, .. } => {
            let Some(out) = files.into_iter().next() else { return };
            let sheet = (*kind == SaveKind::Sheet).then_some(studio.video.finish.sheet_every);
            studio.runner.save_video(asset, *index, out, sheet);
        }
        FilePurpose::FilmRenderOut { .. } => {
            if let Some(out) = files.into_iter().next() {
                films::render_file_picked(studio, out);
            }
        }
        FilePurpose::FilmFrame { clip_id, start } => {
            if let Some(f) = files.into_iter().next() {
                films::file_picked(studio, Some(clip_id.clone()), *start, f);
            }
        }
        FilePurpose::FilmRef => {
            for f in files {
                films::file_picked(studio, None, true, f);
            }
        }
        _ => {}
    }
}

/// Clips of the person's own (Import, or dropped on the window) as video assets, each converted beside the GPU queue;
/// the last one goes in the player, and they go on the board the Gallery shows.
pub(crate) fn import(studio: &mut Studio, files: &[PathBuf]) {
    let board = match &studio.gallery.group {
        crate::gallery::Group::Board(b) => Some(b.clone()),
        _ => None,
    };
    let mut last = None;
    for f in files {
        let ext = f.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).unwrap_or_default();
        if !CLIPS.contains(&ext.as_str()) {
            studio.toast(format!("Not a video: {}", f.display()), true);
            continue;
        }
        match studio.runner.import_video(f) {
            Ok((a, _)) => {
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
        show_video(studio, &id, None);
    }
}

/// The Gallery picker for a slot: pictures (Image and 3D) for start and end, pictures, videos and music for
/// references, music for the soundtrack.
fn picker(ctx: &egui::Context, studio: &mut Studio) {
    let Some(slot) = studio.video.picking else { return };
    let lib = studio.runner.library();
    let items: Vec<(Asset, PathBuf, Option<PathBuf>)> = studio
        .assets
        .iter()
        .filter_map(|a| {
            let (step, pic) = match a.want {
                Want::Music => (Step::Music, None),
                Want::Video => (Step::Video, None),
                Want::Picture => (Step::Picture, None),
                _ => (Step::Picture, a.current(Step::Cutout).map(|r| lib.abs(a, r))),
            };
            let file = lib.abs(a, a.current(step)?);
            let fits = match slot {
                Slot::Start | Slot::End | Slot::EditPicture => step == Step::Picture,
                Slot::Reference => true,
                Slot::Soundtrack => step == Step::Music,
            };
            fits.then(|| {
                let thumb = match step {
                    Step::Video => poster(&file),
                    Step::Music => None,
                    _ => Some(pic.unwrap_or_else(|| file.clone())),
                };
                (a.clone(), file, thumb)
            })
        })
        .collect();
    let title = match slot {
        Slot::Start => "Start picture",
        Slot::End => "End picture",
        Slot::Reference => "Add a reference",
        Slot::EditPicture => "A picture to go by",
        Slot::Soundtrack => "Pick a song",
    };
    let mut open = true;
    let mut chosen = None;
    egui::Window::new(title)
        .id(egui::Id::new("video-picker"))
        .open(&mut open)
        .collapsible(false)
        .resizable(true)
        .default_size(vec2(560.0, 460.0))
        .show(ctx, |ui| {
            if items.is_empty() {
                ui.label(theme::weak("Nothing in the Gallery fits yet."));
                return;
            }
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    for (a, file, thumb) in &items {
                        let (r, resp) = ui.allocate_exact_size(vec2(124.0, 112.0), Sense::click());
                        ui.painter().rect_filled(r, 8, if resp.hovered() { *CARD_HI } else { *CARD });
                        let img = egui::Rect::from_min_size(r.min + vec2(4.0, 4.0), vec2(116.0, 80.0));
                        match thumb.as_ref().and_then(|p| crate::ui::thumb(ctx, &mut studio.textures, p, 192)) {
                            Some(t) => {
                                crate::ui::picture_in(ui, &t, img, false);
                            }
                            None => {
                                let g = if a.want == Want::Music { icon::MUSIC_NOTES } else { icon::FILM_STRIP };
                                ui.painter().text(img.center(), Align2::CENTER_CENTER, g, FontId::proportional(24.0), *TEXT2);
                            }
                        }
                        if a.want == Want::Video {
                            ui.painter().text(
                                img.left_top() + vec2(6.0, 4.0),
                                Align2::LEFT_TOP,
                                icon::PLAY,
                                FontId::proportional(13.0),
                                *TEXT,
                            );
                        }
                        ui.painter().text(
                            egui::pos2(r.min.x + 6.0, r.max.y - 14.0),
                            Align2::LEFT_CENTER,
                            truncate(&a.name, 18),
                            FontId::proportional(11.5),
                            *TEXT,
                        );
                        let resp = match thumb {
                            Some(p) => crate::ui::peek(resp, ctx, &mut studio.textures, p, &a.name, egui::RectAlign::RIGHT_START),
                            None => resp.on_hover_text(&a.name),
                        };
                        if resp.clicked() {
                            chosen = Some((file.clone(), a.name.clone()));
                        }
                    }
                });
            });
        });
    if let Some((file, name)) = chosen {
        add_media(studio, slot, file, &name);
        open = false;
    }
    if !open {
        studio.video.picking = None;
    }
}

/// "3D | Image | Music | Video" remembers Video for the next start too; leaving it pauses and drops the FFmpeg stream.
pub(crate) fn leave(studio: &mut Studio, mode: Mode) {
    if mode != Mode::Video {
        films::keep(studio);
        studio.video.films.stop_playback();
        studio.video.play.pause_and_release();
    }
}
