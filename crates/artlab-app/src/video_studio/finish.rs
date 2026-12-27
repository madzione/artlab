//! Video › Finish (docs/video-studio.md#redrawing-in-1080p-and-1440p): Upscale (the clip again at a larger size, on the GPU: Quick with
//! RelayVSR, or drawn again by a factor for 480p clips and to 1080p or 1440p with Open-H3-Regenerate-2K for 768p clips), then FFmpeg's
//! work on the version in the player: trim (the handles on the timeline), a seamless loop, fades, the soundtrack (keep, mute,
//! a Music song in its place or under it), even loudness; and Save as MP4, WebM, the sound alone, a sprite sheet or
//! the frames. Each change is a new version.

use std::path::PathBuf;

use artlab_engines::catalog::{MINIMAX_H3_REGEN2K, MINIMAX_H3_UPSCALER, RELAYVSR};
use artlab_engines::video as h3;
use artlab_pipeline::{FinishVideo, Soundtrack, VideoJob, VideoTool};
use bevy_egui::egui;
use egui::RichText;

use super::Slot;
use crate::state::{FilePurpose, Studio};
use crate::theme::{self, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::ui::{about, truncate};

/// The parts trimmed away, dimmed over the timeline.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Track {
    #[default]
    Keep,
    Mute,
    Replace,
    Under,
}

/// How Upscale works.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Way {
    /// RelayVSR ×2: the same take, sharper, in minutes (docs/video-studio.md#quick-upscale).
    Quick,
    /// Drawn again at the new size, the take kept.
    Keep,
    /// 768p clips: drawn again, the details anew.
    Redraw,
}

/// How to save a version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaveKind {
    Mp4,
    Webm,
    Sound,
    Sheet,
    Frames,
}

impl SaveKind {
    pub fn filter(self) -> (&'static str, &'static [&'static str]) {
        match self {
            Self::Mp4 => ("MP4 video", &["mp4"]),
            Self::Webm => ("WebM video", &["webm"]),
            Self::Sound => ("WAV sound", &["wav"]),
            Self::Sheet => ("Sprite sheet (PNG)", &["png"]),
            Self::Frames => ("Folder", &[]),
        }
    }
}

#[derive(Clone)]
pub struct FinishForm {
    /// The version the trim was set for (a new one resets it to the whole clip).
    pub for_file: Option<PathBuf>,
    pub length: f64,
    pub start: f64,
    pub end: f64,
    pub looped: bool,
    pub xfade: f64,
    pub fade_in: f64,
    pub fade_out: f64,
    pub track: Track,
    /// The song for Replace / Under, and its name.
    pub music: Option<(PathBuf, String)>,
    pub level: f32,
    pub level_loudness: bool,
    pub lufs: f64,
    pub scale: f32,
    /// Upscale a 768p clip to this short side (1080 or 1440).
    pub to: u32,
    /// None until picked: Quick when it is installed and the clip isn't too large for it.
    pub way: Option<Way>,
    pub sheet_every: u32,
}

impl Default for FinishForm {
    fn default() -> Self {
        Self {
            for_file: None,
            length: 0.0,
            start: 0.0,
            end: 0.0,
            looped: false,
            xfade: 0.5,
            fade_in: 0.0,
            fade_out: 0.0,
            track: Track::Keep,
            music: None,
            level: 0.4,
            level_loudness: false,
            lufs: -14.0,
            scale: 1.6,
            to: 1440,
            way: None,
            sheet_every: 4,
        }
    }
}

impl FinishForm {
    /// Set for `file` (`length` seconds): the whole clip when it is another one than before.
    pub fn aim(&mut self, file: &std::path::Path, length: f64) {
        if self.for_file.as_deref() != Some(file) || (self.length - length).abs() > 0.01 {
            self.for_file = Some(file.to_path_buf());
            self.length = length;
            self.start = 0.0;
            self.end = length;
        }
    }

    pub fn spec(&self) -> FinishVideo {
        let trimmed = self.start > 0.01 || self.end < self.length - 0.01;
        let soundtrack = match (self.track, &self.music) {
            (Track::Mute, _) => Soundtrack::Mute,
            (Track::Replace, Some((p, _))) => Soundtrack::Replace(p.clone()),
            (Track::Under, Some((p, _))) => Soundtrack::Mix(p.clone(), self.level),
            _ => Soundtrack::Keep,
        };
        FinishVideo {
            trim: trimmed.then_some((self.start, self.end)),
            loop_xfade: self.looped.then_some(self.xfade),
            fade_in: if self.looped { 0.0 } else { self.fade_in },
            fade_out: if self.looped { 0.0 } else { self.fade_out },
            loudness: (self.level_loudness && self.track != Track::Mute).then_some(self.lufs),
            soundtrack,
        }
    }
}

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let _ = ctx;
    theme::workspace_panel(
        ui,
        studio,
        icon::SCISSORS,
        "Finish",
        "Work on the version in the player: Upscale makes it again at a larger size on the GPU; trim, loop, fades, soundtrack and loudness are quick (FFmpeg). Each is a new version; Save writes a copy where you choose.",
        form,
        footer,
    );
}

fn form(ui: &mut egui::Ui, studio: &mut Studio) {
    let Some((a, Some((i, path)))) = super::shown(studio) else {
        ui.label(theme::weak("Open a video from the Gallery to finish it."));
        return;
    };
    let length = studio.video.play.length();
    if length > 0.0 && studio.video.play.has(&path) {
        studio.video.finish.aim(&path, length);
    }
    let has_sound = studio.video.play.frames.as_ref().is_some_and(|f| f.has_sound);
    let num = a.step(artlab_core::plan::Step::Video).map_or(i + 1, |r| r.number(i));
    ui.label(theme::weak(format!("“{}” v{num}", truncate(&a.name, 36))));

    ui.add_space(6.0);
    theme::section(ui, "Upscale");
    upscale(ui, studio, &a, i, &path);

    let f = &mut studio.video.finish;
    ui.add_space(8.0);
    theme::section(ui, "Trim");
    ui.label(RichText::new(format!("{:.2} s – {:.2} s  ·  keeps {:.2} s", f.start, f.end, (f.end - f.start).max(0.0))).color(*TEXT));
    ui.label(theme::weak("Drag the handles on the timeline under the picture."));
    if (f.start > 0.01 || f.end < f.length - 0.01) && theme::link(ui, icon::ARROW_COUNTER_CLOCKWISE, "The whole clip", true).clicked() {
        f.start = 0.0;
        f.end = f.length;
    }

    ui.add_space(6.0);
    theme::toggle_row(ui, &mut f.looped, "Seamless loop", "the end fades into the start (a game background, an idle)", true);
    if f.looped {
        let mut x = f.xfade as f32;
        if theme::slider_row(ui, "Cross-fade", &format!("{:.1} s", f.xfade), &mut x, 0.2..=2.0).changed() {
            f.xfade = (x as f64 * 10.0).round() / 10.0;
        }
    } else {
        let mut a_ = f.fade_in as f32;
        if theme::slider_row(ui, "Fade in", &format!("{:.1} s", f.fade_in), &mut a_, 0.0..=3.0).changed() {
            f.fade_in = (a_ as f64 * 10.0).round() / 10.0;
        }
        let mut b = f.fade_out as f32;
        if theme::slider_row(ui, "Fade out", &format!("{:.1} s", f.fade_out), &mut b, 0.0..=3.0).changed() {
            f.fade_out = (b as f64 * 10.0).round() / 10.0;
        }
    }

    ui.add_space(6.0);
    theme::section(ui, "Soundtrack");
    theme::segmented(
        ui,
        &mut f.track,
        &[
            (Track::Keep, "Keep", ""),
            (Track::Mute, "Mute", ""),
            (Track::Replace, "Music", "in its place"),
            (Track::Under, "Under", "music below it"),
        ],
    );
    if matches!(f.track, Track::Replace | Track::Under) {
        ui.add_space(4.0);
        match &f.music {
            Some((_, name)) => {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("{}  {}", icon::MUSIC_NOTES, truncate(name, 28))).color(*TEXT));
                });
            }
            None => {
                ui.label(RichText::new("Pick a song.").size(11.5).color(*WARN));
            }
        }
        ui.horizontal(|ui| {
            if theme::link(ui, icon::SQUARES_FOUR, "From the Music studio", true).clicked() {
                studio.video.picking = Some(Slot::Soundtrack);
            }
            if theme::link(ui, icon::FOLDER_OPEN, "From a file", true).clicked() {
                crate::ui::pick_file(studio, FilePurpose::VideoMedia(Slot::Soundtrack));
            }
        });
        let f = &mut studio.video.finish;
        if f.track == Track::Under {
            let mut l = f.level;
            if theme::slider_row(ui, "Music level", &format!("{:.0} %", f.level * 100.0), &mut l, 0.05..=1.0).changed() {
                f.level = l;
            }
        }
        ui.label(theme::weak("A shorter song plays again from the start; a longer one is cut at the clip's end."));
    }
    let f = &mut studio.video.finish;
    if f.track == Track::Keep && !has_sound {
        ui.label(theme::weak("This version is silent."));
    }
    ui.add_space(6.0);
    let can_level = f.track != Track::Mute && (has_sound || matches!(f.track, Track::Replace | Track::Under));
    theme::toggle_row(ui, &mut f.level_loudness, "Even loudness", "the whole sound to one level", can_level);
    if f.level_loudness && can_level {
        let mut l = f.lufs as f32;
        if theme::slider_row(ui, "Loudness", &format!("{:.0} LUFS", f.lufs), &mut l, -24.0..=-9.0).changed() {
            f.lufs = l.round() as f64;
        }
    }

    ui.add_space(10.0);
    theme::section(ui, "Save a copy");
    ui.horizontal_wrapped(|ui| {
        for (kind, label, hint) in [
            (SaveKind::Mp4, "MP4", "H.264 and AAC, as it is kept"),
            (SaveKind::Webm, "WebM", "VP9 and Opus, for the web"),
            (SaveKind::Sound, "Sound (WAV)", "the sound alone"),
            (SaveKind::Sheet, "Sprite sheet", "every Nth frame on one PNG"),
            (SaveKind::Frames, "Frames", "every frame as a PNG, in a folder"),
        ] {
            let enabled = kind != SaveKind::Sound || has_sound;
            if theme::chip(ui, label, false).on_hover_text(hint).clicked() && enabled {
                let stem =
                    format!("{}-v{num}", a.name.chars().map(|c| if c.is_alphanumeric() || c == '-' { c } else { '-' }).collect::<String>());
                let ext = kind.filter().1.first().copied().unwrap_or("");
                let name = if ext.is_empty() { stem } else { format!("{stem}.{ext}") };
                crate::ui::pick_file(studio, FilePurpose::VideoSave { asset: a.id.clone(), index: i, kind, name });
            }
        }
    });
    let f = &mut studio.video.finish;
    let mut every = f.sheet_every;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Sprite sheet: every").size(12.0).color(*TEXT2));
        ui.add(egui::DragValue::new(&mut every).range(1..=24).suffix(" frames"));
    });
    f.sheet_every = every;
}

/// Finish › Upscale: Quick (RelayVSR, docs/video-studio.md#quick-upscale), or drawn again: by a factor (480p clips) or to 1080p/1440p (768p
/// clips, Open-H3-Regenerate-2K; docs/video-studio.md#redrawing-in-1080p-and-1440p).
fn upscale(ui: &mut egui::Ui, studio: &mut Studio, a: &artlab_core::Asset, i: usize, path: &std::path::Path) {
    let upscaler = studio.ready(MINIMAX_H3_UPSCALER.id);
    let regen = studio.ready(MINIMAX_H3_REGEN2K.id);
    let turbo = studio.ready(artlab_engines::catalog::MINIMAX_H3_TURBO.id);
    let relay = studio.ready(RELAYVSR.id);
    let busy = super::task_for(studio, &a.id).is_some();
    let size = studio.video.play.frames.as_ref().map(|f| (f.width, f.height));
    let probe = studio.meta.video_probe(path);
    let real = probe.as_ref().map(|p| (p.width, p.height)).or(size);
    let frames = probe.as_ref().map_or(124, |p| p.frames);
    let Some((w, h)) = real else {
        ui.label(theme::weak("Reading the clip…"));
        return;
    };
    let a = a.clone();
    let short = w.min(h);
    let f = &mut studio.video.finish;
    // 768p clips go to 1080p or 1440p; smaller ones grow by a factor (Quick: twice).
    let to_big = short >= h3::REGEN_FROM;
    let sizes: Vec<(u32, &str, &str)> =
        [(1080, "1080p", ""), (1440, "1440p", "")].into_iter().filter(|&(t, _, _)| to_big && t > short).collect();
    if to_big && sizes.is_empty() {
        ui.label(theme::weak(format!("{w}×{h}: already 1440p or more.")));
        return;
    }
    let fits = w * h <= h3::QUICK_MOST_PIXELS;
    let mut way = f.way.unwrap_or(if relay && fits { Way::Quick } else { Way::Keep });
    if way == Way::Quick && !fits || way == Way::Redraw && !to_big {
        way = Way::Keep;
    }
    let ways: &[(Way, &str, &str)] = if to_big {
        &[(Way::Quick, "Quick", "minutes"), (Way::Keep, "Keep the take", "finer, slow"), (Way::Redraw, "Redraw details", "crisper, slow")]
    } else {
        &[(Way::Quick, "Quick", "the same take, sharper"), (Way::Keep, "Draw again", "new fine detail, slower")]
    };
    if theme::segmented_enabled(ui, &mut way, ways, &|v| (v == Way::Quick && !fits).then_some("Quick takes clips up to 768p")) {
        f.way = Some(way);
    }
    ui.add_space(4.0);
    if to_big {
        if !sizes.iter().any(|&(t, _, _)| t == f.to) {
            f.to = sizes[sizes.len() - 1].0;
        }
        theme::segmented(ui, &mut f.to, &sizes);
    } else if way != Way::Quick {
        let mut s = f.scale;
        if theme::slider_row(ui, "Size", &format!("{:.1}×", f.scale), &mut s, 1.2..=2.0).changed() {
            f.scale = (s * 10.0).round() / 10.0;
        }
    }
    let to = to_big.then_some(f.to);
    let base = VideoJob { tool: VideoTool::Upscale, from: Some(i), to, ..Default::default() };
    let ((tw, th), mut job, ready, hint) = match way {
        Way::Quick => {
            let hint = if relay {
                "RelayVSR: the same take at twice the size, sharper (scaled to the size you pick); colours and sound stay as they are"
            } else {
                "Install relayvsr (RelayVSR ×2) in Setup"
            };
            (h3::quick_size(w, h, to), VideoJob { quick: true, ..base }, relay, hint)
        }
        _ if to_big => {
            let redraw = way == Way::Redraw;
            let (tw, th) = h3::scaled_size(w, h, f.to as f32 / short as f32);
            let hint = if !regen {
                "Install minimax-h3-regen2k (Open-H3-Regenerate-2K) in Setup"
            } else if !upscaler {
                "Install minimax-h3-upscaler in Setup"
            } else {
                "Open-H3-Regenerate-2K: the latent upscaler, then 2 steps (Keep the take) or 3 (Redraw details) at the new size; the sound stays as it is"
            };
            ((tw, th), VideoJob { redraw, ..base }, regen && upscaler, hint)
        }
        _ => {
            let (tw, th) = h3::scaled_size(w, h, f.scale);
            let hint = if upscaler {
                "The latent upscaler, then 4 steps at the new size; the sound stays as it is"
            } else {
                "Install minimax-h3-upscaler in Setup"
            };
            ((tw, th), VideoJob { scale: f.scale, fast: turbo, ..base }, upscaler, hint)
        }
    };
    super::stamp(studio, &mut job);
    let est = studio.runner.estimate_video(&job, Some((w, h, frames)));
    let colour = if est.seconds > 3600.0 { *WARN } else { *TEXT3 };
    ui.label(RichText::new(format!("{w}×{h} → {tw}×{th} · {}", about(est.seconds))).size(11.5).color(colour)).on_hover_text(est.why());
    if !to_big {
        ui.label(theme::weak("1080p and 1440p start from a 768p version."));
    }
    if !ready {
        ui.label(RichText::new(hint).size(11.5).color(*WARN));
    }
    if theme::button(ui, icon::SPARKLE, "Upscale", ready && !busy).on_hover_text(hint).on_disabled_hover_text(hint).clicked() {
        match studio.runner.video(Some(&a.id), "", job) {
            Ok(_) => studio.refresh_assets(),
            Err(e) => studio.toast(format!("{e:#}"), true),
        }
    }
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio) {
    let Some((a, Some((i, _)))) = super::shown(studio) else { return };
    let f = &studio.video.finish;
    let spec = f.spec();
    let missing_song = matches!(f.track, Track::Replace | Track::Under) && f.music.is_none();
    let has_sound = studio.video.play.frames.as_ref().is_some_and(|f| f.has_sound);
    let check = spec.check(f.length.max(0.1), has_sound);
    let note = match (&check, missing_song) {
        (_, true) => "Pick a song for the soundtrack".to_string(),
        (Err(e), _) => e.to_string(),
        (Ok(()), _) => format!("{} · {:.1} s", spec.describe(), spec.seconds(f.length)),
    };
    crate::ws::footer_note(ui, &note);
    ui.add_space(4.0);
    let busy = super::task_for(studio, &a.id).is_some();
    let ok = check.is_ok() && !missing_song && !busy;
    if theme::run_button(ui, "Finish", &about(3.0 + f.length * 0.6), ok).clicked() {
        studio.runner.finish_video(&a.id, i, spec);
    }
}
