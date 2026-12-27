//! Music › Finish (docs/music-studio.md): trim (handles on the waveform too), a seamless loop, fades and even loudness, made
//! into a new version at once (no GPU); and Save a copy of the version shown.

use artlab_core::plan::Step;
use artlab_pipeline::FinishMusic;
use bevy_egui::egui;
use egui::RichText;

use crate::state::Studio;
use crate::theme::{self, TEXT, WARN, icon};

/// Loudness targets: streaming (−14), console games (−16 … −18; docs/music-studio.md).
pub const LOUDNESS: [(Option<f64>, &str, &str); 4] =
    [(None, "Off", "as made"), (Some(-14.0), "−14", "streaming"), (Some(-16.0), "−16", "games"), (Some(-18.0), "−18", "quiet")];

#[derive(Debug, Clone, PartialEq)]
pub struct FinishForm {
    /// The version the form was set up for (its trim starts at its whole length).
    pub for_file: Option<std::path::PathBuf>,
    /// Seconds kept, start and end (the whole piece when untouched).
    pub start: f64,
    pub end: f64,
    pub looped: bool,
    pub xfade: f64,
    pub fade_in: f64,
    pub fade_out: f64,
    pub loudness: Option<f64>,
}

impl Default for FinishForm {
    fn default() -> Self {
        Self { for_file: None, start: 0.0, end: 0.0, looped: false, xfade: 2.0, fade_in: 0.0, fade_out: 0.0, loudness: Some(-14.0) }
    }
}

impl FinishForm {
    /// Point the form at `file` of `length` seconds (keeps the choices, resets the trim).
    pub fn aim(&mut self, file: &std::path::Path, length: f64) {
        if self.for_file.as_deref() != Some(file) {
            self.for_file = Some(file.to_path_buf());
            self.start = 0.0;
            self.end = length;
        }
        self.end = self.end.clamp(0.0, length);
        self.start = self.start.clamp(0.0, self.end);
    }

    /// What the pipeline gets, for a piece `length` seconds long.
    pub fn job(&self, length: f64) -> FinishMusic {
        let trimmed = self.start > 0.01 || self.end < length - 0.01;
        FinishMusic {
            trim: trimmed.then_some((self.start, self.end)),
            loop_xfade: self.looped.then_some(self.xfade),
            fade_in: if self.looped { 0.0 } else { self.fade_in },
            fade_out: if self.looped { 0.0 } else { self.fade_out },
            loudness: self.loudness,
        }
    }

    /// Why it can't be made, if it can't.
    pub fn blocked(&self, length: f64) -> Option<String> {
        let kept = self.end - self.start;
        if kept < 0.5 {
            return Some("Keep at least half a second.".into());
        }
        if self.looped && kept < 3.0 * self.xfade {
            return Some(format!("A {:.1} s crossfade needs at least {:.1} s of music.", self.xfade, 3.0 * self.xfade));
        }
        if self.job(length).is_empty() {
            return Some("Pick something to change.".into());
        }
        None
    }
}

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let ctx = ctx.clone();
    theme::workspace_panel(
        ui,
        studio,
        icon::SCISSORS,
        "Finish",
        "Make the version in the player ready for a game or a video: trim it, loop it without a seam, fade it, set its loudness. Each press makes a new version; the one you started from stays.",
        |ui, studio| form(ui, studio, &ctx),
        |ui, studio| footer(ui, studio, &ctx),
    );
}

/// The version shown and its wave, with the form aimed at it.
fn target(studio: &mut Studio, ctx: &egui::Context) -> Option<(usize, std::path::PathBuf, std::sync::Arc<super::wave::Wave>)> {
    let (_, file) = super::shown(studio)?;
    let (i, path) = file?;
    let w = studio.music.waves.ready(&path, ctx)?;
    studio.music.finish.aim(&path, w.seconds);
    Some((i, path, w))
}

fn form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let Some((_, _, wave)) = target(studio, ctx) else {
        ui.label(theme::weak("Pick a piece in the Gallery (or make one with Generate) to finish it."));
        return;
    };
    let length = wave.seconds;
    let f = &mut studio.music.finish;
    let clock = artlab_pipeline::music::clock;

    theme::section(ui, "Trim");
    ui.label(theme::weak("Drag the handles on the waveform, or set the times here."));
    ui.horizontal(|ui| {
        ui.label(RichText::new("Start").color(*TEXT));
        ui.add(egui::DragValue::new(&mut f.start).range(0.0..=f.end).speed(0.05).custom_formatter(|v, _| format!("{v:.2} s")));
        ui.label(RichText::new("End").color(*TEXT));
        ui.add(egui::DragValue::new(&mut f.end).range(f.start..=length).speed(0.05).custom_formatter(|v, _| format!("{v:.2} s")));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if theme::link(ui, icon::ARROW_COUNTER_CLOCKWISE, "Whole", f.start > 0.0 || f.end < length).clicked() {
                f.start = 0.0;
                f.end = length;
            }
        });
    });
    ui.label(theme::weak(format!("Keeps {} of {}", clock(f.end - f.start), clock(length))));

    ui.add_space(8.0);
    theme::section(ui, "Loop");
    theme::toggle_row(ui, &mut f.looped, "Seamless loop", "The end flows into the start: for music that repeats in a game", true);
    if f.looped {
        let mut x = f.xfade as f32;
        if theme::slider_row(ui, "Crossfade", &format!("{x:.1} s"), &mut x, 0.5..=8.0).changed() {
            f.xfade = (x as f64 * 10.0).round() / 10.0;
        }
        ui.label(theme::weak("The last seconds fade into the first. A loop is shorter than the trim by this much."));
    }

    ui.add_space(8.0);
    theme::section(ui, "Fades");
    ui.add_enabled_ui(!f.looped, |ui| {
        let mut a = f.fade_in as f32;
        if theme::slider_row(ui, "Fade in", &format!("{a:.1} s"), &mut a, 0.0..=10.0).changed() {
            f.fade_in = (a as f64 * 10.0).round() / 10.0;
        }
        let mut b = f.fade_out as f32;
        if theme::slider_row(ui, "Fade out", &format!("{b:.1} s"), &mut b, 0.0..=15.0).changed() {
            f.fade_out = (b as f64 * 10.0).round() / 10.0;
        }
    });
    if f.looped {
        ui.label(theme::weak("A loop has no start or end to fade."));
    }

    ui.add_space(8.0);
    ui.horizontal(|ui| {
        theme::section(ui, "Loudness");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let now = wave.loudness.map_or("silent".to_string(), |l| format!("now {l:.1} LUFS"));
            ui.label(theme::weak(format!("{now} · peak {:.1} dBFS", wave.peak_db)));
        });
    });
    theme::segmented(ui, &mut f.loudness, &LOUDNESS.map(|(v, a, b)| (v, a, b)));
    ui.label(theme::weak(format!(
        "Integrated loudness (EBU R128). Peaks stay under {:.0} dBFS, so a quiet piece may stop short of the target.",
        artlab_pipeline::music::CEILING_DB
    )));
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let t = target(studio, ctx);
    let note = match &t {
        Some((_, _, w)) => studio.music.finish.job(w.seconds).describe(),
        None => String::new(),
    };
    if !note.is_empty() {
        crate::ws::footer_note(ui, &note);
    }
    let blocked = t.as_ref().and_then(|(_, _, w)| studio.music.finish.blocked(w.seconds));
    if let Some(why) = &blocked
        && t.is_some()
    {
        ui.label(RichText::new(why).size(11.5).color(*WARN));
    }
    ui.horizontal(|ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if let Some((_, path, _)) = &t
                && theme::link(ui, icon::FLOPPY_DISK, "Save a copy…", true).on_hover_text("A WAV file where you choose").clicked()
            {
                save_copy(studio, path);
            }
        });
    });
    ui.add_space(4.0);
    let ok = t.is_some() && blocked.is_none();
    if theme::run_button(ui, "Make a finished version", "", ok).clicked()
        && let Some((i, _, w)) = t
    {
        make(studio, i, w.seconds);
    }
}

fn make(studio: &mut Studio, index: usize, length: f64) {
    let Some((a, _)) = super::shown(studio) else { return };
    let job = studio.music.finish.job(length);
    match studio.runner.finish_music(&a.id, index, &job) {
        Ok(a) => {
            studio.refresh_assets();
            let new = a.step(Step::Music).map(|r| r.versions.len().saturating_sub(1));
            super::show_music(studio, &a.id, new);
            studio.toast(format!("Finished: {}", job.describe()), false);
        }
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}

/// Save a copy of a music version where the person says ("name-v3.wav" suggested).
pub(super) fn save_copy(studio: &mut Studio, path: &std::path::Path) {
    let name = super::shown(studio)
        .map(|(a, file)| {
            let num = file.and_then(|(i, _)| a.step(Step::Music).map(|r| r.number(i))).unwrap_or(1);
            let stem: String = a
                .name
                .chars()
                .map(|c| if c.is_alphanumeric() || c == '-' { c } else { '-' })
                .take(40)
                .collect::<String>()
                .trim_matches('-')
                .to_string();
            format!("{}-v{num}.wav", if stem.is_empty() { "music" } else { &stem })
        })
        .unwrap_or_else(|| "music.wav".into());
    crate::ui::pick_file(studio, crate::state::FilePurpose::SaveAs { src: path.to_path_buf(), name, filter: ("WAV", &["wav"]) });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn untouched_trim_is_not_sent_and_loops_drop_fades() {
        let mut f = FinishForm { fade_in: 1.0, ..Default::default() };
        f.aim(std::path::Path::new("/a.wav"), 30.0);
        assert_eq!(f.job(30.0).trim, None);
        f.start = 2.0;
        assert_eq!(f.job(30.0).trim, Some((2.0, 30.0)));
        f.looped = true;
        let j = f.job(30.0);
        assert_eq!((j.fade_in, j.loop_xfade), (0.0, Some(2.0)));
        f.xfade = 8.0;
        assert!(f.blocked(30.0).is_none(), "28 s keep a 8 s crossfade");
        f.start = 10.0;
        assert!(f.blocked(30.0).is_some(), "20 s don't");
        // Another version resets the trim.
        f.aim(std::path::Path::new("/b.wav"), 12.0);
        assert_eq!((f.start, f.end), (0.0, 12.0));
        let none = FinishForm { loudness: None, ..Default::default() };
        let mut none = none;
        none.aim(std::path::Path::new("/c.wav"), 10.0);
        assert!(none.blocked(10.0).is_some(), "nothing to change");
    }
}
