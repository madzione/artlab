//! Music › Separate (docs/music-studio.md#separate): six-stem voice/audio separation with BS-RoFormer-SW through
//! audio.cpp (Vulkan). Separated stems are saved as part of the song version (`<unit>-stems/` inside the song's
//! folder), can be played, saved individually or into a folder, promoted to their own song, or mixed in any subset
//! into a new song (pure Rust, no GPU). When a newer version of the song is generated, separated audio from an
//! older version is flagged outdated until separated again.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use artlab_core::plan::Step;
use artlab_core::{Asset, StemsStatus, VersionStems};
use artlab_engines::catalog::{AUDIOCPP, BS_ROFORMER_SW};
use artlab_pipeline::{Event, EventKind, SEPARATE_OVERLAP, SEPARATING, SeparateJob, Stem, TaskId};
use bevy_egui::egui;
use egui::{Align2, Color32, Margin, Rect, RichText, Sense, Stroke, pos2, vec2};

use super::{MusicTool, shown, task_for, wave};
use crate::fresh::What;
use crate::state::{FilePurpose, Mode, Studio, TaskState, TaskView};
use crate::theme::{self, ACCENT, BG, CARD, CARD_HI, LINE, PANEL, TEXT, TEXT2, TEXT3, THINGS, WARN, icon};

/// Colour for a stem key, using the theme-safe `THINGS` palette.
pub(super) fn stem_colour(key: &str) -> Color32 {
    match key {
        "vocals" => THINGS[0],
        "drums" => THINGS[1],
        "bass" => THINGS[2],
        "guitar" => THINGS[3],
        "piano" => THINGS[4],
        "other" => THINGS[5],
        "instrumental" => THINGS[6],
        _ => THINGS[7],
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeparateForm {
    /// External audio file chosen from disk (None: separate the song open in the player).
    pub external: Option<PathBuf>,
    /// Which of the six learned stems (`Stem::ALL`) to keep.
    pub stems: [bool; 6],
    /// Also save a derived Instrumental stem (sum of drums, bass, guitar, piano, other).
    pub instrumental: bool,
    /// Overlapping inference windows (1, 2 or 4).
    pub overlap: u32,
    /// When the open song has separated stems, flip back to the regular source waveform view.
    pub show_source: bool,
}

impl Default for SeparateForm {
    fn default() -> Self {
        Self { external: None, stems: [true; 6], instrumental: false, overlap: SEPARATE_OVERLAP, show_source: false }
    }
}

impl SeparateForm {
    pub fn start_over(&mut self, what: What) {
        let old = self.clone();
        let fresh = Self::default();
        *self = match what {
            What::All => fresh,
            What::Inputs => Self { external: None, show_source: false, ..old },
            What::Settings => Self { external: old.external, show_source: old.show_source, ..fresh },
        };
    }

    pub fn selected_stems(&self) -> Vec<Stem> {
        Stem::ALL.into_iter().enumerate().filter(|&(i, _)| self.stems[i]).map(|(_, s)| s).collect()
    }

    pub fn has_outputs(&self) -> bool {
        self.stems.iter().any(|&on| on) || self.instrumental
    }

    fn set_preset(&mut self, stems: &[Stem], instrumental: bool) {
        self.stems = [false; 6];
        for (i, s) in Stem::ALL.into_iter().enumerate() {
            self.stems[i] = stems.contains(&s);
        }
        self.instrumental = instrumental;
    }

    fn is_preset(&self, stems: &[Stem], instrumental: bool) -> bool {
        self.instrumental == instrumental && Stem::ALL.into_iter().enumerate().all(|(i, s)| self.stems[i] == stems.contains(&s))
    }
}

/// Metadata tracked for an in-flight separation task queued during this session.
#[derive(Debug, Clone)]
pub struct SeparateTask {
    pub task: TaskId,
    pub source_asset: Option<String>,
    pub source_name: String,
    pub count: usize,
}

pub(crate) fn ready(studio: &Studio) -> bool {
    studio.ready(AUDIOCPP.id) && studio.ready(BS_ROFORMER_SW.id)
}

/// Current active separation task, if any.
pub(crate) fn active_task(studio: &Studio) -> Option<(TaskId, TaskView)> {
    studio
        .tasks
        .iter()
        .filter(|(_, t)| t.active() && t.label == SEPARATING)
        .max_by_key(|(id, t)| (t.state == TaskState::Running, *id))
        .map(|(id, t)| (*id, t.clone()))
}

/// Target audio resolved from either the picked external file or the song open in the player.
struct SourceInfo {
    path: PathBuf,
    asset: Option<String>,
    name: String,
    version_index: Option<usize>,
    version: Option<String>,
    seconds: f64,
    external: bool,
    stems_status: Option<StemsStatus>,
    overlap_used: Option<u32>,
}

fn resolve_source(studio: &mut Studio, ctx: &egui::Context) -> Option<SourceInfo> {
    if let Some(ext) = studio.music.separate.external.clone() {
        let name = ext.file_stem().map(|s| s.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_else(|| "audio".into());
        let is_wav = ext.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("wav"));
        let seconds = if is_wav { studio.music.waves.ready(&ext, ctx).map_or(0.0, |w| w.seconds) } else { 0.0 };
        return Some(SourceInfo {
            path: ext,
            asset: None,
            name,
            version_index: None,
            version: None,
            seconds,
            external: true,
            stems_status: None,
            overlap_used: None,
        });
    }
    let (a, file) = shown(studio)?;
    let (i, path) = file?;
    let v = a.step(Step::Music).map(|r| format!("v{}", r.number(i)));
    let stems_status = a.stems_status_for(i);
    let overlap_used = stems_status.as_ref().and_then(|st| a.stems.get(st.unit())).map(|vs| vs.overlap).filter(|&o| o > 0);
    let seconds = studio.music.waves.ready(&path, ctx).map_or(0.0, |w| w.seconds);
    Some(SourceInfo {
        path,
        asset: Some(a.id),
        name: a.name,
        version_index: Some(i),
        version: v,
        seconds,
        external: false,
        stems_status,
        overlap_used,
    })
}

fn build_job(form: &SeparateForm, src: &SourceInfo) -> SeparateJob {
    SeparateJob {
        source: src.path.clone(),
        source_asset: src.asset.clone(),
        source_name: src.name.clone(),
        source_version_index: src.version_index,
        source_version: src.version.clone(),
        stems: form.selected_stems(),
        instrumental: form.instrumental,
        overlap: form.overlap,
        seconds: src.seconds,
    }
}

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let ctx = ctx.clone();
    theme::workspace_panel(
        ui,
        studio,
        icon::ARROWS_SPLIT,
        "Separate",
        "Split a song or audio file into six stems with BS-RoFormer-SW (audio.cpp, Vulkan): vocals, drums, bass, guitar, piano and other. Separated stems are saved with the song version.",
        |ui, s| form(ui, s, &ctx),
        |ui, s| footer(ui, s, &ctx),
    );
}

fn form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    if !ready(studio) {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            let what = if !studio.ready(AUDIOCPP.id) {
                "audio.cpp is missing from this copy of artlab"
            } else {
                "BS-RoFormer-SW six-stem isn't installed"
            };
            ui.label(RichText::new(format!("{}  {what}", icon::WARNING)).color(*WARN));
            ui.label(theme::weak(
                "Voice/audio separation needs BS-RoFormer-SW six-stem (~188 MB): download it in Setup › Music, or place \
                 bs-roformer-sw-q8_0.gguf in your model folders.",
            ));
            if theme::link(ui, icon::GEAR_SIX, "Open Setup", true).clicked() {
                crate::ui::open_setup(studio);
            }
        });
        ui.add_space(6.0);
    }

    let src = resolve_source(studio, ctx);
    theme::section(ui, "Source");
    theme::card().show(ui, |ui| {
        ui.set_width(ui.available_width());
        match &src {
            Some(s) => {
                ui.horizontal(|ui| {
                    let glyph = if s.external { icon::FILE } else { icon::MUSIC_NOTE };
                    ui.label(RichText::new(glyph).size(14.0).color(*ACCENT));
                    ui.add(
                        egui::Label::new(RichText::new(crate::ui::truncate(&s.name, 26)).font(theme::semibold(13.0)).color(*TEXT))
                            .truncate(),
                    );
                    if let Some(v) = &s.version {
                        ui.label(theme::weak(v));
                    }
                });
                let sub = if s.external {
                    s.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
                } else if s.seconds > 0.0 {
                    format!("Open song · {}", artlab_pipeline::music::clock(s.seconds))
                } else {
                    "Open song".into()
                };
                ui.label(theme::weak(sub));
                if let Some(st) = &s.stems_status {
                    ui.add_space(4.0);
                    match st {
                        StemsStatus::Current { number, count, .. } => {
                            let ov = s.overlap_used.map(|o| format!(" · {o}×")).unwrap_or_default();
                            ui.label(
                                RichText::new(format!("{}  v{number} has {count} separated stems{ov}", icon::ARROWS_SPLIT))
                                    .size(11.5)
                                    .color(*ACCENT),
                            );
                        }
                        StemsStatus::Outdated { from_number, current_number, count, .. } => {
                            ui.label(
                                RichText::new(format!("{}  Separated audio outdated (from v{from_number})", icon::WARNING))
                                    .size(11.5)
                                    .color(*WARN),
                            );
                            ui.label(theme::weak(format!(
                                "{count} stems were made from v{from_number}, before v{current_number}. Press Separate to update."
                            )));
                        }
                    }
                }
            }
            None => {
                ui.label(theme::weak("Pick a song from the Gallery, or choose an audio file from disk."));
            }
        }
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            if theme::link(ui, icon::FOLDER_OPEN, "Pick a file…", true)
                .on_hover_text("Separate a WAV, FLAC, MP3, OGG, Opus or M4A file from disk (imports it as a song with stems)")
                .clicked()
            {
                crate::ui::pick_file(studio, FilePurpose::SeparateAudio);
            }
            if studio.music.separate.external.is_some()
                && shown(studio).is_some()
                && theme::link(ui, icon::MUSIC_NOTE, "Use open song", true).clicked()
            {
                studio.music.separate.external = None;
                studio.music.separate.show_source = false;
            }
            if theme::link(ui, icon::UPLOAD_SIMPLE, "Import audio…", true)
                .on_hover_text("Bring an audio file into the Music Gallery as its own song")
                .clicked()
            {
                crate::ui::pick_file(studio, FilePurpose::ImportMusic);
            }
        });
    });

    ui.add_space(8.0);
    theme::section(ui, "Stems to keep");
    let f = &mut studio.music.separate;
    ui.horizontal_wrapped(|ui| {
        if theme::chip(ui, "All 6 stems", f.is_preset(&Stem::ALL, false)).clicked() {
            f.set_preset(&Stem::ALL, false);
        }
        if theme::chip(ui, "Vocals + Instrumental", f.is_preset(&[Stem::Vocals], true)).clicked() {
            f.set_preset(&[Stem::Vocals], true);
        }
        if theme::chip(ui, "Vocals only", f.is_preset(&[Stem::Vocals], false)).clicked() {
            f.set_preset(&[Stem::Vocals], false);
        }
        if theme::chip(ui, "Instrumental", f.is_preset(&[], true)).clicked() {
            f.set_preset(&[], true);
        }
    });
    ui.add_space(4.0);
    egui::Grid::new("music-sep-stems").num_columns(2).spacing(vec2(10.0, 4.0)).show(ui, |ui| {
        for (i, stem) in Stem::ALL.into_iter().enumerate() {
            ui.horizontal(|ui| {
                ui.checkbox(&mut f.stems[i], "");
                let (dot, _) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                ui.painter().circle_filled(dot.center(), 4.0, stem_colour(stem.key()));
                if ui.add(egui::Label::new(RichText::new(stem.label()).size(13.0).color(*TEXT)).sense(Sense::click())).clicked() {
                    f.stems[i] = !f.stems[i];
                }
            });
            if i % 2 == 1 {
                ui.end_row();
            }
        }
    });
    ui.add_space(4.0);
    theme::toggle_row(ui, &mut f.instrumental, "Instrumental (no vocals)", "Sum of drums, bass, guitar, piano and other", true);
    ui.label(theme::weak("All six stems are separated in one pass, so keeping more stems adds no GPU time."));

    ui.add_space(8.0);
    theme::section(ui, "Quality");
    theme::segmented(ui, &mut f.overlap, &[(4, "Best", "4× overlap"), (2, "Fast", "2× overlap"), (1, "Draft", "1× pass")]);
    ui.label(theme::weak("Higher overlap blends chunk boundaries more smoothly. 2× is about twice as fast."));
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let src = resolve_source(studio, ctx);
    let busy = active_task(studio).is_some();
    let form = &studio.music.separate;
    let has_outputs = form.has_outputs();
    if !has_outputs {
        ui.label(RichText::new("Pick at least one stem to keep.").size(11.5).color(*WARN));
    } else if let Some(s) = &src {
        let job = build_job(form, s);
        crate::ws::footer_note(ui, &format!("{} · overlap {}", job.describe(), job.overlap));
    }
    ui.add_space(4.0);
    let est = src.as_ref().map(|s| studio.runner.estimate_separate(&build_job(form, s)));
    let ok = ready(studio) && src.is_some() && has_outputs && !busy;
    let label = match src.as_ref().and_then(|s| s.stems_status.as_ref()) {
        Some(StemsStatus::Outdated { current_number, .. }) => format!("Re-separate v{current_number}"),
        Some(StemsStatus::Current { number, .. }) => format!("Re-separate v{number}"),
        None => "Separate".into(),
    };
    let clicked = match est {
        Some(e) => crate::ui::run_button(ui, &label, e, ok).clicked(),
        None => theme::run_button(ui, &label, "", ok).clicked(),
    };
    if clicked && let Some(s) = src {
        start(studio, &s);
    }
}

fn start(studio: &mut Studio, src: &SourceInfo) {
    let job = build_job(&studio.music.separate, src);
    let count = job.output_count();
    match studio.runner.separate(job) {
        Ok(task) => {
            studio.music.separate_tasks.push(SeparateTask { task, source_asset: src.asset.clone(), source_name: src.name.clone(), count });
            studio.music.separate.show_source = false;
            studio.toast(format!("Separating “{}” …", src.name), false);
        }
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}

/// Handle runner events for `SEPARATING` tasks. Returns `true` when the event should stay quiet in the global toast loop.
pub(crate) fn event(studio: &mut Studio, e: &Event) -> bool {
    if e.label != SEPARATING {
        return false;
    }
    match &e.kind {
        EventKind::StepDone(Step::Music) => {
            let meta = studio.music.separate_tasks.iter().find(|t| t.task == e.task).cloned();
            if let Some(id) = e.asset.as_deref() {
                if meta.as_ref().is_some_and(|m| m.source_asset.is_none()) {
                    // External file was imported as a new song + separated: open it directly on the Stems stage.
                    studio.music.separate.external = None;
                    super::show_music(studio, id, None);
                    studio.music.separate.show_source = false;
                } else if studio.music.shown.as_ref().is_some_and(|(cur, _)| cur == id) {
                    studio.music.separate.show_source = false;
                }
            }
            false
        }
        EventKind::Finished | EventKind::Failed(_) | EventKind::Cancelled => {
            let meta = studio.music.separate_tasks.iter().position(|t| t.task == e.task).map(|i| studio.music.separate_tasks.remove(i));
            let done = matches!(e.kind, EventKind::Finished);
            let on_screen = studio.mode == Mode::Music && studio.music.tool == MusicTool::Separate;
            if done
                && !on_screen
                && let Some(m) = &meta
            {
                studio.toast(format!("Separated “{}” into {} stems", m.source_name, m.count), false);
                return true;
            }
            meta.is_none() || (done && on_screen)
        }
        _ => false,
    }
}

/// File picker answers for SeparateAudio, ImportMusic, and SaveStems.
pub(crate) fn files_picked(studio: &mut Studio, purpose: &FilePurpose, files: Vec<PathBuf>) {
    match purpose {
        FilePurpose::SeparateAudio => {
            if let Some(f) = files.into_iter().next() {
                studio.music.separate.external = Some(f);
                studio.music.separate.show_source = false;
                studio.music.tool = MusicTool::Separate;
            }
        }
        FilePurpose::ImportMusic => {
            import_files(studio, &files);
        }
        FilePurpose::SaveStems(items) => {
            let Some(dir) = files.into_iter().next() else { return };
            let mut saved = 0usize;
            for (src, name) in items {
                let dst = dir.join(format!("{name}.wav"));
                match std::fs::copy(src, &dst) {
                    Ok(_) => saved += 1,
                    Err(e) => {
                        studio.toast(format!("Couldn't save {}: {e}", dst.display()), true);
                        return;
                    }
                }
            }
            studio.toast(format!("Saved {saved} stem{} into {}", if saved == 1 { "" } else { "s" }, dir.display()), false);
        }
        _ => {}
    }
}

/// Import one or more audio files into the Music Gallery (used by button and drag-and-drop).
pub(crate) fn import_files(studio: &mut Studio, files: &[PathBuf]) {
    let mut last = None;
    for f in files {
        match studio.runner.import_music(f) {
            Ok((a, _)) => last = Some(a.id),
            Err(e) => studio.toast(format!("{e:#}"), true),
        }
    }
    if let Some(id) = last {
        studio.refresh_assets();
        super::show_music(studio, &id, None);
    }
}

/// Play/pause on Space when Separate is open.
pub(crate) fn space(studio: &mut Studio) {
    if let Some(ext) = studio.music.separate.external.clone() {
        if ext.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("wav")) {
            studio.music.player.toggle(&ext);
        }
        return;
    }
    if let Some((a, Some((ver_idx, file)))) = shown(studio) {
        if !studio.music.separate.show_source
            && let Some(status) = a.stems_status_for(ver_idx)
            && let Some(vs) = a.stems.get(status.unit())
            && !vs.stems.is_empty()
        {
            let lib = studio.runner.library();
            let stem_files: Vec<PathBuf> = vs.stems.iter().map(|e| lib.abs(&a, &e.file)).collect();
            let cur = studio.music.player.state().file;
            let target = cur.filter(|f| stem_files.contains(f)).or_else(|| stem_files.into_iter().next());
            if let Some(f) = target {
                studio.music.player.toggle(&f);
                return;
            }
        }
        studio.music.player.toggle(&file);
    }
}

/// Ensure mix selection set exists for `(asset_id, unit)`, defaulting to all stems except `"instrumental"`.
fn mix_set<'a>(studio: &'a mut Studio, asset_id: &str, unit: &str, vs: &VersionStems) -> &'a mut HashSet<String> {
    studio
        .music
        .separate_mix
        .entry((asset_id.to_string(), unit.to_string()))
        .or_insert_with(|| vs.stems.iter().filter(|e| e.key != "instrumental").map(|e| e.key.clone()).collect())
}

/// The central stage when `MusicTool::Separate` is open.
pub(super) fn stage(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, rect: Rect) {
    let task = active_task(studio);
    if let Some(ext) = studio.music.separate.external.clone() {
        let ext_busy = task.as_ref().filter(|(_, t)| t.asset.is_none());
        let area = rect.shrink2(vec2(20.0, 16.0));
        let header_r = Rect::from_min_size(area.min, vec2(area.width(), super::stage::HEADER));
        let body = Rect::from_min_max(area.min + vec2(0.0, super::stage::HEADER + 8.0), area.max);
        external_stage(ui, studio, ctx, header_r, body, &ext, ext_busy);
        return;
    }

    let Some((a, file)) = shown(studio) else {
        super::stage::show(ui, studio, ctx, rect);
        return;
    };
    let ver_idx = file.as_ref().map(|(i, _)| *i);
    let status = ver_idx.and_then(|i| a.stems_status_for(i));
    let busy_here = task.as_ref().filter(|(_, t)| t.asset.as_deref() == Some(a.id.as_str()));

    if status.is_none() && busy_here.is_none() {
        super::stage::show(ui, studio, ctx, rect);
        return;
    }

    if studio.music.separate.show_source
        && busy_here.is_none()
        && let Some(st) = &status
    {
        let top = Rect::from_min_size(rect.min + vec2(20.0, 12.0), vec2(rect.width() - 40.0, 30.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(top).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| match st {
            StemsStatus::Current { count, number, .. } => {
                if theme::chip(ui, &format!("View separated stems (v{number} · {count})"), false).clicked() {
                    studio.music.separate.show_source = false;
                }
            }
            StemsStatus::Outdated { from_number, count, .. } => {
                let lbl = format!("{}  View outdated stems (v{from_number} · {count})", icon::WARNING);
                if theme::pill(ui, &lbl, *WARN, theme::faded(*WARN, 0.7)).clicked() {
                    studio.music.separate.show_source = false;
                }
            }
        });
        let below = Rect::from_min_max(pos2(rect.min.x, top.max.y + 4.0), rect.max);
        super::stage::show(ui, studio, ctx, below);
        return;
    }

    let area = rect.shrink2(vec2(20.0, 16.0));
    let header_r = Rect::from_min_size(area.min, vec2(area.width(), super::stage::HEADER));
    let body = Rect::from_min_max(area.min + vec2(0.0, super::stage::HEADER + 8.0), area.max - vec2(0.0, super::stage::STRIP + 12.0));
    let strip = Rect::from_min_max(pos2(area.min.x, area.max.y - super::stage::STRIP), area.max);

    let vs = status.as_ref().and_then(|st| a.stems.get(st.unit())).cloned();
    stems_header(ui, studio, &a, status.as_ref(), vs.as_ref(), header_r);
    ui.painter().rect_filled(body, 12, *PANEL);
    let inner = body.shrink2(vec2(16.0, 14.0));
    stems_body(ui, studio, ctx, &a, status.as_ref(), vs.as_ref(), inner, busy_here);

    let music_task = task_for(studio, &a.id);
    super::stage::versions_strip(ui, studio, ctx, &a, ver_idx, music_task.as_ref().map(|t| &t.1), strip);
}

fn stems_header(ui: &mut egui::Ui, studio: &mut Studio, a: &Asset, status: Option<&StemsStatus>, vs: Option<&VersionStems>, r: Rect) {
    let title = format!("Stems · {}", crate::ui::truncate(&a.name, 34));
    let unit = status.map(|s| s.unit().to_string());
    let mix_count = match (&unit, vs) {
        (Some(u), Some(v)) => {
            let picks = mix_set(studio, &a.id, u, v);
            v.stems.iter().filter(|e| picks.contains(&e.key)).count()
        }
        _ => 0,
    };
    let card_count = vs.map_or(0, |v| v.stems.len());
    let mut save_all: Option<Vec<(PathBuf, String)>> = None;
    let mut do_mix = false;
    let mut open_voice = false;
    let vc = status
        .and_then(|st| a.step(Step::Music)?.versions.get(st.version()))
        .map(|rel| studio.runner.library().abs(a, rel))
        .and_then(|p| studio.meta.record(&p))
        .and_then(|r| super::voice_convert_info(&r.settings));

    ui.scope_builder(egui::UiBuilder::new().max_rect(r).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        ui.label(theme::bold(&title, 15.0));
        if let Some(st) = status {
            match st {
                StemsStatus::Current { number, .. } => {
                    ui.label(theme::weak(format!("v{number}")));
                }
                StemsStatus::Outdated { from_number, current_number, .. } => {
                    ui.label(theme::weak(format!("v{from_number}")));
                    egui::Frame::new()
                        .corner_radius(10)
                        .stroke(Stroke::new(1.0, theme::faded(*WARN, 0.7)))
                        .inner_margin(Margin::symmetric(8, 2))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!("{} Outdated · song is on v{current_number}", icon::WARNING)).size(11.0).color(*WARN),
                            );
                        });
                }
            }
        }
        if let Some(vc) = &vc {
            let label = format!("{}  {}", icon::MICROPHONE, crate::ui::truncate(&vc.voice_name, 18));
            let tip = format!("Voice converted to {} ({}). Click to open Voice.", vc.voice_name, vc.detail());
            if theme::pill(ui, &label, *TEXT, *LINE).on_hover_text(tip).clicked() {
                open_voice = true;
            }
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            if theme::chip(ui, "Source", false).on_hover_text("Back to the source song player").clicked() {
                studio.music.separate.show_source = true;
            }
            if card_count > 0
                && theme::link(ui, icon::FLOPPY_DISK, "Save all…", true)
                    .on_hover_text("Copy all separated stems into a folder as WAV files")
                    .clicked()
                && let Some(v) = vs
            {
                let lib = studio.runner.library();
                let base = sanitize(&a.name);
                save_all = Some(v.stems.iter().map(|e| (lib.abs(a, &e.file), format!("{base}-{}", e.key))).collect());
            }
            if mix_count >= 2
                && theme::link(ui, icon::SLIDERS_HORIZONTAL, &format!("Save mix ({mix_count})"), true)
                    .on_hover_text("Sum the ticked stems into a new song in the Gallery (no GPU)")
                    .clicked()
            {
                do_mix = true;
            }
        });
    });

    if open_voice {
        super::voice::open_convert(studio);
    }
    if let Some(items) = save_all {
        crate::ui::pick_file(studio, FilePurpose::SaveStems(items));
    }
    if do_mix && let (Some(u), Some(v)) = (unit, vs) {
        let lib = studio.runner.library();
        let picks = mix_set(studio, &a.id, &u, v).clone();
        let tracks: Vec<(String, PathBuf)> =
            v.stems.iter().filter(|e| picks.contains(&e.key)).map(|e| (e.label.clone(), lib.abs(a, &e.file))).collect();
        match studio.runner.mix_stems(&a.name, &tracks, Some(&a.id)) {
            Ok(mixed) => {
                studio.refresh_assets();
                super::show_music(studio, &mixed.id, None);
                studio.toast(format!("Created “{}”", mixed.name), false);
            }
            Err(e) => studio.toast(format!("{e:#}"), true),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stems_body(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    a: &Asset,
    status: Option<&StemsStatus>,
    vs: Option<&VersionStems>,
    r: Rect,
    task: Option<&(TaskId, TaskView)>,
) {
    let mut top = r.min.y;
    if let Some((tid, t)) = task {
        let bar_r = Rect::from_min_size(pos2(r.min.x, top), vec2(r.width(), 54.0));
        progress_banner(ui, studio, bar_r, *tid, t);
        top = bar_r.max.y + 12.0;
    } else if let Some(StemsStatus::Outdated { from_number, current_number, count, .. }) = status {
        let bar_r = Rect::from_min_size(pos2(r.min.x, top), vec2(r.width(), 48.0));
        let re_sep = outdated_banner(ui, studio, bar_r, *from_number, *current_number, *count);
        top = bar_r.max.y + 12.0;
        if re_sep && let Some(src) = resolve_source(studio, ctx) {
            start(studio, &src);
        }
    }

    let list_r = Rect::from_min_max(pos2(r.min.x, top), r.max);
    let (Some(st), Some(v)) = (status, vs) else {
        if task.is_none() {
            crate::ws::image::hint(ui, list_r, "Separated stems will appear here.");
        }
        return;
    };
    if v.stems.is_empty() {
        if task.is_none() {
            crate::ws::image::hint(ui, list_r, "No stems yet.");
        }
        return;
    }

    let lib = studio.runner.library();
    let unit = st.unit().to_string();
    let picks_snapshot = mix_set(studio, &a.id, &unit, v).clone();
    let play_state = studio.music.player.state();
    let busy = task.is_some() || task_for(studio, &a.id).is_some();
    let mut promote_stem: Option<(String, PathBuf)> = None;
    let mut save_one: Option<(PathBuf, String)> = None;
    let mut delete_one: Option<(String, String)> = None;
    let mut toggle_mix: Vec<(String, bool)> = Vec::new();
    let mut capture_voice: Option<PathBuf> = None;
    let mut go_convert = false;
    let base_file = sanitize(&a.name);

    ui.scope_builder(egui::UiBuilder::new().max_rect(list_r), |ui| {
        egui::ScrollArea::vertical().id_salt(("music-sep-cards", &a.id, &unit)).auto_shrink([false, false]).show(ui, |ui| {
            ui.set_width(ui.available_width());
            for entry in &v.stems {
                let file = lib.abs(a, &entry.file);
                let colour = stem_colour(&entry.key);
                let here = play_state.file.as_deref() == Some(file.as_path());
                let playing = here && play_state.playing;
                egui::Frame::new()
                    .fill(if here { *CARD_HI } else { *CARD })
                    .corner_radius(10)
                    .stroke(Stroke::new(1.0, if here { colour } else { *LINE }))
                    .inner_margin(Margin::symmetric(12, 10))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            // Play / pause button.
                            let (pr, presp) = ui.allocate_exact_size(vec2(30.0, 30.0), Sense::click());
                            ui.painter().circle_filled(pr.center(), 14.0, if playing { colour } else { *PANEL });
                            let glyph = if playing { icon::PAUSE } else { icon::PLAY };
                            let ink = if playing { theme::ON_THING } else { *TEXT };
                            ui.painter().text(pr.center(), Align2::CENTER_CENTER, glyph, egui::FontId::proportional(14.0), ink);
                            if presp.on_hover_text(if playing { "Pause" } else { "Play this stem" }).clicked() {
                                studio.music.player.toggle(&file);
                            }

                            // Colour dot + stem label.
                            let (dot, _) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                            ui.painter().circle_filled(dot.center(), 4.0, colour);
                            ui.label(RichText::new(&entry.label).font(theme::semibold(13.5)).color(*TEXT));

                            let wave_data = studio.music.waves.ready(&file, ctx);
                            if let Some(w) = &wave_data {
                                let t = if here {
                                    format!(
                                        "{} / {}",
                                        artlab_pipeline::music::clock(play_state.pos),
                                        artlab_pipeline::music::clock(w.seconds)
                                    )
                                } else {
                                    artlab_pipeline::music::clock(w.seconds)
                                };
                                ui.label(theme::weak(t));
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                let del_tip = if busy { "Busy: wait for the run to finish" } else { "Move this stem to the trash…" };
                                if ui.add_enabled_ui(!busy, |ui| theme::icon_button(ui, icon::TRASH, false, del_tip)).inner.clicked() {
                                    delete_one = Some((entry.key.clone(), entry.label.clone()));
                                }
                                if theme::icon_button(ui, icon::FLOPPY_DISK, false, "Save this stem as WAV…").clicked() {
                                    save_one = Some((file.clone(), format!("{base_file}-{}.wav", entry.key)));
                                }
                                if theme::icon_button(ui, icon::ARROW_SQUARE_OUT, false, "Save this stem as its own song in the Gallery")
                                    .clicked()
                                {
                                    promote_stem = Some((entry.label.clone(), file.clone()));
                                }
                                if entry.key == "vocals" {
                                    if theme::icon_button(
                                        ui,
                                        icon::MICROPHONE,
                                        false,
                                        "Convert this song's singing voice (SoulX-Singer SVC)",
                                    )
                                    .clicked()
                                    {
                                        go_convert = true;
                                    }
                                    if theme::icon_button(ui, icon::PLUS, false, "Save these vocals as a reusable Voice").clicked() {
                                        capture_voice = Some(file.clone());
                                    }
                                }
                                let mut inc = picks_snapshot.contains(&entry.key);
                                if ui
                                    .checkbox(&mut inc, RichText::new("Mix").size(12.0).color(*TEXT2))
                                    .on_hover_text("Include in Save mix")
                                    .changed()
                                {
                                    toggle_mix.push((entry.key.clone(), inc));
                                }
                            });
                        });

                        ui.add_space(6.0);
                        let (wr, wresp) = ui.allocate_exact_size(vec2(ui.available_width(), 44.0), Sense::click_and_drag());
                        ui.painter().rect_filled(wr, 6, *BG);
                        if let Some(w) = studio.music.waves.ready(&file, ctx) {
                            let len = w.seconds.max(0.001);
                            let played = here.then_some((play_state.pos / len) as f32);
                            wave::draw(ui.painter(), wr.shrink2(vec2(4.0, 4.0)), &w.peaks, played, colour, theme::faded(*TEXT2, 0.7));
                            if here {
                                let x = wr.min.x + (play_state.pos / len).clamp(0.0, 1.0) as f32 * wr.width();
                                ui.painter().line_segment([pos2(x, wr.min.y), pos2(x, wr.max.y)], Stroke::new(1.5, *TEXT));
                            }
                            if (wresp.clicked() || wresp.dragged())
                                && let Some(p) = wresp.interact_pointer_pos()
                            {
                                let at = ((p.x - wr.min.x) / wr.width()).clamp(0.0, 1.0) as f64 * len;
                                studio.music.player.play_from(&file, at);
                            }
                        } else {
                            ui.painter().text(
                                wr.center(),
                                Align2::CENTER_CENTER,
                                "Reading waveform …",
                                egui::FontId::proportional(11.5),
                                *TEXT3,
                            );
                        }
                    });
                ui.add_space(8.0);
            }
        });
    });

    if !toggle_mix.is_empty() {
        let picks = mix_set(studio, &a.id, &unit, v);
        for (key, inc) in toggle_mix {
            if inc {
                picks.insert(key);
            } else {
                picks.remove(&key);
            }
        }
    }
    if let Some((label, path)) = promote_stem {
        match studio.runner.mix_stems(&a.name, &[(label, path)], Some(&a.id)) {
            Ok(song) => {
                studio.refresh_assets();
                super::show_music(studio, &song.id, None);
                studio.music.tool = MusicTool::Finish;
                studio.toast(format!("Saved “{}” to the Gallery", song.name), false);
            }
            Err(e) => studio.toast(format!("{e:#}"), true),
        }
    }
    if let Some((src, name)) = save_one {
        crate::ui::pick_file(studio, FilePurpose::SaveAs { src, name, filter: ("WAV", &["wav"]) });
    }
    if let Some((key, label)) = delete_one {
        crate::ui::ask_delete_stem(studio, a, &unit, st.from_number(), &key, &label);
    }
    if let Some(vp) = capture_voice {
        super::voice::capture_vocals_stem(studio, a, &unit, &vp);
    }
    if go_convert {
        super::voice::open_convert(studio);
    }
}

fn outdated_banner(ui: &mut egui::Ui, studio: &Studio, r: Rect, from_number: usize, current_number: usize, count: usize) -> bool {
    ui.painter().rect_filled(r, 10, *CARD);
    ui.painter().rect_stroke(r, 10, Stroke::new(1.0, theme::faded(*WARN, 0.75)), egui::StrokeKind::Inside);
    let inner = r.shrink2(vec2(14.0, 8.0));
    let mut clicked = false;
    let ok = ready(studio) && studio.music.separate.has_outputs() && active_task(studio).is_none();
    ui.scope_builder(egui::UiBuilder::new().max_rect(inner).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        ui.label(RichText::new(icon::WARNING).size(15.0).color(*WARN));
        ui.label(
            RichText::new(format!(
                "Outdated separated audio: showing {count} stems from v{from_number}, before v{current_number} was made."
            ))
            .font(theme::medium(12.5))
            .color(*TEXT),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if theme::button(ui, icon::ARROWS_SPLIT, &format!("Separate v{current_number}"), ok).clicked() {
                clicked = true;
            }
        });
    });
    clicked
}

fn external_stage(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    header_r: Rect,
    body: Rect,
    ext: &Path,
    task: Option<&(TaskId, TaskView)>,
) {
    let fname = ext.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| ext.display().to_string());
    ui.scope_builder(egui::UiBuilder::new().max_rect(header_r).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        ui.label(theme::bold(crate::ui::truncate(&fname, 44), 15.0));
        ui.label(theme::weak("External file"));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if theme::link(ui, icon::UPLOAD_SIMPLE, "Import to Gallery", true).clicked() {
                import_files(studio, &[ext.to_path_buf()]);
            }
        });
    });

    ui.painter().rect_filled(body, 12, *PANEL);
    let mut inner = body.shrink2(vec2(18.0, 16.0));
    if let Some((tid, t)) = task {
        let bar_r = Rect::from_min_size(inner.min, vec2(inner.width(), 54.0));
        progress_banner(ui, studio, bar_r, *tid, t);
        inner.min.y = bar_r.max.y + 12.0;
    }
    let is_wav = ext.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    if is_wav {
        let wave_r = Rect::from_min_size(inner.min, vec2(inner.width(), 160.0));
        let play_state = studio.music.player.state();
        let here = play_state.file.as_deref() == Some(ext);
        let resp = ui.interact(wave_r, ui.id().with("sep-ext-wave"), Sense::click_and_drag());
        if let Some(w) = studio.music.waves.ready(ext, ctx) {
            let len = w.seconds.max(0.001);
            let played = here.then_some((play_state.pos / len) as f32);
            wave::draw(ui.painter(), wave_r.shrink2(vec2(0.0, 10.0)), &w.peaks, played, *ACCENT, theme::faded(*TEXT2, 0.7));
            if here {
                let x = wave_r.min.x + (play_state.pos / len).clamp(0.0, 1.0) as f32 * wave_r.width();
                ui.painter().line_segment([pos2(x, wave_r.min.y), pos2(x, wave_r.max.y)], Stroke::new(1.5, *TEXT));
            }
            if (resp.clicked() || resp.dragged())
                && let Some(p) = resp.interact_pointer_pos()
            {
                let at = ((p.x - wave_r.min.x) / wave_r.width()).clamp(0.0, 1.0) as f64 * len;
                studio.music.player.play_from(ext, at);
            }
            let btn_r = Rect::from_min_size(wave_r.left_bottom() + vec2(0.0, 12.0), vec2(inner.width(), 36.0));
            ui.scope_builder(egui::UiBuilder::new().max_rect(btn_r).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
                let playing = here && play_state.playing;
                if ui
                    .button(format!("{}  {}", if playing { icon::PAUSE } else { icon::PLAY }, if playing { "Pause" } else { "Play" }))
                    .clicked()
                {
                    studio.music.player.toggle(ext);
                }
                let pos = if here { play_state.pos } else { 0.0 };
                ui.label(theme::weak(format!("{} / {}", artlab_pipeline::music::clock(pos), artlab_pipeline::music::clock(w.seconds))));
            });
        } else {
            crate::ws::image::hint(ui, wave_r, "Reading waveform …");
        }
    } else {
        crate::ws::image::hint(
            ui,
            inner,
            &format!(
                "Ready to separate {fname}.\nFFmpeg imports it as a song and saves its separated stems with it when you press Separate."
            ),
        );
    }
}

fn progress_banner(ui: &mut egui::Ui, studio: &mut Studio, r: Rect, tid: TaskId, t: &TaskView) {
    ui.painter().rect_filled(r, 10, *CARD);
    ui.painter().rect_stroke(r, 10, Stroke::new(1.0, *ACCENT), egui::StrokeKind::Inside);
    let p = t.progress.clone();
    let f = p.as_ref().and_then(|p| p.fraction).unwrap_or(0.0);
    let text = match (&p, t.state == TaskState::Queued) {
        (_, true) => "Waiting for the GPU …".to_string(),
        (Some(p), _) => {
            let eta = p.eta_secs.map(|s| format!(" · {} left", crate::ui::about(s as f64))).unwrap_or_default();
            format!("{} · {:.0}%{eta}", p.phase, f * 100.0)
        }
        (None, _) => "Starting BS-RoFormer-SW …".into(),
    };
    let inner = r.shrink2(vec2(14.0, 8.0));
    let top = Rect::from_min_size(inner.min, vec2(inner.width(), 22.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(top).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        ui.add(egui::Spinner::new().size(13.0).color(*ACCENT));
        ui.label(RichText::new(&text).font(theme::medium(13.0)).color(*TEXT));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if theme::link(ui, icon::X, "Cancel", true).clicked() {
                studio.runner.cancel(tid);
            }
        });
    });
    let bar = Rect::from_min_size(pos2(inner.min.x, inner.max.y - 6.0), vec2(inner.width(), 4.0));
    ui.painter().rect_filled(bar, 2, *LINE);
    let mut done = bar;
    done.set_width(bar.width() * f.clamp(0.0, 1.0));
    ui.painter().rect_filled(done, 2, theme::EMBER);
    ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
}

fn sanitize(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '-' { c } else { '-' })
        .take(40)
        .collect::<String>()
        .trim_matches('-')
        .to_string();
    if s.is_empty() { "song".into() } else { s }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separate_form_presets_and_start_over() {
        let mut f = SeparateForm::default();
        assert_eq!(f.selected_stems().len(), 6);
        assert!(!f.instrumental);
        f.set_preset(&[Stem::Vocals], true);
        assert_eq!(f.selected_stems(), vec![Stem::Vocals]);
        assert!(f.instrumental);
        f.external = Some("/tmp/song.mp3".into());
        f.overlap = 2;

        f.start_over(What::Inputs);
        assert!(f.external.is_none());
        assert_eq!(f.overlap, 2);
        assert!(f.instrumental);

        f.external = Some("/tmp/song.mp3".into());
        f.start_over(What::Settings);
        assert!(f.external.is_some());
        assert_eq!(f.overlap, SEPARATE_OVERLAP);
        assert_eq!(f.selected_stems().len(), 6);
        assert!(!f.instrumental);

        f.start_over(What::All);
        assert_eq!(f, SeparateForm::default());
    }
}
