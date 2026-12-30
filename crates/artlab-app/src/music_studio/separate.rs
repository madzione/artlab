//! Music › Separate (docs/music-studio.md#separate): six-stem voice/audio separation with BS-RoFormer-SW through
//! audio.cpp (Vulkan). Separates the song in the player or any audio file into vocals, drums, bass, guitar, piano,
//! other and an optional derived instrumental track, then lets you audition each stem, save them, or bounce a custom
//! mix of any subset.

use std::path::{Path, PathBuf};

use artlab_core::plan::Step;
use artlab_engines::catalog::{AUDIOCPP, BS_ROFORMER_SW};
use artlab_pipeline::{Event, EventKind, SEPARATE_OVERLAP, SEPARATING, SeparateJob, Stem, TaskId};
use bevy_egui::egui;
use egui::{Align2, Color32, Margin, Rect, RichText, Sense, Stroke, pos2, vec2};

use super::{MusicTool, shown, wave};
use crate::fresh::What;
use crate::state::{FilePurpose, Mode, Studio, TaskState, TaskView};
use crate::theme::{self, ACCENT, BG, CARD, CARD_HI, LINE, PANEL, TEXT, TEXT2, TEXT3, THINGS, WARN, icon};

/// Colour for a stem key, using the theme-safe `THINGS` palette.
fn stem_colour(key: &str) -> Color32 {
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
    /// Which of the six learned stems (`Stem::ALL`) to keep as Music assets.
    pub stems: [bool; 6],
    /// Also create an Instrumental asset (sum of drums, bass, guitar, piano, other).
    pub instrumental: bool,
    /// Overlapping inference windows (1, 2 or 4).
    pub overlap: u32,
    /// When results exist, show the Stems stage rather than the Source stage.
    pub show_results: bool,
}

impl Default for SeparateForm {
    fn default() -> Self {
        Self { external: None, stems: [true; 6], instrumental: false, overlap: SEPARATE_OVERLAP, show_results: false }
    }
}

impl SeparateForm {
    pub fn start_over(&mut self, what: What) {
        let old = self.clone();
        let fresh = Self::default();
        *self = match what {
            What::All => fresh,
            What::Inputs => Self { external: None, show_results: false, ..old },
            What::Settings => Self { external: old.external, show_results: old.show_results, ..fresh },
        };
    }

    pub fn selected_stems(&self) -> Vec<Stem> {
        Stem::ALL.into_iter().enumerate().filter(|&(i, _)| self.stems[i]).collect::<Vec<_>>().into_iter().map(|(_, s)| s).collect()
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

/// One stem card created by a separation run.
#[derive(Debug, Clone)]
pub struct StemCard {
    pub asset: String,
    pub file: PathBuf,
    pub key: String,
    pub label: String,
    pub include_mix: bool,
}

/// Results of the latest separation run shown on the Separate stage.
#[derive(Debug, Clone)]
pub struct Separated {
    pub task: TaskId,
    pub source_name: String,
    pub source_asset: Option<String>,
    pub cards: Vec<StemCard>,
}

impl Separated {
    pub fn holds(&self, id: &str) -> bool {
        self.source_asset.as_deref() == Some(id) || self.cards.iter().any(|c| c.asset == id)
    }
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
    version: Option<String>,
    seconds: f64,
    external: bool,
}

fn resolve_source(studio: &mut Studio, ctx: &egui::Context) -> Option<SourceInfo> {
    if let Some(ext) = studio.music.separate.external.clone() {
        let name = ext.file_stem().map(|s| s.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_else(|| "audio".into());
        let is_wav = ext.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("wav"));
        let seconds = if is_wav { studio.music.waves.ready(&ext, ctx).map_or(0.0, |w| w.seconds) } else { 0.0 };
        return Some(SourceInfo { path: ext, asset: None, name, version: None, seconds, external: true });
    }
    let (a, file) = shown(studio)?;
    let (i, path) = file?;
    let v = a.step(Step::Music).map(|r| format!("v{}", r.number(i)));
    let seconds = studio.music.waves.ready(&path, ctx).map_or(0.0, |w| w.seconds);
    Some(SourceInfo { path, asset: Some(a.id), name: a.name, version: v, seconds, external: false })
}

fn build_job(form: &SeparateForm, src: &SourceInfo) -> SeparateJob {
    SeparateJob {
        source: src.path.clone(),
        source_asset: src.asset.clone(),
        source_name: src.name.clone(),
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
        "Split a song or audio file into six stems with BS-RoFormer-SW (audio.cpp, Vulkan): vocals, drums, bass, guitar, piano and other. Each kept stem becomes its own song in the Gallery.",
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
            }
            None => {
                ui.label(theme::weak("Pick a song from the Gallery, or choose an audio file from disk."));
            }
        }
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            if theme::link(ui, icon::FOLDER_OPEN, "Pick a file…", true)
                .on_hover_text("Separate a WAV, FLAC, MP3, OGG, Opus or M4A file from disk")
                .clicked()
            {
                crate::ui::pick_file(studio, FilePurpose::SeparateAudio);
            }
            if studio.music.separate.external.is_some()
                && shown(studio).is_some()
                && theme::link(ui, icon::MUSIC_NOTE, "Use open song", true).clicked()
            {
                studio.music.separate.external = None;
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
    let clicked = match est {
        Some(e) => crate::ui::run_button(ui, "Separate", e, ok).clicked(),
        None => theme::run_button(ui, "Separate", "", ok).clicked(),
    };
    if clicked && let Some(s) = src {
        start(studio, &s);
    }
}

fn start(studio: &mut Studio, src: &SourceInfo) {
    let job = build_job(&studio.music.separate, src);
    match studio.runner.separate(job) {
        Ok(task) => {
            studio.music.separate_tasks.push(task);
            studio.music.separated =
                Some(Separated { task, source_name: src.name.clone(), source_asset: src.asset.clone(), cards: Vec::new() });
            studio.music.separate.show_results = true;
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
            let lib = studio.runner.library();
            let Some(sep) = studio.music.separated.as_mut().filter(|s| s.task == e.task) else {
                return false;
            };
            let Some(a) = e.asset.as_ref().and_then(|id| lib.load(id).ok()) else {
                return false;
            };
            let Some(file) = a.current(Step::Music).map(|p| lib.abs(&a, p)) else {
                return false;
            };
            let rec = artlab_core::provenance::Record::read(&file);
            let key = rec.as_ref().and_then(|r| r.settings["stem"].as_str()).unwrap_or("stem").to_string();
            let label = rec.as_ref().and_then(|r| r.settings["stem_label"].as_str()).unwrap_or(&a.name).to_string();
            // Exclude the pre-summed instrumental from default custom-mix checkboxes so the 6 stems don't double-count.
            let include_mix = key != "instrumental";
            if !sep.cards.iter().any(|c| c.asset == a.id) {
                sep.cards.push(StemCard { asset: a.id, file, key, label, include_mix });
            }
            false
        }
        EventKind::Finished | EventKind::Failed(_) | EventKind::Cancelled => {
            let known = studio.music.separate_tasks.contains(&e.task);
            studio.music.separate_tasks.retain(|t| *t != e.task);
            let done = matches!(e.kind, EventKind::Finished);
            let on_screen = studio.mode == Mode::Music && studio.music.tool == MusicTool::Separate;
            if done
                && known
                && !on_screen
                && let Some(sep) = &studio.music.separated
                && sep.task == e.task
            {
                studio.toast(format!("Separated “{}” into {} stems", sep.source_name, sep.cards.len()), false);
                return true;
            }
            !known || (done && on_screen)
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
                studio.music.separate.show_results = false;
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

/// Play/pause on Space when Separate is showing stems.
pub(crate) fn space(studio: &mut Studio) {
    if studio.music.separate.show_results
        && let Some(sep) = &studio.music.separated
    {
        let cur = studio.music.player.state().file;
        let target = cur.filter(|f| sep.cards.iter().any(|c| &c.file == f)).or_else(|| sep.cards.first().map(|c| c.file.clone()));
        if let Some(file) = target {
            studio.music.player.toggle(&file);
            return;
        }
    }
    if let Some(ext) = studio.music.separate.external.clone()
        && ext.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("wav"))
    {
        studio.music.player.toggle(&ext);
        return;
    }
    if let Some((_, Some((_, file)))) = shown(studio) {
        studio.music.player.toggle(&file);
    }
}

/// The central stage when `MusicTool::Separate` is open.
pub(super) fn stage(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, rect: Rect) {
    let has_results = studio.music.separated.as_ref().is_some_and(|s| !s.cards.is_empty());
    let task = active_task(studio);
    if !has_results && task.is_none() && studio.music.separate.external.is_none() {
        super::stage::show(ui, studio, ctx, rect);
        return;
    }
    let show_stems = (has_results || task.is_some()) && studio.music.separate.show_results;
    if !show_stems && studio.music.separate.external.is_none() {
        // Show the regular song stage with a small header pill to flip back to Stems.
        let top = Rect::from_min_size(rect.min + vec2(20.0, 12.0), vec2(rect.width() - 40.0, 30.0));
        if has_results {
            ui.scope_builder(egui::UiBuilder::new().max_rect(top).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
                let n = studio.music.separated.as_ref().map_or(0, |s| s.cards.len());
                if theme::chip(ui, &format!("View separated stems ({n})"), false).clicked() {
                    studio.music.separate.show_results = true;
                }
            });
            let below = Rect::from_min_max(pos2(rect.min.x, top.max.y + 4.0), rect.max);
            super::stage::show(ui, studio, ctx, below);
        } else {
            super::stage::show(ui, studio, ctx, rect);
        }
        return;
    }

    let area = rect.shrink2(vec2(20.0, 16.0));
    let header_r = Rect::from_min_size(area.min, vec2(area.width(), 34.0));
    let body = Rect::from_min_max(area.min + vec2(0.0, 42.0), area.max);

    if show_stems {
        stems_header(ui, studio, header_r);
        ui.painter().rect_filled(body, 12, *PANEL);
        let inner = body.shrink2(vec2(16.0, 14.0));
        stems_body(ui, studio, ctx, inner, task.as_ref());
    } else if let Some(ext) = studio.music.separate.external.clone() {
        external_stage(ui, studio, ctx, header_r, body, &ext, has_results);
    }
}

fn stems_header(ui: &mut egui::Ui, studio: &mut Studio, r: Rect) {
    let title = studio
        .music
        .separated
        .as_ref()
        .map(|s| format!("Stems · {}", crate::ui::truncate(&s.source_name, 36)))
        .unwrap_or_else(|| "Stems".into());
    let mut save_all: Option<Vec<(PathBuf, String)>> = None;
    let mut do_mix = false;
    let mix_count = studio.music.separated.as_ref().map_or(0, |s| s.cards.iter().filter(|c| c.include_mix && c.file.is_file()).count());
    let card_count = studio.music.separated.as_ref().map_or(0, |s| s.cards.len());

    ui.scope_builder(egui::UiBuilder::new().max_rect(r).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        ui.label(theme::bold(&title, 15.0));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            if theme::chip(ui, "Source", false).on_hover_text("Back to the source audio").clicked() {
                studio.music.separate.show_results = false;
            }
            if card_count > 0
                && theme::link(ui, icon::FLOPPY_DISK, "Save all…", true)
                    .on_hover_text("Copy all separated stems into a folder as WAV files")
                    .clicked()
                && let Some(sep) = &studio.music.separated
            {
                let base = sanitize(&sep.source_name);
                save_all = Some(sep.cards.iter().map(|c| (c.file.clone(), format!("{base}-{}", c.key))).collect());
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

    if let Some(items) = save_all {
        crate::ui::pick_file(studio, FilePurpose::SaveStems(items));
    }
    if do_mix && let Some(sep) = studio.music.separated.clone() {
        let tracks: Vec<(String, PathBuf)> =
            sep.cards.iter().filter(|c| c.include_mix && c.file.is_file()).map(|c| (c.label.clone(), c.file.clone())).collect();
        match studio.runner.mix_stems(&sep.source_name, &tracks, sep.source_asset.as_deref()) {
            Ok(a) => {
                studio.refresh_assets();
                super::show_music(studio, &a.id, None);
                studio.toast(format!("Created “{}”", a.name), false);
            }
            Err(e) => studio.toast(format!("{e:#}"), true),
        }
    }
}

fn stems_body(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, r: Rect, task: Option<&(TaskId, TaskView)>) {
    let mut top = r.min.y;
    if let Some((tid, t)) = task {
        let bar_r = Rect::from_min_size(pos2(r.min.x, top), vec2(r.width(), 54.0));
        progress_banner(ui, studio, bar_r, *tid, t);
        top = bar_r.max.y + 12.0;
    }
    let list_r = Rect::from_min_max(pos2(r.min.x, top), r.max);
    let Some(sep) = studio.music.separated.clone() else {
        crate::ws::image::hint(ui, list_r, "Separated stems will appear here.");
        return;
    };
    if sep.cards.is_empty() {
        if task.is_none() {
            crate::ws::image::hint(ui, list_r, "No stems yet.");
        }
        return;
    }
    let play_state = studio.music.player.state();
    let mut open_asset: Option<String> = None;
    let mut save_one: Option<(PathBuf, String)> = None;
    let mut toggle_mix: Vec<(usize, bool)> = Vec::new();
    let base_file = sanitize(&sep.source_name);

    ui.scope_builder(egui::UiBuilder::new().max_rect(list_r), |ui| {
        egui::ScrollArea::vertical().id_salt("music-sep-cards").auto_shrink([false, false]).show(ui, |ui| {
            ui.set_width(ui.available_width());
            for (idx, card) in sep.cards.iter().enumerate() {
                let colour = stem_colour(&card.key);
                let here = play_state.file.as_deref() == Some(card.file.as_path());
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
                                studio.music.player.toggle(&card.file);
                            }

                            // Colour dot + stem label.
                            let (dot, _) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                            ui.painter().circle_filled(dot.center(), 4.0, colour);
                            ui.label(RichText::new(&card.label).font(theme::semibold(13.5)).color(*TEXT));

                            let wave_data = studio.music.waves.ready(&card.file, ctx);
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
                                if theme::icon_button(ui, icon::FLOPPY_DISK, false, "Save this stem as WAV…").clicked() {
                                    save_one = Some((card.file.clone(), format!("{base_file}-{}.wav", card.key)));
                                }
                                if theme::icon_button(ui, icon::ARROW_SQUARE_OUT, false, "Open this stem in the player").clicked() {
                                    open_asset = Some(card.asset.clone());
                                }
                                let mut inc = card.include_mix;
                                if ui
                                    .checkbox(&mut inc, RichText::new("Mix").size(12.0).color(*TEXT2))
                                    .on_hover_text("Include in Save mix")
                                    .changed()
                                {
                                    toggle_mix.push((idx, inc));
                                }
                            });
                        });

                        ui.add_space(6.0);
                        let (wr, wresp) = ui.allocate_exact_size(vec2(ui.available_width(), 44.0), Sense::click_and_drag());
                        ui.painter().rect_filled(wr, 6, *BG);
                        if let Some(w) = studio.music.waves.ready(&card.file, ctx) {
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
                                studio.music.player.play_from(&card.file, at);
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

    if let Some(sep) = studio.music.separated.as_mut() {
        for (idx, inc) in toggle_mix {
            if let Some(c) = sep.cards.get_mut(idx) {
                c.include_mix = inc;
            }
        }
    }
    if let Some(id) = open_asset {
        super::show_music(studio, &id, None);
        studio.music.tool = MusicTool::Finish;
    }
    if let Some((src, name)) = save_one {
        crate::ui::pick_file(studio, FilePurpose::SaveAs { src, name, filter: ("WAV", &["wav"]) });
    }
}

fn external_stage(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, header_r: Rect, body: Rect, ext: &Path, has_results: bool) {
    let fname = ext.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| ext.display().to_string());
    ui.scope_builder(egui::UiBuilder::new().max_rect(header_r).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        ui.label(theme::bold(crate::ui::truncate(&fname, 44), 15.0));
        ui.label(theme::weak("External file"));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if has_results {
                let n = studio.music.separated.as_ref().map_or(0, |s| s.cards.len());
                if theme::chip(ui, &format!("View separated stems ({n})"), false).clicked() {
                    studio.music.separate.show_results = true;
                }
            }
            if theme::link(ui, icon::UPLOAD_SIMPLE, "Import to Gallery", true).clicked() {
                import_files(studio, &[ext.to_path_buf()]);
            }
        });
    });

    ui.painter().rect_filled(body, 12, *PANEL);
    let inner = body.shrink2(vec2(18.0, 16.0));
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
            &format!("Ready to separate {fname}.\nFFmpeg converts it to 44.1 kHz WAV automatically when you press Separate."),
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
