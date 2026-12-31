//! The Music studio (docs/music-studio.md): music with ACE Music V1 Flash (run by audio.cpp), beside 3D and Image. The top
//! bar's 3D | Image | Music switch opens it; its rail holds Generate, Records (docs/music-studio.md#records) and Finish, the middle the
//! player, the right the Gallery (music only) and Versions. Every song is a Music version of a music asset; the work runs on the
//! shared GPU queue. The licence asks for "ACE Music" linked to acemusic.ai where music is made or played: it sits
//! once at the foot of the rail (docs/music-studio.md).

mod cover;
mod finish;
mod generate;
mod player;
mod record_page;
mod records;
mod save_record;
mod separate;
mod stage;
mod track_list;
mod voice;
mod voice_stage;
pub mod wave;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use artlab_core::Asset;
use artlab_core::plan::{Step, Want};
use artlab_core::provenance::Record;
use artlab_engines::audiocpp::{ATTRIBUTION, ATTRIBUTION_URL};
use artlab_pipeline::TaskId;
use bevy_egui::egui;
use egui::{Align2, FontId, Margin, RichText, Sense, Stroke, vec2};

pub(crate) use cover::looked_at as cover_shown;
pub use finish::FinishForm;
pub use generate::GenerateForm;
pub(crate) use generate::{read_by_model, style as song_style};
pub use player::Player;
pub(crate) use record_page::told as record_told;
pub use records::{Page, RecordsState};
pub(crate) use records::{
    add_cover, all as all_records, clear_new, cover_in, cover_of, keep as keep_record, line as record_line, new_record, new_song, put,
    record_of, show_record, single_from,
};
pub(crate) use save_record::{finished as record_saved, folder_picked, open as save_record, window as save_window};
pub use separate::{SeparateForm, SeparateTask};
pub(crate) use separate::{event as separate_event, files_picked as separate_files_picked};
pub use voice::{VoiceForm, VoiceTask};
pub(crate) use voice::{event as voice_event, files_picked as voice_files_picked};

use crate::image_studio::GalleryTab;
use crate::state::{Mode, Studio};
use crate::theme::{self, ACCENT, BG, CARD, CARD_HI, LINE, PANEL, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::ui::truncate;
use crate::viewer::ViewerState;

/// The Music studio's rail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MusicTool {
    #[default]
    Generate,
    Records,
    Separate,
    Voice,
    Finish,
}

impl MusicTool {
    pub const ALL: [MusicTool; 5] = [Self::Generate, Self::Records, Self::Separate, Self::Voice, Self::Finish];

    pub fn label(self) -> &'static str {
        match self {
            Self::Generate => "Generate",
            Self::Records => "Records",
            Self::Separate => "Separate",
            Self::Voice => "Voice",
            Self::Finish => "Finish",
        }
    }

    pub fn from_key(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.label().eq_ignore_ascii_case(s))
    }

    fn glyph(self) -> &'static str {
        match self {
            Self::Generate => icon::SPARKLE,
            Self::Records => icon::VINYL_RECORD,
            Self::Separate => icon::ARROWS_SPLIT,
            Self::Voice => icon::MICROPHONE,
            Self::Finish => icon::SCISSORS,
        }
    }

    fn hint(self) -> &'static str {
        match self {
            Self::Generate => "Music from a description, instrumental or with lyrics",
            Self::Records => "Singles, EPs and albums: one artist style, a cover, and the songs in order",
            Self::Separate => "Split a song or audio file into vocals, drums, bass, guitar, piano and other",
            Self::Voice => "Design custom voices and convert a separated song's vocals to another singer",
            Self::Finish => "Trim, loop without a seam, fade, even loudness, save",
        }
    }
}

pub struct MusicState {
    pub tool: MusicTool,
    pub form: GenerateForm,
    pub separate: SeparateForm,
    /// Which stem keys are ticked for Save mix, keyed by `(asset_id, version_unit)`.
    pub separate_mix: HashMap<(String, String), HashSet<String>>,
    /// Separation tasks queued in this session (forgotten on hide, so late events stay quiet).
    pub separate_tasks: Vec<SeparateTask>,
    pub voice: VoiceForm,
    /// Saved reusable voices cached from the library (refreshed on asset/voice changes, never read per frame).
    pub voices: Vec<(artlab_core::VoiceProfile, PathBuf)>,
    /// Voice design/import/conversion tasks queued in this session.
    pub voice_tasks: Vec<VoiceTask>,
    pub finish: FinishForm,
    pub records: RecordsState,
    /// The music asset in the player, and the version shown (None: its current one).
    pub shown: Option<(String, Option<usize>)>,
    pub tab: GalleryTab,
    pub player: Player,
    pub waves: wave::Waves,
    pub volume: f32,
    pub looping: bool,
    /// The song being renamed in the player's header, and the name typed so far.
    pub renaming: Option<(String, String)>,
    /// `ARTLAB_RUN` / `ARTLAB_PLAY` at start (checks and screenshots): run Generate once, start playing.
    pub demo_run: bool,
    pub demo_play: bool,
}

impl MusicState {
    pub fn new() -> Self {
        Self {
            tool: MusicTool::Generate,
            form: GenerateForm::default(),
            separate: SeparateForm::default(),
            separate_mix: HashMap::new(),
            separate_tasks: Vec::new(),
            voice: VoiceForm::default(),
            voices: Vec::new(),
            voice_tasks: Vec::new(),
            finish: FinishForm::default(),
            records: RecordsState::new(),
            shown: None,
            tab: GalleryTab::Gallery,
            player: Player::new(),
            waves: wave::Waves::default(),
            volume: 1.0,
            looping: false,
            renaming: None,
            demo_run: false,
            demo_play: false,
        }
    }
}

/// Put a music asset (and a version of it) in the player.
pub(crate) fn show_music(studio: &mut Studio, asset: &str, version: Option<usize>) {
    studio.music.shown = Some((asset.to_string(), version));
}

/// The asset in the player, and the version index shown with its file.
pub(crate) fn shown(studio: &Studio) -> Option<(Asset, Option<(usize, PathBuf)>)> {
    let (id, v) = studio.music.shown.as_ref()?;
    let a = studio.assets.iter().find(|a| &a.id == id)?.clone();
    let lib = studio.runner.library();
    let rec = a.step(Step::Music);
    let i = v.or_else(|| rec.and_then(|r| r.current));
    let file = i.and_then(|i| rec.and_then(|r| r.versions.get(i)).map(|rel| (i, lib.abs(&a, rel))));
    Some((a, file))
}

/// The music task running or waiting for `asset`, if any.
pub(crate) fn task_for(studio: &Studio, asset: &str) -> Option<(TaskId, crate::state::TaskView)> {
    studio.step_task(asset, Step::Music)
}

/// "Music by ACE Music", linked to acemusic.ai: the licence's attribution (§3) asks for it, legible, on the screen
/// where music is made or played. It sits once at the foot of the Music rail, so every Music screen has it (Setup's
/// Acknowledgements, the CLI's help and the README name it too).
fn attribution(ui: &mut egui::Ui) {
    ui.vertical_centered(|ui| {
        ui.spacing_mut().item_spacing.y = 1.0;
        ui.label(RichText::new("Music by").size(10.0).color(*TEXT3));
        ui.hyperlink_to(RichText::new(ATTRIBUTION).size(11.0).color(*TEXT2), ATTRIBUTION_URL)
            .on_hover_text(format!("Music by ACE Music ({ATTRIBUTION_URL}): ACE Music v1 Flash, run on this machine by audio.cpp"));
    });
}

/// Rename a song (an empty name keeps the one it has).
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

/// The middle of the top bar in Music: the piece in the player.
pub(crate) fn breadcrumb(ui: &mut egui::Ui, studio: &mut Studio) {
    let step = |ui: &mut egui::Ui, text: &str| {
        ui.label(RichText::new(text).size(13.0).color(*TEXT3));
        ui.label(RichText::new(icon::CARET_RIGHT).size(10.0).color(*TEXT3));
    };
    if studio.music.tool == MusicTool::Records {
        step(ui, "Music");
        let name = records::open(studio).map_or("New record".to_string(), |a| truncate(&a.name, 40));
        let last = match studio.music.records.page {
            Page::Songs => {
                step(ui, "Records");
                name
            }
            page => {
                step(ui, &name);
                if page == Page::Cover { "Cover" } else { "Track list" }.to_string()
            }
        };
        ui.label(RichText::new(last).font(theme::semibold(14.0)).color(*TEXT));
        return;
    }
    let Some((a, file)) = shown(studio) else {
        ui.label(theme::dim("No music open"));
        return;
    };
    step(ui, "Music");
    if let Some(r) = record_of(studio, &a.id) {
        step(ui, &truncate(&r.name, 24));
    }
    ui.label(RichText::new(truncate(&a.name, 40)).font(theme::semibold(14.0)).color(*TEXT));
    if let Some((i, _)) = file {
        let rec = a.step(Step::Music);
        let n = rec.map_or(0, |r| r.versions.len());
        if n > 1 {
            let num = rec.map_or(i + 1, |r| r.number(i));
            ui.label(RichText::new(format!("v{num} of {n}")).size(12.0).color(*TEXT3));
        }
    }
}

/// Everything below the top bar in Music mode.
pub(crate) fn show(root: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context) {
    follow_new(studio);
    records::tick(studio, ctx);
    records::follow_player(studio);
    if std::mem::take(&mut studio.music.demo_run) {
        generate::run(studio);
    }
    if studio.music.demo_play
        && let Some((_, Some((_, file)))) = shown(studio)
    {
        studio.music.demo_play = false;
        studio.music.player.load(&file, true, 0.0);
    }
    rail(root, studio);
    let side = egui::Frame::new().fill(*BG).inner_margin(Margin { left: 0, right: 8, top: 8, bottom: 8 });
    egui::Panel::left("music-tool").exact_size(340.0).resizable(false).show_separator_line(false).frame(side).show(root, |ui| match studio
        .music
        .tool
    {
        MusicTool::Generate => generate::panel(ui, studio, ctx),
        MusicTool::Records => records::panel(ui, studio, ctx),
        MusicTool::Separate => separate::panel(ui, studio, ctx),
        MusicTool::Voice => voice::panel(ui, studio, ctx),
        MusicTool::Finish => finish::panel(ui, studio, ctx),
    });
    let right = egui::Frame::new().fill(*BG).inner_margin(Margin { left: 8, right: 8, top: 8, bottom: 8 });
    egui::Panel::right("music-gallery").exact_size(320.0).resizable(false).show_separator_line(false).frame(right).show(root, |ui| {
        crate::gallery::panel(ui, studio, viewer, ctx);
    });
    let central = root.available_rect_before_wrap();
    root.scope_builder(egui::UiBuilder::new().max_rect(central), |ui| {
        ui.painter().rect_filled(central, 0, *BG);
        match studio.music.tool {
            MusicTool::Records => record_page::show(ui, studio, ctx, central),
            MusicTool::Separate => separate::stage(ui, studio, ctx, central),
            MusicTool::Voice => voice_stage::stage(ui, studio, ctx, central),
            _ => stage::show(ui, studio, ctx, central),
        }
    });
    // Drop audio files onto the Music studio to bring them into the Gallery (or directly into Separate).
    let dropped = crate::ui::dropped(ctx, "Drop audio to bring it into the Music studio");
    if !dropped.is_empty() {
        let mut audio = Vec::new();
        for f in dropped {
            let ok = f
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| artlab_pipeline::AUDIO_EXTS.contains(&e.to_ascii_lowercase().as_str()));
            if ok {
                audio.push(f);
            } else {
                studio.toast(format!("Not a supported audio file: {}", f.display()), true);
            }
        }
        if !audio.is_empty() {
            separate::import_files(studio, &audio);
        }
    }
    // Space plays and pauses, unless a text box has the keys.
    let typing = ctx.memory(|m| m.focused().is_some());
    if !typing && ctx.input(|i| i.key_pressed(egui::Key::Space)) {
        match studio.music.tool {
            MusicTool::Records => record_page::space(studio),
            MusicTool::Separate => separate::space(studio),
            MusicTool::Voice => voice::space(studio),
            _ => {
                if let Some((_, Some((_, file)))) = shown(studio) {
                    studio.music.player.toggle(&file);
                }
            }
        }
    }
    if studio.music.player.state().playing {
        ctx.request_repaint_after(std::time::Duration::from_millis(33));
    }
}

/// With nothing in the player: the newest music, else none. A version that's gone stops playing.
fn follow_new(studio: &mut Studio) {
    let gone = studio.music.shown.as_ref().is_some_and(|(id, _)| !studio.assets.iter().any(|a| &a.id == id));
    if studio.music.shown.is_none() || gone {
        studio.music.shown = studio.assets.iter().find(|a| a.want == Want::Music).map(|a| (a.id.clone(), None));
    }
    let playing = studio.music.player.state().file;
    if let Some(f) = playing
        && !f.is_file()
    {
        studio.music.player.stop();
    }
}

fn rail(root: &mut egui::Ui, studio: &mut Studio) {
    let frame = egui::Frame::new().fill(*BG).inner_margin(Margin::symmetric(8, 12));
    egui::Panel::left("music-rail").exact_size(80.0).resizable(false).show_separator_line(false).frame(frame).show(root, |ui| {
        for t in MusicTool::ALL {
            let (rect, r) = ui.allocate_exact_size(vec2(64.0, 62.0), Sense::click());
            let on = studio.music.tool == t;
            if on {
                ui.painter().rect_filled(rect, 10, *PANEL);
            } else if r.hovered() {
                ui.painter().rect_filled(rect, 10, theme::faded(*PANEL, 0.6));
            }
            let (glyph, text) = if on { (*ACCENT, *TEXT) } else { (*TEXT2, *TEXT2) };
            ui.painter().text(rect.center() - vec2(0.0, 9.0), Align2::CENTER_CENTER, t.glyph(), FontId::proportional(20.0), glyph);
            ui.painter().text(rect.center() + vec2(0.0, 14.0), Align2::CENTER_CENTER, t.label(), FontId::proportional(11.0), text);
            if r.on_hover_text(t.hint()).clicked() {
                studio.music.tool = t;
            }
            ui.add_space(4.0);
        }
        ui.with_layout(egui::Layout::bottom_up(egui::Align::Center), |ui| {
            ui.add_space(4.0);
            ui.allocate_ui(vec2(64.0, 34.0), attribution);
        });
    });
}

/// Summary of a voice-converted song version extracted from its provenance record.
#[derive(Debug, Clone)]
pub(crate) struct VoiceConvertInfo {
    pub voice_name: String,
    pub from: Option<String>,
    pub mixed: bool,
    pub pitch_shift: i32,
    pub auto_pitch_shift: bool,
    pub vocal_gain_db: f32,
}

impl VoiceConvertInfo {
    /// Human-readable one-line detail string for tooltips and info banners.
    pub(crate) fn detail(&self) -> String {
        let mut parts = Vec::new();
        if let Some(f) = &self.from {
            parts.push(format!("from {f}"));
        }
        parts.push(if self.mixed { "mixed with accompaniment".into() } else { "vocals only".into() });
        if self.pitch_shift != 0 {
            parts.push(format!("{:+} st", self.pitch_shift));
        } else if self.auto_pitch_shift {
            parts.push("auto pitch".into());
        }
        if self.vocal_gain_db.abs() >= 0.05 {
            parts.push(format!("vocals {:+.1} dB", self.vocal_gain_db));
        }
        parts.join(" · ")
    }
}

/// Extract voice-conversion metadata from a music version's provenance settings, if it was voice-converted.
pub(crate) fn voice_convert_info(s: &serde_json::Value) -> Option<VoiceConvertInfo> {
    if s["tool"].as_str() != Some("voice_convert") {
        return None;
    }
    let voice_name = s["voice_name"].as_str().map(str::trim).filter(|n| !n.is_empty()).unwrap_or("target voice").to_string();
    let from = s["from"].as_str().map(str::trim).filter(|f| !f.is_empty()).map(String::from);
    let mixed = s["mixed"].as_bool().unwrap_or(true);
    let pitch_shift = s["pitch_shift"].as_i64().unwrap_or(0) as i32;
    let auto_pitch_shift = s["auto_pitch_shift"].as_bool().unwrap_or(false);
    let vocal_gain_db = s["vocal_gain_db"].as_f64().unwrap_or(0.0) as f32;
    Some(VoiceConvertInfo { voice_name, from, mixed, pitch_shift, auto_pitch_shift, vocal_gain_db })
}

/// Resolve the original song's provenance record via `MetaCache`, following `from_unit` for older
/// `voice_convert` versions that were saved before original metadata was carried forward.
pub(crate) fn origin_record(studio: &mut Studio, path: &Path, rec: &Arc<Record>) -> Arc<Record> {
    let mut cur = rec.clone();
    let mut cur_path = path.to_path_buf();
    for _ in 0..4 {
        let has_origin = cur.settings["words"].as_str().is_some_and(|w| !w.trim().is_empty())
            || cur.settings["lyrics"].as_str().is_some_and(|l| !l.trim().is_empty());
        if has_origin || cur.settings["tool"].as_str() != Some("voice_convert") {
            return cur;
        }
        let Some(unit) = cur.settings["from_unit"].as_str().filter(|u| artlab_core::Library::valid_id(u)) else {
            return cur;
        };
        let Some(parent) = cur_path.parent() else { return cur };
        let next_path = parent.join(format!("{unit}.wav"));
        if next_path == cur_path {
            return cur;
        }
        let Some(next) = studio.meta.record(&next_path) else { return cur };
        cur = next;
        cur_path = next_path;
    }
    cur
}

/// Open Music › Voice on Convert for a specific song (and optional version).
pub(crate) fn open_voice_convert(studio: &mut Studio, asset: &str, version: Option<usize>) {
    show_music(studio, asset, version);
    voice::open_convert(studio);
}

/// "Generate · 1:00 · 15 steps · seed 42 · English" (or "Finish from v1 · seamless loop · −14 LUFS") from a record.
pub(crate) fn summary(s: &serde_json::Value) -> String {
    let mut parts = Vec::new();
    match s["tool"].as_str() {
        Some("finish") => {
            parts.push(format!("Finish from {}", s["from"].as_str().unwrap_or("?")));
            if let Some(d) = s["done"].as_str().filter(|d| !d.is_empty()) {
                parts.push(d.to_string());
            }
        }
        Some("separate") => {
            let stem = s["stem_label"].as_str().or_else(|| s["stem"].as_str()).unwrap_or("Stem");
            parts.push(format!("Separate · {stem}"));
            if let Some(from) = s["from"].as_str().filter(|f| !f.is_empty()) {
                parts.push(format!("from {}", truncate(from, 28)));
            }
        }
        Some("voice_convert") => {
            let voice = s["voice_name"].as_str().unwrap_or("target voice");
            let base = if s["mixed"].as_bool() == Some(false) { "Vocals converted" } else { "Voice converted" };
            let tag = match s["from"].as_str().filter(|f| !f.is_empty()) {
                Some(f) => format!("{base} from {f} · {}", truncate(voice, 22)),
                None => format!("{base} · {}", truncate(voice, 24)),
            };
            parts.push(tag);
            if let Some(p) = s["pitch_shift"].as_i64().filter(|&p| p != 0) {
                parts.push(format!("{p:+} st"));
            }
        }
        Some("mix") => {
            parts.push("Mix".into());
            if let Some(arr) = s["stems"].as_array() {
                let names: Vec<&str> = arr.iter().filter_map(|v| v.as_str()).collect();
                if !names.is_empty() {
                    parts.push(names.join(" + "));
                }
            }
        }
        Some("import") => {
            parts.push("Imported".into());
            if let Some(f) = s["from_file"].as_str().filter(|f| !f.is_empty()) {
                parts.push(truncate(f, 28));
            }
        }
        _ => {
            parts.push(if s["instrumental"].as_bool() == Some(false) { "Song".into() } else { "Instrumental".to_string() });
            if let Some(n) = s["steps"].as_u64() {
                parts.push(format!("{n} steps"));
            }
            if let Some(seed) = s["seed"].as_u64() {
                parts.push(format!("seed {seed}"));
            }
            if let Some(l) = s["language"].as_str().filter(|l| *l != "auto" && s["instrumental"].as_bool() == Some(false)) {
                parts.push(artlab_engines::audiocpp::language_name(l).to_string());
            }
        }
    }
    if let Some(secs) = s["seconds"].as_f64() {
        parts.insert(1, artlab_pipeline::music::clock(secs));
    }
    parts.join(" · ")
}

/// The Versions tab in Music: every version of the piece in the player, newest first, with how it was made.
pub(crate) fn versions(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let Some((a, file)) = shown(studio) else {
        ui.label(theme::weak("Open some music to see how it was made."));
        return;
    };
    let lib = studio.runner.library();
    let versions: Vec<(usize, PathBuf)> =
        a.step(Step::Music).map(|s| s.versions.iter().enumerate().map(|(i, v)| (i, lib.abs(&a, v))).collect()).unwrap_or_default();
    let current = a.step(Step::Music).and_then(|s| s.current);
    let song_stems = a.stems_status();
    let on = file.map(|f| f.0);
    ui.label(theme::weak(format!(
        "{}  ·  {} version{}",
        truncate(&a.name, 30),
        versions.len(),
        if versions.len() == 1 { "" } else { "s" }
    )));
    ui.add_space(4.0);
    let mut open_sep: Option<usize> = None;
    let mut open_voice: Option<usize> = None;
    egui::ScrollArea::vertical().id_salt("music-versions").auto_shrink([false, false]).show(ui, |ui| {
        for (i, path) in versions.iter().rev() {
            let rec = studio.meta.record(path);
            let orig = rec.as_ref().map(|r| origin_record(studio, path, r));
            let vc = rec.as_ref().and_then(|r| voice_convert_info(&r.settings));
            let selected = on == Some(*i);
            let vs = a.version_stems(*i);
            let is_cur = current == Some(*i);
            let resp = egui::Frame::new()
                .fill(if selected { *CARD_HI } else { *CARD })
                .corner_radius(10)
                .stroke(Stroke::new(1.0, if selected { *ACCENT } else { *LINE }))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let num = a.step(Step::Music).map_or(i + 1, |s| s.number(*i));
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(format!("v{num}")).font(theme::semibold(13.0)).color(*TEXT));
                        if is_cur {
                            ui.label(RichText::new(icon::STAR).size(11.0).color(*ACCENT)).on_hover_text("In use");
                        }
                        if let Some(vc) = &vc {
                            let lbl = format!("{} {}", icon::MICROPHONE, truncate(&vc.voice_name, 16));
                            if ui
                                .add(egui::Label::new(RichText::new(lbl).size(11.0).color(*TEXT2)).sense(Sense::click()))
                                .on_hover_text(format!("Voice converted: {} ({}). Click to open Voice.", vc.voice_name, vc.detail()))
                                .clicked()
                            {
                                open_voice = Some(*i);
                            }
                        }
                        if let Some(vs) = vs {
                            let lbl = format!("{} {} stems", icon::ARROWS_SPLIT, vs.stems.len());
                            if ui
                                .add(egui::Label::new(RichText::new(lbl).size(11.0).color(*TEXT2)).sense(Sense::click()))
                                .on_hover_text("Click to open separated stems for this version")
                                .clicked()
                            {
                                open_sep = Some(*i);
                            }
                        } else if is_cur && let Some(artlab_core::StemsStatus::Outdated { from_number, .. }) = &song_stems {
                            let lbl = format!("{} stems outdated (v{from_number})", icon::WARNING);
                            if ui
                                .add(egui::Label::new(RichText::new(lbl).size(11.0).color(*WARN)).sense(Sense::click()))
                                .on_hover_text(format!("Separated audio is from v{from_number}. Click to open Separate."))
                                .clicked()
                            {
                                open_sep = Some(*i);
                            }
                        }
                    });
                    let (wr, _) = ui.allocate_exact_size(vec2(ui.available_width(), 34.0), Sense::hover());
                    ui.painter().rect_filled(wr, 6, *PANEL);
                    if let Some(w) = studio.music.waves.ready(path, ctx) {
                        wave::draw(ui.painter(), wr.shrink2(vec2(4.0, 3.0)), &w.peaks, None, *TEXT2, *TEXT2);
                    }
                    if let Some(r) = &rec {
                        ui.add(egui::Label::new(theme::weak(summary(&r.settings))).wrap());
                        let words = orig.as_ref().and_then(|o| o.settings["words"].as_str()).unwrap_or("");
                        if !words.trim().is_empty() {
                            ui.add(egui::Label::new(RichText::new(truncate(words, 90)).size(11.5).color(*TEXT2)).wrap());
                        }
                    }
                })
                .response;
            let r = ui.interact(resp.rect, ui.id().with(("music-version", i)), Sense::click());
            if r.clicked() {
                show_music(studio, &a.id, Some(*i));
            }
            version_menu(studio, &a, *i, path, &r);
            ui.add_space(6.0);
        }
    });
    if let Some(idx) = open_sep {
        show_music(studio, &a.id, Some(idx));
        studio.music.separate.external = None;
        studio.music.separate.show_source = false;
        studio.music.tool = MusicTool::Separate;
    }
    if let Some(idx) = open_voice {
        open_voice_convert(studio, &a.id, Some(idx));
    }
}

/// A version's right-click menu: open the file, or move it to the trash.
pub(crate) fn version_menu(studio: &mut Studio, a: &Asset, i: usize, path: &std::path::Path, r: &egui::Response) {
    let busy = task_for(studio, &a.id).is_some();
    let n = a.step(Step::Music).map_or(i + 1, |s| s.number(i));
    let mut delete = false;
    r.context_menu(|ui| {
        if ui.button(format!("{}  Open the file", icon::ARROW_SQUARE_OUT)).clicked() {
            crate::ui::open_path(path);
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
        if studio.music.player.has(path) {
            studio.music.player.stop();
        }
        crate::ui::ask_delete(studio, a, Some((Step::Music, i)));
    }
}

/// "3D | Image | Music" remembers Music for the next start too.
pub(crate) fn remember(studio: &mut Studio, mode: Mode) {
    let mut s = studio.runner.settings();
    let (image, music, video) = (mode == Mode::Image, mode == Mode::Music, mode == Mode::Video);
    if s.image.open_in_image != image || s.music.open_in_music != music || s.video.open_in_video != video {
        s.image.open_in_image = image;
        s.music.open_in_music = music;
        s.video.open_in_video = video;
        if let Err(e) = studio.runner.save_settings(s) {
            tracing::warn!("couldn't remember the mode: {e:#}");
        }
    }
    if mode != Mode::Music {
        keep_record(studio);
    }
    if mode != Mode::Music && studio.music.player.state().playing {
        // The other studios have no controls for playback, so leaving the Music studio pauses it.
        if let Some(f) = studio.music.player.state().file {
            studio.music.player.toggle(&f);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_convert_info_and_summary() {
        let s = serde_json::json!({
            "tool": "voice_convert",
            "voice_name": "Velvet Alto",
            "from": "v1",
            "mixed": true,
            "pitch_shift": 12,
            "vocal_gain_db": 1.5,
            "seconds": 95.0,
        });
        let info = voice_convert_info(&s).expect("voice_convert info");
        assert_eq!(info.voice_name, "Velvet Alto");
        assert_eq!(info.from.as_deref(), Some("v1"));
        assert!(info.mixed);
        assert_eq!(info.pitch_shift, 12);
        assert_eq!(info.detail(), "from v1 · mixed with accompaniment · +12 st · vocals +1.5 dB");
        assert_eq!(summary(&s), "Voice converted from v1 · Velvet Alto · 1:35 · +12 st");
        assert!(voice_convert_info(&serde_json::json!({ "tool": "generate" })).is_none());
    }
}
