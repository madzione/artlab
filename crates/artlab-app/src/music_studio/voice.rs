//! Music › Voice (docs/music-studio.md#voice-conversion):
//! - **Convert**: Singing Voice Conversion with SoulX-Singer SVC (audio.cpp, Vulkan). Requires a separated song
//!   (at least its vocals stem) or an isolated vocal file, and converts the singing voice to any saved Voice, an
//!   existing audio sample (+ optional transcript/notes), or another song's vocals stem. Saves a new song version
//!   (converted vocals mixed with accompaniment, with its separated stems attached) or vocals only.
//! - **Designer**: Voice Designer with Qwen3-TTS 1.7B VoiceDesign (audio.cpp, Vulkan) to create reusable custom
//!   voices from a description, plus importing existing audio samples or capturing a song's separated vocals stem.

use std::path::{Path, PathBuf};

use artlab_core::plan::Step;
use artlab_core::voices::VoiceProfile;
use artlab_core::{Asset, StemsStatus};
use artlab_engines::catalog::{AUDIOCPP, QWEN3_TTS_VOICEDESIGN, SOULX_SINGER_SVC};
use artlab_engines::{qwen3_tts, soulx_singer};
use artlab_pipeline::{
    CONVERTING_VOICE, DEFAULT_SAMPLE_TEXT, DESIGNING_VOICE, Event, EventKind, IMPORTING_VOICE, SVC_GUIDANCE, SVC_STEPS, TaskId,
    VOICE_LANGUAGES, VoiceConvertJob, VoiceDesignJob, VoiceImportJob,
};
use bevy_egui::egui;
use egui::{RichText, vec2};

use super::{MusicTool, shown};
use crate::fresh::What;
use crate::state::{FilePurpose, Studio, TaskState, TaskView};
use crate::theme::{self, ACCENT, TEXT, TEXT2, WARN, icon};

/// Sub-tab inside the Voice panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VoiceTab {
    #[default]
    Convert,
    Designer,
}

/// Where the target voice for Convert comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TargetPick {
    #[default]
    Saved,
    File,
    SongVocals,
}

/// Starter descriptions for the Voice Designer.
const DESIGN_PRESETS: [(&str, &str); 5] = [
    ("Warm alto", "Warm, slightly husky female alto singer, expressive and clear, gentle vibrato"),
    ("Rock tenor", "Gritty energetic male rock tenor, powerful chest voice, slight rasp"),
    ("Pop soprano", "Bright youthful female pop soprano, crisp diction, airy and melodic"),
    ("Deep baritone", "Rich resonant male baritone singer, smooth low register, calm and soulful"),
    ("Soft indie", "Intimate breathy indie singer, gentle falsetto edges, warm close-mic tone"),
];

#[derive(Debug, Clone, PartialEq)]
pub struct VoiceForm {
    pub tab: VoiceTab,

    // --- Convert (SoulX-Singer SVC) ---
    /// Optional external isolated vocals file (None: use the open song's separated vocals stem).
    pub external_vocals: Option<PathBuf>,
    /// When the open song's current version has outdated stems, allow using the older separated version's stems.
    pub use_outdated_stems: bool,
    pub target_pick: TargetPick,
    /// Selected saved voice id.
    pub selected_voice: Option<String>,
    /// One-off target voice audio file on disk.
    pub external_voice: Option<PathBuf>,
    /// Optional transcript/notes when using an external voice sample.
    pub external_voice_text: String,
    /// Selected song asset id when using another song's separated vocals stem as target voice.
    pub target_song_vocals: Option<String>,
    /// Mix converted vocals back with accompaniment stems (true) or save vocals only (false).
    pub mix_with_accompaniment: bool,
    /// Automatically match converted vocals loudness to the original vocals stem.
    pub match_vocal_level: bool,
    /// Vocal mix balance adjustment in dB (−12..+12).
    pub vocal_gain_db: f32,
    /// Manual semitone pitch shift (−24..+24).
    pub pitch_shift: i32,
    /// Match source median pitch to target reference when pitch_shift == 0.
    pub auto_pitch_shift: bool,
    pub svc_steps: u32,
    pub svc_guidance: f32,
    pub svc_seed_fixed: bool,
    pub svc_seed: u64,
    pub svc_advanced: bool,

    // --- Designer (Qwen3-TTS 1.7B VoiceDesign) ---
    pub design_name: String,
    pub design_instruct: String,
    pub design_text: String,
    pub design_language: String,
    pub design_seed_fixed: bool,
    pub design_seed: u64,
    pub design_temperature: f32,
    pub design_top_k: u32,
    pub design_top_p: f32,
    pub design_rep_penalty: f32,
    pub design_advanced: bool,
    /// Optional voice id to overwrite when regenerating a take.
    pub design_overwrite: Option<String>,

    // --- Import audio sample as a saved Voice ---
    pub import_file: Option<PathBuf>,
    pub import_name: String,
    pub import_text: String,
    pub import_notes: String,

    // --- Inline stage editing ---
    pub renaming_voice: Option<(String, String)>,
    pub editing_voice: Option<(String, String, String)>,
    /// Stage override for whether the stems list is expanded (`None`: expanded on Convert, compact on Designer).
    pub stems_expanded: Option<bool>,
}

impl Default for VoiceForm {
    fn default() -> Self {
        Self {
            tab: VoiceTab::Convert,
            external_vocals: None,
            use_outdated_stems: false,
            target_pick: TargetPick::Saved,
            selected_voice: None,
            external_voice: None,
            external_voice_text: String::new(),
            target_song_vocals: None,
            mix_with_accompaniment: true,
            match_vocal_level: true,
            vocal_gain_db: 0.0,
            pitch_shift: 0,
            auto_pitch_shift: false,
            svc_steps: SVC_STEPS,
            svc_guidance: SVC_GUIDANCE,
            svc_seed_fixed: false,
            svc_seed: 2026,
            svc_advanced: false,
            design_name: String::new(),
            design_instruct: String::new(),
            design_text: DEFAULT_SAMPLE_TEXT.into(),
            design_language: "auto".into(),
            design_seed_fixed: false,
            design_seed: 42,
            design_temperature: qwen3_tts::DEFAULT_TEMPERATURE,
            design_top_k: qwen3_tts::DEFAULT_TOP_K,
            design_top_p: qwen3_tts::DEFAULT_TOP_P,
            design_rep_penalty: qwen3_tts::DEFAULT_REPETITION_PENALTY,
            design_advanced: false,
            design_overwrite: None,
            import_file: None,
            import_name: String::new(),
            import_text: String::new(),
            import_notes: String::new(),
            renaming_voice: None,
            editing_voice: None,
            stems_expanded: None,
        }
    }
}

impl VoiceForm {
    pub fn start_over(&mut self, what: What) {
        let old = self.clone();
        let fresh = Self { tab: old.tab, ..Self::default() };
        *self = match what {
            What::All => fresh,
            What::Inputs => Self {
                external_vocals: None,
                external_voice: None,
                external_voice_text: String::new(),
                target_song_vocals: None,
                design_name: String::new(),
                design_instruct: String::new(),
                design_text: DEFAULT_SAMPLE_TEXT.into(),
                design_overwrite: None,
                import_file: None,
                import_name: String::new(),
                import_text: String::new(),
                import_notes: String::new(),
                renaming_voice: None,
                editing_voice: None,
                ..old
            },
            What::Settings => Self {
                external_vocals: old.external_vocals,
                target_pick: old.target_pick,
                selected_voice: old.selected_voice,
                external_voice: old.external_voice,
                external_voice_text: old.external_voice_text,
                target_song_vocals: old.target_song_vocals,
                design_name: old.design_name,
                design_instruct: old.design_instruct,
                design_text: old.design_text,
                design_overwrite: old.design_overwrite,
                import_file: old.import_file,
                import_name: old.import_name,
                import_text: old.import_text,
                import_notes: old.import_notes,
                renaming_voice: old.renaming_voice,
                editing_voice: old.editing_voice,
                ..fresh
            },
        };
    }
}

/// Metadata tracked for an in-flight voice task queued during this session.
#[derive(Debug, Clone)]
pub struct VoiceTask {
    pub task: TaskId,
    pub label: String,
    pub source_asset: Option<String>,
    pub detail: String,
}

pub(crate) fn svc_ready(studio: &Studio) -> bool {
    studio.ready(AUDIOCPP.id) && studio.ready(SOULX_SINGER_SVC.id)
}

pub(crate) fn design_ready(studio: &Studio) -> bool {
    studio.ready(AUDIOCPP.id) && studio.ready(QWEN3_TTS_VOICEDESIGN.id)
}

fn active_task(studio: &Studio, label: &str) -> Option<(TaskId, TaskView)> {
    studio
        .tasks
        .iter()
        .filter(|(_, t)| t.active() && t.label == label)
        .max_by_key(|(id, t)| (t.state == TaskState::Running, *id))
        .map(|(id, t)| (*id, t.clone()))
}

pub(super) fn any_active_voice_task(studio: &Studio) -> Option<(TaskId, TaskView)> {
    studio
        .tasks
        .iter()
        .filter(|(_, t)| t.active() && [DESIGNING_VOICE, IMPORTING_VOICE, CONVERTING_VOICE].contains(&t.label.as_str()))
        .max_by_key(|(id, t)| (t.state == TaskState::Running, *id))
        .map(|(id, t)| (*id, t.clone()))
}

/// Resolved separated vocals + accompaniment for the open song (or external vocals file).
struct VocalsSource {
    asset: Option<String>,
    name: String,
    version_index: Option<usize>,
    version_label: Option<String>,
    unit: Option<String>,
    vocals: Option<PathBuf>,
    accompaniment: Vec<(String, String, PathBuf)>,
    stems_status: Option<StemsStatus>,
    external: bool,
    seconds: f64,
}

fn resolve_vocals_source(studio: &mut Studio, ctx: &egui::Context) -> Option<VocalsSource> {
    if let Some(ext) = studio.music.voice.external_vocals.clone() {
        let name = ext.file_stem().map(|s| s.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_else(|| "vocals".into());
        let is_wav = ext.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("wav"));
        let seconds = if is_wav { studio.music.waves.ready(&ext, ctx).map_or(0.0, |w| w.seconds) } else { 0.0 };
        return Some(VocalsSource {
            asset: None,
            name,
            version_index: None,
            version_label: None,
            unit: None,
            vocals: Some(ext),
            accompaniment: Vec::new(),
            stems_status: None,
            external: true,
            seconds,
        });
    }
    let (a, file) = shown(studio)?;
    let (idx, path) = file?;
    let v_label = a.step(Step::Music).map(|r| format!("v{}", r.number(idx)));
    let stems_status = a.stems_status_for(idx);
    let use_outdated = studio.music.voice.use_outdated_stems;
    let chosen_unit = stems_status.as_ref().and_then(|st| match st {
        StemsStatus::Current { unit, .. } => Some(unit.clone()),
        StemsStatus::Outdated { from_unit, .. } if use_outdated => Some(from_unit.clone()),
        StemsStatus::Outdated { .. } => None,
    });
    let lib = studio.runner.library();
    let mut vocals = None;
    let mut accompaniment = Vec::new();
    if let Some(u) = &chosen_unit
        && let Some(vs) = a.stems.get(u)
    {
        for e in &vs.stems {
            let p = lib.abs(&a, &e.file);
            if !p.is_file() {
                continue;
            }
            if e.key == "vocals" {
                vocals = Some(p);
            } else {
                accompaniment.push((e.key.clone(), e.label.clone(), p));
            }
        }
    }
    let seconds = vocals
        .as_ref()
        .and_then(|v| studio.music.waves.ready(v, ctx).map(|w| w.seconds))
        .or_else(|| studio.music.waves.ready(&path, ctx).map(|w| w.seconds))
        .unwrap_or(0.0);
    Some(VocalsSource {
        asset: Some(a.id),
        name: a.name,
        version_index: Some(idx),
        version_label: v_label,
        unit: chosen_unit,
        vocals,
        accompaniment,
        stems_status,
        external: false,
        seconds,
    })
}

/// Songs in the gallery that currently have a separated vocals stem usable as a reference voice.
fn songs_with_vocals(studio: &Studio) -> Vec<(Asset, String, PathBuf)> {
    let lib = studio.runner.library();
    let mut out = Vec::new();
    for a in &studio.assets {
        let Some(st) = a.stems_status() else { continue };
        let Some(vs) = a.stems.get(st.unit()) else { continue };
        if let Some(v) = vs.stems.iter().find(|e| e.key == "vocals") {
            let p = lib.abs(a, &v.file);
            if p.is_file() {
                out.push((a.clone(), st.unit().to_string(), p));
            }
        }
    }
    out
}

struct TargetVoiceResolved {
    voice_id: Option<String>,
    name: String,
    path: PathBuf,
    text: String,
}

fn resolve_target_voice(studio: &Studio) -> Option<TargetVoiceResolved> {
    let f = &studio.music.voice;
    match f.target_pick {
        TargetPick::Saved => {
            let id = f.selected_voice.as_deref()?;
            let (prof, wav) = studio.music.voices.iter().find(|(v, _)| v.id == id)?;
            Some(TargetVoiceResolved {
                voice_id: Some(prof.id.clone()),
                name: prof.name.clone(),
                path: wav.clone(),
                text: prof.text.clone(),
            })
        }
        TargetPick::File => {
            let p = f.external_voice.clone()?;
            let name = p.file_stem().map(|s| s.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_else(|| "sample".into());
            Some(TargetVoiceResolved { voice_id: None, name, path: p, text: f.external_voice_text.clone() })
        }
        TargetPick::SongVocals => {
            let aid = f.target_song_vocals.as_deref()?;
            let (a, _, p) = songs_with_vocals(studio).into_iter().find(|(a, _, _)| a.id == aid)?;
            Some(TargetVoiceResolved { voice_id: None, name: format!("{} (vocals)", a.name), path: p, text: String::new() })
        }
    }
}

fn random_seed() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(2026, |d| (d.as_nanos() as u64) & 0xFFFF_FFFF)
}

fn build_convert_job(form: &VoiceForm, src: &VocalsSource, target: &TargetVoiceResolved, seed: u64) -> Option<VoiceConvertJob> {
    let vocals = src.vocals.clone()?;
    Some(VoiceConvertJob {
        source_asset: src.asset.clone(),
        source_name: src.name.clone(),
        source_version_index: src.version_index,
        source_unit: src.unit.clone(),
        vocals,
        accompaniment: src.accompaniment.clone(),
        voice_id: target.voice_id.clone(),
        voice_name: target.name.clone(),
        voice_ref: target.path.clone(),
        voice_text: target.text.clone(),
        mix_with_accompaniment: form.mix_with_accompaniment && !src.accompaniment.is_empty(),
        match_vocal_level: form.match_vocal_level,
        vocal_gain_db: form.vocal_gain_db,
        steps: form.svc_steps.max(1),
        guidance: form.svc_guidance,
        pitch_shift: form.pitch_shift.clamp(soulx_singer::MIN_PITCH_SHIFT, soulx_singer::MAX_PITCH_SHIFT),
        auto_pitch_shift: form.auto_pitch_shift,
        seed,
        seconds: src.seconds,
    })
}

fn build_design_job(form: &VoiceForm, seed: u64) -> VoiceDesignJob {
    VoiceDesignJob {
        name: form.design_name.clone(),
        instruct: form.design_instruct.clone(),
        text: form.design_text.clone(),
        language: form.design_language.clone(),
        seed,
        temperature: form.design_temperature,
        top_k: form.design_top_k,
        top_p: form.design_top_p,
        repetition_penalty: form.design_rep_penalty,
        overwrite_id: form.design_overwrite.clone(),
    }
}

/// Open the Voice tool on Convert for the current song.
pub(crate) fn open_convert(studio: &mut Studio) {
    studio.music.voice.external_vocals = None;
    studio.music.voice.tab = VoiceTab::Convert;
    studio.music.tool = MusicTool::Voice;
}

/// Capture a separated vocals stem as a reusable Voice right away.
pub(crate) fn capture_vocals_stem(studio: &mut Studio, asset: &Asset, unit: &str, vocals_wav: &Path) {
    let job = VoiceImportJob {
        name: format!("{} vocals", asset.name.trim()),
        source: vocals_wav.to_path_buf(),
        text: String::new(),
        notes: format!("Captured from {} ({unit} vocals stem)", asset.name.trim()),
        from_asset: Some(asset.id.clone()),
        from_unit: Some(unit.to_string()),
        max_seconds: Some(soulx_singer::MAX_REF_SECONDS),
    };
    match studio.runner.import_voice(job) {
        Ok(id) => {
            studio.music.voice_tasks.push(VoiceTask {
                task: id,
                label: IMPORTING_VOICE.into(),
                source_asset: Some(asset.id.clone()),
                detail: asset.name.clone(),
            });
            studio.toast(format!("Saving “{} vocals” to Voices…", asset.name.trim()), false);
        }
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}

/// Left panel for Music › Voice.
pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    // Auto-select the first saved voice when none is picked yet.
    if studio.music.voice.selected_voice.is_none()
        && let Some((first, _)) = studio.music.voices.first()
    {
        studio.music.voice.selected_voice = Some(first.id.clone());
    }
    let ctx = ctx.clone();
    theme::workspace_panel(
        ui,
        studio,
        icon::MICROPHONE,
        "Voice",
        "Convert a separated song's vocals to another singer with SoulX-Singer SVC, or design and save reusable custom voices with Qwen3-TTS 1.7B VoiceDesign.",
        |ui, s| panel_body(ui, s, &ctx),
        |ui, s| panel_footer(ui, s, &ctx),
    );
}

fn panel_body(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    theme::tabs(ui, &mut studio.music.voice.tab, &[(VoiceTab::Convert, "Convert song"), (VoiceTab::Designer, "Voice designer")]);
    ui.add_space(6.0);
    match studio.music.voice.tab {
        VoiceTab::Convert => convert_form(ui, studio, ctx),
        VoiceTab::Designer => designer_form(ui, studio),
    }
}

fn convert_form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    if !svc_ready(studio) {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            let what = if !studio.ready(AUDIOCPP.id) {
                "audio.cpp is missing from this copy of artlab"
            } else {
                "SoulX-Singer SVC isn't installed"
            };
            ui.label(RichText::new(format!("{}  {what}", icon::WARNING)).color(*WARN));
            ui.label(theme::weak(
                "Voice conversion needs SoulX-Singer SVC (~1.6 GB, Apache-2.0): download it in Setup › Music, or place \
                 soulx-singer-svc-q8_0.gguf in your model folders.",
            ));
            if theme::link(ui, icon::GEAR_SIX, "Open Setup", true).clicked() {
                crate::ui::open_setup(studio);
            }
        });
        ui.add_space(6.0);
    }

    // 1. Source song & vocals stem
    let src = resolve_vocals_source(studio, ctx);
    theme::section(ui, "Source vocals");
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
                    if let Some(v) = &s.version_label {
                        ui.label(theme::weak(v));
                    }
                });
                if s.external {
                    let fname = s.vocals.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    ui.label(theme::weak(format!("Isolated vocals file · {fname}")));
                } else if s.vocals.is_some() {
                    let acc_n = s.accompaniment.len();
                    let note = if acc_n > 0 {
                        format!("Vocals stem ready · {acc_n} accompaniment stem{}", if acc_n == 1 { "" } else { "s" })
                    } else {
                        "Vocals stem ready (no accompaniment stems)".into()
                    };
                    ui.label(RichText::new(format!("{}  {note}", icon::CHECK)).size(11.5).color(*ACCENT));
                } else if let Some(StemsStatus::Outdated { from_number, current_number, .. }) = &s.stems_status {
                    ui.label(
                        RichText::new(format!("{}  Stems are from v{from_number}, song is on v{current_number}", icon::WARNING))
                            .size(11.5)
                            .color(*WARN),
                    );
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = vec2(6.0, 4.0);
                        if theme::chip(ui, &format!("Use v{from_number} stems"), false).clicked() {
                            studio.music.voice.use_outdated_stems = true;
                        }
                        if theme::chip(ui, &format!("Separate v{current_number}"), false).clicked() {
                            studio.music.separate.external = None;
                            studio.music.separate.show_source = false;
                            studio.music.tool = MusicTool::Separate;
                        }
                    });
                } else {
                    ui.label(
                        RichText::new(format!("{}  This song has no separated vocals stem yet", icon::WARNING)).size(11.5).color(*WARN),
                    );
                    ui.label(theme::weak("Separate the song first (at least the vocals stem) so SoulX-Singer can convert it cleanly."));
                    ui.add_space(4.0);
                    if theme::link(ui, icon::ARROWS_SPLIT, "Open Separate for this song", true).clicked() {
                        studio.music.separate.external = None;
                        studio.music.separate.show_source = false;
                        studio.music.tool = MusicTool::Separate;
                    }
                }
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if theme::link(ui, icon::FOLDER_OPEN, "Pick vocals file…", true).clicked() {
                        crate::ui::pick_file(studio, FilePurpose::ConvertVocals);
                    }
                    if s.external && theme::link(ui, icon::X, "Use open song", true).clicked() {
                        studio.music.voice.external_vocals = None;
                    }
                });
            }
            None => {
                ui.label(theme::weak("Open a separated song in the Gallery, or choose an isolated vocals WAV on disk."));
                ui.add_space(4.0);
                if theme::link(ui, icon::FOLDER_OPEN, "Pick vocals file…", true).clicked() {
                    crate::ui::pick_file(studio, FilePurpose::ConvertVocals);
                }
            }
        }
    });
    ui.add_space(8.0);

    // 2. Target voice selection
    theme::section(ui, "Target voice");
    theme::tabs(
        ui,
        &mut studio.music.voice.target_pick,
        &[(TargetPick::Saved, "Saved"), (TargetPick::File, "Audio file"), (TargetPick::SongVocals, "Song vocals")],
    );
    let pick = studio.music.voice.target_pick;
    ui.add_space(4.0);

    theme::card().show(ui, |ui| {
        ui.set_width(ui.available_width());
        match pick {
            TargetPick::Saved => {
                let voices: Vec<(VoiceProfile, PathBuf)> = studio.music.voices.clone();
                if voices.is_empty() {
                    ui.label(theme::weak("No saved voices yet. Design a custom voice or import an audio sample."));
                    ui.add_space(4.0);
                    if theme::link(ui, icon::PLUS, "Open Voice designer", true).clicked() {
                        studio.music.voice.tab = VoiceTab::Designer;
                    }
                } else {
                    let current = studio
                        .music
                        .voice
                        .selected_voice
                        .as_deref()
                        .and_then(|id| voices.iter().find(|(v, _)| v.id == id))
                        .or_else(|| voices.first());
                    let cur_label = current
                        .map(|(v, _)| format!("{} ({:.1} s)", crate::ui::truncate(&v.name, 22), v.seconds))
                        .unwrap_or_else(|| "Choose a voice".into());
                    egui::ComboBox::from_id_salt("svc-saved-voice").width(ui.available_width()).selected_text(cur_label).show_ui(
                        ui,
                        |ui| {
                            for (v, _) in &voices {
                                let selected = studio.music.voice.selected_voice.as_deref() == Some(v.id.as_str());
                                let tag = if v.is_designed() { "Designed" } else { "Sample" };
                                let label = format!("{} · {tag} · {:.1} s", v.name, v.seconds);
                                if ui.selectable_label(selected, label).clicked() {
                                    studio.music.voice.selected_voice = Some(v.id.clone());
                                }
                            }
                        },
                    );
                    if let Some((v, wav)) = current {
                        ui.add_space(4.0);
                        ui.label(theme::weak(crate::ui::truncate(&v.summary(), 80)));
                        ui.horizontal(|ui| {
                            let playing = studio.music.player.state().playing && studio.music.player.has(wav);
                            let g = if playing { icon::PAUSE } else { icon::PLAY };
                            let lbl = if playing { "Pause sample" } else { "Preview voice" };
                            if theme::link(ui, g, lbl, true).clicked() {
                                studio.music.player.toggle(wav);
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if theme::link(ui, icon::PLUS, "New voice", true).clicked() {
                                    studio.music.voice.tab = VoiceTab::Designer;
                                }
                            });
                        });
                    }
                }
            }
            TargetPick::File => {
                if let Some(p) = studio.music.voice.external_voice.clone() {
                    let fname = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(icon::FILE).color(*ACCENT));
                        ui.add(
                            egui::Label::new(RichText::new(crate::ui::truncate(&fname, 28)).font(theme::semibold(12.5)).color(*TEXT))
                                .truncate(),
                        );
                    });
                    ui.add_space(4.0);
                    ui.label(theme::weak("Transcript / notes (optional; SoulX-Singer SVC uses audio directly):"));
                    theme::text_box(ui, &mut studio.music.voice.external_voice_text, "Optional transcript or voice notes…", 2);
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if theme::link(ui, icon::FOLDER_OPEN, "Change file…", true).clicked() {
                            crate::ui::pick_file(studio, FilePurpose::ConvertVoiceRef);
                        }
                        if theme::link(ui, icon::FLOPPY_DISK, "Save to Voices", true).clicked() {
                            let name = p
                                .file_stem()
                                .map(|s| s.to_string_lossy().replace(['_', '-'], " "))
                                .unwrap_or_else(|| "Voice sample".into());
                            let job = VoiceImportJob {
                                name: name.clone(),
                                source: p.clone(),
                                text: studio.music.voice.external_voice_text.clone(),
                                notes: String::new(),
                                from_asset: None,
                                from_unit: None,
                                max_seconds: Some(soulx_singer::MAX_REF_SECONDS),
                            };
                            match studio.runner.import_voice(job) {
                                Ok(id) => {
                                    studio.music.voice_tasks.push(VoiceTask {
                                        task: id,
                                        label: IMPORTING_VOICE.into(),
                                        source_asset: None,
                                        detail: name,
                                    });
                                    studio.toast("Saving sample to Voices…", false);
                                }
                                Err(e) => studio.toast(format!("{e:#}"), true),
                            }
                        }
                    });
                } else {
                    ui.label(theme::weak("Choose any clean 5–25 s speech or singing sample (WAV, FLAC, MP3, OGG, M4A…)."));
                    ui.add_space(4.0);
                    if theme::link(ui, icon::FOLDER_OPEN, "Choose voice sample…", true).clicked() {
                        crate::ui::pick_file(studio, FilePurpose::ConvertVoiceRef);
                    }
                }
            }
            TargetPick::SongVocals => {
                let candidates = songs_with_vocals(studio);
                if candidates.is_empty() {
                    ui.label(theme::weak("No songs in the Gallery have separated vocals yet. Separate a song first."));
                } else {
                    if studio.music.voice.target_song_vocals.is_none()
                        || !candidates.iter().any(|(a, _, _)| Some(a.id.as_str()) == studio.music.voice.target_song_vocals.as_deref())
                    {
                        studio.music.voice.target_song_vocals = Some(candidates[0].0.id.clone());
                    }
                    let current = candidates
                        .iter()
                        .find(|(a, _, _)| Some(a.id.as_str()) == studio.music.voice.target_song_vocals.as_deref())
                        .cloned();
                    let label = current.as_ref().map(|(a, _, _)| crate::ui::truncate(&a.name, 26)).unwrap_or_else(|| "Choose song".into());
                    egui::ComboBox::from_id_salt("svc-song-vocals").width(ui.available_width()).selected_text(label).show_ui(ui, |ui| {
                        for (a, unit, _) in &candidates {
                            let selected = studio.music.voice.target_song_vocals.as_deref() == Some(a.id.as_str());
                            if ui.selectable_label(selected, format!("{} ({unit})", a.name)).clicked() {
                                studio.music.voice.target_song_vocals = Some(a.id.clone());
                            }
                        }
                    });
                    if let Some((a, unit, wav)) = current {
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            let playing = studio.music.player.state().playing && studio.music.player.has(&wav);
                            if theme::link(
                                ui,
                                if playing { icon::PAUSE } else { icon::PLAY },
                                if playing { "Pause" } else { "Preview" },
                                true,
                            )
                            .clicked()
                            {
                                studio.music.player.toggle(&wav);
                            }
                            if theme::link(ui, icon::FLOPPY_DISK, "Save to Voices", true).clicked() {
                                capture_vocals_stem(studio, &a, &unit, &wav);
                            }
                        });
                    }
                }
            }
        }
    });
    ui.add_space(8.0);

    // 3. Mix & Output
    let has_acc = src.as_ref().is_some_and(|s| !s.accompaniment.is_empty());
    theme::section(ui, "Output & mix");
    if has_acc {
        theme::toggle_row(
            ui,
            &mut studio.music.voice.mix_with_accompaniment,
            "Mix with accompaniment",
            "Saves a full new song version with converted vocals + original accompaniment, and attaches its stems. Off: converted vocals only.",
            true,
        );
        ui.add_space(4.0);
    } else {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(theme::weak("No accompaniment stems on this source — output will save converted vocals only."));
        });
        ui.add_space(4.0);
    }
    theme::toggle_row(
        ui,
        &mut studio.music.voice.match_vocal_level,
        "Match original vocal loudness",
        "Levels converted vocals to match the original vocals stem before applying Vocal level.",
        true,
    );
    ui.add_space(4.0);
    theme::card().show(ui, |ui| {
        ui.set_width(ui.available_width());
        let db = studio.music.voice.vocal_gain_db;
        let db_text = if db.abs() < 0.05 { "0.0 dB".into() } else { format!("{db:+.1} dB") };
        theme::slider_row(ui, "Vocal level", &db_text, &mut studio.music.voice.vocal_gain_db, -12.0..=12.0);
    });
    ui.add_space(8.0);

    // 4. Pitch & Quality
    theme::section(ui, "Pitch");
    theme::card().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 4.0);
            for (st, lbl, tip) in [
                (-12, "−12 oct", "One octave down (stays in key with accompaniment)"),
                (0, "0 (same key)", "Original pitch (stays in key with accompaniment)"),
                (12, "+12 oct", "One octave up (stays in key with accompaniment)"),
            ] {
                if theme::chip(ui, lbl, studio.music.voice.pitch_shift == st).on_hover_text(tip).clicked() {
                    studio.music.voice.pitch_shift = st;
                    studio.music.voice.auto_pitch_shift = false;
                }
            }
        });
        ui.add_space(6.0);
        let mut p = studio.music.voice.pitch_shift as f32;
        let pt = if studio.music.voice.pitch_shift == 0 { "0 st".into() } else { format!("{:+} st", studio.music.voice.pitch_shift) };
        theme::slider_row(ui, "Semitone shift", &pt, &mut p, -24.0..=24.0);
        studio.music.voice.pitch_shift = p.round() as i32;
    });
    if studio.music.voice.pitch_shift == 0 {
        ui.add_space(4.0);
        theme::toggle_row(
            ui,
            &mut studio.music.voice.auto_pitch_shift,
            "Auto pitch shift",
            "Shifts vocals to match the target voice's median pitch. Note: non-octave shifts will change key relative to the accompaniment.",
            true,
        );
    }
    ui.add_space(6.0);

    if theme::fold(ui, "svc-advanced", "Advanced", false) {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            let mut st = studio.music.voice.svc_steps as f32;
            theme::slider_row(ui, "Denoising steps", &format!("{}", studio.music.voice.svc_steps), &mut st, 8.0..=64.0);
            studio.music.voice.svc_steps = st.round() as u32;
            let g_txt = format!("{:.1}", studio.music.voice.svc_guidance);
            theme::slider_row(ui, "Guidance scale", &g_txt, &mut studio.music.voice.svc_guidance, 0.0..=8.0);
        });
        ui.add_space(4.0);
        theme::toggle_row(ui, &mut studio.music.voice.svc_seed_fixed, "Fixed seed", "Keep the same random seed between tries.", true);
        if studio.music.voice.svc_seed_fixed {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(theme::dim("Seed"));
                ui.add(egui::DragValue::new(&mut studio.music.voice.svc_seed));
            });
        }
    }
}

fn designer_form(ui: &mut egui::Ui, studio: &mut Studio) {
    if !design_ready(studio) {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            let what = if !studio.ready(AUDIOCPP.id) {
                "audio.cpp is missing from this copy of artlab"
            } else {
                "Qwen3-TTS 1.7B VoiceDesign isn't installed"
            };
            ui.label(RichText::new(format!("{}  {what}", icon::WARNING)).color(*WARN));
            ui.label(theme::weak(
                "Voice designer needs Qwen3-TTS 1.7B VoiceDesign (~2.8 GB, Apache-2.0): download it in Setup › Music, or place \
                 qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf in your model folders.",
            ));
            if theme::link(ui, icon::GEAR_SIX, "Open Setup", true).clicked() {
                crate::ui::open_setup(studio);
            }
        });
        ui.add_space(6.0);
    }

    theme::section(ui, "Design a custom voice");
    theme::card().show(ui, |ui| {
        ui.set_width(ui.available_width());
        if let Some(oid) = studio.music.voice.design_overwrite.clone() {
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("{}  Regenerating existing voice", icon::ARROWS_CLOCKWISE)).size(11.5).color(*ACCENT));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if theme::link(ui, icon::X, "Save as new instead", true).clicked() {
                        studio.music.voice.design_overwrite = None;
                    }
                });
            });
            let _ = oid;
            ui.add_space(4.0);
        }
        ui.label(theme::dim("Voice name (optional)"));
        theme::text_line(ui, &mut studio.music.voice.design_name, "e.g. Velvet Alto");
        ui.add_space(6.0);

        ui.label(theme::dim("Voice description"));
        theme::text_box(ui, &mut studio.music.voice.design_instruct, "Describe timbre, pitch, age, gender, texture, and energy…", 3);
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
            for (label, prompt) in DESIGN_PRESETS {
                if theme::chip(ui, label, studio.music.voice.design_instruct == prompt).clicked() {
                    studio.music.voice.design_instruct = prompt.to_string();
                    if studio.music.voice.design_name.trim().is_empty() {
                        studio.music.voice.design_name = label.to_string();
                    }
                }
            }
        });
        ui.add_space(6.0);

        ui.label(theme::dim("Sample phrase (spoken to generate the reference clip)"));
        theme::text_box(ui, &mut studio.music.voice.design_text, DEFAULT_SAMPLE_TEXT, 3);
        ui.add_space(6.0);

        ui.horizontal(|ui| {
            ui.label(theme::dim("Language"));
            let cur_lang = if studio.music.voice.design_language == "auto" {
                "Auto".to_string()
            } else {
                qwen3_tts::language_name(&studio.music.voice.design_language).to_string()
            };
            egui::ComboBox::from_id_salt("vdes-lang").selected_text(cur_lang).show_ui(ui, |ui| {
                if ui.selectable_label(studio.music.voice.design_language == "auto", "Auto").clicked() {
                    studio.music.voice.design_language = "auto".into();
                }
                for (code, name) in VOICE_LANGUAGES {
                    if ui.selectable_label(studio.music.voice.design_language == code, name).clicked() {
                        studio.music.voice.design_language = code.into();
                    }
                }
            });
        });
    });
    ui.add_space(6.0);

    if theme::fold(ui, "vdes-advanced", "Advanced", false) {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            let t_txt = format!("{:.2}", studio.music.voice.design_temperature);
            theme::slider_row(ui, "Temperature", &t_txt, &mut studio.music.voice.design_temperature, 0.2..=1.5);
            let mut tk = studio.music.voice.design_top_k as f32;
            theme::slider_row(ui, "Top-K", &format!("{}", studio.music.voice.design_top_k), &mut tk, 0.0..=100.0);
            studio.music.voice.design_top_k = tk.round() as u32;
            let tp_txt = format!("{:.2}", studio.music.voice.design_top_p);
            theme::slider_row(ui, "Top-P", &tp_txt, &mut studio.music.voice.design_top_p, 0.5..=1.0);
        });
        ui.add_space(4.0);
        theme::toggle_row(ui, &mut studio.music.voice.design_seed_fixed, "Fixed seed", "Keep the same seed to reproduce a take.", true);
        if studio.music.voice.design_seed_fixed {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(theme::dim("Seed"));
                ui.add(egui::DragValue::new(&mut studio.music.voice.design_seed));
            });
        }
    }
    ui.add_space(10.0);

    // Import existing audio sample into Voices
    theme::section(ui, "Import existing audio sample");
    theme::card().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(theme::weak(
            "Bring in any clean 5–25 s speech or singing sample (+ optional transcript/notes) to reuse in Voice conversion.",
        ));
        ui.add_space(4.0);
        if let Some(p) = studio.music.voice.import_file.clone() {
            let fname = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            ui.horizontal(|ui| {
                ui.label(RichText::new(icon::FILE).color(*ACCENT));
                ui.add(
                    egui::Label::new(RichText::new(crate::ui::truncate(&fname, 24)).font(theme::semibold(12.5)).color(*TEXT)).truncate(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if theme::link(ui, icon::X, "", true).on_hover_text("Clear chosen file").clicked() {
                        studio.music.voice.import_file = None;
                    }
                });
            });
            ui.add_space(4.0);
            ui.label(theme::dim("Voice name"));
            theme::text_line(ui, &mut studio.music.voice.import_name, "e.g. Studio Vocalist");
            ui.add_space(4.0);
            ui.label(theme::dim("Transcript / sample text (optional)"));
            theme::text_box(ui, &mut studio.music.voice.import_text, "Optional transcript of the sample…", 2);
            ui.add_space(4.0);
            ui.label(theme::dim("Notes (optional)"));
            theme::text_line(ui, &mut studio.music.voice.import_notes, "e.g. Female mezzo, clean dry mic");
            ui.add_space(6.0);
            if theme::accent_button(ui, icon::FLOPPY_DISK, "Save sample as Voice", true).clicked() {
                let job = VoiceImportJob {
                    name: studio.music.voice.import_name.clone(),
                    source: p,
                    text: studio.music.voice.import_text.clone(),
                    notes: studio.music.voice.import_notes.clone(),
                    from_asset: None,
                    from_unit: None,
                    max_seconds: Some(soulx_singer::MAX_REF_SECONDS),
                };
                match studio.runner.import_voice(job) {
                    Ok(id) => {
                        studio.music.voice_tasks.push(VoiceTask {
                            task: id,
                            label: IMPORTING_VOICE.into(),
                            source_asset: None,
                            detail: studio.music.voice.import_name.clone(),
                        });
                        studio.music.voice.import_file = None;
                        studio.music.voice.import_name.clear();
                        studio.music.voice.import_text.clear();
                        studio.music.voice.import_notes.clear();
                        studio.toast("Importing voice sample…", false);
                    }
                    Err(e) => studio.toast(format!("{e:#}"), true),
                }
            }
        } else {
            ui.horizontal(|ui| {
                if theme::link(ui, icon::UPLOAD_SIMPLE, "Choose audio file…", true).clicked() {
                    crate::ui::pick_file(studio, FilePurpose::VoiceSample);
                }
            });
            // Quick capture button if the open song has a separated vocals stem.
            if let Some((a, Some((idx, _)))) = shown(studio)
                && let Some(st) = a.stems_status_for(idx)
                && let Some(vs) = a.stems.get(st.unit())
                && let Some(v) = vs.stems.iter().find(|e| e.key == "vocals")
            {
                let vpath = studio.runner.library().abs(&a, &v.file);
                if vpath.is_file() {
                    ui.add_space(4.0);
                    if theme::link(ui, icon::MUSIC_NOTE, &format!("Capture vocals from “{}”", crate::ui::truncate(&a.name, 20)), true)
                        .clicked()
                    {
                        capture_vocals_stem(studio, &a, st.unit(), &vpath);
                    }
                }
            }
        }
    });
}

fn panel_footer(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    match studio.music.voice.tab {
        VoiceTab::Convert => {
            if let Some((tid, tv)) = active_task(studio, CONVERTING_VOICE) {
                let phase = tv.progress.as_ref().map(|p| p.phase.as_str()).unwrap_or("Converting voice…");
                ui.label(RichText::new(phase).size(12.0).color(*TEXT2));
                if let Some(frac) = tv.progress.as_ref().and_then(|p| p.fraction) {
                    ui.add(egui::ProgressBar::new(frac).desired_height(6.0));
                }
                ui.add_space(4.0);
                if ui.button(format!("{}  Cancel conversion", icon::X)).clicked() {
                    studio.runner.cancel(tid);
                }
                return;
            }
            let src = resolve_vocals_source(studio, ctx);
            let target = resolve_target_voice(studio);
            let can = svc_ready(studio) && src.as_ref().is_some_and(|s| s.vocals.is_some()) && target.is_some();
            let reason = if !svc_ready(studio) {
                "Install SoulX-Singer SVC in Setup › Music first."
            } else if src.as_ref().is_none_or(|s| s.vocals.is_none()) {
                "Separate the song first (vocals stem required) or pick an isolated vocals file."
            } else if target.is_none() {
                "Pick a saved voice, an audio sample, or a song's vocals stem."
            } else {
                ""
            };
            let seed = if studio.music.voice.svc_seed_fixed { studio.music.voice.svc_seed } else { random_seed() };
            let job = src.as_ref().zip(target.as_ref()).and_then(|(s, t)| build_convert_job(&studio.music.voice, s, t, seed));
            let est = job.as_ref().map(|j| studio.runner.estimate_voice_convert(j));
            let lbl = if job.as_ref().is_some_and(|j| j.mix_with_accompaniment) { "Convert voice & mix song" } else { "Convert vocals" };
            let btn = match est {
                Some(e) => crate::ui::run_button(ui, lbl, e, can),
                None => theme::run_button(ui, lbl, "", can),
            };
            let clicked = if reason.is_empty() { btn.clicked() } else { btn.on_disabled_hover_text(reason).clicked() };
            if clicked && let Some(job) = job {
                let detail = format!("{} -> {}", job.source_name, job.voice_name);
                let src_asset = job.source_asset.clone();
                match studio.runner.convert_voice(job) {
                    Ok(id) => {
                        studio.music.voice_tasks.push(VoiceTask {
                            task: id,
                            label: CONVERTING_VOICE.into(),
                            source_asset: src_asset,
                            detail,
                        });
                        studio.toast("Queued voice conversion…", false);
                    }
                    Err(e) => studio.toast(format!("{e:#}"), true),
                }
            }
        }
        VoiceTab::Designer => {
            if let Some((tid, tv)) = active_task(studio, DESIGNING_VOICE) {
                let phase = tv.progress.as_ref().map(|p| p.phase.as_str()).unwrap_or("Designing voice…");
                ui.label(RichText::new(phase).size(12.0).color(*TEXT2));
                if let Some(frac) = tv.progress.as_ref().and_then(|p| p.fraction) {
                    ui.add(egui::ProgressBar::new(frac).desired_height(6.0));
                }
                ui.add_space(4.0);
                if ui.button(format!("{}  Cancel voice design", icon::X)).clicked() {
                    studio.runner.cancel(tid);
                }
                return;
            }
            let can = design_ready(studio) && !studio.music.voice.design_instruct.trim().is_empty();
            let reason = if !design_ready(studio) {
                "Install Qwen3-TTS 1.7B VoiceDesign in Setup › Music first."
            } else if studio.music.voice.design_instruct.trim().is_empty() {
                "Write a voice description first (or click a starter preset)."
            } else {
                ""
            };
            let seed = if studio.music.voice.design_seed_fixed { studio.music.voice.design_seed } else { random_seed() };
            let job = build_design_job(&studio.music.voice, seed);
            let est = studio.runner.estimate_voice_design(&job);
            let lbl = if studio.music.voice.design_overwrite.is_some() { "Regenerate voice" } else { "Design voice" };
            let btn = crate::ui::run_button(ui, lbl, est, can);
            let clicked = if reason.is_empty() { btn.clicked() } else { btn.on_disabled_hover_text(reason).clicked() };
            if clicked {
                let detail = if job.name.trim().is_empty() { job.instruct.clone() } else { job.name.clone() };
                match studio.runner.design_voice(job) {
                    Ok(id) => {
                        studio.music.voice_tasks.push(VoiceTask { task: id, label: DESIGNING_VOICE.into(), source_asset: None, detail });
                        studio.toast("Queued voice design…", false);
                    }
                    Err(e) => studio.toast(format!("{e:#}"), true),
                }
            }
        }
    }
}

/// Spacebar on the Voice stage: play/pause the currently loaded file, else the open song / external vocals, else the selected voice.
pub(super) fn space(studio: &mut Studio) {
    if let Some(f) = studio.music.player.state().file {
        studio.music.player.toggle(&f);
        return;
    }
    if let Some(ext) = studio.music.voice.external_vocals.clone() {
        if ext.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("wav")) {
            studio.music.player.toggle(&ext);
        }
        return;
    }
    if let Some((_, Some((_, song_path)))) = shown(studio) {
        studio.music.player.toggle(&song_path);
        return;
    }
    if let Some(id) = studio.music.voice.selected_voice.as_deref()
        && let Some((_, wav)) = studio.music.voices.iter().find(|(v, _)| v.id == id)
    {
        studio.music.player.toggle(wav);
    }
}

/// Handle file-dialog picks for Voice tool.
pub(crate) fn files_picked(studio: &mut Studio, purpose: &FilePurpose, files: Vec<PathBuf>) {
    let Some(first) = files.into_iter().next() else { return };
    match purpose {
        FilePurpose::VoiceSample => {
            let name = first.file_stem().map(|s| s.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_default();
            studio.music.voice.import_file = Some(first);
            if studio.music.voice.import_name.trim().is_empty() {
                studio.music.voice.import_name = name;
            }
            studio.music.voice.tab = VoiceTab::Designer;
        }
        FilePurpose::ConvertVocals => {
            studio.music.voice.external_vocals = Some(first);
            studio.music.voice.tab = VoiceTab::Convert;
        }
        FilePurpose::ConvertVoiceRef => {
            studio.music.voice.external_voice = Some(first);
            studio.music.voice.target_pick = TargetPick::File;
            studio.music.voice.tab = VoiceTab::Convert;
        }
        _ => {}
    }
}

/// Handle runner events for voice tasks. Returns `true` when a late event from a hidden-cleared task should stay quiet.
pub(crate) fn event(studio: &mut Studio, e: &Event) -> bool {
    if ![DESIGNING_VOICE, IMPORTING_VOICE, CONVERTING_VOICE].contains(&e.label.as_str()) {
        return false;
    }
    let tracked = studio.music.voice_tasks.iter().position(|t| t.task == e.task);
    match &e.kind {
        EventKind::VoiceMade(id) => {
            studio.refresh_assets();
            studio.music.voice.selected_voice = Some(id.clone());
            studio.music.voice.target_pick = TargetPick::Saved;
            studio.music.voice.design_overwrite = None;
            if let Some((_, wav)) = studio.music.voices.iter().find(|(v, _)| v.id == *id) {
                studio.music.waves.forget(wav);
            }
            if let Some(i) = tracked {
                let t = &studio.music.voice_tasks[i];
                studio.toast(format!("Saved voice “{}”", t.detail), false);
            }
            false
        }
        EventKind::StepDone(Step::Music) if e.label == CONVERTING_VOICE => {
            if let Some(aid) = &e.asset {
                super::show_music(studio, aid, None);
            }
            false
        }
        EventKind::Finished => {
            if let Some(i) = tracked {
                let t = studio.music.voice_tasks.remove(i);
                if t.label == CONVERTING_VOICE {
                    studio.toast(format!("Converted voice: {}", t.detail), false);
                }
            }
            false
        }
        EventKind::Failed(_) | EventKind::Cancelled => {
            if let Some(i) = tracked {
                studio.music.voice_tasks.remove(i);
                false
            } else {
                true
            }
        }
        _ => false,
    }
}
