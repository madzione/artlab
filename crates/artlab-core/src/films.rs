//! Films of the Video studio (docs/video-studio.md#films): longer, cohesive multi-shot films with shared look,
//! pinned `@references` (cast, places, voices), start/end frame chaining, multi-track video & audio control, and
//! final video rendering. A film is an ordinary asset (`Want::Film`): its rendered cuts are `Step::Video` versions,
//! its name is the title, and [`FilmInfo`] in its `asset.json` holds the look, cast, tracks and clips. Shot clips
//! are video assets of their own and may be shared across films; planned shots live inside the film until generated.

use std::path::PathBuf;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::plan::{Have, Step, Want};
use crate::{Asset, AssetId, Library};

/// How a story shot is generated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShotGenMode {
    /// Words + the film's shared look.
    #[default]
    Text,
    /// Anchored to a Start frame and/or End frame (previous shot's last frame, next shot's first frame, or a still).
    Frames,
    /// Using the film's pinned `@references` (cast, places, voices) and optionally `@prev_shot`.
    References,
    /// Seamless single-take continuation from the previous shot's final frame.
    Continue,
}

impl ShotGenMode {
    pub const ALL: [ShotGenMode; 4] = [Self::Text, Self::Frames, Self::References, Self::Continue];

    pub fn label(self) -> &'static str {
        match self {
            Self::Text => "Text only",
            Self::Frames => "Start / End frame",
            Self::References => "With @references",
            Self::Continue => "Continue shot",
        }
    }

    pub fn short(self) -> &'static str {
        match self {
            Self::Text => "Text",
            Self::Frames => "Start/End",
            Self::References => "Refs @",
            Self::Continue => "Continue",
        }
    }

    pub fn sub(self) -> &'static str {
        match self {
            Self::Text => "Words + film's shared look",
            Self::Frames => "Anchor to prev shot or still",
            Self::References => "Same @cast, place & voice",
            Self::Continue => "Seamless continuation",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Frames => "frames",
            Self::References => "refs",
            Self::Continue => "continue",
        }
    }

    pub fn from_key(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.key().eq_ignore_ascii_case(s.trim()))
    }
}

/// Where a shot's Start or End anchor frame comes from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum FrameSource {
    /// The exact last frame of the previous story shot on `V1`.
    PrevLast,
    /// The opening frame of the next story shot on `V1`.
    NextFirst,
    /// A picture or frame file (from the Gallery or disk) with a human-readable label.
    File { path: PathBuf, label: String },
}

/// Kind of pinned film reference (`@tag`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilmRefKind {
    #[default]
    Picture,
    Video,
    Audio,
}

/// A cast member, location or voice pinned to the film so every shot can mention `@tag`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilmRef {
    pub id: String,
    /// The `@name` used in shot prompts (without the leading `@`).
    pub tag: String,
    pub kind: FilmRefKind,
    pub name: String,
    /// Optional asset this reference came from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset: Option<AssetId>,
    /// File path to pass to the engine.
    pub file: PathBuf,
}

/// Video or audio track lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackKind {
    #[default]
    Video,
    Audio,
}

/// One horizontal track line on a film's timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FilmTrack {
    pub id: String,
    pub kind: TrackKind,
    /// Short code such as "V1", "V2", "A1", "A2", "A3".
    pub code: String,
    pub name: String,
    /// The main chained story-shots video track (`V1`).
    pub story: bool,
    pub visible: bool,
    pub muted: bool,
    pub solo: bool,
    pub locked: bool,
    /// Track volume gain (0.0..=1.5, 1.0 = 0 dB).
    pub volume: f32,
}

impl Default for FilmTrack {
    fn default() -> Self {
        Self {
            id: String::new(),
            kind: TrackKind::Video,
            code: "V1".into(),
            name: "Track".into(),
            story: false,
            visible: true,
            muted: false,
            solo: false,
            locked: false,
            volume: 1.0,
        }
    }
}

/// What kind of clip sits on a track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipKind {
    /// A generated (or planned) video shot.
    #[default]
    Shot,
    /// A still image cutaway/overlay from Image studio or disk.
    Picture,
    /// A text title overlay.
    Title,
    /// Detached clip audio, voice or SFX clip.
    Audio,
    /// A continuous song from Music studio.
    Music,
}

/// How a video shot joins the previous shot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Transition {
    #[default]
    Cut,
    Crossfade,
    FadeBlack,
}

impl Transition {
    pub const ALL: [Transition; 3] = [Self::Cut, Self::Crossfade, Self::FadeBlack];

    pub fn label(self) -> &'static str {
        match self {
            Self::Cut => "Cut",
            Self::Crossfade => "Crossfade",
            Self::FadeBlack => "Fade in",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Cut => Self::Crossfade,
            Self::Crossfade => Self::FadeBlack,
            Self::FadeBlack => Self::Cut,
        }
    }
}

/// What happens to a video shot's own generated audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipAudioMode {
    #[default]
    Keep,
    Mute,
    /// Detached onto an audio track so it can slide independently across cuts.
    Unlinked,
}

/// One clip on any video or audio track of a film.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FilmClip {
    pub id: String,
    pub track_id: String,
    pub kind: ClipKind,
    pub name: String,
    /// Position along the film timeline in seconds.
    pub start: f64,
    /// Active length on the timeline in seconds.
    pub duration: f64,
    /// In-point trim offset inside the source file in seconds.
    pub trim_in: f64,
    /// Library asset for this clip (None for planned shots, title overlays, or external files).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset: Option<AssetId>,
    /// Optional explicit version index of `asset` (None = asset's current version).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<usize>,
    /// Direct file path (used for external audio/picture files not backed by an asset).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<PathBuf>,

    // ── Shot generation controls ──
    pub gen_mode: ShotGenMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_frame: Option<FrameSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_frame: Option<FrameSource>,
    /// `@tag` names from `film.cast` (plus optional `"prev_shot"`) used when `gen_mode == References`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refs: Vec<String>,
    pub prompt: String,
    pub speaker: String,
    pub language: String,
    pub dialogue: String,
    pub sound_prompt: String,
    pub silent: bool,
    pub fast: bool,
    pub tries: u32,

    // ── Video join & overlay controls ──
    pub transition: Transition,
    pub trans_dur: f64,
    pub opacity: f32,
    pub title_text: String,
    pub subtitle_text: String,

    // ── Audio controls ──
    pub audio_mode: ClipAudioMode,
    /// Gain multiplier (0.0..=1.5, 1.0 = 0 dB).
    pub volume: f32,
    pub fade_in: f64,
    pub fade_out: f64,
    /// Stereo pan (-1.0 left .. 0.0 center .. +1.0 right).
    pub pan: f32,
    /// Auto-duck music under active dialogue on A1 / V1.
    pub duck: bool,
    /// Loop audio clip to fill its timeline duration.
    pub looped: bool,
    /// For unlinked audio clips: the video clip id this audio was separated from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linked_from: Option<String>,
}

impl Default for FilmClip {
    fn default() -> Self {
        Self {
            id: String::new(),
            track_id: "v1".into(),
            kind: ClipKind::Shot,
            name: "Shot".into(),
            start: 0.0,
            duration: 5.0,
            trim_in: 0.0,
            asset: None,
            version: None,
            file: None,
            gen_mode: ShotGenMode::Text,
            start_frame: None,
            end_frame: None,
            refs: Vec::new(),
            prompt: String::new(),
            speaker: String::new(),
            language: "English".into(),
            dialogue: String::new(),
            sound_prompt: String::new(),
            silent: false,
            fast: true,
            tries: 1,
            transition: Transition::Cut,
            trans_dur: 0.4,
            opacity: 1.0,
            title_text: String::new(),
            subtitle_text: String::new(),
            audio_mode: ClipAudioMode::Keep,
            volume: 1.0,
            fade_in: 0.1,
            fade_out: 0.1,
            pan: 0.0,
            duck: false,
            looped: false,
            linked_from: None,
        }
    }
}

impl FilmClip {
    pub fn end(&self) -> f64 {
        self.start + self.duration.max(0.0)
    }

    pub fn is_planned(&self) -> bool {
        self.kind == ClipKind::Shot && self.asset.is_none() && self.file.is_none()
    }
}

/// Complete persisted definition of a Film inside `Asset::film`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FilmInfo {
    /// Frame aspect ratio ("16:9", "9:16", "1:1", "21:9").
    pub shape: String,
    pub fps: u32,
    /// Working short side for generated shots (480 Draft or 768 Full).
    pub short: u32,
    /// Shared look & style applied to every shot in the film.
    pub look: String,
    /// Pinned cast, places and voices (`@tag`).
    pub cast: Vec<FilmRef>,
    pub tracks: Vec<FilmTrack>,
    pub clips: Vec<FilmClip>,
    /// Monotonic counter for generating unique track/clip/ref ids within the film.
    pub seq: u64,
}

impl Default for FilmInfo {
    fn default() -> Self {
        Self {
            shape: "16:9".into(),
            fps: 24,
            short: 480,
            look: String::new(),
            cast: Vec::new(),
            tracks: Self::default_tracks(),
            clips: Vec::new(),
            seq: 10,
        }
    }
}

impl FilmInfo {
    pub fn default_tracks() -> Vec<FilmTrack> {
        vec![
            FilmTrack {
                id: "v2".into(),
                kind: TrackKind::Video,
                code: "V2".into(),
                name: "Cutaways & titles".into(),
                story: false,
                visible: true,
                ..Default::default()
            },
            FilmTrack {
                id: "v1".into(),
                kind: TrackKind::Video,
                code: "V1".into(),
                name: "Story shots".into(),
                story: true,
                visible: true,
                ..Default::default()
            },
            FilmTrack {
                id: "a1".into(),
                kind: TrackKind::Audio,
                code: "A1".into(),
                name: "Voices & clip sound".into(),
                volume: 0.95,
                ..Default::default()
            },
            FilmTrack {
                id: "a2".into(),
                kind: TrackKind::Audio,
                code: "A2".into(),
                name: "Ambience & SFX".into(),
                volume: 0.70,
                ..Default::default()
            },
            FilmTrack {
                id: "a3".into(),
                kind: TrackKind::Audio,
                code: "A3".into(),
                name: "Music".into(),
                volume: 0.55,
                ..Default::default()
            },
        ]
    }

    pub fn next_id(&mut self, prefix: &str) -> String {
        self.seq += 1;
        format!("{prefix}{}", self.seq)
    }

    /// Total timeline duration in seconds (at least 0.0).
    pub fn duration(&self) -> f64 {
        self.clips.iter().map(FilmClip::end).fold(0.0_f64, f64::max)
    }

    /// The primary story-shot video track id (`V1`).
    pub fn story_track_id(&self) -> Option<&str> {
        self.tracks
            .iter()
            .find(|t| t.kind == TrackKind::Video && t.story)
            .or_else(|| self.tracks.iter().find(|t| t.kind == TrackKind::Video))
            .map(|t| t.id.as_str())
    }

    /// Indices into `self.clips` of all clips on the primary story track, ordered by start time.
    pub fn story_shot_indices(&self) -> Vec<usize> {
        let Some(tid) = self.story_track_id() else { return Vec::new() };
        let mut idx: Vec<usize> = self.clips.iter().enumerate().filter(|(_, c)| c.track_id == tid).map(|(i, _)| i).collect();
        idx.sort_by(|&a, &b| self.clips[a].start.total_cmp(&self.clips[b].start).then(a.cmp(&b)));
        idx
    }

    /// All unique asset ids referenced by clips or cast in this film.
    pub fn asset_ids(&self) -> Vec<AssetId> {
        let mut out = Vec::new();
        for c in &self.clips {
            if let Some(id) = &c.asset
                && !out.contains(id)
            {
                out.push(id.clone());
            }
        }
        for r in &self.cast {
            if let Some(id) = &r.asset
                && !out.contains(id)
            {
                out.push(id.clone());
            }
        }
        out
    }

    /// Add a new video or audio track line and return its id.
    pub fn add_track(&mut self, kind: TrackKind, name: Option<&str>) -> String {
        let count = self.tracks.iter().filter(|t| t.kind == kind).count() + 1;
        let id = self.next_id(if kind == TrackKind::Video { "v" } else { "a" });
        let code = if kind == TrackKind::Video { format!("V{count}") } else { format!("A{count}") };
        let default_name = if kind == TrackKind::Video { format!("Video {count}") } else { format!("Audio {count}") };
        let track = FilmTrack {
            id: id.clone(),
            kind,
            code,
            name: name.unwrap_or(&default_name).to_string(),
            story: false,
            visible: true,
            volume: if kind == TrackKind::Audio { 0.85 } else { 1.0 },
            ..Default::default()
        };
        if kind == TrackKind::Video {
            self.tracks.insert(0, track);
        } else {
            self.tracks.push(track);
        }
        self.renumber_tracks();
        id
    }

    /// Rename a track. Returns `true` if updated.
    pub fn rename_track(&mut self, track_id: &str, name: &str) -> bool {
        let clean: String = name.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(40).collect();
        if clean.is_empty() {
            return false;
        }
        if let Some(t) = self.tracks.iter_mut().find(|t| t.id == track_id) {
            t.name = clean;
            true
        } else {
            false
        }
    }

    /// Remove a non-story track and any clips on it. Returns `true` if removed.
    pub fn remove_track(&mut self, track_id: &str) -> bool {
        let Some(pos) = self.tracks.iter().position(|t| t.id == track_id) else {
            return false;
        };
        if self.tracks[pos].story {
            return false;
        }
        self.tracks.remove(pos);
        self.clips.retain(|c| c.track_id != track_id);
        self.renumber_tracks();
        true
    }

    /// Move a track one position up or down within its own kind (Video stays above Audio).
    pub fn move_track(&mut self, track_id: &str, up: bool) -> bool {
        let Some(pos) = self.tracks.iter().position(|t| t.id == track_id) else {
            return false;
        };
        let kind = self.tracks[pos].kind;
        let target = if up { pos.checked_sub(1) } else { pos.checked_add(1).filter(|&i| i < self.tracks.len()) };
        let Some(target) = target else { return false };
        if self.tracks[target].kind != kind {
            return false;
        }
        self.tracks.swap(pos, target);
        self.renumber_tracks();
        true
    }

    /// Move a clip to another unlocked track of the same kind (Video -> Video or Audio -> Audio).
    pub fn move_clip_to_track(&mut self, clip_id: &str, target_track_id: &str) -> bool {
        let Some(c_idx) = self.clips.iter().position(|c| c.id == clip_id) else {
            return false;
        };
        let from_id = &self.clips[c_idx].track_id;
        if from_id == target_track_id {
            return false;
        }
        let Some(from_kind) = self.tracks.iter().find(|t| t.id == *from_id).map(|t| t.kind) else {
            return false;
        };
        let Some(target) = self.tracks.iter().find(|t| t.id == target_track_id) else {
            return false;
        };
        if target.kind != from_kind || target.locked {
            return false;
        }
        self.clips[c_idx].track_id = target_track_id.to_string();
        true
    }

    /// Keep track codes tidy (`V1` at bottom of video stack up to `Vn`, `A1`..`An` top-to-bottom).
    fn renumber_tracks(&mut self) {
        let v_indices: Vec<usize> = self.tracks.iter().enumerate().filter(|(_, t)| t.kind == TrackKind::Video).map(|(i, _)| i).collect();
        let v_total = v_indices.len();
        for (k, idx) in v_indices.into_iter().enumerate() {
            self.tracks[idx].code = format!("V{}", v_total - k);
        }
        let mut a_num = 1usize;
        for t in self.tracks.iter_mut().filter(|t| t.kind == TrackKind::Audio) {
            t.code = format!("A{a_num}");
            a_num += 1;
        }
    }

    /// Append a new planned shot to the end of the story track (`V1`) with continuity defaults for `mode`.
    pub fn add_planned_shot(&mut self, mode: ShotGenMode, name: Option<&str>, prompt: &str, seconds: f64) -> String {
        let tid = self.story_track_id().map(String::from).unwrap_or_else(|| self.add_track(TrackKind::Video, Some("Story shots")));
        let shots = self.story_shot_indices();
        let prev = shots.last().map(|&i| self.clips[i].clone());
        let start = prev.as_ref().map_or(0.0, |p| (p.end() * 10.0).round() / 10.0);
        let n = shots.len() + 1;
        let id = self.next_id("s");
        let clip_name = match name.filter(|s| !s.trim().is_empty()) {
            Some(s) => s.trim().to_string(),
            None if mode == ShotGenMode::Continue && prev.is_some() => {
                format!("{} (cont.)", prev.as_ref().unwrap().name)
            }
            None => format!("Shot {n}"),
        };
        let start_frame =
            if matches!(mode, ShotGenMode::Frames | ShotGenMode::Continue) && prev.is_some() { Some(FrameSource::PrevLast) } else { None };
        let refs = if mode == ShotGenMode::References { self.cast.iter().take(2).map(|r| r.tag.clone()).collect() } else { Vec::new() };
        let transition = if mode == ShotGenMode::Continue { Transition::Cut } else { Transition::Crossfade };
        let trans_dur = if transition == Transition::Cut { 0.0 } else { 0.4 };
        self.clips.push(FilmClip {
            id: id.clone(),
            track_id: tid,
            kind: ClipKind::Shot,
            name: clip_name,
            start,
            duration: seconds.clamp(2.0, 15.0),
            gen_mode: mode,
            start_frame,
            refs,
            prompt: prompt.trim().to_string(),
            transition,
            trans_dur,
            ..Default::default()
        });
        id
    }

    /// Pin a reference (`@tag`) to the film's cast & world. Returns the sanitized tag.
    pub fn pin_ref(&mut self, tag: &str, kind: FilmRefKind, name: &str, asset: Option<AssetId>, file: PathBuf) -> String {
        let base = sanitize_tag(tag);
        let mut unique = base.clone();
        let mut i = 2;
        while self.cast.iter().any(|r| r.tag == unique) {
            unique = format!("{base}_{i}");
            i += 1;
        }
        let id = self.next_id("r");
        self.cast.push(FilmRef { id, tag: unique.clone(), kind, name: name.to_string(), asset, file });
        unique
    }

    /// Unlink a video shot's audio onto `A1` (creating `A1` if missing). Returns the new audio clip id.
    pub fn unlink_audio(&mut self, clip_id: &str) -> Option<String> {
        let idx = self.clips.iter().position(|c| c.id == clip_id && c.kind == ClipKind::Shot)?;
        if self.clips[idx].audio_mode == ClipAudioMode::Unlinked {
            return None;
        }
        let a_tid = self
            .tracks
            .iter()
            .find(|t| t.kind == TrackKind::Audio)
            .map(|t| t.id.clone())
            .unwrap_or_else(|| self.add_track(TrackKind::Audio, Some("Voices & clip sound")));
        let src = self.clips[idx].clone();
        self.clips[idx].audio_mode = ClipAudioMode::Unlinked;
        let new_id = self.next_id("a");
        self.clips.push(FilmClip {
            id: new_id.clone(),
            track_id: a_tid,
            kind: ClipKind::Audio,
            name: format!("{} · sound", src.name),
            start: src.start,
            duration: src.duration,
            trim_in: src.trim_in,
            asset: src.asset,
            version: src.version,
            file: src.file,
            volume: src.volume,
            fade_in: src.fade_in.max(0.1),
            fade_out: src.fade_out.max(0.1),
            pan: src.pan,
            linked_from: Some(src.id),
            ..Default::default()
        });
        Some(new_id)
    }

    /// Whether a track is effectively audible during playback/render (respecting Mute & Solo).
    pub fn audio_track_active(&self, track_id: &str) -> bool {
        let any_solo = self.tracks.iter().any(|t| t.kind == TrackKind::Audio && t.solo);
        self.tracks.iter().find(|t| t.id == track_id && t.kind == TrackKind::Audio).is_some_and(|t| !t.muted && (!any_solo || t.solo))
    }

    /// Pixel size `(width, height)` for `short` (480, 768, 1080, 1440) respecting `self.shape`, rounded to multiples of 2.
    pub fn frame_size(&self, short: u32) -> (u32, u32) {
        let even = |v: f64| ((v / 2.0).round() as u32 * 2).max(2);
        let s = short.max(128) as f64;
        match self.shape.as_str() {
            "9:16" => (even(s), even(s * 16.0 / 9.0)),
            "1:1" => (even(s), even(s)),
            "4:3" => (even(s * 4.0 / 3.0), even(s)),
            "21:9" => (even(s * 21.0 / 9.0), even(s)),
            _ => (even(s * 16.0 / 9.0), even(s)),
        }
    }
}

/// Sanitize a reference tag into lowercase alphanumeric + underscore (for `@tag`).
pub fn sanitize_tag(raw: &str) -> String {
    let mut out = String::new();
    let mut sep = false;
    for c in raw.trim().trim_start_matches('@').chars() {
        if c.is_ascii_alphanumeric() {
            if sep && !out.is_empty() {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
            sep = false;
        } else if !out.is_empty() {
            sep = true;
        }
        if out.len() >= 18 {
            break;
        }
    }
    if out.is_empty() { "ref".into() } else { out }
}

/// Join a film's shared look with a shot's own description cleanly.
pub fn join_look(look: &str, shot: &str) -> String {
    let (look, shot) = (look.trim(), shot.trim());
    if look.is_empty() {
        return shot.to_string();
    }
    if shot.is_empty() {
        return look.to_string();
    }
    let sep = if shot.ends_with(['.', '!', '?', ';', ':', ',']) { " " } else { ". " };
    format!("{shot}{sep}{look}")
}

/// The films among `assets` that reference `asset_id`.
pub fn with_asset<'a>(assets: &'a [Asset], asset_id: &str) -> impl Iterator<Item = &'a Asset> {
    let id = asset_id.to_string();
    assets.iter().filter(move |a| {
        a.film.as_ref().is_some_and(|f| {
            f.clips.iter().any(|c| c.asset.as_deref() == Some(id.as_str()))
                || f.cast.iter().any(|r| r.asset.as_deref() == Some(id.as_str()))
        })
    })
}

impl Library {
    /// Create a new film asset (`Want::Film`). Its rendered final cuts are stored as `Step::Video` versions.
    pub fn create_film(&self, title: &str, info: FilmInfo) -> Result<Asset> {
        let title: String = title.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(80).collect();
        if title.is_empty() {
            bail!("Give the film a title first.");
        }
        let mut a = self.create(Have::Idea, Want::Film, &title, "", 0, vec![Step::Video])?;
        self.modify(&mut a, |a| {
            a.name = title;
            a.film = Some(info);
            Ok(())
        })?;
        Ok(a)
    }

    /// Modify a film as it is on disk under the library lock.
    pub fn change_film<T>(&self, id: &str, change: impl FnOnce(&mut FilmInfo) -> Result<T>) -> Result<(Asset, T)> {
        let mut a = self.load(id)?;
        let hide = self.hides_new();
        let out = self.modify(&mut a, |a| {
            let name = a.name.clone();
            let Some(info) = a.film.as_mut() else { bail!("\"{name}\" isn't a film.") };
            let out = change(info)?;
            a.hidden |= hide;
            Ok(out)
        })?;
        Ok((a, out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_and_mutate_film_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let mut info = FilmInfo { look: "Golden hour painterly".into(), ..Default::default() };
        let s1 = info.add_planned_shot(ShotGenMode::Text, Some("Opening"), "Fox on sky scooter", 5.0);
        let s2 = info.add_planned_shot(ShotGenMode::Frames, Some("Dock"), "Fox waves at dragon", 5.2);
        let s3 = info.add_planned_shot(ShotGenMode::Continue, None, "Dragon hops up", 4.8);
        assert_eq!(info.story_shot_indices().len(), 3);
        assert_eq!(info.clips[1].start, 5.0);
        assert_eq!(info.clips[1].start_frame, Some(FrameSource::PrevLast));
        assert_eq!(info.clips[2].start, 10.2);
        assert_eq!(info.clips[2].transition, Transition::Cut);
        assert!((info.duration() - 15.0).abs() < 1e-6);

        let film = lib.create_film("Windward Delivery", info).unwrap();
        assert_eq!((film.name.as_str(), film.want), ("Windward Delivery", Want::Film));
        let loaded = lib.load(&film.id).unwrap();
        let fi = loaded.film.unwrap();
        assert_eq!(fi.clips.len(), 3);
        assert_eq!(fi.clips[0].id, s1);
        assert_eq!(fi.clips[1].id, s2);
        assert_eq!(fi.clips[2].id, s3);
    }

    #[test]
    fn pin_ref_deduplicates_and_unlink_audio_creates_a1_clip() {
        let mut info = FilmInfo::default();
        let t1 = info.pin_ref("Fox Courier!", FilmRefKind::Picture, "Fox", None, PathBuf::from("fox.png"));
        let t2 = info.pin_ref("Fox Courier!", FilmRefKind::Picture, "Fox 2", None, PathBuf::from("fox2.png"));
        assert_eq!((t1.as_str(), t2.as_str()), ("fox_courier", "fox_courier_2"));

        let s1 = info.add_planned_shot(ShotGenMode::Text, Some("Opening"), "Hi", 5.0);
        let a_id = info.unlink_audio(&s1).unwrap();
        assert_eq!(info.clips.iter().find(|c| c.id == s1).unwrap().audio_mode, ClipAudioMode::Unlinked);
        let a_clip = info.clips.iter().find(|c| c.id == a_id).unwrap();
        assert_eq!(a_clip.kind, ClipKind::Audio);
        assert_eq!(a_clip.linked_from.as_deref(), Some(s1.as_str()));
    }

    #[test]
    fn frame_size_and_join_look() {
        let mut f = FilmInfo { shape: "16:9".into(), ..Default::default() };
        assert_eq!(f.frame_size(768), (1366, 768));
        assert_eq!(f.frame_size(1080), (1920, 1080));
        f.shape = "9:16".into();
        assert_eq!(f.frame_size(768), (768, 1366));
        assert_eq!(join_look("Warm light", "Fox waves"), "Fox waves. Warm light");
        assert_eq!(join_look("Warm light", "Fox waves!"), "Fox waves! Warm light");
    }

    #[test]
    fn rename_reorder_remove_tracks_and_move_clips_across_tracks() {
        let mut info = FilmInfo::default();
        assert_eq!(info.tracks.len(), 5);
        // Rename track
        assert!(info.rename_track("a2", "Foley & Wind"));
        assert_eq!(info.tracks.iter().find(|t| t.id == "a2").unwrap().name, "Foley & Wind");
        // Cannot remove primary story track V1
        assert!(!info.remove_track("v1"));
        // Add & move & remove audio track
        let a4 = info.add_track(TrackKind::Audio, Some("Extra SFX"));
        assert_eq!(info.tracks.last().unwrap().code, "A4");
        assert!(info.move_track(&a4, true));
        assert_eq!(info.tracks.iter().find(|t| t.id == a4).unwrap().code, "A3");
        // Move clip between tracks of same kind works, cross-kind rejected
        let s1 = info.add_planned_shot(ShotGenMode::Text, Some("Shot 1"), "Test", 4.0);
        assert!(info.move_clip_to_track(&s1, "v2"));
        assert!(!info.move_clip_to_track(&s1, "a1"));
        // Removing track drops clips on it and renumbers cleanly
        assert!(info.remove_track(&a4));
        assert!(info.tracks.iter().all(|t| t.id != a4));
        assert_eq!(info.tracks.last().unwrap().code, "A3");
    }
}
