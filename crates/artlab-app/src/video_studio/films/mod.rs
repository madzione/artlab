//! Video › Films (docs/video-studio.md#films): longer, cohesive multi-shot films with shared look,
//! pinned `@references` (cast, places, voices), start/end frame chaining, multi-track video & audio control,
//! and final video rendering.

mod audio;
mod panel;
mod preview;
mod render_modal;
mod timeline;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use artlab_core::films::{ClipKind, FilmInfo, FilmRefKind, FrameSource, ShotGenMode, TrackKind};
use artlab_core::plan::{Step, Want};
use artlab_core::{Asset, AssetId};
use artlab_pipeline::{RenderFilm, TaskId};
use bevy_egui::egui;
use egui::{Margin, Rect, RichText, Sense, Stroke, vec2};

use super::VideoPanel;
use crate::state::Studio;
use crate::theme::{self, ACCENT, CARD, CARD_HI, LINE, PANEL, TEXT, TEXT3, icon};
use crate::ui::{thumb, truncate};

pub(crate) use panel::show as left_panel;
pub(crate) use render_modal::{file_picked as render_file_picked, open as open_render, window as render_window};
pub(crate) use timeline::show as stage;

/// Which tab is active in the Films left panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FilmTab {
    #[default]
    Shot,
    Film,
}

/// Which Gallery picker dialog is open inside Films.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FilmPick {
    /// Pick a picture for the selected shot's Start (`true`) or End (`false`) frame.
    Frame { clip_id: String, start: bool },
    /// Pick a picture, video or audio clip to pin into the film's `@cast` references.
    CastRef,
    /// Pick a clip (video, picture, music) to add to a track.
    TrackClip(String),
}

pub struct FilmsState {
    /// The open film asset id (None: creating a new film).
    pub open: Option<AssetId>,
    pub tab: FilmTab,
    /// Working editable copy of the open film's title and `FilmInfo`.
    pub title: String,
    pub info: FilmInfo,
    /// Last saved title & info so edits auto-save after a short pause without spamming disk.
    disk_title: String,
    disk_info: FilmInfo,
    seen_title: String,
    seen_info: FilmInfo,
    typed: Option<Instant>,
    /// Primary selected clip id on the timeline (inspected in the Shot tab).
    pub selected_clip: Option<String>,
    /// Multi-selected clip ids on the timeline (for grouping clips across tracks).
    pub selected_clips: Vec<String>,
    /// Multi-selected track ids in the track header column (for grouping tracks).
    pub selected_tracks: Vec<String>,
    /// Current film timeline playhead in seconds.
    pub playhead: f64,
    /// Whether the film preview is playing forward across shots.
    pub playing: bool,
    pub play_anchor: Option<(Instant, f64)>,
    pub looping: bool,
    /// Master preview playback volume (0.0..=1.0).
    pub volume: f32,
    prev_volume: f32,
    audio: audio::FilmAudio,
    pub(crate) preview: preview::FilmPreviewCache,
    /// Pixels per second along the multi-track timeline.
    pub px_per_sec: f32,
    /// Horizontal scroll offset of the timeline lanes.
    pub scroll_x: f32,
    /// User-adjusted preview stage height fraction of the center body (`None` = default layout).
    pub stage_ratio: Option<f32>,
    /// Collapsible "Join transition & clip audio" section in the Shot tab.
    pub mix_open: bool,
    /// Active drag interaction on the timeline.
    pub drag: Option<ClipDrag>,
    /// Active Gallery picker modal inside Films.
    pub picking: Option<FilmPick>,
    /// Track currently being renamed inline: `(track_id, draft_name)`.
    pub renaming_track: Option<(String, String)>,
    /// Track group currently being renamed inline: `(group_id, draft_name)`.
    pub renaming_group: Option<(String, String)>,
    /// New film title draft when creating a film from the inline bar.
    pub new_title: String,
    /// Render modal state.
    pub render: RenderFilm,
    pub render_open: bool,
    pub render_task: Option<TaskId>,
}

#[derive(Debug, Clone)]
pub struct ClipDrag {
    pub clip_id: String,
    pub kind: DragKind,
    pub start_x: f32,
    pub orig_start: f64,
    pub orig_dur: f64,
    /// Real source media duration in seconds (None for titles, pictures, planned shots, or unknown).
    pub source_dur: Option<f64>,
    /// Original `(clip_id, start, duration, trim_in)` of every clip moving/trimming with this drag.
    pub group_orig: Vec<(String, f64, f64, f64)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DragKind {
    Move,
    TrimLeft,
    TrimRight,
}

impl FilmsState {
    pub fn new() -> Self {
        Self {
            open: None,
            tab: FilmTab::Shot,
            title: String::new(),
            info: FilmInfo::default(),
            disk_title: String::new(),
            disk_info: FilmInfo::default(),
            seen_title: String::new(),
            seen_info: FilmInfo::default(),
            typed: None,
            selected_clip: None,
            selected_clips: Vec::new(),
            selected_tracks: Vec::new(),
            playhead: 0.0,
            playing: false,
            play_anchor: None,
            looping: false,
            volume: 1.0,
            prev_volume: 1.0,
            audio: audio::FilmAudio::new(),
            preview: preview::FilmPreviewCache::new(),
            px_per_sec: 34.0,
            scroll_x: 0.0,
            stage_ratio: None,
            mix_open: false,
            drag: None,
            picking: None,
            renaming_track: None,
            renaming_group: None,
            new_title: String::new(),
            render: RenderFilm::default(),
            render_open: false,
            render_task: None,
        }
    }

    pub fn stop_playback(&mut self) {
        self.playing = false;
        self.play_anchor = None;
        self.audio.pause();
    }

    pub fn release_preview(&mut self) {
        self.preview.release_streams();
    }

    pub fn set_volume(&mut self, v: f32) {
        let v = v.clamp(0.0, 1.0);
        if v > 0.001 {
            self.prev_volume = v;
        }
        self.volume = v;
        self.audio.set_volume(v);
    }

    pub fn toggle_mute(&mut self) {
        if self.volume > 0.001 {
            self.prev_volume = self.volume;
            self.set_volume(0.0);
        } else {
            let restore = if self.prev_volume > 0.001 { self.prev_volume } else { 1.0 };
            self.set_volume(restore);
        }
    }

    pub fn set_loop(&mut self, on: bool) {
        self.looping = on;
        self.audio.set_loop(on);
    }

    pub fn audio_error(&self) -> Option<String> {
        self.audio.state().error
    }

    /// Advance playhead while playing (driven by the live audio clock when available, falling back to wall clock).
    pub fn tick_playback(&mut self, ctx: &egui::Context) {
        if !self.playing {
            return;
        }
        let dur = self.info.duration().max(0.5);
        let st = self.audio.state();
        if st.driving && st.ack_gen == st.want_gen {
            if !st.playing && !self.looping && st.pos >= dur - 0.05 {
                self.playhead = dur;
                self.stop_playback();
                return;
            }
            self.playhead = st.pos.clamp(0.0, dur);
            self.play_anchor = Some((Instant::now(), self.playhead));
            ctx.request_repaint_after(Duration::from_millis(16));
            return;
        }
        let Some((t0, from)) = self.play_anchor else {
            self.play_anchor = Some((Instant::now(), self.playhead));
            return;
        };
        let next = from + t0.elapsed().as_secs_f64();
        if next >= dur {
            if self.looping {
                self.playhead = 0.0;
                self.play_anchor = Some((Instant::now(), 0.0));
            } else {
                self.playhead = dur;
                self.stop_playback();
            }
        } else {
            self.playhead = next;
            ctx.request_repaint_after(Duration::from_millis(20));
        }
    }

    pub fn toggle_play(&mut self) {
        if self.playing {
            self.stop_playback();
        } else {
            let dur = self.info.duration();
            if dur <= 0.05 {
                return;
            }
            if self.playhead >= dur - 0.05 {
                self.playhead = 0.0;
            }
            self.playing = true;
            self.play_anchor = Some((Instant::now(), self.playhead));
            self.audio.play_from(self.playhead, self.looping);
        }
    }

    pub fn seek(&mut self, t: f64) {
        let dur = self.info.duration().max(0.0);
        self.playhead = t.clamp(0.0, dur);
        if self.playing {
            self.play_anchor = Some((Instant::now(), self.playhead));
        }
        self.audio.seek(self.playhead);
    }
}

/// All film assets in sight (`Studio::assets`), newest first.
pub(crate) fn all(studio: &Studio) -> impl Iterator<Item = &Asset> {
    studio.assets.iter().filter(|a| a.want == Want::Film)
}

/// The currently open film asset, if any.
pub(crate) fn open(studio: &Studio) -> Option<Asset> {
    let id = studio.video.films.open.as_ref()?;
    studio.assets.iter().find(|a| &a.id == id && a.want == Want::Film).cloned()
}

/// Summary line for a film card in the Gallery: "5 shots · 0:25.0".
pub(crate) fn film_line(info: &FilmInfo) -> String {
    let n = info.story_shot_indices().len();
    let dur = info.duration();
    if dur > 0.0 {
        format!("{n} shot{} · {}", if n == 1 { "" } else { "s" }, clock(dur))
    } else {
        format!("{n} shot{}", if n == 1 { "" } else { "s" })
    }
}

/// Hover tooltip for a film card in the Gallery.
pub(crate) fn film_told(a: &Asset) -> String {
    let Some(f) = &a.film else { return a.name.clone() };
    let mut s = format!("{}\n{} · {} · {} fps", a.name, film_line(f), f.shape, f.fps);
    if !f.look.trim().is_empty() {
        s.push_str(&format!("\n{}", truncate(f.look.trim(), 120)));
    }
    s
}

/// Poster image for a film card (its rendered video poster, or its first ready shot's poster).
pub(crate) fn poster_of(studio: &Studio, a: &Asset) -> Option<PathBuf> {
    let lib = studio.runner.library();
    if let Some(rel) = a.current(Step::Video) {
        let p = super::poster(&lib.abs(a, rel));
        if p.is_some() {
            return p;
        }
    }
    let f = a.film.as_ref()?;
    for idx in f.story_shot_indices() {
        if let Some(p) = clip_file(studio, &f.clips[idx])
            && let Some(poster) = super::poster(&p)
        {
            return Some(poster);
        }
    }
    None
}

/// Resolve a clip's media file using only `Studio::assets` (no per-frame `Library::load`).
pub(crate) fn clip_file(studio: &Studio, clip: &artlab_core::films::FilmClip) -> Option<PathBuf> {
    if let Some(id) = &clip.asset
        && let Some(a) = studio.assets.iter().find(|a| &a.id == id)
    {
        let step = match clip.kind {
            ClipKind::Shot => Step::Video,
            ClipKind::Picture => Step::Picture,
            ClipKind::Music => Step::Music,
            ClipKind::Audio => {
                if a.step(Step::Music).is_some() {
                    Step::Music
                } else {
                    Step::Video
                }
            }
            ClipKind::Title => return None,
        };
        if let Some(rec) = a.step(step) {
            let idx = clip.version.or(rec.current);
            if let Some(rel) = idx.and_then(|i| rec.versions.get(i)) {
                return Some(studio.runner.library().abs(a, rel));
            }
        }
    }
    clip.file.clone()
}

/// Decoded audio waveform peaks and real source duration for `clip`, once background decoding finishes.
pub(crate) fn clip_wave(studio: &Studio, clip: &artlab_core::films::FilmClip) -> Option<std::sync::Arc<audio::AudioWave>> {
    let path = clip_file(studio, clip)?;
    studio.video.films.audio.wave(&path)
}

/// Real source media duration in seconds for `clip`, if it has a finite backing audio/video file.
/// Reads only cached metadata / async-decoded audio waves and video probes (zero per-frame blocking I/O).
pub(crate) fn clip_source_duration(studio: &mut Studio, clip: &artlab_core::films::FilmClip) -> Option<f64> {
    if matches!(clip.kind, ClipKind::Picture | ClipKind::Title) || clip.is_planned() {
        return None;
    }
    let path = clip_file(studio, clip)?;
    if matches!(clip.kind, ClipKind::Audio | ClipKind::Music)
        && let Some(w) = studio.video.films.audio.wave(&path)
        && w.duration > 0.05
    {
        return Some(w.duration);
    }
    if clip.kind == ClipKind::Shot
        && let Some(d) = studio.video.films.preview.duration(&path)
    {
        return Some(d);
    }
    studio.meta.record(&path).and_then(|r| r.settings["seconds"].as_f64()).filter(|&s| s.is_finite() && s > 0.05)
}

/// Sync the live multi-track audio mixer with the open film's current video/audio clips and track mix state.
/// Reads only `Studio::assets` and `FilmsState::info` (zero blocking I/O on the UI thread).
pub(crate) fn sync_audio(studio: &mut Studio, ctx: &egui::Context) {
    let plan = build_audio_plan(studio);
    let watch = build_audio_watch_paths(studio);
    let dur = studio.video.films.info.duration();
    studio.video.films.audio.set_plan(plan, watch, dur, ctx);
}

/// Every audio-track clip file path in the open film (including muted tracks), so waveforms decode for all of them.
fn build_audio_watch_paths(studio: &Studio) -> Vec<PathBuf> {
    let info = &studio.video.films.info;
    let mut out = Vec::new();
    for tr in info.tracks.iter().filter(|t| t.kind == TrackKind::Audio) {
        for clip in info.clips.iter().filter(|c| c.track_id == tr.id) {
            if let Some(p) = clip_file(studio, clip)
                && !out.contains(&p)
            {
                out.push(p);
            }
        }
    }
    out
}

fn build_audio_plan(studio: &Studio) -> Vec<audio::AudioClipSpec> {
    let info = &studio.video.films.info;
    let mut out = Vec::new();

    // Active audio tracks (A1–A3 and any added audio tracks — including auto-grouped clip audio), respecting Mute & Solo.
    for tr in info.tracks.iter().filter(|t| t.kind == TrackKind::Audio && info.audio_track_active(&t.id)) {
        for clip in info.clips.iter().filter(|c| c.track_id == tr.id) {
            let eff_vol = (clip.volume * tr.volume).clamp(0.0, 2.0);
            if eff_vol <= 0.005 {
                continue;
            }
            let Some(path) = clip_file(studio, clip) else { continue };
            let is_voice = !clip.duck && (tr.code == "A1" || clip.kind == ClipKind::Audio);
            out.push(audio::AudioClipSpec {
                path,
                start: clip.start,
                duration: clip.duration,
                trim_in: clip.trim_in,
                volume: eff_vol,
                fade_in: clip.fade_in,
                fade_out: clip.fade_out,
                pan: clip.pan,
                looped: clip.looped,
                duck: clip.duck,
                is_voice,
            });
        }
    }

    out
}

/// Open `film_id` in Video › Films.
pub(crate) fn show_film(studio: &mut Studio, film_id: &str) {
    keep(studio);
    studio.video.tool = VideoPanel::Films;
    let Some(a) = studio.assets.iter().find(|a| a.id == film_id && a.want == Want::Film).cloned() else {
        return;
    };
    load_into_state(&mut studio.video.films, &a);
}

fn load_into_state(fs: &mut FilmsState, a: &Asset) {
    let mut info = a.film.clone().unwrap_or_default();
    let migrated = info.migrate_legacy_audio();
    fs.stop_playback();
    fs.audio.stop();
    fs.preview.clear();
    fs.open = Some(a.id.clone());
    fs.title = a.name.clone();
    fs.info = info.clone();
    fs.disk_title = a.name.clone();
    // If legacy clips were migrated on load, let auto-save persist the clean grouped layout.
    fs.disk_info = if migrated { FilmInfo::default() } else { info.clone() };
    fs.seen_title = a.name.clone();
    fs.seen_info = info;
    fs.typed = migrated.then(Instant::now);
    fs.playhead = 0.0;
    fs.selected_clip = fs.info.story_shot_indices().first().map(|&i| fs.info.clips[i].id.clone());
    fs.selected_clips = fs.selected_clip.iter().cloned().collect();
    fs.selected_tracks.clear();
    fs.renaming_track = None;
    fs.renaming_group = None;
}

/// Ensure a film is loaded when entering Films if one exists, and sync any external changes (e.g. a shot finishing).
pub(crate) fn sync(studio: &mut Studio) {
    let open_id = studio.video.films.open.clone();
    if let Some(id) = open_id {
        if let Some(a) = studio.assets.iter().find(|a| a.id == id && a.want == Want::Film).cloned() {
            let on_disk = a.film.clone().unwrap_or_default();
            let fs = &mut studio.video.films;
            // If disk changed externally (e.g. pipeline linked a newly generated video asset or updated duration), merge cleanly.
            if on_disk != fs.disk_info && fs.info == fs.disk_info {
                fs.info = on_disk.clone();
                fs.disk_info = on_disk.clone();
                fs.seen_info = on_disk;
            }
            if a.name != fs.disk_title && fs.title == fs.disk_title {
                fs.title = a.name.clone();
                fs.disk_title = a.name.clone();
                fs.seen_title = a.name;
            }
        } else {
            studio.video.films.open = None;
        }
    }
    if studio.video.films.open.is_none() {
        let first = all(studio).next().cloned();
        if let Some(first) = first {
            load_into_state(&mut studio.video.films, &first);
        }
    }
}

/// Auto-save edits to disk after a brief pause (or immediately via [`keep`]).
pub(crate) fn maybe_save(studio: &mut Studio, ctx: &egui::Context) {
    let fs = &mut studio.video.films;
    if fs.open.is_none() {
        return;
    }
    if fs.title != fs.seen_title || fs.info != fs.seen_info {
        fs.seen_title = fs.title.clone();
        fs.seen_info = fs.info.clone();
        fs.typed = Some(Instant::now());
    }
    let typing = ctx.memory(|m| m.focused().is_some());
    let ready = fs.typed.is_some_and(|t| t.elapsed() >= Duration::from_millis(if typing { 700 } else { 150 }));
    if ready {
        keep(studio);
    }
}

/// Persist any pending film edits to disk right away.
pub(crate) fn keep(studio: &mut Studio) {
    let Some(id) = studio.video.films.open.clone() else { return };
    let title = studio.video.films.title.split_whitespace().collect::<Vec<_>>().join(" ");
    let info = studio.video.films.info.clone();
    if title == studio.video.films.disk_title && info == studio.video.films.disk_info {
        studio.video.films.typed = None;
        return;
    }
    let lib = studio.runner.library();
    if !title.is_empty() && title != studio.video.films.disk_title {
        if let Ok(mut a) = lib.load(&id) {
            let _ = lib.rename(&mut a, &title);
        }
        studio.video.films.disk_title = title.clone();
        studio.video.films.seen_title = title;
    }
    if info != studio.video.films.disk_info {
        match lib.change_film(&id, |f| {
            *f = info.clone();
            Ok(())
        }) {
            Ok(_) => {
                studio.video.films.disk_info = info.clone();
                studio.video.films.seen_info = info;
            }
            Err(e) => studio.toast(format!("Couldn't save film: {e:#}"), true),
        }
    }
    studio.video.films.typed = None;
    studio.refresh_assets();
}

/// Create a brand-new film with one initial planned shot and open it.
pub(crate) fn create_new(studio: &mut Studio, title: &str) {
    keep(studio);
    let title = if title.trim().is_empty() { format!("Untitled film {}", all(studio).count() + 1) } else { title.trim().to_string() };
    let mut info = FilmInfo::default();
    info.add_planned_shot(ShotGenMode::Text, Some("Opening shot"), "", 5.0);
    match studio.runner.library().create_film(&title, info) {
        Ok(a) => {
            studio.refresh_assets();
            show_film(studio, &a.id);
            studio.toast(format!("Created film \"{}\"", a.name), false);
        }
        Err(e) => studio.toast(format!("Couldn't create film: {e:#}"), true),
    }
}

/// Select a single clip on the timeline (clearing multi-selection).
pub(crate) fn select_single_clip(fs: &mut FilmsState, clip_id: Option<String>) {
    fs.selected_clip = clip_id.clone();
    fs.selected_clips = clip_id.into_iter().collect();
}

/// Remove a clip (and any clips grouped with it) from the open film's timeline and persist immediately.
pub(crate) fn remove_clip(studio: &mut Studio, clip_id: &str) {
    remove_clips_impl(studio, clip_id, true);
}

/// Remove only `clip_id` (leaving any grouped partner clips intact) and persist immediately.
pub(crate) fn remove_single_clip(studio: &mut Studio, clip_id: &str) {
    remove_clips_impl(studio, clip_id, false);
}

fn remove_clips_impl(studio: &mut Studio, clip_id: &str, include_group: bool) {
    let Some(primary) = studio.video.films.info.clips.iter().find(|c| c.id == clip_id).cloned() else {
        return;
    };
    let to_remove: Vec<String> = if include_group { studio.video.films.info.group_members(clip_id) } else { vec![clip_id.to_string()] };
    let removed_story = studio
        .video
        .films
        .info
        .clips
        .iter()
        .find(|c| to_remove.contains(&c.id) && studio.video.films.info.tracks.iter().any(|t| t.id == c.track_id && t.story))
        .cloned();

    studio.video.films.info.clips.retain(|c| !to_remove.contains(&c.id));
    studio.video.films.info.prune_singleton_clip_groups();

    // If a V1 story shot was removed, close the gap for following story shots (and any clips grouped with them).
    if let Some(removed) = removed_story {
        let gap = removed.duration.max(0.0);
        let shifted_groups: std::collections::HashSet<String> = studio
            .video
            .films
            .info
            .clips
            .iter()
            .filter(|c| c.track_id == removed.track_id && c.start >= removed.end() - 0.05)
            .filter_map(|c| c.group_id.clone())
            .collect();
        for c in &mut studio.video.films.info.clips {
            let is_following_story = c.track_id == removed.track_id && c.start >= removed.end() - 0.05;
            let in_shifted_group = c.group_id.as_deref().is_some_and(|g| shifted_groups.contains(g));
            if is_following_story || in_shifted_group {
                c.start = ((c.start - gap).max(0.0) * 10.0).round() / 10.0;
            }
        }
    }
    studio.video.films.selected_clips.retain(|id| !to_remove.contains(id));
    if studio.video.films.selected_clip.as_deref().is_some_and(|id| to_remove.iter().any(|r| r == id)) {
        let next = studio
            .video
            .films
            .info
            .story_shot_indices()
            .first()
            .map(|&i| studio.video.films.info.clips[i].id.clone())
            .or_else(|| studio.video.films.info.clips.first().map(|c| c.id.clone()));
        select_single_clip(&mut studio.video.films, next);
    }
    let dur = studio.video.films.info.duration();
    if studio.video.films.playhead > dur {
        studio.video.films.seek(dur);
    }
    keep(studio);
    let what = if to_remove.len() > 1 {
        format!("Removed \"{}\" and {} grouped clip{}", primary.name, to_remove.len() - 1, if to_remove.len() == 2 { "" } else { "s" })
    } else {
        format!("Removed \"{}\" from timeline", primary.name)
    };
    studio.toast(what, false);
}

/// Queue generation for one shot on the open film.
pub(crate) fn generate_shot(studio: &mut Studio, clip_id: &str) {
    keep(studio);
    let Some(film_id) = studio.video.films.open.clone() else { return };
    match studio.runner.film_shot(&film_id, clip_id) {
        Ok((asset, _)) => {
            studio.refresh_assets();
            studio.toast(format!("Queued \"{}\"", asset.name), false);
        }
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}

/// Queue generation for all planned shots on the open film in sequence.
pub(crate) fn generate_all_planned(studio: &mut Studio) {
    keep(studio);
    let Some(film_id) = studio.video.films.open.clone() else { return };
    let planned_ids: Vec<String> = studio
        .video
        .films
        .info
        .story_shot_indices()
        .into_iter()
        .filter_map(|i| {
            let c = &studio.video.films.info.clips[i];
            c.is_planned().then(|| c.id.clone())
        })
        .collect();
    if planned_ids.is_empty() {
        return;
    }
    let mut queued = 0usize;
    for cid in planned_ids {
        match studio.runner.film_shot(&film_id, &cid) {
            Ok(_) => queued += 1,
            Err(e) => {
                studio.toast(format!("Stopped queueing shots: {e:#}"), true);
                break;
            }
        }
    }
    studio.refresh_assets();
    if queued > 0 {
        studio.toast(format!("Queued {queued} planned shot{} in sequence", if queued == 1 { "" } else { "s" }), false);
    }
}

/// Remove a non-story track (and any clips on it) and persist immediately.
pub(crate) fn remove_track(studio: &mut Studio, track_id: &str) {
    let name =
        studio.video.films.info.tracks.iter().find(|t| t.id == track_id).map(|t| format!("{} ({})", t.code, t.name)).unwrap_or_default();
    if !studio.video.films.info.remove_track(track_id) {
        studio.toast("The main Story shots track (V1) cannot be removed.", true);
        return;
    }
    if studio.video.films.renaming_track.as_ref().is_some_and(|(id, _)| id == track_id) {
        studio.video.films.renaming_track = None;
    }
    studio.video.films.selected_tracks.retain(|id| id != track_id);
    studio.video.films.selected_clips.retain(|id| studio.video.films.info.clips.iter().any(|c| &c.id == id));
    if let Some(sel) = &studio.video.films.selected_clip
        && !studio.video.films.info.clips.iter().any(|c| &c.id == sel)
    {
        let next = studio
            .video
            .films
            .info
            .story_shot_indices()
            .first()
            .map(|&i| studio.video.films.info.clips[i].id.clone())
            .or_else(|| studio.video.films.info.clips.first().map(|c| c.id.clone()));
        select_single_clip(&mut studio.video.films, next);
    }
    keep(studio);
    studio.toast(format!("Removed track {name}"), false);
}

/// Add an asset from the Gallery onto the open film (either onto a specific `target_track` or the default track for its kind).
pub(crate) fn add_asset_to_film(studio: &mut Studio, a: &Asset) {
    add_asset_to_track(studio, a, None);
}

pub(crate) fn add_asset_to_track(studio: &mut Studio, a: &Asset, target_track: Option<&str>) {
    if studio.video.films.open.is_none() {
        create_new(studio, "");
    }
    let fs = &mut studio.video.films;
    let lib = studio.runner.library();
    let explicit_kind = target_track.and_then(|tid| fs.info.tracks.iter().find(|t| t.id == tid).map(|t| t.kind));

    let (kind, track_id, dur, with_audio) = match (a.want, explicit_kind) {
        (Want::Video, Some(TrackKind::Audio)) => {
            let secs = a
                .current(Step::Video)
                .and_then(|rel| studio.meta.record(&lib.abs(a, rel)))
                .and_then(|r| r.settings["seconds"].as_f64())
                .filter(|&s| s > 0.2)
                .unwrap_or(5.0);
            (ClipKind::Audio, target_track.unwrap().to_string(), secs, false)
        }
        (Want::Video, _) => {
            let tid = target_track
                .filter(|_| explicit_kind == Some(TrackKind::Video))
                .map(String::from)
                .or_else(|| fs.info.story_track_id().map(String::from))
                .unwrap_or_else(|| fs.info.add_track(TrackKind::Video, Some("Story shots")));
            let rec = a.current(Step::Video).and_then(|rel| studio.meta.record(&lib.abs(a, rel)));
            let secs = rec.as_ref().and_then(|r| r.settings["seconds"].as_f64()).filter(|&s| s > 0.2).unwrap_or(5.0);
            let has_sound = rec.as_ref().and_then(|r| r.settings["sound"].as_bool()) != Some(false);
            (ClipKind::Shot, tid, secs, has_sound)
        }
        (Want::Picture, _) => {
            let tid = target_track
                .filter(|_| explicit_kind == Some(TrackKind::Video))
                .map(String::from)
                .or_else(|| fs.info.tracks.iter().find(|t| t.kind == TrackKind::Video && !t.story).map(|t| t.id.clone()))
                .unwrap_or_else(|| fs.info.add_track(TrackKind::Video, Some("Cutaways & titles")));
            (ClipKind::Picture, tid, 3.5, false)
        }
        (Want::Music, _) => {
            let tid = target_track
                .filter(|_| explicit_kind == Some(TrackKind::Audio))
                .map(String::from)
                .or_else(|| fs.info.tracks.iter().rev().find(|t| t.kind == TrackKind::Audio).map(|t| t.id.clone()))
                .unwrap_or_else(|| fs.info.add_track(TrackKind::Audio, Some("Music")));
            let path = a.current(Step::Music).map(|rel| lib.abs(a, rel));
            let secs = path
                .as_deref()
                .and_then(|p| {
                    studio
                        .meta
                        .record(p)
                        .and_then(|r| r.settings["seconds"].as_f64())
                        .filter(|&s| s.is_finite() && s > 0.2)
                        .or_else(|| artlab_core::sound::seconds_of(p).filter(|&s| s.is_finite() && s > 0.2))
                })
                .unwrap_or_else(|| fs.info.duration().max(15.0));
            (ClipKind::Music, tid, secs, false)
        }
        _ => return,
    };
    let track_code = fs.info.tracks.iter().find(|t| t.id == track_id).map(|t| t.code.clone()).unwrap_or_default();
    let end_on_track =
        fs.info.clips.iter().filter(|c| c.track_id == track_id).map(artlab_core::films::FilmClip::end).fold(0.0_f64, f64::max);
    let start = (end_on_track * 10.0).round() / 10.0;
    let rounded_dur = (dur * 10.0).round() / 10.0;
    let (id, paired_audio_track) = if kind == ClipKind::Shot {
        let (vid_id, a_id) = fs.info.add_video_clip(track_id, a.name.clone(), start, rounded_dur, Some(a.id.clone()), None, with_audio);
        let a_code = a_id
            .and_then(|aid| fs.info.clips.iter().find(|c| c.id == aid))
            .and_then(|c| fs.info.tracks.iter().find(|t| t.id == c.track_id))
            .map(|t| t.code.clone());
        (vid_id, a_code)
    } else {
        let id = fs.info.next_id("c");
        fs.info.clips.push(artlab_core::films::FilmClip {
            id: id.clone(),
            track_id,
            kind,
            name: a.name.clone(),
            start,
            duration: rounded_dur,
            asset: Some(a.id.clone()),
            duck: kind == ClipKind::Music,
            volume: if kind == ClipKind::Music { 0.55 } else { 0.9 },
            ..Default::default()
        });
        (id, None)
    };
    select_single_clip(fs, Some(id));
    fs.tab = FilmTab::Shot;
    keep(studio);
    if let Some(ac) = paired_audio_track {
        studio.toast(format!("Added \"{}\" to {track_code} (audio grouped on {ac})", a.name), false);
    } else {
        studio.toast(format!("Added \"{}\" to {track_code}", a.name), false);
    }
}

/// Pin an asset (picture, video or music) into the open film's `@cast` references.
pub(crate) fn pin_asset_as_ref(studio: &mut Studio, a: &Asset) {
    if studio.video.films.open.is_none() {
        create_new(studio, "");
    }
    let lib = studio.runner.library();
    let (kind, rel) = match a.want {
        Want::Picture => (FilmRefKind::Picture, a.current(Step::Picture)),
        Want::Video => (FilmRefKind::Video, a.current(Step::Video)),
        Want::Music => (FilmRefKind::Audio, a.current(Step::Music)),
        _ => (FilmRefKind::Picture, a.current(Step::Picture)),
    };
    let Some(rel) = rel else {
        studio.toast("That asset has no file to pin yet.", true);
        return;
    };
    let path = lib.abs(a, rel);
    let tag = studio.video.films.info.pin_ref(&a.name, kind, &a.name, Some(a.id.clone()), path);
    keep(studio);
    studio.toast(format!("Pinned @{tag} to film references"), false);
}

/// Use a picture asset as the selected story shot's Start frame (switching the shot to Start/End frame mode).
pub(crate) fn use_asset_as_start_frame(studio: &mut Studio, a: &Asset) {
    let Some(rel) = a.current(Step::Picture) else { return };
    let path = studio.runner.library().abs(a, rel);
    let Some(cid) = studio.video.films.selected_clip.clone() else {
        studio.toast("Select a shot on V1 first.", true);
        return;
    };
    if let Some(c) = studio.video.films.info.clips.iter_mut().find(|c| c.id == cid) {
        c.gen_mode = ShotGenMode::Frames;
        c.start_frame = Some(FrameSource::File { path, label: a.name.clone() });
        studio.video.films.tab = FilmTab::Shot;
        keep(studio);
        studio.toast(format!("Set \"{}\" as Start frame", a.name), false);
    }
}

/// Format seconds as `M:SS.t`.
pub(crate) fn clock(t: f64) -> String {
    let t = t.max(0.0);
    format!("{}:{:04.1}", (t / 60.0) as u64, t % 60.0)
}

/// Format linear volume gain (0.0..=1.5) as dB text.
pub(crate) fn vol_db(v: f32) -> String {
    if v <= 0.005 {
        "-∞ dB".into()
    } else {
        let db = 20.0 * v.log10();
        format!("{}{db:.1} dB", if db >= 0.0 { "+" } else { "" })
    }
}

/// Gallery picker modal for Films (pick a Start/End frame picture, a `@cast` ref, or a track clip).
pub(crate) fn picker_window(ctx: &egui::Context, studio: &mut Studio) {
    let Some(pick) = studio.video.films.picking.clone() else { return };
    let target_kind = match &pick {
        FilmPick::TrackClip(tid) => studio.video.films.info.tracks.iter().find(|t| t.id == *tid).map(|t| t.kind),
        _ => None,
    };
    let title = match &pick {
        FilmPick::Frame { start: true, .. } => "Pick Start frame from Gallery".to_string(),
        FilmPick::Frame { start: false, .. } => "Pick End frame from Gallery".to_string(),
        FilmPick::CastRef => "Pin @reference from Gallery".to_string(),
        FilmPick::TrackClip(tid) => {
            let tlabel = studio
                .video
                .films
                .info
                .tracks
                .iter()
                .find(|t| t.id == *tid)
                .map(|t| format!("{} ({})", t.code, t.name))
                .unwrap_or_else(|| "track".into());
            format!("Add media to {tlabel}")
        }
    };
    let lib = studio.runner.library();
    let items: Vec<(Asset, PathBuf, Option<PathBuf>)> = studio
        .assets
        .iter()
        .filter_map(|a| match &pick {
            FilmPick::Frame { .. } => {
                let rel = a.current(Step::Picture)?;
                let p = lib.abs(a, rel);
                Some((a.clone(), p.clone(), Some(p)))
            }
            FilmPick::CastRef => match a.want {
                Want::Picture => {
                    let p = lib.abs(a, a.current(Step::Picture)?);
                    Some((a.clone(), p.clone(), Some(p)))
                }
                Want::Video => {
                    let p = lib.abs(a, a.current(Step::Video)?);
                    let poster = super::poster(&p);
                    Some((a.clone(), p, poster))
                }
                Want::Music => {
                    let p = lib.abs(a, a.current(Step::Music)?);
                    Some((a.clone(), p, None))
                }
                _ => None,
            },
            FilmPick::TrackClip(_) => match (a.want, target_kind) {
                (Want::Picture, Some(TrackKind::Video) | None) => {
                    let p = lib.abs(a, a.current(Step::Picture)?);
                    Some((a.clone(), p.clone(), Some(p)))
                }
                (Want::Video, _) => {
                    let p = lib.abs(a, a.current(Step::Video)?);
                    let poster = super::poster(&p);
                    Some((a.clone(), p, poster))
                }
                (Want::Music, Some(TrackKind::Audio) | None) => {
                    let p = lib.abs(a, a.current(Step::Music)?);
                    Some((a.clone(), p, None))
                }
                _ => None,
            },
        })
        .collect();

    let mut close = false;
    let mut chosen: Option<(Asset, PathBuf)> = None;
    let frame = egui::Frame::new().fill(*PANEL).stroke(Stroke::new(1.0, *LINE)).corner_radius(16).inner_margin(Margin::same(20));
    let modal = egui::Modal::new("film-picker".into()).backdrop_color(theme::BACKDROP).frame(frame).show(ctx, |ui| {
        let w = 680f32.min(ctx.content_rect().width() - 80.0);
        ui.set_width(w);
        ui.horizontal(|ui| {
            ui.label(theme::bold(title, 16.0));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                close |= theme::icon_button(ui, icon::X, false, "Close (Esc)").clicked();
            });
        });
        ui.add_space(8.0);
        if items.is_empty() {
            ui.label(theme::weak("Nothing matching in the Gallery yet."));
        } else {
            let cols = 4usize;
            let gap = 8.0;
            let card_w = ((w - gap * (cols as f32 - 1.0) - 8.0) / cols as f32).floor();
            egui::ScrollArea::vertical().max_height(420.0).show(ui, |ui| {
                for row in items.chunks(cols) {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = gap;
                        for (a, path, preview) in row {
                            let (r, resp) = ui.allocate_exact_size(vec2(card_w, card_w * 0.72 + 26.0), Sense::click());
                            ui.painter().rect_filled(r, 8, if resp.hovered() { *CARD_HI } else { *CARD });
                            let pic_r = Rect::from_min_size(r.min + vec2(4.0, 4.0), vec2(card_w - 8.0, card_w * 0.72 - 6.0));
                            if let Some(t) = preview.as_ref().and_then(|p| thumb(ctx, &mut studio.textures, p, 256)) {
                                crate::ui::picture_in(ui, &t, pic_r, false);
                            } else {
                                ui.painter().rect_filled(pic_r, 6, *theme::SIDE);
                                let glyph = if a.want == Want::Music { icon::MUSIC_NOTES } else { icon::FILM_STRIP };
                                ui.painter().text(
                                    pic_r.center(),
                                    egui::Align2::CENTER_CENTER,
                                    glyph,
                                    egui::FontId::proportional(20.0),
                                    *TEXT3,
                                );
                            }
                            ui.painter().text(
                                egui::pos2(r.min.x + 6.0, r.max.y - 12.0),
                                egui::Align2::LEFT_CENTER,
                                truncate(&a.name, 18),
                                theme::medium(11.5),
                                *TEXT,
                            );
                            if resp.clicked() {
                                chosen = Some((a.clone(), path.clone()));
                            }
                        }
                    });
                    ui.add_space(gap);
                }
            });
        }
    });
    if modal.should_close() || close {
        studio.video.films.picking = None;
    }
    if let Some((a, path)) = chosen {
        studio.video.films.picking = None;
        match pick {
            FilmPick::Frame { clip_id, start } => {
                if let Some(c) = studio.video.films.info.clips.iter_mut().find(|c| c.id == clip_id) {
                    let src = FrameSource::File { path, label: a.name };
                    if start {
                        c.start_frame = Some(src);
                    } else {
                        c.end_frame = Some(src);
                    }
                    keep(studio);
                }
            }
            FilmPick::CastRef => pin_asset_as_ref(studio, &a),
            FilmPick::TrackClip(tid) => add_asset_to_track(studio, &a, Some(&tid)),
        }
    }
}

/// Handle a file picked via native file dialog for a film frame or reference.
pub(crate) fn file_picked(studio: &mut Studio, clip_id: Option<String>, start: bool, path: PathBuf) {
    let label = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "file".into());
    if let Some(cid) = clip_id {
        if let Some(c) = studio.video.films.info.clips.iter_mut().find(|c| c.id == cid) {
            let src = FrameSource::File { path, label };
            if start {
                c.start_frame = Some(src);
            } else {
                c.end_frame = Some(src);
            }
            keep(studio);
        }
    } else {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let kind = if ["wav", "flac", "mp3", "ogg", "opus", "m4a"].contains(&ext.as_str()) {
            FilmRefKind::Audio
        } else if super::CLIPS.contains(&ext.as_str()) {
            FilmRefKind::Video
        } else {
            FilmRefKind::Picture
        };
        let tag = studio.video.films.info.pin_ref(&label, kind, &label, None, path);
        keep(studio);
        studio.toast(format!("Pinned @{tag} to film references"), false);
    }
}

/// Draw the film's rendered cuts under the right-hand Versions tab when `VideoPanel::Films` is open.
pub(crate) fn versions(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let Some(a) = open(studio) else {
        ui.label(theme::weak("Open or create a film to see its rendered versions."));
        return;
    };
    let lib = studio.runner.library();
    let list: Vec<(usize, PathBuf)> =
        a.step(Step::Video).map(|s| s.versions.iter().enumerate().map(|(i, v)| (i, lib.abs(&a, v))).collect()).unwrap_or_default();
    let current = a.step(Step::Video).and_then(|s| s.current);
    ui.label(theme::weak(format!("{}  ·  {} render{}", truncate(&a.name, 26), list.len(), if list.len() == 1 { "" } else { "s" })));
    ui.add_space(4.0);
    if list.is_empty() {
        ui.label(theme::weak("No rendered cuts yet. Press Render film… to export your first cut."));
        return;
    }
    egui::ScrollArea::vertical().id_salt("film-versions").auto_shrink([false, false]).show(ui, |ui| {
        for (i, path) in list.iter().rev() {
            let rec = studio.meta.record(path);
            let num = a.step(Step::Video).map_or(i + 1, |s| s.number(*i));
            let is_cur = current == Some(*i);
            egui::Frame::new()
                .fill(if is_cur { *theme::PICKED } else { *CARD })
                .corner_radius(10)
                .stroke(Stroke::new(1.0, if is_cur { *ACCENT } else { *LINE }))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        if let Some(t) = super::poster(path).and_then(|p| thumb(ctx, &mut studio.textures, &p, 128)) {
                            let (r, _) = ui.allocate_exact_size(vec2(64.0, 38.0), Sense::hover());
                            crate::ui::picture_in(ui, &t, r, false);
                        }
                        ui.vertical(|ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(format!("v{num}")).font(theme::semibold(13.0)).color(*TEXT));
                                if is_cur {
                                    ui.label(RichText::new(icon::STAR).size(11.0).color(*ACCENT));
                                }
                            });
                            if let Some(r) = &rec {
                                let secs = r.settings["seconds"].as_f64().unwrap_or(0.0);
                                let w = r.settings["width"].as_u64().unwrap_or(0);
                                let h = r.settings["height"].as_u64().unwrap_or(0);
                                ui.label(theme::weak(format!("{} · {w}×{h}", clock(secs))));
                            }
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if theme::icon_button(ui, icon::ARROW_SQUARE_OUT, false, "Open rendered video").clicked() {
                                crate::ui::open_path(path);
                            }
                        });
                    });
                });
            ui.add_space(6.0);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use artlab_core::Settings;

    fn test_studio(dir: &std::path::Path) -> Studio {
        let s = Settings { library_dir: dir.join("lib"), models_dir: dir.join("models"), ..Default::default() };
        let cfg = dir.join("settings.json");
        s.save_to(&cfg).unwrap();
        Studio::for_test(cfg).unwrap()
    }

    fn run_frame(ctx: &egui::Context, studio: &mut Studio, events: Vec<egui::Event>) {
        let input =
            egui::RawInput { screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, vec2(1600.0, 960.0))), events, ..Default::default() };
        let mut out = ctx.run_ui(input, |ui| {
            egui::Panel::left("test-film-left").exact_size(368.0).show(ui, |ui| {
                left_panel(ui, studio, ctx);
            });
            let central = ui.available_rect_before_wrap();
            ui.scope_builder(egui::UiBuilder::new().max_rect(central), |ui| {
                stage(ui, studio, ctx, central);
            });
            picker_window(ctx, studio);
            render_window(ctx, studio);
        });
        out.textures_delta.clear();
    }

    fn click_at(ctx: &egui::Context, studio: &mut Studio, pos: egui::Pos2) {
        run_frame(ctx, studio, vec![egui::Event::PointerMoved(pos)]);
        run_frame(
            ctx,
            studio,
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: true, modifiers: egui::Modifiers::NONE },
            ],
        );
        run_frame(
            ctx,
            studio,
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: false, modifiers: egui::Modifiers::NONE },
            ],
        );
    }

    #[test]
    fn film_shots_and_tracks_create_rename_move_delete_and_render_ui() {
        let dir = tempfile::tempdir().unwrap();
        let mut studio = test_studio(dir.path());
        create_new(&mut studio, "Windward Test");
        assert!(studio.video.films.open.is_some());
        assert_eq!(studio.video.films.info.story_shot_indices().len(), 1);

        // Add second & third shots, verify deletion closes gap cleanly.
        let s2 = studio.video.films.info.add_planned_shot(ShotGenMode::Frames, Some("Shot 2"), "Dock", 5.0);
        let s3 = studio.video.films.info.add_planned_shot(ShotGenMode::Continue, Some("Shot 3"), "Airship", 4.0);
        keep(&mut studio);
        assert_eq!(studio.video.films.info.story_shot_indices().len(), 3);
        remove_clip(&mut studio, &s2);
        assert_eq!(studio.video.films.info.story_shot_indices().len(), 2);
        let s3_clip = studio.video.films.info.clips.iter().find(|c| c.id == s3).unwrap();
        assert!((s3_clip.start - 5.0).abs() < 0.05, "gap closed after deleting Shot 2: got {}", s3_clip.start);

        // Add, rename, reorder, and remove tracks, and persist through sync().
        let a4 = studio.video.films.info.add_track(TrackKind::Audio, Some("Foley"));
        assert!(studio.video.films.info.rename_track(&a4, "Wind & Ropes"));
        keep(&mut studio);
        sync(&mut studio);
        assert_eq!(studio.video.films.info.tracks.iter().find(|t| t.id == a4).unwrap().name, "Wind & Ropes");
        remove_track(&mut studio, &a4);
        assert!(studio.video.films.info.tracks.iter().all(|t| t.id != a4));
        // Primary story track V1 stays protected.
        remove_track(&mut studio, "v1");
        assert!(studio.video.films.info.tracks.iter().any(|t| t.id == "v1"));

        // Run real egui frames for both tabs + render modal and verify interactive track clicks work!
        let ctx = egui::Context::default();
        theme::apply(&ctx);
        for tab in [FilmTab::Shot, FilmTab::Film] {
            studio.video.films.tab = tab;
            run_frame(&ctx, &mut studio, Vec::new());
            run_frame(&ctx, &mut studio, Vec::new());
        }

        // Verify the V2 track header trash button actually receives a real pointer click (not stolen by row_resp!).
        // Layout math for 1600x960: left panel = 368px; stage area starts at x = 368 + 16 = 384;
        // header = 34px + 8px gap + stage_h (380) + 8px gap = tl_r.min.y = 12 + 34 + 8 + 380 + 8 = 442;
        // toolbar = 36px + 1px line + ruler = 24px => first track (V2) row starts at y = 503;
        // track header right edge = 384 + 224 = 608; inner right edge = 600; trash button is rightmost (x ~ 591, y ~ 516).
        let tracks_before = studio.video.films.info.tracks.len();
        assert!(studio.video.films.info.tracks.iter().any(|t| t.id == "v2"));
        // Also test clicking the pencil (rename) icon just to the left of trash (x ~ 571, y ~ 516).
        click_at(&ctx, &mut studio, egui::pos2(571.0, 516.0));
        assert_eq!(
            studio.video.films.renaming_track.as_ref().map(|(id, _)| id.as_str()),
            Some("v2"),
            "clicking V2 pencil icon must open inline track rename (check header click priority/coordinates)"
        );
        // Cancel rename with Escape, then click V2 trash icon at (591, 516) to verify track removal.
        run_frame(
            &ctx,
            &mut studio,
            vec![egui::Event::Key {
                key: egui::Key::Escape,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
        );
        assert!(studio.video.films.renaming_track.is_none(), "Escape should cancel inline track rename");

        click_at(&ctx, &mut studio, egui::pos2(591.0, 516.0));
        assert_eq!(studio.video.films.info.tracks.len(), tracks_before - 1, "clicking V2 trash icon must remove the V2 track");
        assert!(studio.video.films.info.tracks.iter().all(|t| t.id != "v2"));
    }

    #[test]
    fn preview_stage_splitter_resizes_and_double_click_resets() {
        let dir = tempfile::tempdir().unwrap();
        let mut studio = test_studio(dir.path());
        create_new(&mut studio, "Resize Test");

        let ctx = egui::Context::default();
        theme::apply(&ctx);
        run_frame(&ctx, &mut studio, Vec::new());
        assert!(studio.video.films.stage_ratio.is_none());

        // On 1600x960, header ends at y = 46, body_top = 54, default stage_h = 380 => splitter center is y = 438.
        let start = egui::pos2(900.0, 438.0);
        let drag_down = egui::pos2(900.0, 610.0);
        run_frame(&ctx, &mut studio, vec![egui::Event::PointerMoved(start)]);
        run_frame(
            &ctx,
            &mut studio,
            vec![
                egui::Event::PointerMoved(start),
                egui::Event::PointerButton {
                    pos: start,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        run_frame(&ctx, &mut studio, vec![egui::Event::PointerMoved(drag_down)]);
        run_frame(
            &ctx,
            &mut studio,
            vec![
                egui::Event::PointerMoved(drag_down),
                egui::Event::PointerButton {
                    pos: drag_down,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        let bigger = studio.video.films.stage_ratio.expect("dragging splitter must set stage_ratio");
        assert!(bigger > 0.55, "dragging splitter down should enlarge preview beyond default: got {bigger}");

        // Double-click at the new splitter position resets to default.
        let new_split_y = 54.0 + 894.0 * bigger + 4.0;
        let reset_pos = egui::pos2(900.0, new_split_y);
        click_at(&ctx, &mut studio, reset_pos);
        click_at(&ctx, &mut studio, reset_pos);
        assert!(studio.video.films.stage_ratio.is_none(), "double-clicking splitter should reset preview size");
    }

    #[test]
    fn film_audio_plan_respects_grouped_clip_audio_and_track_mute_solo() {
        let dir = tempfile::tempdir().unwrap();
        let mut studio = test_studio(dir.path());
        create_new(&mut studio, "Audio Mix Test");

        let shot_path = dir.path().join("shot1.mp4");
        let music_path = dir.path().join("score.wav");
        let sfx_path = dir.path().join("wind.wav");

        // Configure shot 1 on V1 with a concrete file and auto-group its audio clip onto A1.
        let s1_id = studio.video.films.info.clips[0].id.clone();
        studio.video.films.info.clips[0].file = Some(shot_path.clone());
        studio.video.films.info.clips[0].volume = 0.8;
        let a1_clip_id = studio.video.films.info.ensure_clip_audio(&s1_id).expect("paired audio clip on A1");
        assert_eq!(
            studio.video.films.info.clips.iter().find(|c| c.id == s1_id).unwrap().group_id,
            studio.video.films.info.clips.iter().find(|c| c.id == a1_clip_id).unwrap().group_id
        );

        // Add music on A3 and SFX on A2.
        let m_id = studio.video.films.info.next_id("c");
        studio.video.films.info.clips.push(artlab_core::films::FilmClip {
            id: m_id,
            track_id: "a3".into(),
            kind: ClipKind::Music,
            name: "Score".into(),
            start: 0.0,
            duration: 10.0,
            file: Some(music_path.clone()),
            volume: 0.6,
            duck: true,
            looped: true,
            ..Default::default()
        });
        let sfx_id = studio.video.films.info.next_id("c");
        studio.video.films.info.clips.push(artlab_core::films::FilmClip {
            id: sfx_id,
            track_id: "a2".into(),
            kind: ClipKind::Audio,
            name: "Wind".into(),
            start: 1.0,
            duration: 4.0,
            file: Some(sfx_path.clone()),
            volume: 0.5,
            ..Default::default()
        });

        // All 3 audio clips present initially (shot audio on A1 with A1 default track volume 0.95 => 0.8 * 0.95 = 0.76).
        let plan = build_audio_plan(&studio);
        assert_eq!(plan.len(), 3);
        assert!(plan.iter().any(|c| c.path == shot_path && c.is_voice && (c.volume - 0.76).abs() < 1e-3));
        // A3 default track volume is 0.55 => effective volume 0.6 * 0.55 = 0.33.
        assert!(plan.iter().any(|c| c.path == music_path && c.duck && c.looped && (c.volume - 0.33).abs() < 1e-3));
        assert!(plan.iter().any(|c| c.path == sfx_path));

        // Muting A1 (or a track group containing A1) excludes the grouped shot audio from the plan.
        let tg = studio.video.films.info.group_tracks(&["v1".into(), "a1".into()], Some("Shot Group")).unwrap();
        studio.video.films.info.set_track_group_muted(&tg, true);
        let plan = build_audio_plan(&studio);
        assert!(!plan.iter().any(|c| c.path == shot_path));
        assert_eq!(plan.len(), 2);
        studio.video.films.info.set_track_group_muted(&tg, false);

        // Soloing A3 excludes A1 and A2.
        studio.video.films.info.tracks.iter_mut().find(|t| t.id == "a3").unwrap().solo = true;
        let plan = build_audio_plan(&studio);
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].path, music_path);

        // Removing Shot 1 also removes its grouped audio clip on A1.
        remove_clip(&mut studio, &s1_id);
        assert!(studio.video.films.info.clips.iter().all(|c| c.id != s1_id && c.id != a1_clip_id));

        // Volume and mute toggle preserve previous non-zero volume.
        studio.video.films.set_volume(0.65);
        assert!((studio.video.films.volume - 0.65).abs() < 1e-4);
        studio.video.films.toggle_mute();
        assert!(studio.video.films.volume <= 0.001);
        studio.video.films.toggle_mute();
        assert!((studio.video.films.volume - 0.65).abs() < 1e-4);
    }

    #[test]
    fn preview_cut_boundary_selects_only_incoming_clip_and_decodes_true_initial_frame() {
        let dir = tempfile::tempdir().unwrap();
        let mut studio = test_studio(dir.path());
        create_new(&mut studio, "Initial Frame Test");

        // Create two back-to-back clips on V1: [0.0..5.0) and [5.0..10.0).
        let s1_id = studio.video.films.info.clips[0].id.clone();
        studio.video.films.info.clips[0].start = 0.0;
        studio.video.films.info.clips[0].duration = 5.0;
        let s2_id = studio.video.films.info.add_planned_shot(ShotGenMode::Text, Some("Shot 2"), "Second", 5.0);

        // At t = 0.0 => only Shot 1.
        let at0 = timeline::active_video_clips(&studio, 0.0);
        assert_eq!(at0.len(), 1);
        assert_eq!(at0[0].2.id, s1_id);

        // At exact cut boundary t = 5.0 => ONLY Shot 2 (never both Shot 1 and Shot 2!).
        let at5 = timeline::active_video_clips(&studio, 5.0);
        assert_eq!(at5.len(), 1, "at cut boundary only incoming clip should be active");
        assert_eq!(at5[0].2.id, s2_id);

        // At exact end of film t = 10.0 => Shot 2 still holds its final frame.
        let at10 = timeline::active_video_clips(&studio, 10.0);
        assert_eq!(at10.len(), 1);
        assert_eq!(at10[0].2.id, s2_id);

        // Verify real FFmpeg decoding returns true frame 0 (red) and never skips to later frames (blue).
        if !artlab_engines::video::ffmpeg::available() {
            return;
        }
        let clip_path = dir.path().join("red_then_blue.mp4");
        // Frame 0 is red; frames 1..23 are blue (1 second @ 24 fps).
        let red_png = dir.path().join("f000.png");
        let blue_png = dir.path().join("blue.png");
        image::RgbaImage::from_pixel(64, 64, image::Rgba([240, 20, 20, 255])).save(&red_png).unwrap();
        image::RgbaImage::from_pixel(64, 64, image::Rgba([20, 40, 240, 255])).save(&blue_png).unwrap();
        let list = dir.path().join("frames.txt");
        let mut concat = format!("file '{}'\nduration 0.0416667\n", red_png.display());
        for _ in 1..24 {
            concat.push_str(&format!("file '{}'\nduration 0.0416667\n", blue_png.display()));
        }
        concat.push_str(&format!("file '{}'\n", blue_png.display()));
        std::fs::write(&list, concat).unwrap();
        let st = std::process::Command::new(artlab_engines::video::ffmpeg::program("ffmpeg"))
            .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i"])
            .arg(&list)
            .args(["-r", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p"])
            .arg(&clip_path)
            .status()
            .unwrap();
        assert!(st.success(), "ffmpeg should create test clip");

        let ctx = egui::Context::default();
        let mut cache = preview::FilmPreviewCache::new();
        let mut got_ready = false;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let mut out = ctx.run_ui(egui::RawInput::default(), |_ui| {
                if let preview::PreviewFrame::Ready(_) = cache.frame_at(&ctx, &clip_path, 0.0) {
                    got_ready = true;
                }
            });
            for deltas in out.textures_delta.set.values() {
                for delta in deltas {
                    if let egui::ImageData::Color(img) = &delta.image
                        && img.size == [64, 64]
                    {
                        let px = img.pixels[img.pixels.len() / 2];
                        assert!(
                            px.r() > 150 && px.b() < 100,
                            "initial frame at t=0.0 must be red frame 0, got rgba=({}, {}, {}, {})",
                            px.r(),
                            px.g(),
                            px.b(),
                            px.a()
                        );
                    }
                }
            }
            out.textures_delta.clear();
            if got_ready {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(got_ready, "FilmPreviewCache should decode and settle frame 0");
    }

    #[test]
    fn audio_spectrum_spans_full_multi_minute_track_and_respects_source_length() {
        let px = 34.0f32;
        // 150s (2.5-minute) track at default zoom => 5100 px wide (old 240-bar cap cut off at ~28.2s / 960 px).
        let r = Rect::from_min_size(egui::pos2(0.0, 0.0), vec2(150.0 * px, 50.0));
        let wave = audio::AudioWave { duration: 150.0, peaks: (0..3750).map(|i| if i > 3000 { 0.9 } else { 0.3 }).collect() };

        // Full range: bars must extend past 30s all the way to ~150s.
        let bars = timeline::audio_bar_layout(r, 0.0..=r.max.x, px, 0.0, false, 1.0, Some(&wave), Some(150.0), "m1");
        assert!(bars.len() > 1200, "expected >1200 bars across 150s track, got {}", bars.len());
        let last_sec = bars.last().unwrap().0 / px;
        assert!(last_sec > 149.0, "spectrum must span full 150s track, stopped at {last_sec:.1}s");

        // Viewport culling: scrolling to 120s..150s only builds bars in that window and uses the louder tail peaks.
        let tail_bars = timeline::audio_bar_layout(r, (120.0 * px)..=(150.0 * px), px, 0.0, false, 1.0, Some(&wave), Some(150.0), "m1");
        assert!(!tail_bars.is_empty() && tail_bars.len() < 300, "expected culled window, got {}", tail_bars.len());
        assert!(tail_bars.first().unwrap().0 >= 119.5 * px);
        assert!(tail_bars.last().unwrap().0 / px > 149.0);
        let early_h = bars[10].1;
        let late_h = tail_bars[tail_bars.len() / 2].1;
        assert!(late_h > early_h * 1.5, "real waveform peaks should reflect louder 120..150s section ({late_h} vs {early_h})");

        // Unlooped clip extended to 180s with a 120s source stops drawing bars at 120s; looped clip draws all 180s.
        let long_r = Rect::from_min_size(egui::pos2(0.0, 0.0), vec2(180.0 * px, 50.0));
        let wave_120 = audio::AudioWave { duration: 120.0, peaks: vec![0.6; 3000] };
        let unlooped = timeline::audio_bar_layout(long_r, 0.0..=long_r.max.x, px, 0.0, false, 1.0, Some(&wave_120), Some(120.0), "m2");
        let unlooped_end = unlooped.last().unwrap().0 / px;
        assert!(unlooped_end <= 120.1 && unlooped_end > 119.0, "unlooped bars should stop at 120s, got {unlooped_end:.1}s");

        let looped = timeline::audio_bar_layout(long_r, 0.0..=long_r.max.x, px, 0.0, true, 1.0, Some(&wave_120), Some(120.0), "m2");
        let looped_end = looped.last().unwrap().0 / px;
        assert!(looped_end > 179.0, "looped bars should continue to 180s, got {looped_end:.1}s");
    }

    #[test]
    fn adding_music_asset_uses_real_song_duration() {
        let dir = tempfile::tempdir().unwrap();
        let mut studio = test_studio(dir.path());
        create_new(&mut studio, "Music Length Test");

        let lib = studio.runner.library();
        let mut song = lib.create(artlab_core::Have::Idea, Want::Music, "Long Score", "epic strings", 1, vec![Step::Music]).unwrap();
        let rel = lib.next_version_path(&song, Step::Music, ".wav");
        let wav_path = lib.abs(&song, &rel);
        // Write a tiny valid WAV header and a provenance sidecar reporting 135.4 seconds.
        artlab_core::sound::Sound { rate: 48_000, channels: 2, samples: vec![0.1; 4800] }.write(&wav_path, 16, &[]).unwrap();
        let rec = artlab_core::provenance::Record::new(
            "music",
            "test",
            artlab_core::provenance::FileRef::of(&wav_path).unwrap(),
            &[],
            serde_json::json!({ "seconds": 135.4 }),
        );
        rec.write().unwrap();
        lib.set_step(&mut song, Step::Music, artlab_core::StepState::Done, Some(rel), Some(1.0)).unwrap();
        studio.refresh_assets();

        add_asset_to_film(&mut studio, &song);
        let clip = studio.video.films.info.clips.iter().find(|c| c.kind == ClipKind::Music).expect("music clip added");
        assert!((clip.duration - 135.4).abs() < 0.15, "expected real 135.4s duration, got {}", clip.duration);
    }

    #[test]
    fn source_end_state_and_magnetic_snap_cover_within_end_past_and_looped() {
        use timeline::{SourceEndState, snap_trim_right_duration, source_end_state};

        // 120s source, trimmed 10s in => 110s available.
        assert_eq!(source_end_state(45.0, 10.0, 120.0, false), SourceEndState::Within { avail: 110.0 });
        assert_eq!(source_end_state(110.0, 10.0, 120.0, false), SourceEndState::AtEnd { avail: 110.0 });
        match source_end_state(118.5, 10.0, 120.0, false) {
            SourceEndState::PastEnd { avail, over } => {
                assert!((avail - 110.0).abs() < 1e-6);
                assert!((over - 8.5).abs() < 1e-6);
            }
            other => panic!("expected PastEnd, got {other:?}"),
        }

        // Looped 30s source extended to 60s (exact 2nd seam) and 75s (mid 3rd pass).
        assert_eq!(source_end_state(60.0, 0.0, 30.0, true), SourceEndState::Looped { src_dur: 30.0, avail: 30.0, loops: 2, on_seam: true });
        assert_eq!(
            source_end_state(75.0, 0.0, 30.0, true),
            SourceEndState::Looped { src_dur: 30.0, avail: 30.0, loops: 3, on_seam: false }
        );

        // Magnetic snap at 34 px/s (~0.29s snap window): snaps within window, passes freely outside.
        assert!((snap_trim_right_duration(109.85, 10.0, Some(120.0), false, 34.0) - 110.0).abs() < 1e-6);
        assert!((snap_trim_right_duration(110.2, 10.0, Some(120.0), false, 34.0) - 110.0).abs() < 1e-6);
        assert!((snap_trim_right_duration(112.0, 10.0, Some(120.0), false, 34.0) - 112.0).abs() < 1e-6);
        // Looped snap onto 2nd loop seam (60.0s).
        assert!((snap_trim_right_duration(59.85, 0.0, Some(30.0), true, 34.0) - 60.0).abs() < 1e-6);
        // Finite-less clip (Title/Picture) never snaps.
        assert!((snap_trim_right_duration(19.8, 0.0, None, false, 34.0) - 19.8).abs() < 1e-6);
    }

    #[test]
    fn resizing_audio_clip_snaps_to_source_end_and_renders_end_indicators() {
        let dir = tempfile::tempdir().unwrap();
        let mut studio = test_studio(dir.path());
        create_new(&mut studio, "Resize End Test");

        // Create a 10.0s music asset, add it, and trim its initial duration to 5.0s at start=2.0s.
        let lib = studio.runner.library();
        let mut song = lib.create(artlab_core::Have::Idea, Want::Music, "Cue", "ambient pad", 1, vec![Step::Music]).unwrap();
        let rel = lib.next_version_path(&song, Step::Music, ".wav");
        let wav_path = lib.abs(&song, &rel);
        artlab_core::sound::Sound { rate: 48_000, channels: 2, samples: vec![0.2; 4800] }.write(&wav_path, 16, &[]).unwrap();
        artlab_core::provenance::Record::new(
            "music",
            "test",
            artlab_core::provenance::FileRef::of(&wav_path).unwrap(),
            &[],
            serde_json::json!({ "seconds": 10.0 }),
        )
        .write()
        .unwrap();
        lib.set_step(&mut song, Step::Music, artlab_core::StepState::Done, Some(rel), Some(1.0)).unwrap();
        studio.refresh_assets();

        add_asset_to_film(&mut studio, &song);
        let clip_id = studio.video.films.info.clips.iter().find(|c| c.kind == ClipKind::Music).unwrap().id.clone();
        {
            let c = studio.video.films.info.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
            c.start = 2.0;
            c.duration = 5.0;
            c.trim_in = 0.0;
        }
        let px = studio.video.films.px_per_sec; // 34.0 px/s
        let ctx = egui::Context::default();
        theme::apply(&ctx);
        run_frame(&ctx, &mut studio, Vec::new());

        // Layout on 1600x960:
        // stage area x=384, headers=224 + 1px line => canvas_r.min.x = 609.
        // Tracks: V2(58) + V1(74) + div(5) + A1(58) + A2(58) + A3(58) starting at y = 503.
        // A3 lane y = 503 + 58 + 74 + 5 + 58 + 58 = 756..814 (center y = 785).
        // Clip spans x = 609 + 2*34 = 677 .. 609 + 7*34 = 847. Right trim handle is at x = 844, y = 785.
        let canvas_x0 = 609.0f32;
        let a3_y = 785.0f32;
        let right_edge = egui::pos2(canvas_x0 + 7.0 * px - 3.0, a3_y);
        // Drag right by +4.85s (to 9.85s, within magnetic snap of 10.0s source end).
        let near_end = egui::pos2(right_edge.x + 4.85 * px, a3_y);
        run_frame(&ctx, &mut studio, vec![egui::Event::PointerMoved(right_edge)]);
        run_frame(
            &ctx,
            &mut studio,
            vec![
                egui::Event::PointerMoved(right_edge),
                egui::Event::PointerButton {
                    pos: right_edge,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        run_frame(&ctx, &mut studio, vec![egui::Event::PointerMoved(near_end)]);
        assert!(studio.video.films.drag.is_some(), "right handle drag should be active");
        let dur_snapped = studio.video.films.info.clips.iter().find(|c| c.id == clip_id).unwrap().duration;
        assert!((dur_snapped - 10.0).abs() < 1e-6, "dragging near 10s source end must snap to 10.0s, got {dur_snapped}");

        // Continue dragging past the end (+7.0s => 12.0s) to exercise PastEnd hatch & warning indicator.
        let past_end = egui::pos2(right_edge.x + 7.0 * px, a3_y);
        run_frame(&ctx, &mut studio, vec![egui::Event::PointerMoved(past_end)]);
        let dur_past = studio.video.films.info.clips.iter().find(|c| c.id == clip_id).unwrap().duration;
        assert!((dur_past - 12.0).abs() < 0.15, "dragging past snap window should extend to ~12.0s, got {dur_past}");

        run_frame(
            &ctx,
            &mut studio,
            vec![
                egui::Event::PointerMoved(past_end),
                egui::Event::PointerButton {
                    pos: past_end,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        assert!(studio.video.films.drag.is_none());

        // Dragging the left edge leftwards when trim_in == 0.0 must stay clamped at source start (start == 2.0).
        let left_edge = egui::pos2(canvas_x0 + 2.0 * px + 3.0, a3_y);
        let too_left = egui::pos2(left_edge.x - 1.5 * px, a3_y);
        run_frame(&ctx, &mut studio, vec![egui::Event::PointerMoved(left_edge)]);
        run_frame(
            &ctx,
            &mut studio,
            vec![
                egui::Event::PointerMoved(left_edge),
                egui::Event::PointerButton {
                    pos: left_edge,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        run_frame(&ctx, &mut studio, vec![egui::Event::PointerMoved(too_left)]);
        run_frame(
            &ctx,
            &mut studio,
            vec![
                egui::Event::PointerMoved(too_left),
                egui::Event::PointerButton {
                    pos: too_left,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        let after_left = studio.video.films.info.clips.iter().find(|c| c.id == clip_id).unwrap();
        assert!((after_left.start - 2.0).abs() < 1e-6, "TrimLeft must not pull before trim_in=0, got start={}", after_left.start);
        assert!(after_left.trim_in.abs() < 1e-6);
    }

    #[test]
    fn next_shot_does_not_chain_prev_last_frame_unlike_continue() {
        let dir = tempfile::tempdir().unwrap();
        let mut studio = test_studio(dir.path());
        create_new(&mut studio, "Continue vs Next Shot");

        let ctx = egui::Context::default();
        theme::apply(&ctx);
        run_frame(&ctx, &mut studio, Vec::new());

        // Layout on 1600x960: canvas_x0 = 609; opening shot is 5s @ 34 px/s => ends at 609 + 170 = 779.
        // Ghost card starts at gx = 779 + 8 = 787, width = 118 (center x = 846).
        // V1 lane y = 503 + 58 = 561..635; ghost rect y = 567..629 (center y = 598).
        // Top button ("+ Continue"): y = 571..596 (center 583). Bottom button ("+ Next shot"): y = 600..625 (center 612).
        click_at(&ctx, &mut studio, egui::pos2(846.0, 612.0));
        assert_eq!(studio.video.films.info.story_shot_indices().len(), 2);
        let next_shot = &studio.video.films.info.clips[studio.video.films.info.story_shot_indices()[1]];
        assert_eq!(next_shot.gen_mode, ShotGenMode::Text, "+ Next shot must create a fresh Text shot");
        assert_eq!(next_shot.start_frame, None, "+ Next shot must NOT start from the previous clip's last frame");

        // Now click "+ Continue" on the ghost card after Shot 2 (ends at 10s => gx = 609 + 340 + 8 = 957, center x = 1016).
        click_at(&ctx, &mut studio, egui::pos2(1016.0, 583.0));
        assert_eq!(studio.video.films.info.story_shot_indices().len(), 3);
        let cont_shot = &studio.video.films.info.clips[studio.video.films.info.story_shot_indices()[2]];
        assert_eq!(cont_shot.gen_mode, ShotGenMode::Continue, "+ Continue must create a Continue shot");
        assert_eq!(cont_shot.start_frame, Some(FrameSource::PrevLast), "+ Continue must anchor to the previous shot's last frame");
    }
}
