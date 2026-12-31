//! Center stage for Music › Voice (docs/music-studio.md#voice-conversion):
//! - **Song & Stems Player**: full interactive waveform, transport bar (play/pause, skip back, live time, loop,
//!   volume), voice-converted badge, and all separated stems with colored seekable waveforms and position-synced
//!   A/B switching between the full song and individual stems.
//! - **Saved Voices**: library of designed & imported reusable voices with interactive waveforms, playhead, hover
//!   timestamps, inline rename, transcript/notes editing, regeneration, and one-click Convert selection.
//! - **Versions strip**: bottom strip to switch between song versions (e.g. original v1 vs voice-converted v2).

use std::path::{Path, PathBuf};

use artlab_core::plan::Step;
use artlab_core::voices::VoiceProfile;
use artlab_core::{Asset, StemsStatus};
use artlab_pipeline::music::clock;
use bevy_egui::egui;
use egui::{Align2, Color32, Margin, Rect, RichText, Sense, Stroke, pos2, vec2};

use super::voice::{TargetPick, VoiceTab, any_active_voice_task, capture_vocals_stem};
use super::{MusicTool, VoiceConvertInfo, separate, shown, task_for, wave};
use crate::state::{FilePurpose, Studio};
use crate::theme::{self, ACCENT, BG, CARD, CARD_HI, LINE, PANEL, TEXT, TEXT2, TEXT3, WARN, icon};

/// One separated stem resolved to an absolute WAV path on disk.
struct StemItem {
    key: String,
    label: String,
    path: PathBuf,
}

/// Center stage when `MusicTool::Voice` is open.
pub(super) fn stage(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, rect: Rect) {
    let area = rect.shrink2(vec2(20.0, 16.0));
    let header_r = Rect::from_min_size(area.min, vec2(area.width(), super::stage::HEADER));
    let voice_count = studio.music.voices.len();

    let open_song = shown(studio);
    let ext_vocals = studio.music.voice.external_vocals.clone();
    let has_versions_strip = ext_vocals.is_none() && open_song.is_some();

    // Top stage header.
    ui.scope_builder(egui::UiBuilder::new().max_rect(header_r).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        let title = if studio.music.voice.tab == VoiceTab::Convert { "Voice conversion" } else { "Voice designer" };
        ui.label(theme::bold(title, 15.0));
        ui.label(theme::weak(format!("{voice_count} saved voice{}", if voice_count == 1 { "" } else { "s" })));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            if theme::link(ui, icon::UPLOAD_SIMPLE, "Import audio sample…", true).clicked() {
                studio.music.voice.tab = VoiceTab::Designer;
                crate::ui::pick_file(studio, FilePurpose::VoiceSample);
            }
            if studio.music.voice.tab != VoiceTab::Designer && theme::link(ui, icon::SPARKLE, "Design a voice", true).clicked() {
                studio.music.voice.tab = VoiceTab::Designer;
            }
        });
    });

    let mut top = header_r.max.y + 8.0;
    let bottom = if has_versions_strip { area.max.y - super::stage::STRIP - 10.0 } else { area.max.y };

    // Active task progress banner (designing / importing / converting).
    if let Some((tid, tv)) = any_active_voice_task(studio) {
        let banner = Rect::from_min_size(pos2(area.min.x, top), vec2(area.width(), 54.0));
        ui.painter().rect_filled(banner, 10, *CARD);
        ui.painter().rect_stroke(banner, 10, Stroke::new(1.0, *ACCENT), egui::StrokeKind::Inside);
        ui.scope_builder(egui::UiBuilder::new().max_rect(banner.shrink2(vec2(14.0, 8.0))), |ui| {
            ui.horizontal(|ui| {
                ui.add(egui::Spinner::new().size(13.0).color(*ACCENT));
                let phase = tv.progress.as_ref().map(|p| p.phase.as_str()).unwrap_or(tv.label.as_str());
                let frac = tv.progress.as_ref().and_then(|p| p.fraction);
                let pct = frac.map(|f| format!(" · {:.0}%", f * 100.0)).unwrap_or_default();
                ui.label(RichText::new(format!("{phase}{pct}")).font(theme::semibold(12.5)).color(*TEXT));
                if let Some(eta) = tv.progress.as_ref().and_then(|p| p.eta_secs) {
                    ui.label(theme::weak(format!("· {} left", crate::ui::about(f64::from(eta)))));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if theme::link(ui, icon::X, "Cancel", true).clicked() {
                        studio.runner.cancel(tid);
                    }
                });
            });
            let frac = tv.progress.as_ref().and_then(|p| p.fraction).unwrap_or(0.05).clamp(0.0, 1.0);
            ui.add(egui::ProgressBar::new(frac).desired_height(5.0));
        });
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
        top = banner.max.y + 10.0;
    }

    let middle = Rect::from_min_max(pos2(area.min.x, top), pos2(area.max.x, bottom));
    let avail_h = middle.height().max(120.0);

    // Split middle area adaptively between the Song & Stems Player (top) and Saved Voices (bottom).
    if let Some(ext) = ext_vocals {
        let song_h = (avail_h * 0.36).clamp(168.0, 210.0).min((avail_h - 150.0).max(140.0));
        let song_r = Rect::from_min_size(middle.min, vec2(middle.width(), song_h));
        external_vocals_panel(ui, studio, ctx, &ext, song_r);
        let voices_r = Rect::from_min_max(pos2(middle.min.x, song_r.max.y + 10.0), middle.max);
        if voices_r.height() > 60.0 {
            saved_voices_panel(ui, studio, ctx, voices_r);
        }
    } else if let Some((a, Some((idx, song_path)))) = open_song.clone() {
        let stems_expanded = studio.music.voice.stems_expanded.unwrap_or(studio.music.voice.tab == VoiceTab::Convert);
        let status = a.stems_status_for(idx);
        let stems = resolve_stems(studio, &a, status.as_ref());
        let desired_h = desired_song_panel_height(stems_expanded, status.as_ref(), stems.len());
        let max_song_h = if stems_expanded { (avail_h * 0.62).max(200.0) } else { 184.0 };
        let song_h = desired_h.min(max_song_h).min((avail_h - 160.0).max(140.0));
        let song_r = Rect::from_min_size(middle.min, vec2(middle.width(), song_h));
        song_and_stems_panel(ui, studio, ctx, &a, idx, &song_path, status.as_ref(), &stems, stems_expanded, song_r);
        let voices_r = Rect::from_min_max(pos2(middle.min.x, song_r.max.y + 10.0), middle.max);
        if voices_r.height() > 60.0 {
            saved_voices_panel(ui, studio, ctx, voices_r);
        }
    } else {
        saved_voices_panel(ui, studio, ctx, middle);
    }

    // Bottom versions strip (original vs voice-converted versions, A/B switching).
    if has_versions_strip && let Some((a, file)) = open_song {
        let strip = Rect::from_min_max(pos2(area.min.x, area.max.y - super::stage::STRIP), area.max);
        let music_task = task_for(studio, &a.id);
        super::stage::versions_strip(ui, studio, ctx, &a, file.as_ref().map(|f| f.0), music_task.as_ref().map(|t| &t.1), strip);
    }
}

fn resolve_stems(studio: &Studio, a: &Asset, status: Option<&StemsStatus>) -> Vec<StemItem> {
    let use_outdated = studio.music.voice.use_outdated_stems;
    let unit = match status {
        Some(StemsStatus::Current { unit, .. }) => Some(unit.as_str()),
        Some(StemsStatus::Outdated { from_unit, .. }) if use_outdated => Some(from_unit.as_str()),
        _ => None,
    };
    let Some(unit) = unit else { return Vec::new() };
    let Some(vs) = a.stems.get(unit) else { return Vec::new() };
    let lib = studio.runner.library();
    let mut out: Vec<StemItem> = vs
        .stems
        .iter()
        .filter_map(|e| {
            let path = lib.abs(a, &e.file);
            path.is_file().then(|| StemItem { key: e.key.clone(), label: e.label.clone(), path })
        })
        .collect();
    // Always put Vocals first so it is immediately prominent in the Voice workflow.
    if let Some(pos) = out.iter().position(|s| s.key == "vocals")
        && pos != 0
    {
        let vocals = out.remove(pos);
        out.insert(0, vocals);
    }
    out
}

fn desired_song_panel_height(expanded: bool, status: Option<&StemsStatus>, shown_stems: usize) -> f32 {
    if !expanded {
        // Compact header + waveform + transport bar (gives Saved Voices maximum room on Designer).
        return 162.0;
    }
    // Header (28) + main waveform (74) + transport (40) + padding & gaps (42) = 184
    let base = 184.0;
    if shown_stems > 0 {
        let has_vocals = true; // Vocals gets a full-width card (~74px); other stems sit in 2 columns (~68px/row).
        let other = shown_stems.saturating_sub(usize::from(has_vocals));
        let other_rows = other.div_ceil(2);
        base + 28.0 + 78.0 + (other_rows as f32) * 72.0
    } else if status.is_some() {
        // Outdated banner (~50px)
        base + 62.0
    } else {
        // "Separate first" prompt (~46px)
        base + 56.0
    }
}

/// Toggle playback on a track of the open song, preserving the current playhead position when switching
/// between the full song and its stems so A/B comparison at the exact phrase is instantaneous.
fn toggle_song_track(studio: &mut Studio, target: &Path, song_tracks: &[PathBuf]) {
    let st = studio.music.player.state();
    if st.file.as_deref() == Some(target) {
        studio.music.player.toggle(target);
        return;
    }
    let same_song = st.file.as_ref().is_some_and(|cur| song_tracks.iter().any(|p| p == cur));
    let at = if same_song && st.pos > 0.05 && (st.length <= 0.0 || st.pos < st.length - 0.15) { st.pos } else { 0.0 };
    studio.music.player.load(target, true, at);
}

/// Song & Stems player panel for an open song in the Library.
#[allow(clippy::too_many_arguments)]
fn song_and_stems_panel(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    a: &Asset,
    idx: usize,
    song_path: &Path,
    status: Option<&StemsStatus>,
    stems: &[StemItem],
    expanded: bool,
    r: Rect,
) {
    ui.painter().rect_filled(r, 12, *PANEL);
    ui.painter().rect_stroke(r, 12, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);

    let inner = r.shrink2(vec2(14.0, 12.0));
    let v_num = a.step(Step::Music).map_or(idx + 1, |rec| rec.number(idx));
    let is_cur = a.step(Step::Music).and_then(|rec| rec.current) == Some(idx);
    let rec = studio.meta.record(song_path);
    let vc: Option<VoiceConvertInfo> = rec.as_ref().and_then(|r| super::voice_convert_info(&r.settings));

    // All tracks belonging to this song version for position-synced A/B switching.
    let mut song_tracks = Vec::with_capacity(stems.len() + 1);
    song_tracks.push(song_path.to_path_buf());
    for s in stems {
        song_tracks.push(s.path.clone());
    }

    let mut go_separate = false;
    let mut save_copy = false;
    let mut use_version = false;
    let mut capture_voice: Option<(String, PathBuf)> = None;
    let mut save_stem: Option<(PathBuf, String)> = None;
    let mut toggle_expanded: Option<bool> = None;

    ui.scope_builder(egui::UiBuilder::new().max_rect(inner), |ui| {
        ui.set_width(inner.width());

        // 1. Song header row: title, version, voice-converted badge, actions.
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.label(RichText::new(icon::MUSIC_NOTE).size(14.0).color(*ACCENT));
            ui.add(egui::Label::new(RichText::new(crate::ui::truncate(&a.name, 30)).font(theme::semibold(14.0)).color(*TEXT)).truncate());
            ui.label(theme::weak(format!("v{v_num}")));
            if let Some(vc) = &vc {
                egui::Frame::new()
                    .fill(*CARD)
                    .corner_radius(10)
                    .stroke(Stroke::new(1.0, *LINE))
                    .inner_margin(Margin::symmetric(8, 2))
                    .show(ui, |ui| {
                        let lbl = format!("{}  {}", icon::MICROPHONE, crate::ui::truncate(&vc.voice_name, 18));
                        ui.label(RichText::new(lbl).font(theme::medium(11.0)).color(*TEXT2)).on_hover_text(format!(
                            "Voice converted to {} ({})",
                            vc.voice_name,
                            vc.detail()
                        ));
                    });
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if theme::icon_button(ui, icon::ARROW_SQUARE_OUT, false, "Open the song WAV file").clicked() {
                    crate::ui::open_path(song_path);
                }
                if theme::icon_button(ui, icon::FLOPPY_DISK, false, "Save a copy of this version… (WAV)").clicked() {
                    save_copy = true;
                }
                if theme::icon_button(ui, icon::ARROWS_SPLIT, false, "Open in Separate to view, mix, or re-separate stems").clicked() {
                    go_separate = true;
                }
                let star_hint = if is_cur { "In use: the Gallery card plays this version" } else { "Use this version" };
                if theme::icon_button(ui, icon::STAR, is_cur, star_hint).clicked() && !is_cur {
                    use_version = true;
                }
                let stems_lbl = match status {
                    Some(StemsStatus::Current { count, .. }) => {
                        if expanded {
                            format!("Hide stems ({count})")
                        } else {
                            format!("Show stems ({count})")
                        }
                    }
                    Some(StemsStatus::Outdated { count, .. }) => {
                        if expanded {
                            format!("Hide stems ({count} old)")
                        } else {
                            format!("Show stems ({count} old)")
                        }
                    }
                    None => {
                        if expanded {
                            "Compact".into()
                        } else {
                            "Expand".into()
                        }
                    }
                };
                if theme::chip(ui, &stems_lbl, expanded).clicked() {
                    toggle_expanded = Some(!expanded);
                }
            });
        });

        ui.add_space(6.0);

        // 2. Full song interactive waveform.
        let wave_h = if expanded { 70.0 } else { 52.0 };
        let (wr, _) = ui.allocate_exact_size(vec2(ui.available_width(), wave_h), Sense::hover());
        draw_main_waveform(ui, studio, ctx, song_path, wr, &song_tracks, vc.as_ref());

        ui.add_space(6.0);

        // 3. Full transport bar (Play/Pause, Skip Back, active track indicator, time, Loop, Volume).
        let active_label = active_track_label(studio, song_path, stems);
        transport_bar(ui, studio, ctx, song_path, &song_tracks, &active_label);

        // 4. Stems section (when expanded).
        if expanded {
            ui.add_space(8.0);
            stems_section(
                ui,
                studio,
                ctx,
                a,
                v_num,
                status,
                stems,
                &song_tracks,
                vc.as_ref(),
                &mut go_separate,
                &mut capture_voice,
                &mut save_stem,
            );
        }
    });

    if let Some(exp) = toggle_expanded {
        studio.music.voice.stems_expanded = Some(exp);
    }
    if use_version {
        crate::ws::image::use_version(studio, a, Step::Music, idx);
    }
    if save_copy {
        super::finish::save_copy(studio, song_path);
    }
    if go_separate {
        studio.music.separate.external = None;
        studio.music.separate.show_source = false;
        studio.music.tool = MusicTool::Separate;
    }
    if let Some((unit, vp)) = capture_voice {
        capture_vocals_stem(studio, a, &unit, &vp);
    }
    if let Some((src, name)) = save_stem {
        crate::ui::pick_file(studio, FilePurpose::SaveAs { src, name, filter: ("WAV", &["wav"]) });
    }
}

/// Interactive main waveform with seconds grid, playhead, hover cursor + timestamp, and click/drag seek.
fn draw_main_waveform(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    path: &Path,
    r: Rect,
    song_tracks: &[PathBuf],
    vc: Option<&VoiceConvertInfo>,
) {
    ui.painter().rect_filled(r, 8, *BG);
    let state = studio.music.player.state();
    let here = state.file.as_deref() == Some(path);
    if here {
        ui.painter().rect_stroke(r, 8, Stroke::new(1.0, theme::faded(*ACCENT, 0.7)), egui::StrokeKind::Inside);
    }
    let resp = ui.interact(r, ui.id().with(("voice-song-wave", path)), Sense::click_and_drag());
    let Some(w) = studio.music.waves.ready(path, ctx) else {
        ui.painter().text(r.center(), Align2::CENTER_CENTER, "Reading waveform …", egui::FontId::proportional(11.5), *TEXT3);
        return;
    };
    let length = w.seconds.max(0.001);
    let pos = if here { state.pos } else { 0.0 };
    let x_of = |t: f64| r.min.x + (t / length).clamp(0.0, 1.0) as f32 * r.width();
    let t_of = |x: f32| ((x - r.min.x) / r.width().max(1.0)).clamp(0.0, 1.0) as f64 * length;

    // Seconds grid lines.
    let step = [1.0, 5.0, 10.0, 15.0, 30.0, 60.0].into_iter().find(|s| length / s <= 12.0).unwrap_or(120.0);
    let mut t = step;
    while t < length {
        let x = x_of(t);
        ui.painter().line_segment([pos2(x, r.min.y), pos2(x, r.max.y)], Stroke::new(1.0, theme::faded(*LINE, 0.45)));
        ui.painter().text(pos2(x + 3.0, r.max.y - 2.0), Align2::LEFT_BOTTOM, clock(t), egui::FontId::proportional(9.5), *TEXT3);
        t += step;
    }

    let played = here.then_some((pos / length) as f32);
    wave::draw(ui.painter(), r.shrink2(vec2(6.0, 10.0)), &w.peaks, played, *ACCENT, theme::faded(*TEXT2, 0.7));

    // Track tag in top-left corner of the main waveform.
    let tag = match vc {
        Some(v) if !v.mixed => "Vocals only (converted)",
        Some(_) => "Full mix (converted)",
        None => "Full song",
    };
    let tg = ui.painter().layout_no_wrap(tag.into(), egui::FontId::proportional(10.0), if here { *ACCENT } else { *TEXT3 });
    let pill = Rect::from_min_size(r.min + vec2(6.0, 4.0), tg.size() + vec2(10.0, 4.0));
    ui.painter().rect_filled(pill, 4, theme::faded(*PANEL, 0.85));
    ui.painter().galley(pill.min + vec2(5.0, 2.0), tg, if here { *ACCENT } else { *TEXT3 });

    // Playhead (also show a ghost playhead when playing one of this song's stems so alignment stays obvious!).
    let same_song_other = !here && state.file.as_ref().is_some_and(|cur| song_tracks.iter().any(|p| p == cur));
    if here {
        let x = x_of(pos);
        ui.painter().line_segment([pos2(x, r.min.y), pos2(x, r.max.y)], Stroke::new(1.5, *TEXT));
    } else if same_song_other {
        let x = x_of(state.pos);
        ui.painter().line_segment([pos2(x, r.min.y), pos2(x, r.max.y)], Stroke::new(1.0, theme::faded(*TEXT2, 0.55)));
    }

    if resp.hovered()
        && let Some(p) = resp.hover_pos()
    {
        ui.painter().line_segment([pos2(p.x, r.min.y), pos2(p.x, r.max.y)], Stroke::new(1.0, *TEXT3));
        ui.painter().text(pos2(p.x + 4.0, r.min.y + 3.0), Align2::LEFT_TOP, clock(t_of(p.x)), egui::FontId::proportional(10.5), *TEXT2);
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if (resp.clicked() || resp.dragged())
        && let Some(p) = resp.interact_pointer_pos()
    {
        studio.music.player.play_from(path, t_of(p.x));
    }
}

/// Label & color describing what the player currently has loaded.
fn active_track_label(studio: &Studio, song_path: &Path, stems: &[StemItem]) -> (String, Color32) {
    let state = studio.music.player.state();
    let Some(cur) = state.file.as_deref() else {
        return ("Full song".into(), *ACCENT);
    };
    if cur == song_path {
        return ("Full song".into(), *ACCENT);
    }
    if let Some(s) = stems.iter().find(|s| s.path.as_path() == cur) {
        return (s.label.clone(), separate::stem_colour(&s.key));
    }
    if let Some((v, _)) = studio.music.voices.iter().find(|(_, wav)| wav.as_path() == cur) {
        return (format!("Voice: {}", crate::ui::truncate(&v.name, 18)), *ACCENT);
    }
    ("Playing".into(), *TEXT2)
}

/// Transport controls bar: Play/Pause, Skip Back, active track indicator, elapsed/total time, Loop, Volume.
fn transport_bar(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    default_path: &Path,
    song_tracks: &[PathBuf],
    active: &(String, Color32),
) {
    let state = studio.music.player.state();
    let active_path = state.file.clone().unwrap_or_else(|| default_path.to_path_buf());
    let loaded_here = state.file.is_some();
    let playing = loaded_here && state.playing;

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;

        // Main Play / Pause button.
        let (pr, presp) = ui.allocate_exact_size(vec2(34.0, 34.0), Sense::click());
        let fill = if presp.hovered() { theme::EMBER_HI } else { theme::EMBER };
        ui.painter().circle_filled(pr.center(), 16.0, fill);
        let glyph = if playing { icon::PAUSE } else { icon::PLAY };
        ui.painter().text(pr.center(), Align2::CENTER_CENTER, glyph, egui::FontId::proportional(16.0), theme::ON_EMBER);
        if presp.on_hover_text(if playing { "Pause (Space)" } else { "Play (Space)" }).clicked() {
            studio.music.player.toggle(&active_path);
        }

        // Skip back to start.
        if theme::icon_button(ui, icon::SKIP_BACK, false, "Back to the start").clicked() {
            studio.music.player.seek(&active_path, 0.0);
        }

        // Active track badge (shows whether Full song, a stem, or a Voice sample is playing).
        egui::Frame::new()
            .fill(*CARD)
            .corner_radius(8)
            .stroke(Stroke::new(1.0, if playing { theme::faded(active.1, 0.7) } else { *LINE }))
            .inner_margin(Margin::symmetric(8, 3))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    let (dot, _) = ui.allocate_exact_size(vec2(7.0, 7.0), Sense::hover());
                    ui.painter().circle_filled(dot.center(), 3.5, active.1);
                    ui.label(RichText::new(&active.0).font(theme::medium(11.5)).color(*TEXT));
                });
            });

        // Quick switch back to Full song when currently listening to a stem or voice.
        if state.file.as_deref().is_some_and(|cur| cur != default_path)
            && theme::chip(ui, "Full song", false).on_hover_text("Switch playback back to the full song").clicked()
        {
            toggle_song_track(studio, default_path, song_tracks);
        }

        // Live elapsed / total clock.
        let length = if loaded_here && state.length > 0.0 {
            state.length
        } else {
            studio.music.waves.ready(&active_path, ctx).map_or(0.0, |w| w.seconds)
        };
        let pos = if loaded_here { state.pos } else { 0.0 };
        ui.label(RichText::new(format!("{} / {}", clock(pos), clock(length))).font(theme::medium(12.5)).color(*TEXT));
        if let Some(e) = &state.error {
            ui.label(RichText::new(crate::ui::truncate(e, 34)).size(11.0).color(*WARN));
        }

        // Right side: Volume slider + Loop toggle.
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let mut v = studio.music.volume;
            if theme::slider(ui, &mut v, 0.0..=1.0, 96.0).changed() {
                studio.music.volume = v;
                studio.music.player.set_volume(v);
            }
            let spk = if v <= 0.001 {
                icon::SPEAKER_X
            } else if v < 0.5 {
                icon::SPEAKER_LOW
            } else {
                icon::SPEAKER_HIGH
            };
            ui.label(RichText::new(spk).size(15.0).color(*TEXT2));
            ui.add_space(6.0);
            let mut looping = studio.music.looping;
            if theme::icon_button(ui, icon::REPEAT, looping, "Loop playback").clicked() {
                looping = !looping;
                studio.music.looping = looping;
                studio.music.player.set_loop(looping);
                if looping {
                    studio.music.records.playing = None;
                    studio.music.player.set_next(None);
                }
            }
        });
    });
}

/// Stems display inside the Song & Stems player: Vocals prominent + accompaniment stems in a 2-column grid.
#[allow(clippy::too_many_arguments)]
fn stems_section(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    a: &Asset,
    v_num: usize,
    status: Option<&StemsStatus>,
    stems: &[StemItem],
    song_tracks: &[PathBuf],
    vc: Option<&VoiceConvertInfo>,
    go_separate: &mut bool,
    capture_voice: &mut Option<(String, PathBuf)>,
    save_stem: &mut Option<(PathBuf, String)>,
) {
    // Section header row.
    ui.horizontal(|ui| {
        ui.label(RichText::new("Stems").font(theme::semibold(12.5)).color(*TEXT));
        match status {
            Some(StemsStatus::Current { count, number, .. }) => {
                ui.label(theme::weak(format!("{count} stems · v{number} · click any stem to A/B at the same position")));
            }
            Some(StemsStatus::Outdated { from_number, count, .. }) => {
                ui.label(RichText::new(format!("{} {count} stems from v{from_number} (outdated)", icon::WARNING)).size(11.5).color(*WARN));
            }
            None => {}
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if let Some(StemsStatus::Outdated { from_number, .. }) = status {
                let on = studio.music.voice.use_outdated_stems;
                let lbl = if on { format!("Using v{from_number} stems") } else { format!("Show v{from_number} stems") };
                if theme::chip(ui, &lbl, on).clicked() {
                    studio.music.voice.use_outdated_stems = !on;
                }
            }
        });
    });
    ui.add_space(4.0);

    // Handle missing or hidden outdated stems.
    if stems.is_empty() {
        match status {
            Some(StemsStatus::Outdated { from_number, current_number, count, .. }) => {
                egui::Frame::new()
                    .fill(*CARD)
                    .corner_radius(8)
                    .stroke(Stroke::new(1.0, theme::faded(*WARN, 0.7)))
                    .inner_margin(Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(icon::WARNING).color(*WARN));
                            ui.label(
                                RichText::new(format!("{count} stems exist on v{from_number}, before v{current_number} was made."))
                                    .size(12.0)
                                    .color(*TEXT),
                            );
                            if theme::chip(ui, &format!("Use v{from_number} stems"), false).clicked() {
                                studio.music.voice.use_outdated_stems = true;
                            }
                            if theme::link(ui, icon::ARROWS_SPLIT, &format!("Separate v{current_number}"), true).clicked() {
                                *go_separate = true;
                            }
                        });
                    });
            }
            _ => {
                egui::Frame::new()
                    .fill(*CARD)
                    .corner_radius(8)
                    .stroke(Stroke::new(1.0, *LINE))
                    .inner_margin(Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            ui.label(theme::weak(format!(
                                "v{v_num} has no separated stems yet. Separate it first to isolate vocals for voice conversion."
                            )));
                            if theme::link(ui, icon::ARROWS_SPLIT, "Open Separate", true).clicked() {
                                *go_separate = true;
                            }
                        });
                    });
            }
        }
        return;
    }

    let unit = status.map(|s| s.unit().to_string()).unwrap_or_default();
    let base_name = sanitize(&a.name);
    let play_state = studio.music.player.state();

    egui::ScrollArea::vertical().id_salt(("voice-stems-scroll", &a.id, &unit)).auto_shrink([false, false]).show(ui, |ui| {
        ui.set_width(ui.available_width());

        // Featured Vocals stem full-width when present.
        let mut rest_start = 0;
        if let Some(first) = stems.first()
            && first.key == "vocals"
        {
            stem_card(ui, studio, ctx, first, &unit, &base_name, &play_state, song_tracks, vc, true, capture_voice, save_stem);
            rest_start = 1;
            if stems.len() > 1 {
                ui.add_space(6.0);
            }
        }

        // Accompaniment stems: 1 full-width column if single (e.g. Instrumental), else responsive 2-column grid.
        let rest = &stems[rest_start..];
        if rest.len() == 1 {
            stem_card(ui, studio, ctx, &rest[0], &unit, &base_name, &play_state, song_tracks, None, false, capture_voice, save_stem);
        } else if rest.len() > 1 {
            let gap = 6.0;
            let col_w = ((ui.available_width() - gap) / 2.0).max(160.0);
            for pair in rest.chunks(2) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    for item in pair {
                        ui.allocate_ui(vec2(col_w, 0.0), |ui| {
                            stem_card(
                                ui,
                                studio,
                                ctx,
                                item,
                                &unit,
                                &base_name,
                                &play_state,
                                song_tracks,
                                None,
                                false,
                                capture_voice,
                                save_stem,
                            );
                        });
                    }
                });
                ui.add_space(gap);
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn stem_card(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    item: &StemItem,
    unit: &str,
    base_name: &str,
    play_state: &super::player::PlayState,
    song_tracks: &[PathBuf],
    vc: Option<&VoiceConvertInfo>,
    featured: bool,
    capture_voice: &mut Option<(String, PathBuf)>,
    save_stem: &mut Option<(PathBuf, String)>,
) {
    let colour = separate::stem_colour(&item.key);
    let here = play_state.file.as_deref() == Some(item.path.as_path());
    let playing = here && play_state.playing;
    let same_song_other = !here && play_state.file.as_ref().is_some_and(|cur| song_tracks.iter().any(|p| p == cur));

    egui::Frame::new()
        .fill(if here { *CARD_HI } else { *CARD })
        .corner_radius(8)
        .stroke(Stroke::new(1.0, if here { colour } else { *LINE }))
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                // Play / pause button (sync-switches from full song / other stems of same song).
                let (pr, presp) = ui.allocate_exact_size(vec2(24.0, 24.0), Sense::click());
                ui.painter().circle_filled(pr.center(), 11.5, if playing { colour } else { *PANEL });
                let glyph = if playing { icon::PAUSE } else { icon::PLAY };
                let ink = if playing { theme::ON_THING } else { *TEXT };
                ui.painter().text(pr.center(), Align2::CENTER_CENTER, glyph, egui::FontId::proportional(11.5), ink);
                let tip = if playing {
                    "Pause stem"
                } else if same_song_other {
                    "Switch to this stem at the current timestamp"
                } else {
                    "Play this stem"
                };
                if presp.on_hover_text(tip).clicked() {
                    toggle_song_track(studio, &item.path, song_tracks);
                }

                // Colour dot + stem label.
                let (dot, _) = ui.allocate_exact_size(vec2(7.0, 7.0), Sense::hover());
                ui.painter().circle_filled(dot.center(), 3.5, colour);
                ui.label(RichText::new(&item.label).font(theme::semibold(12.5)).color(*TEXT));

                if featured && let Some(v) = vc {
                    egui::Frame::new()
                        .fill(*BG)
                        .corner_radius(6)
                        .stroke(Stroke::new(1.0, *LINE))
                        .inner_margin(Margin::symmetric(6, 1))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!("Converted · {}", crate::ui::truncate(&v.voice_name, 16))).size(10.5).color(*TEXT2),
                            );
                        });
                }

                if let Some(w) = studio.music.waves.ready(&item.path, ctx) {
                    let t = if here { format!("{} / {}", clock(play_state.pos), clock(w.seconds)) } else { clock(w.seconds) };
                    ui.label(theme::weak(t));
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if theme::icon_button(ui, icon::FLOPPY_DISK, false, "Save this stem as WAV…").clicked() {
                        *save_stem = Some((item.path.clone(), format!("{base_name}-{}.wav", item.key)));
                    }
                    if item.key == "vocals" && theme::icon_button(ui, icon::PLUS, false, "Save these vocals as a reusable Voice").clicked()
                    {
                        *capture_voice = Some((unit.to_string(), item.path.clone()));
                    }
                });
            });

            ui.add_space(4.0);
            let wh = if featured { 36.0 } else { 30.0 };
            let (wr, wresp) = ui.allocate_exact_size(vec2(ui.available_width(), wh), Sense::click_and_drag());
            ui.painter().rect_filled(wr, 5, *BG);
            if let Some(w) = studio.music.waves.ready(&item.path, ctx) {
                let len = w.seconds.max(0.001);
                let played = here.then_some((play_state.pos / len) as f32);
                wave::draw(ui.painter(), wr.shrink2(vec2(4.0, 3.0)), &w.peaks, played, colour, theme::faded(*TEXT2, 0.7));
                if here {
                    let x = wr.min.x + (play_state.pos / len).clamp(0.0, 1.0) as f32 * wr.width();
                    ui.painter().line_segment([pos2(x, wr.min.y), pos2(x, wr.max.y)], Stroke::new(1.5, *TEXT));
                } else if same_song_other {
                    let x = wr.min.x + (play_state.pos / len).clamp(0.0, 1.0) as f32 * wr.width();
                    ui.painter().line_segment([pos2(x, wr.min.y), pos2(x, wr.max.y)], Stroke::new(1.0, theme::faded(*TEXT2, 0.45)));
                }
                if wresp.hovered()
                    && let Some(p) = wresp.hover_pos()
                {
                    let at = ((p.x - wr.min.x) / wr.width().max(1.0)).clamp(0.0, 1.0) as f64 * len;
                    ui.painter().line_segment([pos2(p.x, wr.min.y), pos2(p.x, wr.max.y)], Stroke::new(1.0, *TEXT3));
                    ui.painter().text(
                        pos2(p.x + 3.0, wr.min.y + 1.0),
                        Align2::LEFT_TOP,
                        clock(at),
                        egui::FontId::proportional(9.5),
                        *TEXT2,
                    );
                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                }
                if (wresp.clicked() || wresp.dragged())
                    && let Some(p) = wresp.interact_pointer_pos()
                {
                    let at = ((p.x - wr.min.x) / wr.width().max(1.0)).clamp(0.0, 1.0) as f64 * len;
                    studio.music.player.play_from(&item.path, at);
                }
            } else {
                ui.painter().text(wr.center(), Align2::CENTER_CENTER, "Reading waveform …", egui::FontId::proportional(10.5), *TEXT3);
            }
        });
}

/// Player panel when the user picked an external isolated vocals file on disk in Convert.
fn external_vocals_panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, ext: &Path, r: Rect) {
    ui.painter().rect_filled(r, 12, *PANEL);
    ui.painter().rect_stroke(r, 12, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
    let inner = r.shrink2(vec2(14.0, 12.0));
    let fname = ext.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "vocals".into());
    let is_wav = ext.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    let tracks = vec![ext.to_path_buf()];
    let mut clear_ext = false;

    ui.scope_builder(egui::UiBuilder::new().max_rect(inner), |ui| {
        ui.set_width(inner.width());
        ui.horizontal(|ui| {
            ui.label(RichText::new(icon::FILE).size(14.0).color(*ACCENT));
            ui.label(RichText::new(crate::ui::truncate(&fname, 40)).font(theme::semibold(14.0)).color(*TEXT));
            ui.label(theme::weak("External vocals file"));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if theme::link(ui, icon::X, "Use open song", true).clicked() {
                    clear_ext = true;
                }
            });
        });
        ui.add_space(6.0);
        if is_wav {
            let (wr, _) = ui.allocate_exact_size(vec2(ui.available_width(), 68.0), Sense::hover());
            draw_main_waveform(ui, studio, ctx, ext, wr, &tracks, None);
            ui.add_space(6.0);
            let active = ("External vocals".to_string(), separate::stem_colour("vocals"));
            transport_bar(ui, studio, ctx, ext, &tracks, &active);
        } else {
            ui.label(theme::weak("Non-WAV audio file ready for voice conversion (FFmpeg converts it to 24 kHz mono on run)."));
        }
    });

    if clear_ext {
        studio.music.voice.external_vocals = None;
    }
}

/// Saved Voices library panel with waveforms, playhead, hover timestamps, rename, edit, regenerate, and Convert selection.
fn saved_voices_panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, r: Rect) {
    ui.painter().rect_filled(r, 12, *PANEL);
    ui.painter().rect_stroke(r, 12, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
    let inner = r.shrink2(vec2(14.0, 12.0));

    let voices: Vec<(VoiceProfile, PathBuf)> = studio.music.voices.clone();
    let mut select_voice: Option<String> = None;
    let mut delete_voice: Option<String> = None;
    let mut regen_voice: Option<VoiceProfile> = None;
    let mut commit_rename: Option<(String, String)> = None;
    let mut cancel_rename = false;
    let mut commit_edit: Option<(String, String, String)> = None;
    let mut cancel_edit = false;

    ui.scope_builder(egui::UiBuilder::new().max_rect(inner), |ui| {
        ui.set_width(inner.width());
        ui.horizontal(|ui| {
            ui.label(RichText::new("Saved voices").font(theme::semibold(13.0)).color(*TEXT));
            ui.label(theme::weak(format!("{}", voices.len())));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if studio.music.voice.tab != VoiceTab::Designer && theme::link(ui, icon::PLUS, "New voice", true).clicked() {
                    studio.music.voice.tab = VoiceTab::Designer;
                }
            });
        });
        ui.add_space(6.0);

        if voices.is_empty() {
            let empty_r = ui.available_rect_before_wrap();
            crate::ws::image::hint(
                ui,
                empty_r,
                "No saved voices yet.\nUse Voice designer on the left to create a custom voice (Qwen3-TTS 1.7B VoiceDesign), or import an audio sample / vocals stem.",
            );
            return;
        }

        egui::ScrollArea::vertical().id_salt("music-voices-list").auto_shrink([false, false]).show(ui, |ui| {
            for (v, wav) in &voices {
                let is_target = studio.music.voice.target_pick == TargetPick::Saved
                    && studio.music.voice.selected_voice.as_deref() == Some(v.id.as_str());
                let state = studio.music.player.state();
                let playing_this = state.playing && state.file.as_deref() == Some(wav.as_path());
                let loaded_this = state.file.as_deref() == Some(wav.as_path());

                egui::Frame::new()
                    .fill(if is_target { *CARD_HI } else { *CARD })
                    .corner_radius(10)
                    .stroke(Stroke::new(if is_target { 1.5 } else { 1.0 }, if is_target { *ACCENT } else { *LINE }))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        // Header row.
                        ui.horizontal(|ui| {
                            if theme::icon_button(
                                ui,
                                if playing_this { icon::PAUSE } else { icon::PLAY },
                                playing_this,
                                "Play / pause voice",
                            )
                            .clicked()
                            {
                                studio.music.player.toggle(wav);
                            }
                            if let Some((ref rid, ref mut buf)) = studio.music.voice.renaming_voice
                                && *rid == v.id
                            {
                                let r = ui.add(egui::TextEdit::singleline(buf).desired_width(180.0));
                                if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                                    commit_rename = Some((rid.clone(), buf.clone()));
                                }
                                if theme::link(ui, icon::CHECK, "Save", true).clicked() {
                                    commit_rename = Some((rid.clone(), buf.clone()));
                                }
                                if theme::link(ui, icon::X, "", true).clicked() {
                                    cancel_rename = true;
                                }
                            } else {
                                ui.label(RichText::new(&v.name).font(theme::semibold(13.0)).color(*TEXT));
                                let tag = if v.is_designed() { "Designed" } else { "Sample" };
                                egui::Frame::new().fill(*BG).corner_radius(6).inner_margin(Margin::symmetric(6, 2)).show(ui, |ui| {
                                    ui.label(RichText::new(tag).size(10.5).color(*TEXT2));
                                });
                                let time_txt = if loaded_this {
                                    format!("{} / {}", clock(state.pos), clock(v.seconds))
                                } else {
                                    format!("{:.1} s", v.seconds)
                                };
                                ui.label(theme::weak(time_txt));
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                if theme::icon_button(ui, icon::TRASH, false, "Move voice to trash").clicked() {
                                    delete_voice = Some(v.id.clone());
                                }
                                if theme::icon_button(ui, icon::ARROW_SQUARE_OUT, false, "Open voice WAV").clicked() {
                                    crate::ui::open_path(wav);
                                }
                                if theme::icon_button(ui, icon::PENCIL_SIMPLE, false, "Rename voice").clicked() {
                                    studio.music.voice.renaming_voice = Some((v.id.clone(), v.name.clone()));
                                }
                                if v.is_designed()
                                    && theme::icon_button(ui, icon::ARROWS_CLOCKWISE, false, "Load in Voice designer to regenerate")
                                        .clicked()
                                {
                                    regen_voice = Some(v.clone());
                                }
                                let use_lbl = if is_target { "Active target" } else { "Use for Convert" };
                                if theme::chip(ui, use_lbl, is_target).clicked() {
                                    select_voice = Some(v.id.clone());
                                }
                            });
                        });

                        ui.add_space(5.0);

                        // Waveform with playhead, hover timestamp, and click/drag seek.
                        let (wr, wresp) = ui.allocate_exact_size(vec2(ui.available_width(), 36.0), Sense::click_and_drag());
                        ui.painter().rect_filled(wr, 6, *BG);
                        if let Some(w) = studio.music.waves.ready(wav, ctx) {
                            let len = w.seconds.max(0.001);
                            let frac = loaded_this.then_some((state.pos / len).clamp(0.0, 1.0) as f32);
                            wave::draw(ui.painter(), wr.shrink2(vec2(6.0, 4.0)), &w.peaks, frac, *ACCENT, theme::faded(*TEXT2, 0.7));
                            if loaded_this {
                                let x = wr.min.x + (state.pos / len).clamp(0.0, 1.0) as f32 * wr.width();
                                ui.painter().line_segment([pos2(x, wr.min.y), pos2(x, wr.max.y)], Stroke::new(1.5, *TEXT));
                            }
                            if wresp.hovered()
                                && let Some(p) = wresp.hover_pos()
                            {
                                let at = ((p.x - wr.min.x) / wr.width().max(1.0)).clamp(0.0, 1.0) as f64 * len;
                                ui.painter().line_segment([pos2(p.x, wr.min.y), pos2(p.x, wr.max.y)], Stroke::new(1.0, *TEXT3));
                                ui.painter().text(
                                    pos2(p.x + 3.0, wr.min.y + 1.0),
                                    Align2::LEFT_TOP,
                                    clock(at),
                                    egui::FontId::proportional(9.5),
                                    *TEXT2,
                                );
                                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                            }
                            if (wresp.clicked() || wresp.dragged())
                                && let Some(pos) = wresp.interact_pointer_pos()
                            {
                                let f = ((pos.x - wr.min.x) / wr.width().max(1.0)).clamp(0.0, 1.0) as f64;
                                studio.music.player.play_from(wav, f * len);
                            }
                        } else {
                            ui.painter().text(wr.center(), Align2::CENTER_CENTER, "Loading waveform…", theme::medium(11.0), *TEXT3);
                        }

                        // Details / transcript editor.
                        ui.add_space(5.0);
                        if let Some((ref eid, ref mut txt, ref mut notes)) = studio.music.voice.editing_voice
                            && *eid == v.id
                        {
                            ui.label(theme::weak("Transcript / sample text:"));
                            theme::text_box(ui, txt, "Optional transcript…", 2);
                            ui.add_space(4.0);
                            ui.label(theme::weak("Description / notes:"));
                            theme::text_line(ui, notes, "Voice notes…");
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                if theme::link(ui, icon::CHECK, "Save details", true).clicked() {
                                    commit_edit = Some((eid.clone(), txt.clone(), notes.clone()));
                                }
                                if theme::link(ui, icon::X, "Cancel", true).clicked() {
                                    cancel_edit = true;
                                }
                            });
                        } else {
                            ui.horizontal(|ui| {
                                ui.add(egui::Label::new(theme::weak(v.summary())).wrap());
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if theme::link(ui, icon::SLIDERS_HORIZONTAL, "Edit text/notes", true).clicked() {
                                        studio.music.voice.editing_voice = Some((v.id.clone(), v.text.clone(), v.notes.clone()));
                                    }
                                });
                            });
                            if !v.text.trim().is_empty() && v.text.trim() != v.summary().trim() {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(format!("“{}”", crate::ui::truncate(v.text.trim(), 140))).size(11.5).color(*TEXT2),
                                    )
                                    .wrap(),
                                );
                            }
                        }
                    });
                ui.add_space(8.0);
            }
        });
    });

    if cancel_rename {
        studio.music.voice.renaming_voice = None;
    }
    if cancel_edit {
        studio.music.voice.editing_voice = None;
    }
    if let Some(id) = select_voice {
        studio.music.voice.target_pick = TargetPick::Saved;
        studio.music.voice.selected_voice = Some(id);
        studio.music.voice.tab = VoiceTab::Convert;
    }
    if let Some((id, new_name)) = commit_rename {
        studio.music.voice.renaming_voice = None;
        match studio.runner.rename_voice(&id, &new_name) {
            Ok(_) => studio.refresh_assets(),
            Err(e) => studio.toast(format!("{e:#}"), true),
        }
    }
    if let Some((id, text, notes)) = commit_edit {
        studio.music.voice.editing_voice = None;
        match studio.runner.update_voice_details(&id, text, notes) {
            Ok(_) => studio.refresh_assets(),
            Err(e) => studio.toast(format!("{e:#}"), true),
        }
    }
    if let Some(v) = regen_voice
        && let artlab_core::VoiceSource::Designed { instruct, text, language, .. } = v.source
    {
        studio.music.voice.design_name = v.name;
        studio.music.voice.design_instruct = instruct;
        studio.music.voice.design_text = text;
        studio.music.voice.design_language = if language.is_empty() { "auto".into() } else { language };
        studio.music.voice.design_overwrite = Some(v.id);
        studio.music.voice.design_seed_fixed = false;
        studio.music.voice.tab = VoiceTab::Designer;
    }
    if let Some(id) = delete_voice {
        if let Some((_, wav)) = studio.music.voices.iter().find(|(v, _)| v.id == id)
            && studio.music.player.has(wav)
        {
            studio.music.player.stop();
        }
        match studio.runner.delete_voice(&id) {
            Ok(()) => {
                if studio.music.voice.selected_voice.as_deref() == Some(id.as_str()) {
                    studio.music.voice.selected_voice = None;
                }
                if studio.music.voice.design_overwrite.as_deref() == Some(id.as_str()) {
                    studio.music.voice.design_overwrite = None;
                }
                studio.refresh_assets();
                studio.toast("Moved voice to trash.", false);
            }
            Err(e) => studio.toast(format!("{e:#}"), true),
        }
    }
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
    use artlab_core::plan::{Have, Want};
    use artlab_core::provenance::{FileRef, Record};
    use artlab_core::sound::Sound;
    use artlab_core::stems::{StemEntry, VersionStems};
    use artlab_core::{Settings, StepState};

    fn tone(secs: f64) -> Sound {
        let rate = 8_000;
        let samples = (0..(secs * rate as f64) as usize).flat_map(|i| [0.2 * (i as f32 * 0.05).sin(); 2]).collect();
        Sound { rate, channels: 2, samples }
    }

    #[test]
    fn voice_and_generate_stages_render_converted_song_and_stems_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let s = Settings { library_dir: dir.path().join("lib"), models_dir: dir.path().join("models"), ..Default::default() };
        let cfg = dir.path().join("settings.json");
        s.save_to(&cfg).unwrap();
        let mut studio = Studio::for_test(cfg).unwrap();
        let lib = studio.runner.library();

        let mut song = lib.create(Have::Idea, Want::Music, "Midnight Neon", "synth ballad", 42, vec![Step::Music]).unwrap();
        let m1 = lib.next_version_path(&song, Step::Music, ".wav");
        let m1_abs = lib.abs(&song, &m1);
        tone(4.0).write(&m1_abs, 16, &[]).unwrap();
        Record::new(
            "music",
            "audio.cpp audiocpp_cli",
            FileRef::of(&m1_abs).unwrap(),
            &["ace-music-v1-flash"],
            serde_json::json!({
                "tool": "generate",
                "words": "Dreamy synthwave ballad",
                "lyrics": "[Verse]\nUnder silver skies",
                "instrumental": false,
                "language": "en",
                "seed": 42,
                "steps": 15,
            }),
        )
        .write()
        .unwrap();
        lib.set_step(&mut song, Step::Music, StepState::Done, Some(m1), None).unwrap();

        let m2 = lib.next_version_path(&song, Step::Music, ".wav");
        let m2_abs = lib.abs(&song, &m2);
        tone(4.0).write(&m2_abs, 16, &[]).unwrap();
        // Legacy-style voice_convert record (without words/lyrics) tests origin_record fallback too.
        Record::new(
            "music",
            "audio.cpp audiocpp_cli",
            FileRef::of(&m2_abs).unwrap(),
            &["soulx-singer-svc"],
            serde_json::json!({
                "tool": "voice_convert",
                "voice_name": "Velvet Alto",
                "from": "v1",
                "from_unit": "music-1",
                "mixed": true,
            }),
        )
        .write()
        .unwrap();
        lib.set_step(&mut song, Step::Music, StepState::Done, Some(m2), None).unwrap();

        let sdir = lib.dir(&song.id).join("music-2-stems");
        std::fs::create_dir_all(&sdir).unwrap();
        let mut entries = Vec::new();
        for (k, lbl) in [("vocals", "Vocals"), ("drums", "Drums"), ("bass", "Bass")] {
            let rel = PathBuf::from(format!("music-2-stems/{k}.wav"));
            tone(4.0).write(&lib.abs(&song, &rel), 16, &[]).unwrap();
            entries.push(StemEntry { key: k.into(), label: lbl.into(), file: rel });
        }
        lib.set_version_stems(&mut song, "music-2", VersionStems { overlap: 4, stems: entries }).unwrap();

        studio.refresh_assets();
        super::super::show_music(&mut studio, &song.id, None);

        // Verify origin_record resolves original song info for legacy voice_convert versions.
        let rec = studio.meta.record(&m2_abs).expect("v2 record");
        let orig = super::super::origin_record(&mut studio, &m2_abs, &rec);
        assert_eq!(orig.settings["words"], "Dreamy synthwave ballad");
        assert_eq!(orig.settings["lyrics"], "[Verse]\nUnder silver skies");

        // Render both Voice stage (Convert tab with stems expanded) and Generate stage in egui.
        let ctx = egui::Context::default();
        theme::apply(&ctx);
        let rect = Rect::from_min_size(egui::Pos2::ZERO, vec2(880.0, 860.0));
        let input = egui::RawInput { screen_rect: Some(rect), ..Default::default() };

        let mut out = ctx.run_ui(input.clone(), |ui| {
            stage(ui, &mut studio, &ctx, rect);
        });
        out.textures_delta.clear();

        let mut out2 = ctx.run_ui(input, |ui| {
            super::super::stage::show(ui, &mut studio, &ctx, rect);
        });
        out2.textures_delta.clear();

        // Hovering header pills inside right_to_left layout must never shift their rect.
        let mut idle_rect = Rect::NOTHING;
        let mut hover_rect = Rect::NOTHING;
        let row = Rect::from_min_size(pos2(0.0, 0.0), vec2(400.0, 34.0));
        let run_pill = |events: Vec<egui::Event>, out_r: &mut Rect| {
            let mut out = ctx.run_ui(egui::RawInput { screen_rect: Some(row), events, ..Default::default() }, |ui| {
                ui.scope_builder(egui::UiBuilder::new().max_rect(row).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
                    *out_r = theme::pill(ui, "6 stems", *TEXT, *LINE).rect;
                });
            });
            out.textures_delta.clear();
        };
        run_pill(Vec::new(), &mut idle_rect);
        run_pill(vec![egui::Event::PointerMoved(idle_rect.center())], &mut hover_rect);
        assert_eq!(idle_rect, hover_rect, "header pill must not shift or resize on hover");
    }
}
