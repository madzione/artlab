//! Center workspace of Video › Films: composite stage preview + transport bar on top, cohesive
//! multi-track video/audio timeline below (`V2 Cutaways & titles`, `V1 Story shots` with generation
//! mode badges & continuity connectors, `A1–A3` audio tracks with Mute/Solo/Volume/Unlink).

use artlab_core::films::{ClipKind, FrameSource, ShotGenMode, TrackKind, Transition};
use bevy_egui::egui;
use egui::{Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};

use super::{
    ClipDrag, DragKind, FilmPick, FilmTab, clip_file, clip_source_duration, clip_wave, clock, keep, open_render, remove_clip,
    remove_single_clip, remove_track, select_single_clip, vol_db,
};
use crate::state::Studio;
use crate::theme::{
    self, ACCENT, BAD, CARD, CARD_HI, EDGE, FILM_BG, HAIR, INFO, LINE, OK, OVER, PANEL, PICKED, SIDE, TEXT, TEXT2, TEXT3, WARN, icon,
};
use crate::ui::{thumb, truncate};

const HEADER_H: f32 = 34.0;
const STAGE_GAP: f32 = 8.0;
const MIN_STAGE_H: f32 = 140.0;
const MIN_TIMELINE_H: f32 = 160.0;
const TRACK_HEADER_W: f32 = 224.0;
const RULER_H: f32 = 24.0;
const STORY_TRACK_H: f32 = 78.0;
const NORMAL_TRACK_H: f32 = 58.0;
const TOOLBAR_H: f32 = 36.0;

pub(crate) fn show(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, rect: Rect) {
    let area = rect.shrink2(vec2(16.0, 12.0));
    if studio.video.films.open.is_none() {
        crate::ws::image::hint(
            ui,
            rect,
            "Create a film on the left to chain generated shots with shared look, pinned @cast references, start/end frames and multi-track audio.",
        );
        return;
    }

    super::sync_audio(studio, ctx);
    if std::mem::take(&mut studio.video.demo_play) && !studio.video.films.playing {
        studio.video.films.toggle_play();
    }
    studio.video.films.tick_playback(ctx);

    // Delete / Backspace removes the selected clip (and its group); Ctrl+G / Ctrl+Shift+G group or ungroup.
    let typing = ctx.memory(|m| m.focused().is_some());
    if !typing {
        if ctx.input(|i| i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace))
            && let Some(cid) = studio.video.films.selected_clip.clone()
        {
            remove_clip(studio, &cid);
        } else if ctx.input_mut(|i| i.consume_key(egui::Modifiers::CTRL | egui::Modifiers::SHIFT, egui::Key::G)) {
            if let Some(cid) = studio.video.films.selected_clip.clone()
                && studio.video.films.info.ungroup_clip(&cid)
            {
                keep(studio);
                studio.toast("Ungrouped clips", false);
            }
        } else if ctx.input_mut(|i| i.consume_key(egui::Modifiers::CTRL, egui::Key::G)) {
            let sel_clips = studio.video.films.selected_clips.clone();
            let sel_tracks = studio.video.films.selected_tracks.clone();
            if sel_clips.len() >= 2 && studio.video.films.info.group_clips(&sel_clips).is_some() {
                keep(studio);
                studio.toast(format!("Grouped {} clips", sel_clips.len()), false);
            } else if sel_tracks.len() >= 2 && studio.video.films.info.group_tracks(&sel_tracks, None).is_some() {
                keep(studio);
                studio.toast(format!("Grouped {} tracks", sel_tracks.len()), false);
            }
        }
    }

    let header_r = Rect::from_min_size(area.min, vec2(area.width(), HEADER_H));
    header(ui, studio, header_r);

    let body_top = header_r.max.y + 8.0;
    let body_h = (area.max.y - body_top).max(MIN_STAGE_H + MIN_TIMELINE_H + STAGE_GAP);
    let max_stage_h = (body_h - MIN_TIMELINE_H - STAGE_GAP).max(MIN_STAGE_H);
    let stage_h = match studio.video.films.stage_ratio {
        Some(ratio) => (body_h * ratio).clamp(MIN_STAGE_H, max_stage_h),
        None => (body_h * 0.43).clamp(190.0, 380.0_f32.min(max_stage_h)),
    };
    let stage_r = Rect::from_min_size(pos2(area.min.x, body_top), vec2(area.width(), stage_h));
    let split_r = Rect::from_min_size(pos2(area.min.x, stage_r.max.y), vec2(area.width(), STAGE_GAP));
    let tl_r = Rect::from_min_max(pos2(area.min.x, split_r.max.y), area.max);

    preview_stage(ui, studio, ctx, stage_r);

    // Draggable horizontal splitter between preview stage and timeline.
    let hit_r = split_r.expand2(vec2(0.0, 3.0));
    let split_resp = ui.interact(hit_r, ui.id().with("film-stage-splitter"), Sense::click_and_drag());
    let active = split_resp.hovered() || split_resp.dragged();
    if active {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
        ui.painter().hline(split_r.x_range(), split_r.center().y, Stroke::new(1.5, theme::faded(*ACCENT, 0.5)));
    }
    let grip = Rect::from_center_size(split_r.center(), vec2(44.0, 3.0));
    ui.painter().rect_filled(grip, 2, if active { *ACCENT } else { *EDGE });
    if split_resp.dragged()
        && let Some(pos) = split_resp.interact_pointer_pos()
    {
        let new_h = (pos.y - body_top - STAGE_GAP * 0.5).clamp(MIN_STAGE_H, max_stage_h);
        studio.video.films.stage_ratio = Some((new_h / body_h).clamp(0.1, 0.9));
    }
    if split_resp.double_clicked() {
        studio.video.films.stage_ratio = None;
    }
    split_resp.on_hover_text("Drag to resize preview · double-click to reset");

    timeline(ui, studio, tl_r);
}

fn header(ui: &mut egui::Ui, studio: &mut Studio, r: Rect) {
    let shots = studio.video.films.info.story_shot_indices();
    let planned = shots.iter().filter(|&&i| studio.video.films.info.clips[i].is_planned()).count();
    let ready = shots.len().saturating_sub(planned);
    let dur = studio.video.films.info.duration();
    let summary = format!(
        "{} · {} fps · {} · {ready} ready{}",
        studio.video.films.info.shape,
        studio.video.films.info.fps,
        clock(dur),
        if planned > 0 { format!(", {planned} planned") } else { String::new() }
    );

    ui.scope_builder(egui::UiBuilder::new().max_rect(r).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
        let ready_any = ready > 0;
        let render_btn =
            egui::Button::new(RichText::new(format!("{}  Render film…", icon::FLOPPY_DISK)).font(theme::medium(12.5)).color(*ACCENT))
                .fill(*PICKED)
                .stroke(Stroke::new(1.0, *ACCENT));
        if ui.add_enabled(ready_any, render_btn).clicked() {
            open_render(studio);
        }
        if ui.button(format!("{} Add media", icon::PLUS)).on_hover_text("Add video, image or music from the Gallery").clicked() {
            studio.video.films.picking = Some(FilmPick::TrackClip("v1".into()));
        }
        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
            ui.label(theme::bold(truncate(&studio.video.films.title, 34), 15.0));
            ui.label(theme::weak(summary));
        });
    });
}

fn preview_stage(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, r: Rect) {
    ui.painter().rect_filled(r, 12, *PANEL);
    let inner = r.shrink2(vec2(14.0, 10.0));
    let transport_h = 34.0;
    let screen_r = Rect::from_min_max(inner.min, pos2(inner.max.x, (inner.max.y - transport_h - 8.0).max(inner.min.y + 60.0)));
    let trans_r = Rect::from_min_max(pos2(inner.min.x, screen_r.max.y + 8.0), inner.max);

    ui.painter().rect_filled(screen_r, 8, FILM_BG);
    let resp = ui.interact(screen_r, ui.id().with("film-stage-screen"), Sense::click());
    if resp.clicked() {
        studio.video.films.toggle_play();
    }

    let t = studio.video.films.playhead;
    let active_video = active_video_clips(studio, t);

    // Draw bottom-to-top visible video clips at playhead `t`
    if active_video.is_empty() {
        ui.painter().text(
            screen_r.center(),
            Align2::CENTER_CENTER,
            "Add shots on V1 or move the playhead over a shot",
            FontId::proportional(13.5),
            *TEXT3,
        );
    } else {
        let mut badge_parts = Vec::new();
        for (track_code, shot_num, clip) in &active_video {
            let tag = match shot_num {
                Some(n) => format!("Shot {n} · {}", truncate(&clip.name, 22)),
                None => format!("{track_code} · {}", truncate(&clip.name, 22)),
            };
            badge_parts.push(tag);

            if clip.is_planned() {
                // Dimmed start frame preview if linked, plus dashed planned cue
                if let Some(FrameSource::File { path, .. }) = &clip.start_frame
                    && let Some(tex) = thumb(ctx, &mut studio.textures, path, 512)
                {
                    crate::ui::picture_in(ui, &tex, screen_r, false);
                    ui.painter().rect_filled(screen_r, 8, theme::shade(165));
                }
                ui.painter().rect_stroke(screen_r.shrink(14.0), 8, Stroke::new(1.5, *EDGE), StrokeKind::Inside);
                ui.painter().text(
                    screen_r.center() - vec2(0.0, 18.0),
                    Align2::CENTER_CENTER,
                    format!("{}  PLANNED SHOT · {}", icon::SPARKLE, clip.gen_mode.short().to_uppercase()),
                    theme::semibold(12.5),
                    *ACCENT,
                );
                ui.painter().text(
                    screen_r.center() + vec2(0.0, 6.0),
                    Align2::CENTER_CENTER,
                    truncate(&clip.name, 40),
                    theme::semibold(17.0),
                    OVER,
                );
                ui.painter().text(
                    screen_r.center() + vec2(0.0, 28.0),
                    Align2::CENTER_CENTER,
                    "Configure generation mode on the left and press Generate",
                    FontId::proportional(12.0),
                    theme::OVER2,
                );
            } else if clip.kind == ClipKind::Title {
                let band = Rect::from_min_max(
                    pos2(screen_r.min.x + 24.0, screen_r.min.y + screen_r.height() * 0.68),
                    pos2(screen_r.max.x - 24.0, screen_r.min.y + screen_r.height() * 0.90),
                );
                ui.painter().rect_filled(band, 8, theme::shade(175));
                let title_str = if clip.title_text.is_empty() { clip.name.as_str() } else { clip.title_text.as_str() };
                ui.painter().text(band.center() - vec2(0.0, 8.0), Align2::CENTER_CENTER, title_str, theme::semibold(20.0), OVER);
                if !clip.subtitle_text.is_empty() {
                    ui.painter().text(
                        band.center() + vec2(0.0, 13.0),
                        Align2::CENTER_CENTER,
                        &clip.subtitle_text,
                        theme::medium(12.5),
                        *ACCENT,
                    );
                }
            } else if clip.kind == ClipKind::Picture {
                if let Some(p) = clip_file(studio, clip)
                    && let Some(tex) = thumb(ctx, &mut studio.textures, &p, 768)
                {
                    crate::ui::picture_in(ui, &tex, screen_r, false);
                }
            } else if let Some(path) = clip_file(studio, clip) {
                let local_t = (t - clip.start + clip.trim_in).max(0.0);
                match studio.video.films.preview.frame_at(ctx, &path, local_t) {
                    super::preview::PreviewFrame::Ready(tex) => {
                        crate::ui::picture_in(ui, &tex, screen_r, false);
                    }
                    super::preview::PreviewFrame::Loading => {
                        // Keep clean dark FILM_BG while frame 0 decodes instead of flashing a mid-clip poster.
                    }
                    super::preview::PreviewFrame::Error(err) => {
                        if let Some(poster) = super::super::poster(&path).and_then(|p| thumb(ctx, &mut studio.textures, &p, 768)) {
                            crate::ui::picture_in(ui, &poster, screen_r, false);
                        } else {
                            ui.painter().text(
                                screen_r.center(),
                                Align2::CENTER_CENTER,
                                truncate(&err, 64),
                                FontId::proportional(12.0),
                                *TEXT3,
                            );
                        }
                    }
                }
            }
        }

        // Pre-warm the next upcoming video clip's initial frame (and first clip when looping near EOF)
        // so clip transitions display frame 0 immediately without any flash or decode stall.
        prewarm_upcoming_clips(studio, ctx, t);

        // Top-left active shot overlay pill
        let badge = badge_parts.join("  +  ");
        let g = ui.painter().layout_no_wrap(badge, theme::medium(11.0), OVER);
        let br = Rect::from_min_size(screen_r.min + vec2(8.0, 8.0), g.size() + vec2(14.0, 8.0));
        ui.painter().rect_filled(br, 6, theme::shade(185));
        ui.painter().galley(br.min + vec2(7.0, 4.0), g, OVER);
    }

    // Top-right timecode pill
    let tc = clock(t);
    let tg = ui.painter().layout_no_wrap(tc, theme::medium(11.5), OVER);
    let tr_box = Rect::from_min_size(pos2(screen_r.max.x - tg.size().x - 22.0, screen_r.min.y + 8.0), tg.size() + vec2(14.0, 8.0));
    ui.painter().rect_filled(tr_box, 6, theme::shade(185));
    ui.painter().galley(tr_box.min + vec2(7.0, 4.0), tg, OVER);

    if !studio.video.films.playing && resp.hovered() {
        ui.painter().circle_filled(screen_r.center(), 26.0, theme::shade(160));
        ui.painter().text(screen_r.center(), Align2::CENTER_CENTER, icon::PLAY, FontId::proportional(24.0), OVER);
    }

    // Transport bar
    ui.scope_builder(egui::UiBuilder::new().max_rect(trans_r).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        let playing = studio.video.films.playing;
        let (pr, presp) = ui.allocate_exact_size(vec2(32.0, 32.0), Sense::click());
        ui.painter().circle_filled(pr.center(), 15.0, if presp.hovered() { theme::EMBER_HI } else { theme::EMBER });
        ui.painter().text(
            pr.center(),
            Align2::CENTER_CENTER,
            if playing { icon::PAUSE } else { icon::PLAY },
            FontId::proportional(15.0),
            theme::ON_EMBER,
        );
        if presp.on_hover_text("Play / Pause (Space)").clicked() {
            studio.video.films.toggle_play();
        }

        if theme::icon_button(ui, icon::SKIP_BACK, false, "Previous shot").clicked() {
            jump_cut(studio, -1);
        }
        if theme::icon_button(ui, icon::CARET_LEFT, false, "Back 1 frame").clicked() {
            let step = 1.0 / studio.video.films.info.fps.max(1) as f64;
            studio.video.films.stop_playback();
            studio.video.films.seek(studio.video.films.playhead - step);
        }
        if theme::icon_button(ui, icon::CARET_RIGHT, false, "Forward 1 frame").clicked() {
            let step = 1.0 / studio.video.films.info.fps.max(1) as f64;
            studio.video.films.stop_playback();
            studio.video.films.seek(studio.video.films.playhead + step);
        }
        if theme::icon_button(ui, icon::SKIP_FORWARD, false, "Next shot").clicked() {
            jump_cut(studio, 1);
        }

        let dur = studio.video.films.info.duration();
        let frame = (studio.video.films.playhead * studio.video.films.info.fps.max(1) as f64).round() as u64;
        ui.add_space(4.0);
        ui.label(theme::bold(clock(studio.video.films.playhead), 13.0));
        ui.label(theme::weak(format!("/ {} · frame {frame}", clock(dur))));

        if let Some(err) = studio.video.films.audio_error() {
            ui.add_space(6.0);
            ui.label(RichText::new(format!("{}  no sound device", icon::SPEAKER_SLASH)).size(11.0).color(*WARN)).on_hover_text(err);
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let mut v = studio.video.films.volume;
            if theme::slider(ui, &mut v, 0.0..=1.0, 96.0).changed() {
                studio.video.films.set_volume(v);
            }
            let glyph = if v <= 0.001 {
                icon::SPEAKER_X
            } else if v < 0.5 {
                icon::SPEAKER_LOW
            } else {
                icon::SPEAKER_HIGH
            };
            if ui
                .add(egui::Button::new(RichText::new(glyph).size(15.0).color(*TEXT2)).frame(false))
                .on_hover_text(if v <= 0.001 { "Unmute preview audio" } else { "Mute preview audio" })
                .clicked()
            {
                studio.video.films.toggle_mute();
            }
            ui.add_space(8.0);
            let looping = studio.video.films.looping;
            if theme::icon_button(ui, icon::REPEAT, looping, "Loop film playback").clicked() {
                studio.video.films.set_loop(!looping);
            }
        });
    });
}

pub(super) fn active_video_clips(studio: &Studio, t: f64) -> Vec<(String, Option<usize>, artlab_core::films::FilmClip)> {
    let info = &studio.video.films.info;
    let story = info.story_shot_indices();
    let mut out = Vec::new();
    for tr in info.tracks.iter().filter(|tr| tr.kind == TrackKind::Video && tr.visible).rev() {
        // Use half-open [start, end) intervals so cut boundaries (clip1.end == clip2.start) match ONLY the incoming clip.
        let mut matched_any = false;
        for (ci, clip) in info.clips.iter().enumerate() {
            if clip.track_id == tr.id && t >= clip.start && t < clip.end() {
                let snum = if tr.story { story.iter().position(|&x| x == ci).map(|p| p + 1) } else { None };
                out.push((tr.code.clone(), snum, clip.clone()));
                matched_any = true;
            }
        }
        // When parked at the exact end of the track/film with no incoming clip, hold the final frame of the ending clip.
        if !matched_any {
            for (ci, clip) in info.clips.iter().enumerate() {
                if clip.track_id == tr.id && t >= clip.start && (t - clip.end()).abs() <= 1e-4 {
                    let snum = if tr.story { story.iter().position(|&x| x == ci).map(|p| p + 1) } else { None };
                    out.push((tr.code.clone(), snum, clip.clone()));
                    break;
                }
            }
        }
    }
    out
}

fn prewarm_upcoming_clips(studio: &mut Studio, ctx: &egui::Context, t: f64) {
    let info = &studio.video.films.info;
    let lookahead = 2.0;
    let dur = info.duration();
    let looping = studio.video.films.looping;
    let mut targets: Vec<(std::path::PathBuf, f64)> = Vec::new();

    for tr in info.tracks.iter().filter(|tr| tr.kind == TrackKind::Video && tr.visible) {
        let next = info
            .clips
            .iter()
            .filter(|c| c.track_id == tr.id && c.kind == ClipKind::Shot && !c.is_planned() && c.start > t && c.start <= t + lookahead)
            .min_by(|a, b| a.start.total_cmp(&b.start));
        if let Some(c) = next
            && let Some(p) = clip_file(studio, c)
            && !targets.iter().any(|(ep, _)| ep == &p)
        {
            targets.push((p, c.trim_in.max(0.0)));
        }
        if looping && dur > 0.5 && t >= dur - lookahead {
            let first = info
                .clips
                .iter()
                .filter(|c| c.track_id == tr.id && c.kind == ClipKind::Shot && !c.is_planned())
                .min_by(|a, b| a.start.total_cmp(&b.start));
            if let Some(c) = first
                && let Some(p) = clip_file(studio, c)
                && !targets.iter().any(|(ep, _)| ep == &p)
            {
                targets.push((p, c.trim_in.max(0.0)));
            }
        }
    }

    for (path, at) in targets.into_iter().take(2) {
        studio.video.films.preview.prewarm(ctx, &path, at);
    }
}

fn jump_cut(studio: &mut Studio, dir: i32) {
    let info = &studio.video.films.info;
    let mut cuts = vec![0.0, info.duration()];
    for i in info.story_shot_indices() {
        cuts.push(info.clips[i].start);
        cuts.push(info.clips[i].end());
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup_by(|a, b| (*a - *b).abs() < 0.02);
    let now = studio.video.films.playhead;
    let target = if dir > 0 {
        cuts.into_iter().find(|&t| t > now + 0.05).unwrap_or(info.duration())
    } else {
        cuts.into_iter().rev().find(|&t| t < now - 0.05).unwrap_or(0.0)
    };
    studio.video.films.seek(target);
}

fn timeline(ui: &mut egui::Ui, studio: &mut Studio, r: Rect) {
    ui.painter().rect_filled(r, 12, *PANEL);

    let toolbar_r = Rect::from_min_size(r.min, vec2(r.width(), TOOLBAR_H));
    timeline_toolbar(ui, studio, toolbar_r);
    ui.painter().hline(r.x_range(), toolbar_r.max.y, Stroke::new(1.0, *HAIR));

    let body_r = Rect::from_min_max(pos2(r.min.x, toolbar_r.max.y + 1.0), r.max);
    let headers_r = Rect::from_min_max(body_r.min, pos2(body_r.min.x + TRACK_HEADER_W, body_r.max.y));
    let lanes_r = Rect::from_min_max(pos2(headers_r.max.x + 1.0, body_r.min.y), body_r.max);
    ui.painter().vline(headers_r.max.x, body_r.y_range(), Stroke::new(1.0, *LINE));

    // Track headers corner
    let corner_r = Rect::from_min_size(headers_r.min, vec2(headers_r.width(), RULER_H));
    ui.painter().rect_filled(corner_r, 0, *SIDE);
    ui.painter().hline(corner_r.x_range(), corner_r.max.y, Stroke::new(1.0, *HAIR));
    ui.painter().text(pos2(corner_r.min.x + 10.0, corner_r.center().y), Align2::LEFT_CENTER, "TRACKS", theme::medium(10.0), *TEXT3);
    ui.painter().text(
        pos2(corner_r.max.x - 10.0, corner_r.center().y),
        Align2::RIGHT_CENTER,
        studio.video.films.info.tracks.len().to_string(),
        FontId::proportional(10.5),
        *TEXT3,
    );

    // Track add buttons footer on left column
    let add_h = 32.0;
    let add_r = Rect::from_min_max(pos2(headers_r.min.x, headers_r.max.y - add_h), headers_r.max);
    let track_list_r = Rect::from_min_max(pos2(headers_r.min.x, corner_r.max.y), pos2(headers_r.max.x, add_r.min.y));

    ui.painter().hline(add_r.x_range(), add_r.min.y, Stroke::new(1.0, *HAIR));
    ui.scope_builder(
        egui::UiBuilder::new().max_rect(add_r.shrink2(vec2(6.0, 4.0))).layout(egui::Layout::left_to_right(egui::Align::Center)),
        |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let sel_n = studio.video.films.selected_tracks.len();
            let gw = 60.0;
            let bw = ((add_r.width() - gw - 20.0) / 2.0).max(56.0);
            if ui.add_sized(vec2(bw, 22.0), egui::Button::new(RichText::new("+ Video").size(10.5))).clicked() {
                studio.video.films.info.add_track(TrackKind::Video, None);
                keep(studio);
            }
            if ui.add_sized(vec2(bw, 22.0), egui::Button::new(RichText::new("+ Audio").size(10.5))).clicked() {
                studio.video.films.info.add_track(TrackKind::Audio, None);
                keep(studio);
            }
            let can_group = sel_n >= 2;
            if ui
                .add_enabled(
                    can_group,
                    egui::Button::new(RichText::new(format!("{} Group", icon::STACK)).size(10.5)).min_size(vec2(gw, 22.0)),
                )
                .on_hover_text(if can_group {
                    "Group the selected tracks together"
                } else {
                    "Ctrl+click 2+ track headers (or right-click a track) to group tracks"
                })
                .clicked()
            {
                let ids = studio.video.films.selected_tracks.clone();
                if studio.video.films.info.group_tracks(&ids, None).is_some() {
                    keep(studio);
                    studio.toast(format!("Grouped {} tracks", ids.len()), false);
                }
            }
        },
    );

    // Ruler + horizontal scrollable lanes strictly bounded to `lanes_r`.
    let px = studio.video.films.px_per_sec.clamp(4.0, 100.0);
    let drag_extent = studio.video.films.drag.as_ref().and_then(|d| {
        if d.kind != DragKind::TrimRight {
            return None;
        }
        let sd = d.source_dur?;
        let c = studio.video.films.info.clips.iter().find(|c| c.id == d.clip_id)?;
        Some(c.start + (sd - c.trim_in.max(0.0)).max(0.0))
    });
    let dur = studio.video.films.info.duration().max(drag_extent.unwrap_or(0.0)).max(12.0) + 8.0;
    let total_w = (dur as f32 * px + 160.0).max(lanes_r.width());

    let scroll_out = ui
        .scope_builder(egui::UiBuilder::new().max_rect(lanes_r), |ui| {
            ui.set_clip_rect(lanes_r);
            egui::ScrollArea::both().id_salt("film-timeline-scroll").auto_shrink([false, false]).show(ui, |ui| {
                let mut total_h = RULER_H;
                let mut audio_seen = false;
                for tr in &studio.video.films.info.tracks {
                    if tr.kind == TrackKind::Audio && !audio_seen {
                        audio_seen = true;
                        total_h += 5.0;
                    }
                    total_h += if tr.story { STORY_TRACK_H } else { NORMAL_TRACK_H };
                }
                let (canvas_r, _) = ui.allocate_exact_size(vec2(total_w, total_h.max(lanes_r.height())), Sense::hover());

                // Ruler strip at top of canvas
                let ruler_r = Rect::from_min_size(canvas_r.min, vec2(canvas_r.width(), RULER_H));
                ui.painter().rect_filled(ruler_r, 0, *SIDE);
                ui.painter().hline(ruler_r.x_range(), ruler_r.max.y, Stroke::new(1.0, *HAIR));
                let ruler_resp = ui.interact(ruler_r, ui.id().with("film-ruler"), Sense::click_and_drag());
                if let Some(pos) = ruler_resp.interact_pointer_pos().filter(|_| ruler_resp.clicked() || ruler_resp.dragged()) {
                    let t = ((pos.x - canvas_r.min.x) / px).max(0.0) as f64;
                    studio.video.films.seek(t);
                }
                let step_sec: f64 = if px >= 54.0 {
                    1.0
                } else if px >= 28.0 {
                    2.0
                } else if px >= 12.0 {
                    5.0
                } else if px >= 6.0 {
                    15.0
                } else {
                    30.0
                };
                let vis_x = ui.clip_rect().x_range();
                let first_tick = (((vis_x.min - canvas_r.min.x) / px).max(0.0) as f64 / step_sec).floor() * step_sec;
                let last_tick = (((vis_x.max - canvas_r.min.x) / px).max(0.0) as f64 + step_sec).min(dur);
                let mut s = first_tick.max(0.0);
                while s <= last_tick {
                    let x = canvas_r.min.x + (s as f32) * px;
                    ui.painter().vline(x, (ruler_r.max.y - 9.0)..=ruler_r.max.y, Stroke::new(1.0, *EDGE));
                    ui.painter().text(
                        pos2(x + 3.0, ruler_r.min.y + 7.0),
                        Align2::LEFT_CENTER,
                        format!("{}:{:02}", (s / 60.0) as u64, (s % 60.0) as u64),
                        FontId::proportional(9.5),
                        *TEXT3,
                    );
                    s += step_sec;
                }

                // Precompute each lane's vertical bounds so dragging clips vertically can move them across tracks of the same kind.
                let tracks = studio.video.films.info.tracks.clone();
                let mut lane_bounds: Vec<(String, TrackKind, bool, f32, f32)> = Vec::with_capacity(tracks.len());
                {
                    let mut ly = ruler_r.max.y;
                    let mut div = false;
                    for tr in &tracks {
                        if tr.kind == TrackKind::Audio && !div {
                            div = true;
                            ly += 5.0;
                        }
                        let lh = if tr.story { STORY_TRACK_H } else { NORMAL_TRACK_H };
                        lane_bounds.push((tr.id.clone(), tr.kind, tr.locked, ly, ly + lh));
                        ly += lh;
                    }
                }

                // Draw lanes & clips
                let story_indices = studio.video.films.info.story_shot_indices();
                let mut y = ruler_r.max.y;
                let mut divided = false;
                let mut clicked_clip: Option<(String, bool)> = None;
                let mut remove_id: Option<(String, bool)> = None;
                let mut do_group_clips = false;
                let mut ungroup_id: Option<String> = None;
                let mut cycle_join: Option<String> = None;
                let mut append_mode: Option<ShotGenMode> = None;
                let mut active_resize: Option<ResizeOverlay> = None;
                let selected_id = studio.video.films.selected_clip.clone();
                let selected_clips = studio.video.films.selected_clips.clone();
                let selected_group_id = selected_id
                    .as_deref()
                    .and_then(|cid| studio.video.films.info.clips.iter().find(|c| c.id == cid))
                    .and_then(|c| c.group_id.clone());
                let multi_mod = ui.input(|i| i.modifiers.ctrl || i.modifiers.shift || i.modifiers.command);

                for (ti, tr) in tracks.iter().enumerate() {
                    if tr.kind == TrackKind::Audio && !divided {
                        divided = true;
                        let div_r = Rect::from_min_size(pos2(canvas_r.min.x, y), vec2(canvas_r.width(), 5.0));
                        ui.painter().rect_filled(div_r, 0, *theme::BG);
                        y += 5.0;
                    }
                    let h = if tr.story { STORY_TRACK_H } else { NORMAL_TRACK_H };
                    let lane_r = Rect::from_min_size(pos2(canvas_r.min.x, y), vec2(canvas_r.width(), h));
                    ui.painter().rect_filled(lane_r, 0, if ti % 2 == 0 { *SIDE } else { *PANEL });
                    ui.painter().hline(lane_r.x_range(), lane_r.max.y, Stroke::new(1.0, *HAIR));

                    let lane_clips: Vec<(usize, artlab_core::films::FilmClip)> = studio
                        .video
                        .films
                        .info
                        .clips
                        .iter()
                        .enumerate()
                        .filter(|(_, c)| c.track_id == tr.id)
                        .map(|(i, c)| (i, c.clone()))
                        .collect();

                    let track_color = track_accent(tr, ti, &studio.video.films.info.track_groups);
                    let active_audio = tr.kind == TrackKind::Video || studio.video.films.info.audio_track_active(&tr.id);
                    let muted = (tr.kind == TrackKind::Video && !tr.visible) || !active_audio;

                    for (ci, c) in &lane_clips {
                        let x0 = canvas_r.min.x + (c.start as f32) * px;
                        let cw = ((c.duration as f32) * px).max(34.0);
                        let cr = Rect::from_min_max(pos2(x0, lane_r.min.y + 4.0), pos2(x0 + cw, lane_r.max.y - 4.0));
                        let sel = selected_id.as_deref() == Some(c.id.as_str()) || selected_clips.contains(&c.id);
                        let partner_sel = !sel && selected_group_id.is_some() && c.group_id.as_deref() == selected_group_id.as_deref();

                        let fill = if c.is_planned() {
                            *CARD
                        } else if sel {
                            *PICKED
                        } else {
                            theme::faded(track_color, if muted { 0.08 } else { 0.22 })
                        };
                        let stroke_col = if sel {
                            theme::EMBER
                        } else if partner_sel {
                            theme::faded(theme::EMBER, 0.72)
                        } else if c.is_planned() {
                            *EDGE
                        } else {
                            theme::faded(track_color, if muted { 0.35 } else { 0.78 })
                        };
                        ui.painter().rect_filled(cr, 7, fill);
                        ui.painter().rect_stroke(
                            cr,
                            7,
                            Stroke::new(
                                if sel {
                                    1.8
                                } else if partner_sel {
                                    1.4
                                } else {
                                    1.1
                                },
                                stroke_col,
                            ),
                            StrokeKind::Inside,
                        );

                        // Non-overlapping interior body vs 7px trim handles so edge-trimming always works.
                        let edge = if cw > 28.0 { 7.0 } else { 0.0 };
                        let body_r = Rect::from_min_max(pos2(cr.min.x + edge, cr.min.y), pos2(cr.max.x - edge, cr.max.y));
                        let left_h = Rect::from_min_max(cr.min, pos2(cr.min.x + edge, cr.max.y));
                        let right_h = Rect::from_min_max(pos2(cr.max.x - edge, cr.min.y), cr.max);
                        let br = ui.interact(body_r, ui.id().with(("clip-body", &c.id)), Sense::click_and_drag());
                        let lr = ui.interact(left_h, ui.id().with(("trim-l", &c.id)), Sense::drag());
                        let rr = ui.interact(right_h, ui.id().with(("trim-r", &c.id)), Sense::drag());

                        if edge > 0.0 && (lr.hovered() || rr.hovered()) {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                        }
                        if br.clicked() || lr.drag_started() || rr.drag_started() || br.drag_started() {
                            clicked_clip = Some((c.id.clone(), multi_mod && br.clicked()));
                        }
                        br.context_menu(|ui| {
                            if selected_clips.len() >= 2
                                && ui.button(format!("{}  Group {} selected clips (Ctrl+G)", icon::LINK, selected_clips.len())).clicked()
                            {
                                do_group_clips = true;
                                ui.close();
                            }
                            if c.group_id.is_some() && ui.button(format!("{}  Ungroup (Ctrl+Shift+G)", icon::LINK_BREAK)).clicked() {
                                ungroup_id = Some(c.id.clone());
                                ui.close();
                            }
                            if c.group_id.is_some() {
                                if ui.button(format!("{}  Remove group from timeline", icon::TRASH)).clicked() {
                                    remove_id = Some((c.id.clone(), true));
                                    ui.close();
                                }
                                if ui.button(format!("{}  Remove only this clip", icon::TRASH)).clicked() {
                                    remove_id = Some((c.id.clone(), false));
                                    ui.close();
                                }
                            } else if ui.button(format!("{}  Remove from timeline", icon::TRASH)).clicked() {
                                remove_id = Some((c.id.clone(), true));
                                ui.close();
                            }
                        });
                        let src_dur = clip_source_duration(studio, c);
                        if !tr.locked {
                            handle_clip_drag(
                                studio,
                                &c.id,
                                tr.kind,
                                c.start,
                                c.duration,
                                c.looped,
                                src_dur,
                                px,
                                &lane_bounds,
                                &lr,
                                &rr,
                                &br,
                            );
                        }

                        let active_trim_kind = studio
                            .video
                            .films
                            .drag
                            .as_ref()
                            .filter(|d| d.clip_id == c.id && matches!(d.kind, DragKind::TrimLeft | DragKind::TrimRight))
                            .map(|d| d.kind);
                        let is_trimming = active_trim_kind.is_some();

                        // Audio waveform bars for audio/music clips (full real length, viewport-culled).
                        if tr.kind == TrackKind::Audio {
                            let wave = clip_wave(studio, c);
                            draw_audio_bars(
                                ui.painter(),
                                cr,
                                px,
                                c.trim_in,
                                c.looped,
                                track_color,
                                c.volume,
                                wave.as_deref(),
                                src_dur,
                                &c.id,
                            );
                        }

                        // Persistent source-end / loop-seam / past-end indicator on clips with finite source media.
                        if let Some(sd) = src_dur {
                            draw_clip_source_end(
                                ui.painter(),
                                cr,
                                canvas_r.min.x,
                                c.start,
                                c.duration,
                                c.trim_in,
                                sd,
                                c.looped,
                                px,
                                is_trimming,
                            );
                        }

                        // Capture active resize (or right-edge hover preview) to render above neighboring clips.
                        if let Some(kind) = active_trim_kind {
                            let live = studio.video.films.info.clips.iter().find(|x| x.id == c.id).unwrap_or(c);
                            active_resize = Some(ResizeOverlay {
                                kind,
                                active_drag: true,
                                lane_r,
                                clip_start: live.start,
                                clip_dur: live.duration,
                                trim_in: live.trim_in,
                                looped: live.looped,
                                source_dur: src_dur,
                                track_color,
                            });
                        } else if active_resize.is_none()
                            && studio.video.films.drag.is_none()
                            && !tr.locked
                            && edge > 0.0
                            && rr.hovered()
                            && src_dur.is_some()
                        {
                            active_resize = Some(ResizeOverlay {
                                kind: DragKind::TrimRight,
                                active_drag: false,
                                lane_r,
                                clip_start: c.start,
                                clip_dur: c.duration,
                                trim_in: c.trim_in,
                                looped: c.looped,
                                source_dur: src_dur,
                                track_color,
                            });
                        }

                        // Subtle link glyph on grouped clips
                        if c.group_id.is_some() && cw > 38.0 {
                            ui.painter().text(
                                pos2(cr.max.x - 9.0, cr.min.y + 11.0),
                                Align2::RIGHT_CENTER,
                                icon::LINK,
                                FontId::proportional(10.0),
                                if sel || partner_sel { *ACCENT } else { *TEXT2 },
                            );
                        }

                        // Clip labels
                        if tr.story {
                            let snum = story_indices.iter().position(|&x| x == *ci).map_or(1, |p| p + 1);
                            let has_left_join = snum > 1
                                && story_indices
                                    .get(snum - 2)
                                    .is_some_and(|&pi| (c.start - studio.video.films.info.clips[pi].end()).abs() < 0.6);
                            let title_x = cr.min.x + if has_left_join { 17.0 } else { 7.0 };
                            let title_w = (cr.max.x - title_x - 6.0).max(20.0);
                            ui.painter().text(
                                pos2(title_x, cr.min.y + 12.0),
                                Align2::LEFT_CENTER,
                                truncate(&format!("{snum}  {}", c.name), (title_w / 6.5).max(4.0) as usize),
                                theme::semibold(11.5),
                                *TEXT,
                            );
                            let cont = if !c.is_planned() && c.prompt.trim().is_empty() {
                                "Imported clip"
                            } else {
                                match c.gen_mode {
                                    ShotGenMode::Continue => "Continue ←",
                                    ShotGenMode::Frames if matches!(c.start_frame, Some(FrameSource::PrevLast)) => "Start/End · ← prev",
                                    ShotGenMode::Frames => "Start/End",
                                    ShotGenMode::References => "Refs @",
                                    ShotGenMode::Text => "Text",
                                }
                            };
                            ui.painter().text(
                                pos2(cr.min.x + 7.0, cr.center().y + 1.0),
                                Align2::LEFT_CENTER,
                                truncate(cont, ((cw - 12.0) / 6.0).max(4.0) as usize),
                                theme::medium(10.0),
                                *ACCENT,
                            );
                            let sub = if c.is_planned() { "Planned".to_string() } else { format!("{:.1}s", c.duration) };
                            ui.painter().text(
                                pos2(cr.min.x + 7.0, cr.max.y - 10.0),
                                Align2::LEFT_CENTER,
                                sub,
                                FontId::proportional(9.5),
                                *TEXT2,
                            );
                        } else {
                            ui.painter().text(
                                pos2(cr.min.x + 7.0, cr.min.y + 12.0),
                                Align2::LEFT_CENTER,
                                truncate(&c.name, ((cw - 14.0) / 6.5).max(4.0) as usize),
                                theme::medium(11.0),
                                *TEXT,
                            );
                            let sub = if tr.kind == TrackKind::Audio {
                                format!("{} · {:.1}s", vol_db(c.volume), c.duration)
                            } else {
                                format!("{:.1}s", c.duration)
                            };
                            ui.painter().text(
                                pos2(cr.min.x + 7.0, cr.max.y - 10.0),
                                Align2::LEFT_CENTER,
                                sub,
                                FontId::proportional(9.5),
                                *TEXT2,
                            );
                        }
                    }

                    // Continuity join buttons + end-of-chain "+ Continue / + Next shot" ghost card on V1 Story track
                    if tr.story {
                        for pair in story_indices.windows(2) {
                            let prev = &studio.video.films.info.clips[pair[0]];
                            let cur = &studio.video.films.info.clips[pair[1]];
                            if (cur.start - prev.end()).abs() < 0.6 {
                                let jx = canvas_r.min.x + (cur.start as f32) * px;
                                let linked =
                                    cur.gen_mode == ShotGenMode::Continue || matches!(cur.start_frame, Some(FrameSource::PrevLast));
                                let sym = match cur.transition {
                                    Transition::Cut => {
                                        if cur.gen_mode == ShotGenMode::Continue {
                                            "→"
                                        } else {
                                            "|"
                                        }
                                    }
                                    Transition::Crossfade => "◐",
                                    Transition::FadeBlack => "◧",
                                };
                                let jr = Rect::from_center_size(pos2(jx, lane_r.min.y + 10.0), vec2(26.0, 17.0));
                                let resp = ui.interact(jr, ui.id().with(("join", &cur.id)), Sense::click());
                                ui.painter().rect_filled(jr, 8, if linked { *PICKED } else { *PANEL });
                                ui.painter().rect_stroke(
                                    jr,
                                    8,
                                    Stroke::new(1.2, if linked || resp.hovered() { *ACCENT } else { *EDGE }),
                                    StrokeKind::Inside,
                                );
                                ui.painter().text(
                                    jr.center(),
                                    Align2::CENTER_CENTER,
                                    sym,
                                    FontId::proportional(10.5),
                                    if linked { *ACCENT } else { *TEXT2 },
                                );
                                if resp.on_hover_text("Click to cycle join (Cut / Crossfade / Fade in)").clicked() {
                                    cycle_join = Some(cur.id.clone());
                                }
                            }
                        }

                        let end_sec = story_indices.last().map_or(0.0, |&i| studio.video.films.info.clips[i].end());
                        let gx = canvas_r.min.x + (end_sec as f32) * px + 8.0;
                        let gr = Rect::from_min_max(pos2(gx, lane_r.min.y + 6.0), pos2(gx + 118.0, lane_r.max.y - 6.0));
                        ui.painter().rect_stroke(gr, 7, Stroke::new(1.0, *EDGE), StrokeKind::Inside);
                        let top_b = Rect::from_min_max(gr.min + vec2(4.0, 4.0), pos2(gr.max.x - 4.0, gr.center().y - 2.0));
                        let bot_b = Rect::from_min_max(pos2(gr.min.x + 4.0, gr.center().y + 2.0), gr.max - vec2(4.0, 4.0));
                        let r1 = ui
                            .interact(top_b, ui.id().with("ghost-cont"), Sense::click())
                            .on_hover_text("Continue seamlessly from the previous shot's last frame");
                        let r2 = ui
                            .interact(bot_b, ui.id().with("ghost-next"), Sense::click())
                            .on_hover_text("Add a fresh new shot (does not start from the previous shot's last frame)");
                        ui.painter().rect_filled(top_b, 5, if r1.hovered() { *CARD_HI } else { *PICKED });
                        ui.painter().text(top_b.center(), Align2::CENTER_CENTER, "+ Continue", theme::medium(10.5), *ACCENT);
                        ui.painter().rect_filled(bot_b, 5, if r2.hovered() { *CARD_HI } else { *CARD });
                        ui.painter().text(bot_b.center(), Align2::CENTER_CENTER, "+ Next shot", FontId::proportional(10.5), *TEXT2);
                        if r1.clicked() {
                            append_mode = Some(if story_indices.is_empty() { ShotGenMode::Text } else { ShotGenMode::Continue });
                        }
                        if r2.clicked() {
                            append_mode = Some(ShotGenMode::Text);
                        }
                    }

                    y += h;
                }

                // Active extending/resizing track-end guide, ghost extent & live readout pill
                if let Some(ov) = active_resize {
                    draw_resize_overlay(ui.painter(), &ov, canvas_r.min.x, px, ruler_r.max.y);
                }

                // Full-height Ember playhead needle
                let ph_x = canvas_r.min.x + (studio.video.films.playhead as f32) * px;
                ui.painter().vline(ph_x, canvas_r.y_range(), Stroke::new(2.0, theme::EMBER));
                ui.painter().circle_filled(pos2(ph_x, ruler_r.min.y + 6.0), 5.0, theme::EMBER);

                if let Some((cid, whole_group)) = remove_id {
                    if whole_group {
                        remove_clip(studio, &cid);
                    } else {
                        remove_single_clip(studio, &cid);
                    }
                } else if do_group_clips {
                    let ids = studio.video.films.selected_clips.clone();
                    if studio.video.films.info.group_clips(&ids).is_some() {
                        keep(studio);
                        studio.toast(format!("Grouped {} clips", ids.len()), false);
                    }
                } else if let Some(cid) = ungroup_id {
                    if studio.video.films.info.ungroup_clip(&cid) {
                        keep(studio);
                        studio.toast("Ungrouped clips", false);
                    }
                } else if let Some((cid, toggle)) = clicked_clip {
                    if toggle {
                        if let Some(pos) = studio.video.films.selected_clips.iter().position(|id| id == &cid) {
                            if studio.video.films.selected_clips.len() > 1 {
                                studio.video.films.selected_clips.remove(pos);
                            }
                        } else {
                            studio.video.films.selected_clips.push(cid.clone());
                        }
                        studio.video.films.selected_clip = Some(cid);
                    } else {
                        select_single_clip(&mut studio.video.films, Some(cid));
                    }
                    studio.video.films.tab = FilmTab::Shot;
                }
                if let Some(cid) = cycle_join
                    && let Some(c) = studio.video.films.info.clips.iter_mut().find(|c| c.id == cid)
                {
                    c.transition = c.transition.next();
                    c.trans_dur = if c.transition == Transition::Cut { 0.0 } else { 0.4 };
                    keep(studio);
                }
                if let Some(mode) = append_mode {
                    let id = studio.video.films.info.add_planned_shot(mode, None, "", 5.0);
                    select_single_clip(&mut studio.video.films, Some(id));
                    studio.video.films.tab = FilmTab::Shot;
                    keep(studio);
                }
            })
        })
        .inner;

    // Draw track headers vertically synced with scroll area
    let scroll_y = scroll_out.state.offset.y;
    studio.video.films.scroll_x = scroll_out.state.offset.x;
    draw_track_headers(ui, studio, track_list_r, scroll_y);
}

fn draw_track_headers(ui: &mut egui::Ui, studio: &mut Studio, area: Rect, scroll_y: f32) {
    let mut y = area.min.y - scroll_y;
    let mut divided = false;
    let any_solo = studio.video.films.info.tracks.iter().any(|t| t.kind == TrackKind::Audio && t.solo);
    let track_count = studio.video.films.info.tracks.len();
    let track_groups = studio.video.films.info.track_groups.clone();
    let multi_mod = ui.input(|i| i.modifiers.ctrl || i.modifiers.shift || i.modifiers.command);
    let mut do_remove: Option<String> = None;
    let mut do_move: Option<(String, bool)> = None;
    let mut do_add_media: Option<String> = None;
    let mut do_group_selected = false;
    let mut do_new_group_for: Option<String> = None;
    let mut do_add_to_group: Option<(String, String)> = None;
    let mut do_remove_from_group: Option<String> = None;
    let mut do_ungroup_tracks: Option<String> = None;
    let mut do_group_mute: Option<(String, bool)> = None;
    let mut do_group_lock: Option<(String, bool)> = None;
    let mut clicked_track: Option<String> = None;
    let mut changed = false;

    let mut clip_ui = ui.new_child(egui::UiBuilder::new().max_rect(area));
    clip_ui.set_clip_rect(area);

    for ti in 0..track_count {
        let tr = studio.video.films.info.tracks[ti].clone();
        if tr.kind == TrackKind::Audio && !divided {
            divided = true;
            let div_r = Rect::from_min_size(pos2(area.min.x, y), vec2(area.width(), 5.0));
            clip_ui.painter().rect_filled(div_r, 0, *theme::BG);
            y += 5.0;
        }
        let h = if tr.story { STORY_TRACK_H } else { NORMAL_TRACK_H };
        let row_r = Rect::from_min_size(pos2(area.min.x, y), vec2(area.width(), h));
        y += h;
        if row_r.max.y < area.min.y || row_r.min.y > area.max.y {
            continue;
        }

        let muted = if tr.kind == TrackKind::Video { !tr.visible } else { tr.muted || (any_solo && !tr.solo) };
        let tr_selected = studio.video.films.selected_tracks.contains(&tr.id);
        let tr_group = tr.group_id.as_deref().and_then(|gid| track_groups.iter().find(|g| g.id == gid)).cloned();
        let stripe_col = track_accent(&tr, ti, &track_groups);

        clip_ui.painter().rect_filled(row_r, 0, if tr_selected { *PICKED } else { *PANEL });
        clip_ui.painter().hline(row_r.x_range(), row_r.max.y, Stroke::new(1.0, *HAIR));
        let stripe = Rect::from_min_max(
            pos2(row_r.min.x, row_r.min.y + 4.0),
            pos2(row_r.min.x + if tr_group.is_some() { 4.5 } else { 3.0 }, row_r.max.y - 4.0),
        );
        clip_ui.painter().rect_filled(stripe, 2, stripe_col);

        // Click selects track (Ctrl/Shift multi-selects for track grouping); right-click opens full track/group menu.
        let row_resp = clip_ui.interact(row_r, clip_ui.id().with(("track-hdr", &tr.id)), Sense::click());
        if row_resp.clicked() {
            clicked_track = Some(tr.id.clone());
        }
        let sel_count = studio.video.films.selected_tracks.len();
        row_resp.context_menu(|ui| {
            if ui.button(format!("{}  Add media to {}…", icon::PLUS, tr.code)).clicked() {
                do_add_media = Some(tr.id.clone());
                ui.close();
            }
            if ui.button(format!("{}  Rename track…", icon::PENCIL_SIMPLE)).clicked() {
                studio.video.films.renaming_track = Some((tr.id.clone(), tr.name.clone()));
                ui.close();
            }
            if ui.button(format!("{}  Move up", icon::CARET_UP)).clicked() {
                do_move = Some((tr.id.clone(), true));
                ui.close();
            }
            if ui.button(format!("{}  Move down", icon::CARET_DOWN)).clicked() {
                do_move = Some((tr.id.clone(), false));
                ui.close();
            }
            ui.separator();
            if sel_count >= 2 && ui.button(format!("{}  Group {sel_count} selected tracks", icon::STACK)).clicked() {
                do_group_selected = true;
                ui.close();
            }
            if ui.button(format!("{}  New track group", icon::STACK)).clicked() {
                do_new_group_for = Some(tr.id.clone());
                ui.close();
            }
            if !track_groups.is_empty() {
                ui.menu_button(format!("{}  Add to track group", icon::LINK), |ui| {
                    for g in &track_groups {
                        let already = tr.group_id.as_deref() == Some(g.id.as_str());
                        if ui.selectable_label(already, &g.name).clicked() && !already {
                            do_add_to_group = Some((tr.id.clone(), g.id.clone()));
                            ui.close();
                        }
                    }
                });
            }
            if let Some(g) = &tr_group {
                if ui.button(format!("{}  Rename group \"{}\"…", icon::PENCIL_SIMPLE, truncate(&g.name, 16))).clicked() {
                    studio.video.films.renaming_group = Some((g.id.clone(), g.name.clone()));
                    ui.close();
                }
                if ui.button(format!("{}  Mute / hide group", icon::SPEAKER_SLASH)).clicked() {
                    do_group_mute = Some((g.id.clone(), true));
                    ui.close();
                }
                if ui.button(format!("{}  Unmute / show group", icon::SPEAKER_HIGH)).clicked() {
                    do_group_mute = Some((g.id.clone(), false));
                    ui.close();
                }
                if ui.button(format!("{}  Lock group", icon::LOCK_SIMPLE)).clicked() {
                    do_group_lock = Some((g.id.clone(), true));
                    ui.close();
                }
                if ui.button(format!("{}  Unlock group", icon::LOCK_SIMPLE_OPEN)).clicked() {
                    do_group_lock = Some((g.id.clone(), false));
                    ui.close();
                }
                if ui.button(format!("{}  Remove track from group", icon::LINK_BREAK)).clicked() {
                    do_remove_from_group = Some(tr.id.clone());
                    ui.close();
                }
                if ui.button(format!("{}  Ungroup \"{}\"", icon::LINK_BREAK, truncate(&g.name, 16))).clicked() {
                    do_ungroup_tracks = Some(g.id.clone());
                    ui.close();
                }
            }
            if !tr.story {
                ui.separator();
                if ui.button(format!("{}  Remove track", icon::TRASH)).clicked() {
                    do_remove = Some(tr.id.clone());
                    ui.close();
                }
            }
        });

        let inner = row_r.shrink2(vec2(8.0, 4.0));
        clip_ui.scope_builder(egui::UiBuilder::new().max_rect(inner), |ui| {
            ui.set_clip_rect(ui.clip_rect().intersect(row_r));
            ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
            ui.spacing_mut().interact_size.y = 20.0;
            ui.horizontal(|ui| {
                ui.label(RichText::new(&tr.code).font(theme::semibold(10.5)).color(if muted { *TEXT3 } else { *TEXT2 }));
                let editing = studio.video.films.renaming_track.as_ref().is_some_and(|(id, _)| id == &tr.id);
                if editing {
                    if let Some((_, draft)) = studio.video.films.renaming_track.as_mut() {
                        let edit_r = ui.add(
                            egui::TextEdit::singleline(draft)
                                .desired_width((ui.available_width() - 4.0).max(60.0))
                                .font(theme::medium(11.5)),
                        );
                        if !edit_r.has_focus() && !edit_r.lost_focus() {
                            edit_r.request_focus();
                        }
                        let (enter, esc) = ui.input(|i| (i.key_pressed(egui::Key::Enter), i.key_pressed(egui::Key::Escape)));
                        if esc {
                            studio.video.films.renaming_track = None;
                        } else if (enter || edit_r.lost_focus())
                            && let Some((tid, text)) = studio.video.films.renaming_track.take()
                            && studio.video.films.info.rename_track(&tid, &text)
                        {
                            keep(studio);
                        }
                    }
                } else {
                    let name_r = ui
                        .add(
                            egui::Label::new(
                                RichText::new(truncate(&tr.name, if tr.story { 17 } else { 15 }))
                                    .font(theme::medium(11.5))
                                    .color(if muted { *TEXT3 } else { *TEXT }),
                            )
                            .sense(Sense::click()),
                        )
                        .on_hover_text(format!(
                            "{}\nDouble-click to rename · Ctrl+click to multi-select · right-click for track/group options",
                            tr.name
                        ));
                    if name_r.double_clicked() {
                        studio.video.films.renaming_track = Some((tr.id.clone(), tr.name.clone()));
                    } else if name_r.clicked() {
                        clicked_track = Some(tr.id.clone());
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        if !tr.story && tiny_icon_btn(ui, icon::TRASH, "Remove this track").clicked() {
                            do_remove = Some(tr.id.clone());
                        }
                        if tiny_icon_btn(ui, icon::PENCIL_SIMPLE, "Rename track").clicked() {
                            studio.video.films.renaming_track = Some((tr.id.clone(), tr.name.clone()));
                        }
                        if tiny_icon_btn(ui, icon::PLUS, "Add media to this track…").clicked() {
                            do_add_media = Some(tr.id.clone());
                        }
                    });
                }
            });
            if tr.story {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Chained AI shots").size(9.5).color(*TEXT3));
                    if let Some(g) = &tr_group {
                        draw_track_group_pill(
                            ui,
                            studio,
                            g,
                            stripe_col,
                            &tr.id,
                            &mut do_group_mute,
                            &mut do_group_lock,
                            &mut do_remove_from_group,
                            &mut do_ungroup_tracks,
                        );
                    }
                });
            }
            ui.horizontal(|ui| {
                let tmut = &mut studio.video.films.info.tracks[ti];
                if tr.kind == TrackKind::Video {
                    let eye = if tmut.visible { icon::EYE } else { icon::EYE_SLASH };
                    if mini_btn(ui, eye, !tmut.visible, *TEXT3).on_hover_text("Show / hide video track").clicked() {
                        tmut.visible = !tmut.visible;
                        changed = true;
                    }
                    let lk = if tmut.locked { icon::LOCK_SIMPLE } else { icon::LOCK_SIMPLE_OPEN };
                    if mini_btn(ui, lk, tmut.locked, *ACCENT).on_hover_text("Lock track").clicked() {
                        tmut.locked = !tmut.locked;
                        changed = true;
                    }
                    if !tr.story
                        && let Some(g) = &tr_group
                    {
                        draw_track_group_pill(
                            ui,
                            studio,
                            g,
                            stripe_col,
                            &tr.id,
                            &mut do_group_mute,
                            &mut do_group_lock,
                            &mut do_remove_from_group,
                            &mut do_ungroup_tracks,
                        );
                    } else {
                        ui.label(RichText::new(if tmut.visible { "Visible" } else { "Hidden" }).size(10.0).color(*TEXT3));
                    }
                } else {
                    if mini_btn(ui, "M", tmut.muted, *BAD).on_hover_text("Mute track").clicked() {
                        tmut.muted = !tmut.muted;
                        changed = true;
                    }
                    if mini_btn(ui, "S", tmut.solo, *WARN).on_hover_text("Solo track").clicked() {
                        tmut.solo = !tmut.solo;
                        changed = true;
                    }
                    let lk = if tmut.locked { icon::LOCK_SIMPLE } else { icon::LOCK_SIMPLE_OPEN };
                    if mini_btn(ui, lk, tmut.locked, *ACCENT).on_hover_text("Lock track").clicked() {
                        tmut.locked = !tmut.locked;
                        changed = true;
                    }
                    if let Some(g) = &tr_group {
                        draw_track_group_pill(
                            ui,
                            studio,
                            g,
                            stripe_col,
                            &tr.id,
                            &mut do_group_mute,
                            &mut do_group_lock,
                            &mut do_remove_from_group,
                            &mut do_ungroup_tracks,
                        );
                    }
                    let tmut = &mut studio.video.films.info.tracks[ti];
                    let sw = (ui.available_width() - 34.0).max(32.0);
                    if theme::slider(ui, &mut tmut.volume, 0.0..=1.25, sw).drag_stopped() {
                        changed = true;
                    }
                    let db = vol_db(tmut.volume);
                    ui.label(RichText::new(db.trim_end_matches(" dB")).size(9.5).color(*TEXT3));
                }
            });
        });
    }

    if let Some(tid) = do_remove {
        remove_track(studio, &tid);
    } else if let Some((tid, up)) = do_move {
        if studio.video.films.info.move_track(&tid, up) {
            keep(studio);
        }
    } else if let Some(tid) = do_add_media {
        studio.video.films.picking = Some(FilmPick::TrackClip(tid));
    } else if do_group_selected {
        let ids = studio.video.films.selected_tracks.clone();
        if studio.video.films.info.group_tracks(&ids, None).is_some() {
            keep(studio);
            studio.toast(format!("Grouped {} tracks", ids.len()), false);
        }
    } else if let Some(tid) = do_new_group_for {
        let ids = if studio.video.films.selected_tracks.len() >= 2 && studio.video.films.selected_tracks.contains(&tid) {
            studio.video.films.selected_tracks.clone()
        } else {
            vec![tid]
        };
        if studio.video.films.info.group_tracks(&ids, None).is_some() {
            keep(studio);
            studio.toast("Created track group", false);
        }
    } else if let Some((tid, gid)) = do_add_to_group {
        if studio.video.films.info.add_track_to_group(&tid, &gid) {
            keep(studio);
        }
    } else if let Some(tid) = do_remove_from_group {
        if studio.video.films.info.remove_track_from_group(&tid) {
            keep(studio);
        }
    } else if let Some(gid) = do_ungroup_tracks {
        if studio.video.films.info.ungroup_tracks(&gid) {
            keep(studio);
            studio.toast("Ungrouped tracks", false);
        }
    } else if let Some((gid, m)) = do_group_mute {
        studio.video.films.info.set_track_group_muted(&gid, m);
        keep(studio);
    } else if let Some((gid, l)) = do_group_lock {
        studio.video.films.info.set_track_group_locked(&gid, l);
        keep(studio);
    } else if let Some(tid) = clicked_track {
        if multi_mod {
            if let Some(pos) = studio.video.films.selected_tracks.iter().position(|id| id == &tid) {
                studio.video.films.selected_tracks.remove(pos);
            } else {
                studio.video.films.selected_tracks.push(tid);
            }
        } else if studio.video.films.selected_tracks.len() == 1 && studio.video.films.selected_tracks[0] == tid {
            studio.video.films.selected_tracks.clear();
        } else {
            studio.video.films.selected_tracks = vec![tid];
        }
    } else if changed {
        keep(studio);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_track_group_pill(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    g: &artlab_core::films::TrackGroup,
    col: Color32,
    track_id: &str,
    do_group_mute: &mut Option<(String, bool)>,
    do_group_lock: &mut Option<(String, bool)>,
    do_remove_from_group: &mut Option<String>,
    do_ungroup_tracks: &mut Option<String>,
) {
    let editing = studio.video.films.renaming_group.as_ref().is_some_and(|(id, _)| id == &g.id);
    if editing {
        if let Some((_, draft)) = studio.video.films.renaming_group.as_mut() {
            let r = ui.add(egui::TextEdit::singleline(draft).desired_width(68.0).font(FontId::proportional(9.5)));
            if !r.has_focus() && !r.lost_focus() {
                r.request_focus();
            }
            let (enter, esc) = ui.input(|i| (i.key_pressed(egui::Key::Enter), i.key_pressed(egui::Key::Escape)));
            if esc {
                studio.video.films.renaming_group = None;
            } else if (enter || r.lost_focus())
                && let Some((gid, text)) = studio.video.films.renaming_group.take()
                && studio.video.films.info.rename_track_group(&gid, &text)
            {
                keep(studio);
            }
        }
        return;
    }
    let btn = egui::Button::new(RichText::new(truncate(&g.name, 9)).size(9.5).color(col))
        .fill(theme::faded(col, 0.18))
        .stroke(Stroke::new(0.8, theme::faded(col, 0.55)))
        .corner_radius(4);
    let resp = ui.add(btn).on_hover_text(format!("Track group \"{}\"\nClick for group actions", g.name));
    egui::Popup::menu(&resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(170.0);
        ui.label(theme::bold(&g.name, 11.5));
        ui.separator();
        if ui.button(format!("{}  Mute / hide group", icon::SPEAKER_SLASH)).clicked() {
            *do_group_mute = Some((g.id.clone(), true));
            ui.close();
        }
        if ui.button(format!("{}  Unmute / show group", icon::SPEAKER_HIGH)).clicked() {
            *do_group_mute = Some((g.id.clone(), false));
            ui.close();
        }
        if ui.button(format!("{}  Lock group", icon::LOCK_SIMPLE)).clicked() {
            *do_group_lock = Some((g.id.clone(), true));
            ui.close();
        }
        if ui.button(format!("{}  Unlock group", icon::LOCK_SIMPLE_OPEN)).clicked() {
            *do_group_lock = Some((g.id.clone(), false));
            ui.close();
        }
        ui.separator();
        if ui.button(format!("{}  Rename group…", icon::PENCIL_SIMPLE)).clicked() {
            studio.video.films.renaming_group = Some((g.id.clone(), g.name.clone()));
            ui.close();
        }
        if ui.button(format!("{}  Remove track from group", icon::LINK_BREAK)).clicked() {
            *do_remove_from_group = Some(track_id.to_string());
            ui.close();
        }
        if ui.button(format!("{}  Ungroup all", icon::TRASH)).clicked() {
            *do_ungroup_tracks = Some(g.id.clone());
            ui.close();
        }
    });
}

fn tiny_icon_btn(ui: &mut egui::Ui, glyph: &str, hint: &str) -> egui::Response {
    ui.add_sized(vec2(18.0, 18.0), egui::Button::new(RichText::new(glyph).size(11.0).color(*TEXT3)).frame(false)).on_hover_text(hint)
}

fn mini_btn(ui: &mut egui::Ui, text: &str, active: bool, active_col: Color32) -> egui::Response {
    let fill = if active { theme::faded(active_col, 0.22) } else { *CARD };
    let col = if active { active_col } else { *TEXT2 };
    ui.add_sized(vec2(22.0, 18.0), egui::Button::new(RichText::new(text).font(theme::semibold(10.5)).color(col)).fill(fill))
}

fn timeline_toolbar(ui: &mut egui::Ui, studio: &mut Studio, r: Rect) {
    let compact = r.width() < 760.0;
    ui.scope_builder(
        egui::UiBuilder::new().max_rect(r.shrink2(vec2(10.0, 4.0))).layout(egui::Layout::left_to_right(egui::Align::Center)),
        |ui| {
            ui.set_clip_rect(ui.clip_rect().intersect(r));
            if compact {
                ui.spacing_mut().item_spacing.x = 4.0;
            }
            let has_shots = !studio.video.films.info.story_shot_indices().is_empty();
            let cont_lbl = if compact { "+ Continue" } else { "+ Continue scene" };
            if ui
                .add(egui::Button::new(RichText::new(cont_lbl).font(theme::medium(11.5)).color(*ACCENT)).fill(*PICKED))
                .on_hover_text("Append a shot that continues seamlessly from the last shot's final frame")
                .clicked()
            {
                let mode = if has_shots { ShotGenMode::Continue } else { ShotGenMode::Text };
                let id = studio.video.films.info.add_planned_shot(mode, None, "", 5.0);
                select_single_clip(&mut studio.video.films, Some(id));
                studio.video.films.tab = FilmTab::Shot;
                keep(studio);
            }
            if ui
                .small_button(if compact { "+ Shot" } else { "+ Next shot" })
                .on_hover_text("Append a fresh new shot using the film's look (does not start from the previous shot's last frame)")
                .clicked()
            {
                let id = studio.video.films.info.add_planned_shot(ShotGenMode::Text, None, "", 5.0);
                select_single_clip(&mut studio.video.films, Some(id));
                studio.video.films.tab = FilmTab::Shot;
                keep(studio);
            }
            if ui
                .small_button(if compact { "+ @cast" } else { "+ Shot with @cast" })
                .on_hover_text("Append a shot using the film's pinned @cast references")
                .clicked()
            {
                let id = studio.video.films.info.add_planned_shot(ShotGenMode::References, None, "", 5.0);
                select_single_clip(&mut studio.video.films, Some(id));
                studio.video.films.tab = FilmTab::Shot;
                keep(studio);
            }
            if ui.small_button("+ Title").clicked() {
                let v2 = studio
                    .video
                    .films
                    .info
                    .tracks
                    .iter()
                    .find(|t| t.kind == TrackKind::Video && !t.story)
                    .map(|t| t.id.clone())
                    .unwrap_or_else(|| studio.video.films.info.add_track(TrackKind::Video, Some("Cutaways & titles")));
                let id = studio.video.films.info.next_id("t");
                let start = (studio.video.films.playhead * 10.0).round() / 10.0;
                let title = studio.video.films.title.clone();
                studio.video.films.info.clips.push(artlab_core::films::FilmClip {
                    id: id.clone(),
                    track_id: v2,
                    kind: ClipKind::Title,
                    name: format!("Title · {}", truncate(&title, 18)),
                    start,
                    duration: 3.5,
                    title_text: title.to_uppercase(),
                    subtitle_text: String::new(),
                    ..Default::default()
                });
                select_single_clip(&mut studio.video.films, Some(id));
                studio.video.films.tab = FilmTab::Shot;
                keep(studio);
            }

            let sel_id = studio.video.films.selected_clip.clone();
            let sel_clips = studio.video.films.selected_clips.clone();
            let can_group = sel_clips.len() >= 2;
            let can_ungroup =
                sel_id.as_deref().is_some_and(|cid| studio.video.films.info.clips.iter().any(|c| c.id == cid && c.group_id.is_some()));
            let grp_lbl = if compact { icon::LINK.to_string() } else { format!("{} Group", icon::LINK) };
            if ui
                .add_enabled(can_group, egui::Button::new(RichText::new(grp_lbl).size(11.0)))
                .on_hover_text(if can_group {
                    "Group selected clips so they move and trim together (Ctrl+G)"
                } else {
                    "Shift/Ctrl+click 2+ clips across tracks to group them"
                })
                .clicked()
                && studio.video.films.info.group_clips(&sel_clips).is_some()
            {
                keep(studio);
                studio.toast(format!("Grouped {} clips", sel_clips.len()), false);
            }
            let ungrp_lbl = if compact { icon::LINK_BREAK.to_string() } else { format!("{} Ungroup", icon::LINK_BREAK) };
            if ui
                .add_enabled(can_ungroup, egui::Button::new(RichText::new(ungrp_lbl).size(11.0)))
                .on_hover_text("Ungroup the selected clip (Ctrl+Shift+G) so video and audio can move independently")
                .clicked()
                && let Some(cid) = &sel_id
                && studio.video.films.info.ungroup_clip(cid)
            {
                keep(studio);
                studio.toast("Ungrouped clips", false);
            }
            if theme::icon_button(ui, icon::TRASH, false, "Remove selected clip (and its group) from timeline").clicked()
                && let Some(cid) = &sel_id
            {
                remove_clip(studio, cid);
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Fit").clicked() {
                    let dur = studio.video.films.info.duration().max(10.0) as f32 + 4.0;
                    studio.video.films.px_per_sec = ((r.width() - TRACK_HEADER_W - 140.0) / dur).clamp(4.0, 80.0);
                }
                theme::slider(ui, &mut studio.video.films.px_per_sec, 4.0..=80.0, if compact { 58.0 } else { 74.0 });
                if !compact {
                    ui.label(theme::weak("Zoom"));
                }
            });
        },
    );
}

/// Magnetic snap radius in pixels when extending a clip toward its source end (or loop seam).
const END_SNAP_PX: f32 = 10.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum SourceEndState {
    /// Still inside the available source media (`avail` seconds from `trim_in` to source end).
    Within { avail: f64 },
    /// Right at the true end of the source media.
    AtEnd { avail: f64 },
    /// Extended past the end of a non-looped source (`over` seconds of silent/blank tail).
    PastEnd { avail: f64, over: f64 },
    /// Looped clip extending across `loops` passes (`on_seam` when aligned with a loop repeat).
    Looped { src_dur: f64, avail: f64, loops: usize, on_seam: bool },
}

/// Classify how a clip's timeline `duration` relates to its finite `source_dur` given `trim_in` and `looped`.
pub(super) fn source_end_state(duration: f64, trim_in: f64, source_dur: f64, looped: bool) -> SourceEndState {
    const TOL: f64 = 0.055;
    let avail = (source_dur - trim_in.max(0.0)).max(0.0);
    if looped && source_dur > 0.05 {
        if duration <= avail + TOL {
            if (duration - avail).abs() <= TOL { SourceEndState::AtEnd { avail } } else { SourceEndState::Within { avail } }
        } else {
            let extra = (duration - avail).max(0.0);
            let loops = 1 + (extra / source_dur).ceil() as usize;
            let rem = extra % source_dur;
            let on_seam = rem <= TOL || (source_dur - rem) <= TOL;
            SourceEndState::Looped { src_dur: source_dur, avail, loops, on_seam }
        }
    } else if duration > avail + TOL {
        SourceEndState::PastEnd { avail, over: duration - avail }
    } else if (duration - avail).abs() <= TOL {
        SourceEndState::AtEnd { avail }
    } else {
        SourceEndState::Within { avail }
    }
}

/// Compute the new timeline duration during a `TrimRight` drag with gentle magnetic snapping
/// to the source track's true end (or nearest loop boundary when `looped == true`).
pub(super) fn snap_trim_right_duration(raw_dur: f64, trim_in: f64, source_dur: Option<f64>, looped: bool, px_per_sec: f32) -> f64 {
    let raw = raw_dur.max(0.6);
    let snap_dt = (END_SNAP_PX / px_per_sec.max(1.0)) as f64;
    if let Some(sd) = source_dur.filter(|&s| s.is_finite() && s > 0.05) {
        let avail = (sd - trim_in.max(0.0)).max(0.6);
        if (raw - avail).abs() <= snap_dt {
            return (avail * 10.0).round() / 10.0;
        }
        if looped && raw > avail {
            let k = ((raw - avail) / sd).round().max(1.0);
            let seam = avail + k * sd;
            if (raw - seam).abs() <= snap_dt {
                return (seam * 10.0).round() / 10.0;
            }
        }
    }
    (raw * 10.0).round() / 10.0
}

struct ResizeOverlay {
    kind: DragKind,
    active_drag: bool,
    lane_r: Rect,
    clip_start: f64,
    clip_dur: f64,
    trim_in: f64,
    looped: bool,
    source_dur: Option<f64>,
    track_color: Color32,
}

#[allow(clippy::too_many_arguments)]
fn draw_clip_source_end(
    painter: &egui::Painter,
    cr: Rect,
    canvas_x0: f32,
    clip_start: f64,
    clip_dur: f64,
    trim_in: f64,
    src_dur: f64,
    looped: bool,
    px: f32,
    is_trimming: bool,
) {
    let vis_x = painter.clip_rect().x_range();
    match source_end_state(clip_dur, trim_in, src_dur, looped) {
        SourceEndState::PastEnd { avail, .. } => {
            let end_x = canvas_x0 + ((clip_start + avail) as f32) * px;
            let tail_min_x = end_x.max(cr.min.x + 1.0);
            let tail_max_x = cr.max.x - 1.0;
            if tail_max_x > tail_min_x {
                let tail_r = Rect::from_min_max(pos2(tail_min_x, cr.min.y + 1.0), pos2(tail_max_x, cr.max.y - 1.0));
                painter.rect_filled(tail_r, 4, theme::faded(*WARN, 0.14));
                // Diagonal hatch lines inside the past-end region (culled to visible viewport).
                let h = tail_r.height();
                let step = 10.0f32;
                let hatch_col = theme::faded(*WARN, 0.30);
                let x_lo = (tail_r.min.x - h).max(vis_x.min - h);
                let x_hi = tail_r.max.x.min(vis_x.max + h);
                let mut sx = ((x_lo - tail_r.min.x) / step).floor() * step + tail_r.min.x;
                while sx <= x_hi {
                    let p0 = pos2(sx, tail_r.max.y);
                    let p1 = pos2(sx + h, tail_r.min.y);
                    // Clip diagonal segment to `tail_r` horizontally.
                    let t0 = if p0.x < tail_r.min.x { (tail_r.min.x - p0.x) / h } else { 0.0 };
                    let t1 = if p1.x > tail_r.max.x { (tail_r.max.x - p0.x) / h } else { 1.0 };
                    if t1 > t0 {
                        let a = pos2(p0.x + t0 * h, p0.y - t0 * h);
                        let b = pos2(p0.x + t1 * h, p0.y - t1 * h);
                        painter.line_segment([a, b], Stroke::new(1.0, hatch_col));
                    }
                    sx += step;
                }
                if tail_r.width() >= 38.0 {
                    let g = painter.layout_no_wrap("END".into(), theme::semibold(9.0), *WARN);
                    let pr = Rect::from_min_size(pos2(tail_r.min.x + 5.0, tail_r.min.y + 4.0), g.size() + vec2(8.0, 4.0));
                    painter.rect_filled(pr, 3, theme::faded(*WARN, 0.22));
                    painter.galley(pr.min + vec2(4.0, 2.0), g, *WARN);
                }
            }
            if end_x >= cr.min.x && end_x <= cr.max.x {
                painter.vline(end_x, cr.y_range(), Stroke::new(2.0, *WARN));
                // Small top & bottom end-cap ticks
                painter.hline((end_x - 3.0)..=(end_x + 3.0), cr.min.y + 1.0, Stroke::new(2.0, *WARN));
                painter.hline((end_x - 3.0)..=(end_x + 3.0), cr.max.y - 1.0, Stroke::new(2.0, *WARN));
            }
        }
        SourceEndState::AtEnd { .. } => {
            // Subtle end-of-source corner notch + right-edge bar (like NLE media-end markers).
            let col = if is_trimming { *OK } else { theme::faded(*TEXT2, 0.65) };
            let notch = 7.0f32;
            if cr.width() >= 18.0 {
                painter.add(egui::Shape::convex_polygon(
                    vec![
                        pos2(cr.max.x - notch, cr.min.y + 1.0),
                        pos2(cr.max.x - 1.0, cr.min.y + 1.0),
                        pos2(cr.max.x - 1.0, cr.min.y + notch),
                    ],
                    col,
                    Stroke::NONE,
                ));
            }
            if is_trimming {
                painter.vline(cr.max.x - 1.0, cr.y_range(), Stroke::new(2.0, *OK));
            }
        }
        SourceEndState::Looped { src_dur: sd, avail, .. } => {
            let seam_col = theme::faded(*ACCENT, 0.60);
            let min_k = (((vis_x.min - canvas_x0) as f64 / px as f64 - clip_start - avail) / sd).floor().max(0.0) as usize;
            let mut k = min_k;
            loop {
                let seam_t = avail + k as f64 * sd;
                if seam_t >= clip_dur - 0.05 {
                    break;
                }
                let sx = canvas_x0 + ((clip_start + seam_t) as f32) * px;
                if sx > vis_x.max + 4.0 {
                    break;
                }
                if sx > cr.min.x + 2.0 && sx < cr.max.x - 2.0 {
                    draw_dashed_vline(painter, sx, (cr.min.y + 3.0)..=(cr.max.y - 3.0), 4.0, 3.0, Stroke::new(1.2, seam_col));
                    painter.add(egui::Shape::convex_polygon(
                        vec![pos2(sx - 3.5, cr.min.y + 1.0), pos2(sx + 3.5, cr.min.y + 1.0), pos2(sx, cr.min.y + 6.0)],
                        seam_col,
                        Stroke::NONE,
                    ));
                }
                k += 1;
            }
        }
        SourceEndState::Within { .. } => {}
    }
}

fn draw_dashed_vline(painter: &egui::Painter, x: f32, y_range: std::ops::RangeInclusive<f32>, dash: f32, gap: f32, stroke: Stroke) {
    let mut y = *y_range.start();
    let y_end = *y_range.end();
    while y < y_end {
        let y2 = (y + dash).min(y_end);
        painter.vline(x, y..=y2, stroke);
        y += dash + gap;
    }
}

fn draw_dashed_hline(painter: &egui::Painter, x_range: std::ops::RangeInclusive<f32>, y: f32, dash: f32, gap: f32, stroke: Stroke) {
    let vis_x = painter.clip_rect().x_range();
    let x_lo = (*x_range.start()).max(vis_x.min - dash);
    let x_hi = (*x_range.end()).min(vis_x.max + dash);
    if x_hi <= x_lo {
        return;
    }
    let step = dash + gap;
    let first = *x_range.start() + ((x_lo - *x_range.start()) / step).floor().max(0.0) * step;
    let mut x = first;
    while x < x_hi {
        let x2 = (x + dash).min(x_hi);
        painter.hline(x..=x2, y, stroke);
        x += step;
    }
}

fn draw_resize_overlay(painter: &egui::Painter, ov: &ResizeOverlay, canvas_x0: f32, px: f32, min_top_y: f32) {
    let vis = painter.clip_rect();
    let cr_min_x = canvas_x0 + (ov.clip_start as f32) * px;
    let cr_max_x = cr_min_x + ((ov.clip_dur as f32) * px).max(34.0);
    let cr_y0 = ov.lane_r.min.y + 4.0;
    let cr_y1 = ov.lane_r.max.y - 4.0;

    if ov.kind == DragKind::TrimRight
        && let Some(sd) = ov.source_dur
    {
        let state = source_end_state(ov.clip_dur, ov.trim_in, sd, ov.looped);
        let avail = (sd - ov.trim_in.max(0.0)).max(0.0);
        let end_x = canvas_x0 + ((ov.clip_start + avail) as f32) * px;
        let marker_col = match state {
            SourceEndState::PastEnd { .. } => *WARN,
            SourceEndState::AtEnd { .. } => *OK,
            SourceEndState::Within { .. } | SourceEndState::Looped { .. } => *ACCENT,
        };

        // Ghost outline showing remaining available source length ahead of the current right edge.
        if end_x > cr_max_x + 2.0 {
            let ghost_x0 = cr_max_x.max(vis.min.x);
            let ghost_x1 = end_x.min(vis.max.x);
            if ghost_x1 > ghost_x0 {
                let gr = Rect::from_min_max(pos2(ghost_x0, cr_y0), pos2(ghost_x1, cr_y1));
                painter.rect_filled(gr, 0, theme::faded(ov.track_color, 0.08));
                let dash_stroke = Stroke::new(1.1, theme::faded(marker_col, 0.55));
                draw_dashed_hline(painter, cr_max_x..=end_x, cr_y0, 5.0, 4.0, dash_stroke);
                draw_dashed_hline(painter, cr_max_x..=end_x, cr_y1, 5.0, 4.0, dash_stroke);
            }
        }

        // End-of-track vertical guide bar & flag at `end_x`, or right-edge off-screen pointer when zoomed in.
        if end_x >= vis.min.x - 2.0 && end_x <= vis.max.x + 2.0 {
            painter.vline(end_x, ov.lane_r.y_range(), Stroke::new(2.0, marker_col));
            let tag = if ov.looped { format!("Loop · {}", clock(avail)) } else { format!("End · {}", clock(avail)) };
            let g = painter.layout_no_wrap(tag, theme::semibold(10.0), marker_col);
            let pw = g.size().x + 10.0;
            let ph = g.size().y + 5.0;
            let px_left = (end_x - pw * 0.5).clamp(vis.min.x + 4.0, (vis.max.x - pw - 4.0).max(vis.min.x + 4.0));
            let py_top = (ov.lane_r.min.y + 2.0).max(min_top_y + 2.0);
            let pr = Rect::from_min_size(pos2(px_left, py_top), vec2(pw, ph));
            painter.rect_filled(pr, 4, theme::shade(215));
            painter.rect_stroke(pr, 4, Stroke::new(1.0, marker_col), StrokeKind::Inside);
            painter.galley(pr.min + vec2(5.0, 2.5), g, marker_col);
        } else if end_x > vis.max.x + 2.0 {
            // Source end lies past the right edge of the current viewport: show an off-screen indicator pill.
            let tag = format!("End {} →", clock(avail));
            let g = painter.layout_no_wrap(tag, theme::semibold(10.0), marker_col);
            let pw = g.size().x + 10.0;
            let ph = g.size().y + 5.0;
            let pr = Rect::from_min_size(pos2(vis.max.x - pw - 6.0, ov.lane_r.min.y + 6.0), vec2(pw, ph));
            painter.rect_filled(pr, 4, theme::shade(215));
            painter.rect_stroke(pr, 4, Stroke::new(1.0, marker_col), StrokeKind::Inside);
            painter.galley(pr.min + vec2(5.0, 2.5), g, marker_col);
        }
    } else if ov.kind == DragKind::TrimLeft && ov.source_dur.is_some() {
        let start_x = canvas_x0 + ((ov.clip_start - ov.trim_in.max(0.0)).max(0.0) as f32) * px;
        if start_x < cr_min_x - 2.0 {
            let ghost_x0 = start_x.max(vis.min.x);
            let ghost_x1 = cr_min_x.min(vis.max.x);
            if ghost_x1 > ghost_x0 {
                let gr = Rect::from_min_max(pos2(ghost_x0, cr_y0), pos2(ghost_x1, cr_y1));
                painter.rect_filled(gr, 0, theme::faded(ov.track_color, 0.08));
                let dash_stroke = Stroke::new(1.1, theme::faded(*ACCENT, 0.55));
                draw_dashed_hline(painter, start_x..=cr_min_x, cr_y0, 5.0, 4.0, dash_stroke);
                draw_dashed_hline(painter, start_x..=cr_min_x, cr_y1, 5.0, 4.0, dash_stroke);
            }
        }
        if start_x >= vis.min.x - 2.0 && start_x <= vis.max.x + 2.0 {
            let col = if ov.trim_in <= 0.055 { *OK } else { *ACCENT };
            painter.vline(start_x, ov.lane_r.y_range(), Stroke::new(2.0, col));
        }
    }

    if !ov.active_drag {
        return;
    }

    // Live floating readout pill anchored to the dragged edge.
    let (label, pill_col) = match (ov.kind, ov.source_dur) {
        (DragKind::TrimRight, Some(sd)) => match source_end_state(ov.clip_dur, ov.trim_in, sd, ov.looped) {
            SourceEndState::Within { avail } => (format!("{} / {}", clock(ov.clip_dur), clock(avail)), OVER),
            SourceEndState::AtEnd { .. } => (format!("{} · Track end", clock(ov.clip_dur)), *OK),
            SourceEndState::PastEnd { over, .. } => (format!("{} · Past end (+{:.1}s)", clock(ov.clip_dur), over), *WARN),
            SourceEndState::Looped { loops, on_seam, .. } => {
                if on_seam {
                    (format!("{} · Loop ×{loops}", clock(ov.clip_dur)), *ACCENT)
                } else {
                    (format!("{} · ×{loops}", clock(ov.clip_dur)), OVER)
                }
            }
        },
        (DragKind::TrimRight, None) => (clock(ov.clip_dur), OVER),
        (DragKind::TrimLeft, Some(_)) => {
            if ov.trim_in <= 0.055 {
                (format!("In 0:00.0 · Track start ({})", clock(ov.clip_dur)), *OK)
            } else {
                (format!("In {} · {}", clock(ov.trim_in), clock(ov.clip_dur)), OVER)
            }
        }
        (DragKind::TrimLeft, None) => (clock(ov.clip_dur), OVER),
        (DragKind::Move, _) => return,
    };

    let edge_x = if ov.kind == DragKind::TrimRight { cr_max_x } else { cr_min_x };
    let g = painter.layout_no_wrap(label, theme::semibold(10.5), pill_col);
    let pw = g.size().x + 12.0;
    let ph = g.size().y + 6.0;
    let px_left = (edge_x - pw * 0.5).clamp(vis.min.x + 6.0, (vis.max.x - pw - 6.0).max(vis.min.x + 6.0));
    let above_y = ov.lane_r.min.y - ph - 3.0;
    let py_top = if above_y >= min_top_y + 2.0 { above_y } else { ov.lane_r.max.y - ph - 5.0 };
    let pr = Rect::from_min_size(pos2(px_left, py_top), vec2(pw, ph));
    painter.rect_filled(pr, 5, theme::shade(225));
    painter.rect_stroke(pr, 5, Stroke::new(1.1, if pill_col == OVER { *ACCENT } else { pill_col }), StrokeKind::Inside);
    painter.galley(pr.min + vec2(6.0, 3.0), g, pill_col);
}

#[allow(clippy::too_many_arguments)]
fn handle_clip_drag(
    studio: &mut Studio,
    clip_id: &str,
    track_kind: TrackKind,
    orig_start: f64,
    orig_dur: f64,
    clip_looped: bool,
    src_dur: Option<f64>,
    px: f32,
    lane_bounds: &[(String, TrackKind, bool, f32, f32)],
    lr: &egui::Response,
    rr: &egui::Response,
    br: &egui::Response,
) {
    let start_drag = |resp: &egui::Response, kind: DragKind, fs: &mut super::FilmsState| {
        if resp.drag_started()
            && let Some(p) = resp.interact_pointer_pos()
        {
            let members = fs.info.group_members(clip_id);
            let group_orig =
                fs.info.clips.iter().filter(|c| members.contains(&c.id)).map(|c| (c.id.clone(), c.start, c.duration, c.trim_in)).collect();
            fs.drag =
                Some(ClipDrag { clip_id: clip_id.to_string(), kind, start_x: p.x, orig_start, orig_dur, source_dur: src_dur, group_orig });
        }
    };
    start_drag(lr, DragKind::TrimLeft, &mut studio.video.films);
    start_drag(rr, DragKind::TrimRight, &mut studio.video.films);
    start_drag(br, DragKind::Move, &mut studio.video.films);

    if let Some(drag) = studio.video.films.drag.clone()
        && drag.clip_id == clip_id
    {
        let active_resp = match drag.kind {
            DragKind::TrimLeft => lr,
            DragKind::TrimRight => rr,
            DragKind::Move => br,
        };
        if active_resp.dragged()
            && let Some(p) = active_resp.interact_pointer_pos()
        {
            let dt = ((p.x - drag.start_x) / px) as f64;
            let sd = drag.source_dur.or(src_dur);
            match drag.kind {
                DragKind::Move => {
                    // Keep the earliest member of the group >= 0.0 so relative offsets never drift.
                    let min_start = drag.group_orig.iter().map(|(_, s, _, _)| *s).fold(f64::INFINITY, f64::min);
                    let clamped_dt = if min_start.is_finite() { dt.max(-min_start) } else { dt };
                    for (mid, ms, _, _) in &drag.group_orig {
                        if let Some(c) = studio.video.films.info.clips.iter_mut().find(|c| &c.id == mid) {
                            c.start = ((ms + clamped_dt).max(0.0) * 10.0).round() / 10.0;
                        }
                    }
                    // Allow vertical drag of the dragged clip onto another unlocked track of the same kind.
                    if let Some((target_id, _, _, _, _)) =
                        lane_bounds.iter().find(|(_, k, locked, y0, y1)| *k == track_kind && !*locked && p.y >= *y0 && p.y <= *y1)
                        && let Some(c) = studio.video.films.info.clips.iter_mut().find(|c| c.id == clip_id)
                    {
                        c.track_id = target_id.clone();
                    }
                }
                DragKind::TrimRight => {
                    let orig_end = drag.orig_start + drag.orig_dur;
                    let dragged_trim = drag.group_orig.iter().find(|(id, _, _, _)| id == clip_id).map_or(0.0, |(_, _, _, t)| *t);
                    let new_dur = snap_trim_right_duration(drag.orig_dur + dt, dragged_trim, sd, clip_looped, px);
                    let eff_dt = new_dur - drag.orig_dur;
                    for (mid, ms, md, _) in &drag.group_orig {
                        if (mid == clip_id || ((ms + md) - orig_end).abs() < 0.08)
                            && let Some(c) = studio.video.films.info.clips.iter_mut().find(|c| &c.id == mid)
                        {
                            c.duration = ((md + eff_dt).max(0.6) * 10.0).round() / 10.0;
                        }
                    }
                }
                DragKind::TrimLeft => {
                    for (mid, ms, md, mt) in &drag.group_orig {
                        if mid == clip_id || (ms - drag.orig_start).abs() < 0.08 {
                            let end = ms + md;
                            let min_s = if sd.is_some() { (ms - mt).max(0.0) } else { 0.0 };
                            let ns = (ms + dt).clamp(min_s, end - 0.6);
                            let rounded_s = (ns * 10.0).round() / 10.0;
                            let delta = rounded_s - ms;
                            if let Some(c) = studio.video.films.info.clips.iter_mut().find(|c| &c.id == mid) {
                                c.start = rounded_s;
                                c.duration = ((end - rounded_s) * 10.0).round() / 10.0;
                                c.trim_in = ((mt + delta).max(0.0) * 10.0).round() / 10.0;
                            }
                        }
                    }
                }
            }
        } else if active_resp.drag_stopped() {
            studio.video.films.drag = None;
            keep(studio);
        }
    }
}

fn track_accent(tr: &artlab_core::films::FilmTrack, idx: usize, groups: &[artlab_core::films::TrackGroup]) -> Color32 {
    if let Some(gid) = &tr.group_id
        && let Some(g) = groups.iter().find(|g| &g.id == gid)
    {
        return theme::THINGS[g.color_idx % theme::THINGS.len()];
    }
    if tr.story {
        theme::EMBER
    } else if tr.kind == TrackKind::Video {
        *OK
    } else {
        match tr.code.as_str() {
            "A1" => *INFO,
            "A2" => theme::THINGS[4],
            "A3" => *WARN,
            _ => theme::THINGS[idx % theme::THINGS.len()],
        }
    }
}

const AUDIO_BAR_STRIDE: f32 = 4.0;

/// Compute `(x, half_height)` waveform bars for an audio clip inside `vis_x`.
/// Spans the entire real length of the clip (no fixed bar count cap), culled to the visible viewport,
/// sampling real decoded waveform peaks when available and stopping at the source end when unlooped.
#[allow(clippy::too_many_arguments)]
pub(super) fn audio_bar_layout(
    r: Rect,
    vis_x: std::ops::RangeInclusive<f32>,
    px_per_sec: f32,
    trim_in: f64,
    looped: bool,
    volume: f32,
    wave: Option<&super::audio::AudioWave>,
    source_dur: Option<f64>,
    seed_id: &str,
) -> Vec<(f32, f32)> {
    let first_x = r.min.x + 3.0;
    let last_x = r.max.x - 2.0;
    if last_x <= first_x || px_per_sec <= 0.0 {
        return Vec::new();
    }
    let vis_lo = first_x.max(*vis_x.start() - AUDIO_BAR_STRIDE);
    let vis_hi = last_x.min(*vis_x.end() + AUDIO_BAR_STRIDE);
    if vis_hi < vis_lo {
        return Vec::new();
    }
    let i_start = ((vis_lo - first_x) / AUDIO_BAR_STRIDE).floor().max(0.0) as usize;
    let i_end = ((vis_hi - first_x) / AUDIO_BAR_STRIDE).ceil().max(0.0) as usize;
    let max_h = (r.height() * 0.42) * volume.clamp(0.15, 1.3);
    let cap_h = r.height() * 0.44;
    let dt = (AUDIO_BAR_STRIDE / px_per_sec) as f64;
    let base_seed: u64 = seed_id.bytes().fold(0x9E37_79B9_7F4A_7C15, |a, b| a.wrapping_mul(31).wrapping_add(b as u64));
    let real_dur = wave.map(|w| w.duration).or(source_dur).filter(|&d| d > 0.0);

    let mut out = Vec::with_capacity(i_end.saturating_sub(i_start) + 1);
    for i in i_start..=i_end {
        let x = first_x + i as f32 * AUDIO_BAR_STRIDE;
        if x >= last_x {
            break;
        }
        let local_t = ((x - r.min.x) / px_per_sec) as f64;
        let src_t = trim_in.max(0.0) + local_t;
        if let Some(sd) = real_dur
            && !looped
            && src_t >= sd
        {
            break;
        }
        let v = if let Some(w) = wave.filter(|w| w.duration > 0.0 && !w.peaks.is_empty()) {
            let eff_t = if looped { src_t % w.duration } else { src_t };
            w.peak_in(eff_t, (eff_t + dt).min(w.duration))
        } else {
            let mut h = base_seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h ^= h >> 30;
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 27;
            h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
            h ^= h >> 31;
            (h >> 40) as f32 / (1u64 << 24) as f32
        };
        let half_h = (1.5 + v * max_h).min(cap_h);
        out.push((x, half_h));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn draw_audio_bars(
    painter: &egui::Painter,
    r: Rect,
    px_per_sec: f32,
    trim_in: f64,
    looped: bool,
    col: Color32,
    volume: f32,
    wave: Option<&super::audio::AudioWave>,
    source_dur: Option<f64>,
    seed_id: &str,
) {
    let vis_x = painter.clip_rect().x_range();
    let cy = r.center().y;
    let bar_col = theme::faded(col, 0.55);
    for (x, h) in audio_bar_layout(r, vis_x.min..=vis_x.max, px_per_sec, trim_in, looped, volume, wave, source_dur, seed_id) {
        painter.vline(x, (cy - h)..=(cy + h), Stroke::new(1.5, bar_col));
    }
    let vy = (r.max.y - (r.height() * (volume / 1.5).clamp(0.1, 0.9))).clamp(r.min.y + 4.0, r.max.y - 4.0);
    painter.hline(r.x_range(), vy, Stroke::new(1.0, theme::faded(OVER, 0.4)));
    let _ = Pos2::ZERO;
}
