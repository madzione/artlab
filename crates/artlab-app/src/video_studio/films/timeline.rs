//! Center workspace of Video › Films: composite stage preview + transport bar on top, cohesive
//! multi-track video/audio timeline below (`V2 Cutaways & titles`, `V1 Story shots` with generation
//! mode badges & continuity connectors, `A1–A3` audio tracks with Mute/Solo/Volume/Unlink).

use artlab_core::films::{ClipAudioMode, ClipKind, FrameSource, ShotGenMode, TrackKind, Transition};
use bevy_egui::egui;
use egui::{Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};

use super::{DragKind, FilmPick, FilmTab, clip_file, clock, keep, open_render, remove_clip, remove_track, vol_db};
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
const STORY_TRACK_H: f32 = 74.0;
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

    super::sync_audio(studio);
    if std::mem::take(&mut studio.video.demo_play) && !studio.video.films.playing {
        studio.video.films.toggle_play();
    }
    studio.video.films.tick_playback(ctx);

    // Delete / Backspace removes the selected clip when not typing in a text field.
    let typing = ctx.memory(|m| m.focused().is_some());
    if !typing
        && ctx.input(|i| i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace))
        && let Some(cid) = studio.video.films.selected_clip.clone()
    {
        remove_clip(studio, &cid);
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
                // Decode live frame through the shared Video studio frame decoder when open, else show poster immediately.
                if !studio.video.play.has(&path) {
                    studio.video.play.open(&path);
                }
                studio.video.play.seek(local_t);
                if let Some(tex) = studio.video.play.frames.as_mut().and_then(|f| f.frame_at(ctx, local_t).cloned()) {
                    crate::ui::picture_in(ui, &tex, screen_r, false);
                } else if let Some(poster) = super::super::poster(&path).and_then(|p| thumb(ctx, &mut studio.textures, &p, 768)) {
                    crate::ui::picture_in(ui, &poster, screen_r, false);
                }
            }
        }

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

fn active_video_clips(studio: &Studio, t: f64) -> Vec<(String, Option<usize>, artlab_core::films::FilmClip)> {
    let info = &studio.video.films.info;
    let story = info.story_shot_indices();
    let mut out = Vec::new();
    for tr in info.tracks.iter().filter(|tr| tr.kind == TrackKind::Video && tr.visible).rev() {
        for (ci, clip) in info.clips.iter().enumerate() {
            if clip.track_id == tr.id && t >= clip.start && t <= clip.end() {
                let snum = if tr.story { story.iter().position(|&x| x == ci).map(|p| p + 1) } else { None };
                out.push((tr.code.clone(), snum, clip.clone()));
            }
        }
    }
    out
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
            let bw = ((add_r.width() - 18.0) / 2.0).max(60.0);
            if ui.add_sized(vec2(bw, 22.0), egui::Button::new(RichText::new("+ Video").size(11.0))).clicked() {
                studio.video.films.info.add_track(TrackKind::Video, None);
                keep(studio);
            }
            if ui.add_sized(vec2(bw, 22.0), egui::Button::new(RichText::new("+ Audio").size(11.0))).clicked() {
                studio.video.films.info.add_track(TrackKind::Audio, None);
                keep(studio);
            }
        },
    );

    // Ruler + horizontal scrollable lanes strictly bounded to `lanes_r`.
    let px = studio.video.films.px_per_sec.clamp(16.0, 100.0);
    let dur = studio.video.films.info.duration().max(12.0) + 8.0;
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
                } else {
                    5.0
                };
                let mut s = 0.0;
                while s <= dur {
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
                let mut clicked_clip: Option<String> = None;
                let mut remove_id: Option<String> = None;
                let mut unlink_id: Option<String> = None;
                let mut cycle_join: Option<String> = None;
                let mut append_mode: Option<ShotGenMode> = None;
                let selected_id = studio.video.films.selected_clip.clone();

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

                    let track_color = track_accent(tr, ti);
                    let active_audio = tr.kind == TrackKind::Video || studio.video.films.info.audio_track_active(&tr.id);
                    let muted = (tr.kind == TrackKind::Video && !tr.visible) || !active_audio;

                    for (ci, c) in &lane_clips {
                        let x0 = canvas_r.min.x + (c.start as f32) * px;
                        let cw = ((c.duration as f32) * px).max(34.0);
                        let cr = Rect::from_min_max(pos2(x0, lane_r.min.y + 4.0), pos2(x0 + cw, lane_r.max.y - 4.0));
                        let sel = selected_id.as_deref() == Some(c.id.as_str());

                        let fill = if c.is_planned() {
                            *CARD
                        } else if sel {
                            *PICKED
                        } else {
                            theme::faded(track_color, if muted { 0.08 } else { 0.22 })
                        };
                        let stroke_col = if sel {
                            theme::EMBER
                        } else if c.is_planned() {
                            *EDGE
                        } else {
                            theme::faded(track_color, if muted { 0.35 } else { 0.78 })
                        };
                        ui.painter().rect_filled(cr, 7, fill);
                        ui.painter().rect_stroke(cr, 7, Stroke::new(if sel { 1.8 } else { 1.1 }, stroke_col), StrokeKind::Inside);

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
                            clicked_clip = Some(c.id.clone());
                        }
                        br.context_menu(|ui| {
                            if c.kind == ClipKind::Shot
                                && c.audio_mode != ClipAudioMode::Unlinked
                                && ui.button(format!("{}  Unlink sound to A1", icon::MUSIC_NOTE)).clicked()
                            {
                                unlink_id = Some(c.id.clone());
                                ui.close();
                            }
                            if ui.button(format!("{}  Remove from timeline", icon::TRASH)).clicked() {
                                remove_id = Some(c.id.clone());
                                ui.close();
                            }
                        });
                        if !tr.locked {
                            handle_clip_drag(studio, &c.id, tr.kind, c.start, c.duration, px, &lane_bounds, &lr, &rr, &br);
                        }

                        // Audio waveform bars for audio/music clips
                        if tr.kind == TrackKind::Audio {
                            draw_audio_bars(ui.painter(), cr, &c.id, track_color, c.volume);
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
                            let sub = if c.is_planned() {
                                "Planned".to_string()
                            } else if c.audio_mode == ClipAudioMode::Mute {
                                "Muted".into()
                            } else if c.audio_mode == ClipAudioMode::Unlinked {
                                "Sound on A1".into()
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
                        let r1 = ui.interact(top_b, ui.id().with("ghost-cont"), Sense::click());
                        let r2 = ui.interact(bot_b, ui.id().with("ghost-next"), Sense::click());
                        ui.painter().rect_filled(top_b, 5, if r1.hovered() { *CARD_HI } else { *PICKED });
                        ui.painter().text(top_b.center(), Align2::CENTER_CENTER, "+ Continue", theme::medium(10.5), *ACCENT);
                        ui.painter().rect_filled(bot_b, 5, if r2.hovered() { *CARD_HI } else { *CARD });
                        ui.painter().text(bot_b.center(), Align2::CENTER_CENTER, "+ Next shot", FontId::proportional(10.5), *TEXT2);
                        if r1.clicked() {
                            append_mode = Some(if story_indices.is_empty() { ShotGenMode::Text } else { ShotGenMode::Continue });
                        }
                        if r2.clicked() {
                            append_mode = Some(ShotGenMode::Frames);
                        }
                    }

                    y += h;
                }

                // Full-height Ember playhead needle
                let ph_x = canvas_r.min.x + (studio.video.films.playhead as f32) * px;
                ui.painter().vline(ph_x, canvas_r.y_range(), Stroke::new(2.0, theme::EMBER));
                ui.painter().circle_filled(pos2(ph_x, ruler_r.min.y + 6.0), 5.0, theme::EMBER);

                if let Some(cid) = remove_id {
                    remove_clip(studio, &cid);
                } else if let Some(cid) = unlink_id {
                    if studio.video.films.info.unlink_audio(&cid).is_some() {
                        keep(studio);
                        studio.toast("Unlinked sound onto A1", false);
                    }
                } else if let Some(cid) = clicked_clip {
                    studio.video.films.selected_clip = Some(cid);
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
                    studio.video.films.selected_clip = Some(id);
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
    let mut do_remove: Option<String> = None;
    let mut do_move: Option<(String, bool)> = None;
    let mut do_add_media: Option<String> = None;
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
        clip_ui.painter().rect_filled(row_r, 0, *PANEL);
        clip_ui.painter().hline(row_r.x_range(), row_r.max.y, Stroke::new(1.0, *HAIR));
        let stripe = Rect::from_min_max(pos2(row_r.min.x, row_r.min.y + 4.0), pos2(row_r.min.x + 3.0, row_r.max.y - 4.0));
        clip_ui.painter().rect_filled(stripe, 2, track_accent(&tr, ti));

        // Right-click menu on the track header for rename, add media, reorder, remove.
        let row_resp = clip_ui.interact(row_r, clip_ui.id().with(("track-hdr", &tr.id)), Sense::click());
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
            ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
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
                        .on_hover_text(format!("{}\nDouble-click to rename · right-click for track options", tr.name));
                    if name_r.double_clicked() {
                        studio.video.films.renaming_track = Some((tr.id.clone(), tr.name.clone()));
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
                ui.label(RichText::new("Chained AI shots").size(9.5).color(*TEXT3));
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
                    ui.label(RichText::new(if tmut.visible { "Visible" } else { "Hidden" }).size(10.0).color(*TEXT3));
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
                    let sw = (ui.available_width() - 34.0).max(40.0);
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
    } else if changed {
        keep(studio);
    }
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
    ui.scope_builder(
        egui::UiBuilder::new().max_rect(r.shrink2(vec2(10.0, 4.0))).layout(egui::Layout::left_to_right(egui::Align::Center)),
        |ui| {
            let has_shots = !studio.video.films.info.story_shot_indices().is_empty();
            if ui
                .add(egui::Button::new(RichText::new("+ Continue scene").font(theme::medium(11.5)).color(*ACCENT)).fill(*PICKED))
                .on_hover_text("Append a shot that continues seamlessly from the last shot")
                .clicked()
            {
                let mode = if has_shots { ShotGenMode::Continue } else { ShotGenMode::Text };
                let id = studio.video.films.info.add_planned_shot(mode, None, "", 5.0);
                studio.video.films.selected_clip = Some(id);
                studio.video.films.tab = FilmTab::Shot;
                keep(studio);
            }
            if ui.small_button("+ Next (last frame)").clicked() {
                let id = studio.video.films.info.add_planned_shot(ShotGenMode::Frames, None, "", 5.0);
                studio.video.films.selected_clip = Some(id);
                studio.video.films.tab = FilmTab::Shot;
                keep(studio);
            }
            if ui.small_button("+ Shot with @cast").clicked() {
                let id = studio.video.films.info.add_planned_shot(ShotGenMode::References, None, "", 5.0);
                studio.video.films.selected_clip = Some(id);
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
                studio.video.films.selected_clip = Some(id);
                studio.video.films.tab = FilmTab::Shot;
                keep(studio);
            }

            let sel_id = studio.video.films.selected_clip.clone();
            let can_unlink = sel_id.as_deref().is_some_and(|cid| {
                studio
                    .video
                    .films
                    .info
                    .clips
                    .iter()
                    .any(|c| c.id == cid && c.kind == ClipKind::Shot && c.audio_mode != ClipAudioMode::Unlinked)
            });
            if ui.add_enabled(can_unlink, egui::Button::new(RichText::new("Unlink sound").size(11.5))).clicked()
                && let Some(cid) = &sel_id
                && studio.video.films.info.unlink_audio(cid).is_some()
            {
                keep(studio);
                studio.toast("Unlinked sound onto A1", false);
            }
            if theme::icon_button(ui, icon::TRASH, false, "Remove selected clip from timeline").clicked()
                && let Some(cid) = &sel_id
            {
                remove_clip(studio, cid);
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Fit").clicked() {
                    let dur = studio.video.films.info.duration().max(10.0) as f32 + 4.0;
                    studio.video.films.px_per_sec = ((r.width() - TRACK_HEADER_W - 140.0) / dur).clamp(18.0, 80.0);
                }
                theme::slider(ui, &mut studio.video.films.px_per_sec, 18.0..=80.0, 74.0);
                ui.label(theme::weak("Zoom"));
            });
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn handle_clip_drag(
    studio: &mut Studio,
    clip_id: &str,
    track_kind: TrackKind,
    orig_start: f64,
    orig_dur: f64,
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
            fs.drag = Some((clip_id.to_string(), kind, p.x, orig_start, orig_dur));
        }
    };
    start_drag(lr, DragKind::TrimLeft, &mut studio.video.films);
    start_drag(rr, DragKind::TrimRight, &mut studio.video.films);
    start_drag(br, DragKind::Move, &mut studio.video.films);

    if let Some((did, kind, x0, s0, d0)) = studio.video.films.drag.clone()
        && did == clip_id
    {
        let active_resp = match kind {
            DragKind::TrimLeft => lr,
            DragKind::TrimRight => rr,
            DragKind::Move => br,
        };
        if active_resp.dragged()
            && let Some(p) = active_resp.interact_pointer_pos()
        {
            let dt = ((p.x - x0) / px) as f64;
            if let Some(c) = studio.video.films.info.clips.iter_mut().find(|c| c.id == clip_id) {
                match kind {
                    DragKind::Move => {
                        c.start = ((s0 + dt).max(0.0) * 10.0).round() / 10.0;
                        // Allow vertical drag onto another unlocked track of the same kind.
                        if let Some((target_id, _, _, _, _)) =
                            lane_bounds.iter().find(|(_, k, locked, y0, y1)| *k == track_kind && !*locked && p.y >= *y0 && p.y <= *y1)
                        {
                            c.track_id = target_id.clone();
                        }
                    }
                    DragKind::TrimRight => c.duration = ((d0 + dt).max(0.6) * 10.0).round() / 10.0,
                    DragKind::TrimLeft => {
                        let end = s0 + d0;
                        let ns = (s0 + dt).clamp(0.0, end - 0.6);
                        c.start = (ns * 10.0).round() / 10.0;
                        c.duration = ((end - c.start) * 10.0).round() / 10.0;
                    }
                }
            }
        } else if active_resp.drag_stopped() {
            studio.video.films.drag = None;
            keep(studio);
        }
    }
}

fn track_accent(tr: &artlab_core::films::FilmTrack, idx: usize) -> Color32 {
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

fn draw_audio_bars(painter: &egui::Painter, r: Rect, seed_id: &str, col: Color32, volume: f32) {
    let mut seed: u64 = seed_id.bytes().fold(0x9E37_79B9_7F4A_7C15, |a, b| a.wrapping_mul(31).wrapping_add(b as u64));
    let n = ((r.width() / 4.0) as usize).clamp(4, 240);
    let cy = r.center().y;
    let max_h = (r.height() * 0.42) * volume.clamp(0.15, 1.3);
    let bar_col = theme::faded(col, 0.55);
    for i in 0..n {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = ((seed >> 33) as f32) / (u32::MAX as f32);
        let h = (2.0 + v * max_h).min(r.height() * 0.44);
        let x = r.min.x + 3.0 + i as f32 * 4.0;
        if x < r.max.x - 2.0 {
            painter.vline(x, (cy - h)..=(cy + h), Stroke::new(1.5, bar_col));
        }
    }
    let vy = (r.max.y - (r.height() * (volume / 1.5).clamp(0.1, 0.9))).clamp(r.min.y + 4.0, r.max.y - 4.0);
    painter.hline(r.x_range(), vy, Stroke::new(1.0, theme::faded(OVER, 0.4)));
    let _ = Pos2::ZERO;
}
