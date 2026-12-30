//! Render final video modal (docs/video-studio.md#films), styled after Music › Save the record….

use std::path::PathBuf;

use artlab_core::films::TrackKind;
use artlab_pipeline::{FilmCodec, FilmQuality, films as steps};
use bevy_egui::egui;
use egui::{Align2, FontId, Margin, RichText, Sense, Stroke, vec2};

use super::{clock, keep, open as open_film, poster_of};
use crate::state::{FilePurpose, Studio};
use crate::theme::{self, CARD, LINE, OK, PANEL, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::ui::{thumb, truncate};

/// Open the Render final video modal for the current film.
pub(crate) fn open(studio: &mut Studio) {
    keep(studio);
    let Some(a) = open_film(studio) else { return };
    let r = &mut studio.video.films.render;
    if r.output.is_none() {
        r.output = Some(artlab_core::settings::videos_dir().join(steps::default_filename(&a, r.codec)));
    }
    studio.video.films.render_open = true;
}

/// Output path chosen from the save file dialog.
pub(crate) fn file_picked(studio: &mut Studio, path: PathBuf) {
    studio.video.films.render.output = Some(path);
}

pub(crate) fn window(ctx: &egui::Context, studio: &mut Studio) {
    if !studio.video.films.render_open {
        return;
    }
    let Some(a) = open_film(studio) else {
        studio.video.films.render_open = false;
        return;
    };
    let info = studio.video.films.info.clone();
    let dur = info.duration();
    let ffmpeg = artlab_engines::video::ffmpeg::available();
    let v_visible = info.tracks.iter().filter(|t| t.kind == TrackKind::Video && t.visible).count();
    let active_audio: Vec<String> = info
        .tracks
        .iter()
        .filter(|t| t.kind == TrackKind::Audio && info.audio_track_active(&t.id))
        .map(|t| format!("{} ({})", t.code, t.name))
        .collect();
    let muted_audio: Vec<String> =
        info.tracks.iter().filter(|t| t.kind == TrackKind::Audio && !info.audio_track_active(&t.id)).map(|t| t.code.clone()).collect();
    let solo_codes: Vec<String> = info.tracks.iter().filter(|t| t.kind == TrackKind::Audio && t.solo).map(|t| t.code.clone()).collect();
    let planned_n = info.story_shot_indices().iter().filter(|&&i| info.clips[i].is_planned()).count();
    let ready_n = info.story_shot_indices().len().saturating_sub(planned_n);
    let poster = poster_of(studio, &a);

    let (mut close, mut go, mut pick) = (false, false, false);
    let frame = egui::Frame::new().fill(*PANEL).stroke(Stroke::new(1.0, *LINE)).corner_radius(18).inner_margin(Margin::same(24));
    let modal = egui::Modal::new("render-film".into()).backdrop_color(theme::BACKDROP).frame(frame).show(ctx, |ui| {
        let w = 800f32.min(ctx.content_rect().width() - 80.0);
        ui.set_width(w);
        ui.horizontal(|ui| {
            let (pr, _) = ui.allocate_exact_size(vec2(76.0, 46.0), Sense::hover());
            ui.painter().rect_filled(pr, 6, theme::FILM_BG);
            if let Some(t) = poster.as_ref().and_then(|p| thumb(ctx, &mut studio.textures, p, 256)) {
                crate::ui::picture_in(ui, &t, pr, false);
            } else {
                ui.painter().text(pr.center(), Align2::CENTER_CENTER, icon::FILM_STRIP, FontId::proportional(20.0), *TEXT3);
            }
            ui.add_space(6.0);
            ui.vertical(|ui| {
                ui.label(theme::bold("Render final video", 18.0));
                ui.label(theme::dim(format!(
                    "{} · {} · {v_visible} video, {} active audio track{}",
                    truncate(&a.name, 42),
                    clock(dur),
                    active_audio.len(),
                    if active_audio.len() == 1 { "" } else { "s" }
                )));
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                close |= theme::icon_button(ui, icon::X, false, "Close (Esc)").clicked();
            });
        });
        ui.add_space(12.0);

        let r = &mut studio.video.films.render;
        ui.horizontal_top(|ui| {
            let half = (w - 26.0) / 2.0;
            ui.vertical(|ui| {
                ui.set_width(half);
                theme::section(ui, "Output file");
                let out_path =
                    r.output.clone().unwrap_or_else(|| artlab_core::settings::videos_dir().join(steps::default_filename(&a, r.codec)));
                let (fr, resp) = ui.allocate_exact_size(vec2(half, 34.0), Sense::click());
                ui.painter().rect_filled(fr, 8, *CARD);
                ui.painter().rect_stroke(fr, 8, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
                ui.painter().text(
                    fr.left_center() + vec2(12.0, 0.0),
                    Align2::LEFT_CENTER,
                    icon::FOLDER_OPEN,
                    FontId::proportional(15.0),
                    *TEXT2,
                );
                let text = out_path.display().to_string();
                let chars: Vec<char> = text.chars().collect();
                let shown = if chars.len() > 42 { format!("…{}", chars[chars.len() - 41..].iter().collect::<String>()) } else { text };
                ui.painter().text(fr.left_center() + vec2(34.0, 0.0), Align2::LEFT_CENTER, shown, FontId::proportional(12.5), *TEXT);
                pick = resp.on_hover_text("Click to choose where to save the rendered video").clicked();

                ui.add_space(6.0);
                theme::toggle_row(
                    ui,
                    &mut r.keep_in_gallery,
                    "Keep in Gallery as a rendered version",
                    "Saves under this film's Versions tab",
                    true,
                );

                theme::section(ui, "Size");
                theme::segmented(
                    ui,
                    &mut r.short,
                    &[(480, "480p", "Draft"), (768, "768p", "Source"), (1080, "1080p", "Full HD"), (1440, "1440p", "2K")],
                );

                theme::section(ui, "Format");
                let old_codec = r.codec;
                theme::segmented(
                    ui,
                    &mut r.codec,
                    &[(FilmCodec::Mp4H264, "MP4", "H.264"), (FilmCodec::Mp4H265, "MP4", "H.265"), (FilmCodec::WebmVp9, "WebM", "VP9")],
                );
                if r.codec != old_codec
                    && let Some(p) = &mut r.output
                {
                    p.set_extension(r.codec.ext());
                }
            });

            ui.add_space(20.0);

            ui.vertical(|ui| {
                ui.set_width(half);
                theme::section(ui, "Quality");
                theme::segmented(
                    ui,
                    &mut r.quality,
                    &[
                        (FilmQuality::Draft, "Draft", "smaller"),
                        (FilmQuality::Balanced, "Balanced", "CRF 18"),
                        (FilmQuality::High, "High", "archival"),
                    ],
                );

                theme::section(ui, "Audio mix & loudness");
                let mut lufs_pick = match r.loudness {
                    None => 0u8,
                    Some(v) if (v + 14.0).abs() < 0.5 => 1,
                    Some(v) if (v + 16.0).abs() < 0.5 => 2,
                    _ => 3,
                };
                if theme::segmented(
                    ui,
                    &mut lufs_pick,
                    &[(0, "Keep mix", ""), (1, "-14 LUFS", "Web"), (2, "-16 LUFS", ""), (3, "-23 LUFS", "")],
                ) {
                    r.loudness = match lufs_pick {
                        0 => None,
                        1 => Some(-14.0),
                        2 => Some(-16.0),
                        _ => Some(-23.0),
                    };
                }
                theme::card().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let inc = if active_audio.is_empty() { "Embedded shot audio only".into() } else { active_audio.join(", ") };
                    ui.label(RichText::new(format!("Included: {inc}")).size(11.5).color(*TEXT2));
                    if !muted_audio.is_empty() {
                        ui.label(theme::weak(format!("Muted: {}", muted_audio.join(", "))));
                    }
                });

                theme::section(ui, "Cohesion & readiness check");
                if !ffmpeg {
                    ui.label(RichText::new("FFmpeg is missing from this build.").size(12.0).color(*theme::BAD));
                }
                if ready_n == 0 {
                    ui.label(
                        RichText::new("No generated shots yet — generate at least one shot before rendering.").size(12.0).color(*WARN),
                    );
                } else {
                    if planned_n > 0 {
                        ui.label(
                            RichText::new(format!(
                                "{}  {planned_n} planned shot{} won't appear until generated.",
                                icon::WARNING,
                                if planned_n == 1 { "" } else { "s" }
                            ))
                            .size(12.0)
                            .color(*WARN),
                        );
                    }
                    if !solo_codes.is_empty() {
                        ui.label(
                            RichText::new(format!(
                                "{}  Solo is active on {} — other audio tracks will be silent.",
                                icon::WARNING,
                                solo_codes.join(", ")
                            ))
                            .size(12.0)
                            .color(*WARN),
                        );
                    }
                    if planned_n == 0 && solo_codes.is_empty() {
                        ui.label(
                            RichText::new(format!("{}  All shots ready and audio tracks balanced.", icon::CHECK)).size(12.0).color(*OK),
                        );
                    }
                }
            });
        });

        ui.add_space(14.0);
        ui.horizontal(|ui| {
            let (fw, fh) = info.frame_size(r.short);
            ui.label(theme::dim(format!("FFmpeg · {fw}×{fh} · {} fps", info.fps)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let can_go = ffmpeg && ready_n > 0 && (r.output.is_some() || r.keep_in_gallery);
                let est = format!("~{} s", (dur * 0.55).round().max(5.0) as u32);
                if ui
                    .add_enabled(
                        can_go,
                        egui::Button::new(
                            RichText::new(format!("Render video  ({est})")).font(theme::semibold(13.5)).color(theme::ON_EMBER),
                        )
                        .fill(theme::EMBER)
                        .min_size(vec2(180.0, 38.0)),
                    )
                    .clicked()
                {
                    go = true;
                }
                if ui.add_sized(vec2(84.0, 38.0), egui::Button::new("Cancel")).clicked() {
                    close = true;
                }
            });
        });
    });

    if modal.should_close() || close {
        studio.video.films.render_open = false;
    }
    if pick {
        let codec = studio.video.films.render.codec;
        let name = steps::default_filename(&a, codec);
        crate::ui::pick_file(studio, FilePurpose::FilmRenderOut { name, codec });
    }
    if go {
        let spec = studio.video.films.render.clone();
        match studio.runner.render_film(&a.id, spec) {
            Ok(tid) => {
                studio.video.films.render_task = Some(tid);
                studio.video.films.render_open = false;
                studio.toast(format!("Rendering \"{}\"…", a.name), false);
            }
            Err(e) => studio.toast(format!("Couldn't start render: {e:#}"), true),
        }
    }
}
