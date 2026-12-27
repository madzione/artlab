//! The middle of the Video studio (docs/video-studio.md): the clip's name and actions, the picture, the timeline (click or drag
//! to go there; the trim handles in Finish), the transport, the words it was made from, and the versions strip.

use std::path::{Path, PathBuf};

use artlab_core::Asset;
use artlab_core::plan::Step;
use artlab_pipeline::VideoJob;
use bevy_egui::egui;
use egui::{Align2, Rect, Sense, Stroke, pos2, vec2};

use super::{VideoPanel, shown, task_for};
use crate::state::{Studio, TaskState, TaskView};
use crate::theme::{self, ACCENT, CARD, CARD_HI, LINE, PANEL, TEXT, TEXT2, TEXT3, WARN, icon};

const HEADER: f32 = 34.0;
const STRIP: f32 = 96.0;
const TIMELINE: f32 = 34.0;
const TRANSPORT: f32 = 44.0;
const WORDS: f32 = 70.0;

fn clock(t: f64) -> String {
    format!("{}:{:04.1}", (t / 60.0) as u64, t % 60.0)
}

pub(super) fn show(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, rect: Rect) {
    let area = rect.shrink2(vec2(20.0, 16.0));
    let Some((a, file)) = shown(studio) else {
        crate::ws::image::hint(ui, rect, "Describe a video on the left and press Generate. Your videos collect in the Gallery.");
        return;
    };
    let task = task_for(studio, &a.id);
    header(ui, studio, &a, file.as_ref(), Rect::from_min_size(area.min, vec2(area.width(), HEADER)));
    let body = Rect::from_min_max(area.min + vec2(0.0, HEADER + 8.0), area.max - vec2(0.0, STRIP + 12.0));
    ui.painter().rect_filled(body, 12, *PANEL);
    let inner = body.shrink2(vec2(16.0, 14.0));
    let words_h = if inner.height() > 520.0 { WORDS } else { 0.0 };
    let pic_r = Rect::from_min_max(inner.min, inner.max - vec2(0.0, TIMELINE + TRANSPORT + words_h + 16.0));
    let time_r = Rect::from_min_size(pic_r.left_bottom() + vec2(0.0, 8.0), vec2(inner.width(), TIMELINE));
    let transport_r = Rect::from_min_size(time_r.left_bottom() + vec2(0.0, 4.0), vec2(inner.width(), TRANSPORT));
    let words_r = Rect::from_min_max(transport_r.left_bottom() + vec2(0.0, 4.0), inner.max);
    match &file {
        Some((_, path)) => {
            studio.video.play.open(path);
            if std::mem::take(&mut studio.video.demo_play) {
                studio.video.play.toggle();
            }
            picture(ui, studio, ctx, pic_r);
            if studio.video.tool == VideoPanel::Edit {
                super::edit::compare(ui, studio, pic_r, task.is_some());
            }
            timeline(ui, studio, time_r);
            transport(ui, studio, transport_r);
            if words_h > 0.0 {
                words(ui, studio, path, words_r);
            }
        }
        None => {
            if task.is_none() {
                crate::ws::image::hint(ui, pic_r, "No video yet");
            }
        }
    }
    if let Some((_, t)) = &task {
        progress(ui, pic_r, t, file.is_some());
    }
    let strip = Rect::from_min_max(pos2(area.min.x, area.max.y - STRIP), area.max);
    versions_strip(ui, studio, ctx, &a, file.as_ref().map(|f| f.0), task.as_ref().map(|t| &t.1), strip);
}

fn header(ui: &mut egui::Ui, studio: &mut Studio, a: &Asset, file: Option<&(usize, PathBuf)>, r: Rect) {
    ui.scope_builder(egui::UiBuilder::new().max_rect(r).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
        if let Some((i, path)) = file {
            let rec = studio.meta.record(path);
            let job = rec.as_ref().and_then(|r| VideoJob::from_record(&r.settings));
            if theme::icon_button(ui, icon::ARROW_SQUARE_OUT, false, "Open the file").clicked() {
                crate::ui::open_path(path);
            }
            if studio.video.tool != VideoPanel::Finish
                && theme::icon_button(ui, icon::SCISSORS, false, "Finish this version: upscale, trim, loop, soundtrack, save").clicked()
            {
                studio.video.tool = VideoPanel::Finish;
            }
            if theme::icon_button(ui, icon::ARROW_LINE_RIGHT, false, "Extend: continue this version").clicked() {
                studio.video.tool = VideoPanel::Extend;
            }
            if studio.video.tool != VideoPanel::Edit
                && theme::icon_button(ui, icon::PENCIL_SIMPLE, false, "Edit: change one thing in this version").clicked()
            {
                super::edit::open(studio);
            }
            // H3 makes quiet scenes as quiet as they are (a fox in snow: -59 LUFS); say so, or it seems to have none.
            if let Some(lufs) = rec.as_ref().and_then(|r| r.settings["lufs"].as_f64()).filter(|l| *l < -40.0) {
                let chip = ui
                    .add(
                        egui::Button::new(egui::RichText::new(format!("{}  quiet sound", icon::SPEAKER_LOW)).size(11.5).color(*WARN))
                            .frame(false),
                    )
                    .on_hover_text(format!(
                        "The sound is very quiet ({lufs:.0} LUFS; most videos sit near -14 to -23): MiniMax H3 makes quiet scenes quiet. \
                         Click for Finish › Even loudness, which lifts it to one level as a new version."
                    ));
                if chip.clicked() {
                    studio.video.tool = VideoPanel::Finish;
                    studio.video.finish.level_loudness = true;
                }
            }
            if let Some(job) = job.as_ref().filter(|j| j.tool == artlab_pipeline::VideoTool::Edit) {
                let from = rec.as_ref().and_then(|r| r.settings["from"].as_str());
                if theme::icon_button(
                    ui,
                    icon::SLIDERS_HORIZONTAL,
                    false,
                    "Use these settings: change the words and edit the same video again (same seed)",
                )
                .clicked()
                    && super::edit::reopen(studio, a, from, job)
                {
                    studio.video.form.fixed_seed = true;
                }
                if theme::icon_button(ui, icon::SHUFFLE, false, "More like this: the same edit with a new seed").clicked()
                    && super::edit::reopen(studio, a, from, job)
                {
                    studio.video.form.fixed_seed = false;
                    super::edit::run(studio);
                }
            }
            if let Some(job) =
                job.filter(|j| matches!(j.tool, artlab_pipeline::VideoTool::Generate | artlab_pipeline::VideoTool::References))
            {
                let panel = if job.tool == artlab_pipeline::VideoTool::References { VideoPanel::References } else { VideoPanel::Generate };
                if theme::icon_button(
                    ui,
                    icon::SLIDERS_HORIZONTAL,
                    false,
                    "Use these settings: change the words and make new versions of this video (same seed)",
                )
                .clicked()
                {
                    super::forms::to_version(studio, true);
                    studio.video.tool = panel;
                }
                if theme::icon_button(ui, icon::SHUFFLE, false, "More like this: new versions of this video, the same words, new seeds")
                    .clicked()
                    && job.tool == artlab_pipeline::VideoTool::Generate
                {
                    super::forms::to_version(studio, false);
                    studio.video.tool = panel;
                    super::forms::run(studio, panel);
                }
            }
            let current = a.step(Step::Video).and_then(|r| r.current) == Some(*i);
            let hint = if current { "In use: the Gallery card shows this one" } else { "Use this version" };
            if theme::icon_button(ui, icon::STAR, current, hint).clicked() && !current {
                crate::ws::image::use_version(studio, a, Step::Video, *i);
            }
            ui.add_space(6.0);
            let (sep, _) = ui.allocate_exact_size(vec2(1.0, 20.0), Sense::hover());
            ui.painter().rect_filled(sep, 0, *LINE);
            ui.add_space(6.0);
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                name(ui, studio, a);
                if let Some(r) = &rec {
                    ui.add(egui::Label::new(theme::weak(super::summary(&r.settings))).truncate());
                }
            });
        } else {
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                name(ui, studio, a);
            });
        }
    });
}

/// The video's name: double-click it (or the pencil) to rename it.
fn name(ui: &mut egui::Ui, studio: &mut Studio, a: &Asset) {
    let editing = studio.video.renaming.as_ref().is_some_and(|(id, _)| id == &a.id);
    if editing {
        let Some((_, text)) = studio.video.renaming.as_mut() else { return };
        let id = ui.id().with(("rename", &a.id));
        let r = ui.add(
            egui::TextEdit::singleline(text)
                .id(id)
                .font(theme::semibold(15.0))
                .desired_width(ui.available_width().min(320.0))
                .hint_text("Name"),
        );
        if !r.has_focus() && !r.lost_focus() {
            r.request_focus();
        }
        let (enter, escape) = ui.input(|i| (i.key_pressed(egui::Key::Enter), i.key_pressed(egui::Key::Escape)));
        if escape {
            studio.video.renaming = None;
        } else if enter || r.lost_focus() {
            let (asset, text) = studio.video.renaming.take().unwrap_or_default();
            super::rename(studio, &asset, &text);
        }
        return;
    }
    let room = (ui.available_width() * 0.6 - 30.0).max(80.0);
    let r = ui
        .scope(|ui| {
            ui.set_max_width(room);
            ui.add(egui::Label::new(theme::bold(&a.name, 15.0)).truncate().sense(Sense::click()))
        })
        .inner
        .on_hover_text(format!("{}\nDouble-click to rename", a.name));
    let pencil = theme::icon_button(ui, icon::PENCIL_SIMPLE, false, "Rename this video");
    if r.double_clicked() || pencil.clicked() {
        studio.video.renaming = Some((a.id.clone(), a.name.clone()));
    }
}

/// The frame at the clock's time, fitted; a click plays or pauses.
fn picture(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, r: Rect) {
    let resp = ui.interact(r, ui.id().with("video-picture"), Sense::click());
    match studio.video.play.frame(ctx) {
        Some(t) => {
            // Film stands on black, in the light theme too.
            ui.painter().rect_filled(r, 8, theme::FILM_BG);
            crate::ui::picture_in(ui, &t, r, false);
        }
        None => match studio.video.play.error() {
            Some(e) => crate::ws::image::hint(ui, r, &e),
            None => crate::ws::image::hint(ui, r, "Opening the video …"),
        },
    }
    if !studio.video.play.playing() && resp.hovered() {
        ui.painter().circle_filled(r.center(), 30.0, theme::shade(150));
        ui.painter().text(r.center(), Align2::CENTER_CENTER, icon::PLAY, egui::FontId::proportional(28.0), theme::OVER);
    }
    if resp.on_hover_text("Click to play or pause (Space)").clicked() {
        studio.video.play.toggle();
    }
}

/// Seconds along the clip: played part, playhead, click or drag to go there; in Finish the trim's handles.
fn timeline(ui: &mut egui::Ui, studio: &mut Studio, r: Rect) {
    let length = studio.video.play.length().max(0.001);
    let pos = studio.video.play.pos();
    let resp = ui.interact(r, ui.id().with("video-time"), Sense::click_and_drag());
    let bar = Rect::from_min_max(pos2(r.min.x, r.min.y + 6.0), pos2(r.max.x, r.max.y - 12.0));
    ui.painter().rect_filled(bar, 4, *CARD);
    let x_of = |t: f64| r.min.x + (t / length).clamp(0.0, 1.0) as f32 * r.width();
    let t_of = |x: f32| ((x - r.min.x) / r.width()).clamp(0.0, 1.0) as f64 * length;
    let mut played = bar;
    played.max.x = x_of(pos);
    ui.painter().rect_filled(played, 4, theme::faded(*ACCENT, 0.35));
    let step = [0.5, 1.0, 2.0, 5.0].into_iter().find(|s| length / s <= 16.0).unwrap_or(10.0);
    let mut t = 0.0;
    while t <= length + 1e-6 {
        let x = x_of(t);
        ui.painter().line_segment([pos2(x, bar.max.y - 5.0), pos2(x, bar.max.y)], Stroke::new(1.0, *LINE));
        if ((t / step).round() as u64).is_multiple_of(2) || step >= 1.0 {
            ui.painter().text(pos2(x, r.max.y), Align2::CENTER_BOTTOM, format!("{t:.0}"), egui::FontId::proportional(9.5), *TEXT3);
        }
        t += step;
    }
    let mut on_handle = false;
    if studio.video.tool == VideoPanel::Finish {
        let f = &mut studio.video.finish;
        f.length = length;
        if f.end <= 0.0 || f.end > length {
            f.end = length;
        }
        let (xs, xe) = (x_of(f.start), x_of(f.end));
        ui.painter().rect_filled(Rect::from_min_max(bar.min, pos2(xs, bar.max.y)), 4, *theme::CUT);
        ui.painter().rect_filled(Rect::from_min_max(pos2(xe, bar.min.y), bar.max), 4, *theme::CUT);
        if f.looped {
            let xf = x_of((f.end - f.xfade).max(f.start));
            ui.painter().rect_filled(Rect::from_min_max(pos2(xf, bar.min.y), pos2(xe, bar.max.y)), 0, theme::faded(*ACCENT, 0.2));
        }
        for (i, x) in [(0, xs), (1, xe)] {
            let hr = Rect::from_center_size(pos2(x, bar.center().y), vec2(14.0, bar.height() + 8.0));
            let h = ui.interact(hr, ui.id().with(("video-trim", i)), Sense::drag());
            let hot = h.hovered() || h.dragged();
            on_handle |= hot;
            let colour = if hot { *ACCENT } else { *TEXT };
            ui.painter().rect_filled(Rect::from_center_size(pos2(x, bar.center().y), vec2(5.0, bar.height() + 6.0)), 2, colour);
            if h.dragged()
                && let Some(p) = h.interact_pointer_pos()
            {
                // Whole frames at 24 fps.
                let t = (t_of(p.x) * 24.0).round() / 24.0;
                if i == 0 {
                    f.start = t.min(f.end - 0.5).max(0.0);
                } else {
                    f.end = t.max(f.start + 0.5).min(length);
                }
            }
            if hot {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
        }
    }
    let x = x_of(pos);
    ui.painter().line_segment([pos2(x, r.min.y), pos2(x, bar.max.y + 2.0)], Stroke::new(2.0, *TEXT));
    if resp.hovered()
        && !on_handle
        && let Some(p) = resp.hover_pos()
    {
        ui.painter().text(pos2(p.x + 4.0, r.min.y), Align2::LEFT_TOP, clock(t_of(p.x)), egui::FontId::proportional(10.5), *TEXT2);
    }
    if !on_handle
        && (resp.clicked() || resp.dragged())
        && let Some(p) = resp.interact_pointer_pos()
    {
        studio.video.play.seek(t_of(p.x));
    }
}

/// Play / pause, back to the start, a frame back and on, the time, loop and volume.
fn transport(ui: &mut egui::Ui, studio: &mut Studio, r: Rect) {
    let playing = studio.video.play.playing();
    let fps = studio.video.play.frames.as_ref().map_or(24.0, |f| f.fps);
    ui.scope_builder(egui::UiBuilder::new().max_rect(r).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        let (pr, resp) = ui.allocate_exact_size(vec2(40.0, 40.0), Sense::click());
        let fill = if resp.hovered() { theme::EMBER_HI } else { theme::EMBER };
        ui.painter().circle_filled(pr.center(), 19.0, fill);
        let glyph = if playing { icon::PAUSE } else { icon::PLAY };
        ui.painter().text(pr.center(), Align2::CENTER_CENTER, glyph, egui::FontId::proportional(19.0), theme::ON_EMBER);
        if resp.on_hover_text(if playing { "Pause (Space)" } else { "Play (Space)" }).clicked() {
            studio.video.play.toggle();
        }
        ui.add_space(4.0);
        if theme::icon_button(ui, icon::SKIP_BACK, false, "Back to the start").clicked() {
            studio.video.play.seek(0.0);
        }
        let pos = studio.video.play.pos();
        if theme::icon_button(ui, icon::CARET_LEFT, false, "A frame back").clicked() {
            studio.video.play.seek(((pos * fps).round() - 1.0).max(0.0) / fps);
        }
        if theme::icon_button(ui, icon::CARET_RIGHT, false, "A frame on").clicked() {
            studio.video.play.seek(((pos * fps).round() + 1.0) / fps);
        }
        ui.add_space(8.0);
        let length = studio.video.play.length();
        let frame = (pos * fps).floor() as u64 + 1;
        ui.label(egui::RichText::new(format!("{} / {}", clock(pos), clock(length))).font(theme::medium(13.5)).color(*TEXT))
            .on_hover_text(format!("Frame {frame}"));
        // In a narrow window the frame's number is in the hover text only: loop and volume need the room.
        let silent = studio.video.play.frames.as_ref().is_some_and(|f| !f.has_sound);
        if ui.available_width() > if silent { 340.0 } else { 270.0 } {
            ui.label(egui::RichText::new(format!("frame {frame}")).size(11.5).color(*TEXT3));
        }
        if silent {
            ui.label(egui::RichText::new(format!("{}  silent", icon::SPEAKER_SLASH)).size(11.5).color(*TEXT3));
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let mut v = studio.video.play.volume;
            if theme::slider(ui, &mut v, 0.0..=1.0, 110.0).changed() {
                studio.video.play.set_volume(v);
            }
            let glyph = if v <= 0.001 {
                icon::SPEAKER_X
            } else if v < 0.5 {
                icon::SPEAKER_LOW
            } else {
                icon::SPEAKER_HIGH
            };
            ui.label(egui::RichText::new(glyph).size(16.0).color(*TEXT2));
            ui.add_space(10.0);
            let on = studio.video.play.looping;
            if theme::icon_button(ui, icon::REPEAT, on, "Play it again and again (to see a loop's seam)").clicked() {
                studio.video.play.set_loop(!on);
            }
        });
    });
}

/// The words the version was made from.
fn words(ui: &mut egui::Ui, studio: &mut Studio, path: &Path, r: Rect) {
    let Some(rec) = studio.meta.record(path) else { return };
    let s = &rec.settings;
    let text = match VideoJob::from_record(s) {
        Some(job) if s["tool"] == "edit" => format!("Edit: {}", job.typed_words()),
        _ => VideoJob::readable_prompt(s["prompt"].as_str().unwrap_or("")),
    };
    if text.is_empty() {
        return;
    }
    ui.scope_builder(egui::UiBuilder::new().max_rect(r), |ui| {
        egui::ScrollArea::vertical().id_salt("video-words").auto_shrink([false, false]).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.add(egui::Label::new(egui::RichText::new(text).size(12.0).color(*TEXT2)).wrap());
        });
    });
}

/// The run's phase and bar over the picture (or in its place while there is nothing yet).
fn progress(ui: &mut egui::Ui, r: Rect, t: &TaskView, over: bool) {
    let p = t.progress.clone();
    let f = p.as_ref().and_then(|p| p.fraction).unwrap_or(0.0);
    let text = match (&p, t.state == TaskState::Queued) {
        (_, true) => if over { "Another version waiting for the GPU" } else { "Waiting for the GPU …" }.to_string(),
        (Some(p), _) => {
            let eta = p.eta_secs.map(|s| format!(" · {} left", crate::ui::about(s as f64))).unwrap_or_default();
            format!("{} · {:.0}%{eta}", p.phase, f * 100.0)
        }
        (None, _) => format!("{} …", t.label),
    };
    let w = (r.width() * 0.5).clamp(240.0, 440.0);
    let box_ =
        if over { Rect::from_min_size(r.min + vec2(10.0, 10.0), vec2(w, 46.0)) } else { Rect::from_center_size(r.center(), vec2(w, 52.0)) };
    ui.painter().rect_filled(box_, 10, theme::shade(215));
    ui.painter().text(box_.center() - vec2(0.0, 8.0), Align2::CENTER_CENTER, text, theme::medium(12.5), theme::OVER);
    let bar = Rect::from_center_size(box_.center() + vec2(0.0, 11.0), vec2(w - 32.0, 4.0));
    ui.painter().rect_filled(bar, 2, theme::OVER_LINE);
    let mut done = bar;
    done.set_width(bar.width() * f);
    ui.painter().rect_filled(done, 2, theme::EMBER);
    ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
}

/// Every version as its poster; a dashed tile while another one is being made.
fn versions_strip(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    a: &Asset,
    on: Option<usize>,
    task: Option<&TaskView>,
    r: Rect,
) {
    ui.painter().rect_filled(r, 12, *PANEL);
    ui.painter().rect_stroke(r, 12, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
    let lib = studio.runner.library();
    let versions: Vec<(usize, PathBuf)> =
        a.step(Step::Video).map(|s| s.versions.iter().enumerate().map(|(i, v)| (i, lib.abs(a, v))).collect()).unwrap_or_default();
    let current = a.step(Step::Video).and_then(|s| s.current);
    let inner = r.shrink2(vec2(12.0, 10.0));
    let label = Rect::from_min_size(inner.min, vec2(64.0, inner.height()));
    ui.painter().text(label.left_center() - vec2(0.0, 9.0), Align2::LEFT_CENTER, "Versions", theme::medium(13.0), *TEXT);
    ui.painter().text(
        label.left_center() + vec2(0.0, 10.0),
        Align2::LEFT_CENTER,
        format!("{}", versions.len()),
        egui::FontId::proportional(12.0),
        *TEXT3,
    );
    let row = Rect::from_min_max(pos2(label.max.x + 8.0, inner.min.y), inner.max);
    let h = row.height();
    let w = h * 16.0 / 9.0;
    ui.scope_builder(egui::UiBuilder::new().max_rect(row).layout(egui::Layout::left_to_right(egui::Align::Min)), |ui| {
        egui::ScrollArea::horizontal()
            .id_salt("video-tries")
            .auto_shrink([false, false])
            .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if let Some(t) = task {
                        let (tr, _) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
                        ui.painter().add(egui::Shape::dashed_line(
                            &[tr.left_top(), tr.right_top(), tr.right_bottom(), tr.left_bottom(), tr.left_top()],
                            Stroke::new(1.0, *ACCENT),
                            5.0,
                            4.0,
                        ));
                        let text = if t.state == TaskState::Queued { "Waiting …" } else { "Making …" };
                        ui.painter().text(tr.center(), Align2::CENTER_CENTER, text, theme::medium(12.0), *TEXT2);
                    }
                    for (i, path) in versions.iter().rev() {
                        let (tr, resp) = ui.allocate_exact_size(vec2(w, h), Sense::click());
                        let sel = on == Some(*i);
                        ui.painter().rect_filled(tr, 8, if sel { *CARD_HI } else { *CARD });
                        if let Some(t) = super::poster(path).and_then(|p| crate::ui::thumb(ctx, &mut studio.textures, &p, 192)) {
                            crate::ui::picture_in(ui, &t, tr.shrink(2.0), false);
                        }
                        if sel || resp.hovered() {
                            ui.painter().rect_stroke(tr, 8, Stroke::new(1.5, if sel { *ACCENT } else { *LINE }), egui::StrokeKind::Inside);
                        }
                        let num = a.step(Step::Video).map_or(i + 1, |s| s.number(*i));
                        let star = if current == Some(*i) { format!(" {}", icon::STAR) } else { String::new() };
                        let lab = format!("v{num}{star}");
                        let g = ui.painter().layout_no_wrap(lab, theme::medium(11.5), theme::OVER);
                        let bg = Rect::from_min_size(tr.min + vec2(4.0, 4.0), g.size() + vec2(8.0, 4.0));
                        ui.painter().rect_filled(bg, 4, theme::shade(180));
                        ui.painter().galley(bg.min + vec2(4.0, 2.0), g, theme::OVER);
                        if resp.clicked() {
                            super::show_video(studio, &a.id, Some(*i));
                        }
                        let resp = resp.on_hover_text("Click to show it; right-click for more");
                        super::version_menu(studio, a, *i, path, &resp);
                    }
                });
            });
    });
}
