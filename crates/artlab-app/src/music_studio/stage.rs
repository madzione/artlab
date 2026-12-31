//! The middle of the Music studio (docs/music-studio.md): the piece's name and actions, its waveform (click or drag to play
//! from there; the trim handles in Finish), the transport, what it was made from, and the versions strip.

use std::path::{Path, PathBuf};

use artlab_core::Asset;
use artlab_core::plan::Step;
use artlab_pipeline::MusicJob;
use artlab_pipeline::music::clock;
use bevy_egui::egui;
use egui::{Align2, Rect, Sense, Stroke, pos2, vec2};

use super::{MusicTool, shown, task_for, wave};
use crate::state::{Studio, TaskState, TaskView};
use crate::theme::{self, ACCENT, CARD, CARD_HI, LINE, PANEL, TEXT, TEXT2, TEXT3, WARN, icon};

pub(super) const HEADER: f32 = 34.0;
pub(super) const STRIP: f32 = 92.0;
const TRANSPORT: f32 = 44.0;

pub(super) fn show(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, rect: Rect) {
    let area = rect.shrink2(vec2(20.0, 16.0));
    let Some((a, file)) = shown(studio) else {
        crate::ws::image::hint(ui, rect, "Describe some music on the left and press Generate. Your music collects in the Gallery.");
        return;
    };
    let task = task_for(studio, &a.id);
    header(ui, studio, &a, file.as_ref(), Rect::from_min_size(area.min, vec2(area.width(), HEADER)));
    let body = Rect::from_min_max(area.min + vec2(0.0, HEADER + 8.0), area.max - vec2(0.0, STRIP + 12.0));
    ui.painter().rect_filled(body, 12, *PANEL);
    let inner = body.shrink2(vec2(18.0, 16.0));
    let wave_h = (inner.height() * 0.45).clamp(110.0, 260.0);
    let wave_r = Rect::from_min_size(inner.min, vec2(inner.width(), wave_h));
    let transport_r = Rect::from_min_size(wave_r.left_bottom() + vec2(0.0, 10.0), vec2(inner.width(), TRANSPORT));
    let words_r = Rect::from_min_max(transport_r.left_bottom() + vec2(0.0, 12.0), inner.max);
    match &file {
        Some((_, path)) => {
            waveform(ui, studio, ctx, path, wave_r);
            transport(ui, studio, path, transport_r);
            words(ui, studio, path, words_r);
        }
        None => {
            // While a try is made its progress box says what is happening.
            if task.is_none() {
                crate::ws::image::hint(ui, wave_r, "No music yet");
            }
        }
    }
    if let Some((_, t)) = &task {
        progress(ui, wave_r, t, file.is_some());
    }
    let strip = Rect::from_min_max(pos2(area.min.x, area.max.y - STRIP), area.max);
    versions_strip(ui, studio, ctx, &a, file.as_ref().map(|f| f.0), task.as_ref().map(|t| &t.1), strip);
}

fn header(ui: &mut egui::Ui, studio: &mut Studio, a: &Asset, file: Option<&(usize, PathBuf)>, r: Rect) {
    // On a record: its cover, a click on which opens it.
    let on = super::record_of(studio, &a.id).cloned();
    let mut r = r;
    if let Some(rec) = &on {
        let cr = Rect::from_min_size(r.min, vec2(HEADER, HEADER));
        let cover = super::cover_of(studio, rec);
        let ctx = ui.ctx().clone();
        super::cover_in(ui, studio, &ctx, cover.as_ref(), cr, 128);
        let resp = ui.interact(cr, ui.id().with("stage-record"), Sense::click());
        if resp.on_hover_text(format!("{}\nClick to open the record", super::record_told(rec))).clicked() {
            super::show_record(studio, &rec.id);
        }
        r.min.x += HEADER + 8.0;
    }
    let place = on.as_ref().and_then(|rec| {
        let songs = &rec.record.as_ref()?.songs;
        Some(format!(
            "{} · {} of {}  ·  ",
            crate::ui::truncate(&rec.name, 22),
            songs.iter().position(|s| s.id() == Some(&a.id))? + 1,
            songs.len()
        ))
    });
    let place = place.unwrap_or_default();
    ui.scope_builder(egui::UiBuilder::new().max_rect(r).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
        if let Some((i, path)) = file {
            let rec = studio.meta.record(path);
            let orig = rec.as_ref().map(|r| super::origin_record(studio, path, r));
            let vc = rec.as_ref().and_then(|r| super::voice_convert_info(&r.settings));
            let job = orig.as_ref().and_then(|r| MusicJob::from_record(&r.settings));
            if theme::icon_button(ui, icon::ARROW_SQUARE_OUT, false, "Open the file").clicked() {
                crate::ui::open_path(path);
            }
            if theme::icon_button(ui, icon::FLOPPY_DISK, false, "Save a copy… (WAV)").clicked() {
                super::finish::save_copy(studio, path);
            }
            if studio.music.tool != MusicTool::Finish
                && theme::icon_button(ui, icon::SCISSORS, false, "Finish this version: trim, loop, fades, loudness").clicked()
            {
                studio.music.tool = MusicTool::Finish;
            }
            let stems_status = a.stems_status_for(*i);
            if studio.music.tool != MusicTool::Separate
                && theme::icon_button(
                    ui,
                    icon::ARROWS_SPLIT,
                    false,
                    "Separate into stems: vocals, drums, bass, guitar, piano, other (BS-RoFormer-SW)",
                )
                .clicked()
            {
                studio.music.separate.external = None;
                studio.music.separate.show_source = false;
                studio.music.tool = MusicTool::Separate;
            }
            if studio.music.tool != MusicTool::Voice
                && stems_status.is_some()
                && theme::icon_button(
                    ui,
                    icon::MICROPHONE,
                    false,
                    "Convert this song's singing voice with SoulX-Singer SVC",
                )
                .clicked()
            {
                super::voice::open_convert(studio);
            }
            if let Some(vc) = &vc {
                let label = format!("{}  {}", icon::MICROPHONE, crate::ui::truncate(&vc.voice_name, 18));
                let tip = format!("Voice converted to {} ({}). Click to open Voice.", vc.voice_name, vc.detail());
                if theme::pill(ui, &label, *TEXT, *LINE).on_hover_text(tip).clicked() {
                    super::voice::open_convert(studio);
                }
            }
            if let Some(st) = &stems_status {
                let (label, fg, stroke, tip) = match st {
                    artlab_core::StemsStatus::Current { count, number, .. } => (
                        format!("{}  {count} stems", icon::ARROWS_SPLIT),
                        *TEXT,
                        *LINE,
                        format!("v{number} has {count} separated stems. Click to view and play them."),
                    ),
                    artlab_core::StemsStatus::Outdated { from_number, current_number, count, .. } => (
                        format!("{}  Stems outdated", icon::WARNING),
                        *WARN,
                        theme::faded(*WARN, 0.7),
                        format!(
                            "Separated audio ({count} stems) is from v{from_number}, but v{current_number} is open now. Click to view or separate v{current_number}."
                        ),
                    ),
                };
                if theme::pill(ui, &label, fg, stroke).on_hover_text(tip).clicked() {
                    studio.music.separate.external = None;
                    studio.music.separate.show_source = false;
                    studio.music.tool = MusicTool::Separate;
                }
            }
            if job.is_some() {
                if theme::icon_button(
                    ui,
                    icon::SLIDERS_HORIZONTAL,
                    false,
                    "Use these settings in Generate: change the words or lyrics and make new versions of this song (same seed)",
                )
                .clicked()
                {
                    super::generate::to_version(studio, true);
                    studio.music.tool = MusicTool::Generate;
                }
                if theme::icon_button(
                    ui,
                    icon::SHUFFLE,
                    false,
                    "More like this: new versions of this song, the same words, new seeds (Generate)",
                )
                .clicked()
                {
                    super::generate::to_version(studio, false);
                    studio.music.tool = MusicTool::Generate;
                    super::generate::run(studio);
                }
            }
            let current = a.step(Step::Music).and_then(|r| r.current) == Some(*i);
            let hint = if current { "In use: the Gallery card plays this one" } else { "Use this version" };
            if theme::icon_button(ui, icon::STAR, current, hint).clicked() && !current {
                crate::ws::image::use_version(studio, a, Step::Music, *i);
            }
            ui.add_space(6.0);
            let (sep, _) = ui.allocate_exact_size(vec2(1.0, 20.0), Sense::hover());
            ui.painter().rect_filled(sep, 0, *LINE);
            ui.add_space(6.0);
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                name(ui, studio, a);
                if let Some(r) = &rec {
                    ui.add(egui::Label::new(theme::weak(format!("{place}{}", super::summary(&r.settings)))).truncate());
                }
            });
        } else {
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                name(ui, studio, a);
            });
        }
    });
}

/// The song's name: double-click it (or the pencil) to rename it; Enter keeps the new name, Escape the old one.
fn name(ui: &mut egui::Ui, studio: &mut Studio, a: &Asset) {
    let editing = studio.music.renaming.as_ref().is_some_and(|(id, _)| id == &a.id);
    if editing {
        let Some((_, text)) = studio.music.renaming.as_mut() else { return };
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
            studio.music.renaming = None;
        } else if enter || r.lost_focus() {
            let (asset, text) = studio.music.renaming.take().unwrap_or_default();
            super::rename(studio, &asset, &text);
        }
        return;
    }
    // Room for the pencil (and some of the summary) after a long name.
    let room = (ui.available_width() * 0.6 - 30.0).max(80.0);
    let r = ui
        .scope(|ui| {
            ui.set_max_width(room);
            ui.add(egui::Label::new(theme::bold(&a.name, 15.0)).truncate().sense(Sense::click()))
        })
        .inner
        .on_hover_text(format!("{}\nDouble-click to rename", a.name));
    let pencil = theme::icon_button(ui, icon::PENCIL_SIMPLE, false, "Rename this song");
    if r.double_clicked() || pencil.clicked() {
        studio.music.renaming = Some((a.id.clone(), a.name.clone()));
    }
}

/// The waveform: played part in the accent, playhead, click or drag to play from there; in Finish the trim's
/// handles (drag them) and the parts left out dimmed.
fn waveform(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, path: &Path, r: Rect) {
    let resp = ui.interact(r, ui.id().with("music-wave"), Sense::click_and_drag());
    let Some(w) = studio.music.waves.get(path, ctx) else {
        crate::ws::image::hint(ui, r, "Reading the music …");
        return;
    };
    let Some(w) = w else {
        crate::ws::image::hint(ui, r, "This file can't be read.");
        return;
    };
    let length = w.seconds.max(0.001);
    let state = studio.music.player.state();
    let here = state.file.as_deref() == Some(path);
    let pos = if here { state.pos } else { 0.0 };
    let x_of = |t: f64| r.min.x + (t / length).clamp(0.0, 1.0) as f32 * r.width();
    let t_of = |x: f32| ((x - r.min.x) / r.width()).clamp(0.0, 1.0) as f64 * length;
    // Seconds grid.
    let step = [1.0, 5.0, 10.0, 15.0, 30.0, 60.0].into_iter().find(|s| length / s <= 12.0).unwrap_or(120.0);
    let mut t = step;
    while t < length {
        let x = x_of(t);
        ui.painter().line_segment([pos2(x, r.min.y), pos2(x, r.max.y)], Stroke::new(1.0, theme::faded(*LINE, 0.5)));
        ui.painter().text(pos2(x + 3.0, r.max.y - 2.0), Align2::LEFT_BOTTOM, clock(t), egui::FontId::proportional(10.0), *TEXT3);
        t += step;
    }
    let played = here.then_some((pos / length) as f32);
    wave::draw(ui.painter(), r.shrink2(vec2(0.0, 14.0)), &w.peaks, played, *ACCENT, theme::faded(*TEXT2, 0.7));

    let finishing = studio.music.tool == MusicTool::Finish;
    let mut on_handle = false;
    if finishing {
        studio.music.finish.aim(path, w.seconds);
        let f = &mut studio.music.finish;
        let (xs, xe) = (x_of(f.start), x_of(f.end));
        ui.painter().rect_filled(Rect::from_min_max(r.min, pos2(xs, r.max.y)), 0, *theme::CUT);
        ui.painter().rect_filled(Rect::from_min_max(pos2(xe, r.min.y), r.max), 0, *theme::CUT);
        for (i, x) in [(0, xs), (1, xe)] {
            let hr = Rect::from_center_size(pos2(x, r.center().y), vec2(14.0, r.height()));
            let h = ui.interact(hr, ui.id().with(("trim-handle", i)), Sense::drag());
            let hot = h.hovered() || h.dragged();
            on_handle |= hot;
            let colour = if hot { *ACCENT } else { *TEXT2 };
            ui.painter().line_segment([pos2(x, r.min.y), pos2(x, r.max.y)], Stroke::new(2.0, colour));
            let grip = Rect::from_center_size(pos2(x, r.min.y + 10.0), vec2(10.0, 18.0));
            ui.painter().rect_filled(grip, 3, colour);
            if h.dragged()
                && let Some(p) = h.interact_pointer_pos()
            {
                let t = (t_of(p.x) * 100.0).round() / 100.0;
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
        if f.looped {
            // The crossfade: the tail that fades into the head.
            let xf = x_of((f.end - f.xfade).max(f.start));
            ui.painter().rect_filled(Rect::from_min_max(pos2(xf, r.min.y), pos2(xe, r.max.y)), 0, theme::faded(*ACCENT, 0.12));
        }
    }
    // Playhead.
    if here {
        let x = x_of(pos);
        ui.painter().line_segment([pos2(x, r.min.y), pos2(x, r.max.y)], Stroke::new(1.5, *TEXT));
    }
    if resp.hovered()
        && !on_handle
        && let Some(p) = resp.hover_pos()
    {
        ui.painter().line_segment([pos2(p.x, r.min.y), pos2(p.x, r.max.y)], Stroke::new(1.0, *TEXT3));
        ui.painter().text(pos2(p.x + 4.0, r.min.y + 2.0), Align2::LEFT_TOP, clock(t_of(p.x)), egui::FontId::proportional(11.0), *TEXT2);
    }
    if !on_handle
        && (resp.clicked() || resp.dragged())
        && let Some(p) = resp.interact_pointer_pos()
    {
        studio.music.player.seek(path, t_of(p.x));
    }
}

/// Play / pause, back to the start, the time, loop and volume.
fn transport(ui: &mut egui::Ui, studio: &mut Studio, path: &Path, r: Rect) {
    let state = studio.music.player.state();
    let here = state.file.as_deref() == Some(path);
    let playing = here && state.playing;
    ui.scope_builder(egui::UiBuilder::new().max_rect(r).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        let (pr, resp) = ui.allocate_exact_size(vec2(40.0, 40.0), Sense::click());
        let fill = if resp.hovered() { theme::EMBER_HI } else { theme::EMBER };
        ui.painter().circle_filled(pr.center(), 19.0, fill);
        let glyph = if playing { icon::PAUSE } else { icon::PLAY };
        ui.painter().text(pr.center(), Align2::CENTER_CENTER, glyph, egui::FontId::proportional(19.0), theme::ON_EMBER);
        if resp.on_hover_text(if playing { "Pause (Space)" } else { "Play (Space)" }).clicked() {
            studio.music.player.toggle(path);
        }
        ui.add_space(4.0);
        if theme::icon_button(ui, icon::SKIP_BACK, false, "Back to the start").clicked() {
            studio.music.player.seek(path, 0.0);
        }
        // Playing a record through: on to its next song.
        let next = studio.music.records.playing.clone().filter(|_| here).and_then(|id| {
            let rec = studio.assets.iter().find(|a| a.id == id).cloned()?;
            let rows = super::records::rows(studio, &rec);
            super::records::beside(&rows, path, true, studio.music.records.again).map(|r| (id, r))
        });
        if let Some((rec, row)) = next
            && theme::icon_button(ui, icon::SKIP_FORWARD, false, &format!("The record's next song: {}", row.name)).clicked()
            && let (Some(id), Some(file)) = (row.id, row.file)
        {
            super::records::play(studio, &rec, &id, &file, 0.0);
        }
        ui.add_space(8.0);
        let length =
            if here && state.length > 0.0 { state.length } else { studio.music.waves.ready(path, ui.ctx()).map_or(0.0, |w| w.seconds) };
        let pos = if here { state.pos } else { 0.0 };
        ui.label(egui::RichText::new(format!("{} / {}", clock(pos), clock(length))).font(theme::medium(13.5)).color(*TEXT));
        if let Some(e) = state.error.as_ref().filter(|_| here) {
            ui.label(egui::RichText::new(e).size(11.5).color(*theme::WARN));
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let mut v = studio.music.volume;
            if theme::slider(ui, &mut v, 0.0..=1.0, 110.0).changed() {
                studio.music.volume = v;
                studio.music.player.set_volume(v);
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
            let mut on = studio.music.looping;
            if theme::icon_button(ui, icon::REPEAT, on, "Play it again and again (to hear a loop's seam)").clicked() {
                on = !on;
                studio.music.looping = on;
                studio.music.player.set_loop(on);
                if on {
                    studio.music.records.playing = None;
                    studio.music.player.set_next(None);
                }
            }
        });
    });
}

/// The description and lyrics the version was made from, plus voice-conversion details when applicable.
fn words(ui: &mut egui::Ui, studio: &mut Studio, path: &Path, r: Rect) {
    if r.height() < 30.0 {
        return;
    }
    let Some(rec) = studio.meta.record(path) else { return };
    let vc = super::voice_convert_info(&rec.settings);
    let orig = super::origin_record(studio, path, &rec);
    let s = &orig.settings;
    ui.scope_builder(egui::UiBuilder::new().max_rect(r), |ui| {
        egui::ScrollArea::vertical().id_salt("music-words").auto_shrink([false, false]).show(ui, |ui| {
            ui.set_width(ui.available_width());
            if let Some(vc) = &vc {
                egui::Frame::new()
                    .fill(*CARD)
                    .corner_radius(8)
                    .stroke(Stroke::new(1.0, *LINE))
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            ui.label(egui::RichText::new(icon::MICROPHONE).size(13.0).color(*TEXT2));
                            let kind = if vc.mixed { "Voice converted" } else { "Vocals converted" };
                            ui.label(egui::RichText::new(kind).font(theme::semibold(12.5)).color(*TEXT));
                            ui.label(egui::RichText::new("→").size(12.0).color(*TEXT3));
                            ui.label(egui::RichText::new(&vc.voice_name).font(theme::semibold(12.5)).color(*TEXT));
                            ui.label(theme::weak(format!("· {}", vc.detail())));
                        });
                    });
                ui.add_space(10.0);
            }
            let part = |k: &str| s[k].as_str().map(str::trim).filter(|w| !w.is_empty());
            if let (Some(style), Some(own)) = (part("style"), part("song_words")) {
                // Made for a record: what is the artist's, what is the song's, and what became of them.
                let mut one = |title: &str, text: &str| {
                    ui.label(egui::RichText::new(title).size(11.5).color(*TEXT3));
                    ui.add(egui::Label::new(egui::RichText::new(text).size(13.0).color(*TEXT)).wrap());
                    ui.add_space(8.0);
                };
                one("Artist style", style);
                one("This song", own);
                if s["joined"].as_str() == Some("blended")
                    && let Some(w) = part("words")
                {
                    one("What ACE Music read (blended)", w);
                }
            } else if let Some(w) = part("words") {
                ui.label(egui::RichText::new("Description").size(11.5).color(*TEXT3));
                ui.add(egui::Label::new(egui::RichText::new(w).size(13.0).color(*TEXT)).wrap());
                ui.add_space(8.0);
            }
            match s["lyrics"].as_str().filter(|l| !l.trim().is_empty()) {
                Some(l) => {
                    let lang = s["language"].as_str().filter(|l| *l != "auto").map(artlab_engines::audiocpp::language_name);
                    let title = lang.map_or("Lyrics".to_string(), |l| format!("Lyrics · {l}"));
                    ui.label(egui::RichText::new(title).size(11.5).color(*TEXT3));
                    ui.add(egui::Label::new(egui::RichText::new(l).size(12.5).color(*TEXT2)).wrap());
                }
                None => {
                    let is_instrumental = vc.is_none()
                        && match s["instrumental"].as_bool() {
                            Some(b) => b,
                            None => matches!(s["tool"].as_str(), None | Some("generate" | "finish")),
                        };
                    if is_instrumental {
                        ui.label(egui::RichText::new("Instrumental").size(11.5).color(*TEXT3));
                    }
                }
            }
        });
    });
}

/// The run's phase and bar over the waveform (or in its place while there is nothing to play yet).
fn progress(ui: &mut egui::Ui, r: Rect, t: &TaskView, over: bool) {
    let p = t.progress.clone();
    let f = p.as_ref().and_then(|p| p.fraction).unwrap_or(0.0);
    let text = match (&p, t.state == TaskState::Queued) {
        (_, true) => if over { "More music waiting for the GPU" } else { "Waiting for the GPU …" }.to_string(),
        (Some(p), _) => {
            let eta = p.eta_secs.map(|s| format!(" · {} left", crate::ui::about(s as f64))).unwrap_or_default();
            format!("{} · {:.0}%{eta}", p.phase, f * 100.0)
        }
        (None, _) => "Starting ACE Music …".into(),
    };
    let w = (r.width() * 0.5).clamp(220.0, 420.0);
    let box_ = if over {
        Rect::from_min_size(r.min + vec2(10.0, 10.0), vec2(w, 46.0))
    } else {
        Rect::from_center_size(r.center() + vec2(0.0, 40.0), vec2(w, 52.0))
    };
    ui.painter().rect_filled(box_, 10, theme::shade(215));
    ui.painter().text(box_.center() - vec2(0.0, 8.0), Align2::CENTER_CENTER, text, theme::medium(12.5), theme::OVER);
    let bar = Rect::from_center_size(box_.center() + vec2(0.0, 11.0), vec2(w - 32.0, 4.0));
    ui.painter().rect_filled(bar, 2, theme::OVER_LINE);
    let mut done = bar;
    done.set_width(bar.width() * f);
    ui.painter().rect_filled(done, 2, theme::EMBER);
    ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
}

/// Every version of the piece as a small waveform; a dashed tile while another one is being made.
pub(super) fn versions_strip(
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
        a.step(Step::Music).map(|s| s.versions.iter().enumerate().map(|(i, v)| (i, lib.abs(a, v))).collect()).unwrap_or_default();
    let current = a.step(Step::Music).and_then(|s| s.current);
    let song_stems = a.stems_status();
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
    let playing = studio.music.player.state();
    ui.scope_builder(egui::UiBuilder::new().max_rect(row).layout(egui::Layout::left_to_right(egui::Align::Min)), |ui| {
        egui::ScrollArea::horizontal()
            .id_salt("music-tries")
            .auto_shrink([false, false])
            .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if let Some(t) = task {
                        let (tr, _) = ui.allocate_exact_size(vec2(150.0, h), Sense::hover());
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
                        let (tr, resp) = ui.allocate_exact_size(vec2(150.0, h), Sense::click());
                        let sel = on == Some(*i);
                        ui.painter().rect_filled(tr, 8, if sel { *CARD_HI } else { *CARD });
                        if sel || resp.hovered() {
                            ui.painter().rect_stroke(tr, 8, Stroke::new(1.0, if sel { *ACCENT } else { *LINE }), egui::StrokeKind::Inside);
                        }
                        let wr = Rect::from_min_max(tr.min + vec2(8.0, 22.0), tr.max - vec2(8.0, 8.0));
                        if let Some(w) = studio.music.waves.ready(path, ctx) {
                            let played = (playing.file.as_deref() == Some(path.as_path()) && w.seconds > 0.0)
                                .then(|| (playing.pos / w.seconds) as f32);
                            wave::draw(ui.painter(), wr, &w.peaks, played, *ACCENT, theme::faded(*TEXT2, 0.7));
                            ui.painter().text(
                                tr.right_top() + vec2(-8.0, 6.0),
                                Align2::RIGHT_TOP,
                                clock(w.seconds),
                                egui::FontId::proportional(11.0),
                                *TEXT3,
                            );
                        }
                        let num = a.step(Step::Music).map_or(i + 1, |s| s.number(*i));
                        let is_cur = current == Some(*i);
                        let vcol = if sel { *TEXT } else { *TEXT2 };
                        let vgalley = ui.painter().layout_no_wrap(format!("v{num}"), theme::medium(12.0), vcol);
                        let vpos = tr.left_top() + vec2(8.0, 6.0);
                        let mut mark_x = vpos.x + vgalley.size().x + 5.0;
                        ui.painter().galley(vpos, vgalley, vcol);

                        if is_cur {
                            ui.painter().text(
                                pos2(mark_x, vpos.y),
                                Align2::LEFT_TOP,
                                icon::STAR,
                                egui::FontId::proportional(11.5),
                                *ACCENT,
                            );
                            mark_x += 14.0;
                        }

                        let vc = studio.meta.record(path).and_then(|r| super::voice_convert_info(&r.settings));
                        if vc.is_some() {
                            ui.painter().text(
                                pos2(mark_x, vpos.y),
                                Align2::LEFT_TOP,
                                icon::MICROPHONE,
                                egui::FontId::proportional(11.5),
                                *TEXT2,
                            );
                            mark_x += 14.0;
                        }
                        let vs = a.version_stems(*i);
                        let outdated_here = is_cur && song_stems.as_ref().is_some_and(|s| s.is_outdated());
                        if vs.is_some() {
                            ui.painter().text(
                                pos2(mark_x, vpos.y),
                                Align2::LEFT_TOP,
                                icon::ARROWS_SPLIT,
                                egui::FontId::proportional(11.5),
                                *TEXT2,
                            );
                        } else if outdated_here {
                            ui.painter().text(
                                pos2(mark_x, vpos.y),
                                Align2::LEFT_TOP,
                                icon::WARNING,
                                egui::FontId::proportional(11.5),
                                *WARN,
                            );
                        }
                        if resp.clicked() {
                            super::show_music(studio, &a.id, Some(*i));
                        }
                        if resp.double_clicked() {
                            studio.music.player.load(path, true, 0.0);
                        }
                        let mut tip = String::from("Click to show it, double-click to play it; right-click for more");
                        if let Some(vc) = &vc {
                            tip.push_str(&format!("\nVoice converted: {} ({})", vc.voice_name, vc.detail()));
                        }
                        if let Some(vs) = vs {
                            tip.push_str(&format!("\nSeparated audio: {} stems", vs.stems.len()));
                        } else if outdated_here && let Some(artlab_core::StemsStatus::Outdated { from_number, .. }) = &song_stems {
                            tip.push_str(&format!("\nSeparated audio is outdated (from v{from_number})"));
                        }
                        let resp = resp.on_hover_text(tip);
                        super::version_menu(studio, a, *i, path, &resp);
                    }
                });
            });
    });
}
