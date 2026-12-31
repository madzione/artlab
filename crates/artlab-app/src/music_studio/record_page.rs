//! The open record in the middle of Music › Records (docs/music-studio.md#records): its cover and title, its songs (drag the dots to
//! reorder, double-click to play), new songs, and a player that goes through the record.

use artlab_core::plan::{Step, Want};
use artlab_core::records::RecordInfo;
use artlab_core::{Asset, AssetId};
use artlab_pipeline::music::clock;
use bevy_egui::egui;
use egui::{Align2, FontId, Rect, RichText, Sense, Stroke, pos2, vec2};

use super::records::{self, Page, Row, beside, cover_in, cover_of, line, open, rows};
use super::track_list::{make_planned, plan_editor, planned, two_lines};
use super::{MusicTool, wave};
use crate::state::{Studio, TaskState};
use crate::theme::{self, ACCENT, CARD, CARD_HI, LINE, PANEL, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::ui::truncate;

pub(super) const ROW: f32 = 62.0;
const GAP: f32 = 6.0;
const PLAYER: f32 = 92.0;

pub(super) fn show(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, rect: Rect) {
    let Some(a) = open(studio) else {
        let any = records::all(studio).next().is_some();
        let text = if any {
            "A new record: give it a title on the left. The others are in the menu above it and in the Gallery."
        } else {
            "A record groups songs under one artist style, with a cover. Give your first one a title on the left."
        };
        return crate::ws::image::hint(ui, rect, text);
    };
    match studio.music.records.page {
        Page::Cover => return super::cover::page(ui, studio, ctx, rect),
        Page::TrackList => return super::track_list::page(ui, studio, ctx, rect),
        Page::Songs => {}
    }
    let area = rect.shrink2(vec2(20.0, 16.0));
    let rows = rows(studio, &a);
    let info = a.record.clone().unwrap_or_default();
    header(ui, studio, ctx, &a, &info, &rows, Rect::from_min_size(area.min, vec2(area.width(), 184.0)));
    let has = rows.iter().any(|r| r.file.is_some());
    let bottom = if has { area.max.y - PLAYER - 12.0 } else { area.max.y };
    let list = Rect::from_min_max(pos2(area.min.x, area.min.y + 204.0), pos2(area.max.x, bottom));
    ui.scope_builder(egui::UiBuilder::new().max_rect(list), |ui| {
        egui::ScrollArea::vertical().id_salt(("record-songs", &a.id)).auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = GAP;
            for r in rows.iter() {
                song_line(ui, studio, ctx, &a, r, true);
            }
            add_bar(ui, studio, ctx, &a, &info);
        });
    });
    if has {
        player(ui, studio, ctx, &a, &rows, Rect::from_min_max(pos2(area.min.x, area.max.y - PLAYER), area.max));
    }
}

/// The song that plays, or is ready to, on this record.
fn current<'a>(studio: &Studio, rows: &'a [Row]) -> Option<&'a Row> {
    let file = studio.music.player.state().file;
    let shown = studio.music.shown.as_ref().map(|(id, _)| id.as_str());
    let with = || rows.iter().filter(|r| r.file.is_some());
    with().find(|r| r.file == file).or_else(|| with().find(|r| r.id.as_deref() == shown)).or_else(|| with().next())
}

/// Play a song of the record, or pause it when it plays.
pub(super) fn toggle(studio: &mut Studio, record: &str, r: &Row) {
    let (Some(id), Some(file)) = (&r.id, &r.file) else { return };
    let on = studio.music.records.playing.as_deref() == Some(record);
    if studio.music.player.has(file) && on {
        studio.music.player.toggle(file);
    } else {
        let at = if studio.music.player.has(file) { studio.music.player.state().pos } else { 0.0 };
        records::play(studio, record, id, file, at);
    }
}

/// Space: the song in the bar.
pub(super) fn space(studio: &mut Studio) {
    let Some(a) = open(studio) else { return };
    let rows = rows(studio, &a);
    if let Some(r) = current(studio, &rows).cloned() {
        toggle(studio, &a.id, &r);
    }
}

fn header(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, a: &Asset, info: &RecordInfo, rows: &[Row], r: Rect) {
    let cr = Rect::from_min_size(r.min, vec2(184.0, 184.0));
    let resp = ui.interact(cr, ui.id().with("record-cover"), Sense::click()).on_hover_text("Make covers, or pick another try");
    let cover = cover_of(studio, a);
    cover_in(ui, studio, ctx, cover.as_ref(), cr, 512);
    if resp.clicked() {
        studio.music.records.page = Page::Cover;
    }
    let text = Rect::from_min_max(pos2(cr.max.x + 22.0, r.min.y + 24.0), r.max);
    ui.scope_builder(egui::UiBuilder::new().max_rect(text), |ui| {
        ui.spacing_mut().item_spacing.y = 5.0;
        ui.label(RichText::new(info.kind.label().to_uppercase()).font(theme::medium(11.0)).color(*TEXT3).extra_letter_spacing(0.6));
        ui.add(egui::Label::new(theme::bold(&a.name, 32.0)).truncate()).on_hover_text(&a.name);
        if !info.artist.is_empty() {
            ui.add(egui::Label::new(RichText::new(&info.artist).size(15.0).color(*TEXT2)).truncate());
        }
        ui.label(theme::dim(counts(studio, info, rows)));
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let now = current(studio, rows).cloned();
            let playing = now.as_ref().and_then(|r| r.file.as_ref()).is_some_and(|f| {
                let s = studio.music.player.state();
                s.playing && s.file.as_ref() == Some(f)
            });
            if play_button(ui, 40.0, playing, now.is_some()).on_hover_text("Play the record (Space)").clicked()
                && let Some(r) = now
            {
                toggle(studio, &a.id, &r);
            }
            ui.add_space(6.0);
            let ok = rows.iter().any(|r| r.file.is_some());
            if theme::icon_button(ui, icon::FLOPPY_DISK, false, "Save the record…").clicked() && ok {
                records::keep(studio);
                super::save_record::open(studio, &a.id);
            }
            let more = theme::icon_button(ui, icon::DOTS_THREE, false, "More");
            egui::Popup::menu(&more).show(|ui| {
                ui.set_min_width(210.0);
                if ui.button(format!("{}  Open folder", icon::FOLDER_OPEN)).clicked() {
                    crate::ui::open_path(&studio.runner.library().dir(&a.id));
                }
                if ui.button(format!("{}  Move the record to the trash…", icon::TRASH)).clicked() {
                    crate::ui::ask_delete(studio, a, None);
                }
            });
        });
    });
}

/// "5 songs · 9:05, one still being made".
fn counts(studio: &Studio, info: &RecordInfo, rows: &[Row]) -> String {
    let n = rows.len();
    let mut s = format!("{n} song{}", if n == 1 { "" } else { "s" });
    let secs: f64 = rows.iter().map(|r| r.seconds).sum();
    if secs > 0.0 {
        s.push_str(&format!(" · {}", clock(secs)));
    }
    let making = rows.iter().filter(|r| r.id.as_ref().is_some_and(|id| studio.active_task(id).is_some())).count();
    let planned = rows.iter().filter(|r| r.file.is_none()).count().saturating_sub(making);
    if making > 0 {
        s.push_str(&format!(", {making} being made"));
    }
    if planned > 0 {
        s.push_str(&format!(", {planned} without music yet"));
    }
    if info.songs.len() > n {
        s.push_str(&format!(" · {} not shown (hidden or gone)", info.songs.len() - n));
    }
    s
}

fn play_button(ui: &mut egui::Ui, size: f32, playing: bool, on: bool) -> egui::Response {
    let (r, resp) = ui.allocate_exact_size(vec2(size, size), if on { Sense::click() } else { Sense::hover() });
    let fill = match (on, resp.hovered()) {
        (false, _) => *theme::ACCENT_DIM,
        (_, true) => theme::EMBER_HI,
        _ => theme::EMBER,
    };
    ui.painter().circle_filled(r.center(), size / 2.0 - 1.0, fill);
    let glyph = if playing { icon::PAUSE } else { icon::PLAY };
    ui.painter().text(r.center(), Align2::CENTER_CENTER, glyph, FontId::proportional(size * 0.47), theme::ON_EMBER);
    resp
}

/// What a click in a song's menu asks for.
enum Do {
    Open,
    Separate,
    Voice,
    Use,
    Again,
    Make,
    Rename,
    Move(i32),
    Off,
    Stop(artlab_pipeline::TaskId),
}

/// One song: its number (or, under the pointer, a play button), name and own words, waveform, version and length. On the
/// record's own page (`live`) it can also be moved, taken off and made.
pub(super) fn song_line(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, a: &Asset, row: &Row, live: bool) {
    let i = row.place - 1;
    let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), ROW), Sense::click());
    let state = studio.music.player.state();
    let here = row.file.is_some() && state.file == row.file;
    let inside = ui.rect_contains_pointer(r);
    ui.painter().rect_filled(r, 10, if here || inside { *CARD_HI } else { *CARD });

    // The dots: drag them to put the song elsewhere.
    if live {
        let grip = Rect::from_min_size(r.min, vec2(30.0, ROW));
        let g = ui.interact(grip, ui.id().with(("record-grip", &a.id, i)), Sense::drag());
        let hot = g.hovered() || g.dragged();
        let colour = if hot { *TEXT2 } else { *TEXT3 };
        ui.painter().text(
            grip.center() + vec2(2.0, 0.0),
            Align2::CENTER_CENTER,
            icon::DOTS_SIX_VERTICAL,
            FontId::proportional(17.0),
            colour,
        );
        if hot {
            ui.ctx().set_cursor_icon(if g.dragged() { egui::CursorIcon::Grabbing } else { egui::CursorIcon::Grab });
        }
        if let Some(p) = g.interact_pointer_pos().filter(|_| g.dragged() || g.drag_stopped()) {
            let n = a.record.as_ref().map_or(1, |r| r.songs.len());
            // How many rows away from its own middle the pointer is.
            let by = ((p.y - r.center().y) / (ROW + GAP)).round() as i64;
            let to = (i as i64 + by).clamp(0, n as i64 - 1) as usize;
            if g.dragged() {
                let edge = if to > i {
                    r.center().y + (to - i) as f32 * (ROW + GAP) + (ROW + GAP) / 2.0
                } else {
                    r.center().y - (i - to) as f32 * (ROW + GAP) - (ROW + GAP) / 2.0
                };
                let layer = egui::LayerId::new(egui::Order::Foreground, ui.id().with("record-drop"));
                let p = ui.ctx().layer_painter(layer).with_clip_rect(ui.clip_rect());
                p.hline(r.x_range(), edge, Stroke::new(2.5, if to == i { *TEXT3 } else { *ACCENT }));
                p.rect_stroke(r, 10, Stroke::new(1.0, *ACCENT), egui::StrokeKind::Inside);
            } else if to != i {
                records::change(studio, &a.id, |r| r.move_song(i, to));
            }
        }
    }

    let task = row.id.as_ref().and_then(|id| studio.step_task(id, Step::Music));
    let num = Rect::from_center_size(pos2(r.min.x + 45.0, r.center().y), vec2(30.0, ROW));
    let playing = here && state.playing;
    let pr =
        ui.interact(num, ui.id().with(("record-play", &a.id, i, live)), if row.file.is_some() { Sense::click() } else { Sense::hover() });
    let (glyph, size, colour) = match (row.file.is_some() && inside, playing) {
        (true, true) => (icon::PAUSE.to_string(), 17.0, *ACCENT),
        (true, false) => (icon::PLAY.to_string(), 17.0, *TEXT),
        (_, true) => (icon::SPEAKER_HIGH.to_string(), 16.0, *ACCENT),
        _ => (row.place.to_string(), 13.0, *TEXT3),
    };
    ui.painter().text(num.center(), Align2::CENTER_CENTER, glyph, FontId::proportional(size), colour);
    if pr.clicked() || (resp.double_clicked() && row.file.is_some()) {
        toggle(studio, &a.id, row);
    }

    // Right to left: the menu, the length, the version, the waveform (or how far the song is).
    let menu_r = Rect::from_center_size(pos2(r.max.x - 24.0, r.center().y), vec2(32.0, 32.0));
    let mut todo = None;
    let small = r.width() < 620.0;
    let wave_r =
        Rect::from_min_max(pos2(r.max.x - if small { 200.0 } else { 278.0 }, r.min.y + 17.0), pos2(r.max.x - 128.0, r.max.y - 17.0));
    if let Some((_, t)) = &task {
        let p = t.progress.as_ref();
        let f = p.and_then(|p| p.fraction).unwrap_or(0.0);
        let text = match (t.state == TaskState::Queued, p) {
            (true, _) => "Waiting for the GPU".to_string(),
            (_, Some(p)) => {
                let eta = p.eta_secs.map(|s| format!(" · {} left", crate::ui::about(s as f64))).unwrap_or_default();
                format!("{} · {:.0}%{eta}", truncate(&p.phase, 22), f * 100.0)
            }
            _ => "Starting …".into(),
        };
        let left = Rect::from_min_max(wave_r.min, pos2(r.max.x - 52.0, wave_r.max.y));
        ui.painter().text(pos2(left.min.x, r.center().y - 9.0), Align2::LEFT_CENTER, text, FontId::proportional(11.5), *TEXT2);
        let rail = Rect::from_min_size(pos2(left.min.x, r.center().y + 6.0), vec2(left.width(), 4.0));
        ui.painter().rect_filled(rail, 2, *LINE);
        ui.painter().rect_filled(Rect::from_min_size(rail.min, vec2(rail.width() * f.clamp(0.0, 1.0), 4.0)), 2, theme::EMBER);
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
    } else if let (Some(file), Some(id)) = (&row.file, &row.id) {
        if let Some(w) = studio.music.waves.ready(file, ctx) {
            let played = (here && w.seconds > 0.0).then(|| (state.pos / w.seconds) as f32);
            wave::draw(ui.painter(), wave_r, &w.peaks, played, *ACCENT, theme::faded(*TEXT2, 0.7));
            let seek = ui.interact(wave_r, ui.id().with(("record-seek", &a.id, i, live)), Sense::click());
            if seek.clicked()
                && let Some(p) = seek.interact_pointer_pos()
            {
                let at = ((p.x - wave_r.min.x) / wave_r.width()).clamp(0.0, 1.0) as f64 * w.seconds;
                records::play(studio, &a.id, id, file, at);
            }
        }
        if let Some(v) = row.version {
            ui.painter().text(
                pos2(r.max.x - 116.0, r.center().y),
                Align2::LEFT_CENTER,
                format!("v{v}"),
                FontId::proportional(12.0),
                *TEXT3,
            );
        }
        ui.painter().text(pos2(r.max.x - 48.0, r.center().y), Align2::RIGHT_CENTER, clock(row.seconds), theme::medium(13.0), *TEXT);
    } else {
        // Planned, or its run was stopped: make it from here.
        let at = Rect::from_min_max(pos2(r.max.x - 132.0, r.min.y), pos2(r.max.x - 44.0, r.max.y));
        let mut side = theme::child(ui, at, egui::Layout::right_to_left(egui::Align::Center));
        if live && theme::button(&mut side, icon::SPARKLE, "Make", super::generate::ready(studio)).clicked() {
            todo = Some(Do::Make);
        }
        let what = if row.id.is_some() { "Stopped" } else { "Planned" };
        ui.painter().text(pos2(at.min.x - 4.0, r.center().y), Align2::RIGHT_CENTER, what, FontId::proportional(12.0), *TEXT3);
    }

    // Name and own words, with tags for an older style and separated audio status.
    let words = Rect::from_min_max(pos2(r.min.x + 66.0, r.min.y), pos2(wave_r.min.x - 18.0, r.max.y));
    let name = two_lines(ui, words, &row.name, &row.own, *TEXT);
    let mut tag_x = name.max.x + 8.0;
    if row.older && task.is_none() {
        let g = ui.painter().layout_no_wrap("older style".into(), FontId::proportional(11.0), *WARN);
        let t = Rect::from_min_size(pos2(tag_x, name.center().y - 9.0), vec2(g.size().x + 14.0, 18.0));
        if t.max.x < words.max.x {
            ui.painter().rect_stroke(t, 9, Stroke::new(1.0, theme::faded(*WARN, 0.6)), egui::StrokeKind::Inside);
            ui.painter().galley(t.center() - g.size() / 2.0, g, *WARN);
            ui.interact(t, ui.id().with(("older", &a.id, i, live)), Sense::hover())
                .on_hover_text("Made before the artist style was changed. Make it again from its menu.");
            tag_x = t.max.x + 6.0;
        }
    }
    if let Some(st) = &row.stems
        && task.is_none()
    {
        let (label, colour, stroke, tip) = match st {
            artlab_core::StemsStatus::Current { count, number, .. } => (
                format!("{} {count}", icon::ARROWS_SPLIT),
                *TEXT2,
                *LINE,
                format!("v{number} has {count} separated stems. Click to open Separate."),
            ),
            artlab_core::StemsStatus::Outdated { from_number, current_number, count, .. } => (
                "stems outdated".into(),
                *WARN,
                theme::faded(*WARN, 0.6),
                format!(
                    "Separated audio ({count} stems) is from v{from_number}, but v{current_number} is current now. Click to open Separate."
                ),
            ),
        };
        let g = ui.painter().layout_no_wrap(label, FontId::proportional(11.0), colour);
        let t = Rect::from_min_size(pos2(tag_x, name.center().y - 9.0), vec2(g.size().x + 14.0, 18.0));
        if t.max.x < words.max.x {
            ui.painter().rect_stroke(t, 9, Stroke::new(1.0, stroke), egui::StrokeKind::Inside);
            ui.painter().galley(t.center() - g.size() / 2.0, g, colour);
            let sr = ui.interact(t, ui.id().with(("row-stems", &a.id, i, live)), Sense::click()).on_hover_text(tip);
            if live && sr.clicked() {
                todo = Some(Do::Separate);
            }
            tag_x = t.max.x + 6.0;
        }
    }
    if let Some(voice) = &row.voice
        && task.is_none()
    {
        let label = format!("{} {}", icon::MICROPHONE, truncate(voice, 16));
        let g = ui.painter().layout_no_wrap(label, FontId::proportional(11.0), *TEXT2);
        let t = Rect::from_min_size(pos2(tag_x, name.center().y - 9.0), vec2(g.size().x + 14.0, 18.0));
        if t.max.x < words.max.x {
            ui.painter().rect_stroke(t, 9, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
            ui.painter().galley(t.center() - g.size() / 2.0, g, *TEXT2);
            let vr = ui
                .interact(t, ui.id().with(("row-voice", &a.id, i, live)), Sense::click())
                .on_hover_text(format!("Voice converted to {voice}. Click to open Voice."));
            if live && vr.clicked() {
                todo = Some(Do::Voice);
            }
        }
    }

    if live {
        let mut side = theme::child(ui, menu_r, egui::Layout::default());
        let b = theme::icon_button(&mut side, icon::DOTS_THREE, false, "More");
        egui::Popup::menu(&b).show(|ui| menu(ui, studio, a, row, task.as_ref().map(|t| t.0), &mut todo));
        resp.context_menu(|ui| menu(ui, studio, a, row, task.as_ref().map(|t| t.0), &mut todo));
        planned_editor(ui, studio, a, row, r);
    }
    if let Some(d) = todo {
        act(studio, a, row, d);
    }
}

fn menu(ui: &mut egui::Ui, studio: &Studio, a: &Asset, row: &Row, task: Option<artlab_pipeline::TaskId>, todo: &mut Option<Do>) {
    ui.set_min_width(250.0);
    let n = a.record.as_ref().map_or(0, |r| r.songs.len());
    let mut item = |ui: &mut egui::Ui, on: bool, glyph: &str, text: &str, hint: &str, d: Do| {
        let r = ui.add_enabled(on, egui::Button::new(format!("{glyph}  {text}")));
        let r = if hint.is_empty() { r } else { r.on_hover_text(hint) };
        if r.clicked() {
            *todo = Some(d);
            ui.close();
        }
    };
    if row.file.is_some() {
        item(ui, true, icon::WAVEFORM, "Open the song", "Its player, words and versions", Do::Open);
        let sep_label = match &row.stems {
            Some(artlab_core::StemsStatus::Outdated { .. }) => "Re-separate stems (outdated)",
            Some(artlab_core::StemsStatus::Current { .. }) => "View separated stems",
            None => "Separate into stems",
        };
        item(ui, true, icon::ARROWS_SPLIT, sep_label, "Split or play separated stems", Do::Separate);
        if row.stems.is_some() {
            item(ui, true, icon::MICROPHONE, "Convert voice", "Convert this song's singing voice (SoulX-Singer SVC)", Do::Voice);
        }
        let hint = "Generate, with this song's words, lyrics and settings: change them and make new versions";
        item(ui, true, icon::SLIDERS_HORIZONTAL, "Change it in Generate", hint, Do::Use);
        let hint = "A new version with the record's artist style as it is now, the same own words and lyrics, and a new seed";
        item(ui, task.is_none(), icon::ARROWS_CLOCKWISE, "Make again with the artist style", hint, Do::Again);
    } else if task.is_none() {
        item(ui, super::generate::ready(studio), icon::SPARKLE, "Make this song", "", Do::Make);
    }
    if let Some(t) = task {
        item(ui, true, icon::X, "Stop making it", "", Do::Stop(t));
    }
    let label = if row.id.is_some() { "Rename…" } else { "Change its name and wording…" };
    item(ui, true, icon::PENCIL_SIMPLE, label, "", Do::Rename);
    ui.separator();
    item(ui, row.place > 1, icon::ARROW_UP, "Move up", "", Do::Move(-1));
    item(ui, row.place < n, icon::ARROW_DOWN, "Move down", "", Do::Move(1));
    ui.separator();
    let hint = if row.id.is_some() { "The song stays in the Gallery" } else { "" };
    item(ui, true, icon::MINUS_CIRCLE, "Take it off the record", hint, Do::Off);
}

fn act(studio: &mut Studio, a: &Asset, row: &Row, d: Do) {
    let i = row.place - 1;
    match (d, &row.id) {
        (Do::Open, Some(id)) => {
            super::show_music(studio, id, None);
            studio.music.tool = MusicTool::Generate;
        }
        (Do::Separate, Some(id)) => {
            super::show_music(studio, id, None);
            studio.music.separate.external = None;
            studio.music.separate.show_source = false;
            studio.music.tool = MusicTool::Separate;
        }
        (Do::Voice, Some(id)) => {
            super::open_voice_convert(studio, id, None);
        }
        (Do::Use, Some(id)) => {
            super::show_music(studio, id, None);
            super::generate::to_version(studio, false);
            studio.music.tool = MusicTool::Generate;
        }
        (Do::Again, Some(id)) => records::make_again(studio, &a.id, std::slice::from_ref(id)),
        (Do::Make, _) => make_planned(studio, &a.id, [i]),
        (Do::Rename, _) => {
            let plan = a.record.as_ref().and_then(|r| r.songs.get(i)).and_then(|s| s.plan.clone()).filter(|_| row.id.is_none());
            studio.music.records.editing = Some(match plan {
                Some(p) => Editing { record: a.id.clone(), place: i, song: None, name: p.name.clone(), plan: Some(p) },
                None => Editing { record: a.id.clone(), place: i, song: row.id.clone(), name: row.name.clone(), plan: None },
            });
        }
        (Do::Move(by), _) => records::change(studio, &a.id, |r| r.move_song(i, (i as i64 + by as i64).max(0) as usize)),
        (Do::Off, _) => {
            let id = row.id.clone();
            records::change(studio, &a.id, |r| {
                // By its place, unless the record changed meanwhile.
                if r.songs.get(i).is_some_and(|s| s.song == id) {
                    r.songs.remove(i);
                }
                Ok(())
            });
        }
        (Do::Stop(t), _) => studio.runner.cancel(t),
        _ => {}
    }
}

/// A song's name (and a planned one's wording) being changed in a box over its row.
pub struct Editing {
    record: AssetId,
    place: usize,
    song: Option<AssetId>,
    name: String,
    plan: Option<artlab_core::records::SongPlan>,
}

fn planned_editor(ui: &mut egui::Ui, studio: &mut Studio, a: &Asset, row: &Row, r: Rect) {
    let mine = |e: &Editing| e.record == a.id && e.place == row.place - 1;
    if !studio.music.records.editing.as_ref().is_some_and(mine) {
        return;
    }
    let mut done = false;
    let area = egui::Area::new(ui.id().with("record-song-edit"))
        .order(egui::Order::Foreground)
        .fixed_pos(pos2(r.min.x + 56.0, r.min.y + 6.0))
        .show(ui.ctx(), |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.set_width(440.0);
                let Some(e) = studio.music.records.editing.as_mut() else { return };
                match &mut e.plan {
                    Some(p) => plan_editor(ui, p),
                    None => {
                        let t = theme::text_line(ui, &mut e.name, "Name");
                        if !t.has_focus() && !t.lost_focus() {
                            t.request_focus();
                        }
                        done |= t.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    }
                }
                ui.horizontal(|ui| {
                    done |= theme::accent_button(ui, icon::CHECK, "Done", true).clicked();
                    ui.label(theme::weak("Esc keeps it as it was"));
                });
            });
        });
    if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
        studio.music.records.editing = None;
        return;
    }
    // A click elsewhere keeps the change too (not one in a menu the box itself opened).
    let away = ui
        .input(|i| i.pointer.any_pressed().then(|| i.pointer.interact_pos()).flatten())
        .is_some_and(|p| !area.response.rect.contains(p) && ui.ctx().layer_id_at(p).is_none_or(|l| l.order == egui::Order::Background));
    if !(done || away) {
        return;
    }
    let Some(e) = studio.music.records.editing.take() else { return };
    match (e.song, e.plan) {
        (Some(id), _) => super::rename(studio, &id, &e.name),
        (None, Some(p)) => records::change(studio, &e.record, |r| {
            if let Some(s) = r.songs.get_mut(e.place).filter(|s| s.song.is_none()) {
                s.plan = Some(p);
            }
            Ok(())
        }),
        _ => {}
    }
}

/// New song · Add from the Gallery… · Suggest songs…, and the planned songs in one go.
fn add_bar(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, a: &Asset, info: &RecordInfo) {
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 50.0), Sense::hover());
    let edge = [r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom(), r.left_top()];
    ui.painter().extend(egui::Shape::dashed_line(&edge, Stroke::new(1.0, *LINE), 5.0, 4.0));
    let todo = planned(studio, a);
    ui.scope_builder(
        egui::UiBuilder::new().max_rect(r.shrink2(vec2(16.0, 6.0))).layout(egui::Layout::left_to_right(egui::Align::Center)),
        |ui| {
            ui.spacing_mut().item_spacing.x = 18.0;
            if theme::link(ui, icon::PLUS, "New song", true).on_hover_text("Generate, with this record's artist style").clicked() {
                records::new_song(studio, &a.id);
            }
            let add = theme::link(ui, icon::SQUARES_FOUR, "Add from the Gallery…", true);
            song_menu(studio, ctx, &add, a, info);
            let hint = "The prompt helper thinks up names and wording for as many songs as you like";
            if theme::link(ui, icon::PLAYLIST, "Suggest songs…", true).on_hover_text(hint).clicked() {
                records::keep(studio);
                studio.music.records.page = Page::TrackList;
            }
            if todo.len() > 1 {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let text = format!("Make the {} planned songs", todo.len());
                    if theme::button(ui, icon::SPARKLE, &text, super::generate::ready(studio)).clicked() {
                        make_planned(studio, &a.id, todo);
                    }
                });
            }
        },
    );
}

/// The Library's songs that aren't on the record; each click puts one on it.
fn song_menu(studio: &mut Studio, ctx: &egui::Context, r: &egui::Response, a: &Asset, info: &RecordInfo) {
    egui::Popup::menu(r).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(320.0);
        let lib = studio.runner.library();
        let songs: Vec<_> = studio
            .assets
            .iter()
            .filter(|s| s.want == Want::Music && !info.holds(&s.id))
            .map(|s| (s.id.clone(), s.name.clone(), s.current(Step::Music).map(|f| lib.abs(s, f))))
            .collect();
        if songs.is_empty() {
            ui.label(theme::weak("Every song in the Gallery is on this record."));
        }
        egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
            for (id, name, file) in songs {
                let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 34.0), Sense::click());
                // Only those in sight read their waveform.
                if !ui.is_rect_visible(r) {
                    continue;
                }
                if resp.hovered() {
                    ui.painter().rect_filled(r, 7, *CARD_HI);
                }
                let w = file.as_ref().and_then(|f| studio.music.waves.ready(f, ctx));
                let p = ui.painter();
                p.text(r.left_center() + vec2(10.0, 0.0), Align2::LEFT_CENTER, truncate(&name, 28), FontId::proportional(13.0), *TEXT);
                if let Some(w) = w {
                    let wr = Rect::from_min_max(pos2(r.max.x - 110.0, r.min.y + 8.0), pos2(r.max.x - 48.0, r.max.y - 8.0));
                    wave::draw(p, wr, &w.peaks, None, *TEXT3, *TEXT3);
                    p.text(r.right_center() - vec2(8.0, 0.0), Align2::RIGHT_CENTER, clock(w.seconds), FontId::proportional(11.5), *TEXT3);
                }
                if resp.clicked() {
                    records::put(studio, &a.id, &id, true);
                }
            }
        });
    });
}

/// Room for a clock that counts up to `longest`: as wide as it gets with the widest digit in every place.
fn clock_room(ui: &egui::Ui, longest: &str, font: FontId) -> egui::Vec2 {
    let size = |s: String| ui.painter().layout_no_wrap(s, font.clone(), *TEXT).size();
    ('0'..='9')
        .map(|d| size(longest.chars().map(|c| if c.is_ascii_digit() { d } else { c }).collect()))
        .fold(vec2(0.0, 0.0), |a, b| a.max(b))
}

/// The bar at the bottom: the song, the one before and after, where it is, and the volume.
fn player(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, a: &Asset, rows: &[Row], r: Rect) {
    ui.painter().rect_filled(r, 12, *PANEL);
    ui.painter().rect_stroke(r, 12, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
    let Some(row) = current(studio, rows).cloned() else { return };
    let (Some(file), Some(id)) = (row.file.clone(), row.id.clone()) else { return };
    let state = studio.music.player.state();
    let here = state.file.as_ref() == Some(&file);
    // In a narrow window the waveform needs the room of the cover and the length; the page above shows both.
    let narrow = r.width() < 600.0;
    let left = if narrow {
        r.min.x + 18.0
    } else {
        let cr = Rect::from_min_size(r.min + vec2(18.0, 18.0), vec2(56.0, 56.0));
        let cover = cover_of(studio, a);
        cover_in(ui, studio, ctx, cover.as_ref(), cr, 256);
        cr.max.x + 14.0
    };
    let with = rows.iter().filter(|r| r.file.is_some());
    let at = with.clone().position(|x| x.file.as_ref() == Some(&file)).unwrap_or(0) + 1;
    let names = Rect::from_min_max(pos2(left, r.min.y), pos2(left + (r.width() * 0.17).min(170.0), r.max.y));
    two_lines(ui, names, &row.name, &format!("{at} of {}", with.count()), *TEXT);
    let rest = Rect::from_min_max(pos2(names.max.x + 10.0, r.min.y), pos2(r.max.x - 18.0, r.max.y));
    ui.scope_builder(egui::UiBuilder::new().max_rect(rest).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        let again = studio.music.records.again;
        let go = |studio: &mut Studio, to: Option<Row>| {
            if let Some((id, f)) = to.and_then(|r| r.id.zip(r.file)) {
                records::play(studio, &a.id, &id, &f, 0.0);
            }
        };
        if theme::icon_button(ui, icon::SKIP_BACK, false, "Back to the start, or the song before").clicked() {
            let before = beside(rows, &file, false, false);
            if (here && state.pos > 3.0) || before.is_none() {
                studio.music.player.seek(&file, 0.0);
            } else {
                go(studio, before);
            }
        }
        if play_button(ui, 40.0, here && state.playing, true).clicked() {
            toggle(studio, &a.id, &row);
        }
        if theme::icon_button(ui, icon::SKIP_FORWARD, false, "The next song").clicked() {
            go(studio, beside(rows, &file, true, again));
        }
        let pos = if here { state.pos } else { 0.0 };
        // In a room of its own: the waveform takes what is left, and moved with every second otherwise.
        let room = clock_room(ui, &clock(row.seconds.max(pos)), theme::medium(13.5));
        let (tr, _) = ui.allocate_exact_size(room, Sense::hover());
        ui.painter().text(tr.left_center(), Align2::LEFT_CENTER, clock(pos), theme::medium(13.5), *TEXT);
        if let Some(e) = state.error.as_ref().filter(|_| here) {
            ui.label(RichText::new(e).size(11.5).color(*WARN));
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            let mut v = studio.music.volume;
            if theme::slider(ui, &mut v, 0.0..=1.0, 70.0).changed() {
                studio.music.volume = v;
                studio.music.player.set_volume(v);
            }
            ui.label(RichText::new(if v <= 0.001 { icon::SPEAKER_X } else { icon::SPEAKER_HIGH }).size(16.0).color(*TEXT2));
            if theme::icon_button(ui, icon::REPEAT, again, "Start the record again at its end").clicked() {
                studio.music.records.again = !again;
            }
            if !narrow {
                ui.label(RichText::new(clock(row.seconds)).size(13.0).color(*TEXT3));
            }
            let (wr, resp) = ui.allocate_exact_size(vec2(ui.available_width().max(20.0), 44.0), Sense::click_and_drag());
            if let Some(w) = studio.music.waves.ready(&file, ctx) {
                let played = (here && w.seconds > 0.0).then(|| (pos / w.seconds) as f32);
                wave::draw(ui.painter(), wr, &w.peaks, played, *ACCENT, theme::faded(*TEXT2, 0.7));
                if (resp.clicked() || resp.dragged())
                    && let Some(p) = resp.interact_pointer_pos()
                {
                    let t = ((p.x - wr.min.x) / wr.width()).clamp(0.0, 1.0) as f64 * w.seconds;
                    if here {
                        studio.music.player.seek(&file, t);
                    } else {
                        records::play(studio, &a.id, &id, &file, t);
                    }
                }
            }
        });
    });
}

/// "Neon Litany · Album · 5 songs" for a tooltip.
pub(crate) fn told(a: &Asset) -> String {
    let info = a.record.clone().unwrap_or_default();
    let by = if info.artist.is_empty() { String::new() } else { format!("\n{}", info.artist) };
    format!("{}{by}\n{}", a.name, line(&info))
}
