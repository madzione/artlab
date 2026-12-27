//! Save the record… (docs/music-studio.md#records): the songs numbered and tagged, the cover and a playlist, into a folder.

use std::path::PathBuf;

use artlab_core::plan::Step;
use artlab_pipeline::music::clock;
use artlab_pipeline::{FileKind, Level, SaveRecord, TaskId, records as steps};
use bevy_egui::egui;
use egui::{Align2, FontId, Margin, RichText, Sense, Stroke, vec2};

use super::records::{cover_in, cover_of, rows};
use crate::state::{FilePurpose, Studio};
use crate::theme::{self, CARD, LINE, PANEL, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::ui::truncate;

pub struct SaveForm {
    pub record: String,
    pub job: SaveRecord,
}

/// Open the window for a record, on the folder "Artist - Title" in the music folder.
pub(crate) fn open(studio: &mut Studio, record: &str) {
    let Some(a) = studio.assets.iter().find(|a| a.id == record) else { return };
    let folder = artlab_core::settings::music_dir().join(steps::folder_name(a));
    // The choices of the last record saved in this run of artlab.
    let job = match studio.music.records.save.take() {
        Some(f) => SaveRecord { folder, ..f.job },
        None => SaveRecord { folder, kind: FileKind::Flac, level: Level::Whole, names: true, lyrics: true },
    };
    studio.music.records.save = Some(SaveForm { record: record.to_string(), job });
    studio.music.records.save_open = true;
}

/// A folder was picked: the record's own folder goes into it.
pub(crate) fn folder_picked(studio: &mut Studio, folder: PathBuf) {
    let Some(f) = &mut studio.music.records.save else { return };
    if let Some(a) = studio.assets.iter().find(|a| a.id == f.record) {
        let own = steps::folder_name(a);
        f.job.folder = if folder.file_name().is_some_and(|n| n == own.as_str()) { folder } else { folder.join(own) };
    }
}

/// "~/Music/…".
fn short(p: &std::path::Path) -> String {
    let text = p.display().to_string();
    match std::env::var("HOME") {
        Ok(h) if !h.is_empty() && text.starts_with(&format!("{h}/")) => format!("~{}", &text[h.len()..]),
        _ => text,
    }
}

pub(crate) fn window(ctx: &egui::Context, studio: &mut Studio) {
    if !studio.music.records.save_open {
        return;
    }
    let Some(id) = studio.music.records.save.as_ref().map(|f| f.record.clone()) else { return };
    let Some(a) = studio.assets.iter().find(|a| a.id == id).cloned() else {
        studio.music.records.save_open = false;
        return;
    };
    let rows = rows(studio, &a);
    let ready: Vec<_> = rows.iter().filter(|r| r.file.is_some()).collect();
    let left: Vec<&str> = rows.iter().filter(|r| r.file.is_none()).map(|r| r.name.as_str()).collect();
    let info = a.record.clone().unwrap_or_default();
    let cover = cover_of(studio, &a);
    let idle = studio.active_task(&id).is_none_or(|(_, t)| t.step == Some(Step::Picture));
    let ffmpeg = artlab_engines::video::ffmpeg::available();
    let (mut close, mut go, mut pick) = (false, false, false);
    let frame = egui::Frame::new().fill(*PANEL).stroke(Stroke::new(1.0, *LINE)).corner_radius(18).inner_margin(Margin::same(26));
    let r = egui::Modal::new("save-record".into()).backdrop_color(theme::BACKDROP).frame(frame).show(ctx, |ui| {
        let w = 846f32.min(ctx.content_rect().width() - 90.0);
        ui.set_width(w);
        ui.horizontal(|ui| {
            let (cr, _) = ui.allocate_exact_size(vec2(52.0, 52.0), Sense::hover());
            cover_in(ui, studio, ctx, cover.as_ref(), cr, 256);
            ui.add_space(6.0);
            ui.vertical(|ui| {
                ui.add_space(4.0);
                ui.label(theme::bold("Save the record", 18.0));
                let secs: f64 = ready.iter().map(|r| r.seconds).sum();
                let by = if info.artist.is_empty() { String::new() } else { format!("{} · ", truncate(&info.artist, 40)) };
                let n = ready.len();
                ui.label(theme::dim(format!("{} · {by}{n} song{}, {}", truncate(&a.name, 50), if n == 1 { "" } else { "s" }, clock(secs))));
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                close |= theme::icon_button(ui, icon::X, false, "Close (Esc)").clicked();
            });
        });
        ui.add_space(12.0);
        let Some(f) = studio.music.records.save.as_mut() else { return };
        let job = &mut f.job;
        ui.horizontal_top(|ui| {
            let half = (w - 30.0) / 2.0;
            ui.vertical(|ui| {
                ui.set_width(half);
                theme::section(ui, "Folder");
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
                let text = short(&job.folder);
                // The end of a long path says more than its start.
                let n = text.chars().count();
                let shown = if n > 46 { format!("…{}", text.chars().skip(n - 45).collect::<String>()) } else { text };
                ui.painter().text(fr.left_center() + vec2(36.0, 0.0), Align2::LEFT_CENTER, shown, FontId::proportional(13.0), *TEXT);
                pick = resp.on_hover_text(format!("{}\nClick to pick where it goes", job.folder.display())).clicked();
                ui.add_space(6.0);
                theme::section(ui, "File type");
                let no = (!ffmpeg).then_some("Needs FFmpeg, which this copy of artlab is missing");
                theme::segmented_enabled(
                    ui,
                    &mut job.kind,
                    &[
                        (FileKind::Flac, "FLAC", "lossless, small"),
                        (FileKind::Wav, "WAV", "lossless"),
                        (FileKind::Opus, "Opus", "smallest"),
                    ],
                    &|k| no.filter(|_| k != FileKind::Wav),
                );
                ui.add_space(6.0);
                theme::section(ui, "Loudness");
                theme::segmented(
                    ui,
                    &mut job.level,
                    &[(Level::AsIs, "As it is", ""), (Level::Each, "Each song", ""), (Level::Whole, "Whole record", "")],
                );
                ui.add_space(2.0);
                let what = match job.level {
                    Level::AsIs => "The songs as they are in the Library.",
                    Level::Each => "Every song to −14 LUFS, what streaming services play at. All songs are equally loud.",
                    Level::Whole => "One change for all songs, up to −14 LUFS, so quiet songs stay quieter than loud ones.",
                };
                ui.add(egui::Label::new(theme::weak(what)).wrap());
                ui.add_space(6.0);
                theme::section(ui, "In the files");
                let wav = job.kind == FileKind::Wav;
                let sub = if wav {
                    "Title, artist, record and song number (WAV holds no cover)"
                } else {
                    "Title, artist, record, song number and the cover"
                };
                theme::toggle_row(ui, &mut job.names, if wav { "Names" } else { "Cover and names" }, sub, true);
                if !wav {
                    theme::toggle_row(ui, &mut job.lyrics, "Lyrics", "In the file, where the player shows them", true);
                }
            });
            ui.add_space(22.0);
            ui.vertical(|ui| {
                ui.set_width(half);
                theme::section(ui, "What is written");
                egui::ScrollArea::vertical().max_height(330.0).id_salt("save-files").show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 5.0;
                    let line = |ui: &mut egui::Ui, glyph: &str, name: &str, right: &str| {
                        let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 34.0), Sense::hover());
                        let p = ui.painter();
                        p.rect_filled(r, 8, *CARD);
                        p.text(r.left_center() + vec2(12.0, 0.0), Align2::LEFT_CENTER, glyph, FontId::proportional(14.0), *TEXT2);
                        p.text(
                            r.left_center() + vec2(36.0, 0.0),
                            Align2::LEFT_CENTER,
                            truncate(name, 42),
                            FontId::proportional(13.0),
                            *TEXT,
                        );
                        p.text(r.right_center() - vec2(12.0, 0.0), Align2::RIGHT_CENTER, right, FontId::proportional(12.0), *TEXT3);
                    };
                    for r in &ready {
                        line(ui, icon::MUSIC_NOTES, &steps::numbered(r.place, &r.name, job.kind), &clock(r.seconds));
                    }
                    if cover.is_some() {
                        line(ui, icon::IMAGE, "cover.jpg", "");
                    }
                    line(ui, icon::PLAYLIST, &format!("{}.m3u8", steps::file_name(&a.name)), "song order");
                });
                if !left.is_empty() {
                    ui.add_space(6.0);
                    theme::card().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(icon::INFO).size(15.0).color(*WARN));
                            let what =
                                if left.len() == 1 { "has no music yet and is left out" } else { "have no music yet and are left out" };
                            let names = truncate(&left.join(", "), 90);
                            ui.add(egui::Label::new(theme::dim(format!("{names} {what}. Save again when it is done."))).wrap());
                        });
                    });
                }
                if job.folder.is_dir() {
                    ui.add_space(6.0);
                    ui.label(theme::weak("The folder is there already: files of the same names are replaced."));
                }
            });
        });
        ui.add_space(14.0);
        ui.horizontal(|ui| {
            ui.label(theme::weak("Each file also says it was made with AI (ACE Music V1 Flash)."));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let n = ready.len();
                let ok = n > 0 && (ffmpeg || job.kind == FileKind::Wav) && idle;
                let b = egui::Button::new(
                    RichText::new(format!("Save {n} song{}", if n == 1 { "" } else { "s" }))
                        .font(theme::semibold(14.0))
                        .color(theme::ON_EMBER),
                )
                .fill(if ok { theme::EMBER } else { *theme::ACCENT_DIM })
                .corner_radius(9)
                .min_size(vec2(130.0, 40.0));
                go = ui.add_enabled(ok, b).clicked();
                close |= ui.add(egui::Button::new("Cancel").corner_radius(9).min_size(vec2(76.0, 40.0))).clicked();
            });
        });
    });
    if pick {
        crate::ui::pick_file(studio, FilePurpose::RecordFolder);
    }
    if go && let Some(job) = studio.music.records.save.as_ref().map(|f| f.job.clone()) {
        let folder = job.folder.clone();
        match studio.runner.save_record(&id, job) {
            Ok(t) => studio.music.records.saving.push((t, folder)),
            Err(e) => studio.toast(format!("{e:#}"), true),
        }
        close = true;
    }
    if close || r.should_close() {
        studio.music.records.save_open = false;
    }
}

/// A record was saved, or wasn't: say where.
pub(crate) fn finished(studio: &mut Studio, task: TaskId, ok: bool) {
    let list = &mut studio.music.records.saving;
    let Some(i) = list.iter().position(|(t, _)| *t == task) else { return };
    let (_, folder) = list.remove(i);
    if ok {
        studio.toast(format!("Saved in {}", short(&folder)), false);
    }
}
