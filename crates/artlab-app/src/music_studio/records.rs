//! Music › Records (docs/music-studio.md#records): singles, EPs and albums. The panel holds what a record is: kind, title, artist, the
//! artist style every song starts from, and its cover; the page in the middle (`record_page.rs`) its songs. Two more pages
//! belong to it: the cover (`cover.rs`) and the track list the helper thinks up (`track_list.rs`).
//!
//! What is typed for a saved record is written as soon as no box is in use, or after a short pause.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use artlab_core::plan::{Step, Want};
use artlab_core::records::{self, Joined, RecordInfo, RecordKind, RecordSong};
use artlab_core::{Asset, AssetId};
use artlab_pipeline::{TaskId, records as steps};
use bevy_egui::egui;
use egui::{RichText, Sense, vec2};

use super::cover::CoverForm;
use super::save_record::SaveForm;
use super::track_list::ListForm;
use crate::state::{FilePurpose, HelperFor, Studio};
use crate::theme::{self, CARD_HI, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::ui::{thumb, truncate};

/// Which of a record's pages is open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Page {
    #[default]
    Songs,
    Cover,
    TrackList,
}

/// What the panel's boxes hold.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RecordForm {
    pub title: String,
    pub artist: String,
    pub kind: RecordKind,
    pub style: String,
}

impl RecordForm {
    fn of(a: &Asset) -> Self {
        let r = a.record.clone().unwrap_or_default();
        Self { title: a.name.clone(), artist: r.artist, kind: r.kind, style: r.style }
    }

    /// As it is written: without spaces around, the title on one line.
    fn tidy(&self) -> Self {
        let title: String = self.title.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(80).collect();
        Self { title, artist: self.artist.trim().into(), kind: self.kind, style: self.style.trim().into() }
    }
}

/// A song of a record as its page shows it.
#[derive(Debug, Clone)]
pub struct Row {
    /// Its place on the record, from 1 (hidden songs keep theirs).
    pub place: usize,
    /// None: planned.
    pub id: Option<AssetId>,
    pub name: String,
    /// Its own words.
    pub own: String,
    pub file: Option<PathBuf>,
    pub seconds: f64,
    /// The number of the version in use.
    pub version: Option<usize>,
    /// Made with another artist style than the record has now.
    pub older: bool,
    /// Separated audio status of the song's current version.
    pub stems: Option<artlab_core::StemsStatus>,
    /// Target voice name when the song's current version is voice-converted.
    pub voice: Option<String>,
}

pub struct RecordsState {
    /// The record on the page; None: a new one, not made yet.
    pub open: Option<AssetId>,
    pub page: Page,
    pub form: RecordForm,
    /// The open record as it is on disk.
    disk: RecordForm,
    /// The form last frame, and when it last changed.
    seen: RecordForm,
    typed: Option<Instant>,
    /// A song to put on the new record once it is made (New record… on a card).
    pub first_song: Option<AssetId>,
    /// The artist whose latest record the style was copied from, for the note under it.
    copied: Option<String>,
    /// Songs by record, read once until something changes ([`Studio::refresh_assets`]).
    rows: HashMap<AssetId, Arc<Vec<Row>>>,
    /// The record being played through, whether it starts again at its end, and what the player was told comes next.
    pub playing: Option<AssetId>,
    pub again: bool,
    next: Option<(PathBuf, Option<PathBuf>)>,
    pub cover: CoverForm,
    pub list: ListForm,
    /// A song being renamed on the page.
    pub editing: Option<super::record_page::Editing>,
    /// The save window's choices, kept for the next record, and whether it is open.
    pub save: Option<SaveForm>,
    pub save_open: bool,
    /// Records being saved, and where to.
    pub saving: Vec<(TaskId, PathBuf)>,
}

impl RecordsState {
    pub fn new() -> Self {
        Self {
            open: None,
            page: Page::Songs,
            form: RecordForm::default(),
            disk: RecordForm::default(),
            seen: RecordForm::default(),
            typed: None,
            first_song: None,
            copied: None,
            rows: HashMap::new(),
            playing: None,
            again: false,
            next: None,
            cover: CoverForm::default(),
            list: ListForm::default(),
            editing: None,
            save: None,
            save_open: false,
            saving: Vec::new(),
        }
    }

    pub fn forget_rows(&mut self) {
        self.rows.clear();
    }
}

/// The open record, unless it is a new one.
pub(crate) fn open(studio: &Studio) -> Option<Asset> {
    let id = studio.music.records.open.as_ref()?;
    studio.assets.iter().find(|a| &a.id == id).cloned()
}

/// Every record in sight, newest first.
pub(crate) fn all(studio: &Studio) -> impl Iterator<Item = &Asset> {
    studio.assets.iter().filter(|a| a.want == Want::Record)
}

/// A record's cover in use.
pub(crate) fn cover_of(studio: &Studio, a: &Asset) -> Option<PathBuf> {
    a.current(Step::Picture).map(|rel| studio.runner.library().abs(a, rel))
}

/// The first record in sight that `song` is on.
pub(crate) fn record_of<'a>(studio: &'a Studio, song: &str) -> Option<&'a Asset> {
    // The one played through or open comes before the others.
    let first = [&studio.music.records.playing, &studio.music.records.open];
    let on = || records::with_song(&studio.assets, song);
    first.into_iter().flatten().find_map(|id| on().find(|a| &a.id == id)).or_else(|| on().next())
}

/// "Album · 5 songs".
pub(crate) fn line(r: &RecordInfo) -> String {
    let n = r.songs.len();
    format!("{} · {n} song{}", r.kind.label(), if n == 1 { "" } else { "s" })
}

/// Open a record on its page.
pub(crate) fn show_record(studio: &mut Studio, id: &str) {
    keep(studio);
    let r = &mut studio.music.records;
    if r.open.as_deref() != Some(id) {
        (r.cover, r.list, r.copied) = Default::default();
    }
    r.open = Some(id.to_string());
    r.page = Page::Songs;
    studio.music.tool = super::MusicTool::Records;
    follow(studio);
}

/// An empty panel for a new record; `song` goes on it.
pub(crate) fn new_record(studio: &mut Studio, song: Option<AssetId>) {
    keep(studio);
    let r = &mut studio.music.records;
    (r.open, r.page, r.first_song) = (None, Page::Songs, song);
    (r.form, r.disk, r.seen, r.cover, r.list, r.copied) = Default::default();
    studio.music.tool = super::MusicTool::Records;
}

/// A single of one song, named after it; the artist and style come from a record it is on.
pub(crate) fn single_from(studio: &mut Studio, song: &Asset) {
    let from = record_of(studio, &song.id).and_then(|a| a.record.clone()).unwrap_or_default();
    let info = RecordInfo { kind: RecordKind::Single, songs: vec![RecordSong::of(&song.id)], ..from };
    match studio.runner.library().create_record(&song.name, info) {
        Ok(a) => {
            studio.refresh_assets();
            show_record(studio, &a.id);
        }
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}

/// Put a song on a record, or take it off.
pub(crate) fn put(studio: &mut Studio, record: &str, song: &str, on: bool) {
    let lib = studio.runner.library();
    let done = if on { lib.add_song(record, song) } else { lib.remove_song(record, song) };
    if let Err(e) = done {
        studio.toast(format!("{e:#}"), true);
    }
    studio.refresh_assets();
}

/// Change a record on disk.
pub(crate) fn change(studio: &mut Studio, record: &str, f: impl FnOnce(&mut RecordInfo) -> anyhow::Result<()>) {
    if let Err(e) = studio.runner.library().change_record(record, f) {
        studio.toast(format!("{e:#}"), true);
    }
    studio.refresh_assets();
}

/// The songs of a record in sight.
pub(crate) fn rows(studio: &mut Studio, record: &Asset) -> Arc<Vec<Row>> {
    if let Some(r) = studio.music.records.rows.get(&record.id) {
        return r.clone();
    }
    let lib = studio.runner.library();
    let songs = steps::songs(&lib, record);
    let rows: Vec<Row> = songs
        .into_iter()
        .map(|t| {
            let song = t.id.as_ref().and_then(|id| studio.assets.iter().find(|a| &a.id == id));
            let version = song.and_then(|a| a.step(Step::Music)).and_then(|s| s.current.map(|i| s.number(i)));
            let stems = song.and_then(|a| a.stems_status());
            let voice = t
                .file
                .as_ref()
                .and_then(|f| artlab_core::provenance::Record::read(f))
                .and_then(|r| super::voice_convert_info(&r.settings))
                .map(|v| v.voice_name);
            Row {
                place: t.place,
                older: t.file.as_ref().is_some_and(|f| steps::older_style(record, f)),
                version,
                stems,
                voice,
                id: t.id,
                name: t.name,
                own: t.own,
                file: t.file,
                seconds: t.seconds,
            }
        })
        .collect();
    let rows = Arc::new(rows);
    studio.music.records.rows.insert(record.id.clone(), rows.clone());
    rows
}

/// Every frame in Music: the form follows the open record, and what was typed is written once typing stops.
pub(super) fn tick(studio: &mut Studio, ctx: &egui::Context) {
    follow(studio);
    let r = &mut studio.music.records;
    if r.form != r.seen {
        r.seen = r.form.clone();
        r.typed = Some(Instant::now());
    }
    let Some(at) = r.typed else { return };
    let using = ctx.memory(|m| m.focused().is_some());
    if using && at.elapsed() < Duration::from_millis(1200) {
        ctx.request_repaint_after(Duration::from_millis(1250));
        return;
    }
    r.typed = None;
    copy_style(studio);
    keep(studio);
    let r = &mut studio.music.records;
    if !using && r.open.is_some() && r.form.title.trim().is_empty() {
        r.form.title = r.disk.title.clone();
    }
}

/// The form takes over what changed on disk (another record opened, or changed by a run or the CLI).
fn follow(studio: &mut Studio) {
    let Some(a) = open(studio) else {
        let r = &mut studio.music.records;
        if r.open.take().is_some() {
            (r.page, r.form, r.disk, r.seen) = Default::default();
        }
        return;
    };
    let now = RecordForm::of(&a);
    let r = &mut studio.music.records;
    if now != r.disk {
        (r.form, r.seen, r.disk) = (now.clone(), now.clone(), now);
    }
}

/// An artist with an earlier record: its style is this one's too, while there is none yet (docs/music-studio.md#records).
fn copy_style(studio: &mut Studio) {
    let r = &studio.music.records;
    if !r.form.style.trim().is_empty() || r.form.artist.trim().is_empty() || r.copied.as_deref() == Some(r.form.artist.trim()) {
        return;
    }
    let from = records::latest_of(&studio.assets, &r.form.artist, r.open.as_deref()).and_then(|a| a.record.clone());
    if let Some(from) = from {
        let r = &mut studio.music.records;
        r.copied = Some(r.form.artist.trim().to_string());
        r.form.style = from.style;
    }
}

/// Write what was typed for the open record.
pub(crate) fn keep(studio: &mut Studio) {
    let r = &studio.music.records;
    let Some(id) = r.open.clone() else { return };
    let (form, disk) = (r.form.tidy(), r.disk.clone());
    let title = !form.title.is_empty() && form.title != disk.tidy().title;
    let rest = RecordForm { title: String::new(), ..form.clone() } != RecordForm { title: String::new(), ..disk.tidy() };
    if !title && !rest {
        return;
    }
    let lib = studio.runner.library();
    let done = lib.change_record(&id, |r| {
        (r.artist, r.kind, r.style) = (form.artist.clone(), form.kind, form.style.clone());
        Ok(())
    });
    let done = done.and_then(|(mut a, ())| {
        if title {
            lib.rename(&mut a, &form.title)?;
        }
        Ok(a)
    });
    match done {
        Ok(a) => {
            studio.music.records.disk = RecordForm::of(&a);
            studio.refresh_assets();
        }
        Err(e) => studio.toast(format!("Couldn't keep the record's changes: {e:#}"), true),
    }
}

/// Make the record that is in the panel.
pub(super) fn make(studio: &mut Studio) {
    copy_style(studio);
    let r = &studio.music.records;
    let f = r.form.tidy();
    let songs = r.first_song.iter().map(|s| RecordSong::of(s)).collect();
    let info = RecordInfo { kind: f.kind, artist: f.artist, style: f.style, joined: Joined::default(), songs };
    match studio.runner.library().create_record(&f.title, info) {
        Ok(a) => {
            let r = &mut studio.music.records;
            r.first_song = None;
            r.open = None;
            studio.refresh_assets();
            show_record(studio, &a.id);
        }
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}

/// Start over for a record not made yet.
pub(crate) fn clear_new(studio: &mut Studio) -> RecordForm {
    let r = &mut studio.music.records;
    r.copied = None;
    std::mem::take(&mut r.form)
}

/// Make the songs with an older artist style again, each as a new version.
pub(super) fn make_again(studio: &mut Studio, record: &str, songs: &[AssetId]) {
    for s in songs {
        if let Err(e) = studio.runner.music_again(record, s) {
            studio.toast(format!("{e:#}"), true);
            break;
        }
    }
    studio.refresh_assets();
}

/// Generate, for a new song on `record`.
pub(crate) fn new_song(studio: &mut Studio, record: &str) {
    keep(studio);
    super::generate::new_on(studio, record);
    studio.music.tool = super::MusicTool::Generate;
}

// ------------------------------------------------------------------------------------- playing a record through

/// Play a record from the song in `file` on.
pub(crate) fn play(studio: &mut Studio, record: &str, song: &str, file: &std::path::Path, at: f64) {
    let m = &mut studio.music;
    m.records.playing = Some(record.to_string());
    m.records.next = None;
    if m.looping {
        m.looping = false;
        m.player.set_loop(false);
    }
    m.player.play_from(file, at);
    m.shown = Some((song.to_string(), None));
}

/// The song before or after the one in `file` that has music.
pub(super) fn beside(rows: &[Row], file: &std::path::Path, ahead: bool, round: bool) -> Option<Row> {
    let with: Vec<&Row> = rows.iter().filter(|r| r.file.is_some()).collect();
    let i = with.iter().position(|r| r.file.as_deref() == Some(file))?;
    let n = with.len();
    let to = match (ahead, i) {
        (true, i) if i + 1 < n => i + 1,
        (true, _) if round => 0,
        (false, i) if i > 0 => i - 1,
        _ => return None,
    };
    Some(with[to].clone())
}

/// Every frame in Music: the player knows the record's next song, and the song shown follows the one playing.
pub(super) fn follow_player(studio: &mut Studio) {
    let Some(id) = studio.music.records.playing.clone() else { return };
    let state = studio.music.player.state();
    let record = studio.assets.iter().find(|a| a.id == id).cloned();
    let (Some(file), Some(record)) = (state.file, record) else {
        studio.music.records.playing = None;
        return studio.music.player.set_next(None);
    };
    let rows = rows(studio, &record);
    let Some(now) = rows.iter().find(|r| r.file.as_ref() == Some(&file)) else {
        // Something else was put on.
        studio.music.records.playing = None;
        return studio.music.player.set_next(None);
    };
    let next = beside(&rows, &file, true, studio.music.records.again).and_then(|r| r.file);
    let r = &mut studio.music.records;
    let before = r.next.replace((file.clone(), next.clone()));
    if before != r.next && !state.loading {
        // It went on by itself: show the song it went on to.
        if before.is_some_and(|(was, _)| was != file) {
            studio.music.shown = now.id.clone().map(|id| (id, None));
        }
        studio.music.player.set_next(next);
    } else if state.loading {
        // The player forgets what comes next when it loads; tell it again after.
        r.next = None;
    }
}

// ------------------------------------------------------------------------------------- the panel

/// The square cover, or a disc where there is none.
pub(crate) fn cover_in(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, cover: Option<&PathBuf>, r: egui::Rect, max: u32) {
    let round = (r.width() / 12.0).clamp(3.0, 10.0) as u8;
    match cover.and_then(|p| thumb(ctx, &mut studio.textures, p, max)) {
        Some(t) => {
            // Any picture may be on file: the middle square of it.
            let (w, h) = (t.size_vec2().x, t.size_vec2().y);
            let s = w.min(h);
            let uv = egui::Rect::from_center_size(egui::pos2(0.5, 0.5), vec2(s / w, s / h));
            egui::Image::new(&t).uv(uv).corner_radius(round).paint_at(ui, r);
        }
        None => {
            ui.painter().rect_filled(r, round, *CARD_HI);
            let font = egui::FontId::proportional(r.width() * 0.42);
            ui.painter().text(r.center(), egui::Align2::CENTER_CENTER, icon::VINYL_RECORD, font, *TEXT3);
        }
    }
}

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    match studio.music.records.page {
        Page::Cover => return super::cover::panel(ui, studio, ctx),
        Page::TrackList => return super::track_list::panel(ui, studio, ctx),
        Page::Songs => {}
    }
    let ctx = ctx.clone();
    theme::workspace_panel(
        ui,
        studio,
        icon::VINYL_RECORD,
        "Records",
        "Singles, EPs and albums: one artist style for all songs, a cover, and the songs in order. Songs stay in the Gallery and can be on several records.",
        |ui, s| form(ui, s, &ctx),
        footer,
    );
}

/// "Back to the record", at the top of the cover and the track list.
pub(super) fn back(ui: &mut egui::Ui, studio: &mut Studio) {
    if theme::link(ui, icon::CARET_LEFT, "Back to the record", true).clicked() {
        studio.music.records.page = Page::Songs;
    }
    ui.add_space(4.0);
}

fn form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    picker(ui, studio, ctx);
    let saved = studio.music.records.open.is_some();
    if let Some(s) = studio.music.records.first_song.clone().filter(|_| !saved)
        && let Some(name) = studio.assets.iter().find(|a| a.id == s).map(|a| a.name.clone())
    {
        ui.label(theme::weak(format!("“{}” will be its first song.", truncate(&name, 40))));
    }
    let f = &mut studio.music.records.form;
    ui.add_space(4.0);
    theme::section(ui, "Kind");
    let kinds = RecordKind::ALL.map(|k| (k, k.label(), ""));
    theme::segmented(ui, &mut f.kind, &kinds);
    ui.add_space(6.0);
    theme::section(ui, "Title and artist");
    theme::text_line(ui, &mut f.title, "Title");
    theme::text_line(ui, &mut f.artist, "Artist");
    ui.add_space(6.0);
    theme::section(ui, "Artist style");
    theme::text_box(
        ui,
        &mut f.style,
        "What all songs share: genre, instruments, drums, production, the voice. E.g. melancholic synthwave, analog bass, gated drums, breathy female alto, around 110 BPM",
        5,
    );
    let r = &studio.music.records;
    let note = match &r.copied {
        Some(a) if !r.form.style.trim().is_empty() => {
            format!("Taken from {}'s latest record. Changing it here leaves that one alone.", truncate(a, 30))
        }
        _ => "Every song on this record starts from this. A song adds only what is its own.".to_string(),
    };
    ui.label(theme::weak(note));
    crate::image_studio::helper_row(ui, studio, ctx, HelperFor::ArtistStyle);
    if let Some(a) = open(studio) {
        cover_box(ui, studio, ctx, &a);
    }
}

/// The open record with a menu of the others, and New.
fn picker(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let now = open(studio);
    let mut to = None;
    let mut new = false;
    ui.horizontal(|ui| {
        let w = ui.available_width() - 76.0;
        let (r, resp) = ui.allocate_exact_size(vec2(w, 38.0), Sense::click());
        ui.painter().rect_filled(r, 10, if resp.hovered() { *CARD_HI } else { *theme::CARD });
        let cover = now.as_ref().and_then(|a| cover_of(studio, a));
        cover_in(ui, studio, ctx, cover.as_ref(), egui::Rect::from_min_size(r.min + vec2(6.0, 6.0), vec2(26.0, 26.0)), 128);
        let text = now.as_ref().map_or("New record".to_string(), |a| truncate(&a.name, 24));
        ui.painter().text(egui::pos2(r.min.x + 42.0, r.center().y), egui::Align2::LEFT_CENTER, text, theme::semibold(13.5), *TEXT);
        ui.painter().text(
            egui::pos2(r.max.x - 12.0, r.center().y),
            egui::Align2::RIGHT_CENTER,
            icon::CARET_DOWN,
            egui::FontId::proportional(12.0),
            *TEXT3,
        );
        to = menu(studio, ctx, &resp, now.as_ref().map(|a| a.id.as_str()), None);
        let b = egui::Button::new(RichText::new(format!("{}  New", icon::PLUS)).size(13.0)).min_size(vec2(68.0, 38.0)).corner_radius(10);
        new = ui.add(b).on_hover_text("Start a new record").clicked();
    });
    if new {
        new_record(studio, None);
    }
    if let Some(Some(id)) = to {
        show_record(studio, &id);
    }
}

/// A menu of the records in sight, under `r`. `none`: an entry for no record. Returns what was picked.
pub(super) fn menu(
    studio: &mut Studio,
    ctx: &egui::Context,
    r: &egui::Response,
    on: Option<&str>,
    none: Option<&str>,
) -> Option<Option<AssetId>> {
    let mut picked = None;
    egui::Popup::menu(r).width(r.rect.width().max(260.0)).show(|ui| {
        let list: Vec<Asset> = all(studio).cloned().collect();
        if let Some(text) = none
            && ui.selectable_label(on.is_none(), text).clicked()
        {
            picked = Some(None);
        }
        if list.is_empty() && none.is_none() {
            ui.label(theme::weak("No records yet. Fill in the panel to make one."));
        }
        egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
            for a in &list {
                let info = a.record.clone().unwrap_or_default();
                let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 40.0), Sense::click());
                let sel = on == Some(a.id.as_str());
                if sel || resp.hovered() {
                    ui.painter().rect_filled(rect, 7, *CARD_HI);
                }
                let cover = cover_of(studio, a);
                cover_in(ui, studio, ctx, cover.as_ref(), egui::Rect::from_min_size(rect.min + vec2(5.0, 5.0), vec2(30.0, 30.0)), 128);
                let p = ui.painter();
                let x = rect.min.x + 44.0;
                p.text(egui::pos2(x, rect.min.y + 13.0), egui::Align2::LEFT_CENTER, truncate(&a.name, 30), theme::medium(13.0), *TEXT);
                let sub = if info.artist.is_empty() { line(&info) } else { format!("{} · {}", truncate(&info.artist, 20), line(&info)) };
                p.text(egui::pos2(x, rect.min.y + 28.0), egui::Align2::LEFT_CENTER, sub, egui::FontId::proportional(11.0), *TEXT3);
                if resp.clicked() {
                    picked = Some(Some(a.id.clone()));
                    ui.close();
                }
            }
        });
    });
    picked
}

fn cover_box(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, a: &Asset) {
    ui.add_space(6.0);
    theme::section(ui, "Cover");
    let busy = studio.step_task(&a.id, Step::Picture).is_some();
    let cover = cover_of(studio, a);
    ui.horizontal(|ui| {
        let (r, resp) = ui.allocate_exact_size(vec2(84.0, 84.0), Sense::click());
        cover_in(ui, studio, ctx, cover.as_ref(), r, 256);
        let resp = resp.on_hover_text("Make covers, or pick another try");
        if busy {
            ui.painter().rect_filled(r, 7, theme::shade(150));
            ui.put(r.shrink(28.0), egui::Spinner::new().color(*theme::ACCENT));
        }
        if resp.clicked() {
            studio.music.records.page = Page::Cover;
        }
        ui.add_space(6.0);
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 8.0;
            ui.add_space(4.0);
            if theme::link(ui, icon::SPARKLE, "Make a cover…", true)
                .on_hover_text("Drawn by Qwen-Image 2.1, with title and artist lettered in or not")
                .clicked()
            {
                studio.music.records.page = Page::Cover;
            }
            let r = theme::link(ui, icon::SQUARES_FOUR, "Pick from the Gallery…", !busy);
            picture_menu(studio, ctx, &r, &a.id);
            if theme::link(ui, icon::UPLOAD_SIMPLE, "Your own picture…", !busy).on_hover_text("Cropped to a square").clicked() {
                crate::ui::pick_file(studio, FilePurpose::RecordCover(a.id.clone()));
            }
        });
    });
}

/// The Library's pictures, one of which becomes the cover.
fn picture_menu(studio: &mut Studio, ctx: &egui::Context, r: &egui::Response, record: &str) {
    let lib = studio.runner.library();
    let all: Vec<(String, PathBuf)> = studio
        .assets
        .iter()
        .filter(|a| a.want != Want::Record)
        .filter_map(|a| a.current(Step::Picture).map(|p| (a.name.clone(), lib.abs(a, p))))
        .filter(|(_, p)| p.is_file())
        .take(40)
        .collect();
    egui::Popup::menu(r).show(|ui| {
        ui.set_min_width(240.0);
        if all.is_empty() {
            ui.label(theme::weak("No pictures in the Gallery yet."));
        }
        egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
            for (name, p) in &all {
                let r = ui.horizontal(|ui| {
                    if let Some(t) = thumb(ctx, &mut studio.textures, p, 128) {
                        ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(24.0, 24.0)).corner_radius(4));
                    }
                    ui.selectable_label(false, truncate(name, 30))
                });
                crate::ui::peek_row(&r, ctx, &mut studio.textures, p);
                if r.inner.clicked() {
                    add_cover(studio, record, p);
                    ui.close();
                }
            }
        });
    });
}

/// A picture becomes the record's cover.
pub(crate) fn add_cover(studio: &mut Studio, record: &str, file: &std::path::Path) {
    if let Err(e) = studio.runner.add_cover(record, file) {
        studio.toast(format!("Couldn't take the picture: {e:#}"), true);
    }
    studio.refresh_assets();
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio) {
    let Some(a) = open(studio) else {
        let ok = !studio.music.records.form.title.trim().is_empty();
        crate::ws::footer_note(ui, if ok { "Songs and the cover come next." } else { "Give it a title first." });
        if theme::run_button(ui, "Make the record", "", ok).clicked() {
            make(studio);
        }
        return;
    };
    let rows = rows(studio, &a);
    let older: Vec<&Row> = rows.iter().filter(|r| r.older && r.id.as_ref().is_some_and(|id| studio.active_task(id).is_none())).collect();
    if let Some(first) = older.first() {
        let ids: Vec<AssetId> = older.iter().filter_map(|r| r.id.clone()).collect();
        let text = match older.len() {
            1 => format!("{} was made before you changed the style.", truncate(&first.name, 24)),
            n => format!("{n} songs were made before you changed the style."),
        };
        let est = est_again(studio, &a, &ids);
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(RichText::new(icon::INFO).size(15.0).color(*WARN));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let label = if ids.len() == 1 { "Make again" } else { "Make them again" };
                    let hint = format!(
                        "New versions with the artist style as it is now, the same own words, lyrics and settings, and a new seed. The old versions stay.{est}"
                    );
                    if theme::button(ui, "", label, super::generate::ready(studio)).on_hover_text(hint).clicked() {
                        make_again(studio, &a.id, &ids);
                    }
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        ui.add(egui::Label::new(RichText::new(text).size(12.0).color(*TEXT2)).wrap());
                    });
                });
            });
        });
        ui.add_space(6.0);
    }
    if let Some((id, t)) = studio.active_task(&a.id).filter(|(_, t)| t.step.is_none()).map(|(i, t)| (i, t.clone())) {
        let p = t.progress.as_ref();
        ui.horizontal(|ui| {
            ui.label(theme::dim(p.map_or("Saving …".into(), |p| truncate(&p.phase, 34))));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if theme::link(ui, icon::X, "Stop", true).clicked() {
                    studio.runner.cancel(id);
                }
            });
        });
        theme::progress_line(ui, ui.available_width(), p.and_then(|p| p.fraction).unwrap_or(0.0));
        ui.add_space(6.0);
    }
    let ok = rows.iter().any(|r| r.file.is_some());
    let r = theme::run_button(ui, "Save the record…", "", ok);
    let r = r.on_hover_text(if ok { "Numbered songs with names and cover, and a playlist, in a folder" } else { "No song has music yet" });
    if ok && r.clicked() {
        keep(studio);
        super::save_record::open(studio, &a.id);
    }
}

/// " (~3 min)" for making songs again, from their lengths.
fn est_again(studio: &Studio, record: &Asset, songs: &[AssetId]) -> String {
    let Some(info) = &record.record else { return String::new() };
    let lib = studio.runner.library();
    let mut secs = 0.0;
    for id in songs {
        let Ok(a) = lib.load(id) else { continue };
        let Some(job) = a
            .current(Step::Music)
            .and_then(|f| artlab_core::provenance::Record::read(&lib.abs(&a, f)))
            .and_then(|r| artlab_pipeline::MusicJob::from_record(&r.settings))
        else {
            continue;
        };
        let own = job.own_words().to_string();
        secs += studio.runner.estimate_music(&job.on_record(&record.id, info, &own)).seconds;
    }
    if secs > 0.0 { format!(" ({})", crate::ui::about(secs)) } else { String::new() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_typed_reaches_the_record_and_an_artist_brings_the_style() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = egui::Context::default();
        let mut s = crate::state::tests::studio_in(dir.path());
        s.mode = crate::state::Mode::Music;
        new_record(&mut s, None);
        s.music.records.form = RecordForm {
            title: "Neon  Litany ".into(),
            artist: "Vesper Array".into(),
            kind: RecordKind::Ep,
            style: "dark synthwave".into(),
        };
        make(&mut s);
        let id = s.music.records.open.clone().unwrap();
        let on_disk = |s: &Studio, id: &str| s.runner.library().load(id).unwrap();
        assert_eq!((on_disk(&s, &id).name.as_str(), s.music.records.form.title.as_str()), ("Neon Litany", "Neon Litany"));

        // Typed, no box in use: written on the next frame, spaces around it not.
        s.music.records.form.style = "darker synthwave ".into();
        tick(&mut s, &ctx);
        assert_eq!(on_disk(&s, &id).record.unwrap().style, "darker synthwave");
        s.music.records.form.title.clear();
        tick(&mut s, &ctx);
        assert_eq!(s.music.records.form.title, "Neon Litany", "a record keeps a title");

        // Changed from outside: the form follows.
        s.runner
            .library()
            .change_record(&id, |r| {
                r.kind = RecordKind::Album;
                Ok(())
            })
            .unwrap();
        s.refresh_assets();
        tick(&mut s, &ctx);
        assert_eq!(s.music.records.form.kind, RecordKind::Album);

        // The same artist again: the style is copied, and stays that record's own.
        new_record(&mut s, None);
        (s.music.records.form.title, s.music.records.form.artist) = ("Second".into(), "vesper array".into());
        tick(&mut s, &ctx);
        assert_eq!(s.music.records.form.style, "darker synthwave");
        make(&mut s);
        s.music.records.form.style = "chamber pop".into();
        tick(&mut s, &ctx);
        assert_eq!(on_disk(&s, &id).record.unwrap().style, "darker synthwave");
        show_record(&mut s, &id);
        assert_eq!(s.music.records.form.title, "Neon Litany");
    }

    #[test]
    fn the_player_goes_on_to_the_next_song_with_music() {
        let row = |place, file: Option<&str>| Row {
            place,
            id: Some(format!("s{place}")),
            name: String::new(),
            own: String::new(),
            file: file.map(PathBuf::from),
            seconds: 1.0,
            version: None,
            older: false,
            stems: None,
            voice: None,
        };
        let rows = [row(1, Some("a")), row(2, None), row(3, Some("c"))];
        let to = |file: &str, ahead, round| beside(&rows, std::path::Path::new(file), ahead, round).map(|r| r.place);
        assert_eq!((to("a", true, false), to("c", true, false), to("c", true, true)), (Some(3), None, Some(1)));
        assert_eq!((to("c", false, false), to("a", false, false), to("x", true, true)), (Some(1), None, None));
    }
}
