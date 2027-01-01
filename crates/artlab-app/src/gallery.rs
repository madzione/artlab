//! The right panel's Gallery, one for 3D and Image (docs/image-studio.md): search over names, descriptions and
//! boards; the kinds (All, Characters, Props, Pictures) and the person's boards; cards with a badge (3D,
//! 1K, 2K, RGBA), the asset's state, and a right-click menu (boards, Open folder, Move to the trash). The
//! grouping and the search are shared, so switching modes keeps them. A click selects the asset in 3D and
//! puts its picture on the canvas in Image.

use std::collections::HashMap;
use std::path::PathBuf;

use artlab_core::Asset;
use artlab_core::plan::{Step, Want};
use bevy_egui::egui;
use egui::{Align2, RichText, Sense, Stroke, vec2};

use crate::state::{FilePurpose, Mode, Studio};
use crate::theme::{self, ACCENT, CARD, CARD_HI, TEXT, TEXT2, TEXT3, icon};
use crate::ui::{thumb, truncate};
use crate::viewer::ViewerState;

/// Which assets the Gallery lists.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Group {
    #[default]
    All,
    Characters,
    /// Props and prop sheets.
    Props,
    /// Picture assets (made in Image or with Create › Picture only).
    Pictures,
    /// Music: singles, EPs and albums (docs/music-studio.md#records).
    Records,
    /// Music: songs.
    Songs,
    /// Video: multi-shot films (docs/video-studio.md#films).
    Films,
    /// Video: single clips.
    Videos,
    /// One of the person's boards.
    Board(String),
}

impl Group {
    pub fn holds(&self, a: &Asset) -> bool {
        match self {
            Group::All => true,
            Group::Characters => a.want == Want::Character,
            Group::Props => matches!(a.want, Want::Prop | Want::Props),
            Group::Pictures => a.want == Want::Picture,
            Group::Records => a.want == Want::Record,
            Group::Songs => a.want == Want::Music,
            Group::Films => a.want == Want::Film,
            Group::Videos => a.want == Want::Video,
            Group::Board(b) => a.boards.contains(b),
        }
    }
}

#[derive(Default)]
pub struct GalleryState {
    pub group: Group,
    pub search: String,
    /// The name typed for a new board.
    pub new_board: String,
    /// Badges by picture file (read once: the size from the file's header, RGBA from its record).
    badges: HashMap<PathBuf, Option<&'static str>>,
    /// Video lengths in seconds by clip (from its record, read once).
    lengths: HashMap<PathBuf, Option<f64>>,
}

impl GalleryState {
    /// Forget the group, the search and the board name typed: they can name what is hidden.
    pub fn clear_words(&mut self) {
        self.group = Group::All;
        self.search.clear();
        self.new_board.clear();
    }

    pub fn clear_caches(&mut self) {
        self.badges.clear();
        self.lengths.clear();
    }
}

/// Whether `a` matches the search (names, descriptions, boards; case ignored).
pub fn found(a: &Asset, search: &str) -> bool {
    let q = search.trim().to_lowercase();
    q.is_empty()
        || a.name.to_lowercase().contains(&q)
        || a.description.to_lowercase().contains(&q)
        || a.boards.iter().any(|b| b.to_lowercase().contains(&q))
}

/// Every board in the Library, in the order first used.
pub fn boards(assets: &[Asset]) -> Vec<String> {
    let mut by_age: Vec<&Asset> = assets.iter().collect();
    by_age.sort_by_key(|a| a.created);
    let mut all: Vec<String> = Vec::new();
    for a in by_age {
        for b in &a.boards {
            if !all.contains(b) {
                all.push(b.clone());
            }
        }
    }
    all
}

/// Put an asset on a board, or take it off.
pub fn set_board(studio: &mut Studio, asset: &str, board: &str, on: bool) {
    let lib = studio.runner.library();
    let Ok(mut a) = lib.load(asset) else { return };
    if on == a.boards.iter().any(|b| b == board) {
        return;
    }
    if on {
        a.boards.push(board.to_string());
    } else {
        a.boards.retain(|b| b != board);
    }
    if let Err(e) = lib.save(&a) {
        return studio.toast(format!("{e:#}"), true);
    }
    studio.refresh_assets();
}

/// The asset the mode has open: selected in 3D, on the canvas in Image.
fn open_asset(studio: &Studio) -> Option<String> {
    match studio.mode {
        Mode::ThreeD => studio.selected.clone(),
        Mode::Image => studio.pics.shown.as_ref().map(|(id, _)| id.clone()),
        Mode::Music if studio.music.tool == crate::music_studio::MusicTool::Records => studio.music.records.open.clone(),
        Mode::Music => studio.music.shown.as_ref().map(|(id, _)| id.clone()),
        Mode::Video if studio.video.tool == crate::video_studio::VideoPanel::Films => studio.video.films.open.clone(),
        Mode::Video => studio.video.shown.as_ref().map(|(id, _)| id.clone()),
    }
}

/// The picture a card shows: a picture asset's current picture; a 3D asset's cut-out, else its picture.
fn card_picture(studio: &Studio, a: &Asset) -> Option<PathBuf> {
    let lib = studio.runner.library();
    let rel = if a.want.holds_pictures() { a.current(Step::Picture) } else { a.current(Step::Cutout).or(a.current(Step::Picture)) };
    rel.map(|r| lib.abs(a, r))
}

/// A music asset's version in use.
fn music_file(studio: &Studio, a: &Asset) -> Option<PathBuf> {
    a.current(Step::Music).map(|r| studio.runner.library().abs(a, r))
}

/// A video asset's version in use.
fn video_file(studio: &Studio, a: &Asset) -> Option<PathBuf> {
    a.current(Step::Video).map(|r| studio.runner.library().abs(a, r))
}

/// 3D / RGBA / 2K / 1K.
fn badge(studio: &mut Studio, a: &Asset) -> Option<&'static str> {
    if a.want == Want::Film {
        return Some("FILM");
    }
    if matches!(a.want, Want::Music | Want::Video | Want::Record) {
        return None;
    }
    if a.want != Want::Picture {
        return Some("3D");
    }
    let lib = studio.runner.library();
    let pic = lib.abs(a, a.current(Step::Picture)?);
    *studio.gallery.badges.entry(pic.clone()).or_insert_with(|| {
        let clear = artlab_core::provenance::Record::read(&pic).is_some_and(|r| {
            matches!(r.settings["transparent"].as_str(), Some("CutOut" | "Qwen"))
                || matches!(r.settings["tool"].as_str(), Some("cutout" | "extract"))
        });
        if clear {
            return Some("RGBA");
        }
        let (w, h) = artlab_geo::picture::dimensions(&pic).ok()?;
        Some(if w as u64 * h as u64 > 2 * 1024 * 1024 { "2K" } else { "1K" })
    })
}

/// The right panel in either mode: Gallery, and the mode's own second tab (3D: every step's Versions; Image:
/// Versions, how each version of the picture on the canvas was made).
pub fn panel(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context) {
    use crate::image_studio::GalleryTab;
    use crate::state::AssetsTab;
    theme::panel_frame().inner_margin(egui::Margin::same(12)).show(ui, |ui| {
        ui.set_min_size(ui.available_size());
        let gallery = format!("{}  Gallery", icon::SQUARES_FOUR);
        let second = match studio.mode {
            Mode::ThreeD => {
                let versions = format!("{}  Versions", icon::CLOCK_COUNTER_CLOCKWISE);
                theme::tabs(ui, &mut studio.assets_tab, &[(AssetsTab::Assets, &gallery), (AssetsTab::Versions, &versions)]);
                studio.assets_tab == AssetsTab::Versions
            }
            Mode::Image => {
                let versions = format!("{}  Versions", icon::CLOCK_COUNTER_CLOCKWISE);
                theme::tabs(ui, &mut studio.pics.tab, &[(GalleryTab::Gallery, &gallery), (GalleryTab::Versions, &versions)]);
                studio.pics.tab == GalleryTab::Versions
            }
            Mode::Music => {
                let versions = format!("{}  Versions", icon::CLOCK_COUNTER_CLOCKWISE);
                theme::tabs(ui, &mut studio.music.tab, &[(GalleryTab::Gallery, &gallery), (GalleryTab::Versions, &versions)]);
                studio.music.tab == GalleryTab::Versions
            }
            Mode::Video => {
                let versions = format!("{}  Versions", icon::CLOCK_COUNTER_CLOCKWISE);
                theme::tabs(ui, &mut studio.video.tab, &[(GalleryTab::Gallery, &gallery), (GalleryTab::Versions, &versions)]);
                studio.video.tab == GalleryTab::Versions
            }
        };
        ui.add_space(8.0);
        match (second, studio.mode) {
            (false, _) => grid(ui, studio, viewer, ctx),
            (true, Mode::ThreeD) => crate::ws::assets::versions(ui, studio, viewer),
            (true, Mode::Image) => crate::image_studio::versions(ui, studio, ctx),
            (true, Mode::Music) => crate::music_studio::versions(ui, studio, ctx),
            (true, Mode::Video) => crate::video_studio::versions(ui, studio, ctx),
        }
    });
}

/// The Gallery tab: search, groups, import, cards.
pub fn grid(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context) {
    ui.horizontal(|ui| {
        let w = ui.available_width() - 74.0;
        ui.allocate_ui(vec2(w, 0.0), |ui| {
            theme::text_box(ui, &mut studio.gallery.search, &format!("{}  Search names and words", icon::MAGNIFYING_GLASS), 1);
        });
        if theme::icon_button(ui, icon::ARROWS_CLOCKWISE, false, "Read the library folder again").clicked() {
            studio.gallery.badges.clear();
            studio.refresh_assets();
        }
        let on = studio.show_hidden;
        let (glyph, hint) = if on {
            (icon::EYE, "Hide the hidden assets again (Ctrl+H). The words and pictures in the tools are cleared too")
        } else {
            (icon::EYE_SLASH, "Show hidden assets. What you make while they are shown is hidden too")
        };
        if theme::icon_button(ui, glyph, on, hint).clicked() {
            crate::hidden::show(studio, viewer, ctx, !on);
        }
    });
    if studio.show_hidden {
        ui.label(RichText::new("Hidden assets are shown. What you make or change now is hidden too.").size(11.5).color(*ACCENT));
        if !studio.runner.vault().exists
            && artlab_pipeline::vault_supported()
            && theme::link(ui, icon::LOCK_KEY, "Encrypt them with a password…", true).clicked()
        {
            crate::setup::open_at(studio, crate::setup::Page::Hidden);
        }
    }
    let music = studio.mode == Mode::Music;
    let video = studio.mode == Mode::Video;
    let in_films = video && studio.video.tool == crate::video_studio::VideoPanel::Films;
    // Music lists music only; Video lists videos/films (and in Films also pictures and music to add onto tracks).
    if (music || (video && !in_films)) && matches!(studio.gallery.group, Group::Characters | Group::Props | Group::Pictures) {
        studio.gallery.group = Group::All;
    }
    if !music && !in_films && matches!(studio.gallery.group, Group::Records | Group::Songs) {
        studio.gallery.group = Group::All;
    }
    if in_films && studio.gallery.group == Group::Records {
        studio.gallery.group = Group::All;
    }
    if !video && matches!(studio.gallery.group, Group::Films | Group::Videos) {
        studio.gallery.group = Group::All;
    }
    let all_boards = boards(&studio.assets);
    ui.add_space(2.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
        let mut chips = vec![(Group::All, "All".to_string())];
        if !music && !video {
            chips.extend([(Group::Characters, "Characters".into()), (Group::Props, "Props".into()), (Group::Pictures, "Pictures".into())]);
        }
        if music {
            chips.extend([(Group::Records, "Records".into()), (Group::Songs, "Songs".into())]);
        }
        if in_films {
            chips.extend([
                (Group::Films, "Films".into()),
                (Group::Videos, "Videos".into()),
                (Group::Pictures, "Pictures".into()),
                (Group::Songs, "Music".into()),
            ]);
        } else if video {
            chips.extend([(Group::Films, "Films".into()), (Group::Videos, "Videos".into())]);
        }
        chips.extend(all_boards.iter().map(|b| (Group::Board(b.clone()), b.clone())));
        for (g, label) in chips {
            if theme::chip(ui, &label, studio.gallery.group == g).clicked() {
                studio.gallery.group = g;
            }
        }
        let r = theme::chip(ui, &format!("{} Board", icon::PLUS), false).on_hover_text("A new board, with the open asset on it");
        egui::Popup::menu(&r).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
            ui.set_min_width(220.0);
            ui.label(theme::weak("Name of the new board"));
            let t = ui.add(egui::TextEdit::singleline(&mut studio.gallery.new_board).hint_text("e.g. Tavern props"));
            t.request_focus();
            let name = studio.gallery.new_board.trim().to_string();
            let open = open_asset(studio);
            let go = ui.add_enabled(!name.is_empty() && open.is_some(), egui::Button::new("Make it")).clicked()
                || (t.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) && !name.is_empty() && open.is_some());
            if open.is_none() {
                ui.label(theme::weak("Open an asset or a picture first: it goes on the new board."));
            }
            if go && let Some(id) = open {
                set_board(studio, &id, &name, true);
                studio.gallery.group = Group::Board(name);
                studio.gallery.new_board.clear();
                ui.close();
            }
        });
    });
    ui.add_space(4.0);
    let image = studio.mode == Mode::Image;
    let (text, purpose, hint) = if image {
        ("Import pictures · or drop them anywhere", FilePurpose::ImportPictures, "Bring pictures of yours in as picture assets")
    } else if video {
        (
            "Import videos · or drop them anywhere",
            FilePurpose::ImportVideos,
            "Bring videos of yours in: extend, upscale, trim and finish them, or use them as references",
        )
    } else {
        (
            "Import a picture to make 3D from",
            FilePurpose::CreatePicture,
            "Start a prop, sheet or character from a picture of yours (Create)",
        )
    };
    if !music && theme::link(ui, icon::UPLOAD_SIMPLE, text, true).on_hover_text(hint).clicked() {
        crate::ui::pick_file(studio, purpose);
    }
    ui.add_space(4.0);

    let group = studio.gallery.group.clone();
    let search = studio.gallery.search.clone();
    let list: Vec<(Asset, Option<PathBuf>)> = studio
        .assets
        .iter()
        .filter(|a| {
            let mode_ok = if in_films {
                matches!(a.want, Want::Film | Want::Video | Want::Picture | Want::Music)
            } else {
                matches!(a.want, Want::Music | Want::Record) == music && matches!(a.want, Want::Video | Want::Film) == video
            };
            group.holds(a) && found(a, &search) && mode_ok
        })
        .map(|a| {
            let file = if a.want == Want::Music {
                music_file(studio, a)
            } else if a.want == Want::Film {
                crate::video_studio::films::poster_of(studio, a)
            } else if a.want == Want::Video {
                video_file(studio, a)
            } else {
                card_picture(studio, a)
            };
            (a.clone(), file)
        })
        // Image shows pictures: a 3D asset without one has nothing to open there.
        .filter(|(a, p)| !image || a.want == Want::Picture || p.is_some())
        .collect();
    if list.is_empty() {
        let empty = if !search.trim().is_empty() || group != Group::All {
            "Nothing matches."
        } else if music {
            "No music yet. Generate some on the left."
        } else if video {
            "No videos yet. Generate one on the left, or import one."
        } else if image {
            "No pictures yet. Generate some on the left."
        } else {
            "Nothing yet. Make something on the left."
        };
        ui.label(theme::weak(empty));
        return;
    }
    let gap = 8.0;
    let w = ((ui.available_width() - gap - 4.0) / 2.0).floor();
    let open = open_asset(studio);
    // The covers of the records songs are on, for their cards.
    let mut covers: HashMap<artlab_core::AssetId, PathBuf> = HashMap::new();
    if music {
        for r in studio.assets.iter().filter(|a| a.want == Want::Record) {
            let Some(cover) = crate::music_studio::cover_of(studio, r) else { continue };
            for s in r.record.iter().flat_map(|r| r.song_ids()) {
                covers.entry(s.to_string()).or_insert_with(|| cover.clone());
            }
        }
    }
    let row_h = w + 38.0;
    let total_rows = list.len().div_ceil(2);
    egui::ScrollArea::vertical().id_salt("gallery").auto_shrink([false, false]).show_rows(ui, row_h + gap, total_rows, |ui, range| {
        for r_idx in range {
            let start = r_idx * 2;
            let row = &list[start..(start + 2).min(list.len())];
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for (a, pic) in row {
                    card(ui, studio, viewer, ctx, a, pic.as_ref(), w, open.as_deref(), &all_boards, covers.get(&a.id));
                }
            });
            ui.add_space(gap);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn card(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    viewer: &mut ViewerState,
    ctx: &egui::Context,
    a: &Asset,
    pic: Option<&PathBuf>,
    w: f32,
    open_id: Option<&str>,
    all_boards: &[String],
    record_cover: Option<&PathBuf>,
) {
    let open = open_id == Some(a.id.as_str());
    let (r, resp) = ui.allocate_exact_size(vec2(w, w + 38.0), Sense::click());
    ui.painter().rect_filled(r, 10, if resp.hovered() { *CARD_HI } else { *CARD });
    let img = egui::Rect::from_min_size(r.min + vec2(4.0, 4.0), vec2(w - 8.0, w - 8.0));
    let in_films = studio.mode == Mode::Video && studio.video.tool == crate::video_studio::VideoPanel::Films;
    if a.want == Want::Music {
        music_card(ui, studio, ctx, &a.id, pic, img, in_films);
        if let Some(c) = record_cover {
            let r = egui::Rect::from_min_size(egui::pos2(img.max.x - 34.0, img.min.y + 5.0), vec2(29.0, 29.0));
            crate::music_studio::cover_in(ui, studio, ctx, Some(c), r, 128);
        }
    } else if a.want == Want::Record {
        crate::music_studio::cover_in(ui, studio, ctx, pic, img, 256);
    } else if a.want == Want::Video {
        video_card(ui, studio, ctx, pic, img);
    } else if a.want == Want::Film {
        match pic.and_then(|p| thumb(ctx, &mut studio.textures, p, 256)) {
            Some(t) => {
                crate::ui::picture_in(ui, &t, img, false);
            }
            None => {
                ui.painter().rect_filled(img, 8, theme::FILM_BG);
                ui.painter().text(img.center(), Align2::CENTER_CENTER, icon::FILM_STRIP, egui::FontId::proportional(24.0), *TEXT3);
            }
        }
    } else {
        match pic.and_then(|p| thumb(ctx, &mut studio.textures, p, 256)) {
            Some(t) => {
                crate::ui::picture_in(ui, &t, img, false);
            }
            None => {
                ui.painter().text(img.center(), Align2::CENTER_CENTER, icon::IMAGE, egui::FontId::proportional(22.0), *TEXT3);
            }
        }
    }
    let busy = studio.active_task(&a.id).is_some();
    if busy {
        ui.painter().circle_filled(img.right_top() + vec2(-10.0, 10.0), 5.0, theme::EMBER);
    }
    if a.hidden {
        let mark = egui::Rect::from_min_size(img.left_bottom() + vec2(6.0, -28.0), vec2(24.0, 22.0));
        ui.painter().rect_filled(mark, 5, theme::shade(200));
        ui.painter().text(mark.center(), Align2::CENTER_CENTER, icon::EYE_SLASH, egui::FontId::proportional(13.0), theme::OVER);
    }
    let stems_status = (a.want == Want::Music).then(|| a.stems_status()).flatten();
    let voice_info = (a.want == Want::Music)
        .then(|| pic.and_then(|p| studio.meta.record(p)).and_then(|r| crate::music_studio::voice_convert_info(&r.settings)))
        .flatten();
    let mut bottom_left_x = if a.hidden { 34.0 } else { 6.0 };
    if let Some(st) = &stems_status {
        let (label, ink, border) = match st {
            artlab_core::StemsStatus::Current { count, .. } => (format!("{} {count}", icon::ARROWS_SPLIT), theme::OVER, None),
            artlab_core::StemsStatus::Outdated { .. } => {
                (format!("{} Outdated", icon::ARROWS_SPLIT), theme::OVER_WARN, Some(theme::OVER_WARN))
            }
        };
        let g = ui.painter().layout_no_wrap(label, egui::FontId::proportional(10.0), ink);
        let pill = egui::Rect::from_min_size(img.left_bottom() + vec2(bottom_left_x, -26.0), g.size() + vec2(10.0, 6.0));
        ui.painter().rect_filled(pill, 5, theme::shade(215));
        if let Some(bc) = border {
            ui.painter().rect_stroke(pill, 5, Stroke::new(1.0, bc), egui::StrokeKind::Inside);
        }
        ui.painter().galley(pill.min + vec2(5.0, 3.0), g, ink);
        bottom_left_x += pill.width() + 4.0;
    }
    if voice_info.is_some() {
        let g = ui.painter().layout_no_wrap(icon::MICROPHONE.to_string(), egui::FontId::proportional(10.5), theme::OVER);
        let sz = g.size() + vec2(10.0, 6.0);
        let play_left = img.max.x - if in_films { 88.0 } else { 38.0 };
        let pos = if img.min.x + bottom_left_x + sz.x <= play_left {
            img.left_bottom() + vec2(bottom_left_x, -26.0)
        } else {
            img.min + vec2(6.0, 30.0)
        };
        let pill = egui::Rect::from_min_size(pos, sz);
        ui.painter().rect_filled(pill, 5, theme::shade(215));
        ui.painter().galley(pill.min + vec2(5.0, 3.0), g, theme::OVER);
    }
    if let Some(b) = badge(studio, a) {
        let g = ui.painter().layout_no_wrap(b.to_string(), egui::FontId::proportional(10.5), theme::OVER);
        let lab = egui::Rect::from_min_size(img.min + vec2(6.0, 6.0), g.size() + vec2(10.0, 6.0));
        ui.painter().rect_filled(lab, 5, theme::shade(200));
        ui.painter().galley(lab.min + vec2(5.0, 3.0), g, theme::OVER);
    }
    ui.painter().text(egui::pos2(r.min.x + 8.0, r.max.y - 26.0), Align2::LEFT_CENTER, truncate(&a.name, 20), theme::medium(12.0), *TEXT);
    let (sub, colour) = if a.want == Want::Record {
        (a.record.as_ref().map(crate::music_studio::record_line).unwrap_or_default(), if busy { *ACCENT } else { *TEXT3 })
    } else if a.want == Want::Film {
        (a.film.as_ref().map(crate::video_studio::films::film_line).unwrap_or_default(), if busy { *ACCENT } else { *TEXT3 })
    } else if matches!(a.want, Want::Picture | Want::Music | Want::Video) {
        let step = match a.want {
            Want::Music => Step::Music,
            Want::Video => Step::Video,
            _ => Step::Picture,
        };
        let n = a.step(step).map_or(0, |s| s.versions.len());
        let failed = n == 0 && a.status_line().starts_with("Stopped");
        if failed {
            let what = match a.want {
                Want::Music => "music",
                Want::Video => "video",
                _ => "picture",
            };
            (format!("Stopped · no {what}"), *theme::BAD)
        } else if let Some(st) = &stems_status {
            match st {
                artlab_core::StemsStatus::Current { count, .. } => {
                    if let Some(vc) = &voice_info {
                        (format!("{n} ver · {} {}", icon::MICROPHONE, vc.voice_name), if busy { *ACCENT } else { *TEXT3 })
                    } else {
                        (format!("{n} ver · {count} stems"), if busy { *ACCENT } else { *TEXT3 })
                    }
                }
                artlab_core::StemsStatus::Outdated { .. } => {
                    (format!("{n} ver · stems outdated"), if busy { *ACCENT } else { *theme::WARN })
                }
            }
        } else if let Some(vc) = &voice_info {
            (format!("{n} ver · {} {}", icon::MICROPHONE, vc.voice_name), if busy { *ACCENT } else { *TEXT3 })
        } else {
            (format!("{n} version{}", if n == 1 { "" } else { "s" }), if busy { *ACCENT } else { *TEXT3 })
        }
    } else {
        let status = a.status_line();
        let colour = if status.starts_with("Stopped") {
            *theme::BAD
        } else if busy {
            *ACCENT
        } else {
            *TEXT3
        };
        (format!("{} · {status}", a.want.label()), colour)
    };
    ui.painter().text(
        egui::pos2(r.min.x + 8.0, r.max.y - 11.0),
        Align2::LEFT_CENTER,
        truncate(&sub, 26),
        egui::FontId::proportional(10.5),
        colour,
    );
    if open {
        ui.painter().rect_stroke(r, 10, Stroke::new(1.5, *ACCENT), egui::StrokeKind::Inside);
    }
    let hover = if a.want == Want::Record {
        crate::music_studio::record_told(a)
    } else if a.want == Want::Film {
        crate::video_studio::films::film_told(a)
    } else {
        let mut s = if a.description.is_empty() { a.name.clone() } else { a.description.clone() };
        if let Some(vc) = &voice_info {
            s.push_str(&format!("\nVoice converted: {} ({})", vc.voice_name, vc.detail()));
        }
        if let Some(st) = &stems_status {
            match st {
                artlab_core::StemsStatus::Current { number, count, .. } => {
                    s.push_str(&format!("\nSeparated audio: {count} stems (v{number})"));
                }
                artlab_core::StemsStatus::Outdated { from_number, current_number, count, .. } => {
                    s.push_str(&format!("\nSeparated audio outdated: {count} stems from v{from_number} (current is v{current_number})"));
                }
            }
        }
        s
    };
    let resp = resp.on_hover_text(hover);
    // In Video › Films, draw a one-click "+ Add" button on Video, Picture and Music cards to append directly onto the film's timeline.
    let mut quick_add_to_film = false;
    if in_films && matches!(a.want, Want::Video | Want::Picture | Want::Music) {
        let add_r = egui::Rect::from_min_max(egui::pos2(img.max.x - 54.0, img.max.y - 24.0), img.max - vec2(4.0, 4.0));
        let ar = ui.interact(add_r, ui.id().with(("film-add", &a.id)), Sense::click());
        ui.painter().rect_filled(add_r, 5, if ar.hovered() { theme::EMBER_HI } else { theme::EMBER });
        ui.painter().text(add_r.center(), Align2::CENTER_CENTER, "+ Add", theme::semibold(10.5), theme::ON_EMBER);
        if ar.on_hover_text("Add directly onto the open film's timeline").clicked() {
            quick_add_to_film = true;
        }
    }
    if quick_add_to_film {
        crate::video_studio::films::add_asset_to_film(studio, a);
    } else if resp.clicked() {
        match studio.mode {
            Mode::ThreeD => crate::ui::select(studio, viewer, a),
            Mode::Image => crate::image_studio::show_picture(studio, &a.id, None),
            Mode::Music if a.want == Want::Record => crate::music_studio::show_record(studio, &a.id),
            Mode::Music => {
                crate::music_studio::show_music(studio, &a.id, None);
                // A record's page has no player for one song and its versions.
                if studio.music.tool == crate::music_studio::MusicTool::Records {
                    studio.music.tool = crate::music_studio::MusicTool::Generate;
                } else if studio.music.tool == crate::music_studio::MusicTool::Separate {
                    studio.music.separate.external = None;
                    studio.music.separate.show_source = false;
                }
            }
            Mode::Video if a.want == Want::Film => crate::video_studio::films::show_film(studio, &a.id),
            Mode::Video if in_films => {}
            Mode::Video => crate::video_studio::show_video(studio, &a.id, None),
        }
    }
    let mut delete = false;
    let mut hide = false;
    resp.context_menu(|ui| {
        ui.set_min_width(220.0);
        if studio.mode == Mode::Image
            && let Some(p) = pic.filter(|_| a.want == Want::Picture || a.current(Step::Picture).is_some())
        {
            let file = if a.want == Want::Picture { p.clone() } else { studio.runner.library().abs(a, a.current(Step::Picture).unwrap()) };
            if ui.button(format!("{}  Use in Compose", icon::STACK)).clicked() {
                crate::image_studio::add_to_compose(studio, file.clone(), &a.name);
                ui.close();
            }
            if ui.button(format!("{}  Save as art style…", icon::PALETTE)).clicked() {
                crate::image_studio::save_picture_as_style(studio, file, Some(a.id.clone()), &a.name);
                ui.close();
            }
        }
        // From Image and 3D: the picture in use as a video's first frame (Video › Generate).
        if matches!(studio.mode, Mode::Image | Mode::ThreeD)
            && let Some(rel) = a.current(Step::Picture)
            && ui
                .button(format!("{}  Make video", icon::FILM_SLATE))
                .on_hover_text(crate::video_studio::MAKE_VIDEO)
                .clicked()
        {
            let file = studio.runner.library().abs(a, rel);
            crate::video_studio::make_video(studio, file);
            ui.close();
        }
        if a.want == Want::Music {
            record_menu(ui, studio, a);
        }
        if a.want == Want::Record {
            use crate::music_studio as music;
            if ui.button(format!("{}  New song for it", icon::PLUS)).clicked() {
                music::new_song(studio, &a.id);
                ui.close();
            }
            if ui.button(format!("{}  Make a cover…", icon::IMAGE)).clicked() {
                music::show_record(studio, &a.id);
                studio.music.records.page = music::Page::Cover;
                ui.close();
            }
            if ui.button(format!("{}  Save the record…", icon::FLOPPY_DISK)).clicked() {
                music::show_record(studio, &a.id);
                music::save_record(studio, &a.id);
                ui.close();
            }
        }
        // From Music: the song as a video's reference or soundtrack.
        if a.want == Want::Music
            && let Some(p) = pic
            && ui
                .button(format!("{}  Use in a video", icon::FILM_SLATE))
                .on_hover_text("Video › References: a video made to this song")
                .clicked()
        {
            crate::video_studio::add_media(studio, crate::video_studio::Slot::Reference, p.clone(), &a.name);
            studio.video.tool = crate::video_studio::VideoPanel::References;
            crate::image_studio::set_mode(studio, Mode::Video);
            ui.close();
        }
        if a.want == Want::Film {
            if ui.button(format!("{}  Open film", icon::FILM_STRIP)).clicked() {
                crate::video_studio::films::show_film(studio, &a.id);
                ui.close();
            }
            if ui.button(format!("{}  Render film…", icon::FLOPPY_DISK)).clicked() {
                crate::video_studio::films::show_film(studio, &a.id);
                crate::video_studio::films::open_render(studio);
                ui.close();
            }
        }
        if matches!(a.want, Want::Video | Want::Picture | Want::Music) {
            let film_lbl = if studio.video.films.open.is_some() { "Add to open film" } else { "Start a film with this" };
            if ui.button(format!("{}  {film_lbl}", icon::FILM_STRIP)).clicked() {
                crate::video_studio::films::add_asset_to_film(studio, a);
                studio.video.tool = crate::video_studio::VideoPanel::Films;
                crate::image_studio::set_mode(studio, Mode::Video);
                ui.close();
            }
            if studio.video.films.open.is_some() && ui.button(format!("{}  Pin as @ref in film", icon::USERS_THREE)).clicked() {
                crate::video_studio::films::pin_asset_as_ref(studio, a);
                ui.close();
            }
            if a.want == Want::Picture
                && studio.video.films.open.is_some()
                && ui.button(format!("{}  Use as shot Start frame", icon::FILM_SLATE)).clicked()
            {
                crate::video_studio::films::use_asset_as_start_frame(studio, a);
                studio.video.tool = crate::video_studio::VideoPanel::Films;
                crate::image_studio::set_mode(studio, Mode::Video);
                ui.close();
            }
        }
        if a.want == Want::Video && ui.button(format!("{}  Rename…", icon::PENCIL_SIMPLE)).clicked() {
            crate::video_studio::show_video(studio, &a.id, None);
            studio.video.renaming = Some((a.id.clone(), a.name.clone()));
            ui.close();
        }
        if a.want == Want::Music {
            let sep_label = match &stems_status {
                Some(artlab_core::StemsStatus::Outdated { .. }) => "Re-separate stems (outdated)",
                Some(artlab_core::StemsStatus::Current { .. }) => "View separated stems",
                None => "Separate into stems",
            };
            if ui.button(format!("{}  {sep_label}", icon::ARROWS_SPLIT)).clicked() {
                crate::music_studio::show_music(studio, &a.id, None);
                studio.music.separate.external = None;
                studio.music.separate.show_source = false;
                studio.music.tool = crate::music_studio::MusicTool::Separate;
                crate::image_studio::set_mode(studio, Mode::Music);
                ui.close();
            }
            if stems_status.is_some() && ui.button(format!("{}  Convert voice", icon::MICROPHONE)).clicked() {
                crate::music_studio::open_voice_convert(studio, &a.id, None);
                crate::image_studio::set_mode(studio, Mode::Music);
                ui.close();
            }
        }
        if a.want == Want::Music && ui.button(format!("{}  Rename…", icon::PENCIL_SIMPLE)).clicked() {
            // Renamed in the player's header, where the name is shown.
            crate::music_studio::show_music(studio, &a.id, None);
            studio.music.renaming = Some((a.id.clone(), a.name.clone()));
            ui.close();
        }
        if ui.button(format!("{}  Open folder", icon::FOLDER_OPEN)).clicked() {
            crate::ui::open_path(&studio.runner.library().dir(&a.id));
            ui.close();
        }
        let (glyph, text, hint) = if a.hidden {
            (icon::EYE, "Stop hiding", "Shown in the Gallery and the pickers again, always")
        } else {
            (
                icon::EYE_SLASH,
                "Hide",
                if studio.runner.vault().exists {
                    "Out of the Gallery and every picker, and encrypted, until the eye above shows hidden assets"
                } else {
                    "Out of the Gallery and every picker until the eye above shows hidden assets. Only in artlab: its files stay in the library folder, unless you set a password (Setup › Hidden assets)"
                },
            )
        };
        if ui.button(format!("{glyph}  {text}")).on_hover_text(hint).clicked() {
            hide = true;
            ui.close();
        }
        crate::merge_split::card_menu_items(ui, studio, a, open_id, busy);
        ui.separator();
        ui.label(theme::weak("On boards"));
        for b in all_boards {
            let mut on = a.boards.contains(b);
            if ui.checkbox(&mut on, b).changed() {
                set_board(studio, &a.id, b, on);
            }
        }
        ui.horizontal(|ui| {
            let t = ui.add(egui::TextEdit::singleline(&mut studio.gallery.new_board).hint_text("New board").desired_width(150.0));
            let name = studio.gallery.new_board.trim().to_string();
            if (ui.add_enabled(!name.is_empty(), egui::Button::new(icon::PLUS)).clicked()
                || (t.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))))
                && !name.is_empty()
            {
                set_board(studio, &a.id, &name, true);
                studio.gallery.new_board.clear();
                ui.close();
            }
        });
        ui.separator();
        let hint = if busy {
            "Busy: wait for its run to finish (or cancel it)"
        } else if a.want == Want::Record {
            "The record and its covers; its songs stay"
        } else if a.want == Want::Film {
            "The film and its rendered cuts; its shots and music stay"
        } else if studio.runner.library().encrypted(&a.id) {
            "Every picture, model and version of it, into the encrypted trash (Setup › Hidden assets)"
        } else {
            "Every picture, model and version of it; restore it from the desktop trash"
        };
        if ui
            .add_enabled(!busy, egui::Button::new(RichText::new(format!("{}  Move to the trash…", icon::TRASH)).color(*TEXT2)))
            .on_hover_text(hint)
            .clicked()
        {
            delete = true;
            ui.close();
        }
    });
    if delete {
        crate::ui::ask_delete(studio, a, None);
    }
    if hide {
        crate::hidden::set(studio, viewer, ctx, a, !a.hidden);
    }
}

/// "On a record": the records with a tick on those that have the song, a single of it, a new record with it.
fn record_menu(ui: &mut egui::Ui, studio: &mut Studio, song: &Asset) {
    let records: Vec<(String, String, bool)> = crate::music_studio::all_records(studio)
        .map(|r| (r.id.clone(), r.name.clone(), r.record.as_ref().is_some_and(|i| i.holds(&song.id))))
        .collect();
    ui.menu_button(format!("{}  On a record", icon::VINYL_RECORD), |ui| {
        ui.set_min_width(240.0);
        egui::ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
            for (id, name, mut on) in records {
                if ui.checkbox(&mut on, truncate(&name, 30)).changed() {
                    crate::music_studio::put(studio, &id, &song.id, on);
                }
            }
        });
        ui.separator();
        if ui
            .button(format!("{}  New single from this song", icon::MUSIC_NOTES))
            .on_hover_text("A single named after it, with the artist and style of the record it is on")
            .clicked()
        {
            crate::music_studio::single_from(studio, song);
            ui.close();
        }
        if ui.button(format!("{}  New record…", icon::PLUS)).clicked() {
            crate::music_studio::new_record(studio, Some(song.id.clone()));
            ui.close();
        }
    });
}

/// A video card: the version in use as its poster, with its length and a play mark (a click opens it in the player).
fn video_card(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, file: Option<&PathBuf>, img: egui::Rect) {
    ui.painter().rect_filled(img, 8, *theme::PANEL);
    let Some(file) = file else {
        ui.painter().text(img.center(), Align2::CENTER_CENTER, icon::FILM_SLATE, egui::FontId::proportional(22.0), *TEXT3);
        return;
    };
    match crate::video_studio::poster(file).and_then(|p| thumb(ctx, &mut studio.textures, &p, 256)) {
        Some(t) => {
            crate::ui::picture_in(ui, &t, img, false);
        }
        None => {
            ui.painter().text(img.center(), Align2::CENTER_CENTER, icon::FILM_STRIP, egui::FontId::proportional(22.0), *TEXT3);
        }
    }
    let len = *studio
        .gallery
        .lengths
        .entry(file.clone())
        .or_insert_with(|| artlab_core::provenance::Record::read(file).and_then(|r| r.settings["seconds"].as_f64()));
    let text = match len {
        Some(s) => format!("{}  {s:.1} s", icon::PLAY),
        None => icon::PLAY.to_string(),
    };
    let g = ui.painter().layout_no_wrap(text, egui::FontId::proportional(10.5), theme::OVER);
    let lab = egui::Rect::from_min_size(img.min + vec2(6.0, 6.0), g.size() + vec2(10.0, 6.0));
    ui.painter().rect_filled(lab, 5, theme::shade(200));
    ui.painter().galley(lab.min + vec2(5.0, 3.0), g, theme::OVER);
}

/// A music card: the version in use as a waveform (click or drag on it to play from there), its length in the
/// corner, a play button over it.
fn music_card(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    asset: &str,
    file: Option<&PathBuf>,
    img: egui::Rect,
    in_films: bool,
) {
    ui.painter().rect_filled(img, 8, *theme::PANEL);
    let Some(file) = file else {
        ui.painter().text(img.center(), Align2::CENTER_CENTER, icon::MUSIC_NOTES, egui::FontId::proportional(22.0), *TEXT3);
        return;
    };
    let Some(w) = studio.music.waves.ready(file, ctx) else { return };
    let state = studio.music.player.state();
    let here = state.file.as_deref() == Some(file.as_path());
    let played = (here && w.seconds > 0.0).then(|| (state.pos / w.seconds) as f32);
    let band = egui::Rect::from_center_size(img.center(), vec2(img.width() - 16.0, img.height() * 0.55));
    crate::music_studio::wave::draw(ui.painter(), band, &w.peaks, played, *ACCENT, theme::faded(*TEXT2, 0.8));
    // Click or drag on the waveform: play from there (and open the song in the player).
    let seek = ui.interact(band, ui.id().with(("card-seek", file)), Sense::click_and_drag());
    let t_of = |x: f32| ((x - band.min.x) / band.width()).clamp(0.0, 1.0) as f64 * w.seconds;
    if let Some(p) = seek.hover_pos() {
        ui.painter().line_segment([egui::pos2(p.x, band.min.y), egui::pos2(p.x, band.max.y)], Stroke::new(1.0, *TEXT2));
        let g = ui.painter().layout_no_wrap(artlab_pipeline::music::clock(t_of(p.x)), egui::FontId::proportional(10.0), theme::OVER);
        let at = egui::pos2((p.x + 4.0).min(band.max.x - g.size().x), band.min.y - g.size().y - 2.0);
        ui.painter().rect_filled(egui::Rect::from_min_size(at - vec2(2.0, 1.0), g.size() + vec2(4.0, 2.0)), 3, theme::shade(200));
        ui.painter().galley(at, g, theme::OVER);
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if (seek.clicked() || seek.dragged())
        && let Some(p) = seek.interact_pointer_pos()
    {
        studio.music.player.play_from(file, t_of(p.x));
        crate::music_studio::show_music(studio, asset, None);
    }
    let len = artlab_pipeline::music::clock(w.seconds);
    let g = ui.painter().layout_no_wrap(len, egui::FontId::proportional(10.5), theme::OVER);
    let lab = egui::Rect::from_min_size(img.min + vec2(6.0, 6.0), g.size() + vec2(10.0, 6.0));
    ui.painter().rect_filled(lab, 5, theme::shade(200));
    ui.painter().galley(lab.min + vec2(5.0, 3.0), g, theme::OVER);
    // Play or pause straight from the card (shifted left of "+ Add" when in Films).
    let play_center = if in_films { egui::pos2(img.max.x - 72.0, img.max.y - 16.0) } else { img.right_bottom() - vec2(20.0, 20.0) };
    let radius = if in_films { 12.0 } else { 14.0 };
    let b = egui::Rect::from_center_size(play_center, vec2(radius * 2.0, radius * 2.0));
    let resp = ui.interact(b, ui.id().with(("card-play", file)), Sense::click());
    let playing = here && state.playing;
    ui.painter().circle_filled(b.center(), radius, if resp.hovered() { theme::EMBER } else { theme::shade(200) });
    let glyph = if playing { icon::PAUSE } else { icon::PLAY };
    ui.painter().text(
        b.center(),
        Align2::CENTER_CENTER,
        glyph,
        egui::FontId::proportional(if in_films { 12.5 } else { 14.0 }),
        theme::OVER,
    );
    if resp.on_hover_text(if playing { "Pause" } else { "Play" }).clicked() {
        studio.music.player.toggle(file);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use artlab_core::Settings;
    use artlab_core::plan::Have;

    #[test]
    fn films_gallery_card_only_adds_via_plus_add_button() {
        let dir = tempfile::tempdir().unwrap();
        let s = Settings { library_dir: dir.path().join("lib"), models_dir: dir.path().join("models"), ..Default::default() };
        let cfg = dir.path().join("settings.json");
        s.save_to(&cfg).unwrap();
        let mut studio = Studio::for_test(cfg).unwrap();
        studio.mode = Mode::Video;
        studio.video.tool = crate::video_studio::VideoPanel::Films;

        crate::video_studio::films::create_new(&mut studio, "Gallery Click Test");
        let pic = studio.runner.library().create(Have::Idea, Want::Picture, "Still", "", 0, vec![Step::Picture]).unwrap();
        studio.refresh_assets();
        let clips_before = studio.video.films.info.clips.len();

        let ctx = egui::Context::default();
        theme::apply(&ctx);
        let mut viewer = ViewerState::default();
        let mut card_rect = egui::Rect::NOTHING;

        let run = |studio: &mut Studio, viewer: &mut ViewerState, events: Vec<egui::Event>, out_r: &mut egui::Rect| {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, vec2(400.0, 400.0))),
                events,
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                let start = ui.cursor().min;
                card(ui, studio, viewer, &ctx, &pic, None, 140.0, None, &[], None);
                *out_r = egui::Rect::from_min_size(start, vec2(140.0, 178.0));
            });
            out.textures_delta.clear();
        };

        let click = |studio: &mut Studio, viewer: &mut ViewerState, pos: egui::Pos2, out_r: &mut egui::Rect| {
            run(studio, viewer, vec![egui::Event::PointerMoved(pos)], out_r);
            run(
                studio,
                viewer,
                vec![
                    egui::Event::PointerMoved(pos),
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                out_r,
            );
            run(
                studio,
                viewer,
                vec![
                    egui::Event::PointerMoved(pos),
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                out_r,
            );
        };

        run(&mut studio, &mut viewer, Vec::new(), &mut card_rect);
        // Click the card body (top-left of image area, well away from "+ Add").
        let body_pos = card_rect.min + vec2(30.0, 30.0);
        click(&mut studio, &mut viewer, body_pos, &mut card_rect);
        assert_eq!(studio.video.films.info.clips.len(), clips_before, "clicking the card body must not add to film tracks");

        // Click the "+ Add" button in the bottom-right of the card image area.
        let img = egui::Rect::from_min_size(card_rect.min + vec2(4.0, 4.0), vec2(132.0, 132.0));
        let add_pos = egui::pos2(img.max.x - 24.0, img.max.y - 12.0);
        click(&mut studio, &mut viewer, add_pos, &mut card_rect);
        assert_eq!(studio.video.films.info.clips.len(), clips_before + 1, "clicking '+ Add' must add the asset to film tracks");
    }
}
