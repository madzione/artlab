//! Music › Records › Suggest songs (docs/music-studio.md#records): the prompt helper thinks up songs for the record, names and wording
//! only. Untick, change or swap single ones; then they are made, or go on the record as planned songs to be made later.

use artlab_core::Asset;
use artlab_core::records::{RecordSong, SongPlan};
use artlab_engines::audiocpp::{self, MAX_SECONDS, MIN_SECONDS};
use artlab_pipeline::{MUSIC_LANGUAGES, MusicBrief, MusicJob, RecordBrief, WordsJob, WordsTask};
use bevy_egui::egui;
use egui::{Align2, Color32, FontId, Rect, RichText, Sense, Stroke, pos2, vec2};

use super::record_page::{ROW, song_line};
use super::records::{Page, back, cover_in, cover_of, line, open, rows};
use crate::fresh::What;
use crate::state::{HelperFor, Studio, TaskState};
use crate::theme::{self, ACCENT, LINE, PANEL, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::ui::truncate;

/// Whether the new songs are sung.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Sung {
    None,
    All,
    #[default]
    Mixed,
}

#[derive(Debug, Clone)]
pub struct Idea {
    pub on: bool,
    pub plan: SongPlan,
}

#[derive(Debug, Clone)]
pub struct ListForm {
    pub about: String,
    pub count: u32,
    pub seconds: f32,
    pub sung: Sung,
    pub language: String,
    pub ideas: Vec<Idea>,
    /// The one another idea was asked for; None: the whole list.
    pub swap: Option<usize>,
}

impl Default for ListForm {
    fn default() -> Self {
        Self { about: String::new(), count: 5, seconds: 150.0, sung: Sung::Mixed, language: "auto".into(), ideas: Vec::new(), swap: None }
    }
}

impl ListForm {
    pub(crate) fn start_over(&mut self, what: What) {
        let new = Self::default();
        if what.inputs() {
            (self.about, self.ideas, self.swap) = (new.about, new.ideas, new.swap);
        }
        if what.settings() {
            (self.count, self.seconds, self.sung, self.language) = (new.count, new.seconds, new.sung, new.language);
        }
    }

    /// The helper's songs: a new list, or the one in place of `swap`.
    pub(crate) fn answer(&mut self, songs: Vec<SongPlan>) {
        let mut new =
            songs.into_iter().map(|s| Idea { on: true, plan: SongPlan { seconds: self.seconds, language: self.language.clone(), ..s } });
        match self.swap.take().and_then(|i| self.ideas.get_mut(i)) {
            Some(at) => {
                if let Some(one) = new.next() {
                    // Its length may have been set by hand.
                    let seconds = at.plan.seconds;
                    *at = Idea { plan: SongPlan { seconds, ..one.plan }, ..one };
                }
            }
            None => self.ideas = new.take(self.count as usize).collect(),
        }
    }

    fn picked(&self) -> Vec<SongPlan> {
        self.ideas.iter().filter(|i| i.on && !i.plan.name.trim().is_empty()).map(|i| i.plan.clone()).collect()
    }
}

/// What the helper is asked: a list, or (`swap`) one song beside the others.
fn ask(studio: &Studio, a: &Asset, swap: Option<usize>) -> WordsJob {
    let f = &studio.music.records.list;
    let vocals = match (swap.and_then(|i| f.ideas.get(i)), f.sung) {
        (Some(i), _) => Some(i.plan.vocals),
        (_, Sung::All) => Some(true),
        (_, Sung::None) => Some(false),
        (_, Sung::Mixed) => None,
    };
    let mut brief = RecordBrief::of(&studio.runner.library(), a);
    if swap.is_some() {
        // The one to be replaced too, so it isn't thought up again.
        brief.songs.extend(f.ideas.iter().map(|i| (i.plan.name.clone(), i.plan.words.clone())));
    }
    WordsJob {
        task: WordsTask::TrackList,
        text: f.about.trim().to_string(),
        music: Some(MusicBrief { vocals: vocals != Some(false), seconds: f.seconds, language: f.language.clone(), ..Default::default() }),
        record: Some(RecordBrief { count: if swap.is_some() { 1 } else { f.count }, vocals, ..brief }),
        ..Default::default()
    }
}

pub(super) fn suggest(studio: &mut Studio, swap: Option<usize>) {
    let Some(a) = open(studio) else { return };
    let job = ask(studio, &a, swap);
    studio.music.records.list.swap = swap;
    crate::image_studio::ask_helper(studio, HelperFor::TrackList, job);
}

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let ctx = ctx.clone();
    theme::workspace_panel(
        ui,
        studio,
        icon::PLAYLIST,
        "Track list",
        "The prompt helper thinks up songs for the record: names and what each is like. You keep the ones you want.",
        |ui, s| form(ui, s, &ctx),
        footer,
    );
}

fn form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    back(ui, studio);
    let Some(a) = open(studio) else { return };
    let info = a.record.clone().unwrap_or_default();
    ui.horizontal(|ui| {
        let (r, _) = ui.allocate_exact_size(vec2(44.0, 44.0), Sense::hover());
        let cover = cover_of(studio, &a);
        cover_in(ui, studio, ctx, cover.as_ref(), r, 128);
        ui.vertical(|ui| {
            ui.add_space(4.0);
            ui.label(RichText::new(truncate(&a.name, 32)).font(theme::semibold(13.5)));
            let by = if info.artist.is_empty() { String::new() } else { format!("{} · ", truncate(&info.artist, 22)) };
            ui.label(theme::weak(format!("{by}{}", line(&info))));
        });
    });
    if !crate::image_studio::helper_ready(studio) {
        ui.add_space(6.0);
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(format!("{}  The prompt helper isn't set up", icon::WARNING)).color(*WARN));
            if theme::link(ui, icon::GEAR_SIX, "Open Setup", true).clicked() {
                crate::ui::open_setup(studio);
            }
        });
    }
    ui.add_space(6.0);
    theme::section(ui, "What the record is about");
    let f = &mut studio.music.records.list;
    theme::text_box(
        ui,
        &mut f.about,
        "e.g. one night on the last train through a city that is switching itself off, from dusk to first light",
        4,
    );
    ui.label(theme::weak("Optional. The helper also reads the title, the artist style and the songs already there."));
    ui.add_space(6.0);
    let tw = theme::tile_width(ui, 2);
    ui.horizontal(|ui| {
        theme::tile(ui, tw, "New songs", |ui| theme::stepper(ui, &mut f.count, 1..=14));
        theme::tile(ui, tw, "Length each", |ui| ui.add(length(&mut f.seconds)));
    });
    ui.add_space(6.0);
    theme::section(ui, "Vocals");
    theme::segmented(ui, &mut f.sung, &[(Sung::None, "Instrumental", ""), (Sung::All, "With vocals", ""), (Sung::Mixed, "Mixed", "")]);
    ui.add_space(6.0);
    theme::section(ui, "Language of names and lyrics");
    language(ui, "list-language", &mut f.language, ui.available_width());
    ui.add_space(4.0);
    crate::image_studio::wording_menu(ui, studio, HelperFor::TrackList);
}

/// A length as Generate has it: drag, or type 1:30.
pub(super) fn length(seconds: &mut f32) -> egui::DragValue<'_> {
    egui::DragValue::new(seconds)
        .range(MIN_SECONDS..=MAX_SECONDS)
        .speed(1.0)
        .custom_formatter(|v, _| artlab_pipeline::music::clock(v))
        .custom_parser(super::generate::parse_clock)
}

pub(super) fn language(ui: &mut egui::Ui, id: &str, code: &mut String, width: f32) {
    let shown = if code == "auto" { "Detect".to_string() } else { audiocpp::language_name(code).to_string() };
    egui::ComboBox::from_id_salt(id).selected_text(shown).width(width).show_ui(ui, |ui| {
        ui.selectable_value(code, "auto".to_string(), "Detect");
        for (c, name) in MUSIC_LANGUAGES {
            ui.selectable_value(code, c.to_string(), name);
        }
    });
}

/// The helper's run for the list, if it is still going.
fn thinking(studio: &Studio) -> Option<(artlab_pipeline::TaskId, String)> {
    let h = studio.helper.as_ref().filter(|h| !h.done && h.target == HelperFor::TrackList)?;
    let t = studio.tasks.get(&h.task);
    let text = match t.map(|t| (&t.state, t.progress.as_ref())) {
        Some((TaskState::Queued, _)) | None => "Waiting for the GPU …".to_string(),
        Some((_, Some(p))) => p.phase.clone(),
        Some(_) => "Starting …".into(),
    };
    Some((h.task, text))
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio) {
    if let Some((task, text)) = thinking(studio) {
        ui.horizontal(|ui| {
            ui.add(egui::Spinner::new().size(14.0).color(*ACCENT));
            ui.label(RichText::new(text).size(12.5).color(*ACCENT));
            if theme::link(ui, icon::X, "Stop", true).clicked() {
                studio.runner.cancel(task);
            }
        });
        ui.add_space(4.0);
    } else {
        crate::ws::footer_note(ui, "Writes names and wording only. No music is made yet.");
    }
    let n = studio.music.records.list.count;
    let busy = studio.helper.as_ref().is_some_and(|h| !h.done);
    let ok = crate::image_studio::helper_ready(studio) && !busy;
    let est = studio.runner.estimate_words(WordsTask::TrackList);
    let text = format!("Suggest {n} song{}", if n == 1 { "" } else { "s" });
    let r = crate::ui::run_button(ui, &text, est, ok);
    if r.clicked() && ok {
        suggest(studio, None);
    }
}

// ------------------------------------------------------------------------------------- the page

pub(super) fn page(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, rect: Rect) {
    let Some(a) = open(studio) else { return };
    let area = rect.shrink2(vec2(20.0, 16.0));
    let has = !studio.music.records.list.ideas.is_empty();
    let bar = Rect::from_min_max(pos2(area.min.x, area.max.y - 56.0), area.max);
    let body = if has { Rect::from_min_max(area.min, pos2(area.max.x, bar.min.y - 10.0)) } else { area };
    let there = rows(studio, &a);
    ui.scope_builder(egui::UiBuilder::new().max_rect(body), |ui| {
        egui::ScrollArea::vertical().id_salt("track-list").auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 6.0;
            if !there.is_empty() {
                heading(ui, &truncate(&a.name, 50), "on the record");
                for r in there.iter() {
                    song_line(ui, studio, ctx, &a, r, false);
                }
                ui.add_space(12.0);
            }
            if !has {
                let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 160.0), Sense::hover());
                let text = if thinking(studio).is_some() {
                    "Thinking up songs …"
                } else {
                    "Suggest songs on the left: they come up here, to pick from and to change."
                };
                crate::ws::image::hint(ui, r, text);
                return;
            }
            heading(ui, "Suggested", "untick what you don't want; every name and wording can be changed");
            let mut place = a.record.as_ref().map_or(0, |r| r.songs.len());
            for i in 0..studio.music.records.list.ideas.len() {
                let on = studio.music.records.list.ideas[i].on;
                place += on as usize;
                idea(ui, studio, i, on.then_some(place));
            }
        });
    });
    if has {
        actions(ui, studio, &a, bar);
    }
}

fn heading(ui: &mut egui::Ui, title: &str, sub: &str) {
    ui.horizontal(|ui| {
        ui.label(theme::bold(title, 14.5));
        ui.label(RichText::new(sub).size(12.5).color(*TEXT3));
    });
}

/// One suggested song: a tick, its number on the record, name and wording, a pencil and another idea.
fn idea(ui: &mut egui::Ui, studio: &mut Studio, i: usize, place: Option<usize>) {
    let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), ROW + 4.0), Sense::click());
    ui.painter().rect_filled(r, 10, *PANEL);
    let edge = [r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom(), r.left_top()];
    ui.painter().extend(egui::Shape::dashed_line(&edge, Stroke::new(1.0, *LINE), 5.0, 4.0));
    let busy = studio.helper.as_ref().is_some_and(|h| !h.done);
    let swapping = studio.music.records.list.swap == Some(i) && thinking(studio).is_some();
    let ready = crate::image_studio::helper_ready(studio);
    let Some(it) = studio.music.records.list.ideas.get_mut(i) else { return };
    if resp.clicked() {
        it.on = !it.on;
    }
    let tick = Rect::from_center_size(pos2(r.min.x + 25.0, r.center().y), vec2(18.0, 18.0));
    if it.on {
        ui.painter().rect_filled(tick, 5, theme::EMBER);
        ui.painter().text(tick.center(), Align2::CENTER_CENTER, icon::CHECK, FontId::proportional(13.0), theme::ON_EMBER);
    } else {
        ui.painter().rect_stroke(tick, 5, Stroke::new(1.3, *TEXT3), egui::StrokeKind::Inside);
    }
    let num = place.map_or("–".to_string(), |p| p.to_string());
    ui.painter().text(pos2(r.min.x + 58.0, r.center().y), Align2::CENTER_CENTER, num, FontId::proportional(13.0), *TEXT3);
    let right = r.max.x - 12.0;
    let buttons = Rect::from_min_max(pos2(right - 72.0, r.min.y), pos2(right, r.max.y));
    let mut swap = false;
    {
        let ui = &mut theme::child(ui, buttons, egui::Layout::right_to_left(egui::Align::Center));
        ui.spacing_mut().item_spacing.x = 4.0;
        if swapping {
            ui.add_sized([32.0, 32.0], egui::Spinner::new().size(16.0).color(*ACCENT));
        } else {
            let hint = if ready { "Another idea in its place" } else { "Needs the prompt helper (Setup)" };
            swap = theme::icon_button(ui, icon::ARROWS_CLOCKWISE, false, hint).clicked() && ready && !busy;
        }
        let pencil = theme::icon_button(ui, icon::PENCIL_SIMPLE, false, "Change its name and wording");
        egui::Popup::menu(&pencil).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).width(420.0).show(|ui| {
            plan_editor(ui, &mut it.plan);
        });
    }
    let p = ui.painter();
    let x = buttons.min.x - 14.0;
    p.text(
        pos2(x, r.center().y),
        Align2::RIGHT_CENTER,
        artlab_pipeline::music::clock(it.plan.seconds as f64),
        FontId::proportional(13.0),
        *TEXT2,
    );
    let kind = if it.plan.vocals { "With vocals" } else { "Instrumental" };
    p.text(pos2(x - 48.0, r.center().y), Align2::RIGHT_CENTER, kind, FontId::proportional(12.0), *TEXT3);
    let words = Rect::from_min_max(pos2(r.min.x + 79.0, r.min.y), pos2(x - 130.0, r.max.y));
    two_lines(ui, words, &it.plan.name, &it.plan.words, if it.on { *TEXT } else { *TEXT3 });
    resp.on_hover_text(&it.plan.words);
    if swap {
        suggest(studio, Some(i));
    }
}

/// A name with its wording under it, both cut off at the right edge of `r`. Returns the name's rectangle.
pub(super) fn two_lines(ui: &egui::Ui, r: Rect, name: &str, words: &str, colour: Color32) -> Rect {
    let cut = |text: &str, font: FontId, colour: Color32, w: f32| {
        let mut job = egui::text::LayoutJob::simple_singleline(text.replace('\n', " "), font, colour);
        job.wrap = egui::text::TextWrapping::truncate_at_width(w.max(20.0));
        ui.painter().layout_job(job)
    };
    let name = cut(name, theme::semibold(14.0), colour, r.width());
    let words = cut(words, FontId::proportional(12.5), *TEXT3, r.width());
    let top = r.center().y - (name.size().y + words.size().y + 3.0) / 2.0;
    let at = Rect::from_min_size(pos2(r.min.x, top), name.size());
    let below = pos2(r.min.x, at.max.y + 3.0);
    ui.painter().galley(at.min, name, colour);
    ui.painter().galley(below, words, *TEXT3);
    at
}

/// Name, wording, voice and length of a song thought up.
pub(super) fn plan_editor(ui: &mut egui::Ui, p: &mut SongPlan) {
    ui.spacing_mut().item_spacing.y = 6.0;
    theme::text_line(ui, &mut p.name, "Name");
    theme::text_box(ui, &mut p.words, "What is its own: tempo, lead instruments, how it unfolds, its mood", 3);
    ui.horizontal(|ui| {
        ui.checkbox(&mut p.vocals, "With vocals");
        if p.vocals {
            language(ui, "plan-language", &mut p.language, 120.0);
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add(length(&mut p.seconds));
            ui.label(theme::dim("Length"));
        });
    });
    if p.vocals {
        egui::ScrollArea::vertical().max_height(200.0).id_salt("plan-lyrics").show(ui, |ui| {
            theme::text_box(ui, &mut p.lyrics, "Lyrics of your own (empty: the helper writes them before the song is made)", 3);
        });
    }
}

fn actions(ui: &mut egui::Ui, studio: &mut Studio, a: &Asset, bar: Rect) {
    ui.painter().rect_filled(bar, 12, *PANEL);
    ui.painter().rect_stroke(bar, 12, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
    let plans = studio.music.records.list.picked();
    let (n, all) = (plans.len(), studio.music.records.list.ideas.len());
    let info = a.record.clone().unwrap_or_default();
    let write = plans.iter().filter(|p| p.vocals && p.lyrics.trim().is_empty()).count() as u32;
    let mut est = plans.iter().map(|p| studio.runner.estimate_music(&MusicJob::of_plan(p, &a.id, &info))).reduce(|a, b| a.plus(b));
    if write > 0 {
        est = est.map(|e| e.plus(studio.runner.estimate_words(WordsTask::Lyrics).times(write)));
    }
    let music = super::generate::ready(studio);
    let inner = bar.shrink2(vec2(18.0, 8.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(inner).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
        ui.spacing_mut().item_spacing.x = 16.0;
        let time = est.map(|e| format!("  ·  {}", crate::ui::about(e.seconds))).unwrap_or_default();
        let text = format!("Make {n} song{}{time}", if n == 1 { "" } else { "s" });
        let r = theme::accent_button(ui, "", &text, n > 0 && music);
        let r = if music { r } else { r.on_disabled_hover_text("Needs ACE Music V1 Flash (Setup › Music)") };
        if r.clicked() {
            put_on(studio, a, plans.clone(), true);
        }
        let r = theme::link(ui, icon::PLUS, "Put on the record, make later", n > 0);
        if r.on_hover_text("As planned songs: change, order and make them on the record's page").clicked() {
            put_on(studio, a, plans, false);
        }
        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
            ui.label(RichText::new(format!("{n} of {all} songs picked")).font(theme::semibold(13.0)).color(*TEXT));
            if write > 0 {
                let r = egui::Label::new(RichText::new("The helper writes the lyrics first").size(12.5).color(*TEXT3)).truncate();
                ui.add(r);
            }
        });
    });
}

/// The picked songs go on the record as planned ones, and are made when `make`.
fn put_on(studio: &mut Studio, a: &Asset, plans: Vec<SongPlan>, make: bool) {
    let first = a.record.as_ref().map_or(0, |r| r.songs.len());
    let n = plans.len();
    super::records::change(studio, &a.id, |r| {
        r.songs.extend(plans.into_iter().map(RecordSong::planned));
        Ok(())
    });
    let r = &mut studio.music.records;
    r.list.ideas.clear();
    r.page = Page::Songs;
    if make {
        make_planned(studio, &a.id, first..first + n);
    }
}

/// Queue planned songs of a record, by their indexes.
pub(super) fn make_planned(studio: &mut Studio, record: &str, which: impl IntoIterator<Item = usize>) {
    for i in which {
        if let Err(e) = studio.runner.music_planned(record, i) {
            studio.toast(format!("{e:#}"), true);
            break;
        }
    }
    studio.refresh_assets();
}

/// Songs of the open record that are planned and not being made: their indexes.
pub(super) fn planned(studio: &Studio, a: &Asset) -> Vec<usize> {
    let made = |id: &str| studio.assets.iter().find(|s| s.id == id).is_some_and(|s| s.current(artlab_core::plan::Step::Music).is_some());
    let songs = a.record.as_ref().map(|r| r.songs.clone()).unwrap_or_default();
    (0..songs.len())
        .filter(|&i| songs[i].plan.is_some() && songs[i].id().is_none_or(|id| !made(id) && studio.active_task(id).is_none()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn another_idea_takes_the_place_of_one_song() {
        let plan = |n: &str| SongPlan { name: n.into(), words: "w".into(), ..Default::default() };
        let mut f = ListForm { count: 2, seconds: 90.0, language: "de".into(), ..Default::default() };
        f.answer(vec![plan("a"), plan("b"), plan("c")]);
        assert_eq!(f.ideas.iter().map(|i| (i.plan.name.as_str(), i.plan.seconds)).collect::<Vec<_>>(), [("a", 90.0), ("b", 90.0)]);
        (f.ideas[1].on, f.ideas[1].plan.seconds, f.swap) = (false, 45.0, Some(1));
        f.answer(vec![plan("d")]);
        assert_eq!(
            f.picked().iter().map(|p| (p.name.as_str(), p.seconds, p.language.as_str())).collect::<Vec<_>>(),
            [("a", 90.0, "de"), ("d", 45.0, "de")]
        );
        f.answer(vec![plan("e")]);
        assert_eq!(f.ideas.len(), 1, "without a swap it is a new list");
    }
}
