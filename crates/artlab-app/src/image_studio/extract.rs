//! Image › Extract (docs/image-studio.md#extract): every person, animal or object of a picture as a picture of its own. They
//! are looked for by name, by a click or all at once, ticked in a list and on the canvas, and taken out in one run whose
//! pictures then lie side by side.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use artlab_core::plan::Step;
use artlab_pipeline::{Click, EXTRACTING, Event, EventKind, ExtractJob, FINDING, FindJob, Finds, Look, TaskId, Thing};
use bevy_egui::egui;
use egui::{Align2, Color32, RichText, Sense, Stroke, pos2, vec2};
use image::GrayImage;

use super::{Follow, Source, show_picture, shown};
use crate::fresh::What;
use crate::state::{Mode, Studio, TaskState};
use crate::theme::{self, ACCENT, CARD, LINE, PANEL, TEXT, TEXT2, TEXT3, THINGS, WARN, icon};
use crate::ui::thumb;

/// Two masks sharing this much are the same thing.
const SAME: f32 = 0.7;

/// The longer side of a picture the outlines are drawn for; the canvas scales them.
const LIT_SIDE: f32 = 1400.0;

/// The readings of a click, the biggest first.
const SIZES: [&str; 3] = ["Whole", "Smaller", "Smallest"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Way {
    #[default]
    Words,
    Click,
    Everything,
}

/// A mask as it is laid over the picture (double-buffered so resizing never blinks out for a frame).
#[derive(Clone)]
struct Lit {
    size: usize,
    tex: egui::TextureHandle,
    /// Where, in shares of the picture.
    at: egui::Rect,
    /// Replacement texture waiting 1 rendered frame before swapping into `tex`.
    pending: Option<(usize, egui::TextureHandle, egui::Rect, u64)>,
}

/// Something found, to take out or not.
#[derive(Clone)]
pub struct Item {
    id: u64,
    pub name: String,
    /// What it may be: one, or a click's readings with the biggest first.
    readings: Vec<(Thing, GrayImage)>,
    size: usize,
    pub on: bool,
    /// Found by a click: it stays when other words are looked for.
    clicked: bool,
    colour: usize,
    lit: Option<Lit>,
}

impl Item {
    fn thing(&self) -> &Thing {
        &self.readings[self.size].0
    }

    fn cells(&self) -> &GrayImage {
        &self.readings[self.size].1
    }

    fn colour(&self) -> Color32 {
        THINGS[self.colour % THINGS.len()]
    }
}

/// What a search was for.
#[derive(Debug, Clone, PartialEq)]
enum Ask {
    /// Words, or everything: it replaces what the last such search found.
    Look,
    /// The thing with this id, by its clicks.
    Clicked(u64),
}

#[derive(Clone, Default)]
pub struct ExtractForm {
    pub source: Option<Source>,
    last_shown: Option<PathBuf>,
    pub way: Way,
    pub words: String,
    pub items: Vec<Item>,
    /// "No cat found."
    note: Option<String>,
    pub complete: bool,
    pub background: bool,
    pub behind: String,
    /// Searches queued or running.
    finding: Vec<(TaskId, Ask)>,
    /// The clicks of each clicked thing, in the picture's pixels.
    clicks: HashMap<u64, Vec<Click>>,
    /// The clicked thing further clicks and the size belong to.
    active: Option<u64>,
    /// A name being changed.
    renaming: Option<(u64, String)>,
    next: u64,
    /// The new pictures are on the canvas, not the choosing.
    pub results: bool,
    /// Start-up hook: words, "everything" or "@x,y;x,y", and whether to run (`ARTLAB_EXTRACT`, `ARTLAB_RUN`).
    pub demo: Option<(String, bool)>,
    run_after: bool,
}

/// A picture a run made.
struct Card {
    asset: String,
    file: PathBuf,
    name: String,
    what: &'static str,
}

/// The last run and its pictures.
pub struct Extracted {
    task: TaskId,
    /// The picture they came from, and its name.
    from: Source,
    name: String,
    cards: Vec<Card>,
}

impl Extracted {
    pub fn holds(&self, asset: &str) -> bool {
        self.from.asset == asset || self.made(asset)
    }

    fn made(&self, asset: &str) -> bool {
        self.cards.iter().any(|c| c.asset == asset)
    }

    /// The newest picture of each asset, the background first: Compose takes its shape from the first picture.
    fn newest(&self) -> Vec<&Card> {
        let mut out: Vec<&Card> = Vec::new();
        for c in &self.cards {
            match out.iter_mut().find(|o| o.asset == c.asset) {
                Some(o) => *o = c,
                None => out.push(c),
            }
        }
        out.sort_by_key(|c| c.what != BACKGROUND);
        out
    }
}

const AS_IT_WAS: &str = "as in the picture";
const COMPLETED: &str = "completed";
const BACKGROUND: &str = "without them";

impl ExtractForm {
    /// Start over (docs/studio-ui.md#start-over) on the same picture: what was typed and found goes, the switches go back, or both.
    pub(crate) fn start_over(&mut self, what: What) {
        // An answer still on its way belongs to the form as it was, which can't wait for it.
        self.finding.clear();
        if what.inputs() {
            self.empty();
            self.words.clear();
            self.behind.clear();
            self.results = false;
        }
        if what.settings() {
            let d = Self::default();
            (self.way, self.complete, self.background) = (d.way, d.complete, d.background);
        }
    }

    /// A copy to go back to: nothing it waits for.
    pub(crate) fn kept(&self) -> Self {
        Self { finding: vec![], ..self.clone() }
    }

    /// The searches still to be stopped when the form is emptied.
    pub(crate) fn searches(&self) -> Vec<TaskId> {
        self.finding.iter().map(|(t, _)| *t).collect()
    }

    /// Nothing found, clicked or being renamed.
    fn empty(&mut self) {
        self.items.clear();
        self.clicks.clear();
        (self.note, self.active, self.renaming) = (None, None, None);
    }

    /// Work on `src`; what was found in another picture means nothing in it.
    fn pin(&mut self, src: Source) {
        self.last_shown = Some(src.file.clone());
        self.source = Some(src);
        self.finding.clear();
        self.empty();
        self.results = false;
    }

    fn picked(&self) -> Vec<Thing> {
        self.items.iter().filter(|i| i.on).map(|i| Thing { name: i.name.clone(), ..i.thing().clone() }).collect()
    }

    fn free_colour(&self) -> usize {
        let used = |c: usize| self.items.iter().filter(|i| i.colour == c).count();
        (0..THINGS.len()).min_by_key(|&c| used(c)).unwrap_or(0)
    }

    /// The topmost, i.e. smallest, thing at a place given in shares of the picture.
    fn at(&self, x: f32, y: f32) -> Option<usize> {
        (0..self.items.len())
            .filter(|&i| artlab_geo::extract::sure_at(self.items[i].cells(), x, y) >= 128.0)
            .min_by_key(|&i| covered(self.items[i].cells()))
    }

    /// Put in what a search found.
    fn take(&mut self, ask: &Ask, finds: Finds) {
        let read = |t: Thing| image::open(&t.mask).ok().map(|m| (t, m.to_luma8()));
        let mut found: Vec<(Thing, GrayImage)> = finds.things.into_iter().filter_map(read).collect();
        match ask {
            Ask::Look => {
                self.items.retain(|i| i.clicked);
                self.renaming = None;
                for (thing, cells) in found {
                    if self.items.iter().any(|i| artlab_geo::extract::overlap(i.cells(), &cells) > SAME) {
                        continue;
                    }
                    let (id, colour) = (self.new_id(), self.free_colour());
                    let name = thing.name.clone();
                    self.items.push(Item {
                        id,
                        name,
                        readings: vec![(thing, cells)],
                        size: 0,
                        on: true,
                        clicked: false,
                        colour,
                        lit: None,
                    });
                }
                self.note = match finds.missing.as_slice() {
                    [] if self.items.is_empty() => Some("Nothing found.".into()),
                    [] => None,
                    m => Some(format!("No {} found.", m.join(", no "))),
                };
            }
            Ask::Clicked(id) => {
                let Some((_, likely)) = found.first().cloned() else {
                    self.note = Some("Nothing found there.".into());
                    if !self.items.iter().any(|i| i.id == *id) {
                        self.clicks.remove(id);
                    }
                    return;
                };
                self.note = None;
                found.sort_by_key(|(_, c)| std::cmp::Reverse(covered(c)));
                let size = found.iter().position(|(_, c)| *c == likely).unwrap_or(0);
                // Clicked again, or found by its name before: it keeps its name and place.
                let known = self
                    .items
                    .iter()
                    .position(|i| i.id == *id)
                    .or_else(|| self.items.iter().position(|i| artlab_geo::extract::overlap(i.cells(), &found[size].1) > SAME));
                match known {
                    Some(k) => {
                        let i = &mut self.items[k];
                        if self.active == Some(i.id) {
                            self.active = Some(*id);
                        }
                        (i.id, i.readings, i.size, i.on, i.clicked, i.lit) = (*id, found, size, true, true, None);
                    }
                    None => {
                        let colour = self.free_colour();
                        let name = self.free_name();
                        self.items.push(Item { id: *id, name, readings: found, size, on: true, clicked: true, colour, lit: None });
                    }
                }
            }
        }
    }

    /// Take a thing off the list, with its clicks and an answer still on its way for it.
    fn remove(&mut self, i: usize) {
        let id = self.items.remove(i).id;
        self.clicks.remove(&id);
        self.finding.retain(|(_, a)| *a != Ask::Clicked(id));
        self.active = self.active.filter(|a| *a != id);
        self.renaming = self.renaming.take().filter(|(r, _)| *r != id);
    }

    fn new_id(&mut self) -> u64 {
        self.next += 1;
        self.next
    }

    fn free_name(&self) -> String {
        let base = artlab_pipeline::extract::UNNAMED;
        let taken = |n: &str| self.items.iter().any(|i| i.name == n);
        if taken(base) { (2..).map(|k| format!("{base} {k}")).find(|n| !taken(n)).unwrap() } else { base.into() }
    }
}

fn covered(cells: &GrayImage) -> usize {
    cells.pixels().filter(|p| p.0[0] >= 128).count()
}

/// Whether SAM 3 and its engine are there.
fn sam_ready(studio: &Studio) -> bool {
    studio.ready(artlab_engines::catalog::SAM3.id) && studio.ready(artlab_engines::catalog::SAM3_ENGINE.id)
}

/// Keep up with the canvas.
fn sync(studio: &mut Studio) {
    // A picture the last run made can be looked at without letting go of the one it came from.
    if looking(studio) {
        return;
    }
    let f = &studio.pics.extract;
    match super::follow(studio, f.source.as_ref(), f.last_shown.as_ref()) {
        Follow::Same => {}
        Follow::Gone => {
            stop_searches(studio);
            let f = &mut studio.pics.extract;
            f.source = None;
            f.finding.clear();
            f.empty();
        }
        Follow::Repin(src) | Follow::Picked(src) => {
            stop_searches(studio);
            studio.pics.extract.pin(src);
            demo(studio);
        }
        // Another tool made a new version meanwhile. What is chosen here isn't thrown away for it.
        Follow::OtherVersion(p) => {
            let f = &mut studio.pics.extract;
            match f.source.clone() {
                Some(src) if f.items.is_empty() && f.finding.is_empty() => f.pin(Source { file: p, ..src }),
                _ => f.last_shown = Some(p),
            }
        }
        Follow::Back(p) => studio.pics.extract.last_shown = p,
    }
}

fn stop_searches(studio: &mut Studio) {
    for t in studio.pics.extract.searches() {
        studio.runner.cancel(t);
    }
}

/// Whether the canvas shows a picture the last run made of the source, not the source.
fn looking(studio: &Studio) -> bool {
    let (Some(made), Some((id, _)), Some(src)) = (&studio.pics.extracted, &studio.pics.shown, &studio.pics.extract.source) else {
        return false;
    };
    src.file == made.from.file && src.asset != *id && made.made(id)
}

/// The `ARTLAB_EXTRACT` start-up hook.
fn demo(studio: &mut Studio) {
    let Some((what, run)) = studio.pics.extract.demo.take() else { return };
    let f = &mut studio.pics.extract;
    f.run_after = run;
    if let Some(at) = what.strip_prefix('@') {
        f.way = Way::Click;
        let points: Vec<(f32, f32)> = at
            .split(';')
            .filter_map(|p| p.split_once(','))
            .filter_map(|(x, y)| Some((x.trim().parse().ok()?, y.trim().parse().ok()?)))
            .collect();
        for (x, y) in points {
            click(studio, x, y, true, false);
        }
    } else if what == "everything" {
        f.way = Way::Everything;
        look(studio);
    } else if !what.trim().is_empty() {
        f.words = what;
        look(studio);
    }
}

// ------------------------------------------------------------------------------------------- runs

fn find(studio: &mut Studio, ask: Ask, look: Look) {
    let Some(src) = &studio.pics.extract.source else { return };
    let task = studio.runner.find(FindJob { source: src.file.clone(), look });
    studio.pics.extract_tasks.push(task);
    studio.pics.extract.finding.push((task, ask));
}

fn words(f: &ExtractForm) -> Vec<String> {
    f.words.split([',', ';', '\n']).map(|w| w.trim().to_string()).filter(|w| !w.is_empty()).collect()
}

/// Look for the words, or for everything.
fn look(studio: &mut Studio) {
    let f = &mut studio.pics.extract;
    let what = match f.way {
        Way::Everything => Look::Everything,
        _ => Look::Words(words(f)),
    };
    if what != Look::Words(vec![]) {
        f.results = false;
        find(studio, Ask::Look, what);
    }
}

/// A click on the picture, in its pixels: a new thing, or with `more` something that belongs to the last one or doesn't (`on`).
fn click(studio: &mut Studio, x: f32, y: f32, on: bool, more: bool) {
    let f = &mut studio.pics.extract;
    let id = match f.active.filter(|_| more) {
        Some(id) => id,
        None if !on => {
            f.note = Some("Click a thing first, then right-click what doesn't belong to it.".into());
            return;
        }
        None => f.new_id(),
    };
    f.active = Some(id);
    let clicks = f.clicks.entry(id).or_default();
    clicks.push(Click { x, y, on });
    let look = Look::Clicks(clicks.clone());
    find(studio, Ask::Clicked(id), look);
}

fn job(studio: &Studio) -> ExtractJob {
    use artlab_core::settings::SetModel::QwenImage;
    let f = &studio.pics.extract;
    let qwen = crate::ui::qwen_ready(studio);
    let boards = f.source.as_ref().and_then(|s| studio.assets.iter().find(|a| a.id == s.asset)).map(|a| a.boards.clone());
    ExtractJob {
        source: f.source.as_ref().map(|s| s.file.clone()).unwrap_or_default(),
        things: f.picked(),
        complete: f.complete && qwen,
        background: f.background && qwen,
        behind: f.behind.trim().to_string(),
        // Both come out better Fast (docs/image-studio.md#complete-and-background).
        turbo: super::fast_info(studio).ready,
        seed: None,
        set: Some(studio.set_in_use(QwenImage).name.clone()),
        boards: boards.unwrap_or_default(),
    }
}

fn run(studio: &mut Studio) {
    let Some(src) = studio.pics.extract.source.clone() else { return };
    let name = studio.assets.iter().find(|a| a.id == src.asset).map(|a| a.name.clone()).unwrap_or_default();
    match studio.runner.extract(job(studio)) {
        Ok(task) => {
            studio.pics.extract_tasks.push(task);
            studio.pics.extracted = Some(Extracted { task, from: src, name, cards: vec![] });
            studio.pics.extract.results = true;
        }
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}

/// Take in what a search or a run says. True: nothing is to be told about it, either because the screen shows it or because
/// the form was emptied since, as when hidden assets are hidden again.
pub(crate) fn event(studio: &mut Studio, e: &Event) -> bool {
    if e.label != FINDING && e.label != EXTRACTING {
        return false;
    }
    match &e.kind {
        EventKind::Found(finds) => {
            let f = &mut studio.pics.extract;
            if let Some(ask) = f.finding.iter().find(|(t, _)| *t == e.task).map(|(_, a)| a.clone()) {
                f.take(&ask, finds.clone());
            }
        }
        EventKind::StepDone(Step::Picture) => made(studio, e),
        EventKind::Finished | EventKind::Failed(_) | EventKind::Cancelled => {
            studio.pics.extract.finding.retain(|(t, _)| *t != e.task);
            let known = studio.pics.extract_tasks.contains(&e.task);
            studio.pics.extract_tasks.retain(|t| *t != e.task);
            let done = matches!(e.kind, EventKind::Finished);
            if e.label == FINDING && studio.pics.extract.finding.is_empty() && std::mem::take(&mut studio.pics.extract.run_after) && done {
                run(studio);
            }
            let on_screen = studio.mode == Mode::Image && studio.pics.tool == super::PicTool::Extract;
            return !known || (done && (e.label == FINDING || on_screen));
        }
        _ => {}
    }
    false
}

/// A picture of the last run is there.
fn made(studio: &mut Studio, e: &Event) {
    let lib = studio.runner.library();
    let Some(x) = studio.pics.extracted.as_mut().filter(|x| x.task == e.task) else { return };
    let Some(a) = e.asset.as_ref().and_then(|id| lib.load(id).ok()) else { return };
    let Some(file) = a.current(Step::Picture).map(|p| lib.abs(&a, p)) else { return };
    let taken = artlab_core::provenance::Record::read(&file).is_some_and(|r| r.settings["tool"] == "extract");
    let before = x.cards.iter().position(|c| c.asset == a.id);
    let what = match before {
        _ if taken => AS_IT_WAS,
        Some(_) => COMPLETED,
        None => BACKGROUND,
    };
    let card = Card { asset: a.id.clone(), file, name: a.name.clone(), what };
    // A completed one beside the one it was made from.
    x.cards.insert(before.map_or(x.cards.len(), |i| i + 1), card);
}

// ------------------------------------------------------------------------------------------- panel

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    sync(studio);
    theme::workspace_panel(
        ui,
        studio,
        icon::SELECTION_PLUS,
        "Extract",
        "Take persons, animals and objects out of a picture: each becomes a transparent picture of its own. SAM 3 finds them, \
         BEN3 draws their outline.",
        |ui, studio| form(ui, studio, ctx),
        footer,
    );
}

fn form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let ready = sam_ready(studio);
    if !ready {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(format!("{}  SAM 3 isn't here yet", icon::WARNING)).color(*WARN));
            ui.label(theme::weak("It finds the things in a picture. Setup › Image has the download (1.8 GB), with its licence."));
            if theme::link(ui, icon::GEAR_SIX, "Open Setup", true).clicked() {
                crate::ui::open_setup(studio);
            }
        });
        ui.add_space(6.0);
    }
    let src = studio.pics.extract.source.clone();
    super::source_card(ui, studio, ctx, src.as_ref(), "stays as it is", "stays as it is");
    if src.is_none() {
        return;
    }
    ui.add_space(6.0);
    let mut way = studio.pics.extract.way;
    theme::segmented(ui, &mut way, &[(Way::Words, "Words", ""), (Way::Click, "Click", ""), (Way::Everything, "Everything", "")]);
    if way != studio.pics.extract.way {
        let f = &mut studio.pics.extract;
        // Choosing goes on: back from the new pictures.
        (f.way, f.results, f.note) = (way, false, None);
    }
    ui.add_space(2.0);
    match way {
        Way::Words => by_words(ui, studio, ready),
        Way::Click => by_click(ui, studio, ready),
        Way::Everything => everything(ui, studio, ready),
    }
    list(ui, studio, ctx);
    extras(ui, studio);
}

fn by_words(ui: &mut egui::Ui, studio: &mut Studio, ready: bool) {
    theme::section(ui, "What to take out");
    let can = ready && !words(&studio.pics.extract).is_empty();
    let mut go = false;
    ui.horizontal(|ui| {
        let w = ui.available_width() - 66.0;
        let r = ui
            .allocate_ui(vec2(w, 32.0), |ui| {
                ui.set_max_width(w);
                theme::text_line(ui, &mut studio.pics.extract.words, "dog, ball")
            })
            .inner;
        go = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        go |= ui.add_enabled(can, egui::Button::new("Find").min_size(vec2(58.0, 32.0))).clicked();
    });
    ui.label(theme::weak("Plain names, with commas between them. Every one of a kind is found."));
    if go && can {
        look(studio);
    }
}

fn by_click(ui: &mut egui::Ui, studio: &mut Studio, ready: bool) {
    theme::section(ui, "Click on the picture");
    if !ready {
        return;
    }
    ui.label(theme::weak(
        "Click a thing to add it. Shift-click adds a missed part, right-click takes a part away. If a click got only a part, or too \
         much, pick another size below.",
    ));
    let f = &mut studio.pics.extract;
    if let Some(i) = f.items.iter_mut().find(|i| Some(i.id) == f.active && i.readings.len() > 1) {
        ui.add_space(4.0);
        let sizes: Vec<_> = SIZES.iter().take(i.readings.len()).enumerate().map(|(k, s)| (k, *s, "")).collect();
        let mut size = i.size;
        theme::segmented(ui, &mut size, &sizes);
        if size != i.size {
            (i.size, i.lit) = (size, None);
            f.results = false;
        }
    }
}

fn everything(ui: &mut egui::Ui, studio: &mut Studio, ready: bool) {
    ui.add_space(6.0);
    ui.label(theme::weak(
        "The prompt helper names what it sees, then each thing is looked for. Small things are left out; ask for them by name.",
    ));
    let helper = super::helper_ready(studio);
    let file = studio.pics.extract.source.as_ref().map(|s| s.file.clone()).unwrap_or_default();
    let est = studio.runner.estimate_find(&FindJob { source: file, look: Look::Everything });
    let text = format!("Find everything   {}", crate::ui::about(est.seconds));
    let r = ui.add_enabled(ready && helper, egui::Button::new(text).min_size(vec2(ui.available_width(), 34.0)));
    let r = if helper { r.on_hover_text(est.why()) } else { r.on_disabled_hover_text("Needs the prompt helper (Setup)") };
    if r.clicked() {
        look(studio);
    }
}

fn list(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let f = &studio.pics.extract;
    let running = f.finding.first().map(|(t, _)| *t);
    if let Some(t) = running {
        let phase = studio.tasks.get(&t).map(|t| match (&t.state, &t.progress) {
            (TaskState::Queued, _) => "Waiting for the GPU".to_string(),
            (_, Some(p)) => p.phase.clone(),
            _ => "Looking".into(),
        });
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(theme::dim(format!("{} …", phase.unwrap_or_else(|| "Looking".into()))));
            if theme::link(ui, "", "Cancel", true).clicked() {
                stop_searches(studio);
            }
        });
    }
    if let Some(n) = &studio.pics.extract.note {
        ui.add_space(4.0);
        ui.label(RichText::new(n).size(12.5).color(*WARN));
    }
    if studio.pics.extract.items.is_empty() {
        return;
    }
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.set_width(80.0);
            theme::section(ui, "Found");
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::BOTTOM), |ui| {
            let items = &mut studio.pics.extract.items;
            let all = items.iter().all(|i| i.on);
            if theme::link(ui, "", if all { "None" } else { "All" }, true).clicked() {
                items.iter_mut().for_each(|i| i.on = !all);
            }
        });
    });
    let mut gone = None;
    for i in 0..studio.pics.extract.items.len() {
        if row(ui, studio, ctx, i) {
            gone = Some(i);
        }
        ui.add_space(5.0);
    }
    if let Some(i) = gone {
        studio.pics.extract.remove(i);
    }
    ui.label(theme::weak("Double-click a name to change it."));
}

/// One found thing: its tick, small picture, name, size and the cross that takes it off the list. True: the cross was pressed.
fn row(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, i: usize) -> bool {
    let (rect, r) = ui.allocate_exact_size(vec2(ui.available_width(), 50.0), Sense::click());
    let small = thumb(ctx, &mut studio.textures, &studio.pics.extract.items[i].thing().small, 96);
    let f = &mut studio.pics.extract;
    let item = &mut f.items[i];
    let p = ui.painter();
    p.rect_filled(rect, 10, *CARD);
    let edge = if r.hovered() { *TEXT3 } else { *LINE };
    p.rect_stroke(rect, 10, Stroke::new(1.0, edge), egui::StrokeKind::Inside);
    let tick = egui::Rect::from_center_size(pos2(rect.min.x + 19.0, rect.center().y), vec2(18.0, 18.0));
    if item.on {
        p.rect_filled(tick, 5, item.colour());
        p.text(tick.center(), Align2::CENTER_CENTER, icon::CHECK, egui::FontId::proportional(13.0), theme::ON_THING);
    } else {
        p.rect_stroke(tick, 5, Stroke::new(1.5, *TEXT3), egui::StrokeKind::Inside);
    }
    let pic = egui::Rect::from_center_size(pos2(rect.min.x + 56.0, rect.center().y), vec2(38.0, 38.0));
    if let Some(t) = small {
        crate::ui::picture_in(ui, &t, pic, false);
    }
    let [x0, y0, x1, y1] = item.thing().area;
    let size = ui.painter().layout_no_wrap(format!("{} × {}", x1 - x0, y1 - y0), egui::FontId::proportional(12.0), *TEXT3);
    // After the row, so it lies over it and takes its own clicks; as high as the row, so a near miss doesn't tick it.
    let cross = egui::Rect::from_min_max(pos2(rect.max.x - 32.0, rect.min.y), rect.max);
    let x = ui.interact(cross, ui.id().with(("extract-remove", item.id)), Sense::click()).on_hover_text("Remove it from the list");
    let colour = if x.hovered() { *TEXT } else { *TEXT3 };
    ui.painter().text(cross.center(), Align2::CENTER_CENTER, icon::X, egui::FontId::proportional(14.0), colour);
    let size_x = cross.min.x - 4.0 - size.size().x;
    ui.painter().galley(pos2(size_x, rect.center().y - size.size().y / 2.0), size, *TEXT3);
    let words = egui::Rect::from_min_max(pos2(pic.max.x + 10.0, rect.min.y + 10.0), pos2(size_x - 8.0, rect.max.y - 10.0));
    if let Some((_, name)) = f.renaming.as_mut().filter(|(id, _)| *id == item.id) {
        let id = ui.id().with(("extract-name", item.id));
        let e = ui.put(words, egui::TextEdit::singleline(name).id(id).font(egui::FontId::proportional(14.0)));
        // The first frame it is there it takes the keys.
        if !e.has_focus() && !e.lost_focus() {
            e.request_focus();
        }
        if e.lost_focus() {
            let n = name.trim().to_string();
            if !n.is_empty() && !ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                item.name = n;
            }
            f.renaming = None;
        }
        return x.clicked();
    }
    let mut job =
        egui::text::LayoutJob::simple_singleline(item.name.clone(), egui::FontId::proportional(14.0), if item.on { *TEXT } else { *TEXT2 });
    job.wrap = egui::text::TextWrapping::truncate_at_width(words.width().max(10.0));
    let name = ui.painter().layout_job(job);
    ui.painter().galley(pos2(words.min.x, rect.center().y - name.size().y / 2.0), name, *TEXT);
    // Both clicks of a double-click have ticked it: it is as it was.
    if r.clicked() {
        item.on = !item.on;
        if item.clicked {
            f.active = Some(item.id);
        }
    }
    if r.double_clicked() {
        f.renaming = Some((item.id, item.name.clone()));
    }
    x.clicked()
}

fn extras(ui: &mut egui::Ui, studio: &mut Studio) {
    let qwen = crate::ui::qwen_ready(studio);
    let fast = !qwen || super::fast_info(studio).ready;
    let f = &mut studio.pics.extract;
    ui.add_space(8.0);
    let missing = "Needs Qwen-Image 2.1 (Setup)";
    let sub = if qwen { "Draws what was covered or cut off, as a second version. Invented by Qwen-Image." } else { missing };
    theme::toggle_row(ui, &mut f.complete, "Complete hidden parts", sub, qwen);
    ui.add_space(5.0);
    let sub = if qwen { "One more picture: the scene, empty." } else { missing };
    theme::toggle_row(ui, &mut f.background, "Background without them", sub, qwen);
    if f.background && qwen {
        ui.add_space(5.0);
        theme::text_line(ui, &mut f.behind, "What is behind them? Empty: artlab looks");
    }
    if (f.complete || f.background) && !fast {
        ui.add_space(4.0);
        ui.label(theme::weak("Slower, and the background often worse, without Fast (Setup › Image)."));
    }
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio) {
    crate::ws::footer_note(ui, "Each becomes its own picture, on the same boards");
    let job = job(studio);
    let n = job.things.len();
    let label = match n {
        0 => "Pick something first".to_string(),
        _ => format!("Extract {n} picture{}{}", if n == 1 { "" } else { "s" }, if job.background { " + background" } else { "" }),
    };
    let ready = n > 0 && sam_ready(studio) && studio.pics.extract.finding.is_empty() && !looking(studio);
    let clicked = if n == 0 {
        theme::run_button(ui, &label, "", false).clicked()
    } else {
        crate::ui::run_button(ui, &label, studio.runner.estimate_extract(&job), ready).clicked()
    };
    if clicked && ready {
        run(studio);
    }
}

// ------------------------------------------------------------------------------------------ canvas

pub(super) fn stage(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    a: &artlab_core::Asset,
    pic: Option<&(usize, PathBuf)>,
    task: Option<&(TaskId, crate::state::TaskView)>,
    stage: egui::Rect,
) {
    sync(studio);
    if looking(studio) {
        super::canvas::picture(ui, studio, ctx, a, pic, task, stage);
        return over_a_result(ui, studio, a, pic, stage);
    }
    let Some(src) = studio.pics.extract.source.clone() else {
        return super::canvas::picture(ui, studio, ctx, a, pic, task, stage);
    };
    ui.painter().rect_filled(stage, 12, *PANEL);
    let resp = ui.interact(stage, ui.id().with("pic-extract-stage"), Sense::click_and_drag());
    let Some(tex) = thumb(ctx, &mut studio.textures, &src.file, 2048) else {
        return crate::ws::image::hint(ui, stage, "This picture can't be read.");
    };
    let info = studio.meta.image_info(&src.file);
    let px = info.map_or(tex.size_vec2(), |(w, h, _)| vec2(w as f32, h as f32));
    let r = super::canvas::view(ui, studio, &resp, stage, px);
    let clip = ui.painter().with_clip_rect(stage.shrink(1.0));
    let full = egui::Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    if info.is_some_and(|(_, _, alpha)| alpha) {
        theme::checker(&clip, r.intersect(stage));
    }
    clip.image(tex.id(), r, full, Color32::WHITE);

    let now = ctx.cumulative_frame_nr();
    let f = &mut studio.pics.extract;
    for i in &mut f.items {
        let mut need_next = false;
        if let Some(l) = &mut i.lit {
            if let Some((_, _, _, written)) = l.pending {
                if now > written {
                    if let Some((ps, ptex, pat, _)) = l.pending.take() {
                        l.size = ps;
                        l.tex = ptex;
                        l.at = pat;
                    }
                } else {
                    ctx.request_repaint();
                }
            }
            if l.size != i.size && l.pending.as_ref().is_none_or(|p| p.0 != i.size) {
                need_next = true;
            }
        } else {
            i.lit = light(ctx, i, px, 0);
        }
        if need_next
            && let Some(next) = light(ctx, i, px, now)
            && let Some(l) = &mut i.lit
        {
            l.pending = Some((next.size, next.tex, next.at, now));
            ctx.request_repaint();
        }
        if let Some(l) = &i.lit {
            let at = egui::Rect::from_min_max(r.min + l.at.min.to_vec2() * r.size(), r.min + l.at.max.to_vec2() * r.size());
            clip.image(l.tex.id(), at, full, if i.on { Color32::WHITE } else { Color32::from_white_alpha(70) });
        }
    }
    labels(&clip, &f.items, r, px, stage);
    if f.way == Way::Click {
        for c in f.active.and_then(|id| f.clicks.get(&id)).into_iter().flatten() {
            let at = r.min + vec2(c.x, c.y) / px * r.size();
            clip.circle_filled(at, 7.0, theme::OVER);
            clip.circle_filled(at, 5.5, if c.on { theme::DARK.ok } else { theme::DARK.bad });
        }
    }

    let hint = match f.way {
        Way::Click => "Click adds · Shift-click: this part too · right-click: not this · scroll zooms",
        _ if f.items.is_empty() => "Scroll zooms · middle-drag moves",
        _ => "Click a thing to leave it out or take it back · scroll zooms",
    };
    let g = ui.painter().layout_no_wrap(hint.into(), egui::FontId::proportional(11.5), theme::OVER);
    let back = egui::Rect::from_min_size(stage.left_bottom() + vec2(12.0, -32.0), g.size() + vec2(16.0, 8.0));
    ui.painter().rect_filled(back, 7, theme::shade(170));
    ui.painter().galley(back.min + vec2(8.0, 4.0), g, theme::OVER);

    // Where the pointer is, in shares of the picture.
    let place = |p: egui::Pos2| Some((p - r.min) / r.size()).filter(|p| (0.0..1.0).contains(&p.x) && (0.0..1.0).contains(&p.y));
    if let Some(p) = resp.hover_pos().and_then(place)
        && (f.way == Way::Click || f.at(p.x, p.y).is_some())
    {
        ctx.set_cursor_icon(if f.way == Way::Click { egui::CursorIcon::Crosshair } else { egui::CursorIcon::PointingHand });
    }
    let Some(p) = resp.interact_pointer_pos().and_then(place) else { return };
    let (left, right) = (resp.clicked(), resp.secondary_clicked());
    if f.way == Way::Click {
        if (left || right) && sam_ready(studio) {
            let more = right || ui.input(|i| i.modifiers.shift);
            click(studio, p.x * px.x, p.y * px.y, left, more);
        }
    } else if left && let Some(i) = f.at(p.x, p.y) {
        f.items[i].on = !f.items[i].on;
    }
}

fn light(ctx: &egui::Context, i: &Item, px: egui::Vec2, gen_nr: u64) -> Option<Lit> {
    let k = (LIT_SIDE / px.max_elem()).min(1.0);
    let (w, h) = (((px.x * k) as u32).max(1), ((px.y * k) as u32).max(1));
    let c = i.colour();
    let ([x0, y0, x1, y1], img) = artlab_geo::extract::lit(i.cells(), w, h, [c.r(), c.g(), c.b()])?;
    let size = [img.width() as usize, img.height() as usize];
    let tex = ctx.load_texture(
        format!("extract-{}-{}-{gen_nr}", i.id, i.size),
        egui::ColorImage::from_rgba_unmultiplied(size, img.as_raw()),
        egui::TextureOptions::LINEAR,
    );
    let share = |x: u32, y: u32| pos2(x as f32 / w as f32, y as f32 / h as f32);
    Some(Lit { size: i.size, tex, at: egui::Rect::from_min_max(share(x0, y0), share(x1, y1)), pending: None })
}

/// Each thing's name at its top; one that would cover another moves below it.
fn labels(p: &egui::Painter, items: &[Item], r: egui::Rect, px: egui::Vec2, stage: egui::Rect) {
    let room = r.intersect(stage.shrink(4.0));
    let mut taken: Vec<egui::Rect> = Vec::new();
    for i in items {
        let [x0, y0, x1, _] = i.thing().area.map(|v| v as f32);
        let top = r.min + vec2((x0 + x1) / 2.0, y0) / px * r.size();
        let g = p.layout_no_wrap(i.name.clone(), theme::medium(12.5), Color32::PLACEHOLDER);
        let size = g.size() + vec2(16.0, 8.0);
        let mut lab = egui::Rect::from_center_size(top + vec2(0.0, size.y / 2.0 + 4.0), size);
        // Scrolled out of sight: no name at the edge for it.
        if !stage.intersects(lab) {
            continue;
        }
        while let Some(t) = taken.iter().find(|t| t.intersects(lab)) {
            lab = lab.translate(vec2(0.0, t.max.y - lab.min.y + 2.0));
        }
        lab = lab.translate(vec2((room.min.x - lab.min.x).max(0.0) - (lab.max.x - room.max.x).max(0.0), (room.min.y - lab.min.y).max(0.0)));
        taken.push(lab);
        let k = if i.on { 1.0 } else { 0.6 };
        p.rect_filled(lab, 6, theme::shade(if i.on { 210 } else { 130 }));
        p.galley(lab.min + vec2(8.0, 4.0), g, theme::faded(i.colour(), k));
    }
}

/// While the canvas shows one of the new pictures: the way back, and on with it.
fn over_a_result(ui: &mut egui::Ui, studio: &mut Studio, a: &artlab_core::Asset, pic: Option<&(usize, PathBuf)>, stage: egui::Rect) {
    let r = egui::Rect::from_min_size(stage.min + vec2(12.0, 10.0), vec2(stage.width() - 24.0, 30.0));
    let (mut back, mut on) = (false, false);
    ui.scope_builder(egui::UiBuilder::new().max_rect(r).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        back = theme::button(ui, icon::ARROW_LEFT, "All new pictures", true).clicked();
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            on = theme::accent_button(ui, icon::SELECTION_PLUS, "Extract from this one", pic.is_some()).clicked();
        });
    });
    if back {
        to_source(studio);
        studio.pics.extract.results = true;
    } else if on && let Some((_, file)) = pic {
        stop_searches(studio);
        studio.pics.extract.pin(Source::of(a, file.clone()));
    }
}

/// The source back on the canvas.
fn to_source(studio: &mut Studio) {
    let Some(src) = studio.pics.extract.source.clone() else { return };
    let at = version_of(studio, &src.asset, &src.file);
    show_picture(studio, &src.asset, at);
    studio.pics.extract.last_shown = Some(src.file);
}

fn version_of(studio: &Studio, asset: &str, file: &Path) -> Option<usize> {
    let a = studio.assets.iter().find(|a| a.id == asset)?;
    let lib = studio.runner.library();
    a.step(Step::Picture)?.versions.iter().position(|v| lib.abs(a, v) == file)
}

/// The new pictures side by side in place of the canvas. False: it isn't their turn.
pub(super) fn results(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, area: egui::Rect) -> bool {
    sync(studio);
    let f = &studio.pics.extract;
    let Some(x) = studio.pics.extracted.as_ref().filter(|x| f.results && f.source.as_ref().is_some_and(|s| s.file == x.from.file)) else {
        return false;
    };
    if looking(studio) || shown(studio).is_none() {
        return false;
    }
    let running = studio.tasks.get(&x.task).filter(|t| t.active()).cloned();
    let (task, n, name) = (x.task, x.cards.len(), crate::ui::truncate(&x.name, 40));
    ui.painter().rect_filled(area, 12, *PANEL);
    let area = area.shrink2(vec2(22.0, 18.0));
    let mut act = None;
    ui.scope_builder(egui::UiBuilder::new().max_rect(area), |ui| {
        ui.horizontal(|ui| {
            let title = match (&running, n) {
                (Some(_), 0) => format!("Taking them out of {name}"),
                (None, 0) => "No new pictures".into(),
                (_, 1) => format!("1 new picture from {name}"),
                _ => format!("{n} new pictures from {name}"),
            };
            ui.add(egui::Label::new(theme::bold(title, 18.0)).truncate());
        });
        ui.label(theme::dim(if n > 0 {
            "All are in the Gallery. Click one to open it."
        } else {
            "Each appears here as soon as it is done."
        }));
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if theme::accent_button(ui, icon::ARROW_LEFT, "Back to the picture", true).clicked() {
                act = Some(Act::Back);
            }
            let done = n > 0 && running.is_none();
            if theme::button(ui, icon::DOWNLOAD_SIMPLE, "Save all…", done).on_hover_text("As PNG files in a folder you pick").clicked() {
                act = Some(Act::Save);
            }
            if theme::button(ui, icon::STACK, "Compose with them", done)
                .on_hover_text("The newest version of each goes into Compose, the background first")
                .clicked()
            {
                act = Some(Act::Compose);
            }
        });
        if let Some(t) = &running {
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                crate::ui::progress(ui, t.state == TaskState::Queued, t.progress.as_ref(), (area.width() - 90.0).clamp(120.0, 420.0));
                if ui.small_button("Cancel").clicked() {
                    studio.runner.cancel(task);
                }
            });
        }
        ui.add_space(10.0);
        if let Some(i) = cards(ui, studio, ctx) {
            act = Some(Act::Open(i));
        }
    });
    match act {
        Some(Act::Back) => studio.pics.extract.results = false,
        Some(Act::Save) => save_all(studio),
        Some(Act::Compose) => compose(studio),
        Some(Act::Open(i)) => {
            if let Some(c) = studio.pics.extracted.as_ref().and_then(|x| x.cards.get(i)) {
                let (asset, file) = (c.asset.clone(), c.file.clone());
                let at = version_of(studio, &asset, &file);
                show_picture(studio, &asset, at);
            }
        }
        None => {}
    }
    true
}

enum Act {
    Back,
    Save,
    Compose,
    Open(usize),
}

/// The cards, as many beside each other as fit; the one clicked.
fn cards(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) -> Option<usize> {
    const GAP: f32 = 12.0;
    let mut open = None;
    egui::ScrollArea::vertical().id_salt("extract-results").auto_shrink([false, false]).show(ui, |ui| {
        ui.spacing_mut().item_spacing = vec2(GAP, GAP);
        let room = ui.available_width() - 8.0;
        let per_row = ((room + GAP) / (210.0 + GAP)).floor().clamp(1.0, 4.0);
        let w = ((room + GAP) / per_row - GAP).floor();
        let Some(x) = &studio.pics.extracted else { return };
        let all: Vec<_> = x.cards.iter().map(|c| (c.asset.clone(), c.file.clone(), c.name.clone(), c.what)).collect();
        for (k, line) in all.chunks(per_row as usize).enumerate() {
            ui.horizontal(|ui| {
                for (j, (asset, file, name, what)) in line.iter().enumerate() {
                    let (rect, r) = ui.allocate_exact_size(vec2(w, w * 0.86 + 34.0), Sense::click());
                    let edge = if r.hovered() { *ACCENT } else { *LINE };
                    ui.painter().rect_filled(rect, 12, *CARD);
                    ui.painter().rect_stroke(rect, 12, Stroke::new(1.0, edge), egui::StrokeKind::Inside);
                    let pic = egui::Rect::from_min_max(rect.min + vec2(8.0, 8.0), rect.max - vec2(8.0, 34.0));
                    if *what != BACKGROUND {
                        theme::checker(&ui.painter().with_clip_rect(pic.intersect(ui.clip_rect())), pic);
                    }
                    // Moved to the trash meanwhile: the card stays empty.
                    if let Some(t) = thumb(ctx, &mut studio.textures, file, 512) {
                        crate::ui::picture_in(ui, &t, pic.shrink(if *what == BACKGROUND { 0.0 } else { 6.0 }), false);
                    }
                    let g = ui.painter().layout_no_wrap((*what).into(), egui::FontId::proportional(11.5), *TEXT3);
                    let right = pos2(rect.max.x - 12.0 - g.size().x, rect.max.y - 17.0 - g.size().y / 2.0);
                    ui.painter().galley(right, g, *TEXT3);
                    let mut job = egui::text::LayoutJob::simple_singleline(name.clone(), theme::medium(13.0), *TEXT);
                    job.wrap = egui::text::TextWrapping::truncate_at_width((right.x - rect.min.x - 20.0).max(20.0));
                    let g = ui.painter().layout_job(job);
                    ui.painter().galley(pos2(rect.min.x + 12.0, rect.max.y - 17.0 - g.size().y / 2.0), g, *TEXT);
                    if r.on_hover_text("Open it").clicked() && studio.assets.iter().any(|a| a.id == *asset) {
                        open = Some(k * per_row as usize + j);
                    }
                }
            });
        }
    });
    open
}

/// The newest version of each new picture into Compose, beside what is there.
fn compose(studio: &mut Studio) {
    let Some(x) = &studio.pics.extracted else { return };
    let new: Vec<(PathBuf, String)> =
        x.newest().into_iter().filter(|c| c.file.is_file()).map(|c| (c.file.clone(), c.name.clone())).collect();
    let f = &mut studio.pics.compose;
    let left = new.iter().filter(|(p, _)| !f.pictures.iter().any(|(q, _)| q == p)).count();
    let fit = super::compose::MAX.saturating_sub(f.pictures.len());
    for (file, name) in &new {
        f.add(file.clone(), name);
    }
    if left > fit {
        studio.toast(format!("Compose takes up to {} pictures: {} didn't fit.", super::compose::MAX, left - fit), true);
    }
    studio.pics.tool = super::PicTool::Compose;
}

fn save_all(studio: &mut Studio) {
    let Some(x) = &studio.pics.extracted else { return };
    let files: Vec<(PathBuf, String)> = x
        .cards
        .iter()
        .map(|c| {
            (
                c.file.clone(),
                super::finish::file_stem(&if c.what == COMPLETED { format!("{} {COMPLETED}", c.name) } else { c.name.clone() }),
            )
        })
        .collect();
    // Headless check: no dialog, straight to the folder named.
    if let Some(dir) = std::env::var_os("ARTLAB_SAVE_TO") {
        return save_in(studio, &files, Path::new(&dir));
    }
    crate::ui::pick_file(studio, crate::state::FilePurpose::SavePictures(files));
}

/// The files into `dir` under their names; nothing there is written over.
pub(super) fn save_in(studio: &mut Studio, files: &[(PathBuf, String)], dir: &Path) {
    let mut saved = 0;
    for (file, stem) in files {
        match copy_beside(file, dir, stem) {
            Ok(_) => saved += 1,
            Err(e) => return studio.toast(format!("Saved {saved} of {}. Couldn't save {stem}: {e}", files.len()), true),
        }
    }
    studio.toast(format!("Saved {saved} picture{} in {}", if saved == 1 { "" } else { "s" }, dir.display()), false);
}

/// Copy `file` into `dir` as `stem`, or `stem-2` and so on where that name is taken.
fn copy_beside(file: &Path, dir: &Path, stem: &str) -> std::io::Result<PathBuf> {
    let ext = file.extension().map_or("png".into(), |e| e.to_string_lossy().into_owned());
    let mut from = std::fs::File::open(file)?;
    for k in 1.. {
        let to = dir.join(if k == 1 { format!("{stem}.{ext}") } else { format!("{stem}-{k}.{ext}") });
        match std::fs::File::create_new(&to) {
            Ok(mut out) => {
                std::io::copy(&mut from, &mut out)?;
                return Ok(to);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thing over columns `x` of the mask.
    fn thing(dir: &Path, name: &str, x: std::ops::Range<u32>) -> Thing {
        let mask = dir.join(format!("{name}-{}-{}.png", x.start, x.end));
        GrayImage::from_fn(288, 288, |cx, _| image::Luma([if x.contains(&cx) { 255 } else { 0 }])).save(&mask).unwrap();
        Thing { name: name.into(), mask, small: PathBuf::new(), score: 0.9, area: [x.start, 0, x.end, 288] }
    }

    fn finds(things: Vec<Thing>, missing: &[&str]) -> Finds {
        Finds { things, missing: missing.iter().map(|m| m.to_string()).collect(), seconds: 1.0 }
    }

    fn names(f: &ExtractForm) -> Vec<&str> {
        f.items.iter().map(|i| i.name.as_str()).collect()
    }

    #[test]
    fn words_replace_what_words_found_and_clicks_stay() {
        let d = tempfile::tempdir().unwrap();
        let t = |n: &str, x| thing(d.path(), n, x);
        let mut f = ExtractForm::default();
        f.take(&Ask::Look, finds(vec![t("dog 1", 0..50), t("dog 2", 100..150)], &["cat"]));
        assert_eq!((names(&f), f.note.as_deref()), (vec!["dog 1", "dog 2"], Some("No cat found.")));
        // A click: the likely reading comes first, the biggest is listed first.
        let id = f.new_id();
        f.take(&Ask::Clicked(id), finds(vec![t("thing", 200..230), t("thing", 200..260), t("thing", 200..210)], &[]));
        let i = &f.items[2];
        assert_eq!((i.name.as_str(), i.size, i.readings.len(), i.thing().area[2]), ("thing", 1, 3, 230));
        assert_eq!(f.note, None);
        // Colours differ while there are enough.
        assert_eq!(f.items.iter().map(|i| i.colour).collect::<Vec<_>>(), [0, 1, 2]);
        // Other words: the dogs go, the clicked thing stays and isn't listed twice.
        f.take(&Ask::Look, finds(vec![t("ball", 60..80), t("cup", 200..231)], &[]));
        assert_eq!(names(&f), ["thing", "ball"]);
        // A click on what a word found keeps the name.
        let id = f.new_id();
        f.items[1].on = false;
        f.take(&Ask::Clicked(id), finds(vec![t("thing", 60..81)], &[]));
        assert_eq!((names(&f), f.items[1].on, f.items[1].clicked), (vec!["thing", "ball"], true, true));
        f.take(&Ask::Clicked(99), finds(vec![], &[]));
        assert_eq!((f.items.len(), f.note.as_deref()), (2, Some("Nothing found there.")));
        // The next one clicked gets a name of its own.
        let id = f.new_id();
        f.take(&Ask::Clicked(id), finds(vec![t("thing", 270..288)], &[]));
        assert_eq!(names(&f), ["thing", "ball", "thing 2"]);
        // What is ticked goes into the run under its name.
        f.items[0].on = false;
        f.items[1].name = "red ball".into();
        assert_eq!(f.picked().iter().map(|t| t.name.as_str()).collect::<Vec<_>>(), ["red ball", "thing 2"]);
    }

    #[test]
    fn the_smallest_thing_is_the_one_pointed_at() {
        let d = tempfile::tempdir().unwrap();
        let mut f = ExtractForm::default();
        f.take(&Ask::Look, finds(vec![thing(d.path(), "dog", 0..200), thing(d.path(), "ball", 50..70)], &[]));
        assert_eq!((f.at(60.0 / 288.0, 0.5), f.at(0.5, 0.5), f.at(0.9, 0.5)), (Some(1), Some(0), None));
    }

    #[test]
    fn saving_writes_nothing_over() {
        let d = tempfile::tempdir().unwrap();
        let src = d.path().join("picture-1.png");
        std::fs::write(&src, b"new").unwrap();
        std::fs::write(d.path().join("dog.png"), b"old").unwrap();
        let to = |s: &str| copy_beside(&src, d.path(), s).unwrap().file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!((to("dog"), to("dog"), to("ball")), ("dog-2.png".into(), "dog-3.png".into(), "ball.png".into()));
        assert_eq!(std::fs::read(d.path().join("dog.png")).unwrap(), b"old");
        assert_eq!(std::fs::read(d.path().join("dog-3.png")).unwrap(), b"new");
    }

    #[test]
    fn compose_gets_the_background_and_the_newest_of_each() {
        let card = |a: &str, f: &str, what| Card { asset: a.into(), file: f.into(), name: a.into(), what };
        let x = Extracted {
            task: 1,
            from: Source { asset: "s".into(), file: "s.png".into(), into: None },
            name: "s".into(),
            cards: vec![
                card("dog", "1", AS_IT_WAS),
                card("dog", "2", COMPLETED),
                card("ball", "3", AS_IT_WAS),
                card("bg", "4", BACKGROUND),
            ],
        };
        assert_eq!(x.newest().iter().map(|c| c.file.to_str().unwrap()).collect::<Vec<_>>(), ["4", "2", "3"]);
        assert!(x.holds("s") && x.holds("dog") && !x.holds("cat"));
    }

    /// A double-click on a row, words, Enter: the thing has that name and is ticked as before.
    #[test]
    fn a_double_click_renames_and_the_cross_removes() {
        let d = tempfile::tempdir().unwrap();
        let mut s = crate::state::tests::studio_in(d.path());
        s.pics.extract.take(&Ask::Look, finds(vec![thing(d.path(), "dog", 0..200), thing(d.path(), "ball", 210..230)], &[]));
        let ctx = egui::Context::default();
        theme::apply(&ctx);
        let mut time = 0.0;
        let mut frame = |s: &mut Studio, events: Vec<egui::Event>| {
            time += 0.05;
            let input = egui::RawInput {
                time: Some(time),
                screen_rect: Some(egui::Rect::from_min_size(pos2(0.0, 0.0), vec2(300.0, 300.0))),
                events,
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| list(ui, s, &ui.ctx().clone()));
            out.textures_delta.clear();
        };
        // The first row's middle, below the heading.
        let at = pos2(120.0, 55.0);
        let press =
            |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        let key = |key, modifiers| egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers };
        frame(&mut s, vec![egui::Event::PointerMoved(at)]);
        let button = |pressed| press(at, pressed);
        for _ in 0..2 {
            frame(&mut s, vec![button(true)]);
            frame(&mut s, vec![button(false)]);
        }
        assert!(s.pics.extract.renaming.is_some() && s.pics.extract.items[0].on);
        frame(&mut s, vec![]);
        frame(&mut s, vec![key(egui::Key::A, egui::Modifiers::COMMAND)]);
        frame(&mut s, vec![egui::Event::Text("Bella".into())]);
        frame(&mut s, vec![key(egui::Key::Enter, egui::Modifiers::NONE)]);
        frame(&mut s, vec![]);
        assert_eq!((s.pics.extract.items[0].name.as_str(), s.pics.extract.renaming.is_none()), ("Bella", true));
        assert_eq!(s.pics.extract.picked()[0].name, "Bella");

        // The cross at the row's end: the thing goes, the other one stays ticked.
        // The search still running has a line above the list.
        let cross = pos2(283.0, 95.0);
        let id = s.pics.extract.items[0].id;
        s.pics.extract.finding.push((5, Ask::Clicked(id)));
        frame(&mut s, vec![egui::Event::PointerMoved(cross)]);
        frame(&mut s, vec![press(cross, true)]);
        frame(&mut s, vec![press(cross, false)]);
        assert_eq!((names(&s.pics.extract), s.pics.extract.items[0].on), (vec!["ball"], true));
        assert!(s.pics.extract.finding.is_empty(), "a late answer doesn't bring it back");
    }
}
