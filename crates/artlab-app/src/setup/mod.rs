//! Setup (docs/setup-and-models.md#model-sets): a large modal window over the dimmed studio, a list of pages on the left (Overview; the
//! studios 3D, Image, Video, Music and the prompt helper; Engines, Folders, Defaults, Licences) and the page on the right.
//!
//! Changes apply at once: the controls change `studio.settings_edit`, and whenever it differs from what was saved last
//! and no control is in use (no drag, no text field with the cursor in it), it is saved. Undo in the header steps back.

mod chip;
mod instructions;
mod models;
pub(crate) use chip::{chip, restore_set};
mod pages;

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use artlab_core::Settings;
use artlab_core::settings::SetModel;
use artlab_engines::catalog::{Check, ComponentStatus, Kind as ComponentKind, Resolved, RoleFile};
use artlab_pipeline::{TaskId, human_bytes};
use bevy_egui::egui;
use egui::{Color32, Margin, RichText, Sense, Stroke, vec2};

use crate::state::{FilePurpose, Studio, TaskState};
use crate::theme::{self, ACCENT, BAD, CARD, CARD_HI, LINE, OK, PANEL, TEXT, TEXT2, TEXT3, WARN, icon};

/// A page of Setup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Page {
    #[default]
    Overview,
    ThreeD,
    Model(SetModel),
    /// The prompt helper's instructions (docs/prompt-helper.md#your-own-instructions).
    Instructions,
    Engines,
    Folders,
    /// The password of hidden assets (docs/hidden-assets.md#encryption).
    Hidden,
    Defaults,
    Licences,
}

/// What a file dialog opened from Setup is for.
#[derive(Debug, Clone, PartialEq)]
pub enum Pick {
    /// One role's file in a set.
    RoleFile {
        model: SetModel,
        set: String,
        role: &'static str,
    },
    /// A set's LoRA folder.
    LoraDir {
        model: SetModel,
        set: String,
    },
    /// A set's Fast LoRA.
    FastLora {
        model: SetModel,
        set: String,
    },
    /// An engine binary of the person's own (an `EnginePaths` field).
    Engine(&'static str),
    Library,
    Models,
    /// Another "My models" folder.
    AddModelFolder,
    /// A file of the person's own in place of a download's (docs/setup-and-models.md#model-sets: FLUX.2 klein).
    WeightFile {
        id: &'static str,
        name: &'static str,
    },
}

pub type RoleMenuMap = HashMap<(SetModel, &'static str), Vec<(PathBuf, u64, Check)>>;

/// Setup's own state.
#[derive(Default)]
pub struct SetupState {
    pub page: Page,
    /// The set shown on each model page, by name; none: the one in use.
    pub shown: HashMap<SetModel, String>,
    /// Settings before each change, newest last.
    pub undo: Vec<Settings>,
    /// What was saved last; `studio.settings_edit` is saved when it differs and no control is in use.
    pub saved: Option<Settings>,
    /// Role files with their sizes, by model and set name, worked out once per saved state.
    pub roles: HashMap<(SetModel, String), Vec<(RoleFile, u64)>>,
    /// The files a role's menu offers.
    pub menu: RoleMenuMap,
    /// Disk use on the Overview, and when it was measured; measured again after `refresh_status` and `refresh_assets`.
    pub disk: Option<(Instant, artlab_pipeline::disk::DiskUse)>,
    /// A set being renamed: model, set name, the new name.
    pub rename: Option<(SetModel, String, String)>,
    /// The 3D page's opened row.
    pub open: Option<&'static str>,
    pub saved_at: Option<Instant>,
    /// The window opened this frame (text input elsewhere is dropped, so saving isn't held up).
    pub just_opened: bool,
    /// Instructions: the task shown, the instruction open (none: artlab's), one being renamed (old, new), a LoRA
    /// file name being typed, artlab's instructions as read.
    pub wording_task: artlab_core::wording::WordingTask,
    pub wording_open: Option<String>,
    pub wording_rename: Option<(String, String)>,
    pub wording_lora: String,
    pub builtin: HashMap<artlab_core::wording::WordingTask, Result<String, String>>,
}

impl SetupState {
    fn forget(&mut self) {
        self.roles.clear();
        self.menu.clear();
        self.builtin.clear();
    }
}

/// Open Setup at its last page (the Overview when something a studio needs is missing).
pub(crate) fn open(studio: &mut Studio) {
    studio.refresh_status();
    studio.settings_edit = studio.runner.settings();
    studio.setup.saved = Some(studio.settings_edit.clone());
    studio.setup.forget();
    studio.setup.just_opened = true;
    if studio.status.iter().any(|c| !c.ready && !c.optional) {
        studio.setup.page = Page::Overview;
    }
    studio.show_setup = true;
}

/// Open Setup at `page`.
pub(crate) fn open_at(studio: &mut Studio, page: Page) {
    open(studio);
    studio.setup.page = page;
}

/// Open Setup › Instructions at `task` (the wording menu's "Write your own").
pub(crate) fn open_instructions(studio: &mut Studio, task: artlab_core::wording::WordingTask) {
    open_at(studio, Page::Instructions);
    if studio.setup.wording_task != task {
        studio.setup.wording_task = task;
        studio.setup.wording_open = None;
    }
}

/// A page by its short name (the `ARTLAB_SETUP` names); unknown: the Overview.
pub(crate) fn page_named(name: &str) -> Page {
    match name {
        "3d" => Page::ThreeD,
        "engines" => Page::Engines,
        "folders" => Page::Folders,
        "hidden" => Page::Hidden,
        "defaults" => Page::Defaults,
        "licences" => Page::Licences,
        "instructions" => Page::Instructions,
        other => SetModel::from_key(other).map(Page::Model).unwrap_or(Page::Overview),
    }
}

/// Something a page asks for, done after it is drawn.
enum Act {
    Pick(Pick),
    Install(&'static str),
    Cancel(TaskId),
    Page(Page),
    Undo,
    CheckAgain,
    Close,
}

pub(crate) fn window(ctx: &egui::Context, studio: &mut Studio) {
    if !studio.show_setup {
        return;
    }
    if std::mem::take(&mut studio.setup.just_opened) {
        ctx.memory_mut(|m| m.stop_text_input());
    }
    let screen = ctx.content_rect();
    let size = vec2(1260f32.min(screen.width() - 32.0), 860f32.min(screen.height() - 32.0));
    let frame = egui::Frame::new().fill(*PANEL).stroke(Stroke::new(1.0, *LINE)).corner_radius(18).inner_margin(Margin::ZERO);
    let mut acts = Vec::new();
    let r = egui::Modal::new("setup".into()).backdrop_color(theme::BACKDROP).frame(frame).show(ctx, |ui| {
        let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
        let nav_rect = egui::Rect::from_min_size(rect.min, vec2(NAV, size.y));
        ui.painter().vline(nav_rect.right(), rect.y_range(), Stroke::new(1.0, *LINE));
        nav(&mut ui.new_child(egui::UiBuilder::new().max_rect(nav_rect)), studio, nav_rect, &mut acts);
        let body = egui::Rect::from_min_max(egui::pos2(nav_rect.right() + 28.0, rect.top() + 20.0), rect.max - vec2(22.0, 14.0));
        let mut page_ui = ui.new_child(egui::UiBuilder::new().max_rect(body).layout(egui::Layout::top_down(egui::Align::Min)));
        page_ui.set_clip_rect(body.expand(4.0));
        page_ui.spacing_mut().item_spacing = vec2(8.0, 6.0);
        page(&mut page_ui, studio, &mut acts);
    });
    if r.should_close() {
        acts.push(Act::Close);
    }
    for a in acts {
        match a {
            Act::Pick(p) => pick(studio, p),
            Act::Install(id) => {
                let t = studio.runner.install(id);
                studio.installs.insert(id.to_string(), t);
            }
            Act::Cancel(t) => studio.runner.cancel(t),
            Act::Page(p) => studio.setup.page = p,
            Act::Undo => undo(studio),
            Act::CheckAgain => {
                studio.setup.forget();
                studio.refresh_status();
            }
            Act::Close => {
                ctx.memory_mut(|m| m.stop_text_input());
                commit(ctx, studio, true);
                studio.show_setup = false;
            }
        }
    }
    commit(ctx, studio, false);
}

/// Save `settings_edit` when it changed and no control is in use (or `now`).
fn commit(ctx: &egui::Context, studio: &mut Studio, now: bool) {
    let Some(saved) = studio.setup.saved.clone() else { return };
    if studio.settings_edit == saved {
        return;
    }
    if !now && (ctx.egui_is_using_pointer() || ctx.memory(|m| m.focused().is_some())) {
        return;
    }
    let mut s = studio.settings_edit.clone();
    s.model_sets.normalize();
    match studio.runner.save_settings(s.clone()) {
        Ok(()) => {
            studio.setup.undo.push(saved.clone());
            if studio.setup.undo.len() > 40 {
                studio.setup.undo.remove(0);
            }
            after_save(studio, &saved, s);
            ctx.request_repaint();
        }
        Err(e) => studio.toast(format!("Couldn't save the settings: {e:#}"), true),
    }
}

fn after_save(studio: &mut Studio, before: &Settings, s: Settings) {
    studio.theme = s.theme;
    studio.finish_faces = s.finish.faces;
    studio.model_res = s.model.res;
    studio.picture_model = s.picture.model;
    studio.model_form.gss = s.model.gss;
    studio.game_forms.clear();
    let library = s.library_dir != before.library_dir;
    studio.settings_edit = s.clone();
    studio.setup.saved = Some(s);
    studio.setup.saved_at = Some(Instant::now());
    studio.setup.forget();
    studio.refresh_status();
    if library {
        // The other library's hidden assets are locked; what is open in the tools may be theirs.
        studio.vault.hide_again = true;
        studio.hidden.clear();
        studio.textures.clear();
        studio.refresh_assets();
    }
    crate::state::sets_changed(studio);
}

fn undo(studio: &mut Studio) {
    let Some(prev) = studio.setup.undo.pop() else { return };
    let before = studio.settings_edit.clone();
    match studio.runner.save_settings(prev.clone()) {
        Ok(()) => after_save(studio, &before, prev),
        Err(e) => studio.toast(format!("Couldn't undo: {e:#}"), true),
    }
}

fn pick(studio: &mut Studio, p: Pick) {
    if studio.file_pick.is_some() {
        return;
    }
    let start = match &p {
        Pick::FastLora { model, set } => Resolved::new(&studio.settings_edit)
            .with_set(*model, Some(set))
            .lora_dir(*model)
            .or_else(|| studio.settings_edit.model_folders.first().cloned()),
        Pick::RoleFile { .. } | Pick::WeightFile { .. } => studio.settings_edit.model_folders.first().cloned(),
        _ => None,
    };
    let (tx, rx) = std::sync::mpsc::channel();
    let q = p.clone();
    std::thread::spawn(move || {
        let mut d = rfd::FileDialog::new();
        if let Some(s) = start.filter(|s| s.is_dir()) {
            d = d.set_directory(s);
        }
        let got: Vec<PathBuf> = match q {
            Pick::RoleFile { .. } | Pick::WeightFile { .. } => {
                d.add_filter("Model files", &["gguf", "safetensors"]).pick_file().into_iter().collect()
            }
            Pick::FastLora { .. } => d.add_filter("LoRA", &["safetensors", "gguf"]).pick_file().into_iter().collect(),
            Pick::Engine(_) => d.pick_file().into_iter().collect(),
            _ => d.pick_folder().into_iter().collect(),
        };
        tx.send(got).ok();
    });
    studio.file_pick = Some((FilePurpose::Setup(p), std::sync::Mutex::new(rx)));
}

/// A file or folder picked for Setup: into `settings_edit` (saved at the next quiet frame).
pub(crate) fn files_picked(studio: &mut Studio, p: Pick, files: Vec<PathBuf>) {
    let Some(path) = files.into_iter().next() else { return };
    let s = &mut studio.settings_edit;
    match p {
        Pick::RoleFile { model, set, role } => {
            if let Some(i) = s.model_sets.get(model).index_of(&set) {
                s.model_sets.get_mut(model).sets[i].files.insert(role.into(), artlab_core::settings::Source::File(path));
            }
        }
        Pick::LoraDir { model, set } => {
            if let Some(i) = s.model_sets.get(model).index_of(&set) {
                s.model_sets.get_mut(model).sets[i].lora_dir = Some(path);
            }
        }
        Pick::FastLora { model, set } => {
            if let Some(i) = s.model_sets.get(model).index_of(&set) {
                let strength = match &s.model_sets.get(model).sets[i].recipe.fast.way {
                    Some(artlab_core::settings::FastWay::Lora { strength, .. }) => *strength,
                    _ => 1.0,
                };
                s.model_sets.get_mut(model).sets[i].recipe.fast.way = Some(artlab_core::settings::FastWay::Lora { file: path, strength });
            }
        }
        Pick::Engine(field) => {
            if let Some(slot) = pages::engine_slot(&mut s.engines, field) {
                *slot = Some(path);
            }
        }
        Pick::Library => s.library_dir = path,
        Pick::Models => s.models_dir = path,
        Pick::AddModelFolder => artlab_core::settings::add_model_folder(&mut s.model_folders, path),
        Pick::WeightFile { id, name } => {
            s.model_files.insert(artlab_engines::catalog::own_key(id, name), path);
        }
    }
}

// ------------------------------------------------------------------------------------------------ the frame

const NAV: f32 = 232.0;

fn nav(ui: &mut egui::Ui, studio: &Studio, rect: egui::Rect, acts: &mut Vec<Act>) {
    ui.painter().rect_filled(rect, egui::CornerRadius { nw: 18, sw: 18, ne: 0, se: 0 }, *theme::SIDE);
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect.shrink2(vec2(12.0, 18.0))));
    let ui = &mut child;
    ui.spacing_mut().item_spacing.y = 2.0;
    ui.horizontal(|ui| {
        ui.add_space(8.0);
        ui.label(RichText::new(format!("{}  Setup", icon::GEAR_SIX)).font(theme::semibold(16.0)).color(*TEXT));
    });
    ui.add_space(12.0);
    let current = studio.setup.page;
    let mut item = |ui: &mut egui::Ui, page: Page, glyph: &str, label: &str, dot: Option<Color32>| {
        let on = current == page;
        let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 32.0), Sense::click());
        if on || resp.hovered() {
            ui.painter().rect_filled(r, 8, if on { *CARD_HI } else { *CARD });
        }
        let fg = if on { *TEXT } else { *TEXT2 };
        ui.painter().text(r.left_center() + vec2(12.0, 0.0), egui::Align2::LEFT_CENTER, glyph, egui::FontId::proportional(16.0), fg);
        ui.painter().text(
            r.left_center() + vec2(38.0, 0.0),
            egui::Align2::LEFT_CENTER,
            label,
            if on { theme::medium(13.5) } else { egui::FontId::proportional(13.5) },
            fg,
        );
        if let Some(c) = dot {
            ui.painter().circle_filled(r.right_center() - vec2(14.0, 0.0), 3.5, c);
        }
        if resp.clicked() {
            acts.push(Act::Page(page));
        }
    };
    item(ui, Page::Overview, icon::HOUSE, "Overview", None);
    group(ui, "STUDIOS");
    item(ui, Page::ThreeD, icon::CUBE, "3D", Some(state_colour(studio_state(studio, Page::ThreeD).0)));
    for (m, glyph) in [
        (SetModel::QwenImage, icon::IMAGE),
        (SetModel::H3, icon::VIDEO_CAMERA),
        (SetModel::AceMusic, icon::MUSIC_NOTES),
        (SetModel::Helper, icon::SPARKLE),
    ] {
        item(ui, Page::Model(m), glyph, m.studio(), Some(state_colour(studio_state(studio, Page::Model(m)).0)));
    }
    item(ui, Page::Instructions, icon::NOTE_PENCIL, "Helper instructions", None);
    group(ui, "GENERAL");
    item(ui, Page::Engines, icon::CPU, "Engines", None);
    item(ui, Page::Folders, icon::FOLDER, "Folders", None);
    item(ui, Page::Hidden, icon::EYE_SLASH, "Hidden assets", None);
    item(ui, Page::Defaults, icon::SLIDERS_HORIZONTAL, "Defaults", None);
    item(ui, Page::Licences, icon::SCROLL, "Licences", None);
    let bottom = rect.bottom() - 70.0;
    let mut foot = ui.new_child(
        egui::UiBuilder::new().max_rect(egui::Rect::from_min_max(egui::pos2(rect.left() + 20.0, bottom), rect.max - vec2(16.0, 12.0))),
    );
    foot.label(
        RichText::new("Changes are saved as you make them. Nothing is downloaded until you press its button.").size(11.5).color(*TEXT3),
    );
}

fn group(ui: &mut egui::Ui, title: &str) {
    ui.add_space(12.0);
    ui.horizontal(|ui| {
        ui.add_space(12.0);
        ui.label(RichText::new(title).font(theme::medium(10.5)).color(*TEXT3).extra_letter_spacing(0.8));
    });
    ui.add_space(4.0);
}

/// How ready a studio is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ready {
    Yes,
    No,
}

fn state_colour(r: Ready) -> Color32 {
    match r {
        Ready::Yes => *OK,
        Ready::No => *BAD,
    }
}

/// Whether the set in use in `r` has the files a run of `m` needs.
fn has_files(r: &Resolved, m: SetModel) -> bool {
    match m {
        SetModel::QwenImage => r.qwen_image().is_ok(),
        SetModel::H3 => r.h3(false, false).is_ok(),
        SetModel::AceMusic => r.ace_music().is_ok(),
        SetModel::Helper => r.helper(None).is_some(),
    }
}

/// The same for `m`'s set `name`.
fn set_has_files(studio: &Studio, m: SetModel, name: &str) -> bool {
    has_files(&Resolved::new(&studio.runner.settings()).with_set(m, Some(name)), m)
}

/// A studio's readiness and a short line on it.
pub(crate) fn studio_state(studio: &Studio, page: Page) -> (Ready, String) {
    let st = |id: &str| studio.status.iter().find(|c| c.id == id);
    match page {
        Page::ThreeD => {
            let rows: Vec<&ComponentStatus> = studio.status.iter().filter(|c| pages::step_of(c.id).is_some()).collect();
            let missing = rows.iter().filter(|c| !c.ready && !c.optional).count();
            if missing > 0 {
                (Ready::No, format!("{missing} needed thing{} missing", if missing == 1 { "" } else { "s" }))
            } else {
                (Ready::Yes, "Ready".into())
            }
        }
        Page::Model(m) => {
            let r = Resolved::new(studio.setup.saved.as_ref().unwrap_or(&studio.settings_edit));
            let files_ok = has_files(&r, m);
            let engine_ok = match m {
                SetModel::QwenImage => r.sd_server.is_file(),
                SetModel::H3 => st(artlab_engines::catalog::SD_VULKAN.id).is_some_and(|c| c.ready),
                SetModel::AceMusic => st(artlab_engines::catalog::AUDIOCPP.id).is_some_and(|c| c.ready),
                SetModel::Helper => r.llama_server.is_file(),
            };
            match (files_ok, engine_ok) {
                (true, true) => (Ready::Yes, "Ready".into()),
                (false, _) => (Ready::No, "Model missing".into()),
                (true, false) => (Ready::No, "Engine missing".into()),
            }
        }
        _ => (Ready::Yes, String::new()),
    }
}

fn page(ui: &mut egui::Ui, studio: &mut Studio, acts: &mut Vec<Act>) {
    let p = studio.setup.page;
    let (title, sub, hint): (String, String, String) = match p {
        Page::Overview => ("Overview".into(), String::new(), pages::overview_line(studio)),
        Page::ThreeD => (
            "3D".into(),
            String::new(),
            "What each step of a 3D asset needs. Open a row for its files and the button that installs it.".into(),
        ),
        Page::Model(m) => (m.studio().into(), m.label().into(), models::hint(m)),
        Page::Instructions => ("Helper instructions".into(), "Gemma 4 12B Heretic".into(), instructions::HINT.into()),
        Page::Engines => {
            ("Engines".into(), String::new(), "The programs artlab runs. They all come with artlab: there is nothing to install.".into())
        }
        Page::Folders => {
            ("Folders".into(), String::new(), "Where artlab keeps things, and where it looks for model files of your own.".into())
        }
        Page::Hidden => ("Hidden assets".into(), String::new(), String::new()),
        Page::Defaults => (
            "Defaults".into(),
            String::new(),
            "How artlab looks, and what new work starts with. Each studio can change the latter for one run.".into(),
        ),
        Page::Licences => {
            ("Licences".into(), String::new(), "The licences of the models and engines, and the credits they ask for.".into())
        }
    };
    // Header: title, model, state; Saved · Undo; close.
    ui.horizontal(|ui| {
        ui.label(RichText::new(&title).font(theme::semibold(22.0)).color(*TEXT));
        if !sub.is_empty() {
            ui.label(RichText::new(&sub).size(14.0).color(*TEXT2));
        }
        if matches!(p, Page::ThreeD | Page::Model(_)) {
            let (ready, line) = studio_state(studio, p);
            let extra = if let Page::Model(m) = p {
                let n = studio.settings_edit.model_sets.get(m).sets.len();
                format!("{line} · {n} set{}", if n == 1 { "" } else { "s" })
            } else {
                line
            };
            pill(ui, &extra, state_colour(ready));
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .add(
                    egui::Button::new(RichText::new(icon::X).size(16.0).color(*TEXT2))
                        .fill(*CARD)
                        .corner_radius(9)
                        .min_size(vec2(32.0, 32.0)),
                )
                .on_hover_text("Close (Esc)")
                .clicked()
            {
                acts.push(Act::Close);
            }
            ui.add_space(8.0);
            let can_undo = !studio.setup.undo.is_empty();
            if theme::link(ui, "", "Undo", can_undo).on_hover_text("Take back the last change").clicked() {
                acts.push(Act::Undo);
            }
            let saved = if studio.setup.saved_at.is_some() { "Saved ·" } else { "" };
            ui.label(RichText::new(saved).size(12.0).color(*TEXT3));
            if theme::link(ui, icon::ARROWS_CLOCKWISE, "Check again", true)
                .on_hover_text("Look for engines and model files again")
                .clicked()
            {
                acts.push(Act::CheckAgain);
            }
        });
    });
    if !hint.is_empty() {
        ui.label(RichText::new(&hint).size(12.0).color(*TEXT3));
    }
    ui.add_space(8.0);
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        ui.set_width(ui.available_width() - 8.0);
        match p {
            Page::Overview => pages::overview(ui, studio, acts),
            Page::ThreeD => pages::three_d(ui, studio, acts),
            Page::Model(m) => models::page(ui, studio, m, acts),
            Page::Instructions => instructions::page(ui, studio, acts),
            Page::Engines => pages::engines(ui, studio, acts),
            Page::Folders => pages::folders(ui, studio, acts),
            Page::Hidden => crate::vault::page(ui, studio),
            Page::Defaults => pages::defaults(ui, studio),
            Page::Licences => pages::licences(ui, studio),
        }
        ui.add_space(12.0);
    });
}

// ------------------------------------------------------------------------------------------------ small parts

fn pill(ui: &mut egui::Ui, text: &str, colour: Color32) {
    egui::Frame::new().fill(theme::faded(colour, 0.12)).corner_radius(99).inner_margin(Margin::symmetric(9, 3)).show(ui, |ui| {
        ui.label(RichText::new(text).size(11.5).color(colour));
    });
}

fn heading(ui: &mut egui::Ui, text: &str) {
    ui.add_space(6.0);
    ui.label(RichText::new(text.to_uppercase()).font(theme::medium(11.0)).color(*TEXT3).extra_letter_spacing(0.8));
    ui.add_space(2.0);
}

/// ✓, ! or ✗ with its colour, for a check.
fn check_mark(c: &Check) -> (&'static str, Color32) {
    match c {
        Check::Ok(_) => ("✓", *OK),
        Check::Warn(_) => ("!", *WARN),
        Check::Missing(_) => ("✗", *BAD),
    }
}

/// The Download button of a catalogue row, or its progress while it runs.
fn install_control(ui: &mut egui::Ui, studio: &Studio, c: &ComponentStatus, acts: &mut Vec<Act>) {
    let task = studio.installs.get(c.id).copied().and_then(|id| studio.tasks.get(&id).map(|t| (id, t.clone())));
    if let Some((id, t)) = task.filter(|(_, t)| t.active()) {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("Cancel").clicked() {
                acts.push(Act::Cancel(id));
            }
            crate::ui::progress(ui, t.state == TaskState::Queued, t.progress.as_ref(), ui.available_width().min(220.0));
        });
        return;
    }
    if c.kind != ComponentKind::Weights {
        return;
    }
    let r = theme::accent_button(ui, icon::DOWNLOAD_SIMPLE, &format!("Download {}", human_bytes(c.bytes)), true)
        .on_hover_text(format!("{}\nFrom: {}\nLicence: {}", c.label, c.route, c.licence));
    if r.clicked() {
        acts.push(Act::Install(c.id));
    }
}

/// A path in a text field (saved when the cursor leaves it) and a Pick button.
fn path_row(ui: &mut egui::Ui, id: &str, value: &mut Option<PathBuf>, hint: &str, pick: Option<Pick>, acts: &mut Vec<Act>) {
    path_row_in(ui, id, value, hint, pick, true, acts);
}

/// A path field that can't be emptied (the Library and Models folders).
fn required_path_row(ui: &mut egui::Ui, id: &str, value: &mut PathBuf, pick: Pick, acts: &mut Vec<Act>) {
    let mut v = Some(value.clone());
    path_row_in(ui, id, &mut v, "", Some(pick), false, acts);
    if let Some(v) = v.filter(|v| !v.as_os_str().is_empty()) {
        *value = v;
    }
}

fn path_row_in(ui: &mut egui::Ui, id: &str, value: &mut Option<PathBuf>, hint: &str, pick: Option<Pick>, clear: bool, acts: &mut Vec<Act>) {
    ui.horizontal(|ui| {
        let mut s = value.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
        let w = ui.available_width() - if pick.is_some() { 150.0 } else { 70.0 };
        let r = ui.add(egui::TextEdit::singleline(&mut s).id_salt(id).desired_width(w.max(120.0)).hint_text(hint));
        if r.changed() {
            *value = (!s.trim().is_empty()).then(|| PathBuf::from(s.trim()));
        }
        if let Some(p) = pick
            && theme::button(ui, icon::FOLDER_OPEN, "Pick…", true).clicked()
        {
            acts.push(Act::Pick(p));
        }
        if clear && value.is_some() && theme::link(ui, "", "Clear", true).clicked() {
            *value = None;
        }
    });
}

fn size_text(bytes: u64) -> String {
    if bytes == 0 { String::new() } else { human_bytes(bytes) }
}

/// A file name, shortened for a row.
fn file_name(p: &std::path::Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| p.display().to_string())
}

/// A path with the home folder as ~.
fn tilde(p: &std::path::Path) -> String {
    match std::env::var_os("HOME").map(PathBuf::from) {
        Some(h) if p.starts_with(&h) => format!("~/{}", p.strip_prefix(&h).unwrap().display()),
        _ => p.display().to_string(),
    }
}

/// A card with the page's look.
fn card(ui: &mut egui::Ui, body: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new().fill(*CARD).corner_radius(12).inner_margin(Margin::symmetric(14, 12)).show(ui, |ui| {
        ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
            ui.set_width(ui.available_width());
            body(ui);
        });
    });
}

fn accent_text(text: impl Into<String>) -> RichText {
    RichText::new(text).color(*ACCENT)
}
