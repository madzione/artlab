//! Image › Styles (docs/image-studio.md#art-styles): create, edit, customize and import reusable art styles
//! with generated or imported reference images, plus Prompt Helper style extraction from any picture.

use std::path::PathBuf;

use artlab_core::plan::Step;
use artlab_core::settings::SetModel;
use artlab_core::styles::{DEFAULT_REF_SUBJECTS, MAX_REFS, STYLE_CATEGORIES, builtin_presets};
use artlab_core::{Asset, AssetId};
use artlab_pipeline::{
    ADDING_STYLE_REF, CREATING_STYLE, DEFAULT_REF_SIZE, Event, EventKind, IMPORTING_STYLE, StyleAddRefJob, StyleCreateJob, StyleImportJob,
    TaskId, WordsJob, WordsTask, image_studio,
};
use bevy_egui::egui;
use egui::{RichText, Sense, vec2};

use super::generate::{Quality, STEP_RANGE, loras, picked_loras};
use crate::fresh::What;
use crate::state::{FilePurpose, HelperFor, Studio, TaskState, TaskView};
use crate::theme::{self, ACCENT, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::ui::{random_seed, thumb, truncate};

/// Sub-tab inside the Styles tool panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StyleTab {
    #[default]
    Create,
    Import,
}

/// Source filter in the Styles library stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LibraryFilter {
    #[default]
    All,
    Mine,
    Builtin,
}

/// What the user is currently inspecting in the Styles stage lightbox.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InspectRef {
    pub style_id: String,
    pub ref_index: usize,
}

#[derive(Clone)]
pub struct StyleForm {
    pub tab: StyleTab,

    // --- Create (Qwen-Image 2.1 generated reference images) ---
    pub name: String,
    pub category: String,
    pub description: String,
    pub negative: Option<String>,
    pub notes: String,
    /// Number of showcase reference images to generate (1..=MAX_REFS; default 1).
    pub ref_count: u32,
    /// Editable showcase subjects per slot (always length MAX_REFS).
    pub subjects: [String; MAX_REFS],
    pub quality: Quality,
    pub steps: u32,
    pub guidance: f32,
    pub set_steps: (u32, u32),
    pub fixed_seed: bool,
    pub seed: u64,
    pub loras: Vec<(String, f32)>,

    // --- Import (from existing image files or Library pictures) ---
    pub import_name: String,
    pub import_category: String,
    pub import_description: String,
    pub import_negative: Option<String>,
    pub import_notes: String,
    /// `(path, optional_source_asset_id, subject_label)`.
    pub import_sources: Vec<(PathBuf, Option<AssetId>, String)>,

    // --- Stage UI state ---
    pub search: String,
    pub filter: LibraryFilter,
    pub category_filter: String,
    pub renaming: Option<(String, String)>,
    pub editing: Option<(String, String, String, String)>,
    pub add_ref_subject: String,
    pub inspect: Option<InspectRef>,
}

impl Default for StyleForm {
    fn default() -> Self {
        Self {
            tab: StyleTab::Create,
            name: String::new(),
            category: String::new(),
            description: String::new(),
            negative: None,
            notes: String::new(),
            ref_count: 1,
            subjects: DEFAULT_REF_SUBJECTS.map(str::to_string),
            quality: Quality::Standard,
            steps: image_studio::DRAFT_STEPS,
            guidance: image_studio::CFG_SCALE,
            set_steps: (image_studio::DRAFT_STEPS, image_studio::TURBO_STEPS),
            fixed_seed: false,
            seed: 42,
            loras: Vec::new(),
            import_name: String::new(),
            import_category: String::new(),
            import_description: String::new(),
            import_negative: None,
            import_notes: String::new(),
            import_sources: Vec::new(),
            search: String::new(),
            filter: LibraryFilter::All,
            category_filter: String::new(),
            renaming: None,
            editing: None,
            add_ref_subject: String::new(),
            inspect: None,
        }
    }
}

impl StyleForm {
    pub(crate) fn fresh(studio: &Studio) -> Self {
        let mut f = Self::default();
        f.follow(&studio.recipe(SetModel::QwenImage));
        f
    }

    pub(crate) fn follow(&mut self, r: &artlab_core::settings::Recipe) {
        let steps = r.standard.run_steps().unwrap_or(image_studio::DRAFT_STEPS);
        self.guidance = r.standard.guidance.unwrap_or(image_studio::CFG_SCALE);
        self.set_steps = (steps, r.fast.draw.run_steps().unwrap_or(image_studio::TURBO_STEPS));
        if self.quality == Quality::Custom {
            self.quality = Quality::Standard;
        }
        self.steps = steps;
    }

    pub(crate) fn start_over(&mut self, what: What, fresh: Self) {
        let old = self.clone();
        *self = match what {
            What::All => Self { tab: old.tab, ..fresh },
            What::Inputs => Self {
                name: String::new(),
                category: String::new(),
                description: String::new(),
                negative: None,
                notes: String::new(),
                subjects: DEFAULT_REF_SUBJECTS.map(str::to_string),
                import_name: String::new(),
                import_category: String::new(),
                import_description: String::new(),
                import_negative: None,
                import_notes: String::new(),
                import_sources: Vec::new(),
                search: String::new(),
                renaming: None,
                editing: None,
                add_ref_subject: String::new(),
                inspect: None,
                ..old
            },
            What::Settings => Self {
                tab: old.tab,
                name: old.name,
                category: old.category,
                description: old.description,
                negative: old.negative,
                notes: old.notes,
                subjects: old.subjects,
                import_name: old.import_name,
                import_category: old.import_category,
                import_description: old.import_description,
                import_negative: old.import_negative,
                import_notes: old.import_notes,
                import_sources: old.import_sources,
                search: old.search,
                filter: old.filter,
                category_filter: old.category_filter,
                renaming: old.renaming,
                editing: old.editing,
                add_ref_subject: old.add_ref_subject,
                inspect: old.inspect,
                ..fresh
            },
        };
    }

    pub fn turbo(&self) -> bool {
        self.quality == Quality::Fast
    }

    pub fn run_steps(&self) -> u32 {
        self.quality.steps(self.set_steps).unwrap_or(self.steps)
    }

    pub fn active_subjects(&self) -> Vec<String> {
        let n = (self.ref_count as usize).clamp(1, MAX_REFS);
        self.subjects[..n].to_vec()
    }
}

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    theme::workspace_panel(
        ui,
        studio,
        icon::PALETTE,
        "Art styles",
        "Bundled starter styles are ready to pick in Generate, Compose, Edit and 3D › Picture. Create custom styles with generated or imported reference images.",
        |ui, studio| form(ui, studio, ctx),
        footer,
    );
}

fn form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    theme::segmented(
        ui,
        &mut studio.pics.style_form.tab,
        &[(StyleTab::Create, "Generate style", "with ref image"), (StyleTab::Import, "Import ref", "from pictures")],
    );
    ui.add_space(8.0);
    match studio.pics.style_form.tab {
        StyleTab::Create => create_form(ui, studio, ctx),
        StyleTab::Import => import_form(ui, studio, ctx),
    }
}

/// Prompt Helper action row to extract an art style description from a picture (Gemma 4 12B / Qwen3-VL).
fn describe_style_row(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, target: HelperFor, direct_pic: Option<PathBuf>) {
    let busy = studio.helper.as_ref().is_some_and(|h| !h.done);
    let mine = studio.helper.clone().filter(|h| h.target == target);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        if let Some(h) = &mine
            && !h.done
        {
            ui.add(egui::Spinner::new().size(12.0).color(*ACCENT));
            ui.label(theme::weak("Analyzing art style…"));
            if theme::link(ui, icon::X, "Cancel", true).clicked() {
                studio.runner.cancel(h.task);
            }
            return;
        }
        let can = super::helper::describer_ready(studio) && !busy;
        let hint = if can {
            "Use the prompt helper to extract strictly the visual art style (medium, brushwork, palette, lighting) from a picture"
        } else {
            "Needs the prompt helper (Gemma 4 12B Heretic) or Qwen3-VL in Setup"
        };
        if let Some(pic) = direct_pic {
            if theme::link(ui, icon::SPARKLE, "Extract style from picture", can).on_hover_text(hint).clicked() {
                describe_style(studio, pic, target);
            }
        } else {
            let btn = theme::link(ui, icon::SPARKLE, "Extract style from picture…", can).on_hover_text(hint);
            if can {
                let lib = studio.runner.library();
                let pics: Vec<(Asset, PathBuf)> = studio
                    .assets
                    .iter()
                    .filter_map(|o| o.current(Step::Picture).map(|r| (o.clone(), lib.abs(o, r))))
                    .filter(|(_, p)| p.is_file())
                    .take(30)
                    .collect();
                egui::Popup::menu(&btn).show(|ui| {
                    ui.set_min_width(230.0);
                    if ui.button(format!("{}  From a file…", icon::UPLOAD_SIMPLE)).clicked() {
                        crate::ui::pick_file(studio, FilePurpose::DescribeStyle(target));
                        ui.close();
                    }
                    if !pics.is_empty() {
                        ui.separator();
                        egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
                            for (o, p) in &pics {
                                let row = ui.horizontal(|ui| {
                                    if let Some(t) = thumb(ctx, &mut studio.textures, p, 96) {
                                        ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(24.0, 24.0)).corner_radius(4));
                                    }
                                    ui.selectable_label(false, truncate(&o.name, 24))
                                });
                                if row.inner.clicked() {
                                    describe_style(studio, p.clone(), target);
                                    ui.close();
                                }
                            }
                        });
                    }
                });
            }
        }
        if let Some(h) = &mine
            && h.done
            && theme::link(ui, icon::ARROW_COUNTER_CLOCKWISE, "Undo", true).clicked()
        {
            let prev = h.before.clone();
            match target {
                HelperFor::StyleCreateDesc => studio.pics.style_form.description = prev,
                HelperFor::StyleImportDesc => studio.pics.style_form.import_description = prev,
                _ => {}
            }
            studio.helper = None;
        }
    });
}

/// Queue `WordsTask::DescribeStyle` on the prompt helper for `file`.
pub(crate) fn describe_style(studio: &mut Studio, file: PathBuf, target: HelperFor) {
    if studio.helper.as_ref().is_some_and(|h| !h.done) {
        return studio.toast("The prompt helper is still busy with the last request.", true);
    }
    super::helper::start(studio, target, WordsJob { task: WordsTask::DescribeStyle, pictures: vec![file], ..Default::default() });
}

fn category_picker(ui: &mut egui::Ui, id: &str, value: &mut String) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Category").size(12.5).color(*TEXT2));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let shown = if value.trim().is_empty() { "Custom" } else { value.as_str() };
            egui::ComboBox::from_id_salt(id).width(150.0).selected_text(shown).show_ui(ui, |ui| {
                if ui.selectable_label(value.is_empty(), "Custom").clicked() {
                    value.clear();
                }
                for cat in STYLE_CATEGORIES {
                    if ui.selectable_label(value == cat, cat).clicked() {
                        *value = cat.to_string();
                    }
                }
            });
        });
    });
}

fn create_form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let ready = crate::ui::qwen_ready(studio);
    if !ready {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(format!("{}  Qwen-Image 2.1 isn't set up", icon::WARNING)).color(*WARN));
            ui.label(theme::weak("Point Setup at Qwen-Image 2.1's files to generate style reference images, or use Import ref."));
            if theme::link(ui, icon::GEAR_SIX, "Open Setup", true).clicked() {
                crate::ui::open_setup(studio);
            }
        });
        ui.add_space(6.0);
    }
    crate::setup::chip(ui, studio, SetModel::QwenImage);
    ui.add_space(6.0);

    if theme::fold(ui, "style-seed-from-starter", "Start from a template", false) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
            let cur_desc = studio.pics.style_form.description.trim().to_string();
            for p in builtin_presets() {
                let on = cur_desc == p.description;
                if theme::tag(ui, &p.name, on).on_hover_text(&p.description).clicked() {
                    let f = &mut studio.pics.style_form;
                    f.name = format!("{} (Custom)", p.name);
                    f.category = p.category.clone();
                    f.description = p.description.clone();
                    f.negative = if p.negative.is_empty() { None } else { Some(p.negative.clone()) };
                }
            }
        });
    }

    ui.add_space(6.0);
    theme::section(ui, "Style name");
    theme::text_box(ui, &mut studio.pics.style_form.name, "e.g. Pastel Botanical Ink (blank: auto-named)", 1);
    ui.add_space(4.0);
    category_picker(ui, "style-create-cat", &mut studio.pics.style_form.category);

    ui.add_space(6.0);
    theme::section(ui, "Style description");
    theme::text_box(
        ui,
        &mut studio.pics.style_form.description,
        "Describe medium, brushwork, colour palette, linework, lighting and texture…",
        4,
    );
    describe_style_row(ui, studio, ctx, HelperFor::StyleCreateDesc, None);

    let fast = super::fast_info(studio);
    let turbo_ready = fast.ready;
    let f = &mut studio.pics.style_form;
    let (std, quick) = f.set_steps;
    let live = !f.turbo() && f.guidance > 1.0;
    super::leave_out(ui, &mut f.negative, live);

    ui.add_space(6.0);
    let tw = theme::tile_width(ui, 2);
    ui.horizontal(|ui| {
        theme::tile(ui, tw, "Ref images", |ui| theme::stepper(ui, &mut f.ref_count, 1..=MAX_REFS as u32));
        theme::tile(ui, tw, "Seed", |ui| {
            ui.horizontal(|ui| {
                if f.fixed_seed {
                    ui.add(egui::DragValue::new(&mut f.seed).range(0..=u32::MAX as u64));
                } else {
                    ui.label(RichText::new("random").font(theme::medium(13.0)));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let hint = if f.fixed_seed { "Pick seeds at random" } else { "Start from a seed you choose" };
                    let colour = if f.fixed_seed { *TEXT3 } else { *ACCENT };
                    if ui.add(egui::Button::new(RichText::new(icon::SHUFFLE).color(colour)).frame(false)).on_hover_text(hint).clicked() {
                        f.fixed_seed = !f.fixed_seed;
                    }
                });
            });
        });
    });
    ui.label(theme::weak("1 strong self-contained showcase image by default; add up to 4 anytime."));

    if theme::fold(ui, "style-subjects", "Showcase subject", false) {
        let n = (f.ref_count as usize).clamp(1, MAX_REFS);
        for (i, default_subj) in DEFAULT_REF_SUBJECTS.iter().enumerate().take(n) {
            ui.label(theme::weak(format!("Reference {}", i + 1)));
            theme::text_box(ui, &mut f.subjects[i], default_subj, 2);
            ui.add_space(2.0);
        }
        if theme::link(ui, icon::ARROWS_CLOCKWISE, "Restore default subjects", true).clicked() {
            f.subjects = DEFAULT_REF_SUBJECTS.map(str::to_string);
        }
    }

    ui.add_space(6.0);
    theme::section(ui, "Quality");
    if !turbo_ready && f.quality == Quality::Fast {
        f.quality = Quality::of_steps(f.steps, std);
    }
    let fast_sub = format!("{quick} steps");
    let (std_sub, best_sub) = (format!("{std} steps"), format!("{} steps", std * 2));
    let why = fast.why.clone().unwrap_or_default();
    if theme::segmented_enabled(
        ui,
        &mut f.quality,
        &[(Quality::Fast, "Fast", &fast_sub), (Quality::Standard, "Standard", &std_sub), (Quality::Best, "Best", &best_sub)],
        &|q| (q == Quality::Fast && !turbo_ready).then_some(why.as_str()),
    ) && let Some(n) = f.quality.steps(f.set_steps).filter(|_| !f.turbo())
    {
        f.steps = n;
    }

    if theme::fold(ui, "style-adv", "Advanced", false) {
        let f = &mut studio.pics.style_form;
        if f.turbo() {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Steps").color(*TEXT));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(theme::weak(format!("{} · the set's Fast", f.set_steps.1)))
                });
            });
            ui.label(theme::weak("Fast draws as the set's recipe says (Setup › Image). Pick Standard or Best to set steps manually."));
        } else {
            let mut s = f.steps as f32;
            let (lo, hi) = (*STEP_RANGE.start(), *STEP_RANGE.end());
            if theme::slider_row(ui, "Steps", &format!("{}", f.steps), &mut s, lo as f32..=hi as f32).changed() {
                f.steps = (s.round() as u32).clamp(lo, hi);
                f.quality = Quality::of_steps(f.steps, f.set_steps.0);
            }
            ui.add_space(4.0);
            let mut g = f.guidance;
            theme::slider_row(ui, "Guidance", &format!("{g:.1}"), &mut g, 1.0..=8.0);
            f.guidance = (g * 10.0).round() / 10.0;
        }
        ui.add_space(6.0);
        theme::section(ui, "Notes (optional)");
        theme::text_box(ui, &mut f.notes, "e.g. works best for environments and portraits", 2);
        ui.add_space(6.0);
        loras(ui, studio, |s| &mut s.pics.style_form.loras);
    }
}

fn import_form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    theme::section(ui, &format!("Reference images ({}/{MAX_REFS})", studio.pics.style_form.import_sources.len()));
    let can_add = studio.pics.style_form.import_sources.len() < MAX_REFS;
    ui.horizontal(|ui| {
        if theme::button(ui, icon::UPLOAD_SIMPLE, "From file…", can_add).clicked() {
            crate::ui::pick_file(studio, FilePurpose::StyleRef);
        }
        let lib_btn = theme::button(ui, icon::IMAGE, "From Library", can_add);
        let lib = studio.runner.library();
        let pics: Vec<(Asset, PathBuf)> = studio
            .assets
            .iter()
            .filter_map(|o| o.current(Step::Picture).map(|r| (o.clone(), lib.abs(o, r))))
            .filter(|(_, p)| p.is_file())
            .take(40)
            .collect();
        egui::Popup::menu(&lib_btn).show(|ui| {
            ui.set_min_width(240.0);
            if pics.is_empty() {
                ui.label(theme::weak("No pictures in the Library yet."));
                return;
            }
            egui::ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
                for (o, p) in &pics {
                    let row = ui.horizontal(|ui| {
                        if let Some(t) = thumb(ctx, &mut studio.textures, p, 96) {
                            ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(24.0, 24.0)).corner_radius(4));
                        }
                        ui.selectable_label(false, truncate(&o.name, 26))
                    });
                    if row.inner.clicked() && studio.pics.style_form.import_sources.len() < MAX_REFS {
                        studio.pics.style_form.import_sources.push((p.clone(), Some(o.id.clone()), o.name.clone()));
                        if studio.pics.style_form.import_name.trim().is_empty() {
                            studio.pics.style_form.import_name = o.name.clone();
                        }
                        ui.close();
                    }
                }
            });
        });
    });

    if !studio.pics.style_form.import_sources.is_empty() {
        ui.add_space(6.0);
        let mut remove = None;
        let sources: Vec<(PathBuf, String)> =
            studio.pics.style_form.import_sources.iter().map(|(p, _, s)| (p.clone(), s.clone())).collect();
        for (i, (path, label)) in sources.iter().enumerate() {
            theme::card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    if let Some(t) = thumb(ctx, &mut studio.textures, path, 96) {
                        ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(36.0, 36.0)).corner_radius(6));
                    } else {
                        let (r, _) = ui.allocate_exact_size(vec2(36.0, 36.0), Sense::hover());
                        ui.painter().rect_filled(r, 6, *theme::CARD_HI);
                    }
                    ui.vertical(|ui| {
                        ui.label(RichText::new(truncate(label, 24)).size(12.5).color(*TEXT));
                        let fname = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                        ui.label(theme::weak(truncate(&fname, 28)));
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(egui::Button::new(RichText::new(icon::X).color(*TEXT2)).frame(false)).on_hover_text("Remove").clicked() {
                            remove = Some(i);
                        }
                    });
                });
            });
            ui.add_space(3.0);
        }
        if let Some(i) = remove {
            studio.pics.style_form.import_sources.remove(i);
        }
    } else {
        ui.add_space(4.0);
        ui.label(theme::weak("Pick 1–4 example pictures whose visual style you want to reuse."));
    }

    ui.add_space(6.0);
    theme::section(ui, "Style name");
    theme::text_box(ui, &mut studio.pics.style_form.import_name, "e.g. Vintage Botanical Print", 1);
    ui.add_space(4.0);
    category_picker(ui, "style-import-cat", &mut studio.pics.style_form.import_category);

    ui.add_space(6.0);
    theme::section(ui, "Style traits (optional)");
    theme::text_box(
        ui,
        &mut studio.pics.style_form.import_description,
        "Optional visual traits (medium, palette, brushwork) paired with the reference images",
        3,
    );
    let first_pic = studio.pics.style_form.import_sources.first().map(|(p, _, _)| p.clone());
    describe_style_row(ui, studio, ctx, HelperFor::StyleImportDesc, first_pic);
    super::leave_out(ui, &mut studio.pics.style_form.import_negative, true);

    ui.add_space(6.0);
    theme::section(ui, "Notes (optional)");
    theme::text_box(ui, &mut studio.pics.style_form.import_notes, "Optional notes about this style", 2);
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio) {
    match studio.pics.style_form.tab {
        StyleTab::Create => {
            let f = &studio.pics.style_form;
            let n = f.ref_count.clamp(1, MAX_REFS as u32);
            let steps = f.run_steps();
            let note = if f.fixed_seed {
                format!("{n} ref image{} · {DEFAULT_REF_SIZE}×{DEFAULT_REF_SIZE} · {steps} steps · seed {}", plural(n), f.seed)
            } else {
                format!("{n} ref image{} · {DEFAULT_REF_SIZE}×{DEFAULT_REF_SIZE} · {steps} steps · random seeds", plural(n))
            };
            crate::ws::footer_note(ui, &note);
            let ready = !f.description.trim().is_empty() && crate::ui::qwen_ready(studio);
            let est = studio.runner.estimate_style_create(&create_job(studio, 0));
            if crate::ui::run_button(ui, "Generate style", est, ready).clicked() {
                run_create(studio);
            }
        }
        StyleTab::Import => {
            let n = studio.pics.style_form.import_sources.len();
            let note = format!("{n} reference image{} · saved without GPU", plural(n as u32));
            crate::ws::footer_note(ui, &note);
            let ready = n > 0;
            if theme::accent_button(ui, icon::PALETTE, "Save art style", ready).clicked() {
                run_import(studio);
            }
        }
    }
}

fn plural(n: u32) -> &'static str {
    if n == 1 { "" } else { "s" }
}

fn create_job(studio: &Studio, seed: u64) -> StyleCreateJob {
    let f = &studio.pics.style_form;
    StyleCreateJob {
        name: f.name.trim().to_string(),
        category: f.category.trim().to_string(),
        description: f.description.trim().to_string(),
        negative: super::negative_words(&f.negative, !f.turbo() && f.guidance > 1.0),
        notes: f.notes.trim().to_string(),
        subjects: f.active_subjects(),
        width: DEFAULT_REF_SIZE,
        height: DEFAULT_REF_SIZE,
        steps: f.run_steps(),
        cfg_scale: f.guidance,
        turbo: f.turbo(),
        seed: Some(seed),
        loras: picked_loras(&f.loras),
        set: Some(studio.set_in_use(SetModel::QwenImage).name.clone()),
    }
}

pub(super) fn run_create(studio: &mut Studio) {
    let f = &studio.pics.style_form;
    let seed = if f.fixed_seed { f.seed } else { random_seed() % 1_000_000 };
    let job = create_job(studio, seed);
    match studio.runner.create_style(job) {
        Ok(tid) => {
            studio.pics.style_tasks.push(tid);
            if studio.pics.style_form.fixed_seed {
                studio.pics.style_form.seed += studio.pics.style_form.ref_count as u64;
            }
        }
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}

pub(super) fn run_add_ref(studio: &mut Studio, style_id: &str, subject: String, replace_index: Option<usize>) {
    let f = &studio.pics.style_form;
    let seed = random_seed() % 1_000_000;
    let job = StyleAddRefJob {
        style_id: style_id.to_string(),
        subject,
        replace_index,
        width: DEFAULT_REF_SIZE,
        height: DEFAULT_REF_SIZE,
        steps: f.run_steps(),
        cfg_scale: f.guidance,
        turbo: f.turbo(),
        seed: Some(seed),
        loras: picked_loras(&f.loras),
        set: Some(studio.set_in_use(SetModel::QwenImage).name.clone()),
    };
    match studio.runner.add_style_ref(job) {
        Ok(tid) => studio.pics.style_tasks.push(tid),
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}

fn run_import(studio: &mut Studio) {
    let f = &studio.pics.style_form;
    let job = StyleImportJob {
        name: f.import_name.trim().to_string(),
        category: f.import_category.trim().to_string(),
        description: f.import_description.trim().to_string(),
        negative: f.import_negative.as_deref().map_or_else(String::new, |s| s.trim().to_string()),
        notes: f.import_notes.trim().to_string(),
        sources: f.import_sources.clone(),
        into_style_id: None,
    };
    match studio.runner.import_style(job) {
        Ok(tid) => {
            studio.pics.style_tasks.push(tid);
            let f = &mut studio.pics.style_form;
            f.import_name.clear();
            f.import_category.clear();
            f.import_description.clear();
            f.import_negative = None;
            f.import_notes.clear();
            f.import_sources.clear();
        }
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}

/// Import one or more external/Library pictures directly into an existing saved art style.
pub(super) fn import_refs_into(studio: &mut Studio, style_id: String, sources: Vec<(PathBuf, Option<AssetId>, String)>) {
    if sources.is_empty() {
        return;
    }
    let job = StyleImportJob {
        name: String::new(),
        category: String::new(),
        description: String::new(),
        negative: String::new(),
        notes: String::new(),
        sources,
        into_style_id: Some(style_id),
    };
    match studio.runner.import_style(job) {
        Ok(tid) => studio.pics.style_tasks.push(tid),
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}

/// Preload a Gallery picture into the Styles Import tab and switch to `PicTool::Styles`.
pub(crate) fn save_picture_as_style(studio: &mut Studio, file: PathBuf, asset_id: Option<AssetId>, name: &str) {
    let f = &mut studio.pics.style_form;
    f.tab = StyleTab::Import;
    if f.import_sources.len() >= MAX_REFS {
        f.import_sources.clear();
    }
    if !f.import_sources.iter().any(|(p, _, _)| *p == file) {
        f.import_sources.push((file, asset_id, name.to_string()));
    }
    if f.import_name.trim().is_empty() {
        f.import_name = name.to_string();
    }
    studio.pics.tool = super::PicTool::Styles;
}

/// Active style generation / import task for the stage progress banner.
pub(super) fn active_style_task(studio: &Studio) -> Option<(TaskId, TaskView)> {
    studio
        .tasks
        .iter()
        .filter(|(_, t)| {
            matches!(t.state, TaskState::Queued | TaskState::Running)
                && matches!(t.label.as_str(), CREATING_STYLE | ADDING_STYLE_REF | IMPORTING_STYLE)
        })
        .min_by_key(|(id, _)| **id)
        .map(|(id, t)| (*id, t.clone()))
}

/// Handle `EventKind::StyleMade` from the runner. Returns true when `e` belongs to a style task
/// (so the generic finished-task toast stays quiet).
pub(crate) fn event(studio: &mut Studio, e: &Event) -> bool {
    if !studio.pics.style_tasks.contains(&e.task) {
        return false;
    }
    match &e.kind {
        EventKind::StyleMade(id) => {
            studio.refresh_assets();
            let name = studio.pics.styles.iter().find(|(s, _)| s.id == *id).map(|(s, _)| s.name.clone()).unwrap_or_else(|| id.clone());
            studio.toast(format!("Art style “{name}” saved."), false);
        }
        EventKind::Finished | EventKind::Failed(_) | EventKind::Cancelled => {
            studio.pics.style_tasks.retain(|t| *t != e.task);
        }
        _ => {}
    }
    true
}
