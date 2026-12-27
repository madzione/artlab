//! Music › Records › Cover (docs/music-studio.md#records): square covers by Qwen-Image 2.1, with the title and the artist lettered into the
//! picture or not. Every try is a Picture version of the record; the star marks the one in use.

use std::path::PathBuf;

use artlab_core::Asset;
use artlab_core::plan::Step;
use artlab_core::settings::SetModel;
use artlab_pipeline::records::{Lettering, cover_job};
use artlab_pipeline::{ImageJob, ImageTool};
use bevy_egui::egui;
use egui::{Align2, FontId, Rect, RichText, Sense, Stroke, pos2, vec2};

use super::records::{back, cover_in, open};
use crate::fresh::What;
use crate::state::{FilePurpose, HelperFor, Mode, Studio, TaskState};
use crate::theme::{self, ACCENT, LINE, PANEL, TEXT, TEXT3, WARN, icon};
use crate::ui::{random_seed, truncate};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum How {
    #[default]
    Large,
    Small,
    /// In the person's own words.
    Own,
}

#[derive(Debug, Clone)]
pub struct CoverForm {
    pub shows: String,
    /// Title and artist are drawn into the picture.
    pub letters: bool,
    pub how: How,
    pub own: String,
    pub fast: bool,
    pub tries: u32,
    /// 2048² instead of 1024².
    pub large: bool,
    /// The version looked at (None: the one in use).
    pub picked: Option<usize>,
}

impl Default for CoverForm {
    fn default() -> Self {
        Self { shows: String::new(), letters: true, how: How::Large, own: String::new(), fast: true, tries: 2, large: false, picked: None }
    }
}

impl CoverForm {
    pub(crate) fn start_over(&mut self, what: What) {
        let new = Self::default();
        if what.inputs() {
            (self.shows, self.own) = (new.shows, new.own);
        }
        if what.settings() {
            (self.letters, self.how, self.fast, self.tries, self.large) = (new.letters, new.how, new.fast, new.tries, new.large);
        }
    }

    fn lettering(&self) -> Lettering {
        match (self.letters, self.how) {
            (false, _) => Lettering::None,
            (_, How::Large) => Lettering::LargeTop,
            (_, How::Small) => Lettering::SmallBottom,
            (_, How::Own) if self.own.trim().is_empty() => Lettering::LargeTop,
            (_, How::Own) => Lettering::Own(self.own.trim().to_string()),
        }
    }
}

/// The record's covers: version index and file.
fn covers(studio: &Studio, a: &Asset) -> Vec<(usize, PathBuf)> {
    let lib = studio.runner.library();
    a.step(Step::Picture).map(|s| s.versions.iter().enumerate().map(|(i, v)| (i, lib.abs(a, v))).collect()).unwrap_or_default()
}

/// The cover looked at: picked in the grid, else the one in use.
pub(crate) fn looked_at(studio: &Studio) -> Option<(Asset, usize, PathBuf)> {
    let a = open(studio)?;
    let all = covers(studio, &a);
    let i = studio.music.records.cover.picked.filter(|i| *i < all.len()).or_else(|| a.step(Step::Picture).and_then(|s| s.current))?;
    let file = all.get(i)?.1.clone();
    Some((a, i, file))
}

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let ctx = ctx.clone();
    theme::workspace_panel(
        ui,
        studio,
        icon::IMAGE,
        "Cover",
        "A square cover drawn by Qwen-Image 2.1. Every try stays: pick the one to use on the right.",
        |ui, s| form(ui, s, &ctx),
        footer,
    );
}

fn form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    back(ui, studio);
    let Some(a) = open(studio) else { return };
    let artist = a.record.as_ref().map(|r| r.artist.trim().to_string()).unwrap_or_default();
    if !crate::ui::qwen_ready(studio) {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(format!("{}  Qwen-Image 2.1 isn't set up", icon::WARNING)).color(*WARN));
            ui.label(theme::weak("You can still take a picture from the Gallery or a file, on the record's page."));
            if theme::link(ui, icon::GEAR_SIX, "Open Setup", true).clicked() {
                crate::ui::open_setup(studio);
            }
        });
        ui.add_space(6.0);
    }
    crate::setup::chip(ui, studio, SetModel::QwenImage);
    ui.add_space(6.0);
    theme::section(ui, "What it shows");
    theme::text_box(
        ui,
        &mut studio.music.records.cover.shows,
        "e.g. a lone figure in a raincoat on an empty platform at night, orange sodium light, teal haze, 35 mm film grain",
        5,
    );
    crate::image_studio::helper_row(ui, studio, ctx, HelperFor::Cover);
    ui.add_space(6.0);
    theme::section(ui, "Lettering");
    let f = &mut studio.music.records.cover;
    let names = if artist.is_empty() {
        format!("“{}”", truncate(&a.name, 30))
    } else {
        format!("“{}” and “{}”", truncate(&a.name, 26), truncate(&artist, 22))
    };
    let title = if artist.is_empty() { "Title on the cover" } else { "Title and artist on the cover" };
    theme::toggle_row(ui, &mut f.letters, title, &format!("{names}, drawn into the picture"), true);
    if f.letters {
        ui.horizontal_wrapped(|ui| {
            for (how, label) in [(How::Large, "Large, top"), (How::Small, "Small, bottom"), (How::Own, "Your words…")] {
                if theme::chip(ui, label, f.how == how).clicked() {
                    f.how = how;
                }
            }
        });
        if f.how == How::Own {
            theme::text_line(ui, &mut f.own, "e.g. in red neon on the wall behind");
        }
    }
    ui.add_space(6.0);
    theme::section(ui, "Quality");
    let fast = crate::image_studio::fast_info(studio);
    let recipe = studio.recipe(SetModel::QwenImage);
    let quick = format!("{} steps", recipe.fast.draw.run_steps().unwrap_or(artlab_pipeline::image_studio::TURBO_STEPS));
    let std = format!("{} steps", crate::image_studio::recipe_draw(studio).0);
    let why = fast.why.clone().unwrap_or_default();
    let f = &mut studio.music.records.cover;
    f.fast &= fast.ready;
    theme::segmented_enabled(ui, &mut f.fast, &[(true, "Fast", &quick), (false, "Standard", &std)], &|q| {
        (q && !fast.ready).then_some(why.as_str())
    });
    ui.add_space(6.0);
    let tw = theme::tile_width(ui, 2);
    ui.horizontal(|ui| {
        theme::tile(ui, tw, "Tries", |ui| theme::stepper(ui, &mut f.tries, 1..=8));
        theme::tile(ui, tw, "Size", |ui| {
            let shown = if f.large { "2048 × 2048" } else { "1024 × 1024" };
            egui::ComboBox::from_id_salt("cover-size").selected_text(shown).width(tw - 24.0).show_ui(ui, |ui| {
                ui.selectable_value(&mut f.large, false, "1024 × 1024");
                ui.selectable_value(&mut f.large, true, "2048 × 2048");
            });
        });
    });
}

/// The tries as one job.
fn job(studio: &Studio, a: &Asset) -> ImageJob {
    let f = &studio.music.records.cover;
    let artist = a.record.as_ref().map(|r| r.artist.clone()).unwrap_or_default();
    let (steps, _, guidance) = crate::image_studio::recipe_draw(studio);
    let mut job = cover_job(&f.shows, &a.name, &artist, f.lettering(), if f.large { 2048 } else { 1024 });
    (job.batch, job.turbo, job.steps, job.cfg_scale) = (f.tries.max(1), f.fast, steps, guidance);
    job
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio) {
    let Some(a) = open(studio) else { return };
    let f = &studio.music.records.cover;
    let n = f.tries;
    let s = if n == 1 { "" } else { "s" };
    crate::ws::footer_note(ui, &format!("{n} square cover{s} · {} · random seeds", if f.fast { "Fast" } else { "Standard" }));
    let ok = !f.shows.trim().is_empty() && crate::ui::qwen_ready(studio);
    let est = studio.runner.estimate_image(&job(studio, &a));
    let text = if n == 1 { "Make a cover".to_string() } else { format!("Make {n} covers") };
    if crate::ui::run_button(ui, &text, est, ok).clicked() {
        run(studio, &a, None);
    }
}

/// Queue the covers, or `other` (Upscale) for the record. The first new one is looked at when it is there.
pub(super) fn run(studio: &mut Studio, a: &Asset, other: Option<ImageJob>) {
    let mut job = other.unwrap_or_else(|| ImageJob { seed: Some(random_seed() % 1_000_000), ..job(studio, a) });
    crate::image_studio::stamp(studio, &mut job);
    match studio.runner.image(Some(&a.id), job) {
        Ok(_) => studio.music.records.cover.picked = Some(a.step(Step::Picture).map_or(0, |s| s.versions.len())),
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
    studio.refresh_assets();
}

/// The middle: every cover so far, newest first, and what to do with the one looked at.
pub(super) fn page(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, rect: Rect) {
    let Some(a) = open(studio) else { return };
    let area = rect.shrink2(vec2(20.0, 16.0));
    let head = Rect::from_min_size(area.min, vec2(area.width(), 26.0));
    ui.painter().text(head.left_center(), Align2::LEFT_CENTER, truncate(&a.name, 50), theme::semibold(15.0), *TEXT);
    let g = ui.painter().layout_no_wrap(truncate(&a.name, 50), theme::semibold(15.0), *TEXT);
    ui.painter().text(
        head.left_center() + vec2(g.size().x + 10.0, 0.0),
        Align2::LEFT_CENTER,
        "covers so far",
        FontId::proportional(12.5),
        *TEXT3,
    );
    let all = covers(studio, &a);
    let task = crate::image_studio::task_for(studio, &a.id).map(|(_, t)| t);
    let bar = Rect::from_min_max(pos2(area.min.x, area.max.y - 56.0), area.max);
    let grid = Rect::from_min_max(pos2(area.min.x, head.max.y + 8.0), pos2(area.max.x, bar.min.y - 10.0));
    if all.is_empty() && task.is_none() {
        crate::ws::image::hint(ui, grid, "Say what the cover shows on the left, or let the helper write it from the record.");
        return;
    }
    let n = all.len() + task.is_some() as usize;
    let gap = 12.0;
    // As big as they fit in two rows, at most four beside each other.
    let cols = (1..=4usize)
        .max_by_key(|&c| {
            let rows = n.div_ceil(c).min(2) as f32;
            (((grid.width() - gap * (c as f32 - 1.0)) / c as f32).min((grid.height() - gap * (rows - 1.0)) / rows) * 10.0) as i64
        })
        .unwrap_or(2);
    let rows = n.div_ceil(cols).min(2) as f32;
    let side =
        ((grid.width() - gap * (cols as f32 - 1.0)) / cols as f32).min((grid.height() - gap * (rows - 1.0)) / rows).floor().max(60.0);
    let looked = looked_at(studio).map(|l| l.1);
    let used = a.step(Step::Picture).and_then(|s| s.current);
    ui.scope_builder(egui::UiBuilder::new().max_rect(grid), |ui| {
        egui::ScrollArea::vertical().id_salt("covers").auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing = vec2(gap, gap);
            let mut tiles: Vec<Option<&(usize, PathBuf)>> = all.iter().rev().map(Some).collect();
            if task.is_some() {
                tiles.insert(0, None);
            }
            for line in tiles.chunks(cols) {
                ui.horizontal(|ui| {
                    ui.add_space(((grid.width() - side * cols as f32 - gap * (cols as f32 - 1.0)) / 2.0).max(0.0));
                    for t in line {
                        let (r, resp) = ui.allocate_exact_size(vec2(side, side), Sense::click());
                        let Some((i, file)) = t else {
                            ui.painter().rect_filled(r, 10, *PANEL);
                            ui.painter().rect_stroke(r, 10, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
                            let p = task.as_ref().and_then(|t| t.progress.as_ref());
                            let text = match (task.as_ref().map(|t| t.state == TaskState::Queued), p) {
                                (Some(true), _) => "Waiting for the GPU …".to_string(),
                                (_, Some(p)) => truncate(&p.phase, 34),
                                _ => "Starting …".into(),
                            };
                            ui.painter().text(r.center() - vec2(0.0, 10.0), Align2::CENTER_CENTER, text, theme::medium(12.5), *TEXT);
                            let rail = Rect::from_center_size(r.center() + vec2(0.0, 12.0), vec2(side * 0.6, 4.0));
                            ui.painter().rect_filled(rail, 2, *LINE);
                            let done = p.and_then(|p| p.fraction).unwrap_or(0.0).clamp(0.0, 1.0);
                            ui.painter().rect_filled(Rect::from_min_size(rail.min, vec2(rail.width() * done, 4.0)), 2, theme::EMBER);
                            ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
                            continue;
                        };
                        cover_in(ui, studio, ctx, Some(file), r, 768);
                        if used == Some(*i) {
                            let c = r.min + vec2(24.0, 24.0);
                            ui.painter().circle_filled(c, 14.0, theme::EMBER);
                            ui.painter().text(c, Align2::CENTER_CENTER, icon::STAR, FontId::proportional(15.0), theme::ON_EMBER);
                        }
                        if looked == Some(*i) {
                            ui.painter().rect_stroke(r, 10, Stroke::new(2.5, *ACCENT), egui::StrokeKind::Outside);
                        }
                        let resp = resp.on_hover_text("Click to look at it, double-click to use it; right-click for more");
                        if resp.clicked() {
                            studio.music.records.cover.picked = Some(*i);
                        }
                        if resp.double_clicked() {
                            crate::ws::image::use_version(studio, &a, Step::Picture, *i);
                        }
                        let mut delete = false;
                        resp.context_menu(|ui| {
                            if ui.button(format!("{}  Open the file", icon::ARROW_SQUARE_OUT)).clicked() {
                                crate::ui::open_path(file);
                                ui.close();
                            }
                            if ui.add_enabled(task.is_none(), egui::Button::new(format!("{}  Move to the trash…", icon::TRASH))).clicked()
                            {
                                delete = true;
                                ui.close();
                            }
                        });
                        if delete {
                            crate::ui::ask_delete(studio, &a, Some((Step::Picture, *i)));
                        }
                    }
                });
            }
        });
    });
    if let Some((a, i, file)) = looked_at(studio) {
        actions(ui, studio, &a, i, &file, used, all.len(), bar);
    }
}

#[allow(clippy::too_many_arguments)]
fn actions(ui: &mut egui::Ui, studio: &mut Studio, a: &Asset, i: usize, file: &std::path::Path, used: Option<usize>, n: usize, bar: Rect) {
    ui.painter().rect_filled(bar, 12, *PANEL);
    ui.painter().rect_stroke(bar, 12, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
    let step = a.step(Step::Picture);
    let num = |i: usize| step.map_or(i + 1, |s| s.number(i));
    let inner = bar.shrink2(vec2(18.0, 8.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(inner).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
        ui.spacing_mut().item_spacing.x = 16.0;
        let on = used == Some(i);
        if on {
            ui.label(egui::RichText::new(format!("{}  In use", icon::CHECK)).size(13.0).color(*theme::ACCENT));
        } else if theme::accent_button(ui, "", "Use this cover", true).clicked() {
            crate::ws::image::use_version(studio, a, Step::Picture, i);
        }
        if theme::link(ui, icon::FLOPPY_DISK, "Save a copy…", true).clicked() {
            let ext = file.extension().map_or("png".into(), |e| e.to_string_lossy().to_lowercase());
            let name = format!("{} cover.{ext}", artlab_pipeline::records::folder_name(a));
            let filter: (&str, &[&str]) = if ext == "png" { ("PNG", &["png"]) } else { ("Picture", &["jpg", "jpeg", "webp"]) };
            crate::ui::pick_file(studio, FilePurpose::SaveAs { src: file.to_path_buf(), name, filter });
        }
        let small = artlab_geo::picture::dimensions(file).is_ok_and(|(w, _)| w < 2048);
        let busy = studio.step_task(&a.id, Step::Picture).is_some();
        if small
            && theme::link(ui, icon::ARROWS_OUT, "Upscale to 2048", !busy)
                .on_hover_text("Real-ESRGAN, twice the size: a new try, in use when it is done")
                .clicked()
        {
            let job = ImageJob {
                tool: ImageTool::Upscale,
                prompt: a.name.clone(),
                source: Some(file.to_path_buf()),
                scale: 2,
                ..Default::default()
            };
            run(studio, a, Some(job));
        }
        if theme::link(ui, icon::PENCIL_SIMPLE, "Change it in Image", true)
            .on_hover_text("Image › Edit, Inpaint and the others work on it; the results come back here as new tries")
            .clicked()
        {
            crate::image_studio::show_picture(studio, &a.id, Some(i));
            studio.pics.tool = crate::image_studio::PicTool::Edit;
            crate::image_studio::set_mode(studio, Mode::Image);
        }
        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
            ui.label(RichText::new(format!("Cover {}", num(i))).font(theme::semibold(13.0)).color(*TEXT));
            let text = match used {
                Some(u) if u != i => format!("cover {} is in use", num(u)),
                _ => format!("{n} so far"),
            };
            ui.add(egui::Label::new(RichText::new(text).size(12.5).color(*TEXT3)).truncate());
        });
    });
}
