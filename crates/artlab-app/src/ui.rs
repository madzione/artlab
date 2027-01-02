//! The studio shell (docs/studio-ui.md): top bar with the pipeline strip and the GPU queue, the workspace rail,
//! the control panel, the Assets panel, the viewer's floating tools, Setup and toasts. The
//! workspaces themselves live in `ws/`. Words on screen say what a control does.

use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::SystemTime;

use artlab_core::Asset;
use artlab_core::plan::{Step, Want};
use artlab_core::settings::{ImageModel, ModelRes};
use artlab_pipeline::RunOptions;
use bevy::camera::Viewport;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use bevy_egui::{EguiContexts, egui};
use egui::{Align2, Color32, FontId, Margin, RichText, Sense, Stroke, vec2};

use crate::state::{FilePurpose, Mode, Studio, TaskState, Workspace};
use crate::theme::{self, ACCENT, BAD, BG, LINE, OK, PANEL, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::viewer::{MainCamera, ViewerState};

pub fn ui(
    mut contexts: EguiContexts,
    mut studio: ResMut<Studio>,
    mut viewer: ResMut<ViewerState>,
    mut camera: Single<&mut Camera, With<MainCamera>>,
    mut window: Single<&mut Window, With<PrimaryWindow>>,
) -> Result {
    let ctx = contexts.ctx_mut()?.clone();
    let studio = &mut *studio;
    theme::follow(&ctx, studio.theme, &mut window);
    let viewer = &mut *viewer;
    if !studio.themed {
        theme::apply(&ctx);
        studio.themed = true;
        // New fonts take effect next frame; the named families don't exist until then.
        return Ok(());
    }
    crate::vault::tick(studio, viewer, &ctx);
    crate::hidden::shortcut(studio, viewer, &ctx);
    poll_file_pick(studio, viewer);
    crate::fix::tick(studio, viewer);
    follow_workspace(studio, viewer);
    // Straighten's preview, only on its model in the Model workspace.
    viewer.turn = studio
        .straighten
        .as_ref()
        .filter(|f| studio.workspace == Workspace::Model && viewer.showing.as_ref() == Some(&f.model))
        .map(|f| f.quat());

    let mut root = egui::Ui::new(
        ctx.clone(),
        "root".into(),
        egui::UiBuilder::new().layer_id(egui::LayerId::background()).max_rect(ctx.viewport_rect()),
    );
    top_bar(&mut root, studio, viewer, &ctx);
    if studio.mode == Mode::Video {
        camera.is_active = false;
        crate::video_studio::show(&mut root, studio, viewer, &ctx);
        crate::setup::window(&ctx, studio);
        delete_window(&ctx, studio, viewer);
        crate::merge_split::window(&ctx, studio);
        crate::vault::window(&ctx, studio);
        toasts(&ctx, studio);
        return Ok(());
    }
    if studio.mode == Mode::Music {
        camera.is_active = false;
        crate::music_studio::show(&mut root, studio, viewer, &ctx);
        crate::music_studio::save_window(&ctx, studio);
        crate::setup::window(&ctx, studio);
        delete_window(&ctx, studio, viewer);
        crate::merge_split::window(&ctx, studio);
        crate::vault::window(&ctx, studio);
        toasts(&ctx, studio);
        return Ok(());
    }
    if studio.mode == Mode::Image {
        camera.is_active = false;
        crate::image_studio::show(&mut root, studio, viewer, &ctx);
        crate::image_studio::style_picker_window(&ctx, studio);
        crate::setup::window(&ctx, studio);
        delete_window(&ctx, studio, viewer);
        crate::merge_split::window(&ctx, studio);
        crate::vault::window(&ctx, studio);
        toasts(&ctx, studio);
        return Ok(());
    }
    rail(&mut root, studio);
    let side = egui::Frame::new().fill(*BG).inner_margin(Margin { left: 0, right: 8, top: 8, bottom: 8 });
    egui::Panel::left("workspace").exact_size(340.0).resizable(false).show_separator_line(false).frame(side).show(&mut root, |ui| {
        crate::ws::panel(ui, studio, viewer, &ctx);
    });
    let right = egui::Frame::new().fill(*BG).inner_margin(Margin { left: 8, right: 8, top: 8, bottom: 8 });
    egui::Panel::right("assets").exact_size(320.0).resizable(false).show_separator_line(false).frame(right).show(&mut root, |ui| {
        crate::gallery::panel(ui, studio, viewer, &ctx);
    });

    // The 3D camera draws into whatever the panels left free; canvas workspaces cover it.
    let central = root.available_rect_before_wrap();
    let scale = window.scale_factor();
    let (ww, wh) = (window.physical_width(), window.physical_height());
    let x = ((central.min.x * scale).max(0.0) as u32).min(ww.saturating_sub(1));
    let y = ((central.min.y * scale).max(0.0) as u32).min(wh.saturating_sub(1));
    let w = ((central.width() * scale) as u32).min(ww - x);
    let h = ((central.height() * scale) as u32).min(wh - y);
    if w > 0 && h > 0 {
        camera.viewport = Some(Viewport { physical_position: UVec2::new(x, y), physical_size: UVec2::new(w, h), ..default() });
    }
    let canvas = studio.workspace.canvas();
    camera.is_active = !canvas;
    if canvas {
        root.scope_builder(egui::UiBuilder::new().max_rect(central), |ui| {
            ui.painter().rect_filled(central, 0, *BG);
            crate::ws::canvas(ui, studio, viewer, &ctx, central);
        });
    } else {
        crate::ws::viewer_overlays(&ctx, studio, viewer, central);
        viewer_message(&ctx, central, viewer);
    }
    crate::image_studio::style_picker_window(&ctx, studio);
    crate::setup::window(&ctx, studio);
    delete_window(&ctx, studio, viewer);
    crate::merge_split::window(&ctx, studio);
    crate::vault::window(&ctx, studio);
    toasts(&ctx, studio);
    Ok(())
}

/// Point the viewer at what the workspace works on when the workspace or the asset changes.
fn follow_workspace(studio: &mut Studio, viewer: &mut ViewerState) {
    let key = (studio.workspace, studio.selected.clone());
    if studio.shown_for.as_ref() == Some(&key) {
        return;
    }
    studio.shown_for = Some(key);
    if studio.fix.is_some() {
        return;
    }
    let Some(a) = studio.selected_asset().cloned() else { return };
    let lib = studio.runner.library();
    let cur = |s: Step| a.current(s).map(|r| lib.abs(&a, r));
    let want = match studio.workspace {
        Workspace::Model => cur(Step::Model),
        Workspace::GameReady => cur(Step::GameReady),
        Workspace::Paint => cur(Step::GameReady).or(cur(Step::Model)),
        Workspace::Rig => cur(Step::Animate).or(cur(Step::Rig)).or(cur(Step::GameReady)).or(cur(Step::Model)),
        _ => return,
    };
    let want = want.or_else(|| studio.shown_model(&a));
    if want.is_some() {
        viewer.show(want);
    }
    if studio.workspace == Workspace::Rig {
        viewer.bones = viewer.bones || std::env::var_os("ARTLAB_BONES").is_some() || cur(Step::Rig).is_some();
    }
}

// ------------------------------------------------------------------------------------- top bar

pub(crate) fn logo(ctx: &egui::Context, studio: &mut Studio) -> egui::TextureHandle {
    studio
        .logo
        .get_or_insert_with(|| {
            let img = image::load_from_memory(theme::APP_ICON_PNG).expect("embedded icon").to_rgba8();
            let size = [img.width() as usize, img.height() as usize];
            ctx.load_texture("artlab-logo", egui::ColorImage::from_rgba_unmultiplied(size, img.as_raw()), egui::TextureOptions::LINEAR)
        })
        .clone()
}

fn top_bar(root: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context) {
    let frame = egui::Frame::new().fill(*BG).inner_margin(Margin::symmetric(16, 0)).stroke(Stroke::NONE);
    egui::Panel::top("top").exact_size(52.0).frame(frame).show_separator_line(true).show(root, |ui| {
        ui.horizontal_centered(|ui| {
            let logo = logo(ctx, studio);
            ui.add(egui::Image::new(&logo).fit_to_exact_size(vec2(28.0, 28.0)));
            ui.label(theme::bold("artlab", 17.0));
            ui.add_space(8.0);
            ui.add(egui::Separator::default().vertical().spacing(12.0));
            crate::image_studio::mode_switch(ui, studio);
            ui.add(egui::Separator::default().vertical().spacing(12.0));
            if studio.mode == Mode::Image {
                crate::image_studio::breadcrumb(ui, studio);
            } else if studio.mode == Mode::Music {
                crate::music_studio::breadcrumb(ui, studio);
            } else if studio.mode == Mode::Video {
                crate::video_studio::breadcrumb(ui, studio);
            } else {
                asset_switcher(ui, studio, viewer);
            }
            // Right side first, so the pipeline strip takes the middle.
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let gear = ui
                    .add(egui::Button::new(RichText::new(icon::GEAR_SIX).size(18.0).color(*TEXT2)).frame(false))
                    .on_hover_text("Setup: engines, models, folders and defaults");
                if !studio.all_ready() {
                    ui.painter().circle_filled(gear.rect.right_top() + vec2(-2.0, 4.0), 3.5, *WARN);
                }
                if gear.clicked() {
                    open_setup(studio);
                }
                bell(ui, studio);
                // Only there while they are shown: on every screen, one click (or Ctrl+H) hides them again.
                if studio.show_hidden
                    && theme::icon_button(ui, icon::EYE, true, "Hidden assets are shown. Click or Ctrl+H: hide them again").clicked()
                {
                    crate::hidden::show(studio, viewer, ctx, false);
                }
                crate::vault::closing_mark(ui, studio);
                gpu_pill(ui, studio);
                ui.add_space(8.0);
                if studio.mode == Mode::ThreeD {
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| pipeline_strip(ui, studio));
                }
            });
        });
    });
}

/// The asset's name; a click lists the others.
fn asset_switcher(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState) {
    let Some(a) = studio.selected_asset().cloned() else {
        ui.label(theme::dim("Nothing picked"));
        return;
    };
    let text = RichText::new(format!("{}   ", truncate(&a.name, 26))).font(theme::semibold(14.5)).color(*TEXT);
    let r = ui.add(egui::Button::new(text).frame(false));
    let r2 =
        ui.add(egui::Button::new(RichText::new(format!("{}  {}", a.want.label(), icon::CARET_DOWN)).size(12.5).color(*TEXT3)).frame(false));
    let r = r.union(r2);
    egui::Popup::menu(&r).show(|ui| {
        ui.set_min_width(260.0);
        egui::ScrollArea::vertical().max_height(420.0).show(ui, |ui| {
            for x in studio.assets.clone().into_iter().filter(|x| x.want.in_3d()) {
                let on = studio.selected.as_deref() == Some(x.id.as_str());
                if ui.selectable_label(on, format!("{}  ·  {}", x.name, x.want.label())).clicked() {
                    select(studio, viewer, &x);
                }
            }
        });
    });
}

/// One step in the strip at the top, before it is known how much room there is.
struct StepChip {
    step: Step,
    label: String,
    version: Option<String>,
    /// " 40%" while it runs.
    progress: String,
    colour: egui::Color32,
    running: bool,
    done: bool,
    /// The step of the workspace on screen.
    current: bool,
    hint: String,
}

/// How much of each step the strip shows, from roomy to tight.
#[derive(Clone, Copy, PartialEq)]
enum StripFit {
    Full,
    /// The version numbers are in the hover text only.
    NoVersions,
    /// Also: no arrows, and steps that neither run nor are on screen are a mark, their name in the hover text.
    Marks,
}

impl StepChip {
    fn text(&self, fit: StripFit) -> String {
        if fit == StripFit::Marks && !self.current && !self.running {
            return if self.done { String::new() } else { "·".into() };
        }
        let version = self.version.as_ref().filter(|_| fit == StripFit::Full).map(|v| format!("  {v}")).unwrap_or_default();
        format!("{}{version}{}", self.label, self.progress)
    }

    /// The text, the green check and the chip's width.
    fn layout(&self, ui: &egui::Ui, fit: StripFit) -> (Arc<egui::Galley>, Option<Arc<egui::Galley>>, f32) {
        let font = FontId::proportional(12.0);
        let text = ui.painter().layout_no_wrap(self.text(fit), font.clone(), self.colour);
        let check = (self.done && !self.running).then(|| ui.painter().layout_no_wrap(icon::CHECK.to_string(), font, *OK));
        let gap = if text.size().x > 0.0 { 6.0 } else { 0.0 };
        let pad = if self.running { 26.0 } else { 18.0 };
        let width = text.size().x + check.as_ref().map_or(0.0, |g| g.size().x + gap) + pad;
        (text, check, width)
    }
}

/// The roomiest way to show the steps that fits: `width` says how wide the strip is in each.
fn strip_fit(room: f32, width: impl Fn(StripFit) -> f32) -> StripFit {
    [StripFit::Full, StripFit::NoVersions].into_iter().find(|f| width(*f) <= room).unwrap_or(StripFit::Marks)
}

/// Picture › Cut-out › 4 views › 3D model › Game-ready › Rig › Moves, each with its state. It shrinks to the room between
/// the asset's name and the GPU pill.
fn pipeline_strip(ui: &mut egui::Ui, studio: &mut Studio) {
    let Some(a) = studio.selected_asset().cloned() else { return };
    if a.want == Want::Picture {
        ui.label(theme::weak("Picture without a 3D asset"));
        return;
    }
    let lib = studio.runner.library();
    let chips: Vec<StepChip> = Step::ALL
        .iter()
        .copied()
        .filter(|s| a.plan.contains(s) || a.step(*s).is_some_and(|r| !r.versions.is_empty()))
        .map(|step| {
            let rec = a.step(step);
            let done = a.current(step).is_some_and(|r| lib.abs(&a, r).exists());
            let task = studio.step_task(&a.id, step);
            let label = if step == Step::Back { "4 views".to_string() } else { step.label().to_string() };
            let version = (done && rec.is_some_and(|r| r.versions.len() > 1))
                .then(|| format!("v{}", rec.and_then(|r| r.current_number()).unwrap_or(1)));
            let failed = rec.is_some_and(|r| matches!(r.state, artlab_core::StepState::Failed(_)));
            let progress = task.as_ref().and_then(|(_, t)| t.progress.as_ref()?.fraction).map(|f| format!(" {:.0}%", f * 100.0));
            let hint = match (&task, failed) {
                (Some((_, t)), _) => {
                    format!("{}: {}", step.label(), t.progress.as_ref().map(|p| p.phase.clone()).unwrap_or_else(|| "waiting".into()))
                }
                (None, true) => format!("{} stopped: open it to see why", step.label()),
                _ => {
                    let v = version.as_ref().map(|v| format!(" {v}")).unwrap_or_default();
                    format!("{label}{v}: open {}", Workspace::of_step(step).label())
                }
            };
            StepChip {
                step,
                label,
                version,
                progress: progress.unwrap_or_default(),
                colour: match (failed, task.is_some(), done) {
                    (true, ..) => *BAD,
                    (_, true, _) => *ACCENT,
                    (_, _, true) => *TEXT2,
                    _ => *TEXT3,
                },
                running: task.is_some(),
                done,
                current: Workspace::of_step(step) == studio.workspace && studio.workspace != Workspace::Create,
                hint,
            }
        })
        .collect();
    let caret = ui.painter().layout_no_wrap(icon::CARET_RIGHT.to_string(), FontId::proportional(10.0), *TEXT3).size().x;
    let space = ui.spacing().item_spacing.x;
    let gaps = |f| chips.len().saturating_sub(1) as f32 * if f == StripFit::Marks { space } else { caret + 2.0 * space };
    let fit = strip_fit(ui.available_width(), |f| chips.iter().map(|c| c.layout(ui, f).2).sum::<f32>() + gaps(f));
    // Whatever is left over in a very narrow window is cut off, never drawn over the GPU pill.
    ui.shrink_clip_rect(ui.max_rect());
    for (i, chip) in chips.iter().enumerate() {
        if i > 0 && fit != StripFit::Marks {
            ui.label(RichText::new(icon::CARET_RIGHT).size(10.0).color(*TEXT3));
        }
        let (text, check, width) = chip.layout(ui, fit);
        let (rect, r) = ui.allocate_exact_size(vec2(width, 26.0), Sense::click());
        let fill = if r.hovered() { *theme::CARD_HI } else { *PANEL };
        ui.painter().rect_filled(rect, 13, fill);
        let stroke = if chip.current || chip.running { Stroke::new(1.2, *ACCENT) } else { Stroke::new(1.0, *LINE) };
        ui.painter().rect_stroke(rect, 13, stroke, egui::StrokeKind::Inside);
        let mut x = rect.min.x + 9.0;
        if chip.running {
            ui.painter().circle_filled(egui::pos2(x + 3.0, rect.center().y), 3.5, *ACCENT);
            x += 10.0;
        }
        if let Some(check) = check {
            // the check in green, the rest in the step's colour
            let w = check.size().x;
            ui.painter().galley(egui::pos2(x, rect.center().y - check.size().y / 2.0), check, *OK);
            x += w + 6.0;
        }
        ui.painter().galley(egui::pos2(x, rect.center().y - text.size().y / 2.0), text, chip.colour);
        if r.on_hover_text(&chip.hint).clicked() {
            studio.workspace = Workspace::of_step(chip.step);
            if chip.step == Step::Cutout {
                studio.image_tab = crate::state::ImageTab::Cutout;
            } else if chip.step == Step::Picture {
                studio.image_tab = crate::state::ImageTab::Generate;
            }
        }
    }
}

/// GPU · what runs · how many wait. A click lists the queue with Cancel.
fn gpu_pill(ui: &mut egui::Ui, studio: &mut Studio) {
    let active: Vec<_> = studio.tasks.iter().filter(|(_, t)| t.active()).map(|(id, t)| (*id, t.clone())).collect();
    let running = active.iter().find(|(_, t)| t.state == TaskState::Running);
    let queued = active.iter().filter(|(_, t)| t.state == TaskState::Queued).count();
    let mut text = match running {
        Some((_, t)) => {
            let pct = t.progress.as_ref().and_then(|p| p.fraction).map(|f| format!(" {:.0}%", f * 100.0)).unwrap_or_default();
            format!("GPU · {}{pct}", truncate(&t.label, 22))
        }
        None if queued > 0 => "GPU · waiting".to_string(),
        None => "GPU · idle".to_string(),
    };
    if queued > 0 && running.is_some() {
        text += &format!(" · {queued} queued");
    }
    let galley = ui.painter().layout_no_wrap(text, FontId::proportional(12.5), *TEXT2);
    let (rect, r) = ui.allocate_exact_size(vec2(galley.size().x + 36.0, 30.0), Sense::click());
    ui.painter().rect_filled(rect, 15, if r.hovered() { *theme::CARD_HI } else { *PANEL });
    ui.painter().rect_stroke(rect, 15, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
    ui.painter().circle_filled(egui::pos2(rect.min.x + 16.0, rect.center().y), 4.0, if active.is_empty() { *OK } else { *ACCENT });
    ui.painter().galley(egui::pos2(rect.min.x + 26.0, rect.center().y - galley.size().y / 2.0), galley, *TEXT2);
    egui::Popup::menu(&r).show(|ui| {
        ui.set_min_width(360.0);
        if active.is_empty() {
            ui.label(theme::dim("Nothing running. Work you start waits here for the graphics card, one task at a time."));
            ui.label(theme::weak(format!("Library: {}", studio.runner.library().root().display())));
        }
        for (id, t) in &active {
            let who = t.asset.as_ref().and_then(|a| studio.assets.iter().find(|x| &x.id == a)).map(|a| a.name.clone()).unwrap_or_default();
            ui.horizontal(|ui| {
                ui.label(RichText::new(&t.label).font(theme::medium(13.0)));
                ui.label(theme::weak(who));
            });
            ui.horizontal(|ui| {
                progress(ui, t.state == TaskState::Queued, t.progress.as_ref(), 270.0);
                if ui.small_button("Cancel").clicked() {
                    studio.runner.cancel(*id);
                }
            });
            ui.add_space(4.0);
        }
    });
}

/// Messages so far (finished work, errors).
fn bell(ui: &mut egui::Ui, studio: &mut Studio) {
    let unseen = studio.notes.len().saturating_sub(studio.notes_seen);
    let r = ui.add(egui::Button::new(RichText::new(icon::BELL).size(18.0).color(*TEXT2)).frame(false)).on_hover_text("Messages");
    if unseen > 0 {
        let err = studio.notes.iter().skip(studio.notes_seen).any(|n| n.error);
        ui.painter().circle_filled(r.rect.right_top() + vec2(-2.0, 4.0), 3.5, if err { *BAD } else { *ACCENT });
    }
    let open = egui::Popup::menu(&r).show(|ui| {
        ui.set_min_width(380.0);
        ui.set_max_width(420.0);
        if studio.notes.is_empty() {
            ui.label(theme::dim("No messages yet."));
        }
        for n in studio.notes.iter().rev().take(12) {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(if n.error { icon::WARNING } else { icon::CHECK_CIRCLE }).color(if n.error { *BAD } else { *OK }));
                ui.label(RichText::new(&n.text).size(12.5));
            });
            ui.label(theme::weak(format!("{} ago", duration(n.at.elapsed().as_secs_f64()))));
            ui.add_space(4.0);
        }
    });
    if open.is_some() {
        studio.notes_seen = studio.notes.len();
    }
}

pub(crate) fn progress(ui: &mut egui::Ui, queued: bool, p: Option<&artlab_engines::Progress>, width: f32) {
    if queued {
        ui.add(egui::ProgressBar::new(0.0).desired_width(width).text("Waiting for the GPU"));
        return;
    }
    let (f, text) = match p {
        Some(p) => {
            let eta = p.eta_secs.filter(|s| *s >= 1.0).map(|s| format!(" · ~{}", duration(s as f64))).unwrap_or_default();
            (p.fraction.unwrap_or(0.0), format!("{}{eta}", p.phase))
        }
        None => (0.0, "Starting".to_string()),
    };
    ui.add(egui::ProgressBar::new(f).desired_width(width).text(text).fill(*crate::theme::ACCENT_MID).animate(true));
}

// ----------------------------------------------------------------------------------------- rail

fn rail(root: &mut egui::Ui, studio: &mut Studio) {
    let frame = egui::Frame::new().fill(*BG).inner_margin(Margin::symmetric(8, 12));
    egui::Panel::left("rail").exact_size(80.0).resizable(false).show_separator_line(false).frame(frame).show(root, |ui| {
        for (i, w) in Workspace::ALL.into_iter().enumerate() {
            let (rect, r) = ui.allocate_exact_size(vec2(64.0, 62.0), Sense::click());
            let on = studio.workspace == w;
            if on {
                ui.painter().rect_filled(rect, 10, *PANEL);
            } else if r.hovered() {
                ui.painter().rect_filled(rect, 10, theme::faded(*PANEL, 0.6));
            }
            let (glyph, text) = if on { (*ACCENT, *TEXT) } else { (*TEXT2, *TEXT2) };
            ui.painter().text(rect.center() - vec2(0.0, 9.0), Align2::CENTER_CENTER, w.glyph(), FontId::proportional(20.0), glyph);
            ui.painter().text(rect.center() + vec2(0.0, 14.0), Align2::CENTER_CENTER, w.label(), FontId::proportional(11.0), text);
            if r.on_hover_text(rail_hint(w)).clicked() {
                studio.workspace = w;
            }
            if i == 0 {
                ui.add_space(2.0);
                ui.separator();
            }
            ui.add_space(4.0);
        }
    });
}

fn rail_hint(w: Workspace) -> &'static str {
    match w {
        Workspace::Create => "Make a picture, a prop, a prop sheet or a character in one go",
        Workspace::Image => "The asset's own picture: draw it again, brush, cut it out (the Image studio has more tools)",
        Workspace::Views => "The front, both sides and the back the 3D model is built from",
        Workspace::Model => "Build the 3D model, refine it, give it a hero face",
        Workspace::GameReady => "Clean quads at a triangle budget, baked maps, LODs",
        Workspace::Paint => "Fix a spot on the model, hero face, skins",
        Workspace::Rig => "Skeleton, moves and new moves from a sentence",
    }
}

// --------------------------------------------------------------------------------- shared tools

pub(crate) fn random_seed() -> u64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.subsec_nanos() as u64 ^ d.as_secs()).unwrap_or(7) % 4_294_967_296
}

pub(crate) fn run(studio: &mut Studio, asset: &str, steps: Vec<Step>, opts: RunOptions) -> bool {
    match studio.runner.run(asset, steps, opts) {
        Ok(_) => true,
        Err(e) => {
            studio.toast(format!("{e:#}"), true);
            false
        }
    }
}

pub(crate) fn select(studio: &mut Studio, viewer: &mut ViewerState, a: &Asset) {
    // Image · Generate follows the picked asset's description while the person hasn't typed their own.
    let g = &mut studio.gen_form;
    let untouched = g.prompt.trim().is_empty() || g.synced.as_deref() == Some(g.prompt.as_str());
    if studio.selected.as_deref() != Some(a.id.as_str()) && untouched && !a.description.trim().is_empty() {
        g.prompt = a.description.trim().to_string();
        g.synced = Some(g.prompt.clone());
        if a.want != Want::Picture {
            g.recipe_for = a.want;
        }
    }
    studio.selected = Some(a.id.clone());
    let shown = studio.shown_model(a);
    viewer.show(shown);
    studio.shown_for = None;
    if studio.edit.as_ref().is_some_and(|e| e.asset != a.id) {
        studio.edit = None;
    }
}

/// Files dropped on the window this frame; while files hover over it, `text` says what dropping them does.
pub(crate) fn dropped(ctx: &egui::Context, text: &str) -> Vec<PathBuf> {
    let (hovering, files): (bool, Vec<PathBuf>) = ctx.input(|i| {
        (
            !i.raw.hovered_files.is_empty(),
            i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect(),
        )
    });
    if hovering {
        let screen = ctx.content_rect();
        let p = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("drop-files")));
        p.rect_filled(screen, 0, theme::shade(160));
        p.rect_stroke(screen.shrink(16.0), 16, egui::Stroke::new(2.0, theme::EMBER), egui::StrokeKind::Inside);
        p.text(screen.center(), egui::Align2::CENTER_CENTER, text, theme::semibold(20.0), theme::OVER);
    }
    files
}

pub(crate) fn pick_file(studio: &mut Studio, purpose: FilePurpose) {
    if studio.file_pick.is_some() {
        return;
    }
    let (tx, rx) = mpsc::channel();
    let p = purpose.clone();
    std::thread::spawn(move || {
        let pictures = || rfd::FileDialog::new().add_filter("Pictures", &["png", "jpg", "jpeg", "webp"]);
        let files: Vec<PathBuf> = match p {
            FilePurpose::CreatePicture
            | FilePurpose::OwnView(..)
            | FilePurpose::EditPicture
            | FilePurpose::LoadSketch
            | FilePurpose::ComposePicture
            | FilePurpose::DescribePicture
            | FilePurpose::DescribeStyle(_)
            | FilePurpose::RecordCover(_) => pictures().pick_file().into_iter().collect(),
            FilePurpose::LoadMask => rfd::FileDialog::new().add_filter("Mask (PNG)", &["png"]).pick_file().into_iter().collect(),
            FilePurpose::ImportPictures | FilePurpose::StyleRef | FilePurpose::AddStyleRef(_) => {
                pictures().pick_files().unwrap_or_default()
            }
            FilePurpose::VideoMedia(slot) => {
                use crate::video_studio::Slot;
                let d = rfd::FileDialog::new();
                match slot {
                    Slot::EditPicture => d.add_filter("Pictures", &["png", "jpg", "jpeg", "webp"]).pick_files().unwrap_or_default(),
                    Slot::Start | Slot::End => d.add_filter("Pictures", &["png", "jpg", "jpeg", "webp"]).pick_file().into_iter().collect(),
                    Slot::Soundtrack => d.add_filter("Sound", &["wav", "flac", "mp3", "ogg", "m4a"]).pick_file().into_iter().collect(),
                    Slot::Reference => d
                        .add_filter(
                            "Pictures, clips and sounds",
                            &["png", "jpg", "jpeg", "webp", "mp4", "webm", "mov", "mkv", "wav", "flac", "mp3", "ogg"],
                        )
                        .pick_files()
                        .unwrap_or_default(),
                }
            }
            FilePurpose::DescribeVideo => {
                rfd::FileDialog::new().add_filter("Videos", &crate::video_studio::CLIPS).pick_file().into_iter().collect()
            }
            FilePurpose::SavePictures(_) => {
                rfd::FileDialog::new().set_title("A folder for the pictures").pick_folder().into_iter().collect()
            }
            FilePurpose::RecordFolder => {
                rfd::FileDialog::new().set_title("Where the record's folder goes").pick_folder().into_iter().collect()
            }
            FilePurpose::SeparateAudio => rfd::FileDialog::new()
                .add_filter(
                    "Audio, and videos with sound",
                    &["wav", "flac", "mp3", "ogg", "opus", "m4a", "aac", "aiff", "mp4", "webm", "mov", "mkv"],
                )
                .pick_file()
                .into_iter()
                .collect(),
            FilePurpose::ImportMusic => {
                rfd::FileDialog::new().add_filter("Audio", &artlab_pipeline::AUDIO_EXTS).pick_files().unwrap_or_default()
            }
            FilePurpose::SaveStems(_) => {
                rfd::FileDialog::new().set_title("A folder for the separated stems").pick_folder().into_iter().collect()
            }
            FilePurpose::VoiceSample | FilePurpose::ConvertVocals | FilePurpose::ConvertVoiceRef => rfd::FileDialog::new()
                .add_filter(
                    "Audio or video with sound",
                    &["wav", "flac", "mp3", "ogg", "opus", "m4a", "aac", "aiff", "mp4", "webm", "mov", "mkv"],
                )
                .pick_file()
                .into_iter()
                .collect(),
            FilePurpose::DescribeSong(_) => rfd::FileDialog::new()
                .add_filter(
                    "Songs, and videos with sound",
                    &["wav", "flac", "mp3", "ogg", "opus", "m4a", "aac", "mp4", "webm", "mov", "mkv"],
                )
                .pick_file()
                .into_iter()
                .collect(),
            FilePurpose::ImportVideos => {
                rfd::FileDialog::new().add_filter("Videos", &crate::video_studio::CLIPS).pick_files().unwrap_or_default()
            }
            FilePurpose::VideoLora => rfd::FileDialog::new().add_filter("LoRA", &["safetensors"]).pick_files().unwrap_or_default(),
            FilePurpose::VideoSave { kind, name, .. } => {
                if kind == crate::video_studio::SaveKind::Frames {
                    rfd::FileDialog::new().set_title("A folder for the frames").pick_folder().into_iter().collect()
                } else {
                    let f = kind.filter();
                    rfd::FileDialog::new().set_file_name(name).add_filter(f.0, f.1).save_file().into_iter().collect()
                }
            }
            FilePurpose::FilmRenderOut { name, codec } => {
                let (lbl, exts): (&str, &[&str]) = match codec {
                    artlab_pipeline::FilmCodec::WebmVp9 => ("WebM video", &["webm"]),
                    _ => ("MP4 video", &["mp4"]),
                };
                rfd::FileDialog::new().set_file_name(name).add_filter(lbl, exts).save_file().into_iter().collect()
            }
            FilePurpose::FilmFrame { .. } => {
                rfd::FileDialog::new().add_filter("Pictures", &["png", "jpg", "jpeg", "webp"]).pick_file().into_iter().collect()
            }
            FilePurpose::FilmRef => rfd::FileDialog::new()
                .add_filter(
                    "Pictures, clips and sounds",
                    &["png", "jpg", "jpeg", "webp", "mp4", "webm", "mov", "mkv", "wav", "flac", "mp3", "ogg"],
                )
                .pick_files()
                .unwrap_or_default(),
            FilePurpose::Export(src) => {
                let name = src.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "model.glb".into());
                rfd::FileDialog::new().set_file_name(name).add_filter("glTF binary", &["glb"]).save_file().into_iter().collect()
            }
            FilePurpose::SaveAs { name, filter, .. } => {
                rfd::FileDialog::new().set_file_name(name).add_filter(filter.0, filter.1).save_file().into_iter().collect()
            }
            // Setup opens its own dialogs (crate::setup::pick).
            FilePurpose::Setup(_) => Vec::new(),
        };
        tx.send(files).ok();
    });
    studio.file_pick = Some((purpose, std::sync::Mutex::new(rx)));
}

fn poll_file_pick(studio: &mut Studio, viewer: &mut ViewerState) {
    let Some((purpose, rx)) = &studio.file_pick else { return };
    let got = rx.lock().unwrap().try_recv();
    let purpose = purpose.clone();
    match got {
        Ok(files) => {
            studio.file_pick = None;
            match &purpose {
                FilePurpose::DescribeSong(target) => {
                    if let Some(f) = files.into_iter().next() {
                        crate::image_studio::describe_song(studio, f, *target);
                    }
                    return;
                }
                FilePurpose::RecordCover(id) => {
                    if let Some(f) = files.first() {
                        crate::music_studio::add_cover(studio, id, f);
                    }
                    return;
                }
                FilePurpose::RecordFolder => {
                    if let Some(f) = files.into_iter().next() {
                        crate::music_studio::folder_picked(studio, f);
                    }
                    return;
                }
                FilePurpose::SeparateAudio | FilePurpose::ImportMusic | FilePurpose::SaveStems(_) => {
                    crate::music_studio::separate_files_picked(studio, &purpose, files);
                    return;
                }
                FilePurpose::VoiceSample | FilePurpose::ConvertVocals | FilePurpose::ConvertVoiceRef => {
                    crate::music_studio::voice_files_picked(studio, &purpose, files);
                    return;
                }
                _ => {}
            }
            if matches!(
                purpose,
                FilePurpose::VideoMedia(_)
                    | FilePurpose::ImportVideos
                    | FilePurpose::DescribeVideo
                    | FilePurpose::VideoLora
                    | FilePurpose::VideoSave { .. }
                    | FilePurpose::FilmRenderOut { .. }
                    | FilePurpose::FilmFrame { .. }
                    | FilePurpose::FilmRef
            ) {
                crate::video_studio::files_picked(studio, &purpose, files);
                return;
            }
            if let FilePurpose::Setup(p) = purpose {
                crate::setup::files_picked(studio, p, files);
                return;
            }
            if matches!(
                purpose,
                FilePurpose::LoadMask
                    | FilePurpose::LoadSketch
                    | FilePurpose::StyleRef
                    | FilePurpose::AddStyleRef(_)
                    | FilePurpose::ComposePicture
                    | FilePurpose::ImportPictures
                    | FilePurpose::DescribePicture
                    | FilePurpose::DescribeStyle(_)
                    | FilePurpose::SavePictures(_)
            ) {
                crate::image_studio::files_picked(studio, &purpose, files);
                return;
            }
            let Some(path) = files.into_iter().next() else { return };
            match purpose {
                FilePurpose::CreatePicture => {
                    studio.create.have = artlab_core::plan::Have::Picture;
                    studio.create.picture = Some(path);
                    studio.workspace = Workspace::Create;
                }
                FilePurpose::SaveAs { src, .. } => match std::fs::copy(&src, &path) {
                    Ok(_) => studio.toast(format!("Saved a copy as {}", path.display()), false),
                    Err(e) => studio.toast(format!("Couldn't save {}: {e}", path.display()), true),
                },
                FilePurpose::LoadMask
                | FilePurpose::LoadSketch
                | FilePurpose::StyleRef
                | FilePurpose::AddStyleRef(_)
                | FilePurpose::ComposePicture
                | FilePurpose::ImportPictures
                | FilePurpose::DescribePicture
                | FilePurpose::DescribeStyle(_)
                | FilePurpose::SavePictures(_) => {}
                FilePurpose::VideoMedia(_)
                | FilePurpose::ImportVideos
                | FilePurpose::DescribeVideo
                | FilePurpose::DescribeSong(_)
                | FilePurpose::RecordCover(_)
                | FilePurpose::RecordFolder
                | FilePurpose::SeparateAudio
                | FilePurpose::ImportMusic
                | FilePurpose::SaveStems(_)
                | FilePurpose::VoiceSample
                | FilePurpose::ConvertVocals
                | FilePurpose::ConvertVoiceRef
                | FilePurpose::VideoLora
                | FilePurpose::VideoSave { .. }
                | FilePurpose::FilmRenderOut { .. }
                | FilePurpose::FilmFrame { .. }
                | FilePurpose::FilmRef => {}
                FilePurpose::Setup(_) => {}
                FilePurpose::Export(src) => match std::fs::copy(&src, &path) {
                    Ok(_) => studio.toast(format!("Saved a copy as {}", path.display()), false),
                    Err(e) => studio.toast(format!("Couldn't save {}: {e}", path.display()), true),
                },
                FilePurpose::OwnView(asset, slot) => {
                    let opts = RunOptions { own_view: Some((slot, path)), ..Default::default() };
                    if run(studio, &asset, vec![Step::Back], opts) {
                        studio.toast(format!("Putting in your own {} picture; build the 3D model again to use it.", slot.name()), false);
                    }
                }
                FilePurpose::EditPicture => match studio.runner.import_picture(&path) {
                    Ok(a) => {
                        studio.refresh_assets();
                        if studio.mode == crate::state::Mode::Image {
                            // The Image studio: the new picture on the canvas, in Edit.
                            crate::image_studio::show_picture(studio, &a.id, None);
                            studio.pics.tool = crate::image_studio::PicTool::Edit;
                        } else if let Some(a) = studio.assets.iter().find(|x| x.id == a.id).cloned() {
                            select(studio, viewer, &a);
                            studio.workspace = Workspace::Image;
                            studio.image_tab = crate::state::ImageTab::Edit;
                        }
                    }
                    Err(e) => studio.toast(format!("Couldn't bring in {}: {e:#}", path.display()), true),
                },
            }
        }
        Err(mpsc::TryRecvError::Disconnected) => studio.file_pick = None,
        Err(mpsc::TryRecvError::Empty) => {}
    }
}

pub(crate) const PICTURE_MODEL_HELP: &str = "Which model draws the picture from the description. FLUX.2 klein takes seconds and is \
    Apache-2.0. Qwen-Image 2.1 follows long descriptions more closely but takes about two minutes per picture. Its weights are under \
    a research licence (artlab's download or files of your own: Setup › Image); the pictures it draws are yours to use.";

pub(crate) fn qwen_ready(studio: &Studio) -> bool {
    studio.set_ready(artlab_core::settings::SetModel::QwenImage)
}

/// The model that draws a picture, as a card with a menu.
pub(crate) fn picture_model_card(ui: &mut egui::Ui, studio: &mut Studio) {
    let qr = qwen_ready(studio);
    let m = studio.picture_model;
    let (title, sub) = match m {
        ImageModel::QwenImage21 if qr => ("Qwen-Image 2.1", "Follows long descriptions · minutes a picture"),
        ImageModel::QwenImage21 => ("Qwen-Image 2.1", "Files not found: FLUX.2 klein draws it"),
        ImageModel::Flux2Klein => ("FLUX.2 klein", "Apache-2.0 · seconds a picture"),
    };
    let r = theme::card()
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(RichText::new(icon::IMAGE_SQUARE).size(20.0).color(*theme::INFO));
                ui.vertical(|ui| {
                    ui.label(RichText::new(title).font(theme::medium(13.5)));
                    ui.label(RichText::new(sub).size(11.0).color(if m == ImageModel::QwenImage21 && !qr { *WARN } else { *TEXT3 }));
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(icon::CARET_DOWN).color(*TEXT3))
                });
            });
        })
        .response
        .interact(Sense::click())
        .on_hover_text(PICTURE_MODEL_HELP);
    egui::Popup::menu(&r).show(|ui| {
        for m in ImageModel::ALL {
            ui.selectable_value(&mut studio.picture_model, m, m.label());
        }
    });
}

pub(crate) const DETAIL_HELP: &str = "How fine the 3D model is, shape and paint. High (1536, upstream Pixal3D's default) keeps eyes, \
     rivets and edges that Standard (1024) smears, and takes about 2.5 to 4 times as long (a character: 2 \u{2192} 5 minutes; a \
     bulky chest: 6 \u{2192} 18 minutes) and up to 12 GB of graphics memory. A subject too big for the finer grid is built a step lower.";

/// Pixal3D's 3D detail: Standard, High, or a custom grid between them.
pub(crate) fn detail_picker(ui: &mut egui::Ui, id: impl std::hash::Hash + std::fmt::Debug, res: &mut u32) {
    let custom = !ModelRes::CHOICES.iter().any(|c| c.0 == *res);
    egui::ComboBox::from_id_salt(id)
        .width(130.0)
        .selected_text(ModelRes::label(*res))
        .show_ui(ui, |ui| {
            for (v, _) in ModelRes::CHOICES {
                ui.selectable_value(res, v, ModelRes::label(v));
            }
            if ui.selectable_label(custom, "Custom…").clicked() && !custom {
                *res = 1280;
            }
        })
        .response
        .on_hover_text(DETAIL_HELP);
    if custom {
        let mut v = *res;
        let r = ui.add(egui::DragValue::new(&mut v).range(ModelRes::MIN..=ModelRes::MAX).speed(16));
        if r.changed() {
            *res = ModelRes::sane(v);
        }
    }
}

pub(crate) fn show_button(ui: &mut egui::Ui, viewer: &mut ViewerState, path: &Path) {
    let on_screen = viewer.showing.as_deref() == Some(path);
    if ui.add_enabled(!on_screen, egui::Button::new(if on_screen { "On screen" } else { "Show" })).clicked() {
        viewer.show(Some(path.to_path_buf()));
    }
}

/// A picture fitted into `rect` (keeping its shape), with an optional checkered backdrop.
pub(crate) fn picture_in(ui: &mut egui::Ui, tex: &egui::TextureHandle, rect: egui::Rect, checker: bool) -> egui::Rect {
    let size = tex.size_vec2();
    let s = (rect.width() / size.x).min(rect.height() / size.y);
    let r = egui::Rect::from_center_size(rect.center(), size * s);
    if checker {
        theme::checker(ui.painter(), r);
    }
    ui.painter().image(tex.id(), r, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
    r
}

// ------------------------------------------------------------------------------- viewer message

fn viewer_message(ctx: &egui::Context, central: egui::Rect, viewer: &ViewerState) {
    let text = match (&viewer.error, &viewer.showing) {
        (Some(e), _) => Some(RichText::new(e).color(*BAD)),
        (None, None) => {
            Some(RichText::new("No 3D model on screen yet. Build one on the left, or pick an asset that has one.").color(*TEXT3))
        }
        _ => None,
    };
    if let Some(text) = text {
        egui::Area::new("viewer-msg".into()).fixed_pos(central.center() - vec2(200.0, 10.0)).interactable(false).show(ctx, |ui| {
            ui.set_max_width(400.0);
            ui.label(text);
        });
    }
}

// ---------------------------------------------------------------------------------------- setup

pub(crate) fn open_setup(studio: &mut Studio) {
    crate::setup::open(studio);
}

// --------------------------------------------------------------------------------------- misc

fn toasts(ctx: &egui::Context, studio: &mut Studio) {
    studio.toasts.retain(|t| t.at.elapsed().as_secs() < if t.error { 15 } else { 5 });
    if studio.toasts.is_empty() {
        return;
    }
    egui::Area::new("toasts".into()).anchor(Align2::RIGHT_BOTTOM, vec2(-340.0, -24.0)).show(ctx, |ui| {
        ui.set_max_width(440.0);
        for t in studio.toasts.iter().rev().take(4) {
            theme::float().show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(if t.error { icon::WARNING } else { icon::CHECK_CIRCLE }).color(if t.error {
                        *BAD
                    } else {
                        *OK
                    }));
                    ui.label(RichText::new(&t.text).size(12.5).color(*TEXT));
                });
            });
        }
    });
}

pub(crate) fn thumb(
    ctx: &egui::Context,
    cache: &mut crate::meta_cache::TextureCache,
    path: &Path,
    max: u32,
) -> Option<egui::TextureHandle> {
    let key = (path.to_path_buf(), max);
    if let Some(t) = cache.get(&key) {
        return t;
    }
    let tex = artlab_geo::picture::open(path).ok().map(|img| {
        let img = img.thumbnail(max, max).to_rgba8();
        let size = [img.width() as usize, img.height() as usize];
        ctx.load_texture(
            format!("{}@{max}", path.display()),
            egui::ColorImage::from_rgba_unmultiplied(size, img.as_raw()),
            egui::TextureOptions::LINEAR,
        )
    });
    cache.insert(key, tex.clone());
    tex
}

/// The picture at `path` big beside `r` while the pointer rests on it, `hint` below it: for the small thumbnails of
/// pictures picked for a tool. `at` is the side it opens on when there is room.
pub(crate) fn peek(
    r: egui::Response,
    ctx: &egui::Context,
    cache: &mut crate::meta_cache::TextureCache,
    path: &Path,
    hint: &str,
    at: egui::RectAlign,
) -> egui::Response {
    let mut tip = egui::Tooltip::for_enabled(&r);
    tip.popup = tip.popup.align(at);
    tip.show(|ui| {
        if let Some(t) = thumb(ctx, cache, path, 1024) {
            let screen = ctx.content_rect().size();
            let room = vec2(PEEK.min(screen.x * 0.5), PEEK.min(screen.y * 0.6));
            let size = t.size_vec2();
            let k = (room.x / size.x).min(room.y / size.y).min(1.0);
            // The words below stay as wide as the picture (or a readable line, below a small or narrow one).
            ui.set_max_width((size.x * k).max(220.0));
            let (rect, _) = ui.allocate_exact_size(size * k, egui::Sense::hover());
            picture_in(ui, &t, rect, true);
        }
        if !hint.is_empty() {
            ui.label(hint);
        }
    });
    r
}

/// The longest side of a picture shown by `peek`, in points.
const PEEK: f32 = 480.0;

/// `peek` for a row of a menu: to the right of it, so the rows below stay in sight.
pub(crate) fn peek_row(
    r: &egui::InnerResponse<egui::Response>,
    ctx: &egui::Context,
    cache: &mut crate::meta_cache::TextureCache,
    path: &Path,
) {
    peek(r.inner.union(r.response.clone()), ctx, cache, path, "", egui::RectAlign::RIGHT_START);
}

pub(crate) fn open_path(path: &Path) {
    if let Err(e) = std::process::Command::new("xdg-open").arg(path).spawn() {
        tracing::warn!("xdg-open {}: {e}", path.display());
    }
}

pub(crate) fn count(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 10_000 {
        format!("{}k", (n as f64 / 1e3).round())
    } else {
        let s = n.to_string();
        if s.len() > 3 { format!("{},{}", &s[..s.len() - 3], &s[s.len() - 3..]) } else { s }
    }
}

pub(crate) fn duration(secs: f64) -> String {
    let s = secs.round() as u64;
    if s >= 3600 {
        format!("{}h {:02}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{} min {:02} s", s / 60, s % 60)
    } else {
        format!("{s} s")
    }
}

/// "~6 min" for a run estimate in seconds.
pub(crate) fn about(secs: f64) -> String {
    let min = secs / 60.0;
    // Seconds in fives, minutes in halves up to ten: rounded further, "~2 min" stood for 91 s and for 149 s.
    let fives = (secs / 5.0).round() * 5.0;
    let halves = (min * 2.0).round() as u64;
    match secs {
        s if s < 10.0 => format!("~{:.0} s", s.max(1.0)),
        _ if fives < 60.0 => format!("~{fives:.0} s"),
        _ if min < 10.0 => format!("~{}{} min", halves / 2, if halves % 2 == 1 { "½" } else { "" }),
        _ if min.round() < 60.0 => format!("~{min:.0} min"),
        _ => {
            // Over an hour in five minutes.
            let m = (min / 5.0).round() as u64 * 5;
            if m.is_multiple_of(60) { format!("~{} h", m / 60) } else { format!("~{} h {:02} min", m / 60, m % 60) }
        }
    }
}

/// The big run button with how long the run should take, and on hover where that comes from (docs/studio-ui.md#run-times).
pub(crate) fn run_button(ui: &mut egui::Ui, text: &str, est: artlab_pipeline::timings::Estimate, enabled: bool) -> egui::Response {
    let r = theme::run_button(ui, text, &about(est.seconds), enabled);
    if enabled { r.on_hover_text(est.why()) } else { r }
}

pub(crate) fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.to_string() } else { format!("{}…", s.chars().take(n - 1).collect::<String>()) }
}

/// Why a step's version is out of date, in plain words.
pub(crate) fn stale_text(a: &Asset, step: Step, s: artlab_core::Stale) -> String {
    let what = step.label().to_lowercase();
    match s {
        artlab_core::Stale::Older { step: up, built_on, current } => {
            let n = |i: usize| a.step(up).map_or(i + 1, |r| r.number(i));
            format!(
                "Out of date: this {what} was made from {} v{}, but v{} is current now. Make it again to use v{}.",
                up.label().to_lowercase(),
                n(built_on),
                n(current),
                n(current)
            )
        }
        artlab_core::Stale::Upstream(up) => {
            format!("Out of date: the {} it was made from is out of date itself.", up.label().to_lowercase())
        }
    }
}

/// "Makes 3D model v4 · 3 versions are kept".
pub(crate) fn makes(a: Option<&Asset>, step: Step, what: &str) -> String {
    let rec = a.and_then(|a| a.step(step));
    let kept = rec.map_or(0, |r| r.versions.len());
    let highest = rec.map_or(0, |r| (0..r.versions.len()).map(|i| r.number(i)).max().unwrap_or(0));
    let next = highest.max(a.and_then(|a| a.deleted.get(&step).copied()).unwrap_or(0)) + 1;
    match (kept, rec) {
        (0, _) | (_, None) => format!("Makes {what} v{next}"),
        (1, Some(r)) => format!("Makes {what} v{next} · v{} is kept", r.number(0)),
        (n, _) => format!("Makes {what} v{next} · {n} versions are kept"),
    }
}

/// Ask before moving a version (or, with None, the whole asset) to the trash.
pub(crate) fn ask_delete(studio: &mut Studio, a: &Asset, version: Option<(Step, usize)>) {
    if studio.active_task(&a.id).is_some() {
        studio.toast("This asset is busy; wait for its run to finish (or cancel it) before deleting.", true);
        return;
    }
    let lib = studio.runner.library();
    let (what, used_by) = match version {
        None => (format!("the whole asset \"{}\"", a.name), Vec::new()),
        Some((step, i)) => {
            let n = a.step(step).map_or(i + 1, |r| r.number(i));
            let users = lib
                .used_by(a, step, i)
                .into_iter()
                .map(|(s, k)| format!("{} v{}", s.label(), a.step(s).map_or(k + 1, |r| r.number(k))))
                .collect();
            (format!("{} v{n}", step.label()), users)
        }
    };
    studio.delete_ask = Some(crate::state::DeleteAsk { asset: a.id.clone(), version, what, used_by, own_move: None, stem: None });
}

/// Ask before moving one of the Library's own moves to the trash; `used_by` names the characters that play it now.
pub(crate) fn ask_delete_move(studio: &mut Studio, m: &artlab_core::moves::OwnMove, used_by: Vec<String>) {
    studio.delete_ask = Some(crate::state::DeleteAsk {
        asset: String::new(),
        version: None,
        what: format!("the move \"{}\"", m.label),
        used_by,
        own_move: Some(m.id.clone()),
        stem: None,
    });
}

/// Ask before moving one separated stem of a song version to the trash.
pub(crate) fn ask_delete_stem(studio: &mut Studio, a: &Asset, unit: &str, version_number: usize, key: &str, label: &str) {
    if studio.active_task(&a.id).is_some() {
        studio.toast("This song is busy; wait for its run to finish (or cancel it) before deleting.", true);
        return;
    }
    studio.delete_ask = Some(crate::state::DeleteAsk {
        asset: a.id.clone(),
        version: None,
        what: format!("the {label} stem (v{version_number})"),
        used_by: Vec::new(),
        own_move: None,
        stem: Some((unit.to_string(), key.to_string())),
    });
}

/// "Move … to the trash?" with Delete and Keep.
fn delete_window(ctx: &egui::Context, studio: &mut Studio, viewer: &mut ViewerState) {
    let Some(ask) = studio.delete_ask.clone() else { return };
    let mut close = false;
    let mut go = false;
    egui::Modal::new("delete-ask".into()).frame(theme::panel_frame().inner_margin(Margin::same(18))).show(ctx, |ui| {
        ui.set_width(380.0);
        ui.label(theme::bold(format!("{}  Move {} to the trash?", icon::TRASH, ask.what), 15.0));
        ui.add_space(6.0);
        if ask.own_move.is_none() && studio.runner.library().encrypted(&ask.asset) {
            ui.label(theme::dim("It goes to the trash of the hidden assets, encrypted like them (Setup › Hidden assets)."));
        } else if ask.own_move.is_some() {
            ui.label(theme::dim(
                "It leaves the move list of every character. Its files go to the desktop trash, where you can restore them.",
            ));
        } else if ask.stem.is_some() {
            ui.label(theme::dim("Its file goes to the desktop trash, where you can restore it. The song and other stems stay."));
        } else if studio.assets.iter().any(|a| a.id == ask.asset && a.want == artlab_core::plan::Want::Record) && ask.version.is_none() {
            ui.label(theme::dim("The record and its covers go; its songs stay in the Gallery. You can restore it from the desktop trash."));
        } else if studio.assets.iter().any(|a| a.id == ask.asset && a.want == artlab_core::plan::Want::Film) && ask.version.is_none() {
            ui.label(theme::dim("The film and its rendered cuts go; its video shots and music stay in the Gallery. You can restore it from the desktop trash."));
        } else if ask.version.is_none() {
            ui.label(theme::dim("Every picture, model and version of it goes. You can restore it from the desktop trash."));
        } else {
            ui.label(theme::dim("Its files go to the desktop trash, where you can restore them. The other versions stay."));
        }
        if !ask.used_by.is_empty() {
            ui.add_space(4.0);
            ui.label(
                RichText::new(if ask.own_move.is_some() {
                    format!("{}  Played by {}: they keep it until their moves are made again.", icon::WARNING, ask.used_by.join(", "))
                } else {
                    format!("{}  Made from it: {}. They stay, but can't be traced back to it.", icon::WARNING, ask.used_by.join(", "))
                })
                .size(12.0)
                .color(*WARN),
            );
        }
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if theme::accent_button(ui, icon::TRASH, "Move to the trash", true).clicked() {
                go = true;
            }
            if ui.button("Keep it").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                close = true;
            }
        });
    });
    if go {
        let lib = studio.runner.library();
        let result = match (&ask.own_move, &ask.stem, lib.load(&ask.asset), ask.version) {
            (Some(id), _, _, _) => lib.delete_move(id).inspect(|_| {
                studio.own_moves = None;
                for picked in studio.move_picks.values_mut() {
                    picked.retain(|p| p != id);
                }
            }),
            (None, Some((unit, key)), Ok(mut a), _) => {
                if let Some(rel) = a.stems.get(unit).and_then(|vs| vs.stems.iter().find(|e| e.key == *key)).map(|e| e.file.clone()) {
                    let path = lib.abs(&a, &rel);
                    if studio.music.player.has(&path) {
                        studio.music.player.stop();
                    }
                }
                lib.delete_version_stem(&mut a, unit, key).inspect(|_| {
                    let map_key = (ask.asset.clone(), unit.clone());
                    if let Some(picks) = studio.music.separate_mix.get_mut(&map_key) {
                        picks.remove(key);
                        if picks.is_empty() {
                            studio.music.separate_mix.remove(&map_key);
                        }
                    }
                })
            }
            (None, None, Ok(mut a), Some((step, i))) => lib.delete_version(&mut a, step, i),
            (None, None, Ok(_), None) => lib.delete_asset(&ask.asset).inspect(|_| {
                if studio.selected.as_deref() == Some(ask.asset.as_str()) {
                    studio.selected = None;
                    studio.edit = None;
                    viewer.show(None);
                }
            }),
            (None, _, Err(e), _) => Err(e),
        };
        match result {
            Ok(()) => studio.toast(format!("Moved {} to the trash.", ask.what), false),
            Err(e) => studio.toast(format!("Couldn't delete {}: {e:#}", ask.what), true),
        }
        // What was on screen may have gone with it.
        if viewer.showing.as_ref().is_some_and(|p| !p.exists()) {
            viewer.show(None);
            viewer.follow_latest = true;
        }
        if studio.edit.as_ref().is_some_and(|e| !e.picture.exists()) {
            studio.edit = None;
        }
        studio.textures.clear();
        studio.refresh_assets();
        if studio.selected.is_none() {
            studio.selected = studio.assets.iter().find(|a| a.want.in_3d()).map(|a| a.id.clone());
            viewer.follow_latest = true;
        }
        studio.shown_for = None;
        close = true;
    }
    if close {
        studio.delete_ask = None;
    }
}

/// The colours of the card of a step: what it shows and in which colour.
pub(crate) fn step_state(studio: &Studio, a: &Asset, step: Step) -> (&'static str, Color32) {
    if studio.step_task(&a.id, step).is_some() {
        return (icon::CIRCLE_NOTCH, *ACCENT);
    }
    match a.step(step).map(|r| &r.state) {
        Some(artlab_core::StepState::Failed(_)) => (icon::X_CIRCLE, *BAD),
        _ if a.current(step).is_some() => (icon::CHECK_CIRCLE, *OK),
        _ => (icon::CIRCLE, *TEXT3),
    }
}

#[cfg(test)]
mod time_tests {
    use super::about;

    #[test]
    fn times_read_as_a_person_says_them() {
        for (secs, text) in [
            (0.4, "~1 s"),
            (7.0, "~7 s"),
            (23.0, "~25 s"),
            (57.0, "~55 s"),
            (58.0, "~1 min"),
            (91.0, "~1½ min"),
            (149.0, "~2½ min"),
            (227.0, "~4 min"),
            (590.0, "~10 min"),
            (1800.0, "~30 min"),
            (3590.0, "~1 h"),
            (4800.0, "~1 h 20 min"),
            (7190.0, "~2 h"),
        ] {
            assert_eq!(about(secs), text, "{secs}");
        }
    }
}

#[cfg(test)]
mod strip_tests {
    use super::{StripFit, strip_fit};

    #[test]
    fn the_strip_shrinks_to_its_room() {
        let width = |f| match f {
            StripFit::Full => 800.0,
            StripFit::NoVersions => 650.0,
            StripFit::Marks => 300.0,
        };
        assert!(strip_fit(800.0, width) == StripFit::Full);
        assert!(strip_fit(799.0, width) == StripFit::NoVersions);
        assert!(strip_fit(640.0, width) == StripFit::Marks);
        assert!(strip_fit(100.0, width) == StripFit::Marks);
    }
}
