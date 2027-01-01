//! Image (docs/studio-ui.md): pictures on their own. Generate draws a batch (one picture asset,
//! each picture a version, seeds in a row); Edit changes any picture of an asset (the whole picture
//! or a painted area, several tries from the same start); Cut out removes the background.

use std::path::{Path, PathBuf};

use artlab_core::Asset;
use artlab_core::plan::{Have, Step, Want};
use artlab_core::settings::ImageModel;
use artlab_engines::sd::SAMPLERS;
use artlab_pipeline::{BrushJob, PictureTweaks, RunOptions, Subject};
use bevy_egui::egui;
use egui::{Align2, Color32, RichText, Sense, Stroke, vec2};

use crate::state::{Aspect, BrushState, Compare, ImageTab, Studio, Workspace};
use crate::theme::{self, ACCENT, CARD, LINE, TEXT, TEXT2, TEXT3, icon};
use crate::ui::{picture_in, random_seed, run, select, thumb, truncate};
use crate::viewer::ViewerState;

pub fn panel(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context) {
    sync_gen_defaults(studio);
    ensure_edit(studio);
    let help = "The asset's picture: draw it again, edit it, cut it out. The Image studio (top bar) has the full picture tools.";
    theme::workspace_panel(
        ui,
        studio,
        icon::IMAGE,
        "Picture",
        help,
        |ui, studio| {
            if theme::link(ui, icon::ARROW_SQUARE_OUT, "Open in Image: generate, edit, inpaint, compose, extend", true).clicked() {
                if let Some(a) = studio.selected_asset().map(|a| a.id.clone()) {
                    crate::image_studio::show_picture(studio, &a, None);
                }
                crate::image_studio::set_mode(studio, crate::state::Mode::Image);
            }
            ui.add_space(4.0);
            theme::tabs(
                ui,
                &mut studio.image_tab,
                &[
                    (ImageTab::Generate, "Generate"),
                    (ImageTab::Edit, "Edit"),
                    (ImageTab::Upscale, "Upscale"),
                    (ImageTab::Cutout, "Cut out"),
                ],
            );
            ui.add_space(6.0);
            match studio.image_tab {
                ImageTab::Generate => generate_form(ui, studio, ctx),
                ImageTab::Edit => edit_form(ui, studio, ctx),
                ImageTab::Upscale => upscale_form(ui, studio, ctx),
                ImageTab::Cutout => cutout_form(ui, studio, ctx),
            }
        },
        |ui, studio| match studio.image_tab {
            ImageTab::Generate => generate_footer(ui, studio, viewer),
            ImageTab::Edit => edit_footer(ui, studio),
            ImageTab::Upscale => upscale_footer(ui, studio),
            ImageTab::Cutout => cutout_footer(ui, studio),
        },
    );
}

// ------------------------------------------------------------------------------------ generate

/// Steps, guidance and sampler follow the drawing model's own defaults when it changes.
fn sync_gen_defaults(studio: &mut Studio) {
    let m = studio.picture_model;
    if studio.gen_form.for_model == Some(m) {
        return;
    }
    let p = studio.runner.settings().picture;
    let g = &mut studio.gen_form;
    match m {
        ImageModel::QwenImage21 => (g.steps, g.cfg, g.sampler) = (p.qwen_steps, p.qwen_cfg_scale, "euler".into()),
        ImageModel::Flux2Klein => (g.steps, g.cfg, g.sampler) = (p.picture_only_steps, p.cfg_scale, p.sampler.clone()),
    }
    g.for_model = Some(m);
}

fn long_side(studio: &Studio) -> u32 {
    let p = studio.runner.settings().picture;
    p.width.max(p.height)
}

fn generate_form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let g = &mut studio.gen_form;
    egui::Frame::new().fill(*CARD).corner_radius(10).stroke(Stroke::new(1.0, *LINE)).inner_margin(egui::Margin::symmetric(10, 8)).show(
        ui,
        |ui| {
            ui.add(
                egui::TextEdit::multiline(&mut g.prompt)
                    .hint_text("e.g. a nordic battle axe with glowing runes on the blade, dark studio background")
                    .desired_rows(3)
                    .desired_width(f32::INFINITY)
                    .frame(egui::Frame::NONE),
            );
            ui.horizontal(|ui| {
                if theme::tag(ui, &format!("{}  Proven wording", icon::MAGIC_WAND), g.use_recipe)
                    .on_hover_text("Add the proven wording of a prop, a character or a prop sheet (framing, pose, background, light)")
                    .clicked()
                {
                    g.use_recipe = !g.use_recipe;
                }
                if theme::tag(
                    ui,
                    &format!("{} Negative", if g.negative.is_some() { icon::MINUS } else { icon::PLUS }),
                    g.negative.is_some(),
                )
                .on_hover_text("Words the picture should stay away from")
                .clicked()
                {
                    g.negative = if g.negative.is_some() { None } else { Some(String::new()) };
                }
            });
        },
    );
    if studio.gen_form.use_recipe {
        ui.horizontal(|ui| {
            ui.label(theme::dim("Wording for"));
            let g = &mut studio.gen_form;
            for (want, label) in [(Want::Prop, "Prop"), (Want::Character, "Character"), (Want::Props, "Prop sheet")] {
                if theme::chip(ui, label, g.recipe_for == want).on_hover_text(want.hint()).clicked() {
                    g.recipe_for = want;
                }
            }
        });
        let g = &studio.gen_form;
        for (word, msg) in artlab_core::recipes::trouble_for(&g.prompt, g.recipe_for.goal()) {
            ui.label(RichText::new(format!("“{word}”: {msg}")).size(11.5).color(*theme::WARN));
        }
    }
    if let Some(n) = &mut studio.gen_form.negative {
        theme::text_box(ui, n, "Not in the picture, e.g. text, watermark, blurry", 1);
    }
    ui.add_space(4.0);
    crate::ui::picture_model_card(ui, studio);
    sync_gen_defaults(studio);
    let (w, h) = studio.gen_form.aspect.size(long_side(studio));
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label("Shape");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| ui.label(theme::weak(format!("{w} × {h}"))));
    });
    let choices: Vec<(Aspect, &str, &str)> = Aspect::ALL.iter().map(|a| (*a, a.label(), "")).collect();
    theme::segmented_shapes(ui, &mut studio.gen_form.aspect, &choices, &|_| None, &|a| Some(a.size(1024)));
    ui.add_space(4.0);
    let tw = theme::tile_width(ui, 2);
    let g = &mut studio.gen_form;
    ui.horizontal(|ui| {
        theme::tile(ui, tw, "How many", |ui| theme::stepper(ui, &mut g.count, 1..=8));
        theme::tile(ui, tw, "Seed", |ui| {
            ui.horizontal(|ui| {
                if g.fixed_seed {
                    ui.add(egui::DragValue::new(&mut g.seed).range(0..=u32::MAX as u64));
                } else {
                    ui.label(RichText::new("random").font(theme::medium(13.0)));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let hint = if g.fixed_seed { "Pick seeds at random" } else { "Start from a seed you choose" };
                    if ui
                        .add(
                            egui::Button::new(RichText::new(icon::SHUFFLE).color(if g.fixed_seed { *TEXT3 } else { *ACCENT })).frame(false),
                        )
                        .on_hover_text(hint)
                        .clicked()
                    {
                        g.fixed_seed = !g.fixed_seed;
                    }
                });
            });
        });
    });
    crate::image_studio::style_picker::section(ui, studio, ctx, crate::image_studio::style_picker::StyleTarget::ThreeDPicture);
    ui.add_space(4.0);
    if theme::fold(ui, "gen-adv", "Advanced", true) {
        let tw = theme::tile_width(ui, 3);
        let g = &mut studio.gen_form;
        ui.horizontal(|ui| {
            theme::tile(ui, tw, "Steps", |ui| ui.add(egui::DragValue::new(&mut g.steps).range(1..=60)));
            theme::tile(ui, tw, "Guidance", |ui| ui.add(egui::DragValue::new(&mut g.cfg).range(1.0..=12.0).speed(0.1).fixed_decimals(1)));
            theme::tile(ui, tw, "Sampler", |ui| {
                egui::ComboBox::from_id_salt("gen-sampler").width(tw - 20.0).truncate().selected_text(g.sampler.clone()).show_ui(ui, |ui| {
                    for s in SAMPLERS {
                        ui.selectable_value(&mut g.sampler, s.to_string(), s);
                    }
                })
            });
        });
        ui.label(theme::weak("FLUX.2 klein is distilled: a few steps at guidance 1. Qwen-Image 2.1 wants about 20 steps at guidance 4."));
    }
}

fn generate_footer(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState) {
    let g = &studio.gen_form;
    let n = g.count;
    let note = if g.fixed_seed {
        format!("{n} picture{} · seeds {} – {}", plural(n), g.seed, g.seed + n as u64 - 1)
    } else {
        format!("{n} picture{} · random seeds in a row", plural(n))
    };
    super::footer_note(ui, &note);
    let opts = RunOptions { picture_model: Some(studio.picture_model), picture: Some(tweaks(studio)), ..Default::default() };
    let est = super::estimate(studio, Step::Picture, Want::Picture, false, &opts).times(n);
    let ready = !g.prompt.trim().is_empty();
    if crate::ui::run_button(ui, &format!("Generate {n}"), est, ready).clicked() {
        generate(studio, viewer);
    }
}

fn plural(n: u32) -> &'static str {
    if n == 1 { "" } else { "s" }
}

/// How the form draws its pictures.
fn tweaks(studio: &Studio) -> PictureTweaks {
    let (w, h) = studio.gen_form.aspect.size(long_side(studio));
    let g = &studio.gen_form;
    let (style_id, style_name, style_description, style_negative, style_refs) =
        crate::image_studio::style_picker::resolve_fields(studio, g.style_id.as_deref());
    PictureTweaks {
        width: Some(w),
        height: Some(h),
        steps: Some(g.steps),
        cfg_scale: Some(g.cfg),
        sampler: Some(g.sampler.clone()),
        negative: g.negative.clone().filter(|n| !n.trim().is_empty()),
        style_id,
        style_name,
        style_description,
        style_negative,
        style_refs,
        style_follow: g.style_follow,
    }
}

/// A new picture asset; its Picture versions are the batch.
fn generate(studio: &mut Studio, viewer: &mut ViewerState) {
    let g = &studio.gen_form;
    let seed0 = if g.fixed_seed { g.seed } else { random_seed() % 1_000_000 };
    let tweaks = tweaks(studio);
    let opts = |seed: u64| RunOptions {
        seed: Some(seed),
        picture_model: Some(studio.picture_model),
        picture: Some(tweaks.clone()),
        ..Default::default()
    };
    let made = studio.runner.create(
        Have::Idea,
        Want::Picture,
        &g.prompt,
        g.use_recipe.then_some(g.recipe_for),
        None,
        None,
        Some(seed0),
        false,
        opts(seed0),
    );
    match made {
        Ok((asset, _)) => {
            for i in 1..g.count as u64 {
                if let Err(e) = studio.runner.run(&asset.id, vec![Step::Picture], opts(seed0 + i)) {
                    studio.toast(format!("{e:#}"), true);
                    break;
                }
            }
            if studio.gen_form.fixed_seed {
                studio.gen_form.seed += studio.gen_form.count as u64;
            }
            studio.refresh_assets();
            if let Some(a) = studio.assets.iter().find(|a| a.id == asset.id).cloned() {
                select(studio, viewer, &a);
            }
        }
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}

/// How many pictures are still being drawn for `asset`.
fn pending(studio: &Studio, asset: &str) -> Vec<crate::state::TaskView> {
    studio.tasks.values().filter(|t| t.active() && t.asset.as_deref() == Some(asset) && t.step == Some(Step::Picture)).cloned().collect()
}

fn generate_canvas(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context, rect: egui::Rect) {
    let area = rect.shrink2(vec2(24.0, 18.0));
    let earlier_h = 74.0;
    let lib = studio.runner.library();
    let Some(a) = studio.selected_asset().cloned() else {
        hint(ui, rect, "Describe a picture on the left and press Generate.");
        return;
    };
    let versions: Vec<(usize, PathBuf)> =
        a.step(Step::Picture).map(|r| r.versions.iter().enumerate().map(|(i, v)| (i, lib.abs(&a, v))).collect()).unwrap_or_default();
    let current = a.step(Step::Picture).and_then(|r| r.current);
    let waiting = pending(studio, &a.id);
    // Header: name · how many, and how they were drawn.
    let header = egui::Rect::from_min_size(area.min, vec2(area.width(), 28.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(header), |ui| {
        ui.horizontal(|ui| {
            ui.label(theme::bold(truncate(&a.name, 40), 15.0));
            ui.label(theme::dim(format!("·  {} picture{}", versions.len(), if versions.len() == 1 { "" } else { "s" })));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if !a.description.is_empty()
                    && theme::link(ui, icon::COPY, "Copy settings", true).on_hover_text("Put this description into the form").clicked()
                {
                    studio.gen_form.prompt = a.description.clone();
                }
                if let Some(rec) = current.and_then(|i| versions.get(i)).and_then(|(_, p)| artlab_core::provenance::Record::read(p)) {
                    let s = &rec.settings;
                    let txt = format!(
                        "{} · {} steps · {}×{}",
                        s["picture_model"].as_str().unwrap_or("FLUX.2 klein"),
                        s["steps"].as_u64().unwrap_or(0),
                        s["width"].as_u64().unwrap_or(0),
                        s["height"].as_u64().unwrap_or(0)
                    );
                    ui.label(theme::weak(txt));
                }
            });
        });
    });
    // The pictures, newest first, then the ones still being drawn.
    let grid = egui::Rect::from_min_max(area.min + vec2(0.0, 36.0), area.max - vec2(0.0, earlier_h + 12.0));
    let n = versions.len() + waiting.len();
    if n == 0 {
        hint(ui, grid, "This asset has no picture yet.");
    }
    let cols = if n <= 1 { 1 } else { 2 };
    let gap = 14.0;
    let side = ((grid.width() - gap * (cols as f32 - 1.0)) / cols as f32).min((grid.height() - gap) / if n > 2 { 2.0 } else { 1.0 });
    ui.scope_builder(egui::UiBuilder::new().max_rect(grid), |ui| {
        egui::ScrollArea::vertical().id_salt("gen-grid").auto_shrink([false, false]).show(ui, |ui| {
            let mut tiles: Vec<Option<(usize, PathBuf)>> = waiting.iter().map(|_| None).collect();
            tiles.extend(versions.iter().rev().map(|v| Some(v.clone())));
            let mut wait = waiting.iter();
            for row in tiles.chunks(cols) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    for t in row {
                        let (r, resp) = ui.allocate_exact_size(vec2(side, side), Sense::click());
                        // The pointer over the tile, also while it is on the tile's own buttons
                        // (they cover the tile, so `resp.hovered()` goes false there).
                        let over = ui.rect_contains_pointer(r);
                        ui.painter().rect_filled(r, 12, *CARD);
                        match t {
                            None => {
                                let t = wait.next();
                                let p = t.and_then(|t| t.progress.clone());
                                let f = p.as_ref().and_then(|p| p.fraction).unwrap_or(0.0);
                                let queued = t.is_some_and(|t| t.state == crate::state::TaskState::Queued);
                                let text =
                                    if queued { "Waiting for the GPU".to_string() } else { format!("Drawing … {:.0}%", f * 100.0) };
                                ui.painter().text(r.center() - vec2(0.0, 14.0), Align2::CENTER_CENTER, text, theme::medium(14.0), *TEXT);
                                let bar = egui::Rect::from_center_size(r.center() + vec2(0.0, 8.0), vec2(side * 0.5, 4.0));
                                ui.painter().rect_filled(bar, 2, *LINE);
                                let mut done = bar;
                                done.set_width(bar.width() * f);
                                ui.painter().rect_filled(done, 2, theme::EMBER);
                                if let Some(phase) = p.map(|p| p.phase) {
                                    ui.painter().text(
                                        r.center() + vec2(0.0, 28.0),
                                        Align2::CENTER_CENTER,
                                        phase,
                                        egui::FontId::proportional(12.0),
                                        *TEXT3,
                                    );
                                }
                            }
                            Some((i, path)) => {
                                if let Some(tex) = thumb(ctx, &mut studio.textures, path, 768) {
                                    let shown = picture_in(ui, &tex, r, false);
                                    let _ = shown;
                                }
                                let on = current == Some(*i);
                                if on {
                                    ui.painter().rect_stroke(r, 12, Stroke::new(2.0, *ACCENT), egui::StrokeKind::Inside);
                                }
                                let num = a.step(Step::Picture).map_or(i + 1, |r| r.number(*i));
                                let seed = studio.seed_of(path).map(|s| s.to_string()).unwrap_or_else(|| format!("v{num}"));
                                let g = ui.painter().layout_no_wrap(seed, theme::medium(11.5), theme::OVER);
                                let lab = egui::Rect::from_min_size(r.min + vec2(10.0, 10.0), g.size() + vec2(14.0, 8.0));
                                ui.painter().rect_filled(lab, 6, theme::shade(210));
                                ui.painter().galley(lab.center() - g.size() / 2.0, g, theme::OVER);
                                let star = egui::Rect::from_center_size(r.right_top() + vec2(-20.0, 20.0), vec2(24.0, 24.0));
                                let sr = ui.interact(star, ui.id().with(("star", i)), Sense::click());
                                ui.painter().text(
                                    star.center(),
                                    Align2::CENTER_CENTER,
                                    icon::STAR,
                                    egui::FontId::proportional(17.0),
                                    if on {
                                        theme::EMBER
                                    } else if over {
                                        theme::OVER2
                                    } else {
                                        Color32::TRANSPARENT
                                    },
                                );
                                if sr
                                    .clone()
                                    .on_hover_text(if on { "In use: later steps build on this picture" } else { "Use this picture" })
                                    .clicked()
                                    && !on
                                {
                                    use_version(studio, &a, Step::Picture, *i);
                                }
                                if over {
                                    tile_actions(ui, studio, viewer, &a, *i, path, r);
                                }
                                if resp.double_clicked() {
                                    crate::ui::open_path(path);
                                }
                            }
                        }
                    }
                });
                ui.add_space(gap - 6.0);
            }
        });
    });
    earlier(ui, studio, viewer, ctx, egui::Rect::from_min_max(egui::pos2(area.min.x, area.max.y - earlier_h), area.max), &a.id);
}

/// Edit · Vary · Make video · Make 3D along the bottom of a hovered picture.
fn tile_actions(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, a: &Asset, i: usize, path: &Path, r: egui::Rect) {
    let bar = egui::Rect::from_min_max(egui::pos2(r.min.x, r.max.y - 46.0), r.max);
    ui.painter().rect_filled(bar, egui::CornerRadius { sw: 12, se: 12, nw: 0, ne: 0 }, theme::shade(170));
    // A child Ui, not a scope: a scope would take its space in the row and eat the gap to the next tile.
    let mut child = ui
        .new_child(egui::UiBuilder::new().max_rect(bar.shrink2(vec2(12.0, 8.0))).layout(egui::Layout::left_to_right(egui::Align::Center)));
    {
        let ui = &mut child;
        {
            if ui.add(egui::Button::new(RichText::new(format!("{}  Edit", icon::PENCIL_SIMPLE)).color(theme::OVER)).frame(false)).clicked()
            {
                start_edit(studio, a, Step::Picture, path);
            }
            let can_vary = !a.prompt.trim().is_empty();
            if ui
                .add_enabled(can_vary, egui::Button::new(RichText::new(format!("{}  Vary", icon::SHUFFLE)).color(theme::OVER)).frame(false))
                .on_hover_text("Draw this description again with a new seed")
                .clicked()
            {
                let opts =
                    RunOptions { seed: Some(random_seed() % 1_000_000), picture_model: Some(studio.picture_model), ..Default::default() };
                run(studio, &a.id, vec![Step::Picture], opts);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if theme::accent_button(ui, icon::CUBE, "Make 3D", true).on_hover_text(make3d_hint(a)).clicked() {
                    make_3d(studio, viewer, a, i, path);
                }
                // Small tiles (four tries or more in a small window) have room for the icon only.
                let video = if r.width() < 340.0 { icon::FILM_SLATE.to_string() } else { format!("{}  Make video", icon::FILM_SLATE) };
                if ui
                    .add(egui::Button::new(RichText::new(video).color(theme::OVER)).frame(false))
                    .on_hover_text(crate::video_studio::MAKE_VIDEO)
                    .clicked()
                {
                    crate::video_studio::make_video(studio, path.to_path_buf());
                }
            });
        }
    }
}

fn make3d_hint(a: &Asset) -> &'static str {
    if a.want == Want::Picture {
        "Start a prop, prop sheet or character from this picture (Create)"
    } else {
        "Use this picture for the asset: cut it out again, then build the 3D model"
    }
}

/// A picture asset: a new 3D asset from it (Create, from a picture). A 3D asset: use this picture,
/// cut it out again and open the Model workspace.
pub(crate) fn make_3d(studio: &mut Studio, _viewer: &mut ViewerState, a: &Asset, i: usize, path: &Path) {
    if a.want == Want::Picture {
        studio.create.have = Have::Picture;
        studio.create.picture = Some(path.to_path_buf());
        if studio.create.want == Want::Picture {
            studio.create.want = if studio.gen_form.use_recipe { studio.gen_form.recipe_for } else { Want::Prop };
        }
        studio.workspace = Workspace::Create;
        studio.toast("Pick what you want from this picture and press Make it.", false);
        return;
    }
    use_version(studio, a, Step::Picture, i);
    if run(studio, &a.id, vec![Step::Cutout], RunOptions::default()) {
        studio.workspace = Workspace::Model;
        studio.toast("Cutting out the picture again; build the 3D model when it's done.", false);
    }
}

pub(crate) fn use_version(studio: &mut Studio, a: &Asset, step: Step, i: usize) {
    let lib = studio.runner.library();
    let mut a = a.clone();
    if let Err(e) = lib.use_version(&mut a, step, i) {
        studio.toast(format!("{e:#}"), true);
    }
    studio.refresh_assets();
}

/// Other picture assets, newest first.
fn earlier(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context, r: egui::Rect, current: &str) {
    let lib = studio.runner.library();
    let others: Vec<Asset> = studio.assets.iter().filter(|a| a.want == Want::Picture && a.id != current).cloned().collect();
    ui.painter().rect_filled(r, 12, *theme::PANEL);
    ui.painter().rect_stroke(r, 12, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
    ui.scope_builder(
        egui::UiBuilder::new().max_rect(r.shrink2(vec2(14.0, 9.0))).layout(egui::Layout::left_to_right(egui::Align::Center)),
        |ui| {
            ui.vertical(|ui| {
                ui.label(RichText::new("Earlier").font(theme::medium(13.0)));
                ui.label(theme::weak(format!("{} picture{}", others.len(), if others.len() == 1 { "" } else { "s" })));
            });
            ui.add_space(12.0);
            let side = r.height() - 18.0;
            let fit = ((ui.available_width() + 8.0) / (side + 8.0)).floor().max(1.0) as usize;
            let show = if others.len() > fit { fit - 1 } else { others.len() };
            for a in others.iter().take(show) {
                let (tr, resp) = ui.allocate_exact_size(vec2(side, side), Sense::click());
                ui.painter().rect_filled(tr, 8, *CARD);
                if let Some(p) = a.current(Step::Picture).map(|rel| lib.abs(a, rel))
                    && let Some(t) = thumb(ctx, &mut studio.textures, &p, 160)
                {
                    picture_in(ui, &t, tr.shrink(2.0), false);
                }
                if resp.on_hover_text(&a.name).clicked() {
                    select(studio, viewer, a);
                }
            }
            if others.len() > show {
                let (tr, _) = ui.allocate_exact_size(vec2(side, side), Sense::hover());
                ui.painter().rect_filled(tr, 8, *CARD);
                ui.painter().text(
                    tr.center(),
                    Align2::CENTER_CENTER,
                    format!("+{}", others.len() - show),
                    egui::FontId::proportional(13.0),
                    *TEXT2,
                );
            }
            if others.is_empty() {
                ui.label(theme::weak("Pictures you generate here collect under the Pictures filter on the right."));
            }
        },
    );
}

pub(crate) fn hint(ui: &mut egui::Ui, r: egui::Rect, text: &str) {
    let mut job = egui::text::LayoutJob::simple(text.into(), egui::FontId::proportional(13.5), *TEXT3, (r.width() - 32.0).max(80.0));
    job.halign = egui::Align::Center;
    let g = ui.painter().layout_job(job);
    ui.painter().galley(egui::pos2(r.center().x, r.center().y - g.size().y / 2.0), g, *TEXT3);
}

// ---------------------------------------------------------------------------------------- edit

/// The picture Edit works on: the selected asset's current picture unless one was chosen.
fn ensure_edit(studio: &mut Studio) {
    let Some(a) = studio.selected_asset().cloned() else {
        studio.edit = None;
        return;
    };
    if studio.edit.as_ref().is_some_and(|e| e.asset == a.id && e.picture.is_file()) {
        return;
    }
    let lib = studio.runner.library();
    if let Some(p) = a.current(Step::Picture).map(|r| lib.abs(&a, r)).filter(|p| p.is_file()) {
        studio.edit = BrushState::new(&a.id, Step::Picture, &p).ok();
    } else {
        studio.edit = None;
    }
}

fn start_edit(studio: &mut Studio, a: &Asset, step: Step, path: &Path) {
    match BrushState::new(&a.id, step, path) {
        Ok(mut b) => {
            if step == Step::Back {
                b.tries = 1;
            }
            studio.edit = Some(b);
            studio.image_tab = ImageTab::Edit;
            studio.workspace = Workspace::Image;
        }
        Err(e) => studio.toast(format!("Can't open {}: {e:#}", path.display()), true),
    }
}

/// Pictures the edit can start from: each Picture version, and the back picture.
fn sources(studio: &Studio, a: &Asset) -> Vec<(Step, PathBuf, String)> {
    let lib = studio.runner.library();
    let mut out: Vec<(Step, PathBuf, String)> = a
        .step(Step::Picture)
        .map(|r| r.versions.iter().enumerate().map(|(i, v)| (Step::Picture, lib.abs(a, v), format!("Picture v{}", r.number(i)))).collect())
        .unwrap_or_default();
    if let Some(back) = a.current(Step::Back).map(|r| artlab_pipeline::back_drawn(&lib.abs(a, r))).filter(|p| p.is_file()) {
        out.push((Step::Back, back, "Back picture".into()));
    }
    out
}

fn edit_form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let Some(a) = studio.selected_asset().cloned() else {
        super::needs_asset(ui, "Pick a picture on the right, or draw one in Generate.");
        return;
    };
    if studio.edit.is_none() {
        super::needs_asset(ui, "This asset has no picture to edit yet.");
        return;
    }
    let srcs = sources(studio, &a);
    let (pic, step) = studio.edit.as_ref().map(|e| (e.picture.clone(), e.step)).unwrap();
    let which = srcs.iter().find(|(_, p, _)| *p == pic).map(|s| s.2.clone()).unwrap_or_else(|| "Picture".into());
    let seed = studio.seed_of(&pic);
    let r = theme::card()
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                if let Some(t) = thumb(ctx, &mut studio.textures, &pic, 128) {
                    ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(40.0, 40.0)).corner_radius(6));
                }
                let seed = seed.map(|s| format!("  ·  {s}")).unwrap_or_default();
                theme::change_words(ui, &a.name, &seed, &which);
            });
        })
        .response
        .interact(Sense::click());
    let r = crate::ui::peek(r, ctx, &mut studio.textures, &pic, "", egui::RectAlign::RIGHT_START);
    let lib = studio.runner.library();
    let others: Vec<(Asset, PathBuf)> = studio
        .assets
        .iter()
        .filter(|o| o.id != a.id)
        .filter_map(|o| o.current(Step::Picture).map(|r| (o.clone(), lib.abs(o, r))))
        .filter(|(_, p)| p.is_file())
        .take(12)
        .collect();
    egui::Popup::menu(&r).show(|ui| {
        ui.set_min_width(220.0);
        ui.label(theme::weak(truncate(&a.name, 30)));
        for (s, p, label) in &srcs {
            if ui.selectable_label(*p == pic, label).clicked() {
                start_edit(studio, &a, *s, p);
            }
        }
        if !others.is_empty() {
            ui.separator();
            ui.label(theme::weak("Other assets and pictures"));
            egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
                for (o, p) in &others {
                    let r = ui.horizontal(|ui| {
                        if let Some(t) = thumb(ctx, &mut studio.textures, p, 128) {
                            ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(24.0, 24.0)).corner_radius(4));
                        }
                        ui.selectable_label(false, format!("{}  ·  {}", truncate(&o.name, 22), o.want.label()))
                    });
                    crate::ui::peek_row(&r, ctx, &mut studio.textures, p);
                    if r.inner.clicked() {
                        studio.selected = Some(o.id.clone());
                        start_edit(studio, o, Step::Picture, p);
                    }
                }
            });
        }
        ui.separator();
        if ui
            .button(format!("{}  From a file…", icon::UPLOAD_SIMPLE))
            .on_hover_text("Bring in a picture of yours to edit (a new picture asset)")
            .clicked()
        {
            crate::ui::pick_file(studio, crate::state::FilePurpose::EditPicture);
        }
    });
    ui.add_space(4.0);
    let Some(e) = studio.edit.as_mut() else { return };
    egui::Frame::new()
        .fill(*CARD)
        .corner_radius(10)
        .stroke(Stroke::new(1.0, if e.instruction.is_empty() { *LINE } else { *ACCENT }))
        .inner_margin(egui::Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.label(RichText::new("What should change?").size(10.5).color(*TEXT3));
            ui.add(
                egui::TextEdit::multiline(&mut e.instruction)
                    .hint_text("e.g. make the runes glow icy blue")
                    .desired_rows(2)
                    .desired_width(f32::INFINITY)
                    .frame(egui::Frame::NONE),
            );
        });
    ui.add_space(4.0);
    theme::segmented(ui, &mut e.whole, &[(true, "Whole picture", ""), (false, "Painted area only", "")]);
    ui.add_space(4.0);
    if !e.whole {
        let max = (e.mask.width().max(e.mask.height()) as f32 / 6.0).max(8.0);
        let text = format!("{:.0} px", e.radius * 2.0);
        theme::slider_row(ui, "Brush size", &text, &mut e.radius, 4.0..=max);
        let text = format!("{:.2}", e.strength);
        theme::slider_row(ui, "How much may change", &text, &mut e.strength, 0.3..=1.0)
            .on_hover_text("Low keeps the painted area's colours and shapes; 1 draws it new.");
    } else {
        ui.label(theme::weak(
            "The edit model reads the whole picture and draws it again with the change; the rest stays as close as it can.",
        ));
    }
    let settings = studio.runner.settings();
    let tw = theme::tile_width(ui, 2);
    let e = studio.edit.as_mut().unwrap();
    ui.horizontal(|ui| {
        let r = theme::tile(ui, tw, "Edit model", |ui| {
            ui.label(RichText::new(format!("{} · {} steps", settings.edit.model.label(), settings.edit.qwen_steps)).size(12.5))
        });
        r.on_hover_text("Set in Setup → Defaults (Edits drawn with)");
        theme::tile(ui, tw, if step == Step::Back { "Tries (back: one)" } else { "Tries" }, |ui| {
            if step == Step::Back {
                e.tries = 1;
                ui.label(RichText::new("1").font(theme::medium(15.0)));
            } else {
                theme::stepper(ui, &mut e.tries, 1..=4);
            }
        });
    });
}

fn edit_footer(ui: &mut egui::Ui, studio: &mut Studio) {
    let Some(e) = studio.edit.as_ref() else { return };
    super::footer_note(ui, "Keeps the original · each try becomes a new picture version");
    let a = studio.selected_asset().cloned();
    let ready = !e.instruction.trim().is_empty() && (e.whole || e.painted()) && a.is_some();
    let brush = BrushJob { stroke: PathBuf::new(), instruction: String::new(), whole: e.whole, strength: None, source: None };
    let opts = RunOptions { brush: Some(brush), ..Default::default() };
    let est = super::estimate(studio, e.step, Want::Prop, false, &opts).times(e.tries);
    let label = format!("Edit · {} tr{}", e.tries, if e.tries == 1 { "y" } else { "ies" });
    let r = crate::ui::run_button(ui, &label, est, ready);
    let r = if !e.whole && !e.painted() { r.on_hover_text("Paint over the part to change first (or pick Whole picture).") } else { r };
    if r.clicked() {
        edit_run(studio);
    }
}

fn edit_run(studio: &mut Studio) {
    let Some(e) = studio.edit.as_ref() else { return };
    let lib = studio.runner.library();
    let stroke = lib.dir(&e.asset).join(".work").join("brush-stroke.png");
    let saved = std::fs::create_dir_all(stroke.parent().unwrap()).map_err(anyhow::Error::from).and_then(|_| Ok(e.mask.save(&stroke)?));
    if let Err(err) = saved {
        studio.toast(format!("Couldn't save the stroke: {err:#}"), true);
        return;
    }
    let (asset, step, tries) = (e.asset.clone(), e.step, e.tries);
    let job = BrushJob {
        stroke,
        instruction: e.instruction.trim().to_string(),
        whole: e.whole,
        strength: (!e.whole).then_some(e.strength),
        source: (step == Step::Picture).then(|| e.picture.clone()),
    };
    let base = random_seed() % 1_000_000;
    for k in 0..tries as u64 {
        if !run(studio, &asset, vec![step], RunOptions { brush: Some(job.clone()), seed: Some(base + k), ..Default::default() }) {
            break;
        }
    }
    if let Some(e) = studio.edit.as_mut() {
        e.compare = Compare::After;
    }
}

fn edit_canvas(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context, rect: egui::Rect) {
    let Some(a) = studio.selected_asset().cloned() else { return hint(ui, rect, "Pick a picture on the right.") };
    let Some(mut e) = studio.edit.take() else { return hint(ui, rect, "This asset has no picture to edit yet.") };
    let lib = studio.runner.library();
    // Tries: versions made after the picture the session was opened with (each round of edits adds to them).
    let versions: Vec<PathBuf> = match e.step {
        Step::Picture => a.step(Step::Picture).map(|r| r.versions.iter().map(|v| lib.abs(&a, v)).collect()).unwrap_or_default(),
        _ => a
            .step(Step::Back)
            .map(|r| r.versions.iter().map(|v| artlab_pipeline::back_drawn(&lib.abs(&a, v))).collect())
            .unwrap_or_default(),
    };
    let src_i = versions.iter().position(|p| *p == e.first).or_else(|| versions.iter().position(|p| *p == e.picture));
    let tries: Vec<(usize, PathBuf)> = match src_i {
        Some(i) => versions.iter().enumerate().skip(i + 1).map(|(k, p)| (k, p.clone())).collect(),
        None => vec![],
    };
    let current = a.step(e.step).and_then(|r| r.current);
    // After: the try in use, unless it is the picture being edited (picked to go on from).
    let after = tries.iter().find(|(k, p)| Some(*k) == current && *p != e.picture).map(|(_, p)| p.clone());
    let waiting: Vec<_> = studio
        .tasks
        .values()
        .filter(|t| t.active() && t.asset.as_deref() == Some(a.id.as_str()) && t.step == Some(e.step))
        .cloned()
        .collect();

    let strip_h = 82.0;
    let area = rect.shrink2(vec2(30.0, 16.0));
    // Before · After · Split.
    let top = egui::Rect::from_center_size(egui::pos2(area.center().x, area.min.y + 16.0), vec2(176.0, 32.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(top), |ui| {
        let mut c = e.compare;
        theme::segmented(ui, &mut c, &[(Compare::Before, "Before", ""), (Compare::After, "After", ""), (Compare::Split, "Split", "")]);
        e.compare = c;
    });
    let canvas = egui::Rect::from_min_max(area.min + vec2(48.0, 52.0), area.max - vec2(48.0, strip_h + 16.0));
    let before_tex = thumb(ctx, &mut studio.textures, &e.picture, 1024);
    let after_tex = after.as_deref().and_then(|p| thumb(ctx, &mut studio.textures, p, 1024));
    let compare = if after_tex.is_none() { Compare::Before } else { e.compare };
    let full = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
    let mut img_rect = None;
    if let Some(bt) = &before_tex {
        let size = bt.size_vec2();
        let s = (canvas.width() / size.x).min(canvas.height() / size.y);
        let r = egui::Rect::from_center_size(canvas.center(), size * s);
        img_rect = Some(r);
        ui.painter().rect_filled(r.expand(1.0), 10, *CARD);
        match (compare, &after_tex) {
            (Compare::After, Some(at)) => {
                ui.painter().image(at.id(), r, full, Color32::WHITE);
            }
            (Compare::Split, Some(at)) => {
                let resp = ui.interact(r, ui.id().with("edit-split"), Sense::click_and_drag());
                let mid = theme::split_x(&resp, r, r, &mut studio.split);
                ui.painter().with_clip_rect(egui::Rect::from_min_max(r.min, egui::pos2(mid, r.max.y))).image(
                    bt.id(),
                    r,
                    full,
                    Color32::WHITE,
                );
                ui.painter().with_clip_rect(egui::Rect::from_min_max(egui::pos2(mid, r.min.y), r.max)).image(
                    at.id(),
                    r,
                    full,
                    Color32::WHITE,
                );
                theme::split_line(ui.painter(), r, r, mid);
            }
            _ => {
                ui.painter().image(bt.id(), r, full, Color32::WHITE);
            }
        }
    }
    // Painting on the picture (Before, painted area).
    let paint = compare == Compare::Before && !e.whole;
    if let Some(r) = img_rect {
        let overlay = e.overlay(ctx);
        if compare == Compare::Before
            && !e.whole
            && let Some(o) = overlay
        {
            ui.painter().image(o.id(), r, full, Color32::WHITE);
        }
        let resp = ui.interact(r, ui.id().with("edit-canvas"), if paint { Sense::drag() } else { Sense::hover() });
        if paint {
            let (pw, ph) = (e.mask.width() as f32, e.mask.height() as f32);
            if resp.drag_started() {
                e.begin_stroke();
            }
            if let Some(pos) = resp.interact_pointer_pos().filter(|_| resp.dragged() || resp.drag_started()) {
                let to_px = |p: egui::Pos2| egui::pos2((p.x - r.min.x) / r.width() * pw, (p.y - r.min.y) / r.height() * ph);
                let here = to_px(pos);
                if e.last != Some(here) {
                    e.stamp(e.last.unwrap_or(here), here);
                    e.last = Some(here);
                }
            } else {
                e.last = None;
            }
            if let Some(p) = resp.hover_pos() {
                let rad = e.radius / pw * r.width();
                ui.painter().circle_stroke(p, rad, Stroke::new(1.5, theme::OVER));
                ui.ctx().set_cursor_icon(egui::CursorIcon::None);
            }
        }
        // The tool palette at the picture's left.
        let pal = egui::Rect::from_min_size(egui::pos2(r.min.x - 56.0, r.min.y + 100.0_f32.min(r.height() * 0.2)), vec2(44.0, 196.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(pal), |ui| {
            theme::float().inner_margin(egui::Margin::same(6)).corner_radius(22).show(ui, |ui| {
                ui.vertical(|ui| {
                    if theme::icon_button(ui, icon::PAINT_BRUSH, !e.eraser && !e.whole, "Brush: paint the part to change").clicked() {
                        (e.eraser, e.whole, e.compare) = (false, false, Compare::Before);
                    }
                    if theme::icon_button(ui, icon::ERASER, e.eraser && !e.whole, "Eraser").clicked() {
                        (e.eraser, e.whole, e.compare) = (true, false, Compare::Before);
                    }
                    if theme::icon_button(ui, icon::ARROW_COUNTER_CLOCKWISE, false, "Undo the last stroke").clicked() {
                        e.undo();
                    }
                    if theme::icon_button(ui, icon::TRASH, false, "Clear the painted area").clicked() {
                        e.clear();
                    }
                });
            });
        });
    }
    // A try on show (After, Split): one press and it is the picture edited next, as picking it in the strip.
    let mut go_on = None;
    if compare != Compare::Before
        && let Some(p) = &after
    {
        let text = "Edit this version";
        let w = ui.painter().layout_no_wrap(format!("{}  {text}", icon::PENCIL_SIMPLE), theme::medium(12.5), *TEXT).size().x + 24.0;
        let r = egui::Rect::from_min_size(egui::pos2(area.max.x - w, area.min.y + 2.0), vec2(w, 28.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(r), |ui| {
            if theme::accent_button(ui, icon::PENCIL_SIMPLE, text, true)
                .on_hover_text("Edit this try next: it becomes the picture painted on; the instruction stays")
                .clicked()
            {
                go_on = Some(p.clone());
            }
        });
    }
    if let Some(p) = &go_on {
        e.move_to(p);
    }
    // Tries: pick one to keep.
    let strip = egui::Rect::from_min_max(egui::pos2(canvas.min.x, area.max.y - strip_h), egui::pos2(canvas.max.x, area.max.y));
    ui.painter().rect_filled(strip, 12, *theme::PANEL);
    ui.painter().rect_stroke(strip, 12, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
    let mut pick = None;
    let mut more = false;
    let mut make = false;
    ui.scope_builder(
        egui::UiBuilder::new().max_rect(strip.shrink2(vec2(14.0, 10.0))).layout(egui::Layout::left_to_right(egui::Align::Center)),
        |ui| {
            ui.vertical(|ui| {
                ui.label(RichText::new("Tries").font(theme::medium(13.0)));
                ui.label(theme::weak(if tries.is_empty() && waiting.is_empty() { "none yet" } else { "pick one to keep and edit on" }));
            });
            ui.add_space(16.0);
            let side = strip.height() - 22.0;
            for (k, p) in &tries {
                let (tr, resp) = ui.allocate_exact_size(vec2(side, side), Sense::click());
                ui.painter().rect_filled(tr, 8, *CARD);
                if let Some(t) = thumb(ctx, &mut studio.textures, p, 160) {
                    picture_in(ui, &t, tr.shrink(2.0), false);
                }
                if *p == e.picture {
                    ui.painter().rect_stroke(tr, 8, Stroke::new(2.0, *ACCENT), egui::StrokeKind::Inside);
                } else if current == Some(*k) {
                    ui.painter().rect_stroke(tr, 8, Stroke::new(2.0, *TEXT), egui::StrokeKind::Inside);
                }
                let num = a.step(e.step).map_or(k + 1, |r| r.number(*k));
                let hint = if *p == e.picture {
                    format!("v{num}: in use, and the picture edited next")
                } else {
                    format!("v{num}: click to use it and edit it next")
                };
                if resp.on_hover_text(hint).clicked() {
                    pick = Some((*k, p.clone()));
                }
            }
            for t in &waiting {
                let (tr, _) = ui.allocate_exact_size(vec2(side, side), Sense::hover());
                ui.painter().rect_filled(tr, 8, *CARD);
                let f = t.progress.as_ref().and_then(|p| p.fraction).unwrap_or(0.0);
                ui.painter().text(
                    tr.center(),
                    Align2::CENTER_CENTER,
                    format!("{:.0}%", f * 100.0),
                    egui::FontId::proportional(12.0),
                    *TEXT2,
                );
            }
            let (tr, resp) = ui.allocate_exact_size(vec2(side, side), Sense::click());
            ui.painter().add(egui::Shape::dashed_line(
                &[tr.left_top(), tr.right_top(), tr.right_bottom(), tr.left_bottom(), tr.left_top()],
                Stroke::new(1.0, *LINE),
                4.0,
                3.0,
            ));
            ui.painter().text(tr.center(), Align2::CENTER_CENTER, icon::PLUS, egui::FontId::proportional(16.0), *TEXT3);
            if resp.on_hover_text("One more try").clicked() {
                more = true;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if e.step == Step::Picture && theme::light_button(ui, icon::CUBE, "Make 3D", true).on_hover_text(make3d_hint(&a)).clicked()
                {
                    make = true;
                }
            });
        },
    );
    let edit_step = e.step;
    studio.edit = Some(e);
    // A picked try is used (Make 3D and the next steps take it) and becomes the picture edited next.
    if let Some((k, p)) = pick {
        use_version(studio, &a, edit_step, k);
        if let Some(e) = studio.edit.as_mut() {
            e.move_to(&p);
        }
    }
    if more {
        let ready = studio.edit.as_ref().is_some_and(|e| !e.instruction.trim().is_empty() && (e.whole || e.painted()));
        if ready {
            let t = studio.edit.as_ref().map_or(1, |e| e.tries);
            if let Some(e) = studio.edit.as_mut() {
                e.tries = 1;
            }
            edit_run(studio);
            if let Some(e) = studio.edit.as_mut() {
                e.tries = t;
            }
        } else {
            studio.toast("Say what should change (and paint the part, unless it's the whole picture) first.", true);
        }
    }
    if make && let Some(a) = studio.selected_asset().cloned() {
        let cur = a.step(Step::Picture).and_then(|r| r.current).unwrap_or(0);
        if let Some(p) = a.current(Step::Picture).map(|r| lib.abs(&a, r)) {
            make_3d(studio, viewer, &a, cur, &p);
        }
    }
}

// ------------------------------------------------------------------------------------- upscale

fn upscale_form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let Some(a) = studio.selected_asset().cloned() else {
        super::needs_asset(ui, "Pick a picture on the right.");
        return;
    };
    let lib = studio.runner.library();
    let pic = a.current(Step::Picture).map(|r| lib.abs(&a, r));
    theme::card().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            if let Some(t) = pic.as_deref().and_then(|p| thumb(ctx, &mut studio.textures, p, 128)) {
                ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(40.0, 40.0)).corner_radius(6));
            }
            ui.vertical(|ui| {
                ui.label(RichText::new(truncate(&a.name, 26)).font(theme::medium(13.5)));
                let v = a.step(Step::Picture).and_then(|r| r.current_number()).map(|c| format!("Picture v{c}"));
                ui.label(theme::weak(v.unwrap_or_else(|| "No picture yet".into())));
            });
        });
    });
    ui.add_space(6.0);
    theme::segmented(ui, &mut studio.upscale, &[(2, "2×", ""), (4, "4×", "")]);
    if let Some((w, h)) = pic.as_deref().and_then(|p| artlab_geo::picture::dimensions(p).ok()) {
        let f = studio.upscale;
        ui.label(theme::dim(format!("{w} × {h}  {}  {} × {}", icon::ARROW_RIGHT, w * f, h * f)));
        if w.max(h) * f > 8192 {
            ui.label(RichText::new("Over 8192 pixels: pick 2× or a smaller picture.").size(12.0).color(*theme::WARN));
        }
    }
    ui.add_space(4.0);
    ui.label(theme::dim(
        "Real-ESRGAN x4plus enlarges the picture and sharpens what it can; 2× is its 4× result halved. A transparent \
         background stays transparent. Use another version (the star on Generate) to enlarge that one.",
    ));
    if !studio.ready(artlab_engines::catalog::REALESRGAN.id) {
        ui.label(RichText::new(format!("{}  Needs the Real-ESRGAN upscaler (Setup).", icon::WARNING)).size(12.0).color(*theme::WARN));
    }
    super::task_card(ui, studio, &a.id, Step::Picture);
    super::failure(ui, &a, Step::Picture);
}

fn upscale_footer(ui: &mut egui::Ui, studio: &mut Studio) {
    let a = studio.selected_asset().cloned();
    super::footer_note(ui, &format!("Keeps the original · {}", crate::ui::makes(a.as_ref(), Step::Picture, "Picture")));
    let lib = studio.runner.library();
    let f = studio.upscale;
    let size =
        a.as_ref().and_then(|a| a.current(Step::Picture).map(|r| lib.abs(a, r))).and_then(|p| artlab_geo::picture::dimensions(p).ok());
    let fits = size.is_some_and(|(w, h)| w.max(h) * f <= 8192);
    let opts = RunOptions { upscale: Some(f), ..Default::default() };
    let est = studio.runner.estimate_step(Step::Picture, Subject { picture: size, ..Subject::new(Want::Picture, false) }, &opts);
    let can =
        fits && studio.ready(artlab_engines::catalog::REALESRGAN.id) && a.as_ref().is_some_and(|a| studio.active_task(&a.id).is_none());
    if crate::ui::run_button(ui, &format!("Upscale {f}×"), est, can).clicked()
        && let Some(a) = a
    {
        run(studio, &a.id, vec![Step::Picture], opts);
    }
}

/// The picture in use, at its own size, and the one it was enlarged from when it was.
fn upscale_canvas(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, rect: egui::Rect) {
    let Some(a) = studio.selected_asset().cloned() else { return hint(ui, rect, "Pick a picture on the right.") };
    let lib = studio.runner.library();
    let Some(cur) = a.current(Step::Picture).map(|r| lib.abs(&a, r)) else { return hint(ui, rect, "No picture yet") };
    let rec = artlab_core::provenance::Record::read(&cur);
    let from = rec
        .as_ref()
        .filter(|r| r.settings["mode"] == "upscale")
        .and_then(|r| r.inputs.first().map(|i| i.path.clone()))
        .filter(|p| p.is_file());
    let mut panes = vec![];
    if let Some(f) = &from {
        panes.push(("Before", f.clone()));
    }
    panes.push((if from.is_some() { "Enlarged" } else { "Picture" }, cur.clone()));
    let area = rect.shrink(30.0);
    let n = panes.len() as f32;
    let w = (area.width() - 20.0 * (n - 1.0)) / n;
    for (k, (title, p)) in panes.iter().enumerate() {
        let r = egui::Rect::from_min_size(area.min + vec2(k as f32 * (w + 20.0), 0.0), vec2(w, area.height()));
        let size = artlab_geo::picture::dimensions(p).map(|(w, h)| format!("  ·  {w} × {h}")).unwrap_or_default();
        ui.painter().text(r.min, Align2::LEFT_TOP, format!("{title}{size}"), theme::medium(13.5), *TEXT2);
        let body = egui::Rect::from_min_max(r.min + vec2(0.0, 26.0), r.max);
        ui.painter().rect_filled(body, 12, *theme::PANEL);
        if let Some(t) = thumb(ctx, &mut studio.textures, p, 1024) {
            picture_in(ui, &t, body.shrink(12.0), true);
        }
    }
    if let Some((_, t)) = studio.step_task(&a.id, Step::Picture) {
        let p = t.progress.as_ref().map(|p| p.phase.clone()).unwrap_or_else(|| "Waiting for the GPU".into());
        ui.painter().text(rect.center_bottom() - vec2(0.0, 14.0), Align2::CENTER_BOTTOM, p, egui::FontId::proportional(12.5), *ACCENT);
    }
}

// ------------------------------------------------------------------------------------- cut out

fn cutout_form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let Some(a) = studio.selected_asset().cloned() else {
        super::needs_asset(ui, "Pick a picture on the right.");
        return;
    };
    let lib = studio.runner.library();
    let pic = a.current(Step::Picture).map(|r| lib.abs(&a, r));
    theme::card().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            if let Some(t) = pic.as_deref().and_then(|p| thumb(ctx, &mut studio.textures, p, 128)) {
                ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(40.0, 40.0)).corner_radius(6));
            }
            ui.vertical(|ui| {
                ui.label(RichText::new(truncate(&a.name, 26)).font(theme::medium(13.5)));
                let v = a
                    .step(Step::Picture)
                    .and_then(|r| r.current_number())
                    .map(|c| format!("Picture v{c}"))
                    .unwrap_or_else(|| "No picture yet".into());
                ui.label(theme::weak(v));
            });
        });
    });
    ui.add_space(6.0);
    ui.label(theme::dim(
        "Removes the background around the subject (BEN3). A picture that already has a transparent background is kept as it is.",
    ));
    super::task_card(ui, studio, &a.id, Step::Cutout);
    super::failure(ui, &a, Step::Cutout);
    ui.add_space(8.0);
    let can = a.current(Step::Picture).is_some() && studio.active_task(&a.id).is_none();
    if theme::button(ui, icon::IMAGE, "Keep the whole picture", can)
        .on_hover_text(
            "Skip the background removal: the whole picture, background included, is what the 3D model is built from. \
             For a scene or a diorama, or when the cut-out loses parts of the subject.",
        )
        .clicked()
    {
        run(studio, &a.id, vec![Step::Cutout], RunOptions { whole_picture: true, ..Default::default() });
    }
}

fn cutout_footer(ui: &mut egui::Ui, studio: &mut Studio) {
    let a = studio.selected_asset().cloned();
    super::footer_note(ui, &crate::ui::makes(a.as_ref(), Step::Cutout, "Cut-out"));
    let can = a.as_ref().is_some_and(|a| a.current(Step::Picture).is_some() && studio.active_task(&a.id).is_none());
    let est = super::estimate(studio, Step::Cutout, Want::Prop, false, &RunOptions::default());
    if crate::ui::run_button(ui, "Cut out", est, can).clicked()
        && let Some(a) = a
    {
        run(studio, &a.id, vec![Step::Cutout], RunOptions::default());
    }
}

fn cutout_canvas(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, rect: egui::Rect) {
    let Some(a) = studio.selected_asset().cloned() else { return hint(ui, rect, "Pick a picture on the right.") };
    let lib = studio.runner.library();
    let area = rect.shrink(30.0);
    let half = (area.width() - 20.0) / 2.0;
    for (k, (step, title)) in [(Step::Picture, "Picture"), (Step::Cutout, "Cut-out")].into_iter().enumerate() {
        let r = egui::Rect::from_min_size(area.min + vec2(k as f32 * (half + 20.0), 0.0), vec2(half, area.height()));
        ui.painter().text(r.min, Align2::LEFT_TOP, title, theme::medium(13.5), *TEXT2);
        let body = egui::Rect::from_min_max(r.min + vec2(0.0, 26.0), r.max);
        ui.painter().rect_filled(body, 12, *theme::PANEL);
        match a.current(step).map(|rel| lib.abs(&a, rel)).and_then(|p| thumb(ctx, &mut studio.textures, &p, 1024)) {
            Some(t) => {
                picture_in(ui, &t, body.shrink(12.0), step == Step::Cutout);
            }
            None => hint(ui, body, if step == Step::Cutout { "Not cut out yet" } else { "No picture yet" }),
        }
    }
}

pub fn canvas(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context, rect: egui::Rect) {
    match studio.image_tab {
        ImageTab::Generate => generate_canvas(ui, studio, viewer, ctx, rect),
        ImageTab::Edit => edit_canvas(ui, studio, viewer, ctx, rect),
        ImageTab::Upscale => upscale_canvas(ui, studio, ctx, rect),
        ImageTab::Cutout => cutout_canvas(ui, studio, ctx, rect),
    }
}

/// Image · edit on the back picture (from Views).
pub(crate) fn edit_back(studio: &mut Studio, a: &Asset, back_drawn: &Path) {
    start_edit(studio, a, Step::Back, back_drawn);
}
