//! Create (docs/studio-ui.md): one description or picture → what you want → a quality preset →
//! "go as far as". The middle shows the selected asset's run: every step with its time and the
//! pictures made so far.

use artlab_core::plan::{self, Have, Step, Want};
use artlab_core::recipes;
use artlab_engines::catalog::PIXAL3D_MV;
use artlab_pipeline::RunOptions;
use artlab_pipeline::timings::Estimate;
use bevy_egui::egui;
use egui::{RichText, vec2};

use crate::state::{FilePurpose, Quality, Studio, TaskState, Workspace};
use crate::theme::{self, ACCENT, OK, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::ui::{about, duration, pick_file, select, thumb};
use crate::viewer::ViewerState;

fn steps_for(studio: &Studio) -> Vec<Step> {
    let f = &studio.create;
    let (four, _) = f.quality.bundle();
    let four = four && studio.ready(PIXAL3D_MV.id) && !f.whole_picture;
    plan::plan_with(f.have, f.want, four && f.want != Want::Picture)
}

/// The options the Create form's run has at quality `q`.
fn options(studio: &Studio, q: Quality) -> RunOptions {
    let f = &studio.create;
    // Draft has to be quick: VecShape's own shape, without the fine detail and the paint (~30 min of a one-picture build).
    let off = (q == Quality::Draft).then_some(false);
    RunOptions {
        res: Some(q.bundle().1),
        d3v3_detail: off,
        d3v3_paint: off,
        picture_model: Some(studio.picture_model),
        whole_picture: f.whole_picture && f.want != Want::Picture,
        ..Default::default()
    }
}

/// How long `steps` take together at quality `q`.
fn total(studio: &Studio, steps: &[Step], q: Quality) -> Estimate {
    let opts = options(studio, q);
    let views = steps.contains(&Step::Back);
    steps.iter().map(|s| super::estimate(studio, *s, studio.create.want, views, &opts)).sum()
}

pub fn panel(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context) {
    theme::workspace_panel(
        ui,
        studio,
        icon::LIGHTNING,
        "Create everything at once",
        "One description or picture in, the whole asset out. Every step can be tuned later in its own workspace.",
        |ui, studio| {
            let f = &mut studio.create;
            theme::segmented(
                ui,
                &mut f.have,
                &[
                    (Have::Idea, &format!("{}  Describe it", icon::PENCIL_SIMPLE), ""),
                    (Have::Picture, &format!("{}  From a picture", icon::IMAGE), ""),
                ],
            );
            ui.add_space(4.0);
            match f.have {
                Have::Idea => {
                    theme::text_box(
                        ui,
                        &mut f.description,
                        "e.g. a friendly young knight in polished steel armour with a blue tunic, soft 3D render style",
                        3,
                    );
                    ui.horizontal(|ui| {
                        let f = &mut studio.create;
                        if theme::tag(ui, &format!("{}  Proven wording", icon::MAGIC_WAND), f.use_recipe)
                            .on_hover_text("Add the proven wording for this goal (pose, background, light)")
                            .clicked()
                        {
                            f.use_recipe = !f.use_recipe;
                        }
                        let m = studio.picture_model;
                        if theme::tag(ui, m.label(), false).on_hover_text(crate::ui::PICTURE_MODEL_HELP).clicked() {
                            studio.picture_model = match m {
                                artlab_core::settings::ImageModel::QwenImage21 => artlab_core::settings::ImageModel::Flux2Klein,
                                artlab_core::settings::ImageModel::Flux2Klein => artlab_core::settings::ImageModel::QwenImage21,
                            };
                        }
                    });
                    let f = &studio.create;
                    for (word, msg) in recipes::trouble_for(&f.description, f.want.goal()) {
                        ui.label(RichText::new(format!("“{word}”: {msg}")).size(11.5).color(*WARN));
                    }
                }
                Have::Picture => {
                    let pic = f.picture.clone();
                    theme::card().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            if let Some(p) = &pic
                                && let Some(t) = thumb(ctx, &mut studio.textures, p, 128)
                            {
                                let r = ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(56.0, 56.0)));
                                crate::ui::peek(r, ctx, &mut studio.textures, p, "", egui::RectAlign::RIGHT_START);
                            }
                            ui.vertical(|ui| {
                                match &pic {
                                    Some(p) => ui.label(
                                        RichText::new(p.file_name().unwrap_or_default().to_string_lossy()).font(theme::medium(13.0)),
                                    ),
                                    None => ui.label(theme::dim("No picture chosen")),
                                };
                                if theme::button(ui, icon::FOLDER_OPEN, "Choose picture…", studio.file_pick.is_none()).clicked() {
                                    pick_file(studio, FilePurpose::CreatePicture);
                                }
                            });
                        });
                    });
                    ui.label(theme::weak(
                        "A picture with a transparent background is used as it is; otherwise the background is removed first.",
                    ));
                }
            }

            theme::section(ui, "What do you want?");
            let have = studio.create.have;
            let w = (ui.available_width() - 8.0) / 2.0;
            let choices = [
                (Want::Prop, icon::CUBE, "Prop", "One object"),
                (Want::Props, icon::SQUARES_FOUR, "Prop sheet", "Many props, split"),
                (Want::Character, icon::PERSON_SIMPLE_RUN, "Character", "Rigged, with moves"),
                (Want::Picture, icon::IMAGE, "Picture only", "No 3D"),
            ];
            for row in choices.chunks(2) {
                ui.horizontal(|ui| {
                    for (want, glyph, title, sub) in row {
                        let why = plan::not_allowed(have, *want);
                        let on = studio.create.want == *want;
                        let r = theme::option_card(ui, vec2(w, 50.0), on, why.is_none(), glyph, title, sub);
                        let r = match why {
                            Some(why) => r.on_hover_text(why),
                            None => r.on_hover_text(want.hint()),
                        };
                        if r.clicked() {
                            studio.create.want = *want;
                            studio.create.stop_after = None;
                        }
                    }
                });
            }
            if plan::not_allowed(studio.create.have, studio.create.want).is_some() {
                studio.create.want = Want::Prop;
            }

            let want = studio.create.want;
            if want != Want::Picture {
                theme::section(ui, "Quality");
                let mv = studio.ready(PIXAL3D_MV.id);
                let est = |q: Quality, studio: &Studio| {
                    let f = &studio.create;
                    let steps = plan::plan_with(f.have, f.want, q.bundle().0 && mv && !f.whole_picture);
                    about(total(studio, &steps, q).seconds)
                };
                let (d, b, x) = (est(Quality::Draft, studio), est(Quality::Balanced, studio), est(Quality::Best, studio));
                let mut q = studio.create.quality;
                theme::segmented_enabled(
                    ui,
                    &mut q,
                    &[(Quality::Draft, "Draft", &d), (Quality::Balanced, "Balanced", &b), (Quality::Best, "Best", &x)],
                    &|q| {
                        (q != Quality::Draft && !mv && want != Want::Props)
                            .then_some("Four views need the multi-view weights (Setup); without them the model is built from one picture")
                    },
                );
                studio.create.quality = q;
                let (four, res) = q.bundle();
                let mut parts = vec![];
                if want != Want::Props {
                    parts.push(if four && mv { "4 views".to_string() } else { "1 picture".to_string() });
                }
                if q == Quality::Draft && studio.runner.builds_with_vecshape(want, false, &options(studio, q)) {
                    parts.push("VecShape's shape, no paint (grey; Model › retexture paints it)".into());
                } else {
                    parts.push(format!("3D detail {res}"));
                }
                let gr = studio.runner.settings().game_ready;
                match want {
                    Want::Character => {
                        parts.push(format!("game-ready {}k tris", gr.character_triangles / 1000));
                        parts.push(format!("rig + {}", artlab_core::moves::DEFAULT_MOVES.join(", ")));
                    }
                    Want::Props => parts.push("split · game-ready per prop".into()),
                    _ => parts.push(format!("game-ready {}k tris · LODs", gr.prop_triangles / 1000)),
                }
                let label = match q {
                    Quality::Draft => "Draft",
                    Quality::Balanced => "Balanced",
                    Quality::Best => "Best",
                };
                ui.label(theme::weak(format!("{label} = {}", parts.join(" · "))));
            }

            let steps = steps_for(studio);
            if steps.len() > 1 {
                ui.add_space(6.0);
                let f = &mut studio.create;
                let last = f.stop_after.filter(|s| steps.contains(s)).unwrap_or(*steps.last().unwrap());
                let n = steps.iter().position(|s| *s == last).map_or(steps.len(), |i| i + 1);
                theme::card().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new("Go as far as").size(10.5).color(*TEXT3));
                    egui::ComboBox::from_id_salt("stop_after")
                        .width(ui.available_width())
                        .selected_text(
                            RichText::new(format!(
                                "{}  ({})",
                                last.label(),
                                if n == steps.len() { format!("all {n} steps") } else { format!("{n} of {} steps", steps.len()) }
                            ))
                            .size(14.0),
                        )
                        .show_ui(ui, |ui| {
                            for s in &steps {
                                ui.selectable_value(&mut f.stop_after, Some(*s), s.label());
                            }
                        });
                });
            }

            if steps.contains(&Step::Cutout) {
                ui.add_space(6.0);
                ui.checkbox(&mut studio.create.whole_picture, "Keep the whole picture (no cut-out)").on_hover_text(
                    "Skip the background removal and build the whole picture, background included: for a scene, a room or a \
                     diorama, or when the cut-out loses parts of the subject. It is built from this one view.",
                );
            }

            if studio.create.have == Have::Idea && theme::fold(ui, "create-adv", "Advanced", false) {
                let f = &mut studio.create;
                ui.horizontal(|ui| {
                    ui.checkbox(&mut f.fixed_seed, "Fixed seed");
                    ui.add_enabled(f.fixed_seed, egui::DragValue::new(&mut f.seed).range(0..=u32::MAX as u64));
                });
            }
            if !studio.all_ready() {
                ui.add_space(6.0);
                ui.label(
                    RichText::new(format!("{}  Some models aren't downloaded yet. Open Setup to pick them.", icon::WARNING))
                        .size(12.0)
                        .color(*WARN),
                );
            }
        },
        |ui, studio| {
            let steps = plan::stop_after(&steps_for(studio), studio.create.stop_after);
            super::footer_note(
                ui,
                &format!("Runs {} step{} on the GPU queue · tune any step later", steps.len(), if steps.len() == 1 { "" } else { "s" }),
            );
            let f = &studio.create;
            let ready = match f.have {
                Have::Idea => !f.description.trim().is_empty(),
                Have::Picture => f.picture.is_some(),
            };
            let est = total(studio, &steps, studio.create.quality);
            if crate::ui::run_button(ui, "Make it", est, ready).clicked() {
                make(studio, viewer);
            }
        },
    );
}

fn make(studio: &mut Studio, viewer: &mut ViewerState) {
    let f = &studio.create;
    let (four, _) = f.quality.bundle();
    // A whole picture (a scene) has no outline to draw a back and sides from: it is built from the one view.
    let four = four && studio.ready(PIXAL3D_MV.id) && f.want != Want::Picture && !f.whole_picture;
    let seed = f.fixed_seed.then_some(f.seed);
    let result = studio.runner.create(
        f.have,
        f.want,
        &f.description,
        f.use_recipe.then_some(if f.want == Want::Picture { studio.gen_form.recipe_for } else { f.want }),
        f.picture.as_deref(),
        f.stop_after,
        seed,
        four,
        options(studio, f.quality),
    );
    match result {
        Ok((asset, _)) => {
            // The workspaces start from what was just made: Image · Generate gets the description.
            let f = &studio.create;
            if f.have == Have::Idea {
                let g = &mut studio.gen_form;
                g.prompt = f.description.trim().to_string();
                g.synced = Some(g.prompt.clone());
                g.use_recipe = f.use_recipe;
                if f.want != Want::Picture {
                    g.recipe_for = f.want;
                }
            }
            studio.refresh_assets();
            select(studio, viewer, &asset);
            studio.create.description.clear();
            studio.create.picture = None;
        }
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}

/// The selected asset's run: each step with its state and time, and the pictures made so far.
pub fn canvas(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context, rect: egui::Rect) {
    let Some(a) = studio.selected_asset().cloned() else {
        empty(ui, studio, ctx, rect);
        return;
    };
    let lib = studio.runner.library();
    let active = studio.active_task(&a.id).map(|(id, t)| (id, t.clone()));
    let mut steps: Vec<Step> = a.plan.clone();
    for s in Step::ALL {
        if !steps.contains(&s) && a.current(s).is_some() {
            steps.push(s);
        }
    }
    steps.sort();
    let width = 460.0_f32.min(rect.width() - 40.0);
    let area = egui::Rect::from_min_size(egui::pos2(rect.center().x - width / 2.0, rect.min.y + 60.0), vec2(width, rect.height() - 80.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(area), |ui| {
        egui::Frame::new()
            .fill(*theme::PANEL)
            .stroke(egui::Stroke::new(1.0, *theme::LINE))
            .corner_radius(14)
            .inner_margin(egui::Margin::same(18))
            .show(ui, |ui| {
                ui.set_width(width - 36.0);
                ui.horizontal(|ui| {
                    let title = if active.is_some() { format!("Making  “{}”", a.name) } else { format!("“{}”", a.name) };
                    ui.label(theme::bold(title, 15.5));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if let Some((id, _)) = &active
                            && ui.add(egui::Button::new(RichText::new("Cancel").size(12.5).color(*TEXT3)).frame(false)).clicked()
                        {
                            studio.runner.cancel(*id);
                        }
                    });
                });
                ui.label(theme::weak(format!("{} · {}", a.want.label(), a.created.format("%Y-%m-%d %H:%M"))));
                ui.add_space(8.0);
                let running_step = active
                    .as_ref()
                    .and_then(|(_, t)| t.step)
                    .filter(|_| active.as_ref().is_some_and(|(_, t)| t.state == TaskState::Running));
                for s in &steps {
                    let rec = a.step(*s);
                    let done = a.current(*s).is_some();
                    let running = running_step == Some(*s);
                    let queued = !running
                        && rec.is_some_and(|r| matches!(r.state, artlab_core::StepState::Queued | artlab_core::StepState::Running));
                    let failed = rec.and_then(|r| if let artlab_core::StepState::Failed(m) = &r.state { Some(m.clone()) } else { None });
                    let detail = step_detail(studio, &a, *s);
                    let time = match (done && !running, rec.and_then(|r| r.seconds)) {
                        (true, Some(secs)) => duration(secs),
                        (true, None) => "done".to_string(),
                        _ => {
                            let views = a.current(Step::Back).is_some() || a.plan.contains(&Step::Back);
                            let opts = RunOptions { res: Some(studio.model_res), ..Default::default() };
                            about(super::estimate(studio, *s, a.want, views, &opts).seconds)
                        }
                    };
                    if running {
                        let p = active.as_ref().and_then(|(_, t)| t.progress.clone());
                        egui::Frame::new().fill(*theme::CARD).corner_radius(8).inner_margin(egui::Margin::symmetric(10, 8)).show(
                            ui,
                            |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.add(egui::Spinner::new().size(14.0).color(*ACCENT));
                                    ui.label(RichText::new(s.label()).font(theme::medium(13.5)).color(*TEXT));
                                    ui.label(
                                        RichText::new(p.as_ref().map(|p| p.phase.clone()).unwrap_or(detail.clone()))
                                            .size(12.5)
                                            .color(*TEXT2),
                                    );
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if let Some(f) = p.as_ref().and_then(|p| p.fraction) {
                                            ui.label(RichText::new(format!("{:.0}%", f * 100.0)).font(theme::medium(12.5)).color(*ACCENT));
                                        }
                                    });
                                });
                                let f = p.as_ref().and_then(|p| p.fraction).unwrap_or(0.0);
                                theme::progress_line(ui, ui.available_width(), f);
                            },
                        );
                        continue;
                    }
                    ui.horizontal(|ui| {
                        let (glyph, colour) = match (&failed, done, queued) {
                            (Some(_), _, _) => (icon::X_CIRCLE, *theme::BAD),
                            (None, true, _) => (icon::CHECK_CIRCLE, *OK),
                            (None, false, true) => (icon::CLOCK, *TEXT3),
                            _ => (icon::CIRCLE, *TEXT3),
                        };
                        ui.label(RichText::new(glyph).size(15.0).color(colour));
                        ui.label(RichText::new(s.label()).size(13.5).color(if done { *TEXT } else { *TEXT2 }));
                        ui.label(RichText::new(crate::ui::truncate(&detail, 44)).size(12.5).color(*TEXT3)).on_hover_text(detail.clone());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(RichText::new(time).size(12.0).color(*TEXT3));
                        });
                    });
                    if let Some(m) = failed {
                        ui.label(RichText::new(m).size(11.5).color(*theme::BAD));
                    }
                    ui.add_space(2.0);
                }
                // The pictures made so far.
                let mut pics = vec![];
                for s in [Step::Picture, Step::Cutout] {
                    if let Some(r) = a.current(s) {
                        pics.push(lib.abs(&a, r));
                    }
                }
                if let Some(back) = a.current(Step::Back).map(|r| lib.abs(&a, r)) {
                    pics.push(artlab_pipeline::side_view(&back, artlab_pipeline::Side::Left));
                    pics.push(back.clone());
                    pics.push(artlab_pipeline::side_view(&back, artlab_pipeline::Side::Right));
                }
                pics.retain(|p| p.is_file());
                if !pics.is_empty() {
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        let side = ((ui.available_width() - 5.0 * 8.0) / 6.0).min(68.0);
                        for p in pics.iter().take(6) {
                            let (r, _) = ui.allocate_exact_size(vec2(side, side), egui::Sense::hover());
                            ui.painter().rect_filled(r, 8, *theme::CARD);
                            if let Some(t) = thumb(ctx, &mut studio.textures, p, 160) {
                                crate::ui::picture_in(ui, &t, r.shrink(3.0), false);
                            }
                        }
                    });
                }
                // Continue the plan: every planned step after the last one that has a file.
                let last_done = a.plan.iter().rposition(|s| a.current(*s).is_some());
                let remaining: Vec<Step> = a.plan.iter().skip(last_done.map(|i| i + 1).unwrap_or(0)).copied().collect();
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if active.is_none() && !remaining.is_empty() && last_done.is_some() {
                        let text = format!("Continue: {}", remaining.iter().map(|s| s.label()).collect::<Vec<_>>().join(" › "));
                        if theme::accent_button(ui, icon::PLAY, &text, true).clicked() {
                            crate::ui::run(
                                studio,
                                &a.id,
                                remaining.clone(),
                                RunOptions { res: Some(studio.model_res), ..Default::default() },
                            );
                        }
                        // A cut-out that failed or cut badly (a scene) needn't stop the plan.
                        if remaining.first() == Some(&Step::Cutout)
                            && theme::button(ui, icon::IMAGE, "Continue with the whole picture", true)
                                .on_hover_text("Skip the background removal: build the whole picture, background included.")
                                .clicked()
                        {
                            let opts = RunOptions { res: Some(studio.model_res), whole_picture: true, ..Default::default() };
                            crate::ui::run(studio, &a.id, remaining, opts);
                        }
                    }
                    if a.latest_done().is_some_and(|d| d.is_model()) && theme::button(ui, icon::CUBE, "Open in the viewer", true).clicked()
                    {
                        studio.workspace = Workspace::Model;
                        let shown = studio.shown_model(&a);
                        viewer.show(shown);
                    }
                });
            });
        ui.add_space(14.0);
        ui.vertical_centered(|ui| {
            ui.label(theme::weak("Want more control? Open any step in its workspace on the left: Image, Views, Model …"));
        });
    });
}

/// A few words about what a step made or will make.
fn step_detail(studio: &mut Studio, a: &artlab_core::Asset, s: Step) -> String {
    let lib = studio.runner.library();
    let file = a.current(s).map(|r| lib.abs(a, r));
    match s {
        Step::Picture => studio.picture_model.label().to_string(),
        Step::Back => "front · left · back · right".into(),
        Step::Model => match file.as_deref().and_then(|f| studio.model_detail(f)) {
            Some(d) => format!("Pixal3D · {}", d.used.unwrap_or(d.asked)),
            None => format!("Pixal3D · {}", studio.model_res),
        },
        Step::GameReady => match file.as_deref().and_then(|f| studio.game_report(f)) {
            Some(r) => format!("{} triangles · {} LODs", crate::ui::count(r.lods.first().map_or(0, |l| l.triangles)), r.lods.len()),
            None => String::new(),
        },
        Step::Rig => file.as_deref().and_then(|f| studio.rig_report(f)).map(|r| format!("{} bones", r.bones)).unwrap_or_default(),
        Step::Animate => match file.as_deref() {
            Some(f) => studio.moves_report(f).iter().map(|m| m.label.clone()).collect::<Vec<_>>().join(" · "),
            None => artlab_core::moves::DEFAULT_MOVES.join(" · "),
        },
        _ => String::new(),
    }
}

fn empty(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, rect: egui::Rect) {
    let logo = crate::ui::logo(ctx, studio);
    let c = rect.center();
    ui.painter().image(
        logo.id(),
        egui::Rect::from_center_size(c - vec2(0.0, 50.0), vec2(96.0, 96.0)),
        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
        egui::Color32::WHITE,
    );
    ui.painter().text(c + vec2(0.0, 22.0), egui::Align2::CENTER_CENTER, "Make your first asset", theme::semibold(17.0), *TEXT);
    ui.painter().text(
        c + vec2(0.0, 48.0),
        egui::Align2::CENTER_CENTER,
        "Describe it on the left, or start from a picture.",
        egui::FontId::proportional(13.0),
        *TEXT3,
    );
}
