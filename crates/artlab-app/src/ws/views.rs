//! Views (docs/studio-ui.md): the front, left, back and right pictures the 3D model is built from,
//! each with its score and what can be done to it (the Back step, docs/four-views.md).

use artlab_core::plan::{Step, Want};
use artlab_core::settings::ImageModel;
use artlab_engines::catalog::PIXAL3D_MV;
use artlab_pipeline::{FrontChoice, RunOptions, Side, SidesReport, ViewSlot, human_bytes};
use bevy_egui::egui;
use egui::{Align2, RichText, Sense, Stroke, vec2};

use crate::state::FilePurpose;
use crate::state::Studio;
use crate::theme::{self, ACCENT, CARD, LINE, OK, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::ui::{open_path, picture_in, random_seed, run, thumb};
use crate::viewer::ViewerState;

const FRONT_HELP: &str = "A straight front at eye level is drawn from your picture. When your picture's outline differs from it, \
     your picture was taken from above or at an angle, and the drawn front is used for the back, the sides and the 3D model. For \
     a character the front is drawn in a T-pose and always used: the four-view build mixes all pictures into every point, and \
     arms close to the body grew a second pair of arms.";

pub fn panel(ui: &mut egui::Ui, studio: &mut Studio, _viewer: &mut ViewerState, _ctx: &egui::Context) {
    theme::workspace_panel(
        ui,
        studio,
        icon::COPY,
        "Views for the 3D model",
        "The 3D model is built from four pictures: the front, both sides and the back, drawn from your picture by the edit model.",
        |ui, studio| {
            let Some(a) = studio.selected_asset().cloned() else {
                super::needs_asset(ui, "Pick an asset on the right.");
                return;
            };
            if a.want == Want::Picture || a.want == Want::Props {
                super::needs_asset(
                    ui,
                    if a.want == Want::Props {
                        "A prop sheet is built from its picture alone."
                    } else {
                        "A picture without a 3D asset has no views. Make 3D first."
                    },
                );
                return;
            }
            let lib = studio.runner.library();
            let back = a.current(Step::Back).map(|r| lib.abs(&a, r));
            let report = back.as_deref().and_then(SidesReport::beside);
            let front = report.as_ref().and_then(|r| r.front.clone());
            theme::section(ui, "Front");
            let used_drawn = front.as_ref().is_some_and(|f| f.used_drawn);
            let mut choice = studio.views_front.unwrap_or(if used_drawn { FrontChoice::Drawn } else { FrontChoice::Mine });
            let drawn_label = if a.want == Want::Character { "T-pose front" } else { "Drawn straight front" };
            if theme::segmented(ui, &mut choice, &[(FrontChoice::Mine, "My picture", ""), (FrontChoice::Drawn, drawn_label, "")]) {
                studio.views_front = Some(choice);
            }
            match (&front, studio.views_front) {
                (_, Some(c)) if Some(c) != front.as_ref().map(|f| if f.used_drawn { FrontChoice::Drawn } else { FrontChoice::Mine }) => {
                    ui.label(
                        RichText::new(format!(
                            "{}  The next run draws the back and sides from {}.",
                            icon::INFO,
                            if c == FrontChoice::Drawn { "a drawn front" } else { "your picture" }
                        ))
                        .size(12.0)
                        .color(*theme::INFO),
                    );
                }
                (Some(f), _) => {
                    let text = match (f.used_drawn, f.by_hand, f.agreement) {
                        (true, false, _) if f.t_pose => {
                            "Drawn in a T-pose: the 3D model is built in it (other poses can give extra arms)".to_string()
                        }
                        (true, false, Some(x)) => {
                            format!("Your picture isn't a straight front ({:.0} % alike), so a front was drawn", x * 100.0)
                        }
                        (true, true, _) => "Drawn front, chosen by you".to_string(),
                        (false, false, Some(x)) => format!("Your picture already faces the front (outline match {:.2})", x),
                        (false, true, _) => "Your picture, chosen by you".to_string(),
                        _ => "Front in use".to_string(),
                    };
                    ui.horizontal_wrapped(|ui| {
                        theme::dot(ui, *OK);
                        ui.label(RichText::new(text).size(12.0).color(*OK));
                    })
                    .response
                    .on_hover_text(FRONT_HELP);
                    if a.want == Want::Character && !f.t_pose {
                        ui.label(
                            RichText::new("Not a T-pose: the 3D model may get extra arms. Pick the T-pose front and draw again.")
                                .size(12.0)
                                .color(*WARN),
                        );
                    }
                }
                (None, _) => {
                    ui.label(theme::weak("Not drawn yet: the first run decides from your picture's outline."));
                }
            }

            theme::section(ui, "Sides and back");
            let s = studio.runner.settings();
            let (model, steps, cfg) = match s.edit.model {
                ImageModel::QwenImage21 => (s.edit.model.label(), s.edit.qwen_steps, s.edit.qwen_cfg_scale),
                ImageModel::Flux2Klein => (s.edit.model.label(), artlab_geo::brush::STEPS, s.picture.cfg_scale),
            };
            let r = theme::card()
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new("Drawn with").size(10.5).color(*TEXT3));
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("{model}  ·  {steps} steps  ·  guidance {cfg}")).size(13.5));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(RichText::new(icon::GEAR_SIX).color(*TEXT3))
                        });
                    });
                })
                .response
                .interact(Sense::click())
                .on_hover_text("Change it in Setup → Defaults → Edits drawn with");
            if r.clicked() {
                crate::ui::open_setup(studio);
            }
            let tw = theme::tile_width(ui, 2);
            let vf = &mut studio.views_form;
            ui.horizontal(|ui| {
                theme::tile(ui, tw, "Tries per side", |ui| {
                    theme::stepper(ui, &mut vf.tries, 1..=6);
                    ui.interact(ui.min_rect(), ui.id().with("tries-hint"), Sense::hover()).on_hover_text(
                        "How many drawings of each side to make. Every try is kept, so you can pick another one under the cards.",
                    );
                });
                theme::tile(ui, tw, "Back must match", |ui| {
                    ui.add(egui::DragValue::new(&mut vf.back_match).range(0.5..=0.95).speed(0.01).fixed_decimals(2).prefix("≥ "))
                        .on_hover_text(
                            "A back whose outline matches the front's mirrored less than this (another pose) is left out of the 3D build.",
                        )
                });
            });
            ui.add_space(4.0);
            let sub =
                if vf.keep_facing { "Stops at the first that clearly faces the right way" } else { "Off: every try is drawn, you pick" };
            theme::toggle_row(ui, &mut vf.keep_facing, "Keep the try that faces right", sub, true).on_hover_text(
                "On: a side is drawn again only while it may face the wrong way. Off: all tries are drawn and the first is used.",
            );
            ui.add_space(4.0);
            let mut wording = vf.side_wording.clone().unwrap_or_else(|| artlab_core::recipes::SIDE_PROMPT.to_string());
            egui::Frame::new()
                .fill(*CARD)
                .corner_radius(10)
                .stroke(Stroke::new(1.0, if vf.side_wording.is_some() { *ACCENT } else { *LINE }))
                .inner_margin(egui::Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Side wording").size(10.5).color(*TEXT3));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if vf.side_wording.is_some() && theme::link(ui, icon::ARROW_COUNTER_CLOCKWISE, "proven wording", true).clicked()
                            {
                                vf.side_wording = None;
                                wording = artlab_core::recipes::SIDE_PROMPT.to_string();
                            }
                        });
                    });
                    let r = egui::ScrollArea::vertical()
                        .id_salt("side-wording")
                        .max_height(64.0)
                        .show(ui, |ui| {
                            ui.add(
                                egui::TextEdit::multiline(&mut wording)
                                    .desired_rows(3)
                                    .desired_width(f32::INFINITY)
                                    .frame(egui::Frame::NONE)
                                    .text_color(*TEXT2),
                            )
                        })
                        .inner;
                    if r.changed() {
                        vf.side_wording = (wording.trim() != artlab_core::recipes::SIDE_PROMPT.trim()).then(|| wording.clone());
                    }
                    r.on_hover_text("{side} stands for left or right. Used the next time sides are drawn.");
                });
            if !studio.ready(PIXAL3D_MV.id) {
                ui.label(
                    RichText::new(format!(
                        "{}  Building from four views needs {} ({}, Setup).",
                        icon::WARNING,
                        PIXAL3D_MV.label,
                        human_bytes(PIXAL3D_MV.total_bytes())
                    ))
                    .size(12.0)
                    .color(*WARN),
                );
            }
            super::task_card(ui, studio, &a.id, Step::Back);
            super::failure(ui, &a, Step::Back);
            if let Some(st) = back.as_ref().and_then(|_| studio.stale(&a, Step::Back)) {
                ui.label(RichText::new(crate::ui::stale_text(&a, Step::Back, st)).size(12.0).color(*WARN));
            }
        },
        |ui, studio| {
            let a = studio.selected_asset().cloned();
            let ok = a.as_ref().is_some_and(|a| {
                !matches!(a.want, Want::Picture | Want::Props) && a.current(Step::Cutout).is_some() && studio.active_task(&a.id).is_none()
            });
            super::footer_note(
                ui,
                &format!("Draws the front, both sides and the back · {}", crate::ui::makes(a.as_ref(), Step::Back, "Views")),
            );
            let again = a.as_ref().is_some_and(|a| a.current(Step::Back).is_some());
            let opts = RunOptions {
                seed: again.then(random_seed),
                front: studio.views_front,
                views: Some(studio.views_form.clone()),
                ..Default::default()
            };
            let est = super::estimate(studio, Step::Back, a.as_ref().map_or(Want::Prop, |a| a.want), true, &opts);
            if crate::ui::run_button(ui, "Draw the views", est, ok).clicked()
                && let Some(a) = a
            {
                studio.views_front = None;
                run(studio, &a.id, vec![Step::Back], opts);
            }
        },
    );
}

pub fn canvas(ui: &mut egui::Ui, studio: &mut Studio, _viewer: &mut ViewerState, ctx: &egui::Context, rect: egui::Rect) {
    let Some(a) = studio.selected_asset().cloned() else { return };
    let area = rect.shrink2(vec2(24.0, 18.0));
    let lib = studio.runner.library();
    let back = a.current(Step::Back).map(|r| lib.abs(&a, r));
    let rec = a.step(Step::Back).cloned();
    // Header: Views vN, and which version the 3D model uses.
    let header = egui::Rect::from_min_size(area.min, vec2(area.width(), 28.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(header), |ui| {
        ui.horizontal(|ui| {
            let v = rec.as_ref().and_then(|r| r.current_number()).map(|c| format!("  v{c}")).unwrap_or_default();
            ui.label(theme::bold(format!("Views{v}"), 16.0));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some(r) = rec.as_ref().filter(|r| r.versions.len() > 1) {
                    for i in (0..r.versions.len()).rev() {
                        let on = r.current == Some(i);
                        let b = ui
                            .add(
                                egui::Button::new(RichText::new(format!("v{}", r.number(i))).size(12.5).color(if on {
                                    *TEXT
                                } else {
                                    *TEXT3
                                }))
                                .frame(on),
                            )
                            .on_hover_text("Use these views (right-click: move to the trash)");
                        let mut del = false;
                        b.context_menu(|ui| {
                            if ui.button(format!("{}  Move v{} to the trash…", icon::TRASH, r.number(i))).clicked() {
                                del = true;
                                ui.close();
                            }
                        });
                        if del {
                            crate::ui::ask_delete(studio, &a, Some((Step::Back, i)));
                        }
                        if b.clicked() && !on {
                            let mut x = a.clone();
                            if let Err(e) = lib.use_version(&mut x, Step::Back, i) {
                                studio.toast(format!("{e:#}"), true);
                            }
                            studio.refresh_assets();
                        }
                    }
                }
                if let Some(m) = a.current(Step::Model).map(|r| lib.abs(&a, r))
                    && let Some(vr) = studio.views_report(&m)
                {
                    let txt = if vr.count() > 1 {
                        format!("{} used by 3D model v{}", icon::STAR, a.step(Step::Model).and_then(|r| r.current_number()).unwrap_or(1))
                    } else {
                        "3D model built from the front alone".into()
                    };
                    ui.label(theme::weak(txt));
                }
            });
        });
    });
    let Some(back) = back else {
        let msg = if a.current(Step::Cutout).is_some() {
            "No views yet. Press Draw the views."
        } else {
            "Cut the picture out first (Image › Cut out)."
        };
        ui.painter().text(area.center(), Align2::CENTER_CENTER, msg, egui::FontId::proportional(13.5), *TEXT3);
        if let Some((_, t)) = studio.step_task(&a.id, Step::Back) {
            let p = t.progress.as_ref().map(|p| p.phase.clone()).unwrap_or_else(|| "Waiting for the GPU".into());
            ui.painter().text(area.center() + vec2(0.0, 24.0), Align2::CENTER_CENTER, p, egui::FontId::proportional(12.5), *ACCENT);
        }
        return;
    };
    let report = SidesReport::beside(&back);
    let front_rep = report.as_ref().and_then(|r| r.front.clone());
    let used_drawn = front_rep.as_ref().is_some_and(|f| f.used_drawn) && artlab_pipeline::front_view(&back).is_file();
    let t_pose = front_rep.as_ref().is_some_and(|f| f.t_pose);
    let front_path = if used_drawn { Some(artlab_pipeline::front_view(&back)) } else { a.current(Step::Cutout).map(|r| lib.abs(&a, r)) };
    let busy = studio.active_task(&a.id).is_some();
    let back_agreement = studio
        .views_report(&a.current(Step::Model).map(|r| lib.abs(&a, r)).unwrap_or_default())
        .and_then(|v| v.views.iter().find(|x| x.azimuth == 180).and_then(|x| x.outline_agreement));

    let cards = egui::Rect::from_min_max(
        area.min + vec2(0.0, 40.0),
        egui::pos2(area.max.x, area.min.y + 40.0 + (area.height() - 120.0).min(400.0)),
    );
    let gap = 12.0;
    let w = (cards.width() - gap * 3.0) / 4.0;
    let mut mirror = None;
    let mut redraw = None;
    let mut front_choice: Option<(FrontChoice, bool)> = None;
    let mut brush_back = false;
    let mut redraw_all = false;
    let mut own: Option<ViewSlot> = None;
    for (k, name) in ["Front", "Left", "Back", "Right"].into_iter().enumerate() {
        let r = egui::Rect::from_min_size(cards.min + vec2(k as f32 * (w + gap), 0.0), vec2(w, cards.height()));
        let (path, sub, sub_colour): (Option<std::path::PathBuf>, String, egui::Color32) = match k {
            0 => (
                front_path.clone(),
                match (used_drawn, t_pose) {
                    (true, true) => "T-pose, drawn".into(),
                    (true, false) => "drawn straight front".into(),
                    _ => "your picture".into(),
                },
                *TEXT3,
            ),
            2 => (
                Some(back.clone()),
                match back_agreement {
                    Some(x) if x >= 0.8 => format!("{} outline matches {x:.2}", icon::CHECK),
                    Some(x) => format!("{} outline only {x:.2}: left out", icon::WARNING),
                    None => "drawn".into(),
                },
                match back_agreement {
                    Some(x) if x < 0.8 => *WARN,
                    Some(_) => *OK,
                    None => *TEXT3,
                },
            ),
            _ => {
                let side = if k == 1 { Side::Left } else { Side::Right };
                let rep = report.as_ref().and_then(|r| r.get(side));
                let f = rep.map(|s| s.facing);
                let (txt, c) = match f {
                    _ if rep.is_some_and(|r| r.own) => ("your own picture".to_string(), *TEXT3),
                    Some(f) if f >= 0.25 => (format!("{} faces {} {f:.2}", icon::CHECK, side.name()), *OK),
                    Some(f) if f >= 0.0 => (format!("{f:.2} unsure"), *WARN),
                    Some(f) => (format!("{} may face the wrong way {f:.2}", icon::WARNING), *WARN),
                    None => ("not drawn yet".into(), *TEXT3),
                };
                (Some(artlab_pipeline::side_view(&back, side)), txt, c)
            }
        };
        let warn = sub_colour == *WARN;
        let picked = matches!((k, studio.views_side), (1, Side::Left) | (3, Side::Right));
        ui.painter().rect_filled(r, 12, *theme::PANEL);
        if (k == 1 || k == 3)
            && ui
                .interact(r.shrink2(vec2(0.0, 44.0)), ui.id().with(("side-card", k)), Sense::click())
                .on_hover_text("Show this side's tries")
                .clicked()
        {
            studio.views_side = if k == 1 { Side::Left } else { Side::Right };
        }
        ui.painter().text(r.min + vec2(12.0, 12.0), Align2::LEFT_TOP, name, theme::semibold(14.0), *TEXT);
        ui.painter().text(r.min + vec2(12.0, 32.0), Align2::LEFT_TOP, &sub, egui::FontId::proportional(11.5), sub_colour);
        let pic = egui::Rect::from_min_max(r.min + vec2(0.0, 54.0), r.max - vec2(0.0, 44.0));
        ui.painter().rect_filled(pic, 0, *CARD);
        if let Some(p) = path.as_ref().filter(|p| p.is_file())
            && let Some(t) = thumb(ctx, &mut studio.textures, p, 512)
        {
            picture_in(ui, &t, pic.shrink(6.0), false);
        }
        // Over the picture's ground, which reaches the card's edges.
        ui.painter().rect_stroke(
            r,
            12,
            Stroke::new(
                if warn || picked { 1.5 } else { 1.0 },
                if picked {
                    *ACCENT
                } else if warn {
                    *WARN
                } else {
                    *LINE
                },
            ),
            egui::StrokeKind::Inside,
        );
        let bar = egui::Rect::from_min_max(egui::pos2(r.min.x, r.max.y - 40.0), r.max);
        // Four buttons fit in a card of the smallest window too.
        let pad = if bar.width() < 140.0 { 4.0 } else { 10.0 };
        let tool_w = ((bar.width() - 2.0 * pad - 6.0) / 4.0).min(28.0);
        ui.scope_builder(
            egui::UiBuilder::new().max_rect(bar.shrink2(vec2(pad, 6.0))).layout(egui::Layout::left_to_right(egui::Align::Center)),
            |ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                let tool = |ui: &mut egui::Ui, glyph: &str, hint: &str, enabled: bool| -> bool {
                    ui.add_enabled(
                        enabled,
                        egui::Button::new(RichText::new(glyph).size(16.0).color(*TEXT2)).frame(false).min_size(vec2(tool_w, 26.0)),
                    )
                    .on_hover_text(hint)
                    .clicked()
                };
                match k {
                    0 => {
                        let other = if used_drawn {
                            (FrontChoice::Mine, "Use my picture")
                        } else {
                            (FrontChoice::Drawn, if t_pose { "Use the T-pose front" } else { "Use the drawn front" })
                        };
                        let can_other = used_drawn || artlab_pipeline::front_view(&back).is_file();
                        if tool(
                            ui,
                            icon::ARROWS_LEFT_RIGHT,
                            &format!("{}: the back and both sides are drawn again from it", other.1),
                            !busy && can_other,
                        ) {
                            front_choice = Some((other.0, false));
                        }
                        let kind = if a.want == Want::Character { "front in a T-pose" } else { "straight front" };
                        if tool(ui, icon::ARROWS_CLOCKWISE, &format!("Draw a new {kind} and draw the views from it"), !busy) {
                            front_choice = Some((FrontChoice::Drawn, true));
                        }
                    }
                    2 => {
                        if tool(ui, icon::ARROWS_CLOCKWISE, "Draw the back and both sides again (new seed)", !busy) {
                            redraw_all = true;
                        }
                        if tool(ui, icon::UPLOAD_SIMPLE, "Use your own picture for the back; the sides are kept", !busy) {
                            own = Some(ViewSlot::Back);
                        }
                        if tool(ui, icon::PAINT_BRUSH, "Edit the back picture (Image › Edit)", !busy) {
                            brush_back = true;
                        }
                    }
                    _ => {
                        let side = if k == 1 { Side::Left } else { Side::Right };
                        if tool(ui, icon::ARROWS_CLOCKWISE, "Draw only this side again (new seed); the rest is kept", !busy) {
                            redraw = Some(side);
                        }
                        let nm = side.name();
                        if tool(
                            ui,
                            icon::FLIP_HORIZONTAL,
                            &format!("Mirror: on the {nm} side the subject must face the {nm} edge of the picture"),
                            !busy,
                        ) {
                            mirror = Some(side);
                        }
                        if tool(ui, icon::UPLOAD_SIMPLE, &format!("Use your own picture for the {nm} side"), !busy) {
                            own = Some(if side == Side::Left { ViewSlot::Left } else { ViewSlot::Right });
                        }
                    }
                }
                if let Some(p) = path.clone().filter(|p| p.is_file())
                    && tool(ui, icon::ARROWS_OUT_SIMPLE, "Open large", true)
                {
                    open_path(&p);
                }
            },
        );
    }
    // The kept tries of the picked side.
    let mut use_try = None;
    let side = studio.views_side;
    let side_rep = report.as_ref().and_then(|r| r.get(side)).cloned();
    let strip = egui::Rect::from_min_size(egui::pos2(cards.min.x, cards.max.y + 16.0), vec2(cards.width(), 112.0));
    if let Some(sr) = side_rep.as_ref().filter(|s| !s.kept.is_empty()) {
        ui.painter().rect_filled(strip, 12, *theme::PANEL);
        ui.painter().rect_stroke(strip, 12, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
        ui.painter().text(
            strip.min + vec2(16.0, 14.0),
            Align2::LEFT_TOP,
            format!("Tries for the {} side", side.name()),
            theme::semibold(14.0),
            *TEXT,
        );
        ui.painter().text(
            egui::pos2(strip.max.x - 16.0, strip.min.y + 16.0),
            Align2::RIGHT_TOP,
            "facing score: above 0.25 = faces the right way",
            egui::FontId::proportional(11.5),
            *TEXT3,
        );
        let n = sr.kept.len().max(3) as f32;
        let gap = 10.0;
        let w = (strip.width() - 32.0 - gap * (n - 1.0)) / n;
        for (k, t) in sr.kept.iter().enumerate() {
            let r = egui::Rect::from_min_size(strip.min + vec2(16.0 + k as f32 * (w + gap), 40.0), vec2(w, 60.0));
            let in_use = sr.chosen == Some(t.n) && !sr.own;
            let resp = ui.interact(r, ui.id().with(("try", k)), Sense::click());
            ui.painter().rect_filled(r, 10, if resp.hovered() && !in_use { *theme::CARD_HI } else { *CARD });
            if in_use {
                ui.painter().rect_stroke(r, 10, Stroke::new(1.5, *ACCENT), egui::StrokeKind::Inside);
            }
            let p = artlab_pipeline::side_try(&back, side, t.n);
            let pic = egui::Rect::from_min_size(r.min + vec2(6.0, 6.0), vec2(36.0, 48.0));
            if let Some(tex) = p.is_file().then(|| thumb(ctx, &mut studio.textures, &p, 128)).flatten() {
                picture_in(ui, &tex, pic, false);
            }
            let x = pic.max.x + 10.0;
            let title = if in_use { format!("Try {}  ·  in use", t.n) } else { format!("Try {}", t.n) };
            ui.painter().text(egui::pos2(x, r.min.y + 8.0), Align2::LEFT_TOP, title, theme::medium(12.5), *TEXT);
            let (score, colour) = if t.facing >= 0.25 {
                (format!("{:.2}  {} faces {}", t.facing, icon::CHECK, side.name()), *OK)
            } else if t.facing >= 0.0 {
                (format!("{:.2}  unsure", t.facing), *WARN)
            } else {
                (format!("{:.2}  may face the wrong way", t.facing), *WARN)
            };
            ui.painter().text(egui::pos2(x, r.min.y + 26.0), Align2::LEFT_TOP, score, egui::FontId::proportional(11.0), colour);
            let foot = if in_use { format!("seed {}", t.seed) } else { "Use this".to_string() };
            ui.painter().text(
                egui::pos2(x, r.min.y + 42.0),
                Align2::LEFT_TOP,
                foot,
                egui::FontId::proportional(11.0),
                if in_use { *TEXT3 } else { *ACCENT },
            );
            if resp.on_hover_text(format!("seed {}", t.seed)).clicked() && !in_use && !busy {
                use_try = Some(t.n);
            }
        }
    } else if side_rep.is_some() {
        let txt = if side_rep.as_ref().is_some_and(|s| s.own) {
            format!("The {} side is your own picture.", side.name())
        } else {
            format!("The {} side's other tries weren't kept (drawn before tries were kept). Draw it again to get some.", side.name())
        };
        ui.painter().text(strip.left_top() + vec2(4.0, 6.0), Align2::LEFT_TOP, txt, egui::FontId::proportional(12.0), *TEXT3);
    }
    // The run in progress.
    if let Some((id, t)) = studio.step_task(&a.id, Step::Back) {
        let r = egui::Rect::from_min_size(egui::pos2(cards.min.x, strip.max.y + 12.0), vec2(cards.width(), 56.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(r), |ui| {
            theme::card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.add(egui::Spinner::new().size(14.0).color(*ACCENT));
                    ui.label(
                        RichText::new(t.progress.as_ref().map(|p| p.phase.clone()).unwrap_or_else(|| "Waiting for the GPU".into()))
                            .size(13.0),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Cancel").clicked() {
                            studio.runner.cancel(id);
                        }
                    });
                });
                theme::progress_line(ui, ui.available_width(), t.progress.as_ref().and_then(|p| p.fraction).unwrap_or(0.0));
            });
        });
    }
    // What the buttons do.
    let legend = egui::Rect::from_min_size(egui::pos2(cards.min.x, area.max.y - 30.0), vec2(cards.width(), 24.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(legend).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        ui.add_space((cards.width() - 720.0).max(0.0) / 2.0);
        for (g, t) in [
            (icon::ARROWS_CLOCKWISE, "draw again"),
            (icon::FLIP_HORIZONTAL, "mirror"),
            (icon::ARROWS_LEFT_RIGHT, "other front"),
            (icon::UPLOAD_SIMPLE, "use my own picture"),
            (icon::PAINT_BRUSH, "edit"),
            (icon::ARROWS_OUT_SIMPLE, "open large"),
        ] {
            ui.label(RichText::new(format!("{g} {t}")).size(12.0).color(*TEXT3));
            ui.add_space(10.0);
        }
    });
    if let Some(side) = mirror {
        match artlab_pipeline::mirror_side(&back, side) {
            Ok(()) => {
                let p = artlab_pipeline::side_view(&back, side);
                studio.textures.retain(|(k, _), _| k != &p);
                studio.toast(format!("Mirrored the {} side. Build the 3D model again to use it.", side.name()), false);
            }
            Err(e) => studio.toast(format!("{e:#}"), true),
        }
    }
    if let Some(side) = redraw {
        let views = Some(studio.views_form.clone());
        run(studio, &a.id, vec![Step::Back], RunOptions { seed: Some(random_seed()), side: Some(side), views, ..Default::default() });
    }
    if redraw_all {
        let views = Some(studio.views_form.clone());
        run(studio, &a.id, vec![Step::Back], RunOptions { seed: Some(random_seed()), views, ..Default::default() });
    }
    if let Some(slot) = own {
        crate::ui::pick_file(studio, FilePurpose::OwnView(a.id.clone(), slot));
    }
    if let Some(n) = use_try {
        match artlab_pipeline::use_side_try(&back, side, n) {
            Ok(()) => {
                let p = artlab_pipeline::side_view(&back, side);
                studio.textures.retain(|(k, _), _| k != &p);
                studio.toast(format!("Using try {n} for the {} side. Build the 3D model again to use it.", side.name()), false);
            }
            Err(e) => studio.toast(format!("{e:#}"), true),
        }
    }
    if let Some((choice, new)) = front_choice {
        run(studio, &a.id, vec![Step::Back], RunOptions { seed: new.then(random_seed), front: Some(choice), ..Default::default() });
    }
    if brush_back {
        let drawn = artlab_pipeline::back_drawn(&back);
        super::image::edit_back(studio, &a, &drawn);
    }
}
