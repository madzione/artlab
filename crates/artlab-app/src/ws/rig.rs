//! Rig & moves (docs/studio-ui.md): skeleton, arm clearance, move chips (presets and your own), a
//! new move from a sentence, the rig card and the playback bar over the viewer.

use artlab_core::moves::{self, MoveEngine, OWN_PREFIX};
use artlab_core::plan::{Step, Want};
use artlab_engines::catalog::{KIMODO, KIMODO_SOMA, SKINTOKENS, SKINTOKENS_F16, UNIMATE, UNIMATE_ENGINE};
use artlab_geo::unimate::body::BodyType;
use artlab_pipeline::{MoveJob, RigFrom, RunOptions};
use bevy_egui::egui;
use egui::{RichText, vec2};

use crate::state::Studio;
use crate::theme::{self, ACCENT, OK, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::ui::{random_seed, run};
use crate::viewer::ViewerState;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Skeleton {
    Humanoid,
    AnyShape,
}

fn picks(studio: &Studio, asset: &str) -> Vec<String> {
    studio.move_picks.get(asset).cloned().unwrap_or_else(|| moves::DEFAULT_MOVES.iter().map(|s| s.to_string()).collect())
}

/// "Any shape" for this asset: as picked, else as its current rig was made, else for anything but a character.
fn any_shape(studio: &mut Studio, a: &artlab_core::Asset) -> bool {
    if let Some(v) = studio.rig_any.get(&a.id) {
        return *v;
    }
    let lib = studio.runner.library();
    match a.current(Step::Rig).map(|r| lib.abs(a, r)).and_then(|p| studio.rig_report(&p)) {
        Some(r) => r.any_shape,
        None => a.want != Want::Character,
    }
}

/// The model rigged: as picked, else as the current rig was made, else Game-ready when there is one.
fn rig_from(studio: &mut Studio, a: &artlab_core::Asset) -> RigFrom {
    if let Some(f) = studio.rig_from.get(&a.id) {
        return *f;
    }
    let lib = studio.runner.library();
    if let Some(r) = a.current(Step::Rig).map(|r| lib.abs(a, r)).and_then(|p| studio.rig_report(&p)) {
        return r.from;
    }
    if a.current(Step::GameReady).is_none() && a.current(Step::Model).is_some() { RigFrom::Model } else { RigFrom::GameReady }
}

/// Whether the current rig was made from `from`.
fn rig_is_from(studio: &mut Studio, a: &artlab_core::Asset, from: RigFrom) -> bool {
    let lib = studio.runner.library();
    a.current(Step::Rig).map(|r| lib.abs(a, r)).and_then(|p| studio.rig_report(&p)).is_some_and(|r| r.from == from)
}

/// "Rigs Game-ready v2" / "Rigs 3D model v3", or what is missing.
fn source_note(a: &artlab_core::Asset, from: RigFrom) -> Result<String, String> {
    match a.step(from.step()).and_then(|r| r.current_number()) {
        Some(v) => Ok(format!("Rigs {} v{v}", from.step().label())),
        None => Err(match from {
            RigFrom::GameReady => "Needs a game-ready model (or rig the full model)".into(),
            RigFrom::Model => "Needs a 3D model".into(),
        }),
    }
}

fn rig_ready(studio: &Studio) -> bool {
    studio.ready(SKINTOKENS.id) && studio.ready(SKINTOKENS_F16.id)
}

pub fn panel(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, _ctx: &egui::Context) {
    theme::workspace_panel(
        ui,
        studio,
        icon::PERSON_SIMPLE_RUN,
        "Rig and moves",
        "A skeleton and skin weights for the game-ready model or the full 3D model, then moves played on it: one animated GLB with one animation per move.",
        |ui, studio| {
            let Some(a) = studio.selected_asset().cloned() else {
                super::needs_asset(ui, "Pick a character on the right.");
                return;
            };
            if matches!(a.want, Want::Picture | Want::Props) {
                super::needs_asset(
                    ui,
                    if a.want == Want::Props {
                        "A prop sheet's props are rigged one by one: not yet."
                    } else {
                        "A picture has no model to rig."
                    },
                );
                return;
            }
            let lib = studio.runner.library();
            theme::section(ui, "Rig from");
            let mut from = rig_from(studio, &a);
            if theme::segmented(
                ui,
                &mut from,
                &[
                    (RigFrom::GameReady, RigFrom::GameReady.label(), "light, LODs, skins"),
                    (RigFrom::Model, RigFrom::Model.label(), "all its detail"),
                ],
            ) {
                studio.rig_from.insert(a.id.clone(), from);
            }
            if from == RigFrom::Model {
                ui.label(theme::dim(
                    "Rigs the 3D model as it is, without Game-ready: every vertex is kept, so the rigged GLB and its moves \
                     are heavy (a 260k-vertex model rigs in about 50 s). Skins stay with game-ready rigs.",
                ));
            }
            if let Err(e) = source_note(&a, from) {
                ui.label(RichText::new(format!("{}  {e}.", icon::WARNING)).size(12.0).color(*WARN));
            }
            if a.current(Step::Rig).is_some() && !rig_is_from(studio, &a, from) {
                let other = if from == RigFrom::Model { RigFrom::GameReady } else { RigFrom::Model };
                ui.label(theme::dim(format!(
                    "The current rig is made from {}; rigging again makes one from {}.",
                    other.noun(),
                    from.noun()
                )));
            }
            ui.add_space(4.0);
            theme::section(ui, "Skeleton");
            let mut sk = if any_shape(studio, &a) { Skeleton::AnyShape } else { Skeleton::Humanoid };
            if theme::segmented(
                ui,
                &mut sk,
                &[(Skeleton::Humanoid, "Humanoid", "moves + Unity names"), (Skeleton::AnyShape, "Any shape", "flower, animal, prop")],
            ) {
                studio.rig_any.insert(a.id.clone(), sk == Skeleton::AnyShape);
            }
            if sk == Skeleton::AnyShape {
                ui.label(theme::dim(
                    "The auto-rigger fits a skeleton to the model's own shape (stems, legs, tails) and keeps it as it is. \
                     Moves made with UniMate play on it; the presets are made for human skeletons.",
                ));
                // The body type UniMate labels the rig for (docs/rig-and-moves.md#any-shape): kept with the any-shape rig once it exists,
                // picked here before that, else guessed from the description.
                let rig_path = a.current(Step::Rig).map(|r| lib.abs(&a, r));
                let report = rig_path.as_ref().and_then(|p| studio.rig_report(p)).filter(|r| r.any_shape);
                let mut body = match &report {
                    Some(r) => r.body_type(&a),
                    None => {
                        studio.rig_body.get(&a.id).copied().unwrap_or_else(|| BodyType::guess(&format!("{} {}", a.name, a.description)))
                    }
                };
                ui.add_space(4.0);
                ui.label(RichText::new("Body").size(10.5).color(*TEXT3));
                let choices: Vec<(BodyType, &str, &str)> = BodyType::ALL.iter().map(|b| (*b, b.label(), "")).collect();
                if theme::segmented(ui, &mut body, &choices) {
                    studio.rig_body.insert(a.id.clone(), body);
                    if let (Some(p), Some(_)) = (&rig_path, &report) {
                        if let Err(e) = artlab_pipeline::RigReport::set_body(p, body) {
                            tracing::warn!("keeping the body type: {e:#}");
                        }
                        studio.forget_rig(p);
                    }
                }
                ui.label(theme::dim(
                    "Tells UniMate which joints are the head, tail, legs, wings or fins: a fish only swims when its fins \
                     and tail are named. Guessed from the description; a change makes the UniMate moves again on this rig.",
                ));
                if let (Some(p), Some(_)) = (&rig_path, &report) {
                    joint_labels(ui, studio, viewer, &a, p);
                }
            } else {
                let mut clear = true;
                theme::toggle_row(ui, &mut clear, "Arms clear of the body", "Keeps hands out of the hips (always on)", false);
            }
            if !rig_ready(studio) {
                ui.label(RichText::new(format!("{}  Needs the auto-rigger (skin-tokens, Setup).", icon::WARNING)).size(12.0).color(*WARN));
            }
            if let Some(rig) = a.current(Step::Rig).map(|r| lib.abs(&a, r))
                && let Some(r) = studio.rig_report(&rig).filter(|r| sk == Skeleton::Humanoid || !r.any_shape)
            {
                if r.any_shape {
                    ui.label(
                        RichText::new("The current rig is an any-shape rig: rig again as a humanoid to play moves.")
                            .size(12.0)
                            .color(*WARN),
                    );
                } else if !r.unity_missing.is_empty() {
                    ui.label(RichText::new(format!("Unity's avatar will miss: {}", r.unity_missing.join(", "))).size(12.0).color(*WARN));
                }
                if let Some(p) = r.problem.filter(|_| !r.any_shape) {
                    ui.label(RichText::new(format!("Moves won't play on this skeleton: {p}")).size(12.0).color(*WARN));
                }
            }

            // An any-shape rig plays UniMate moves only (made on its own skeleton, docs/rig-and-moves.md#any-shape).
            let unimate_only = sk == Skeleton::AnyShape;
            if unimate_only {
                let rig_is_any =
                    a.current(Step::Rig).map(|r| lib.abs(&a, r)).and_then(|p| studio.rig_report(&p)).is_some_and(|r| r.any_shape);
                if !rig_is_any {
                    if a.current(Step::Rig).is_some()
                        && let Some(st) = studio.stale(&a, Step::Rig)
                    {
                        ui.label(RichText::new(crate::ui::stale_text(&a, Step::Rig, st)).size(12.0).color(*WARN));
                    }
                    super::task_card(ui, studio, &a.id, Step::Rig);
                    super::failure(ui, &a, Step::Rig);
                    return;
                }
            }
            // Moves: presets and your own (on an any-shape rig only the UniMate ones).
            let root = lib.root().to_path_buf();
            let own = studio.own_moves.get_or_insert_with(|| moves::own_moves(&root)).clone();
            let all: Vec<moves::Preset> = if unimate_only {
                own.iter().filter(|m| m.any_skeleton()).map(|m| m.preset()).collect()
            } else {
                moves::presets().into_iter().chain(own.iter().map(|m| m.preset())).collect()
            };
            let mut picked = picks(studio, &a.id);
            picked.retain(|id| all.iter().any(|p| &p.id == id));
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                theme::section(ui, "Moves");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Max), |ui| {
                    ui.label(theme::weak(format!("{} of {} picked", picked.len(), all.len())))
                });
            });
            let open_id = ui.make_persistent_id(("moves-all", &a.id));
            let show_all = ui.data(|d| d.get_temp::<bool>(open_id).unwrap_or(false));
            // The picked ones and the defaults first, then the rest when opened.
            let mut order: Vec<&moves::Preset> = all
                .iter()
                .filter(|p| picked.contains(&p.id) || moves::DEFAULT_MOVES.contains(&p.id.as_str()) || p.id.starts_with(OWN_PREFIX))
                .collect();
            let rest: Vec<&moves::Preset> = all.iter().filter(|p| !order.iter().any(|o| o.id == p.id)).collect();
            if show_all {
                order.extend(rest.iter().copied());
            }
            // The moves the character plays now (its Moves version in use), for "take it out".
            let playing: Vec<String> = a
                .current(Step::Animate)
                .map(|r| lib.abs(&a, r))
                .map(|glb| studio.moves_report(&glb).into_iter().map(|m| m.id).collect())
                .unwrap_or_default();
            let busy_now = studio.active_task(&a.id).is_some();
            let (mut take_out, mut trash_move) = (None::<String>, None::<moves::OwnMove>);
            ui.horizontal_wrapped(|ui| {
                for p in &order {
                    let on = picked.contains(&p.id);
                    let label = if p.id.starts_with(OWN_PREFIX) { format!("{}  {} mine", p.label, icon::STAR) } else { p.label.clone() };
                    let r = theme::chip(ui, &label, on);
                    let mine = own.iter().find(|m| m.id == p.id);
                    let plays = playing.contains(&p.id);
                    let more = match (mine, plays) {
                        (Some(_), true) => " · right-click: take it out, or delete the move",
                        (Some(_), false) => " · right-click: delete the move",
                        (None, true) => " · right-click: take it out of this character's moves",
                        (None, false) => "",
                    };
                    let r = match mine {
                        Some(m) => r.on_hover_text(match m.cfg {
                            Some(c) => format!("{}, made from: \"{}\" (strength {c:.1}){more}", m.engine.label(), m.prompt),
                            None => format!("{}, made from: \"{}\"{more}", m.engine.label(), m.prompt),
                        }),
                        None => r.on_hover_text(format!("{:.1} s{more}", p.seconds)),
                    };
                    if mine.is_some() || plays {
                        r.context_menu(|ui| {
                            // The last move can't go: a Moves version with none would play the default set.
                            if plays
                                && ui
                                    .add_enabled(
                                        !busy_now && playing.len() > 1,
                                        egui::Button::new(format!("{}  Take it out of this character's moves", icon::MINUS)),
                                    )
                                    .on_hover_text("Makes a new Moves version with the others")
                                    .clicked()
                            {
                                take_out = Some(p.id.clone());
                                ui.close();
                            }
                            if let Some(m) = mine
                                && ui.button(format!("{}  Move \"{}\" to the trash…", icon::TRASH, m.label)).clicked()
                            {
                                trash_move = Some(m.clone());
                                ui.close();
                            }
                        });
                    }
                    if r.clicked() {
                        if on {
                            picked.retain(|x| x != &p.id);
                        } else {
                            picked.push(p.id.clone());
                        }
                    }
                }
                if !rest.is_empty() {
                    let t = if show_all { "fewer".to_string() } else { format!("+ {} more", rest.len()) };
                    if ui.add(egui::Button::new(RichText::new(t).size(12.5).color(*TEXT3)).frame(false)).clicked() {
                        ui.data_mut(|d| d.insert_temp(open_id, !show_all));
                    }
                }
            });
            if let Some(id) = take_out {
                let keep: Vec<String> = playing.iter().filter(|x| **x != id).cloned().collect();
                picked.retain(|x| *x != id);
                run(studio, &a.id, vec![Step::Animate], RunOptions { moves: Some(keep), ..Default::default() });
            }
            studio.move_picks.insert(a.id.clone(), picked);
            if let Some(m) = trash_move {
                let users: Vec<String> = studio
                    .assets
                    .clone()
                    .iter()
                    .filter_map(|x| {
                        let glb = lib.abs(x, x.current(Step::Animate)?);
                        studio.moves_report(&glb).iter().any(|r| r.id == m.id).then(|| x.name.clone())
                    })
                    .collect();
                crate::ui::ask_delete_move(studio, &m, users);
            }

            // A new move from a sentence: Kimodo (humanoids) or UniMate (any rig, made on each character's skeleton).
            ui.add_space(6.0);
            let mut form = studio.move_forms.get(&a.id).cloned().unwrap_or_default();
            if unimate_only {
                form.engine = MoveEngine::Unimate;
            }
            let ready = match form.engine {
                MoveEngine::Kimodo => studio.ready(KIMODO.id) && studio.ready(KIMODO_SOMA.id),
                MoveEngine::Unimate => studio.ready(UNIMATE_ENGINE.id) && studio.ready(UNIMATE.id),
            };
            let busy = studio.active_task(&a.id).is_some();
            egui::Frame::new()
                .fill(*theme::CARD)
                .corner_radius(10)
                .stroke(egui::Stroke::new(1.0, *theme::LINE))
                .inner_margin(egui::Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("New move from a sentence").size(10.5).color(*TEXT3));
                        if !unimate_only {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                for e in [MoveEngine::Unimate, MoveEngine::Kimodo] {
                                    let on = form.engine == e;
                                    let r = ui.add(
                                        egui::Button::new(RichText::new(e.label()).size(11.0).color(if on { *ACCENT } else { *TEXT3 }))
                                            .frame(false),
                                    );
                                    let r = r.on_hover_text(match e {
                                        MoveEngine::Kimodo => "NVIDIA Kimodo: humanoids only, 2–5 s, retargeted onto each character",
                                        MoveEngine::Unimate => "UniMate: any skeleton, 2 s, made on each character's own rig when it plays",
                                    });
                                    if r.clicked() {
                                        form.engine = e;
                                    }
                                }
                            });
                        }
                    });
                    let hint = match form.engine {
                        MoveEngine::Kimodo => "a knight draws his sword and salutes",
                        MoveEngine::Unimate if unimate_only => "An object moves forward.",
                        MoveEngine::Unimate => "An object waves its right hand.",
                    };
                    ui.add(
                        egui::TextEdit::multiline(&mut form.prompt)
                            .hint_text(hint)
                            .desired_rows(2)
                            .desired_width(f32::INFINITY)
                            .frame(egui::Frame::NONE),
                    );
                    // Starter sentences (UniMate wants the motion only, starting with "An object …").
                    if form.engine == MoveEngine::Unimate {
                        ui.horizontal_wrapped(|ui| {
                            for (chip, sentence) in [
                                ("walk", "An object walks forward."),
                                ("run", "An object runs forward."),
                                ("idle", "An object stands idle, breathing."),
                                ("attack", "An object attacks forward."),
                                ("jump", "An object jumps in place."),
                                ("hit", "An object is hit and staggers back."),
                                ("swim", "An object swims forward."),
                                ("flap", "An object flaps its wings."),
                            ] {
                                let r = ui.add(egui::Button::new(RichText::new(chip).size(11.0).color(*TEXT2)).frame(false));
                                if r.on_hover_text(sentence).clicked() {
                                    form.prompt = sentence.to_string();
                                }
                            }
                        });
                        // Prompt strength (UniMate's CFG, docs/rig-and-moves.md#any-shape): a fish only swam at 6.
                        ui.horizontal(|ui| {
                            ui.label(theme::weak("Strength"));
                            ui.add(egui::DragValue::new(&mut form.cfg).range(1.0..=10.0).speed(0.1).fixed_decimals(1)).on_hover_text(
                                "How strongly UniMate follows the sentence (3 is its default). Raise it to 5–7 when a move \
                                 comes out static or ignores the sentence; lower it for calmer motion.",
                            );
                            ui.label(theme::weak("default 3, higher if still"));
                        });
                    }
                    ui.horizontal(|ui| {
                        if form.engine == MoveEngine::Kimodo {
                            ui.add(egui::DragValue::new(&mut form.seconds).range(2.0..=5.0).speed(0.1).suffix(" s").fixed_decimals(1));
                        } else {
                            ui.add(
                                egui::DragValue::new(&mut form.unimate_seconds).range(2.0..=6.0).speed(0.1).suffix(" s").fixed_decimals(1),
                            )
                            .on_hover_text("UniMate makes 2 s at a time; a longer move chains clips, each starting where the last ended");
                        }
                        let cyclic = artlab_pipeline::looks_cyclic(&form.prompt);
                        ui.label(theme::weak(if cyclic { "· loops in place" } else { "· plays once" }));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let ok = ready && !busy && !form.prompt.trim().is_empty();
                            let r = ui.add_enabled(
                                ok,
                                egui::Button::new(RichText::new(format!("Make move  {}", icon::ARROW_RIGHT)).color(*ACCENT)).frame(false),
                            );
                            let r = match (form.engine, ready) {
                                (MoveEngine::Kimodo, true) => {
                                    r.on_hover_text("NVIDIA Kimodo makes it (about a minute); it joins the list for every humanoid")
                                }
                                (MoveEngine::Unimate, true) => r.on_hover_text(
                                    "UniMate makes it on each character's own skeleton when its moves are made (seconds); \
                                     describe the motion only, starting with \"An object …\"",
                                ),
                                (MoveEngine::Kimodo, false) => r.on_disabled_hover_text("Needs kimodo.cpp and the Kimodo weights (Setup)"),
                                (MoveEngine::Unimate, false) => {
                                    r.on_disabled_hover_text("Needs unimate.cpp and the UniMate weights (Setup)")
                                }
                            };
                            if r.clicked() {
                                let job = MoveJob {
                                    prompt: form.prompt.trim().to_string(),
                                    seconds: if form.engine == MoveEngine::Kimodo { form.seconds } else { form.unimate_seconds },
                                    seed: random_seed(),
                                    in_place: None,
                                    loop_: None,
                                    label: None,
                                    engine: form.engine,
                                    cfg: (form.engine == MoveEngine::Unimate).then_some(form.cfg),
                                };
                                studio.runner.new_move(Some(&a.id), job);
                                form.prompt.clear();
                            }
                        });
                    });
                });
            studio.move_forms.insert(a.id.clone(), form);
            if a.current(Step::Rig).is_some()
                && let Some(st) = studio.stale(&a, Step::Rig)
            {
                ui.label(RichText::new(crate::ui::stale_text(&a, Step::Rig, st)).size(12.0).color(*WARN));
            }
            super::task_card(ui, studio, &a.id, Step::Rig);
            super::task_card(ui, studio, &a.id, Step::Animate);
            super::failure(ui, &a, Step::Rig);
            super::failure(ui, &a, Step::Animate);
            let _ = viewer;
        },
        |ui, studio| {
            let Some(a) = studio.selected_asset().cloned() else {
                theme::run_button(ui, "Rig + make moves", "", false);
                return;
            };
            let lib = studio.runner.library();
            if any_shape(studio, &a) {
                // A fresh any-shape rig with UniMate moves picked: play them on it.
                let from = rig_from(studio, &a);
                let rig_report = a.current(Step::Rig).map(|r| lib.abs(&a, r)).and_then(|p| studio.rig_report(&p));
                let fresh_any = rig_report.is_some_and(|r| r.any_shape && r.from == from) && studio.stale(&a, Step::Rig).is_none();
                let unimate_ids: Vec<String> =
                    moves::own_moves(lib.root()).into_iter().filter(|m| m.any_skeleton()).map(|m| m.id).collect();
                let chosen: Vec<String> = picks(studio, &a.id).into_iter().filter(|id| unimate_ids.contains(id)).collect();
                if fresh_any && !chosen.is_empty() {
                    let n = chosen.len();
                    super::footer_note(ui, &format!("Plays {n} UniMate move{} on the any-shape rig", if n == 1 { "" } else { "s" }));
                    let ok = studio.active_task(&a.id).is_none() && studio.ready(UNIMATE_ENGINE.id) && studio.ready(UNIMATE.id);
                    let opts = RunOptions { moves: Some(chosen), ..Default::default() };
                    let est = super::estimate(studio, Step::Animate, a.want, false, &opts);
                    if crate::ui::run_button(ui, &format!("Make {n} move{}", if n == 1 { "" } else { "s" }), est, ok).clicked() {
                        run(studio, &a.id, vec![Step::Animate], opts);
                    }
                    return;
                }
                let src = source_note(&a, from);
                super::footer_note(
                    ui,
                    &match &src {
                        Ok(s) => format!("{s} as it is shaped · {}", crate::ui::makes(Some(&a), Step::Rig, "Rig")),
                        Err(e) => e.clone(),
                    },
                );
                let ok = src.is_ok() && rig_ready(studio) && studio.active_task(&a.id).is_none();
                let body = studio.rig_body.get(&a.id).copied();
                let opts = RunOptions { any_shape: true, body, rig_from: from, ..Default::default() };
                if crate::ui::run_button(ui, "Rig (any shape)", super::estimate(studio, Step::Rig, a.want, false, &opts), ok).clicked() {
                    run(studio, &a.id, vec![Step::Rig], opts);
                }
                return;
            }
            let n = picks(studio, &a.id).len();
            let from = rig_from(studio, &a);
            let rig_any = a.current(Step::Rig).map(|r| lib.abs(&a, r)).and_then(|p| studio.rig_report(&p)).is_some_and(|r| r.any_shape);
            let rig_fresh =
                a.current(Step::Rig).is_some() && studio.stale(&a, Step::Rig).is_none() && !rig_any && rig_is_from(studio, &a, from);
            let src = source_note(&a, from);
            let gr = src.clone().unwrap_or_else(|e| e);
            super::footer_note(
                ui,
                &if rig_fresh {
                    format!(
                        "Plays {n} move{} on rig v{} · a new Moves version",
                        if n == 1 { "" } else { "s" },
                        a.step(Step::Rig).and_then(|r| r.current_number()).unwrap_or(1)
                    )
                } else {
                    format!("{gr} · then plays the moves")
                },
            );
            let ok = (rig_fresh || src.is_ok()) && n > 0 && studio.active_task(&a.id).is_none() && (rig_fresh || rig_ready(studio));
            let steps = if rig_fresh { vec![Step::Animate] } else { vec![Step::Rig, Step::Animate] };
            let opts = RunOptions { moves: Some(picks(studio, &a.id)), rig_from: from, ..Default::default() };
            let est = steps.iter().map(|s| super::estimate(studio, *s, a.want, false, &opts)).sum();
            let label = if rig_fresh { format!("Make {n} move{}", if n == 1 { "" } else { "s" }) } else { format!("Rig + make {n} moves") };
            if crate::ui::run_button(ui, &label, est, ok).clicked() {
                let all: Vec<String> =
                    moves::presets().into_iter().map(|p| p.id).chain(moves::own_moves(lib.root()).into_iter().map(|m| m.id)).collect();
                let chosen = picks(studio, &a.id);
                let ordered: Vec<String> = all.into_iter().filter(|id| chosen.contains(id)).collect();
                run(studio, &a.id, steps, RunOptions { moves: Some(ordered), ..opts });
            }
        },
    );
}

/// Rig vN · bones · Unity Humanoid, and whether it is up to date.
pub fn overlay(ctx: &egui::Context, studio: &mut Studio, _viewer: &mut ViewerState, central: egui::Rect) {
    let Some(a) = studio.selected_asset().cloned() else { return };
    let lib = studio.runner.library();
    let Some(rig) = a.current(Step::Rig).map(|r| lib.abs(&a, r)) else { return };
    let report = studio.rig_report(&rig);
    let stale = studio.stale(&a, Step::Rig);
    let v = a.step(Step::Rig).and_then(|r| r.current_number()).unwrap_or(1);
    let up = report.as_ref().map_or(Step::GameReady, |r| r.from.step());
    let gr = a.step(up).and_then(|r| r.current_number()).unwrap_or(1);
    super::top_left(ctx, "rig-card", central, |ui| {
        let mut t = format!("Rig v{v}");
        if let Some(r) = &report {
            t += &format!("  ·  {} bones", r.bones);
            if r.any_shape {
                t += &format!("  ·  any shape  ·  {}", r.body_type(&a).label().to_lowercase());
            } else if r.unity_named > 0 {
                t += "  ·  Unity Humanoid";
            }
            if r.from == RigFrom::Model {
                t += "  ·  full model";
            }
        }
        ui.label(RichText::new(t).font(theme::medium(13.0)).color(*TEXT));
        ui.horizontal(|ui| match stale {
            None => {
                theme::dot(ui, *OK);
                ui.label(RichText::new(format!("up to date with {} v{gr}", up.label())).size(11.5).color(*OK));
            }
            Some(_) => {
                theme::dot(ui, *WARN);
                ui.label(RichText::new("out of date: rig again").size(11.5).color(*WARN));
            }
        });
    });
}

/// Play / pause, the move, a scrubber, time · loop · speed.
pub fn playback(ctx: &egui::Context, _studio: &mut Studio, viewer: &mut ViewerState, central: egui::Rect) {
    let Some(names) = viewer.info.as_ref().map(|i| i.animations.clone()) else { return };
    let w = 560.0_f32.min(central.width() - 40.0);
    egui::Area::new("playback".into()).fixed_pos(central.center_bottom() + vec2(0.0, -20.0)).pivot(egui::Align2::CENTER_BOTTOM).show(
        ctx,
        |ui| {
            theme::float().corner_radius(24).inner_margin(egui::Margin::symmetric(8, 6)).show(ui, |ui| {
                ui.set_width(w);
                ui.horizontal(|ui| {
                    let playing = viewer.play.is_some() && !viewer.paused;
                    let (rect, r) = ui.allocate_exact_size(vec2(34.0, 34.0), egui::Sense::click());
                    ui.painter().circle_filled(rect.center(), 17.0, *TEXT);
                    ui.painter().text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        if playing { icon::PAUSE } else { icon::PLAY },
                        egui::FontId::proportional(16.0),
                        *theme::PANEL,
                    );
                    if r.on_hover_text(if playing { "Pause" } else { "Play" }).clicked() {
                        if viewer.play.is_none() {
                            viewer.play = Some(0);
                            viewer.paused = false;
                        } else {
                            viewer.paused = !viewer.paused;
                        }
                    }
                    let cur = viewer.play.and_then(|i| names.get(i)).cloned().unwrap_or_else(|| "pick a move".into());
                    egui::ComboBox::from_id_salt("play-move").width(110.0).selected_text(RichText::new(cur).size(13.0)).show_ui(ui, |ui| {
                        for (i, n) in names.iter().enumerate() {
                            if ui.selectable_label(viewer.play == Some(i), n).clicked() {
                                viewer.play = Some(i);
                                viewer.paused = false;
                            }
                        }
                    });
                    let right = 150.0;
                    let mut t = viewer.time;
                    let len = viewer.length.max(0.01);
                    let w = (ui.available_width() - right).max(60.0);
                    let s = theme::slider(ui, &mut t, 0.0..=len, w);
                    if s.changed() {
                        viewer.seek = Some(t);
                        viewer.paused = true;
                    }
                    ui.label(RichText::new(format!("{:.1} / {:.1} s · loop ·", viewer.time, viewer.length)).size(12.0).color(*TEXT2));
                    let speed = if viewer.speed == 0.0 { 1.0 } else { viewer.speed };
                    if ui
                        .add(egui::Button::new(RichText::new(format!("{speed}×")).size(12.0).color(*TEXT2)).frame(false))
                        .on_hover_text("Speed")
                        .clicked()
                    {
                        viewer.speed = match speed {
                            s if s < 0.5 => 0.5,
                            s if s < 1.0 => 1.0,
                            s if s < 2.0 => 2.0,
                            _ => 0.25,
                        };
                    }
                });
            });
        },
    );
}

/// The label editor (docs/rig-and-moves.md#any-shape): UniMate's label of each joint of an any-shape rig, the body type's or the
/// person's own, and the facing pair they give. A row under the pointer lights its joint up in the viewer.
fn joint_labels(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, a: &artlab_core::Asset, rig: &std::path::Path) {
    // `ARTLAB_HIGHLIGHT=<joint>` lights one up without a pointer (headless screenshots).
    viewer.highlight_joint = std::env::var("ARTLAB_HIGHLIGHT").ok();
    let Some(rl) = studio.rig_labels(rig, a) else { return };
    let own = (0..rl.names.len()).filter(|&j| rl.own(j)).count();
    let title = if own > 0 { format!("Joint labels · {own} yours") } else { format!("Joint labels · {} joints", rl.names.len()) };
    let open_now = std::env::var("ARTLAB_OPEN").is_ok_and(|v| v == "labels");
    if !theme::fold(ui, ("joint-labels", &a.id), &title, open_now) {
        return;
    }
    let facing = match &rl.face {
        Some(f) if f.body_axis => format!("Faces along the body, from {} (head) to {} (tail).", rl.names[f.joints.0], rl.names[f.joints.1]),
        Some(f) => format!("Faces by {} (right) and {} (left), the {}s.", rl.names[f.joints.0], rl.names[f.joints.1], f.source),
        None => "No facing found: name a Left and a Right joint, or a Head and a Tail.".to_string(),
    };
    ui.label(RichText::new(facing).size(12.0).color(if rl.face.is_some() { *TEXT2 } else { *WARN }));
    let mut changes: Vec<(String, String)> = vec![];
    egui::ScrollArea::vertical().id_salt(("joint-labels-list", &a.id)).max_height(300.0).show(ui, |ui| {
        for (j, name) in rl.names.iter().enumerate() {
            let row = ui.horizontal(|ui| {
                ui.add_sized([72.0, 20.0], egui::Label::new(theme::weak(name)).truncate());
                let mine = rl.own(j);
                let shown = RichText::new(&rl.labels[j]).size(12.5).color(if mine { *ACCENT } else { *TEXT2 });
                egui::ComboBox::from_id_salt(("joint-label", &a.id, j)).selected_text(shown).width(170.0).show_ui(ui, |ui| {
                    // Own text: typed, kept on Enter.
                    let key = ui.make_persistent_id(("joint-label-own", &a.id, j));
                    let mut text = ui.data(|d| d.get_temp::<String>(key)).unwrap_or_default();
                    let r = ui.add(egui::TextEdit::singleline(&mut text).hint_text("your own label, Enter"));
                    if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) && !text.trim().is_empty() {
                        changes.push((name.clone(), text.trim().to_string()));
                        text.clear();
                    }
                    ui.data_mut(|d| d.insert_temp(key, text));
                    for s in rl.body.suggestions() {
                        if ui.selectable_label(rl.labels[j] == *s, *s).clicked() {
                            changes.push((name.clone(), s.to_string()));
                        }
                    }
                });
                if mine
                    && ui
                        .add(egui::Button::new(RichText::new(icon::ARROW_COUNTER_CLOCKWISE).size(12.0).color(*TEXT3)).frame(false))
                        .on_hover_text(format!("Back to the {} label: {}", rl.body.label().to_lowercase(), rl.suggested[j]))
                        .clicked()
                {
                    changes.push((name.clone(), String::new()));
                }
            });
            if ui.rect_contains_pointer(row.response.rect) {
                viewer.highlight_joint = Some(name.clone());
            }
        }
    });
    if own > 0
        && theme::link(ui, icon::ARROW_COUNTER_CLOCKWISE, &format!("Use the {} labels", rl.body.label().to_lowercase()), true).clicked()
    {
        if let Err(e) = artlab_pipeline::RigReport::set_labels(rig, None) {
            tracing::warn!("clearing the labels: {e:#}");
        }
        studio.forget_rig(rig);
        return;
    }
    if !changes.is_empty() {
        // Picking the body type's own label gives the joint back to it.
        let changes: Vec<(String, String)> = changes
            .into_iter()
            .map(|(n, l)| {
                let j = rl.names.iter().position(|x| *x == n);
                if j.is_some_and(|j| rl.suggested[j] == l) { (n, String::new()) } else { (n, l) }
            })
            .collect();
        if let Err(e) = artlab_pipeline::RigReport::set_labels(rig, Some(&changes)) {
            tracing::warn!("keeping the labels: {e:#}");
        }
        studio.forget_rig(rig);
    }
}
