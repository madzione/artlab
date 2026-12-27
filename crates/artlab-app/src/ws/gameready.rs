//! Game-ready (docs/studio-ui.md): Prop / Character preset, triangle budget, height, maps, Pixel
//! Match, LODs; the LOD switcher and the Pixel Match report over the viewer.

use std::path::{Path, PathBuf};

use artlab_core::gameready::{GameReadyOptions as Options, Kind, Remesher, TEXTURE_SIZES};
use artlab_core::plan::{Step, Want};
use artlab_engines::catalog::{AUTOREMESHER, LATO2, LATO2_ENGINE};
use artlab_pipeline::RunOptions;
use bevy_egui::egui;
use egui::{RichText, Sense, vec2};

use crate::state::{Studio, Workspace};
use crate::theme::{self, ACCENT, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::ui::{count, duration, open_path, run};
use crate::viewer::ViewerState;

pub fn panel(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context) {
    theme::workspace_panel(
        ui,
        studio,
        icon::GAME_CONTROLLER,
        "Make game-ready",
        "Clean quads at a triangle budget, new UVs, baked colour, normal and metal-rough maps, real height, the pivot on the floor.",
        |ui, studio| {
            let Some(a) = studio.selected_asset().cloned() else {
                super::needs_asset(ui, "Pick an asset on the right.");
                return;
            };
            if a.want == Want::Picture {
                super::needs_asset(ui, "This is a picture without a 3D asset.");
                return;
            }
            let defaults = studio.settings_edit.game_ready.clone();
            let sheet = a.want == Want::Props;
            let mut f = studio.game_forms.get(&a.id).cloned().unwrap_or_else(|| {
                if sheet { artlab_pipeline::sheet_options(&studio.settings_edit) } else { defaults.options(Kind::of(a.want)) }
            });
            if sheet {
                theme::card().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new("Each prop of the sheet").font(theme::medium(13.5)));
                    ui.label(theme::weak(
                        "Every prop gets its own model, maps and LODs. The tallest gets the height; the others keep their size next to it.",
                    ));
                });
            } else {
                let mut k = f.kind;
                if theme::segmented(ui, &mut k, &[(Kind::Prop, "Prop", ""), (Kind::Character, "Character", "")]) {
                    f = Options { remesher: f.remesher, ..defaults.options(k) };
                }
            }
            ui.add_space(6.0);
            // The remesher (docs/game-ready.md#triangles-with-lato2): quads, LATO.2's triangles, or the old quick finish.
            let lato_ok = lato_ready(studio);
            let mut mesher = mesher_of(ui, &a.id, f.remesher);
            let mut choices = vec![(Mesher::Quads, "Quads", "AutoRemesher"), (Mesher::Triangles, "Triangles", "LATO.2")];
            if !sheet {
                choices.push((Mesher::Quick, "Quick finish", "decimate"));
            }
            let why = move |m: Mesher| (m == Mesher::Triangles && !lato_ok).then_some("Install LATO.2 and its engine in Setup first.");
            if theme::segmented_enabled(ui, &mut mesher, &choices, &why) {
                set_mesher(ui, &a.id, mesher);
                match mesher {
                    Mesher::Quads => f.remesher = Remesher::AutoRemesher,
                    Mesher::Triangles => f.remesher = Remesher::Lato2,
                    Mesher::Quick => {}
                }
            }
            if mesher == Mesher::Quick {
                ui.add_space(6.0);
                quick_finish(ui, studio, viewer, &a);
                super::task_card(ui, studio, &a.id, Step::Finished);
                super::failure(ui, &a, Step::Finished);
                studio.game_forms.insert(a.id.clone(), f);
                return;
            }
            ui.add_space(6.0);
            let mut tris = f.triangles as f32;
            let text = count(f.triangles as usize);
            theme::slider_row(ui, "Triangle budget", &text, &mut tris, 1_000.0..=60_000.0)
                .on_hover_text("Triangles of the main model. Fine relief comes back through the normal map.");
            f.triangles = ((tris / 500.0).round() * 500.0) as u32;
            ui.horizontal(|ui| {
                for &b in f.kind.budgets() {
                    let name = match b {
                        0..=5_000 => "mobile",
                        5_001..=12_000 => "console",
                        12_001..=20_000 => "PC",
                        _ => "hero",
                    };
                    if theme::link(ui, "", &format!("{name} {}k", b / 1000), true).clicked() {
                        f.triangles = b;
                    }
                }
            });
            if f.remesher == Remesher::Lato2 && !sheet {
                let model = a.current(Step::Model).map(|r| studio.runner.library().abs(&a, r));
                if let Some(model) = model {
                    reach_line(ui, studio, &model, f.triangles, ctx);
                }
            }
            ui.add_space(4.0);
            let tw = theme::tile_width(ui, 3);
            ui.horizontal(|ui| {
                theme::tile(ui, tw, "Height", |ui| {
                    ui.add(egui::DragValue::new(&mut f.height_m).range(0.05..=100.0).speed(0.01).suffix(" m"))
                })
                .on_hover_text("The model is scaled to this height and stands on the floor (y = 0), centred.");
                theme::tile(ui, tw, "Pivot", |ui| ui.label(RichText::new("feet").font(theme::medium(14.0))))
                    .on_hover_text("The pivot sits on the floor under the model's centre.");
                theme::tile(ui, tw, "Maps", |ui| {
                    egui::ComboBox::from_id_salt(("gr-tex", &a.id))
                        .width(tw - 20.0)
                        .truncate()
                        .selected_text(format!("{}²", f.texture))
                        .show_ui(ui, |ui| {
                            for t in TEXTURE_SIZES {
                                ui.selectable_value(&mut f.texture, t, format!("{t}²"));
                            }
                        })
                });
            });
            ui.add_space(4.0);
            theme::toggle_row(ui, &mut f.pixel_match, "Pixel Match", "Paint from the pictures themselves, not just the bake", true)
                .on_hover_text(
                    "Paint the model with your picture's own pixels wherever a picture sees it, so faces, text and logos stay exact. \
                 The rest keeps the generated paint, colour-matched.",
                );
            let lods_ok = f.kind == Kind::Prop;
            let mut lods = f.lods && lods_ok;
            theme::toggle_row(
                ui,
                &mut lods,
                "LODs",
                if lods_ok { "3 levels · half the triangles each" } else { "Characters get one level (the rig is made from it)" },
                lods_ok,
            );
            f.lods = lods;
            if theme::fold(ui, "gr-adv", "Advanced", false) {
                theme::toggle_row(
                    ui,
                    &mut f.surface_maps,
                    "Surface maps",
                    "Normal and metal-rough maps. Off: colour only (phones, stylised games)",
                    true,
                );
                ui.add_space(2.0);
                if f.remesher == Remesher::AutoRemesher {
                    let text = if f.adaptivity < 0.05 { "even".to_string() } else { format!("{:.2}", f.adaptivity) };
                    theme::slider_row(ui, "Denser where curved", &text, &mut f.adaptivity, 0.0..=1.0).on_hover_text(
                        "0 lays out even quads (the cleanest edge flow). Higher puts more quads on curved parts and fewer on flat ones.",
                    );
                }
                let mut voxel = f.voxel * 1000.0;
                let text = format!("{:.1} ‰", voxel);
                theme::slider_row(ui, "Clean-up voxel", &text, &mut voxel, 1.0..=10.0).on_hover_text(
                    "Before remeshing, the model is closed up on a voxel grid this fine (per mille of its size). Smaller keeps thin \
                     parts like blades and straps; larger closes more holes and gaps. 3 ‰ is the tested default.",
                );
                f.voxel = (voxel / 1000.0 * 10_000.0).round() / 10_000.0;
                let tw = theme::tile_width(ui, 2);
                ui.horizontal(|ui| {
                    theme::tile(ui, tw, "UV padding", |ui| {
                        ui.horizontal(|ui| {
                            let auto = f.uv_padding == 0;
                            if auto {
                                let by_size = artlab_geo::gameready::padding_for(f.texture);
                                if ui
                                    .add(
                                        egui::Button::new(RichText::new(format!("auto · {by_size} px")).font(theme::medium(13.0)))
                                            .frame(false),
                                    )
                                    .on_hover_text("Picked from the map size (wider on bigger maps). Click to set your own.")
                                    .clicked()
                                {
                                    f.uv_padding = by_size;
                                }
                            } else {
                                ui.add(egui::DragValue::new(&mut f.uv_padding).range(1..=64).suffix(" px"));
                                if ui.small_button("auto").clicked() {
                                    f.uv_padding = 0;
                                }
                            }
                        });
                    });
                    theme::tile(ui, tw, "Calibration retries", |ui| {
                        theme::stepper(ui, &mut f.retries, 0..=3);
                    });
                });
                ui.label(theme::weak(match f.remesher {
                    Remesher::AutoRemesher => {
                        "Retries: the remesher is run again while its quad count misses the budget by more than 20 %; the closest is kept."
                    }
                    Remesher::Lato2 => {
                        "Retries: LATO.2 is run again while its vertex count misses the budget by more than 20 % (about a minute each); none once the model's ceiling is reached."
                    }
                }));
            }
            ui.add_space(4.0);
            let r = egui::Frame::new()
                .stroke(egui::Stroke::new(1.0, *theme::LINE))
                .corner_radius(10)
                .inner_margin(egui::Margin::symmetric(12, 9))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("{}  A spot looks broken? Fix it in Paint", icon::WRENCH)).size(12.5).color(*TEXT2));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(RichText::new(icon::ARROW_RIGHT).color(*ACCENT))
                        });
                    });
                })
                .response
                .interact(Sense::click());
            if r.clicked() {
                studio.workspace = Workspace::Paint;
                let lib = studio.runner.library();
                if let Some(m) = a.current(Step::Model).map(|x| lib.abs(&a, x)) {
                    crate::fix::open(studio, viewer, &a.id, &m);
                }
            }
            if let Some(missing) = needs(studio, f.remesher) {
                ui.label(RichText::new(format!("{}  Needs {missing} (Setup).", icon::WARNING)).size(12.0).color(*WARN));
            }
            let lib = studio.runner.library();
            if a.current(Step::GameReady).is_some()
                && let Some(st) = studio.stale(&a, Step::GameReady)
            {
                ui.label(RichText::new(crate::ui::stale_text(&a, Step::GameReady, st)).size(12.0).color(*WARN));
            }
            if let Some(glb) = a.current(Step::GameReady).map(|r| lib.abs(&a, r))
                && let Some(r) = studio.game_report(&glb)
                && let Some(l0) = r.lods.first()
            {
                let layout = match r.options.remesher {
                    Remesher::AutoRemesher => format!("{:.0} % quads", l0.quad_share * 100.0),
                    Remesher::Lato2 => format!("{} triangles by LATO.2", count(l0.triangles)),
                };
                ui.label(theme::weak(format!(
                    "Current: {} · {:.2} m · {layout} · {} UV islands · made in {}",
                    r.options.kind.label(),
                    r.height_m,
                    l0.uv_charts,
                    duration(r.seconds)
                )));
            }
            super::task_card(ui, studio, &a.id, Step::GameReady);
            super::failure(ui, &a, Step::GameReady);
            studio.game_forms.insert(a.id.clone(), f);
        },
        |ui, studio| {
            let a = studio.selected_asset().cloned();
            let from = a
                .as_ref()
                .and_then(|a| a.step(Step::Model))
                .and_then(|r| r.current_number())
                .map(|c| format!(" · from 3D model v{c}"))
                .unwrap_or_default();
            super::footer_note(ui, &format!("{}{from}", crate::ui::makes(a.as_ref(), Step::GameReady, "Game-ready")));
            let Some(a) = a else {
                theme::run_button(ui, "Make game-ready", "", false);
                return;
            };
            let input = Step::GameReady.input_for(a.want).is_some_and(|s| a.current(s).is_some());
            let idle = studio.active_task(&a.id).is_none() && a.want != Want::Picture;
            let remesher = studio.game_forms.get(&a.id).map(|f| f.remesher).unwrap_or_default();
            if mesher_of(ui, &a.id, remesher) == Mesher::Quick {
                let ok = idle && a.current(Step::Model).is_some();
                let label = if a.current(Step::Finished).is_some() { "Finish again" } else { "Quick finish" };
                let opts = RunOptions { finish_faces: Some(studio.finish_faces), ..Default::default() };
                if crate::ui::run_button(ui, label, super::estimate(studio, Step::Finished, a.want, false, &opts), ok).clicked() {
                    run(studio, &a.id, vec![Step::Finished], opts);
                }
                return;
            }
            let ok = input && needs(studio, remesher).is_none() && idle;
            let game = studio.game_forms.get(&a.id).cloned().map(|f| f.sane());
            let opts = RunOptions { game, ..Default::default() };
            let est = super::estimate(studio, Step::GameReady, a.want, false, &opts);
            if crate::ui::run_button(ui, "Make game-ready", est, ok).clicked() && opts.game.is_some() {
                run(studio, &a.id, vec![Step::GameReady], opts);
            }
        },
    );
}

/// LOD0 · LOD1 · LOD2 · High source, and the Pixel Match report.
pub fn overlay(ctx: &egui::Context, studio: &mut Studio, viewer: &mut ViewerState, central: egui::Rect) {
    let Some(a) = studio.selected_asset().cloned() else { return };
    let lib = studio.runner.library();
    let Some(glb) = a.current(Step::GameReady).map(|r| lib.abs(&a, r)) else { return };
    let dir = glb.parent().unwrap_or(Path::new(".")).to_path_buf();
    let mut choices: Vec<(String, String, PathBuf)> = vec![];
    if a.want == Want::Props {
        choices.push(("All".into(), "LOD0".into(), glb.clone()));
        if let Some(r) = studio.sheet_report(&glb) {
            for p in &r.props {
                if let Some(l) = p.lods.first() {
                    choices.push((crate::ui::truncate(&p.name, 12), count(l.triangles), dir.join(&p.folder).join(&l.file)));
                }
            }
        }
    } else if let Some(r) = studio.game_report(&glb) {
        for (k, l) in r.lods.iter().enumerate() {
            choices.push((format!("LOD{k}"), count(l.triangles), dir.join(&l.file)));
        }
    } else {
        choices.push(("LOD0".into(), String::new(), glb.clone()));
    }
    if let Some(m) = a.current(Step::Model).map(|r| lib.abs(&a, r)) {
        choices.push(("High".into(), "source".into(), m));
    }
    let mut pick = None;
    super::top_left(ctx, "lods", central, |ui| {
        // As many chips as fit beside the stats; the rest (a sheet's props) in a menu.
        let fit = (((central.width() - 130.0 - super::STATS_WIDTH) / 104.0).floor() as usize).clamp(2, 6);
        ui.horizontal(|ui| {
            for (title, sub, p) in choices.iter().take(fit) {
                let on = viewer.showing.as_deref() == Some(p.as_path());
                if super::version_chip(ui, on, title, sub).clicked() {
                    pick = Some(p.clone());
                }
            }
            if choices.len() > fit {
                let rest = &choices[fit..];
                let shown = rest.iter().find(|(_, _, p)| viewer.showing.as_deref() == Some(p.as_path()));
                let label = shown.map(|(t, _, _)| t.clone()).unwrap_or_else(|| format!("+{} more", rest.len()));
                egui::ComboBox::from_id_salt("lods-more").selected_text(label).width(110.0).show_ui(ui, |ui| {
                    for (title, sub, p) in rest {
                        if ui.selectable_label(viewer.showing.as_deref() == Some(p.as_path()), format!("{title}  ·  {sub}")).clicked() {
                            pick = Some(p.clone());
                        }
                    }
                });
            }
        });
    });
    if let Some(p) = pick {
        viewer.hold_camera = true;
        viewer.show(Some(p));
    }
    // The Pixel Match report of the level on screen.
    let Some(r) = studio.game_report(&glb) else { return };
    let on = viewer.showing.as_ref().and_then(|s| r.lods.iter().find(|l| dir.join(&l.file) == *s)).or(r.lods.first());
    let Some(pm) = on.and_then(|l| l.pixel_match.clone()) else { return };
    // Beside the look bar while there is room, else above it.
    let up = if central.width() < 1000.0 { 76.0 } else { 48.0 };
    egui::Area::new("pixel-match".into()).fixed_pos(central.left_bottom() + vec2(16.0, -up)).pivot(egui::Align2::LEFT_BOTTOM).show(
        ctx,
        |ui| {
            theme::float().show(ui, |ui| {
                ui.set_min_width(200.0);
                ui.label(RichText::new("Pixel Match report").font(theme::medium(13.0)).color(*TEXT));
                egui::Grid::new("pm").num_columns(2).spacing([12.0, 3.0]).show(ui, |ui| {
                    for v in &pm.views {
                        ui.label(RichText::new(view_name(&v.name)).size(12.0).color(*TEXT3));
                        let fit = v.align.as_ref().map(|al| format!("fit {:.2} · ", al.iou_after)).unwrap_or_default();
                        ui.label(RichText::new(format!("{fit}trusted {:.0}%", v.trusted * 100.0)).size(12.0).color(*TEXT2));
                        ui.end_row();
                    }
                });
                let trust = std::fs::read_dir(&dir)
                    .ok()
                    .and_then(|d| d.flatten().map(|e| e.path()).find(|p| p.to_string_lossy().ends_with("-trust.png")));
                if let Some(t) = trust
                    && theme::link(ui, "", "Show trust map", true)
                        .on_hover_text("Where the picture's own pixels were used (white)")
                        .clicked()
                {
                    open_path(&t);
                }
            });
        },
    );
}

/// "view_090.png" → "left": the turntable's views by azimuth (docs/four-views.md).
fn view_name(file: &str) -> String {
    let az: Option<u32> = file.trim_start_matches("view_").split('.').next().and_then(|n| n.parse().ok());
    match az {
        Some(0) => "front".into(),
        Some(90) => "left".into(),
        Some(180) => "back".into(),
        Some(270) => "right".into(),
        _ => file.trim_end_matches(".png").to_string(),
    }
}

const FACE_BUDGETS: [u32; 7] = [5_000, 10_000, 20_000, 30_000, 50_000, 100_000, 200_000];

/// The old quick finish (post-replay decimation), the third remesher choice: the model rebuilt at a triangle count
/// with a fresh texture. The footer's button runs it.
fn quick_finish(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, a: &artlab_core::Asset) {
    let lib = studio.runner.library();
    let had = a.current(Step::Finished).map(|r| lib.abs(a, r));
    ui.label(theme::weak(
        "The model decimated to a triangle count with a fresh texture: triangles only, no LODs, no rebuilt layout. \
         The fallback while no remesher is installed.",
    ));
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt(("faces", &a.id))
            .width(120.0)
            .selected_text(format!("{} triangles", count(studio.finish_faces as usize)))
            .show_ui(ui, |ui| {
                for f in FACE_BUDGETS {
                    ui.selectable_value(&mut studio.finish_faces, f, format!("{} triangles", count(f as usize)));
                }
            });
        if let Some(p) = &had {
            crate::ui::show_button(ui, viewer, p);
        }
    });
}

/// Quads, LATO.2's triangles or the quick finish.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mesher {
    Quads,
    Triangles,
    Quick,
}

fn mesher_key(asset: &str) -> egui::Id {
    egui::Id::new(("gr-quick", asset))
}

/// The choice on screen: Quick finish is remembered per asset for the session (it isn't a Game-ready option), the
/// other two come from the form.
fn mesher_of(ui: &egui::Ui, asset: &str, remesher: Remesher) -> Mesher {
    if ui.data(|d| d.get_temp::<bool>(mesher_key(asset))).unwrap_or(false) {
        return Mesher::Quick;
    }
    match remesher {
        Remesher::AutoRemesher => Mesher::Quads,
        Remesher::Lato2 => Mesher::Triangles,
    }
}

fn set_mesher(ui: &egui::Ui, asset: &str, m: Mesher) {
    ui.data_mut(|d| d.insert_temp(mesher_key(asset), m == Mesher::Quick));
}

/// Whether Quick finish is picked for `asset` (kept in egui's memory); `set` picks or drops it.
pub(crate) fn quick(ctx: &egui::Context, asset: &str, set: Option<bool>) -> bool {
    ctx.data_mut(|d| {
        let was = d.get_temp::<bool>(mesher_key(asset)).unwrap_or(false);
        if let Some(on) = set {
            d.insert_temp(mesher_key(asset), on);
        }
        was
    })
}

fn lato_ready(studio: &Studio) -> bool {
    studio.ready(LATO2.id) && studio.ready(LATO2_ENGINE.id)
}

/// What the chosen remesher still needs from Setup.
fn needs(studio: &Studio, remesher: Remesher) -> Option<&'static str> {
    match remesher {
        Remesher::AutoRemesher => (!studio.ready(AUTOREMESHER.id)).then_some("AutoRemesher"),
        Remesher::Lato2 => (!lato_ready(studio)).then_some("LATO.2 and its engine"),
    }
}

/// How big a mesh LATO.2 can make of this model (docs/game-ready.md#triangles-with-lato2): above its ceiling a bigger budget changes
/// nothing.
fn reach_line(ui: &mut egui::Ui, studio: &mut Studio, model: &Path, budget: u32, ctx: &egui::Context) {
    match studio.lato_reach(model, ctx) {
        None => {
            ui.label(theme::weak("Working out how big LATO.2 can go on this model…"));
        }
        Some(Err(e)) => {
            ui.label(theme::weak(format!("Couldn't work out LATO.2's reach on this model: {e}")));
        }
        Some(Ok(r)) => {
            let reach = r.triangles();
            let how = if r.measured { "measured".to_string() } else { "estimated".to_string() };
            let limit = if r.at_model_limit() { " (LATO.2's own limit)" } else { "" };
            ui.label(theme::dim(format!("LATO.2 reaches about {} triangles on this model{limit} · {how}", count(reach as usize))))
                .on_hover_text(
                    "Whatever it is asked, LATO.2 stops at about 6,000–7,000 vertices (two triangles each) on most models, and \
                     never connects more than 10,000. A run that hits the ceiling measures it for this model.",
                );
            if budget > reach + reach / 20 {
                ui.label(
                    RichText::new(format!(
                        "{}  The budget is above that: you'll get about {} triangles.",
                        icon::WARNING,
                        count(reach as usize)
                    ))
                    .size(12.0)
                    .color(*WARN),
                );
            }
        }
    }
}
