//! Model (docs/studio-ui.md): one picture or four views, 3D detail, refine (Hi3D or Direct3D-V3), UltraTex retexture, hero face, seed and
//! guidance; the version strip over the viewer. Prop sheets also split into their props here.

use std::path::Path;

use artlab_core::Asset;
use artlab_core::plan::{Step, Want};
use artlab_core::settings::{Cleanup, ModelEngine, ModelRes, RefineEngine};
use artlab_engines::catalog::{D3V3, D3V3_ENGINE, HI3D, HI3D_ENGINE, PIXAL3D_MV, REALESRGAN, SD_VULKAN, ULTRATEX, VECSHAPE, WTIVO_ENGINE};
use artlab_engines::ultratex;
use artlab_pipeline::RunOptions;
use artlab_pipeline::timings::{Basis, Estimate};
use bevy_egui::egui;
use egui::{RichText, Sense, vec2};

use crate::state::{Studio, Workspace};
use crate::theme::{self, ACCENT, CARD, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::ui::{about, count, random_seed, run, thumb};
use crate::viewer::ViewerState;

fn engine_ready(studio: &Studio, engine: RefineEngine) -> bool {
    match engine {
        RefineEngine::Hi3d => studio.ready(HI3D.id) && studio.ready(HI3D_ENGINE.id),
        RefineEngine::D3v3 => studio.ready(D3V3.id) && studio.ready(D3V3_ENGINE.id),
    }
}

/// Whether the chosen refine engine is installed.
fn refine_ready(studio: &Studio) -> bool {
    engine_ready(studio, studio.refine_engine)
}

/// The refine engine's options for a run at `grid`.
fn refine_options(studio: &Studio, grid: u32) -> RunOptions {
    RunOptions {
        refine: true,
        res: Some(grid),
        refine_faces: Some(studio.refine_faces),
        refine_engine: Some(studio.refine_engine),
        ..Default::default()
    }
}

/// The grid a refine of a model at 3D detail `detail` runs at: the chosen one, else the model's own detail.
fn refine_grid(studio: &Studio, detail: u32) -> u32 {
    if studio.refine_res == 0 { artlab_engines::hi3d::grid_for(detail) } else { studio.refine_res }
}

/// `est` in words, or `range` while only artlab's own guess is there: the times vary with the model, and one number
/// would promise too much.
fn minutes(est: Estimate, range: &str) -> String {
    if est.basis == Basis::Formula { format!("{range} min") } else { about(est.seconds) }
}

/// What a refine at `grid` adds to a build (docs/model-and-refine.md#refine-detail; Direct3D-V3's cascade on the knight
/// 21 s, 3.4 min, 17 min; a bulky model up to twice that; plus ~2 min for Qwen-Image 2.1's normal map).
fn refine_time(studio: &Studio, want: Want, grid: u32) -> String {
    let range = match (studio.refine_engine, grid) {
        (RefineEngine::Hi3d, 0..=512) => "1",
        (RefineEngine::Hi3d, 513..=1024) => "5–20",
        (RefineEngine::Hi3d, _) => "20–40",
        (RefineEngine::D3v3, 0..=512) => "2–3",
        (RefineEngine::D3v3, 513..=1024) => "6–14",
        (RefineEngine::D3v3, _) => "19–62",
    };
    minutes(super::estimate(studio, Step::Model, want, false, &refine_options(studio, grid)), range)
}

fn ultratex_ready(studio: &Studio) -> bool {
    studio.ready(ULTRATEX.id) && studio.ready(SD_VULKAN.id)
}

/// Whether VecShape + Direct3D-V3 can build a model: both weight sets, the engine and UltraTex, which paints it.
fn d3v3_model_ready(studio: &Studio) -> bool {
    studio.ready(VECSHAPE.id) && engine_ready(studio, RefineEngine::D3v3) && ultratex_ready(studio)
}

/// The engine a build uses: VecShape + Direct3D-V3 only from one picture of one subject (it pushes a prop sheet's
/// props together into one scene, docs/model-and-refine.md#the-chain), and only when installed.
fn build_engine(studio: &Studio, four: bool, want: Want) -> ModelEngine {
    if !four && want != Want::Props && studio.model_engine == ModelEngine::D3v3 && d3v3_model_ready(studio) {
        ModelEngine::D3v3
    } else {
        ModelEngine::Pixal3d
    }
}

/// What a VecShape build takes at 3D detail `res` with its parts, in minutes. Measured on ten models (docs/model-and-refine.md#time):
/// VecShape, placing and UVs 3–4 min; Direct3D-V3's fine detail with Qwen-Image 2.1's normal map 4–19 min
/// at 1024 (19–62 at 1536); UltraTex's two passes 5–27 min (slower the more of the picture the subject fills).
fn d3v3_model_time(res: u32, detail: bool, paint: bool) -> String {
    let mut t = (3, 4);
    for (on, (lo, hi)) in [(detail, fine_detail_time(res)), (paint, (5, 27))] {
        if on {
            t = (t.0 + lo, t.1 + hi);
        }
    }
    format!("{}–{}", t.0, t.1)
}

/// Direct3D-V3's fine detail in a VecShape build, with its normal map: minutes, low and high.
fn fine_detail_time(res: u32) -> (u32, u32) {
    if res >= 1536 { (19, 62) } else { (4, 19) }
}

/// How long the Model form's build takes, without the refine and hero face queued after it.
fn build_time(studio: &Studio, four: bool, want: Want) -> Estimate {
    super::estimate(studio, Step::Model, want, four, &model_opts(studio, four, want))
}

/// The Model form's build time for a VecShape build, in words.
fn vecshape_time(studio: &Studio, want: Want) -> String {
    minutes(build_time(studio, false, want), &d3v3_model_time(studio.model_res, studio.vecshape_detail, studio.vecshape_paint))
}

/// How long retexture takes (both passes and the model loads; docs/textures.md#dropping-the-background).
fn texture_time(studio: &Studio, want: Want, px: u32) -> String {
    let range = match px {
        512 => "~7",
        1024 => "~8",
        _ => "~45",
    };
    minutes(super::estimate(studio, Step::Model, want, false, &texture_options(px)), range)
}

fn texture_options(px: u32) -> RunOptions {
    RunOptions { texture: true, res: Some(px), ..Default::default() }
}

pub fn panel(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context) {
    theme::workspace_panel(
        ui,
        studio,
        icon::CUBE,
        "Build 3D model",
        crate::ui::DETAIL_HELP,
        |ui, studio| {
            let Some(a) = studio.selected_asset().cloned() else {
                super::needs_asset(ui, "Pick an asset on the right.");
                return;
            };
            if a.want == Want::Picture {
                from_picture_form(ui, studio, ctx, &a);
                return;
            }
            let lib = studio.runner.library();
            let mv = studio.ready(PIXAL3D_MV.id);
            let sheet = a.want == Want::Props;
            if !sheet {
                let mut four = studio.model_form.four_views && mv;
                theme::segmented_enabled(ui, &mut four, &[(false, "One picture", ""), (true, "Four views", "")], &|v| {
                    (v && !mv).then_some("Needs the multi-view weights (Setup)")
                });
                studio.model_form.four_views = four;
            }
            // The pictures it is built from.
            let four = studio.model_form.four_views && mv && !sheet;
            let back = a.current(Step::Back).map(|r| lib.abs(&a, r));
            theme::section(ui, "Input");
            let mut pics: Vec<(&str, Option<std::path::PathBuf>)> = vec![];
            let front = match &back {
                Some(b) if four => {
                    Some(artlab_pipeline::front_in_use(b, &a.current(Step::Cutout).map(|r| lib.abs(&a, r)).unwrap_or_default()))
                }
                _ => a.current(Step::Cutout).map(|r| lib.abs(&a, r)),
            };
            pics.push(("Front", front));
            if four {
                pics.push(("Left", back.as_ref().map(|b| artlab_pipeline::side_view(b, artlab_pipeline::Side::Left))));
                pics.push(("Back", back.clone()));
                pics.push(("Right", back.as_ref().map(|b| artlab_pipeline::side_view(b, artlab_pipeline::Side::Right))));
            }
            let n = pics.len().max(4) as f32;
            let side = (ui.available_width() - (n - 1.0) * 6.0) / n;
            let mut open_views = false;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                for (name, p) in &pics {
                    let (r, resp) = ui.allocate_exact_size(vec2(side, side * 1.15), Sense::click());
                    ui.painter().rect_filled(r, 8, *CARD);
                    match p.as_deref().filter(|p| p.is_file()).and_then(|p| thumb(ctx, &mut studio.textures, p, 192)) {
                        Some(t) => {
                            crate::ui::picture_in(ui, &t, r.shrink2(vec2(4.0, 10.0)).translate(vec2(0.0, -6.0)), false);
                        }
                        None => {
                            ui.painter().text(
                                r.center(),
                                egui::Align2::CENTER_CENTER,
                                "drawn first",
                                egui::FontId::proportional(10.5),
                                *TEXT3,
                            );
                        }
                    }
                    ui.painter().text(
                        r.left_bottom() + vec2(6.0, -4.0),
                        egui::Align2::LEFT_BOTTOM,
                        *name,
                        egui::FontId::proportional(10.5),
                        *TEXT2,
                    );
                    if resp.on_hover_text("Open Views").clicked() && four {
                        open_views = true;
                    }
                }
            });
            if four {
                let v = a.step(Step::Back).and_then(|r| r.current_number()).map(|c| format!("from Views v{c}  {}", icon::ARROW_RIGHT));
                let txt = v.unwrap_or_else(|| {
                    let est = super::estimate(studio, Step::Back, a.want, true, &model_opts(studio, four, a.want));
                    format!("the views are drawn first ({})  {}", about(est.seconds), icon::ARROW_RIGHT)
                });
                if theme::link(ui, "", &txt, true).clicked() {
                    open_views = true;
                }
            }
            if open_views {
                studio.workspace = Workspace::Views;
            }

            theme::section(ui, "Engine");
            // One picture with VecShape + Direct3D-V3 installed: the choice (VecShape + Direct3D-V3 by default since its blind A/B,
            // docs/model-and-refine.md#vecshape--direct3d-v3).
            let d3_ok = d3v3_model_ready(studio);
            if d3_ok && !four && !sheet {
                let mut e = studio.model_engine;
                theme::segmented(ui, &mut e, &[(ModelEngine::Pixal3d, "Pixal3D", ""), (ModelEngine::D3v3, "VecShape", "")]);
                studio.model_engine = e;
            }
            let engine = build_engine(studio, four, a.want);
            theme::card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(RichText::new(icon::CUBE_FOCUS).size(20.0).color(*ACCENT));
                    ui.vertical(|ui| match engine {
                        ModelEngine::Pixal3d => {
                            ui.label(RichText::new("Pixal3D  ·  Vulkan").font(theme::medium(13.5)));
                            let est = build_time(studio, four, a.want);
                            ui.label(theme::weak(format!("Best shape from pictures  ·  {}", about(est.seconds)))).on_hover_text(est.why());
                        }
                        ModelEngine::D3v3 => {
                            // One name whatever the switches below say, as Pixal3D's card with Refine detail.
                            ui.label(RichText::new("VecShape  ·  Vulkan").font(theme::medium(13.5)));
                            ui.label(theme::weak(format!("Shape from one picture  ·  {}", vecshape_time(studio, a.want)))).on_hover_text(
                                "VecShape makes the shape from the cut-out, Direct3D-V3 adds the picture's small details at \
                                 the 3D detail you pick (1024, or 1536 for High), UltraTex paints it. Both of the last two can be \
                                 turned off below. One picture only; no \
                                 Quick finish or Skins for these models (they need Pixal3D's own data).",
                            );
                        }
                    });
                });
            });
            if engine == ModelEngine::Pixal3d && studio.model_engine == ModelEngine::D3v3 && d3_ok && (four || sheet) {
                ui.label(theme::weak(if sheet {
                    "Prop sheets are built by Pixal3D: VecShape makes one subject."
                } else {
                    "Four views are built by Pixal3D: VecShape takes one picture."
                }));
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label("3D detail");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(theme::weak(format!("grid {}", shown_grid(studio, engine))))
                });
            });
            detail_and_refine(ui, studio, engine == ModelEngine::D3v3);
            let hr = refine_ready(studio);
            if a.want == Want::Character {
                let up = studio.ready(REALESRGAN.id);
                let mut hero = studio.model_form.hero && up;
                theme::toggle_row(
                    ui,
                    &mut hero,
                    "Hero face",
                    if up { "Rebuild the head at full detail · +13 min" } else { "Needs the Real-ESRGAN upscaler (Setup)" },
                    up,
                )
                .on_hover_text("Build the head again from an enlarged crop of the picture and graft it on: sharper eyes and paint.");
                studio.model_form.hero = hero;
            }
            // Refine or hero face on the model as it is, without building a new one.
            if let Some(cur) = a.current(Step::Model).map(|r| lib.abs(&a, r)) {
                let busy = studio.active_task(&a.id).is_some();
                let v = a.step(Step::Model).and_then(|r| r.current_number()).unwrap_or(1);
                let detail = studio.model_detail(&cur);
                let has = detail.as_ref().map_or(1024, |d| d.grid());
                let grid = refine_grid(studio, has);
                ui.horizontal_wrapped(|ui| {
                    ui.label(theme::weak(format!("On v{v} now:")));
                    if theme::link(ui, icon::SPARKLE, "refine", hr && !busy)
                        .on_hover_text(format!(
                            "Refine detail with {} on the current model at {grid} (a new version) · {}",
                            studio.refine_engine.label(),
                            refine_time(studio, a.want, grid)
                        ))
                        .clicked()
                    {
                        let o = refine_options(studio, grid);
                        run(studio, &a.id, vec![Step::Model], o);
                    }
                    let tr = ultratex_ready(studio);
                    let px = studio.texture_px;
                    if theme::link(ui, icon::PALETTE, "retexture", tr && !busy)
                        .on_hover_text(if tr {
                            format!(
                                "Paint the model again with UltraTex from the picture: clean colours without baked light, \
                                 and metal and roughness (a new version, the shape stays) · {px} per view, {}",
                                texture_time(studio, a.want, px)
                            )
                        } else {
                            "Needs UltraTex (Setup)".into()
                        })
                        .clicked()
                    {
                        run(studio, &a.id, vec![Step::Model], texture_options(px));
                    }
                    if a.want == Want::Character {
                        let can = studio.ready(REALESRGAN.id) && !detail.as_ref().is_some_and(|d| d.hero) && !busy;
                        if theme::link(ui, icon::SMILEY, "hero face", can)
                            .on_hover_text("Hero face on the current model (a new version)")
                            .clicked()
                        {
                            run(studio, &a.id, vec![Step::Model], RunOptions { hero: true, ..Default::default() });
                        }
                    }
                    if theme::link(ui, icon::WRENCH, "fix a spot", !busy)
                        .on_hover_text("Fill, smooth or repaint spots on the model (Paint)")
                        .clicked()
                    {
                        studio.workspace = Workspace::Paint;
                        crate::fix::open(studio, viewer, &a.id, &cur);
                    }
                    let open = studio.straighten.as_ref().is_some_and(|f| f.asset == a.id && f.model == cur);
                    if theme::link(ui, icon::ANGLE, "straighten", !busy && !open)
                        .on_hover_text("Stand the model up when it came out tipped (a picture taken from above or below)")
                        .clicked()
                    {
                        open_straighten(studio, viewer, &a.id, &cur);
                    }
                });
                straighten_card(ui, studio, viewer, &a.id, &cur, busy);
                if hr && grid < has {
                    ui.label(
                        RichText::new(format!(
                            "{}  Refine grid {grid} is coarser than this {has} model: the refined shape would lose relief.",
                            icon::WARNING
                        ))
                        .size(12.0)
                        .color(*WARN),
                    );
                }
            }

            if theme::fold(ui, "model-adv", "Advanced", true) {
                let tw = theme::tile_width(ui, 3);
                let f = &mut studio.model_form;
                ui.horizontal(|ui| {
                    theme::tile(ui, tw, "Seed", |ui| {
                        ui.horizontal(|ui| {
                            if ui
                                .add(
                                    egui::Button::new(RichText::new(icon::SHUFFLE).color(if f.fixed_seed { *TEXT3 } else { *ACCENT }))
                                        .frame(false),
                                )
                                .on_hover_text("Random seed / your own")
                                .clicked()
                            {
                                f.fixed_seed = !f.fixed_seed;
                            }
                            if f.fixed_seed {
                                ui.add(egui::DragValue::new(&mut f.seed).range(0..=u32::MAX as u64));
                            } else {
                                ui.label(RichText::new("random").font(theme::medium(12.5)));
                            }
                        });
                    });
                    theme::tile(ui, tw, "Guidance", |ui| {
                        ui.add(egui::DragValue::new(&mut f.gss).range(1.0..=20.0).speed(0.1).fixed_decimals(1))
                    })
                    .on_hover_text("Shape guidance: higher keeps thin parts like blades; too high detaches them. 10 works well.");
                    let name = |r: u32| if r == 0 { "auto".to_string() } else { r.to_string() };
                    theme::tile(ui, tw, "Refine grid", |ui| {
                        egui::ComboBox::from_id_salt("refine-res")
                            .width(tw - 20.0)
                            .truncate()
                            .selected_text(name(studio.refine_res))
                            .show_ui(ui, |ui| {
                                for r in std::iter::once(0).chain(artlab_engines::hi3d::RESOLUTIONS) {
                                    ui.selectable_value(&mut studio.refine_res, r, name(r));
                                }
                            })
                    })
                    .response
                    .on_hover_text("The refine grid. \"Auto\" refines at the model's own 3D detail; a coarser grid loses relief.");
                });
                ui.horizontal(|ui| {
                    let faces = |f: u32| crate::ui::count(f as usize);
                    theme::tile(ui, tw, "Refine faces", |ui| {
                        egui::ComboBox::from_id_salt("refine-faces")
                            .width(tw - 20.0)
                            .truncate()
                            .selected_text(faces(studio.refine_faces))
                            .show_ui(ui, |ui| {
                                for f in artlab_engines::hi3d::FACE_CHOICES {
                                    ui.selectable_value(&mut studio.refine_faces, f, faces(f));
                                }
                            })
                            .response
                    })
                    .on_hover_text(
                        "Faces of the refined mesh. 1 M is Hi3D's own; 2 M keeps the finest relief at 1536, 400k makes a \
                         smaller file. Game-ready makes its own low-poly mesh either way.",
                    );
                    // Both engines installed: the choice (Direct3D-V3 by default since docs/model-and-refine.md#the-switches).
                    if engine_ready(studio, RefineEngine::Hi3d) && engine_ready(studio, RefineEngine::D3v3) {
                        theme::tile(ui, tw, "Refine engine", |ui| {
                            egui::ComboBox::from_id_salt("refine-engine")
                                .width(tw - 20.0)
                                .truncate()
                                .selected_text(studio.refine_engine.label())
                                .show_ui(ui, |ui| {
                                    for e in RefineEngine::ALL {
                                        ui.selectable_value(&mut studio.refine_engine, e, e.label());
                                    }
                                })
                                .response
                        })
                        .on_hover_text(
                            "Which model refines the shape. Hi3D v1.0, or Direct3D-V3 1.1 (DreamTechAI), which follows the \
                             picture's small details closely: buckles, belt holes, faces.",
                        );
                    } else if !engine_ready(studio, studio.refine_engine) {
                        // Only one installed: that one.
                        if let Some(e) = RefineEngine::ALL.into_iter().find(|e| engine_ready(studio, *e)) {
                            studio.refine_engine = e;
                        }
                    }
                    if !ultratex_ready(studio) {
                        return;
                    }
                    theme::tile(ui, tw, "Texture views", |ui| {
                        egui::ComboBox::from_id_salt("texture-px")
                            .width(tw - 20.0)
                            .truncate()
                            .selected_text(studio.texture_px.to_string())
                            .show_ui(ui, |ui| {
                                for px in ultratex::VIEW_SIZES {
                                    ui.selectable_value(&mut studio.texture_px, px, px.to_string());
                                }
                            })
                            .response
                    })
                    .on_hover_text("Retexture: pixels per view UltraTex paints (six views)");
                });
                ui.horizontal(|ui| {
                    ui.label(theme::dim("Custom 3D detail"));
                    crate::ui::detail_picker(ui, ("res", &a.id), &mut studio.model_res);
                });
                ui.add_space(4.0);
                // Flow steps, texture size and clean-up are Pixal3D's.
                if engine == ModelEngine::Pixal3d {
                    let f = &mut studio.model_form;
                    let mut shape = f.shape_steps as f32;
                    theme::slider_row(ui, "Shape steps", &f.shape_steps.to_string(), &mut shape, 4.0..=40.0).on_hover_text(
                        "Flow steps of the structure and the shape. 12 is Pixal3D's own; fewer is faster and rougher (8 steps: \
                     −18 % time, a face came out worse), more takes longer.",
                    );
                    f.shape_steps = shape.round() as u32;
                    let mut tex = f.texture_steps as f32;
                    theme::slider_row(ui, "Texture steps", &f.texture_steps.to_string(), &mut tex, 4.0..=40.0)
                        .on_hover_text("Flow steps of the paint. 12 is Pixal3D's own.");
                    f.texture_steps = tex.round() as u32;
                    let tw = theme::tile_width(ui, 2);
                    ui.horizontal(|ui| {
                        theme::tile(ui, tw, "Texture", |ui| {
                            egui::ComboBox::from_id_salt("model-atlas")
                                .width(tw - 20.0)
                                .truncate()
                                .selected_text(format!("{}²", f.atlas))
                                .show_ui(ui, |ui| {
                                    for t in [1024, 2048, 4096] {
                                        ui.selectable_value(&mut f.atlas, t, format!("{t}²"));
                                    }
                                })
                                .response
                                .on_hover_text("The full-detail model's texture. Game-ready bakes its own maps at their own size.")
                        });
                        if theme::link(
                            ui,
                            icon::ARROW_COUNTER_CLOCKWISE,
                            "engine defaults",
                            (f.shape_steps, f.texture_steps, f.atlas) != (12, 12, 2048),
                        )
                        .clicked()
                        {
                            (f.shape_steps, f.texture_steps, f.atlas) = (12, 12, 2048);
                        }
                    });
                    let wt_engine = studio.ready(WTIVO_ENGINE.id);
                    let wt_ok = wt_engine && raw_dump_engine(studio);
                    let f = &mut studio.model_form;
                    let wanted = f.cleanup;
                    ui.horizontal(|ui| {
                        theme::tile(ui, tw, "Clean-up", |ui| {
                            egui::ComboBox::from_id_salt("model-cleanup")
                                .width(tw - 20.0)
                                .truncate()
                                .selected_text(effective_cleanup(f.cleanup, wt_ok).label())
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut f.cleanup, Cleanup::Pixal3d, Cleanup::Pixal3d.label())
                                        .on_hover_text("Pixal3D's own: fills small holes and smooths the surface by remeshing it twice.");
                                    ui.add_enabled_ui(wt_engine, |ui| {
                                        ui.selectable_value(&mut f.cleanup, Cleanup::Watertight, Cleanup::Watertight.label())
                                    })
                                    .response
                                    .on_disabled_hover_text(
                                        "Needs wtivo-cli, which comes with artlab but isn't in this copy (Setup › Engines).",
                                    );
                                })
                                .response
                        })
                        .on_hover_text(
                            "Watertight (the default) closes the model into one piece with no cracks or inner sheets and keeps \
                         finer relief; it was rated as good or better on 10 of 11 models. ~10–30 s to close, \
                         and the simplifying after it is quicker, so the whole build is faster.",
                        );
                    });
                    if wanted == Cleanup::Watertight && !wt_ok {
                        let what = if wt_engine {
                            "artlab's pixal3d.cpp, not one of your own (Setup › Engines)"
                        } else {
                            "wtivo-cli, which is missing (Setup › Engines)"
                        };
                        ui.label(
                            RichText::new(format!(
                                "{}  The watertight clean-up needs {what}. Until then models get Pixal3D's own.",
                                icon::WARNING
                            ))
                            .size(12.0)
                            .color(*WARN),
                        );
                    }
                    let f = &studio.model_form;
                    if (f.shape_steps, f.texture_steps) != (12, 12) && !flow_steps_engine(studio) {
                        ui.label(
                            RichText::new(format!(
                                "{}  Your own pixal3d.cpp ignores step counts. Setup › Engines goes back to artlab's.",
                                icon::WARNING
                            ))
                            .size(12.0)
                            .color(*WARN),
                        );
                    }
                }
            }

            if sheet {
                props_section(ui, studio, viewer, &a);
            }
            // About the model on screen.
            if let Some(cur) = a.current(Step::Model).map(|r| lib.abs(&a, r)) {
                if let Some(st) = studio.stale(&a, Step::Model) {
                    ui.label(RichText::new(crate::ui::stale_text(&a, Step::Model, st)).size(12.0).color(*WARN));
                }
                if let Some(r) = studio.views_report(&cur) {
                    views_note(ui, &r);
                }
            }
            super::task_card(ui, studio, &a.id, Step::Model);
            super::failure(ui, &a, Step::Model);
        },
        |ui, studio| {
            let a = studio.selected_asset().cloned();
            let mut note = crate::ui::makes(a.as_ref(), Step::Model, "3D model");
            if studio.model_form.refine && refine_ready(studio) {
                note += " · then refined";
            }
            super::footer_note(ui, &note);
            let Some(a) = a else {
                theme::run_button(ui, "Build 3D model", "", false);
                return;
            };
            if a.want == Want::Picture {
                from_picture_footer(ui, studio, &a);
                return;
            }
            let four = studio.model_form.four_views && studio.ready(PIXAL3D_MV.id) && a.want != Want::Props;
            let need_views = four && a.current(Step::Back).is_none();
            let d3v3 = build_engine(studio, four, a.want) == ModelEngine::D3v3;
            let mut est = build_time(studio, four, a.want);
            if need_views {
                est = est.plus(super::estimate(studio, Step::Back, a.want, true, &model_opts(studio, four, a.want)));
            }
            if studio.model_form.refine && refine_ready(studio) && !d3v3 {
                est = est.plus(refine_estimate(studio, a.want));
            }
            if studio.model_form.hero && a.want == Want::Character {
                est = est.plus(super::estimate(studio, Step::Model, a.want, false, &RunOptions { hero: true, ..Default::default() }));
            }
            let ok = a.want != Want::Picture && a.current(Step::Cutout).is_some() && studio.active_task(&a.id).is_none();
            if crate::ui::run_button(ui, "Build 3D model", est, ok).clicked() {
                build(studio, &a, four, need_views);
            }
        },
    );
}

fn build(studio: &mut Studio, a: &Asset, four: bool, need_views: bool) {
    let f = &studio.model_form;
    let again = a.current(Step::Model).is_some();
    let seed = if f.fixed_seed { Some(f.seed) } else { again.then(random_seed) };
    let gss = (f.gss - studio.runner.settings().model.gss).abs().gt(&1e-3).then_some(f.gss);
    let d3v3 = build_engine(studio, four, a.want) == ModelEngine::D3v3;
    let (refine, hero) = (f.refine && refine_ready(studio) && !d3v3, f.hero && a.want == Want::Character && studio.ready(REALESRGAN.id));
    let steps = if need_views { vec![Step::Back, Step::Model] } else { vec![Step::Model] };
    let opts = RunOptions { seed, gss, ..model_opts(studio, four, a.want) };
    if !run(studio, &a.id, steps, opts) {
        return;
    }
    after_build(studio, &a.id, refine, hero);
}

/// How long the refine queued after a build takes.
fn refine_estimate(studio: &Studio, want: Want) -> Estimate {
    super::estimate(studio, Step::Model, want, false, &refine_options(studio, refine_grid(studio, studio.model_res)))
}

/// The Model form's choices as run options (seed and guidance are the caller's).
fn model_opts(studio: &Studio, four: bool, want: Want) -> RunOptions {
    let f = &studio.model_form;
    RunOptions {
        res: Some(studio.model_res),
        single_view: !four,
        shape_steps: (f.shape_steps != 12).then_some(f.shape_steps),
        texture_steps: (f.texture_steps != 12).then_some(f.texture_steps),
        atlas: (f.atlas != 2048).then_some(f.atlas),
        views: Some(studio.views_form.clone()),
        cleanup: Some(effective_cleanup(f.cleanup, studio.ready(WTIVO_ENGINE.id) && raw_dump_engine(studio))),
        model_engine: Some(build_engine(studio, four, want)),
        refine_faces: (build_engine(studio, four, want) == ModelEngine::D3v3).then_some(studio.refine_faces),
        d3v3_detail: Some(studio.vecshape_detail),
        d3v3_paint: Some(studio.vecshape_paint),
        ..Default::default()
    }
}

/// Refine and hero face, queued after a build.
fn after_build(studio: &mut Studio, asset: &str, refine: bool, hero: bool) {
    if refine {
        let o = refine_options(studio, studio.refine_res);
        run(studio, asset, vec![Step::Model], o);
    }
    if hero {
        run(studio, asset, vec![Step::Model], RunOptions { hero: true, ..Default::default() });
    }
}

/// The grid a build's geometry comes out at: VecShape alone keeps its own 512 grid (docs/model-and-refine.md#the-switches).
fn shown_grid(studio: &Studio, engine: ModelEngine) -> u32 {
    if engine == ModelEngine::D3v3 && !studio.vecshape_detail { artlab_engines::d3v3::STAGES[0] } else { studio.model_res }
}

/// A VecShape build's two parts as switches (docs/model-and-refine.md#the-switches): Direct3D-V3's fine detail (with the 3D detail it ends
/// at) and UltraTex's paint. Both on is the build of the blind A/B.
fn vecshape_parts(ui: &mut egui::Ui, studio: &mut Studio) {
    // 3D detail first and the switch under it, as for Pixal3D; the grid only counts with the switch on (VecShape
    // alone stays at 512), so it is greyed out then.
    let mut pick = if ModelRes::CHOICES.iter().any(|c| c.0 == studio.model_res) { studio.model_res } else { 0 };
    let on = studio.vecshape_detail;
    let changed =
        ui.add_enabled_ui(on, |ui| theme::segmented(ui, &mut pick, &[(1024, "1024  Standard", ""), (1536, "1536  High", "")])).inner;
    if changed {
        studio.model_res = pick;
    }
    ui.add_space(4.0);
    let mut detail = studio.vecshape_detail;
    let (lo, hi) = fine_detail_time(studio.model_res);
    let sub = if detail {
        format!("The picture's small details at grid {} · +{lo}–{hi} min", studio.model_res)
    } else {
        "Off: VecShape's rough shape alone, grid 512".to_string()
    };
    theme::toggle_row(ui, &mut detail, "Refine detail  (Direct3D-V3)", &sub, true).on_hover_text(
        "Direct3D-V3 rebuilds VecShape's shape from a normal map of your picture: buckles, belt holes, faces and hair \
         strands in 3D. Off, the model is VecShape's own shape, quicker but rough (refine it later if you like).",
    );
    studio.vecshape_detail = detail;
    ui.add_space(4.0);
    let mut paint = studio.vecshape_paint;
    let sub = if paint {
        "Colours, metal and roughness from the picture · +5–27 min"
    } else {
        "Off: a grey model; paint it later with retexture"
    };
    theme::toggle_row(ui, &mut paint, "Paint  (UltraTex)", sub, true).on_hover_text(
        "UltraTex paints the model from six views of your picture. Off, the model stays grey; \"retexture\" on its version \
         paints it whenever you like, the same way.",
    );
    studio.vecshape_paint = paint;
}

/// 3D detail (1024 / 1536) and the refine switch; for VecShape, its fine detail and paint switches instead (its build
/// is refined already when fine detail is on).
fn detail_and_refine(ui: &mut egui::Ui, studio: &mut Studio, d3v3: bool) {
    if d3v3 {
        vecshape_parts(ui, studio);
        return;
    }
    let mut res = studio.model_res;
    let custom = !ModelRes::CHOICES.iter().any(|c| c.0 == res);
    let mut pick = if custom { 0 } else { res };
    if theme::segmented(ui, &mut pick, &[(1024, "1024  Standard", ""), (1536, "1536  High", "")]) {
        res = pick;
    }
    studio.model_res = res;
    ui.add_space(4.0);
    let hr = refine_ready(studio);
    let engine = studio.refine_engine;
    let mut refine = studio.model_form.refine && hr;
    let grid = refine_grid(studio, res);
    let t = format!("Second pass for fine relief · {} at {grid}", refine_time(studio, Want::Prop, grid));
    let title = format!("Refine detail  ({})", engine.label());
    let needs = format!("Needs {} (engine and weights, Setup)", engine.label());
    theme::toggle_row(ui, &mut refine, &title, if hr { &t } else { &needs }, hr).on_hover_text(match engine {
        RefineEngine::Hi3d => {
            "Sharpen the shape with Hi3D from your picture after the build: crisper edges, folds and small parts. Powered by Hi3D 1.0."
        }
        RefineEngine::D3v3 => {
            "Sharpen the shape with Direct3D-V3 from your picture after the build: the picture's small details (buckles, \
             belt holes, faces, hair strands) shaped in 3D."
        }
    });
    studio.model_form.refine = refine;
}

// ------------------------------------------------------------------------ from a picture alone

/// A picture on its own (made in Image): building it in 3D starts a new asset from it, the way
/// Make 3D does; the picture itself stays under Pictures.
fn from_picture_form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, a: &Asset) {
    let lib = studio.runner.library();
    let pic = a.current(Step::Picture).map(|r| lib.abs(a, r));
    theme::card().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            if let Some(t) = pic.as_deref().and_then(|p| thumb(ctx, &mut studio.textures, p, 128)) {
                ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(48.0, 48.0)).corner_radius(6));
            }
            ui.vertical(|ui| {
                ui.label(RichText::new(crate::ui::truncate(&a.name, 26)).font(theme::medium(13.5)));
                let v = a.step(Step::Picture).and_then(|r| r.current_number()).map(|c| format!("Picture v{c}"));
                ui.label(theme::weak(v.unwrap_or_else(|| "No picture yet".into())));
            });
        });
    });
    ui.label(theme::weak(
        "A picture on its own. Building it in 3D starts a new asset from this picture (the star in Image picks another); \
         the picture stays under Pictures.",
    ));
    theme::section(ui, "What is it?");
    theme::segmented(
        ui,
        &mut studio.model_form.from_picture,
        &[(Want::Prop, "Prop", "one object"), (Want::Props, "Prop sheet", "split"), (Want::Character, "Character", "rig later")],
    );
    let want = studio.model_form.from_picture;
    if want != Want::Props {
        let mv = studio.ready(PIXAL3D_MV.id);
        let mut four = studio.model_form.four_views && mv;
        theme::segmented_enabled(ui, &mut four, &[(false, "One picture", ""), (true, "Four views", "")], &|v| {
            (v && !mv).then_some("Needs the multi-view weights (Setup)")
        });
        studio.model_form.four_views = four;
    }
    let four = want != Want::Props && studio.model_form.four_views && studio.ready(PIXAL3D_MV.id);
    if !four && want != Want::Props && d3v3_model_ready(studio) {
        theme::section(ui, "Engine");
        let mut e = studio.model_engine;
        theme::segmented(ui, &mut e, &[(ModelEngine::Pixal3d, "Pixal3D", ""), (ModelEngine::D3v3, "VecShape", "")]);
        studio.model_engine = e;
    }
    theme::section(ui, "3D detail");
    detail_and_refine(ui, studio, build_engine(studio, four, want) == ModelEngine::D3v3);
    ui.label(theme::weak("Cut out, views, hero face and the other settings are in their workspaces once the asset exists."));
}

fn from_picture_footer(ui: &mut egui::Ui, studio: &mut Studio, a: &Asset) {
    let want = studio.model_form.from_picture;
    let four = studio.model_form.four_views && studio.ready(PIXAL3D_MV.id) && want != Want::Props;
    let steps =
        artlab_core::plan::stop_after(&artlab_core::plan::plan_with(artlab_core::plan::Have::Picture, want, four), Some(Step::Model));
    let d3v3 = build_engine(studio, four, want) == ModelEngine::D3v3;
    let opts = model_opts(studio, four, want);
    let mut est: Estimate = steps.iter().map(|s| super::estimate(studio, *s, want, four, &opts)).sum();
    if studio.model_form.refine && refine_ready(studio) && !d3v3 {
        est = est.plus(refine_estimate(studio, want));
    }
    super::footer_note(
        ui,
        &format!("A new {} · {}", want.label().to_lowercase(), steps.iter().map(|s| s.label()).collect::<Vec<_>>().join(" › ")),
    );
    let ok = a.current(Step::Picture).is_some();
    if crate::ui::run_button(ui, "Build 3D model", est, ok).clicked() {
        from_picture_build(studio, a, want, four);
    }
}

fn from_picture_build(studio: &mut Studio, a: &Asset, want: Want, four: bool) {
    let lib = studio.runner.library();
    let Some(pic) = a.current(Step::Picture).map(|r| lib.abs(a, r)) else { return };
    let f = &studio.model_form;
    let seed = f.fixed_seed.then_some(f.seed);
    let gss = (f.gss - studio.runner.settings().model.gss).abs().gt(&1e-3).then_some(f.gss);
    let refine = f.refine && refine_ready(studio) && build_engine(studio, four, want) != ModelEngine::D3v3;
    let opts = RunOptions { seed, gss, ..model_opts(studio, four, want) };
    let made =
        studio.runner.create(artlab_core::plan::Have::Picture, want, &a.description, None, Some(&pic), Some(Step::Model), seed, four, opts);
    match made {
        Ok((new, _)) => {
            studio.refresh_assets();
            // The viewer follows the selection (ui::follow_workspace).
            studio.selected = Some(new.id.clone());
            after_build(studio, &new.id, refine, false);
            studio.toast(format!("Building “{}” in 3D: a new {}.", new.name, want.label().to_lowercase()), false);
        }
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}

/// Watertight only when it can run (wtivo-cli and a raw-dump pixal3d.cpp), else Pixal3D's own: the default is
/// watertight, so a studio with programs of its own that can't do it still builds.
fn effective_cleanup(wanted: Cleanup, watertight_ok: bool) -> Cleanup {
    if wanted == Cleanup::Watertight && !watertight_ok { Cleanup::Pixal3d } else { wanted }
}

/// Whether the pixal3d.cpp in use writes the raw decode the watertight clean-up reads (docs/watertight.md).
fn raw_dump_engine(studio: &Studio) -> bool {
    artlab_engines::pixal3d::has_raw_dump(&artlab_engines::catalog::Resolved::new(&studio.runner.settings()))
}

/// Whether the pixal3d.cpp in use reads step counts (docs/model-and-refine.md#pixal3d).
fn flow_steps_engine(studio: &Studio) -> bool {
    artlab_engines::pixal3d::has_flow_steps(&artlab_engines::catalog::Resolved::new(&studio.runner.settings()))
}

/// Where a four-view model's pictures came from, or why it was built from the front alone.
fn views_note(ui: &mut egui::Ui, r: &artlab_pipeline::ViewsReport) {
    let front = if r.front_drawn { "drawn front" } else { "front picture" };
    let warn = |ui: &mut egui::Ui, t: String| {
        ui.label(RichText::new(t).size(12.0).color(*WARN));
    };
    if let Some(same) = r.front_only_second_front {
        warn(
            ui,
            format!(
                "Built from the {front} alone: the back picture is the front drawn again ({:.0} % alike). Draw the back again in Views.",
                same * 100.0
            ),
        );
    } else if let Some(x) = r.front_only_back_agreement {
        warn(
            ui,
            format!(
                "Built from the {front} alone: the back's outline matches only {:.0} % of the front's mirrored. Draw the back again in Views.",
                x * 100.0
            ),
        );
    }
}

/// Model versions: v1 · 1024 · 1 view …, the one in use starred. A click shows and uses it.
pub fn overlay(ctx: &egui::Context, studio: &mut Studio, viewer: &mut ViewerState, central: egui::Rect) {
    let Some(a) = studio.selected_asset().cloned() else { return };
    let Some(rec) = a.step(Step::Model).cloned().filter(|r| !r.versions.is_empty()) else { return };
    let lib = studio.runner.library();
    let infos: Vec<(usize, std::path::PathBuf, String)> = rec
        .versions
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let p = lib.abs(&a, v);
            (i, p.clone(), version_sub(studio, &p))
        })
        .collect();
    let mut pick = None;
    let mut delete = None;
    let mut compare = None;
    let busy = studio.active_task(&a.id).is_some();
    super::top_left(ctx, "model-versions", central, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(icon::CLOCK_COUNTER_CLOCKWISE).color(*TEXT3))
                .on_hover_text("Versions: click one to see it and build on it");
            // The newest versions that fit before the stats on the right (the icon, the compare and trash buttons and the
            // "+N" menu take ~130 px); the older ones in the menu.
            let room = central.width() - 32.0 - super::STATS_WIDTH - 130.0;
            let mut used_w = 0.0;
            let mut start = infos.len();
            while start > 0 {
                let w = super::version_chip_width(&infos[start - 1].2) + ui.spacing().item_spacing.x;
                if start < infos.len() && used_w + w > room {
                    break;
                }
                used_w += w;
                start -= 1;
            }
            if start > 0 {
                let hidden = &infos[..start];
                let shown = hidden.iter().find(|(_, p, _)| viewer.showing.as_deref() == Some(p.as_path()));
                let label = shown.map_or(format!("+{start}"), |(i, _, _)| format!("v{}", rec.number(*i)));
                egui::ComboBox::from_id_salt("model-versions-more").selected_text(label).width(56.0).show_ui(ui, |ui| {
                    for (i, p, sub) in hidden.iter().rev() {
                        let used = if rec.current == Some(*i) { format!("  {}", icon::STAR) } else { String::new() };
                        if ui.selectable_label(false, format!("v{}{used} · {sub}", rec.number(*i))).clicked() {
                            if viewer.compare.is_some() {
                                compare = Some(Some(p.clone()));
                            } else {
                                pick = Some((*i, p.clone()));
                            }
                        }
                    }
                });
            }
            for (i, p, sub) in &infos[start..] {
                let used = rec.current == Some(*i);
                let on = viewer.showing.as_deref() == Some(p.as_path()) || viewer.compare.as_deref() == Some(p.as_path());
                let n = rec.number(*i);
                let mut title = if used { format!("v{n}  {} used", icon::STAR) } else { format!("v{n}") };
                if viewer.compare.as_deref() == Some(p.as_path()) {
                    title += "  · B";
                } else if viewer.compare.is_some() && viewer.showing.as_deref() == Some(p.as_path()) {
                    title += "  · A";
                }
                let r = super::version_chip(ui, on, &title, sub).on_hover_text(if viewer.compare.is_some() {
                    "Click: compare with this one (B)"
                } else {
                    "Show it and build later steps on it"
                });
                if r.clicked() {
                    if viewer.compare.is_some() {
                        compare = Some(Some(p.clone()));
                    } else {
                        pick = Some((*i, p.clone()));
                    }
                }
                r.context_menu(|ui| {
                    if ui.button(format!("{}  Compare with the one on screen", icon::COLUMNS)).clicked() {
                        compare = Some(Some(p.clone()));
                        ui.close();
                    }
                    if ui.add_enabled(!busy, egui::Button::new(format!("{}  Move v{n} to the trash…", icon::TRASH))).clicked() {
                        delete = Some(*i);
                        ui.close();
                    }
                });
            }
            ui.add(egui::Separator::default().vertical());
            let comparing = viewer.compare.is_some();
            let other = infos.iter().rev().find(|(_, p, _)| viewer.showing.as_deref() != Some(p.as_path())).map(|(_, p, _)| p.clone());
            if theme::icon_button(ui, icon::COLUMNS, comparing, "Compare A | B: two versions side by side (then click the version for B)")
                .clicked()
            {
                compare = Some(if comparing { None } else { other });
            }
            let shown = infos.iter().find(|(_, p, _)| viewer.showing.as_deref() == Some(p.as_path())).map(|(i, _, _)| *i);
            if let Some(i) = shown
                && ui
                    .add_enabled(!busy, egui::Button::new(RichText::new(icon::TRASH).size(15.0).color(*TEXT3)).frame(false))
                    .on_hover_text(format!("Move v{} (on screen) to the trash…", rec.number(i)))
                    .clicked()
            {
                delete = Some(i);
            }
        });
    });
    if let Some(c) = compare {
        viewer.compare = c;
    }
    if let Some(i) = delete {
        crate::ui::ask_delete(studio, &a, Some((Step::Model, i)));
    }
    if let Some((i, p)) = pick {
        let mut x = a.clone();
        if rec.current != Some(i)
            && let Err(e) = lib.use_version(&mut x, Step::Model, i)
        {
            studio.toast(format!("{e:#}"), true);
        }
        studio.refresh_assets();
        viewer.show(Some(p));
    }
}

/// Start Straighten on `model`, at the guessed tip (the tightest box about x).
fn open_straighten(studio: &mut Studio, viewer: &mut ViewerState, asset: &str, model: &Path) {
    let guess = match artlab_pipeline::straighten_guess(model) {
        Ok((x, _)) => Some(x),
        Err(e) => {
            studio.toast(format!("Couldn't guess the tilt: {e:#}"), true);
            None
        }
    };
    let (x, z) = (guess.unwrap_or(0.0), 0.0);
    studio.straighten = Some(crate::state::StraightenForm { asset: asset.to_string(), model: model.to_path_buf(), x, z, guess });
    viewer.hold_camera = true;
    viewer.show(Some(model.to_path_buf()));
}

/// Straighten: two angles previewed on the model in the viewer, kept as a new Model version.
fn straighten_card(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, asset: &str, model: &Path, busy: bool) {
    let Some(mut f) = studio.straighten.clone().filter(|f| f.asset == asset) else { return };
    if f.model != model {
        // Another version came in use: start again on it.
        studio.straighten = None;
        return;
    }
    let (mut keep, mut close) = (false, false);
    theme::card().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("{}  Straighten", icon::ANGLE)).font(theme::medium(13.5)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add(egui::Button::new(RichText::new(icon::X).color(*TEXT3)).frame(false)).on_hover_text("Close").clicked() {
                    close = true;
                }
            });
        });
        ui.label(theme::weak(
            "Pixal3D builds the model as the picture's camera saw it, so a picture from above tips it back. The preview \
             turns it; Keep makes a new version, with its pictures' cameras turned too.",
        ));
        let lim = (artlab_geo::sheet::TILT_X_LIMIT, artlab_geo::sheet::TILT_Z_LIMIT);
        theme::slider_row(ui, "Tip forward / back", &format!("{:+.1}°", f.x), &mut f.x, -lim.0..=lim.0)
            .on_hover_text("About the side-to-side axis: positive tips the top towards the front");
        theme::slider_row(ui, "Roll", &format!("{:+.1}°", f.z), &mut f.z, -lim.1..=lim.1)
            .on_hover_text("About the front-to-back axis: positive rolls the top towards the model's right");
        ui.horizontal(|ui| {
            let auto = f.guess.map_or("Auto".to_string(), |g| format!("Auto ({g:+.1}°)"));
            if theme::button(ui, icon::MAGIC_WAND, &auto, true)
                .on_hover_text("The tip with the tightest bounding box, no roll: right for most props, a start for characters")
                .clicked()
            {
                if f.guess.is_none() {
                    f.guess = artlab_pipeline::straighten_guess(model).ok().map(|(x, _)| x);
                }
                (f.x, f.z) = (f.guess.unwrap_or(0.0), 0.0);
            }
            if theme::button(ui, icon::ARROW_COUNTER_CLOCKWISE, "0°", f.x != 0.0 || f.z != 0.0).clicked() {
                (f.x, f.z) = (0.0, 0.0);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let can = !busy && (f.x.abs() >= 0.05 || f.z.abs() >= 0.05);
                if theme::accent_button(ui, icon::CHECK, "Keep", can)
                    .on_hover_text("Save it as a new version of the 3D model; make it game-ready again to use it")
                    .clicked()
                {
                    keep = true;
                }
            });
        });
    });
    // Whole tenths, as the record and the CLI show them.
    (f.x, f.z) = ((f.x * 10.0).round() / 10.0, (f.z * 10.0).round() / 10.0);
    if keep {
        let lib = studio.runner.library();
        match artlab_pipeline::straighten(&lib, asset, f.x, f.z) {
            Ok(rel) => {
                studio.toast(format!("Straightened ({:+.1}°, {:+.1}°): a new 3D model version.", f.x, f.z), false);
                studio.refresh_assets();
                viewer.show(lib.load(asset).ok().map(|a| lib.abs(&a, &rel)));
            }
            Err(e) => studio.toast(format!("Couldn't straighten: {e:#}"), true),
        }
        close = true;
    }
    studio.straighten = if close { None } else { Some(f) };
}

fn version_sub(studio: &mut Studio, glb: &Path) -> String {
    let mut parts = vec![];
    if let Some(d) = studio.model_detail(glb) {
        parts.push(d.used.unwrap_or(d.asked).to_string());
        if d.engine == ModelEngine::D3v3 {
            parts.push(if d.vecshape_alone { "VecShape" } else { "VecShape + Direct3D-V3" }.into());
        }
        if d.unpainted {
            parts.push("grey".into());
        }
        if d.refined.is_some() {
            parts.push(d.refine_engine.label().into());
        }
        if let Some(px) = d.textured {
            parts.push(format!("UltraTex {px}"));
        }
        if d.hero {
            parts.push("hero".into());
        }
        if d.fixed_from.is_some() {
            parts.push("fixed".into());
        }
        if d.straightened.is_some() {
            parts.push("straightened".into());
        }
        if let Some((sh, tx)) = d.flow_steps.filter(|s| *s != (12, 12)) {
            parts.push(if sh == tx { format!("{sh} steps") } else { format!("{sh}/{tx} steps") });
        }
        if let Some(a) = d.atlas.filter(|a| *a != 2048) {
            parts.push(format!("{a}²"));
        }
        if d.cleanup == Cleanup::Watertight {
            parts.push("watertight".into());
        }
    }
    match studio.views_report(glb) {
        Some(v) if v.count() > 1 => parts.push(format!("{} views", v.count())),
        _ => parts.push("1 view".into()),
    }
    parts.join(" · ")
}

/// A sheet's props: split, rename, turn 90°.
fn props_section(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, a: &Asset) {
    theme::section(ui, "Props");
    let lib = studio.runner.library();
    let busy = studio.active_task(&a.id).is_some();
    let Some(glb) = a.current(Step::Split).map(|r| lib.abs(a, r)) else {
        let can = a.current(Step::Model).is_some() && !busy;
        ui.label(theme::weak("The sheet's 3D model is taken apart into one prop per object, read like the picture."));
        if theme::button(ui, icon::SCISSORS, "Split into props", can).clicked() {
            run(studio, &a.id, vec![Step::Split], RunOptions::default());
        }
        return;
    };
    let Some(r) = studio.split_report(&glb) else { return };
    ui.horizontal(|ui| {
        crate::ui::show_button(ui, viewer, &glb);
        let crumbs = if r.crumbs > 0 { format!(" · {} crumbs dropped", r.crumbs) } else { String::new() };
        ui.label(theme::weak(format!("{} props from {} loose parts{crumbs}", r.props.len(), r.loose_parts)));
    });
    let mut turn = None;
    let mut editing = studio.prop_names.get(&a.id).cloned().filter(|n| n.len() == r.props.len());
    for (k, p) in r.props.iter().enumerate() {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                match editing.as_mut() {
                    Some(names) => {
                        ui.add(egui::TextEdit::singleline(&mut names[k]).desired_width(130.0));
                    }
                    None => {
                        ui.label(RichText::new(&p.name).font(theme::medium(13.0)).color(*TEXT));
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if theme::link(ui, icon::ARROWS_CLOCKWISE, "90°", !busy)
                        .on_hover_text("Turn this prop a quarter turn about the vertical; its game-ready version is made again")
                        .clicked()
                    {
                        turn = Some(p.name.clone());
                    }
                });
            });
            let mut what = format!("{} triangles · stood up {:.0}°", count(p.triangles), p.tilt[0].abs().max(p.tilt[1].abs()));
            if p.yaw != 0.0 {
                what += &format!(" · turned {:.0}°", p.yaw);
            }
            let l = ui.label(RichText::new(what).size(11.5).color(if p.yaw_tie && p.extra_turn == 0.0 { *WARN } else { *TEXT3 }));
            if p.yaw_tie {
                l.on_hover_text("Turned close to 45°: front and side were a coin toss, so it may face sideways. Turn 90° if it does.");
            }
        });
    }
    ui.horizontal(|ui| match editing.take() {
        None => {
            if theme::button(ui, icon::PENCIL_SIMPLE, "Rename…", !busy).clicked() {
                studio.prop_names.insert(a.id.clone(), r.props.iter().map(|p| p.name.clone()).collect());
            }
            if theme::button(ui, icon::SCISSORS, "Split again", !busy).clicked() {
                run(studio, &a.id, vec![Step::Split], RunOptions::default());
            }
        }
        Some(names) => {
            let clean: Vec<String> = names.iter().map(|n| artlab_core::library::slug(n, 40).replace('-', "_")).collect();
            let unique = clean.iter().collect::<std::collections::HashSet<_>>().len() == clean.len();
            let ok = unique && clean.iter().all(|n| !n.is_empty());
            if theme::accent_button(ui, icon::CHECK, "Rename", ok && !busy).clicked() {
                studio.prop_names.remove(&a.id);
                let mut steps = vec![Step::Split];
                let mut opts = RunOptions { names: Some(clean), ..Default::default() };
                if let Some(gr) = a.current(Step::GameReady).map(|rel| lib.abs(a, rel)) {
                    opts.game = studio.sheet_report(&gr).map(|s| s.options);
                    steps.push(Step::GameReady);
                }
                run(studio, &a.id, steps, opts);
            } else if ui.small_button("Cancel").clicked() {
                studio.prop_names.remove(&a.id);
            } else {
                studio.prop_names.insert(a.id.clone(), names);
            }
            if !unique {
                ui.label(RichText::new("Two props have the same name.").size(11.5).color(*WARN));
            }
        }
    });
    if let Some(name) = turn {
        let mut steps = vec![Step::Split];
        let mut opts = RunOptions { turn: Some((name, 90.0)), ..Default::default() };
        if let Some(gr) = a.current(Step::GameReady).map(|rel| lib.abs(a, rel)) {
            opts.game = studio.sheet_report(&gr).map(|s| s.options);
            steps.push(Step::GameReady);
        }
        run(studio, &a.id, steps, opts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vecshape_time_adds_its_parts() {
        // all on: as before the switches (docs/model-and-refine.md#the-switches)
        assert_eq!(d3v3_model_time(1024, true, true), "12–50");
        assert_eq!(d3v3_model_time(1536, true, true), "27–93");
        // VecShape alone, grey; fine detail without paint; paint without fine detail
        assert_eq!(d3v3_model_time(1536, false, false), "3–4");
        assert_eq!(d3v3_model_time(1024, true, false), "7–23");
        assert_eq!(d3v3_model_time(1024, false, true), "8–31");
    }
}
