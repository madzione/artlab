//! Paint (docs/studio-ui.md): Fix a spot on the full 3D model, Hero face, and Skins on the
//! game-ready model. Fix a spot's clicks go to the model; a drag still turns the camera.

use artlab_core::plan::{Step, Want};
use artlab_engines::catalog::REALESRGAN;
use artlab_pipeline::RunOptions;
use bevy_egui::egui;
use egui::RichText;

use crate::state::Studio;
use crate::theme::{self, TEXT, TEXT3, icon};
use crate::ui::run;
use crate::viewer::ViewerState;

pub fn panel(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context) {
    theme::workspace_panel(
        ui,
        studio,
        icon::PAINT_BRUSH,
        "Paint",
        "Fix spots on the 3D model (fill a pocket, smooth a bump, repaint from your picture), give a character a hero face, \
         or make skins: new paint on the same game-ready mesh.",
        |ui, studio| {
            let Some(a) = studio.selected_asset().cloned() else {
                super::needs_asset(ui, "Pick an asset on the right.");
                return;
            };
            if a.want == Want::Picture {
                super::needs_asset(ui, "This is a picture without a 3D asset. Edit it in Image.");
                return;
            }
            let lib = studio.runner.library();
            let model = a.current(Step::Model).map(|r| lib.abs(&a, r));
            let busy = studio.active_task(&a.id).is_some();
            theme::section(ui, "Fix a spot");
            if !crate::fix::panel(ui, studio, viewer) {
                ui.label(theme::dim(
                    "Click spots on the full 3D model to fill pockets (a pupil, under a brow), smooth bumps or repaint from your picture. \
                     Keeping it makes a new 3D model version; Game-ready builds on it.",
                ));
                if let Some(m) = &model {
                    let v = a.step(Step::Model).and_then(|r| r.current_number()).unwrap_or(1);
                    if theme::accent_button(ui, icon::CURSOR_CLICK, &format!("Start fixing 3D model v{v}"), !busy).clicked() {
                        crate::fix::open(studio, viewer, &a.id, m);
                    }
                } else {
                    ui.label(theme::weak("Build a 3D model first."));
                }
            }
            if a.want == Want::Character {
                theme::section(ui, "Hero face");
                let up = studio.ready(REALESRGAN.id);
                let hero = model.as_deref().and_then(|m| studio.model_detail(m)).is_some_and(|d| d.hero);
                let opts = RunOptions { hero: true, ..Default::default() };
                let est = super::estimate(studio, Step::Model, a.want, false, &opts);
                ui.label(theme::dim(format!(
                    "The head built again from an enlarged crop of the picture and grafted on: sharper eyes and paint. A new 3D model version ({}).",
                    crate::ui::about(est.seconds)
                )))
                .on_hover_text(est.why());
                let why = if !up {
                    Some("Needs the Real-ESRGAN upscaler (Setup).")
                } else if hero {
                    Some("This version already has a hero face.")
                } else if model.is_none() {
                    Some("Build a 3D model first.")
                } else {
                    None
                };
                if theme::button(ui, icon::SMILEY, "Make a hero face", why.is_none() && !busy).clicked() {
                    run(studio, &a.id, vec![Step::Model], RunOptions { hero: true, ..Default::default() });
                }
                if let Some(w) = why {
                    ui.label(theme::weak(w));
                }
            }
            theme::section(ui, "Skins");
            match a.current(Step::GameReady).map(|r| lib.abs(&a, r)) {
                Some(gr) if a.want != Want::Props => crate::extras::skins_section(ui, ctx, studio, viewer, &a, &gr, busy),
                Some(_) => {
                    ui.label(theme::weak("Skins for prop sheets aren't made yet."));
                }
                None => {
                    ui.label(theme::weak("Skins are new paint on the game-ready model: make it game-ready first."));
                }
            }
            super::task_card(ui, studio, &a.id, Step::Model);
            super::task_card(ui, studio, &a.id, Step::GameReady);
        },
        |ui, _studio| {
            super::footer_note(ui, "Fixes and hero faces make new 3D model versions; skins live in the game-ready version.");
        },
    );
}

pub fn overlay(ctx: &egui::Context, studio: &mut Studio, _viewer: &mut ViewerState, central: egui::Rect) {
    let Some(s) = studio.fix.as_ref() else { return };
    let marks = s.marks.len();
    super::top_left(ctx, "paint-status", central, |ui| {
        ui.label(RichText::new(format!("{}  Fixing the 3D model", icon::WRENCH)).font(theme::medium(13.0)).color(*TEXT));
        let t = if marks == 0 {
            "Click on the model to mark a spot · [ and ] change the size".to_string()
        } else {
            format!("{marks} marked · Patch on the left")
        };
        ui.label(RichText::new(t).size(11.5).color(*TEXT3));
    });
}
