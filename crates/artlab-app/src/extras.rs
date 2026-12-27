//! Skins (docs/props-and-painting.md#skins) in the Paint workspace, and the form state for new moves (Rig & moves).

use std::path::Path;

use artlab_core::Asset;

use artlab_pipeline::{SkinJob, SkinStage};
use bevy_egui::egui;
use egui::RichText;

use crate::state::Studio;
use crate::viewer::ViewerState;

/// A skin being made on one asset.
#[derive(Default, Clone)]
pub struct SkinForm {
    pub instruction: String,
    pub name: String,
    /// The seed of the front drawn last (its picture is `draft_path(seed)`).
    pub drawn: Option<u64>,
}

/// A move being described on one asset's Moves card.
#[derive(Clone)]
pub struct MoveForm {
    pub prompt: String,
    pub seconds: f32,
    pub engine: artlab_core::moves::MoveEngine,
    /// UniMate's prompt strength (CFG; docs/rig-and-moves.md#any-shape).
    pub cfg: f32,
    /// UniMate's length, 2 to 6 s (longer moves chain 2 s clips, docs/rig-and-moves.md#any-shape).
    pub unimate_seconds: f32,
}

impl Default for MoveForm {
    fn default() -> Self {
        Self { prompt: String::new(), seconds: 4.0, engine: artlab_core::moves::MoveEngine::Kimodo, cfg: 3.0, unimate_seconds: 2.0 }
    }
}

fn random_seed() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64 % 1_000_000_007).unwrap_or(7)
}

fn thumb(ctx: &egui::Context, studio: &mut Studio, path: &Path, height: f32, ui: &mut egui::Ui) {
    if let Some(t) = crate::ui::thumb(ctx, &mut studio.textures, path, 384) {
        ui.add(egui::Image::new(&t).max_height(height).max_width(height));
    }
}

/// The Skins part of a game-ready card: the skins made so far and the form for a new one.
pub fn skins_section(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    studio: &mut Studio,
    viewer: &mut ViewerState,
    asset: &Asset,
    glb: &Path,
    busy: bool,
) {
    let lib = studio.runner.library();
    let skins = studio.skins.entry(glb.to_path_buf()).or_insert_with(|| artlab_pipeline::skins_of(glb)).clone();
    let blocked = studio
        .skin_blocked
        .entry(glb.to_path_buf())
        .or_insert_with(|| artlab_pipeline::skin_base(&lib, asset).err().map(|e| format!("{e:#}")))
        .clone();
    ui.separator();
    ui.horizontal(|ui| {
        ui.label(RichText::new("Skins").strong()).on_hover_text(
            "New paint on this game-ready model: the front is redrawn with your change and Pixal3D paints the model's \
             own shape again from it. Mesh and UVs stay, so the rig and the moves fit every skin.",
        );
        if !skins.is_empty() {
            ui.label(RichText::new(format!("{}", skins.len())).small().weak());
        }
    });
    for s in &skins {
        ui.horizontal(|ui| {
            crate::ui::show_button(ui, viewer, &s.glb());
            ui.label(&s.record.name).on_hover_text(format!("\"{}\"", s.record.instruction));
            ui.label(RichText::new(crate::ui::duration(s.record.seconds)).small().weak());
        });
    }
    if !skins.is_empty() {
        let dir = glb.parent().unwrap_or(Path::new(".")).join(artlab_pipeline::SKINS_DIR_NAME);
        if ui
            .small_button("Open skins folder")
            .on_hover_text(
                "Each skin's LODs and maps, and variants*.glb: the original paint and every skin in one file (KHR_materials_variants)",
            )
            .clicked()
        {
            crate::ui::open_path(&dir);
        }
    }
    if let Some(why) = blocked {
        ui.label(RichText::new(why).small().weak());
        return;
    }
    let mut form = studio.skin_forms.get(&asset.id).cloned().unwrap_or_default();
    egui::CollapsingHeader::new("New skin…").id_salt(("skin", &asset.id)).show(ui, |ui| {
        ui.add(
            egui::TextEdit::multiline(&mut form.instruction)
                .hint_text("What to change, e.g. \"make the armour gold and the tunic red\"")
                .desired_rows(2)
                .desired_width(f32::INFINITY),
        );
        ui.horizontal(|ui| {
            ui.label("Name");
            ui.add(
                egui::TextEdit::singleline(&mut form.name)
                    .hint_text(artlab_pipeline::skin_name(&form.instruction, None))
                    .desired_width(180.0),
            );
        });
        let has_text = !form.instruction.trim().is_empty();
        let draft = form.drawn.map(|seed| artlab_pipeline::draft_path(&lib, asset, seed)).filter(|p| p.is_file());
        if let Some(d) = &draft {
            let front = artlab_pipeline::skin_base(&lib, asset).ok().map(|b| b.front);
            ui.horizontal(|ui| {
                if let Some(f) = &front {
                    thumb(ctx, studio, f, 150.0, ui);
                }
                thumb(ctx, studio, d, 150.0, ui);
            });
            ui.label(
                RichText::new(
                    "Left: the model's front · right: redrawn. The pose, the framing and every part must stay; only the paint may change.",
                )
                .small()
                .weak(),
            );
        }
        ui.horizontal(|ui| {
            let label = if draft.is_some() { "Draw again" } else { "Draw the front" };
            if ui
                .add_enabled(!busy && has_text, egui::Button::new(label))
                .on_hover_text("The edit model redraws the model's front with the change")
                .clicked()
            {
                let seed = random_seed();
                form.drawn = Some(seed);
                start_skin(studio, asset, &form, SkinStage::Draw, seed);
            }
            if let (Some(d), Some(seed)) = (&draft, form.drawn) {
                let b = ui.add_enabled(!busy && has_text, egui::Button::new(RichText::new("Make the skin").strong()));
                if b.on_hover_text("Paint the model's shape from this front and bake it onto the LODs (about a minute)").clicked() {
                    start_skin(studio, asset, &form, SkinStage::Build { picture: d.clone() }, seed);
                    form = SkinForm::default();
                }
            }
        });
    });
    studio.skin_forms.insert(asset.id.clone(), form);
}

fn start_skin(studio: &mut Studio, asset: &Asset, form: &SkinForm, stage: SkinStage, seed: u64) {
    let name = Some(form.name.trim().to_string()).filter(|n| !n.is_empty());
    let job = SkinJob { instruction: form.instruction.trim().to_string(), name, seed, stage };
    match studio.runner.skin(&asset.id, job) {
        Ok(_) => {}
        Err(e) => studio.toast(format!("{e:#}"), true),
    }
}
