//! Fix a spot in the studio (docs/props-and-painting.md#fix-a-spot), as one session: clicks on the model mark spots (rings
//! that stay), Patch makes a preview, Before / After flips between the model and the preview with
//! the camera held still, Keep saves one new version of the 3D model, Discard drops it.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, mpsc};

use artlab_core::AssetId;
use artlab_core::plan::Step;
use artlab_geo::mesh::V3;
use artlab_geo::spot_fix::{self, FixReport, Mode, Picker, Spot};
use artlab_pipeline::FixPreview;
use bevy::gizmos::config::{GizmoConfigGroup, GizmoConfigStore};
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use bevy_egui::{EguiContexts, egui};
use egui::RichText;

use crate::state::Studio;
use crate::viewer::{MainCamera, ViewerState};

enum Job {
    Picker(anyhow::Result<Picker>),
    Patched(anyhow::Result<(FixPreview, Picker)>),
}

/// One Fix-a-spot session on one asset's 3D model.
pub struct FixState {
    pub asset: AssetId,
    /// The model being fixed (the Model step's current version).
    pub model: PathBuf,
    /// Ray casts against what is on screen (the model, or the preview after a Patch).
    picker: Option<Picker>,
    /// Marked, not patched yet, with the surface normal for the ring.
    pub marks: Vec<(Spot, V3)>,
    /// Patched in this session (they go into the kept version's record).
    pub patched: Vec<Spot>,
    pub reports: Vec<FixReport>,
    pub preview: Option<PathBuf>,
    /// Showing the model as it was, not the preview.
    pub before: bool,
    pub mode: Mode,
    pub size: f32,
    pub strength: f32,
    /// Under the cursor: point and normal, model frame.
    pub hover: Option<(V3, V3)>,
    pub has_views: bool,
    job: Option<Mutex<mpsc::Receiver<Job>>>,
    busy: Option<&'static str>,
    /// The viewer still has to be pointed at the model.
    needs_show: bool,
}

impl FixState {
    pub fn new(asset: &str, model: &Path) -> Self {
        let (tx, rx) = mpsc::channel();
        let path = model.to_path_buf();
        std::thread::spawn(move || {
            tx.send(Job::Picker(Picker::load(&path))).ok();
        });
        Self {
            asset: asset.to_string(),
            model: model.to_path_buf(),
            picker: None,
            marks: Vec::new(),
            patched: Vec::new(),
            reports: Vec::new(),
            preview: None,
            before: false,
            mode: Mode::Fill,
            size: spot_fix::SIZE_DEFAULT,
            strength: spot_fix::STRENGTH_DEFAULT,
            hover: None,
            has_views: model.with_extension("svviews").join("transforms.json").is_file(),
            job: Some(Mutex::new(rx)),
            busy: Some("Reading the model…"),
            needs_show: true,
        }
    }

    /// The file the session shows now.
    pub fn showing(&self) -> &Path {
        match (&self.preview, self.before) {
            (Some(p), false) => p,
            _ => &self.model,
        }
    }

    fn can_mark(&self) -> bool {
        self.busy.is_none() && !self.before && self.picker.is_some()
    }

    fn height(&self) -> f32 {
        self.picker.as_ref().map_or(1.0, |p| p.height)
    }
}

/// Start a session on the asset's current 3D model.
pub fn open(studio: &mut Studio, viewer: &mut ViewerState, asset: &str, model: &Path) {
    close(studio);
    artlab_pipeline::fix_clear_previews(&studio.runner.library(), asset);
    studio.fix = Some(FixState::new(asset, model));
    viewer.show(Some(model.to_path_buf()));
}

/// End the session without keeping its preview.
pub fn close(studio: &mut Studio) {
    if let Some(old) = studio.fix.take() {
        discard(studio, &old);
    }
}

fn discard(studio: &Studio, s: &FixState) {
    if let Some(p) = &s.preview {
        let lib = studio.runner.library();
        if let Ok(a) = lib.load(&s.asset) {
            artlab_pipeline::fix_discard(&lib, &a, p);
        }
    }
}

const RING_FILL: Color = Color::srgb(1.0, 1.0, 1.0);
const RING_SMOOTH: Color = Color::srgb(1.0, 0.6, 0.24);
const RING_REPAINT: Color = Color::srgb(0.35, 0.77, 1.0);
const RING_HOVER: Color = Color::srgb(1.0, 0.48, 0.1);

fn ring_colour(mode: Mode) -> Color {
    match mode {
        Mode::Fill => RING_FILL,
        Mode::Smooth => RING_SMOOTH,
        Mode::Repaint => RING_REPAINT,
    }
}

fn mode_help(mode: Mode) -> &'static str {
    match mode {
        Mode::Fill => "Cut out a pocket or dent (a pupil, under a brow) and patch it smooth, then repaint it from your picture",
        Mode::Smooth => "Iron out bumps, ridges and dents, then repaint from your picture; nothing is cut",
        Mode::Repaint => "Paint only, from your picture; the shape stays as it is",
    }
}

/// Every frame while a session is open: end it when its asset or model went away, follow the
/// background work.
pub fn tick(studio: &mut Studio, viewer: &mut ViewerState) {
    let Some(mut s) = studio.fix.take() else { return };
    // The person picked another asset or left Paint, or the model went away: end the session.
    if studio.workspace != crate::state::Workspace::Paint || studio.selected.as_deref() != Some(s.asset.as_str()) || !s.model.is_file() {
        discard(studio, &s);
        return;
    }
    if std::mem::take(&mut s.needs_show) {
        viewer.show(Some(s.showing().to_path_buf()));
    }
    poll(&mut s, studio, viewer);
    studio.fix = Some(s);
}

/// The session's controls, in the Paint workspace. Returns false when no session is open.
pub fn panel(ui: &mut egui::Ui, studio: &mut Studio, viewer: &mut ViewerState) -> bool {
    use crate::theme::{self, icon};
    let Some(mut s) = studio.fix.take() else { return false };
    let mut close = false;
    let mut mode = s.mode;
    let modes: Vec<(Mode, &str, &str)> = Mode::ALL.iter().map(|m| (*m, m.label(), "")).collect();
    let has_views = s.has_views;
    theme::segmented_enabled(ui, &mut mode, &modes, &|m| {
        (m == Mode::Repaint && !has_views).then_some("Repaint needs the pictures this model was built from; this model has none")
    });
    s.mode = mode;
    ui.label(theme::weak(mode_help(s.mode)));
    ui.add_space(4.0);
    let size_text = format!("{:.1} %", s.size * 100.0);
    theme::slider_row(ui, "Size", &size_text, &mut s.size, spot_fix::SIZE_MIN..=spot_fix::SIZE_MAX)
        .on_hover_text("The ring's radius, as a share of the model's height. Keys: [ and ]");
    if s.mode == Mode::Smooth {
        let st = format!("{:.2}", s.strength);
        theme::slider_row(ui, "Strength", &st, &mut s.strength, spot_fix::STRENGTH_MIN..=spot_fix::STRENGTH_MAX);
    }
    let n = s.marks.len();
    let status = match (s.busy, n, &s.preview) {
        (Some(b), _, _) => b.to_string(),
        (None, 0, Some(_)) if s.before => "Showing the model as it was".into(),
        (None, 0, Some(_)) => "Mark more spots, or keep it".into(),
        (None, 0, None) => "Click on the model to mark a spot".into(),
        (None, n, _) => format!("{n} spot{} marked", if n == 1 { "" } else { "s" }),
    };
    theme::card().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            if s.busy.is_some() {
                ui.spinner();
            } else {
                ui.label(egui::RichText::new(icon::CURSOR_CLICK).color(*theme::ACCENT));
            }
            ui.label(status);
        });
        ui.horizontal(|ui| {
            let idle = s.busy.is_none();
            if theme::button(ui, icon::ARROW_COUNTER_CLOCKWISE, "Undo", idle && n > 0).clicked() {
                s.marks.pop();
            }
            if theme::button(ui, icon::TRASH, "Clear", idle && n > 0).clicked() {
                s.marks.clear();
            }
            let label = if n > 0 { format!("Patch {n}") } else { "Patch".into() };
            if theme::accent_button(ui, icon::MAGIC_WAND, &label, idle && n > 0)
                .on_hover_text("Apply the marked spots and show the result (nothing is saved yet)")
                .clicked()
            {
                start_patch(&mut s, studio);
            }
        });
        if s.preview.is_some() {
            ui.horizontal(|ui| {
                let idle = s.busy.is_none() && n == 0;
                let flip = if s.before { "Showing: before" } else { "Showing: after" };
                if theme::button(ui, icon::SQUARE_HALF, flip, idle)
                    .on_hover_text("Flip between the model as it was and the patched one")
                    .clicked()
                {
                    s.before = !s.before;
                    viewer.hold_camera = true;
                    viewer.show(Some(s.showing().to_path_buf()));
                }
                if theme::accent_button(ui, icon::CHECK, "Keep", idle)
                    .on_hover_text("Save it as a new version of the 3D model; make it game-ready again to use it")
                    .clicked()
                {
                    keep_preview(&mut s, studio, viewer);
                    close = true;
                }
                if theme::button(ui, icon::X, "Discard", s.busy.is_none()).clicked() {
                    close = true;
                }
            });
            if n > 0 {
                ui.label(theme::weak("Patch or undo the new marks first."));
            }
        }
    });
    ui.label(theme::weak("Works on the full 3D model; Game-ready, props and the rig build on the kept version."));
    if ui.add(egui::Button::new(RichText::new(format!("{}  End fixing", icon::X)).color(*theme::TEXT2)).frame(false)).clicked() {
        close = true;
    }
    if close {
        discard(studio, &s);
        viewer.hold_camera = true;
        viewer.show(
            studio.runner.library().load(&s.asset).ok().and_then(|a| a.current(Step::Model).map(|r| studio.runner.library().abs(&a, r))),
        );
        return true;
    }
    studio.fix = Some(s);
    true
}

fn poll(s: &mut FixState, studio: &mut Studio, viewer: &mut ViewerState) {
    let Some(rx) = &s.job else { return };
    let got = rx.lock().unwrap().try_recv();
    let job = match got {
        Ok(j) => j,
        Err(mpsc::TryRecvError::Empty) => return,
        Err(mpsc::TryRecvError::Disconnected) => {
            s.job = None;
            s.busy = None;
            return;
        }
    };
    s.job = None;
    s.busy = None;
    match job {
        Job::Picker(Ok(p)) => {
            s.picker = Some(p);
            sample_marks(s, studio);
        }
        Job::Picker(Err(e)) => studio.toast(format!("Fix a spot can't read this model: {e:#}"), true),
        Job::Patched(Ok((preview, picker))) => {
            s.patched.extend(s.marks.drain(..).map(|(spot, _)| spot));
            s.reports.push(preview.report);
            s.preview = Some(preview.file);
            s.picker = Some(picker);
            s.before = false;
            viewer.hold_camera = true;
            viewer.show(Some(s.showing().to_path_buf()));
        }
        Job::Patched(Err(e)) => studio.toast(format!("{e:#}"), true),
    }
}

fn start_patch(s: &mut FixState, studio: &Studio) {
    let lib = studio.runner.library();
    let Ok(asset) = lib.load(&s.asset) else { return };
    let spots: Vec<Spot> = s.marks.iter().map(|(spot, _)| *spot).collect();
    let base = s.preview.clone();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let done = artlab_pipeline::fix_preview(&lib, &asset, base.as_deref(), &spots).and_then(|p| {
            let picker = Picker::load(&p.file)?;
            Ok((p, picker))
        });
        tx.send(Job::Patched(done)).ok();
    });
    s.job = Some(Mutex::new(rx));
    s.busy = Some("Patching…");
}

fn keep_preview(s: &mut FixState, studio: &mut Studio, viewer: &mut ViewerState) {
    let Some(preview) = s.preview.take() else { return };
    let lib = studio.runner.library();
    match artlab_pipeline::fix_keep(&lib, &s.asset, &preview, &s.patched, &s.reports) {
        Ok(rel) => {
            studio.refresh_assets();
            if let Ok(a) = lib.load(&s.asset) {
                viewer.hold_camera = true;
                viewer.show(Some(lib.abs(&a, &rel)));
            }
            studio.toast("Kept as a new version of the 3D model. Make it game-ready again to use it.", false);
        }
        Err(e) => {
            s.preview = Some(preview);
            studio.toast(format!("Couldn't keep it: {e:#}"), true);
        }
    }
}

/// Mark spots: the ring follows the cursor over the model, a click (not an orbit drag) marks.
/// Runs after the UI, so egui has said whether it wants the pointer.
#[allow(clippy::too_many_arguments)]
pub fn pick(
    mut contexts: EguiContexts,
    mut studio: ResMut<Studio>,
    viewer: Res<ViewerState>,
    camera: Single<(&Camera, &GlobalTransform), With<MainCamera>>,
    window: Single<&Window, With<PrimaryWindow>>,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut pressed_at: Local<Option<Vec2>>,
) {
    let Some(s) = studio.fix.as_mut() else { return };
    let Ok(ctx) = contexts.ctx_mut() else { return };
    let over_ui = ctx.is_pointer_over_egui() || ctx.egui_wants_pointer_input();
    if !ctx.egui_wants_keyboard_input() {
        if keys.just_pressed(KeyCode::BracketLeft) {
            s.size = (s.size / 1.25).max(spot_fix::SIZE_MIN);
        }
        if keys.just_pressed(KeyCode::BracketRight) {
            s.size = (s.size * 1.25).min(spot_fix::SIZE_MAX);
        }
    }
    s.hover = None;
    let showing_session = viewer.showing.as_deref() == Some(s.showing());
    let Some(cursor) = window.cursor_position() else { return };
    if over_ui || !s.can_mark() || !showing_session {
        *pressed_at = None;
        return;
    }
    let (cam, at) = *camera;
    let Ok(ray) = cam.viewport_to_world(at, cursor) else { return };
    let o = ray.origin - viewer.offset;
    let d = *ray.direction;
    s.hover = s.picker.as_ref().and_then(|p| p.cast(o.to_array(), d.to_array()));
    if buttons.just_pressed(MouseButton::Left) {
        *pressed_at = Some(cursor);
    }
    if buttons.just_released(MouseButton::Left) {
        let click = pressed_at.take().is_some_and(|p| p.distance(cursor) < 5.0);
        if click
            && let Some((point, normal)) = s.hover
            && s.marks.len() + s.patched.len() < spot_fix::MAX_SPOTS
        {
            let spot = Spot { point, size: s.size, mode: s.mode, strength: s.strength };
            s.marks.push((spot, normal));
        }
    }
}

/// Rings drawn over the model, never hidden by it.
#[derive(Default, Reflect, GizmoConfigGroup)]
pub struct FixGizmos;

pub fn setup_gizmos(mut store: ResMut<GizmoConfigStore>) {
    let (config, _) = store.config_mut::<FixGizmos>();
    config.depth_bias = -1.0;
    config.line.width = 2.0;
}

pub fn draw_rings(mut gizmos: Gizmos<FixGizmos>, studio: Res<Studio>, viewer: Res<ViewerState>) {
    let Some(s) = studio.fix.as_ref() else { return };
    if viewer.showing.as_deref() != Some(s.showing()) {
        return;
    }
    let h = s.height();
    let mut ring = |p: V3, n: V3, r: f32, c: Color| {
        let n = Vec3::from_array(n).normalize_or(Vec3::Z);
        let at = Vec3::from_array(p) + viewer.offset + n * h * 0.002;
        gizmos.circle(Isometry3d::new(at, Quat::from_rotation_arc(Vec3::Z, n)), r, c).resolution(48);
    };
    for (spot, n) in &s.marks {
        ring(spot.point, *n, spot.size * h, ring_colour(spot.mode));
    }
    if let Some((p, n)) = s.hover {
        ring(p, n, s.size * h, RING_HOVER);
    }
}

/// For screenshots and checks without a person at the screen: `ARTLAB_FIX_AT=x,y;x,y` marks the
/// spots under those pixels of the model's first picture (as clicks would), `ARTLAB_FIX_PATCH=1`
/// then presses Patch.
fn sample_marks(s: &mut FixState, studio: &Studio) {
    let Ok(at) = std::env::var("ARTLAB_FIX_AT") else { return };
    let (Some(picker), Ok((views, scale))) = (&s.picker, artlab_geo::pixel_match::load_views(&s.model.with_extension("svviews"))) else {
        return;
    };
    for xy in at.split(';') {
        let Some((x, y)) = xy.split_once(',') else { continue };
        let (Ok(x), Ok(y)) = (x.trim().parse::<f64>(), y.trim().parse::<f64>()) else { continue };
        let (o, d) = spot_fix::view_ray(&views[0], scale, x + 0.5, y + 0.5);
        if let Some((point, normal)) = picker.cast(o, d) {
            s.marks.push((Spot { point, size: s.size, mode: s.mode, strength: s.strength }, normal));
        }
    }
    if std::env::var_os("ARTLAB_FIX_PATCH").is_some() && !s.marks.is_empty() {
        start_patch(s, studio);
    }
}
