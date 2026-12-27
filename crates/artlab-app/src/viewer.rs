//! The 3D viewer: loads one GLB at a time, stands it on a floor grid, frames the camera on it,
//! and switches looks (paint / clay / wireframe) without touching the file.

use std::path::{Path, PathBuf};

use artlab_core::plan::Step;
use bevy::camera::visibility::RenderLayers;
use bevy::camera::{CameraOutputMode, ClearColorConfig};
use bevy::gizmos::config::{GizmoConfigGroup, GizmoConfigStore};
use bevy::gltf::GltfAssetLabel;
use bevy::mesh::skinning::SkinnedMesh;
use bevy::pbr::wireframe::WireframeConfig;
use bevy::pbr::{ExtendedMaterial, MaterialExtension};
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, BlendState};
use bevy::shader::ShaderRef;
use bevy::world_serialization::{WorldAssetRoot, WorldInstanceReady};
use bevy_egui::{EguiGlobalSettings, PrimaryEguiContext};
use bevy_panorbit_camera::PanOrbitCamera;

use crate::state::Studio;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Look {
    #[default]
    Paint,
    Clay,
    Wire,
    Normals,
}

impl Look {
    pub const ALL: [Look; 4] = [Look::Paint, Look::Clay, Look::Wire, Look::Normals];
    pub fn label(self) -> &'static str {
        match self {
            Look::Paint => "Paint",
            Look::Clay => "Clay",
            Look::Wire => "Wireframe",
            Look::Normals => "Normals",
        }
    }
}

/// The Normals look: StandardMaterial with a fragment shader that shows the shading normal (normals.wesl).
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone, Default)]
pub struct NormalsLook {}

impl MaterialExtension for NormalsLook {
    fn fragment_shader() -> ShaderRef {
        "embedded://artlab_app/normals.wesl".into()
    }
}

pub type NormalsMaterial = ExtendedMaterial<StandardMaterial, NormalsLook>;

/// Register the Normals look's material and shader.
pub fn normals_plugin(app: &mut App) {
    bevy::asset::embedded_asset!(app, "normals.wesl");
    app.add_plugins(MaterialPlugin::<NormalsMaterial>::default());
}

#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub triangles: usize,
    pub vertices: usize,
    pub bytes: u64,
    /// Size along x, y, z in the file's units.
    pub size: Vec3,
    /// The file's animations (moves), by name, in file order.
    pub animations: Vec<String>,
    /// Joints of its skeleton (0 without one).
    pub bones: usize,
}

#[derive(Resource, Default)]
pub struct ViewerState {
    /// What the UI wants on screen.
    pub request: Option<PathBuf>,
    /// What is on screen.
    pub showing: Option<PathBuf>,
    pub look: Look,
    applied_look: Option<Look>,
    /// Show the most finished model of the selected asset (at start-up).
    pub follow_latest: bool,
    /// Show the current model of this step of the selected asset (set when the step finishes).
    pub follow_step: Option<Step>,
    pub info: Option<ModelInfo>,
    pub error: Option<String>,
    /// Re-frame the camera on the model.
    pub frame: bool,
    /// Which animation of the shown file to play (index into `ModelInfo::animations`).
    pub play: Option<usize>,
    /// What is playing.
    pub playing: Option<usize>,
    /// Draw the skeleton over the model.
    pub bones: bool,
    /// A joint (by name) to draw large: the label editor sets it each frame its row is under the pointer.
    pub highlight_joint: Option<String>,
    /// Where the shown file's origin sits in the scene (it is stood on the floor, centred).
    pub offset: Vec3,
    /// Load the next request without re-framing the camera (Fix a spot's before / after).
    pub hold_camera: bool,
    /// Playback: paused, speed (1 = as made), a time to jump to, and where the move is now / how long it is.
    pub paused: bool,
    pub speed: f32,
    pub seek: Option<f32>,
    pub time: f32,
    pub length: f32,
    /// Draw the floor grid.
    pub hide_grid: bool,
    /// A turn shown on the model, about its centre, without touching the file (Straighten's preview).
    pub turn: Option<Quat>,
    /// The turn the shown model has now, and the model's centre (in the file) it turns about.
    applied_turn: Option<Quat>,
    centre: Vec3,
    /// Compare A | B: a second file shown beside the first (docs/studio-ui.md).
    pub compare: Option<PathBuf>,
    comparing: Option<PathBuf>,
    compare_root: Option<Entity>,
    compare_size: Vec3,
    /// Where each file sits: centred on the floor, or side by side while comparing.
    compare_offsets: (Vec3, Vec3),
    normals: std::collections::HashMap<AssetId<StandardMaterial>, Handle<NormalsMaterial>>,
    #[allow(clippy::type_complexity)]
    graph: Option<(Handle<AnimationGraph>, Vec<AnimationNodeIndex>, Vec<Handle<AnimationClip>>)>,
    root: Option<Entity>,
    size: Vec3,
    clay: Option<Handle<StandardMaterial>>,
}

impl ViewerState {
    pub fn show(&mut self, path: Option<PathBuf>) {
        self.request = path;
    }

    pub fn clear_normals(&mut self) {
        self.normals.clear();
    }
}

#[derive(Component)]
pub struct MainCamera;

#[derive(Component)]
pub struct OriginalMaterial(Handle<StandardMaterial>);

pub fn setup(
    mut commands: Commands,
    mut egui_settings: ResMut<EguiGlobalSettings>,
    mut ambient: ResMut<GlobalAmbientLight>,
    mut viewer: ResMut<ViewerState>,
) {
    // Show the selected asset's newest model straight away.
    viewer.follow_latest = true;
    viewer.speed = 1.0;
    // `ARTLAB_SHOW=<file.glb>` shows that file instead (for screenshots and debugging).
    if let Some(p) = std::env::var_os("ARTLAB_SHOW") {
        viewer.follow_latest = false;
        viewer.request = Some(PathBuf::from(p));
    }
    // `ARTLAB_LOOK=clay|wire` starts in that look (for screenshots and docs).
    // `ARTLAB_BONES=1` starts with the skeleton drawn.
    viewer.bones = std::env::var_os("ARTLAB_BONES").is_some();
    viewer.look = match std::env::var("ARTLAB_LOOK").as_deref() {
        Ok("clay") => Look::Clay,
        Ok("wire") => Look::Wire,
        Ok("normals") => Look::Normals,
        _ => Look::Paint,
    };
    // `ARTLAB_COMPARE=<file.glb>` shows that file beside the model (Compare A | B, for screenshots).
    viewer.compare = std::env::var_os("ARTLAB_COMPARE").map(PathBuf::from);
    // egui gets its own camera so the 3D camera can be limited to the middle of the window.
    egui_settings.auto_create_primary_context = false;
    commands.spawn((
        MainCamera,
        Camera3d::default(),
        Transform::from_xyz(0.0, 0.6, 2.5).looking_at(Vec3::new(0.0, 0.5, 0.0), Vec3::Y),
        PanOrbitCamera { focus: Vec3::new(0.0, 0.5, 0.0), radius: Some(2.5), zoom_lower_limit: 0.05, ..default() },
    ));
    commands.spawn((
        PrimaryEguiContext,
        Camera2d,
        RenderLayers::none(),
        Camera {
            order: 1,
            output_mode: CameraOutputMode::Write { blend_state: Some(BlendState::ALPHA_BLENDING), clear_color: ClearColorConfig::None },
            clear_color: ClearColorConfig::Custom(Color::NONE),
            ..default()
        },
    ));
    // Key light from the front right, a softer fill from the back left.
    commands.spawn((
        DirectionalLight { illuminance: 9_000.0, shadow_maps_enabled: true, ..default() },
        Transform::from_xyz(2.0, 4.0, 3.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight { illuminance: 2_500.0, shadow_maps_enabled: false, ..default() },
        Transform::from_xyz(-3.0, 2.0, -2.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    ambient.brightness = 600.0;
}

fn abs_asset_path(path: &Path) -> String {
    format!("abs://{}", path.to_string_lossy().trim_start_matches('/'))
}

/// Bounds and stats straight from the file (fast: positions only, no textures decoded).
fn read_info(path: &Path) -> anyhow::Result<(ModelInfo, Vec3, Vec3)> {
    let glb = artlab_geo::glb::Glb::read(path)?;
    let (lo, hi) = glb.bounds()?;
    let (lo, hi) = (Vec3::from(lo), Vec3::from(hi));
    let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let animations = glb.json["animations"]
        .as_array()
        .map(|a| {
            a.iter().enumerate().map(|(i, x)| x["name"].as_str().map(String::from).unwrap_or_else(|| format!("move {}", i + 1))).collect()
        })
        .unwrap_or_default();
    let bones = glb.json["skins"].as_array().map(|s| s.iter().map(|s| s["joints"].as_array().map_or(0, |j| j.len())).sum()).unwrap_or(0);
    let vertices = glb.json["meshes"]
        .as_array()
        .map(|ms| {
            ms.iter()
                .flat_map(|m| m["primitives"].as_array().cloned().unwrap_or_default())
                .filter_map(|p| p["attributes"]["POSITION"].as_u64())
                .filter_map(|a| glb.json["accessors"][a as usize]["count"].as_u64())
                .sum::<u64>() as usize
        })
        .unwrap_or(0);
    Ok((ModelInfo { triangles: glb.triangles(), vertices, bytes, size: hi - lo, animations, bones }, lo, hi))
}

pub fn load_requested(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut graphs: ResMut<Assets<AnimationGraph>>,
    studio: Res<Studio>,
    mut viewer: ResMut<ViewerState>,
    mut camera: Query<&mut PanOrbitCamera, With<MainCamera>>,
) {
    if viewer.follow_latest || viewer.follow_step.is_some() {
        viewer.follow_latest = false;
        let order: Vec<Step> = viewer.follow_step.take().map(|s| vec![s]).unwrap_or_else(|| Step::MODELS.to_vec());
        if let Some(a) = studio.selected_asset() {
            let lib = studio.runner.library();
            let dir = lib.dir(&a.id);
            let latest = if order.len() > 1 {
                // The most finished model that is up to date (a rig made from an older game-ready isn't).
                a.shown_model(&mut |rel| artlab_core::provenance::Record::inputs_of(&dir.join(rel))).map(|rel| lib.abs(a, rel))
            } else {
                order.into_iter().find_map(|s| a.current(s).map(|rel| lib.abs(a, rel)))
            };
            if latest.is_some() {
                viewer.request = latest;
            }
        }
    }
    let frame = std::mem::take(&mut viewer.frame);
    let compare_changed = viewer.compare != viewer.comparing;
    if compare_changed {
        if let Some(e) = viewer.compare_root.take() {
            commands.entity(e).despawn();
        }
        viewer.comparing = viewer.compare.clone();
        viewer.compare_size = Vec3::ZERO;
        if let Some(path) = viewer.compare.clone().filter(|p| Some(p) != viewer.request.as_ref()) {
            match read_info(&path) {
                Ok((info, lo, hi)) => {
                    let centre = (lo + hi) / 2.0;
                    let handle = asset_server.load(GltfAssetLabel::Scene(0).from_asset(abs_asset_path(&path)));
                    let at = Vec3::new(-centre.x, -lo.y, -centre.z);
                    viewer.compare_offsets.1 = at;
                    viewer.compare_root = Some(commands.spawn((WorldAssetRoot(handle), Transform::from_translation(at))).id());
                    viewer.compare_size = info.size;
                    viewer.applied_look = None;
                }
                Err(e) => {
                    viewer.error = Some(format!("Can't compare with {}: {e:#}", path.display()));
                    viewer.compare = None;
                    viewer.comparing = None;
                }
            }
        }
    }
    if viewer.request == viewer.showing {
        if compare_changed {
            place_side_by_side(&mut commands, &mut viewer);
            frame_camera(&mut camera, viewer.framed_size());
        } else if frame && viewer.showing.is_some() {
            frame_camera(&mut camera, viewer.framed_size());
        }
        viewer.hold_camera = false;
        return;
    }
    if let Some(root) = viewer.root.take() {
        commands.entity(root).despawn();
    }
    viewer.normals.clear();
    viewer.showing = viewer.request.clone();
    viewer.info = None;
    viewer.graph = None;
    viewer.playing = None;
    viewer.play = None;
    viewer.error = None;
    let Some(path) = viewer.request.clone() else { return };
    match read_info(&path) {
        Ok((info, lo, hi)) => {
            // Stand it on the floor, centred: a viewer-only transform; the file is untouched.
            let centre = (lo + hi) / 2.0;
            let offset = Vec3::new(-centre.x, -lo.y, -centre.z);
            let handle = asset_server.load(GltfAssetLabel::Scene(0).from_asset(abs_asset_path(&path)));
            let root = commands.spawn((WorldAssetRoot(handle), Transform::from_translation(offset))).id();
            viewer.offset = offset;
            viewer.centre = centre;
            viewer.applied_turn = None;
            if !info.animations.is_empty() {
                let clips: Vec<Handle<AnimationClip>> = (0..info.animations.len())
                    .map(|i| asset_server.load(GltfAssetLabel::Animation(i).from_asset(abs_asset_path(&path))))
                    .collect();
                let (graph, nodes) = AnimationGraph::from_clips(clips.clone());
                viewer.graph = Some((graphs.add(graph), nodes, clips));
                // Start with a calm move when there is one.
                viewer.play = Some(info.animations.iter().position(|n| n == "idle").unwrap_or(0));
            }
            viewer.root = Some(root);
            viewer.size = info.size;
            viewer.info = Some(info);
            viewer.applied_look = None;
            viewer.compare_offsets.0 = offset;
            place_side_by_side(&mut commands, &mut viewer);
            if !std::mem::take(&mut viewer.hold_camera) {
                frame_camera(&mut camera, viewer.framed_size());
            }
        }
        Err(e) => viewer.error = Some(format!("Can't show {}: {e:#}", path.display())),
    }
}

/// Straighten's preview: turn the shown model about its centre while `ViewerState::turn` says so, keeping it
/// standing where it stood (the file is untouched; the kept version is shown standing on the floor again).
pub fn apply_turn(mut viewer: ResMut<ViewerState>, mut roots: Query<&mut Transform>) {
    if viewer.turn == viewer.applied_turn || viewer.compare_root.is_some() {
        return;
    }
    let Some(root) = viewer.root else { return };
    let Ok(mut t) = roots.get_mut(root) else { return };
    let q = viewer.turn.unwrap_or(Quat::IDENTITY);
    // World = offset + c + q·(p − c): the centre stays put, the model turns about it.
    let c = viewer.centre;
    *t = Transform { translation: viewer.offset + c - q * c, rotation: q, scale: Vec3::ONE };
    viewer.applied_turn = viewer.turn;
}

impl ViewerState {
    /// The size the camera frames: the model, or both while comparing.
    fn framed_size(&self) -> Vec3 {
        if self.compare_root.is_some() {
            let gap = self.size.max(self.compare_size).max_element() * 0.15;
            Vec3::new(self.size.x + self.compare_size.x + gap, self.size.y.max(self.compare_size.y), self.size.z.max(self.compare_size.z))
        } else {
            self.size
        }
    }
}

/// Stand A (the shown file) left and B right of the middle while comparing; A alone in the middle otherwise.
fn place_side_by_side(commands: &mut Commands, viewer: &mut ViewerState) {
    let (a, b) = viewer.compare_offsets;
    let comparing = viewer.compare_root.is_some();
    let gap = viewer.size.max(viewer.compare_size).max_element() * 0.15;
    let shift_a = if comparing { -(viewer.compare_size.x + gap) / 2.0 } else { 0.0 };
    let shift_b = (viewer.size.x + gap) / 2.0;
    if let Some(r) = viewer.root {
        commands.entity(r).insert(Transform::from_translation(a + Vec3::X * shift_a));
    }
    viewer.offset = a + Vec3::X * shift_a;
    if let Some(r) = viewer.compare_root {
        commands.entity(r).insert(Transform::from_translation(b + Vec3::X * shift_b));
    }
}

/// Where the camera starts: straight from the front, a little above. `ARTLAB_ANGLE="<turn>,<tilt>[,<distance>]"` (degrees; 1 is
/// the usual distance) starts it elsewhere, for screenshots.
fn start_angle() -> (f32, f32, f32) {
    let set: Vec<f32> =
        std::env::var("ARTLAB_ANGLE").map(|a| a.split(',').filter_map(|n| n.trim().parse().ok()).collect()).unwrap_or_default();
    let at = |i: usize| set.get(i).copied();
    (at(0).map_or(0.0, f32::to_radians), at(1).map_or(0.12, f32::to_radians), at(2).filter(|d| *d > 0.0).unwrap_or(1.0))
}

fn frame_camera(camera: &mut Query<&mut PanOrbitCamera, With<MainCamera>>, size: Vec3) {
    let Ok(mut cam) = camera.single_mut() else { return };
    let extent = size.max_element().max(0.01);
    let (yaw, pitch, distance) = start_angle();
    let (focus, radius) = (Vec3::new(0.0, size.y / 2.0, 0.0), extent * 1.9 * distance);
    cam.target_focus = focus;
    cam.target_radius = radius;
    cam.target_yaw = yaw;
    cam.target_pitch = pitch;
    // The current values too: when a model loads in the very first frames, the orbit camera's own
    // initialisation copies `focus` and `radius` into the targets and would undo the framing.
    cam.focus = focus;
    cam.radius = Some(radius);
    cam.yaw = Some(yaw);
    cam.pitch = Some(pitch);
    cam.force_update = true;
}

/// A new model finished spawning: apply the current look to its meshes.
pub fn on_model_ready(_ready: On<WorldInstanceReady>, mut viewer: ResMut<ViewerState>) {
    viewer.applied_look = None;
}

#[allow(clippy::too_many_arguments)]
pub fn apply_look(
    mut commands: Commands,
    mut viewer: ResMut<ViewerState>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut normal_materials: ResMut<Assets<NormalsMaterial>>,
    mut wire: ResMut<WireframeConfig>,
    mut meshes: Query<(Entity, &mut MeshMaterial3d<StandardMaterial>, Option<&OriginalMaterial>)>,
    in_normals: Query<(Entity, &OriginalMaterial), With<MeshMaterial3d<NormalsMaterial>>>,
) {
    if viewer.applied_look == Some(viewer.look) || (meshes.is_empty() && in_normals.is_empty()) {
        return;
    }
    let look = viewer.look;
    let clay = viewer
        .clay
        .get_or_insert_with(|| {
            materials.add(StandardMaterial { base_color: Color::srgb(0.72, 0.70, 0.67), perceptual_roughness: 0.75, ..default() })
        })
        .clone();
    // Out of the Normals look: back to a StandardMaterial (the original, or clay).
    for (e, original) in &in_normals {
        if look == Look::Normals {
            continue;
        }
        let back = if look == Look::Paint { original.0.clone() } else { clay.clone() };
        commands.entity(e).remove::<MeshMaterial3d<NormalsMaterial>>().insert(MeshMaterial3d(back));
    }
    for (e, mut mat, original) in &mut meshes {
        match look {
            Look::Paint => {
                if let Some(o) = original {
                    mat.0 = o.0.clone();
                }
            }
            Look::Clay | Look::Wire => {
                if original.is_none() {
                    commands.entity(e).insert(OriginalMaterial(mat.0.clone()));
                }
                if mat.0 != clay {
                    mat.0 = clay.clone();
                }
            }
            Look::Normals => {
                let base = original.map(|o| o.0.clone()).unwrap_or_else(|| mat.0.clone());
                if original.is_none() {
                    commands.entity(e).insert(OriginalMaterial(base.clone()));
                }
                let handle = match viewer.normals.get(&base.id()) {
                    Some(h) => h.clone(),
                    None => {
                        let std = materials.get(&base).cloned().unwrap_or_default();
                        let h = normal_materials.add(ExtendedMaterial { base: std, extension: NormalsLook {} });
                        viewer.normals.insert(base.id(), h.clone());
                        h
                    }
                };
                commands.entity(e).remove::<MeshMaterial3d<StandardMaterial>>().insert(MeshMaterial3d(handle));
            }
        }
    }
    wire.global = look == Look::Wire;
    wire.default_color = Color::srgb(0.1, 0.1, 0.12);
    viewer.applied_look = Some(look);
}

/// Gizmos drawn on top of the model (the skeleton).
#[derive(Default, Reflect, GizmoConfigGroup)]
pub struct BoneGizmos;

pub fn setup_bone_gizmos(mut store: ResMut<GizmoConfigStore>) {
    let (config, _) = store.config_mut::<BoneGizmos>();
    config.depth_bias = -1.0;
    config.line.width = 2.5;
}

/// The skeleton of the shown model: a line from each joint to its parent joint, a dot per joint. A highlighted joint
/// (the label editor's row under the pointer) is drawn large, also while the skeleton is hidden.
pub fn draw_bones(
    mut gizmos: Gizmos<BoneGizmos>,
    viewer: Res<ViewerState>,
    skins: Query<&SkinnedMesh>,
    joints: Query<(&GlobalTransform, Option<&ChildOf>, Option<&Name>)>,
) {
    let highlight = viewer.highlight_joint.as_deref();
    if (!viewer.bones && highlight.is_none()) || viewer.showing.is_none() {
        return;
    }
    let dot = viewer.size.max_element().max(0.1) * 0.008;
    let (colour, lit) = if crate::theme::is_light() {
        (Color::srgb(0.85, 0.4, 0.0), Color::srgb(0.0, 0.45, 0.85))
    } else {
        (Color::srgb(1.0, 0.72, 0.2), Color::srgb(0.35, 0.85, 1.0))
    };
    for skin in &skins {
        for &j in &skin.joints {
            let Ok((at, parent, name)) = joints.get(j) else { continue };
            let p = at.translation();
            if highlight.is_some() && name.map(|n| n.as_str()) == highlight {
                gizmos.sphere(Isometry3d::from_translation(p), dot * 3.0, lit);
                if let Some(parent) = parent.map(|c| c.parent()).filter(|e| skin.joints.contains(e))
                    && let Ok((pt, _, _)) = joints.get(parent)
                {
                    gizmos.line(pt.translation(), p, lit);
                }
                continue;
            }
            if !viewer.bones {
                continue;
            }
            gizmos.sphere(Isometry3d::from_translation(p), dot, colour);
            if let Some(parent) = parent.map(|c| c.parent()).filter(|e| skin.joints.contains(e))
                && let Ok((pt, _, _)) = joints.get(parent)
            {
                gizmos.line(pt.translation(), p, colour);
            }
        }
    }
}

/// The colour behind the model, in the studio's theme (docs/studio-ui.md#look).
pub fn follow_theme(mut clear: ResMut<ClearColor>) {
    let [r, g, b, _] = crate::theme::VIEWER.to_array();
    let colour = Color::srgb_u8(r, g, b);
    if clear.0 != colour {
        clear.0 = colour;
    }
}

/// A floor grid under the model, sized to it.
pub fn draw_floor(mut gizmos: Gizmos, viewer: Res<ViewerState>) {
    if viewer.hide_grid {
        return;
    }
    let extent = if viewer.showing.is_some() { viewer.size.max_element().max(0.1) } else { 1.0 };
    let cells = 20u32;
    let spacing = (extent * 2.0) / cells as f32;
    gizmos.grid(
        Isometry3d::from_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
        UVec2::splat(cells),
        Vec2::splat(spacing),
        if crate::theme::is_light() { Color::srgba(0.2, 0.2, 0.25, 0.12) } else { Color::srgba(0.6, 0.6, 0.65, 0.07) },
    );
}

/// Play the chosen move of the shown file on loop (the glTF loader puts an AnimationPlayer on the
/// skeleton's root; it gets this file's graph the first frame it exists). Honours pause, speed and
/// jumps from the playback bar, and reports where the move is.
pub fn drive_animation(
    mut commands: Commands,
    mut viewer: ResMut<ViewerState>,
    clips: Res<Assets<AnimationClip>>,
    camera: Query<&Camera, With<MainCamera>>,
    mut players: Query<(Entity, &mut AnimationPlayer, Option<&AnimationGraphHandle>)>,
    mut redraw: MessageWriter<bevy::window::RequestRedraw>,
) {
    let Some((graph, nodes, handles)) = viewer.graph.clone() else { return };
    // The studio only redraws on input (and 4×/s); a playing move needs every frame, but only when the 3D viewport is visible.
    let visible = camera.single().is_ok_and(|c| c.is_active);
    if visible && viewer.play.is_some() && !viewer.paused {
        redraw.write(bevy::window::RequestRedraw);
    }
    viewer.length = viewer.play.and_then(|i| handles.get(i)).and_then(|h| clips.get(h)).map_or(0.0, |c| c.duration());
    let seek = viewer.seek.take();
    let (paused, speed) = (viewer.paused, viewer.speed.max(0.05));
    let mut now = None;
    for (e, mut player, handle) in &mut players {
        if handle.is_none_or(|h| h.0 != graph) {
            commands.entity(e).insert(AnimationGraphHandle(graph.clone()));
            viewer.playing = None;
            continue;
        }
        if viewer.playing != viewer.play {
            player.stop_all();
            if let Some(node) = viewer.play.and_then(|i| nodes.get(i)) {
                player.play(*node).repeat();
            }
        }
        if let Some(node) = viewer.play.and_then(|i| nodes.get(i))
            && let Some(active) = player.animation_mut(*node)
        {
            active.set_speed(speed);
            if paused && !active.is_paused() {
                active.pause();
            } else if !paused && active.is_paused() {
                active.resume();
            }
            if let Some(t) = seek {
                active.seek_to(t);
            }
            now = Some(active.seek_time());
        }
    }
    if players.iter().any(|(_, _, h)| h.is_some_and(|h| h.0 == graph)) {
        viewer.playing = viewer.play;
    }
    if let Some(t) = now {
        viewer.time = if viewer.length > 0.0 { t.rem_euclid(viewer.length) } else { t };
    }
}
