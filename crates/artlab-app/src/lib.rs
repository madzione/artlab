//! The artlab studio (docs/studio-ui.md): workspaces on a rail at the left, their controls beside it, the 3D
//! viewer or a canvas in the middle, assets on the right.
//! Bevy renders the model; egui draws everything else. All real work happens in
//! `artlab-pipeline`'s worker threads; this crate only shows it and sends requests.

mod desktop;
mod extras;
mod fix;
mod fonts;
mod fresh;
mod gallery;
mod hidden;
mod image_studio;
mod mask_overlay;
mod merge_split;
mod meta_cache;
mod music_studio;
mod setup;
mod state;
mod theme;
mod ui;
mod vault;
mod video_studio;
mod viewer;
mod ws;

use std::time::Duration;

use bevy::asset::io::AssetSourceBuilder;
use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy::render::settings::{WgpuFeatures, WgpuSettings};
use bevy::winit::{UpdateMode, WinitSettings};
use bevy_egui::{EguiPlugin, EguiPrimaryContextPass};
use bevy_panorbit_camera::PanOrbitCameraPlugin;

/// Open the studio; with `hidden`, hidden assets are shown from the start (docs/hidden-assets.md#hiding).
pub fn run(hidden: bool) -> anyhow::Result<()> {
    let studio = state::Studio::new(hidden)?;
    let runner = studio.runner.clone();
    desktop::watch();
    App::new()
        // Models live anywhere on disk; "abs://home/..." reads absolute paths.
        .register_asset_source("abs", AssetSourceBuilder::platform_default("/", None))
        .add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "artlab".into(),
                        // The app id: desktops take the icon from packaging/artlab.desktop by it.
                        name: Some("artlab".into()),
                        resolution: window_size().into(),
                        resize_constraints: MIN_WINDOW,
                        ..default()
                    }),
                    ..default()
                })
                .set(RenderPlugin {
                    render_creation: WgpuSettings {
                        // The wireframe look needs line polygons; Vulkan on RADV has them.
                        features: WgpuFeatures::POLYGON_MODE_LINE | WgpuFeatures::IMMEDIATES,
                        ..default()
                    }
                    .into(),
                    ..default()
                })
                .set(bevy::log::LogPlugin { filter: "warn,artlab=info".into(), ..default() }),
        )
        .add_plugins(bevy::pbr::wireframe::WireframePlugin::default())
        .add_plugins(viewer::normals_plugin)
        .add_plugins(EguiPlugin::default())
        .add_plugins(PanOrbitCameraPlugin)
        // Redraw on input, and at least 4×/s so engine progress shows; idle when unfocused.
        .insert_resource(WinitSettings {
            focused_mode: UpdateMode::reactive(Duration::from_millis(250)),
            unfocused_mode: UpdateMode::reactive_low_power(Duration::from_secs(1)),
        })
        .insert_resource(studio)
        .init_resource::<viewer::ViewerState>()
        .init_gizmo_group::<viewer::BoneGizmos>()
        .init_gizmo_group::<fix::FixGizmos>()
        .add_systems(Startup, (viewer::setup, viewer::setup_bone_gizmos, fix::setup_gizmos))
        .add_systems(
            Update,
            (
                state::pump_events,
                viewer::load_requested,
                viewer::apply_turn,
                viewer::apply_look,
                viewer::drive_animation,
                viewer::follow_theme,
                viewer::draw_floor,
                viewer::draw_bones,
                fix::draw_rings,
            )
                .chain(),
        )
        .add_systems(EguiPrimaryContextPass, (ui::ui, fix::pick).chain())
        .add_observer(viewer::on_model_ready)
        .add_systems(Update, (auto_screenshot, auto_pointer, auto_type, log_fps))
        .run();
    // The window is closed: put hidden assets away and lock them (docs/hidden-assets.md#encryption).
    runner.vault_finish();
    Ok(())
}

/// `ARTLAB_SCREENSHOT=<file.png>`: save the window after a few seconds, then quit.
/// For docs and for checking the studio without a person at the screen.
/// `ARTLAB_SCREENSHOT_AFTER=<seconds>` changes the wait (default 8).
fn auto_screenshot(mut commands: Commands, time: Res<Time>, mut stage: Local<u8>, mut exit: MessageWriter<AppExit>) {
    let Some(path) = std::env::var_os("ARTLAB_SCREENSHOT") else { return };
    let after: f32 = std::env::var("ARTLAB_SCREENSHOT_AFTER").ok().and_then(|v| v.parse().ok()).unwrap_or(8.0);
    let t = time.elapsed_secs();
    if *stage == 0 && t > after {
        commands
            .spawn(bevy::render::view::screenshot::Screenshot::primary_window())
            .observe(bevy::render::view::screenshot::save_to_disk(std::path::PathBuf::from(path)));
        *stage = 1;
    } else if *stage == 1 && t > after + 3.0 {
        exit.write(AppExit::Success);
        *stage = 2;
    }
}

/// `ARTLAB_POINTER="x,y;x,y!"`: move the pointer there after 3 seconds, a step every 1.5 seconds; `!` clicks, `*` with the right button,
/// `(` presses and `)` lets go (to drag). For screenshots of menus and of what shows on hover.
fn auto_pointer(
    time: Res<Time>,
    mut step: Local<usize>,
    window: Single<Entity, With<bevy::window::PrimaryWindow>>,
    mut events: MessageWriter<bevy::window::WindowEvent>,
) {
    use bevy::input::{ButtonState, mouse::MouseButtonInput};
    let Ok(steps) = std::env::var("ARTLAB_POINTER") else { return };
    let Some(s) = steps.split(';').nth(*step).filter(|_| time.elapsed_secs() > 3.0 + *step as f32 * 1.5) else { return };
    *step += 1;
    let at = s.trim_end_matches(['!', '*', '(', ')']);
    let Some((x, y)) = at.split_once(',').and_then(|(x, y)| Some((x.trim().parse().ok()?, y.trim().parse().ok()?))) else { return };
    events.write(bevy::window::CursorMoved { window: *window, position: Vec2::new(x, y), delta: None }.into());
    let states: &[ButtonState] = match s.chars().last() {
        Some('!' | '*') => &[ButtonState::Pressed, ButtonState::Released],
        Some('(') => &[ButtonState::Pressed],
        Some(')') => &[ButtonState::Released],
        _ => &[],
    };
    let button = if s.ends_with('*') { MouseButton::Right } else { MouseButton::Left };
    for &state in states {
        events.write(MouseButtonInput { button, state, window: *window }.into());
    }
}

/// `ARTLAB_TYPE="words"`: type them after 3 seconds (after `ARTLAB_POINTER`'s steps), a key per frame, then Enter (a tab goes to the next field): for windows that wait for words with the
/// cursor in their field already.
fn auto_type(
    time: Res<Time>,
    mut step: Local<usize>,
    window: Single<Entity, With<bevy::window::PrimaryWindow>>,
    mut events: MessageWriter<bevy::input::keyboard::KeyboardInput>,
) {
    use bevy::input::ButtonState;
    use bevy::input::keyboard::{Key, KeyCode, KeyboardInput};
    let Ok(words) = std::env::var("ARTLAB_TYPE") else { return };
    let clicks = std::env::var("ARTLAB_POINTER").map_or(0, |p| p.split(';').count());
    if time.elapsed_secs() < 3.0 + clicks as f32 * 1.5 || *step > words.chars().count() {
        return;
    }
    let (key_code, logical_key, text) = match words.chars().nth(*step) {
        Some('\t') => (KeyCode::Tab, Key::Tab, None),
        Some(c) => (KeyCode::KeyA, Key::Character(c.to_string().into()), Some(c.to_string().into())),
        None => (KeyCode::Enter, Key::Enter, None),
    };
    *step += 1;
    for state in [ButtonState::Pressed, ButtonState::Released] {
        let (logical_key, text) = (logical_key.clone(), text.clone().filter(|_| state == ButtonState::Pressed));
        events.write(KeyboardInput { key_code, logical_key, state, text, repeat: false, window: *window });
    }
}

/// `ARTLAB_FPS=1`: log the frames drawn per second (to check playback without a person watching).
fn log_fps(time: Res<Time>, mut count: Local<(u32, f32)>) {
    if std::env::var_os("ARTLAB_FPS").is_none() {
        return;
    }
    count.0 += 1;
    let t = time.elapsed_secs();
    if t - count.1 >= 2.0 {
        info!("{:.1} frames/s", count.0 as f32 / (t - count.1));
        *count = (0, t);
    }
}

/// The smallest window (docs/studio-ui.md#look): the rail and the two side panels take 740 of the width, and in less than 1280 what
/// lies over the picture, film or model runs into itself. In logical pixels: a 1920×1080 screen at 150 % still fits it.
const MIN_WINDOW: bevy::window::WindowResizeConstraints =
    bevy::window::WindowResizeConstraints { min_width: 1280.0, min_height: 680.0, max_width: f32::INFINITY, max_height: f32::INFINITY };

/// The window size: 1600×960, or `ARTLAB_WINDOW=WxH` (for screenshots of long panels).
fn window_size() -> (u32, u32) {
    std::env::var("ARTLAB_WINDOW")
        .ok()
        .and_then(|v| {
            let (w, h) = v.split_once('x')?;
            Some((w.parse().ok()?, h.parse().ok()?))
        })
        .unwrap_or((1600, 960))
}
