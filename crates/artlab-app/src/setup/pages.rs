//! Setup's other pages (docs/setup-and-models.md): Overview, 3D, Engines, Folders, Defaults, Licences.

use std::path::PathBuf;
use std::time::Instant;

use artlab_core::gameready::TEXTURE_SIZES;
use artlab_core::model_sets::DEFAULT;
use artlab_core::settings::{EnginePaths, ImageModel, SetModel, Theme};
use artlab_engines::catalog::{self, ComponentStatus, Kind as ComponentKind, Resolved, human_bytes};
use artlab_engines::disk::{DiskUse, Part, Place};
use bevy_egui::egui;
use egui::{Color32, RichText, Sense, Stroke, vec2};

use super::{Act, Page, Pick, Ready, card, heading, install_control, required_path_row, size_text, state_colour, studio_state, tilde};
use crate::state::Studio;
use crate::theme::{self, BAD, CARD, CARD_HI, OK, TEXT, TEXT2, TEXT3, icon};

// ------------------------------------------------------------------------------------------------ Overview

pub(super) fn overview_line(studio: &Studio) -> String {
    let missing = studio.status.iter().filter(|c| !c.ready && !c.optional).count();
    let busy = studio.installs.values().filter(|t| studio.tasks.get(t).is_some_and(|t| t.active())).count();
    let mut parts = Vec::new();
    parts.push(if missing == 0 {
        "Every studio has what it needs.".to_string()
    } else {
        format!(
            "{missing} thing{} a studio needs {} missing.",
            if missing == 1 { "" } else { "s" },
            if missing == 1 { "is" } else { "are" }
        )
    });
    parts.push(if busy == 0 {
        "Nothing is downloading.".into()
    } else {
        format!("{busy} download{} running.", if busy == 1 { "" } else { "s" })
    });
    parts.join(" ")
}

/// Disk use, measured when Setup opens, after each change, download and run, and every few seconds while one runs.
fn disk_use(studio: &mut Studio) -> DiskUse {
    let busy = studio.installs.values().any(|t| studio.tasks.get(t).is_some_and(|t| t.active()));
    if let Some((at, d)) = &studio.setup.disk
        && !(busy && at.elapsed().as_secs() >= 3)
    {
        return d.clone();
    }
    let s = studio.setup.saved.as_ref().unwrap_or(&studio.settings_edit);
    // `assets` leaves hidden ones out unless they are shown.
    let d = artlab_pipeline::disk::usage(s, &studio.runner.library(), &studio.assets);
    studio.setup.disk = Some((Instant::now(), d.clone()));
    d
}

/// "64 GB + 33 GB yours"; empty when there is nothing.
fn part_text(p: Part) -> String {
    match (p.downloads, p.own) {
        (0, 0) => String::new(),
        (d, 0) => size_text(d),
        (0, o) => format!("{} yours", size_text(o)),
        (d, o) => format!("{} + {} yours", size_text(d), size_text(o)),
    }
}

/// The bar's colours, told apart also by colour-blind eyes in this order (docs/setup-and-models.md#disk-use): artlab's downloads, the
/// person's own model files, what was made in each studio.
const DOWNLOADS: Color32 = theme::DISK_DOWNLOADS;
const OWN: Color32 = theme::DISK_OWN;
const MADE: [(Option<SetModel>, &str, Color32); 4] = [
    (None, "3D", theme::DISK_3D),
    (Some(SetModel::QwenImage), "Image", theme::DISK_IMAGE),
    (Some(SetModel::AceMusic), "Music", theme::DISK_MUSIC),
    (Some(SetModel::H3), "Video", theme::DISK_VIDEO),
];

/// artlab's downloads, the person's own model files and what was made in each studio, against the room left, with a legend.
fn disk_card(ui: &mut egui::Ui, d: &DiskUse, models_dir: &std::path::Path) {
    let made = MADE.map(|(m, name, colour)| (name, colour, d.made.get(&m).copied().unwrap_or_default()));
    let away = |p: &Place| if p.elsewhere > 0 { format!(" ({} on another disk)", human_bytes(p.elsewhere)) } else { String::new() };
    card(ui, |ui| {
        let mut parts = vec![
            ("artlab's downloads".to_string(), d.downloads, DOWNLOADS),
            ("Your own model files".to_string(), d.own.bytes - d.own.elsewhere, OWN),
        ];
        parts.extend(made.iter().map(|(name, colour, p)| (format!("Made in {name}"), p.bytes - p.elsewhere, *colour)));
        parts.retain(|(_, n, _)| *n > 0);
        disk_bar(ui, &parts, d.free.as_ref().map_or(0, |(n, _)| *n));
        ui.add_space(6.0);
        let text = |t: String| RichText::new(t).size(12.5).color(*TEXT2);
        let legend = |ui: &mut egui::Ui, colour: Color32, t: String| {
            let (r, _) = ui.allocate_exact_size(vec2(9.0, 9.0), Sense::hover());
            ui.painter().rect_filled(r, 2, colour);
            ui.label(text(t));
            ui.add_space(8.0);
        };
        ui.horizontal(|ui| {
            legend(ui, DOWNLOADS, format!("artlab's downloads · {} in {}", human_bytes(d.downloads), tilde(models_dir)));
            legend(ui, OWN, format!("your own model files · {}{}", human_bytes(d.own.bytes), away(&d.own)));
            if let Some((n, mount)) = &d.free {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(text(format!("{} free on {}", human_bytes(*n), mount.display())));
                });
            }
        });
        ui.horizontal_wrapped(|ui| {
            let all: u64 = made.iter().map(|(_, _, p)| p.bytes).sum();
            // The library is in one place, so all of it is elsewhere or none.
            let away = if made.iter().any(|(_, _, p)| p.elsewhere > 0) { " on another disk" } else { "" };
            ui.label(text(format!("Made with artlab · {}{away}:", human_bytes(all))));
            ui.add_space(8.0);
            for (name, colour, p) in &made {
                let n = if p.bytes == 0 { "nothing".into() } else { human_bytes(p.bytes) };
                legend(ui, *colour, format!("{name} · {n}"));
            }
        });
    });
}

/// The parts side by side, a gap between them, then the free room; the pointer names what it is on.
fn disk_bar(ui: &mut egui::Ui, parts: &[(String, u64, Color32)], free: u64) {
    const GAP: f32 = 2.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 14.0), Sense::hover());
    let bar = rect.shrink2(vec2(0.0, 2.0));
    ui.painter().rect_filled(bar, 5, *theme::BG);
    let all = (parts.iter().map(|(_, n, _)| *n).sum::<u64>() + free).max(1) as f32;
    let at = resp.hover_pos();
    let mut on = format!("Free · {}", human_bytes(free));
    let mut x = bar.left();
    for (i, (name, n, colour)) in parts.iter().enumerate() {
        // Small parts stay visible.
        let w = (bar.width() * *n as f32 / all).max(4.0 + GAP).min(bar.right() - x);
        let last = i + 1 == parts.len();
        let (l, r) = (if i == 0 { 5 } else { 0 }, if last { 5 } else { 0 });
        let part = egui::Rect::from_min_size(egui::pos2(x, bar.top()), vec2(if last { w } else { (w - GAP).max(0.0) }, bar.height()));
        ui.painter().rect_filled(part, egui::CornerRadius { nw: l, sw: l, ne: r, se: r }, *colour);
        if at.is_some_and(|p| p.x >= x && p.x < x + w) {
            on = format!("{name} · {}", human_bytes(*n));
        }
        x += w;
    }
    resp.on_hover_ui_at_pointer(|ui| {
        ui.label(on);
        ui.label(
            RichText::new("The whole bar is the models, what you made and the room left, not everything on the disk.")
                .size(11.5)
                .color(*TEXT3),
        );
    });
}

pub(super) fn overview(ui: &mut egui::Ui, studio: &mut Studio, acts: &mut Vec<Act>) {
    heading(ui, "Studios");
    let s = studio.settings_edit.clone();
    let disk = disk_use(studio);
    let rows: Vec<(Page, &str, &str, String)> = vec![
        (Page::ThreeD, icon::CUBE, "3D", "VecShape + Direct3D-V3, Pixal3D, UltraTex, LATO.2 …".into()),
        (Page::Model(SetModel::QwenImage), icon::IMAGE, "Image", in_use(&s, SetModel::QwenImage)),
        (Page::Model(SetModel::H3), icon::VIDEO_CAMERA, "Video", in_use(&s, SetModel::H3)),
        (Page::Model(SetModel::AceMusic), icon::MUSIC_NOTES, "Music", in_use(&s, SetModel::AceMusic)),
        (Page::Model(SetModel::Helper), icon::SPARKLE, "Prompt helper", in_use(&s, SetModel::Helper)),
        (Page::Engines, icon::CPU, "Engines", engines_line(studio)),
    ];
    for (page, glyph, name, line) in rows {
        let (ready, state) = if page == Page::Engines {
            let missing = studio.status.iter().filter(|c| is_engine(c) && !c.ready && !c.optional).count();
            if missing == 0 { (Ready::Yes, "Included".to_string()) } else { (Ready::No, format!("{missing} missing")) }
        } else {
            studio_state(studio, page)
        };
        let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 58.0), Sense::click());
        ui.painter().rect_filled(rect, 12, if resp.hovered() { *CARD_HI } else { *CARD });
        let p = ui.painter();
        p.text(rect.left_center() + vec2(18.0, 0.0), egui::Align2::LEFT_CENTER, glyph, egui::FontId::proportional(20.0), *TEXT2);
        p.text(rect.left_top() + vec2(52.0, 19.0), egui::Align2::LEFT_CENTER, name, theme::semibold(14.0), *TEXT);
        p.text(rect.left_top() + vec2(52.0, 39.0), egui::Align2::LEFT_CENTER, &line, egui::FontId::proportional(12.0), *TEXT2);
        let col = state_colour(ready);
        let room = match page {
            Page::ThreeD => disk.studios.get(&None),
            Page::Model(m) => disk.studios.get(&Some(m)),
            _ => None,
        };
        let room = room.map(|p| part_text(*p)).unwrap_or_default();
        let state_y = if room.is_empty() { 29.0 } else { 19.0 };
        p.text(rect.right_top() + vec2(-40.0, state_y), egui::Align2::RIGHT_CENTER, &state, theme::medium(12.5), col);
        p.text(rect.right_top() + vec2(-40.0, 39.0), egui::Align2::RIGHT_CENTER, &room, egui::FontId::proportional(12.0), *TEXT3);
        p.text(
            rect.right_center() - vec2(16.0, 0.0),
            egui::Align2::RIGHT_CENTER,
            icon::CARET_RIGHT,
            egui::FontId::proportional(14.0),
            *TEXT3,
        );
        if resp.clicked() {
            acts.push(Act::Page(page));
        }
        ui.add_space(4.0);
    }

    let missing: Vec<ComponentStatus> = studio.status.iter().filter(|c| !c.ready && !c.optional).cloned().collect();
    if !missing.is_empty() {
        heading(ui, "Needed");
        for c in &missing {
            card(ui, |ui| component_detail(ui, studio, c, acts));
            ui.add_space(4.0);
        }
    }
    let running: Vec<ComponentStatus> = studio
        .status
        .iter()
        .filter(|c| studio.installs.get(c.id).and_then(|t| studio.tasks.get(t)).is_some_and(|t| t.active()))
        .cloned()
        .collect();
    if !running.is_empty() {
        heading(ui, "Downloading");
        for c in &running {
            card(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(c.label).size(13.0).color(*TEXT));
                    install_control(ui, studio, c, acts);
                });
            });
        }
    }
    heading(ui, "Disk");
    disk_card(ui, &disk, &s.models_dir);
    ui.add_space(6.0);
    ui.label(RichText::new("Setup opens here by itself only when something a studio needs is missing.").size(11.5).color(*TEXT3));
}

fn in_use(s: &artlab_core::Settings, m: SetModel) -> String {
    let sets = s.model_sets.get(m);
    let n = sets.sets.len();
    format!("{} · in use: {}{}", m.label(), sets.in_use, if n > 1 { format!(" · {n} sets") } else { String::new() })
}

fn is_engine(c: &ComponentStatus) -> bool {
    c.kind == ComponentKind::Engine
}

fn engines_line(studio: &Studio) -> String {
    format!("{} engines that come with artlab", studio.status.iter().filter(|c| is_engine(c)).count())
}

/// A catalogue row in full: state, where it comes from, licence, what is missing, and its button.
fn component_detail(ui: &mut egui::Ui, studio: &Studio, c: &ComponentStatus, acts: &mut Vec<Act>) {
    ui.horizontal(|ui| {
        let (glyph, col) = mark(c);
        ui.label(RichText::new(glyph).color(col));
        ui.label(RichText::new(c.label).font(theme::medium(13.0)).color(*TEXT));
        if c.bytes > 0 {
            ui.label(RichText::new(size_text(c.bytes)).size(12.0).color(*TEXT3));
        }
        if c.optional {
            ui.label(RichText::new("optional").size(11.5).color(*TEXT3));
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if !c.ready {
                install_control(ui, studio, c, acts);
            }
        });
    });
    ui.label(RichText::new(format!("From: {}", c.route)).size(11.5).color(*TEXT3));
    ui.label(RichText::new(format!("Licence: {}", c.licence)).size(11.5).color(*TEXT3));
    for m in c.missing.iter().take(4) {
        ui.label(RichText::new(format!("Missing: {m}")).size(11.5).color(*BAD));
    }
}

fn mark(c: &ComponentStatus) -> (&'static str, Color32) {
    if c.ready {
        (icon::CHECK_CIRCLE, *OK)
    } else if c.optional {
        (icon::CIRCLE, *TEXT3)
    } else {
        (icon::X_CIRCLE, *BAD)
    }
}

// ------------------------------------------------------------------------------------------------ 3D

/// The step of a 3D asset a catalogue row belongs to (the 3D page's groups).
pub(super) fn step_of(id: &str) -> Option<&'static str> {
    Some(match id {
        "flux2-klein" => "Picture",
        "ben3" => "Cut-out",
        "vecshape" | "pixal3d-sv" | "pixal3d-mv" => "Model",
        "d3v3" | "hi3d" => "Refine",
        "ultratex" => "Texture",
        "lato2" => "Game-ready",
        "skintokens-f16" | "kimodo-soma-rp" | "unimate" | "unimate-mixamo" => "Rig and moves",
        "realesrgan-x4plus" => "Hero face and upscale",
        _ => return None,
    })
}

const STEPS: [&str; 8] = ["Picture", "Cut-out", "Model", "Refine", "Texture", "Game-ready", "Rig and moves", "Hero face and upscale"];

pub(super) fn three_d(ui: &mut egui::Ui, studio: &mut Studio, acts: &mut Vec<Act>) {
    let rows: Vec<ComponentStatus> = studio.status.iter().filter(|c| step_of(c.id).is_some()).cloned().collect();
    for step in STEPS {
        heading(ui, step);
        if step == "Picture" {
            let ok = Resolved::new(&studio.settings_edit).qwen_image().is_ok();
            let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 36.0), Sense::click());
            ui.painter().rect_filled(rect, 10, if resp.hovered() { *CARD_HI } else { *CARD });
            let p = ui.painter();
            p.text(
                rect.left_center() + vec2(14.0, 0.0),
                egui::Align2::LEFT_CENTER,
                if ok { "✓" } else { "○" },
                egui::FontId::proportional(13.0),
                if ok { *OK } else { *TEXT3 },
            );
            p.text(
                rect.left_center() + vec2(36.0, 0.0),
                egui::Align2::LEFT_CENTER,
                "Qwen-Image 2.1, for edits (back, sides, front, brush)",
                egui::FontId::proportional(13.0),
                *TEXT,
            );
            p.text(
                rect.right_center() - vec2(14.0, 0.0),
                egui::Align2::RIGHT_CENTER,
                format!("the Image studio's set in use: {}  ›", studio.settings_edit.model_sets.qwen_image.in_use),
                egui::FontId::proportional(12.0),
                *TEXT2,
            );
            if resp.clicked() {
                acts.push(Act::Page(Page::Model(SetModel::QwenImage)));
            }
            ui.add_space(4.0);
        }
        for c in rows.iter().filter(|c| step_of(c.id) == Some(step)) {
            let open = studio.setup.open == Some(c.id);
            let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 36.0), Sense::click());
            ui.painter().rect_filled(rect, 10, if resp.hovered() || open { *CARD_HI } else { *CARD });
            let (glyph, col) = mark(c);
            let p = ui.painter();
            p.text(rect.left_center() + vec2(14.0, 0.0), egui::Align2::LEFT_CENTER, glyph, egui::FontId::proportional(14.0), col);
            p.text(
                rect.left_center() + vec2(36.0, 0.0),
                egui::Align2::LEFT_CENTER,
                short(c.label),
                egui::FontId::proportional(13.0),
                *TEXT,
            );
            let right = format!(
                "{}{}{}  {}",
                size_text(c.bytes),
                if c.optional { " · optional" } else { "" },
                if c.ready { "" } else { " · not downloaded" },
                if open { icon::CARET_DOWN } else { icon::CARET_RIGHT }
            );
            p.text(rect.right_center() - vec2(14.0, 0.0), egui::Align2::RIGHT_CENTER, right, egui::FontId::proportional(12.0), *TEXT2);
            if resp.clicked() {
                studio.setup.open = if open { None } else { Some(c.id) };
            }
            if open {
                egui::Frame::new().inner_margin(egui::Margin { left: 36, right: 14, top: 6, bottom: 10 }).show(ui, |ui| {
                    component_detail(ui, studio, c, acts);
                    own_files(ui, studio, c.id, acts);
                });
            }
            ui.add_space(4.0);
        }
    }
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("The engines these run on come with artlab:").size(12.0).color(*TEXT3));
        if theme::link(ui, "", "Engines", true).clicked() {
            acts.push(Act::Page(Page::Engines));
        }
    });
}

/// A download's files, each artlab's or the person's own in its place (docs/setup-and-models.md#model-sets; FLUX.2 klein, whose engine
/// reads file by file). The other 3D models are read as whole folders, many converted at install: their files stay artlab's.
fn own_files(ui: &mut egui::Ui, studio: &mut Studio, id: &str, acts: &mut Vec<Act>) {
    let Some(set) = catalog::WEIGHT_SETS.iter().find(|w| w.id == id) else { return };
    if !catalog::OWN_FILES_OK.contains(&id) {
        ui.label(
            RichText::new("Its engine reads the whole folder (some files converted at install), so its files stay artlab's.")
                .size(11.5)
                .color(*TEXT3),
        );
        return;
    }
    ui.add_space(4.0);
    let r = Resolved::new(&studio.settings_edit);
    for f in set.files {
        let key = catalog::own_key(set.id, f.name);
        let own = studio.settings_edit.model_files.get(&key).cloned();
        let path = r.weight_file(set, f.name);
        let ok = path.is_file();
        ui.horizontal(|ui| {
            ui.label(RichText::new(if ok { "✓" } else { "✗" }).color(if ok { *OK } else { *BAD }));
            fixed(ui, 230.0, RichText::new(f.name).size(12.0).color(*TEXT));
            let (what, colour) = match &own {
                Some(p) => (format!("your own · {}", tilde(p)), *theme::ACCENT),
                None => ("artlab's download".to_string(), *TEXT3),
            };
            ui.label(RichText::new(what).size(12.0).color(colour)).on_hover_text(path.display().to_string());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if own.is_some() && theme::link(ui, "", "Use artlab's", true).clicked() {
                    studio.settings_edit.model_files.remove(&key);
                }
                if theme::link(ui, icon::FOLDER_OPEN, "Choose a file…", true).clicked() {
                    acts.push(Act::Pick(Pick::WeightFile { id: set.id, name: f.name }));
                }
            });
        });
    }
}

/// A label in a cell of fixed width, left-aligned (cut short when longer).
fn fixed(ui: &mut egui::Ui, width: f32, text: RichText) {
    ui.allocate_ui_with_layout(vec2(width, 18.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
        ui.set_min_width(width);
        ui.add(egui::Label::new(text).truncate());
    });
}

fn short(label: &str) -> String {
    let cut = label.find(['(', ';']).unwrap_or(label.len());
    label[..cut].trim().to_string()
}

// ------------------------------------------------------------------------------------------------ Engines

/// The `EnginePaths` field behind each override, by name.
pub(super) fn engine_slot<'a>(e: &'a mut EnginePaths, field: &str) -> Option<&'a mut Option<PathBuf>> {
    Some(match field {
        "sd_cli" => &mut e.sd_cli,
        "sd_server" => &mut e.sd_server,
        "llama_server" => &mut e.llama_server,
        "trellis_cli" => &mut e.trellis_cli,
        "post_replay" => &mut e.post_replay,
        "autoremesher" => &mut e.autoremesher,
        "skintokens" => &mut e.skintokens,
        "kimodo" => &mut e.kimodo,
        "hi3d" => &mut e.hi3d,
        "lato2" => &mut e.lato2,
        "unimate" => &mut e.unimate,
        "wtivo" => &mut e.wtivo,
        "d3v3" => &mut e.d3v3,
        "vecshape" => &mut e.vecshape,
        "audiocpp" => &mut e.audiocpp,
        "sam3" => &mut e.sam3,
        _ => return None,
    })
}

type EngineRow = (&'static str, &'static str, &'static [(&'static str, &'static str)]);

/// Each engine of the catalogue: what it is used for, and its overrides (field, binary name).
fn engine_rows() -> Vec<EngineRow> {
    vec![
        (catalog::SD_VULKAN.id, "Image and Video studio, 3D pictures and textures", &[("sd_cli", "sd-cli"), ("sd_server", "sd-server")]),
        (catalog::LLAMA_VULKAN.id, "Prompt helper, Describe", &[("llama_server", "llama-server")]),
        (catalog::PIXAL3D_VK.id, "3D › Model, Cut-out", &[("trellis_cli", "trellis-cli"), ("post_replay", "post-replay")]),
        (catalog::D3V3_ENGINE.id, "3D › Model, Refine", &[("d3v3", "d3v3-cli"), ("vecshape", "vecshape-cli")]),
        (catalog::HI3D_ENGINE.id, "3D › Refine (Hi3D)", &[("hi3d", "hi3d-cli")]),
        (catalog::LATO2_ENGINE.id, "3D › Game-ready (LATO.2)", &[("lato2", "lato2-cli")]),
        (catalog::AUTOREMESHER.id, "3D › Game-ready (quads)", &[("autoremesher", "autoremesher")]),
        (catalog::WTIVO_ENGINE.id, "3D › Model (watertight clean-up)", &[("wtivo", "wtivo-cli")]),
        (catalog::SKINTOKENS.id, "3D › Rig", &[("skintokens", "skintokens-cli")]),
        (catalog::KIMODO.id, "3D › Moves (Kimodo)", &[("kimodo", "kmd-generate")]),
        (catalog::UNIMATE_ENGINE.id, "3D › Moves (UniMate)", &[("unimate", "unimate-cli")]),
        (catalog::AUDIOCPP.id, "Music studio", &[("audiocpp", "audiocpp_cli")]),
        (catalog::SAM3_ENGINE.id, "Image › Extract", &[("sam3", "sam3-cli")]),
    ]
}

/// Where an override's binary resolves to now.
fn resolved_bin(r: &Resolved, field: &str) -> PathBuf {
    match field {
        "sd_cli" => r.sd_cli.clone(),
        "sd_server" => r.sd_server.clone(),
        "llama_server" => r.llama_server.clone(),
        "trellis_cli" => r.trellis_cli.clone(),
        "post_replay" => r.post_replay.clone(),
        "autoremesher" => r.autoremesher.clone(),
        "skintokens" => r.skintokens.clone(),
        "kimodo" => r.kimodo.clone(),
        "hi3d" => r.hi3d.clone(),
        "lato2" => r.lato2.clone(),
        "unimate" => r.unimate.clone(),
        "wtivo" => r.wtivo.clone(),
        "d3v3" => r.d3v3.clone(),
        "vecshape" => r.vecshape.clone(),
        "audiocpp" => r.audiocpp.clone(),
        "sam3" => r.sam3.clone(),
        _ => PathBuf::new(),
    }
}

pub(super) fn engines(ui: &mut egui::Ui, studio: &mut Studio, acts: &mut Vec<Act>) {
    let r = Resolved::new(&studio.settings_edit);
    let gone = studio.status.iter().any(|c| is_engine(c) && !c.ready);
    if gone {
        ui.label(RichText::new(format!("Some engines are missing. {}", catalog::ENGINES_GONE)).size(12.5).color(*BAD));
        ui.add_space(4.0);
    }
    card(ui, |ui| {
        for (id, used, _) in engine_rows() {
            let Some(c) = studio.status.iter().find(|c| c.id == id) else { continue };
            let own = !c.route.starts_with("comes with artlab");
            ui.horizontal(|ui| {
                let (glyph, col) = mark(c);
                ui.label(RichText::new(glyph).color(col));
                fixed(ui, 190.0, RichText::new(short(c.label)).font(theme::medium(13.0)).color(*TEXT));
                ui.label(RichText::new(used).size(12.0).color(*TEXT2));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let version = catalog::ENGINES.iter().find(|e| e.id == id).map_or("", |e| e.version);
                    let (text, colour) = if own { ("your own", *theme::ACCENT) } else { (version, *TEXT3) };
                    ui.label(RichText::new(text).size(12.0).color(colour)).on_hover_text(&c.route);
                });
            });
            for m in &c.missing {
                ui.label(RichText::new(format!("Missing: {m}")).size(11.5).color(*BAD));
            }
        }
    });
    ui.add_space(8.0);
    let any_own = engine_rows()
        .iter()
        .flat_map(|(_, _, fields)| fields.iter())
        .any(|(field, _)| engine_slot(&mut studio.settings_edit.engines, field).is_some_and(|s| s.is_some()));
    egui::CollapsingHeader::new(RichText::new("Use programs of my own").size(13.0).color(*TEXT2))
        .id_salt("own-engines")
        .default_open(any_own)
        .show(ui, |ui| {
            ui.label(
                RichText::new("For trying another build. artlab's own stay in place, and artlab doesn't check that yours fits.")
                    .size(12.0)
                    .color(*TEXT3),
            );
            ui.add_space(4.0);
            for (field, bin) in engine_rows().iter().flat_map(|(_, _, fields)| fields.iter().copied()) {
                let now = resolved_bin(&r, field);
                let own = engine_slot(&mut studio.settings_edit.engines, field).is_some_and(|s| s.is_some());
                ui.horizontal(|ui| {
                    fixed(ui, 130.0, RichText::new(bin).size(12.0).color(*TEXT2));
                    let (text, colour) = match (own, now.is_file()) {
                        (true, true) => (tilde(&now), *theme::ACCENT),
                        (true, false) => (format!("{} · not found", tilde(&now)), *BAD),
                        (false, _) => ("artlab's".to_string(), *TEXT3),
                    };
                    ui.label(RichText::new(text).size(12.0).color(colour)).on_hover_text(now.display().to_string());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if own
                            && theme::link(ui, "", "Use artlab's", true).clicked()
                            && let Some(slot) = engine_slot(&mut studio.settings_edit.engines, field)
                        {
                            *slot = None;
                        }
                        if theme::link(ui, icon::FOLDER_OPEN, if own { "Change…" } else { "Choose…" }, true).clicked() {
                            acts.push(Act::Pick(Pick::Engine(field)));
                        }
                    });
                });
            }
        });
}

// ------------------------------------------------------------------------------------------------ Folders

pub(super) fn folders(ui: &mut egui::Ui, studio: &mut Studio, acts: &mut Vec<Act>) {
    let s = &mut studio.settings_edit;
    heading(ui, "Library");
    ui.label(RichText::new("Where your assets are saved: pictures, models, videos, music and their records.").size(12.0).color(*TEXT3));
    required_path_row(ui, "dir-library", &mut s.library_dir, Pick::Library, acts);
    heading(ui, "Models");
    ui.label(
        RichText::new("artlab's downloads: each in its own folder here. Files of your own in it are found too.").size(12.0).color(*TEXT3),
    );
    required_path_row(ui, "dir-models", &mut s.models_dir, Pick::Models, acts);
    heading(ui, "My models");
    ui.label(
        RichText::new("Folders with model files of your own (e.g. ~/models), searched with their subfolders. A set on Automatic finds Qwen-Image 2.1 and ACE Music in them by itself; every file is offered when you choose one for a set. LoRA folders are left out.")
            .size(12.0)
            .color(*TEXT3),
    );
    let mut remove = None;
    for (i, f) in s.model_folders.iter().enumerate() {
        ui.horizontal(|ui| {
            ui.label(RichText::new(icon::FOLDER).color(*TEXT2));
            ui.label(RichText::new(tilde(f)).size(12.5).color(if f.is_dir() { *TEXT } else { *BAD }));
            if theme::link(ui, "", "Remove", true).clicked() {
                remove = Some(i);
            }
        });
    }
    if let Some(i) = remove {
        s.model_folders.remove(i);
    }
    if theme::button(ui, icon::PLUS, "Add a folder…", true).clicked() {
        acts.push(Act::Pick(Pick::AddModelFolder));
    }
}

// ------------------------------------------------------------------------------------------------ Defaults

pub(super) fn defaults(ui: &mut egui::Ui, studio: &mut Studio) {
    let s = &mut studio.settings_edit;
    heading(ui, "Appearance");
    ui.scope(|ui| {
        ui.set_max_width(320.0);
        theme::segmented(ui, &mut s.theme, &Theme::ALL.map(|t| (t, t.label(), "")));
    });
    ui.label(theme::weak("System: dark or light as your desktop is, and it changes along."));
    heading(ui, "3D");
    egui::Grid::new("defaults-3d").num_columns(2).spacing(vec2(16.0, 8.0)).show(ui, |ui| {
        ui.label("Picture size");
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut s.picture.width).range(256..=1536).speed(32));
            ui.label("×");
            ui.add(egui::DragValue::new(&mut s.picture.height).range(256..=1536).speed(32));
        });
        ui.end_row();
        ui.label("Pictures drawn with").on_hover_text(crate::ui::PICTURE_MODEL_HELP);
        egui::ComboBox::from_id_salt("d-picture-model").selected_text(s.picture.model.label()).show_ui(ui, |ui| {
            for m in ImageModel::ALL {
                ui.selectable_value(&mut s.picture.model, m, m.label());
            }
        });
        ui.end_row();
        ui.label("FLUX.2 klein steps (for 3D / picture only)");
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut s.picture.steps).range(1..=50));
            ui.add(egui::DragValue::new(&mut s.picture.picture_only_steps).range(1..=50));
        });
        ui.end_row();
        ui.label("Edits drawn with").on_hover_text(
            "Back, sides, straight front and picture edits. Qwen-Image 2.1 (the Image studio's set in use) keeps the subject more alike \
             from view to view but takes minutes per view; FLUX.2 klein takes seconds.",
        );
        egui::ComboBox::from_id_salt("d-edit-model").selected_text(s.edit.model.label()).show_ui(ui, |ui| {
            for m in ImageModel::ALL {
                ui.selectable_value(&mut s.edit.model, m, m.label());
            }
        });
        ui.end_row();
        ui.label("Game-ready triangles (prop / character)");
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut s.game_ready.prop_triangles).range(500..=200_000).speed(500));
            ui.add(egui::DragValue::new(&mut s.game_ready.character_triangles).range(500..=200_000).speed(500));
        });
        ui.end_row();
        ui.label("Game-ready height in metres (prop / character)");
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut s.game_ready.prop_height_m).range(0.05..=100.0).speed(0.01));
            ui.add(egui::DragValue::new(&mut s.game_ready.character_height_m).range(0.05..=100.0).speed(0.01));
        });
        ui.end_row();
        ui.label("Game-ready texture");
        ui.horizontal(|ui| {
            let g = &mut s.game_ready;
            egui::ComboBox::from_id_salt("d-gr-tex").width(70.0).selected_text(format!("{}²", g.texture)).show_ui(ui, |ui| {
                for t in TEXTURE_SIZES {
                    ui.selectable_value(&mut g.texture, t, format!("{t}²"));
                }
            });
            ui.checkbox(&mut g.surface_maps, "surface maps");
            ui.checkbox(&mut g.prop_lods, "LODs for props");
        });
        ui.end_row();
        ui.label("Quick finish triangles");
        ui.add(egui::DragValue::new(&mut s.finish.faces).range(1_000..=1_000_000).speed(1000));
        ui.end_row();
        ui.label("3D detail").on_hover_text("The default for new 3D models; the Model workspace can pick another for one model.");
        crate::ui::detail_picker(ui, "d-res", &mut s.model.res);
        ui.end_row();
        ui.label("Shape guidance").on_hover_text("Higher keeps thin parts like blades; too high detaches them. 10 works well.");
        ui.add(egui::DragValue::new(&mut s.model.gss).range(1.0..=20.0).speed(0.1));
        ui.end_row();
        ui.label("Exact attention").on_hover_text("Required on AMD cards with Vulkan: the fast path gives broken shapes there.");
        ui.checkbox(&mut s.model.no_fa, "on (slower, correct)");
        ui.end_row();
    });
    heading(ui, "Image");
    egui::Grid::new("defaults-image").num_columns(2).spacing(vec2(16.0, 8.0)).show(ui, |ui| {
        ui.label("Stop Qwen-Image after idle minutes")
            .on_hover_text("sd-server holds about 6 GB of memory while it runs (0: never stop it).");
        ui.add(egui::DragValue::new(&mut s.image.idle_minutes).range(0..=240));
        ui.end_row();
        ui.label("Steps and guidance");
        ui.label(RichText::new("come from the set in use (Setup › Image)").size(12.0).color(*TEXT3));
        ui.end_row();
    });
    heading(ui, "Music");
    egui::Grid::new("defaults-music").num_columns(2).spacing(vec2(16.0, 8.0)).show(ui, |ui| {
        ui.label("CPU threads for audio.cpp");
        ui.add(egui::DragValue::new(&mut s.music.threads).range(1..=64));
        ui.end_row();
        ui.label("Steps");
        ui.label(RichText::new("come from the set in use (Setup › Music)").size(12.0).color(*TEXT3));
        ui.end_row();
    });
    ui.add_space(4.0);
    ui.label(
        RichText::new("What a studio opens with (size, Fast, length) stays in the studio and is remembered there.")
            .size(11.5)
            .color(*TEXT3),
    );
}

// ------------------------------------------------------------------------------------------------ Licences

pub(super) fn licences(ui: &mut egui::Ui, studio: &mut Studio) {
    heading(ui, "Credits");
    ui.horizontal_wrapped(|ui| {
        ui.hyperlink_to("Powered by Hi3D 1.0", "http://hi3d.ai/");
        ui.label(RichText::new("(Refine detail).").size(12.0).color(*TEXT3));
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("Music by");
        ui.hyperlink_to(artlab_engines::audiocpp::ATTRIBUTION, artlab_engines::audiocpp::ATTRIBUTION_URL);
        ui.label(
            RichText::new("(Music studio: ACE Music v1 Flash, run by audio.cpp). The music is yours; don't use it to train other AI models (licence §5.3).")
                .size(12.0)
                .color(*TEXT3),
        );
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("Video by");
        ui.hyperlink_to("MiniMax H3", "https://huggingface.co/MiniMaxAI/MiniMax-H3");
        ui.label(
            RichText::new(
                "(Video studio, run by stable-diffusion.cpp). Its licence excludes the EU, UK, US and South Korea unless MiniMax licenses you; label videos you post publicly as AI-made (the files say so in their metadata).",
            )
            .size(12.0)
            .color(*TEXT3),
        );
    });
    // Default only: sets of the person's own hold their files, and those licences are theirs to know.
    heading(ui, "Models");
    let s = studio.settings_edit.clone();
    for m in SetModel::ALL {
        let sets = s.model_sets.get(m);
        let Some(set) = sets.index_of(DEFAULT).map(|i| &sets.sets[i]) else { continue };
        let own =
            set.own_files() > 0 || set.recipe.fast.way.as_ref().is_some_and(|w| matches!(w, artlab_core::settings::FastWay::Lora { .. }));
        let text = if own {
            "has files of your own: their licences are yours to check.".to_string()
        } else {
            match m {
                SetModel::QwenImage => catalog::QWEN_IMAGE_21_LICENCE.to_string(),
                SetModel::H3 => catalog::MINIMAX_H3.licence.to_string(),
                SetModel::AceMusic => catalog::ACE_MUSIC.licence.to_string(),
                SetModel::Helper => catalog::HELPER.licence.to_string(),
            }
        };
        ui.label(RichText::new(m.label()).font(theme::medium(12.5)).color(*TEXT));
        ui.label(RichText::new(text).size(11.5).color(*TEXT3));
        ui.add_space(4.0);
    }
    heading(ui, "Engines and downloads");
    for c in studio.status.clone() {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(short(c.label)).font(theme::medium(12.5)).color(*TEXT));
            ui.label(RichText::new(c.licence).size(11.5).color(*TEXT3));
        });
    }
    ui.add_space(4.0);
    ui.label(RichText::new("Other projects and their licences: see NOTICE.").size(11.5).color(*TEXT3));
    let _ = Stroke::NONE;
}
