//! Prop sheets (docs/props-and-painting.md#prop-sheets): the Split step takes a sheet's 3D model apart into its props, and a
//! sheet's Game-ready runs the chain once per prop. One asset holds all the props.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use artlab_core::gameready::{GameReadyOptions, Kind};
use artlab_core::plan::Step;
use artlab_core::provenance::{FileRef, Record};
use artlab_core::{Asset, Library, Settings};
use artlab_engines::Progress;
use artlab_engines::catalog::Resolved;
use artlab_geo::gameready::{Placement, Source};
use artlab_geo::glb::{Glb, TexturedGlb};
use artlab_geo::mesh::V3;
use artlab_geo::sheet::{self, Mat3};
use tokio_util::sync::CancellationToken;

use super::{On, bake_chain, check, cpu, input, saved_views, scaled};
use crate::RunOptions;

/// One prop of a split, in `props.json` beside `props.glb`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PropReport {
    pub name: String,
    /// The prop's own mesh in the sheet's frame (`parts/<name>.glb`), so the saved cameras fit it.
    pub file: String,
    pub triangles: usize,
    /// Stand-up tilt about x and about the depth axis, degrees.
    pub tilt: [f32; 2],
    /// Turn to the front, degrees (0: not turned, e.g. a round prop).
    pub yaw: f32,
    pub yaw_gain: f32,
    /// Turned close to 45°: it may face sideways (Turn 90° fixes it).
    pub yaw_tie: bool,
    /// Turns asked for (Turn 90°), degrees.
    pub extra_turn: f32,
    /// The whole turn (rows), applied when the prop is placed.
    pub rotation: Mat3,
    /// Width, height, depth once stood up, in the sheet's units.
    pub size: V3,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SplitReport {
    /// The sheet's 3D model, relative to the asset folder (its saved cameras are Pixel Match's).
    pub model: String,
    pub loose_parts: usize,
    pub crumbs: usize,
    /// Where the names came from: "description", "given" or "numbered".
    pub names_from: String,
    pub props: Vec<PropReport>,
}

impl SplitReport {
    pub const FILE: &'static str = "props.json";

    pub fn beside(glb: &Path) -> Option<Self> {
        serde_json::from_str(&std::fs::read_to_string(glb.parent()?.join(Self::FILE)).ok()?).ok()
    }
}

/// Turns kept in (−180, 180].
fn wrap(deg: f32) -> f32 {
    let d = deg.rem_euclid(360.0);
    if d > 180.0 { d - 360.0 } else { d }
}

pub(super) async fn split(lib: &Library, asset: &Asset, opts: &RunOptions, on: On<'_>, cancel: &CancellationToken) -> Result<PathBuf> {
    let model_glb = input(lib, asset, Step::Model)?;
    let model_rel = asset.current(Step::Model).context("no 3D model")?.to_string_lossy().into_owned();
    let dir_rel = lib.next_version_path(asset, Step::Split, "");
    let dir = lib.abs(asset, &dir_rel);
    std::fs::create_dir_all(dir.join("parts"))?;

    on(Progress::new("Reading the 3D model", Some(0.0)));
    let glb = cpu(|| Glb::read(&model_glb))?;
    let mesh = cpu(|| glb.textured_mesh())?;
    let images = glb.material_images()?;
    check(cancel)?;

    let old =
        asset.current(Step::Split).map(|rel| lib.abs(asset, rel)).and_then(|p| SplitReport::beside(&p)).filter(|o| o.model == model_rel);

    on(Progress::new("Finding the props", Some(0.1)));
    // Names from the description only when it lists exactly as many props as were found.
    let count = cpu(|| sheet::split(&mesh, &[], &HashMap::new(), false)).props.len();
    ensure!(count > 0, "No props were found in the 3D model");
    let (names, names_from) = match &opts.names {
        Some(n) => (n.clone(), "given"),
        None => {
            let from_text = artlab_core::recipes::sheet_names(&asset.description);
            if from_text.len() == count { (from_text, "description") } else { (Vec::new(), "numbered") }
        }
    };
    // Turns asked for before stay with the same model, by place in the sheet (the same model always
    // splits in the same order), so they survive a rename; a new one adds to them.
    let mut turns: HashMap<String, f32> = HashMap::new();
    let final_names = sheet::prop_names(count, &names);
    if let Some(o) = &old {
        for (k, p) in o.props.iter().enumerate().filter(|(_, p)| p.extra_turn != 0.0) {
            if let Some(name) = final_names.get(k) {
                turns.insert(name.clone(), p.extra_turn);
            }
        }
    }
    if let Some((name, deg)) = &opts.turn {
        let t = turns.entry(name.clone()).or_default();
        *t = wrap(*t + deg);
    }
    on(Progress::new("Standing the props up", Some(0.2)));
    let found = cpu(|| sheet::split(&mesh, &names, &turns, true));
    check(cancel)?;

    let mut reports = Vec::new();
    let mut lineup_pos: Vec<V3> = Vec::new();
    let mut lineup_nrm: Vec<V3> = Vec::new();
    let mut lineup_uv: Vec<[f32; 2]> = Vec::new();
    let mut lineup_idx: Vec<u32> = Vec::new();
    let max_h = found
        .props
        .iter()
        .map(|p| {
            let pts: Vec<V3> = p.triangles.iter().flat_map(|&t| mesh.triangles[t]).map(|i| mesh.positions[i as usize]).collect();
            turned_size(&pts, &p.rotation())[1]
        })
        .fold(0.0f32, f32::max);
    let mut cursor = 0.0f32;
    let n = found.props.len();
    for (k, prop) in found.props.iter().enumerate() {
        on(Progress::new(format!("Writing {}", prop.name), Some(0.3 + 0.65 * k as f32 / n as f32)));
        let pm = sheet::prop_mesh(&mesh, prop);
        let file = format!("parts/{}.glb", prop.name);
        let idx: Vec<u32> = pm.triangles.iter().flatten().copied().collect();
        cpu(|| {
            Glb::from_textured(TexturedGlb {
                name: "part",
                positions: &pm.positions,
                normals: &pm.normals,
                tangents: None,
                uvs: &pm.uvs,
                indices: &idx,
                base_color: images.base_color.clone(),
                metal_rough: images.metal_rough.clone(),
                normal_map: images.normal.clone(),
                metallic: images.metallic,
                roughness: images.roughness,
            })
            .write(&dir.join(&file))
        })?;
        let rot = prop.rotation();
        let size = turned_size(&pm.positions, &rot);
        // The lineup: every prop stood up, side by side along x, sharing the sheet's texture.
        let place = Placement::turned(&pm.positions, rot, 1.0, cursor + size[0] * 0.5);
        cursor += size[0] + 0.15 * max_h;
        let base = lineup_pos.len() as u32;
        lineup_pos.extend(pm.positions.iter().map(|&p| place.apply(p)));
        lineup_nrm.extend(pm.normals.iter().map(|&d| place.turn(d)));
        lineup_uv.extend_from_slice(&pm.uvs);
        lineup_idx.extend(idx.iter().map(|i| i + base));
        reports.push(PropReport {
            name: prop.name.clone(),
            file,
            triangles: prop.triangles.len(),
            tilt: [prop.tilt.0, prop.tilt.1],
            yaw: prop.yaw,
            yaw_gain: prop.yaw_gain,
            yaw_tie: prop.yaw_tie,
            extra_turn: prop.extra_turn,
            rotation: rot,
            size,
        });
    }
    let out = dir.join("props.glb");
    cpu(|| {
        Glb::from_textured(TexturedGlb {
            name: "props",
            positions: &lineup_pos,
            normals: &lineup_nrm,
            tangents: None,
            uvs: &lineup_uv,
            indices: &lineup_idx,
            base_color: images.base_color.clone(),
            metal_rough: images.metal_rough.clone(),
            normal_map: images.normal.clone(),
            metallic: images.metallic,
            roughness: images.roughness,
        })
        .write(&out)
    })?;
    let report = SplitReport {
        model: model_rel,
        loose_parts: found.loose_parts,
        crumbs: found.crumbs,
        names_from: names_from.into(),
        props: reports,
    };
    std::fs::write(dir.join(SplitReport::FILE), serde_json::to_string_pretty(&report)?)?;
    on(Progress::new("Done", Some(1.0)));

    let mut rec = Record::new("split", "artlab prop-sheet split", FileRef::of(&out)?, &[], serde_json::to_value(&report)?);
    rec.inputs.push(FileRef::of(&model_glb)?);
    rec.inherit_licences(&model_glb);
    rec.write()?;
    Ok(dir_rel.join("props.glb"))
}

fn turned_size(points: &[V3], rot: &Mat3) -> V3 {
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for &p in points {
        let q = sheet::apply(rot, p);
        for k in 0..3 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    [0, 1, 2].map(|k| (hi[k] - lo[k]).max(0.0))
}

/// One prop of a sheet's Game-ready.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SheetPropReady {
    pub name: String,
    /// The prop's folder inside the version (`<name>/`): LODs, maps, quad OBJ.
    pub folder: String,
    pub height_m: f32,
    pub lods: Vec<super::LodReport>,
    /// What it was made from (part file, turn, options, scale): the same key is copied, not re-baked.
    pub key: String,
    /// Copied from the version before (unchanged since).
    pub reused: bool,
}

/// `sheet.json` beside a sheet's `props.glb` in `gameready-N/`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SheetReadyReport {
    pub options: GameReadyOptions,
    /// The tallest prop's height; the others keep their size relative to it.
    pub height_m: f32,
    pub props: Vec<SheetPropReady>,
    pub seconds: f64,
}

impl SheetReadyReport {
    pub const FILE: &'static str = "sheet.json";

    pub fn beside(glb: &Path) -> Option<Self> {
        serde_json::from_str(&std::fs::read_to_string(glb.parent()?.join(Self::FILE)).ok()?).ok()
    }
}

/// The saved prop defaults, lighter for a sheet's props (5,000 / 2,500 /
/// 1,000 triangles): at most 5,000 triangles and 1024² maps.
pub fn sheet_options(s: &Settings) -> GameReadyOptions {
    let mut o = s.game_ready.options(Kind::Prop);
    o.triangles = o.triangles.min(5_000);
    o.texture = o.texture.min(1024);
    o.sane()
}

/// `<old>…` files of a prop's folder copied as `<new>…`; names inside the GLBs (node, mesh,
/// material) and the OBJ/MTL references follow, so a renamed prop needs no new bake.
fn copy_renamed(from: &Path, to: &Path, old: &str, new: &str) -> Result<()> {
    std::fs::create_dir_all(to)?;
    let rename = |s: &str| match s.strip_prefix(old) {
        Some(rest) if rest.is_empty() || rest.starts_with(['-', '.', '_']) => format!("{new}{rest}"),
        _ => s.to_string(),
    };
    for e in std::fs::read_dir(from)? {
        let e = e?;
        if !e.file_type()?.is_file() {
            continue;
        }
        let file = e.file_name().to_string_lossy().into_owned();
        let target = to.join(rename(&file));
        if old == new {
            std::fs::copy(e.path(), &target)?;
        } else if file.ends_with(".glb") {
            let mut g = Glb::read(&e.path())?;
            for key in ["nodes", "meshes", "materials"] {
                if let Some(items) = g.json.get_mut(key).and_then(|v| v.as_array_mut()) {
                    for item in items {
                        if let Some(name) = item.get("name").and_then(|v| v.as_str()).map(&rename) {
                            item["name"] = serde_json::json!(name);
                        }
                    }
                }
            }
            g.write(&target)?;
        } else if file.ends_with(".obj") || file.ends_with(".mtl") {
            let text = std::fs::read_to_string(e.path())?;
            let lines: Vec<String> = text
                .lines()
                .map(|l| match l.split_once(' ') {
                    Some((k @ ("mtllib" | "map_Kd"), v)) => format!("{k} {}", rename(v)),
                    _ => l.to_string(),
                })
                .collect();
            std::fs::write(&target, lines.join("\n") + "\n")?;
        } else {
            std::fs::copy(e.path(), &target)?;
        }
    }
    Ok(())
}

pub(super) async fn game_ready(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    s: &Settings,
    opts: &RunOptions,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    let go = opts.game.clone().map(|g| g.sane()).unwrap_or_else(|| sheet_options(s));
    super::remesher_ready(r, go.remesher)?;
    let started = std::time::Instant::now();
    let split_glb = input(lib, asset, Step::Split).context("A prop sheet is made game-ready from its props; split it first")?;
    let split = SplitReport::beside(&split_glb).context("The split's props.json is missing; split the sheet again")?;
    let split_dir = split_glb.parent().context("split folder")?.to_path_buf();
    let model_glb = lib.abs(asset, Path::new(&split.model));
    let dir_rel = lib.next_version_path(asset, Step::GameReady, "");
    let dir = lib.abs(asset, &dir_rel);
    std::fs::create_dir_all(&dir)?;
    let log = dir.join("log.txt");

    on(Progress::new("Reading the props", Some(0.0)));
    let views = saved_views(&model_glb, go.pixel_match);
    // One scale for the whole sheet: the tallest prop gets the height, the rest keep their size.
    let tallest = split.props.iter().map(|p| p.size[1]).fold(0.0f32, f32::max).max(1e-9);
    let scale = go.height_m / tallest;
    let previous = asset.current(Step::GameReady).map(|rel| lib.abs(asset, rel)).filter(|p| p.is_file());
    let before = previous.as_deref().and_then(SheetReadyReport::beside);

    let n = split.props.len();
    let mut done = Vec::new();
    for (k, prop) in split.props.iter().enumerate() {
        check(cancel)?;
        let part = split_dir.join(&prop.file);
        let key = serde_json::json!({
            "part": artlab_core::hash::sha256_file(&part)?,
            "rotation": prop.rotation,
            "scale": scale,
            "options": go,
            "pixel_match": views.is_some(),
        })
        .to_string();
        let folder = prop.name.clone();
        let pdir = dir.join(&folder);
        let (lo, hi) = (0.02 + 0.93 * k as f32 / n as f32, 0.02 + 0.93 * (k + 1) as f32 / n as f32);
        // Same geometry, turn, scale and options: copied (under the new name when it was renamed).
        let old = before.as_ref().and_then(|b| b.props.iter().find(|p| p.key == key));
        if let (Some(old), Some(prev)) = (old, previous.as_ref().and_then(|p| p.parent())) {
            on(Progress::new(format!("{}: unchanged, copied", prop.name), Some(lo)));
            copy_renamed(&prev.join(&old.folder), &pdir, &old.name, &prop.name)?;
            let mut lods = old.lods.clone();
            for l in &mut lods {
                if let Some(rest) = l.file.strip_prefix(old.name.as_str()) {
                    l.file = format!("{}{rest}", prop.name);
                }
            }
            done.push(SheetPropReady { name: prop.name.clone(), folder, lods, reused: true, ..old.clone() });
            continue;
        }
        on(Progress::new(format!("{}: reading", prop.name), Some(lo)));
        let src = cpu(|| Source::load(&part))?;
        let place = Placement::turned(&src.high.positions, prop.rotation, scale, 0.0);
        let work = pdir.join("work");
        std::fs::create_dir_all(&work)?;
        let _work_guard = super::WorkDirGuard(work.clone());
        let mut part_on = scaled(on, lo, hi);
        let mut named = |mut p: Progress| {
            p.phase = format!("{} ({}/{n}): {}", prop.name, k + 1, p.phase.to_lowercase());
            part_on(p)
        };
        let (lods, _) = bake_chain(r, &src, views.as_ref(), &go, place, None, &pdir, &prop.name, &work, &log, &mut named, cancel).await?;
        std::fs::remove_dir_all(&work).ok();
        done.push(SheetPropReady { name: prop.name.clone(), folder, height_m: prop.size[1] * scale, lods, key, reused: false });
    }

    // The lineup the viewer shows: every prop's LOD0, side by side along x.
    on(Progress::new("Lining the props up", Some(0.96)));
    let out = dir.join("props.glb");
    cpu(|| -> Result<()> {
        let mut glbs = Vec::new();
        let mut cursor = 0.0f32;
        let gap = 0.15 * go.height_m;
        for p in &done {
            let mut g = Glb::read(&dir.join(&p.folder).join(format!("{}.glb", p.name)))?;
            let (lo, hi) = g.bounds()?;
            let shift = cursor - lo[0];
            cursor += hi[0] - lo[0] + gap;
            for acc in g.attribute_accessors("POSITION") {
                g.map_rows(acc, 3, |q| [q[0] + shift, q[1], q[2]])?;
                g.refresh_bounds(acc)?;
            }
            glbs.push((p.name.clone(), g));
        }
        let parts: Vec<(&str, &Glb)> = glbs.iter().map(|(n, g)| (n.as_str(), g)).collect();
        Glb::join(&parts)?.write(&out)
    })?;
    let report = SheetReadyReport { options: go, height_m: go_height(&done), props: done, seconds: started.elapsed().as_secs_f64() };
    std::fs::write(dir.join(SheetReadyReport::FILE), serde_json::to_string_pretty(&report)?)?;
    on(Progress::new("Done", Some(1.0)));

    let remesher = report.options.remesher;
    let mut rec = Record::new(
        "gameready",
        super::chain_name(remesher),
        FileRef::of(&out)?,
        &super::chain_licences(remesher),
        serde_json::to_value(&report)?,
    );
    rec.engine_version = Some(super::chain_commit(remesher).into());
    rec.inputs.push(FileRef::of(&split_glb)?);
    rec.inherit_licences(&split_glb);
    rec.seconds = Some(report.seconds);
    rec.write()?;
    Ok(dir_rel.join("props.glb"))
}

fn go_height(done: &[SheetPropReady]) -> f32 {
    done.iter().map(|p| p.height_m).fold(0.0, f32::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turns_wrap() {
        assert_eq!(wrap(270.0), -90.0);
        assert_eq!(wrap(180.0), 180.0);
        assert_eq!(wrap(-90.0 + 90.0), 0.0);
    }
}
