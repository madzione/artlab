//! Experiment driver for the four-view rig (docs/four-views.md): stage front, left, back and right around a
//! single-view model, the way the Model step does, with given pictures or the model's own renders.
//!
//!     cargo run --release -p artlab-geo --example views4 -- SV_MODEL.glb SV.svviews OUTDIR \
//!         [--back B.png] [--left L.png] [--right R.png] [--size 768] [--only 0,180]
//!
//! The front is the single-view run's own staged picture. A given cut-out is put onto the model's
//! outline from that side; a missing one is the model's render. Prints each view's outline
//! agreement with the model. `--only` keeps just the listed azimuths. Writes `view_AAA.png`,
//! `render_AAA.png` (always) and `transforms.json`. Any model can be rendered through the
//! single-view cameras, which is how docs/four-views.md compares builds.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use artlab_geo::glb::Glb;
use artlab_geo::pixel_match::{PaintMesh, load_views};
use artlab_geo::views::{AZIMUTHS, RigView, outline_agreement, place_like, render, turntable, write_rig};
use image::imageops::FilterType;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(args.len() >= 4, "usage: views4 SV_MODEL.glb SV.svviews OUTDIR [--back B] [--left L] [--right R] [--size N] [--only 0,180]");
    let (model, svviews, out) = (Path::new(&args[1]), Path::new(&args[2]), PathBuf::from(&args[3]));
    let size: u32 = arg(&args, "--size").unwrap_or_else(|| "768".into()).parse()?;
    let only: Option<Vec<u32>> = arg(&args, "--only").map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect());
    std::fs::create_dir_all(&out)?;

    let (cams, mesh_scale) = load_views(svviews)?;
    let front = cams.first().context("no camera")?;
    let tm = Glb::read(model)?.textured_mesh()?;
    let texture = tm.base_color.clone().context("model without a base colour")?;
    let mesh = PaintMesh { positions: &tm.positions, normals: &tm.normals, uvs: &tm.uvs, triangles: &tm.triangles };

    let mut rig = Vec::new();
    for az in AZIMUTHS {
        let cam = turntable(front.cam_to_world, az);
        let shot = render(&mesh, &texture, mesh_scale, cam, front.fov_x, size);
        shot.save(out.join(format!("render_{az:03}.png")))?;
        if only.as_ref().is_some_and(|o| !o.contains(&az)) {
            continue;
        }
        let given = match az {
            90 => arg(&args, "--left"),
            180 => arg(&args, "--back"),
            270 => arg(&args, "--right"),
            _ => None,
        };
        let (image, source) = match (az, given) {
            (0, _) => (image::imageops::resize(&front.image, size, size, FilterType::Lanczos3), "front picture".to_string()),
            (_, Some(p)) => (place_like(&image::open(&p).with_context(|| format!("reading {p}"))?.to_rgba8(), &shot)?, p),
            (_, None) => (shot.clone(), "render of the model".to_string()),
        };
        println!("azimuth {az:>3}: outline agreement {:.3}  {source}", outline_agreement(&image, &shot));
        rig.push(RigView { azimuth: az, image, cam_to_world: cam });
    }
    write_rig(&out, &rig, front.fov_x, mesh_scale)
}
