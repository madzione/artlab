//! UltraTex's six-view rig on a real model (docs/textures.md): writes the world-normal grid UltraTex is
//! conditioned on, the model's own paint in the same grid, and a round trip that projects that
//! paint back into an empty atlas, to see how much of the atlas six views reach.
//!
//!     cargo run --release -p artlab-geo --example ultratex_views -- MODEL.glb OUTDIR [--size 1024] [--ref CUTOUT.png (also writes token-masks.txt)] [--paint ALBEDO_GRID.png [--mr MR_GRID.png]]
//!
//! Writes `normals.png` (R = x, G = up, B = back), `normals-rig.png` (the rig's own axes),
//! `normals-white.png` / `normals-rig-white.png` (composited on white, as sd-cli takes them), `ref-white.png`
//! (with `--ref CUTOUT.png`: the cut-out framed like UltraTex's reference renders), `colour.png`, `roundtrip.png` (unreached texels magenta) and `trust.png`.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use artlab_geo::glb::Glb;
use artlab_geo::pixel_match::{PaintMesh, trust_image};
use artlab_geo::ultratex::{
    Fit, NormalColours, TokenMask, colour_views, frame_reference, grid, normal_views, on_white, project, projection_settings, reach,
};
use image::{Rgba, RgbaImage};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(args.len() >= 3, "usage: ultratex_views MODEL.glb OUTDIR [--size 1024]");
    let (model, out) = (Path::new(&args[1]), PathBuf::from(&args[2]));
    let size: u32 = arg(&args, "--size").unwrap_or_else(|| "1024".into()).parse()?;
    std::fs::create_dir_all(&out)?;

    let t0 = std::time::Instant::now();
    let tm = Glb::read(model)?.textured_mesh()?;
    let texture = tm.base_color.clone().context("model without a base colour")?;
    let mesh = PaintMesh { positions: &tm.positions, normals: &tm.normals, uvs: &tm.uvs, triangles: &tm.triangles };
    let (fit, rig) = Fit::positions(&mesh);
    println!(
        "{} vertices, {} triangles, atlas {}²; fit scale {:.3}, reach {:.3}",
        tm.positions.len(),
        tm.triangles.len(),
        texture.width(),
        fit.scale,
        reach(rig.iter().copied())
    );

    {
        use artlab_geo::pixel_match::Texels;
        let tx = Texels::new(&mesh, &rig, 512);
        let cams: Vec<glam::DVec3> =
            (0..6).map(|i| artlab_geo::ultratex::camera(i, artlab_geo::ultratex::DISTANCE).w_axis.truncate()).collect();
        let (mut pos, mut any) = (0usize, 0usize);
        for (p, n) in tx.points.iter().zip(&tx.normals) {
            let best = cams.iter().map(|c| n.dot((*c - *p).normalize())).fold(f64::MIN, f64::max);
            let worst = cams.iter().map(|c| n.dot((*c - *p).normalize())).fold(f64::MAX, f64::min);
            if best > 0.1 {
                pos += 1;
            }
            if best > 0.1 || worst < -0.1 {
                any += 1;
            }
        }
        println!(
            "outward sign {}; texels facing some camera with +n: {:.1} %, with ±n: {:.1} %",
            mesh.outward_sign(),
            pos as f64 * 100.0 / tx.points.len() as f64,
            any as f64 * 100.0 / tx.points.len() as f64
        );
    }
    let normals = normal_views(&mesh, &rig, size, NormalColours::UpInGreen);
    for (i, v) in normals.iter().enumerate() {
        let fg = v.pixels().filter(|p| p.0[3] > 0).count() as f64 / (size * size) as f64;
        println!("view {i}: foreground {:.1} %", fg * 100.0);
    }
    let fg_tokens: usize = normals
        .iter()
        .map(|v| {
            let small = image::imageops::resize(v, size / 16, size / 16, image::imageops::FilterType::Triangle);
            small.pixels().filter(|p| p.0[3] > 0).count()
        })
        .sum();
    println!("foreground tokens per grid (before the 2×2 dilation): {fg_tokens} of {}", 6 * (size / 16) * (size / 16));
    grid(&normals).save(out.join("normals.png"))?;
    on_white(&grid(&normals)).save(out.join("normals-white.png"))?;
    on_white(&grid(&normal_views(&mesh, &rig, size, NormalColours::Rig))).save(out.join("normals-rig-white.png"))?;
    if let Some(r) = arg(&args, "--ref") {
        let cut = image::open(&r).with_context(|| format!("reading {r}"))?.to_rgba8();
        let framed = frame_reference(&cut, size);
        on_white(&framed).save(out.join("ref-white.png"))?;
        // Token masks for sd-cli with artlab's token-dropping patch: target, normal grid, reference.
        let views = TokenMask::of_views(&normals);
        let reference = TokenMask::of_alpha(&framed);
        std::fs::write(out.join("token-masks.txt"), TokenMask::file_text(&[&views, &views, &reference]))?;
        views.picture().save(out.join("kept-tokens.png"))?;
        println!("token masks: grid {} of {}, reference {} of {}", views.kept(), views.keep.len(), reference.kept(), reference.keep.len());
    }
    grid(&normal_views(&mesh, &rig, size, NormalColours::Rig)).save(out.join("normals-rig.png"))?;
    let colour = colour_views(&mesh, &rig, &texture, size);
    grid(&colour).save(out.join("colour.png"))?;
    if let Some(mr) = &tm.metal_rough {
        on_white(&grid(&colour_views(&mesh, &rig, mr, size))).save(out.join("metal-rough-views.png"))?;
    }
    println!("rendered in {:.1} s", t0.elapsed().as_secs_f64());

    let t1 = std::time::Instant::now();
    let mut back = RgbaImage::from_pixel(texture.width(), texture.height(), Rgba([255, 0, 255, 255]));
    let mut set = projection_settings();
    if let Some(v) = arg(&args, "--tol") {
        set.depth_tolerance = v.parse()?;
    }
    if let Some(v) = arg(&args, "--inner") {
        set.inner_edge = v.parse()?;
    }
    if let Some(v) = arg(&args, "--edge") {
        set.edge_px = v.parse()?;
    }
    let done = project(&mut back, &mesh, &rig, &colour, &set);
    let (mut err, mut n) = (0.0f64, 0usize);
    for (i, &t) in done.trust.iter().enumerate() {
        if t >= 0.99 {
            let (x, y) = (i as u32 % back.width(), i as u32 / back.width());
            let (a, b) = (back.get_pixel(x, y).0, texture.get_pixel(x, y).0);
            err += (0..3).map(|k| (a[k] as f64 - b[k] as f64).abs()).sum::<f64>() / 3.0;
            n += 1;
        }
    }
    println!(
        "projected in {:.1} s: {:.1} % of the atlas texels reached, {:.1} % fully; mean error where full {:.2} / 255",
        t1.elapsed().as_secs_f64(),
        done.reached * 100.0,
        done.full * 100.0,
        err / n.max(1) as f64
    );
    back.save(out.join("roundtrip.png"))?;
    trust_image(&done.trust, back.width()).save(out.join("trust.png"))?;
    // The trust map seen through the rig: dark where a visible surface got no paint.
    let trust_rgba = image::DynamicImage::ImageLuma8(trust_image(&done.trust, back.width())).to_rgba8();
    let seen = colour_views(&mesh, &rig, &trust_rgba, size);
    let (mut lit, mut all) = (0usize, 0usize);
    for v in &seen {
        for p in v.pixels().filter(|p| p.0[3] > 0) {
            all += 1;
            if p.0[0] > 127 {
                lit += 1;
            }
        }
    }
    println!("visible pixels painted (trust > 0.5): {:.1} %", lit as f64 * 100.0 / all.max(1) as f64);
    grid(&seen).save(out.join("trust-views.png"))?;
    if let Some(g) = arg(&args, "--paint") {
        let grid_img = image::open(&g).with_context(|| format!("reading {g}"))?.to_rgba8();
        let t2 = std::time::Instant::now();
        let mr = match arg(&args, "--mr") {
            Some(m) => Some(image::open(&m).with_context(|| format!("reading {m}"))?.to_rgba8()),
            None => None,
        };
        let done = artlab_geo::ultratex::texture_file(
            model,
            &out.join("textured.glb"),
            &grid_img,
            mr.as_ref(),
            arg(&args, "--atlas").map(|a| a.parse()).transpose()?,
            args.iter().any(|a| a == "--fill"),
        )?
        .base;
        println!(
            "textured.glb written in {:.1} s: {:.1} % of atlas texels painted ({:.1} % fully)",
            t2.elapsed().as_secs_f64(),
            done.reached * 100.0,
            done.full * 100.0
        );
        let tm2 = Glb::read(&out.join("textured.glb"))?.textured_mesh()?;
        let m2 = PaintMesh { positions: &tm2.positions, normals: &tm2.normals, uvs: &tm2.uvs, triangles: &tm2.triangles };
        let (_, rig2) = Fit::positions(&m2);
        let tex2 = tm2.base_color.clone().context("no base colour")?;
        on_white(&grid(&colour_views(&m2, &rig2, &tex2, 512))).save(out.join("textured-views.png"))?;
        on_white(&grid(&colour_views(&mesh, &rig, &texture, 512))).save(out.join("before-views.png"))?;
    }
    Ok(())
}
