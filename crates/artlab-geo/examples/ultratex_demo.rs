//! UltraTex's demo objects (`data/<id>_2048` from upstream UltraTex) as sd-cli inputs, and a score against their
//! true albedo or metal-roughness (docs/textures.md#dropping-the-background):
//!
//!     cargo run --release -p artlab-geo --example ultratex_demo -- DEMO_DIR OUTDIR [--size 1024] [--ref 0] [--score RESULT_GRID.png [--mr]]
//!
//! Writes `normals-white.png` (the six `bump_normal_world` views in UltraTex's grid, on white), `ref-white.png`
//! (`render_ref_<k>/000.webp`), `truth-white.png` / `truth-mr-white.png` and `token-masks.txt` (target, normal grid,
//! reference; as upstream's loader makes them). With `--score` it prints the mean difference per channel (0–255)
//! between a result grid and the truth, inside the object.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use artlab_geo::ultratex::{TokenMask, grid, on_white};
use image::RgbaImage;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn views(dir: &Path, sub: &str, size: u32) -> Result<Vec<RgbaImage>> {
    (0..6)
        .map(|i| {
            let p = dir.join(sub).join(format!("{i:03}.webp"));
            let img = image::open(&p).with_context(|| format!("reading {}", p.display()))?.to_rgba8();
            Ok(image::imageops::resize(&img, size, size, image::imageops::FilterType::Lanczos3))
        })
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(args.len() >= 3, "usage: ultratex_demo DEMO_DIR OUTDIR [--size 1024] [--ref 0] [--score RESULT.png [--mr]]");
    let (demo, out) = (Path::new(&args[1]), PathBuf::from(&args[2]));
    let size: u32 = arg(&args, "--size").unwrap_or_else(|| "1024".into()).parse()?;
    let k: u32 = arg(&args, "--ref").unwrap_or_else(|| "0".into()).parse()?;
    std::fs::create_dir_all(&out)?;

    let normals = views(demo, "bump_normal_world", size)?;
    let albedo = views(demo, "albedo", size)?;
    let mr = views(demo, "roughness_metallic", size)?;
    let rp = demo.join(format!("render_ref_{k}/000.webp"));
    let render = image::open(&rp).with_context(|| format!("reading {}", rp.display()))?.to_rgba8();
    let render = image::imageops::resize(&render, size, size, image::imageops::FilterType::Lanczos3);
    on_white(&grid(&normals)).save(out.join("normals-white.png"))?;
    on_white(&render).save(out.join("ref-white.png"))?;
    on_white(&grid(&albedo)).save(out.join("truth-white.png"))?;
    on_white(&grid(&mr)).save(out.join("truth-mr-white.png"))?;
    let (target, cond, reference) = (TokenMask::of_views(&albedo), TokenMask::of_views(&normals), TokenMask::of_alpha(&render));
    std::fs::write(out.join("token-masks.txt"), TokenMask::file_text(&[&target, &cond, &reference]))?;
    println!(
        "token masks: target {} / {}, normals {} / {}, reference {} / {}",
        target.kept(),
        target.keep.len(),
        cond.kept(),
        cond.keep.len(),
        reference.kept(),
        reference.keep.len()
    );

    if let Some(r) = arg(&args, "--score") {
        let result = image::open(&r).with_context(|| format!("reading {r}"))?.to_rgb8();
        let truth = grid(if args.iter().any(|a| a == "--mr") { &mr } else { &albedo });
        ensure!(result.dimensions() == truth.dimensions(), "the result is {:?}, the truth {:?}", result.dimensions(), truth.dimensions());
        let (mut sum, mut n) = ([0.0f64; 3], 0usize);
        for (a, b) in result.pixels().zip(truth.pixels()) {
            if b.0[3] < 255 {
                continue;
            }
            for c in 0..3 {
                sum[c] += (a.0[c] as f64 - b.0[c] as f64).abs();
            }
            n += 1;
        }
        let m = sum.map(|s| s / n.max(1) as f64);
        println!(
            "mean difference inside the object: R {:.1}, G {:.1}, B {:.1} (mean {:.1}) over {n} pixels",
            m[0],
            m[1],
            m[2],
            (m[0] + m[1] + m[2]) / 3.0
        );
    }
    Ok(())
}
