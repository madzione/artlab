//! Fix spots on a model, pointing at them in its first picture (docs/props-and-painting.md#fix-a-spot).
//!
//!     cargo run --release -p artlab-geo --example fixspot -- MODEL.glb OUT.glb PX,PY[,mode[,size[,strength]]] ...
//!
//! PX, PY: a pixel of the model's first saved picture (`MODEL.svviews/view_000.png`); the spot is
//! where the ray through it first meets the model. `mode`: fill (default), smooth, repaint; `size`:
//! a share of the model's height (default 0.025).

use std::path::PathBuf;

use anyhow::{Context, Result};
use artlab_geo::spot_fix::{self, Mode, Picker, Spot};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(args.len() >= 3, "usage: fixspot MODEL.glb OUT.glb PX,PY[,mode[,size[,strength]]] ...");
    let (model, out) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]));
    let (views, scale) = artlab_geo::pixel_match::load_views(&model.with_extension("svviews"))?;
    let picker = Picker::load(&model)?;
    let mut spots = Vec::new();
    for spec in &args[2..] {
        let parts: Vec<&str> = spec.split(',').collect();
        let (x, y): (f64, f64) = (parts[0].parse()?, parts.get(1).context("PX,PY")?.parse()?);
        let mode = match parts.get(2).copied().unwrap_or("fill") {
            "smooth" => Mode::Smooth,
            "repaint" => Mode::Repaint,
            _ => Mode::Fill,
        };
        let size = parts.get(3).map(|s| s.parse()).transpose()?.unwrap_or(spot_fix::SIZE_DEFAULT);
        let strength = parts.get(4).map(|s| s.parse()).transpose()?.unwrap_or(spot_fix::STRENGTH_DEFAULT);
        let (o, d) = spot_fix::view_ray(&views[0], scale, x + 0.5, y + 0.5);
        let (p, n) = picker.cast(o, d).with_context(|| format!("pixel {x},{y} misses the model"))?;
        eprintln!("{spec}: point {p:?}, normal {n:?}");
        spots.push(Spot { point: p, size, mode, strength }.checked().map_err(anyhow::Error::msg)?);
    }
    let t = std::time::Instant::now();
    let report = spot_fix::fix_file(&model, &out, &spots, Some((&views, scale)))?;
    eprintln!("{:.2} s", t.elapsed().as_secs_f64());
    println!("{}", serde_json::to_string_pretty(&report)?);
    println!("{}", serde_json::to_string(&spots)?);
    Ok(())
}
