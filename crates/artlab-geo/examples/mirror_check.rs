//! Outline checks for a directly drawn four-view rig (docs/four-views.md): stages the front like pixal3d.cpp,
//! places the other cut-outs at the front's height, and prints how each pair half a turn apart agrees.
//!
//!     cargo run --release -p artlab-geo --example mirror_check -- FRONT.png [--back B] [--left L] [--right R] [--out DIR]

use std::path::Path;

use anyhow::Result;
use artlab_geo::views::{mirror_agreement, place_like, stage_front};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let front = stage_front(&image::open(&args[1])?.to_rgba8())?;
    let out = arg(&args, "--out");
    if let Some(o) = &out {
        std::fs::create_dir_all(o)?;
        front.save(Path::new(o).join("view_000.png"))?;
    }
    let mut placed = std::collections::BTreeMap::new();
    for (name, az) in [("--left", 90u32), ("--back", 180), ("--right", 270)] {
        if let Some(p) = arg(&args, name) {
            let v = place_like(&image::open(&p)?.to_rgba8(), &front)?;
            if let Some(o) = &out {
                v.save(Path::new(o).join(format!("view_{az:03}.png")))?;
            }
            placed.insert(az, v);
        }
    }
    if let Some(b) = placed.get(&180) {
        println!("back vs mirrored front: {:.3}", mirror_agreement(b, &front));
    }
    if let (Some(l), Some(r)) = (placed.get(&90), placed.get(&270)) {
        println!("right vs mirrored left: {:.3}", mirror_agreement(r, l));
    }
    Ok(())
}
