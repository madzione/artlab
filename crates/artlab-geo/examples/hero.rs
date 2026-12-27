//! Hero face checks (docs/props-and-painting.md#hero-face): where the neck is, and the head crop from the model's first picture.
//!
//!     cargo run --release -p artlab-geo --example hero -- MODEL.glb [CROP.png]

use anyhow::{Context, Result};
use artlab_geo::glb::Glb;
use artlab_geo::hero;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model = std::path::PathBuf::from(args.first().context("usage: hero MODEL.glb [CROP.png]")?);
    let m = Glb::read(&model)?.textured_mesh()?;
    let lo = m.positions.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let cut = hero::neck_cut(&m.positions).context("no neck found")?;
    println!("neck at {:.3} of the height ({:.4}), top {:.4}", (cut.neck - lo) / (cut.top - lo), cut.neck, cut.top);
    let (views, scale) = artlab_geo::pixel_match::load_views(&model.with_extension("svviews"))?;
    let b = hero::head_box(&m.positions, cut.neck, &views[0], scale).context("head not in view")?;
    let (x0, y0, side) = hero::crop_square(b, views[0].image.width(), views[0].image.height());
    println!("head pixels {b:.0?} -> crop {x0},{y0} side {side}");
    if let Some(out) = args.get(1) {
        image::imageops::crop_imm(&views[0].image, x0, y0, side, side).to_image().save(out)?;
    }
    Ok(())
}
