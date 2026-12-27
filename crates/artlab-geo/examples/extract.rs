//! Try the edges of an extraction (docs/image-studio.md#extract), with BEN3's cut-out of the same picture or without:
//!     cargo run --release -p artlab-geo --example extract -- picture.png mask.png out.png CELL [cutout.png]
//! or the background without the things, from an edit of the whole picture:
//!     cargo run --release -p artlab-geo --example extract -- without picture.png edited.png out.png mask.png…
use anyhow::{Result, ensure};
use artlab_geo::{extract, picture, studio};
use image::{GrayImage, Luma};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.first().is_some_and(|w| w == "without") {
        ensure!(a.len() >= 5, "usage: extract without PICTURE EDITED OUT.png MASK…");
        let masks = a[4..].iter().map(|m| Ok(picture::open(m)?.to_luma8())).collect::<Result<Vec<_>>>()?;
        let t = std::time::Instant::now();
        extract::without(&masks, &picture::open(&a[1])?.to_rgba8(), &picture::open(&a[2])?.to_rgba8()).save(&a[3])?;
        println!("{} {:.2?}", a[3], t.elapsed());
        return Ok(());
    }
    ensure!(a.len() >= 4, "usage: extract PICTURE MASK OUT.png CELL [CUTOUT]");
    let pic = picture::open(&a[0])?.to_rgba8();
    let mask = picture::open(&a[1])?.to_luma8();
    let matte = match a.get(4) {
        Some(p) => studio::uncrop(&pic, &picture::open(p)?.to_rgba8())
            .map(|m| GrayImage::from_fn(m.width(), m.height(), |x, y| Luma([m.get_pixel(x, y).0[3]]))),
        None => None,
    };
    let t = std::time::Instant::now();
    let out = extract::lift(&pic, &extract::fit(&mask, matte.as_ref(), a[3].parse()?));
    extract::cropped(&out, 0.04).unwrap_or(out).save(&a[2])?;
    println!("{} matte {} {:.2?}", a[2], matte.is_some(), t.elapsed());
    Ok(())
}
