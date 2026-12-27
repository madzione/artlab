//! A back's likeness to the front itself (a "second front", docs/four-views.md): `sameness FRONT BACK...`.
use anyhow::Result;
use artlab_geo::views::{mirror_agreement, place_back, sameness, stage_front};
fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let front = stage_front(&image::open(&a[1])?.to_rgba8())?;
    for b in &a[2..] {
        let back = place_back(&image::open(b)?.to_rgba8(), &front)?;
        println!("sameness {:+.3}  mirrored outline {:.3}  {b}", sameness(&back, &front), mirror_agreement(&back, &front));
    }
    Ok(())
}
