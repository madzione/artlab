//! Prints `views::facing_left` for side cut-outs: `facing FRONT BACK SIDE...`.
use anyhow::Result;
use artlab_geo::views::{facing_left, place_like, stage_front};
fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let front = stage_front(&image::open(&a[1])?.to_rgba8())?;
    let back = place_like(&image::open(&a[2])?.to_rgba8(), &front)?;
    for s in &a[3..] {
        let side = place_like(&image::open(s)?.to_rgba8(), &front)?;
        println!("{:+.3}  {}", facing_left(&side, &front, &back), std::path::Path::new(s).file_name().unwrap().to_string_lossy());
    }
    Ok(())
}
