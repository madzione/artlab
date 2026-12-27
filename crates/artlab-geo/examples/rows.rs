//! The rig's back and sides placed by height and by the scale search (docs/four-views.md), side by side:
//! `rows FRONT BACK LEFT RIGHT OUT`. Writes front.png, {height,search}-{back,left,right}.png.
use anyhow::Result;
use artlab_geo::views::{bbox, place_back, place_like, place_side, stage_front};
fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let front = stage_front(&image::open(&a[1])?.to_rgba8())?;
    let out = std::path::Path::new(&a[5]);
    std::fs::create_dir_all(out)?;
    front.save(out.join("front.png"))?;
    let (back, left, right) = (image::open(&a[2])?.to_rgba8(), image::open(&a[3])?.to_rgba8(), image::open(&a[4])?.to_rgba8());
    let pb = place_back(&back, &front)?;
    for (name, img, placed) in
        [("back", &back, pb.clone()), ("left", &left, place_side(&left, &front, &pb)?), ("right", &right, place_side(&right, &front, &pb)?)]
    {
        let h = place_like(img, &front)?;
        println!("{name}: height {:?} search {:?}", bbox(&h), bbox(&placed));
        h.save(out.join(format!("height-{name}.png")))?;
        placed.save(out.join(format!("search-{name}.png")))?;
    }
    Ok(())
}
