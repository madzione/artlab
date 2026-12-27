//! `picfit MODEL.glb CUTOUT.png [OUT.png [TURNED.glb]]`: where pixal3d's gauge camera sees a model as the cut-out shows it, the
//! fit of the d3v3 Model engine (docs/model-and-refine.md#the-chain); OUT.png shows the picture's outline (red), the model's through the
//! fitted camera (green) and both (yellow); TURNED.glb is the model turned as the picture shows it (for renders that
//! look at it as the picture does, the A/B against Pixal3D).
use artlab_geo::glb::Glb;
use artlab_geo::picture_fit::{self, FIT_PX};
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let m = Glb::read(std::path::Path::new(&a[1]))?.textured_mesh()?;
    let staged = artlab_geo::views::stage_front(&image::open(&a[2])?.to_rgba8())?;
    let t = std::time::Instant::now();
    let f = picture_fit::fit(&m.positions, &m.triangles, &staged)?;
    println!("{:.1} s: {f:?}", t.elapsed().as_secs_f32());
    if let Some(out) = a.get(3) {
        let n = FIT_PX;
        let placed: Vec<[f32; 3]> = m.positions.iter().map(|q| std::array::from_fn(|k| f.scale * q[k] + f.offset[k])).collect();
        let view = artlab_geo::pixel_match::View { cam_to_world: f.camera(), ..picture_fit::gauge_view(n) };
        let got = picture_fit::silhouette(&view, &placed, &m.triangles, 1.0, glam::DVec3::ZERO);
        let want = picture_fit::picture_mask(&staged, n);
        let img = image::RgbImage::from_fn(n, n, |x, y| {
            let i = (y * n + x) as usize;
            image::Rgb([if want[i] { 230 } else { 0 }, if got[i] { 200 } else { 0 }, 0])
        });
        img.save(out)?;
        if let Some(glb_out) = a.get(4) {
            let r = picture_fit::turn(f.yaw as f64, f.pitch as f64);
            let m: [[f32; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| r.col(j)[i] as f32));
            let mut glb = Glb::read(std::path::Path::new(&a[1]))?;
            artlab_geo::frame::rotate(&mut glb, &m)?;
            glb.write(std::path::Path::new(glb_out))?;
        }
    }
    Ok(())
}
