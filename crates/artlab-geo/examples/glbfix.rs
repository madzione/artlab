//! Dev tool: apply artlab's post-replay fixes (upright frame + core-glTF textures) to a GLB.
//!     cargo run -p artlab-geo --example glbfix -- IN.glb OUT.glb
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(args.len() == 3, "usage: glbfix IN.glb OUT.glb");
    let mut glb = artlab_geo::glb::Glb::read(std::path::Path::new(&args[1]))?;
    artlab_geo::frame::stand_up(&mut glb)?;
    let n = artlab_geo::textures::webp_to_core(&mut glb, 92)?;
    glb.write(std::path::Path::new(&args[2]))?;
    println!("{} triangles, {n} textures re-encoded -> {}", glb.triangles(), args[2]);
    Ok(())
}
