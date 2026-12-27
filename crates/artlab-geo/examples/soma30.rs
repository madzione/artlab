//! Write a packed Kimodo clip (`.npz`) as a SOMA30 skeleton GLB, the motion file skin-tokens.cpp
//! retargets: `cargo run --release -p artlab-geo --example soma30 -- walk.npz walk-soma30.glb`

use anyhow::{Result, ensure};
use artlab_geo::motion::Clip;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(args.len() == 3, "usage: soma30 CLIP.npz OUT.glb");
    let clip = Clip::read_npz(std::path::Path::new(&args[1]))?;
    let t = clip.tpose();
    let head = t[artlab_geo::motion::soma_index("Head").unwrap()];
    println!("{} frames at {} fps; T-pose head {:?}; hips[0] {:?}", clip.frames(), clip.fps, head, clip.hips[0]);
    clip.soma30_glb().write(std::path::Path::new(&args[2]))?;
    Ok(())
}
