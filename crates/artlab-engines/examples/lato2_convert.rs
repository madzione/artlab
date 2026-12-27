//! LATO.2's checkpoints → one GGUF (docs/game-ready.md#triangles-with-lato2), outside `artlab install`: `lato2_convert MODELS_DIR OUT.gguf
//! [--f32]`.
use anyhow::{Result, ensure};
use std::path::Path;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 3, "usage: lato2_convert DIR OUT.gguf [--f32]");
    let s = artlab_engines::lato2::convert_checkpoints_as(Path::new(&a[1]), Path::new(&a[2]), !a.iter().any(|x| x == "--f32"))?;
    println!("{s:?}");
    Ok(())
}
