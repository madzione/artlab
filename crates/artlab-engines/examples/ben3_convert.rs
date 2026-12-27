//! `ben3.pth` → `ben3.gguf` (docs/images-for-3d.md#cut-out), as `artlab install ben3` does it.
//!
//!     cargo run --release -p artlab-engines --example ben3_convert -- ben3.pth ben3.gguf
use anyhow::{Result, ensure};
use std::path::Path;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 3, "usage: ben3_convert ben3.pth ben3.gguf");
    let s = artlab_engines::ben3::convert(Path::new(&a[1]), Path::new(&a[2]))?;
    println!("{s:?}");
    Ok(())
}
