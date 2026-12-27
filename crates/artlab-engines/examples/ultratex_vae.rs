//! The FLUX.2 VAE with UltraTex's fine-tuned decoder (docs/textures.md), as sd.cpp loads it:
//!
//!     cargo run --release -p artlab-engines --example ultratex_vae -- flux2-vae.safetensors decoder.pt OUT.safetensors
use anyhow::{Result, ensure};
use std::path::Path;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 4, "usage: ultratex_vae VAE.safetensors decoder.pt OUT.safetensors");
    let t = std::time::Instant::now();
    let n = artlab_engines::torch_pt::vae_with_decoder(Path::new(&a[1]), Path::new(&a[2]), Path::new(&a[3]))?;
    println!("{n} decoder tensors replaced in {:.1} s -> {}", t.elapsed().as_secs_f64(), a[3]);
    Ok(())
}
