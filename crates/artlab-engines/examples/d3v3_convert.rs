//! VecShape / Direct3D-V3 / DINOv3 ViT-H+ safetensors → GGUF (docs/model-and-refine.md#vecshape--direct3d-v3).
//!
//!     cargo run --release -p artlab-engines --example d3v3_convert -- vecshape-dit  DIR out.gguf [q8]
//!     cargo run --release -p artlab-engines --example d3v3_convert -- vecshape-dec  DIR out.gguf
//!     cargo run --release -p artlab-engines --example d3v3_convert -- d3v3 1024     DIR out.gguf
//!     cargo run --release -p artlab-engines --example d3v3_convert -- dinov3        DIR out.gguf
use anyhow::{Result, bail};
use artlab_engines::d3v3;
use std::path::Path;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let s = match a.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["vecshape-dit", dir, out] => d3v3::convert_vecshape_dit(Path::new(dir), Path::new(out), false)?,
        ["vecshape-dit", dir, out, "q8"] => d3v3::convert_vecshape_dit(Path::new(dir), Path::new(out), true)?,
        ["vecshape-dec", dir, out] => d3v3::convert_vecshape_decoder(Path::new(dir), Path::new(out))?,
        ["d3v3", res, dir, out] => d3v3::convert_d3v3_stage(Path::new(dir), res.parse()?, Path::new(out))?,
        ["dinov3", dir, out] => d3v3::convert_dinov3(Path::new(dir), Path::new(out))?,
        _ => bail!("see the usage at the top of examples/d3v3_convert.rs"),
    };
    println!("{s:?}");
    Ok(())
}
