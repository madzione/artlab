//! Hi3D v1.0 (Refine detail, docs/model-and-refine.md#hi3d): the GGUFs the hi3d engine reads, made from the downloaded
//! safetensors by [`crate::gguf`] as the last step of `artlab install hi3d`.
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::catalog::HI3D;
use crate::gguf::{Convert, Summary, convert};

/// (GGUF written into the set's folder, safetensors it comes from, config stored with it, how it is converted).
fn plan() -> Vec<(&'static str, &'static str, Option<&'static str>, Convert)> {
    let base = |arch: &str, name: &str| Convert { arch: arch.into(), name: name.into(), ..Convert::default() };
    vec![
        // Stored precision kept: f16 torso, f32 adaLN / timestep MLP / norms (as upstream runs them).
        (
            "hi3d-transformer-512.gguf",
            "transformer_512/model.safetensors",
            Some("transformer_512/config.json"),
            base("hi3d", "transformer_512"),
        ),
        (
            "hi3d-transformer-1024.gguf",
            "transformer_1024/model.safetensors",
            Some("transformer_1024/config.json"),
            base("hi3d", "transformer_1024"),
        ),
        ("hi3d-vae.gguf", "vae/model.safetensors", Some("vae/config.json"), base("hi3d-vae", "vae")),
        // The encoders run in f32 upstream ("conditioner numerics are fixed to fp32").
        ("dinov2-large.gguf", "dinov2-large/model.safetensors", Some("dinov2-large/config.json"), base("dinov2", "dinov2-large")),
        (
            "clip-vit-large-patch14-vision.gguf",
            "clip-vit-large-patch14/model.safetensors",
            Some("clip-vit-large-patch14/config.json"),
            Convert {
                skip: vec!["text_model.".into(), "text_projection".into(), "visual_projection".into(), "logit_scale".into()],
                ..base("clip-vision", "clip-vit-large-patch14")
            },
        ),
    ]
}

/// The GGUF files, by name.
pub fn gguf_files() -> Vec<&'static str> {
    plan().into_iter().map(|p| p.0).collect()
}

pub fn gguf_path(models_dir: &Path, name: &str) -> PathBuf {
    HI3D.path(models_dir).join(name)
}

/// GGUFs not made yet.
pub fn missing_gguf(models_dir: &Path) -> Vec<&'static str> {
    gguf_files().into_iter().filter(|n| !gguf_path(models_dir, n).is_file()).collect()
}

/// Downloads already converted (their GGUF is there): only the conversion reads them, so they may be deleted.
pub fn converted_sources(models_dir: &Path) -> Vec<String> {
    plan().into_iter().filter(|p| gguf_path(models_dir, p.0).is_file()).map(|p| p.1.to_string()).collect()
}

/// Convert every safetensors file whose GGUF is missing. `on(i, n, name)` before each one.
pub fn convert_all(models_dir: &Path, mut on: impl FnMut(usize, usize, &'static str)) -> Result<Vec<(&'static str, Summary)>> {
    let dir = HI3D.path(models_dir);
    let todo: Vec<_> = plan().into_iter().filter(|p| !dir.join(p.0).is_file()).collect();
    let n = todo.len();
    let mut out = vec![];
    for (i, (dst, src, cfg, mut c)) in todo.into_iter().enumerate() {
        on(i, n, dst);
        if let Some(cfg) = cfg {
            c.config_json = Some(std::fs::read_to_string(dir.join(cfg)).with_context(|| format!("read {cfg}"))?);
        }
        let s = convert(&dir.join(src), &dir.join(dst), &c).with_context(|| format!("convert {src}"))?;
        out.push((dst, s));
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------ the engine

/// The refine grids artlab offers (docs/model-and-refine.md#hi3d).
pub const RESOLUTIONS: [u32; 3] = [512, 1024, 1536];

/// The refine grid for a model built at `detail`: the smallest that is not coarser than the model. A refine below the
/// model's own detail loses relief (seen on a 1536 model refined at 1024).
pub fn grid_for(detail: u32) -> u32 {
    RESOLUTIONS.into_iter().find(|r| *r >= detail).unwrap_or(RESOLUTIONS[RESOLUTIONS.len() - 1])
}

/// Faces of the refined mesh by default (hi3d-cli `--faces`): upstream's own target at 512 and 1024 (docs/model-and-refine.md#hi3d).
pub const FACES: u32 = 1_000_000;

/// The face counts the studio offers for a refine (docs/model-and-refine.md#hi3d); the CLI takes any count in `FACE_RANGE`.
pub const FACE_CHOICES: [u32; 3] = [400_000, 1_000_000, 2_000_000];

/// The face counts a refine accepts.
pub const FACE_RANGE: std::ops::RangeInclusive<u32> = 50_000..=4_000_000;

pub struct RefineRequest {
    pub image: PathBuf,
    pub mesh: PathBuf,
    pub out: PathBuf,
    pub res: u32,
    pub seed: u64,
    pub faces: u32,
}

pub fn refine_command(r: &crate::catalog::Resolved, req: &RefineRequest) -> crate::process::Invocation {
    crate::process::Invocation::new(&r.hi3d)
        .arg("--models")
        .arg(HI3D.path(&r.models_dir))
        .arg("--image")
        .arg(&req.image)
        .arg("--mesh")
        .arg(&req.mesh)
        .arg("--out")
        .arg(&req.out)
        .args(["--res".to_string(), req.res.to_string(), "--seed".into(), (req.seed % (1 << 32)).to_string()])
        .args(["--faces".to_string(), req.faces.to_string()])
}

/// A progress phase and fraction (0..1 of the engine's run) from one `[hi3d]` line.
pub fn progress(line: &str) -> Option<(String, f32)> {
    let rest = line.trim().strip_prefix("[hi3d] ")?;
    if rest.starts_with("conditioning") {
        return Some(("Reading the picture".into(), 0.02));
    }
    let after = rest.split_once(": ").map(|(_, b)| b).unwrap_or(rest);
    if let Some(ev) = rest.split_once(" evaluation ").map(|(_, b)| b) {
        let (i, n) = ev.split_once('/')?;
        let (i, n): (f32, f32) = (i.trim().parse().ok()?, n.trim().parse().ok()?);
        return Some(("Refining the shape".into(), 0.03 + 0.85 * i / n.max(1.0)));
    }
    if let Some(level) = rest.split_once(" decode level ").map(|(_, b)| b) {
        let l: f32 = level.split(':').next()?.trim().parse().ok()?;
        return Some(("Decoding the surface".into(), 0.89 + 0.02 * l));
    }
    if rest.contains(" done in ") && after.contains("faces") {
        return Some(("Cleaning up the mesh".into(), 0.97));
    }
    None
}

/// `[hi3d] done 400000 faces, grids 128, 272s` → (faces, grids).
pub fn parse_done(line: &str) -> Option<(u64, Vec<u32>)> {
    let rest = line.trim().strip_prefix("[hi3d] done ")?;
    let (faces, rest) = rest.split_once(" faces, grids ")?;
    let grids = rest.split(',').map_while(|g| g.trim().split_whitespace().next()?.parse().ok()).collect();
    Some((faces.parse().ok()?, grids))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_progress_and_done() {
        let s = artlab_core::Settings { models_dir: "/m".into(), engines_dir: "/e".into(), ..Default::default() };
        let r = crate::catalog::Resolved::new(&s);
        let req =
            RefineRequest { image: "/w/f.png".into(), mesh: "/w/c.obj".into(), out: "/w/r.obj".into(), res: 1024, seed: 7, faces: FACES };
        let inv = refine_command(&r, &req);
        let args: Vec<String> = inv.args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(
            args,
            [
                "--models", "/m/hi3d", "--image", "/w/f.png", "--mesh", "/w/c.obj", "--out", "/w/r.obj", "--res", "1024", "--seed", "7",
                "--faces", "1000000"
            ]
        );
        assert!(inv.program.ends_with("hi3d-d1b4926-e3/hi3d-cli"));
        let (p, f) = progress("[hi3d] pass 2/2 evaluation 45/89").unwrap();
        assert_eq!(p, "Refining the shape");
        assert!((f - (0.03 + 0.85 * 45.0 / 89.0)).abs() < 1e-6);
        assert_eq!(progress("[hi3d] pass 2/2 decode level 3: 3658239 points").unwrap().1, 0.95);
        assert!(progress("ggml_vulkan: Found 1 Vulkan devices").is_none());
        assert_eq!(parse_done("[hi3d] done 400000 faces, grids 128, 272s"), Some((400000, vec![128])));
        assert_eq!(parse_done("[hi3d] done 999999 faces, grids 64,128, 263s"), Some((999999, vec![64, 128])));
        assert_eq!([grid_for(512), grid_for(1024), grid_for(1280), grid_for(1536), grid_for(2048)], [512, 1024, 1536, 1536, 1536]);
    }
}
