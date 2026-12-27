//! kimodo.cpp (`kmd-generate`): NVIDIA Kimodo's text-to-motion model in C++/GGML (docs/rig-and-moves.md#new-moves-from-a-sentence). It
//! writes `root_positions.f32` (frames × 3) and `local_rotations_xyzw.f32` (frames × 30 × 4) for
//! the SOMA 30-joint control skeleton, at 30 frames a second.

use std::path::{Path, PathBuf};

use crate::catalog::{KIMODO_SOMA, Resolved};
use crate::process::Invocation;

/// Kimodo's frame rate.
pub const FPS: f32 = 30.0;
/// The length a prompt may ask for, in frames (kimodo.cpp's demo: 2 to 5 seconds).
pub const MIN_FRAMES: u32 = 60;
pub const MAX_FRAMES: u32 = 150;
/// Diffusion steps (the demo's default).
pub const STEPS: u32 = 100;

pub const MOTION_FILE: &str = "kimodo-soma-rp-v1.1-f32.gguf";
/// The text encoder; `tokenizer.gguf` must sit beside it.
pub const TEXT_FILE: &str = "text/Llama-3-Kimodo-Q8_0.gguf";

pub struct MoveRequest {
    pub prompt_file: PathBuf,
    pub frames: u32,
    pub steps: u32,
    pub seed: u64,
    pub out_dir: PathBuf,
}

pub fn generate_command(r: &Resolved, req: &MoveRequest) -> Invocation {
    Invocation::new(&r.kimodo)
        .arg(KIMODO_SOMA.file(&r.models_dir, MOTION_FILE))
        .arg(KIMODO_SOMA.file(&r.models_dir, TEXT_FILE))
        .arg(&req.prompt_file)
        .arg(req.frames.to_string())
        .arg(req.steps.to_string())
        .arg(req.seed.to_string())
        .arg(&req.out_dir)
}

/// The two streams `kmd-generate` writes into its output folder.
pub fn outputs(out_dir: &Path) -> (PathBuf, PathBuf) {
    (out_dir.join("root_positions.f32"), out_dir.join("local_rotations_xyzw.f32"))
}

/// Little-endian floats.
pub fn read_f32(path: &Path) -> std::io::Result<Vec<f32>> {
    Ok(std::fs::read(path)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// `generated 120 frames with 30 joints` → (120, 30).
pub fn parse_done(line: &str) -> Option<(u32, u32)> {
    let rest = line.trim().strip_prefix("generated ")?;
    let (frames, rest) = rest.split_once(" frames with ")?;
    let joints = rest.strip_suffix(" joints")?;
    Some((frames.parse().ok()?, joints.parse().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_and_output() {
        let s = artlab_core::Settings { models_dir: "/m".into(), engines_dir: "/e".into(), ..Default::default() };
        let r = Resolved::new(&s);
        let req = MoveRequest { prompt_file: "/w/p.txt".into(), frames: 120, steps: 100, seed: 7, out_dir: "/w/out".into() };
        let inv = generate_command(&r, &req);
        let args: Vec<String> = inv.args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(
            args,
            ["/m/kimodo/kimodo-soma-rp-v1.1-f32.gguf", "/m/kimodo/text/Llama-3-Kimodo-Q8_0.gguf", "/w/p.txt", "120", "100", "7", "/w/out"]
        );
        assert!(inv.program.ends_with("kimodo-75ed52d/kmd-generate"));
        assert_eq!(parse_done("generated 120 frames with 30 joints\n"), Some((120, 30)));
        assert_eq!(parse_done("loading"), None);
    }
}
