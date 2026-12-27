//! LATO.2 (Game-ready triangle meshes, docs/game-ready.md#triangles-with-lato2): the GGUFs the lato2 engine reads, made from the downloaded
//! PyTorch checkpoints and DINOv2 safetensors as the last step of `artlab install lato2`.
//!
//! - `lato2.gguf`: the six inference checkpoints in one file. Each one's tensors get a short prefix (GGML names are
//!   capped at 63 bytes): `vf.` V-Flow, `vv.` V-VAE (decoder half only), `oh.` offset head, `tf.` T-Flow, `tv.` T-VAE
//!   (decoder half only), `ve.` voxel encoder. Every checkpoint's own `config` goes along as `lato2.<prefix>config`.
//!   Matrices are stored f16 (the checkpoints are f32; upstream runs V-Flow and T-VAE in bf16 anyway), vectors f32.
//!   The voxel encoder's dense kernels `[Co, Ci, 3, 3, 3]` are stored like sparse ones, `[Co, 27, Ci]` with tap
//!   `kd·9 + kh·3 + kw`, so the engine runs them with the same gather convolution.
//! - `dinov2-reg-large.gguf`: DINOv2-L/14 with registers, names as in the safetensors, f32 (as Hi3D's DINOv2).
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};

use crate::catalog::LATO2;
use crate::gguf::{Convert, SafeTensor, Summary, convert, write_gguf};
use crate::torch_pt::Checkpoint;

/// (checkpoint, prefix, tensor name prefixes left out: the encoder halves, which only training needs).
const PARTS: [(&str, &str, &[&str]); 6] = [
    ("vflow.pt", "vf.", &[]),
    ("vvae.pt", "vv.", &["encoder."]),
    ("offset_head.pt", "oh.", &[]),
    ("tflow.pt", "tf.", &[]),
    ("tvae.pt", "tv.", &["encoder.", "point_net.", "point_embed.", "point_fusion."]),
    ("voxel_encoder.pt", "ve.", &[]),
];

pub const GGUF: &str = "lato2.gguf";
pub const DINO_GGUF: &str = "dinov2-reg-large.gguf";

pub fn gguf_path(models_dir: &Path, name: &str) -> PathBuf {
    LATO2.path(models_dir).join(name)
}

/// GGUFs not made yet.
pub fn missing_gguf(models_dir: &Path) -> Vec<&'static str> {
    [GGUF, DINO_GGUF].into_iter().filter(|n| !gguf_path(models_dir, n).is_file()).collect()
}

/// Downloads already converted (their GGUF is there): only the conversion reads them, so they may be deleted.
/// The DINOv2 config stays (small).
pub fn converted_sources(models_dir: &Path) -> Vec<String> {
    let mut out = vec![];
    if gguf_path(models_dir, GGUF).is_file() {
        out.extend(PARTS.iter().map(|p| p.0.to_string()));
    }
    if gguf_path(models_dir, DINO_GGUF).is_file() {
        out.push("dinov2-reg-large/model.safetensors".to_string());
    }
    out
}

/// Convert whatever is missing. `on(i, n, name)` before each file.
pub fn convert_all(models_dir: &Path, mut on: impl FnMut(usize, usize, &'static str)) -> Result<Vec<(&'static str, Summary)>> {
    let dir = LATO2.path(models_dir);
    let todo = missing_gguf(models_dir);
    let mut out = vec![];
    for (i, name) in todo.iter().enumerate() {
        on(i, todo.len(), name);
        let s = if *name == GGUF {
            convert_checkpoints(&dir, &dir.join(GGUF))?
        } else {
            let c = Convert {
                arch: "dinov2".into(),
                name: "dinov2-with-registers-large".into(),
                config_json: Some(std::fs::read_to_string(dir.join("dinov2-reg-large/config.json")).context("DINOv2 config")?),
                ..Convert::default()
            };
            convert(&dir.join("dinov2-reg-large/model.safetensors"), &dir.join(DINO_GGUF), &c)?
        };
        out.push((*name, s));
    }
    Ok(out)
}

/// The six checkpoints of `dir` → one GGUF at `dst`.
pub fn convert_checkpoints(dir: &Path, dst: &Path) -> Result<Summary> {
    convert_checkpoints_as(dir, dst, true)
}

/// [`convert_checkpoints`] with the matrices in f16 (the product) or kept f32 (for precision checks).
pub fn convert_checkpoints_as(dir: &Path, dst: &Path, matrices_f16: bool) -> Result<Summary> {
    let mut cks = vec![];
    let mut tensors = vec![];
    // (checkpoint index, name inside it, permute a dense 3D kernel) per GGUF tensor, in `tensors` order.
    let mut source = vec![];
    let mut configs = vec![];
    for (k, (file, prefix, skip)) in PARTS.iter().enumerate() {
        let ck = Checkpoint::open(&dir.join(file))?;
        configs.push((format!("lato2.{prefix}config"), ck.object["config"].to_string()));
        for (name, t) in &ck.tensors {
            let Some(short) = name.strip_prefix("state_dict.") else { continue };
            if skip.iter().any(|s| short.starts_with(s)) {
                continue;
            }
            // A dense Conv3d kernel (the voxel encoder's) is [Co, Ci, 3, 3, 3]; spconv's are [Co, 3, 3, 3, Ci].
            // 1×1×1 kernels become [Co, Ci] matrices. A dense one ([Co, Ci, 1, 1, 1]) is one already; spconv's
            // ([Co, 1, 1, 1, Ci]) runs through spconv's conv1x1 shortcut, which reads the buffer as [Ci, Co] without
            // transposing it, and the checkpoints were trained that way (the demo Space's conv_torch.py reproduces
            // it), so its matrix is that buffer transposed.
            let dense = t.shape.len() == 5 && t.shape[2..] == [3, 3, 3];
            let spconv_1x1 = t.shape.len() == 5 && t.shape[1..4] == [1, 1, 1];
            let dense_1x1 = t.shape.len() == 5 && t.shape[2..] == [1, 1, 1];
            let shape = if dense {
                vec![t.shape[0], 3, 3, 3, t.shape[1]]
            } else if spconv_1x1 {
                vec![t.shape[0], t.shape[4]]
            } else if dense_1x1 {
                vec![t.shape[0], t.shape[1]]
            } else {
                t.shape.clone()
            };
            let gname = format!("{prefix}{short}");
            ensure!(gname.len() < 64, "{gname}: longer than GGML_MAX_NAME");
            tensors.push(SafeTensor { name: gname, dtype: "F32".into(), shape, start: 0, end: 0 });
            let how = if dense {
                Layout::Dense(t.shape[0], t.shape[1])
            } else if spconv_1x1 {
                Layout::Spconv1x1(t.shape[4], t.shape[0])
            } else {
                Layout::AsIs
            };
            source.push((k, name.clone(), how));
        }
        cks.push(ck);
    }
    let c = Convert {
        arch: "lato2".into(),
        name: "LATO.2 v1.0+rl".into(),
        matrices_f16,
        keep_f32: vec!["rms_norm.gamma".into()],
        ..Convert::default()
    };
    let extra: Vec<(&str, String)> = configs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let mut next = 0usize;
    write_gguf(tensors, dst, &c, &extra, |_| {
        let (k, name, how) = &source[next];
        next += 1;
        let mut v = cks[*k].read_f32(name)?;
        match *how {
            Layout::Dense(co, ci) => v = permute_dense_kernel(&v, co, ci),
            Layout::Spconv1x1(ci, co) => v = transpose(&v, ci, co),
            Layout::AsIs => {}
        }
        Ok(v.iter().flat_map(|x| x.to_le_bytes()).collect())
    })
}

// ------------------------------------------------------------------------------------------------ running it

/// T-Flow's limit: the most vertices LATO.2 can connect (`--vertices` 200..=10,000, and the engine fails above it).
pub const MAX_VERTICES: u32 = 10_000;
pub const MIN_VERTICES: u32 = 200;

/// One `lato2-cli` run: the request `artlab_geo::lato::write_request` wrote, and the vertex count to aim at.
pub struct GenerateRequest {
    pub input: PathBuf,
    pub out: PathBuf,
    pub vertices: u32,
    pub seed: u64,
}

pub fn generate_command(r: &crate::catalog::Resolved, req: &GenerateRequest) -> crate::process::Invocation {
    crate::process::Invocation::new(&r.lato2)
        .arg("--models")
        .arg(LATO2.path(&r.models_dir))
        .arg("--input")
        .arg(&req.input)
        .arg("--out")
        .arg(&req.out)
        .args(["--vertices".to_string(), req.vertices.clamp(MIN_VERTICES, MAX_VERTICES).to_string()])
        .args(["--seed".to_string(), (req.seed % (1 << 32)).to_string()])
}

/// A progress phase and fraction (0..1 of the engine's run) from one `[lato2]` line. The vertex flow takes about
/// half of a run, the topology flow most of the rest.
pub fn progress(line: &str) -> Option<(String, f32)> {
    let rest = line.trim().strip_prefix("[lato2] ")?;
    let step = |tail: &str| -> Option<f32> {
        let (i, n) = tail.split_once('/')?;
        Some(i.trim().parse::<f32>().ok()? / n.trim().parse::<f32>().ok()?.max(1.0))
    };
    if rest.starts_with("conditioning") {
        return Some(("Looking at the model".into(), 0.05));
    }
    if let Some(t) = rest.strip_prefix("vertex flow ") {
        return Some(("Placing vertices".into(), 0.05 + 0.5 * step(t)?));
    }
    if rest.starts_with("vertex decode") {
        return Some(("Placing vertices".into(), 0.56));
    }
    if let Some(t) = rest.strip_prefix("topology flow ") {
        return Some(("Connecting them".into(), 0.6 + 0.35 * step(t)?));
    }
    if rest.contains(" edges ") {
        return Some(("Connecting them".into(), 0.97));
    }
    None
}

/// `[lato2] 6262 vertices (target 10000) 31.2s` → (made, asked).
pub fn parse_vertices(line: &str) -> Option<(u32, u32)> {
    let rest = line.trim().strip_prefix("[lato2] ")?;
    let (made, rest) = rest.split_once(" vertices (target ")?;
    let asked = rest.split(')').next()?;
    Some((made.trim().parse().ok()?, asked.trim().parse().ok()?))
}

/// How a checkpoint tensor's elements are rearranged for the GGUF.
#[derive(Clone, Copy)]
enum Layout {
    AsIs,
    /// A dense 3x3x3 kernel with (Co, Ci).
    Dense(usize, usize),
    /// spconv's 1x1x1 kernel, whose buffer is used as [Ci, Co] (Ci, Co).
    Spconv1x1(usize, usize),
}

/// A row-major `[rows, cols]` matrix → `[cols, rows]`.
fn transpose(v: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; v.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = v[r * cols + c];
        }
    }
    out
}

/// `[Co, Ci, 27]` → `[Co, 27, Ci]`.
fn permute_dense_kernel(v: &[f32], co: usize, ci: usize) -> Vec<f32> {
    let mut out = vec![0.0; v.len()];
    for o in 0..co {
        for i in 0..ci {
            for t in 0..27 {
                out[(o * 27 + t) * ci + i] = v[(o * ci + i) * 27 + t];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_and_progress() {
        let s = artlab_core::Settings { models_dir: "/m".into(), engines_dir: "/e".into(), ..Default::default() };
        let r = crate::catalog::Resolved::new(&s);
        let req = GenerateRequest { input: "/w/in.bin".into(), out: "/w/out.bin".into(), vertices: 12_000, seed: 7 };
        let c = generate_command(&r, &req).display();
        assert!(c.starts_with("/e/lato2-d1b4926-e1/lato2-cli --models /m/lato2 --input /w/in.bin"), "{c}");
        assert!(c.ends_with("--vertices 10000 --seed 7"), "{c}");
        assert_eq!(progress("[lato2] vertex flow 12/24"), Some(("Placing vertices".into(), 0.3)));
        assert!(progress("[lato2] topology flow 50/50").is_some_and(|p| (p.1 - 0.95).abs() < 1e-6));
        assert_eq!(progress("something else"), None);
        assert_eq!(parse_vertices("[lato2] 6262 vertices (target 10000) 31.2s"), Some((6262, 10000)));
    }

    #[test]
    fn dense_kernels_become_tap_major() {
        // Co = 2, Ci = 3: element (o, i, t) = 100·o + 10·i + t/27-ish marker.
        let (co, ci) = (2, 3);
        let v: Vec<f32> = (0..co * ci * 27).map(|n| n as f32).collect();
        let p = permute_dense_kernel(&v, co, ci);
        for o in 0..co {
            for i in 0..ci {
                for t in 0..27 {
                    assert_eq!(p[(o * 27 + t) * ci + i], v[(o * ci + i) * 27 + t]);
                }
            }
        }
        assert_eq!(p[1], v[27]); // (o 0, tap 0, ci 1) comes from (o 0, ci 1, tap 0)
    }
}
