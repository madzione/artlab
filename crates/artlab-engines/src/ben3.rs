//! BEN3 (cut-outs, docs/images-for-3d.md#cut-out): `ben3.gguf`, which trellis-cli's `--bg-removal ben3` reads, made from the
//! downloaded `ben3.pth` (a plain state dict, read by `torch_pt`, never executed) as the last step of
//! `artlab install ben3`.
//!
//! - Tensor names are kept as in the checkpoint (`encoder.…`, `seg_head.…`).
//! - Left out, because inference never reads them: the mask token, block 12 (`encoder.layer.11`; BEN3 reads the
//!   outputs of blocks 2, 5, 8 and 11) and the final norm, refinenet4's first residual unit (refinenet4 has one
//!   input), and the BatchNorm statistics.
//! - The BatchNorms are folded into the conv before them: `w·s`, `(b − mean)·s + beta`, `s = gamma / √(var + 1e-5)`.
//! - The four `projects` 1×1 convs become `[Co, Ci]` matrices: the engine runs them on the token map with a matmul.
//! - Matrices and conv kernels are f16, vectors f32 (pixal3d.cpp's rules); the register tokens stay f32.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};

use crate::catalog::BEN3;
use crate::gguf::{Convert, SafeTensor, Summary, write_gguf};
use crate::torch_pt::Checkpoint;

pub const CHECKPOINT: &str = "ben3.pth";
pub const GGUF: &str = "ben3.gguf";
const BN_EPS: f32 = 1e-5;

pub fn gguf_path(models_dir: &Path) -> PathBuf {
    BEN3.path(models_dir).join(GGUF)
}

/// GGUFs not made yet.
pub fn missing_gguf(models_dir: &Path) -> Vec<&'static str> {
    if gguf_path(models_dir).is_file() { vec![] } else { vec![GGUF] }
}

/// Convert what isn't converted yet.
pub fn convert_all(models_dir: &Path, mut on: impl FnMut(usize, usize, &'static str)) -> Result<Option<Summary>> {
    if missing_gguf(models_dir).is_empty() {
        return Ok(None);
    }
    on(0, 1, GGUF);
    let dir = BEN3.path(models_dir);
    convert(&dir.join(CHECKPOINT), &dir.join(GGUF)).map(Some)
}

fn skipped(name: &str) -> bool {
    name == "encoder.embeddings.mask_token"
        || name.starts_with("encoder.layer.11.")
        || name.starts_with("encoder.norm.")
        || name.starts_with("seg_head.scratch.refinenet4.resConfUnit1.")
        || name.contains(".bn1.")
        || name.contains(".bn2.")
}

/// `ben3.pth` → `ben3.gguf`.
pub fn convert(src: &Path, dst: &Path) -> Result<Summary> {
    let mut ck = Checkpoint::open(src).with_context(|| format!("reading {}", src.display()))?;
    let names: Vec<String> = ck.tensors.keys().filter(|n| !skipped(n)).cloned().collect();
    ensure!(ck.tensors.contains_key("encoder.layer.10.mlp.down_proj.weight"), "{}: not a BEN3 checkpoint", src.display());
    let mut data: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut tensors = vec![];
    for name in &names {
        let t = &ck.tensors[name];
        let mut shape = t.shape.clone();
        let mut v = ck.read_f32(name)?;
        // Fold `…resConfUnitK.bnJ` into `…resConfUnitK.convJ`.
        if let Some((unit, conv)) = name.rsplit_once(".conv").filter(|_| name.contains(".resConfUnit")) {
            let (j, what) = conv.split_once('.').context("conv name")?;
            let bn = format!("{unit}.bn{j}");
            let gamma = ck.read_f32(&format!("{bn}.weight"))?;
            let beta = ck.read_f32(&format!("{bn}.bias"))?;
            let mean = ck.read_f32(&format!("{bn}.running_mean"))?;
            let var = ck.read_f32(&format!("{bn}.running_var"))?;
            let s: Vec<f32> = gamma.iter().zip(&var).map(|(g, v)| g / (v + BN_EPS).sqrt()).collect();
            match what {
                "weight" => {
                    let per = v.len() / s.len();
                    for (co, sc) in s.iter().enumerate() {
                        v[co * per..(co + 1) * per].iter_mut().for_each(|x| *x *= sc);
                    }
                }
                "bias" => {
                    for co in 0..s.len() {
                        v[co] = (v[co] - mean[co]) * s[co] + beta[co];
                    }
                }
                _ => anyhow::bail!("{name}: unexpected"),
            }
        }
        if name.starts_with("seg_head.projects.") && name.ends_with(".weight") {
            ensure!(shape.len() == 4 && shape[2..] == [1, 1], "{name}: {shape:?} is not a 1×1 conv");
            shape.truncate(2);
        }
        tensors.push(SafeTensor { name: name.clone(), dtype: "F32".into(), shape, start: 0, end: 0 });
        data.insert(name.clone(), v);
    }
    let c = Convert {
        arch: "ben3".into(),
        name: "BEN3 (PramaLLC, open hypothesis generator)".into(),
        matrices_f16: true,
        keep_f32: vec!["register_tokens".into(), "cls_token".into()],
        ..Convert::default()
    };
    write_gguf(tensors, dst, &c, &[], |t| Ok(data[&t.name].iter().flat_map(|x| x.to_le_bytes()).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_what_inference_never_reads() {
        assert!(skipped("encoder.layer.11.mlp.up_proj.weight"));
        assert!(!skipped("encoder.layer.1.mlp.up_proj.weight"));
        assert!(!skipped("encoder.layer.10.norm1.weight"));
        assert!(skipped("seg_head.scratch.refinenet1.resConfUnit1.bn1.running_var"));
        assert!(!skipped("seg_head.scratch.refinenet1.resConfUnit1.conv1.weight"));
        assert!(skipped("seg_head.scratch.refinenet4.resConfUnit1.conv1.weight"));
        assert!(!skipped("seg_head.scratch.refinenet4.resConfUnit2.conv1.weight"));
        assert!(skipped("encoder.norm.weight"));
        assert!(skipped("encoder.embeddings.mask_token"));
    }
}
