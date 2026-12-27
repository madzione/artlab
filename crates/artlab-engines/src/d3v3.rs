//! VecShape + Direct3D-V3 (docs/model-and-refine.md#vecshape--direct3d-v3): the GGUFs the d3v3 engine (`vecshape-cli`, `d3v3-cli`) reads,
//! made from the downloaded safetensors by [`crate::gguf`].
//!
//! Every tensor keeps its name, except the projections the engine runs as one matmul:
//! - **VecShape's DiT** packs q/k/v *inside each head* (`Attention.unpack`: the three projections are concatenated, then
//!   split per head into 128-wide q, k, v). Self-attention's `query`/`key`/`value` become `…self_attn.qkv.weight` and
//!   cross-attention's `key`/`value` become `…cross_attn.kv.weight`, with the rows reordered to plain `[Q | K | V]`
//!   blocks of heads ([`reorder_heads`]). The cross-attention `query` is a plain per-head split and stays.
//! - **VecShape's decoder** packs the same way: `transformer.N.packed` (q/k/v of 64 per head) and `field.key_value`
//!   (k/v of 64 per head) keep their names, with the rows reordered.
//! - **Direct3D-V3** (`SparseDiT`) has plain `to_q`/`to_k`/`to_v`: self-attention's three become `…attn1.qkv.weight`,
//!   cross-attention's `to_k`/`to_v` become `…attn2.kv.weight`. No reordering.
//! - **DINOv3 ViT-H+/16** (Hugging Face `DINOv3ViTModel`) is converted as it is; the mask token is dropped.
//!
//! Matrices become f16 (optionally Q8_0 for VecShape's DiT), vectors stay f32 (pixal3d.cpp's rules). Direct3D-V3's
//! voxel-level decoder matrices (4 to 16 wide) stay f32.
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, ensure};

use crate::gguf::{Convert, SafeTensor, Summary, read_bytes, read_safetensors_index, to_f32, write_gguf};

/// Reorder the rows of a `[S·H·C, cols]` matrix whose output is packed per head (`h·S·C + s·C + c`, stream `s` of
/// head `h`) into plain stream blocks (`s·H·C + h·C + c`).
pub fn reorder_heads(w: &[f32], cols: usize, heads: usize, streams: usize, ch: usize) -> Vec<f32> {
    assert_eq!(w.len(), streams * heads * ch * cols);
    let mut out = vec![0.0; w.len()];
    for h in 0..heads {
        for s in 0..streams {
            for c in 0..ch {
                let old = h * streams * ch + s * ch + c;
                let new = s * heads * ch + h * ch + c;
                out[new * cols..(new + 1) * cols].copy_from_slice(&w[old * cols..(old + 1) * cols]);
            }
        }
    }
    out
}

/// One output tensor: the source tensors concatenated by rows, then optionally [`reorder_heads`]`(heads, streams, ch)`.
struct Item {
    out: SafeTensor,
    parts: Vec<String>,
    reorder: Option<(usize, usize, usize)>,
}

/// Plan `index` into output tensors. `fuse(name)` returns, for the first tensor of a fused group, the output name, the
/// group's tensors and the reordering; `Some((_, vec![], _))` drops a tensor that another group already holds.
fn plan(index: &[SafeTensor], fuse: impl Fn(&str) -> Option<(String, Vec<String>, Option<(usize, usize, usize)>)>) -> Result<Vec<Item>> {
    let by: HashMap<&str, &SafeTensor> = index.iter().map(|t| (t.name.as_str(), t)).collect();
    let mut items = vec![];
    for t in index {
        match fuse(&t.name) {
            None => items.push(Item {
                out: SafeTensor { name: t.name.clone(), dtype: "F32".into(), shape: t.shape.clone(), start: 0, end: 0 },
                parts: vec![t.name.clone()],
                reorder: None,
            }),
            Some((_, parts, _)) if parts.is_empty() => {}
            Some((name, parts, reorder)) => {
                let cols = t.shape[1];
                let mut rows = 0;
                for p in &parts {
                    let s = by.get(p.as_str()).with_context(|| format!("{}: {p} missing", t.name))?;
                    ensure!(s.shape.len() == 2 && s.shape[1] == cols, "{p}: shape {:?} doesn't fuse with {cols} columns", s.shape);
                    rows += s.shape[0];
                }
                if let Some((h, s, c)) = reorder {
                    ensure!(rows == h * s * c, "{name}: {rows} rows, expected {h}·{s}·{c}");
                }
                items.push(Item {
                    out: SafeTensor { name, dtype: "F32".into(), shape: vec![rows, cols], start: 0, end: 0 },
                    parts,
                    reorder,
                });
            }
        }
    }
    Ok(items)
}

fn write(src: &Path, dst: &Path, c: &Convert, items: Vec<Item>) -> Result<Summary> {
    let index = read_safetensors_index(src)?;
    let by: HashMap<String, SafeTensor> = index.into_iter().map(|t| (t.name.clone(), t)).collect();
    let mut f = File::open(src).with_context(|| format!("open {}", src.display()))?;
    let recipe: HashMap<String, (Vec<String>, Option<(usize, usize, usize)>)> =
        items.iter().map(|i| (i.out.name.clone(), (i.parts.clone(), i.reorder))).collect();
    let tensors = items.into_iter().map(|i| i.out).collect();
    write_gguf(tensors, dst, c, &[], |t| {
        let (parts, reorder) = &recipe[&t.name];
        let mut v = vec![];
        for p in parts {
            let s = &by[p];
            v.extend(to_f32(s, &read_bytes(&mut f, s)?)?);
        }
        if let Some((h, s, ch)) = *reorder {
            v = reorder_heads(&v, t.shape[1], h, s, ch);
        }
        Ok(v.iter().flat_map(|x| x.to_le_bytes()).collect())
    })
}

fn read_json(path: &Path) -> Result<serde_json::Value> {
    let s = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    Ok(serde_json::from_str(&s)?)
}

/// Splits `layers.7.self_attn.query.weight` into (`layers.7.self_attn`, `query.weight`).
fn split_last2(name: &str) -> Option<(&str, &str)> {
    let i = name.rfind('.')?;
    let j = name[..i].rfind('.')?;
    Some((&name[..j], &name[j + 1..]))
}

/// VecShape's DiT (`dit/model.safetensors` + `dit/config.json`) → GGUF. `q8_0` stores the blocks' matrices as Q8_0.
pub fn convert_vecshape_dit(dir: &Path, dst: &Path, q8_0: bool) -> Result<Summary> {
    let cfg = read_json(&dir.join("dit/config.json"))?;
    let heads = cfg["heads"].as_u64().context("heads")? as usize;
    let width = cfg["width"].as_u64().context("width")? as usize;
    let ch = width / heads;
    let src = dir.join("dit/model.safetensors");
    let index = read_safetensors_index(&src)?;
    ensure!(index.iter().any(|t| t.name == "layers.0.self_attn.query.weight"), "{}: not VecShape's DiT", src.display());
    let items = plan(&index, |n| {
        let (base, leaf) = split_last2(n)?;
        if base.ends_with(".self_attn") {
            match leaf {
                "query.weight" => Some((
                    format!("{base}.qkv.weight"),
                    ["query", "key", "value"].iter().map(|p| format!("{base}.{p}.weight")).collect(),
                    Some((heads, 3, ch)),
                )),
                "key.weight" | "value.weight" => Some((String::new(), vec![], None)),
                _ => None,
            }
        } else if base.ends_with(".cross_attn") {
            match leaf {
                "key.weight" => Some((
                    format!("{base}.kv.weight"),
                    vec![format!("{base}.key.weight"), format!("{base}.value.weight")],
                    Some((heads, 2, ch)),
                )),
                "value.weight" => Some((String::new(), vec![], None)),
                _ => None,
            }
        } else {
            None
        }
    })?;
    let c = Convert {
        arch: "vecshape-dit".into(),
        name: "VecShape DiT (DreamTechAI, MIT)".into(),
        config_json: Some(cfg.to_string()),
        matrices_f16: true,
        q8_0: if q8_0 { vec!["layers.".into()] } else { vec![] },
        ..Convert::default()
    };
    write(&src, dst, &c, items)
}

/// VecShape's shape decoder (`vae_decoder/`) → GGUF.
pub fn convert_vecshape_decoder(dir: &Path, dst: &Path) -> Result<Summary> {
    let cfg = read_json(&dir.join("vae_decoder/config.json"))?;
    let a = &cfg["architecture"];
    let heads = a["heads"].as_u64().context("heads")? as usize;
    let ch = a["width"].as_u64().context("width")? as usize / heads;
    let src = dir.join("vae_decoder/model.safetensors");
    let index = read_safetensors_index(&src)?;
    ensure!(index.iter().any(|t| t.name == "field.key_value.weight"), "{}: not VecShape's decoder", src.display());
    let items = plan(&index, |n| {
        if n.starts_with("transformer.") && n.ends_with(".packed.weight") {
            Some((n.to_string(), vec![n.to_string()], Some((heads, 3, ch))))
        } else if n == "field.key_value.weight" {
            Some((n.to_string(), vec![n.to_string()], Some((heads, 2, ch))))
        } else {
            None
        }
    })?;
    let c = Convert {
        arch: "vecshape-decoder".into(),
        name: "VecShape shape decoder (DreamTechAI, MIT)".into(),
        config_json: Some(cfg.to_string()),
        matrices_f16: true,
        ..Convert::default()
    };
    write(&src, dst, &c, items)
}

/// One Direct3D-V3 stage (`shape_transformers_N/`) → GGUF.
pub fn convert_d3v3_stage(dir: &Path, resolution: u32, dst: &Path) -> Result<Summary> {
    let sub = dir.join(format!("shape_transformers_{resolution}"));
    let cfg = read_json(&sub.join("config.json"))?;
    ensure!(cfg["resolution"].as_u64() == Some(resolution as u64), "{}: not the {resolution} stage", sub.display());
    let src = sub.join("model.safetensors");
    let index = read_safetensors_index(&src)?;
    ensure!(index.iter().any(|t| t.name == "blocks.0.attn1.to_q.weight"), "{}: not a Direct3D-V3 stage", src.display());
    let items = plan(&index, |n| {
        let (base, leaf) = split_last2(n)?;
        if base.ends_with(".attn1") {
            match leaf {
                "to_q.weight" => Some((
                    format!("{base}.qkv.weight"),
                    ["to_q", "to_k", "to_v"].iter().map(|p| format!("{base}.{p}.weight")).collect(),
                    None,
                )),
                "to_k.weight" | "to_v.weight" => Some((String::new(), vec![], None)),
                _ => None,
            }
        } else if base.ends_with(".attn2") {
            match leaf {
                "to_k.weight" => {
                    Some((format!("{base}.kv.weight"), vec![format!("{base}.to_k.weight"), format!("{base}.to_v.weight")], None))
                }
                "to_v.weight" => Some((String::new(), vec![], None)),
                _ => None,
            }
        } else {
            None
        }
    })?;
    let c = Convert {
        arch: "d3v3".into(),
        name: format!("Direct3D-V3 stage {resolution} (DreamTechAI, MIT)"),
        config_json: Some(cfg.to_string()),
        matrices_f16: true,
        keep_f32: vec![
            "decoder.input_proj".into(),
            "decoder.final_layer".into(),
            "decoder.res_blocks.0.mlp.".into(),
            "decoder.res_blocks.1.mlp.".into(),
        ],
        ..Convert::default()
    };
    write(&src, dst, &c, items)
}

/// DINOv3 ViT-H+/16 from Meta's Hugging Face folder (`model.safetensors` + `config.json`, fetched by the person) → GGUF.
pub fn convert_dinov3(dir: &Path, dst: &Path) -> Result<Summary> {
    let cfg = read_json(&dir.join("config.json"))?;
    let src = dir.join("model.safetensors");
    let index = read_safetensors_index(&src)?;
    ensure!(index.iter().any(|t| t.name.ends_with("register_tokens")), "{}: not a DINOv3 ViT", src.display());
    let items = plan(&index, |n| if n.ends_with("mask_token") { Some((String::new(), vec![], None)) } else { None })?;
    let c = Convert {
        arch: "dinov3".into(),
        name: "DINOv3 ViT-H+/16 (Meta, DINOv3 License)".into(),
        config_json: Some(cfg.to_string()),
        matrices_f16: true,
        keep_f32: vec!["register_tokens".into(), "cls_token".into()],
        ..Convert::default()
    };
    write(&src, dst, &c, items)
}

// ------------------------------------------------------------------------------------------------ install

/// The Direct3D-V3 stages artlab offers (upstream's cascade: each one refines the one below).
pub const STAGES: [u32; 3] = [512, 1024, 1536];

/// The GGUF of one Direct3D-V3 stage, in the set's folder.
pub fn stage_gguf(res: u32) -> String {
    format!("d3v3-{res}.gguf")
}

/// The DINOv3 ViT-H+/16 GGUF, in the set's folder.
pub const DINO_GGUF: &str = "dinov3-vith16plus.gguf";

fn set_dir(models_dir: &Path) -> std::path::PathBuf {
    crate::catalog::D3V3.path(models_dir)
}

/// GGUFs not made yet.
pub fn missing_gguf(models_dir: &Path) -> Vec<String> {
    let dir = set_dir(models_dir);
    STAGES.iter().map(|r| stage_gguf(*r)).chain([DINO_GGUF.to_string()]).filter(|n| !dir.join(n).is_file()).collect()
}

/// The person's DINOv3 files that are absent or the wrong size.
pub fn missing_by_hand(models_dir: &Path) -> Vec<&'static str> {
    let dir = set_dir(models_dir);
    crate::catalog::DINOV3_VITH
        .iter()
        .filter(|f| std::fs::metadata(dir.join(f.name)).map(|m| m.len() != f.size).unwrap_or(true))
        .map(|f| f.name)
        .collect()
}

/// The set's files still to download: those of stages whose GGUF isn't made yet (the fp32 files are deleted after
/// conversion), and the licence and index.
pub fn to_download(models_dir: &Path) -> Vec<&'static crate::catalog::WeightFile> {
    let dir = set_dir(models_dir);
    crate::catalog::D3V3
        .files
        .iter()
        .filter(|f| match f.name.split_once('/') {
            Some((sub, _)) => STAGES.iter().any(|r| sub == format!("shape_transformers_{r}") && !dir.join(stage_gguf(*r)).is_file()),
            None => true,
        })
        .collect()
}

/// What Setup lists as missing, in plain words. Ready when the GGUFs and the licence are there.
pub fn missing(models_dir: &Path) -> Vec<String> {
    let dir = set_dir(models_dir);
    let mut out = vec![];
    for f in to_download(models_dir) {
        if std::fs::metadata(dir.join(f.name)).map(|m| m.len() != f.size).unwrap_or(true) {
            out.push(f.name.to_string());
        }
    }
    for n in missing_gguf(models_dir) {
        if n == DINO_GGUF {
            for f in missing_by_hand(models_dir) {
                out.push(format!(
                    "{f} (Meta gates it: ask for access at {}, download it yourself into {})",
                    crate::catalog::DINOV3_VITH_PAGE,
                    dir.join("dinov3-vith16plus").display()
                ));
            }
        }
        out.push(format!("{n} (converted on install)"));
    }
    out
}

/// Before downloading anything: the person's DINOv3 files must be in place and be the tested ones (when their GGUF
/// isn't made yet). Hashing 3.4 GB takes a few seconds.
pub fn check_by_hand(models_dir: &Path) -> Result<()> {
    let dir = set_dir(models_dir);
    if dir.join(DINO_GGUF).is_file() {
        return Ok(());
    }
    let absent = missing_by_hand(models_dir);
    ensure!(
        absent.is_empty(),
        "Direct3D-V3 reads pictures with DINOv3 ViT-H+/16, which Meta gates, so artlab can't download it. Ask for access \
         at {}, then download config.json and model.safetensors into {} and install again. Missing or incomplete: {}.",
        crate::catalog::DINOV3_VITH_PAGE,
        dir.join("dinov3-vith16plus").display(),
        absent.join(", ")
    );
    for f in &crate::catalog::DINOV3_VITH {
        let actual = artlab_core::hash::sha256_file(&dir.join(f.name))?;
        ensure!(
            actual == f.sha256,
            "{} is not the tested file (SHA-256 {actual}, expected {}). Download it again from {}.",
            f.name,
            f.sha256,
            crate::catalog::DINOV3_VITH_PAGE
        );
    }
    Ok(())
}

/// Convert every GGUF not made yet. A stage's fp32 safetensors (6.1 GB) are deleted once its GGUF is written; the
/// person's DINOv3 download stays. `on(i, n, name)` before each one.
pub fn convert_all(models_dir: &Path, mut on: impl FnMut(usize, usize, &str)) -> Result<Vec<(String, Summary)>> {
    let dir = set_dir(models_dir);
    let todo = missing_gguf(models_dir);
    let n = todo.len();
    let mut out = vec![];
    for (i, name) in todo.into_iter().enumerate() {
        on(i, n, &name);
        let dst = dir.join(&name);
        let part = dir.join(format!("{name}.part"));
        let summary = if name == DINO_GGUF {
            convert_dinov3(&dir.join("dinov3-vith16plus"), &part)
        } else {
            let res: u32 = name.trim_start_matches("d3v3-").trim_end_matches(".gguf").parse()?;
            convert_d3v3_stage(&dir, res, &part)
        }
        .with_context(|| format!("converting {name}"))?;
        std::fs::rename(&part, &dst)?;
        if name != DINO_GGUF {
            let res = name.trim_start_matches("d3v3-").trim_end_matches(".gguf");
            std::fs::remove_file(dir.join(format!("shape_transformers_{res}/model.safetensors"))).ok();
        }
        out.push((name, summary));
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------ VecShape's files

/// VecShape's GGUFs in its set's folder: (GGUF, the download it is made from).
const VECSHAPE_GGUFS: [(&str, &str); 3] = [
    ("vecshape-dit.gguf", "dit/model.safetensors"),
    ("vecshape-decoder.gguf", "vae_decoder/model.safetensors"),
    (DINOV2_GGUF, "dinov2-large/model.safetensors"),
];

/// DINOv2-large as GGUF, in VecShape's folder (the same file Hi3D's install makes).
pub const DINOV2_GGUF: &str = "dinov2-large.gguf";

fn vecshape_dir(models_dir: &Path) -> std::path::PathBuf {
    crate::catalog::VECSHAPE.path(models_dir)
}

/// Hi3D's DINOv2-large GGUF, when its install made it: VecShape reads the same file.
fn hi3d_dinov2(models_dir: &Path) -> Option<std::path::PathBuf> {
    Some(crate::hi3d::gguf_path(models_dir, DINOV2_GGUF)).filter(|p| p.is_file())
}

/// The DINOv2-large GGUF VecShape reads: its own, else Hi3D's (the same file; Setup counts it as made).
pub fn dinov2_path(models_dir: &Path) -> std::path::PathBuf {
    let own = vecshape_dir(models_dir).join(DINOV2_GGUF);
    if own.is_file() { own } else { hi3d_dinov2(models_dir).unwrap_or(own) }
}

/// VecShape's GGUFs not made yet (DINOv2 counts as made when Hi3D's is there: the install links it).
pub fn vecshape_missing_gguf(models_dir: &Path) -> Vec<&'static str> {
    let dir = vecshape_dir(models_dir);
    VECSHAPE_GGUFS
        .iter()
        .filter(|(g, _)| !dir.join(g).is_file() && !(*g == DINOV2_GGUF && hi3d_dinov2(models_dir).is_some()))
        .map(|(g, _)| *g)
        .collect()
}

/// Downloads only a conversion reads whose GGUF is there (or, for DINOv2, Hi3D's): not needed any more.
pub fn vecshape_converted(models_dir: &Path) -> Vec<String> {
    let missing = vecshape_missing_gguf(models_dir);
    let mut out = vec![];
    for (g, src) in VECSHAPE_GGUFS {
        if !missing.contains(&g) {
            out.push(src.to_string());
            if g == DINOV2_GGUF {
                out.push("dinov2-large/config.json".into());
            }
        }
    }
    out
}

/// Make VecShape's GGUFs that are missing: DiT and decoder from the downloads (whose fp32 files are then deleted), DINOv2
/// linked from Hi3D's folder or converted. `on(i, n, name)` before each one.
pub fn convert_vecshape_all(models_dir: &Path, mut on: impl FnMut(usize, usize, &'static str)) -> Result<Vec<&'static str>> {
    let dir = vecshape_dir(models_dir);
    let todo: Vec<&'static str> = VECSHAPE_GGUFS.iter().map(|(g, _)| *g).filter(|g| !dir.join(g).is_file()).collect();
    let n = todo.len();
    for (i, name) in todo.iter().enumerate() {
        on(i, n, name);
        let dst = dir.join(name);
        let part = dir.join(format!("{name}.part"));
        match *name {
            "vecshape-dit.gguf" => drop(convert_vecshape_dit(&dir, &part, false)?),
            "vecshape-decoder.gguf" => drop(convert_vecshape_decoder(&dir, &part)?),
            _ => match hi3d_dinov2(models_dir) {
                Some(h) => {
                    if std::fs::hard_link(&h, &part).is_err() {
                        std::fs::copy(&h, &part).with_context(|| format!("copying {}", h.display()))?;
                    }
                }
                None => {
                    let c = Convert {
                        arch: "dinov2".into(),
                        name: "dinov2-large".into(),
                        config_json: Some(
                            std::fs::read_to_string(dir.join("dinov2-large/config.json")).context("read dinov2-large/config.json")?,
                        ),
                        ..Convert::default()
                    };
                    crate::gguf::convert(&dir.join("dinov2-large/model.safetensors"), &part, &c).context("convert DINOv2-large")?;
                }
            },
        }
        std::fs::rename(&part, &dst)?;
        if *name != DINOV2_GGUF {
            let src = VECSHAPE_GGUFS.iter().find(|(g, _)| g == name).map(|(_, s)| *s).unwrap_or_default();
            std::fs::remove_file(dir.join(src)).ok();
        }
    }
    Ok(todo)
}

/// What the VecShape + Direct3D-V3 model engine still needs (its weights only; the engine build and UltraTex are
/// checked by the step), in plain words.
pub fn model_missing(models_dir: &Path) -> Vec<String> {
    let mut out = vecshape_model_missing(models_dir);
    out.extend(missing(models_dir));
    out
}

/// What VecShape alone still needs (a build without Direct3D-V3's fine detail, docs/model-and-refine.md#the-switches), in plain words.
pub fn vecshape_model_missing(models_dir: &Path) -> Vec<String> {
    let mut out: Vec<String> = crate::catalog::VECSHAPE.missing(models_dir).into_iter().map(String::from).collect();
    out.extend(vecshape_missing_gguf(models_dir).into_iter().map(|n| format!("{n} (converted on install)")));
    out
}

// ------------------------------------------------------------------------------------------------ the engine

/// VecShape's coarse mesh: a closed 512-grid surface in [-1.01, 1.01]³, y up, front +z (artlab's frame;
/// docs/model-and-refine.md#the-chain).
pub struct ShapeRequest {
    pub image: std::path::PathBuf,
    pub out: std::path::PathBuf,
    pub seed: u64,
    /// Simplify to this many faces (None: marching cubes as it comes, 1–2 M, for Direct3D-V3 to read).
    pub faces: Option<u32>,
}

pub fn shape_command(r: &crate::catalog::Resolved, req: &ShapeRequest) -> crate::process::Invocation {
    let dir = vecshape_dir(&r.models_dir);
    crate::process::Invocation::new(&r.vecshape)
        .arg("--dino")
        .arg(dinov2_path(&r.models_dir))
        .arg("--dit")
        .arg(dir.join("vecshape-dit.gguf"))
        .arg("--decoder")
        .arg(dir.join("vecshape-decoder.gguf"))
        .arg("--image")
        .arg(&req.image)
        .arg("--out")
        .arg(&req.out)
        .args(["--seed".to_string(), (req.seed % (1 << 32)).to_string()])
        .args(req.faces.into_iter().flat_map(|n| ["--faces".to_string(), n.to_string()]))
}

/// A progress phase and fraction (0..1 of VecShape's run) from one `[d3v3] vecshape-…` line: 49 steps of the DiT take
/// ~85 % of the run, the decoder's lattices the rest (docs/model-and-refine.md#vecshape--direct3d-v3).
pub fn shape_progress(line: &str) -> Option<(String, f32)> {
    let rest = line.trim().strip_prefix("[d3v3] vecshape-")?;
    let (what, steps) = rest.split_once(' ')?;
    let (i, n) = steps.split_once('/')?;
    let f = i.trim().parse::<f32>().ok()? / n.trim().parse::<f32>().ok()?.max(1.0);
    match what {
        "sample" => Some(("Shaping the model (VecShape)".into(), 0.02 + 0.83 * f)),
        "grid" => Some(("Reading out the shape".into(), 0.85 + 0.14 * f)),
        _ => None,
    }
}

/// Faces of the refined mesh by default (upstream's default is 4 M; 1 M as for Hi3D, docs/model-and-refine.md#hi3d).
pub const FACES: u32 = 1_000_000;

/// Parts under this share of the faces are dropped before simplifying, as the Hi3D port does: debris where the picture
/// and the coarse model disagree (docs/model-and-refine.md#refine-detail: 799 parts under 100 faces on the knight). Upstream keeps them.
pub const MIN_PART: f64 = 0.005;

pub struct RefineRequest {
    pub image: std::path::PathBuf,
    pub mesh: std::path::PathBuf,
    pub out: std::path::PathBuf,
    /// The last stage; upstream's cascade runs every stage up to it.
    pub res: u32,
    pub seed: u64,
    pub faces: u32,
}

pub fn refine_command(r: &crate::catalog::Resolved, req: &RefineRequest) -> crate::process::Invocation {
    let dir = crate::catalog::D3V3.path(&r.models_dir);
    let mut inv = crate::process::Invocation::new(&r.d3v3).arg("--mesh").arg(&req.mesh).arg("--out").arg(&req.out);
    for s in STAGES.iter().filter(|s| **s <= req.res) {
        let mut a = std::ffi::OsString::from(format!("{s}="));
        a.push(dir.join(stage_gguf(*s)));
        inv = inv.arg("--stage").arg(a);
    }
    inv.arg("--dino")
        .arg(dir.join(DINO_GGUF))
        .arg("--image")
        .arg(&req.image)
        .args(["--res".to_string(), req.res.to_string(), "--seed".into(), (req.seed % (1 << 32)).to_string()])
        .args(["--faces".to_string(), req.faces.to_string()])
        .args(["--min-part".to_string(), MIN_PART.to_string()])
}

/// Each stage's share of a cascade's time (the knight, docs/model-and-refine.md#vecshape--direct3d-v3: 19 s, 177 s, 801 s).
fn weight(stage: u32) -> f32 {
    match stage {
        512 => 1.0,
        1024 => 9.0,
        _ => 42.0,
    }
}

/// A progress phase and fraction (0..1 of the engine's run) from one `[d3v3]` line of a cascade up to `res`.
pub fn progress(line: &str, res: u32) -> Option<(String, f32)> {
    let rest = line.trim().strip_prefix("[d3v3] ")?;
    if rest.starts_with("DINOv3") || rest.starts_with("picture features") {
        return Some(("Reading the picture".into(), 0.01));
    }
    let total: f32 = STAGES.iter().filter(|s| **s <= res).map(|s| weight(*s)).sum();
    let (stage, steps) = rest.strip_prefix("stage ")?.split_once(' ')?;
    let stage: u32 = stage.parse().ok()?;
    let (i, n) = steps.split_once('/')?;
    let (i, n): (f32, f32) = (i.trim().parse().ok()?, n.trim().parse().ok()?);
    let before: f32 = STAGES.iter().filter(|s| **s < stage).map(|s| weight(*s)).sum();
    let f = 0.02 + 0.93 * (before + weight(stage) * i / n.max(1.0)) / total.max(1.0);
    Some((format!("Refining the shape at {stage}"), f))
}

/// `[d3v3] done 1999961 vertices 4000000 faces` → faces.
pub fn parse_done(line: &str) -> Option<u64> {
    let rest = line.trim().strip_prefix("[d3v3] done ")?;
    rest.split_once(" vertices ")?.1.trim().strip_suffix(" faces")?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reorder_heads_matches_vecshape_unpack() {
        // VecShape: torch.cat((q, k, v), -1).unflatten(-1, (H, -1)).split(C, -1) -> head h's q/k/v are packed rows
        // h·3C + s·C + c. After reordering, row s·H·C + h·C + c must hold that packed row.
        let (h, s, c, cols) = (2, 3, 2, 2);
        let w: Vec<f32> = (0..h * s * c * cols).map(|i| i as f32).collect();
        let r = reorder_heads(&w, cols, h, s, c);
        for hh in 0..h {
            for ss in 0..s {
                for cc in 0..c {
                    let old = hh * s * c + ss * c + cc;
                    let new = ss * h * c + hh * c + cc;
                    assert_eq!(r[new * cols..new * cols + cols], w[old * cols..old * cols + cols]);
                }
            }
        }
        // Head 0's k (stream 1), channel 0: packed row 0·6 + 1·2 = 2, plain row 1·4 + 0 = 4 (K block after 2 heads of Q).
        assert_eq!(r[4 * cols], w[2 * cols]);
    }

    #[test]
    fn command_progress_and_done() {
        let s = artlab_core::Settings { models_dir: "/m".into(), engines_dir: "/e".into(), ..Default::default() };
        let r = crate::catalog::Resolved::new(&s);
        let req =
            RefineRequest { image: "/w/f.png".into(), mesh: "/w/c.obj".into(), out: "/w/r.obj".into(), res: 1024, seed: 7, faces: FACES };
        let args: Vec<String> = refine_command(&r, &req).args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(
            args,
            [
                "--mesh",
                "/w/c.obj",
                "--out",
                "/w/r.obj",
                "--stage",
                "512=/m/d3v3/d3v3-512.gguf",
                "--stage",
                "1024=/m/d3v3/d3v3-1024.gguf",
                "--dino",
                "/m/d3v3/dinov3-vith16plus.gguf",
                "--image",
                "/w/f.png",
                "--res",
                "1024",
                "--seed",
                "7",
                "--faces",
                "1000000",
                "--min-part",
                "0.005"
            ]
        );
        assert!(refine_command(&r, &req).program.ends_with("d3v3-d1b4926-e2/d3v3-cli"));
        let (phase, f) = progress("[d3v3] stage 1024 15/15", 1024).unwrap();
        assert_eq!(phase, "Refining the shape at 1024");
        assert!((f - 0.95).abs() < 1e-6);
        assert!((progress("[d3v3] stage 512 15/15", 1536).unwrap().1 - (0.02 + 0.93 / 52.0)).abs() < 1e-6);
        assert!(progress("      [d3v3] stage 512: 5645 tokens (scale 1.000), 1.8 s to voxelise", 1536).is_none());
        assert_eq!(progress("      [d3v3] DINOv3 at 512: 1029 tokens, mean 0.0254 std 0.9484", 512).unwrap().1, 0.01);
        assert_eq!(parse_done("[d3v3] done 1999961 vertices 4000000 faces"), Some(4_000_000));
    }

    #[test]
    fn missing_lists_downloads_conversions_and_the_gated_encoder() {
        let dir = tempfile::tempdir().unwrap();
        let m = missing(dir.path());
        assert!(m.iter().any(|n| n == "shape_transformers_1536/model.safetensors"));
        assert!(m.iter().any(|n| n.starts_with("dinov3-vith16plus/model.safetensors (Meta gates it")));
        assert!(m.iter().any(|n| n == "d3v3-512.gguf (converted on install)"));
        assert_eq!(to_download(dir.path()).len(), 8);
        // A converted stage needs no download any more; ready once every GGUF and the licence are there.
        let d = dir.path().join("d3v3");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("d3v3-512.gguf"), b"").unwrap();
        assert_eq!(to_download(dir.path()).len(), 6);
        for n in ["d3v3-1024.gguf", "d3v3-1536.gguf", DINO_GGUF] {
            std::fs::write(d.join(n), b"").unwrap();
        }
        for f in to_download(dir.path()) {
            std::fs::write(d.join(f.name), vec![0u8; f.size as usize]).unwrap();
        }
        assert!(missing(dir.path()).is_empty());
        assert!(check_by_hand(dir.path()).is_ok());
    }

    #[test]
    fn vecshape_command_progress_and_files() {
        let dir = tempfile::tempdir().unwrap();
        let s = artlab_core::Settings { models_dir: dir.path().into(), engines_dir: "/e".into(), ..Default::default() };
        let r = crate::catalog::Resolved::new(&s);
        let req = ShapeRequest { image: "/w/cut.png".into(), out: "/w/coarse.obj".into(), seed: (1 << 32) + 5, faces: None };
        let inv = shape_command(&r, &req);
        assert!(inv.program.ends_with("d3v3-d1b4926-e2/vecshape-cli"));
        let args: Vec<String> = inv.args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
        let m = dir.path().display();
        assert_eq!(
            args,
            [
                "--dino".to_string(),
                format!("{m}/vecshape/dinov2-large.gguf"),
                "--dit".into(),
                format!("{m}/vecshape/vecshape-dit.gguf"),
                "--decoder".into(),
                format!("{m}/vecshape/vecshape-decoder.gguf"),
                "--image".into(),
                "/w/cut.png".into(),
                "--out".into(),
                "/w/coarse.obj".into(),
                "--seed".into(),
                "5".into()
            ]
        );
        // VecShape alone (docs/model-and-refine.md#the-switches) simplifies to the faces asked.
        let alone = shape_command(&r, &ShapeRequest { faces: Some(800_000), ..req });
        let tail: Vec<String> = alone.args.iter().rev().take(2).map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(tail, ["800000", "--faces"]);
        let (phase, f) = shape_progress("[d3v3] vecshape-sample 49/49").unwrap();
        assert_eq!(phase, "Shaping the model (VecShape)");
        assert!((f - 0.85).abs() < 1e-6);
        assert!((shape_progress("[d3v3] vecshape-grid 4/4").unwrap().1 - 0.99).abs() < 1e-6);
        assert!(shape_progress("      [vecshape] sampled 49 steps in 105.4 s").is_none());

        // Nothing converted: every download is needed and the three GGUFs are listed.
        assert_eq!(vecshape_missing_gguf(dir.path()), ["vecshape-dit.gguf", "vecshape-decoder.gguf", DINOV2_GGUF]);
        assert!(crate::catalog::VECSHAPE.missing(dir.path()).contains(&"dit/model.safetensors"));
        // Hi3D's DINOv2 counts (and is the one read); converted DiT and decoder free their downloads.
        let hi3d = crate::catalog::HI3D.path(dir.path());
        std::fs::create_dir_all(&hi3d).unwrap();
        std::fs::write(hi3d.join(DINOV2_GGUF), b"").unwrap();
        let own = crate::catalog::VECSHAPE.path(dir.path());
        std::fs::create_dir_all(&own).unwrap();
        for g in ["vecshape-dit.gguf", "vecshape-decoder.gguf"] {
            std::fs::write(own.join(g), b"").unwrap();
        }
        assert!(vecshape_missing_gguf(dir.path()).is_empty());
        assert_eq!(dinov2_path(dir.path()), hi3d.join(DINOV2_GGUF));
        let left: Vec<&str> = crate::catalog::VECSHAPE.missing(dir.path());
        assert_eq!(left, ["LICENSE", "model_index.json", "dit/config.json", "vae_decoder/config.json"]);
        // Linking makes VecShape's own copy, which then wins.
        convert_vecshape_all(dir.path(), |_, _, _| ()).unwrap();
        assert_eq!(dinov2_path(dir.path()), own.join(DINOV2_GGUF));
    }

    #[test]
    fn splits_names() {
        assert_eq!(split_last2("layers.7.self_attn.query.weight"), Some(("layers.7.self_attn", "query.weight")));
        assert_eq!(split_last2("x.weight"), None);
    }
}
