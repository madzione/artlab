//! UniMate (moves for any skeleton, docs/rig-and-moves.md#any-shape): the GGUFs the unimate engine reads, made from the downloaded
//! PyTorch checkpoint and flan-t5-base's safetensors as the last step of `artlab install unimate`.
//!
//! - `unimate_uniml3d_f60_v3.gguf` (and `unimate_mixamo_f60_v2.gguf` for the comparison, docs/rig-and-moves.md#which-one-for-humans): the
//!   denoiser's
//!   **EMA** weights, which inference uses (upstream's `_load_checkpoint` copies `ema_state_dict.shadow_params` over
//!   the model's parameters). The shadow list carries no names: it follows `model.parameters()`, which is the state
//!   dict's order without aliases (the ten blocks' spatial RoPE share `rope_j`'s SignNet, so 443 state-dict entries
//!   are 363 parameters). Names are the state dict's, with `dn.` in front; the aliases are left out, so the engine
//!   reads the SignNet from `dn.rope_j.spectral_encoder.*`. The run's `config.json` and `dataset_stats.npy` (as JSON)
//!   go along as `unimate.config_json` and `unimate.stats_json`. All f32: the model is small (74 M parameters) and
//!   f32 keeps the op-level checks exact.
//! - `flan-t5-base-encoder.gguf`: the T5 encoder only (`shared` + `encoder.*`, no decoder or LM head), f32 (T5's
//!   activations overflow f16), with names shortened under GGML's 63-byte limit (see [`t5_name`]).
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};

use crate::catalog::{UNIMATE, UNIMATE_MIXAMO, WeightSet};
use crate::gguf::{Convert, SafeTensor, Summary, read_safetensors_index, write_gguf};
use crate::torch_pt::{Checkpoint, PtTensor, read_npy};

/// A UniMate run folder inside the set's folder: its checkpoint and the GGUF made from it.
#[derive(Debug, Clone, Copy)]
pub struct Model {
    pub dir: &'static str,
    pub checkpoint: &'static str,
    /// Unique parameters, for the conversion check (docs/rig-and-moves.md#the-engine).
    pub parameters: usize,
}

pub const V3: Model = Model { dir: "unimate_uniml3d_f60_v3", checkpoint: "checkpoints/checkpoint_step_150000.pt", parameters: 74_077_840 };
pub const MIXAMO: Model =
    Model { dir: "unimate_mixamo_f60_v2", checkpoint: "checkpoints/checkpoint_step_120000.pt", parameters: 47_789_472 };

pub const T5_GGUF: &str = "flan-t5-base-encoder.gguf";

impl Model {
    pub fn gguf_name(&self) -> String {
        format!("{}.gguf", self.dir)
    }
    pub fn gguf(&self, models_dir: &Path) -> PathBuf {
        UNIMATE.path(models_dir).join(self.gguf_name())
    }
    pub fn run_dir(&self, models_dir: &Path) -> PathBuf {
        UNIMATE.path(models_dir).join(self.dir)
    }
}

/// What a weight set converts into.
fn outputs(set: &WeightSet) -> Vec<String> {
    if set.id == UNIMATE.id {
        vec![V3.gguf_name(), T5_GGUF.to_string()]
    } else if set.id == UNIMATE_MIXAMO.id {
        vec![MIXAMO.gguf_name()]
    } else {
        vec![]
    }
}

/// GGUFs of `set` not made yet.
pub fn missing_gguf(models_dir: &Path, set: &WeightSet) -> Vec<String> {
    outputs(set).into_iter().filter(|n| !set.path(models_dir).join(n).is_file()).collect()
}

/// Downloads of `set` already converted (their GGUF is there): the checkpoints and T5's weights, which only the
/// conversion reads, so they may be deleted. Configs, `dataset_stats.npy` and the tokenizer stay (small; the
/// tokenizer is read on every move).
pub fn converted_sources(models_dir: &Path, set: &WeightSet) -> Vec<String> {
    let dir = set.path(models_dir);
    let mut out = vec![];
    for m in [V3, MIXAMO] {
        if outputs(set).contains(&m.gguf_name()) && dir.join(m.gguf_name()).is_file() {
            out.push(format!("{}/{}", m.dir, m.checkpoint));
        }
    }
    if outputs(set).iter().any(|n| n == T5_GGUF) && dir.join(T5_GGUF).is_file() {
        out.push("flan-t5-base/model.safetensors".to_string());
    }
    out
}

/// Convert whatever of `set` is missing. `on(i, n, name)` before each file.
pub fn convert_all(models_dir: &Path, set: &WeightSet, mut on: impl FnMut(usize, usize, &str)) -> Result<Vec<(String, Summary)>> {
    let dir = set.path(models_dir);
    let todo = missing_gguf(models_dir, set);
    let mut out = vec![];
    for (i, name) in todo.iter().enumerate() {
        on(i, todo.len(), name);
        let s = if *name == T5_GGUF {
            convert_t5(&dir.join("flan-t5-base"), &dir.join(T5_GGUF))?
        } else {
            let m = [V3, MIXAMO].into_iter().find(|m| m.gguf_name() == *name).context("unknown UniMate GGUF")?;
            convert_denoiser(&m, &dir.join(m.dir), &dir.join(name))?.0
        };
        out.push((name.clone(), s));
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------ the denoiser

/// One denoiser tensor of the GGUF: its name (`dn.` + the state dict's) and where its EMA values are.
#[derive(Debug, Clone, PartialEq)]
pub struct EmaTensor {
    pub name: String,
    pub source: String,
    pub shape: Vec<usize>,
}

/// The state dict's parameters in `model.parameters()` order (aliases of one storage dropped), each paired with its
/// EMA shadow. Fails unless the counts and every shape agree, so a mismatch can't slip through.
pub fn ema_tensors(ck: &Checkpoint) -> Result<Vec<EmaTensor>> {
    let mut seen: Vec<&PtTensor> = vec![];
    let mut params = vec![];
    for key in &ck.order {
        let Some(short) = key.strip_prefix("model_state_dict.") else { continue };
        let t = &ck.tensors[key];
        if seen.iter().any(|s| s.storage == t.storage && s.offset == t.offset && s.shape == t.shape) {
            continue; // an alias (a shared module reached by a second path)
        }
        seen.push(t);
        params.push((short.to_string(), t.shape.clone()));
    }
    let shadows: Vec<&String> = ck.order.iter().filter(|k| k.starts_with("ema_state_dict.shadow_params.")).collect();
    ensure!(!params.is_empty(), "the checkpoint has no model_state_dict");
    ensure!(!shadows.is_empty(), "the checkpoint has no EMA weights (ema_state_dict.shadow_params)");
    ensure!(
        params.len() == shadows.len(),
        "{} parameters in the state dict but {} EMA shadows: they can't be paired",
        params.len(),
        shadows.len()
    );
    params
        .into_iter()
        .zip(shadows)
        .enumerate()
        .map(|(k, ((name, shape), src))| {
            ensure!(src.ends_with(&format!(".{k}")), "EMA shadow {src} out of order");
            let s = &ck.tensors[src].shape;
            ensure!(*s == shape, "{name} is {shape:?} but its EMA shadow {src} is {s:?}");
            let name = format!("dn.{name}");
            ensure!(name.len() < 64, "{name}: longer than GGML_MAX_NAME");
            Ok(EmaTensor { name, source: src.clone(), shape })
        })
        .collect()
}

/// The run folder `run` (checkpoint, `config.json`, `dataset_stats.npy`) → a GGUF at `dst`. Returns the summary and
/// the unique parameter count.
pub fn convert_denoiser(m: &Model, run: &Path, dst: &Path) -> Result<(Summary, usize)> {
    let mut ck = Checkpoint::open(&run.join(m.checkpoint))?;
    let tensors = ema_tensors(&ck)?;
    let count: usize = tensors.iter().map(|t| t.shape.iter().product::<usize>()).sum();
    if m.parameters > 0 {
        ensure!(count == m.parameters, "{} has {count} parameters, expected {}", m.dir, m.parameters);
    }
    let config = std::fs::read_to_string(run.join("config.json")).with_context(|| format!("{}/config.json", run.display()))?;
    let cfg: serde_json::Value = serde_json::from_str(&config).context("UniMate config.json")?;
    check_config(&cfg, &tensors)?;
    let stats = read_npy(&run.join("dataset_stats.npy"))?;
    let index: Vec<SafeTensor> = tensors
        .iter()
        .map(|t| SafeTensor { name: t.name.clone(), dtype: "F32".into(), shape: t.shape.clone(), start: 0, end: 0 })
        .collect();
    let c = Convert { arch: "unimate".into(), name: m.dir.into(), ..Convert::default() };
    let extra = [("unimate.config_json", config), ("unimate.stats_json", stats.to_string())];
    let extra: Vec<(&str, String)> = extra.iter().map(|(k, v)| (*k, v.clone())).collect();
    let mut next = 0usize;
    let s = write_gguf(index, dst, &c, &extra, |_| {
        let src = &tensors[next].source;
        next += 1;
        Ok(ck.read_f32(src)?.iter().flat_map(|x| x.to_le_bytes()).collect())
    })?;
    Ok((s, count))
}

/// The tensors agree with the config: layer count, width, FF size (SwiGLU: two thirds of `ff_size`, ×2 in `w12`),
/// and the variant (graph attention with adaLN text, or one attention with cross-attended text).
fn check_config(cfg: &serde_json::Value, t: &[EmaTensor]) -> Result<()> {
    let m = &cfg["model"];
    let get = |k: &str| m[k].as_u64().map(|v| v as usize).with_context(|| format!("config model.{k}"));
    let (layers, width, ff) = (get("num_layers")?, get("latent_dim")?, get("ff_size")?);
    let shape = |n: &str| t.iter().find(|x| x.name == n).map(|x| x.shape.clone());
    let blocks = (0..).take_while(|k| t.iter().any(|x| x.name.starts_with(&format!("dn.transformer_blocks.{k}.")))).count();
    ensure!(blocks == layers, "{blocks} transformer blocks, the config says {layers}");
    let hidden = 2 * ff / 3;
    ensure!(
        shape("dn.transformer_blocks.0.mlp.w12.weight") == Some(vec![2 * hidden, width]),
        "block 0's MLP isn't [{}, {width}]",
        2 * hidden
    );
    match (m["attention"].as_str(), m["text_cond"].as_str()) {
        (Some("graph"), Some("adaln")) => {
            ensure!(shape("dn.transformer_blocks.0.s_attn.qkv.weight") == Some(vec![3 * width, width]), "no spatial attention in block 0");
            ensure!(shape("dn.transformer_blocks.0.t_attn.qkv.weight") == Some(vec![3 * width, width]), "no temporal attention in block 0");
        }
        (a, b) => bail!("UniMate variant {a:?} + {b:?} is not handled yet"),
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ T5

/// flan-t5-base's tensor names → the GGUF's (≤ 63 bytes): `shared.weight` → `token_embd.weight`,
/// `encoder.block.N.layer.0.SelfAttention.{q,k,v,o}` → `enc.N.attn.{q,k,v,o}`, its `relative_attention_bias` →
/// `enc.N.attn.rel_bias` (only block 0 has one), `layer.0.layer_norm` → `attn_norm`, `layer.1.DenseReluDense.{wi_0,
/// wi_1,wo}` → `ff.{wi_0,wi_1,wo}`, `layer.1.layer_norm` → `ff_norm`, `encoder.final_layer_norm` → `enc.final_norm`.
/// `None` for the decoder and the LM head.
pub fn t5_name(n: &str) -> Option<String> {
    if n == "shared.weight" {
        return Some("token_embd.weight".into());
    }
    if n == "encoder.final_layer_norm.weight" {
        return Some("enc.final_norm.weight".into());
    }
    let rest = n.strip_prefix("encoder.block.")?;
    let (blk, rest) = rest.split_once('.')?;
    let rest = rest
        .replace("layer.0.SelfAttention.relative_attention_bias", "attn.rel_bias")
        .replace("layer.0.SelfAttention.", "attn.")
        .replace("layer.0.layer_norm", "attn_norm")
        .replace("layer.1.DenseReluDense.", "ff.")
        .replace("layer.1.layer_norm", "ff_norm");
    Some(format!("enc.{blk}.{rest}"))
}

/// flan-t5-base's folder (`model.safetensors`, `config.json`) → the encoder GGUF at `dst`.
pub fn convert_t5(dir: &Path, dst: &Path) -> Result<Summary> {
    let src = dir.join("model.safetensors");
    let config = std::fs::read_to_string(dir.join("config.json")).context("flan-t5-base config.json")?;
    let mut index = vec![];
    for mut t in read_safetensors_index(&src)? {
        let Some(name) = t5_name(&t.name) else { continue };
        t.name = name;
        index.push(t);
    }
    ensure!(index.len() == 2 + 12 * 9 + 1, "flan-t5-base: {} encoder tensors, expected 111", index.len());
    let c = Convert { arch: "t5encoder".into(), name: "google/flan-t5-base (encoder)".into(), ..Convert::default() };
    let mut f = std::fs::File::open(&src)?;
    write_gguf(index, dst, &c, &[("t5.config_json", config)], |t| {
        use std::io::{Read, Seek, SeekFrom};
        let mut buf = vec![0u8; (t.end - t.start) as usize];
        f.seek(SeekFrom::Start(t.start))?;
        f.read_exact(&mut buf)?;
        Ok(buf)
    })
}

// ------------------------------------------------------------------------------------------------ stats

/// One dataset's normalisation (docs/rig-and-moves.md#the-engine): mean and std of the root row and of every other joint's row, 12 each.
#[derive(Debug, Clone, PartialEq)]
pub struct Stats {
    pub mean_root: Vec<f32>,
    pub std_root: Vec<f32>,
    pub mean_local: Vec<f32>,
    pub std_local: Vec<f32>,
}

/// The stats for `dataset` from a run's `dataset_stats.npy`, read as JSON by [`read_npy`], chosen as upstream's
/// `resolve_stats_key` does: the dataset itself, its fallback (`general` → `objaverse`), or any entry when all of
/// them are one pool (v3 has `use_dataset_stats: false`, so its three entries are equal).
pub fn stats(json: &serde_json::Value, dataset: &str) -> Result<Stats> {
    let obj = json.as_object().context("dataset_stats.npy is not a dict")?;
    let fallback = if dataset == "general" { "objaverse" } else { dataset };
    let arrays = ["mean_root", "std_root", "mean_local", "std_local"];
    let one_pool = obj.values().all(|e| arrays.iter().all(|k| e.get(*k) == obj.values().next().and_then(|f| f.get(*k))));
    let entry = obj
        .get(dataset)
        .or_else(|| obj.get(fallback))
        .or_else(|| if one_pool { obj.values().next() } else { None })
        .with_context(|| format!("dataset_stats.npy has no stats for {dataset} (it has {:?})", obj.keys().collect::<Vec<_>>()))?;
    let vec12 = |k: &str| -> Result<Vec<f32>> {
        let (shape, v) = crate::torch_pt::ndarray_f32(&entry[k]).with_context(|| format!("stats {dataset}.{k}"))?;
        ensure!(v.len() == 12, "stats {dataset}.{k} has shape {shape:?}, expected 12 values");
        Ok(v)
    };
    Ok(Stats {
        mean_root: vec12("mean_root")?,
        std_root: vec12("std_root")?,
        mean_local: vec12("mean_local")?,
        std_local: vec12("std_local")?,
    })
}

impl Stats {
    /// Mean and std of joint `j`'s row (the root's for joint 0).
    pub fn row(&self, j: usize) -> (&[f32], &[f32]) {
        if j == 0 { (&self.mean_root, &self.std_root) } else { (&self.mean_local, &self.std_local) }
    }
    /// `[frames][joints][12]` raw features → normalised (upstream's `apply_normalization`, NaN → 0).
    pub fn normalize(&self, x: &mut [f32], joints: usize) {
        for (i, v) in x.iter_mut().enumerate() {
            let (m, s) = self.row((i / 12) % joints);
            let n = (*v - m[i % 12]) / s[i % 12];
            *v = if n.is_finite() { n } else { 0.0 };
        }
    }
    /// The inverse of [`Stats::normalize`].
    pub fn denormalize(&self, x: &mut [f32], joints: usize) {
        for (i, v) in x.iter_mut().enumerate() {
            let (m, s) = self.row((i / 12) % joints);
            *v = *v * s[i % 12] + m[i % 12];
        }
    }
    /// Raw features → normalised, keeping `old` (the same features, normalised) on channels whose std is below
    /// 1e-6: they are constant by construction and renormalising would only amplify float error (upstream's
    /// `rotate_segment_facing`).
    pub fn renormalize(&self, raw: &[f32], old: &[f32], joints: usize) -> Vec<f32> {
        raw.iter()
            .zip(old)
            .enumerate()
            .map(|(i, (&v, &o))| {
                let (m, s) = self.row((i / 12) % joints);
                if s[i % 12] < 1e-6 { o } else { (v - m[i % 12]) / s[i % 12] }
            })
            .collect()
    }
}

// ------------------------------------------------------------------------------------------------ the engine's request

/// The 6D rotation of the identity (the first two columns of the matrix), the rest rows' rotation.
pub const IDENTITY_6D: [f32; 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];

/// How the flow ODE is integrated (docs/rig-and-moves.md#the-engine: upstream runs adaptive dopri5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Solver {
    /// torchdiffeq's dopri5 with these tolerances (upstream: rtol 1e-3, atol 1e-6).
    Dopri5 {
        rtol: f32,
        atol: f32,
    },
    Euler {
        steps: u32,
    },
    Heun {
        steps: u32,
    },
}

impl Default for Solver {
    fn default() -> Self {
        Solver::Dopri5 { rtol: 1e-3, atol: 1e-6 }
    }
}

/// One `unimate-cli` run: a skeleton in UniMate's joint order (artlab_geo::unimate::Condition gives every array),
/// the token ids of the prompt and of each joint's label, and the starting noise.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    pub frames: usize,
    pub cfg: f32,
    pub solver: Solver,
    pub parents: Vec<i32>,
    /// Canonical rest positions, one per joint.
    pub rest: Vec<[f32; 3]>,
    pub depths: Vec<u32>,
    pub relations: Vec<u8>,
    pub distances: Vec<u16>,
    /// `[joint][8]`.
    pub spectral: Vec<Vec<f32>>,
    /// Token ids of the prompt (with `</s>`); empty = unconditional.
    pub prompt: Vec<u32>,
    /// Token ids of each joint's label.
    pub labels: Vec<Vec<u32>>,
    /// `[frames][joints][12]`, standard normal.
    pub noise: Vec<f32>,
    /// Motion expansion (docs/rig-and-moves.md#any-shape): the first frames pinned to these normalised features, `[k][joints][12]`;
    /// empty for a free move. The engine then runs upstream's 50 Euler steps with replacement.
    pub known: Vec<f32>,
}

/// Standard normal noise from a seed (splitmix64 + Box–Muller), so a move can be made again exactly.
pub fn noise(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    let mut next = move || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut out = Vec::with_capacity(n + 1);
    while out.len() < n {
        let u1 = ((next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let u2 = ((next() >> 11) as f64) / (1u64 << 53) as f64;
        let r = (-2.0 * u1.ln()).sqrt();
        let a = std::f64::consts::TAU * u2;
        out.push((r * a.cos()) as f32);
        out.push((r * a.sin()) as f32);
    }
    out.truncate(n);
    out
}

/// The rest rows the denoiser sees (upstream's padded `tpos_first_frame`: position, identity 6D, zero velocity),
/// normalised with the joint's stats: `[joints][12]`.
pub fn rest_rows(rest: &[[f32; 3]], stats: &Stats) -> Vec<f32> {
    let mut rows: Vec<f32> = rest.iter().flat_map(|p| [p[0], p[1], p[2]].into_iter().chain(IDENTITY_6D).chain([0.0; 3])).collect();
    stats.normalize(&mut rows, rest.len());
    rows
}

/// Write the condition file `unimate-cli` reads (layout in `engines/unimate/unimate_cli.cpp`, "UMC1").
pub fn write_request(path: &Path, r: &Request, stats: &Stats) -> Result<()> {
    let j = r.parents.len();
    ensure!((2..=71).contains(&j), "UniMate takes 2–71 joints, not {j}");
    ensure!((1..=60).contains(&r.frames), "UniMate makes 1–60 frames at once, not {}", r.frames);
    ensure!(r.rest.len() == j && r.depths.len() == j && r.labels.len() == j && r.spectral.len() == j, "condition arrays disagree");
    ensure!(r.relations.len() == j * j && r.distances.len() == j * j, "graph arrays must be J×J");
    ensure!(r.noise.len() == r.frames * j * 12, "noise must be frames × joints × 12");
    let mut b: Vec<u8> = b"UMC1".to_vec();
    let u32s = |b: &mut Vec<u8>, v: &[u32]| v.iter().for_each(|x| b.extend(x.to_le_bytes()));
    let i32s = |b: &mut Vec<u8>, v: &[i32]| v.iter().for_each(|x| b.extend(x.to_le_bytes()));
    let f32s = |b: &mut Vec<u8>, v: &[f32]| v.iter().for_each(|x| b.extend(x.to_le_bytes()));
    // Texts: the prompt first, then each distinct label once.
    let mut texts: Vec<Vec<u32>> = vec![r.prompt.clone()];
    let mut label_text = vec![];
    for l in &r.labels {
        let k = texts.iter().skip(1).position(|t| t == l).map(|k| k + 1).unwrap_or_else(|| {
            texts.push(l.clone());
            texts.len() - 1
        });
        label_text.push(k as i32);
    }
    let (solver, steps, rtol, atol) = match r.solver {
        Solver::Dopri5 { rtol, atol } => (0, 0, rtol, atol),
        Solver::Euler { steps } => (1, steps, 0.0, 0.0),
        Solver::Heun { steps } => (2, steps, 0.0, 0.0),
    };
    u32s(&mut b, &[j as u32, r.frames as u32, texts.len() as u32]);
    f32s(&mut b, &[r.cfg]);
    u32s(&mut b, &[solver, steps]);
    f32s(&mut b, &[rtol, atol]);
    i32s(&mut b, &r.parents);
    f32s(&mut b, &rest_rows(&r.rest, stats));
    i32s(&mut b, &r.depths.iter().map(|&d| d as i32).collect::<Vec<_>>());
    i32s(&mut b, &r.relations.iter().map(|&x| x as i32).collect::<Vec<_>>());
    i32s(&mut b, &r.distances.iter().map(|&x| x as i32).collect::<Vec<_>>());
    f32s(&mut b, &r.spectral.iter().flat_map(|row| row.iter().copied()).collect::<Vec<_>>());
    i32s(&mut b, &label_text);
    for t in &texts {
        u32s(&mut b, &[t.len() as u32]);
        i32s(&mut b, &t.iter().map(|&x| x as i32).collect::<Vec<_>>());
    }
    f32s(&mut b, &r.noise);
    if !r.known.is_empty() {
        let k = r.known.len() / (j * 12);
        ensure!(r.known.len() == k * j * 12 && k < r.frames, "pinned frames must be whole frames, fewer than the move's");
        u32s(&mut b, &[k as u32]);
        f32s(&mut b, &r.known);
    }
    std::fs::write(path, b).with_context(|| format!("writing {}", path.display()))
}

/// The `unimate-cli` command for a request written by [`write_request`].
pub fn generate_command(engine: &Path, models_dir: &Path, model: &Model, input: &Path, out: &Path) -> crate::process::Invocation {
    crate::process::Invocation::new(engine)
        .arg("--models")
        .arg(UNIMATE.path(models_dir))
        .args(["--model".to_string(), model.gguf_name()])
        .arg("--input")
        .arg(input)
        .arg("--out")
        .arg(out)
}

/// The engine's output: `[frames][joints][12]` features, denormalised.
/// The engine's output as it wrote it (normalised).
pub fn read_raw(path: &Path, joints: usize) -> Result<Vec<f32>> {
    let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(b.len() % (4 * 12 * joints) == 0, "{}: not a whole number of frames", path.display());
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

pub fn read_features(path: &Path, joints: usize, stats: &Stats) -> Result<Vec<f32>> {
    let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(b.len() % (4 * 12 * joints) == 0, "{}: not a whole number of frames", path.display());
    let mut v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    stats.denormalize(&mut v, joints);
    Ok(v)
}

/// A progress phase and fraction from one `[unimate]` line (dopri5 prints `t 0.4123/1`, fixed solvers `step 3/20`).
pub fn progress(line: &str) -> Option<(String, f32)> {
    let rest = line.trim().strip_prefix("[unimate] ")?;
    if rest.starts_with("texts encoded") {
        return Some(("Reading the sentence".into(), 0.05));
    }
    let frac = if let Some(t) = rest.strip_prefix("t ") {
        t.split('/').next()?.trim().parse::<f32>().ok()?
    } else if let Some(s) = rest.strip_prefix("step ") {
        let (i, n) = s.split_once('/')?;
        i.trim().parse::<f32>().ok()? / n.trim().parse::<f32>().ok()?.max(1.0)
    } else {
        return None;
    };
    Some(("Making the move".into(), 0.05 + 0.95 * frac.clamp(0.0, 1.0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t5_names_fit_ggml() {
        assert_eq!(t5_name("shared.weight").as_deref(), Some("token_embd.weight"));
        assert_eq!(
            t5_name("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight").as_deref(),
            Some("enc.0.attn.rel_bias.weight")
        );
        assert_eq!(t5_name("encoder.block.11.layer.1.DenseReluDense.wi_1.weight").as_deref(), Some("enc.11.ff.wi_1.weight"));
        assert_eq!(t5_name("encoder.block.3.layer.1.layer_norm.weight").as_deref(), Some("enc.3.ff_norm.weight"));
        assert_eq!(t5_name("decoder.block.0.layer.0.SelfAttention.q.weight"), None);
        assert_eq!(t5_name("lm_head.weight"), None);
    }

    #[test]
    fn outputs_per_set() {
        assert_eq!(outputs(&UNIMATE), ["unimate_uniml3d_f60_v3.gguf", "flan-t5-base-encoder.gguf"]);
        assert_eq!(outputs(&UNIMATE_MIXAMO), ["unimate_mixamo_f60_v2.gguf"]);
    }

    #[test]
    fn noise_is_seeded_and_normal() {
        let a = noise(7, 20_001);
        assert_eq!(a, noise(7, 20_001));
        assert_ne!(a[..10], noise(8, 10)[..]);
        let mean = a.iter().map(|&x| x as f64).sum::<f64>() / a.len() as f64;
        let var = a.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / a.len() as f64;
        assert!(mean.abs() < 0.03 && (var - 1.0).abs() < 0.05, "mean {mean} var {var}");
    }

    #[test]
    fn request_layout_and_progress() {
        let stats = Stats { mean_root: vec![0.0; 12], std_root: vec![1.0; 12], mean_local: vec![0.0; 12], std_local: vec![2.0; 12] };
        let rows = rest_rows(&[[0.0, 1.0, 0.0], [0.5, 1.0, 0.0]], &stats);
        assert_eq!(&rows[..12], &[0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(rows[12], 0.25); // the second joint takes the local stats
        let r = Request {
            frames: 2,
            cfg: 3.0,
            solver: Solver::default(),
            parents: vec![-1, 0],
            rest: vec![[0.0, 1.0, 0.0], [0.5, 1.0, 0.0]],
            depths: vec![0, 1],
            relations: vec![5, 2, 1, 5],
            distances: vec![0, 1, 1, 0],
            spectral: vec![vec![0.0; 8], vec![0.0; 8]],
            prompt: vec![37, 1],
            labels: vec![vec![5, 1], vec![5, 1]],
            noise: vec![0.0; 2 * 2 * 12],
            known: vec![],
        };
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("cond.bin");
        write_request(&p, &r, &stats).unwrap();
        let b = std::fs::read(&p).unwrap();
        assert_eq!(&b[..4], b"UMC1");
        // header 36, parents 8, rows 96, depth 8, relations 16, distances 16, spectral 64, label index 8, two texts
        // (prompt, the one distinct label) 4 + 8 each, noise 192.
        assert_eq!(b.len(), 36 + 8 + 96 + 8 + 16 + 16 + 64 + 8 + 2 * 12 + 192);
        assert_eq!(u32::from_le_bytes(b[12..16].try_into().unwrap()), 2, "the label is written once");
        assert_eq!(progress("[unimate] t 0.5000/1 (40 evaluations)"), Some(("Making the move".into(), 0.525)));
        assert_eq!(progress("[unimate] step 5/10").map(|p| p.1), Some(0.525));
        assert_eq!(progress("other"), None);
    }
}
