//! UltraTex (docs/textures.md): the files sd.cpp needs, made from the downloaded set as the last step of
//! `artlab install ultratex`, and the sampler schedule the model was trained with.
//!
//! - `flux2-vae-ultratex.safetensors`: the FLUX.2 VAE (from `flux2-klein`) with UltraTex's fine-tuned decoder
//!   (`flux2/decoder.pt`) swapped in ([`crate::torch_pt::vae_with_decoder`]).
//! - `lora/ultratex-albedo.safetensors`, `lora/ultratex-mr.safetensors`: the PEFT LoRAs under the names sd.cpp
//!   matches. Its name conversion has no rule for PEFT's `base_model.model.` prefix, so the upstream files load
//!   without error and change nothing.
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};

use crate::catalog::{FLUX2_KLEIN, Resolved, ULTRATEX};
use crate::process::Invocation;
use crate::video::{DglValue, dgl_run};

/// The two tasks UltraTex has a LoRA for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    Albedo,
    MetalRough,
}

impl Task {
    pub fn lora_name(self) -> &'static str {
        match self {
            Task::Albedo => "ultratex-albedo",
            Task::MetalRough => "ultratex-mr",
        }
    }
    fn upstream(self) -> &'static str {
        match self {
            Task::Albedo => "flux2/lora/dit_lora.safetensors",
            Task::MetalRough => "flux2_mr/lora/dit_lora.safetensors",
        }
    }
}

pub const VAE: &str = "flux2-vae-ultratex.safetensors";
pub const LORA_DIR: &str = "lora";

/// Files made on install that are missing.
pub fn missing_made(models_dir: &Path) -> Vec<String> {
    let dir = ULTRATEX.path(models_dir);
    let mut out = vec![];
    if !dir.join(VAE).is_file() {
        out.push(VAE.to_string());
    }
    for t in [Task::Albedo, Task::MetalRough] {
        let p = Path::new(LORA_DIR).join(format!("{}.safetensors", t.lora_name()));
        if !dir.join(&p).is_file() {
            out.push(p.display().to_string());
        }
    }
    out
}

/// Downloads already made into artlab's files (the renamed LoRAs, the VAE with UltraTex's decoder): only
/// [`prepare`] reads them, so they may be deleted.
pub fn converted_sources(models_dir: &Path) -> Vec<String> {
    let dir = ULTRATEX.path(models_dir);
    let mut out = vec![];
    for t in [Task::Albedo, Task::MetalRough] {
        if lora_path(models_dir, t).is_file() {
            out.push(t.upstream().to_string());
        }
    }
    if dir.join(VAE).is_file() {
        out.push("flux2/decoder.pt".to_string());
    }
    out
}

/// Make whatever [`missing_made`] lists.
pub fn prepare(models_dir: &Path) -> Result<()> {
    let dir = ULTRATEX.path(models_dir);
    if !dir.join(VAE).is_file() {
        let base = FLUX2_KLEIN.file(models_dir, "flux2-vae.safetensors");
        ensure!(base.is_file(), "the FLUX.2 VAE is missing ({}); install flux2-klein first", base.display());
        crate::torch_pt::vae_with_decoder(&base, &dir.join("flux2/decoder.pt"), &dir.join(VAE))?;
    }
    std::fs::create_dir_all(dir.join(LORA_DIR))?;
    for t in [Task::Albedo, Task::MetalRough] {
        let out = lora_path(models_dir, t);
        if !out.is_file() {
            rename_lora(&dir.join(t.upstream()), &out)?;
        }
    }
    Ok(())
}

pub fn lora_path(models_dir: &Path, task: Task) -> PathBuf {
    ULTRATEX.path(models_dir).join(LORA_DIR).join(format!("{}.safetensors", task.lora_name()))
}

/// PEFT name → sd.cpp name: `base_model.model.X.lora_A.default.weight` → `diffusion_model.X.lora_down.weight`
/// (`lora_B` → `lora_up`). None for names that aren't LoRA weights.
pub fn sdcpp_lora_name(peft: &str) -> Option<String> {
    let rest = peft.strip_prefix("base_model.model.")?;
    let (module, kind) = if let Some(m) = rest.strip_suffix(".lora_A.default.weight") {
        (m, "lora_down")
    } else if let Some(m) = rest.strip_suffix(".lora_B.default.weight") {
        (m, "lora_up")
    } else {
        return None;
    };
    Some(format!("diffusion_model.{module}.{kind}.weight"))
}

/// Copy a PEFT LoRA safetensors with every tensor renamed by [`sdcpp_lora_name`] (bytes unchanged).
pub fn rename_lora(src: &Path, dst: &Path) -> Result<usize> {
    let mut f = File::open(src).with_context(|| format!("opening {}", src.display()))?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let mut h = vec![0u8; u64::from_le_bytes(len) as usize];
    f.read_exact(&mut h)?;
    let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&h)?;
    let mut out = serde_json::Map::new();
    let mut n = 0;
    for (k, v) in header {
        if k == "__metadata__" {
            out.insert(k, v);
            continue;
        }
        let new = sdcpp_lora_name(&k).with_context(|| format!("{}: unexpected tensor {k}", src.display()))?;
        out.insert(new, v);
        n += 1;
    }
    let mut hj = serde_json::to_vec(&serde_json::Value::Object(out))?;
    while hj.len() % 8 != 0 {
        hj.push(b' ');
    }
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tmp =
        dst.with_extension(format!("safetensors.{}-{}.part", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    let res = (|| -> Result<()> {
        let mut w = BufWriter::new(File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?);
        w.write_all(&(hj.len() as u64).to_le_bytes())?;
        w.write_all(&hj)?;
        std::io::copy(&mut f, &mut w)?;
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, dst)?;
        Ok(())
    })();
    if res.is_err() {
        std::fs::remove_file(&tmp).ok();
    }
    res?;
    Ok(n)
}

/// Pixels per view the Texture step offers (docs/textures.md#dropping-the-background).
pub const VIEW_SIZES: [u32; 3] = [512, 1024, 2048];
/// The default view size.
pub const VIEW_PX: u32 = 1024;
/// The view size that runs densely ([`drops_tokens`]).
pub const VIEW_PX_DENSE: u32 = 512;

/// artlab's DGL script for one UltraTex pass.
pub const DGL: &str = include_str!("../dgl/ultratex.dgl");

/// The colour and metal-roughness atlas a textured model gets at least: 2048 per view carries about twice the detail
/// a 2048² atlas holds (docs/textures.md#dropping-the-background), so those maps grow to 4096². None keeps the model's own size.
pub fn atlas_for(view_px: u32) -> Option<u32> {
    (view_px >= 2048).then_some(4096)
}

/// Whether the Texture step drops background tokens at `view_px`. Only at 1024 and 2048: 512 is far below the 2048
/// UltraTex was trained at, and there the dropped run comes out clearly darker than the dense one
/// (docs/textures.md#dropping-the-background).
pub fn drops_tokens(view_px: u32) -> bool {
    view_px > VIEW_PX_DENSE
}

/// The most image tokens (the target, the normals and the reference together) one pass takes at 2048 per view. The
/// transformer's working memory grows with them: 31,464 ran within [`VRAM_GIB`], 50,229 needed 13.4 GB of it, more than
/// a 16 GB card has free. The line between them is the budget over that need per token (docs/textures.md#dropping-the-background).
pub const MAX_TOKENS: usize = 38_000;

/// Why a pass of `tokens` image tokens at `view_px` can't run, if it can't; known before the engine starts.
pub fn too_many_tokens(view_px: u32, tokens: usize) -> Option<String> {
    (view_px > VIEW_PX && tokens > MAX_TOKENS).then(|| {
        format!(
            "This model fills too much of its six views to be painted at {view_px} per view: that takes more GPU memory \
             than there is. Retexture at {VIEW_PX} instead."
        )
    })
}

/// Sampling steps (upstream's default).
pub const STEPS: usize = 25;
/// Upstream's seed.
pub const SEED: u64 = 42;

/// The files that say which tokens stay.
#[derive(Debug, Clone, PartialEq)]
pub struct Dropped {
    /// The target's and the references' masks (`artlab_geo::ultratex::TokenMask::file_text`), for the transformer.
    pub masks: PathBuf,
    /// The target's mask as a picture (`TokenMask::picture`), for the black background before decoding.
    pub kept: PathBuf,
}

/// One UltraTex run: the six-view normal grid (3R × 2R, on white) and the reference picture (R × R, on white) in,
/// the painted grid out.
#[derive(Debug, Clone)]
pub struct TextureRequest {
    pub normals: PathBuf,
    pub reference: PathBuf,
    pub output: PathBuf,
    pub view_px: u32,
    pub steps: usize,
    pub seed: u64,
    pub task: Task,
    /// GPU budget in GiB. The weights stay in RAM and sd.cpp streams them in segments within this budget: the 9B
    /// (9.5 GB) and its 5.5 GB of working memory fill a 16 GB card to the last few hundred MB, and sd.cpp's own
    /// fit then fails now and then (docs/textures.md). Same pictures either way.
    pub vram_gib: u32,
    /// [`DGL`], written where sd-cli can read it.
    pub script: PathBuf,
    /// Only the object's tokens enter the transformer; without it everything runs densely.
    pub dropped: Option<Dropped>,
}

/// The budget the Texture step runs with (7.9 s per step at 512, peak 13.5 GB of the card's 16).
pub const VRAM_GIB: u32 = 10;
/// The budget of the one retry when even that didn't fit (other programs hold more of the GPU).
pub const VRAM_GIB_TIGHT: u32 = 7;

/// The sd-cli call for one UltraTex pass (docs/textures.md): the 9B base with the task's LoRA merged into it, the fine-tuned
/// VAE, the empty prompt with CFG 1 (one evaluation per step), UltraTex's sigmas, and the references at their own
/// size, with the time offsets 10 and 20 UltraTex was trained with (sd.cpp's own for FLUX.2).
pub fn texture_command(r: &Resolved, req: &TextureRequest) -> Invocation {
    let set = |name: &str| DglValue::path(&ULTRATEX.file(&r.models_dir, name));
    let flag = |on: bool| DglValue::Text(on.to_string());
    let mut vars = vec![
        ("model_path", set("flux-2-klein-base-9b-Q8_0.gguf")),
        ("text_path", set("Qwen3-8B-Q8_0.gguf")),
        ("vae_path", set(VAE)),
        ("lora_paths", DglValue::Texts(vec![lora_path(&r.models_dir, req.task).to_string_lossy().into_owned()])),
        ("normals_path", DglValue::path(&req.normals)),
        ("reference_path", DglValue::path(&req.reference)),
        ("output_path", DglValue::path(&req.output)),
        ("view", DglValue::Int(req.view_px as i64)),
        // One 2048² view through the VAE needs 8 GB of VRAM or more; in 1024² tiles (inside each view) it fits
        // (docs/textures.md#dropping-the-background).
        ("tiled", flag(req.view_px > 1024)),
        ("sigma_list", DglValue::Nums(schedule(req.steps, req.view_px).iter().map(|t| (t * 1e6).round() / 1e6).collect())),
        ("seed", DglValue::Int(req.seed as i64)),
        ("dropped", flag(req.dropped.is_some())),
    ];
    if let Some(d) = &req.dropped {
        vars.push(("mask_path", DglValue::path(&d.kept)));
    }
    let mut inv = dgl_run(&r.sd_ultratex, &req.script, &vars).arg("--max-vram").arg(req.vram_gib.to_string());
    if let Some(d) = &req.dropped {
        inv = inv.env("SD_TOKEN_MASKS", d.masks.to_string_lossy());
    }
    if let Some(dir) = r.sd_ultratex.parent() {
        inv = inv.cwd(dir);
    }
    inv
}

/// Watches sd-cli's log for the LoRA: it must be merged ("LoRA apply mode: merge"), with no tensor left unused or
/// skipped. A LoRA that matches nothing loads without an error and leaves the plain base model (docs/textures.md).
#[derive(Debug, Default)]
pub struct LoraWatch {
    pub merged: bool,
    pub problem: Option<String>,
}

impl LoraWatch {
    pub fn feed(&mut self, line: &str) {
        if line.contains("LoRA apply mode: merge") {
            self.merged = true;
        }
        let bad = [
            "unused lora tensor",
            "Only (",
            "incompatible LoRA tensor",
            "has no matching model weights",
            "LoRA apply mode: forward",
            "load lora tensors from",
        ];
        if self.problem.is_none() && bad.iter().any(|b| line.contains(b)) {
            self.problem = Some(line.trim().to_string());
        }
    }

    pub fn check(&self) -> Result<()> {
        if let Some(p) = &self.problem {
            anyhow::bail!("UltraTex's LoRA didn't apply fully: {p}");
        }
        ensure!(self.merged, "sd-cli didn't report merging UltraTex's LoRA");
        Ok(())
    }
}

/// Whether an sd-cli line says the GPU ran out of room for the model's working memory (worth one more try with
/// [`VRAM_GIB_TIGHT`]).
pub fn out_of_gpu_memory(line: &str) -> bool {
    [
        "failed during weight preparation",
        "failed during workspace",
        "failed during output cache allocation",
        "failed during allocated capacity check",
        "graph allocation failed",
        "does not fit in device memory",
        "weight residency cannot fit",
        "weight residency failed to allocate",
    ]
    .iter()
    .any(|s| line.contains(s))
}

/// UltraTex's sampling times (UNO / FLUX.1 schedule, `train_flux2.py::uno_schedule`): `steps + 1` values from 1 to 0.
/// The shift uses `L = (3R/8)·(2R/8)/256` for `R` pixels per view, as upstream does (1536 at R = 2048), not the
/// token count.
pub fn schedule(steps: usize, view_px: u32) -> Vec<f64> {
    let (w, h) = (3.0 * view_px as f64, 2.0 * view_px as f64);
    let l = ((w / 8.0).floor() * (h / 8.0).floor() / 256.0).floor();
    let slope: f64 = (1.15 - 0.5) / (4096.0 - 256.0);
    let mu = slope * l + (0.5 - slope * 256.0);
    (0..=steps)
        .map(|k| {
            let t = 1.0 - k as f64 / steps as f64;
            if t <= 0.0 { 0.0 } else { mu.exp() / (mu.exp() + (1.0 / t - 1.0)) }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_too_big_for_2048_is_refused_before_the_engine_starts() {
        // What ran (docs/textures.md#dropping-the-background), and the hover-scooter that didn't.
        assert_eq!(too_many_tokens(2048, 31_464), None);
        assert!(too_many_tokens(2048, 50_229).unwrap().contains("at 1024 instead"));
        assert_eq!(too_many_tokens(1024, 14_336), None);
    }

    #[test]
    fn peft_names_become_sdcpp_names() {
        assert_eq!(
            sdcpp_lora_name("base_model.model.double_blocks.0.img_attn.qkv.lora_A.default.weight").as_deref(),
            Some("diffusion_model.double_blocks.0.img_attn.qkv.lora_down.weight")
        );
        assert_eq!(
            sdcpp_lora_name("base_model.model.single_blocks.23.linear2.lora_B.default.weight").as_deref(),
            Some("diffusion_model.single_blocks.23.linear2.lora_up.weight")
        );
        assert_eq!(sdcpp_lora_name("double_blocks.0.img_attn.qkv.weight"), None);
    }

    #[test]
    fn command_has_the_spike_s_settings() {
        let r = Resolved {
            sd_cli: "/e/sd-cli".into(),
            trellis_cli: "/x".into(),
            post_replay: "/x".into(),
            autoremesher: "/x".into(),
            skintokens: "/x".into(),
            kimodo: "/x".into(),
            hi3d: "/x".into(),
            sd_ultratex: "/e/sd-ultratex".into(),
            lato2: "/e/lato2-cli".into(),
            wtivo: "/x".into(),
            d3v3: "/x".into(),
            vecshape: "/x".into(),
            unimate: "/e/unimate-cli".into(),
            models_dir: "/m".into(),
            model_folders: Vec::new(),
            sd_server: "/e/sd-server".into(),
            llama_server: "/e/llama-server".into(),
            llama_music: "/x".into(),
            audiocpp: "/x".into(),
            sam3: "/x".into(),
            vault: artlab_core::vault::Tools { gocryptfs: "/x".into(), xray: "/x".into() },
            sets: Default::default(),
            model_files: Default::default(),
        };
        let req = TextureRequest {
            normals: "/w/n.png".into(),
            reference: "/w/r.png".into(),
            output: "/w/o.png".into(),
            view_px: 512,
            steps: 25,
            seed: 42,
            task: Task::Albedo,
            vram_gib: VRAM_GIB,
            script: "/w/ultratex.dgl".into(),
            dropped: None,
        };
        let inv = texture_command(&r, &req);
        assert_eq!(inv.program, PathBuf::from("/e/sd-ultratex"));
        assert!(inv.env.is_empty());
        let masks = Dropped { masks: "/w/m.txt".into(), kept: "/w/kept.png".into() };
        let line = |i: &Invocation| i.args.iter().map(|a| a.to_string_lossy().into_owned()).collect::<Vec<_>>().join(" ");
        let dropped = texture_command(&r, &TextureRequest { dropped: Some(masks), view_px: 1024, ..req.clone() });
        assert!(line(&dropped).contains("dropped=true --dgl-arg mask_path=/w/kept.png"), "{}", line(&dropped));
        assert_eq!(dropped.env, vec![("SD_TOKEN_MASKS".to_string(), "/w/m.txt".to_string())]);
        let big = texture_command(&r, &TextureRequest { view_px: 2048, ..req.clone() });
        assert!(line(&big).contains("tiled=true") && line(&dropped).contains("tiled=false"));
        assert!(!drops_tokens(512) && drops_tokens(1024) && drops_tokens(2048));
        let line = line(&inv);
        assert!(
            line.starts_with("-M dgl --script /w/ultratex.dgl --dgl-arg model_path=/m/ultratex/flux-2-klein-base-9b-Q8_0.gguf"),
            "{line}"
        );
        assert!(line.contains("vae_path=/m/ultratex/flux2-vae-ultratex.safetensors"));
        assert!(line.contains("lora_paths=[\"/m/ultratex/lora/ultratex-albedo.safetensors\"]"));
        assert!(line.contains("view=512") && line.contains("seed=42") && line.contains("dropped=false"));
        assert!(line.contains("sigma_list=[1.0, 0.974691,"), "{line}");
        assert!(line.ends_with("--max-vram 10"), "{line}");
        // Every value passed is one the script has.
        for v in line.split("--dgl-arg ").skip(1).filter_map(|v| v.split_once('=')) {
            assert!(DGL.contains(&format!("\n    {} = ", v.0)), "{}", v.0);
        }
        assert!(out_of_gpu_memory("[E] flux segment 1/1 (graph) failed during weight preparation --- execution_engine.cpp:595"));
        let mut w = LoraWatch::default();
        w.feed("[I] LoRA apply mode: merge --- lora.cpp:151");
        assert!(w.check().is_ok());
        w.feed("[W] unused lora tensor |lora.x|");
        assert!(w.check().is_err());
    }

    #[test]
    fn schedule_matches_upstream() {
        // torch: uno_schedule(25, 1536) at R = 2048 → mu = 0.71666…
        let s = schedule(25, 2048);
        assert_eq!(s.len(), 26);
        assert_eq!((s[0], s[25]), (1.0, 0.0));
        let mu: f64 = 0.5 + 0.65 / 3840.0 * (1536.0 - 256.0);
        let t = 0.96f64;
        assert!((s[1] - mu.exp() / (mu.exp() + (1.0 / t - 1.0))).abs() < 1e-12);
        assert!(s.windows(2).all(|w| w[0] > w[1]));
    }
}
