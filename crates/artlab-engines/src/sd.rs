//! stable-diffusion.cpp's `sd-cli`: command lines and log parsing for FLUX.2 [klein] 4B (pictures
//! and edits) and Qwen-Image 2.1 (pictures and edits, docs/images-for-3d.md#the-picture-models).

use std::path::PathBuf;
use std::sync::OnceLock;

use regex::Regex;

use crate::Progress;
use crate::catalog::{QwenImageFiles, Resolved};
use crate::process::Invocation;

/// Which model sd.cpp loads for a picture.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum PictureModel {
    #[default]
    Flux2Klein,
    /// Qwen-Image 2.1: ~14 GB of weights, which sd.cpp's auto-fit splits by itself (the diffusion
    /// model in VRAM, the text encoder and VAE in RAM, staged to the GPU when they run).
    QwenImage21(QwenImageFiles),
}

/// sd.cpp needs both sides to be a multiple of 32.
pub const SIZE_STEP: u32 = 32;
pub const MIN_SIZE: u32 = 256;
pub const MAX_SIZE: u32 = 1536;
pub const MAX_STEPS: u32 = 50;
pub const SAMPLERS: [&str; 6] = ["euler", "euler_a", "heun", "dpm2", "dpmpp2m", "lcm"];

#[derive(Debug, Clone, PartialEq, Default)]
pub struct PictureRequest {
    pub prompt: String,
    pub negative_prompt: String,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg_scale: f32,
    pub sampler: String,
    pub seed: u64,
    pub output: PathBuf,
    /// Start from this picture (the brush): only `mask`'s white area is redrawn, at `strength`.
    pub init: Option<PathBuf>,
    pub mask: Option<PathBuf>,
    pub strength: f32,
    /// A picture the engine reads (edit mode). FLUX.2 klein reads it by itself, no vision projector;
    /// Qwen-Image 2.1 reads it through Qwen3-VL's vision projector.
    pub reference: Option<PathBuf>,
    /// Additional reference pictures (e.g. art style references for Qwen-Image 2.1).
    pub extra_references: Vec<PathBuf>,
    /// Per-reference pixel budget passed to `--ref-image-pixels` when > 0.
    pub ref_image_pixels: u32,
    pub model: PictureModel,
}

/// Round a requested size to what sd.cpp accepts, rather than rejecting "about this big".
pub fn clean_size(v: u32) -> u32 {
    let v = v.clamp(MIN_SIZE, MAX_SIZE);
    ((v + SIZE_STEP / 2) / SIZE_STEP * SIZE_STEP).max(SIZE_STEP)
}

impl PictureRequest {
    /// Clamp everything into ranges the binary tolerates.
    pub fn cleaned(mut self) -> Self {
        self.width = clean_size(self.width);
        self.height = clean_size(self.height);
        self.steps = self.steps.clamp(1, MAX_STEPS);
        self.cfg_scale = self.cfg_scale.clamp(0.0, 20.0);
        if !SAMPLERS.contains(&self.sampler.as_str()) {
            self.sampler = "euler".into();
        }
        self
    }
}

/// The full `sd-cli` invocation for one picture.
/// `--offload-to-cpu` is deliberately absent: FLUX.2 klein's 8.9 GB of weights fit in 16 GB of VRAM,
/// and for Qwen-Image 2.1 sd.cpp's auto-fit places the weights itself (docs/images-for-3d.md#steps-and-guidance).
pub fn picture_command(r: &Resolved, req: &PictureRequest) -> Invocation {
    let inv = Invocation::new(&r.sd_cli);
    let mut inv = match &req.model {
        PictureModel::Flux2Klein => inv
            .arg("--diffusion-model")
            .arg(r.flux("flux-2-klein-4b-Q8_0.gguf"))
            .arg("--vae")
            .arg(r.flux("flux2-vae.safetensors"))
            .arg("--llm")
            .arg(r.flux("Qwen3-4B-Q8_0.gguf")),
        PictureModel::QwenImage21(q) => {
            let inv = inv.arg("--diffusion-model").arg(&q.diffusion).arg("--vae").arg(&q.vae).arg("--llm").arg(&q.llm);
            if req.reference.is_some() || !req.extra_references.is_empty() { inv.arg("--llm_vision").arg(&q.vision) } else { inv }
        }
    }
    .arg("-p")
    .arg(&req.prompt);
    if !req.negative_prompt.trim().is_empty() {
        inv = inv.arg("--negative-prompt").arg(&req.negative_prompt);
    }
    inv = inv
        .arg("--cfg-scale")
        .arg(format!("{}", req.cfg_scale))
        .arg("--sampling-method")
        .arg(&req.sampler)
        .arg("--steps")
        .arg(req.steps.to_string())
        .arg("-W")
        .arg(req.width.to_string())
        .arg("-H")
        .arg(req.height.to_string())
        .arg("--seed")
        .arg(req.seed.to_string());
    // FLUX.2 klein was measured with flash attention in the diffusion model only; for Qwen-Image 2.1
    // sd.cpp's default probes each part on the GPU and picks (it chose flash attention on RADV).
    if req.model == PictureModel::Flux2Klein {
        inv = inv.arg("--diffusion-fa");
    }
    // Direct convolutions in the VAE: sd.cpp's own pick is a short probe that falls either way on RADV, and the other way
    // decodes partly on the CPU (10–14 s a picture, not 1–2; docs/engines-and-packaging.md#patches-to-sdcpp).
    inv = inv.arg("--vae-conv-direct").arg("-v").arg("-o").arg(&req.output);
    if let Some(init) = &req.init {
        inv = inv.arg("-i").arg(init).arg("--strength").arg(format!("{}", req.strength));
        if let Some(mask) = &req.mask {
            inv = inv.arg("--mask").arg(mask);
        }
    }
    if let Some(r) = &req.reference {
        inv = inv.arg("-r").arg(r);
    }
    for r in &req.extra_references {
        inv = inv.arg("-r").arg(r);
    }
    if req.ref_image_pixels > 0 && (req.reference.is_some() || !req.extra_references.is_empty()) {
        inv = inv.arg("--ref-image-pixels").arg(req.ref_image_pixels.to_string());
    }
    if let Some(dir) = r.sd_cli.parent() {
        inv = inv.cwd(dir);
    }
    inv
}

fn re(cell: &'static OnceLock<Regex>, pat: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pat).unwrap())
}

/// Enlarge `input` 4× with an ESRGAN model (sd-cli's upscale mode; Hero face, docs/props-and-painting.md#hero-face).
pub fn upscale_command(r: &Resolved, model: &std::path::Path, input: &std::path::Path, output: &std::path::Path) -> Invocation {
    let mut inv =
        Invocation::new(&r.sd_cli).args(["-M", "upscale"]).arg("--upscale-model").arg(model).arg("-i").arg(input).arg("-o").arg(output);
    if let Some(dir) = r.sd_cli.parent() {
        inv = inv.cwd(dir);
    }
    inv
}

/// sd-cli's output as progress, line by line, for one run. sd-cli prints the same kind of bar for sampling steps and
/// for the tiles of a tiled VAE pass (`3/9 - 2.37it/s`), and loading bars whenever it streams weights in; read one
/// line at a time, each such bar would send the progress back to the start of sampling or to loading. This keeps
/// track of tile passes (announced by `processing N tiles`) and never lets the fraction go back.
#[derive(Debug, Default)]
pub struct ProgressParser {
    /// The tile pass under way: decoding (after sampling) or encoding (the references), and its number of tiles.
    tiles: Option<(bool, u32)>,
    decoding: bool,
    last: f32,
}

impl ProgressParser {
    pub fn feed(&mut self, line: &str) -> Option<Progress> {
        static KIND: OnceLock<Regex> = OnceLock::new();
        static TILES: OnceLock<Regex> = OnceLock::new();
        static BAR: OnceLock<Regex> = OnceLock::new();
        if let Some(c) = re(&KIND, r"VAE (encode|decode) tile size").captures(line) {
            self.decoding = &c[1] == "decode";
            return None;
        }
        if let Some(c) = re(&TILES, r"processing (\d+) tiles").captures(line) {
            self.tiles = c[1].parse().ok().map(|n| (self.decoding, n));
            return None;
        }
        let mut p = match (self.tiles, re(&BAR, r"\|\s*(\d+)/(\d+)\s*-\s*[\d.]+(?:s/it|it/s)").captures(line)) {
            (Some((decoding, n)), Some(c)) if c[2].parse::<u32>().ok() == Some(n) => {
                let k: u32 = c[1].parse().ok()?;
                if k >= n {
                    self.tiles = None;
                }
                let f = k as f32 / n.max(1) as f32;
                if decoding {
                    Progress::new(format!("Decoding, tile {k}/{n}"), Some(0.9 + 0.07 * f))
                } else {
                    Progress::new(format!("Reading the references, tile {k}/{n}"), Some(0.05 + 0.05 * f))
                }
            }
            _ => parse_progress(line)?,
        };
        if let Some(f) = p.fraction {
            self.last = self.last.max(f);
            p.fraction = Some(self.last);
        }
        Some(p)
    }
}

/// One line of sd-cli output as progress, or None (see [`ProgressParser`] for a whole run).
pub fn parse_progress(line: &str) -> Option<Progress> {
    static STEP: OnceLock<Regex> = OnceLock::new();
    static DECODE: OnceLock<Regex> = OnceLock::new();
    static DONE: OnceLock<Regex> = OnceLock::new();
    static LOAD: OnceLock<Regex> = OnceLock::new();
    // "  |=====>    | 7/10 - 13.38s/it"  or  "| 2/4 - 1.34it/s"
    if let Some(c) = re(&STEP, r"\|\s*(\d+)/(\d+)\s*-\s*([\d.]+)(s/it|it/s)").captures(line) {
        let (cur, total): (f32, f32) = (c[1].parse().ok()?, c[2].parse().ok()?);
        let rate: f32 = c[3].parse().ok()?;
        let secs_per_step = if &c[4] == "s/it" {
            rate
        } else if rate > 0.0 {
            1.0 / rate
        } else {
            0.0
        };
        // Sampling is ~80 % of a picture; loading and decoding share the rest.
        let f = if total > 0.0 { cur / total } else { 0.0 };
        return Some(Progress {
            phase: format!("Drawing, step {}/{}", cur as u32, total as u32),
            fraction: Some(0.1 + 0.8 * f),
            eta_secs: Some((total - cur).max(0.0) * secs_per_step),
        });
    }
    // Weight loading bar: "| 96/149 - 3.79GB/s"
    if re(&LOAD, r"\|\s*\d+/\d+\s*-\s*[\d.]+[KMG]B/s").is_match(line) {
        return Some(Progress::new("Loading the model", Some(0.05)));
    }
    if re(&DECODE, r"(?:decode_first_stage completed, taking|vae_decode completed in) [\d.]+").is_match(line) {
        return Some(Progress::new("Saving the picture", Some(0.97)));
    }
    if re(&DONE, r"(?:generate_image|DGL execution) completed in [\d.]+").is_match(line) {
        return Some(Progress::new("Done", Some(1.0)));
    }
    None
}

/// Notices when sd-cli comes up on the CPU only. GPU backends always load before the CPU one,
/// so a CPU line with no GPU line before it means the run would take many minutes: stop it.
#[derive(Debug, Default)]
pub struct BackendWatch {
    gpu: bool,
}

impl BackendWatch {
    /// True when this line shows a CPU-only start.
    pub fn feed(&mut self, line: &str) -> bool {
        static GPU: OnceLock<Regex> = OnceLock::new();
        static CPU: OnceLock<Regex> = OnceLock::new();
        if re(&GPU, r"ggml_vulkan: Found [1-9]|ggml_cuda_init: found [1-9]|load_backend: loaded (?:Vulkan|CUDA|ROCm) backend")
            .is_match(line)
        {
            self.gpu = true;
        }
        re(&CPU, r"load_backend: loaded CPU backend").is_match(line) && !self.gpu
    }
}

pub const NO_GPU_HELP: &str = "stable-diffusion.cpp could not reach the GPU and would run on the CPU, which takes many \
minutes per picture. Check that `vulkaninfo --summary` lists your card and that your Vulkan driver and ICD loader are installed \
(e.g. Mesa RADV / vulkan-radeon, mesa-vulkan-drivers, or the NVIDIA Vulkan driver + vulkan-icd-loader).";

#[cfg(test)]
mod tests {
    use super::*;

    fn req() -> PictureRequest {
        PictureRequest {
            prompt: "a knight".into(),
            negative_prompt: String::new(),
            width: 1000,
            height: 700,
            steps: 99,
            cfg_scale: 1.0,
            sampler: "bogus".into(),
            seed: 42,
            output: "/tmp/o.png".into(),
            ..Default::default()
        }
        .cleaned()
    }

    #[test]
    fn cleans_requests() {
        let r = req();
        assert_eq!((r.width, r.height, r.steps, r.sampler.as_str()), (992, 704, 50, "euler"));
        assert_eq!(clean_size(10), 256);
        assert_eq!(clean_size(5000), 1536);
    }

    #[test]
    fn builds_the_command() {
        let s = artlab_core::Settings { models_dir: "/m".into(), engines_dir: "/e".into(), ..Default::default() };
        let inv = picture_command(&Resolved::new(&s), &req());
        let line = inv.display();
        assert!(line.starts_with("/e/sd-e368242-t3/sd-cli --diffusion-model /m/flux2-klein/flux-2-klein-4b-Q8_0.gguf"));
        assert!(line.contains("-p 'a knight'"));
        assert!(line.contains("-W 992 -H 704 --seed 42 --diffusion-fa --vae-conv-direct -v -o /tmp/o.png"));
        assert!(!line.contains("--negative-prompt"));
        assert!(!line.contains(" -i ") && !line.contains(" -r "));
        let brush = PictureRequest {
            init: Some("/a/p.png".into()),
            mask: Some("/a/m.png".into()),
            strength: 0.9,
            reference: Some("/a/g.png".into()),
            ..req()
        };
        let line = picture_command(&Resolved::new(&s), &brush).display();
        assert!(line.ends_with("-o /tmp/o.png -i /a/p.png --strength 0.9 --mask /a/m.png -r /a/g.png"), "{line}");
    }

    #[test]
    fn builds_a_qwen_image_edit() {
        let s = artlab_core::Settings { models_dir: "/m".into(), engines_dir: "/e".into(), ..Default::default() };
        let q = QwenImageFiles {
            diffusion: "/q/d.safetensors".into(),
            vae: "/q/v.safetensors".into(),
            llm: "/q/l.gguf".into(),
            vision: "/q/mm.gguf".into(),
        };
        let edit = PictureRequest { reference: Some("/a/ref.png".into()), model: PictureModel::QwenImage21(q.clone()), ..req() };
        let line = picture_command(&Resolved::new(&s), &edit).display();
        assert!(
            line.contains("--diffusion-model /q/d.safetensors --vae /q/v.safetensors --llm /q/l.gguf --llm_vision /q/mm.gguf -p"),
            "{line}"
        );
        assert!(!line.contains("--diffusion-fa") && !line.contains("flux"), "{line}");
        assert!(line.ends_with("-o /tmp/o.png -r /a/ref.png"), "{line}");
        // Without a reference the vision projector isn't loaded.
        let plain = PictureRequest { model: PictureModel::QwenImage21(q), ..req() };
        assert!(!picture_command(&Resolved::new(&s), &plain).display().contains("--llm_vision"));
    }

    #[test]
    fn parses_real_lines() {
        // Recorded from an sd-cli Vulkan run.
        let p = parse_progress("  |=========================>                        | 2/4 -   1.34it/s\u{1b}[K").unwrap();
        assert_eq!(p.fraction, Some(0.5));
        assert!((p.eta_secs.unwrap() - 2.0 / 1.34).abs() < 1e-3);
        let p = parse_progress("  |============>          | 1/4 -   2.10s/it").unwrap();
        assert_eq!(p.eta_secs, Some(3.0 * 2.10));
        assert_eq!(parse_progress("  |#####          |  13/140 -  24.91MB/s").unwrap().phase, "Loading the model");
        assert_eq!(parse_progress("[I] generate_image completed in 6.98s --- image.cpp:1227").unwrap().fraction, Some(1.0));
        assert!(parse_progress("[I] running in Flux FLOW mode").is_none());
    }

    #[test]
    fn tile_passes_and_loading_dont_send_progress_back() {
        // The shape of an UltraTex run's log: tiled encodes of the references, weights streamed in, sampling,
        // more streaming, a tiled decode.
        let mut p = ProgressParser::default();
        let mut seen = vec![];
        let mut feed = |line: &str| {
            if let Some(x) = p.feed(line) {
                seen.push((x.phase, x.fraction.unwrap()));
            }
        };
        for _ in 0..3 {
            feed("[V] VAE encode tile size: 1024x1024 pixels (64x64 latent) --- vae.hpp:281");
            feed("[V] processing 9 tiles --- tiling.cpp:179");
            for k in 1..=9 {
                feed(&format!("  |=====>     | {k}/9 -   2.37it/s"));
            }
        }
        feed("  |#####          |  2/4 -  3.1GB/s");
        for k in 1..=25 {
            feed(&format!("  |=====>     | {k}/25 -  30.1s/it"));
            feed("  |#####          |  3/4 -  3.1GB/s");
        }
        feed("[V] VAE decode tile size: 1024x1024 pixels (64x64 latent) --- vae.hpp:349");
        feed("[V] processing 9 tiles --- tiling.cpp:179");
        for k in 1..=9 {
            feed(&format!("  |=====>     | {k}/9 -   2.37it/s"));
        }
        feed("[I] generate_image completed in 875.99s --- image.cpp:1332");
        assert!(seen.windows(2).all(|w| w[1].1 >= w[0].1), "progress went back: {seen:?}");
        assert!(seen.iter().filter(|(ph, _)| ph.starts_with("Drawing")).all(|(ph, _)| ph.ends_with("/25")));
        assert!(seen.iter().any(|(ph, f)| ph == "Decoding, tile 9/9" && (*f - 0.97).abs() < 1e-4));
        assert_eq!(seen.last().unwrap().1, 1.0);
    }

    #[test]
    fn notices_cpu_fallback() {
        let mut w = BackendWatch::default();
        assert!(!w.feed("ggml_vulkan: Found 1 Vulkan devices:"));
        assert!(!w.feed("load_backend: loaded CPU backend from x.so"));
        let mut w = BackendWatch::default();
        assert!(w.feed("load_backend: loaded CPU backend from x.so"));
    }
}
