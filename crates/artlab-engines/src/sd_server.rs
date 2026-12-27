//! stable-diffusion.cpp's `sd-server` for the Image studio (docs/image-studio.md#engine): one child
//! process with Qwen-Image 2.1 named on its command line, driven through its native async job API
//! (`/sdcpp/v1/img_gen`, `/sdcpp/v1/jobs/{id}`, `…/cancel`). The server keeps the text encoder and
//! VAE in RAM and the prompt's condition cached between jobs; sd.cpp frees the diffusion model's VRAM
//! after every job, so an idle server holds RAM, not the GPU.
//!
//! The command line, the request body and the job status are built and parsed by pure functions
//! (unit-tested without a GPU); [`SdServer`] is the thin process + HTTP part.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, Command};
use tokio_util::sync::CancellationToken;

use crate::Progress;
use crate::catalog::QwenImageFiles;
use crate::process::{Cancelled, Invocation};

/// What the server is started with.
#[derive(Debug, Clone, PartialEq)]
pub struct ServerConfig {
    pub sd_server: PathBuf,
    pub files: QwenImageFiles,
    /// The person's LoRA folder (`lora/` is not one of the names sd-server looks for by itself).
    pub lora_dir: Option<PathBuf>,
    /// TAEQI2.1 for sharp live previews (the final decode stays the full VAE).
    pub tae: Option<PathBuf>,
    pub port: u16,
}

/// The `sd-server` invocation. No `--offload-to-cpu`: sd.cpp's auto-fit places the weights (the
/// diffusion model in VRAM, the text encoder and VAE in RAM: docs/image-studio.md#engine).
pub fn server_command(c: &ServerConfig) -> Invocation {
    let mut inv = Invocation::new(&c.sd_server)
        .arg("--listen-ip")
        .arg("127.0.0.1")
        .arg("--listen-port")
        .arg(c.port.to_string())
        .arg("--diffusion-model")
        .arg(&c.files.diffusion)
        .arg("--vae")
        .arg(&c.files.vae)
        .arg("--llm")
        .arg(&c.files.llm)
        .arg("--llm_vision")
        .arg(&c.files.vision);
    if let Some(dir) = &c.lora_dir {
        inv = inv.arg("--lora-model-dir").arg(dir);
    }
    if let Some(tae) = &c.tae {
        inv = inv.arg("--taesd").arg(tae).arg("--taesd-preview-only");
    }
    // As in `sd::picture_command`.
    inv.arg("--vae-conv-direct").arg("-v")
}

/// One LoRA by its path relative to the LoRA folder (the server's `lora[].path`).
#[derive(Debug, Clone, PartialEq)]
pub struct Lora {
    pub path: String,
    pub multiplier: f32,
}

/// One picture job: text to picture, an edit (references), an inpaint (init + mask) or any mix.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ImageRequest {
    pub prompt: String,
    pub negative_prompt: String,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg_scale: f32,
    pub sampler: String,
    pub seed: u64,
    /// Pictures in one run, with seeds in a row.
    pub batch: u32,
    /// Start from this picture (img2img); with `mask` only its white area is redrawn.
    pub init: Option<PathBuf>,
    pub mask: Option<PathBuf>,
    /// How much of `init` may change (0..1).
    pub strength: f32,
    /// Pictures the model reads, in order ("picture 1", "picture 2", …): up to 10 for Qwen-Image 2.1.
    pub references: Vec<PathBuf>,
    /// Each reference goes into the VAE at about this many pixels, e.g. 262144 (512²: Compose, docs/image-studio.md#engine); 0: the
    /// picture's own size ([`crate::catalog::SD_REFERENCE_PIXELS_PATCH`]).
    pub ref_image_pixels: u32,
    pub loras: Vec<Lora>,
    /// Decode in tiles (needed above ~1.4 megapixels on 16 GB: the 1024² decode alone takes 8.5 GB).
    pub vae_tiling: bool,
    /// Live previews while sampling: sd.cpp's free latent projection (64 px), or TAEQI2.1's (the picture's size)
    /// when the server was started with it.
    pub preview: Preview,
    /// A fixed noise schedule (its length sets the steps): Qwen-Image 2.1 Turbo's ([`TURBO_SIGMAS`]).
    pub custom_sigmas: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Preview {
    #[default]
    None,
    /// The latent projection: free, 64 px, rough colours.
    Proj,
    /// TAEQI2.1: sharp, at the picture's size.
    Tae,
}

/// sd.cpp's `qwen-image-2.1-turbo` sigma preset (8 steps), from its Qwen-Image 2.1 guide.
pub const TURBO_SIGMAS: [f32; 9] = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0];

/// Qwen-Image 2.1 holds up to ten reference pictures (its model card).
pub const MAX_REFERENCES: usize = 10;

/// The pixel count above which the VAE decodes in tiles.
pub const TILE_ABOVE: u64 = 1536 * 1024;

fn picture_b64(p: &Path) -> Result<String> {
    Ok(B64.encode(std::fs::read(p).with_context(|| format!("reading {}", p.display()))?))
}

/// The `POST /sdcpp/v1/img_gen` body. Reads the pictures it names.
pub fn request_body(r: &ImageRequest) -> Result<Value> {
    if r.references.len() > MAX_REFERENCES {
        bail!("Qwen-Image 2.1 reads at most {MAX_REFERENCES} pictures at once ({} given).", r.references.len());
    }
    let refs = r.references.iter().map(|p| picture_b64(p)).collect::<Result<Vec<_>>>()?;
    let mut body = json!({
        "prompt": r.prompt,
        "negative_prompt": r.negative_prompt,
        "width": r.width,
        "height": r.height,
        "seed": r.seed,
        "batch_count": r.batch.max(1),
        "strength": r.strength,
        "ref_images": refs,
        "ref_image_pixels": r.ref_image_pixels,
        "sample_params": {
            "sample_method": if r.sampler.is_empty() { "euler" } else { r.sampler.as_str() },
            "sample_steps": if r.custom_sigmas.is_empty() { r.steps.max(1) } else { (r.custom_sigmas.len() as u32).saturating_sub(1).max(1) },
            "guidance": { "txt_cfg": r.cfg_scale },
            "custom_sigmas": r.custom_sigmas,
        },
        "lora": r.loras.iter().map(|l| json!({ "path": l.path, "multiplier": l.multiplier })).collect::<Vec<_>>(),
        "vae_tiling_params": { "enabled": r.vae_tiling },
        "preview": match r.preview { Preview::None => "none", Preview::Proj => "proj", Preview::Tae => "tae" },
        "preview_interval": 1,
        "output_format": "png",
        "embed_image_metadata": false,
    });
    if let Some(init) = &r.init {
        body["init_image"] = picture_b64(init)?.into();
    }
    if let Some(mask) = &r.mask {
        body["mask_image"] = picture_b64(mask)?.into();
    }
    Ok(body)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobState {
    Queued,
    Generating,
    Completed,
    Failed,
    Cancelled,
}

/// A job as the server reports it.
#[derive(Debug, Clone, PartialEq)]
pub struct JobStatus {
    pub state: JobState,
    pub progress: Progress,
    /// The latest live preview (PNG bytes), with its step.
    pub preview: Option<(u32, Vec<u8>)>,
    /// The finished pictures (PNG bytes), in batch order.
    pub images: Vec<Vec<u8>>,
    pub error: Option<String>,
    /// Seconds from start to finish, once finished.
    pub seconds: Option<f32>,
}

fn stage_words(stage: &str, detail: &str) -> &'static str {
    match (stage, detail) {
        ("queued" | "waiting", _) => "Waiting",
        ("preparing", _) => "Getting ready",
        ("conditioning", "image_condition") => "Reading the pictures",
        ("conditioning", _) => "Reading the words",
        ("sampling", _) => "Drawing",
        ("vae_encode", _) => "Reading the picture",
        ("vae_decode", _) => "Finishing",
        ("upscaling", _) => "Enlarging",
        ("encoding", _) => "Saving",
        _ => "Working",
    }
}

/// Parse `GET /sdcpp/v1/jobs/{id}`. The fraction is the current sampling pass (the server reports no
/// overall fraction; one picture per pass with batches, so the caller weights passes if it wants).
pub fn parse_job(v: &Value) -> Result<JobStatus> {
    let state = match v["status"].as_str().unwrap_or_default() {
        "queued" => JobState::Queued,
        "generating" => JobState::Generating,
        "completed" => JobState::Completed,
        "failed" => JobState::Failed,
        "cancelled" => JobState::Cancelled,
        other => bail!("sd-server reported an unknown job status {other:?}"),
    };
    let p = &v["progress"];
    let stage = p["stage"].as_str().unwrap_or("");
    let detail = p["detail"].as_str().unwrap_or("");
    let fraction = match (p["completed"].as_f64(), p["total"].as_f64(), p["unit"].as_str()) {
        (Some(c), Some(t), Some("steps")) if t > 0.0 => Some((c / t) as f32),
        _ => None,
    };
    let mut phase = stage_words(stage, detail).to_string();
    let pass = p["pass"].as_u64().unwrap_or(0);
    let batch = v["batch_count"].as_u64().unwrap_or(1);
    if stage == "sampling" && pass > 1 && batch > 1 {
        phase = format!("{phase} {pass} of {batch}");
    }
    let mut progress = Progress::new(phase, fraction);
    if let (Some(f), Some(ms)) = (fraction, p["stage_elapsed_ms"].as_f64())
        && f > 0.05
    {
        progress.eta_secs = Some((ms / 1000.0 * (1.0 / f as f64 - 1.0)) as f32);
    }
    let decode = |s: &Value| s.as_str().and_then(|b| B64.decode(b).ok());
    let preview =
        v["preview"]["b64_json"].as_str().and_then(|_| Some((v["preview"]["step"].as_u64()? as u32, decode(&v["preview"]["b64_json"])?)));
    let images = v["result"]["images"].as_array().map(|a| a.iter().filter_map(|i| decode(&i["b64_json"])).collect()).unwrap_or_default();
    let error = v["error"]["message"].as_str().map(String::from);
    let seconds = match (v["started"].as_f64(), v["completed"].as_f64()) {
        (Some(s), Some(c)) => Some(((c - s) / 1000.0) as f32),
        _ => None,
    };
    Ok(JobStatus { state, progress, preview, images, error, seconds })
}

/// How long a cancelled job may take to stop at its next step before the server is killed.
pub const CANCEL_GRACE: Duration = Duration::from_secs(8);

/// A free local port for the server.
pub fn free_port() -> Result<u16> {
    Ok(std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

/// A running `sd-server`. Dropping it kills the process.
pub struct SdServer {
    pub config: ServerConfig,
    child: Child,
    http: reqwest::Client,
    base: String,
}

async fn copy_to_log(mut src: impl tokio::io::AsyncRead + Unpin, log: PathBuf) {
    let mut f = tokio::fs::OpenOptions::new().create(true).append(true).open(&log).await.ok();
    let mut buf = vec![0u8; 16 * 1024];
    while let Ok(n) = src.read(&mut buf).await {
        if n == 0 {
            break;
        }
        // Keep draining the pipe even if writing to the log fails so the server never dies from SIGPIPE.
        if let Some(file) = f.as_mut()
            && file.write_all(&buf[..n]).await.is_err()
        {
            f = None;
        }
    }
}

impl SdServer {
    /// Start the server and wait until it answers (it loads the weights lazily, on the first job, so
    /// this takes about a second). Its output is appended to `log`.
    pub async fn start(config: ServerConfig, log: &Path, cancel: &CancellationToken) -> Result<Self> {
        if cancel.is_cancelled() {
            return Err(Cancelled.into());
        }
        if let Some(dir) = log.parent() {
            tokio::fs::create_dir_all(dir).await.ok();
        }
        let inv = server_command(&config);
        tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log)
            .await?
            .write_all(format!("$ {}\n", inv.display()).as_bytes())
            .await?;
        let mut cmd = Command::new(&inv.program);
        cmd.args(&inv.args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
        // The server holds ~6 GB of RAM: it goes with artlab also when artlab ends without dropping it
        // (an error on the way out, a kill). Linux sends the signal when the spawning thread ends; that is a
        // worker of the runner's runtime, which lives as long as artlab does.
        #[cfg(target_os = "linux")]
        // SAFETY: prctl is async-signal-safe and touches nothing of the parent's.
        unsafe {
            cmd.pre_exec(|| {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let mut child = cmd.spawn().with_context(|| format!("starting {}", inv.program.display()))?;
        tokio::spawn(copy_to_log(child.stdout.take().unwrap(), log.to_path_buf()));
        tokio::spawn(copy_to_log(child.stderr.take().unwrap(), log.to_path_buf()));
        let http =
            reqwest::Client::builder().no_proxy().connect_timeout(Duration::from_secs(10)).timeout(Duration::from_secs(120)).build()?;
        let mut server = Self { base: format!("http://127.0.0.1:{}", config.port), config, child, http };
        for _ in 0..600 {
            if cancel.is_cancelled() {
                server.child.kill().await.ok();
                return Err(Cancelled.into());
            }
            if let Some(code) = server.child.try_wait()? {
                bail!("sd-server stopped while starting (exit {:?}); see {}", code.code(), log.display());
            }
            let status = tokio::select! {
                _ = cancel.cancelled() => {
                    server.child.kill().await.ok();
                    return Err(Cancelled.into());
                }
                r = server.get("/sdcpp/v1/models/status") => r,
            };
            if let Ok(v) = status
                // "ready" was the word before sd.cpp's rewrite.
                && matches!(v["state"].as_str(), Some("configured" | "ready"))
            {
                return Ok(server);
            }
            tokio::select! {
                _ = cancel.cancelled() => {
                    server.child.kill().await.ok();
                    return Err(Cancelled.into());
                }
                _ = tokio::time::sleep(Duration::from_millis(100)) => {}
            }
        }
        bail!("sd-server didn't answer within a minute; see {}", log.display())
    }

    /// Whether the process is still running.
    pub fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    async fn get(&self, path: &str) -> Result<Value> {
        let r = self.http.get(format!("{}{path}", self.base)).send().await?;
        let status = r.status();
        let bytes = r.bytes().await?;
        if !status.is_success() {
            bail!("sd-server {path}: {status} {}", String::from_utf8_lossy(&bytes));
        }
        Ok(serde_json::from_slice(&bytes)?)
    }

    async fn post(&self, path: &str, body: &Value) -> Result<Value> {
        let r = self
            .http
            .post(format!("{}{path}", self.base))
            .header("Content-Type", "application/json")
            .body(serde_json::to_vec(body)?)
            .send()
            .await?;
        let status = r.status();
        let bytes = r.bytes().await?;
        if !status.is_success() {
            let msg = serde_json::from_slice::<Value>(&bytes).ok().and_then(|v| v["error"].as_str().map(String::from));
            bail!("sd-server refused the job ({status}): {}", msg.unwrap_or_else(|| String::from_utf8_lossy(&bytes).into_owned()));
        }
        Ok(serde_json::from_slice(&bytes)?)
    }

    /// Run one job to its end: progress and previews go to `on`, `cancel` stops it (the server stops at
    /// its next checkpoint, within a step). Returns the finished job.
    pub async fn generate(&mut self, req: &ImageRequest, cancel: &CancellationToken, mut on: impl FnMut(&JobStatus)) -> Result<JobStatus> {
        let body = request_body(req)?;
        let resp = tokio::select! {
            _ = cancel.cancelled() => return Err(Cancelled.into()),
            r = self.post("/sdcpp/v1/img_gen", &body) => r?,
        };
        let id = resp["id"].as_str().context("sd-server gave no job id")?.to_string();
        drop(body);
        let mut cancelling: Option<std::time::Instant> = None;
        loop {
            if cancel.is_cancelled() && cancelling.is_none() {
                cancelling = Some(std::time::Instant::now());
                self.post(&format!("/sdcpp/v1/jobs/{id}/cancel"), &json!({})).await.ok();
            }
            // The server stops at the end of a step (56 s with a 49 s step, docs/image-studio.md#engine): past the grace the
            // process is killed instead, and the next job starts a new one (under a second).
            if cancelling.is_some_and(|t| t.elapsed() > CANCEL_GRACE) {
                self.child.kill().await.ok();
                return Err(Cancelled.into());
            }
            if !self.alive() {
                bail!("sd-server stopped during the job");
            }
            let job_url = format!("/sdcpp/v1/jobs/{id}");
            let mut v = tokio::select! {
                _ = cancel.cancelled(), if cancelling.is_none() => continue,
                r = self.get(&job_url) => r?,
            };
            v["batch_count"] = req.batch.max(1).into();
            let job = parse_job(&v)?;
            on(&job);
            match job.state {
                JobState::Completed => return Ok(job),
                JobState::Cancelled => return Err(Cancelled.into()),
                JobState::Failed => bail!("Qwen-Image 2.1 failed: {}", job.error.unwrap_or_else(|| "no reason given".into())),
                JobState::Queued | JobState::Generating => {}
            }
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_millis(500)) => {}
                _ = cancel.cancelled(), if cancelling.is_none() => {}
            }
        }
    }

    /// Stop the server (frees its RAM and anything it holds on the GPU).
    pub async fn stop(mut self) {
        self.child.kill().await.ok();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files() -> QwenImageFiles {
        QwenImageFiles {
            diffusion: "/m/d.safetensors".into(),
            vae: "/m/v.safetensors".into(),
            llm: "/m/l.gguf".into(),
            vision: "/m/mm.gguf".into(),
        }
    }

    #[test]
    fn command_names_every_file_and_the_port() {
        let c = ServerConfig {
            sd_server: "/e/sd-server".into(),
            files: files(),
            lora_dir: Some("/m/lora".into()),
            tae: Some("/m/taeqi2_1.safetensors".into()),
            port: 4321,
        };
        let s = server_command(&c).display();
        assert!(s.contains("--taesd /m/taeqi2_1.safetensors --taesd-preview-only"), "{s}");
        for want in [
            "--listen-port 4321",
            "--diffusion-model /m/d.safetensors",
            "--vae /m/v.safetensors",
            "--llm /m/l.gguf",
            "--llm_vision /m/mm.gguf",
            "--lora-model-dir /m/lora",
            "127.0.0.1",
        ] {
            assert!(s.contains(want), "{want} missing in {s}");
        }
        assert!(!s.contains("offload"));
    }

    #[test]
    fn body_carries_pictures_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b, m) = (dir.path().join("a.png"), dir.path().join("b.png"), dir.path().join("m.png"));
        std::fs::write(&a, b"AAA").unwrap();
        std::fs::write(&b, b"BBB").unwrap();
        std::fs::write(&m, b"MMM").unwrap();
        let r = ImageRequest {
            prompt: "p".into(),
            width: 1024,
            height: 768,
            steps: 20,
            cfg_scale: 4.0,
            seed: 7,
            references: vec![a.clone(), b],
            init: Some(a),
            mask: Some(m),
            strength: 0.9,
            loras: vec![Lora { path: "x.safetensors".into(), multiplier: 0.8 }],
            ..Default::default()
        };
        let v = request_body(&r).unwrap();
        assert_eq!(v["ref_images"][0], B64.encode("AAA"));
        assert_eq!(v["ref_images"][1], B64.encode("BBB"));
        assert_eq!(v["mask_image"], B64.encode("MMM"));
        assert_eq!(v["batch_count"], 1);
        assert_eq!(v["sample_params"]["sample_method"], "euler");
        assert_eq!(v["lora"][0]["path"], "x.safetensors");
        assert_eq!(v["preview"], "none");
        assert_eq!(v["sample_params"]["sample_steps"], 20);
        assert_eq!(v["sample_params"]["custom_sigmas"].as_array().unwrap().len(), 0);
        let turbo = ImageRequest { steps: 20, custom_sigmas: TURBO_SIGMAS.to_vec(), preview: Preview::Tae, ..Default::default() };
        let v = request_body(&turbo).unwrap();
        assert_eq!(v["sample_params"]["sample_steps"], 8);
        assert_eq!(v["sample_params"]["custom_sigmas"].as_array().unwrap().len(), 9);
        assert_eq!(v["preview"], "tae");
        let too_many = ImageRequest { references: vec![dir.path().join("a.png"); 11], ..Default::default() };
        assert!(request_body(&too_many).is_err());
    }

    #[test]
    fn parses_progress_previews_and_results() {
        let v = json!({"status": "generating", "progress": {"stage": "sampling", "detail": "", "pass": 1, "completed": 5, "total": 20,
            "unit": "steps", "stage_elapsed_ms": 25000}, "preview": {"step": 5, "b64_json": B64.encode("PNG")}});
        let j = parse_job(&v).unwrap();
        assert_eq!(j.state, JobState::Generating);
        assert_eq!(j.progress.phase, "Drawing");
        assert_eq!(j.progress.fraction, Some(0.25));
        assert_eq!(j.progress.eta_secs, Some(75.0));
        assert_eq!(j.preview, Some((5, b"PNG".to_vec())));
        let done = json!({"status": "completed", "started": 1000, "completed": 106000, "progress": {"stage": "encoding", "detail": "image"},
            "result": {"images": [{"index": 0, "b64_json": B64.encode("ONE")}, {"index": 1, "b64_json": B64.encode("TWO")}]}});
        let j = parse_job(&done).unwrap();
        assert_eq!(j.images, vec![b"ONE".to_vec(), b"TWO".to_vec()]);
        assert_eq!(j.seconds, Some(105.0));
        let failed = json!({"status": "failed", "progress": {}, "error": {"code": "generation_failed", "message": "out of memory"}});
        assert_eq!(parse_job(&failed).unwrap().error.as_deref(), Some("out of memory"));
        assert!(parse_job(&json!({"status": "nope"})).is_err());
    }
}
