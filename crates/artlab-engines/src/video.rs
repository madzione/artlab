//! MiniMax H3 through stable-diffusion.cpp for the Video studio (docs/video-studio.md): video with stereo sound from
//! words, a start and/or end picture (FL2VA), or references (Ref2VA: pictures, clips, sound). One `sd-cli` run per
//! try, the person's system build (`stable-diffusion.cpp-vulkan-git`, which knows MiniMax-H3); Extend runs a DGL
//! script of artlab's (the continuation of sd.cpp's template). FFmpeg, also the system's, turns sd.cpp's AVI
//! (uncompressed frames + PCM) into the MP4 kept in the Library, and decodes clips for the player.
//!
//! Command lines are built by pure functions (unit-tested without a GPU); running them is [`run`] and [`ffmpeg`].

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use tokio_util::sync::CancellationToken;

use crate::Progress;
use crate::process::{self, Control, Invocation};
use crate::sd::{BackendWatch, ProgressParser};

/// H3 plays at 24 frames a second, always.
pub const FPS: u32 = 24;
/// The shortest and longest clip H3 was made for (its card: 4–15 s).
pub const MIN_SECONDS: f32 = 4.0;
pub const MAX_SECONDS: f32 = 15.0;
/// At most this many reference pictures, clips and sound clips (the card), and 12 files in all.
pub const MAX_REF_PICTURES: usize = 9;
pub const MAX_REF_VIDEOS: usize = 3;
pub const MAX_REF_SOUNDS: usize = 3;
pub const MAX_REF_FILES: usize = 12;
/// Fast's steps: HyperFlow H3 Flash on its own 6-step schedule (docs/video-studio.md#fast-is-hyperflow-h3-flash).
pub const FAST_STEPS: u32 = 6;
/// The Turbo LoRA's video shift (sd.cpp maps the sound to its shift 3 by itself): Fast in Finish › Upscale by a
/// factor, which stays on full H3 with the Turbo LoRA, and Regenerate-2K, which holds it merged.
pub const FAST_SHIFT: f32 = 6.0;
/// Full quality without the Turbo LoRA (MiniMax's servers default to a 50-point schedule; 30 keeps most of it).
pub const FULL_STEPS: u32 = 30;

/// Frames for `seconds`: H3's VAE takes `17k + 5` frames; the nearest such count within 4–15 s.
pub fn frames_for(seconds: f32) -> u32 {
    let k = |s: f32| ((s * FPS as f32 - 5.0) / 17.0).round().max(1.0) as u32;
    let (lo, hi) = (k(MIN_SECONDS), k(MAX_SECONDS));
    5 + 17 * k(seconds).clamp(lo, hi)
}

/// Seconds of `frames` frames.
pub fn seconds_of(frames: u32) -> f32 {
    frames as f32 / FPS as f32
}

/// A size sd.cpp accepts: both sides multiples of 32 (it rounds up itself; artlab rounds to the nearest).
pub fn clean_size(v: u32) -> u32 {
    ((v + 16) / 32 * 32).clamp(256, MAX_SIDE)
}

/// The longest side artlab asks sd.cpp for: 2560 (Upscale to 1440p, docs/video-studio.md#redrawing-in-1080p-and-1440p; sd.cpp tiles a run
/// that doesn't fit the card).
pub const MAX_SIDE: u32 = 2560;

/// `width`×`height` made `scale` times larger, as sd.cpp takes it (multiples of 32), keeping the shape: when the long
/// side would pass [`MAX_SIDE`] the factor shrinks for both sides (clamping each side on its own squashed a 768p take,
/// 2× to 2048×1536; docs/video-studio.md#redrawing-in-1080p-and-1440p).
pub fn scaled_size(width: u32, height: u32, scale: f32) -> (u32, u32) {
    let long = width.max(height).max(1) as f32;
    let s = scale.min(MAX_SIDE as f32 / long);
    (clean_size((width as f32 * s) as u32), clean_size((height as f32 * s) as u32))
}

/// About how long a run takes on the RX 9070 (Vulkan, artlab's sd.cpp master-1280, Q4_K_M;
/// docs/video-studio.md#fast-is-hyperflow-h3-flash): 18.5 s a
/// step at 864×480 × 125 frames, 14.5 s with HyperFlow H3 Flash (`flash`), growing with the latent tokens to the power
/// 1.5 (attention); about 10 s to load and encode the words; the video VAE's decode grows with the tokens (26 s at that
/// size). `upscale` adds the second pass at its size (4 steps). Only a start: runs on record count first (docs/studio-ui.md#run-times).
pub fn estimate_seconds(width: u32, height: u32, frames: u32, steps: u32, flash: bool, upscale: Option<(u32, u32)>) -> f64 {
    let tokens = |w: u32, h: u32| tokens(w, h, frames);
    let base = (864.0 / 16.0) * (480.0 / 16.0) * 32.0;
    let step = if flash { 14.5 } else { 18.5 };
    let per_step = |w: u32, h: u32| step * (tokens(w, h) / base).powf(1.5);
    let decode = |w: u32, h: u32| 26.0 * tokens(w, h) / base;
    let mut secs = 10.0 + steps as f64 * per_step(width, height) + decode(width, height);
    if let Some((w, h)) = upscale {
        secs += 30.0 + 4.0 * per_step(w, h) + decode(w, h);
    }
    secs
}

/// The size measure `estimate_seconds` was fitted with (16×16 pixels and 4 frames to a unit). Not H3's sequence:
/// that is `h3_rows`, about 3.4 times smaller.
pub fn tokens(width: u32, height: u32, frames: u32) -> f64 {
    (width as f64 / 16.0) * (height as f64 / 16.0) * ((frames as f64 - 1.0) / 4.0 + 1.0)
}

/// Upscale to 1080p/1440p (Open-H3-Regenerate-2K, docs/video-studio.md#redrawing-in-1080p-and-1440p): NVIDIA's 2-step grid from σ 0.7,
/// which keeps the take's details (the default).
pub const REGEN_KEEP: [f64; 3] = [0.7, 0.494118, 0.0];
/// The model card's 3 steps from σ 0.909375: sharper texture, but the details are drawn anew.
pub const REGEN_REDRAW: [f64; 4] = [0.909375, 0.857143, 0.666667, 0.0];
/// The smallest short side Upscale to 1080p/1440p starts from (the LoRA is trained on 768p drafts).
pub const REGEN_FROM: u32 = 704;

/// About how long Upscale takes on the RX 9070 (docs/video-studio.md#redrawing-in-1080p-and-1440p, the lighthouse, 90 frames): encoding
/// the clip again (169 s at 1376×768, growing with its pixels), `steps` sampling steps at the target (1222 s at 2560×1440 = 97.5k rows
/// of H3's sequence, 423 s at 1920×1088; rows^1.86), decoding at the target (316 s at 2560×1440), and a minute to load.
pub fn upscale_estimate_seconds(width: u32, height: u32, target_w: u32, target_h: u32, frames: u32, steps: u32) -> f64 {
    let px = |w: u32, h: u32| w as f64 * h as f64 * frames as f64;
    let encode = 169.0 * px(width, height) / (1376.0 * 768.0 * 90.0);
    let rows = h3_rows(target_w, target_h, frames, 0);
    let step = 1222.0 * (rows / 97_500.0).powf(1.86);
    let decode = 316.0 * px(target_w, target_h) / (2560.0 * 1440.0 * 90.0);
    60.0 + encode + steps as f64 * step + decode
}

/// Quick upscale (RelayVSR ×2, docs/video-studio.md#quick-upscale): a keyframe every this many frames, and the last one.
pub const QUICK_STRIDE: u32 = 15;
/// The largest frame Quick takes (H3's own 768p at 21:9 is 1792×768); ×2 of it is the most the card has done.
pub const QUICK_MOST_PIXELS: u32 = 1_400_000;

/// How Quick reads a clip: the stretches between keyframes as (first frame, frame count), neighbours sharing their
/// keyframe, and how many keyframes to sample together at this size (what fits the card without spilling).
pub fn quick_stretches(width: u32, height: u32, frames: u32) -> (Vec<(u32, u32)>, u32) {
    let last = frames.max(2) - 1;
    let cuts = (0..last.div_ceil(QUICK_STRIDE)).map(|k| (k * QUICK_STRIDE, QUICK_STRIDE.min(last - k * QUICK_STRIDE) + 1)).collect();
    let group = match width * height {
        0..=500_000 => 8,
        500_001..=1_100_000 => 4,
        _ => 2,
    };
    (cuts, group)
}

/// The size Quick makes: ×2 for clips under 768p, else scaled down from ×2 to `to` (1080 or 1440) on the short side.
pub fn quick_size(width: u32, height: u32, to: Option<u32>) -> (u32, u32) {
    let short = width.min(height).max(1);
    scaled_size(width, height, to.map_or(2.0, |t| (t as f32 / short as f32).min(2.0)))
}

/// About how long Quick takes on the RX 9070 (docs/video-studio.md#quick-upscale): 141 s for 90 frames at 1376×768, 59 s for 124 at
/// 864×480.
pub fn quick_estimate_seconds(width: u32, height: u32, frames: u32) -> f64 {
    8.0 + 1.3 * (width as f64 * height as f64 / 1e6) * frames as f64
}

/// How to cut a `frames`-long clip of `width`×`height` so each part loads in sd.cpp's DGL (`video::load` stops at
/// 256 MiB of decoded RGB a file): (first frame, frame count) for each part, near-equal parts.
pub fn clip_parts(width: u32, height: u32, frames: u32) -> Vec<(u32, u32)> {
    let frame = width as u64 * height as u64 * 3;
    let most = ((256u64 << 20) / frame.max(1)).saturating_sub(1).max(1) as u32;
    let n = frames.max(1).div_ceil(most);
    let each = frames.div_ceil(n);
    (0..n).map(|i| (i * each, each.min(frames - i * each))).filter(|&(_, c)| c > 0).collect()
}

/// The size Extend draws a clip's new part at: the clip's own between 480 and 768 (H3's range), else the nearer end of
/// it in the clip's shape (a phone's 1080p or an upscaled clip would take hours). The join scales it to the clip.
pub fn extend_size(width: u32, height: u32) -> (u32, u32) {
    match width.min(height) {
        0 => size_for("16:9", 480),
        480..=768 => (clean_size(width), clean_size(height)),
        short => size_for(&format!("{width}:{height}"), short.clamp(480, 768)),
    }
}

/// The size a reference clip has to shrink to for sd.cpp to read it (at most 256 MiB of decoded RGB a file), or None
/// when it fits as it is.
pub fn ref_clip_size(width: u32, height: u32, frames: u32) -> Option<(u32, u32)> {
    let most = (250u64 << 20) as f64 / (3.0 * frames.max(1) as f64);
    let px = width as f64 * height as f64;
    if px <= most {
        return None;
    }
    let k = (most / px).sqrt();
    let even = |v: u32| (((v as f64 * k / 2.0) as u32) * 2).max(2);
    Some((even(width), even(height)))
}

/// The longest clip Edit takes, in frames: H3's longest (15 s).
pub const MAX_EDIT_FRAMES: u32 = 362;

/// Whether a `width`×`height` clip of `frames` can be edited with `pictures` beside it, in plain words when not.
pub fn editable(width: u32, height: u32, frames: u32, pictures: u32) -> Result<()> {
    if frames > MAX_EDIT_FRAMES {
        bail!("Edit takes clips up to 15 seconds; this one is {:.1} s. Trim it in Finish first.", seconds_of(frames));
    }
    if frames < FPS {
        bail!("Edit needs at least a second of video.");
    }
    if edit_rows(edit_size_at(width, height, 480).drawn, frames, pictures) > MAX_EDIT_ROWS {
        bail!("This clip is too long to edit at its shape. Trim it in Finish first.");
    }
    Ok(())
}

/// The longest sequence an edit has run with (864×480 × 362 frames; docs/video-studio.md#edit). sd.cpp takes it in tiles of the
/// sequence there, GPU jobs not far under amdgpu's 2 s, so nothing longer is tried.
const MAX_EDIT_ROWS: f64 = 97_000.0;

/// Up to here a step runs in one piece (1376×768 × 124 frames does); above, in tiles, 2.7 times as slow.
const WHOLE_ROWS: f64 = 84_500.0;

fn edit_rows(size: (u32, u32), frames: u32, pictures: u32) -> f64 {
    most_rows(size.0, size.1, edit_frames(frames), Conditions { pictures, videos: 1, sounds: 0 })
}

/// The frames H3 makes to edit a clip of `frames`: the next 17k + 5, and at least 56 (its references are 2 s or longer).
pub fn edit_frames(frames: u32) -> u32 {
    (5 + 17 * frames.saturating_sub(5).div_ceil(17)).clamp(56, MAX_EDIT_FRAMES)
}

/// Edit's sizes: what H3 draws at, and what is kept of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditSize {
    /// Multiples of 32, as sd.cpp takes them.
    pub drawn: (u32, u32),
    /// The clip's own shape again: its own size, or the shape at the short side drawn.
    pub kept: (u32, u32),
}

/// The size Edit draws a `width`×`height` clip of `frames` at: its own, at most `short` and between 480 and 768 (H3's
/// range) on the short side; 480 when the clip is too long for a step in one piece (768p: about 5 s).
pub fn edit_size(width: u32, height: u32, frames: u32, pictures: u32, short: u32) -> EditSize {
    let size = edit_size_at(width, height, short);
    if short > 480 && edit_rows(size.drawn, frames, pictures) > WHOLE_ROWS { edit_size_at(width, height, 480) } else { size }
}

fn edit_size_at(width: u32, height: u32, short: u32) -> EditSize {
    let own = width.min(height).max(1);
    let s = own.min(short).clamp(480, 768);
    if s == own {
        return EditSize { drawn: (clean_size(width), clean_size(height)), kept: (width, height) };
    }
    let k = s as f32 / own as f32;
    let even = |v: u32| ((v as f32 * k / 2.0).round() as u32) * 2;
    EditSize { drawn: size_for(&format!("{width}:{height}"), s), kept: (even(width), even(height)) }
}

/// About how long an edit takes on the RX 9070, fitted to the runs in docs/video-studio.md#edit: a step grows between linearly and
/// with the square of the rows (the clip is in the sequence twice), the Turbo LoRA costs a fifth more a step.
pub fn edit_estimate_seconds(width: u32, height: u32, frames: u32, pictures: u32, steps: u32, fast: bool) -> f64 {
    let rows = (h3_rows(width, height, frames, pictures) + h3_rows(width, height, frames, 0)) / 22_470.0;
    let tiled = if edit_rows((width, height), frames, pictures) > WHOLE_ROWS { 2.7 } else { 1.0 };
    let step = (7.9 * rows + 23.1 * rows * rows) * if fast { 1.2 } else { 1.0 } * tiled;
    let megapixels = width as f64 * height as f64 * frames as f64 / 1e6;
    20.0 + 2.4 * megapixels + steps as f64 * step
}

/// What goes into H3's sequence beside the new video, its sound and the words.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Conditions {
    /// Keyframes or reference pictures.
    pub pictures: u32,
    /// Reference clips.
    pub videos: u32,
    /// Reference sound clips.
    pub sounds: u32,
}

impl Steer {
    pub fn conditions(&self) -> Conditions {
        match self {
            Steer::Words => Conditions::default(),
            Steer::Keyframes { start, end } => Conditions { pictures: start.is_some() as u32 + end.is_some() as u32, ..Default::default() },
            Steer::References { pictures, videos, sounds } => {
                Conditions { pictures: pictures.len() as u32, videos: videos.len() as u32, sounds: sounds.len() as u32 }
            }
            Steer::Edit { pictures, .. } => Conditions { pictures: pictures.len() as u32, videos: 1, sounds: 0 },
        }
    }
}

/// H3's latent frames and sound rows for `frames` (sd.cpp r1254): the frames rounded up to 17k + 5, five latent
/// frames to 17 (two for the first five); 40 sound latents a second.
fn h3_latents(frames: u32) -> (f64, f64) {
    let mut f = frames.max(5);
    while f % 17 != 5 {
        f += 1;
    }
    let latent = if f <= 5 { 2 } else { (f - 5) / 17 * 5 + 2 };
    (latent as f64, (f as f64 * 40.0 / FPS as f64).round())
}

/// Rows of H3's joint sequence without the words (sd.cpp r1254, `build_layout`): 32×32 pixels of a latent frame to a
/// row, the sound twice, and per picture one latent frame of rows plus as many vision tokens in the words. Checked
/// against sd.cpp's attention: 1408×768 × 124 frames with a start picture and 25 words is 41 623 rows (docs/video-studio.md).
pub fn h3_rows(width: u32, height: u32, frames: u32, pictures: u32) -> f64 {
    let (latent, sound) = h3_latents(frames);
    let frame = (width / 32) as f64 * (height / 32) as f64;
    latent * frame + 2.0 * sound + 2.0 * pictures as f64 * frame
}

/// sd.cpp's `minimax_h3_attn_chunk_budget` (GiB) for a run that needs a smaller one than its default (2), or None.
/// sd.cpp groups H3's 56 attention heads so one group's Q/K stays under the budget (`128 · rows · 4 bytes` a head),
/// and each group is one GPU job. amdgpu resets the compute queue when a job runs past 2 s (its `lockup_timeout`),
/// which ended Generate at 1408×768 × 124 frames twice (docs/video-studio.md): sd.cpp's default made 37 heads a group there,
/// about 2.3 s. Measured: a head takes up to 63 ms at 41 623 rows on the RX 9070 and grows with rows². Groups are
/// kept to 0.5 s, room for the desktop drawing on the same GPU.
///
/// With a source clip in the sequence never under two heads a group: sd.cpp builds all 50 layers with one branch a
/// group before it runs anything, and 56 groups overflowed its graph on a 15 s edit (`GGML_ASSERT(cgraph->n_nodes <
/// cgraph->size)`, docs/video-studio.md#edit). [`MAX_EDIT_ROWS`] keeps two heads short enough.
pub fn attn_budget(width: u32, height: u32, frames: u32, c: Conditions) -> Option<f32> {
    const HEADS: f64 = 56.0;
    const GROUP_SECS: f64 = 0.5;
    const GIB: f64 = (1u64 << 30) as f64;
    // Heads from the most rows the run may have, the budget from the fewest: sd.cpp divides the budget by its own
    // count, so neither way can it land on more heads than chosen.
    let fewest = h3_rows(width, height, frames, c.pictures);
    let most = most_rows(width, height, frames, c);
    let heads = (GROUP_SECS / head_seconds(most)).floor().clamp(1.0, HEADS);
    let default_heads = (2.0 * GIB / (128.0 * 4.0 * fewest)).floor();
    if heads >= HEADS.min(default_heads) {
        return None;
    }
    // Half a head over, so sd.cpp's floor lands on `heads` (or below, with more rows); two heads at the most rows
    // take as long as more of them at fewer.
    let least = if c.videos > 0 && most <= MAX_EDIT_ROWS { 2.05 * most } else { 0.0 };
    Some(((heads + 0.5) * fewest).max(least) as f32 * (128.0 * 4.0 / GIB) as f32)
}

/// Seconds one attention head takes at `rows` on the RX 9070.
fn head_seconds(rows: f64) -> f64 {
    0.88 / 14.0 * (rows / 41_623.0).powi(2)
}

/// The most rows a run may have: the words (the prompt helper's longest run to about 600 tokens) and the reference
/// clips at the video's own size and length, with one look a second by the text encoder.
fn most_rows(width: u32, height: u32, frames: u32, c: Conditions) -> f64 {
    const WORDS: f64 = 1024.0;
    let (latent, sound) = h3_latents(frames);
    let frame = (width / 32) as f64 * (height / 32) as f64;
    let looks = (frames as f64 / FPS as f64).ceil();
    h3_rows(width, height, frames, c.pictures)
        + WORDS
        + c.videos as f64 * ((latent + looks) * frame + 2.0 * sound)
        + c.sounds as f64 * 2.0 * sound
}

/// Width and height for a shape (`"16:9"`, `"9:16"`, `"1:1"`, `"4:3"`, `"3:4"`, `"21:9"`) at a short side.
pub fn size_for(shape: &str, short: u32) -> (u32, u32) {
    let (a, b) = shape
        .split_once(':')
        .and_then(|(a, b)| Some((a.trim().parse::<f32>().ok()?, b.trim().parse::<f32>().ok()?)))
        .unwrap_or((16.0, 9.0));
    let short = short as f32;
    if a >= b {
        (clean_size((short * a / b) as u32), clean_size(short as u32))
    } else {
        (clean_size(short as u32), clean_size((short * b / a) as u32))
    }
}

/// The files one run reads.
#[derive(Debug, Clone, PartialEq)]
pub struct H3Files {
    /// The FL2VA or Ref2VA transformer, as the task needs.
    pub transformer: PathBuf,
    pub encoder: PathBuf,
    pub vae: PathBuf,
    pub audio_vae: PathBuf,
}

/// What steers the video besides the words.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Steer {
    /// Words alone (T2VA).
    #[default]
    Words,
    /// A first picture, a last picture, or both (I2VA / FL2VA).
    Keyframes { start: Option<PathBuf>, end: Option<PathBuf> },
    /// Ref2VA: pictures, clips (with their own sound unless silenced) and sound clips, named in the words as
    /// `<Picture n>`, `<Video n>`, `<Audio n>`.
    References { pictures: Vec<PathBuf>, videos: Vec<PathBuf>, sounds: Vec<PathBuf> },
    /// Ref2VA's editing: the source clip as a folder of frames (`<Video 1>`) with its sound (`<Audio 1>`), and pictures.
    Edit { frames: PathBuf, sound: Option<PathBuf>, pictures: Vec<PathBuf> },
}

impl Steer {
    pub fn uses_ref_model(&self) -> bool {
        matches!(self, Steer::References { .. } | Steer::Edit { .. })
    }
}

/// A second sampling pass at a larger size (sd.cpp's `--hires`), through the learned latent upscaler.
#[derive(Debug, Clone, PartialEq)]
pub struct Hires {
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    /// How much the second pass may change (0..1).
    pub strength: f32,
    /// The upscaler's folder and its file stem.
    pub upscaler_dir: PathBuf,
    pub upscaler: String,
}

/// One try.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoRequest {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub seed: u64,
    pub steps: u32,
    /// None: sd.cpp's H3 default (12).
    pub flow_shift: Option<f32>,
    /// A set's own schedule (docs/setup-and-models.md#model-sets): sigmas high to low, ending at 0; they set the steps. Empty: the
    /// scheduler's.
    pub sigmas: Vec<f32>,
    /// LoRA files with strengths (the Turbo LoRA for Fast, the person's own).
    pub loras: Vec<(PathBuf, f32)>,
    pub steer: Steer,
    pub hires: Option<Hires>,
    /// Leave the sound out (no audio VAE: the joint model still runs, the clip is silent).
    pub silent: bool,
    /// Where sd.cpp writes its live preview (TAE-less: the latent projection, small).
    pub preview: Option<PathBuf>,
}

impl Default for VideoRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            width: 832,
            height: 480,
            frames: frames_for(5.0),
            seed: 42,
            steps: FAST_STEPS,
            flow_shift: None,
            sigmas: Vec::new(),
            loras: Vec::new(),
            steer: Steer::Words,
            hires: None,
            silent: false,
            preview: None,
        }
    }
}

/// The LoRA folder of a run: each chosen file linked in as `l0`, `l1`, … so files from different folders can be named
/// in one prompt (sd.cpp reads one `--lora-model-dir`). Returns the prompt suffix (`<lora:l0:1.00>…`).
pub fn link_loras(loras: &[(PathBuf, f32)], dir: &Path) -> Result<String> {
    if loras.is_empty() {
        return Ok(String::new());
    }
    std::fs::create_dir_all(dir)?;
    let mut tags = String::new();
    for (i, (file, k)) in loras.iter().enumerate() {
        let ext = file.extension().and_then(|e| e.to_str()).unwrap_or("safetensors");
        let link = dir.join(format!("l{i}.{ext}"));
        std::fs::remove_file(&link).ok();
        let target = std::fs::canonicalize(file).with_context(|| format!("the LoRA {} isn't there", file.display()))?;
        #[cfg(unix)]
        std::os::unix::fs::symlink(&target, &link)?;
        #[cfg(not(unix))]
        std::fs::copy(&target, &link)?;
        tags.push_str(&format!("<lora:l{i}:{k:.2}>"));
    }
    Ok(tags)
}

/// The `sd-cli -M vid_gen` invocation for `req`, writing `out` (an `.avi`: uncompressed frames and PCM sound).
/// `lora_dir`/`lora_tags` come from [`link_loras`].
pub fn command(sd_cli: &Path, f: &H3Files, req: &VideoRequest, out: &Path, lora_dir: Option<&Path>, lora_tags: &str) -> Invocation {
    let mut inv = Invocation::new(sd_cli)
        .arg("-M")
        .arg("vid_gen")
        .arg("--diffusion-model")
        .arg(&f.transformer)
        .arg("--vae")
        .arg(&f.vae)
        .arg("--llm")
        .arg(&f.encoder);
    if !req.silent {
        inv = inv.arg("--audio-vae").arg(&f.audio_vae);
    }
    inv = inv
        .arg("-p")
        .arg(format!("{}{lora_tags}", req.prompt.trim()))
        .arg("-W")
        .arg(req.width.to_string())
        .arg("-H")
        .arg(req.height.to_string())
        .arg("--video-frames")
        .arg(req.frames.to_string())
        .arg("--fps")
        .arg(FPS.to_string())
        .arg("--steps")
        .arg(req.steps.to_string())
        .arg("--cfg-scale")
        .arg("1.0")
        .arg("--sampling-method")
        .arg("euler")
        .arg("-s")
        .arg(req.seed.to_string())
        .arg("--rng")
        .arg("cpu")
        .arg("--offload-to-cpu")
        .arg("--vae-tiling")
        .arg("--temporal-tiling");
    if let Some(shift) = req.flow_shift {
        inv = inv.arg("--flow-shift").arg(format!("{shift}"));
    }
    if req.sigmas.len() > 1 {
        inv = inv.arg("--sigmas").arg(req.sigmas.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(","));
    }
    // One budget for the whole run: the larger pass decides.
    let (bw, bh) = req.hires.as_ref().map_or((req.width, req.height), |s| (s.width.max(req.width), s.height.max(req.height)));
    if let Some(b) = attn_budget(bw, bh, req.frames, req.steer.conditions()) {
        inv = inv.arg("--model-args").arg(format!("minimax_h3_attn_chunk_budget={b:.3}"));
    }
    if let Some(dir) = lora_dir {
        inv = inv.arg("--lora-model-dir").arg(dir);
    }
    match &req.steer {
        Steer::Words => {}
        Steer::Keyframes { start, end } => {
            // A last picture alone: sd.cpp takes it as the end with no start.
            if let Some(s) = start {
                inv = inv.arg("-i").arg(s);
            }
            if let Some(e) = end {
                inv = inv.arg("--end-img").arg(e);
            }
        }
        Steer::References { pictures, videos, sounds } => {
            for p in pictures {
                inv = inv.arg("-r").arg(p);
            }
            for v in videos {
                inv = inv.arg("--ref-video").arg(v);
            }
            for s in sounds {
                inv = inv.arg("--ref-audio").arg(s);
            }
        }
        Steer::Edit { frames, sound, pictures } => {
            for p in pictures {
                inv = inv.arg("-r").arg(p);
            }
            inv = inv.arg("--ref-video").arg(frames);
            if let Some(s) = sound {
                inv = inv.arg("--ref-video-audio").arg(s);
            }
        }
    }
    if let Some(h) = &req.hires {
        inv = inv
            .arg("--hires")
            .arg("--hires-upscalers-dir")
            .arg(&h.upscaler_dir)
            .arg("--hires-upscaler")
            // sd-cli takes the model's name: no folder, no extension.
            .arg(Path::new(&h.upscaler).file_stem().map_or_else(|| h.upscaler.clone(), |s| s.to_string_lossy().into_owned()))
            .arg("--hires-width")
            .arg(h.width.to_string())
            .arg("--hires-height")
            .arg(h.height.to_string())
            .arg("--hires-steps")
            .arg(h.steps.to_string())
            .arg("--hires-denoising-strength")
            .arg(format!("{:.2}", h.strength));
    }
    if let Some(p) = &req.preview {
        inv = inv.arg("--preview").arg("proj").arg("--preview-path").arg(p);
    }
    inv.arg("--disable-image-metadata").arg("-o").arg(out).arg("-v")
}

/// artlab's DGL script for H3 (docs/video-studio.md#redrawing-in-1080p-and-1440p): Upscale, a finished clip again at a larger size.
pub const UPSCALE_DGL: &str = include_str!("../dgl/h3-upscale.dgl");

/// artlab's DGL script for Quick upscale (docs/video-studio.md#quick-upscale): RelayVSR ×2, each keyframe sampled once.
pub const QUICK_DGL: &str = include_str!("../dgl/quick-upscale.dgl");

/// A value for `--dgl-arg NAME=VALUE`. sd-cli takes a string as it is (it quotes it itself); every other value as a
/// DGL literal of the default's own type, so a float is always written with a point (`6.0`, not `6`).
#[derive(Debug, Clone, PartialEq)]
pub enum DglValue {
    Text(String),
    Int(i64),
    Num(f64),
    Texts(Vec<String>),
    Nums(Vec<f64>),
    Ints(Vec<i64>),
}

impl DglValue {
    pub fn path(p: &Path) -> Self {
        Self::Text(p.to_string_lossy().into_owned())
    }

    fn literal(&self) -> String {
        let quote = |s: &str| serde_json::to_string(s).unwrap_or_default();
        let num = |x: f64| if x.fract() == 0.0 && x.abs() < 1e15 { format!("{x:.1}") } else { format!("{x}") };
        match self {
            Self::Text(s) => s.clone(),
            Self::Int(v) => v.to_string(),
            Self::Num(v) => num(*v),
            Self::Texts(v) => format!("[{}]", v.iter().map(|s| quote(s)).collect::<Vec<_>>().join(", ")),
            Self::Nums(v) => format!("[{}]", v.iter().map(|x| num(*x)).collect::<Vec<_>>().join(", ")),
            Self::Ints(v) => format!("[{}]", v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ")),
        }
    }
}

/// `sd-cli -M dgl --script SCRIPT --dgl-arg …` with the model files and LoRAs filled in, plus `vars`.
pub fn dgl_command(sd_cli: &Path, script: &Path, f: &H3Files, loras: &[(PathBuf, f32)], vars: &[(&str, DglValue)]) -> Invocation {
    let mut all: Vec<(&str, DglValue)> = vec![
        ("model_path", DglValue::path(&f.transformer)),
        ("text_path", DglValue::path(&f.encoder)),
        ("vae_path", DglValue::path(&f.vae)),
        ("audio_vae_path", DglValue::path(&f.audio_vae)),
        ("lora_paths", DglValue::Texts(loras.iter().map(|(p, _)| p.to_string_lossy().into_owned()).collect())),
        ("lora_strengths", DglValue::Nums(loras.iter().map(|(_, k)| *k as f64).collect())),
    ];
    all.extend(vars.iter().cloned());
    dgl_run(sd_cli, script, &all)
}

/// `sd-cli -M dgl --script SCRIPT` with `vars` alone (Quick upscale reads no H3 files).
pub fn dgl_run(sd_cli: &Path, script: &Path, vars: &[(&str, DglValue)]) -> Invocation {
    let mut inv = Invocation::new(sd_cli).arg("-M").arg("dgl").arg("--script").arg(script);
    for (k, v) in vars {
        inv = inv.arg("--dgl-arg").arg(format!("{k}={}", v.literal()));
    }
    inv.arg("--disable-image-metadata").arg("-v")
}

/// Check what a request asks for before it runs, in plain words.
pub fn check(req: &VideoRequest) -> Result<()> {
    if req.prompt.trim().is_empty() {
        bail!("Describe the video first.");
    }
    if let Steer::References { pictures, videos, sounds } = &req.steer {
        if pictures.is_empty() && videos.is_empty() && sounds.is_empty() {
            bail!("Add at least one reference: a picture, a clip or a sound.");
        }
        if pictures.len() > MAX_REF_PICTURES || videos.len() > MAX_REF_VIDEOS || sounds.len() > MAX_REF_SOUNDS {
            bail!("MiniMax H3 reads at most {MAX_REF_PICTURES} pictures, {MAX_REF_VIDEOS} clips and {MAX_REF_SOUNDS} sound clips.");
        }
        if pictures.len() + videos.len() + sounds.len() > MAX_REF_FILES {
            bail!("MiniMax H3 reads at most {MAX_REF_FILES} references in all.");
        }
    }
    if let Steer::Keyframes { start: None, end: None } = req.steer {
        bail!("Pick a start or an end picture (or leave both out for words alone).");
    }
    Ok(())
}

/// What a run samples: one pass, a pass and Upscale's second one, or Upscale's pass over a finished clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Passes {
    #[default]
    One,
    WithUpscale,
    UpscaleOnly,
    /// Quick upscale, in this many stretches.
    Quick(u32),
}

/// sd-cli's output for a video run as progress. Sampling is the bulk; with a second pass the first takes 60 %.
#[derive(Debug, Default)]
pub struct VideoProgress {
    inner: ProgressParser,
    passes: Passes,
    pass: u32,
    last_total: u32,
    last: f32,
}

impl VideoProgress {
    pub fn new(passes: Passes) -> Self {
        Self { passes, ..Default::default() }
    }

    pub fn feed(&mut self, line: &str) -> Option<Progress> {
        if let Passes::Quick(n) = self.passes {
            // One sampling step per group of keyframes, then the stretches: they are nearly all of the time.
            if line.contains("relayvsr::decode completed") {
                self.pass = (self.pass + 1).min(n);
            } else if !line.contains("sample completed") {
                return None;
            }
            let f = 0.1 + 0.8 * self.pass as f32 / n.max(1) as f32;
            return Some(Progress::new(format!("Upscaling, part {}/{n}", (self.pass + 1).min(n)), Some(f)));
        }
        let l = line.to_ascii_lowercase();
        let fixed = |phase: &str, f: f32| Some(Progress::new(phase, Some(f)));
        let mut p = if l.contains("loading text encoder") || l.contains("text_encoder") && l.contains("load") {
            fixed("Loading the words model", 0.02)?
        } else if l.contains("get_learned_condition") || l.contains("encode_prompt") || l.contains("conditioning") && l.contains("taking") {
            fixed("Reading the words", 0.06)?
        } else if l.contains("audio") && l.contains("decode") && l.contains("taking") {
            fixed("Making the sound", 0.98)?
        } else {
            let mut p = self.inner.feed(line)?;
            if let Some(c) = p.phase.strip_prefix("Drawing, step ") {
                // "k/n": a new bar (n changes or k restarts) is the second pass.
                let (k, n) = c.split_once('/').and_then(|(k, n)| Some((k.parse::<u32>().ok()?, n.parse::<u32>().ok()?)))?;
                if k == 1 && (self.last_total != 0) && (n != self.last_total || self.pass == 0) && self.passes == Passes::WithUpscale {
                    self.pass = 1;
                }
                self.last_total = n;
                let f = k as f32 / n.max(1) as f32;
                let (from, span) = match (self.passes, self.pass) {
                    (Passes::WithUpscale, 0) => (0.1, 0.5),
                    (Passes::WithUpscale, _) => (0.6, 0.3),
                    _ => (0.1, 0.8),
                };
                p.phase = if self.passes == Passes::UpscaleOnly || self.passes == Passes::WithUpscale && self.pass > 0 {
                    format!("Upscaling, step {k}/{n}")
                } else {
                    format!("Making the video, step {k}/{n}")
                };
                p.fraction = Some(from + span * f);
            } else if p.phase.starts_with("Decoding") {
                p.phase = p.phase.replace("Decoding", "Decoding the frames");
            } else if p.phase == "Saving the picture" {
                p.phase = "Decoding the frames".into();
            } else if let Some(rest) = p.phase.strip_prefix("Reading the references") {
                // The VAE encoding a start picture, references, or the clip Extend and Upscale start from.
                let what = if self.passes == Passes::UpscaleOnly { "Reading the clip" } else { "Reading the pictures and clips" };
                p.phase = format!("{what}{rest}");
            }
            p
        };
        if let Some(f) = p.fraction {
            self.last = self.last.max(f);
            p.fraction = Some(self.last);
        }
        Some(p)
    }
}

/// Run one try: sd-cli writes `out` (`.avi`). Progress lines go to `on`; the whole output to `log`.
pub async fn run(
    inv: &Invocation,
    passes: Passes,
    log: &Path,
    on: &mut (dyn FnMut(Progress) + Send),
    cancel: &CancellationToken,
) -> Result<()> {
    let mut progress = VideoProgress::new(passes);
    let mut backend = BackendWatch::default();
    let mut tail: Vec<String> = Vec::new();
    let outcome = process::run(inv, log, cancel, |line| {
        if backend.feed(line) {
            return Control::Abort("stable-diffusion.cpp started without the GPU (Vulkan); a video would take hours on the CPU.".into());
        }
        if line.contains("ErrorOutOfDeviceMemory") || line.contains("out of memory") {
            tail.push("The graphics card ran out of memory: try a smaller size or a shorter clip.".into());
        }
        if let Some(p) = progress.feed(line) {
            on(p);
        }
        Control::Continue
    })
    .await?;
    if !outcome.success() {
        let why = tail.pop().or(outcome.last_line).unwrap_or_default();
        bail!("stable-diffusion.cpp stopped (exit {:?}): {why}. See {}", outcome.code, log.display());
    }
    Ok(())
}

/// Whether `sd_cli` knows MiniMax H3 (its help names the Ref2VA options, added with H3).
pub fn knows_h3(sd_cli: &Path) -> bool {
    std::process::Command::new(sd_cli)
        .arg("--help")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).contains("MiniMax-H3") || String::from_utf8_lossy(&o.stderr).contains("MiniMax-H3"))
        .unwrap_or(false)
}

/// FFmpeg and ffprobe for the clips: MP4 out of sd.cpp's AVI, posters, sound, trims, joins, frames.
pub mod ffmpeg {
    use super::*;

    /// `ffmpeg` or `ffprobe`: the one that came with artlab, else (a checkout without built engines) the one on PATH.
    pub fn program(name: &str) -> PathBuf {
        let ours = crate::catalog::FFMPEG.program(&artlab_core::settings::engines_dir(), name);
        if ours.is_file() { ours } else { PathBuf::from(name) }
    }

    pub fn available() -> bool {
        std::process::Command::new(program("ffmpeg")).arg("-version").output().is_ok_and(|o| o.status.success())
    }

    fn base() -> Invocation {
        Invocation::new(program("ffmpeg")).arg("-hide_banner").arg("-loglevel").arg("error").arg("-y")
    }

    /// Metadata written into every MP4: what made it, and that it is AI-generated (licence §III.3, AUP 12).
    pub fn metadata(title: &str, words: &str) -> Vec<(String, String)> {
        vec![
            ("title".into(), title.to_string()),
            ("comment".into(), format!("AI-generated with MiniMax H3. {}", words.trim())),
            ("encoder".into(), format!("artlab {} · stable-diffusion.cpp · FFmpeg", env!("CARGO_PKG_VERSION"))),
        ]
    }

    /// Metadata for a clip nobody generated (an imported one, trimmed or saved): its own comment stays, as FFmpeg
    /// copies it along.
    pub fn plain_metadata(title: &str) -> Vec<(String, String)> {
        vec![("title".into(), title.to_string())]
    }

    fn with_meta(mut inv: Invocation, meta: &[(String, String)]) -> Invocation {
        for (k, v) in meta {
            inv = inv.arg("-metadata").arg(format!("{k}={v}"));
        }
        inv
    }

    /// The MP4 kept in the Library: H.264 (CRF 16, yuv420p, fast start) and AAC 256 kb/s, from any clip.
    pub fn to_mp4(src: &Path, out: &Path, meta: &[(String, String)]) -> Invocation {
        let inv = base().arg("-i").arg(src);
        with_meta(inv, meta)
            .args(["-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p"])
            .args(["-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart"])
            .arg(out)
    }

    /// Someone's own clip as the Library keeps it: 24 fps (H3's, which Extend, References and Upscale count on), square
    /// pixels, upright (FFmpeg turns a phone's clip), even sides.
    pub fn import(src: &Path, out: &Path) -> Invocation {
        base()
            .arg("-i")
            .arg(src)
            .args(["-map", "0:v:0", "-map", "0:a:0?", "-vf"])
            .arg(format!("fps={FPS},scale=trunc(iw*sar/2)*2:trunc(ih/2)*2,setsar=1"))
            .args(["-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p"])
            .args(["-c:a", "aac", "-b:a", "256k", "-ac", "2", "-movflags", "+faststart"])
            .arg(out)
    }

    /// Whether ffprobe's answer `v` is a clip already as [`import`] makes them, so its file can be copied as it is.
    pub fn as_kept(v: &serde_json::Value) -> bool {
        let streams = v["streams"].as_array().cloned().unwrap_or_default();
        let of = |kind: &str| streams.iter().filter(|s| s["codec_type"] == kind).cloned().collect::<Vec<_>>();
        let (video, audio) = (of("video"), of("audio"));
        let [p] = &video[..] else { return false };
        let even = |k: &str| p[k].as_u64().is_some_and(|n| n > 0 && n % 2 == 0);
        let rate = format!("{FPS}/1");
        v["format"]["format_name"].as_str().is_some_and(|f| f.split(',').any(|x| x == "mp4"))
            && p["codec_name"] == "h264"
            // yuvj420p: full range, as the clips sd.cpp writes (MJPEG) become.
            && matches!(p["pix_fmt"].as_str(), Some("yuv420p" | "yuvj420p"))
            && p["avg_frame_rate"] == rate.as_str()
            && p["r_frame_rate"] == rate.as_str()
            && matches!(p["sample_aspect_ratio"].as_str(), None | Some("1:1" | "0:1"))
            && p["side_data_list"].as_array().is_none_or(|l| l.iter().all(|d| d["rotation"].is_null()))
            && even("width")
            && even("height")
            && audio.len() <= 1
            && audio.iter().all(|a| a["codec_name"] == "aac")
    }

    /// The clip's own comment (artlab writes "AI-generated with …" there), if it has one.
    pub fn comment(v: &serde_json::Value) -> Option<String> {
        v["format"]["tags"]["comment"].as_str().map(str::to_string)
    }

    /// Edit's source as H3 reads it: numbered PNGs in `dir` at the size it draws, `frames` of them (the last one held).
    /// A folder, because sd.cpp refuses a clip file over 256 MiB of decoded frames (9 s at 480p, 3.5 s at 768p).
    pub fn edit_source(src: &Path, size: (u32, u32), frames: u32, dir: &Path) -> Invocation {
        let (w, h) = size;
        base()
            .arg("-i")
            .arg(src)
            .args(["-map", "0:v:0", "-vf"])
            .arg(format!("fps={FPS},scale={w}:{h}:flags=lanczos,setsar=1,tpad=stop_mode=clone:stop=-1"))
            .args(["-pix_fmt", "rgb24", "-compression_level", "1"])
            .arg("-frames:v")
            .arg(frames.to_string())
            .arg(dir.join("frame-%04d.png"))
    }

    /// The source's sound beside those frames: as long as they are, silence after its end.
    pub fn edit_source_sound(src: &Path, frames: u32, out: &Path) -> Invocation {
        base()
            .arg("-i")
            .arg(src)
            .args(["-vn", "-af", "apad", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le"])
            .arg("-t")
            .arg(format!("{:.6}", frames as f64 / FPS as f64))
            .arg(out)
    }

    /// A reference clip made small enough for sd.cpp to read ([`super::ref_clip_size`]), its sound as it is.
    pub fn smaller_clip(src: &Path, size: (u32, u32), out: &Path) -> Invocation {
        base()
            .arg("-i")
            .arg(src)
            .args(["-map", "0:v:0", "-map", "0:a:0?", "-vf"])
            .arg(format!("scale={}:{}:flags=lanczos,setsar=1", size.0, size.1))
            .args(["-c:v", "libx264", "-preset", "fast", "-crf", "10", "-pix_fmt", "yuv420p", "-c:a", "copy"])
            .arg(out)
    }

    /// Edit's result as it is kept: the first `frames` frames of `made` (the source's count) at `size`, with the sound
    /// of `sound_of` copied as it is, or its own.
    pub fn edited(
        made: &Path,
        sound_of: Option<&Path>,
        size: (u32, u32),
        frames: u32,
        out: &Path,
        meta: &[(String, String)],
    ) -> Invocation {
        let (w, h) = size;
        let mut inv = base().arg("-i").arg(made);
        inv = match sound_of {
            Some(s) => inv.arg("-i").arg(s).args(["-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]),
            None => inv.args(["-map", "0:v:0", "-map", "0:a:0?", "-c:a", "aac", "-b:a", "256k"]),
        };
        inv = with_meta(inv, meta)
            .arg("-vf")
            .arg(format!("trim=end_frame={frames},scale={w}:{h}:flags=lanczos,setsar=1"))
            .args(["-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p"]);
        // The source's sound is as long as the picture already; -t or -frames:v would drop its last packet.
        if sound_of.is_none() {
            inv = inv.arg("-t").arg(format!("{:.6}", frames as f64 / FPS as f64));
        }
        inv.args(["-movflags", "+faststart"]).arg(out)
    }

    /// One frame as a picture: at `secs`, or the last frame when `secs` is None.
    pub fn frame(src: &Path, secs: Option<f64>, out: &Path) -> Invocation {
        let inv = match secs {
            Some(t) => base().arg("-ss").arg(format!("{t:.3}")).arg("-i").arg(src),
            None => base().arg("-sseof").arg("-0.1").arg("-i").arg(src),
        };
        inv.args(["-frames:v", "1", "-update", "1"]).arg(out)
    }

    /// The sound as 16-bit 48 kHz stereo WAV (for the player and Finish's soundtrack).
    pub fn sound(src: &Path, out: &Path) -> Invocation {
        base().arg("-i").arg(src).args(["-vn", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le"]).arg(out)
    }

    /// `secs` of a clip's sound from `from` on, as the prompt helper hears it: 16 kHz mono WAV (docs/prompt-helper.md#describe-a-video).
    pub fn heard(src: &Path, from: f64, secs: f64, out: &Path) -> Invocation {
        base()
            .arg("-ss")
            .arg(format!("{from:.3}"))
            .arg("-i")
            .arg(src)
            .args(["-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
            .arg("-t")
            .arg(format!("{secs:.3}"))
            .arg(out)
    }

    /// `secs` of a song as the captioner hears it: 16 kHz mono WAV, played again from the start when it is shorter
    /// (docs/prompt-helper.md#describe-a-song).
    pub fn heard_song(src: &Path, secs: f64, out: &Path) -> Invocation {
        base()
            .args(["-stream_loop", "-1", "-i"])
            .arg(src)
            .args(["-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
            .arg("-t")
            .arg(format!("{secs:.3}"))
            .arg(out)
    }

    /// Any sound or video file as 44.1 kHz stereo float32 WAV for BS-RoFormer-SW separation (docs/music-studio.md#separate).
    pub fn sep_input(src: &Path, out: &Path) -> Invocation {
        base().arg("-i").arg(src).args(["-map", "0:a:0", "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_f32le"]).arg(out)
    }

    /// Any sound or video file as a 16-bit stereo WAV for importing into the Music studio (keeps its sample rate).
    pub fn import_music(src: &Path, out: &Path) -> Invocation {
        base().arg("-i").arg(src).args(["-map", "0:a:0", "-vn", "-ac", "2", "-c:a", "pcm_s16le"]).arg(out)
    }

    /// Any sound or video file as a 24 kHz mono 16-bit WAV for a saved Voice profile or SoulX-Singer SVC reference
    /// (docs/music-studio.md#voice-conversion). Optionally caps the duration to `max_secs`.
    pub fn voice_ref_wav(src: &Path, out: &Path, max_secs: Option<f64>) -> Invocation {
        let mut inv = base().arg("-i").arg(src).args(["-map", "0:a:0", "-vn", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le"]);
        if let Some(secs) = max_secs.filter(|s| s.is_finite() && *s > 0.0) {
            inv = inv.arg("-t").arg(format!("{secs:.3}"));
        }
        inv.arg(out)
    }

    /// Resample an audio WAV to `rate` Hz and `channels` channels as float32 WAV (for mixing 24 kHz converted vocals
    /// back with a 44.1 / 48 kHz stereo accompaniment track).
    pub fn resample_audio(src: &Path, out: &Path, rate: u32, channels: u16) -> Invocation {
        base()
            .arg("-i")
            .arg(src)
            .args(["-map", "0:a:0", "-vn"])
            .arg("-ac")
            .arg(channels.max(1).to_string())
            .arg("-ar")
            .arg(rate.max(8_000).to_string())
            .args(["-c:a", "pcm_f32le"])
            .arg(out)
    }

    /// Frames `start`..`start + count` of `src` as an MJPEG AVI without sound, for sd.cpp's DGL clip loader (Upscale
    /// reads a clip in parts, `clip_parts`).
    pub fn part(src: &Path, start: u32, count: u32, out: &Path) -> Invocation {
        base()
            .arg("-i")
            .arg(src)
            .arg("-vf")
            .arg(format!("trim=start_frame={start}:end_frame={},setpts=PTS-STARTPTS", start + count))
            .args(["-r", "24", "-an", "-c:v", "mjpeg", "-q:v", "1"])
            .arg(out)
    }

    /// Quick upscale's keyframes: every [`super::QUICK_STRIDE`]th frame and the last of `frames`, as one MJPEG AVI.
    pub fn quick_keyframes(src: &Path, frames: u32, out: &Path) -> Invocation {
        base()
            .arg("-i")
            .arg(src)
            .arg("-vf")
            .arg(format!("select='not(mod(n,{}))+eq(n,{})',setpts=N/(24*TB)", super::QUICK_STRIDE, frames.saturating_sub(1)))
            .args(["-r", "24", "-an", "-c:v", "mjpeg", "-q:v", "1"])
            .arg(out)
    }

    /// Quick upscale's result: the stretches named in `list` (FFmpeg's concat list) end to end, each keyframe two
    /// stretches share kept once, at `size`, with the clip's own sound untouched. The coarse colours (1/16 of the
    /// clip's size) are the clip's own: RelayVSR moves them a little, by another amount in every stretch, which shows
    /// as a step (docs/video-studio.md#quick-upscale).
    pub fn quick_join(list: &Path, src: &Path, from: (u32, u32), size: (u32, u32), out: &Path, meta: &[(String, String)]) -> Invocation {
        let (w, h) = ((from.0 / 16).max(1), (from.1 / 16).max(1));
        let (bw, bh) = (from.0 * 2, from.1 * 2);
        let every = super::QUICK_STRIDE + 1;
        let graph = format!(
            "[1:v]setpts=N/(24*TB),format=gbrp,format=gbrp16,scale={w}:{h}:flags=area[own];\
             [0:v]select='not(eq(mod(n,{every}),0)*gt(n,0))',setpts=N/(24*TB),format=gbrp,format=gbrp16,split[big][b];\
             [b]scale={w}:{h}:flags=area[made];[own][made]blend=all_mode=grainextract,scale={bw}:{bh}:flags=bicubic[shift];\
             [big][shift]blend=all_mode=grainmerge:shortest=1,scale={}:{}:flags=lanczos,setsar=1,format=yuv420p[v]",
            size.0, size.1
        );
        let inv = base().args(["-f", "concat", "-safe", "0", "-i"]).arg(list).arg("-i").arg(src);
        with_meta(inv, meta)
            .arg("-filter_complex")
            .arg(graph)
            .args(["-map", "[v]", "-map", "1:a:0?", "-r", "24", "-c:v", "libx264", "-preset", "medium", "-crf", "16"])
            .args(["-c:a", "copy", "-movflags", "+faststart"])
            .arg(out)
    }

    /// The whole clip at 64×64 with its sound (16-bit 48 kHz stereo PCM), where Upscale's script reads the sound;
    /// silence of the same length when the clip has none.
    pub fn sound_carrier(src: &Path, has_sound: bool, out: &Path) -> Invocation {
        let inv = base().arg("-i").arg(src);
        let inv = if has_sound {
            inv.args(["-map", "0:v:0", "-map", "0:a:0"])
        } else {
            inv.args(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-map", "0:v:0", "-map", "1:a:0", "-shortest"])
        };
        inv.args(["-vf", "scale=64:64", "-c:v", "mjpeg", "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2"]).arg(out)
    }

    /// Every frame as numbered PNGs in `dir` (`frame-0001.png`, …).
    pub fn frames(src: &Path, dir: &Path) -> Invocation {
        base().arg("-i").arg(src).arg(dir.join("frame-%04d.png"))
    }

    /// A sprite sheet: every `every`-th frame, `cols` across, each `cell` wide.
    pub fn sprite_sheet(src: &Path, every: u32, cols: u32, rows: u32, cell: u32, out: &Path) -> Invocation {
        base()
            .arg("-i")
            .arg(src)
            .arg("-vf")
            .arg(format!("select='not(mod(n\\,{every}))',scale={cell}:-2,tile={cols}x{rows}"))
            .args(["-frames:v", "1"])
            .arg(out)
    }

    /// A WebM copy (VP9 + Opus).
    pub fn to_webm(src: &Path, out: &Path, meta: &[(String, String)]) -> Invocation {
        let inv = base().arg("-i").arg(src);
        with_meta(inv, meta)
            .args(["-c:v", "libvpx-vp9", "-crf", "24", "-b:v", "0", "-row-mt", "1", "-c:a", "libopus", "-b:a", "192k"])
            .arg(out)
    }

    /// Extend's join: the clip (`a_secs` long, `size` its frame), then the new part `b` without its first frame (the
    /// clip's last again), scaled to the clip's size. With `sound`, the clip's sound fades out and the new part's in
    /// over 40 ms, end to end, so both stay in time with their pictures (a crossfade would pull the new sound early).
    pub fn join_continuing(
        a: &Path,
        a_secs: f64,
        b: &Path,
        size: (u32, u32),
        sound: bool,
        out: &Path,
        meta: &[(String, String)],
    ) -> Invocation {
        let (w, h) = size;
        let frame = 1.0 / super::FPS as f64;
        let fade = 0.04;
        let mut graph = format!("[0:v]setsar=1[av];[1:v]trim=start_frame=1,setpts=PTS-STARTPTS,scale={w}:{h},setsar=1[bv];");
        let mut inv = base().arg("-i").arg(a).arg("-i").arg(b);
        if sound {
            let norm = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo";
            graph.push_str(&format!(
                "[0:a]{norm},atrim=end={a_secs:.4},afade=t=out:st={:.4}:d={fade}[aa];\
                 [1:a]{norm},atrim=start={frame:.6},asetpts=PTS-STARTPTS,afade=t=in:d={fade}[ba];\
                 [av][aa][bv][ba]concat=n=2:v=1:a=1[v][a]",
                (a_secs - fade).max(0.0)
            ));
            inv = inv.arg("-filter_complex").arg(graph).args(["-map", "[v]", "-map", "[a]"]);
        } else {
            graph.push_str("[av][bv]concat=n=2:v=1:a=0[v]");
            inv = inv.arg("-filter_complex").arg(graph).args(["-map", "[v]"]);
        }
        with_meta(inv, meta)
            .args(["-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p"])
            .args(["-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart"])
            .arg(out)
    }

    /// The frames of `video` with the sound of `sound_of` (Upscale keeps the clip's own sound).
    pub fn with_sound_of(video: &Path, sound_of: &Path, out: &Path, meta: &[(String, String)]) -> Invocation {
        let inv = base().arg("-i").arg(video).arg("-i").arg(sound_of);
        with_meta(inv, meta)
            .args(["-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p"])
            .args(["-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart"])
            .arg(out)
    }

    /// The soundtrack after Finish.
    #[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Soundtrack {
        #[default]
        Keep,
        Mute,
        /// Another sound (a Music version) in place of the clip's.
        Replace(PathBuf),
        /// Another sound under the clip's, at this level (0..1).
        Mix(PathBuf, f32),
    }

    /// Finish: trim, a seamless loop, fades, the soundtrack, even loudness, in this order.
    #[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
    pub struct FinishSpec {
        /// Keep from … to … seconds.
        pub trim: Option<(f64, f64)>,
        /// Cross-fade the end into the start over this many seconds: the clip loops without a seam.
        pub loop_xfade: Option<f64>,
        pub fade_in: f64,
        pub fade_out: f64,
        pub soundtrack: Soundtrack,
        /// Integrated loudness in LUFS (true peak under −1 dB).
        pub loudness: Option<f64>,
    }

    impl FinishSpec {
        pub fn is_empty(&self) -> bool {
            self.trim.is_none()
                && self.loop_xfade.is_none()
                && self.fade_in <= 0.0
                && self.fade_out <= 0.0
                && self.soundtrack == Soundtrack::Keep
                && self.loudness.is_none()
        }

        /// Seconds after Finish, for a clip of `len` seconds.
        pub fn seconds(&self, len: f64) -> f64 {
            let t = self.trim.map_or(len, |(a, b)| (b.min(len) - a.max(0.0)).max(0.0));
            t - self.loop_xfade.unwrap_or(0.0)
        }

        /// "trimmed 0:01–0:04 · seamless loop (1.0 s) · music in place of the sound".
        pub fn describe(&self) -> String {
            let clock = |s: f64| format!("{}:{:04.1}", (s / 60.0) as u64, s % 60.0);
            let mut out = Vec::new();
            if let Some((a, b)) = self.trim {
                out.push(format!("trimmed {}–{}", clock(a), clock(b)));
            }
            if let Some(x) = self.loop_xfade {
                out.push(format!("seamless loop ({x:.1} s)"));
            }
            if self.fade_in > 0.0 {
                out.push(format!("fade in {:.1} s", self.fade_in));
            }
            if self.fade_out > 0.0 {
                out.push(format!("fade out {:.1} s", self.fade_out));
            }
            match &self.soundtrack {
                Soundtrack::Keep => {}
                Soundtrack::Mute => out.push("silent".into()),
                Soundtrack::Replace(_) => out.push("music in place of the sound".into()),
                Soundtrack::Mix(_, k) => out.push(format!("music under the sound ({:.0} %)", k * 100.0)),
            }
            if let Some(l) = self.loudness {
                out.push(format!("{l:.0} LUFS"));
            }
            out.join(" · ")
        }

        /// Check against a clip of `len` seconds.
        pub fn check(&self, len: f64, has_sound: bool) -> Result<()> {
            if self.is_empty() {
                bail!("Pick something to do: trim, loop, fade, soundtrack or loudness.");
            }
            if let Some((a, b)) = self.trim
                && (b - a < 0.5 || a < 0.0 || a >= len)
            {
                bail!("Keep at least half a second of the clip.");
            }
            if let Some(x) = self.loop_xfade {
                if self.fade_in > 0.0 || self.fade_out > 0.0 {
                    bail!("A seamless loop can't fade in or out: it would dip where it starts again.");
                }
                let kept = self.trim.map_or(len, |(a, b)| b.min(len) - a);
                if x <= 0.0 || x * 3.0 > kept {
                    bail!("The loop's cross-fade must be under a third of the clip.");
                }
            }
            if self.loudness.is_some() && !has_sound && matches!(self.soundtrack, Soundtrack::Keep | Soundtrack::Mute) {
                bail!("The clip has no sound to level.");
            }
            Ok(())
        }
    }

    /// The FFmpeg command for `spec` on `src` (`len` seconds long, with sound or not), writing the MP4 `out`. The
    /// loudness is reached with `gain_db`, a plain gain measured on a first run without it ([`level_gain`]); None
    /// leaves the level as it is. (FFmpeg's one-pass `loudnorm` missed by more than 1 LU on short clips.)
    pub fn finish(
        src: &Path,
        len: f64,
        has_sound: bool,
        spec: &FinishSpec,
        gain_db: Option<f64>,
        out: &Path,
        meta: &[(String, String)],
    ) -> Invocation {
        let mut inv = base().arg("-i").arg(src);
        let other = match &spec.soundtrack {
            Soundtrack::Replace(p) | Soundtrack::Mix(p, _) => Some(p.clone()),
            _ => None,
        };
        if let Some(p) = &other {
            // The music loops if it is shorter than the clip.
            inv = inv.args(["-stream_loop", "-1"]).arg("-i").arg(p);
        }
        let (a, b) = spec.trim.unwrap_or((0.0, len));
        let b = b.min(len);
        let kept = b - a;
        let mut g: Vec<String> = Vec::new();
        g.push(format!("[0:v]trim=start={a:.3}:end={b:.3},setpts=PTS-STARTPTS[v0]"));
        // The sound to work on: the clip's, the other one, or both mixed (made as long as the clip).
        let sound = match (&spec.soundtrack, has_sound) {
            (Soundtrack::Mute, _) => None,
            (Soundtrack::Replace(_), _) => Some(format!("[1:a]atrim=duration={kept:.3},asetpts=PTS-STARTPTS[a0]")),
            (Soundtrack::Mix(_, k), true) => Some(format!(
                "[0:a]atrim=start={a:.3}:end={b:.3},asetpts=PTS-STARTPTS[ac];[1:a]atrim=duration={kept:.3},asetpts=PTS-STARTPTS,volume={k:.3}[am];[ac][am]amix=inputs=2:duration=first:normalize=0[a0]"
            )),
            (Soundtrack::Mix(_, k), false) => Some(format!("[1:a]atrim=duration={kept:.3},asetpts=PTS-STARTPTS,volume={k:.3}[a0]")),
            (Soundtrack::Keep, true) => Some(format!("[0:a]atrim=start={a:.3}:end={b:.3},asetpts=PTS-STARTPTS[a0]")),
            (Soundtrack::Keep, false) => None,
        };
        let has_a = sound.is_some();
        g.extend(sound);
        let (mut v, mut au) = ("v0".to_string(), "a0".to_string());
        let mut total = kept;
        if let Some(x) = spec.loop_xfade {
            // Play from x to the end, then cross-fade into the first x seconds: the last frame leads into the first.
            g.push(format!(
                "[{v}]split[vb][vh];[vb]trim=start={x:.3},setpts=PTS-STARTPTS[vbody];[vh]trim=end={x:.3},setpts=PTS-STARTPTS[vhead];[vbody][vhead]xfade=transition=fade:duration={x:.3}:offset={:.3}[v1]",
                kept - 2.0 * x
            ));
            v = "v1".into();
            if has_a {
                g.push(format!(
                    "[{au}]asplit[ab][ah];[ab]atrim=start={x:.3},asetpts=PTS-STARTPTS[abody];[ah]atrim=end={x:.3},asetpts=PTS-STARTPTS[ahead];[abody][ahead]acrossfade=d={x:.3}:c1=tri:c2=tri[a1]"
                ));
                au = "a1".into();
            }
            total = kept - x;
        }
        if spec.fade_in > 0.0 || spec.fade_out > 0.0 {
            let mut vf = Vec::new();
            let mut af = Vec::new();
            if spec.fade_in > 0.0 {
                vf.push(format!("fade=t=in:st=0:d={:.3}", spec.fade_in));
                af.push(format!("afade=t=in:st=0:d={:.3}", spec.fade_in));
            }
            if spec.fade_out > 0.0 {
                let st = (total - spec.fade_out).max(0.0);
                vf.push(format!("fade=t=out:st={st:.3}:d={:.3}", spec.fade_out));
                af.push(format!("afade=t=out:st={st:.3}:d={:.3}", spec.fade_out));
            }
            g.push(format!("[{v}]{}[v2]", vf.join(",")));
            v = "v2".into();
            if has_a {
                g.push(format!("[{au}]{}[a2]", af.join(",")));
                au = "a2".into();
            }
        }
        if let (Some(gain), true) = (gain_db.filter(|_| spec.loudness.is_some()), has_a) {
            g.push(format!("[{au}]volume={gain:.2}dB[a3]"));
            au = "a3".into();
        }
        inv = inv.arg("-filter_complex").arg(g.join(";")).arg("-map").arg(format!("[{v}]"));
        if has_a {
            inv = inv.arg("-map").arg(format!("[{au}]"));
        }
        with_meta(inv, meta)
            .args(["-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p"])
            .args(["-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart"])
            .arg("-t")
            .arg(format!("{total:.3}"))
            .arg(out)
    }

    /// A song of a record as a tagged file (docs/music-studio.md#records): FLAC, or Opus at 160 kb/s, by the ending of `out`. `tags` is an
    /// FFMETADATA file ([`tag_file`]); FLAC takes the cover as a picture of its own, Opus only as one of the tags.
    pub fn song(src: &Path, tags: &Path, cover: Option<&Path>, out: &Path) -> Invocation {
        let flac = out.extension().is_some_and(|e| e == "flac");
        let mut inv = base().arg("-i").arg(src).arg("-i").arg(tags);
        if let Some(c) = cover.filter(|_| flac) {
            inv = inv.arg("-i").arg(c).args(["-map", "0:a:0", "-map", "2:v:0", "-c:v", "copy", "-disposition:v", "attached_pic"]);
            inv = inv.args(["-metadata:s:v", "title=Album cover", "-metadata:s:v", "comment=Cover (front)"]);
        } else {
            inv = inv.args(["-map", "0:a:0"]);
        }
        // The WAV's own INFO tags stay out.
        inv = inv.args(["-map_metadata", "1", "-map_metadata:s:a", "-1"]);
        inv = if flac {
            inv.args(["-c:a", "flac", "-compression_level", "8"])
        } else {
            inv.args(["-c:a", "libopus", "-b:a", "160k", "-ar", "48000"])
        };
        inv.arg(out)
    }

    /// Tags as an FFMETADATA file has them. A file, because a cover inside is far longer than an argument may be.
    pub fn tag_file(tags: &[(String, String)]) -> String {
        let esc = |s: &str| {
            let mut out = String::with_capacity(s.len());
            for c in s.chars() {
                if matches!(c, '=' | ';' | '#' | '\\' | '\n') {
                    out.push('\\');
                }
                out.push(c);
            }
            out
        };
        let mut out = String::from(";FFMETADATA1\n");
        for (k, v) in tags {
            out.push_str(&format!("{}={}\n", esc(k), esc(&v.replace("\r\n", "\n"))));
        }
        out
    }

    /// A front cover (JPEG bytes) as the `METADATA_BLOCK_PICTURE` tag that Opus files carry it in.
    pub fn picture_tag(jpeg: &[u8], (w, h): (u32, u32)) -> String {
        use base64::Engine;
        let mime = b"image/jpeg";
        let mut b = Vec::with_capacity(jpeg.len() + 64);
        let int = |b: &mut Vec<u8>, v: u32| b.extend(v.to_be_bytes());
        int(&mut b, 3);
        int(&mut b, mime.len() as u32);
        b.extend(mime);
        int(&mut b, 0);
        for v in [w, h, 24, 0, jpeg.len() as u32] {
            int(&mut b, v);
        }
        b.extend(jpeg);
        base64::engine::general_purpose::STANDARD.encode(b)
    }

    /// Run an FFmpeg command; its output goes to `log`.
    pub async fn run(inv: &Invocation, log: &Path, cancel: &CancellationToken) -> Result<()> {
        let outcome = process::run(inv, log, cancel, |_| Control::Continue).await?;
        if !outcome.success() {
            bail!("FFmpeg failed: {}. See {}", outcome.last_line.unwrap_or_default(), log.display());
        }
        Ok(())
    }

    /// Run at once, blocking (small jobs: a poster, a probe).
    pub fn run_now(inv: &Invocation) -> Result<()> {
        let out = std::process::Command::new(&inv.program).args(&inv.args).output().context("running FFmpeg (is it installed?)")?;
        if !out.status.success() {
            bail!("FFmpeg failed: {}", String::from_utf8_lossy(&out.stderr).trim());
        }
        Ok(())
    }

    /// The sound's integrated loudness in LUFS (EBU R128), None without sound. H3 makes quiet scenes quiet: a fox in
    /// snow measured -59 LUFS, a scene with music -25 to -33 (docs/video-studio.md), so the studio says when to lift it.
    pub fn loudness(src: &Path) -> Option<f32> {
        loudness_and_peak(src).map(|(l, _)| l)
    }

    /// Integrated loudness (LUFS) and sample peak (dBFS) of a clip's sound.
    pub fn loudness_and_peak(src: &Path) -> Option<(f32, f32)> {
        let out = std::process::Command::new(program("ffmpeg"))
            .args(["-hide_banner", "-nostats", "-i"])
            .arg(src)
            .args(["-vn", "-af", "ebur128=peak=sample", "-f", "null", "-"])
            .output()
            .ok()?;
        let log = String::from_utf8_lossy(&out.stderr);
        Some((parse_loudness(&log)?, parse_peak(&log).unwrap_or(f32::NEG_INFINITY)))
    }

    /// The `Peak:` line of ebur128's summary (with `peak=sample`).
    pub fn parse_peak(log: &str) -> Option<f32> {
        let summary = &log[log.rfind("Summary:")?..];
        let line = summary.lines().find(|l| l.trim_start().starts_with("Peak:"))?;
        line.trim_start().trim_start_matches("Peak:").trim().trim_end_matches("dBFS").trim().parse().ok()
    }

    /// The gain (dB) that brings a sound at `now` LUFS with peaks at `peak` dBFS to `target`, keeping the peaks under
    /// -1 dBFS (then it stays quieter), as Music's loudness does.
    pub fn level_gain(now: f32, peak: f32, target: f32) -> f64 {
        let gain = (target - now) as f64;
        if peak.is_finite() { gain.min(-1.0 - peak as f64) } else { gain }
    }

    /// The `I:` line of ebur128's summary.
    pub fn parse_loudness(log: &str) -> Option<f32> {
        let summary = &log[log.rfind("Summary:")?..];
        let line = summary.lines().find(|l| l.trim_start().starts_with("I:"))?;
        line.trim_start().trim_start_matches("I:").trim().trim_end_matches("LUFS").trim().parse().ok()
    }

    /// What a clip is.
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct Probe {
        pub width: u32,
        pub height: u32,
        pub seconds: f64,
        pub fps: f64,
        pub frames: u32,
        pub has_sound: bool,
    }

    /// ffprobe's view of a clip.
    pub fn probe(src: &Path) -> Result<Probe> {
        parse_probe(&probe_json(src)?)
    }

    /// Everything ffprobe says about a file's streams and container.
    pub fn probe_json(src: &Path) -> Result<serde_json::Value> {
        let out = std::process::Command::new(program("ffprobe"))
            .args(["-v", "error", "-print_format", "json", "-show_streams", "-show_format"])
            .arg(src)
            .output()
            .context("running ffprobe (is FFmpeg installed?)")?;
        if !out.status.success() {
            bail!("ffprobe couldn't read {}: {}", src.display(), String::from_utf8_lossy(&out.stderr).trim());
        }
        Ok(serde_json::from_slice(&out.stdout)?)
    }

    /// Whether `src` (an audio-only file or a video container) carries at least one audio stream.
    pub fn has_audio(src: &Path) -> bool {
        probe_json(src).ok().is_some_and(|v| json_has_audio(&v))
    }

    /// Whether an `ffprobe` JSON object lists at least one audio stream.
    pub fn json_has_audio(v: &serde_json::Value) -> bool {
        v["streams"].as_array().is_some_and(|s| s.iter().any(|s| s["codec_type"] == "audio"))
    }

    /// How long a sound file, or a video's sound, plays.
    pub fn sound_seconds(src: &Path) -> Result<f64> {
        let v = probe_json(src)?;
        let sound = v["streams"].as_array().and_then(|s| s.iter().find(|s| s["codec_type"] == "audio"));
        let sound = sound.with_context(|| format!("{} has no sound", src.display()))?;
        [&sound["duration"], &v["format"]["duration"]]
            .iter()
            .find_map(|d| d.as_str()?.parse().ok())
            .filter(|s| *s > 0.0)
            .with_context(|| format!("{} has no length", src.display()))
    }

    pub fn parse_probe(v: &serde_json::Value) -> Result<Probe> {
        let streams = v["streams"].as_array().context("ffprobe: no streams")?;
        let video = streams.iter().find(|s| s["codec_type"] == "video").context("no video in the file")?;
        let rate = |s: &str| s.split_once('/').and_then(|(a, b)| Some(a.parse::<f64>().ok()? / b.parse::<f64>().ok()?.max(1e-9)));
        let fps = video["avg_frame_rate"].as_str().and_then(rate).filter(|f| f.is_finite() && *f > 0.0).unwrap_or(FPS as f64);
        let seconds = v["format"]["duration"]
            .as_str()
            .and_then(|d| d.parse().ok())
            .or_else(|| video["duration"].as_str().and_then(|d| d.parse().ok()))
            .unwrap_or(0.0);
        let frames = video["nb_frames"].as_str().and_then(|n| n.parse().ok()).unwrap_or((seconds * fps).round() as u32);
        Ok(Probe {
            width: video["width"].as_u64().unwrap_or(0) as u32,
            height: video["height"].as_u64().unwrap_or(0) as u32,
            seconds,
            fps,
            frames,
            has_sound: streams.iter().any(|s| s["codec_type"] == "audio"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extend_draws_in_h3s_range() {
        assert_eq!(extend_size(864, 480), (864, 480));
        assert_eq!(extend_size(1376, 768), (1376, 768));
        let (w, h) = extend_size(1080, 1920);
        assert_eq!(w, 768);
        assert!((1344..=1376).contains(&h) && h % 32 == 0, "{h}");
        assert_eq!(extend_size(2560, 1440).1, 768);
        assert_eq!(extend_size(320, 240).1, 480);
    }

    #[test]
    fn edit_keeps_a_clips_length_and_shape() {
        assert_eq!([24, 56, 57, 90, 124, 144, 360, 362].map(edit_frames), [56, 56, 73, 90, 124, 158, 362, 362]);
        let can = |w, h, n| editable(w, h, n, 0).is_ok();
        assert!(can(864, 480, 362) && can(1920, 1080, 362) && !can(864, 480, 363) && !can(864, 480, 10));
        assert!(!can(2560, 1080, 362) && can(2560, 1080, 240), "very wide clips: shorter");
        let own = |w, h| EditSize { drawn: (w, h), kept: (w, h) };
        assert_eq!(edit_size(864, 480, 124, 0, 480), own(864, 480));
        assert_eq!(edit_size(1376, 768, 124, 0, 768), own(1376, 768));
        assert_eq!(edit_size(1376, 768, 124, 0, 480), EditSize { drawn: (864, 480), kept: (860, 480) });
        assert_eq!(edit_size(1080, 1920, 124, 0, 768), EditSize { drawn: (768, 1376), kept: (768, 1366) });
        assert_eq!(edit_size(1280, 720, 124, 0, 768), EditSize { drawn: (1280, 736), kept: (1280, 720) });
        assert_eq!(edit_size(320, 240, 124, 0, 768).drawn, (640, 480));
        // A long clip is drawn at 480.
        assert_eq!(edit_size(1376, 768, 144, 0, 768).drawn, (864, 480));
    }

    #[test]
    fn edit_times_are_near_the_measured_ones() {
        // docs/video-studio.md#edit: size, frames, pictures, steps, Fast, seconds.
        for (w, h, n, p, steps, fast, took) in [
            (480, 480, 90, 1, 8, true, 193.0),
            (864, 480, 90, 0, 8, true, 422.0),
            (864, 480, 90, 0, 30, false, 1053.0),
            (864, 480, 124, 0, 8, true, 589.0),
            (1376, 768, 124, 0, 2, false, 930.0),
            (864, 480, 362, 0, 2, false, 2422.0),
        ] {
            let est = edit_estimate_seconds(w, h, n, p, steps, fast);
            assert!((est / took - 1.0).abs() < 0.2, "{w}×{h} × {n}: {est:.0} s, took {took}");
        }
    }

    #[test]
    fn reference_clips_fit_sd_cpp() {
        assert_eq!(ref_clip_size(864, 480, 124), None);
        for (w, h, n) in [(1376, 768, 124), (864, 480, 362), (1080, 1920, 240)] {
            let (a, b) = ref_clip_size(w, h, n).expect("too large as it is");
            assert!(a as u64 * b as u64 * 3 * (n as u64) < 256 << 20 && a % 2 == 0 && b % 2 == 0);
            assert!((a as f64 / b as f64 - w as f64 / h as f64).abs() < 0.02);
        }
    }

    #[test]
    fn only_clips_like_ours_are_copied_as_they_are() {
        let clip = |fps: &str, codec: &str, side: serde_json::Value| {
            serde_json::json!({
                "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "tags": {"comment": "AI-generated with MiniMax H3. a fox"}},
                "streams": [
                    {"codec_type": "video", "codec_name": codec, "pix_fmt": "yuv420p", "avg_frame_rate": fps, "r_frame_rate": fps,
                     "width": 864, "height": 480, "sample_aspect_ratio": "1:1", "side_data_list": side},
                    {"codec_type": "audio", "codec_name": "aac"}
                ]
            })
        };
        let none = serde_json::json!([]);
        assert!(ffmpeg::as_kept(&clip("24/1", "h264", none.clone())));
        assert!(!ffmpeg::as_kept(&clip("30/1", "h264", none.clone())));
        assert!(!ffmpeg::as_kept(&clip("24/1", "hevc", none.clone())));
        assert!(!ffmpeg::as_kept(&clip("24/1", "h264", serde_json::json!([{"rotation": -90}]))), "a phone's upright clip");
        assert!(ffmpeg::comment(&clip("24/1", "h264", none)).unwrap().starts_with("AI-generated"));
    }

    #[test]
    fn clip_parts_load_in_sd_cpp() {
        // 1376×768: 84 frames fit in 256 MiB; the lighthouse (90) in two halves, 5 s (124) in two, 15 s (361) in five.
        assert_eq!(clip_parts(1376, 768, 90), vec![(0, 45), (45, 45)]);
        assert_eq!(clip_parts(1376, 768, 124), vec![(0, 62), (62, 62)]);
        let p = clip_parts(1376, 768, 361);
        assert_eq!(p.iter().map(|&(_, c)| c).sum::<u32>(), 361);
        assert!(p.iter().all(|&(_, c)| c <= 83), "{p:?}");
        // 480p clips up to 9 s in one.
        assert_eq!(clip_parts(864, 480, 124), vec![(0, 124)]);
    }

    #[test]
    fn upscale_estimate_matches_the_spike() {
        // The lighthouse, 90 frames, 2 steps: 2926 s at 1440p, 1431 s at 1080p (one slow step there).
        let k = upscale_estimate_seconds(1376, 768, 2560, 1440, 90, 2);
        assert!((2700.0..3200.0).contains(&k), "{k}");
        let f = upscale_estimate_seconds(1376, 768, 1920, 1088, 90, 2);
        assert!((1100.0..1600.0).contains(&f), "{f}");
    }

    #[test]
    fn quick_reads_every_frame_once() {
        // Keyframes 0, 15, …, 75, 89: six stretches, the last one frame shorter.
        let (s, group) = quick_stretches(1376, 768, 90);
        assert_eq!((s.len(), s[0], s[1], s[5], group), (6, (0, 16), (15, 16), (75, 15), 4));
        assert_eq!(quick_stretches(864, 480, 91).0.last(), Some(&(75, 16)));
        assert_eq!(quick_stretches(864, 480, 92).0.last(), Some(&(90, 2)));
        for frames in [2, 15, 16, 17, 124, 361] {
            let (s, _) = quick_stretches(864, 480, frames);
            // Without the shared first frame of every stretch after the first, each frame comes once.
            assert_eq!(s.iter().map(|(_, c)| c - 1).sum::<u32>() + 1, frames, "{frames}");
        }
        assert_eq!(quick_size(864, 480, None), (1728, 960));
        assert_eq!(quick_size(1376, 768, Some(1440)), (2560, 1440));
        assert_eq!(quick_size(1376, 768, Some(1080)), (1920, 1088));
        // The spike's two runs (141 s and 59 s), within a third.
        assert!((quick_estimate_seconds(1376, 768, 90) / 141.0 - 1.0).abs() < 0.33);
        assert!((quick_estimate_seconds(864, 480, 124) / 59.0 - 1.0).abs() < 0.33);
        assert_eq!(DglValue::Ints(vec![0, 4]).literal(), "[0, 4]");
        assert!(
            ["keyframes_path", "stretch_paths", "stretches", "groups", "group_size", "output_path"].iter().all(|v| QUICK_DGL.contains(v))
        );
    }

    #[test]
    fn scaled_size_keeps_the_shape() {
        // 480p × 1.6 as before: no limit reached.
        assert_eq!(scaled_size(864, 480, 1.6), (1376, 768));
        // 768p × 2 used to become 2048×1536 (4:3); now the factor shrinks for both sides.
        let (w, h) = scaled_size(1376, 768, 2.0);
        assert_eq!(w, MAX_SIDE);
        assert!(((w as f32 / h as f32) - 1376.0 / 768.0).abs() < 0.03, "{w}×{h}");
        // Upright clips too.
        let (w, h) = scaled_size(768, 1376, 2.0);
        assert_eq!(h, MAX_SIDE);
        assert!(((h as f32 / w as f32) - 1376.0 / 768.0).abs() < 0.03, "{w}×{h}");
    }

    fn files() -> H3Files {
        H3Files {
            transformer: "/m/t.gguf".into(),
            encoder: "/m/e.gguf".into(),
            vae: "/m/v.safetensors".into(),
            audio_vae: "/m/a.safetensors".into(),
        }
    }

    fn args(inv: &Invocation) -> Vec<String> {
        inv.args.iter().map(|a| a.to_string_lossy().into_owned()).collect()
    }

    fn value(a: &[String], flag: &str) -> Option<String> {
        a.iter().position(|x| x == flag).map(|i| a[i + 1].clone())
    }

    #[test]
    fn attention_groups_stay_short() {
        // sd.cpp's own count for the run that reset the GPU (its attention's shape in the Vulkan timings).
        let pic = Conditions { pictures: 1, ..Default::default() };
        assert_eq!(h3_rows(1408, 768, 124, 1) + 25.0, 41_623.0);
        // sd.cpp's split for a budget at `rows`.
        let heads_at = |b: f32, rows: f64| (b as f64 * (1u64 << 30) as f64 / (128.0 * 4.0 * rows)).floor();
        let secs = |heads: f64, rows: f64| heads * 0.88 / 14.0 * (rows / 41_623.0).powi(2);
        // Full size with a start picture: under 0.5 s a group, with short words and with long ones.
        let b = attn_budget(1408, 768, 124, pic).expect("full size is split");
        for words in [25.0, 1000.0] {
            let rows = h3_rows(1408, 768, 124, 1) + words;
            let h = heads_at(b, rows);
            assert!((1.0..=8.0).contains(&h) && secs(h, rows) <= 0.5, "{h} heads, {} s", secs(h, rows));
        }
        // The old budget there: 37 heads, over amdgpu's 2 s.
        assert_eq!(heads_at(0.735, 41_623.0), 37.0);
        assert!(secs(37.0, 41_623.0) > 2.0);
        // Small runs keep sd.cpp's default; 15 s at 480 is split.
        assert_eq!(attn_budget(480, 480, 90, Conditions::default()), None);
        assert!(attn_budget(864, 480, frames_for(15.0), Conditions::default()).is_some());
        // Long sequences keep two heads a group (one overflows sd.cpp's graph) and still stay under 2 s.
        for (w, h, frames, c) in [
            (864, 480, 362, Conditions { videos: 1, ..Default::default() }),
            (1376, 768, 124, Conditions { videos: 1, ..Default::default() }),
        ] {
            let most = most_rows(w, h, frames, c);
            let heads = heads_at(attn_budget(w, h, frames, c).expect("split"), most);
            assert!(most <= MAX_EDIT_ROWS && heads >= 2.0 && secs(heads, most) < 1.3, "{w}×{h}×{frames}: {heads} at {most}");
        }
        let r = VideoRequest { width: 864, height: 480, frames: 90, ..Default::default() };
        let with = |s: Option<Hires>| {
            args(&command(Path::new("sd"), &files(), &VideoRequest { hires: s, ..r.clone() }, Path::new("/o.avi"), None, ""))
        };
        assert!(!with(None).contains(&"--model-args".to_string()));
        let s = Hires { width: 1376, height: 768, steps: 4, strength: 0.4, upscaler_dir: "/u".into(), upscaler: "up".into() };
        assert!(with(Some(s)).iter().any(|a| a.starts_with("minimax_h3_attn_chunk_budget=")), "the larger pass decides");
    }

    #[test]
    fn extend_draws_at_a_size_it_keeps() {
        // The form asks for the time with the size it will draw at, the run with the clip's own: the same answer.
        for (w, h) in [(864, 480), (480, 864), (1376, 768), (1920, 1080), (640, 360), (2560, 1440), (1000, 1000), (300, 900)] {
            let once = extend_size(w, h);
            assert_eq!(extend_size(once.0, once.1), once, "{w}×{h}");
        }
    }

    #[test]
    fn estimate_matches_the_spike() {
        // Measured on the RX 9070 at 864×480 × 124 (docs/video-studio.md#fast-is-hyperflow-h3-flash): HyperFlow 6 113–124 s, Full 30 ~9.5
        // min, HyperFlow 6 with the second pass to 1376×768 465 s.
        assert!((estimate_seconds(864, 480, 124, 6, true, None) - 119.0).abs() < 15.0);
        assert!((estimate_seconds(864, 480, 124, 30, false, None) - 570.0).abs() < 40.0);
        assert!((estimate_seconds(864, 480, 124, 6, true, Some((1376, 768))) - 465.0).abs() < 60.0);
    }

    #[test]
    fn reads_the_loudness_summary() {
        let log = "[Parsed_ebur128_0] t: 5.0 M: -59.1\n[Parsed_ebur128_0 @ 0x1] Summary:\n\n  Integrated loudness:\n    I:         -59.2 LUFS\n    Threshold: -69.5 LUFS\n";
        assert_eq!(ffmpeg::parse_loudness(log), Some(-59.2));
        assert_eq!(ffmpeg::parse_loudness("no sound"), None);
    }

    #[test]
    fn frames_follow_the_grid() {
        assert_eq!(frames_for(5.0), 124, "5 s = 5 + 17·7");
        assert_eq!(frames_for(10.0), 243);
        assert_eq!(frames_for(1.0), frames_for(MIN_SECONDS), "never under 4 s");
        assert_eq!(frames_for(60.0), 362, "never over 15 s");
        for s in [4.0, 6.5, 8.0, 12.0, 15.0] {
            assert_eq!((frames_for(s) - 5) % 17, 0);
        }
        assert_eq!(size_for("16:9", 480), (864, 480));
        assert_eq!(size_for("9:16", 768), (768, 1376));
        assert_eq!(size_for("1:1", 768), (768, 768));
    }

    #[test]
    fn command_for_words_with_fast_and_sound() {
        let req = VideoRequest { prompt: "a fox in snow".into(), ..Default::default() };
        let a =
            args(&command(Path::new("/usr/bin/sd-cli"), &files(), &req, Path::new("/o/v.avi"), Some(Path::new("/l")), "<lora:l0:1.00>"));
        assert_eq!(value(&a, "-M").as_deref(), Some("vid_gen"));
        assert_eq!(value(&a, "-p").as_deref(), Some("a fox in snow<lora:l0:1.00>"));
        assert_eq!(value(&a, "--audio-vae").as_deref(), Some("/m/a.safetensors"));
        assert_eq!(value(&a, "--video-frames").as_deref(), Some("124"));
        assert_eq!(value(&a, "--steps").as_deref(), Some("6"));
        // HyperFlow's schedule holds its shift: none passed (sd.cpp keeps 12 and maps the sound to 3).
        assert_eq!(value(&a, "--flow-shift"), None);
        assert_eq!(value(&a, "--lora-model-dir").as_deref(), Some("/l"));
        let flash = VideoRequest { sigmas: artlab_core::model_sets::hyperflow_sigmas(6).unwrap().to_vec(), ..req.clone() };
        let b = args(&command(Path::new("sd-cli"), &files(), &flash, Path::new("o.avi"), None, ""));
        assert_eq!(value(&b, "--sigmas").as_deref(), Some("1,0.98265594,0.9146426,0.6747557,0.38522375,0.15905534,0"));
        assert_eq!(a.last().map(String::as_str), Some("-v"));
        assert!(!a.contains(&"-i".to_string()) && !a.contains(&"--hires".to_string()));
    }

    #[test]
    fn keyframes_references_silence_and_hires() {
        let req = VideoRequest {
            prompt: "loop".into(),
            steer: Steer::Keyframes { start: Some("/p/a.png".into()), end: Some("/p/a.png".into()) },
            silent: true,
            hires: Some(Hires {
                width: 1280,
                height: 736,
                steps: 4,
                strength: 0.4,
                upscaler_dir: "/u".into(),
                upscaler: "up.safetensors".into(),
            }),
            ..Default::default()
        };
        let a = args(&command(Path::new("sd-cli"), &files(), &req, Path::new("o.avi"), None, ""));
        assert_eq!(value(&a, "-i").as_deref(), Some("/p/a.png"));
        assert_eq!(value(&a, "--end-img").as_deref(), Some("/p/a.png"));
        assert!(!a.contains(&"--audio-vae".to_string()), "silent");
        assert_eq!(value(&a, "--hires-width").as_deref(), Some("1280"));
        assert_eq!(value(&a, "--hires-upscaler").as_deref(), Some("up"));
        let refs = VideoRequest {
            prompt: "<Picture 1> walks".into(),
            steer: Steer::References { pictures: vec!["/p/k.png".into()], videos: vec![], sounds: vec!["/s/song.wav".into()] },
            ..Default::default()
        };
        let a = args(&command(Path::new("sd-cli"), &files(), &refs, Path::new("o.avi"), None, ""));
        assert_eq!(value(&a, "-r").as_deref(), Some("/p/k.png"));
        assert_eq!(value(&a, "--ref-audio").as_deref(), Some("/s/song.wav"));
        assert!(check(&refs).is_ok());
        let empty = VideoRequest {
            prompt: "x".into(),
            steer: Steer::References { pictures: vec![], videos: vec![], sounds: vec![] },
            ..Default::default()
        };
        assert!(check(&empty).is_err());
        assert!(check(&VideoRequest::default()).is_err(), "no words");
    }

    #[test]
    fn dgl_args_are_literals() {
        let inv = dgl_command(
            Path::new("sd-cli"),
            Path::new("/s/x.dgl"),
            &files(),
            &[("/l/a b.safetensors".into(), 0.5)],
            &[("prompt", DglValue::Text("say \"hi\"".into())), ("frames", DglValue::Int(124))],
        );
        let a = args(&inv);
        // Strings as they are (sd-cli quotes them), lists and numbers as DGL literals.
        assert!(a.contains(&"model_path=/m/t.gguf".to_string()));
        assert!(a.contains(&r#"lora_paths=["/l/a b.safetensors"]"#.to_string()));
        assert!(a.contains(&"lora_strengths=[0.5]".to_string()));
        assert!(a.contains(&r#"prompt=say "hi""#.to_string()));
        assert!(a.contains(&"frames=124".to_string()));
        assert_eq!(DglValue::Num(6.0).literal(), "6.0");
        assert_eq!(DglValue::Nums(vec![1.0, 0.75]).literal(), "[1.0, 0.75]");
        assert!(UPSCALE_DGL.contains("target_width") && UPSCALE_DGL.contains("source_parts") && UPSCALE_DGL.contains("sigma_list"));
    }

    #[test]
    fn progress_runs_forward_through_two_passes() {
        let mut p = VideoProgress::new(Passes::WithUpscale);
        let a = p.feed("  |=====>     | 4/8 -  50.1s/it").unwrap();
        assert!(a.phase.starts_with("Making the video") && (a.fraction.unwrap() - 0.35).abs() < 1e-3, "{a:?}");
        p.feed("  |==========| 8/8 -  50.1s/it");
        let b = p.feed("  |==>        | 1/4 -  90.0s/it").unwrap();
        assert!(b.phase.starts_with("Upscaling"), "{b:?}");
        assert!(b.fraction.unwrap() > 0.6);
        let mut q = VideoProgress::new(Passes::One);
        assert!((q.feed("  |=====>     | 8/8 -  50.1s/it").unwrap().fraction.unwrap() - 0.9).abs() < 1e-3);
        let mut s = VideoProgress::new(Passes::UpscaleOnly);
        assert!(s.feed("  |==>        | 1/4 -  90.0s/it").unwrap().phase.starts_with("Upscaling"));
        let mut k = VideoProgress::new(Passes::Quick(2));
        assert!(k.feed("  |==========| 1/1 -  3.0s/it").is_none());
        assert_eq!(k.feed("[I] sample completed in 3.94 s --- executor.cpp:22").unwrap().phase, "Upscaling, part 1/2");
        assert_eq!(k.feed("[I] relayvsr::decode completed in 17.9 s --- executor.cpp:22").unwrap().phase, "Upscaling, part 2/2");
        assert!((k.feed("[I] relayvsr::decode completed in 17.9 s").unwrap().fraction.unwrap() - 0.9).abs() < 1e-3);
    }

    #[test]
    fn links_loras_and_tags_the_prompt() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("turbo.safetensors");
        std::fs::write(&a, b"x").unwrap();
        let tags = link_loras(&[(a.clone(), 1.0), (a, 0.6)], &dir.path().join("loras")).unwrap();
        assert_eq!(tags, "<lora:l0:1.00><lora:l1:0.60>");
        assert!(dir.path().join("loras/l1.safetensors").exists());
    }

    /// Finish's FFmpeg recipes on a made-up clip (FFmpeg's test pattern and a tone); skipped without FFmpeg.
    #[test]
    fn finish_recipes_run_in_ffmpeg() {
        use ffmpeg::{FinishSpec, Soundtrack};
        if !ffmpeg::available() {
            eprintln!("no FFmpeg: skipped");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let clip = dir.path().join("clip.mp4");
        let tone = dir.path().join("tone.wav");
        let make = |args: &[&str], out: &Path| {
            let inv = Invocation::new(ffmpeg::program("ffmpeg")).args(["-hide_banner", "-loglevel", "error", "-y"]).args(args).arg(out);
            ffmpeg::run_now(&inv).unwrap();
        };
        make(
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x192:rate=24:duration=5",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=5",
                "-shortest",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
            ],
            &clip,
        );
        make(&["-f", "lavfi", "-i", "sine=frequency=220:duration=2"], &tone);
        let meta = ffmpeg::metadata("test", "a test");
        let cases = [
            (FinishSpec { trim: Some((0.5, 4.5)), loop_xfade: Some(1.0), ..Default::default() }, 3.0, true),
            (
                FinishSpec {
                    fade_in: 0.5,
                    fade_out: 1.0,
                    soundtrack: Soundtrack::Replace(tone.clone()),
                    loudness: Some(-16.0),
                    ..Default::default()
                },
                5.0,
                true,
            ),
            (FinishSpec { soundtrack: Soundtrack::Mix(tone.clone(), 0.5), ..Default::default() }, 5.0, true),
            (FinishSpec { soundtrack: Soundtrack::Mute, trim: Some((1.0, 3.0)), ..Default::default() }, 2.0, false),
        ];
        for (i, (spec, want, sound)) in cases.iter().enumerate() {
            spec.check(5.0, true).unwrap();
            assert!((spec.seconds(5.0) - want).abs() < 1e-6);
            let out = dir.path().join(format!("out{i}.mp4"));
            ffmpeg::run_now(&ffmpeg::finish(&clip, 5.0, true, spec, None, &out, &meta)).unwrap_or_else(|e| panic!("case {i}: {e}"));
            let p = ffmpeg::probe(&out).unwrap();
            assert!((p.seconds - want).abs() < 0.15, "case {i}: {} s, wanted {want}", p.seconds);
            assert_eq!(p.has_sound, *sound, "case {i}");
            assert_eq!((p.width, p.height), (320, 192));
        }
        // Loudness: the first run measured, the second at the gain that reaches the target (the tone peaks low enough).
        let spec = &cases[1].0;
        let (now, peak) = ffmpeg::loudness_and_peak(&dir.path().join("out1.mp4")).unwrap();
        let gain = ffmpeg::level_gain(now, peak, -16.0);
        let out = dir.path().join("level.mp4");
        ffmpeg::run_now(&ffmpeg::finish(&clip, 5.0, true, spec, Some(gain), &out, &meta)).unwrap();
        let reached = ffmpeg::loudness(&out).unwrap();
        assert!((reached + 16.0).abs() < 0.5, "{now} LUFS + {gain:.1} dB reached {reached}");
        assert_eq!(ffmpeg::level_gain(-30.0, -3.0, -14.0), 2.0, "the peaks keep it quieter");
        assert_eq!(ffmpeg::level_gain(-30.0, -20.0, -14.0), 16.0);
        // Extend's join: a new part as sd.cpp writes it (MJPEG + 32 kHz PCM), at another size; its first frame left out.
        let part = dir.path().join("part.avi");
        make(
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=352x192:rate=24:duration=3",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=330:duration=3:sample_rate=32000",
                "-shortest",
                "-c:v",
                "mjpeg",
                "-c:a",
                "pcm_s16le",
            ],
            &part,
        );
        for sound in [true, false] {
            let joined = dir.path().join(format!("joined-{sound}.mp4"));
            ffmpeg::run_now(&ffmpeg::join_continuing(&clip, 5.0, &part, (320, 192), sound, &joined, &meta))
                .unwrap_or_else(|e| panic!("sound {sound}: {e}"));
            let p = ffmpeg::probe(&joined).unwrap();
            assert!((p.seconds - (8.0 - 1.0 / 24.0)).abs() < 0.1, "sound {sound}: {} s", p.seconds);
            assert_eq!((p.width, p.height, p.has_sound), (320, 192, sound));
        }
        // Edit: the source as frames, padded to H3's count, and its sound; the result back at the clip's own length with
        // its own sound.
        let given = dir.path().join("given");
        std::fs::create_dir_all(&given).unwrap();
        ffmpeg::run_now(&ffmpeg::edit_source(&clip, (352, 192), 124, &given)).unwrap();
        assert_eq!(std::fs::read_dir(&given).unwrap().count(), 124);
        assert_eq!(ffmpeg::probe(&given.join("frame-0124.png")).map(|p| (p.width, p.height)).unwrap(), (352, 192));
        let wav = dir.path().join("given.wav");
        ffmpeg::run_now(&ffmpeg::edit_source_sound(&clip, 124, &wav)).unwrap();
        let samples = (std::fs::metadata(&wav).unwrap().len() / 4) as i64;
        assert!((samples - 124 * 2000).abs() < 100, "48 kHz stereo for 124 frames: {samples}");
        for sound in [true, false] {
            let back = dir.path().join(format!("edited-{sound}.mp4"));
            let sound_of = sound.then_some(clip.as_path());
            ffmpeg::run_now(&ffmpeg::edited(&dir.path().join("joined-false.mp4"), sound_of, (320, 192), 120, &back, &meta)).unwrap();
            let p = ffmpeg::probe(&back).unwrap();
            assert_eq!((p.width, p.height, p.frames, p.has_sound), (320, 192, 120, sound));
            assert!((p.seconds - 5.0).abs() < 0.05, "{}", p.seconds);
            if sound {
                let packets = |f: &Path| {
                    let mut cmd = std::process::Command::new(ffmpeg::program("ffmpeg"));
                    cmd.args(["-v", "error", "-i"]).arg(f).args(["-map", "0:a", "-c", "copy", "-f", "md5", "-"]);
                    cmd.output().unwrap().stdout
                };
                assert_eq!(packets(&back), packets(&clip), "the sound is the clip's, bit for bit");
            }
        }
        // Quick upscale: the keyframes, and the stretches (stand-ins at twice the size, a little brighter) joined again
        // with every frame once, the clip's own brightness and its sound untouched.
        let keys = dir.path().join("keys.avi");
        ffmpeg::run_now(&ffmpeg::quick_keyframes(&clip, 120, &keys)).unwrap();
        assert_eq!(ffmpeg::probe(&keys).unwrap().frames, 9, "0, 15, … 105 and 119");
        let mut list = String::new();
        for (k, (first, count)) in quick_stretches(320, 192, 120).0.into_iter().enumerate() {
            let p = dir.path().join(format!("stretch-{k}.avi"));
            let vf = format!("trim=start_frame={first}:end_frame={},setpts=PTS-STARTPTS,scale=640:384,eq=brightness=0.03", first + count);
            make(&["-i", clip.to_str().unwrap(), "-vf", &vf, "-an", "-c:v", "mjpeg", "-q:v", "1"], &p);
            list += &format!("file '{}'\n", p.display());
        }
        let names = dir.path().join("stretches.txt");
        std::fs::write(&names, list).unwrap();
        let quick = dir.path().join("quick.mp4");
        ffmpeg::run_now(&ffmpeg::quick_join(&names, &clip, (320, 192), (480, 288), &quick, &meta)).unwrap();
        let p = ffmpeg::probe(&quick).unwrap();
        assert_eq!((p.width, p.height, p.frames, p.has_sound), (480, 288, 120, true));
        let luma = |f: &Path| {
            let lavfi = format!("movie={},select='eq(n,100)',signalstats", f.display());
            let mut cmd = std::process::Command::new(ffmpeg::program("ffprobe"));
            cmd.args(["-v", "error", "-f", "lavfi", "-i", &lavfi, "-show_entries", "frame_tags=lavfi.signalstats.YAVG", "-of", "csv=p=0"]);
            String::from_utf8(cmd.output().unwrap().stdout).unwrap().trim().parse::<f64>().unwrap()
        };
        assert!((luma(&quick) - luma(&clip)).abs() < 1.5, "{} against {}", luma(&quick), luma(&clip));
        let small = dir.path().join("small.mp4");
        ffmpeg::run_now(&ffmpeg::smaller_clip(&clip, (160, 96), &small)).unwrap();
        assert_eq!(ffmpeg::probe(&small).map(|p| (p.width, p.has_sound)).unwrap(), (160, true));
        let poster = dir.path().join("last.jpg");
        ffmpeg::run_now(&ffmpeg::frame(&clip, None, &poster)).unwrap();
        assert!(poster.is_file());
        assert!(FinishSpec { loop_xfade: Some(1.0), fade_in: 1.0, ..Default::default() }.check(5.0, true).is_err());
        assert!(FinishSpec::default().check(5.0, true).is_err());
    }

    #[test]
    fn reads_ffprobe() {
        let v = serde_json::json!({
            "streams": [
                {"codec_type": "video", "width": 864, "height": 480, "avg_frame_rate": "24/1", "nb_frames": "124"},
                {"codec_type": "audio"}
            ],
            "format": {"duration": "5.166667"}
        });
        let p = ffmpeg::parse_probe(&v).unwrap();
        assert_eq!((p.width, p.height, p.frames, p.has_sound), (864, 480, 124, true));
        assert!((p.seconds - 5.1667).abs() < 1e-3 && (p.fps - 24.0).abs() < 1e-9);
        assert!(ffmpeg::json_has_audio(&v));

        // Audio-only files (e.g. WAV/MP3 music tracks) have no video stream: parse_probe fails, json_has_audio succeeds.
        let audio_only = serde_json::json!({
            "streams": [{"codec_type": "audio", "sample_rate": "48000"}],
            "format": {"duration": "12.0"}
        });
        assert!(ffmpeg::parse_probe(&audio_only).is_err());
        assert!(ffmpeg::json_has_audio(&audio_only));

        let silent_video = serde_json::json!({
            "streams": [{"codec_type": "video", "width": 320, "height": 180}],
            "format": {"duration": "2.0"}
        });
        assert!(!ffmpeg::json_has_audio(&silent_video));
    }
}
