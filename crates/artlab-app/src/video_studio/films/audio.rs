//! Live multi-track audio mixer for Video › Films preview playback (docs/video-studio.md#films).
//!
//! Decodes WAV music/audio directly (and extracts audio from video or non-WAV files asynchronously via
//! [`crate::video_studio::frames::sound_ready`]) on a bounded background thread, converts to 48 kHz stereo,
//! and streams a real-time mix through `rodio` honoring per-track Mute/Solo/Volume, per-clip gain, fades,
//! stereo pan, looping, and smooth auto-ducking under dialogue.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use artlab_core::sound::Sound;
use bevy_egui::egui;

use crate::video_studio::frames::{self, SoundStatus};

pub(crate) const MIX_RATE: u32 = 48_000;
const MIX_CHANNELS: u16 = 2;
/// How often the audio source checks for live mix updates (256 frames ≈ 5.3 ms at 48 kHz).
const REFRESH_STRIDE: u64 = 256;
/// Maximum number of decoded stereo clips kept in memory at once.
const MAX_CACHED_CLIPS: usize = 32;
/// Auto-duck gain when dialogue/voice is active (~ -10 dB).
const DUCK_GAIN: f32 = 0.32;
/// Smooth per-frame envelope step for auto-ducking (~85 ms ramp at 48 kHz).
const DUCK_STEP: f32 = 0.00025;

/// One active audio clip on the film timeline (embedded shot audio or an audio-track clip).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AudioClipSpec {
    pub path: PathBuf,
    pub start: f64,
    pub duration: f64,
    pub trim_in: f64,
    pub volume: f32,
    pub fade_in: f64,
    pub fade_out: f64,
    pub pan: f32,
    pub looped: bool,
    pub duck: bool,
    /// True for clips that trigger auto-ducking on `duck == true` clips (V1 shot audio, A1 voices/dialogue).
    pub is_voice: bool,
}

/// Shared playback status polled by the UI thread each frame.
#[derive(Debug, Clone, Default)]
pub(crate) struct FilmAudioState {
    pub playing: bool,
    /// True while the `rodio` device sink is actively driving `pos`.
    pub driving: bool,
    pub pos: f64,
    /// Generation of the most recent PlayFrom/Seek requested by the UI thread.
    pub want_gen: u64,
    /// Generation most recently acknowledged by the audio worker thread.
    pub ack_gen: u64,
    /// Audio device open error (e.g. headless machine without audio sink), if any.
    pub error: Option<String>,
}

enum Cmd {
    SetPlan { clips: Vec<AudioClipSpec>, watch_paths: Vec<PathBuf>, duration: f64 },
    PlayFrom { at: f64, looping: bool, seq: u64 },
    Pause { seq: u64 },
    Seek { at: f64, seq: u64 },
    Stop { seq: u64 },
    Volume(f32),
    Loop(bool),
}

/// Compact waveform envelope computed off the UI thread from decoded 48 kHz stereo PCM.
#[derive(Debug, Clone)]
pub(crate) struct AudioWave {
    /// Real source audio duration in seconds (`frames / MIX_RATE`).
    pub duration: f64,
    /// Normalized peak amplitude per time bin in `0.0..=1.0` across `[0, duration]`.
    pub peaks: Vec<f32>,
}

impl AudioWave {
    pub(crate) fn from_stereo(stereo: &Stereo48k) -> Self {
        let frames = stereo.frames;
        if frames == 0 {
            return Self { duration: 0.0, peaks: Vec::new() };
        }
        let duration = frames as f64 / MIX_RATE as f64;
        // ~25 bins/sec gives crisp bars across zoomed-in multi-minute tracks while staying compact in RAM.
        let bins = ((duration * 25.0).round() as usize).clamp(64, 8192).min(frames);
        let mut raw = Vec::with_capacity(bins);
        let mut top = 0.05f32;
        for i in 0..bins {
            let a = i * frames / bins;
            let b = ((i + 1) * frames / bins).max(a + 1).min(frames);
            let mut peak = 0.0f32;
            for f in a..b {
                let (l, r) = stereo.frame(f);
                peak = peak.max(l.abs()).max(r.abs());
            }
            top = top.max(peak);
            raw.push(peak);
        }
        let inv = 1.0 / top;
        let peaks = raw.into_iter().map(|p| (p * inv).clamp(0.0, 1.0)).collect();
        Self { duration, peaks }
    }

    /// Peak amplitude in `0.0..=1.0` over source time interval `[t0, t1]` (seconds).
    pub(crate) fn peak_in(&self, t0: f64, t1: f64) -> f32 {
        if self.peaks.is_empty() || self.duration <= 0.0 {
            return 0.0;
        }
        let n = self.peaks.len();
        let a = ((t0.clamp(0.0, self.duration) / self.duration) * n as f64).floor() as usize;
        let b = ((t1.clamp(0.0, self.duration) / self.duration) * n as f64).ceil() as usize;
        let a = a.min(n - 1);
        let b = b.max(a + 1).min(n);
        self.peaks[a..b].iter().copied().fold(0.0f32, f32::max)
    }
}

enum DecodeResult {
    Ready(PathBuf, Arc<Stereo48k>, Arc<AudioWave>),
    Pending(PathBuf),
    Silent(PathBuf),
}

/// Interleaved 48 kHz stereo PCM buffer ready for zero-copy real-time mixing.
#[derive(Debug)]
pub(crate) struct Stereo48k {
    /// Interleaved `[L0, R0, L1, R1, ...]`.
    samples: Vec<f32>,
    frames: usize,
}

impl Stereo48k {
    fn from_sound(sound: &Sound) -> Self {
        let in_ch = sound.channels.max(1) as usize;
        let in_frames = sound.frames();
        if in_frames == 0 || sound.rate == 0 {
            return Self { samples: Vec::new(), frames: 0 };
        }
        // Fast path: already 48 kHz stereo.
        if sound.rate == MIX_RATE && in_ch == 2 {
            return Self { samples: sound.samples.clone(), frames: in_frames };
        }
        let ratio = sound.rate as f64 / MIX_RATE as f64;
        let out_frames = ((in_frames as f64) / ratio).round().max(1.0) as usize;
        let mut out = Vec::with_capacity(out_frames * 2);
        let sample_lr = |f: usize| -> (f32, f32) {
            let f = f.min(in_frames - 1);
            let base = f * in_ch;
            let l = sound.samples[base];
            let r = if in_ch >= 2 { sound.samples[base + 1] } else { l };
            (l, r)
        };
        if sound.rate == MIX_RATE {
            for f in 0..in_frames {
                let (l, r) = sample_lr(f);
                out.push(l);
                out.push(r);
            }
            return Self { samples: out, frames: in_frames };
        }
        for i in 0..out_frames {
            let src_pos = i as f64 * ratio;
            let f0 = (src_pos.floor() as usize).min(in_frames - 1);
            let f1 = (f0 + 1).min(in_frames - 1);
            let frac = (src_pos - f0 as f64) as f32;
            let (l0, r0) = sample_lr(f0);
            let (l1, r1) = sample_lr(f1);
            out.push(l0 + (l1 - l0) * frac);
            out.push(r0 + (r1 - r0) * frac);
        }
        Self { samples: out, frames: out_frames }
    }

    #[inline]
    fn frame(&self, idx: usize) -> (f32, f32) {
        let base = idx * 2;
        (self.samples[base], self.samples[base + 1])
    }
}

#[derive(Clone)]
struct PreparedClip {
    sound: Arc<Stereo48k>,
    start_frame: u64,
    end_frame: u64,
    trim_frame: u64,
    volume: f32,
    fade_in_frames: u64,
    fade_out_frames: u64,
    gain_l: f32,
    gain_r: f32,
    looped: bool,
    duck: bool,
    is_voice: bool,
}

#[derive(Default)]
struct LiveMix {
    clips: Vec<PreparedClip>,
    total_frames: u64,
}

struct SharedMix {
    version: AtomicU64,
    current: Mutex<Arc<LiveMix>>,
}

impl SharedMix {
    fn new() -> Self {
        Self { version: AtomicU64::new(0), current: Mutex::new(Arc::new(LiveMix::default())) }
    }

    fn update(&self, mix: LiveMix) {
        *self.current.lock().unwrap_or_else(|e| e.into_inner()) = Arc::new(mix);
        self.version.fetch_add(1, Ordering::Release);
    }

    fn load(&self) -> (u64, Arc<LiveMix>) {
        let v = self.version.load(Ordering::Acquire);
        let m = self.current.lock().unwrap_or_else(|e| e.into_inner()).clone();
        (v, m)
    }
}

/// Real-time `rodio::Source` mixing all active film clips sample-by-sample at 48 kHz stereo.
struct FilmMixSource {
    shared: Arc<SharedMix>,
    local_ver: u64,
    mix: Arc<LiveMix>,
    frame: u64,
    channel: u8,
    right_sample: f32,
    duck_env: f32,
}

impl FilmMixSource {
    fn new(shared: Arc<SharedMix>, start_secs: f64) -> Self {
        let (local_ver, mix) = shared.load();
        let frame = secs_to_frames(start_secs);
        Self { shared, local_ver, mix, frame, channel: 0, right_sample: 0.0, duck_env: 1.0 }
    }

    fn refresh_if_needed(&mut self) {
        let v = self.shared.version.load(Ordering::Acquire);
        if v != self.local_ver {
            let (nv, nm) = self.shared.load();
            self.local_ver = nv;
            self.mix = nm;
        }
    }

    #[inline]
    fn mix_next_frame(&mut self) -> Option<(f32, f32)> {
        if self.frame.is_multiple_of(REFRESH_STRIDE) {
            self.refresh_if_needed();
        }
        let f = self.frame;
        if f >= self.mix.total_frames {
            return None;
        }
        let mut voice_active = false;
        for c in &self.mix.clips {
            if c.is_voice && f >= c.start_frame && f < c.end_frame && c.volume > 0.005 {
                voice_active = true;
                break;
            }
        }
        let target_duck = if voice_active { DUCK_GAIN } else { 1.0 };
        if self.duck_env < target_duck {
            self.duck_env = (self.duck_env + DUCK_STEP).min(target_duck);
        } else if self.duck_env > target_duck {
            self.duck_env = (self.duck_env - DUCK_STEP).max(target_duck);
        }

        let mut l = 0.0f32;
        let mut r = 0.0f32;
        for c in &self.mix.clips {
            if f < c.start_frame || f >= c.end_frame {
                continue;
            }
            let src_len = c.sound.frames;
            if src_len == 0 {
                continue;
            }
            let rel = f - c.start_frame;
            let raw_idx = c.trim_frame.saturating_add(rel);
            let src_idx = if c.looped {
                (raw_idx as usize) % src_len
            } else if (raw_idx as usize) < src_len {
                raw_idx as usize
            } else {
                continue;
            };
            let mut env = 1.0f32;
            if c.fade_in_frames > 0 && rel < c.fade_in_frames {
                env *= rel as f32 / c.fade_in_frames as f32;
            }
            let rem = c.end_frame - f;
            if c.fade_out_frames > 0 && rem < c.fade_out_frames {
                env *= rem as f32 / c.fade_out_frames as f32;
            }
            if c.duck {
                env *= self.duck_env;
            }
            let g = c.volume * env;
            if g <= 0.0001 {
                continue;
            }
            let (sl, sr) = c.sound.frame(src_idx);
            l += sl * g * c.gain_l;
            r += sr * g * c.gain_r;
        }
        self.frame += 1;
        Some((soft_limit(l), soft_limit(r)))
    }
}

impl Iterator for FilmMixSource {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        if self.channel == 1 {
            self.channel = 0;
            return Some(self.right_sample);
        }
        let (l, r) = self.mix_next_frame()?;
        self.right_sample = r;
        self.channel = 1;
        Some(l)
    }
}

impl rodio::Source for FilmMixSource {
    fn current_span_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> rodio::ChannelCount {
        std::num::NonZero::new(MIX_CHANNELS).unwrap()
    }

    fn sample_rate(&self) -> rodio::SampleRate {
        std::num::NonZero::new(MIX_RATE).unwrap()
    }

    fn total_duration(&self) -> Option<Duration> {
        let rem = self.mix.total_frames.saturating_sub(self.frame);
        Some(Duration::from_secs_f64(rem as f64 / MIX_RATE as f64))
    }

    fn try_seek(&mut self, pos: Duration) -> Result<(), rodio::source::SeekError> {
        self.frame = secs_to_frames(pos.as_secs_f64()).min(self.mix.total_frames);
        self.channel = 0;
        self.right_sample = 0.0;
        Ok(())
    }
}

#[inline]
fn secs_to_frames(secs: f64) -> u64 {
    if !secs.is_finite() || secs <= 0.0 { 0 } else { (secs * MIX_RATE as f64).round() as u64 }
}

/// Smooth soft limiter so summed overlapping tracks don't harsh-clip above ±1.0.
#[inline]
fn soft_limit(x: f32) -> f32 {
    if x.abs() <= 0.95 { x } else { x.tanh() }
}

/// Controller for live multi-track audio playback in Video › Films.
pub(crate) struct FilmAudio {
    tx: mpsc::Sender<Cmd>,
    state: Arc<Mutex<FilmAudioState>>,
    waves: Arc<Mutex<HashMap<PathBuf, Arc<AudioWave>>>>,
    repaint: Arc<Mutex<Option<egui::Context>>>,
    last_plan: Vec<AudioClipSpec>,
    last_watch: Vec<PathBuf>,
    last_duration: f64,
    seq: u64,
}

impl FilmAudio {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        let state = Arc::new(Mutex::new(FilmAudioState::default()));
        let waves = Arc::new(Mutex::new(HashMap::new()));
        let repaint = Arc::new(Mutex::new(None));
        let (s, w, r) = (state.clone(), waves.clone(), repaint.clone());
        std::thread::Builder::new()
            .name("artlab-film-audio".into())
            .spawn(move || worker(rx, s, w, r))
            .expect("a thread for film audio playback");
        Self { tx, state, waves, repaint, last_plan: Vec::new(), last_watch: Vec::new(), last_duration: 0.0, seq: 0 }
    }

    pub fn state(&self) -> FilmAudioState {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Decoded waveform peaks and real source duration for `path`, once ready.
    pub fn wave(&self, path: &Path) -> Option<Arc<AudioWave>> {
        self.waves.lock().unwrap_or_else(|e| e.into_inner()).get(path).cloned()
    }

    /// Update the active timeline audio plan (only notifies the worker when clips, watched paths or duration changed).
    pub fn set_plan(&mut self, clips: Vec<AudioClipSpec>, watch_paths: Vec<PathBuf>, duration: f64, ctx: &egui::Context) {
        {
            let mut slot = self.repaint.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(ctx.clone());
            }
        }
        if clips == self.last_plan && watch_paths == self.last_watch && (duration - self.last_duration).abs() < 1e-4 {
            return;
        }
        self.last_plan = clips.clone();
        self.last_watch = watch_paths.clone();
        self.last_duration = duration;
        self.tx.send(Cmd::SetPlan { clips, watch_paths, duration }).ok();
    }

    pub fn play_from(&mut self, at: f64, looping: bool) {
        self.seq += 1;
        let seq = self.seq;
        {
            let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            s.playing = true;
            s.pos = at;
            s.want_gen = seq;
        }
        self.tx.send(Cmd::PlayFrom { at, looping, seq }).ok();
    }

    pub fn pause(&mut self) {
        self.seq += 1;
        let seq = self.seq;
        {
            let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            s.playing = false;
            s.driving = false;
            s.want_gen = seq;
        }
        self.tx.send(Cmd::Pause { seq }).ok();
    }

    pub fn stop(&mut self) {
        self.seq += 1;
        let seq = self.seq;
        {
            let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            s.playing = false;
            s.driving = false;
            s.pos = 0.0;
            s.want_gen = seq;
        }
        self.tx.send(Cmd::Stop { seq }).ok();
    }

    pub fn seek(&mut self, at: f64) {
        self.seq += 1;
        let seq = self.seq;
        {
            let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            s.pos = at;
            s.want_gen = seq;
        }
        self.tx.send(Cmd::Seek { at, seq }).ok();
    }

    pub fn set_volume(&self, v: f32) {
        self.tx.send(Cmd::Volume(v.clamp(0.0, 1.0))).ok();
    }

    pub fn set_loop(&self, on: bool) {
        self.tx.send(Cmd::Loop(on)).ok();
    }
}

enum CacheEntry {
    Ready(Arc<Stereo48k>),
    Pending(Instant),
    Silent,
}

fn decode_path(path: &Path) -> DecodeResult {
    let is_wav = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    if is_wav {
        return match Sound::read(path) {
            Ok(sound) => {
                let stereo = Arc::new(Stereo48k::from_sound(&sound));
                let wave = Arc::new(AudioWave::from_stereo(&stereo));
                DecodeResult::Ready(path.to_path_buf(), stereo, wave)
            }
            Err(_) => DecodeResult::Silent(path.to_path_buf()),
        };
    }
    match frames::sound_ready(path) {
        SoundStatus::Ready(wav) => match Sound::read(&wav) {
            Ok(sound) => {
                let stereo = Arc::new(Stereo48k::from_sound(&sound));
                let wave = Arc::new(AudioWave::from_stereo(&stereo));
                DecodeResult::Ready(path.to_path_buf(), stereo, wave)
            }
            Err(_) => DecodeResult::Silent(path.to_path_buf()),
        },
        SoundStatus::Pending => DecodeResult::Pending(path.to_path_buf()),
        SoundStatus::Failed => DecodeResult::Silent(path.to_path_buf()),
    }
}

fn rebuild_mix(plan: &[AudioClipSpec], duration: f64, cache: &HashMap<PathBuf, CacheEntry>) -> LiveMix {
    let mut clips = Vec::with_capacity(plan.len());
    for spec in plan {
        let Some(CacheEntry::Ready(sound)) = cache.get(&spec.path) else {
            continue;
        };
        if sound.frames == 0 || spec.duration <= 0.01 || spec.volume <= 0.005 {
            continue;
        }
        let start_frame = secs_to_frames(spec.start);
        let dur_frames = secs_to_frames(spec.duration);
        let end_frame = start_frame.saturating_add(dur_frames);
        let trim_frame = secs_to_frames(spec.trim_in);
        let max_fade = dur_frames / 2;
        let fade_in_frames = secs_to_frames(spec.fade_in).min(max_fade);
        let fade_out_frames = secs_to_frames(spec.fade_out).min(max_fade);
        // Same stereo pan law as the FFmpeg film renderer (`crates/artlab-engines/src/film.rs`).
        let p = spec.pan.clamp(-1.0, 1.0);
        let gain_l = (1.0 - p.max(0.0)).clamp(0.0, 1.0);
        let gain_r = (1.0 + p.min(0.0)).clamp(0.0, 1.0);
        clips.push(PreparedClip {
            sound: sound.clone(),
            start_frame,
            end_frame,
            trim_frame,
            volume: spec.volume.clamp(0.0, 2.0),
            fade_in_frames,
            fade_out_frames,
            gain_l,
            gain_r,
            looped: spec.looped,
            duck: spec.duck,
            is_voice: spec.is_voice,
        });
    }
    LiveMix { clips, total_frames: secs_to_frames(duration) }
}

fn worker(
    rx: mpsc::Receiver<Cmd>,
    state: Arc<Mutex<FilmAudioState>>,
    waves: Arc<Mutex<HashMap<PathBuf, Arc<AudioWave>>>>,
    repaint: Arc<Mutex<Option<egui::Context>>>,
) {
    let shared_mix = Arc::new(SharedMix::new());
    let (dec_req_tx, dec_req_rx) = mpsc::channel::<PathBuf>();
    let (dec_res_tx, dec_res_rx) = mpsc::channel::<DecodeResult>();

    // Single bounded decoder thread so loading WAVs or kicking FFmpeg extraction never blocks audio commands.
    std::thread::Builder::new()
        .name("artlab-film-decode".into())
        .spawn(move || {
            while let Ok(path) = dec_req_rx.recv() {
                if dec_res_tx.send(decode_path(&path)).is_err() {
                    break;
                }
            }
        })
        .expect("a thread for film audio decoding");

    // Opened lazily on first Play so startup and headless tests never touch audio hardware.
    let mut device: Option<rodio::MixerDeviceSink> = None;
    let mut player: Option<rodio::Player> = None;
    let mut plan: Vec<AudioClipSpec> = Vec::new();
    let mut watch_paths: Vec<PathBuf> = Vec::new();
    let mut duration: f64 = 0.0;
    let mut cache: HashMap<PathBuf, CacheEntry> = HashMap::new();
    let mut in_flight: HashSet<PathBuf> = HashSet::new();
    let mut playing = false;
    let mut looping = false;
    let mut volume = 1.0f32;
    let mut offset = 0.0f64;

    let open = |device: &mut Option<rodio::MixerDeviceSink>, player: &mut Option<rodio::Player>, volume: f32| -> bool {
        if player.is_some() {
            return true;
        }
        match rodio::DeviceSinkBuilder::open_default_sink() {
            Ok(mut d) => {
                d.log_on_drop(false);
                let p = rodio::Player::connect_new(d.mixer());
                p.set_volume(volume);
                *player = Some(p);
                *device = Some(d);
                state.lock().unwrap_or_else(|e| e.into_inner()).error = None;
                true
            }
            Err(e) => {
                let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
                s.error = Some(format!("No sound device: {e}"));
                s.driving = false;
                false
            }
        }
    };

    let request_missing =
        |plan: &[AudioClipSpec], watch: &[PathBuf], cache: &mut HashMap<PathBuf, CacheEntry>, in_flight: &mut HashSet<PathBuf>| {
            let active_paths: HashSet<&PathBuf> = plan.iter().map(|c| &c.path).chain(watch.iter()).collect();
            // Drop stale Pending entries not in the active plan, and cap total cached clips.
            cache.retain(|k, v| !matches!(v, CacheEntry::Pending(_)) || active_paths.contains(k));
            if cache.len() > MAX_CACHED_CLIPS {
                cache.retain(|k, _| active_paths.contains(k));
                waves.lock().unwrap_or_else(|e| e.into_inner()).retain(|k, _| active_paths.contains(k));
            }
            let now = Instant::now();
            for p in active_paths {
                if in_flight.contains(p) {
                    continue;
                }
                let should_try = match cache.get(p) {
                    None => true,
                    Some(CacheEntry::Pending(last)) => now.duration_since(*last) >= Duration::from_millis(180),
                    Some(CacheEntry::Ready(_) | CacheEntry::Silent) => false,
                };
                if should_try {
                    in_flight.insert(p.clone());
                    let _ = dec_req_tx.send(p.clone());
                }
            }
        };

    loop {
        // Drain any completed decodes first.
        let mut mix_dirty = false;
        while let Ok(res) = dec_res_rx.try_recv() {
            match res {
                DecodeResult::Ready(p, stereo, wave) => {
                    in_flight.remove(&p);
                    cache.insert(p.clone(), CacheEntry::Ready(stereo));
                    waves.lock().unwrap_or_else(|e| e.into_inner()).insert(p, wave);
                    mix_dirty = true;
                }
                DecodeResult::Pending(p) => {
                    in_flight.remove(&p);
                    cache.insert(p, CacheEntry::Pending(Instant::now()));
                }
                DecodeResult::Silent(p) => {
                    in_flight.remove(&p);
                    cache.insert(p, CacheEntry::Silent);
                }
            }
        }
        if mix_dirty {
            shared_mix.update(rebuild_mix(&plan, duration, &cache));
            if let Some(ctx) = repaint.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                ctx.request_repaint();
            }
        }

        let has_pending = !in_flight.is_empty()
            || plan.iter().map(|c| &c.path).chain(watch_paths.iter()).any(|p| matches!(cache.get(p), Some(CacheEntry::Pending(_))));
        let cmd = if playing {
            match rx.recv_timeout(Duration::from_millis(20)) {
                Ok(c) => Some(c),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        } else if has_pending {
            match rx.recv_timeout(Duration::from_millis(180)) {
                Ok(c) => Some(c),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match rx.recv() {
                Ok(c) => Some(c),
                Err(_) => break,
            }
        };

        if let Some(c) = cmd {
            match c {
                Cmd::SetPlan { clips, watch_paths: wp, duration: dur } => {
                    plan = clips;
                    watch_paths = wp;
                    duration = dur.max(0.0);
                    request_missing(&plan, &watch_paths, &mut cache, &mut in_flight);
                    shared_mix.update(rebuild_mix(&plan, duration, &cache));
                }
                Cmd::PlayFrom { at, looping: lp, seq } => {
                    looping = lp;
                    offset = at.clamp(0.0, duration.max(0.0));
                    request_missing(&plan, &watch_paths, &mut cache, &mut in_flight);
                    shared_mix.update(rebuild_mix(&plan, duration, &cache));
                    if open(&mut device, &mut player, volume) {
                        let p = player.as_ref().unwrap();
                        p.clear();
                        p.append(FilmMixSource::new(shared_mix.clone(), offset));
                        p.play();
                        playing = true;
                        let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
                        s.ack_gen = seq;
                        if s.want_gen == seq {
                            s.driving = true;
                            s.playing = true;
                            s.pos = offset;
                        }
                    } else {
                        playing = false;
                        let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
                        s.ack_gen = seq;
                        s.driving = false;
                    }
                }
                Cmd::Pause { seq } => {
                    playing = false;
                    if let Some(p) = &player {
                        p.pause();
                    }
                    let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
                    s.ack_gen = seq;
                    if s.want_gen == seq {
                        s.playing = false;
                        s.driving = false;
                    }
                }
                Cmd::Seek { at, seq } => {
                    offset = at.clamp(0.0, duration.max(0.0));
                    if let Some(p) = &player {
                        p.clear();
                        if playing {
                            p.append(FilmMixSource::new(shared_mix.clone(), offset));
                            p.play();
                        }
                    }
                    let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
                    s.ack_gen = seq;
                    if s.want_gen == seq {
                        s.pos = offset;
                    }
                }
                Cmd::Stop { seq } => {
                    playing = false;
                    offset = 0.0;
                    if let Some(p) = &player {
                        p.clear();
                    }
                    let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
                    s.ack_gen = seq;
                    if s.want_gen == seq {
                        s.playing = false;
                        s.driving = false;
                        s.pos = 0.0;
                    }
                }
                Cmd::Volume(v) => {
                    volume = v;
                    if let Some(p) = &player {
                        p.set_volume(v);
                    }
                }
                Cmd::Loop(on) => looping = on,
            }
        }

        // Re-check any pending FFmpeg WAV extractions periodically.
        if has_pending {
            request_missing(&plan, &watch_paths, &mut cache, &mut in_flight);
        }

        // Update shared clock position while the sink is actively driving playback.
        if playing && let Some(p) = &player {
            let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
            if s.ack_gen != s.want_gen {
                continue;
            }
            if p.empty() {
                if looping && duration > 0.05 {
                    offset = 0.0;
                    p.append(FilmMixSource::new(shared_mix.clone(), 0.0));
                    p.play();
                    s.pos = 0.0;
                    s.playing = true;
                    s.driving = true;
                } else {
                    playing = false;
                    s.playing = false;
                    s.driving = true;
                    s.pos = duration;
                }
            } else if !p.is_paused() {
                s.pos = (offset + p.get_pos().as_secs_f64()).min(duration);
                s.playing = true;
                s.driving = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constant_sound(rate: u32, channels: u16, secs: f64, val: f32) -> Sound {
        let frames = (secs * rate as f64).round() as usize;
        Sound { rate, channels, samples: vec![val; frames * channels as usize] }
    }

    #[test]
    fn resamples_mono_44100_to_stereo_48000() {
        let s = constant_sound(44_100, 1, 0.5, 0.4);
        let st = Stereo48k::from_sound(&s);
        assert_eq!(st.frames, 24_000);
        assert_eq!(st.samples.len(), 48_000);
        let (l, r) = st.frame(12_000);
        assert!((l - 0.4).abs() < 1e-4 && (r - 0.4).abs() < 1e-4);
    }

    #[test]
    fn mixes_multiple_tracks_with_pan_fades_loop_and_ducking() {
        let voice = Arc::new(Stereo48k::from_sound(&constant_sound(MIX_RATE, 2, 1.0, 0.5)));
        let music = Arc::new(Stereo48k::from_sound(&constant_sound(MIX_RATE, 2, 0.25, 0.5)));
        let shared = Arc::new(SharedMix::new());
        shared.update(LiveMix {
            total_frames: secs_to_frames(2.0),
            clips: vec![
                // Voice active from 0.5s to 1.5s, panned hard left.
                PreparedClip {
                    sound: voice,
                    start_frame: secs_to_frames(0.5),
                    end_frame: secs_to_frames(1.5),
                    trim_frame: 0,
                    volume: 1.0,
                    fade_in_frames: 0,
                    fade_out_frames: 0,
                    gain_l: 1.0,
                    gain_r: 0.0,
                    looped: false,
                    duck: false,
                    is_voice: true,
                },
                // Looped music across entire 2.0s, auto-ducked under voice.
                PreparedClip {
                    sound: music,
                    start_frame: 0,
                    end_frame: secs_to_frames(2.0),
                    trim_frame: 0,
                    volume: 0.5,
                    fade_in_frames: 0,
                    fade_out_frames: 0,
                    gain_l: 1.0,
                    gain_r: 1.0,
                    looped: true,
                    duck: true,
                    is_voice: false,
                },
            ],
        });

        let src = FilmMixSource::new(shared, 0.0);
        let samples: Vec<f32> = src.collect();
        assert_eq!(samples.len(), secs_to_frames(2.0) as usize * 2);

        // At t = 0.25s (music only, looped): L = R = 0.5 * 0.5 = 0.25.
        let i_before = secs_to_frames(0.25) as usize * 2;
        assert!((samples[i_before] - 0.25).abs() < 1e-3, "got {}", samples[i_before]);
        assert!((samples[i_before + 1] - 0.25).abs() < 1e-3, "got {}", samples[i_before + 1]);

        // At t = 1.0s (voice active, ducking settled):
        // L = voice(0.5) + ducked_music(0.25 * 0.32 = 0.08) = 0.58; R = ducked_music(0.08).
        let i_mid = secs_to_frames(1.0) as usize * 2;
        assert!((samples[i_mid] - 0.58).abs() < 0.02, "expected ~0.58 on L, got {}", samples[i_mid]);
        assert!((samples[i_mid + 1] - 0.08).abs() < 0.02, "expected ~0.08 on R, got {}", samples[i_mid + 1]);

        // At t = 1.85s (voice finished, ducking recovered): L = R = 0.25.
        let i_after = secs_to_frames(1.85) as usize * 2;
        assert!((samples[i_after] - 0.25).abs() < 0.02, "got {}", samples[i_after]);
        assert!((samples[i_after + 1] - 0.25).abs() < 0.02, "got {}", samples[i_after + 1]);
    }

    #[test]
    fn decodes_wav_and_mp4_audio_tracks() {
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("tone.wav");
        let n = 24_000;
        let mut samples = Vec::with_capacity(n * 2);
        for i in 0..n {
            let s = 0.5 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 48_000.0).sin() as f32;
            samples.extend_from_slice(&[s, s]);
        }
        Sound { rate: 48_000, channels: 2, samples }.write(&wav, 16, &[]).unwrap();
        match decode_path(&wav) {
            DecodeResult::Ready(_, stereo, wave) => {
                assert_eq!(stereo.frames, n);
                let peak = stereo.samples.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                assert!(peak > 0.45, "expected audible WAV peak, got {peak}");
                assert!((wave.duration - 0.5).abs() < 1e-3);
                assert!(wave.peak_in(0.1, 0.4) > 0.9);
            }
            _ => panic!("expected WAV file to decode immediately"),
        }

        if !artlab_engines::video::ffmpeg::available() {
            return;
        }
        let mp4 = dir.path().join("clip.mp4");
        let st = std::process::Command::new(artlab_engines::video::ffmpeg::program("ffmpeg"))
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:r=24:d=0.5",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=0.5:sample_rate=48000",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
            ])
            .arg(&mp4)
            .status()
            .unwrap();
        assert!(st.success());
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match decode_path(&mp4) {
                DecodeResult::Ready(_, stereo, wave) => {
                    assert!(stereo.frames >= 20_000, "got {} frames", stereo.frames);
                    let peak = stereo.samples.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                    // FFmpeg lavfi `sine` defaults to ~0.1 amplitude (-20 dBFS).
                    assert!(peak > 0.05, "expected audible MP4 audio peak, got {peak}");
                    assert!(wave.duration > 0.4);
                    assert!(wave.peak_in(0.1, 0.3) > 0.5);
                    break;
                }
                DecodeResult::Pending(_) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(50));
                }
                other => panic!("expected MP4 audio extraction to succeed, got {}", matches!(other, DecodeResult::Silent(_))),
            }
        }
    }

    #[test]
    fn audio_wave_covers_full_multi_minute_track() {
        // 150 seconds (2.5 minutes) at 48 kHz stereo: quiet at 0..30s, loud pulse at 120..145s.
        let frames = MIX_RATE as usize * 150;
        let mut samples = vec![0.0f32; frames * 2];
        // Small signal in first 30s
        for f in 0..(MIX_RATE as usize * 30) {
            samples[f * 2] = 0.2;
            samples[f * 2 + 1] = 0.2;
        }
        // Strong signal well past 2 minutes (120..145s)
        for f in (MIX_RATE as usize * 120)..(MIX_RATE as usize * 145) {
            samples[f * 2] = 0.8;
            samples[f * 2 + 1] = 0.8;
        }
        let stereo = Stereo48k { samples, frames };
        let wave = AudioWave::from_stereo(&stereo);
        assert!((wave.duration - 150.0).abs() < 1e-3, "got {}", wave.duration);
        assert!(wave.peaks.len() >= 3000, "expected high-res bins across 150s, got {}", wave.peaks.len());
        // First 30s normalized ~0.25, silence at 60..90s is 0.0, 120..145s is 1.0, end 146..150s is 0.0.
        assert!((wave.peak_in(5.0, 10.0) - 0.25).abs() < 0.02);
        assert!(wave.peak_in(60.0, 80.0) < 0.01);
        assert!(wave.peak_in(125.0, 140.0) > 0.95);
        assert!(wave.peak_in(147.0, 149.0) < 0.01);
    }
}
