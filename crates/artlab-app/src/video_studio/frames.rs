//! The picture side of the Video player (docs/video-studio.md): FFmpeg, a child process, decodes the clip at view size into raw
//! RGBA frames, read on a thread of its own into a short queue; the stage takes the frame for the playhead's time.
//! A seek or a jump further than the queue starts FFmpeg again from there. The sound plays through the Music
//! studio's player (rodio) from a WAV FFmpeg writes once per clip; the picture follows the sound's clock.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};

use bevy_egui::egui;

/// Frames decoded ahead of the playhead.
const AHEAD: usize = 36;

/// Textures the picture cycles through. bevy_egui makes a new GPU image for every full texture update and draws
/// nothing with it until the render world has it (a frame later), so a frame written into the texture on screen
/// blanked the stage for a frame: the flicker. A new frame goes into a texture not on screen and is shown from the
/// next rendered frame on.
const SLOTS: usize = 3;

/// Rendered frames a written texture waits before it is shown.
const SETTLE: u64 = 1;

struct Slot {
    tex: egui::TextureHandle,
    /// The clip frame in it.
    index: u32,
    /// The egui frame it was written in.
    written: u64,
}

struct Stream {
    child: Option<Child>,
    rx: std::sync::Mutex<Receiver<(u32, Vec<u8>)>>,
    recycle: SyncSender<Vec<u8>>,
    /// The next frame index the stream will deliver.
    next: u32,
    /// True once FFmpeg reached EOF / closed stdout.
    eof: bool,
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            child.kill().ok();
            // Reap asynchronously so seeking or switching clips never stalls the UI thread.
            std::thread::spawn(move || {
                child.wait().ok();
            });
        }
    }
}

/// A clip open for playback.
pub struct Frames {
    pub file: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub frames: u32,
    pub seconds: f64,
    pub has_sound: bool,
    stream: Option<Stream>,
    slots: Vec<Slot>,
    /// The slot on screen.
    shown: Option<usize>,
    error: Option<String>,
}

impl Frames {
    /// Open `file`, decoding at most `max_w` wide.
    pub fn open(file: &Path, max_w: u32) -> anyhow::Result<Self> {
        let p = artlab_pipeline::probe_video(file)?;
        Ok(Self::from_probe(file, p, max_w))
    }

    /// Construct from an already-completed [`artlab_pipeline::VideoProbe`] (off the UI thread).
    pub fn from_probe(file: &Path, p: artlab_pipeline::VideoProbe, max_w: u32) -> Self {
        let scale = (max_w as f64 / p.width.max(1) as f64).min(1.0);
        let width = ((p.width as f64 * scale) as u32 / 2 * 2).max(2);
        let height = ((p.height as f64 * scale) as u32 / 2 * 2).max(2);
        Self {
            file: file.to_path_buf(),
            width,
            height,
            fps: p.fps,
            frames: p.frames.max(1),
            seconds: p.seconds,
            has_sound: p.has_sound,
            stream: None,
            slots: Vec::new(),
            shown: None,
            error: None,
        }
    }

    pub fn shown_index(&self) -> Option<u32> {
        self.shown.map(|i| self.slots[i].index)
    }

    pub fn clear_shown(&mut self) {
        self.shown = None;
    }

    pub fn is_ready_at(&self, ctx: &egui::Context, secs: f64) -> bool {
        let want = self.index_at(secs);
        let now = ctx.cumulative_frame_nr();
        self.shown.is_some_and(|i| self.slots[i].index == want && self.slots[i].written + SETTLE <= now)
    }

    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    /// Drop the FFmpeg decoder process and queued frames while keeping the displayed frame on screen.
    pub fn release_stream(&mut self) {
        self.stream = None;
    }

    pub fn index_at(&self, secs: f64) -> u32 {
        ((secs * self.fps).floor().max(0.0) as u32).min(self.frames.saturating_sub(1))
    }

    fn start(&mut self, from: u32) {
        self.stream = None;
        let mut cmd = Command::new(artlab_engines::video::ffmpeg::program("ffmpeg"));
        cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
        // Omit `-ss` for frame 0 so FFmpeg always decodes from the true initial frame without input-seek PTS quirks.
        if from > 0 {
            let at = from as f64 / self.fps;
            cmd.arg("-ss").arg(format!("{at:.4}"));
        }
        let spawned = cmd
            .arg("-i")
            .arg(&self.file)
            .args(["-an", "-vf"])
            .arg(format!("scale={}:{}:flags=bilinear", self.width, self.height))
            .args(["-pix_fmt", "rgba", "-f", "rawvideo", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn();
        let mut child = match spawned {
            Ok(c) => c,
            Err(e) => {
                self.error = Some(format!("FFmpeg isn't there to play videos: {e}"));
                return;
            }
        };
        let mut out = child.stdout.take().expect("piped");
        let (tx, rx): (SyncSender<(u32, Vec<u8>)>, _) = mpsc::sync_channel(AHEAD);
        let (rec_tx, rec_rx): (SyncSender<Vec<u8>>, _) = mpsc::sync_channel(AHEAD + 4);
        let size = (self.width * self.height * 4) as usize;
        std::thread::Builder::new()
            .name("artlab-frames".into())
            .spawn(move || {
                let mut i = from;
                loop {
                    let mut buf = rec_rx.try_recv().ok().filter(|b| b.len() == size).unwrap_or_else(|| vec![0u8; size]);
                    if out.read_exact(&mut buf).is_err() || tx.send((i, buf)).is_err() {
                        break;
                    }
                    i += 1;
                }
            })
            .ok();
        self.stream = Some(Stream { child: Some(child), rx: std::sync::Mutex::new(rx), recycle: rec_tx, next: from, eof: false });
    }

    /// The texture of the frame at `secs` (the last one decoded while it comes).
    pub fn frame_at(&mut self, ctx: &egui::Context, secs: f64) -> Option<&egui::TextureHandle> {
        let want = self.index_at(secs);
        let now = ctx.cumulative_frame_nr();
        // Reuse an already-settled slot holding the exact requested frame (e.g. stepping back 1 frame or pre-warmed frame 0).
        if let Some(hit) = self.slots.iter().position(|s| s.index == want && s.written + SETTLE <= now) {
            self.shown = Some(hit);
            return Some(&self.slots[hit].tex);
        }
        // The newest slot written (the frame the picture is heading to).
        let newest = (0..self.slots.len()).max_by_key(|&i| self.slots[i].written);
        if newest.is_none_or(|i| self.slots[i].index != want) {
            self.fetch(ctx, want, now);
        }
        // Show the newest slot the GPU has had a frame to take.
        let ready = (0..self.slots.len()).filter(|&i| self.slots[i].written + SETTLE <= now).max_by_key(|&i| self.slots[i].written);
        if ready.is_some() {
            self.shown = ready;
        }
        let latest = (0..self.slots.len()).max_by_key(|&i| self.slots[i].written);
        let eof = self.stream.as_ref().is_some_and(|s| s.eof);
        let waiting_for_frame = self.error.is_none() && !eof && latest.is_none_or(|i| self.slots[i].index != want);
        if waiting_for_frame || latest != self.shown {
            ctx.request_repaint_after(std::time::Duration::from_millis(15));
        }
        self.shown.map(|i| &self.slots[i].tex)
    }

    /// Takes decoded frames up to `want` and writes the last one into a slot not on screen.
    fn fetch(&mut self, ctx: &egui::Context, want: u32, now: u64) {
        let behind = self.stream.as_ref().is_none_or(|s| want < s.next || (!s.eof && want > s.next + AHEAD as u32 * 2));
        if behind && self.error.is_none() {
            self.start(want);
        }
        let mut got: Option<(u32, Vec<u8>)> = None;
        if let Some(s) = self.stream.as_mut() {
            let rx = s.rx.get_mut().expect("the frame queue");
            loop {
                match rx.try_recv() {
                    Ok((i, buf)) => {
                        s.next = i + 1;
                        let done = i >= want;
                        if let Some((_, old)) = got.replace((i, buf)) {
                            let _ = s.recycle.try_send(old);
                        }
                        if done {
                            break;
                        }
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        s.eof = true;
                        break;
                    }
                }
            }
        }
        let Some((index, buf)) = got else { return };
        let img = egui::ColorImage::from_rgba_unmultiplied([self.width as usize, self.height as usize], &buf);
        if let Some(s) = self.stream.as_ref() {
            let _ = s.recycle.try_send(buf);
        }
        if self.slots.len() < SLOTS {
            let name = format!("video-frame-{}-{}", self.file.display(), self.slots.len());
            let tex = ctx.load_texture(name, img, egui::TextureOptions::LINEAR);
            self.slots.push(Slot { tex, index, written: now });
            return;
        }
        // The oldest slot that isn't on screen.
        let Some(i) = (0..self.slots.len()).filter(|&i| Some(i) != self.shown).min_by_key(|&i| self.slots[i].written) else {
            return;
        };
        let slot = &mut self.slots[i];
        slot.tex.set(img, egui::TextureOptions::LINEAR);
        slot.index = index;
        slot.written = now;
    }
}

/// Where a clip's sound is kept for the player: `~/.cache/artlab/video-sound/<hash>.wav` (written once by FFmpeg).
pub fn sound_file(clip: &Path) -> Option<PathBuf> {
    let meta = std::fs::metadata(clip).ok()?;
    let stamp = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(&(clip, stamp, meta.len()), &mut h);
    let dir = artlab_pipeline::sounds_of(clip)?;
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir.join(format!("{:016x}.wav", std::hash::Hasher::finish(&h))))
}

/// Outcome of checking whether a clip's extracted WAV is ready.
pub enum SoundStatus {
    Ready(PathBuf),
    Pending,
    Failed,
}

/// The clip's sound as a WAV for the player: made on a thread; Ready once it is there, Failed if FFmpeg couldn't extract it.
pub fn sound_ready(clip: &Path) -> SoundStatus {
    let Some(wav) = sound_file(clip) else { return SoundStatus::Failed };
    if wav.is_file() {
        return SoundStatus::Ready(wav);
    }
    // FFmpeg found no sound it could write out for this clip: not tried again on every frame.
    let failed = wav.with_extension("failed");
    if failed.exists() {
        return SoundStatus::Failed;
    }
    let part = wav.with_extension("part.wav");
    // A part left by a run that died (FFmpeg writes a 15 s clip's sound in well under a second).
    let stale = std::fs::metadata(&part).and_then(|m| m.modified()).is_ok_and(|t| t.elapsed().is_ok_and(|e| e.as_secs() > 60));
    if stale {
        std::fs::remove_file(&part).ok();
    }
    // Atomically claim the `.part.wav` sentinel so concurrent callers (single-clip player + film mixer) never spawn duplicate FFmpeg jobs.
    if std::fs::OpenOptions::new().write(true).create_new(true).open(&part).is_ok() {
        let (clip, wav, part, failed) = (clip.to_path_buf(), wav.clone(), part.clone(), failed.clone());
        std::thread::spawn(move || {
            let ok = Command::new(artlab_engines::video::ffmpeg::program("ffmpeg"))
                .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i"])
                .arg(&clip)
                .args(["-vn", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", "-f", "wav"])
                .arg(&part)
                .status()
                .is_ok_and(|s| s.success());
            if ok {
                std::fs::rename(&part, &wav).ok();
            } else {
                std::fs::remove_file(&part).ok();
                std::fs::write(&failed, b"").ok();
            }
        });
    }
    SoundStatus::Pending
}
