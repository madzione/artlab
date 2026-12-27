//! Playback in the Video studio: the frames ([`Frames`]) and the sound (the Music studio's [`Player`], on the clip's
//! sound as a WAV) on one clock. With sound the clock is the sound's position; a silent clip (or one whose sound is
//! still being written out) runs on a clock of its own.

use std::path::{Path, PathBuf};
use std::time::Instant;

use bevy_egui::egui;

use super::frames::{self, Frames};
use crate::music_studio::Player;

pub struct Playback {
    pub frames: Option<Frames>,
    sound: Player,
    /// The sound file the player has (the clip's WAV), once it is there.
    wav: Option<PathBuf>,
    /// True if sound extraction failed (stop polling disk).
    wav_failed: bool,
    /// Last time `sound_ready` was polled while extraction was pending.
    wav_checked: Option<Instant>,
    /// Playing on the own clock: when, and from where.
    own: Option<(Instant, f64)>,
    /// Where it stands while paused.
    paused_at: f64,
    pub looping: bool,
    pub volume: f32,
    /// Whether the sound leads (playing through the sound player).
    by_sound: bool,
}

impl Playback {
    pub fn new() -> Self {
        Self {
            frames: None,
            sound: Player::new(),
            wav: None,
            wav_failed: false,
            wav_checked: None,
            own: None,
            paused_at: 0.0,
            looping: false,
            volume: 1.0,
            by_sound: false,
        }
    }

    /// The clip open, if it is `file`.
    pub fn has(&self, file: &Path) -> bool {
        self.frames.as_ref().is_some_and(|f| f.file == file)
    }

    /// Open `file` (stopping what played), paused at the start.
    pub fn open(&mut self, file: &Path) {
        if self.has(file) {
            return;
        }
        self.stop();
        match Frames::open(file, 1280) {
            Ok(f) => self.frames = Some(f),
            Err(e) => tracing::warn!("can't play {}: {e:#}", file.display()),
        }
        self.paused_at = 0.0;
        // Have FFmpeg write the sound out now, not at the first Play (which then ran silent).
        let _ = self.wav();
    }

    /// Playing on the own clock while the sound was still being written out: the sound takes over where
    /// the picture is, once it is there.
    fn sound_takes_over(&mut self) {
        if self.by_sound || self.own.is_none() {
            return;
        }
        let Some(w) = self.wav() else { return };
        let at = self.pos();
        if self.own.take().is_none() {
            return; // it reached the end just now
        }
        self.by_sound = true;
        self.sound.set_volume(self.volume);
        self.sound.set_loop(self.looping);
        self.sound.play_from(&w, at);
    }

    pub fn stop(&mut self) {
        self.sound.stop();
        self.frames = None;
        self.wav = None;
        self.wav_failed = false;
        self.wav_checked = None;
        self.own = None;
        self.by_sound = false;
        self.paused_at = 0.0;
    }

    /// Pause playback and release the FFmpeg decoder process + buffered frames when leaving Video studio.
    pub fn pause_and_release(&mut self) {
        if self.playing() {
            self.toggle();
        }
        if let Some(f) = &mut self.frames {
            f.release_stream();
        }
    }

    pub fn length(&self) -> f64 {
        self.frames.as_ref().map_or(0.0, |f| f.seconds)
    }

    pub fn playing(&self) -> bool {
        if self.by_sound { self.sound.state().playing } else { self.own.is_some() }
    }

    /// Seconds from the start; wraps or stops at the end.
    pub fn pos(&mut self) -> f64 {
        let len = self.length();
        if self.by_sound {
            let s = self.sound.state();
            if !s.playing && s.pos >= len - 0.05 && !self.looping {
                return len;
            }
            return s.pos.min(len);
        }
        match self.own {
            Some((t0, from)) => {
                let t = from + t0.elapsed().as_secs_f64();
                if t < len {
                    t
                } else if self.looping && len > 0.0 {
                    self.own = Some((Instant::now(), 0.0));
                    0.0
                } else {
                    self.own = None;
                    self.paused_at = len;
                    len
                }
            }
            None => self.paused_at,
        }
    }

    /// The sound's WAV, when the clip has sound and it has been written out.
    fn wav(&mut self) -> Option<PathBuf> {
        let f = self.frames.as_ref()?;
        if !f.has_sound || self.wav_failed {
            return None;
        }
        if self.wav.is_none() {
            if self.wav_checked.is_some_and(|t| t.elapsed().as_millis() < 250) {
                return None;
            }
            self.wav_checked = Some(Instant::now());
            match frames::sound_ready(&f.file) {
                frames::SoundStatus::Ready(p) => self.wav = Some(p),
                frames::SoundStatus::Failed => self.wav_failed = true,
                frames::SoundStatus::Pending => {}
            }
        }
        self.wav.clone()
    }

    pub fn toggle(&mut self) {
        if self.frames.is_none() {
            return;
        }
        let at = self.pos();
        let at = if at >= self.length() - 0.05 { 0.0 } else { at };
        if self.playing() {
            if self.by_sound {
                if let Some(w) = self.wav.clone() {
                    self.sound.toggle(&w);
                }
                self.paused_at = self.sound.state().pos;
            } else {
                self.own = None;
                self.paused_at = at;
            }
            return;
        }
        match self.wav() {
            Some(w) => {
                self.by_sound = true;
                self.sound.set_volume(self.volume);
                self.sound.set_loop(self.looping);
                self.sound.play_from(&w, at);
            }
            None => {
                self.by_sound = false;
                self.own = Some((Instant::now(), at));
            }
        }
    }

    pub fn seek(&mut self, t: f64) {
        let t = t.clamp(0.0, self.length());
        if self.by_sound
            && let Some(w) = self.wav.clone()
        {
            self.sound.seek(&w, t);
        }
        if self.own.is_some() {
            self.own = Some((Instant::now(), t));
        }
        self.paused_at = t;
    }

    pub fn set_volume(&mut self, v: f32) {
        self.volume = v;
        self.sound.set_volume(v);
    }

    pub fn set_loop(&mut self, on: bool) {
        self.looping = on;
        self.sound.set_loop(on);
    }

    /// The frame for the clock's time.
    pub fn frame(&mut self, ctx: &egui::Context) -> Option<egui::TextureHandle> {
        self.sound_takes_over();
        let t = self.pos();
        if self.playing() {
            ctx.request_repaint_after(std::time::Duration::from_millis(15));
        }
        self.frames.as_mut()?.frame_at(ctx, t).cloned()
    }

    pub fn error(&self) -> Option<String> {
        self.frames.as_ref().and_then(|f| f.error().map(String::from)).or_else(|| self.sound.state().error.filter(|_| self.by_sound))
    }
}
