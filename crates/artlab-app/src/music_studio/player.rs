//! Playback (docs/music-studio.md): rodio on a thread of its own, which owns the sound device and the decoded song, driven by
//! commands. The studio reads the shared state each frame (position, playing, length).

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use artlab_core::sound::Sound;

#[derive(Debug, Clone, Default)]
pub struct PlayState {
    /// The file loaded (or being loaded).
    pub file: Option<PathBuf>,
    pub playing: bool,
    /// Seconds from the start.
    pub pos: f64,
    pub length: f64,
    pub loading: bool,
    /// Why there is no sound (no device, unreadable file).
    pub error: Option<String>,
}

enum Cmd {
    /// Load a file; play it from `at` seconds when `play`.
    Load {
        file: PathBuf,
        play: bool,
        at: f64,
    },
    Play,
    Pause,
    Seek(f64),
    Stop,
    Volume(f32),
    Loop(bool),
    /// What plays when this one ends (a record's next song), read ahead.
    Next(Option<PathBuf>),
}

pub struct Player {
    tx: mpsc::Sender<Cmd>,
    state: Arc<Mutex<PlayState>>,
}

impl Player {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        let state = Arc::new(Mutex::new(PlayState::default()));
        let s = state.clone();
        std::thread::Builder::new().name("artlab-player".into()).spawn(move || worker(rx, s)).expect("a thread for playback");
        Self { tx, state }
    }

    pub fn state(&self) -> PlayState {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Whether `file` is the one loaded.
    pub fn has(&self, file: &Path) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).file.as_deref() == Some(file)
    }

    pub fn load(&self, file: &Path, play: bool, at: f64) {
        {
            let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            s.file = Some(file.to_path_buf());
            s.loading = true;
            s.pos = at;
            s.playing = play;
        }
        self.tx.send(Cmd::Load { file: file.to_path_buf(), play, at }).ok();
    }

    /// Play `file` (loading it first when another one is loaded), or pause when it plays.
    pub fn toggle(&self, file: &Path) {
        let s = self.state();
        if s.file.as_deref() != Some(file) {
            self.load(file, true, 0.0);
        } else if s.playing {
            self.state.lock().unwrap_or_else(|e| e.into_inner()).playing = false;
            self.tx.send(Cmd::Pause).ok();
        } else {
            self.state.lock().unwrap_or_else(|e| e.into_inner()).playing = true;
            self.tx.send(Cmd::Play).ok();
        }
    }

    pub fn seek(&self, file: &Path, secs: f64) {
        if !self.has(file) {
            self.load(file, false, secs);
            return;
        }
        self.state.lock().unwrap_or_else(|e| e.into_inner()).pos = secs;
        self.tx.send(Cmd::Seek(secs)).ok();
    }

    /// Play `file` from `secs` (the Gallery card's waveform): loads it when another one is loaded, plays when paused.
    pub fn play_from(&self, file: &Path, secs: f64) {
        if !self.has(file) {
            self.load(file, true, secs);
            return;
        }
        self.seek(file, secs);
        if !self.state().playing {
            self.toggle(file);
        }
    }

    pub fn stop(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.playing = false;
        s.loading = false;
        s.pos = 0.0;
        s.file = None;
        drop(s);
        self.tx.send(Cmd::Stop).ok();
    }

    pub fn set_volume(&self, v: f32) {
        self.tx.send(Cmd::Volume(v)).ok();
    }

    pub fn set_loop(&self, on: bool) {
        self.tx.send(Cmd::Loop(on)).ok();
    }

    /// Go on with `file` when the one loaded ends. Loading another one forgets it.
    pub fn set_next(&self, file: Option<PathBuf>) {
        self.tx.send(Cmd::Next(file)).ok();
    }
}

/// The song in memory and where its buffer starts (a seek the buffer couldn't do starts a new one there).
struct Loaded {
    sound: Arc<Sound>,
}

/// Zero-copy `rodio::Source` streaming directly out of a shared `Arc<Sound>`.
struct SoundSource {
    sound: Arc<Sound>,
    index: usize,
    channels: std::num::NonZero<u16>,
    rate: std::num::NonZero<u32>,
}

impl Iterator for SoundSource {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        let v = *self.sound.samples.get(self.index)?;
        self.index += 1;
        Some(v)
    }
}

impl rodio::Source for SoundSource {
    fn current_span_len(&self) -> Option<usize> {
        Some(self.sound.samples.len().saturating_sub(self.index))
    }

    fn channels(&self) -> rodio::ChannelCount {
        self.channels
    }

    fn sample_rate(&self) -> rodio::SampleRate {
        self.rate
    }

    fn total_duration(&self) -> Option<Duration> {
        let frames = self.sound.samples.len().saturating_sub(self.index) / self.channels.get() as usize;
        Some(Duration::from_secs_f64(frames as f64 / self.rate.get() as f64))
    }

    fn try_seek(&mut self, pos: Duration) -> Result<(), rodio::source::SeekError> {
        let ch = self.channels.get() as usize;
        let frame = ((pos.as_secs_f64() * self.rate.get() as f64) as usize).min(self.sound.frames());
        self.index = frame * ch;
        Ok(())
    }
}

fn buffer(sound: &Arc<Sound>, at: f64) -> SoundSource {
    let ch = sound.channels.max(1) as usize;
    let start = ((at.max(0.0) * sound.rate as f64) as usize).min(sound.frames()) * ch;
    SoundSource {
        sound: sound.clone(),
        index: start,
        channels: std::num::NonZero::new(sound.channels.max(1)).unwrap(),
        rate: std::num::NonZero::new(sound.rate.max(1)).unwrap(),
    }
}

fn worker(rx: mpsc::Receiver<Cmd>, state: Arc<Mutex<PlayState>>) {
    // Opened on first use: no device is touched until something plays.
    let mut device: Option<rodio::MixerDeviceSink> = None;
    let mut player: Option<rodio::Player> = None;
    let mut loaded: Option<Loaded> = None;
    // Seconds into the song where the player's current buffer starts.
    let mut offset = 0.0f64;
    let mut volume = 1.0f32;
    let mut looping = false;
    let mut next: Option<(PathBuf, Arc<Sound>)> = None;
    let set_error = |e: String| {
        let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
        s.error = Some(e);
        s.playing = false;
        s.loading = false;
    };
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
                set_error(format!("No sound device: {e}"));
                false
            }
        }
    };
    loop {
        let active =
            player.as_ref().is_some_and(|p| !p.is_paused() && !p.empty()) || state.lock().unwrap_or_else(|e| e.into_inner()).playing;
        let cmd = if active {
            match rx.recv_timeout(Duration::from_millis(30)) {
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
        match cmd {
            Some(Cmd::Load { file, play, at }) => {
                next = None;
                if let Some(p) = &player {
                    p.clear();
                }
                match Sound::read(&file) {
                    Ok(sound) => {
                        let sound = Arc::new(sound);
                        {
                            let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
                            if s.file.as_deref() == Some(file.as_path()) {
                                s.length = sound.seconds();
                                s.loading = false;
                                s.pos = at.min(sound.seconds());
                                s.error = None;
                            }
                        }
                        loaded = Some(Loaded { sound });
                        offset = at;
                        if play && open(&mut device, &mut player, volume) {
                            let (p, l) = (player.as_ref().unwrap(), loaded.as_ref().unwrap());
                            p.append(buffer(&l.sound, offset));
                            p.play();
                        }
                    }
                    Err(e) => set_error(format!("Can't read {}: {e:#}", file.display())),
                }
            }
            Some(Cmd::Play) => {
                if let Some(l) = &loaded
                    && open(&mut device, &mut player, volume)
                {
                    let p = player.as_ref().unwrap();
                    if p.empty() {
                        // Ended, or never started: from where the playhead is.
                        offset = state.lock().unwrap_or_else(|e| e.into_inner()).pos.min(l.sound.seconds());
                        if l.sound.seconds() - offset < 0.05 {
                            offset = 0.0;
                        }
                        p.append(buffer(&l.sound, offset));
                    }
                    p.play();
                }
            }
            Some(Cmd::Pause) => {
                if let Some(p) = &player {
                    p.pause();
                }
            }
            Some(Cmd::Seek(at)) => {
                if let (Some(p), Some(l)) = (&player, &loaded) {
                    let at = at.clamp(0.0, l.sound.seconds());
                    let paused = p.is_paused() || p.empty();
                    // A seek inside the buffer is cheap; one before its start needs a new buffer.
                    if at < offset || p.empty() || p.try_seek(Duration::from_secs_f64(at - offset)).is_err() {
                        p.clear();
                        offset = at;
                        p.append(buffer(&l.sound, at));
                        if !paused {
                            p.play();
                        }
                    }
                }
            }
            Some(Cmd::Stop) => {
                if let Some(p) = &player {
                    p.clear();
                }
                loaded = None;
                next = None;
                offset = 0.0;
            }
            Some(Cmd::Volume(v)) => {
                volume = v;
                if let Some(p) = &player {
                    p.set_volume(v);
                }
            }
            Some(Cmd::Loop(on)) => looping = on,
            // The one that plays now has its samples already, so reading here makes no gap.
            Some(Cmd::Next(file)) => next = file.and_then(|f| Sound::read(&f).ok().map(|s| (f, Arc::new(s)))),
            None => {}
        }
        // Where it is now, and what happens at the end.
        if let (Some(p), Some(l)) = (&player, &mut loaded) {
            let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
            if s.loading {
                continue;
            }
            if p.empty() {
                if s.playing {
                    if looping {
                        offset = 0.0;
                        p.append(buffer(&l.sound, 0.0));
                        p.play();
                        s.pos = 0.0;
                    } else if let Some((file, sound)) = next.take() {
                        offset = 0.0;
                        p.append(buffer(&sound, 0.0));
                        p.play();
                        (s.file, s.pos, s.length) = (Some(file), 0.0, sound.seconds());
                        l.sound = sound;
                    } else {
                        s.playing = false;
                        s.pos = l.sound.seconds();
                    }
                }
            } else if !p.is_paused() {
                s.pos = (offset + p.get_pos().as_secs_f64()).min(l.sound.seconds());
                s.playing = true;
            }
        }
    }
}
