//! Bounded multi-clip video frame decoder cache for Video › Films preview stage.
//!
//! Keeps up to [`MAX_DECODERS`] open [`Frames`] streams keyed by file path, probes clip metadata
//! asynchronously off the UI thread, and pre-warms upcoming clips' initial frames before cuts so
//! clip transitions display frame 0 immediately without flashing a mid-clip poster or thrashing a
//! single shared decoder at cut boundaries.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, mpsc};

use artlab_pipeline::VideoProbe;
use bevy_egui::egui;

use crate::video_studio::frames::Frames;

/// Maximum simultaneously cached video decoders in the film preview.
const MAX_DECODERS: usize = 4;
const PREVIEW_MAX_W: u32 = 1280;

pub(crate) enum PreviewFrame {
    Ready(egui::TextureHandle),
    Loading,
    Error(String),
}

struct Entry {
    frames: Frames,
    last_used: u64,
}

pub(crate) struct FilmPreviewCache {
    entries: HashMap<PathBuf, Entry>,
    probing: HashSet<PathBuf>,
    failed: HashMap<PathBuf, String>,
    /// Last egui frame number each path was actively rendered on the preview screen.
    last_shown: HashMap<PathBuf, u64>,
    tx: mpsc::Sender<(PathBuf, Result<VideoProbe, String>)>,
    rx: Mutex<mpsc::Receiver<(PathBuf, Result<VideoProbe, String>)>>,
}

impl FilmPreviewCache {
    pub(crate) fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            entries: HashMap::new(),
            probing: HashSet::new(),
            failed: HashMap::new(),
            last_shown: HashMap::new(),
            tx,
            rx: Mutex::new(rx),
        }
    }

    /// Probed video duration in seconds for `path`, if already decoded/probed.
    pub(crate) fn duration(&self, path: &Path) -> Option<f64> {
        self.entries.get(path).map(|e| e.frames.seconds).filter(|&s| s.is_finite() && s > 0.05)
    }

    /// Drop active FFmpeg child processes while leaving cached frame metadata alone.
    pub(crate) fn release_streams(&mut self) {
        for e in self.entries.values_mut() {
            e.frames.release_stream();
        }
        self.last_shown.clear();
    }

    /// Clear all cached decoders, pending probes and errors (e.g. when switching films or hiding assets).
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.probing.clear();
        self.failed.clear();
        self.last_shown.clear();
        while self.rx.get_mut().expect("preview probe channel").try_recv().is_ok() {}
    }

    fn poll_probes(&mut self, ctx: &egui::Context) {
        let now = ctx.cumulative_frame_nr();
        let mut drained = Vec::new();
        while let Ok(item) = self.rx.get_mut().expect("preview probe channel").try_recv() {
            drained.push(item);
        }
        let any = !drained.is_empty();
        for (path, res) in drained {
            self.probing.remove(&path);
            match res {
                Ok(probe) => {
                    self.evict_if_needed(&path);
                    let frames = Frames::from_probe(&path, probe, PREVIEW_MAX_W);
                    self.entries.insert(path, Entry { frames, last_used: now });
                }
                Err(err) => {
                    self.failed.insert(path, err);
                }
            }
        }
        if any {
            ctx.request_repaint();
        }
    }

    fn evict_if_needed(&mut self, keep: &Path) {
        while self.entries.len() >= MAX_DECODERS {
            let oldest = self.entries.iter().filter(|(p, _)| p.as_path() != keep).min_by_key(|(_, e)| e.last_used).map(|(p, _)| p.clone());
            let Some(victim) = oldest else { break };
            self.entries.remove(&victim);
            self.last_shown.remove(&victim);
        }
    }

    fn ensure_probing(&mut self, path: &Path, ctx: &egui::Context) {
        if self.entries.contains_key(path) || self.probing.contains(path) || self.failed.contains_key(path) {
            return;
        }
        let pb = path.to_path_buf();
        self.probing.insert(pb.clone());
        let tx = self.tx.clone();
        std::thread::Builder::new()
            .name("artlab-film-probe".into())
            .spawn(move || {
                let res = artlab_pipeline::probe_video(&pb).map_err(|e| format!("{e:#}"));
                let _ = tx.send((pb, res));
            })
            .ok();
        ctx.request_repaint_after(std::time::Duration::from_millis(15));
    }

    /// Decode and return the preview texture for `path` at clip-local time `local_t`.
    pub(crate) fn frame_at(&mut self, ctx: &egui::Context, path: &Path, local_t: f64) -> PreviewFrame {
        self.poll_probes(ctx);
        if let Some(err) = self.failed.get(path) {
            return PreviewFrame::Error(err.clone());
        }
        let now = ctx.cumulative_frame_nr();
        if let Some(entry) = self.entries.get_mut(path) {
            entry.last_used = now;
            let freshly_entering = !self.last_shown.get(path).is_some_and(|&f| f + 2 >= now);
            if freshly_entering {
                let want = entry.frames.index_at(local_t);
                // Avoid flashing a stale end-of-clip frame from an earlier pass when re-entering at the start of a clip.
                if entry.frames.shown_index().is_some_and(|shown| shown.abs_diff(want) > 2) {
                    entry.frames.clear_shown();
                }
            }
            self.last_shown.insert(path.to_path_buf(), now);
            if let Some(tex) = entry.frames.frame_at(ctx, local_t) {
                PreviewFrame::Ready(tex.clone())
            } else if let Some(err) = entry.frames.error() {
                PreviewFrame::Error(err.to_string())
            } else {
                PreviewFrame::Loading
            }
        } else {
            self.ensure_probing(path, ctx);
            PreviewFrame::Loading
        }
    }

    /// Pre-probe and pre-decode `path` at `at_secs` (typically `clip.trim_in`, i.e. frame 0) before the playhead arrives.
    /// Does not request repaints once the target frame has decoded and settled.
    pub(crate) fn prewarm(&mut self, ctx: &egui::Context, path: &Path, at_secs: f64) {
        self.poll_probes(ctx);
        if self.failed.contains_key(path) {
            return;
        }
        let now = ctx.cumulative_frame_nr();
        if let Some(entry) = self.entries.get_mut(path) {
            entry.last_used = now;
            if !entry.frames.is_ready_at(ctx, at_secs) {
                let _ = entry.frames.frame_at(ctx, at_secs);
            }
        } else {
            self.ensure_probing(path, ctx);
        }
    }
}
