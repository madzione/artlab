//! Waveforms: each file's peaks (and loudness) read once on a small worker pool, then kept; and how they are drawn.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, mpsc};

use bevy_egui::egui;
use egui::{Color32, Rect, pos2};

/// Columns of peaks kept per file (enough for a stage 2000 points wide).
const COLUMNS: usize = 2048;
/// Bounded number of background waveform decoding threads.
const WORKERS: usize = 2;

#[derive(Debug, Clone)]
pub struct Wave {
    pub seconds: f64,
    /// (lowest, highest) per column, −1..1.
    pub peaks: Vec<(f32, f32)>,
    /// Integrated loudness, LUFS.
    pub loudness: Option<f64>,
    /// Highest sample, dBFS.
    pub peak_db: f64,
}

type Slot = Arc<Mutex<Option<Option<Arc<Wave>>>>>;
type Job = (PathBuf, Slot, egui::Context);

fn pool() -> &'static mpsc::Sender<Job> {
    static TX: OnceLock<mpsc::Sender<Job>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Job>();
        let rx = Arc::new(Mutex::new(rx));
        for n in 0..WORKERS {
            let rx = rx.clone();
            std::thread::Builder::new()
                .name(format!("artlab-wave-{n}"))
                .spawn(move || {
                    loop {
                        let job = {
                            let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                            guard.recv()
                        };
                        let Ok((path, out, ctx)) = job else { break };
                        let wave = artlab_core::sound::Sound::read(&path).ok().map(|s| {
                            Arc::new(Wave {
                                seconds: s.seconds(),
                                peaks: s.peaks(COLUMNS),
                                loudness: s.loudness(),
                                peak_db: 20.0 * (s.peak().max(1e-6) as f64).log10(),
                            })
                        });
                        *out.lock().unwrap_or_else(|e| e.into_inner()) = Some(wave);
                        ctx.request_repaint();
                    }
                })
                .ok();
        }
        tx
    })
}

#[derive(Default)]
pub struct Waves {
    map: HashMap<PathBuf, Slot>,
}

impl Waves {
    /// The file's wave: None while it is being read (the first call queues it), Some(None) when it can't be.
    pub fn get(&mut self, path: &Path, ctx: &egui::Context) -> Option<Option<Arc<Wave>>> {
        let slot = self.map.entry(path.to_path_buf()).or_insert_with(|| {
            let slot: Slot = Arc::default();
            pool().send((path.to_path_buf(), slot.clone(), ctx.clone())).ok();
            slot
        });
        slot.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The wave when it is ready.
    pub fn ready(&mut self, path: &Path, ctx: &egui::Context) -> Option<Arc<Wave>> {
        self.get(path, ctx).flatten()
    }

    pub fn clear(&mut self) {
        self.map.clear();
    }

    pub fn forget(&mut self, path: &Path) {
        self.map.remove(path);
    }
}

/// Draw `peaks` into `r`: columns left of `played` (0..1) in `on`, the rest in `off`.
pub fn draw(painter: &egui::Painter, r: Rect, peaks: &[(f32, f32)], played: Option<f32>, on: Color32, off: Color32) {
    if peaks.is_empty() || r.width() < 2.0 {
        return;
    }
    // A bar every 3 points, 2 wide: thin enough to read as a waveform, wide enough to show the played colour.
    let cols = (r.width() / 3.0).floor().max(1.0) as usize;
    let mid = r.center().y;
    let half = r.height() / 2.0;
    // Louder music fills the height: scale to the highest peak (quiet versions stay visible).
    let top = peaks.iter().fold(0.05f32, |m, (lo, hi)| m.max(lo.abs()).max(hi.abs()));
    let k = 0.95 / top;
    for c in 0..cols {
        let (a, b) = (c * peaks.len() / cols, ((c + 1) * peaks.len() / cols).max(c * peaks.len() / cols + 1).min(peaks.len()));
        let (lo, hi) = peaks[a..b].iter().fold((0.0f32, 0.0f32), |(l, h), (x, y)| (l.min(*x), h.max(*y)));
        let x = r.min.x + (c as f32 + 0.5) * r.width() / cols as f32;
        let y0 = mid - hi * k * half;
        let y1 = (mid - lo * k * half).max(y0 + 1.0);
        let colour = if played.is_some_and(|p| (c as f32 + 0.5) / (cols as f32) <= p) { on } else { off };
        painter.rect_filled(Rect::from_min_max(pos2(x - 1.0, y0), pos2(x + 1.0, y1)), 0, colour);
    }
}
