//! Bounded UI caches for `artlab-app`:
//! - [`MetaCache`]: caches provenance [`Record`]s, image `(width, height, has_alpha)`, and [`VideoProbe`]s
//!   keyed by `(PathBuf, mtime, len)` so draw closures never do per-frame blocking I/O or subprocesses.
//! - [`TextureCache`]: LRU-bounded egui [`TextureHandle`] cache capping GPU VRAM usage.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use artlab_core::provenance::Record;
use artlab_pipeline::VideoProbe;
use bevy_egui::egui;

/// Maximum estimated GPU texture VRAM held in [`TextureCache`] (256 MiB).
const MAX_VRAM_BYTES: usize = 256 << 20;
/// Maximum number of cached texture handles.
const MAX_TEXTURES: usize = 256;
/// Maximum entries per metadata map before pruning oldest entries.
const MAX_META_ENTRIES: usize = 512;
/// How long a cached stat stamp is reused before re-statting the file on disk.
const STAT_TTL: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    len: u64,
    modified: Option<SystemTime>,
}

fn stamp_of(path: &Path) -> Option<FileStamp> {
    let m = std::fs::metadata(path).ok()?;
    Some(FileStamp { len: m.len(), modified: m.modified().ok() })
}

struct MetaEntry<V> {
    stamp: Option<FileStamp>,
    checked: Instant,
    used: u64,
    value: V,
}

type ImageInfoCache = HashMap<PathBuf, MetaEntry<Option<(u32, u32, bool)>>>;

/// Shared `(PathBuf, mtime, len)` metadata cache for all four studios.
#[derive(Default)]
pub struct MetaCache {
    tick: u64,
    /// Generation bumped on `refresh_assets()`; entries checked before `invalidated_at` re-stat on next lookup.
    invalidated_at: Option<Instant>,
    records: HashMap<PathBuf, MetaEntry<Option<Arc<Record>>>>,
    images: ImageInfoCache,
    videos: HashMap<PathBuf, MetaEntry<Option<VideoProbe>>>,
}

impl MetaCache {
    /// Mark all cached metadata for re-validation on next read (cheap: does not discard unchanged entries).
    pub fn invalidate(&mut self) {
        self.invalidated_at = Some(Instant::now());
    }

    /// Drop every cached path and value (used when hiding hidden assets).
    pub fn clear(&mut self) {
        self.records.clear();
        self.images.clear();
        self.videos.clear();
        self.invalidated_at = None;
    }

    fn fresh(invalidated_at: Option<Instant>, checked: Instant) -> bool {
        if let Some(inv) = invalidated_at
            && checked < inv
        {
            return false;
        }
        checked.elapsed() < STAT_TTL
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn prune<V>(map: &mut HashMap<PathBuf, MetaEntry<V>>) {
        if map.len() <= MAX_META_ENTRIES {
            return;
        }
        let mut by_age: Vec<(u64, PathBuf)> = map.iter().map(|(k, v)| (v.used, k.clone())).collect();
        by_age.sort_by_key(|(u, _)| *u);
        let drop_n = map.len() - MAX_META_ENTRIES * 3 / 4;
        for (_, k) in by_age.into_iter().take(drop_n) {
            map.remove(&k);
        }
    }

    /// Cached `Record::read(path)` keyed by `(PathBuf, mtime, len)` of the provenance sidecar.
    pub fn record(&mut self, path: &Path) -> Option<Arc<Record>> {
        let tick = self.next_tick();
        let inv = self.invalidated_at;
        let prov = Record::path_for(path);
        if let Some(e) = self.records.get_mut(path) {
            e.used = tick;
            if Self::fresh(inv, e.checked) {
                return e.value.clone();
            }
            let now_stamp = stamp_of(&prov);
            e.checked = Instant::now();
            if e.stamp == now_stamp {
                return e.value.clone();
            }
            let val = Record::read(path).map(Arc::new);
            e.stamp = now_stamp;
            e.value = val.clone();
            return val;
        }
        let stamp = stamp_of(&prov);
        let val = Record::read(path).map(Arc::new);
        self.records.insert(path.to_path_buf(), MetaEntry { stamp, checked: Instant::now(), used: tick, value: val.clone() });
        Self::prune(&mut self.records);
        val
    }

    /// Cached `(width, height, has_alpha)` for a picture file.
    pub fn image_info(&mut self, path: &Path) -> Option<(u32, u32, bool)> {
        let tick = self.next_tick();
        let inv = self.invalidated_at;
        if let Some(e) = self.images.get_mut(path) {
            e.used = tick;
            if Self::fresh(inv, e.checked) {
                return e.value;
            }
            let now_stamp = stamp_of(path);
            e.checked = Instant::now();
            if e.stamp == now_stamp {
                return e.value;
            }
            let val = read_image_info(path);
            e.stamp = now_stamp;
            e.value = val;
            return val;
        }
        let stamp = stamp_of(path);
        let val = read_image_info(path);
        self.images.insert(path.to_path_buf(), MetaEntry { stamp, checked: Instant::now(), used: tick, value: val });
        Self::prune(&mut self.images);
        val
    }

    /// Cached `artlab_pipeline::probe_video(path)` keyed by `(PathBuf, mtime, len)`.
    pub fn video_probe(&mut self, path: &Path) -> Option<VideoProbe> {
        let tick = self.next_tick();
        let inv = self.invalidated_at;
        if let Some(e) = self.videos.get_mut(path) {
            e.used = tick;
            if Self::fresh(inv, e.checked) {
                return e.value;
            }
            let now_stamp = stamp_of(path);
            e.checked = Instant::now();
            if e.stamp == now_stamp {
                return e.value;
            }
            let val = artlab_pipeline::probe_video(path).ok();
            e.stamp = now_stamp;
            e.value = val;
            return val;
        }
        let stamp = stamp_of(path);
        let val = artlab_pipeline::probe_video(path).ok();
        self.videos.insert(path.to_path_buf(), MetaEntry { stamp, checked: Instant::now(), used: tick, value: val });
        Self::prune(&mut self.videos);
        val
    }
}

fn read_image_info(path: &Path) -> Option<(u32, u32, bool)> {
    let (w, h) = artlab_geo::picture::dimensions(path).ok()?;
    let alpha = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png"))
        && image::ImageReader::open(path)
            .ok()
            .and_then(|r| r.with_guessed_format().ok())
            .and_then(|r| r.into_decoder().ok())
            .is_some_and(|d| image::ImageDecoder::color_type(&d).has_alpha());
    Some((w, h, alpha))
}

struct TexEntry {
    handle: Option<egui::TextureHandle>,
    bytes: usize,
    used: u64,
}

/// LRU-bounded GPU texture handle cache for thumbnails and stage pictures.
#[derive(Default)]
pub struct TextureCache {
    tick: u64,
    total_bytes: usize,
    map: HashMap<(PathBuf, u32), TexEntry>,
}

impl TextureCache {
    pub fn get(&mut self, key: &(PathBuf, u32)) -> Option<Option<egui::TextureHandle>> {
        let entry = self.map.get_mut(key)?;
        self.tick = self.tick.wrapping_add(1);
        entry.used = self.tick;
        Some(entry.handle.clone())
    }

    pub fn insert(&mut self, key: (PathBuf, u32), handle: Option<egui::TextureHandle>) {
        let bytes = handle.as_ref().map_or(0, |h| {
            let [w, h] = h.size();
            w.saturating_mul(h).saturating_mul(4)
        });
        self.tick = self.tick.wrapping_add(1);
        if let Some(old) = self.map.insert(key, TexEntry { handle, bytes, used: self.tick }) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.evict();
    }

    fn evict(&mut self) {
        if self.total_bytes <= MAX_VRAM_BYTES && self.map.len() <= MAX_TEXTURES {
            return;
        }
        let mut by_age: Vec<(u64, (PathBuf, u32))> = self.map.iter().map(|(k, v)| (v.used, k.clone())).collect();
        by_age.sort_by_key(|(u, _)| *u);
        for (_, k) in by_age {
            if self.total_bytes <= MAX_VRAM_BYTES * 3 / 4 && self.map.len() <= MAX_TEXTURES * 3 / 4 {
                break;
            }
            if let Some(old) = self.map.remove(&k) {
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
            }
        }
    }

    pub fn retain(&mut self, mut f: impl FnMut(&(PathBuf, u32), &mut Option<egui::TextureHandle>) -> bool) {
        let mut total = 0usize;
        self.map.retain(|k, v| {
            let keep = f(k, &mut v.handle);
            if keep {
                total = total.saturating_add(v.bytes);
            }
            keep
        });
        self.total_bytes = total;
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.total_bytes = 0;
    }
}
