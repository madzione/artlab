//! The Library: one folder per asset, each with an `asset.json` that says what was asked for
//! and which step produced which file.
//!
//! ```text
//! <library_dir>/<asset-id>/
//!     asset.json
//!     picture-1.png  picture-1.png.provenance.json
//!     cutout-1.png   ...
//!     back-1.png  back-1-drawn.png      (more views: the back cut-out, and the picture it came from)
//!     model-1/ model.glb  model.post.bin  model.svviews/  log.txt
//!     finished-1/ finished.glb ...       (old quick finish)
//!     gameready-1/ <name>.glb  <name>-lod1.glb  <name>-quads.obj  textures  report.json
//!     rig-1/ <name>.glb  rig.json            (characters: skeleton + weights on the game-ready model)
//!     animated-1/ <name>.glb  moves.json      (the rig with one animation per move)
//! ```
//! Re-running a step makes a new version (`-2`, `-3`, ...); the asset points at the current one.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};

use crate::plan::{Have, Step, Want};
use crate::vault::Vault;

pub type AssetId = String;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "state", content = "message")]
pub enum StepState {
    Queued,
    Running,
    Done,
    Failed(String),
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepRecord {
    pub state: StepState,
    /// Every version this step has made, oldest first, relative to the asset folder.
    #[serde(default)]
    pub versions: Vec<PathBuf>,
    /// Index into `versions` of the one later steps build on.
    #[serde(default)]
    pub current: Option<usize>,
    #[serde(default)]
    pub seconds: Option<f64>,
    #[serde(default)]
    pub updated: Option<DateTime<Local>>,
}

impl StepRecord {
    pub fn current_file(&self) -> Option<&Path> {
        self.current.and_then(|i| self.versions.get(i)).map(|p| p.as_path())
    }

    /// The number people see for version `index` ("v3"): the one in its file name, so it stays the same
    /// after an older version is deleted.
    pub fn number(&self, index: usize) -> usize {
        self.versions.get(index).and_then(|p| version_number(p)).unwrap_or(index + 1)
    }

    /// The number of the current version.
    pub fn current_number(&self) -> Option<usize> {
        self.current.map(|i| self.number(i))
    }
}

/// `model-3/model.glb` → `model-3`, `back-2.png` → `back-2`: the name every file of one version starts with.
pub fn version_unit(rel: &Path) -> Option<String> {
    let mut parts = rel.components();
    let first = parts.next()?.as_os_str().to_string_lossy().into_owned();
    if parts.next().is_some() {
        return Some(first);
    }
    Path::new(&first).file_stem().map(|s| s.to_string_lossy().into_owned())
}

/// The version number in a version's file name (`model-3/…` → 3).
pub fn version_number(rel: &Path) -> Option<usize> {
    version_unit(rel)?.rsplit_once('-')?.1.parse().ok()
}

/// Why a step's current version is out of date.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stale {
    /// Built from version `built_on` of `step` (indices into its versions); `current` is current now.
    Older { step: Step, built_on: usize, current: usize },
    /// Built from the current version of this step, which is itself out of date.
    Upstream(Step),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Asset {
    pub id: AssetId,
    pub name: String,
    pub created: DateTime<Local>,
    pub have: Have,
    pub want: Want,
    /// What the person typed.
    #[serde(default)]
    pub description: String,
    /// What was sent to the picture engine (description + goal wording).
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub seed: u64,
    /// The steps this asset is meant to go through, in order.
    pub plan: Vec<Step>,
    #[serde(default)]
    pub steps: BTreeMap<Step, StepRecord>,
    /// The highest version number deleted per step, so a new version never takes a deleted one's number
    /// (other versions' provenance names it).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub deleted: BTreeMap<Step, usize>,
    /// Boards the person put it on (the Image studio's Gallery, docs/image-studio.md), in the order made.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub boards: Vec<String>,
    /// Kept out of sight: the studio and `artlab list` leave it out until hidden ones are asked for (docs/hidden-assets.md#hiding).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hidden: bool,
    /// For a record of the Music studio (docs/music-studio.md#records): its artist, style and songs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record: Option<crate::records::RecordInfo>,
    /// For a film of the Video studio (docs/video-studio.md#films): its look, cast references, tracks and clips.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub film: Option<crate::films::FilmInfo>,
    /// Separated audio per song version, keyed by version unit (e.g. `"music-1"` → stems in `music-1-stems/`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub stems: BTreeMap<String, crate::stems::VersionStems>,
}

impl Asset {
    pub fn step(&self, step: Step) -> Option<&StepRecord> {
        self.steps.get(&step)
    }

    /// The current file of `step`, relative to the asset folder.
    pub fn current(&self, step: Step) -> Option<&Path> {
        self.steps.get(&step).and_then(|r| r.current_file())
    }

    /// Whether the current version of `step` was built from something other than what is current
    /// now: an older version of the step before it, or one that is out of date itself.
    /// `inputs_of` gives the inputs recorded for a file (relative to the asset folder), usually
    /// its provenance. Unknown origins (no record) are never called stale.
    pub fn stale(&self, step: Step, inputs_of: &mut dyn FnMut(&Path) -> Vec<PathBuf>) -> Option<Stale> {
        let cur = self.current(step)?;
        let inputs = inputs_of(cur);
        // The step it was built from: the one whose version is among its inputs (a rig is made from Game-ready or
        // from the 3D model).
        let (up, up_rec, built_on) = step.sources_for(self.want).into_iter().find_map(|up| {
            let rec = self.step(up)?;
            let built_on = rec.versions.iter().position(|v| inputs.iter().any(|i| i.ends_with(v)))?;
            Some((up, rec, built_on))
        })?;
        let current = up_rec.current?;
        if built_on != current {
            return Some(Stale::Older { step: up, built_on, current });
        }
        self.stale(up, inputs_of).map(|_| Stale::Upstream(up))
    }

    /// The step the current version of `step` was built from, by its recorded inputs (None: unknown origin).
    pub fn built_from(&self, step: Step, inputs_of: &mut dyn FnMut(&Path) -> Vec<PathBuf>) -> Option<Step> {
        let inputs = inputs_of(self.current(step)?);
        step.sources_for(self.want)
            .into_iter()
            .find(|up| self.step(*up).is_some_and(|r| r.versions.iter().any(|v| inputs.iter().any(|i| i.ends_with(v)))))
    }

    /// The most finished model that is up to date (falling back to the most finished one).
    pub fn shown_model(&self, inputs_of: &mut dyn FnMut(&Path) -> Vec<PathBuf>) -> Option<&Path> {
        let fresh = Step::MODELS.into_iter().find(|s| self.current(*s).is_some() && self.stale(*s, inputs_of).is_none());
        fresh.or_else(|| Step::MODELS.into_iter().find(|s| self.current(*s).is_some())).and_then(|s| self.current(s))
    }

    /// Separated stems saved for `Step::Music` version `index`, if any.
    pub fn version_stems(&self, index: usize) -> Option<&crate::stems::VersionStems> {
        let rel = self.step(Step::Music)?.versions.get(index)?;
        let unit = version_unit(rel)?;
        self.stems.get(&unit).filter(|s| !s.stems.is_empty())
    }

    /// Separation status for this song's current version: `Current` when the current version has
    /// separated stems, `Outdated` when only another (older) version has separated stems, `None`
    /// when no version has separated stems.
    pub fn stems_status(&self) -> Option<crate::stems::StemsStatus> {
        let current = self.step(Step::Music)?.current?;
        self.stems_status_for(current)
    }

    /// Separation status when viewing `Step::Music` version `index`: `Current` if `index` has its
    /// own separated stems, `Outdated` if `index` does not while another version of this song does.
    pub fn stems_status_for(&self, index: usize) -> Option<crate::stems::StemsStatus> {
        let rec = self.step(Step::Music)?;
        let rel = rec.versions.get(index)?;
        let unit = version_unit(rel)?;
        let number = rec.number(index);
        if let Some(s) = self.stems.get(&unit).filter(|s| !s.stems.is_empty()) {
            return Some(crate::stems::StemsStatus::Current { version: index, unit, number, count: s.stems.len() });
        }
        // Check other versions (newest first) to see if separated audio exists from an older/other version.
        for (i, v) in rec.versions.iter().enumerate().rev() {
            if i == index {
                continue;
            }
            let Some(u) = version_unit(v) else { continue };
            if let Some(s) = self.stems.get(&u).filter(|s| !s.stems.is_empty()) {
                return Some(crate::stems::StemsStatus::Outdated {
                    from_version: i,
                    from_unit: u,
                    from_number: rec.number(i),
                    current_number: number,
                    count: s.stems.len(),
                });
            }
        }
        None
    }

    /// The most advanced step that has a file, for the Library's status line.
    pub fn latest_done(&self) -> Option<Step> {
        Step::ALL.iter().rev().copied().find(|s| self.current(*s).is_some())
    }

    pub fn status_line(&self) -> String {
        if let Some((step, rec)) = self.steps.iter().find(|(_, r)| matches!(r.state, StepState::Running | StepState::Queued)) {
            return match rec.state {
                StepState::Running => format!("{}…", step.label()),
                _ => format!("Waiting: {}", step.label()),
            };
        }
        if let Some((step, _)) = self.steps.iter().find(|(_, r)| matches!(r.state, StepState::Failed(_))) {
            return format!("Stopped at {}", step.label());
        }
        match self.latest_done() {
            Some(s) => s.label().to_string(),
            None => "New".to_string(),
        }
    }
}

/// A short, file-name-safe slug of a description.
pub fn slug(text: &str, limit: usize) -> String {
    let mut out = String::new();
    let mut dash = false;
    for c in text.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
            dash = false;
        } else if !dash && !out.is_empty() {
            out.push('-');
            dash = true;
        }
        if out.len() >= limit {
            break;
        }
    }
    let s = out.trim_end_matches('-').to_string();
    if s.is_empty() { "asset".into() } else { s }
}

#[derive(Debug, Clone)]
pub struct Library {
    root: PathBuf,
    /// Where deleted files go instead of the desktop trash (tests).
    trash: Option<PathBuf>,
    /// Hide what is made or changed through this Library ([`Library::hiding`]).
    hide_new: bool,
    /// The encrypted folder for hidden assets (docs/hidden-assets.md#encryption): while it is open, they are found in there.
    vault: Option<Arc<Vault>>,
    /// Logs and work files go into the encrypted folder too ([`Library::apart`]).
    apart: bool,
}

pub(crate) const ASSET_FILE: &str = "asset.json";

impl Library {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into(), trash: None, hide_new: false, vault: None, apart: false }
    }

    /// Send deleted files to `trash` (a folder with `files/` and `info/`) instead of the desktop trash.
    pub fn with_trash(mut self, trash: impl Into<PathBuf>) -> Self {
        self.trash = Some(trash.into());
        self
    }

    /// With `on`, assets made through this Library are hidden from their first record on, and so is an asset that gets
    /// a new run or version through it (docs/hidden-assets.md#hiding).
    pub fn hiding(mut self, on: bool) -> Self {
        self.hide_new = on;
        self
    }

    /// With the encrypted folder of this library.
    pub fn with_vault(mut self, vault: Arc<Vault>) -> Self {
        self.vault = Some(vault);
        self
    }

    /// For a run of hidden work: the logs and work files all assets share are kept in the encrypted folder instead.
    pub fn apart(mut self, on: bool) -> Self {
        self.apart = on;
        self
    }

    fn open_vault(&self) -> Option<&Vault> {
        self.vault.as_deref().filter(|v| v.is_open())
    }

    /// Whether `id` lies in the encrypted folder.
    pub fn encrypted(&self, id: &str) -> bool {
        self.vault.as_ref().is_some_and(|v| v.has(id))
    }

    pub(crate) fn vault_ref(&self) -> Option<&Vault> {
        self.vault.as_deref()
    }

    /// Where work and logs that belong to no asset go: the library, or the encrypted folder for hidden work.
    fn shared(&self) -> &Path {
        match self.open_vault() {
            Some(v) if self.apart || self.hide_new => v.path(),
            _ => &self.root,
        }
    }

    /// Logs of engines that serve many runs (`sd-server.log`, `llama.log`): they hold prompts.
    pub fn logs(&self) -> PathBuf {
        self.shared().join(".logs")
    }

    /// Work files of the prompt helper: small pictures, frames of clips.
    pub fn words_work(&self) -> PathBuf {
        self.shared().join(".work").join("words")
    }

    /// What was found in pictures (Image › Extract): masks, by search.
    pub fn extract_work(&self) -> PathBuf {
        self.shared().join(".work").join("extract")
    }

    /// Rendered sketches queued from Image › Generate before their version is written.
    pub fn sketch_work(&self) -> PathBuf {
        self.shared().join(".work").join("sketch")
    }

    /// Where saved voices are written: in the encrypted folder while creating hidden work, else `<library>/voices`.
    pub fn voices_root(&self) -> PathBuf {
        self.shared().join(crate::voices::VOICES_DIR)
    }

    /// The encrypted vault's `voices/` folder when the vault is currently open.
    pub fn vault_voices_root(&self) -> Option<PathBuf> {
        self.open_vault().map(|v| v.path().join(crate::voices::VOICES_DIR))
    }

    /// Where saved art styles are written: in the encrypted folder while creating hidden work, else `<library>/styles`.
    pub fn styles_root(&self) -> PathBuf {
        self.shared().join(crate::styles::STYLES_DIR)
    }

    /// The encrypted vault's `styles/` folder when the vault is currently open.
    pub fn vault_styles_root(&self) -> Option<PathBuf> {
        self.open_vault().map(|v| v.path().join(crate::styles::STYLES_DIR))
    }

    /// Move a library-owned path to the appropriate trash (vault trash when inside the vault, else desktop/fallback).
    pub fn discard_path(&self, path: &Path) -> Result<PathBuf> {
        self.discard(path)
    }

    fn discard(&self, path: &Path) -> Result<PathBuf> {
        // Hidden assets never go to the desktop trash, which isn't encrypted.
        if let Some(v) = self.open_vault().filter(|v| path.starts_with(v.path())) {
            return crate::trash::move_to_trash_at(&v.path().join(crate::vault::TRASH), path);
        }
        let fallback = self.root.join(".trash");
        match &self.trash {
            Some(t) => crate::trash::move_to_trash_at(t, path),
            None => crate::trash::move_to_trash(path, &fallback),
        }
    }

    pub fn hides_new(&self) -> bool {
        self.hide_new
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Whether `id` is a plain single path component (no traversal, separators, leading dot, or NUL).
    pub fn valid_id(id: &str) -> bool {
        !id.is_empty() && !id.starts_with('.') && !id.contains(['/', '\\', '\0'])
    }

    /// The folder of an asset: in the library, or in the encrypted folder while that is open.
    pub fn dir(&self, id: &str) -> PathBuf {
        if !Self::valid_id(id) {
            return self.root.join(".invalid");
        }
        match &self.vault {
            Some(v) if v.has(id) => v.path().join(id),
            _ => self.root.join(id),
        }
    }

    /// Make a new, empty asset folder and record.
    pub fn create(&self, have: Have, want: Want, description: &str, prompt: &str, seed: u64, plan: Vec<Step>) -> Result<Asset> {
        let vault = self.vault.as_deref().filter(|v| self.hide_new && v.exists());
        if vault.is_some_and(|v| !v.is_open()) {
            bail!("Hidden assets are locked. Show them first (it asks for the password).");
        }
        let created = Local::now();
        let name_src = if description.trim().is_empty() { want.goal() } else { description };
        // The folder's name shows in file managers: a hidden asset's doesn't say what was asked for.
        let words = if self.hide_new { String::new() } else { slug(name_src, 32) };
        let base = format!("{}-{}", created.format("%Y%m%d-%H%M%S"), if words.is_empty() { "asset" } else { &words });
        let mut id = base.clone();
        let mut n = 2;
        while self.dir(&id).exists() || self.root.join(&id).exists() {
            id = format!("{base}-{n}");
            n += 1;
        }
        match vault {
            Some(v) => {
                // Not `create_dir_all`: if it were locked this moment, that would make a plain folder in its place.
                std::fs::create_dir(v.path().join(&id)).context("making the asset in the encrypted folder")?;
                v.note(&id, true);
            }
            None => std::fs::create_dir_all(self.dir(&id))?,
        }
        let asset = Asset {
            id,
            name: crate::recipes::normalize(name_src).chars().take(60).collect(),
            created,
            have,
            want,
            description: description.to_string(),
            prompt: prompt.to_string(),
            seed,
            plan,
            steps: BTreeMap::new(),
            deleted: BTreeMap::new(),
            boards: Vec::new(),
            hidden: self.hide_new,
            record: None,
            film: None,
            stems: BTreeMap::new(),
        };
        self.save(&asset)?;
        Ok(asset)
    }

    /// Write the record whole. Readers never see a part-written file: it is written beside the record under a
    /// name of its own (two saves at once must not share one) and renamed over it.
    pub fn save(&self, asset: &Asset) -> Result<()> {
        static N: AtomicU64 = AtomicU64::new(0);
        if !Self::valid_id(&asset.id) {
            bail!("{} is not a valid asset id", asset.id);
        }
        // The folder isn't made here: a late save of an asset that is locked away, or deleted, must not bring it back
        // as a plain folder with its words in it.
        let dir = self.dir(&asset.id);
        let path = dir.join(ASSET_FILE);
        let tmp = dir.join(format!("{ASSET_FILE}.{}-{}.tmp", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        if let Err(e) = std::fs::write(&tmp, serde_json::to_string_pretty(asset)?).and_then(|_| std::fs::rename(&tmp, &path)) {
            std::fs::remove_file(&tmp).ok();
            return Err(e).with_context(|| format!("writing {}", path.display()));
        }
        Ok(())
    }

    /// Change an asset's record: `change` runs on the record as it is on disk now, not on the caller's copy
    /// (the GPU worker and the studio both write records, and a stale copy saved over a newer one loses
    /// versions), under a lock shared by every Library in this process. `asset` becomes the saved record.
    pub(crate) fn modify<T>(&self, asset: &mut Asset, change: impl FnOnce(&mut Asset) -> Result<T>) -> Result<T> {
        static RECORDS: Mutex<()> = Mutex::new(());
        let _held = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
        let mut fresh = match self.load(&asset.id) {
            Ok(a) => a,
            Err(_) if !self.dir(&asset.id).join(ASSET_FILE).exists() => asset.clone(),
            Err(e) => return Err(e),
        };
        let out = change(&mut fresh)?;
        self.save(&fresh)?;
        *asset = fresh;
        Ok(out)
    }

    pub fn load(&self, id: &str) -> Result<Asset> {
        if !Self::valid_id(id) {
            bail!("{id} is not a valid asset id");
        }
        let path = self.dir(id).join(ASSET_FILE);
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    /// Every asset, newest first. Folders without a readable `asset.json` are skipped.
    pub fn list(&self) -> Vec<Asset> {
        let inside = self.vault.as_ref().map(|v| v.read_ids()).unwrap_or_default();
        let mut assets: Vec<Asset> = std::fs::read_dir(&self.root)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().join(ASSET_FILE).is_file())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            // Folders with a dot are artlab's own (a copy on its way, docs/hidden-assets.md#encryption).
            .filter(|id| !id.starts_with('.') && !inside.contains(id))
            .filter_map(|id| self.load(&id).ok())
            .collect();
        assets.extend(inside.iter().filter_map(|id| self.load(id).ok()));
        assets.sort_by_key(|a| std::cmp::Reverse(a.created));
        assets
    }

    /// The path for the next version of `step`'s output: `<step>-<n><suffix>`.
    /// `suffix` is ".png" for a file, or "" for a folder.
    /// Numbers are never reused: after a deleted version the next one still counts on.
    pub fn next_version_path(&self, asset: &Asset, step: Step, suffix: &str) -> PathBuf {
        let rec = asset.step(step);
        let highest = rec.map(|r| (0..r.versions.len()).map(|i| r.number(i)).max().unwrap_or(0)).unwrap_or(0);
        let dir = self.dir(&asset.id);
        let key = step_key(step);
        let gone = asset.deleted.get(&step).copied().unwrap_or(0);
        let mut n = highest.max(rec.map_or(0, |r| r.versions.len())).max(gone) + 1;
        // A number whose files are still on disk (a version deleted from the record by hand, or a run that
        // failed after writing) is skipped too.
        while std::fs::read_dir(&dir).is_ok_and(|mut d| {
            d.any(|e| {
                e.is_ok_and(|e| {
                    let name = e.file_name().to_string_lossy().into_owned();
                    let unit = format!("{key}-{n}");
                    name == unit || name.starts_with(&format!("{unit}.")) || name.starts_with(&format!("{unit}-"))
                })
            })
        }) {
            n += 1;
        }
        PathBuf::from(format!("{key}-{n}{suffix}"))
    }

    /// Every file and folder of version `index` of `step` (absolute): its folder, or its file with the files
    /// beside it that share its name (`back-2-left.png`, `back-2.png.provenance.json`) and its log.
    pub fn version_files(&self, asset: &Asset, step: Step, index: usize) -> Vec<PathBuf> {
        let Some(rel) = asset.step(step).and_then(|r| r.versions.get(index)) else { return Vec::new() };
        let dir = self.dir(&asset.id);
        let Some(unit) = version_unit(rel) else { return Vec::new() };
        let mut out: Vec<PathBuf> = std::fs::read_dir(&dir)
            .map(|d| {
                d.flatten()
                    .filter(|e| {
                        let name = e.file_name().to_string_lossy().into_owned();
                        name == unit || name.starts_with(&format!("{unit}.")) || name.starts_with(&format!("{unit}-"))
                    })
                    .map(|e| e.path())
                    .collect()
            })
            .unwrap_or_default();
        let log = dir.join("logs").join(format!("{unit}.log"));
        if log.is_file() {
            out.push(log);
        }
        out.sort();
        out
    }

    /// Versions of later steps that were made from version `index` of `step` (from their provenance).
    pub fn used_by(&self, asset: &Asset, step: Step, index: usize) -> Vec<(Step, usize)> {
        let Some(rel) = asset.step(step).and_then(|r| r.versions.get(index)) else { return Vec::new() };
        let dir = self.dir(&asset.id);
        let mut out = Vec::new();
        for (s, rec) in &asset.steps {
            if *s == step {
                continue;
            }
            for (i, v) in rec.versions.iter().enumerate() {
                if crate::provenance::Record::inputs_of(&dir.join(v)).iter().any(|p| p.ends_with(rel)) {
                    out.push((*s, i));
                }
            }
        }
        out
    }

    /// Delete version `index` of `step`: its files go to the trash and it leaves the record. When it was the
    /// one in use, the newest remaining version is used instead. Refused while the step is running.
    pub fn delete_version(&self, asset: &mut Asset, step: Step, index: usize) -> Result<()> {
        self.modify(asset, |asset| self.delete_version_in(asset, step, index))
    }

    fn delete_version_in(&self, asset: &mut Asset, step: Step, index: usize) -> Result<()> {
        let Some(rec) = asset.steps.get(&step) else { bail!("{} has no versions", step.label()) };
        if matches!(rec.state, StepState::Running | StepState::Queued) {
            bail!("{} is running; wait for it to finish", step.label());
        }
        if index >= rec.versions.len() {
            bail!("no version {index}");
        }
        let number = rec.number(index);
        let removed_unit = (step == Step::Music).then(|| rec.versions.get(index).and_then(|p| version_unit(p))).flatten();
        for f in self.version_files(asset, step, index) {
            self.discard(&f)?;
        }
        if let Some(unit) = removed_unit {
            asset.stems.remove(&unit);
        }
        let gone = asset.deleted.entry(step).or_default();
        *gone = (*gone).max(number);
        let rec = asset.steps.get_mut(&step).expect("checked above");
        rec.versions.remove(index);
        rec.current = match rec.current {
            _ if rec.versions.is_empty() => None,
            Some(c) if c == index => Some(rec.versions.len() - 1),
            Some(c) if c > index => Some(c - 1),
            c => c,
        };
        if rec.versions.is_empty() {
            asset.steps.remove(&step);
        }
        Ok(())
    }

    /// Delete a whole asset: its folder goes to the trash.
    pub fn delete_asset(&self, id: &str) -> Result<()> {
        if !Self::valid_id(id) {
            bail!("{id} is not an asset of this library");
        }
        let dir = self.dir(id);
        if !dir.join(ASSET_FILE).is_file() {
            bail!("{id} is not an asset of this library");
        }
        let inside = self.encrypted(id);
        self.discard(&dir)?;
        if let Some(v) = self.vault.as_ref().filter(|_| inside) {
            v.note(id, false);
        }
        Ok(())
    }

    /// Delete one of the Library's own moves (`moves/<id>/`, made from a sentence): its folder goes to the trash.
    /// Characters that play it keep it in the Moves versions made so far.
    pub fn delete_move(&self, id: &str) -> Result<()> {
        let dir = crate::moves::OwnMove::dir(&self.root, id);
        let plain = !id.is_empty() && !id.starts_with('.') && !id.contains(['/', '\\']);
        if !plain || !dir.join("move.json").is_file() {
            bail!("{id} is not one of the Library's own moves");
        }
        self.discard(&dir)?;
        Ok(())
    }

    /// Absolute path of a file stored relative to the asset folder.
    pub fn abs(&self, asset: &Asset, rel: &Path) -> PathBuf {
        self.dir(&asset.id).join(rel)
    }

    /// Record a step's state; `file` (relative) is added as a new current version when given.
    pub fn set_step(&self, asset: &mut Asset, step: Step, state: StepState, file: Option<PathBuf>, seconds: Option<f64>) -> Result<()> {
        self.modify(asset, |asset| {
            let rec = asset.steps.entry(step).or_insert(StepRecord {
                state: StepState::Queued,
                versions: Vec::new(),
                current: None,
                seconds: None,
                updated: None,
            });
            rec.state = state;
            if let Some(f) = file {
                rec.versions.push(f);
                rec.current = Some(rec.versions.len() - 1);
            }
            if seconds.is_some() {
                rec.seconds = seconds;
            }
            rec.updated = Some(Local::now());
            asset.hidden |= self.hide_new;
            Ok(())
        })
    }

    /// Record separated stems saved for song version `unit` (e.g. `"music-1"`).
    pub fn set_version_stems(&self, asset: &mut Asset, unit: &str, stems: crate::stems::VersionStems) -> Result<()> {
        self.modify(asset, |asset| {
            if stems.stems.is_empty() {
                asset.stems.remove(unit);
            } else {
                asset.stems.insert(unit.to_string(), stems);
            }
            asset.hidden |= self.hide_new;
            Ok(())
        })
    }

    /// Delete one separated stem (`key`) from song version `unit` (e.g. `"music-1"`): its WAV and
    /// provenance sidecar go to the trash, and it leaves the version's stem list (removing the
    /// `<unit>-stems` folder once empty). Refused while the song's Music step is running.
    pub fn delete_version_stem(&self, asset: &mut Asset, unit: &str, key: &str) -> Result<()> {
        self.modify(asset, |asset| {
            if asset.step(Step::Music).is_some_and(|r| matches!(r.state, StepState::Running | StepState::Queued)) {
                bail!("Music is running; wait for it to finish");
            }
            let rel = asset
                .stems
                .get(unit)
                .and_then(|vs| vs.stems.iter().find(|e| e.key == key))
                .map(|e| e.file.clone())
                .with_context(|| format!("no {key} stem on {unit}"))?;
            let wav = self.abs(asset, &rel);
            if wav.exists() {
                self.discard(&wav)?;
            }
            let prov = crate::provenance::Record::path_for(&wav);
            if prov.exists() {
                self.discard(&prov)?;
            }
            let empty = if let Some(vs) = asset.stems.get_mut(unit) {
                vs.stems.retain(|e| e.key != key);
                vs.stems.is_empty()
            } else {
                false
            };
            if empty {
                asset.stems.remove(unit);
                let dir = self.dir(&asset.id).join(crate::stems::stems_dir_name(unit));
                std::fs::remove_dir(dir).ok();
            }
            Ok(())
        })
    }

    /// Hide an asset, or show it again. Safe while a run writes the record.
    pub fn set_hidden(&self, id: &str, hidden: bool) -> Result<()> {
        let mut asset = self.load(id)?;
        self.modify(&mut asset, |a| {
            a.hidden = hidden;
            Ok(())
        })
    }

    /// Hide an asset about to be changed, if this Library hides what is made (runs whose record changes only when they
    /// are done, by then maybe with hidden assets out of sight again).
    pub fn hide_if_hiding(&self, id: &str) -> Result<()> {
        if self.hide_new { self.set_hidden(id, true) } else { Ok(()) }
    }

    /// Give an asset the name it is shown by (the description stays as it was). Safe while a run writes the record.
    pub fn rename(&self, asset: &mut Asset, name: &str) -> Result<()> {
        let name: String = name.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(80).collect();
        if name.is_empty() {
            bail!("A name can't be empty.");
        }
        self.modify(asset, |asset| {
            asset.name = name;
            Ok(())
        })
    }

    /// Pick which version of a step later steps build on.
    pub fn use_version(&self, asset: &mut Asset, step: Step, index: usize) -> Result<()> {
        self.modify(asset, |asset| {
            let Some(rec) = asset.steps.get_mut(&step) else { bail!("{} has no versions", step.label()) };
            if index >= rec.versions.len() {
                bail!("no version {index}");
            }
            rec.current = Some(index);
            Ok(())
        })
    }

    /// Mark any step left Running/Queued by a crash or quit as Cancelled. Run once at start-up.
    pub fn recover(&self) -> Result<usize> {
        self.recover_those(&|_| true)
    }

    /// The same for encrypted assets, once they can be read; not for those that are `busy`.
    pub fn recover_encrypted(&self, busy: &dyn Fn(&str) -> bool) -> Result<usize> {
        self.recover_those(&|id| self.encrypted(id) && !busy(id))
    }

    fn recover_those(&self, which: &dyn Fn(&str) -> bool) -> Result<usize> {
        let mut n = 0;
        for mut a in self.list().into_iter().filter(|a| which(&a.id)) {
            if a.steps.values().any(|r| matches!(r.state, StepState::Running | StepState::Queued)) {
                n += self.modify(&mut a, |a| {
                    let mut count = 0;
                    for rec in a.steps.values_mut() {
                        if matches!(rec.state, StepState::Running | StepState::Queued) {
                            rec.state = StepState::Cancelled;
                            count += 1;
                        }
                    }
                    Ok(count)
                })?;
            }
        }
        Ok(n)
    }
}

pub fn step_key(step: Step) -> &'static str {
    match step {
        Step::Picture => "picture",
        Step::Cutout => "cutout",
        Step::Back => "back",
        Step::Model => "model",
        Step::Split => "split",
        Step::Finished => "finished",
        Step::GameReady => "gameready",
        Step::Rig => "rig",
        Step::Animate => "animated",
        Step::Music => "music",
        Step::Video => "video",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::plan_for;

    #[test]
    fn rename_keeps_versions_written_meanwhile() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let mut a = lib.create(Have::Idea, Want::Music, "dark synthwave, 110 BPM", "p", 1, vec![Step::Music]).unwrap();
        let mut stale = a.clone();
        lib.set_step(&mut a, Step::Music, StepState::Done, Some("music-1.wav".into()), None).unwrap();
        lib.rename(&mut stale, "  Neon   Rain ").unwrap();
        let back = lib.load(&a.id).unwrap();
        assert_eq!(back.name, "Neon Rain");
        assert_eq!(back.description, "dark synthwave, 110 BPM");
        assert_eq!(back.step(Step::Music).unwrap().versions.len(), 1);
        assert!(lib.rename(&mut stale, "   ").is_err());
    }

    #[test]
    fn record_changes_from_stale_copies_and_threads_are_kept() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let a = lib.create(Have::Idea, Want::Picture, "a store", "p", 1, vec![Step::Picture]).unwrap();
        // Four pictures recorded at once from copies loaded before any of them (the batch in Image · Generate,
        // the GPU worker and the studio queueing the rest).
        std::thread::scope(|s| {
            for n in 1..=4 {
                let (lib, mut copy) = (&lib, a.clone());
                s.spawn(move || {
                    for _ in 0..10 {
                        lib.set_step(&mut copy, Step::Picture, StepState::Running, None, None).unwrap();
                        assert!(lib.load(&copy.id).is_ok(), "a reader saw a part-written record");
                    }
                    let file = PathBuf::from(format!("picture-{n}.png"));
                    lib.set_step(&mut copy, Step::Picture, StepState::Done, Some(file), None).unwrap();
                });
            }
        });
        let a = lib.load(&a.id).unwrap();
        assert_eq!(a.step(Step::Picture).unwrap().versions.len(), 4);
        let leftovers: Vec<_> = std::fs::read_dir(lib.dir(&a.id)).unwrap().flatten().filter(|e| e.file_name() != ASSET_FILE).collect();
        assert!(leftovers.is_empty(), "temporary files left: {leftovers:?}");
    }

    #[test]
    fn hidden_from_the_first_record_on() {
        let dir = tempfile::tempdir().unwrap();
        let open = Library::new(dir.path());
        let hiding = open.clone().hiding(true);
        let a = hiding.create(Have::Idea, Want::Picture, "a secret garden", "p", 1, vec![Step::Picture]).unwrap();
        assert!(open.load(&a.id).unwrap().hidden);
        assert!(!a.id.contains("secret"), "the folder name says what it is: {}", a.id);
        assert_eq!(a.name, "a secret garden");
        // The worker's own (plain) Library keeps it hidden when the picture arrives.
        let mut b = open.load(&a.id).unwrap();
        open.set_step(&mut b, Step::Picture, StepState::Done, Some("picture-1.png".into()), None).unwrap();
        assert!(open.load(&a.id).unwrap().hidden);
        open.set_hidden(&a.id, false).unwrap();
        let b = open.load(&a.id).unwrap();
        assert!(!b.hidden && b.step(Step::Picture).unwrap().versions.len() == 1);
    }

    #[test]
    fn a_run_while_hiding_hides_the_asset() {
        let dir = tempfile::tempdir().unwrap();
        let open = Library::new(dir.path());
        let mut a = open.create(Have::Idea, Want::Picture, "a garden", "p", 1, vec![Step::Picture]).unwrap();
        assert!(a.id.ends_with("a-garden") && !a.hidden);
        let text = std::fs::read_to_string(open.dir(&a.id).join(ASSET_FILE)).unwrap();
        assert!(!text.contains("hidden"), "only hidden assets carry the field");
        open.hide_if_hiding(&a.id).unwrap();
        open.set_step(&mut a, Step::Picture, StepState::Queued, None, None).unwrap();
        assert!(!open.load(&a.id).unwrap().hidden);
        open.clone().hiding(true).set_step(&mut a, Step::Picture, StepState::Queued, None, None).unwrap();
        assert!(a.hidden && open.load(&a.id).unwrap().hidden);
    }

    #[test]
    fn own_moves_go_to_the_trash() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib")).with_trash(dir.path().join("trash"));
        let m = crate::moves::OwnMove::dir(lib.root(), "my-a-wave");
        std::fs::create_dir_all(&m).unwrap();
        std::fs::write(m.join("move.json"), b"{}").unwrap();
        assert!(lib.delete_move("../lib").is_err());
        assert!(lib.delete_move("my-nothing").is_err());
        lib.delete_move("my-a-wave").unwrap();
        assert!(!m.exists());
        assert!(dir.path().join("trash/files/my-a-wave/move.json").is_file());
    }

    #[test]
    fn create_version_list() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let mut a = lib.create(Have::Idea, Want::Prop, "An old oak barrel!", "p", 42, plan_for(Have::Idea, Want::Prop)).unwrap();
        assert!(a.id.ends_with("an-old-oak-barrel"));
        let p1 = lib.next_version_path(&a, Step::Picture, ".png");
        assert_eq!(p1, PathBuf::from("picture-1.png"));
        lib.set_step(&mut a, Step::Picture, StepState::Done, Some(p1.clone()), Some(7.5)).unwrap();
        assert_eq!(lib.next_version_path(&a, Step::Picture, ".png"), PathBuf::from("picture-2.png"));
        assert_eq!(a.current(Step::Picture), Some(p1.as_path()));
        assert_eq!(a.status_line(), "Picture");

        lib.set_step(&mut a, Step::Cutout, StepState::Running, None, None).unwrap();
        assert_eq!(lib.recover().unwrap(), 1);
        let listed = lib.list();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].step(Step::Cutout).unwrap().state, StepState::Cancelled);
    }

    #[test]
    fn stale_after_a_new_upstream_version() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let mut a = lib.create(Have::Idea, Want::Character, "knight", "p", 1, plan_for(Have::Idea, Want::Character)).unwrap();
        let done = StepState::Done;
        lib.set_step(&mut a, Step::Model, done.clone(), Some("model-1/model.glb".into()), None).unwrap();
        lib.set_step(&mut a, Step::GameReady, done.clone(), Some("gameready-1/k.glb".into()), None).unwrap();
        lib.set_step(&mut a, Step::Rig, done.clone(), Some("rig-1/k.glb".into()), None).unwrap();
        lib.set_step(&mut a, Step::Animate, done.clone(), Some("animated-1/k.glb".into()), None).unwrap();
        let root = lib.dir(&a.id);
        let mut inputs = |rel: &Path| -> Vec<PathBuf> {
            let from = match rel.to_str().unwrap() {
                "gameready-1/k.glb" | "gameready-2/k.glb" => "model-1/model.glb",
                "rig-1/k.glb" => "gameready-1/k.glb",
                "rig-2/k.glb" => "gameready-2/k.glb",
                "animated-1/k.glb" => "rig-1/k.glb",
                _ => return Vec::new(),
            };
            vec![root.join(from)]
        };
        assert_eq!(a.stale(Step::Animate, &mut inputs), None);
        assert_eq!(a.shown_model(&mut inputs), Some(Path::new("animated-1/k.glb")));

        lib.set_step(&mut a, Step::GameReady, done.clone(), Some("gameready-2/k.glb".into()), None).unwrap();
        assert_eq!(a.stale(Step::Rig, &mut inputs), Some(Stale::Older { step: Step::GameReady, built_on: 0, current: 1 }));
        assert_eq!(a.stale(Step::Animate, &mut inputs), Some(Stale::Upstream(Step::Rig)));
        assert_eq!(a.shown_model(&mut inputs), Some(Path::new("gameready-2/k.glb")));

        lib.set_step(&mut a, Step::Rig, done, Some("rig-2/k.glb".into()), None).unwrap();
        assert_eq!(a.stale(Step::Rig, &mut inputs), None);
        assert!(matches!(a.stale(Step::Animate, &mut inputs), Some(Stale::Older { step: Step::Rig, .. })));
        assert_eq!(a.shown_model(&mut inputs), Some(Path::new("rig-2/k.glb")));
    }

    #[test]
    fn a_rig_made_from_the_full_model_follows_the_model() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let mut a = lib.create(Have::Idea, Want::Character, "knight", "p", 1, plan_for(Have::Idea, Want::Character)).unwrap();
        let done = StepState::Done;
        lib.set_step(&mut a, Step::Model, done.clone(), Some("model-1/model.glb".into()), None).unwrap();
        lib.set_step(&mut a, Step::Rig, done.clone(), Some("rig-1/k.glb".into()), None).unwrap();
        let root = lib.dir(&a.id);
        let mut inputs = |rel: &Path| -> Vec<PathBuf> {
            match rel.to_str().unwrap() {
                "rig-1/k.glb" => vec![root.join("model-1/model.glb")],
                "gameready-1/k.glb" => vec![root.join("model-2/model.glb")],
                _ => Vec::new(),
            }
        };
        assert_eq!(a.stale(Step::Rig, &mut inputs), None);
        assert_eq!(a.built_from(Step::Rig, &mut inputs), Some(Step::Model));
        // A game-ready model made later doesn't make the rig out of date; a new model version does.
        lib.set_step(&mut a, Step::Model, done.clone(), Some("model-2/model.glb".into()), None).unwrap();
        lib.set_step(&mut a, Step::GameReady, done, Some("gameready-1/k.glb".into()), None).unwrap();
        assert_eq!(a.stale(Step::Rig, &mut inputs), Some(Stale::Older { step: Step::Model, built_on: 0, current: 1 }));
        assert_eq!(a.built_from(Step::Rig, &mut inputs), Some(Step::Model));
    }

    #[test]
    fn delete_versions_keeps_numbers() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib")).with_trash(dir.path().join("Trash"));
        let mut a = lib.create(Have::Idea, Want::Character, "knight", "p", 1, plan_for(Have::Idea, Want::Character)).unwrap();
        let root = lib.dir(&a.id);
        for n in 1..=3 {
            let rel = lib.next_version_path(&a, Step::Back, ".png");
            assert_eq!(rel, PathBuf::from(format!("back-{n}.png")));
            for f in [format!("back-{n}.png"), format!("back-{n}-left.png"), format!("back-{n}.png.provenance.json")] {
                std::fs::write(root.join(f), b"x").unwrap();
            }
            std::fs::create_dir_all(root.join("logs")).unwrap();
            std::fs::write(root.join("logs").join(format!("back-{n}.log")), b"l").unwrap();
            lib.set_step(&mut a, Step::Back, StepState::Done, Some(rel), None).unwrap();
        }
        // A model built from back-2.
        let model = root.join("model-1");
        std::fs::create_dir_all(&model).unwrap();
        let mut rec = crate::provenance::Record::new(
            "model",
            "t",
            crate::provenance::FileRef { path: model.join("model.glb"), sha256: String::new() },
            &[],
            serde_json::json!({}),
        );
        rec.inputs.push(crate::provenance::FileRef { path: root.join("back-2.png"), sha256: String::new() });
        rec.write().unwrap();
        lib.set_step(&mut a, Step::Model, StepState::Done, Some("model-1/model.glb".into()), None).unwrap();
        assert_eq!(lib.used_by(&a, Step::Back, 1), vec![(Step::Model, 0)]);
        assert!(lib.used_by(&a, Step::Back, 0).is_empty());
        // back-20 must not count as back-2's.
        std::fs::write(root.join("back-20.png"), b"x").unwrap();
        assert_eq!(lib.version_files(&a, Step::Back, 1).len(), 4);

        lib.use_version(&mut a, Step::Back, 1).unwrap();
        lib.delete_version(&mut a, Step::Back, 1).unwrap();
        assert!(!root.join("back-2.png").exists() && !root.join("back-2-left.png").exists());
        assert!(!root.join("logs/back-2.log").exists() && root.join("back-20.png").exists());
        assert!(dir.path().join("Trash/files/back-2.png").is_file());
        let r = a.step(Step::Back).unwrap();
        assert_eq!((r.versions.len(), r.current), (2, Some(1)));
        assert_eq!((r.number(0), r.number(1)), (1, 3));
        assert_eq!(lib.next_version_path(&a, Step::Back, ".png"), PathBuf::from("back-4.png"));

        // Deleting every version: the numbers still go on.
        lib.delete_version(&mut a, Step::Back, 1).unwrap();
        lib.delete_version(&mut a, Step::Back, 0).unwrap();
        assert!(a.step(Step::Back).is_none());
        assert_eq!(lib.load(&a.id).unwrap().deleted.get(&Step::Back), Some(&3));
        assert_eq!(lib.next_version_path(&a, Step::Back, ".png"), PathBuf::from("back-4.png"));

        lib.delete_asset(&a.id).unwrap();
        assert!(!root.exists() && lib.list().is_empty());
    }

    #[test]
    fn version_numbers_from_names() {
        assert_eq!(version_number(Path::new("model-3/model.glb")), Some(3));
        assert_eq!(version_number(Path::new("back-12.png")), Some(12));
        assert_eq!(version_unit(Path::new("gameready-2/knight-lod1.glb")).as_deref(), Some("gameready-2"));
    }

    #[test]
    fn slugs() {
        assert_eq!(slug("  Hello, World!! ", 32), "hello-world");
        assert_eq!(slug("!!!", 32), "asset");
    }

    #[test]
    fn invalid_asset_ids_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib")).with_trash(dir.path().join("trash"));
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join(ASSET_FILE), "{}").unwrap();
        for bad in ["", ".", "..", "../outside", "a/b", "a\\b", ".hidden", "foo\0bar"] {
            assert!(!Library::valid_id(bad), "should reject {bad:?}");
            assert!(lib.load(bad).is_err());
            assert!(lib.delete_asset(bad).is_err());
            assert!(lib.dir(bad).starts_with(lib.root()));
        }
        assert!(outside.join(ASSET_FILE).is_file(), "outside folder untouched");
    }

    #[test]
    fn song_stems_status_outdated_on_new_version_and_cleaned_on_delete() {
        use crate::stems::{StemEntry, StemsStatus, VersionStems, stem_rel_path};

        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib")).with_trash(dir.path().join("trash"));
        let mut song = lib.create(Have::Idea, Want::Music, "neon rain", "p", 1, vec![Step::Music]).unwrap();
        let root = lib.dir(&song.id);

        std::fs::write(root.join("music-1.wav"), b"v1").unwrap();
        lib.set_step(&mut song, Step::Music, StepState::Done, Some("music-1.wav".into()), Some(1.0)).unwrap();
        assert_eq!(song.stems_status(), None);

        // Save separated audio for v1.
        std::fs::create_dir_all(root.join("music-1-stems")).unwrap();
        std::fs::write(root.join("music-1-stems/vocals.wav"), b"voc").unwrap();
        std::fs::write(root.join("music-1-stems/drums.wav"), b"drm").unwrap();
        let vs1 = VersionStems {
            overlap: 4,
            stems: vec![
                StemEntry { key: "vocals".into(), label: "Vocals".into(), file: stem_rel_path("music-1", "vocals") },
                StemEntry { key: "drums".into(), label: "Drums".into(), file: stem_rel_path("music-1", "drums") },
            ],
        };
        lib.set_version_stems(&mut song, "music-1", vs1).unwrap();
        assert_eq!(song.stems_status(), Some(StemsStatus::Current { version: 0, unit: "music-1".into(), number: 1, count: 2 }));

        // Generating a new version v2 makes the song's separated audio outdated.
        std::fs::write(root.join("music-2.wav"), b"v2").unwrap();
        lib.set_step(&mut song, Step::Music, StepState::Done, Some("music-2.wav".into()), Some(1.0)).unwrap();
        assert_eq!(
            song.stems_status(),
            Some(StemsStatus::Outdated { from_version: 0, from_unit: "music-1".into(), from_number: 1, current_number: 2, count: 2 })
        );
        // Viewing v1 directly sees v1's stems as current for v1; viewing v2 sees them as outdated.
        assert_eq!(song.stems_status_for(0), Some(StemsStatus::Current { version: 0, unit: "music-1".into(), number: 1, count: 2 }));
        assert!(song.stems_status_for(1).unwrap().is_outdated());

        // Switching current back to v1 makes stems up to date again; switching back to v2 flags outdated again.
        lib.use_version(&mut song, Step::Music, 0).unwrap();
        assert!(!song.stems_status().unwrap().is_outdated());
        lib.use_version(&mut song, Step::Music, 1).unwrap();
        assert!(song.stems_status().unwrap().is_outdated());

        // Separating v2 brings stems up to date while preserving v1's stems.
        std::fs::create_dir_all(root.join("music-2-stems")).unwrap();
        std::fs::write(root.join("music-2-stems/vocals.wav"), b"voc2").unwrap();
        let vs2 = VersionStems {
            overlap: 2,
            stems: vec![StemEntry { key: "vocals".into(), label: "Vocals".into(), file: stem_rel_path("music-2", "vocals") }],
        };
        lib.set_version_stems(&mut song, "music-2", vs2).unwrap();
        assert_eq!(song.stems_status(), Some(StemsStatus::Current { version: 1, unit: "music-2".into(), number: 2, count: 1 }));
        assert!(song.version_stems(0).is_some());
        assert!(song.version_stems(1).is_some());

        // Deleting v2 trashes music-2-stems/ and removes its metadata; current falls back to v1 which still has stems.
        lib.delete_version(&mut song, Step::Music, 1).unwrap();
        assert!(!root.join("music-2-stems").exists());
        assert!(dir.path().join("trash/files/music-2-stems/vocals.wav").is_file());
        assert_eq!(song.stems_status(), Some(StemsStatus::Current { version: 0, unit: "music-1".into(), number: 1, count: 2 }));

        // Deleting an individual stem moves its WAV + provenance to trash and keeps the rest.
        let voc_prov = crate::provenance::Record::path_for(&root.join("music-1-stems/vocals.wav"));
        std::fs::write(&voc_prov, b"{}").unwrap();
        lib.delete_version_stem(&mut song, "music-1", "vocals").unwrap();
        assert!(!root.join("music-1-stems/vocals.wav").exists());
        assert!(!voc_prov.exists());
        assert!(dir.path().join("trash/files/vocals.wav").is_file());
        assert!(root.join("music-1-stems/drums.wav").is_file());
        assert_eq!(song.stems_status(), Some(StemsStatus::Current { version: 0, unit: "music-1".into(), number: 1, count: 1 }));

        // Deleting the last stem removes the now-empty folder and clears the stems indicator.
        lib.delete_version_stem(&mut song, "music-1", "drums").unwrap();
        assert!(!root.join("music-1-stems").exists());
        assert!(song.stems.is_empty());
        assert_eq!(song.stems_status(), None);
    }
}
