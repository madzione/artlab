//! Merge and split single-step media assets (pictures, music and videos):
//! - **Merge** brings all versions of one or more assets into one target asset, combining their boards, updating
//!   provenance paths and Music records, and removing the consumed source folders.
//! - **Split** takes one or more versions out of a multi-version asset into a new asset of its own (or splits every
//!   version into its own separate asset).
//! - **Move** transfers selected versions from one asset into another existing asset of the same kind.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use chrono::Local;

use crate::library::{ASSET_FILE, Asset, AssetId, Library, StepRecord, StepState, version_number, version_unit};
use crate::plan::{Step, Want};
use crate::provenance::Record;
use crate::stems::{StemEntry, VersionStems, stem_rel_path};

/// The single versioned step of a mergeable/splittable media asset (`Picture`, `Music`, `Video`).
pub fn media_step(want: Want) -> Option<Step> {
    match want {
        Want::Picture => Some(Step::Picture),
        Want::Music => Some(Step::Music),
        Want::Video => Some(Step::Video),
        Want::Prop | Want::Props | Want::Character | Want::Record | Want::Film => None,
    }
}

/// Summary of a [`Library::merge_assets`] operation.
#[derive(Debug, Clone)]
pub struct MergeResult {
    pub target: Asset,
    pub moved_versions: usize,
    pub merged_assets: usize,
    pub updated_records: usize,
}

/// Summary of a [`Library::split_versions`] or [`Library::split_all_versions`] operation.
#[derive(Debug, Clone)]
pub struct SplitResult {
    pub source: Asset,
    pub created: Vec<Asset>,
    pub moved_versions: usize,
}

/// Summary of a [`Library::move_versions`] operation.
#[derive(Debug, Clone)]
pub struct MoveResult {
    pub target: Asset,
    pub moved_versions: usize,
    /// True when every version was moved out of the source asset, consuming it like a merge.
    pub source_removed: bool,
}

fn ensure_idle(asset: &Asset) -> Result<()> {
    if let Some((step, _)) = asset.steps.iter().find(|(_, r)| matches!(r.state, StepState::Running | StepState::Queued)) {
        bail!("\"{}\" is busy ({}); wait for it to finish.", asset.name, step.label());
    }
    Ok(())
}

fn ext_suffix(rel: &Path) -> String {
    rel.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default()
}

fn normalize_name(name: &str) -> String {
    name.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(80).collect()
}

fn default_split_name(source: &Asset, step: Step, indices: &[usize]) -> String {
    let base = source.name.trim();
    let suffix = if indices.len() == 1 {
        let num = source.step(step).map_or(indices[0] + 1, |r| r.number(indices[0]));
        format!(" v{num}")
    } else {
        " (split)".to_string()
    };
    let max_base = 80usize.saturating_sub(suffix.chars().count());
    let head: String = base.chars().take(max_base).collect();
    normalize_name(&format!("{}{}", head.trim_end(), suffix))
}

fn metadata_from_record(source: &Asset, want: Want, rec: Option<&Record>) -> (String, String, u64) {
    let Some(r) = rec else {
        return (source.description.clone(), source.prompt.clone(), source.seed);
    };
    let s = &r.settings;
    let pick = |keys: &[&str]| keys.iter().find_map(|k| s[*k].as_str().map(str::trim).filter(|v| !v.is_empty()).map(str::to_string));
    let description = match want {
        Want::Picture => pick(&["typed", "prompt"]),
        Want::Music => pick(&["song_words", "words"]),
        Want::Video => {
            s["job"]["words"].as_str().map(str::trim).filter(|v| !v.is_empty()).map(str::to_string).or_else(|| pick(&["prompt"]))
        }
        _ => None,
    }
    .unwrap_or_else(|| source.description.clone());
    let prompt = pick(&["prompt", "words"]).unwrap_or_else(|| source.prompt.clone());
    let seed = s["seed"].as_u64().unwrap_or(source.seed);
    (description, prompt, seed)
}

/// Copy a file or directory recursively, recording every top-level destination path created for rollback.
fn copy_entry(src: &Path, dst: &Path) -> Result<()> {
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    if src.is_dir() {
        std::fs::create_dir_all(dst).with_context(|| format!("creating {}", dst.display()))?;
        for entry in std::fs::read_dir(src).with_context(|| format!("reading {}", src.display()))? {
            let entry = entry?;
            copy_entry(&entry.path(), &dst.join(entry.file_name()))?;
        }
    } else {
        std::fs::copy(src, dst).with_context(|| format!("copying {} to {}", src.display(), dst.display()))?;
    }
    Ok(())
}

fn remove_entry(path: &Path) {
    if path.is_dir() {
        std::fs::remove_dir_all(path).ok();
    } else {
        std::fs::remove_file(path).ok();
    }
}

struct CopiedVersion {
    old_abs: PathBuf,
    new_abs: PathBuf,
    new_rel: PathBuf,
    old_unit: String,
    new_unit: String,
    old_num: usize,
    new_num: usize,
    dst_asset_id: AssetId,
    /// Separated stems copied with this version (paths already rewritten to `new_unit`).
    stems: Option<VersionStems>,
    /// Original files in the source asset (deleted only after destination + source records are saved).
    src_files: Vec<PathBuf>,
}

/// Copy one version's files from `src_asset` into `dst_asset`, renumbering it to the next free slot in `dst_asset`.
fn copy_version(
    lib: &Library,
    src_asset: &Asset,
    dst_asset: &mut Asset,
    step: Step,
    src_idx: usize,
    created_paths: &mut Vec<PathBuf>,
) -> Result<CopiedVersion> {
    let src_rec = src_asset.step(step).context("source step has no versions")?;
    let old_rel = src_rec.versions.get(src_idx).context("version index out of range")?;
    let old_unit = version_unit(old_rel).with_context(|| format!("unexpected version path {}", old_rel.display()))?;
    let old_num = src_rec.number(src_idx);
    let suffix = ext_suffix(old_rel);

    let new_rel = lib.next_version_path(dst_asset, step, &suffix);
    let new_unit = version_unit(&new_rel).with_context(|| format!("unexpected version path {}", new_rel.display()))?;
    let new_num = version_number(&new_rel).unwrap_or(1);

    let src_dir = lib.dir(&src_asset.id);
    let dst_dir = lib.dir(&dst_asset.id);
    let src_log = src_dir.join("logs").join(format!("{old_unit}.log"));
    let src_files = lib.version_files(src_asset, step, src_idx);

    for src_path in &src_files {
        let dst_path = if *src_path == src_log {
            dst_dir.join("logs").join(format!("{new_unit}.log"))
        } else {
            let fname = src_path.file_name().with_context(|| format!("missing filename for {}", src_path.display()))?.to_string_lossy();
            let rest = fname.strip_prefix(&old_unit).with_context(|| format!("{fname} does not start with {old_unit}"))?;
            dst_dir.join(format!("{new_unit}{rest}"))
        };
        copy_entry(src_path, &dst_path)?;
        created_paths.push(dst_path);
    }

    // Reserve the slot in the working copy of `dst_asset` so subsequent `next_version_path` calls advance.
    let dst_rec = dst_asset.steps.entry(step).or_insert(StepRecord {
        state: StepState::Done,
        versions: Vec::new(),
        current: None,
        seconds: None,
        updated: Some(Local::now()),
    });
    dst_rec.versions.push(new_rel.clone());

    let stems = src_asset.stems.get(&old_unit).filter(|s| !s.stems.is_empty()).map(|vs| VersionStems {
        overlap: vs.overlap,
        stems: vs
            .stems
            .iter()
            .map(|e| StemEntry { key: e.key.clone(), label: e.label.clone(), file: stem_rel_path(&new_unit, &e.key) })
            .collect(),
    });

    Ok(CopiedVersion {
        old_abs: lib.abs(src_asset, old_rel),
        new_abs: lib.abs(dst_asset, &new_rel),
        new_rel,
        old_unit,
        new_unit,
        old_num,
        new_num,
        dst_asset_id: dst_asset.id.clone(),
        stems,
        src_files,
    })
}

/// Update `base` in a `.sketch.json` sidecar if it points at a version moved in `path_map`.
fn rewrite_sketch_doc(pic_abs: &Path, path_map: &HashMap<&Path, &Path>) -> Result<()> {
    let doc_path = pic_abs.with_extension("sketch.json");
    if !doc_path.is_file() {
        return Ok(());
    }
    let Ok(bytes) = std::fs::read(&doc_path) else { return Ok(()) };
    let Ok(mut val) = serde_json::from_slice::<serde_json::Value>(&bytes) else { return Ok(()) };
    let Some(base) = val.get("base").and_then(|v| v.as_str()) else { return Ok(()) };
    let Some(&mapped) = path_map.get(Path::new(base)) else { return Ok(()) };
    if let Some(obj) = val.as_object_mut() {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        obj.insert("base".into(), serde_json::Value::String(mapped.display().to_string()));
        let mut tmp = doc_path.as_os_str().to_os_string();
        tmp.push(format!(".{}-{}.tmp", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        let tmp = PathBuf::from(tmp);
        let bytes = serde_json::to_vec_pretty(&val)?;
        if let Err(e) = std::fs::write(&tmp, bytes).and_then(|_| std::fs::rename(&tmp, &doc_path)) {
            std::fs::remove_file(&tmp).ok();
            return Err(e.into());
        }
    }
    Ok(())
}

/// Rewrite copied provenance JSONs (and `.sketch.json` sidecars) so `output.path`, internal `inputs`, `references`,
/// `kept_beside`, `from`, and sketch `base` reflect the new asset folder and version numbers.
fn rewrite_provenance(copied: &[CopiedVersion]) -> Result<()> {
    let path_map: HashMap<&Path, &Path> = copied.iter().map(|c| (c.old_abs.as_path(), c.new_abs.as_path())).collect();
    let label_map: HashMap<String, String> = copied.iter().map(|c| (format!("v{}", c.old_num), format!("v{}", c.new_num))).collect();

    for c in copied {
        rewrite_sketch_doc(&c.new_abs, &path_map)?;
        let Some(mut rec) = Record::read(&c.new_abs) else { continue };
        rec.output.path = c.new_abs.clone();
        for inp in &mut rec.inputs {
            if let Some(&mapped) = path_map.get(inp.path.as_path()) {
                inp.path = mapped.to_path_buf();
            }
        }
        if let Some(obj) = rec.settings.as_object_mut() {
            if let Some(arr) = obj.get_mut("kept_beside").and_then(|v| v.as_array_mut()) {
                for item in arr {
                    if let Some(s) = item.as_str()
                        && let Some(rest) = s.strip_prefix(&c.old_unit)
                        && (rest.is_empty() || rest.starts_with('.') || rest.starts_with('-'))
                    {
                        *item = serde_json::Value::String(format!("{}{rest}", c.new_unit));
                    }
                }
            }
            if let Some(arr) = obj.get_mut("references").and_then(|v| v.as_array_mut()) {
                for item in arr {
                    if let Some(s) = item.as_str()
                        && let Some(&mapped) = path_map.get(Path::new(s))
                    {
                        *item = serde_json::Value::String(mapped.display().to_string());
                    }
                }
            }
            if let Some(from) = obj.get("from").and_then(|v| v.as_str())
                && let Some(mapped) = label_map.get(from)
            {
                obj.insert("from".into(), serde_json::Value::String(mapped.clone()));
            }
        }
        rec.write()?;
    }
    // Rewrite provenance records inside any copied `<new_unit>-stems/` folders.
    for c in copied {
        let Some(vs) = &c.stems else { continue };
        let Some(dst_dir) = c.new_abs.parent() else { continue };
        for entry in &vs.stems {
            let stem_abs = dst_dir.join(&entry.file);
            let Some(mut rec) = Record::read(&stem_abs) else { continue };
            rec.output.path = stem_abs.clone();
            for inp in &mut rec.inputs {
                if let Some(&mapped) = path_map.get(inp.path.as_path()) {
                    inp.path = mapped.to_path_buf();
                }
            }
            if let Some(obj) = rec.settings.as_object_mut() {
                obj.insert("from_asset".into(), serde_json::Value::String(c.dst_asset_id.clone()));
                obj.insert("from_version".into(), serde_json::Value::String(format!("v{}", c.new_num)));
            }
            rec.write()?;
        }
    }
    Ok(())
}

/// Update provenance `inputs` / `references` on versions remaining in `source` when they referenced a version that was
/// split or moved out.
fn update_remaining_provenance(lib: &Library, source: &Asset, step: Step, copied: &[CopiedVersion]) {
    let Some(rec) = source.step(step) else { return };
    let path_map: HashMap<&Path, &Path> = copied.iter().map(|c| (c.old_abs.as_path(), c.new_abs.as_path())).collect();
    for rel in &rec.versions {
        let abs = lib.abs(source, rel);
        rewrite_sketch_doc(&abs, &path_map).ok();
        let Some(mut prov) = Record::read(&abs) else { continue };
        let mut changed = false;
        for inp in &mut prov.inputs {
            if let Some(&mapped) = path_map.get(inp.path.as_path()) {
                inp.path = mapped.to_path_buf();
                changed = true;
            }
        }
        if let Some(arr) = prov.settings.get_mut("references").and_then(|v| v.as_array_mut()) {
            for item in arr {
                if let Some(s) = item.as_str()
                    && let Some(&mapped) = path_map.get(Path::new(s))
                {
                    *item = serde_json::Value::String(mapped.display().to_string());
                    changed = true;
                }
            }
        }
        if changed {
            prov.write().ok();
        }
    }
}

/// Rewrite `Want::Record` assets that listed any of `source_ids` so they point to `target_id` instead (deduplicated).
fn update_music_records(lib: &Library, target_id: &str, source_ids: &HashSet<AssetId>) -> Result<usize> {
    let mut updated = 0;
    for rec in lib.list().into_iter().filter(|a| a.want == Want::Record) {
        let touches = rec.record.as_ref().is_some_and(|r| r.song_ids().any(|id| source_ids.contains(id)));
        if !touches {
            continue;
        }
        lib.change_record(&rec.id, |info| {
            let mut has_target = info.holds(target_id);
            let mut next = Vec::with_capacity(info.songs.len());
            for mut s in std::mem::take(&mut info.songs) {
                if s.id().is_some_and(|id| source_ids.contains(id)) {
                    if !has_target {
                        s.song = Some(target_id.to_string());
                        has_target = true;
                        next.push(s);
                    }
                } else {
                    next.push(s);
                }
            }
            info.songs = next;
            Ok(())
        })?;
        updated += 1;
    }
    Ok(updated)
}

fn remove_consumed_asset(lib: &Library, id: &str) {
    let inside = lib.encrypted(id);
    let dir = lib.dir(id);
    if dir.join(ASSET_FILE).is_file() {
        std::fs::remove_dir_all(&dir).ok();
    }
    if inside && let Some(v) = lib.vault_ref() {
        v.note(id, false);
    }
}

impl Library {
    /// Merge one or more source assets into `target_id`. All assets must share the same single-step media kind
    /// (`Picture`, `Music`, or `Video`) and must not be busy. Every version from every source is copied into
    /// `target_id` with sequential version numbers and updated provenance; boards are combined; Music records
    /// pointing at merged songs are updated; consumed source folders are removed only after `target_id` is saved.
    pub fn merge_assets(&self, target_id: &str, source_ids: &[String]) -> Result<MergeResult> {
        ensure!(!source_ids.is_empty(), "Pick at least one asset to merge.");
        let mut target = self.load(target_id)?;
        let Some(step) = media_step(target.want) else {
            bail!("Only pictures, music and videos can be merged (\"{}\" is a {}).", target.name, target.want.label());
        };
        ensure_idle(&target)?;

        let mut seen = HashSet::new();
        seen.insert(target.id.clone());
        let mut sources = Vec::with_capacity(source_ids.len());
        for id in source_ids {
            if !seen.insert(id.clone()) {
                if id == &target.id {
                    bail!("Can't merge \"{}\" into itself.", target.name);
                }
                continue;
            }
            let src = self.load(id)?;
            if src.want != target.want {
                bail!("Can't merge a {} (\"{}\") into a {} (\"{}\").", src.want.label(), src.name, target.want.label(), target.name);
            }
            ensure_idle(&src)?;
            sources.push(src);
        }
        ensure!(!sources.is_empty(), "Pick at least one other asset to merge.");

        let any_hidden = target.hidden || self.hides_new() || sources.iter().any(|s| s.hidden);
        if any_hidden && self.vault_ref().is_some_and(|v| v.exists() && !v.is_open()) {
            bail!("Hidden assets are locked. Show them first (it asks for the password).");
        }

        // Copy all versions into target first; roll back created files if anything fails before saving target.
        let mut working_target = target.clone();
        let mut created_paths = Vec::new();
        let mut all_added_rels: Vec<PathBuf> = Vec::new();
        let mut all_added_stems: Vec<(String, VersionStems)> = Vec::new();
        let mut moved_versions = 0usize;

        let copy_res: Result<()> = (|| {
            for src in &sources {
                let n = src.step(step).map_or(0, |r| r.versions.len());
                let mut copied = Vec::with_capacity(n);
                for idx in 0..n {
                    let c = copy_version(self, src, &mut working_target, step, idx, &mut created_paths)?;
                    all_added_rels.push(c.new_rel.clone());
                    if let Some(vs) = c.stems.clone() {
                        all_added_stems.push((c.new_unit.clone(), vs));
                    }
                    copied.push(c);
                }
                rewrite_provenance(&copied)?;
                moved_versions += copied.len();
            }
            Ok(())
        })();

        if let Err(e) = copy_res {
            for p in created_paths.iter().rev() {
                remove_entry(p);
            }
            return Err(e);
        }

        let extra_boards: Vec<String> = sources.iter().flat_map(|s| s.boards.iter().cloned()).collect();
        let save_res = self.modify(&mut target, |a| {
            ensure_idle(a)?;
            if !all_added_rels.is_empty() {
                let rec = a.steps.entry(step).or_insert(StepRecord {
                    state: StepState::Done,
                    versions: Vec::new(),
                    current: None,
                    seconds: None,
                    updated: None,
                });
                rec.state = StepState::Done;
                rec.versions.extend(all_added_rels.iter().cloned());
                if rec.current.is_none() {
                    rec.current = Some(rec.versions.len() - 1);
                }
                rec.updated = Some(Local::now());
            }
            for (unit, vs) in &all_added_stems {
                a.stems.insert(unit.clone(), vs.clone());
            }
            for b in &extra_boards {
                if !a.boards.contains(b) {
                    a.boards.push(b.clone());
                }
            }
            a.hidden |= any_hidden;
            Ok(())
        });

        if let Err(e) = save_res {
            for p in created_paths.iter().rev() {
                remove_entry(p);
            }
            return Err(e);
        }

        let source_id_set: HashSet<AssetId> = sources.iter().map(|s| s.id.clone()).collect();
        let updated_records = if target.want == Want::Music { update_music_records(self, &target.id, &source_id_set)? } else { 0 };

        for src in &sources {
            remove_consumed_asset(self, &src.id);
        }

        Ok(MergeResult { target, moved_versions, merged_assets: sources.len(), updated_records })
    }

    /// Split the versions at `indices` out of `source_id` into one new asset of the same kind.
    /// At least one version must stay in `source_id`. Boards and hidden status are carried over.
    pub fn split_versions(&self, source_id: &str, indices: &[usize], name: Option<&str>) -> Result<SplitResult> {
        let mut source = self.load(source_id)?;
        let Some(step) = media_step(source.want) else {
            bail!("Only pictures, music and videos can be split (\"{}\" is a {}).", source.name, source.want.label());
        };
        ensure_idle(&source)?;

        let rec = source.step(step).with_context(|| format!("\"{}\" has no versions.", source.name))?;
        let total = rec.versions.len();
        ensure!(total > 1, "\"{}\" has only one version; there is nothing to split.", source.name);

        let selected: Vec<usize> = indices.iter().copied().collect::<BTreeSet<_>>().into_iter().collect();
        ensure!(!selected.is_empty(), "Pick at least one version to split out.");
        for &idx in &selected {
            ensure!(idx < total, "Version index {idx} is out of range ({total} versions).");
        }
        ensure!(selected.len() < total, "Keep at least one version in \"{}\".", source.name);

        let primary_idx = rec.current.filter(|c| selected.contains(c)).unwrap_or(*selected.last().unwrap());
        let primary_abs = self.abs(&source, &rec.versions[primary_idx]);
        let (desc, prompt, seed) = metadata_from_record(&source, source.want, Record::read(&primary_abs).as_ref());
        let chosen_name =
            name.map(normalize_name).filter(|n| !n.is_empty()).unwrap_or_else(|| default_split_name(&source, step, &selected));

        let hide = source.hidden || self.hides_new();
        let mut created = self.clone().hiding(hide).create(source.have, source.want, &desc, &prompt, seed, source.plan.clone())?;
        created.name = chosen_name;
        created.boards = source.boards.clone();

        let mut working_new = created.clone();
        let mut created_paths = Vec::new();
        let mut copied = Vec::with_capacity(selected.len());
        let copy_res: Result<()> = (|| {
            for &idx in &selected {
                copied.push(copy_version(self, &source, &mut working_new, step, idx, &mut created_paths)?);
            }
            rewrite_provenance(&copied)?;
            Ok(())
        })();

        if let Err(e) = copy_res {
            remove_consumed_asset(self, &created.id);
            return Err(e);
        }

        let new_current = selected.iter().position(|&idx| Some(idx) == rec.current).unwrap_or(copied.len() - 1);
        let new_rels: Vec<PathBuf> = copied.iter().map(|c| c.new_rel.clone()).collect();
        let save_new = self.modify(&mut created, |a| {
            a.name = working_new.name.clone();
            a.boards = working_new.boards.clone();
            a.hidden = hide;
            a.steps.insert(
                step,
                StepRecord {
                    state: StepState::Done,
                    versions: new_rels.clone(),
                    current: Some(new_current),
                    seconds: None,
                    updated: Some(Local::now()),
                },
            );
            for c in &copied {
                if let Some(vs) = &c.stems {
                    a.stems.insert(c.new_unit.clone(), vs.clone());
                }
            }
            Ok(())
        });

        if let Err(e) = save_new {
            remove_consumed_asset(self, &created.id);
            return Err(e);
        }

        let expected_rels: Vec<PathBuf> = selected.iter().map(|&i| rec.versions[i].clone()).collect();
        let max_removed_num = copied.iter().map(|c| c.old_num).max().unwrap_or(0);
        let save_src = self.modify(&mut source, |a| {
            ensure_idle(a)?;
            let r = a.steps.get_mut(&step).context("step disappeared")?;
            let current_rel = r.current.and_then(|c| r.versions.get(c).cloned());
            let expected_set: HashSet<&PathBuf> = expected_rels.iter().collect();
            r.versions.retain(|v| !expected_set.contains(v));
            ensure!(!r.versions.is_empty(), "Can't remove every version from \"{}\".", a.name);
            r.current = current_rel.and_then(|cur| r.versions.iter().position(|v| v == &cur)).or_else(|| Some(r.versions.len() - 1));
            let gone = a.deleted.entry(step).or_default();
            *gone = (*gone).max(max_removed_num);
            for c in &copied {
                a.stems.remove(&c.old_unit);
            }
            a.hidden |= self.hides_new();
            Ok(())
        });

        if let Err(e) = save_src {
            remove_consumed_asset(self, &created.id);
            return Err(e);
        }

        update_remaining_provenance(self, &source, step, &copied);
        for c in &copied {
            for f in &c.src_files {
                remove_entry(f);
            }
        }

        Ok(SplitResult { source, created: vec![created], moved_versions: copied.len() })
    }

    /// Split every version of `source_id` into its own separate asset. The version currently in use (or the first
    /// version if none is marked current) stays in `source_id`; every other version becomes a new asset of its own.
    pub fn split_all_versions(&self, source_id: &str) -> Result<SplitResult> {
        let source = self.load(source_id)?;
        let Some(step) = media_step(source.want) else {
            bail!("Only pictures, music and videos can be split (\"{}\" is a {}).", source.name, source.want.label());
        };
        ensure_idle(&source)?;

        let rec = source.step(step).with_context(|| format!("\"{}\" has no versions.", source.name))?;
        ensure!(rec.versions.len() > 1, "\"{}\" has only one version; there is nothing to split.", source.name);

        let keep_idx = rec.current.unwrap_or(0);
        let to_split_rels: Vec<PathBuf> =
            rec.versions.iter().enumerate().filter(|(i, _)| *i != keep_idx).map(|(_, rel)| rel.clone()).collect();

        let mut created = Vec::with_capacity(to_split_rels.len());
        let mut latest_source = source;
        for rel in to_split_rels {
            let idx = latest_source
                .step(step)
                .and_then(|r| r.versions.iter().position(|v| v == &rel))
                .with_context(|| format!("version {} no longer present", rel.display()))?;
            let res = self.split_versions(source_id, &[idx], None)?;
            latest_source = res.source;
            created.extend(res.created);
        }

        let moved_versions = created.len();
        Ok(SplitResult { source: latest_source, created, moved_versions })
    }

    /// Move selected versions at `indices` from `from_id` into an existing asset `to_id` of the same kind.
    /// If every version of `from_id` is selected, this performs a full merge and removes `from_id`.
    pub fn move_versions(&self, from_id: &str, to_id: &str, indices: &[usize]) -> Result<MoveResult> {
        ensure!(from_id != to_id, "Source and destination assets must be different.");
        let mut source = self.load(from_id)?;
        let mut target = self.load(to_id)?;
        let Some(step) = media_step(source.want) else {
            bail!("Only pictures, music and videos can be moved (\"{}\" is a {}).", source.name, source.want.label());
        };
        if source.want != target.want {
            bail!("Can't move a {} (\"{}\") into a {} (\"{}\").", source.want.label(), source.name, target.want.label(), target.name);
        }
        ensure_idle(&source)?;
        ensure_idle(&target)?;

        let rec = source.step(step).with_context(|| format!("\"{}\" has no versions.", source.name))?;
        let total = rec.versions.len();
        let selected: Vec<usize> = indices.iter().copied().collect::<BTreeSet<_>>().into_iter().collect();
        ensure!(!selected.is_empty(), "Pick at least one version to move.");
        for &idx in &selected {
            ensure!(idx < total, "Version index {idx} is out of range ({total} versions).");
        }

        if selected.len() == total {
            let merged = self.merge_assets(to_id, &[from_id.to_string()])?;
            return Ok(MoveResult { target: merged.target, moved_versions: merged.moved_versions, source_removed: true });
        }

        let target_hidden = target.hidden || source.hidden || self.hides_new();
        if target_hidden && self.vault_ref().is_some_and(|v| v.exists() && !v.is_open()) {
            bail!("Hidden assets are locked. Show them first (it asks for the password).");
        }

        let mut working_target = target.clone();
        let mut created_paths = Vec::new();
        let mut copied = Vec::with_capacity(selected.len());
        let copy_res: Result<()> = (|| {
            for &idx in &selected {
                copied.push(copy_version(self, &source, &mut working_target, step, idx, &mut created_paths)?);
            }
            rewrite_provenance(&copied)?;
            Ok(())
        })();

        if let Err(e) = copy_res {
            for p in created_paths.iter().rev() {
                remove_entry(p);
            }
            return Err(e);
        }

        let added_rels: Vec<PathBuf> = copied.iter().map(|c| c.new_rel.clone()).collect();
        let save_target = self.modify(&mut target, |a| {
            ensure_idle(a)?;
            let r = a.steps.entry(step).or_insert(StepRecord {
                state: StepState::Done,
                versions: Vec::new(),
                current: None,
                seconds: None,
                updated: None,
            });
            r.state = StepState::Done;
            r.versions.extend(added_rels.iter().cloned());
            if r.current.is_none() {
                r.current = Some(r.versions.len() - 1);
            }
            r.updated = Some(Local::now());
            for c in &copied {
                if let Some(vs) = &c.stems {
                    a.stems.insert(c.new_unit.clone(), vs.clone());
                }
            }
            a.hidden |= target_hidden;
            Ok(())
        });

        if let Err(e) = save_target {
            for p in created_paths.iter().rev() {
                remove_entry(p);
            }
            return Err(e);
        }

        let expected_rels: Vec<PathBuf> = selected.iter().map(|&i| rec.versions[i].clone()).collect();
        let max_removed_num = copied.iter().map(|c| c.old_num).max().unwrap_or(0);
        let save_src = self.modify(&mut source, |a| {
            ensure_idle(a)?;
            let r = a.steps.get_mut(&step).context("step disappeared")?;
            let current_rel = r.current.and_then(|c| r.versions.get(c).cloned());
            let expected_set: HashSet<&PathBuf> = expected_rels.iter().collect();
            r.versions.retain(|v| !expected_set.contains(v));
            r.current = current_rel
                .and_then(|cur| r.versions.iter().position(|v| v == &cur))
                .or_else(|| (!r.versions.is_empty()).then(|| r.versions.len() - 1));
            let gone = a.deleted.entry(step).or_default();
            *gone = (*gone).max(max_removed_num);
            for c in &copied {
                a.stems.remove(&c.old_unit);
            }
            a.hidden |= self.hides_new();
            Ok(())
        });

        save_src?;

        update_remaining_provenance(self, &source, step, &copied);
        for c in &copied {
            for f in &c.src_files {
                remove_entry(f);
            }
        }

        Ok(MoveResult { target, moved_versions: copied.len(), source_removed: false })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{Have, plan_for};
    use crate::provenance::FileRef;
    use crate::records::RecordInfo;

    fn add_pic(lib: &Library, asset: &mut Asset, bytes: &[u8], settings: serde_json::Value, inputs: Vec<PathBuf>) -> PathBuf {
        let rel = lib.next_version_path(asset, Step::Picture, ".png");
        let abs = lib.abs(asset, &rel);
        std::fs::write(&abs, bytes).unwrap();
        let mut rec = Record::new("picture", "sd-server", FileRef::of(&abs).unwrap(), &["qwen-image-2.1"], settings);
        for inp in inputs {
            rec.inputs.push(FileRef { path: inp, sha256: "abc".into() });
        }
        rec.write().unwrap();
        lib.set_step(asset, Step::Picture, StepState::Done, Some(rel.clone()), Some(1.0)).unwrap();
        abs
    }

    fn add_music(lib: &Library, asset: &mut Asset, bytes: &[u8], words: &str) -> PathBuf {
        let rel = lib.next_version_path(asset, Step::Music, ".wav");
        let abs = lib.abs(asset, &rel);
        std::fs::write(&abs, bytes).unwrap();
        let rec = Record::new(
            "music",
            "audiocpp_cli",
            FileRef::of(&abs).unwrap(),
            &["ace-music-v1-flash"],
            serde_json::json!({ "words": words, "seed": 77 }),
        );
        rec.write().unwrap();
        lib.set_step(asset, Step::Music, StepState::Done, Some(rel), Some(2.0)).unwrap();
        abs
    }

    fn add_video(lib: &Library, asset: &mut Asset, bytes: &[u8], prompt: &str) -> PathBuf {
        let rel = lib.next_version_path(asset, Step::Video, ".mp4");
        let abs = lib.abs(asset, &rel);
        std::fs::write(&abs, bytes).unwrap();
        // Poster sidecar.
        let stem = abs.file_stem().unwrap().to_string_lossy();
        std::fs::write(abs.with_file_name(format!("{stem}-poster.jpg")), b"poster").unwrap();
        let rec = Record::new(
            "video",
            "sd-cli",
            FileRef::of(&abs).unwrap(),
            &["minimax-h3"],
            serde_json::json!({ "prompt": prompt, "seed": 99 }),
        );
        rec.write().unwrap();
        lib.set_step(asset, Step::Video, StepState::Done, Some(rel), Some(3.0)).unwrap();
        abs
    }

    #[test]
    fn split_single_picture_version_carries_sidecars_boards_and_provenance() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let mut a = lib.create(Have::Idea, Want::Picture, "forest", "forest prompt", 1, vec![Step::Picture]).unwrap();
        a.boards = vec!["Landscapes".into()];
        lib.save(&a).unwrap();

        let p1 = add_pic(&lib, &mut a, b"img1", serde_json::json!({ "typed": "forest dawn", "seed": 11 }), vec![]);
        let p2 = add_pic(
            &lib,
            &mut a,
            b"img2",
            serde_json::json!({ "typed": "forest dusk", "seed": 22, "kept_beside": ["picture-2.marks.png"] }),
            vec![p1.clone()],
        );
        std::fs::write(lib.dir(&a.id).join("picture-2.marks.png"), b"marks").unwrap();
        std::fs::create_dir_all(lib.dir(&a.id).join("logs")).unwrap();
        std::fs::write(lib.dir(&a.id).join("logs/picture-2.log"), b"log2").unwrap();
        let p3 = add_pic(&lib, &mut a, b"img3", serde_json::json!({ "typed": "forest night", "seed": 33 }), vec![p2.clone()]);

        let res = lib.split_versions(&a.id, &[1], Some("Dusk Forest")).unwrap();
        assert_eq!(res.moved_versions, 1);
        assert_eq!(res.created.len(), 1);
        let b = &res.created[0];
        assert_eq!(b.name, "Dusk Forest");
        assert_eq!(b.description, "forest dusk");
        assert_eq!(b.seed, 22);
        assert_eq!(b.boards, vec!["Landscapes"]);

        let b_pic = lib.abs(b, b.current(Step::Picture).unwrap());
        assert_eq!(b.current(Step::Picture), Some(Path::new("picture-1.png")));
        assert_eq!(std::fs::read(&b_pic).unwrap(), b"img2");
        assert_eq!(std::fs::read(lib.dir(&b.id).join("picture-1.marks.png")).unwrap(), b"marks");
        assert_eq!(std::fs::read(lib.dir(&b.id).join("logs/picture-1.log")).unwrap(), b"log2");

        let b_prov = Record::read(&b_pic).unwrap();
        assert_eq!(b_prov.output.path, b_pic);
        assert_eq!(b_prov.settings["kept_beside"], serde_json::json!(["picture-1.marks.png"]));
        assert_eq!(b_prov.inputs[0].path, p1);

        // Source kept v1 and v3, didn't reuse v2, and p3's provenance now points at b's picture-1.png.
        let src = lib.load(&a.id).unwrap();
        let sr = src.step(Step::Picture).unwrap();
        assert_eq!(sr.versions, vec![PathBuf::from("picture-1.png"), PathBuf::from("picture-3.png")]);
        assert_eq!(sr.current, Some(1));
        assert!(!lib.dir(&a.id).join("picture-2.png").exists());
        assert!(!lib.dir(&a.id).join("picture-2.marks.png").exists());
        assert_eq!(lib.next_version_path(&src, Step::Picture, ".png"), PathBuf::from("picture-4.png"));
        let p3_prov = Record::read(&p3).unwrap();
        assert_eq!(p3_prov.inputs[0].path, b_pic);
    }

    #[test]
    fn split_all_keeps_current_in_original_and_makes_rest_separate() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let mut a = lib.create(Have::Idea, Want::Picture, "cats", "cats", 1, vec![Step::Picture]).unwrap();
        add_pic(&lib, &mut a, b"c1", serde_json::json!({ "typed": "cat 1" }), vec![]);
        add_pic(&lib, &mut a, b"c2", serde_json::json!({ "typed": "cat 2" }), vec![]);
        add_pic(&lib, &mut a, b"c3", serde_json::json!({ "typed": "cat 3" }), vec![]);
        lib.use_version(&mut a, Step::Picture, 1).unwrap(); // v2 is current

        let res = lib.split_all_versions(&a.id).unwrap();
        assert_eq!(res.created.len(), 2);
        assert_eq!(res.moved_versions, 2);

        let kept = lib.load(&a.id).unwrap();
        assert_eq!(kept.step(Step::Picture).unwrap().versions, vec![PathBuf::from("picture-2.png")]);
        assert_eq!(std::fs::read(lib.abs(&kept, Path::new("picture-2.png"))).unwrap(), b"c2");

        let contents: Vec<Vec<u8>> =
            res.created.iter().map(|c| std::fs::read(lib.abs(c, c.current(Step::Picture).unwrap())).unwrap()).collect();
        assert_eq!(contents, vec![b"c1".to_vec(), b"c3".to_vec()]);
        assert_eq!(res.created[0].name, "cats v1");
        assert_eq!(res.created[1].name, "cats v3");
    }

    #[test]
    fn merge_pictures_renumbers_versions_rewrites_provenance_and_combines_boards() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let mut a = lib.create(Have::Idea, Want::Picture, "knight", "knight", 1, vec![Step::Picture]).unwrap();
        a.boards = vec!["Heroes".into()];
        lib.save(&a).unwrap();
        add_pic(&lib, &mut a, b"a1", serde_json::json!({ "typed": "a1" }), vec![]);
        add_pic(&lib, &mut a, b"a2", serde_json::json!({ "typed": "a2" }), vec![]);
        lib.use_version(&mut a, Step::Picture, 0).unwrap();

        let mut b = lib.create(Have::Idea, Want::Picture, "knight alt", "knight alt", 2, vec![Step::Picture]).unwrap();
        b.boards = vec!["Heroes".into(), "Concepts".into()];
        lib.save(&b).unwrap();
        let b1 = add_pic(&lib, &mut b, b"b1", serde_json::json!({ "typed": "b1" }), vec![]);
        add_pic(
            &lib,
            &mut b,
            b"b2",
            serde_json::json!({ "typed": "b2", "from": "v1", "references": [b1.display().to_string()] }),
            vec![b1.clone()],
        );

        let res = lib.merge_assets(&a.id, std::slice::from_ref(&b.id)).unwrap();
        assert_eq!(res.moved_versions, 2);
        assert_eq!(res.merged_assets, 1);
        assert!(lib.load(&b.id).is_err(), "source asset was removed after merge");

        let merged = lib.load(&a.id).unwrap();
        assert_eq!(merged.boards, vec!["Heroes", "Concepts"]);
        let rec = merged.step(Step::Picture).unwrap();
        assert_eq!(
            rec.versions,
            vec![
                PathBuf::from("picture-1.png"),
                PathBuf::from("picture-2.png"),
                PathBuf::from("picture-3.png"),
                PathBuf::from("picture-4.png"),
            ]
        );
        // Target kept its chosen current version (v1).
        assert_eq!(rec.current, Some(0));

        let p3 = lib.abs(&merged, Path::new("picture-3.png"));
        let p4 = lib.abs(&merged, Path::new("picture-4.png"));
        assert_eq!(std::fs::read(&p3).unwrap(), b"b1");
        assert_eq!(std::fs::read(&p4).unwrap(), b"b2");
        let prov4 = Record::read(&p4).unwrap();
        assert_eq!(prov4.output.path, p4);
        assert_eq!(prov4.inputs[0].path, p3);
        assert_eq!(prov4.settings["from"], "v3");
        assert_eq!(prov4.settings["references"], serde_json::json!([p3.display().to_string()]));
    }

    #[test]
    fn merge_music_updates_records_without_duplicates() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let mut s1 = lib.create(Have::Idea, Want::Music, "song one", "song one", 1, vec![Step::Music]).unwrap();
        add_music(&lib, &mut s1, b"wav1", "song one");
        let mut s2 = lib.create(Have::Idea, Want::Music, "song two", "song two", 2, vec![Step::Music]).unwrap();
        add_music(&lib, &mut s2, b"wav2", "song two");

        let album1 = lib.create_record("Album One", RecordInfo::default()).unwrap();
        lib.add_song(&album1.id, &s2.id).unwrap();

        let album2 = lib.create_record("Album Two", RecordInfo::default()).unwrap();
        lib.add_song(&album2.id, &s1.id).unwrap();
        lib.add_song(&album2.id, &s2.id).unwrap();

        let res = lib.merge_assets(&s1.id, std::slice::from_ref(&s2.id)).unwrap();
        assert_eq!(res.updated_records, 2);
        assert_eq!(lib.load(&s1.id).unwrap().step(Step::Music).unwrap().versions.len(), 2);

        let a1 = lib.load(&album1.id).unwrap();
        assert_eq!(a1.record.unwrap().song_ids().collect::<Vec<_>>(), vec![s1.id.as_str()]);

        let a2 = lib.load(&album2.id).unwrap();
        assert_eq!(a2.record.unwrap().song_ids().collect::<Vec<_>>(), vec![s1.id.as_str()]);
    }

    #[test]
    fn merge_and_split_videos_keep_posters() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let mut v1 = lib.create(Have::Idea, Want::Video, "fox", "fox", 1, vec![Step::Video]).unwrap();
        add_video(&lib, &mut v1, b"mp4-1", "fox in snow");
        let mut v2 = lib.create(Have::Idea, Want::Video, "fox 2", "fox 2", 2, vec![Step::Video]).unwrap();
        add_video(&lib, &mut v2, b"mp4-2", "fox running");

        lib.merge_assets(&v1.id, std::slice::from_ref(&v2.id)).unwrap();
        assert!(lib.dir(&v1.id).join("video-2-poster.jpg").is_file());

        let split = lib.split_versions(&v1.id, &[1], None).unwrap();
        let nv = &split.created[0];
        assert!(lib.dir(&nv.id).join("video-1-poster.jpg").is_file());
        assert!(!lib.dir(&v1.id).join("video-2-poster.jpg").exists());
        assert_eq!(nv.description, "fox running");
    }

    #[test]
    fn move_versions_partial_and_full() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let mut a = lib.create(Have::Idea, Want::Picture, "a", "a", 1, vec![Step::Picture]).unwrap();
        add_pic(&lib, &mut a, b"a1", serde_json::json!({}), vec![]);
        add_pic(&lib, &mut a, b"a2", serde_json::json!({}), vec![]);
        let mut b = lib.create(Have::Idea, Want::Picture, "b", "b", 2, vec![Step::Picture]).unwrap();
        add_pic(&lib, &mut b, b"b1", serde_json::json!({}), vec![]);

        let m1 = lib.move_versions(&a.id, &b.id, &[1]).unwrap();
        assert!(!m1.source_removed);
        assert_eq!(m1.moved_versions, 1);
        assert_eq!(lib.load(&a.id).unwrap().step(Step::Picture).unwrap().versions.len(), 1);
        assert_eq!(lib.load(&b.id).unwrap().step(Step::Picture).unwrap().versions.len(), 2);

        // Moving the last remaining version consumes `a`.
        let m2 = lib.move_versions(&a.id, &b.id, &[0]).unwrap();
        assert!(m2.source_removed);
        assert!(lib.load(&a.id).is_err());
        assert_eq!(lib.load(&b.id).unwrap().step(Step::Picture).unwrap().versions.len(), 3);
    }

    #[test]
    fn hidden_flag_propagates_and_invalid_ops_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let mut plain = lib.create(Have::Idea, Want::Picture, "plain", "p", 1, vec![Step::Picture]).unwrap();
        add_pic(&lib, &mut plain, b"p1", serde_json::json!({}), vec![]);
        let mut secret = lib.clone().hiding(true).create(Have::Idea, Want::Picture, "secret", "s", 2, vec![Step::Picture]).unwrap();
        add_pic(&lib, &mut secret, b"s1", serde_json::json!({}), vec![]);
        add_pic(&lib, &mut secret, b"s2", serde_json::json!({}), vec![]);

        // Splitting a hidden asset keeps the new asset hidden.
        let sp = lib.split_versions(&secret.id, &[1], None).unwrap();
        assert!(sp.created[0].hidden);

        // Merging a hidden asset into a plain one hides the merged result.
        let mg = lib.merge_assets(&plain.id, std::slice::from_ref(&secret.id)).unwrap();
        assert!(mg.target.hidden);

        // Reject 3D assets, mismatched kinds, self-merge, single-version split, busy assets.
        let prop = lib.create(Have::Idea, Want::Prop, "barrel", "b", 1, plan_for(Have::Idea, Want::Prop)).unwrap();
        let song = lib.create(Have::Idea, Want::Music, "tune", "t", 1, vec![Step::Music]).unwrap();
        assert!(lib.merge_assets(&prop.id, std::slice::from_ref(&plain.id)).is_err());
        assert!(lib.merge_assets(&plain.id, std::slice::from_ref(&song.id)).is_err());
        assert!(lib.merge_assets(&plain.id, std::slice::from_ref(&plain.id)).is_err());
        assert!(lib.split_versions(&sp.created[0].id, &[0], None).is_err());

        let mut busy = lib.load(&plain.id).unwrap();
        lib.set_step(&mut busy, Step::Picture, StepState::Running, None, None).unwrap();
        assert!(lib.split_versions(&busy.id, &[0], None).is_err());
        assert!(lib.merge_assets(&busy.id, std::slice::from_ref(&sp.created[0].id)).is_err());
    }

    #[test]
    fn merge_and_split_carry_sketch_sidecars_and_rewrite_base() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let mut a = lib.create(Have::Idea, Want::Picture, "dragon", "dragon", 1, vec![Step::Picture]).unwrap();
        add_pic(&lib, &mut a, b"a1", serde_json::json!({ "typed": "a1" }), vec![]);

        let mut b = lib.create(Have::Idea, Want::Picture, "dragon sketch", "dragon", 2, vec![Step::Picture]).unwrap();
        let b1 = add_pic(&lib, &mut b, b"b1", serde_json::json!({ "typed": "b1" }), vec![]);
        let _b2 = add_pic(
            &lib,
            &mut b,
            b"b2",
            serde_json::json!({ "typed": "b2", "sketch_follow": "balanced", "kept_beside": ["picture-2.sketch.png", "picture-2.sketch.json"] }),
            vec![b1.clone()],
        );
        std::fs::write(lib.dir(&b.id).join("picture-2.sketch.png"), b"sketch-png").unwrap();
        std::fs::write(
            lib.dir(&b.id).join("picture-2.sketch.json"),
            serde_json::to_vec(&serde_json::json!({ "base": b1, "strokes": [] })).unwrap(),
        )
        .unwrap();

        // Merge b into a: b1 -> picture-2.png, b2 -> picture-3.png with updated sketch.json base.
        lib.merge_assets(&a.id, std::slice::from_ref(&b.id)).unwrap();
        let merged = lib.load(&a.id).unwrap();
        let p2 = lib.abs(&merged, Path::new("picture-2.png"));
        let p3 = lib.abs(&merged, Path::new("picture-3.png"));
        assert_eq!(std::fs::read(p3.with_extension("sketch.png")).unwrap(), b"sketch-png");
        let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(p3.with_extension("sketch.json")).unwrap()).unwrap();
        assert_eq!(doc["base"].as_str(), Some(p2.to_string_lossy().as_ref()));
        let prov = Record::read(&p3).unwrap();
        assert_eq!(prov.settings["kept_beside"], serde_json::json!(["picture-3.sketch.png", "picture-3.sketch.json"]));

        // Split p2 out into its own asset: remaining p3's sketch.json base should follow p2 to the new asset.
        let split = lib.split_versions(&a.id, &[1], Some("Base")).unwrap();
        let new_base = lib.abs(&split.created[0], Path::new("picture-1.png"));
        let doc_after: serde_json::Value = serde_json::from_slice(&std::fs::read(p3.with_extension("sketch.json")).unwrap()).unwrap();
        assert_eq!(doc_after["base"].as_str(), Some(new_base.to_string_lossy().as_ref()));
    }

    #[test]
    fn merge_and_split_preserve_song_version_stems() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let mut s1 = lib.create(Have::Idea, Want::Music, "song one", "song one", 1, vec![Step::Music]).unwrap();
        add_music(&lib, &mut s1, b"s1-v1", "song one");

        let mut s2 = lib.create(Have::Idea, Want::Music, "song two", "song two", 2, vec![Step::Music]).unwrap();
        let s2_v1 = add_music(&lib, &mut s2, b"s2-v1", "song two");
        let stems_dir = lib.dir(&s2.id).join("music-1-stems");
        std::fs::create_dir_all(&stems_dir).unwrap();
        let voc_abs = stems_dir.join("vocals.wav");
        std::fs::write(&voc_abs, b"vocals-data").unwrap();
        let mut rec = Record::new(
            "music",
            "audio.cpp",
            crate::provenance::FileRef { path: voc_abs.clone(), sha256: String::new() },
            &[],
            serde_json::json!({ "tool": "separate", "stem": "vocals", "from_asset": s2.id, "from_version": "v1" }),
        );
        rec.inputs.push(crate::provenance::FileRef { path: s2_v1, sha256: String::new() });
        rec.write().unwrap();
        lib.set_version_stems(
            &mut s2,
            "music-1",
            VersionStems {
                overlap: 4,
                stems: vec![StemEntry { key: "vocals".into(), label: "Vocals".into(), file: PathBuf::from("music-1-stems/vocals.wav") }],
            },
        )
        .unwrap();

        // Merge s2 into s1: s2's music-1 becomes music-2 with music-2-stems/vocals.wav.
        lib.merge_assets(&s1.id, std::slice::from_ref(&s2.id)).unwrap();
        let merged = lib.load(&s1.id).unwrap();
        let vs = merged.version_stems(1).expect("v2 has stems after merge");
        assert_eq!(vs.stems[0].file, PathBuf::from("music-2-stems/vocals.wav"));
        let copied_voc = lib.abs(&merged, &vs.stems[0].file);
        assert_eq!(std::fs::read(&copied_voc).unwrap(), b"vocals-data");
        let prov = Record::read(&copied_voc).unwrap();
        assert_eq!(prov.output.path, copied_voc);
        assert_eq!(prov.settings["from_asset"], s1.id);
        assert_eq!(prov.settings["from_version"], "v2");
        assert_eq!(prov.inputs[0].path, lib.abs(&merged, Path::new("music-2.wav")));

        // Split v2 back out into its own asset: music-2-stems moves to new asset's music-1-stems and leaves s1.
        let split = lib.split_versions(&s1.id, &[1], Some("Separated")).unwrap();
        assert!(split.source.stems.is_empty());
        assert!(split.source.stems_status().is_none());
        let child = lib.load(&split.created[0].id).unwrap();
        let child_vs = child.version_stems(0).expect("child v1 has stems");
        assert_eq!(child_vs.stems[0].file, PathBuf::from("music-1-stems/vocals.wav"));
        assert!(lib.abs(&child, &child_vs.stems[0].file).is_file());
    }
}
