//! Music › Separate (docs/music-studio.md#separate): six-stem voice/audio separation with BS-RoFormer-SW through
//! audio.cpp (Vulkan), plus fast Rust mixdowns of separated stems and audio file import.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use artlab_core::library::version_unit;
use artlab_core::plan::{Have, Step, Want};
use artlab_core::provenance::{FileRef, ModelFile, Record};
use artlab_core::sound::Sound;
use artlab_core::stems::{StemEntry, VersionStems, stem_rel_path, stems_dir_name};
use artlab_core::{Asset, AssetId, Library, Settings, StepState};
use artlab_engines::Progress;
use artlab_engines::audiocpp;
use artlab_engines::bs_roformer::{self, SeparateRequest, Stem};
use artlab_engines::catalog::Resolved;
use artlab_engines::video::ffmpeg;
use tokio_util::sync::CancellationToken;

use super::On;

/// What a separation task is called in the queue and events.
pub const SEPARATING: &str = "Separating audio";

/// Audio file extensions accepted for direct separation and import.
pub const AUDIO_EXTS: [&str; 8] = ["wav", "flac", "mp3", "ogg", "opus", "m4a", "aac", "aiff"];

/// One separation job.
#[derive(Debug, Clone, PartialEq)]
pub struct SeparateJob {
    /// Source audio file on disk (a Music version WAV, or an external audio/video file).
    pub source: PathBuf,
    /// Asset ID when separating a song in the Library (`None`: external file, imported into a new song).
    pub source_asset: Option<AssetId>,
    /// Display name for the song (used as the song name when importing an external file).
    pub source_name: String,
    /// Index into `Step::Music` versions when separating a Library song (`None`: current version).
    pub source_version_index: Option<usize>,
    /// Version label when separating a song in the Library (e.g. `"v1"`).
    pub source_version: Option<String>,
    /// Which of the six learned stems to keep.
    pub stems: Vec<Stem>,
    /// Also save a derived Instrumental stem (sum of drums, bass, guitar, piano, other).
    pub instrumental: bool,
    /// Overlapping inference windows (1, 2 or 4).
    pub overlap: u32,
    /// Known source duration in seconds (for time estimates; 0 when unknown).
    pub seconds: f64,
}

impl SeparateJob {
    pub fn has_outputs(&self) -> bool {
        !self.stems.is_empty() || self.instrumental
    }

    /// Number of assets this job will create.
    pub fn output_count(&self) -> usize {
        self.stems.len() + usize::from(self.instrumental)
    }

    /// Short description of the requested outputs ("all 6 stems", "vocals + instrumental", …).
    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if self.stems.len() == Stem::ALL.len() {
            parts.push("all 6 stems".to_string());
        } else {
            for s in &self.stems {
                parts.push(s.label().to_lowercase());
            }
        }
        if self.instrumental {
            parts.push("instrumental".to_string());
        }
        parts.join(", ")
    }
}

/// One stem file written by [`run`] inside `<song-dir>/<unit>-stems/`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeparatedStem {
    pub asset: AssetId,
    pub file: PathBuf,
    /// `"vocals"`, `"drums"`, `"bass"`, `"guitar"`, `"piano"`, `"other"`, or `"instrumental"`.
    pub key: String,
    pub label: String,
}

/// Output of [`run`]: the song asset and version unit whose separated audio was saved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeparatedOutput {
    pub asset: AssetId,
    pub version_index: usize,
    pub unit: String,
    pub stems: Vec<SeparatedStem>,
}

/// Removes a temporary work directory when dropped (both `Ok` and `Err`/cancel paths).
struct WorkDir(PathBuf);

impl WorkDir {
    fn new(parent: &Path, tag: &str) -> Result<Self> {
        static N: AtomicU64 = AtomicU64::new(0);
        let dir = parent.join(format!("{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

fn sep_info(name: &str, stem_label: &str, from_name: &str) -> Vec<(&'static str, String)> {
    vec![
        ("INAM", name.to_string()),
        ("ISFT", format!("artlab {} · audio.cpp · BS-RoFormer-SW", env!("CARGO_PKG_VERSION"))),
        ("ICMT", format!("Separated {} from {} with BS-RoFormer-SW.", stem_label.to_lowercase(), from_name.trim())),
        ("ICRD", chrono::Local::now().format("%Y-%m-%d").to_string()),
    ]
}

fn mix_info(name: &str, labels: &[String]) -> Vec<(&'static str, String)> {
    vec![
        ("INAM", name.to_string()),
        ("ISFT", format!("artlab {} · stem mix", env!("CARGO_PKG_VERSION"))),
        ("ICMT", format!("Mixed stems: {}.", labels.join(", "))),
        ("ICRD", chrono::Local::now().format("%Y-%m-%d").to_string()),
    ]
}

/// Separate `job.source` into the requested stems with BS-RoFormer-SW on Vulkan.
///
/// Separated audio is saved inside the song's asset folder under `<unit>-stems/` and recorded in
/// `asset.json` on that song version. When `job.source_asset` is `None` (an external file on disk),
/// the source audio is first imported as `music-1.wav` of a new `Want::Music` song and its stems are
/// saved as part of that version. Calls `made(&asset_id)` once when saved.
#[allow(clippy::too_many_arguments)]
pub async fn run(
    r: &Resolved,
    s: &Settings,
    lib: &Library,
    job: &SeparateJob,
    expect: f64,
    on: On<'_>,
    made: &mut (dyn FnMut(&AssetId) + Send),
    cancel: &CancellationToken,
) -> Result<SeparatedOutput> {
    if !job.has_outputs() {
        bail!("Pick at least one stem to keep.");
    }
    if !job.source.is_file() {
        bail!("Source audio not found: {}", job.source.display());
    }
    let model = r.bs_roformer_sw().context(
        "Voice/audio separation needs BS-RoFormer-SW six-stem (188 MB). Download it in Setup › Music, or put \
         bs-roformer-sw-q8_0.gguf in your model folders.",
    )?;
    if !r.audiocpp.is_file() {
        bail!("Separation needs audio.cpp: {} not found. Install it (with Vulkan) or set its path in Setup.", r.audiocpp.display());
    }
    let bin_for_check = r.audiocpp.clone();
    let has_bs = tokio::task::spawn_blocking(move || audiocpp::has_loader(&bin_for_check, bs_roformer::FAMILY)).await.unwrap_or(false);
    if !has_bs {
        bail!(
            "This audio.cpp build ({}) does not include bs_roformer. Rebuild engines (packaging/build.sh engines --only audiocpp) \
             or choose an audio.cpp build with bs_roformer in Setup › Engines.",
            r.audiocpp.display()
        );
    }

    let started = std::time::Instant::now();
    let work = WorkDir::new(&lib.words_work(), "sep")?;
    static LOG_N: AtomicU64 = AtomicU64::new(0);
    let log = lib.logs().join(format!("sep-{}-{}.log", std::process::id(), LOG_N.fetch_add(1, Ordering::Relaxed)));
    if let Some(p) = log.parent() {
        std::fs::create_dir_all(p)?;
    }

    on(Progress::new("Preparing audio (44.1 kHz)", Some(0.02)));
    let in_wav = work.path().join("input_44k.wav");
    ffmpeg::run(&ffmpeg::sep_input(&job.source, &in_wav), &log, cancel)
        .await
        .with_context(|| format!("converting {} for separation", job.source.display()))?;

    // For an external audio file (not yet a song in the Library), also decode a native-rate WAV so
    // it can be saved as `music-1.wav` alongside its separated stems.
    let imported_wav = if job.source_asset.is_none() {
        let p = work.path().join("source_import.wav");
        ffmpeg::run(&ffmpeg::import_music(&job.source, &p), &log, cancel)
            .await
            .with_context(|| format!("importing {} as a song", job.source.display()))?;
        Some(p)
    } else {
        None
    };

    let stems_dir = work.path().join("stems");
    let req = SeparateRequest { input: in_wav, out_dir: stems_dir, overlap: job.overlap.clamp(1, 8) };
    let raw_stems = bs_roformer::run(&r.audiocpp, &model, &req, s.music.threads, expect, &log, on, cancel).await?;
    let engine_version = {
        let bin = r.audiocpp.clone();
        tokio::task::spawn_blocking(move || audiocpp::version(&bin).map(|(v, _)| v)).await.ok().flatten()
    };

    on(Progress::new("Saving stems", Some(0.98)));
    let lib_owned = lib.clone();
    let job_owned = job.clone();
    let model_owned = model.clone();
    let secs = started.elapsed().as_secs_f64();

    // Heavy WAV decode/mix/dither/encode and hashing run off the Tokio async worker pool.
    let output = tokio::task::spawn_blocking(move || {
        save_stems(&lib_owned, &job_owned, imported_wav.as_deref(), &raw_stems, &model_owned, engine_version, secs)
    })
    .await
    .context("saving separated stems panicked")??;

    made(&output.asset);
    on(Progress::new("Done", Some(1.0)));
    tracing::info!("separated {} ({}) into {} stem(s) in {secs:.1} s", job.source_name, output.unit, output.stems.len());
    Ok(output)
}

fn swap_stems_dir(staging: &Path, final_dir: &Path) -> Result<()> {
    static SWAP_N: AtomicU64 = AtomicU64::new(0);
    let backup = if final_dir.exists() {
        let mut name = final_dir.as_os_str().to_os_string();
        name.push(format!(".old.{}-{}", std::process::id(), SWAP_N.fetch_add(1, Ordering::Relaxed)));
        let b = PathBuf::from(name);
        std::fs::rename(final_dir, &b).with_context(|| format!("moving previous stems {}", final_dir.display()))?;
        Some(b)
    } else {
        None
    };
    if let Err(e) = std::fs::rename(staging, final_dir) {
        if let Some(b) = backup {
            std::fs::rename(&b, final_dir).ok();
        }
        return Err(e).with_context(|| format!("installing stems into {}", final_dir.display()));
    }
    if let Some(b) = backup {
        std::fs::remove_dir_all(&b).ok();
    }
    Ok(())
}

fn save_stems(
    lib: &Library,
    job: &SeparateJob,
    imported_wav: Option<&Path>,
    raw_stems: &[(Stem, PathBuf)],
    model: &Path,
    engine_version: Option<String>,
    secs: f64,
) -> Result<SeparatedOutput> {
    // Resolve the target song asset & version, importing an external file as a new song when needed.
    let (mut asset, version_index, unit, ver_label, source_wav) = match &job.source_asset {
        Some(id) => {
            let a = lib.load(id)?;
            let rec = a.step(Step::Music).with_context(|| format!("{id} has no music yet"))?;
            let idx = job
                .source_version_index
                .or(rec.current)
                .filter(|&i| i < rec.versions.len())
                .with_context(|| format!("{id} has no music version to separate"))?;
            let rel = &rec.versions[idx];
            let unit = version_unit(rel).with_context(|| format!("unexpected music version path {}", rel.display()))?;
            let vlabel = format!("v{}", rec.number(idx));
            let wav = lib.abs(&a, rel);
            (a, idx, unit, vlabel, wav)
        }
        None => {
            let src_wav = imported_wav.unwrap_or(&job.source);
            let sound = Sound::read(src_wav).with_context(|| format!("reading imported audio {}", src_wav.display()))?;
            if sound.frames() == 0 {
                bail!("{} has no audio", job.source.display());
            }
            let name = if job.source_name.trim().is_empty() { "audio" } else { job.source_name.trim() };
            let mut a = lib.create(Have::Idea, Want::Music, name, "", 0, vec![Step::Music])?;
            let rel = lib.next_version_path(&a, Step::Music, ".wav");
            let dest = lib.abs(&a, &rel);
            let src_name = job.source.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let info = vec![
                ("INAM", a.name.clone()),
                ("ISFT", format!("artlab {} · FFmpeg", env!("CARGO_PKG_VERSION"))),
                ("ICMT", format!("Imported audio ({src_name}).")),
                ("ICRD", chrono::Local::now().format("%Y-%m-%d").to_string()),
            ];
            sound.write(&dest, 16, &info)?;
            let settings = serde_json::json!({
                "tool": "import",
                "from_file": src_name,
                "seconds": sound.seconds(),
                "sample_rate": sound.rate,
                "channels": sound.channels,
            });
            let mut rec = Record::new("music", "FFmpeg", FileRef::of(&dest)?, &["ffmpeg"], settings);
            rec.inputs.push(FileRef::of(&job.source)?);
            rec.write()?;
            lib.set_step(&mut a, Step::Music, StepState::Done, Some(rel.clone()), None)?;
            let unit = version_unit(&rel).with_context(|| format!("unexpected music version path {}", rel.display()))?;
            (a, 0, unit, "v1".to_string(), dest)
        }
    };

    let source_ref = FileRef::of(&source_wav)?;
    let from_label = format!("{} ({ver_label})", asset.name);
    let mut out = Vec::with_capacity(job.output_count());
    let mut entries = Vec::with_capacity(job.output_count());

    // Cache decoded sounds needed for both individual stems and the derived instrumental mix.
    let mut decoded: std::collections::HashMap<Stem, Sound> = std::collections::HashMap::new();
    for &(stem, ref path) in raw_stems {
        let need = job.stems.contains(&stem) || (job.instrumental && Stem::NON_VOCAL.contains(&stem));
        if need {
            decoded.insert(stem, Sound::read(path).with_context(|| format!("reading {} stem", stem.key()))?);
        }
    }

    let asset_dir = lib.dir(&asset.id);
    let final_stems_dir = asset_dir.join(stems_dir_name(&unit));
    let staging = WorkDir::new(&asset_dir, &format!("{unit}-stems.tmp"))?;

    let mut write_one = |key: &str, label: &str, sound: &Sound| -> Result<()> {
        let rel = stem_rel_path(&unit, key);
        let final_dest = asset_dir.join(&rel);
        let staged_dest = staging.path().join(format!("{key}.wav"));
        let track_name = format!("{} · {}", asset.name.trim(), label);
        sound.write(&staged_dest, 16, &sep_info(&track_name, label, &asset.name))?;

        let settings = serde_json::json!({
            "tool": "separate",
            "stem": key,
            "stem_label": label,
            "from": from_label,
            "from_asset": asset.id,
            "from_version": ver_label,
            "overlap": job.overlap,
            "seconds": sound.seconds(),
            "sample_rate": sound.rate,
            "channels": sound.channels,
            "separator_model": "BS-RoFormer-SW",
            "package": model.file_name().map(|n| n.to_string_lossy().into_owned()),
        });
        let mut fref = FileRef::of(&staged_dest)?;
        // Record the final installed path inside `<unit>-stems/`, while writing the sidecar into `staging` first.
        fref.path = final_dest.clone();
        let mut rec = Record::new("music", "audio.cpp audiocpp_cli", fref, &["bs-roformer-sw", "audio.cpp"], settings);
        rec.inherit_licences(&source_wav);
        rec.inputs.push(source_ref.clone());
        rec.engine_version = engine_version.clone();
        rec.models = vec![ModelFile { role: "separator".into(), file: model.display().to_string(), sha256: None }];
        rec.seconds = Some(secs);
        let staged_prov = Record::path_for(&staged_dest);
        std::fs::write(&staged_prov, serde_json::to_string_pretty(&rec)?).with_context(|| format!("writing {}", staged_prov.display()))?;

        entries.push(StemEntry { key: key.to_string(), label: label.to_string(), file: rel });
        out.push(SeparatedStem { asset: asset.id.clone(), file: final_dest, key: key.to_string(), label: label.to_string() });
        Ok(())
    };

    for &stem in &job.stems {
        if let Some(sound) = decoded.get(&stem) {
            write_one(stem.key(), stem.label(), sound)?;
        }
    }

    if job.instrumental {
        let non_vocal: Vec<&Sound> = Stem::NON_VOCAL.iter().filter_map(|st| decoded.get(st)).collect();
        let inst = Sound::mix(&non_vocal)?;
        write_one("instrumental", "Instrumental", &inst)?;
    }

    swap_stems_dir(staging.path(), &final_stems_dir)?;
    lib.set_version_stems(&mut asset, &unit, VersionStems { overlap: job.overlap, stems: entries })?;

    Ok(SeparatedOutput { asset: asset.id, version_index, unit, stems: out })
}

/// Mix two or more separated stem files into a single new `Want::Music` asset (no GPU, milliseconds).
pub fn mix_stems(lib: &Library, base_name: &str, tracks: &[(String, PathBuf)], from_asset: Option<&str>) -> Result<Asset> {
    if tracks.is_empty() {
        bail!("Pick at least one stem to mix.");
    }
    let started = std::time::Instant::now();
    let mut sounds = Vec::with_capacity(tracks.len());
    for (label, path) in tracks {
        sounds.push(Sound::read(path).with_context(|| format!("reading {label}"))?);
    }
    let refs: Vec<&Sound> = sounds.iter().collect();
    let mixed = Sound::mix(&refs)?;
    let labels: Vec<String> = tracks.iter().map(|(l, _)| l.clone()).collect();
    let asset_name = if labels.len() == 1 {
        format!("{} · {}", base_name.trim(), labels[0])
    } else {
        format!("{} · Mix ({})", base_name.trim(), labels.join(" + "))
    };
    let desc = if labels.len() == 1 {
        format!("{} stem from {}", labels[0], base_name.trim())
    } else {
        format!("Custom mix of {} from {}", labels.join(", "), base_name.trim())
    };
    let mut asset = lib.create(Have::Idea, Want::Music, &asset_name, &desc, 0, vec![Step::Music])?;
    let rel = lib.next_version_path(&asset, Step::Music, ".wav");
    let dest = lib.abs(&asset, &rel);
    mixed.write(&dest, 16, &mix_info(&asset_name, &labels))?;
    let mut settings = serde_json::json!({
        "tool": "mix",
        "stems": labels,
        "from": base_name.trim(),
        "seconds": mixed.seconds(),
        "sample_rate": mixed.rate,
        "channels": mixed.channels,
    });
    if let Some(id) = from_asset {
        settings["from_asset"] = id.into();
    }
    let mut rec = Record::new("music", "artlab", FileRef::of(&dest)?, &["artlab-sound"], settings);
    for (_, path) in tracks {
        rec.inherit_licences(path);
        rec.inputs.push(FileRef::of(path)?);
    }
    let secs = started.elapsed().as_secs_f64();
    rec.seconds = Some(secs);
    rec.write()?;
    lib.set_step(&mut asset, Step::Music, StepState::Done, Some(rel), Some(secs))?;
    Ok(asset)
}

/// Whether `src` has an audio extension (or is a file we can try to read with FFmpeg).
pub fn importable(src: &Path) -> Result<()> {
    if !src.is_file() {
        bail!("{} not found", src.display());
    }
    let ext = src.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).unwrap_or_default();
    if !AUDIO_EXTS.contains(&ext.as_str()) {
        bail!("{} isn't a supported audio file ({})", src.display(), AUDIO_EXTS.join(", "));
    }
    Ok(())
}

/// Import an audio file on disk into an existing `Want::Music` asset (`music-1.wav`) via FFmpeg.
pub async fn import(lib: &Library, asset_id: &str, src: &Path, cancel: &CancellationToken) -> Result<PathBuf> {
    let asset = lib.load(asset_id)?;
    let rel = lib.next_version_path(&asset, Step::Music, ".wav");
    let out = lib.abs(&asset, &rel);
    let work = WorkDir::new(&lib.words_work(), "import-music")?;
    let tmp = work.path().join("import.wav");
    let log = super::log_path(lib, &asset, &rel);
    let started = std::time::Instant::now();
    ffmpeg::run(&ffmpeg::import_music(src, &tmp), &log, cancel).await.with_context(|| format!("importing {}", src.display()))?;
    let sound = tokio::task::spawn_blocking(move || Sound::read(&tmp)).await.context("reading imported audio panicked")??;
    if sound.frames() == 0 {
        bail!("{} has no audio", src.display());
    }
    let name = asset.name.clone();
    let out_c = out.clone();
    let src_name = src.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let info = vec![
        ("INAM", name),
        ("ISFT", format!("artlab {} · FFmpeg", env!("CARGO_PKG_VERSION"))),
        ("ICMT", format!("Imported audio ({src_name}).")),
        ("ICRD", chrono::Local::now().format("%Y-%m-%d").to_string()),
    ];
    let secs_audio = sound.seconds();
    let (rate, channels) = (sound.rate, sound.channels);
    tokio::task::spawn_blocking(move || sound.write(&out_c, 16, &info)).await.context("writing imported WAV panicked")??;
    let secs = started.elapsed().as_secs_f64();
    let settings = serde_json::json!({
        "tool": "import",
        "from_file": src_name,
        "seconds": secs_audio,
        "sample_rate": rate,
        "channels": channels,
    });
    let mut rec = Record::new("music", "FFmpeg", FileRef::of(&out)?, &["ffmpeg"], settings);
    rec.inputs.push(FileRef::of(src)?);
    rec.seconds = Some(secs);
    rec.write()?;
    let mut a = lib.load(asset_id)?;
    lib.set_step(&mut a, Step::Music, StepState::Done, Some(rel.clone()), Some(secs))?;
    Ok(rel)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, amp: f32) -> Sound {
        let n = rate as usize / 2;
        let samples = (0..n).flat_map(|i| [amp * (i as f32 * 0.03).sin(); 2]).collect();
        Sound { rate, channels: 2, samples }
    }

    #[test]
    fn save_stems_into_song_version_and_outdated_on_new_version() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib")).with_trash(dir.path().join("trash"));

        // Create a Library song with v1.
        let mut song = lib.create(Have::Idea, Want::Music, "My Song", "synth", 1, vec![Step::Music]).unwrap();
        let rel1 = lib.next_version_path(&song, Step::Music, ".wav");
        let wav1 = lib.abs(&song, &rel1);
        tone(44_100, 0.4).write(&wav1, 16, &[]).unwrap();
        lib.set_step(&mut song, Step::Music, StepState::Done, Some(rel1), Some(1.0)).unwrap();

        let raw_dir = dir.path().join("raw");
        std::fs::create_dir_all(&raw_dir).unwrap();
        let mut raw = Vec::new();
        for (i, stem) in Stem::ALL.into_iter().enumerate() {
            let p = raw_dir.join(format!("{}.wav", stem.key()));
            tone(44_100, 0.05 * (i as f32 + 1.0)).write(&p, 16, &[]).unwrap();
            raw.push((stem, p));
        }

        let job = SeparateJob {
            source: wav1.clone(),
            source_asset: Some(song.id.clone()),
            source_name: song.name.clone(),
            source_version_index: Some(0),
            source_version: Some("v1".into()),
            stems: vec![Stem::Vocals, Stem::Drums],
            instrumental: true,
            overlap: 4,
            seconds: 0.5,
        };
        let out = save_stems(&lib, &job, None, &raw, Path::new("/m/bs-roformer-sw-q8_0.gguf"), Some("audio.cpp dev".into()), 1.2).unwrap();
        assert_eq!(out.asset, song.id);
        assert_eq!(out.unit, "music-1");
        assert_eq!(out.stems.len(), 3);
        assert_eq!(out.stems[0].key, "vocals");
        assert_eq!(out.stems[1].key, "drums");
        assert_eq!(out.stems[2].key, "instrumental");
        // No extra song assets created in the Library!
        assert_eq!(lib.list().len(), 1);

        let loaded = lib.load(&song.id).unwrap();
        assert_eq!(
            loaded.stems_status(),
            Some(artlab_core::StemsStatus::Current { version: 0, unit: "music-1".into(), number: 1, count: 3 })
        );
        let rec = Record::read(&out.stems[0].file).unwrap();
        assert_eq!(rec.settings["tool"], "separate");
        assert_eq!(rec.settings["stem"], "vocals");
        assert_eq!(rec.settings["from_asset"], song.id);
        assert_eq!(rec.settings["from_version"], "v1");
        assert_eq!(rec.output.path, out.stems[0].file);
        assert!(rec.licences.iter().any(|l| l.component.contains("BS-RoFormer-SW")));
        assert!(!rec.licences.iter().any(|l| l.component.contains("ACE Music")), "user audio does not get ACE Music provenance");

        // Generating a new version v2 flags separated audio as outdated.
        let mut song2 = loaded;
        let rel2 = lib.next_version_path(&song2, Step::Music, ".wav");
        tone(44_100, 0.3).write(&lib.abs(&song2, &rel2), 16, &[]).unwrap();
        lib.set_step(&mut song2, Step::Music, StepState::Done, Some(rel2), Some(1.0)).unwrap();
        assert!(song2.stems_status().unwrap().is_outdated());

        // Custom mix of the saved vocals + drums stems creates a new song in the Library.
        let mixed = mix_stems(
            &lib,
            "My Song",
            &[("Vocals".into(), out.stems[0].file.clone()), ("Drums".into(), out.stems[1].file.clone())],
            Some(&song.id),
        )
        .unwrap();
        assert!(mixed.name.contains("Mix (Vocals + Drums)"));
        let mfile = lib.abs(&mixed, mixed.current(Step::Music).unwrap());
        let mrec = Record::read(&mfile).unwrap();
        assert_eq!(mrec.settings["tool"], "mix");
        assert!(mrec.licences.iter().any(|l| l.component.contains("BS-RoFormer-SW")));
    }

    #[test]
    fn save_stems_external_imports_into_one_song_with_stems() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib")).with_trash(dir.path().join("trash"));
        let src = dir.path().join("external_song.wav");
        tone(44_100, 0.4).write(&src, 16, &[]).unwrap();

        let raw_dir = dir.path().join("raw");
        std::fs::create_dir_all(&raw_dir).unwrap();
        let mut raw = Vec::new();
        for stem in Stem::ALL {
            let p = raw_dir.join(format!("{}.wav", stem.key()));
            tone(44_100, 0.1).write(&p, 16, &[]).unwrap();
            raw.push((stem, p));
        }
        let job = SeparateJob {
            source: src.clone(),
            source_asset: None,
            source_name: "External Song".into(),
            source_version_index: None,
            source_version: None,
            stems: vec![Stem::Vocals],
            instrumental: false,
            overlap: 2,
            seconds: 0.5,
        };
        let out = save_stems(&lib, &job, Some(&src), &raw, Path::new("/m/bs-roformer-sw-q8_0.gguf"), None, 1.0).unwrap();
        assert_eq!(lib.list().len(), 1);
        let a = lib.load(&out.asset).unwrap();
        assert_eq!(a.name, "External Song");
        assert!(a.current(Step::Music).is_some());
        assert_eq!(a.stems_status(), Some(artlab_core::StemsStatus::Current { version: 0, unit: "music-1".into(), number: 1, count: 1 }));
    }

    #[test]
    fn describe_and_importable() {
        let j = SeparateJob {
            source: PathBuf::new(),
            source_asset: None,
            source_name: "x".into(),
            source_version_index: None,
            source_version: None,
            stems: Stem::ALL.to_vec(),
            instrumental: true,
            overlap: 4,
            seconds: 30.0,
        };
        assert_eq!(j.describe(), "all 6 stems, instrumental");
        assert_eq!(j.output_count(), 7);
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("a.flac");
        std::fs::write(&wav, b"x").unwrap();
        assert!(importable(&wav).is_ok());
        let txt = dir.path().join("a.txt");
        std::fs::write(&txt, b"x").unwrap();
        assert!(importable(&txt).is_err());
    }
}
