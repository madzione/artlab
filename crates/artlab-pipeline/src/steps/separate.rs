//! Music › Separate (docs/music-studio.md#separate): six-stem voice/audio separation with BS-RoFormer-SW through
//! audio.cpp (Vulkan), plus fast Rust mixdowns of separated stems and audio file import.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use artlab_core::plan::{Have, Step, Want};
use artlab_core::provenance::{FileRef, ModelFile, Record};
use artlab_core::sound::Sound;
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
    /// Asset ID when separating a song in the Library.
    pub source_asset: Option<AssetId>,
    /// Display name used as the prefix for created stem assets.
    pub source_name: String,
    /// Version label when separating a song in the Library (e.g. `"v1"`).
    pub source_version: Option<String>,
    /// Which of the six learned stems to keep as Music assets.
    pub stems: Vec<Stem>,
    /// Also create a derived Instrumental asset (sum of drums, bass, guitar, piano, other).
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

/// One stem asset written by [`run`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeparatedStem {
    pub asset: AssetId,
    pub file: PathBuf,
    /// `"vocals"`, `"drums"`, `"bass"`, `"guitar"`, `"piano"`, `"other"`, or `"instrumental"`.
    pub key: String,
    pub label: String,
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

/// Separate `job.source` into the requested stems with BS-RoFormer-SW on Vulkan. Each stem becomes a new `Want::Music`
/// asset in `lib` and triggers `made(&asset_id)`.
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
) -> Result<Vec<SeparatedStem>> {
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
    let created = tokio::task::spawn_blocking(move || save_stems(&lib_owned, &job_owned, &raw_stems, &model_owned, engine_version, secs))
        .await
        .context("saving separated stems panicked")??;

    for item in &created {
        made(&item.asset);
    }
    on(Progress::new("Done", Some(1.0)));
    tracing::info!("separated {} into {} stem(s) in {secs:.1} s", job.source_name, created.len());
    Ok(created)
}

fn save_stems(
    lib: &Library,
    job: &SeparateJob,
    raw_stems: &[(Stem, PathBuf)],
    model: &Path,
    engine_version: Option<String>,
    secs: f64,
) -> Result<Vec<SeparatedStem>> {
    let source_ref = FileRef::of(&job.source)?;
    let from_label = match &job.source_version {
        Some(v) => format!("{} ({v})", job.source_name),
        None => job.source_name.clone(),
    };
    let mut out = Vec::with_capacity(job.output_count());

    // Cache decoded sounds needed for both individual stems and the derived instrumental mix.
    let mut decoded: std::collections::HashMap<Stem, Sound> = std::collections::HashMap::new();
    for &(stem, ref path) in raw_stems {
        let need = job.stems.contains(&stem) || (job.instrumental && Stem::NON_VOCAL.contains(&stem));
        if need {
            decoded.insert(stem, Sound::read(path).with_context(|| format!("reading {} stem", stem.key()))?);
        }
    }

    let write_one = |key: &str, label: &str, sound: &Sound| -> Result<SeparatedStem> {
        let asset_name = format!("{} · {}", job.source_name.trim(), label);
        let desc = format!("{label} stem from {from_label}");
        let mut asset = lib.create(Have::Idea, Want::Music, &asset_name, &desc, 0, vec![Step::Music])?;
        let rel = lib.next_version_path(&asset, Step::Music, ".wav");
        let dest = lib.abs(&asset, &rel);
        sound.write(&dest, 16, &sep_info(&asset_name, label, &job.source_name))?;
        let mut settings = serde_json::json!({
            "tool": "separate",
            "stem": key,
            "stem_label": label,
            "from": from_label,
            "overlap": job.overlap,
            "seconds": sound.seconds(),
            "sample_rate": sound.rate,
            "channels": sound.channels,
            "separator_model": "BS-RoFormer-SW",
            "package": model.file_name().map(|n| n.to_string_lossy().into_owned()),
        });
        if let Some(id) = &job.source_asset {
            settings["from_asset"] = id.clone().into();
        }
        if let Some(v) = &job.source_version {
            settings["from_version"] = v.clone().into();
        }
        let mut rec = Record::new("music", "audio.cpp audiocpp_cli", FileRef::of(&dest)?, &["bs-roformer-sw", "audio.cpp"], settings);
        rec.inherit_licences(&job.source);
        rec.inputs.push(source_ref.clone());
        rec.engine_version = engine_version.clone();
        rec.models = vec![ModelFile { role: "separator".into(), file: model.display().to_string(), sha256: None }];
        rec.seconds = Some(secs);
        rec.write()?;
        lib.set_step(&mut asset, Step::Music, StepState::Done, Some(rel), Some(secs))?;
        Ok(SeparatedStem { asset: asset.id, file: dest, key: key.to_string(), label: label.to_string() })
    };

    for &stem in &job.stems {
        if let Some(sound) = decoded.get(&stem) {
            out.push(write_one(stem.key(), stem.label(), sound)?);
        }
    }

    if job.instrumental {
        let non_vocal: Vec<&Sound> = Stem::NON_VOCAL.iter().filter_map(|st| decoded.get(st)).collect();
        let inst = Sound::mix(&non_vocal)?;
        out.push(write_one("instrumental", "Instrumental", &inst)?);
    }

    Ok(out)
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
    let asset_name = format!("{} · Mix ({})", base_name.trim(), labels.join(" + "));
    let desc = format!("Custom mix of {} from {}", labels.join(", "), base_name.trim());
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
    fn save_stems_writes_selected_and_instrumental_with_provenance() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib")).with_trash(dir.path().join("trash"));
        let src = dir.path().join("song.wav");
        tone(44_100, 0.4).write(&src, 16, &[]).unwrap();

        let raw_dir = dir.path().join("raw");
        std::fs::create_dir_all(&raw_dir).unwrap();
        let mut raw = Vec::new();
        for (i, stem) in Stem::ALL.into_iter().enumerate() {
            let p = raw_dir.join(format!("{}.wav", stem.key()));
            tone(44_100, 0.05 * (i as f32 + 1.0)).write(&p, 16, &[]).unwrap();
            raw.push((stem, p));
        }

        let job = SeparateJob {
            source: src.clone(),
            source_asset: None,
            source_name: "My Song".into(),
            source_version: None,
            stems: vec![Stem::Vocals, Stem::Drums],
            instrumental: true,
            overlap: 4,
            seconds: 0.5,
        };
        let made = save_stems(&lib, &job, &raw, Path::new("/m/bs-roformer-sw-q8_0.gguf"), Some("audio.cpp dev".into()), 1.2).unwrap();
        assert_eq!(made.len(), 3);
        assert_eq!(made[0].key, "vocals");
        assert_eq!(made[1].key, "drums");
        assert_eq!(made[2].key, "instrumental");

        let rec = Record::read(&made[0].file).unwrap();
        assert_eq!(rec.settings["tool"], "separate");
        assert_eq!(rec.settings["stem"], "vocals");
        assert!(rec.licences.iter().any(|l| l.component.contains("BS-RoFormer-SW")));
        assert!(!rec.licences.iter().any(|l| l.component.contains("ACE Music")), "user audio does not get ACE Music provenance");

        // Custom mix of the created vocals + drums stems.
        let mixed =
            mix_stems(&lib, "My Song", &[("Vocals".into(), made[0].file.clone()), ("Drums".into(), made[1].file.clone())], None).unwrap();
        assert!(mixed.name.contains("Mix (Vocals + Drums)"));
        let mfile = lib.abs(&mixed, mixed.current(Step::Music).unwrap());
        let mrec = Record::read(&mfile).unwrap();
        assert_eq!(mrec.settings["tool"], "mix");
        assert!(mrec.licences.iter().any(|l| l.component.contains("BS-RoFormer-SW")));
    }

    #[test]
    fn describe_and_importable() {
        let j = SeparateJob {
            source: PathBuf::new(),
            source_asset: None,
            source_name: "x".into(),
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
