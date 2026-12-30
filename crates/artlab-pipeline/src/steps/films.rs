//! Films of the Video studio (docs/video-studio.md#films): resolving cohesive shot jobs (Text, Start/End
//! frame chaining from previous/next shots, pinned `@references`, or single-take Continue) and rendering
//! multi-track video + audio timelines into a final MP4 or WebM file via FFmpeg.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use artlab_core::films::{ClipKind, FilmClip, FilmRefKind, FrameSource, ShotGenMode, TrackKind, Transition, join_look};
use artlab_core::plan::Step;
use artlab_core::provenance::{FileRef, Record};
use artlab_core::{Asset, Library, StepState};
use artlab_engines::Progress;
use artlab_engines::film::{self, AudioSegment, FilmCodec, FilmQuality, FilmRenderGraph, VideoSegment};
use artlab_engines::video::ffmpeg;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use super::video::{self, Line, RefKind, SAME_SHOT, VideoJob, VideoTool};
use super::{On, WorkDirGuard};

/// Options for rendering a final video from a film.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderFilm {
    /// Destination path to write a copy to (optional when `keep_in_gallery` is true).
    pub output: Option<PathBuf>,
    /// Also save the rendered film as a `Step::Video` version on the film asset (appears in Renders/Versions).
    pub keep_in_gallery: bool,
    /// Target short side in pixels: 480 (Draft), 768 (Source), 1080, or 1440.
    pub short: u32,
    pub codec: FilmCodec,
    pub quality: FilmQuality,
    /// Target integrated loudness in LUFS (e.g. -14.0, -16.0, -23.0), or None to keep the track mix as set.
    pub loudness: Option<f64>,
}

impl Default for RenderFilm {
    fn default() -> Self {
        Self {
            output: None,
            keep_in_gallery: true,
            short: 768,
            codec: FilmCodec::Mp4H264,
            quality: FilmQuality::Balanced,
            loudness: Some(-14.0),
        }
    }
}

/// Resolve the backing media file on disk for a clip (from its asset/version or direct file path).
pub fn resolve_clip_file(lib: &Library, clip: &FilmClip) -> Option<PathBuf> {
    if let Some(id) = &clip.asset
        && let Ok(a) = lib.load(id)
    {
        let step = match clip.kind {
            ClipKind::Shot => Step::Video,
            ClipKind::Picture => Step::Picture,
            ClipKind::Music => Step::Music,
            ClipKind::Audio => {
                if a.step(Step::Music).is_some() {
                    Step::Music
                } else {
                    Step::Video
                }
            }
            ClipKind::Title => return None,
        };
        if let Some(rec) = a.step(step) {
            let idx = clip.version.or(rec.current);
            if let Some(rel) = idx.and_then(|i| rec.versions.get(i)) {
                let p = lib.abs(&a, rel);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    clip.file.clone().filter(|p| p.is_file())
}

/// All files on disk read by a film's render or shot generation (for `Shared::begin` vault tracking).
pub fn input_files(lib: &Library, film: &Asset) -> Vec<PathBuf> {
    let Some(info) = &film.film else { return Vec::new() };
    let mut out = Vec::new();
    for c in &info.clips {
        if let Some(p) = resolve_clip_file(lib, c) {
            out.push(p);
        }
        for frame in [&c.start_frame, &c.end_frame].into_iter().flatten() {
            if let FrameSource::File { path, .. } = frame {
                out.push(path.clone());
            }
        }
    }
    for r in &info.cast {
        out.push(r.file.clone());
    }
    out
}

/// Extract a single anchor frame PNG from a video clip (`last = true` for final frame, `false` for first frame).
fn extract_anchor_frame(src: &Path, last: bool, out: &Path) -> Result<()> {
    let at = if last { None } else { Some(0.0) };
    ffmpeg::run_now(&ffmpeg::frame(src, at, out))
        .with_context(|| format!("extracting {} frame from {}", if last { "last" } else { "first" }, src.display()))?;
    anyhow::ensure!(out.is_file(), "FFmpeg produced no frame for {}", src.display());
    Ok(())
}

/// Resolve a `FrameSource` to a concrete PNG/image path on disk, extracting from adjacent story shots into `work_dir` when needed.
fn resolve_frame_source(
    prev_video: Option<&Path>,
    next_video: Option<&Path>,
    src: &FrameSource,
    work_dir: &Path,
    tag: &str,
) -> Result<PathBuf> {
    match src {
        FrameSource::PrevLast => {
            let prev = prev_video.context("Previous shot has no generated video yet to pull its last frame from.")?;
            let out = work_dir.join(format!("{tag}-prev-last.png"));
            extract_anchor_frame(prev, true, &out)?;
            Ok(out)
        }
        FrameSource::NextFirst => {
            let next = next_video.context("Next shot has no generated video yet to pull its first frame from.")?;
            let out = work_dir.join(format!("{tag}-next-first.png"));
            extract_anchor_frame(next, false, &out)?;
            Ok(out)
        }
        FrameSource::File { path, .. } => {
            anyhow::ensure!(path.is_file(), "Frame file not found: {}", path.display());
            Ok(path.clone())
        }
    }
}

/// Build the concrete [`VideoJob`] for generating (or re-taking) `clip_id` on `film`.
/// Any extracted anchor frames are placed inside `work_dir` (which the caller keeps alive until the run finishes).
pub fn prepare_shot_job(lib: &Library, film: &Asset, clip_id: &str, work_dir: &Path) -> Result<VideoJob> {
    let info = film.film.as_ref().context("Asset is not a film.")?;
    let clip_idx = info.clips.iter().position(|c| c.id == clip_id).context("Shot not found on the film.")?;
    let clip = &info.clips[clip_idx];
    let story = info.story_shot_indices();
    let story_pos = story.iter().position(|&i| i == clip_idx);
    let prev_video = story_pos.and_then(|p| p.checked_sub(1)).and_then(|p| resolve_clip_file(lib, &info.clips[story[p]]));
    let next_video = story_pos.and_then(|p| story.get(p + 1)).and_then(|&i| resolve_clip_file(lib, &info.clips[i]));

    let combined = join_look(&info.look, &clip.prompt);
    let mut job = VideoJob {
        words: combined.clone(),
        typed: clip.prompt.trim().to_string(),
        sound: clip.sound_prompt.trim().to_string(),
        silent: clip.silent,
        seconds: (clip.duration as f32).clamp(artlab_engines::video::MIN_SECONDS, artlab_engines::video::MAX_SECONDS),
        shape: info.shape.clone(),
        short: info.short,
        fast: clip.fast,
        ..Default::default()
    };
    if !clip.dialogue.trim().is_empty() {
        job.lines.push(Line {
            who: clip.speaker.trim().to_string(),
            language: if clip.language.trim().is_empty() { "English".into() } else { clip.language.trim().to_string() },
            words: clip.dialogue.trim().to_string(),
        });
    }

    match clip.gen_mode {
        ShotGenMode::Text => {
            job.tool = VideoTool::Generate;
            if job.words.trim().is_empty() {
                bail!("Describe what happens in \"{}\" first.", clip.name);
            }
        }
        ShotGenMode::Frames => {
            job.tool = VideoTool::Generate;
            if let Some(sf) = &clip.start_frame {
                job.start = Some(resolve_frame_source(prev_video.as_deref(), next_video.as_deref(), sf, work_dir, "start")?);
            }
            if let Some(ef) = &clip.end_frame {
                job.end = Some(resolve_frame_source(prev_video.as_deref(), next_video.as_deref(), ef, work_dir, "end")?);
            }
            if job.words.trim().is_empty() {
                job.words = format!("Smooth cinematic transition. {}", info.look.trim()).trim().to_string();
            }
        }
        ShotGenMode::References => {
            job.tool = VideoTool::References;
            let mut names: Vec<(String, RefKind)> = Vec::new();
            let active: HashSet<&str> = clip.refs.iter().map(String::as_str).collect();
            for r in &info.cast {
                let mentioned = combined.contains(&format!("@{}", r.tag));
                if !active.is_empty() && !active.contains(r.tag.as_str()) && !mentioned {
                    continue;
                }
                if !r.file.is_file() {
                    continue;
                }
                let rk = match r.kind {
                    FilmRefKind::Picture => {
                        job.pictures.push(r.file.clone());
                        RefKind::Picture
                    }
                    FilmRefKind::Video => {
                        job.videos.push(r.file.clone());
                        RefKind::Video
                    }
                    FilmRefKind::Audio => {
                        job.sounds.push(r.file.clone());
                        RefKind::Sound
                    }
                };
                names.push((r.tag.clone(), rk));
            }
            if (active.contains("prev_shot") || combined.contains("@prev_shot"))
                && let Some(prev) = &prev_video
            {
                job.videos.push(prev.clone());
                names.push(("prev_shot".into(), RefKind::Video));
            }
            if names.is_empty() {
                bail!("Pin or pick at least one @reference for \"{}\", or switch its mode to Text or Start / End frame.", clip.name);
            }
            job.typed = combined.clone();
            job.words = video::tag_references(&combined, &names);
        }
        ShotGenMode::Continue => {
            job.tool = VideoTool::Generate;
            let prev = prev_video.as_deref().context("Continue shot needs a generated previous shot on V1.")?;
            let start_png = work_dir.join("continue-prev-last.png");
            extract_anchor_frame(prev, true, &start_png)?;
            job.start = Some(start_png);
            let next_words = if combined.trim().is_empty() { SAME_SHOT.to_string() } else { format!("{SAME_SHOT} {}", combined.trim()) };
            job.words = next_words;
        }
    }

    Ok(job)
}

/// Unique per-task work directory under the film's folder so parallel tasks never collide.
pub fn unique_work_dir(lib: &Library, film_id: &str, prefix: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    lib.dir(film_id).join("work").join(format!("{prefix}-{pid}-{n}"))
}

/// Write a clean dark-bar translucent PNG title overlay for `ClipKind::Title` clips.
/// (Rendered natively in Rust via `image` with zero external font/freetype dependency in FFmpeg.)
fn render_title_png(size: (u32, u32), out: &Path) -> Result<()> {
    let (w, h) = (size.0.max(64), size.1.max(64));
    let mut img = image::RgbaImage::from_pixel(w, h, image::Rgba([0, 0, 0, 0]));
    let bar_top = (h as f32 * 0.72) as u32;
    let bar_bot = (h as f32 * 0.88) as u32;
    let accent_y = bar_bot.saturating_sub(3);
    for y in bar_top..bar_bot.min(h) {
        for x in (w / 10)..(w * 9 / 10) {
            let px = if y >= accent_y { image::Rgba([255, 122, 47, 210]) } else { image::Rgba([11, 12, 15, 165]) };
            img.put_pixel(x, y, px);
        }
    }
    img.save(out)?;
    Ok(())
}

/// Render a film's visible video tracks and active audio tracks into a final video file.
/// Writes to `spec.output` (if set) and/or saves as a `Step::Video` version on the film asset when `spec.keep_in_gallery` is true.
pub async fn render(lib: &Library, film_id: &str, spec: &RenderFilm, on: On<'_>, cancel: &CancellationToken) -> Result<PathBuf> {
    let started = std::time::Instant::now();
    let film = lib.load(film_id)?;
    let mut info = film.film.clone().context("Asset is not a film.")?;
    info.migrate_legacy_audio();
    let total_dur = info.duration();
    if total_dur <= 0.05 {
        bail!("The film has no clips yet.");
    }

    let work_dir = unique_work_dir(lib, film_id, "render");
    std::fs::create_dir_all(&work_dir)?;
    let _guard = WorkDirGuard(work_dir.clone());

    on(Progress::new("Preparing multi-track graph", Some(0.10)));

    let size = info.frame_size(spec.short);
    // Video tracks are ordered top-to-bottom in UI (V2, V1); reverse for bottom-to-top Z-order.
    let visible_v_tracks: Vec<&artlab_core::films::FilmTrack> =
        info.tracks.iter().filter(|t| t.kind == TrackKind::Video && t.visible).rev().collect();

    let mut videos: Vec<VideoSegment> = Vec::new();
    let mut audios: Vec<AudioSegment> = Vec::new();
    let mut source_files: Vec<PathBuf> = Vec::new();
    let mut any_ai_generated = false;

    for (z, tr) in visible_v_tracks.iter().enumerate() {
        for clip in info.clips.iter().filter(|c| c.track_id == tr.id) {
            match clip.kind {
                ClipKind::Shot | ClipKind::Picture => {
                    let Some(path) = resolve_clip_file(lib, clip) else { continue };
                    let is_image = clip.kind == ClipKind::Picture;
                    if !is_image
                        && let Some(rec) = Record::read(&path)
                        && rec.settings["ai_generated"].as_bool().unwrap_or(false)
                    {
                        any_ai_generated = true;
                    }
                    let (fade_in, fade_out) = match clip.transition {
                        Transition::Cut => (0.0, 0.0),
                        Transition::Crossfade | Transition::FadeBlack => (clip.trans_dur.max(0.0), 0.0),
                    };
                    videos.push(VideoSegment {
                        path: path.clone(),
                        is_image,
                        start: clip.start,
                        duration: clip.duration,
                        trim_in: clip.trim_in,
                        fade_in,
                        fade_out,
                        opacity: clip.opacity,
                        z_order: z,
                    });
                    source_files.push(path);
                }
                ClipKind::Title => {
                    let png = work_dir.join(format!("title-{}.png", clip.id));
                    let png_c = png.clone();
                    tokio::task::spawn_blocking(move || render_title_png(size, &png_c)).await??;
                    videos.push(VideoSegment {
                        path: png,
                        is_image: true,
                        start: clip.start,
                        duration: clip.duration,
                        trim_in: 0.0,
                        fade_in: clip.trans_dur.min(clip.duration * 0.4),
                        fade_out: clip.trans_dur.min(clip.duration * 0.4),
                        opacity: clip.opacity,
                        z_order: z,
                    });
                }
                ClipKind::Audio | ClipKind::Music => {}
            }
        }
    }

    // Active audio tracks (respecting Mute & Solo).
    for tr in info.tracks.iter().filter(|t| t.kind == TrackKind::Audio && info.audio_track_active(&t.id)) {
        for clip in info.clips.iter().filter(|c| c.track_id == tr.id) {
            let Some(path) = resolve_clip_file(lib, clip) else { continue };
            let eff_vol = (clip.volume * tr.volume).clamp(0.0, 2.0);
            if eff_vol <= 0.005 {
                continue;
            }
            let p_clone = path.clone();
            let has_sound = tokio::task::spawn_blocking(move || ffmpeg::has_audio(&p_clone)).await?;
            if !has_sound {
                continue;
            }
            audios.push(AudioSegment {
                path: path.clone(),
                start: clip.start,
                duration: clip.duration,
                trim_in: clip.trim_in,
                volume: eff_vol,
                fade_in: clip.fade_in,
                fade_out: clip.fade_out,
                pan: clip.pan,
                looped: clip.looped,
            });
            source_files.push(path);
        }
    }

    if videos.is_empty() {
        bail!("No generated or ready video clips are on visible video tracks yet.");
    }

    let meta = if any_ai_generated { ffmpeg::metadata(&film.name, &info.look) } else { ffmpeg::plain_metadata(&film.name) };

    let graph = FilmRenderGraph {
        size,
        fps: info.fps,
        duration: total_dur,
        codec: spec.codec,
        quality: spec.quality,
        loudness: spec.loudness,
        videos,
        audios,
        meta,
    };

    let staged = work_dir.join(format!("film.{}", spec.codec.ext()));
    let inv = film::render_command(&graph, &staged)?;
    let log = lib.dir(&film.id).join("logs").join(format!("film-render-{}.log", std::process::id()));
    if let Some(parent) = log.parent() {
        std::fs::create_dir_all(parent).ok();
    }

    on(Progress::new("Compositing tracks & mixing audio", Some(0.35)));
    ffmpeg::run(&inv, &log, cancel).await?;
    on(Progress::new("Finalizing output", Some(0.85)));

    let mut final_path = staged.clone();

    // Save to requested user output path atomically (unique temp sibling + rename).
    if let Some(dest) = &spec.output {
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = dest.with_extension(format!("part-{}.{}", std::process::id(), spec.codec.ext()));
        let copy_src = staged.clone();
        let copy_tmp = tmp.clone();
        tokio::task::spawn_blocking(move || std::fs::copy(&copy_src, &copy_tmp)).await??;
        std::fs::rename(&tmp, dest).with_context(|| format!("saving rendered film to {}", dest.display()))?;
        final_path = dest.clone();
    }

    // Keep as a versioned render on the Film asset (`Step::Video`).
    if spec.keep_in_gallery {
        let film_now = lib.load(film_id)?;
        let rel = lib.next_version_path(&film_now, Step::Video, "mp4");
        let out = lib.abs(&film_now, &rel);
        let staged_c = staged.clone();
        let out_c = out.clone();
        let is_mp4 = matches!(spec.codec, FilmCodec::Mp4H264 | FilmCodec::Mp4H265);
        if is_mp4 {
            tokio::task::spawn_blocking(move || std::fs::copy(&staged_c, &out_c)).await??;
        } else {
            let meta_c = if any_ai_generated { ffmpeg::metadata(&film.name, &info.look) } else { ffmpeg::plain_metadata(&film.name) };
            ffmpeg::run(&ffmpeg::to_mp4(&staged_c, &out_c, &meta_c), &log, cancel).await?;
        }
        let out_probe = out.clone();
        let (after, lufs) = tokio::task::spawn_blocking(move || -> Result<_> {
            let after = ffmpeg::probe(&out_probe)?;
            ffmpeg::run_now(&ffmpeg::frame(&out_probe, Some(after.seconds / 3.0), &video::poster_of(&out_probe))).ok();
            let lufs = if after.has_sound { ffmpeg::loudness(&out_probe) } else { None };
            Ok((after, lufs))
        })
        .await??;

        let settings = serde_json::json!({
            "tool": "film_render",
            "seconds": after.seconds,
            "width": after.width,
            "height": after.height,
            "frames": after.frames,
            "sound": after.has_sound,
            "lufs": lufs,
            "codec": spec.codec,
            "quality": spec.quality,
            "ai_generated": any_ai_generated,
        });
        let mut rec = Record::new("video", "FFmpeg", FileRef::of(&out)?, &["ffmpeg", "artlab-video"], settings);
        for src in &source_files {
            rec.inherit_licences(src);
            if let Ok(fr) = FileRef::of(src) {
                rec.inputs.push(fr);
            }
        }
        let secs = started.elapsed().as_secs_f64();
        rec.seconds = Some(secs);
        rec.write()?;
        let mut film_now = lib.load(film_id)?;
        lib.set_step(&mut film_now, Step::Video, StepState::Done, Some(rel), Some(secs))?;
        if spec.output.is_none() {
            final_path = out;
        }
    }

    on(Progress::new("Done", Some(1.0)));
    Ok(final_path)
}

/// Friendly filename stem for exporting a film (`"Windward Delivery"` -> `"Windward Delivery.mp4"`).
pub fn default_filename(film: &Asset, codec: FilmCodec) -> String {
    format!("{}.{}", super::records::file_name(&film.name), codec.ext())
}

#[cfg(test)]
mod tests {
    use super::*;
    use artlab_core::films::FilmInfo;

    #[test]
    fn prepares_text_and_references_shot_jobs() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let ref_img = dir.path().join("fox.png");
        image::RgbaImage::from_pixel(32, 32, image::Rgba([255, 122, 47, 255])).save(&ref_img).unwrap();

        let mut info = FilmInfo { look: "Golden hour painterly".into(), shape: "16:9".into(), short: 768, ..Default::default() };
        let tag = info.pin_ref("fox", FilmRefKind::Picture, "Fox", None, ref_img);
        let s1 = info.add_planned_shot(ShotGenMode::Text, Some("Intro"), "Fox rides scooter", 5.0);
        let s2 = info.add_planned_shot(ShotGenMode::References, Some("Dock"), &format!("@{tag} waves hello"), 5.2);
        info.clips.iter_mut().find(|c| c.id == s2).unwrap().dialogue = "Ready?".into();
        let film = lib.create_film("Windward", info).unwrap();

        let work = dir.path().join("work");
        std::fs::create_dir_all(&work).unwrap();
        let j1 = prepare_shot_job(&lib, &film, &s1, &work).unwrap();
        assert_eq!(j1.tool, VideoTool::Generate);
        assert_eq!(j1.short, 768);
        assert!(j1.words.contains("Golden hour painterly"));

        let j2 = prepare_shot_job(&lib, &film, &s2, &work).unwrap();
        assert_eq!(j2.tool, VideoTool::References);
        assert_eq!(j2.pictures.len(), 1);
        assert_eq!(j2.lines.len(), 1);
        assert_eq!(j2.lines[0].words, "Ready?");
    }

    #[tokio::test]
    async fn renders_film_end_to_end_and_records_version() {
        if !ffmpeg::available() {
            eprintln!("skipping pipeline film render test: ffmpeg not available");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let clip_a = dir.path().join("a.mp4");
        let st = std::process::Command::new(ffmpeg::program("ffmpeg"))
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=24:duration=2",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=2:sample_rate=48000",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
            ])
            .arg(&clip_a)
            .status()
            .unwrap();
        assert!(st.success());

        let mut info = FilmInfo::default();
        let s1 = info.add_planned_shot(ShotGenMode::Text, Some("Shot 1"), "Test", 2.0);
        info.clips.iter_mut().find(|c| c.id == s1).unwrap().file = Some(clip_a);
        info.ensure_clip_audio(&s1);
        let film = lib.create_film("Short Test", info).unwrap();

        let export = dir.path().join("exported.mp4");
        let spec = RenderFilm {
            output: Some(export.clone()),
            keep_in_gallery: true,
            short: 180,
            codec: FilmCodec::Mp4H264,
            quality: FilmQuality::Draft,
            loudness: Some(-14.0),
        };
        let cancel = CancellationToken::new();
        let mut on = |_: Progress| {};
        let out = render(&lib, &film.id, &spec, &mut on, &cancel).await.unwrap();
        assert_eq!(out, export);
        assert!(export.is_file());
        let updated = lib.load(&film.id).unwrap();
        assert!(updated.current(Step::Video).is_some(), "saved rendered cut as Step::Video version");
    }

    #[tokio::test]
    async fn renders_music_track_when_clip_audio_is_muted() {
        if !ffmpeg::available() {
            eprintln!("skipping pipeline film music-track test: ffmpeg not available");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let clip_a = dir.path().join("a.mp4");
        let music_wav = dir.path().join("music.wav");
        let mk = |args: &[&str], out: &Path| {
            let st = std::process::Command::new(ffmpeg::program("ffmpeg"))
                .args(["-hide_banner", "-loglevel", "error", "-y"])
                .args(args)
                .arg(out)
                .status()
                .unwrap();
            assert!(st.success());
        };
        mk(
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=24:duration=2",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=2:sample_rate=48000",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
            ],
            &clip_a,
        );
        mk(&["-f", "lavfi", "-i", "sine=frequency=220:duration=2:sample_rate=48000", "-ac", "2"], &music_wav);
        assert!(ffmpeg::has_audio(&music_wav));

        let mut info = FilmInfo::default();
        let s1 = info.add_planned_shot(ShotGenMode::Text, Some("Shot 1"), "Test", 2.0);
        info.clips.iter_mut().find(|c| c.id == s1).unwrap().file = Some(clip_a);
        info.ensure_clip_audio(&s1);
        // Mute the clip audio track (A1), leaving only the audio-only WAV music track (A3) active.
        info.tracks.iter_mut().find(|t| t.id == "a1").unwrap().muted = true;
        let mid = info.next_id("c");
        info.clips.push(FilmClip {
            id: mid,
            track_id: "a3".into(),
            kind: ClipKind::Music,
            name: "Score".into(),
            start: 0.0,
            duration: 2.0,
            file: Some(music_wav),
            volume: 0.55,
            ..Default::default()
        });
        let film = lib.create_film("Music Only Mix", info).unwrap();

        let export = dir.path().join("music-only.mp4");
        let spec = RenderFilm {
            output: Some(export.clone()),
            keep_in_gallery: true,
            short: 180,
            codec: FilmCodec::Mp4H264,
            quality: FilmQuality::Draft,
            loudness: Some(-14.0),
        };
        let cancel = CancellationToken::new();
        let mut on = |_: Progress| {};
        render(&lib, &film.id, &spec, &mut on, &cancel).await.unwrap();

        let probed = ffmpeg::probe(&export).unwrap();
        assert!(probed.has_sound, "rendered output must keep the music track when clip audio is muted");
        let lufs = ffmpeg::loudness(&export).expect("music track should produce measurable loudness");
        assert!(lufs > -40.0, "expected audible music track, got {lufs:.1} LUFS");
    }
}
