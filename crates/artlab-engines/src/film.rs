//! Multi-track FFmpeg film compositor (docs/video-studio.md#films): composites stacked video tracks
//! (with trim, fades, opacity and overlays) and mixes multiple audio tracks (with delay, volume, fades,
//! pan, looping and optional loudness normalization) into one final MP4 or WebM file.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::process::Invocation;
use crate::video::ffmpeg;

/// Output container and video/audio codecs for a rendered film.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilmCodec {
    #[default]
    Mp4H264,
    Mp4H265,
    WebmVp9,
}

impl FilmCodec {
    pub const ALL: [FilmCodec; 3] = [Self::Mp4H264, Self::Mp4H265, Self::WebmVp9];

    pub fn label(self) -> &'static str {
        match self {
            Self::Mp4H264 => "MP4",
            Self::Mp4H265 => "MP4",
            Self::WebmVp9 => "WebM",
        }
    }

    pub fn sub(self) -> &'static str {
        match self {
            Self::Mp4H264 => "H.264",
            Self::Mp4H265 => "H.265",
            Self::WebmVp9 => "VP9",
        }
    }

    pub fn ext(self) -> &'static str {
        match self {
            Self::Mp4H264 | Self::Mp4H265 => "mp4",
            Self::WebmVp9 => "webm",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Mp4H264 => "mp4",
            Self::Mp4H265 => "h265",
            Self::WebmVp9 => "webm",
        }
    }

    pub fn from_key(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mp4" | "h264" | "mp4_h264" => Some(Self::Mp4H264),
            "h265" | "hevc" | "mp4_h265" => Some(Self::Mp4H265),
            "webm" | "vp9" | "webm_vp9" => Some(Self::WebmVp9),
            _ => None,
        }
    }
}

/// Encoding quality preset for final film output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilmQuality {
    Draft,
    #[default]
    Balanced,
    High,
}

impl FilmQuality {
    pub const ALL: [FilmQuality; 3] = [Self::Draft, Self::Balanced, Self::High];

    pub fn label(self) -> &'static str {
        match self {
            Self::Draft => "Draft",
            Self::Balanced => "Balanced",
            Self::High => "High",
        }
    }

    pub fn sub(self) -> &'static str {
        match self {
            Self::Draft => "smaller",
            Self::Balanced => "CRF 18",
            Self::High => "archival",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Draft => "draft",
            Self::Balanced => "balanced",
            Self::High => "high",
        }
    }

    pub fn from_key(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|q| q.key().eq_ignore_ascii_case(s.trim()))
    }
}

/// One resolved video or still-image clip placed on a video track.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoSegment {
    pub path: PathBuf,
    pub is_image: bool,
    pub start: f64,
    pub duration: f64,
    pub trim_in: f64,
    pub fade_in: f64,
    pub fade_out: f64,
    pub opacity: f32,
    /// Lower numbers are drawn first (e.g., V1 = 0, V2 = 1).
    pub z_order: usize,
}

/// One resolved audio clip (from an audio track or a video shot's own audio).
#[derive(Debug, Clone, PartialEq)]
pub struct AudioSegment {
    pub path: PathBuf,
    pub start: f64,
    pub duration: f64,
    pub trim_in: f64,
    pub volume: f32,
    pub fade_in: f64,
    pub fade_out: f64,
    pub pan: f32,
    pub looped: bool,
}

/// Complete resolved inputs for one multi-track film render pass.
#[derive(Debug, Clone, PartialEq)]
pub struct FilmRenderGraph {
    pub size: (u32, u32),
    pub fps: u32,
    pub duration: f64,
    pub codec: FilmCodec,
    pub quality: FilmQuality,
    /// Target integrated loudness in LUFS (e.g., -14.0), or None to keep the track mix as set.
    pub loudness: Option<f64>,
    pub videos: Vec<VideoSegment>,
    pub audios: Vec<AudioSegment>,
    pub meta: Vec<(String, String)>,
}

/// Build the FFmpeg invocation that composites all video and audio segments into `out`.
pub fn render_command(graph: &FilmRenderGraph, out: &Path) -> Result<Invocation> {
    if graph.duration <= 0.05 {
        bail!("The film has no length yet. Add at least one clip before rendering.");
    }
    if graph.videos.is_empty() && graph.audios.is_empty() {
        bail!("The film has no ready video or audio clips to render.");
    }
    let (w, h) = ((graph.size.0 / 2 * 2).max(2), (graph.size.1 / 2 * 2).max(2));
    let fps = graph.fps.max(1);
    let total_dur = graph.duration.max(0.1);

    // Sort video segments bottom-to-top by z_order, then start time.
    let mut videos = graph.videos.clone();
    videos.sort_by(|a, b| a.z_order.cmp(&b.z_order).then_with(|| a.start.total_cmp(&b.start)));

    let mut inv = Invocation::new(ffmpeg::program("ffmpeg")).arg("-hide_banner").arg("-loglevel").arg("error").arg("-y");

    // Input 0..videos.len(): video/image inputs.
    for v in &videos {
        if v.is_image {
            inv = inv.args(["-loop", "1", "-framerate"]).arg(fps.to_string()).arg("-t").arg(format!("{:.4}", v.duration.max(0.05)));
        }
        inv = inv.arg("-i").arg(&v.path);
    }

    // Input videos.len()..: audio inputs.
    let audio_offset = videos.len();
    for a in &graph.audios {
        if a.looped {
            inv = inv.args(["-stream_loop", "-1"]);
        }
        inv = inv.arg("-i").arg(&a.path);
    }

    let mut filters = Vec::new();
    filters.push(format!("color=c=black:s={w}x{h}:r={fps}:d={total_dur:.4}[base0]"));

    let mut cur_v = String::from("base0");
    for (i, v) in videos.iter().enumerate() {
        let dur = v.duration.max(0.05);
        let start = v.start.max(0.0);
        let end = start + dur;
        let trim_in = v.trim_in.max(0.0);
        let opacity = v.opacity.clamp(0.0, 1.0);
        let fade_in = v.fade_in.clamp(0.0, dur * 0.5);
        let fade_out = v.fade_out.clamp(0.0, dur * 0.5);

        let mut chain = format!(
            "[{i}:v]fps={fps},scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,\
             pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,setsar=1"
        );
        if v.is_image {
            chain.push_str(&format!(",trim=duration={dur:.4},setpts=PTS-STARTPTS"));
        } else {
            chain.push_str(&format!(",trim=start={trim_in:.4}:duration={dur:.4},setpts=PTS-STARTPTS"));
        }
        chain.push_str(",format=rgba");
        if (opacity - 1.0).abs() > 0.005 {
            chain.push_str(&format!(",colorchannelmixer=aa={opacity:.3}"));
        }
        if fade_in > 0.01 {
            chain.push_str(&format!(",fade=t=in:st=0:d={fade_in:.3}:alpha=1"));
        }
        if fade_out > 0.01 {
            let st = (dur - fade_out).max(0.0);
            chain.push_str(&format!(",fade=t=out:st={st:.3}:d={fade_out:.3}:alpha=1"));
        }
        chain.push_str(&format!(",setpts=PTS+{start:.4}/TB[v{i}]"));
        filters.push(chain);

        let next_v = format!("base{}", i + 1);
        filters.push(format!("[{cur_v}][v{i}]overlay=0:0:eof_action=pass:shortest=0:enable='between(t,{start:.4},{end:.4})'[{next_v}]"));
        cur_v = next_v;
    }
    filters.push(format!("[{cur_v}]format=yuv420p[vout]"));

    let has_audio = !graph.audios.is_empty();
    if has_audio {
        let mut labels = Vec::with_capacity(graph.audios.len());
        for (j, a) in graph.audios.iter().enumerate() {
            let idx = audio_offset + j;
            let dur = a.duration.max(0.05);
            let start = a.start.max(0.0);
            let trim_in = a.trim_in.max(0.0);
            let vol = a.volume.clamp(0.0, 2.0);
            let fade_in = a.fade_in.clamp(0.0, dur * 0.5);
            let fade_out = a.fade_out.clamp(0.0, dur * 0.5);
            let delay_ms = (start * 1000.0).round() as u64;

            let mut chain = format!(
                "[{idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,\
                 atrim=start={trim_in:.4}:duration={dur:.4},asetpts=PTS-STARTPTS,volume={vol:.4}"
            );
            if fade_in > 0.01 {
                chain.push_str(&format!(",afade=t=in:st=0:d={fade_in:.3}"));
            }
            if fade_out > 0.01 {
                let st = (dur - fade_out).max(0.0);
                chain.push_str(&format!(",afade=t=out:st={st:.3}:d={fade_out:.3}"));
            }
            if a.pan.abs() > 0.02 {
                let p = a.pan.clamp(-1.0, 1.0);
                let l = (1.0 - p.max(0.0)).clamp(0.0, 1.0);
                let r = (1.0 + p.min(0.0)).clamp(0.0, 1.0);
                chain.push_str(&format!(",pan=stereo|c0={l:.3}*c0|c1={r:.3}*c1"));
            }
            if delay_ms > 0 {
                chain.push_str(&format!(",adelay={delay_ms}|{delay_ms}"));
            }
            let lbl = format!("a{j}");
            chain.push_str(&format!("[{lbl}]"));
            filters.push(chain);
            labels.push(format!("[{lbl}]"));
        }

        let mut mix = if labels.len() == 1 {
            format!("{}atrim=duration={total_dur:.4},asetpts=PTS-STARTPTS", labels[0])
        } else {
            format!(
                "{}amix=inputs={}:duration=longest:dropout_transition=0:normalize=0,atrim=duration={total_dur:.4},asetpts=PTS-STARTPTS",
                labels.concat(),
                labels.len()
            )
        };
        if let Some(lufs) = graph.loudness {
            let lufs = lufs.clamp(-30.0, -5.0);
            mix.push_str(&format!(",loudnorm=I={lufs:.1}:TP=-1.0:LRA=11"));
        }
        mix.push_str("[aout]");
        filters.push(mix);
    }

    inv = inv.arg("-filter_complex").arg(filters.join(";")).args(["-map", "[vout]"]);
    if has_audio {
        inv = inv.args(["-map", "[aout]"]);
    } else {
        inv = inv.arg("-an");
    }

    for (k, v) in &graph.meta {
        inv = inv.arg("-metadata").arg(format!("{k}={v}"));
    }

    inv = inv.arg("-t").arg(format!("{total_dur:.4}"));
    inv = match graph.codec {
        FilmCodec::Mp4H264 => {
            let (preset, crf) = match graph.quality {
                FilmQuality::Draft => ("veryfast", "24"),
                FilmQuality::Balanced => ("medium", "18"),
                FilmQuality::High => ("slow", "14"),
            };
            let inv = inv.args(["-c:v", "libx264", "-preset", preset, "-crf", crf, "-pix_fmt", "yuv420p"]);
            if has_audio { inv.args(["-c:a", "aac", "-b:a", "256k"]) } else { inv }.args(["-movflags", "+faststart"])
        }
        FilmCodec::Mp4H265 => {
            let (preset, crf) = match graph.quality {
                FilmQuality::Draft => ("veryfast", "28"),
                FilmQuality::Balanced => ("medium", "22"),
                FilmQuality::High => ("slow", "18"),
            };
            let inv = inv.args(["-c:v", "libx265", "-preset", preset, "-crf", crf, "-pix_fmt", "yuv420p", "-tag:v", "hvc1"]);
            if has_audio { inv.args(["-c:a", "aac", "-b:a", "256k"]) } else { inv }.args(["-movflags", "+faststart"])
        }
        FilmCodec::WebmVp9 => {
            let crf = match graph.quality {
                FilmQuality::Draft => "32",
                FilmQuality::Balanced => "24",
                FilmQuality::High => "18",
            };
            let inv = inv.args(["-c:v", "libvpx-vp9", "-crf", crf, "-b:v", "0", "-row-mt", "1"]);
            if has_audio { inv.args(["-c:a", "libopus", "-b:a", "192k"]) } else { inv }
        }
    };

    Ok(inv.arg(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_multi_track_filter_graph() {
        let graph = FilmRenderGraph {
            size: (1280, 720),
            fps: 24,
            duration: 8.0,
            codec: FilmCodec::Mp4H264,
            quality: FilmQuality::Balanced,
            loudness: Some(-14.0),
            videos: vec![
                VideoSegment {
                    path: PathBuf::from("shot1.mp4"),
                    is_image: false,
                    start: 0.0,
                    duration: 4.0,
                    trim_in: 0.0,
                    fade_in: 0.4,
                    fade_out: 0.0,
                    opacity: 1.0,
                    z_order: 0,
                },
                VideoSegment {
                    path: PathBuf::from("overlay.png"),
                    is_image: true,
                    start: 1.0,
                    duration: 2.0,
                    trim_in: 0.0,
                    fade_in: 0.2,
                    fade_out: 0.2,
                    opacity: 0.9,
                    z_order: 1,
                },
            ],
            audios: vec![
                AudioSegment {
                    path: PathBuf::from("voice.wav"),
                    start: 0.5,
                    duration: 3.0,
                    trim_in: 0.0,
                    volume: 1.0,
                    fade_in: 0.1,
                    fade_out: 0.1,
                    pan: 0.0,
                    looped: false,
                },
                AudioSegment {
                    path: PathBuf::from("music.wav"),
                    start: 0.0,
                    duration: 8.0,
                    trim_in: 0.0,
                    volume: 0.5,
                    fade_in: 0.5,
                    fade_out: 1.0,
                    pan: 0.0,
                    looped: true,
                },
            ],
            meta: vec![("title".into(), "Test Film".into())],
        };
        let inv = render_command(&graph, Path::new("out.mp4")).unwrap();
        let args: Vec<String> = inv.args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
        let fc_idx = args.iter().position(|a| a == "-filter_complex").unwrap();
        let fc = &args[fc_idx + 1];
        assert!(fc.contains("color=c=black:s=1280x720:r=24:d=8.0000[base0]"));
        assert!(fc.contains("overlay=0:0:eof_action=pass:shortest=0:enable='between(t,1.0000,3.0000)'"));
        assert!(fc.contains("adelay=500|500"));
        assert!(fc.contains("amix=inputs=2"));
        assert!(fc.contains("loudnorm=I=-14.0"));
        assert!(args.iter().any(|a| a == "-stream_loop"));
    }

    #[test]
    fn renders_real_multitrack_film_when_ffmpeg_present() {
        if !ffmpeg::available() {
            eprintln!("skipping film render test: ffmpeg not available");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mk = |args: &[&str], out: &Path| {
            let st = std::process::Command::new(ffmpeg::program("ffmpeg"))
                .args(["-hide_banner", "-loglevel", "error", "-y"])
                .args(args)
                .arg(out)
                .status()
                .unwrap();
            assert!(st.success());
        };
        let s1 = dir.path().join("s1.mp4");
        let s2 = dir.path().join("s2.mp4");
        let bg = dir.path().join("music.wav");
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
            &s1,
        );
        mk(
            &[
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:s=320x180:r=24:d=2",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=660:duration=2:sample_rate=48000",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
            ],
            &s2,
        );
        mk(&["-f", "lavfi", "-i", "sine=frequency=220:duration=4:sample_rate=48000", "-ac", "2"], &bg);

        let graph = FilmRenderGraph {
            size: (320, 180),
            fps: 24,
            duration: 4.0,
            codec: FilmCodec::Mp4H264,
            quality: FilmQuality::Draft,
            loudness: Some(-16.0),
            videos: vec![
                VideoSegment {
                    path: s1.clone(),
                    is_image: false,
                    start: 0.0,
                    duration: 2.0,
                    trim_in: 0.0,
                    fade_in: 0.2,
                    fade_out: 0.0,
                    opacity: 1.0,
                    z_order: 0,
                },
                VideoSegment {
                    path: s2.clone(),
                    is_image: false,
                    start: 2.0,
                    duration: 2.0,
                    trim_in: 0.0,
                    fade_in: 0.2,
                    fade_out: 0.2,
                    opacity: 1.0,
                    z_order: 0,
                },
            ],
            audios: vec![
                AudioSegment {
                    path: s1,
                    start: 0.0,
                    duration: 2.0,
                    trim_in: 0.0,
                    volume: 0.9,
                    fade_in: 0.1,
                    fade_out: 0.1,
                    pan: 0.0,
                    looped: false,
                },
                AudioSegment {
                    path: bg,
                    start: 0.0,
                    duration: 4.0,
                    trim_in: 0.0,
                    volume: 0.4,
                    fade_in: 0.3,
                    fade_out: 0.3,
                    pan: 0.0,
                    looped: false,
                },
            ],
            meta: vec![("title".into(), "Rendered Film".into())],
        };
        let out = dir.path().join("final.mp4");
        let inv = render_command(&graph, &out).unwrap();
        ffmpeg::run_now(&inv).unwrap();
        let p = ffmpeg::probe(&out).unwrap();
        assert_eq!((p.width, p.height, p.has_sound), (320, 180, true));
        assert!((p.seconds - 4.0).abs() < 0.2, "got {} s", p.seconds);
    }
}
