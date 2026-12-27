//! pixal3d.cpp: `trellis-cli` (cut-out, Pixal3D single view) and `post-replay` (the clean-up at
//! any face count). The model step runs `--dump-post` (the raw decode, 60 s on an RX 9070), then
//! `post-replay` makes both the full-detail model and, later, the finished game model from that
//! one dump — no source patches needed (docs/engines-and-packaging.md).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use regex::Regex;

use crate::Progress;
use crate::catalog::Resolved;
use crate::process::Invocation;

/// The gauge camera the single-view path is designed around: 20 degrees, as radians.
pub const DEFAULT_FOV: f64 = 0.349_065_850_398_865_9;
/// post-replay's own default face budget: a full-detail model that still loads quickly.
pub const FULL_FACES: u32 = 300_000;

fn base(r: &Resolved) -> Invocation {
    let mut inv = Invocation::new(&r.trellis_cli);
    if let Some(dir) = r.trellis_cli.parent() {
        inv = inv.cwd(dir);
    }
    inv
}

/// Background removal only (BEN3, docs/images-for-3d.md#cut-out). trellis-cli writes `<output stem>_cutout.png`.
pub fn cutout_command(r: &Resolved, image: &Path, output_stub: &Path) -> Invocation {
    base(r)
        .arg("--models")
        .arg(r.pixal3d_models())
        .args(["--bg-removal", "ben3", "--ben3-model"])
        .arg(crate::ben3::gguf_path(&r.models_dir))
        .args(["--bg-only", "--require-gpu"])
        .arg("--image")
        .arg(image)
        .arg("--output")
        .arg(output_stub)
}

/// Where `cutout_command` puts its picture.
pub fn cutout_output(output_stub: &Path) -> PathBuf {
    let stem = output_stub.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    output_stub.with_file_name(format!("{stem}_cutout.png"))
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelRequest {
    /// A cut-out with a real alpha channel.
    pub cutout: PathBuf,
    pub seed: u64,
    /// Structure guidance (10 keeps thin parts).
    pub gss: f32,
    /// Exact attention: required on Vulkan/RADV, where flash attention gives garbage.
    pub no_fa: bool,
    /// Geometry grid (`--res`, 1024 or more; see `artlab_core::settings::ModelRes`).
    pub res: u32,
    /// The raw decode to write.
    pub dump: PathBuf,
    /// trellis-cli also stages its camera folder beside this path (`<glb>.svviews/`).
    pub glb: PathBuf,
}

/// Pixal3D single view, stopping after the raw decode (`--dump-post`).
pub fn model_command(r: &Resolved, req: &ModelRequest) -> Invocation {
    let mut inv = base(r)
        .arg("--sv-image")
        .arg(&req.cutout)
        .arg("--models")
        .arg(r.pixal3d_models())
        .args(["--pixal3d-weights", "sv", "--res", &req.res.to_string()])
        .arg("--fov")
        .arg(format!("{DEFAULT_FOV}"))
        .arg("--seed")
        .arg(req.seed.to_string())
        .arg("--gss")
        .arg(format!("{}", req.gss))
        .arg("--require-gpu");
    if req.no_fa {
        inv = inv.arg("--no-fa");
    }
    inv.arg("--dump-post").arg(&req.dump).arg(&req.glb).env(SAVE_SHAPE, shape_file(&req.glb).to_string_lossy())
}

/// Pixal3D from several views (four on the turntable, docs/four-views.md): `views` holds the cut-outs and their
/// `transforms.json`; the multi-view flows must sit in the models folder.
pub fn model_command_views(r: &Resolved, views: &Path, req: &ModelRequest) -> Invocation {
    let mut inv = base(r)
        .arg("--views")
        .arg(views)
        .arg("--models")
        .arg(r.pixal3d_models())
        .args(["--pixal3d-weights", "mv", "--res", &req.res.to_string()])
        .arg("--seed")
        .arg(req.seed.to_string())
        .arg("--gss")
        .arg(format!("{}", req.gss))
        .arg("--require-gpu");
    if req.no_fa {
        inv = inv.arg("--no-fa");
    }
    inv.arg("--dump-post").arg(&req.dump).arg(&req.glb).env(SAVE_SHAPE, shape_file(&req.glb).to_string_lossy())
}

const SAVE_SHAPE: &str = "PIXAL3D_SAVE_SHAPE";

/// Where a model build keeps its shape (`model.glb` → `model.shape.bin`; needs artlab's shape-reuse patch,
/// docs/props-and-painting.md#skins).
pub fn shape_file(glb: &Path) -> PathBuf {
    glb.with_extension("shape.bin")
}

/// Paint a saved `shape` again from the pictures in `views` (one frame: the build's front camera), with the
/// single-view flows, stopping after the raw decode. The mesh comes out exactly as the shape's build made it.
pub fn repaint_command(r: &Resolved, views: &Path, shape: &Path, req: &ModelRequest) -> Invocation {
    let mut inv = base(r)
        .arg("--views")
        .arg(views)
        .arg("--models")
        .arg(r.pixal3d_models())
        .args(["--pixal3d-weights", "sv", "--res", &req.res.to_string()])
        .arg("--seed")
        .arg(req.seed.to_string())
        .arg("--gss")
        .arg(format!("{}", req.gss))
        .arg("--require-gpu");
    if req.no_fa {
        inv = inv.arg("--no-fa");
    }
    inv.arg("--dump-post").arg(&req.dump).arg(&req.glb).env("PIXAL3D_LOAD_SHAPE", shape.to_string_lossy())
}

/// The clean-up from a dump at `faces` triangles and an `atlas`² texture.
pub fn replay_command(r: &Resolved, dump: &Path, out: &Path, faces: u32, atlas: u32) -> Invocation {
    let mut inv =
        Invocation::new(&r.post_replay).arg(dump).arg(out).arg("--faces").arg(faces.to_string()).arg("--atlas").arg(atlas.to_string());
    if let Some(dir) = r.post_replay.parent() {
        inv = inv.cwd(dir);
    }
    inv
}

/// post-replay on a dump that is already closed (the watertight clean-up's, docs/watertight.md): no weld, no hole fill, no
/// remesh; only the decimation, the unwrap and the bake.
pub const NO_REMESH: [&str; 3] = ["--no-weld", "--no-fill", "--no-remesh"];

/// The environment variable of artlab's raw-dump patch: trellis-cli writes the raw decode there (docs/watertight.md#measured).
pub const DUMP_RAW: &str = "PIXAL3D_DUMP_RAW";

/// The environment variable of artlab's flow-steps patch (docs/model-and-refine.md#pixal3d).
pub const SHAPE_STEPS: &str = "PIXAL3D_SHAPE_STEPS";

/// Whether the trellis-cli in use was built with the raw-dump patch.
pub fn has_raw_dump(r: &Resolved) -> bool {
    knows(&r.trellis_cli, DUMP_RAW)
}

/// Whether the trellis-cli in use reads step counts.
pub fn has_flow_steps(r: &Resolved) -> bool {
    knows(&r.trellis_cli, SHAPE_STEPS)
}

/// Whether the program names `variable`, i.e. has the patch that reads it. artlab's own always does; a program of the
/// person's may not. The studio asks on every frame, so a file is read once, until it changes.
fn knows(program: &Path, variable: &'static str) -> bool {
    use std::io::Read;
    type Seen = HashMap<(PathBuf, &'static str), (std::time::SystemTime, bool)>;
    static SEEN: OnceLock<Mutex<Seen>> = OnceLock::new();
    let Ok(changed) = std::fs::metadata(program).and_then(|m| m.modified()) else { return false };
    let mut seen = SEEN.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner());
    let entry = seen.entry((program.to_path_buf(), variable)).or_insert((std::time::UNIX_EPOCH, false));
    if entry.0 != changed {
        let needle = variable.as_bytes();
        let found = std::fs::File::open(program).is_ok_and(|mut f| {
            let mut buf = vec![0u8; 64 * 1024];
            let mut carry = 0usize;
            loop {
                let Ok(n) = f.read(&mut buf[carry..]) else { return false };
                if n == 0 {
                    return false;
                }
                let total = carry + n;
                if buf[..total].windows(needle.len()).any(|w| w == needle) {
                    return true;
                }
                let keep = needle.len().saturating_sub(1).min(total);
                buf.copy_within(total - keep..total, 0);
                carry = keep;
            }
        });
        *entry = (changed, found);
    }
    entry.1
}

fn re(cell: &'static OnceLock<Regex>, pat: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pat).unwrap())
}

/// Tracks a trellis-cli model run. Stages are `[n/6]`; within a stage, flows print
/// `[flow] [###...] k/12 Ns ~Ms left`. Weighting is from the spike's timings.
#[derive(Debug, Default)]
pub struct ModelProgress {
    stage: u32,
}

impl ModelProgress {
    // Share of the run each stage starts at (stage 1..=6) and its label.
    const STAGES: [(f32, &'static str); 7] = [
        (0.00, "Starting"),
        (0.02, "Reading the picture"),
        (0.05, "Rough shape"),
        (0.30, "Shape"),
        (0.55, "Shape decode"),
        (0.70, "Paint"),
        (0.90, "Cleaning up"),
    ];

    pub fn feed(&mut self, line: &str) -> Option<Progress> {
        static STAGE: OnceLock<Regex> = OnceLock::new();
        static FLOW: OnceLock<Regex> = OnceLock::new();
        static DONE: OnceLock<Regex> = OnceLock::new();
        if let Some(c) = re(&STAGE, r"^\[(\d)/6\]").captures(line.trim_start()) {
            self.stage = c[1].parse::<u32>().ok()?.min(6);
            let (f, label) = Self::STAGES[self.stage as usize];
            return Some(Progress::new(label, Some(f)));
        }
        if let Some(c) = re(&FLOW, r"\[flow\] \[[#.]*\]\s*(\d+)/(\d+)\s+[\d.]+s\s+(?:~(\d+)s left)?").captures(line) {
            let (k, n): (f32, f32) = (c[1].parse().ok()?, c[2].parse().ok()?);
            let i = self.stage.max(1) as usize;
            let (lo, label) = Self::STAGES[i];
            let hi = Self::STAGES.get(i + 1).map(|s| s.0).unwrap_or(1.0);
            return Some(Progress {
                phase: format!("{label}, step {}/{}", k as u32, n as u32),
                fraction: Some(lo + (hi - lo) * if n > 0.0 { k / n } else { 0.0 }),
                eta_secs: c.get(3).and_then(|m| m.as_str().parse().ok()),
            });
        }
        if re(&DONE, r"^done in [\d.]+s").is_match(line.trim_start()) {
            return Some(Progress::new("Done", Some(1.0)));
        }
        None
    }
}

/// post-replay progress from its `[phase N.Ns]` lines. Decimation dominates (47 of 64 s at 30k faces).
pub fn parse_replay(line: &str) -> Option<Progress> {
    let t = line.trim_start();
    let (label, f) = if t.starts_with("loaded:") {
        ("Loading", 0.02)
    } else if t.starts_with("[weld ") {
        ("Welding", 0.04)
    } else if t.starts_with("[fill ") {
        ("Filling holes", 0.06)
    } else if t.starts_with("[remesh ") {
        ("Remeshing", 0.12)
    } else if t.starts_with("[clean+drop ") {
        ("Simplifying", 0.18)
    } else if t.starts_with("[decimate ") {
        ("Unwrapping", 0.85)
    } else if t.starts_with("[bake ") {
        ("Writing", 0.97)
    } else if t.starts_with("wrote ") {
        ("Done", 1.0)
    } else {
        return None;
    };
    Some(Progress::new(label, Some(f)))
}

/// The grid a model was built at, from trellis-cli's quantize line
/// (`… quantized @res1536 (grid 96, …) = 15012 tokens`). A grid above 1024 steps down by 128 when its
/// tokens would exceed `--max-tokens`, so this can be lower than asked.
pub fn resolution_used(line: &str) -> Option<(u32, u32)> {
    static Q: OnceLock<Regex> = OnceLock::new();
    let c = re(&Q, r"quantized @res(\d+) .*= (\d+) tokens").captures(line)?;
    Some((c[1].parse().ok()?, c[2].parse().ok()?))
}

/// trellis-cli fails with this when Vulkan finds no usable GPU and `--require-gpu` is set.
pub fn is_no_gpu(line: &str) -> bool {
    line.contains("refusing CPU fallback") || line.contains("no GPU backend")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolved() -> Resolved {
        let s = artlab_core::Settings { models_dir: "/m".into(), engines_dir: "/e".into(), ..Default::default() };
        Resolved::new(&s)
    }

    #[test]
    fn a_patched_program_is_known_by_what_it_reads() {
        let dir = tempfile::tempdir().unwrap();
        let program = dir.path().join("trellis-cli");
        let mut r = resolved();
        r.trellis_cli = program.clone();
        assert!(!has_raw_dump(&r), "no program at all");
        std::fs::write(&program, b"\x7fELF..PIXAL3D_DUMP_RAW\0..").unwrap();
        assert!(has_raw_dump(&r) && !has_flow_steps(&r));
        // Built again with the other patch: noticed without a restart.
        std::fs::write(&program, b"\x7fELF..PIXAL3D_DUMP_RAW\0PIXAL3D_SHAPE_STEPS\0").unwrap();
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
        std::fs::File::options().write(true).open(&program).unwrap().set_modified(later).unwrap();
        assert!(has_raw_dump(&r) && has_flow_steps(&r));
    }

    #[test]
    fn commands() {
        let r = resolved();
        let c = cutout_command(&r, Path::new("/a/pic.png"), Path::new("/a/tmp/cut.glb")).display();
        assert_eq!(
            c,
            "/e/pixal3d-d1b4926-p6/trellis-cli --models /m/pixal3d-sv --bg-removal ben3 --ben3-model /m/ben3/ben3.gguf --bg-only --require-gpu --image /a/pic.png --output /a/tmp/cut.glb"
        );
        assert_eq!(cutout_output(Path::new("/a/tmp/cut.glb")), PathBuf::from("/a/tmp/cut_cutout.png"));

        let req = ModelRequest {
            cutout: "/a/c.png".into(),
            seed: 7,
            gss: 10.0,
            no_fa: true,
            res: 1536,
            dump: "/a/m/model.post.bin".into(),
            glb: "/a/m/model.glb".into(),
        };
        // Every build keeps its shape for Skins; a repaint loads one.
        let inv = model_command(&r, &req);
        assert!(inv.env.iter().any(|(k, v)| k == "PIXAL3D_SAVE_SHAPE" && v == "/a/m/model.shape.bin"));
        let rp = repaint_command(&r, Path::new("/a/s/views"), Path::new("/a/m/model.shape.bin"), &req);
        assert!(rp.env.iter().any(|(k, v)| k == "PIXAL3D_LOAD_SHAPE" && v == "/a/m/model.shape.bin"));
        assert!(rp.display().contains("--views /a/s/views --models /m/pixal3d-sv --pixal3d-weights sv --res 1536"));
        let m = model_command(&r, &req).display();
        assert!(m.contains("--sv-image /a/c.png --models /m/pixal3d-sv --pixal3d-weights sv --res 1536"));
        assert!(m.ends_with("--seed 7 --gss 10 --require-gpu --no-fa --dump-post /a/m/model.post.bin /a/m/model.glb"));

        let p = replay_command(&r, Path::new("/d.bin"), Path::new("/o.glb"), 30000, 2048).display();
        assert_eq!(p, "/e/pixal3d-d1b4926-p6/post-replay /d.bin /o.glb --faces 30000 --atlas 2048");
    }

    #[test]
    fn model_progress_from_real_lines() {
        let mut p = ModelProgress::default();
        assert_eq!(p.feed("[2/6] SS proj conditioning + flow").unwrap().phase, "Rough shape");
        let f = p.feed("      [flow] [######..............]  6/12   10.2s  ~10s left   ").unwrap();
        assert!((f.fraction.unwrap() - (0.05 + 0.25 * 0.5)).abs() < 1e-6);
        assert_eq!(f.eta_secs, Some(10.0));
        assert!(p.feed("      [flow] 12 steps, 22 forwards, 18.5s").is_none());
        assert_eq!(p.feed("[6/6] cleaned dump -> /x.post.bin").unwrap().fraction, Some(0.9));
        assert_eq!(p.feed("done in 59.7s -> /x.post.bin").unwrap().fraction, Some(1.0));
    }

    #[test]
    fn resolution_from_the_quantize_line() {
        let line = "      upsampled coords @res512=81234 -> quantized @res1408 (grid 88, Pixal3D round/grid-1 formula) = 48012 tokens";
        assert_eq!(resolution_used(line), Some((1408, 48012)));
        assert_eq!(resolution_used("      res1536 (grid 96) -> 51000 tokens >= 49152, backing off -128"), None);
    }

    #[test]
    fn replay_progress() {
        assert_eq!(parse_replay("  [decimate 46.8s]").unwrap().phase, "Unwrapping");
        assert_eq!(parse_replay("wrote /x.glb (atlas 2048)").unwrap().fraction, Some(1.0));
        assert!(parse_replay("  [audit] weld F=1").is_none());
    }
}
