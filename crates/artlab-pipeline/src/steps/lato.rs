//! LATO.2 in Game-ready (docs/game-ready.md#triangles-with-lato2): the closed-up model → LATO.2's triangles at a vertex target, calibrated
//! the way AutoRemesher's quads are; and how big a mesh LATO.2 can make of a model at all. Whatever it is asked, LATO.2 stops
//! at about 6,000–7,000 vertices on most models (docs/game-ready.md#triangles-with-lato2), so that ceiling is estimated per model, shown in
//! Game-ready, and replaced by the real count once a run hits it.
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, ensure};
use artlab_core::gameready::LATO2_MAX_VERTICES;
use artlab_engines::Progress;
use artlab_engines::catalog::{LATO2, LATO2_ENGINE, Resolved};
use artlab_engines::lato2;
use artlab_engines::process::Control;
use artlab_geo::lato::{self, Prepared};
use artlab_geo::mesh::PolyMesh;
use tokio_util::sync::CancellationToken;

use super::{On, check, engine, ready};

/// The engine, the weights and their GGUFs.
pub fn ready_check(r: &Resolved) -> Result<()> {
    ready(&r.lato2, LATO2_ENGINE.label)?;
    let mut missing: Vec<String> = LATO2.missing(&r.models_dir).into_iter().map(String::from).collect();
    missing.extend(lato2::missing_gguf(&r.models_dir).into_iter().map(String::from));
    ensure!(missing.is_empty(), "{} is not ready (missing {}). Open Setup to install it.", LATO2.label, missing.join(", "));
    Ok(())
}

/// One Game-ready run's input for LATO.2, written once for all levels: the closed-up model's scaffold and
/// conditioning picture.
pub struct Job {
    pub prepared: Prepared,
    pub request: PathBuf,
}

/// From the closed-up model (inner shells gone: Pixal3D's double walls gave holes, docs/game-ready.md#triangles-with-lato2).
pub fn prepare(water: &PolyMesh, work: &Path) -> Result<Job> {
    let prepared = lato::prepare(&water.positions, &water.triangles()).ok_or_else(|| anyhow!("the closed-up model is empty"))?;
    let img = lato::condition_render(&prepared);
    img.save(work.join("lato-condition.png"))?;
    let request = work.join("lato-request.bin");
    lato::write_request(&request, &prepared, &img)?;
    Ok(Job { prepared, request })
}

/// What one level got.
pub struct Made {
    /// LATO.2's mesh in the model's frame, faces wound consistently, not repaired yet.
    pub mesh: PolyMesh,
    /// (vertices asked, vertices made) per run.
    pub attempts: Vec<(u32, u32)>,
    /// LATO.2 made far fewer vertices than asked: it reached its ceiling on this model.
    pub ceiling: bool,
}

/// A count this far under the ask means LATO.2 reached its ceiling, not that it missed (docs/game-ready.md#triangles-with-lato2).
const SHORT: f32 = 0.85;
/// LATO.2 lands a little above the ask (docs/game-ready.md#triangles-with-lato2); the first ask is scaled by this until a run on this model
/// says better.
const FIRST_RATIO: f32 = 1.08;
/// Asks stay this far under the engine's limit: a run that lands above 10,000 vertices fails.
const ASK_CAP: u32 = 9_200;
const SEED: u64 = 42;

fn ask_for(wanted: u32, ratio: f32) -> u32 {
    ((wanted as f32 / ratio).round() as u32).clamp(lato2::MIN_VERTICES, ASK_CAP)
}

/// LATO.2 at `wanted` vertices: `ratio` (vertices made per vertex asked, from earlier runs on this model) sets the
/// ask; up to `retries` more runs while the count is off by more than `tolerance`, none once the ceiling is reached.
/// The closest run is kept.
#[allow(clippy::too_many_arguments)]
pub async fn remesh(
    r: &Resolved,
    job: &Job,
    work: &Path,
    tag: usize,
    wanted: u32,
    retries: u32,
    tolerance: f32,
    ratio: &mut Option<f32>,
    log: &Path,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<Made> {
    let mut asked = ask_for(wanted, ratio.unwrap_or(FIRST_RATIO));
    let mut best: Option<(PolyMesh, u32)> = None;
    let mut attempts = vec![];
    let mut ceiling = false;
    for k in 0..=retries {
        check(cancel)?;
        let out = work.join(format!("lato-{tag}-{k}.bin"));
        let (mesh, made) = match run_once(r, job, &out, asked, log, &mut *on, cancel).await {
            Err(e) if format!("{e:#}").contains("exceed the topology model's limit") && asked > lato2::MIN_VERTICES * 2 => {
                // Landed above 10,000: ask for less and don't count it.
                asked = (asked as f32 * 0.85) as u32;
                run_once(r, job, &out, asked, log, &mut *on, cancel).await?
            }
            other => other?,
        };
        attempts.push((asked, made));
        ceiling = (made as f32) < SHORT * asked as f32;
        if best.as_ref().is_none_or(|(_, b)| made.abs_diff(wanted) < b.abs_diff(wanted)) {
            best = Some((mesh, made));
        }
        if ceiling {
            break;
        }
        *ratio = Some(made as f32 / asked as f32);
        if (made as f32 - wanted as f32).abs() <= tolerance * wanted as f32 {
            break;
        }
        let next = ask_for(wanted, made as f32 / asked as f32);
        if next == asked {
            break;
        }
        asked = next;
    }
    let (mesh, _) = best.expect("at least one run");
    Ok(Made { mesh, attempts, ceiling })
}

async fn run_once(
    r: &Resolved,
    job: &Job,
    out: &Path,
    vertices: u32,
    log: &Path,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<(PolyMesh, u32)> {
    std::fs::remove_file(out).ok();
    let req = lato2::GenerateRequest { input: job.request.clone(), out: out.into(), vertices, seed: SEED };
    engine(&lato2::generate_command(r, &req), log, cancel, "LATO.2", |line| {
        if let Some((phase, f)) = lato2::progress(line) {
            on(Progress::new(phase, Some(f)));
        }
        Control::Continue
    })
    .await?;
    ensure!(out.is_file(), "LATO.2 finished without writing {}", out.display());
    let g = lato::read_result(out)?;
    let made = g.cells.len() as u32;
    let (pos, faces) = lato::to_mesh(&job.prepared, &g);
    Ok((PolyMesh::from_triangles(pos, &faces), made))
}

// ------------------------------------------------------------------------------------------------ the ceiling

/// How big a mesh LATO.2 can make of one model, kept beside it (`<model>.lato-reach.json`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Reach {
    /// Active 64³ voxels of the closed-up model (V-Flow's scaffold), once a run has seen it. For the record: the
    /// ceiling doesn't follow it (docs/game-ready.md#triangles-with-lato2).
    #[serde(default)]
    pub voxels: Option<usize>,
    /// The most vertices LATO.2 makes on it: estimated until a run hits the ceiling.
    pub vertices: u32,
    /// `vertices` was seen in a run that hit the ceiling, not estimated.
    pub measured: bool,
}

impl Reach {
    /// About two triangles per vertex.
    pub fn triangles(&self) -> u32 {
        self.vertices * 2
    }

    /// Hit by LATO.2's own limit (10,000 vertices), not its typical ceiling.
    pub fn at_model_limit(&self) -> bool {
        self.vertices >= LATO2_MAX_VERTICES
    }

    pub fn path(model_glb: &Path) -> PathBuf {
        model_glb.with_extension("lato-reach.json")
    }

    /// The saved reach of a model, if worked out before.
    pub fn beside(model_glb: &Path) -> Option<Self> {
        serde_json::from_str(&std::fs::read_to_string(Self::path(model_glb)).ok()?).ok()
    }

    fn save(&self, model_glb: &Path) {
        if let Ok(text) = serde_json::to_string_pretty(self) {
            std::fs::write(Self::path(model_glb), text).ok();
        }
    }
}

/// LATO.2's ceiling on a model no run has measured yet. Asked for 10,000, ten test models stopped between 6,100 and
/// 8,800 vertices, most of them at 6,100–7,000, with no link to the scaffold (3k to 31k voxels; docs/game-ready.md#triangles-with-lato2).
pub const TYPICAL_CEILING: u32 = 6_500;

/// The model's reach: what runs on it measured, else the typical ceiling.
pub fn reach(model_glb: &Path) -> Result<Reach> {
    Ok(Reach::beside(model_glb).unwrap_or(Reach { voxels: None, vertices: TYPICAL_CEILING, measured: false }))
}

/// After a run on `model_glb`: a run that hit the ceiling measured it; any other run shows the ceiling is
/// at least what it made.
pub fn record(model_glb: &Path, voxels: usize, made: u32, ceiling: bool) {
    let mut r = Reach::beside(model_glb).unwrap_or(Reach { voxels: None, vertices: TYPICAL_CEILING, measured: false });
    r.voxels = Some(voxels);
    if ceiling {
        r.vertices = if r.measured { r.vertices.max(made) } else { made };
        r.measured = true;
    } else if made > r.vertices {
        r.vertices = made;
    }
    r.save(model_glb);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asks_and_estimates() {
        assert_eq!(ask_for(5_000, 1.08), 4_630);
        assert_eq!(ask_for(10_000, 1.08), ASK_CAP);
        assert_eq!(ask_for(50, 1.0), lato2::MIN_VERTICES);
        let r = Reach { voxels: Some(7_882), vertices: 6_501, measured: true };
        assert_eq!(reach(Path::new("/nowhere/model.glb")).unwrap().vertices, TYPICAL_CEILING);
        assert_eq!(r.triangles(), 13_002);
        assert!(!r.at_model_limit());
    }

    #[test]
    fn record_keeps_the_measured_ceiling() {
        let dir = std::env::temp_dir().join(format!("artlab-reach-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let glb = dir.join("model.glb");
        record(&glb, 8_000, 4_000, false);
        let r = Reach::beside(&glb).unwrap();
        assert_eq!((r.vertices, r.measured), (TYPICAL_CEILING, false));
        record(&glb, 8_000, 6_000, true);
        assert_eq!(Reach::beside(&glb).unwrap(), Reach { voxels: Some(8_000), vertices: 6_000, measured: true });
        record(&glb, 8_000, 5_500, true);
        assert_eq!(Reach::beside(&glb).unwrap().vertices, 6_000);
        std::fs::remove_dir_all(&dir).ok();
    }
}
