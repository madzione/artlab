//! A UniMate move on one rig (docs/rig-and-moves.md#any-shape): the rig's skeleton is labelled and put in UniMate's canonical frame,
//! unimate.cpp makes the move on it, and the frames are decoded onto the rig. The engine's output is kept beside the
//! rig version (`rig-N/moves/<id>-s<seed>.f32`), so playing the move again on the same rig is instant; a new rig
//! version makes it again.

use std::path::Path;

use anyhow::{Context, Result};
use artlab_core::moves::OwnMove;
use artlab_engines::Progress;
use artlab_engines::catalog::{Resolved, UNIMATE, UNIMATE_ENGINE};
use artlab_engines::process::Control;
use artlab_engines::t5_tokenizer::T5Tokenizer;
use artlab_engines::unimate::{self as um, Request, Solver};
use artlab_geo::retarget::{Pose, Skeleton};
use artlab_geo::unimate::body::BodyType;
use tokio_util::sync::CancellationToken;

use super::{On, cpu, engine, ready, weights_ready};

/// UniMate makes 60 frames (2 s at 30 fps) in one go.
pub const FRAMES: usize = 60;
pub const FPS: f32 = 30.0;
/// Frames each further clip shares with the one before (upstream's `expand_overlap` default).
pub const OVERLAP: usize = 10;
/// Frames over which a seam's jump is faded out (`artlab_geo::unimate::smooth_seams`).
pub const SEAM_SPAN: usize = 6;
/// Bumped when the way chains are put together changes, so cached moves are made again.
pub const CHAIN_VERSION: u32 = 1;
/// A UniMate move's length: one clip (2 s) up to three (5.3 s, cut to 6 s at most).
pub const MIN_SECONDS: f32 = 2.0;
pub const MAX_SECONDS: f32 = 6.0;
/// Upstream's default guidance (a move's own prompt strength, `OwnMove::cfg`, replaces it).
pub const CFG: f32 = 3.0;

/// What was used to make a move on a rig, kept beside its frames.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MadeOnRig {
    pub id: String,
    pub prompt: String,
    pub seed: u64,
    pub cfg: f32,
    pub engine: String,
    pub labels: Vec<String>,
    /// Where the labels came from (`unity` / `geometry`) and the facing pair's part, if one was found.
    pub label_source: String,
    pub facing: Option<String>,
    /// The body type the labels were made for (docs/rig-and-moves.md#any-shape); frames cached before it existed read as Auto.
    #[serde(default)]
    pub body: BodyType,
    pub seconds: f32,
    /// How a chained move was put together (1: seams smoothed); 0 for moves made before chaining existed.
    #[serde(default)]
    pub chain: u32,
}

/// Whether UniMate can run: the engine and the converted weights.
pub fn check_ready(r: &Resolved) -> Result<()> {
    ready(&r.unimate, UNIMATE_ENGINE.label)?;
    weights_ready(&UNIMATE, &r.models_dir)?;
    let missing = um::missing_gguf(&r.models_dir, &UNIMATE);
    anyhow::ensure!(missing.is_empty(), "UniMate's weights aren't converted yet ({}); install them again from Setup", missing.join(", "));
    Ok(())
}

/// The frames of `m` on the rig (skeleton `sk` from the rig version in `rig_dir`, labelled for `body` with the person's `own` labels over it), made now or taken from the rig
/// version's cache. Returns the poses (the rig's world rotations and root path) and what made them.
#[allow(clippy::too_many_arguments)]
pub async fn poses(
    r: &Resolved,
    rig_dir: &Path,
    sk: &Skeleton,
    m: &OwnMove,
    body: BodyType,
    own: &artlab_geo::unimate::OwnLabels,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<(Vec<Pose>, MadeOnRig)> {
    let models = r.models_dir.clone();
    let (cond, ann) = cpu(|| -> Result<_> {
        let ann = artlab_geo::unimate::annotate(&sk.names, &sk.parents, &sk.heads, body, own);
        let face = ann.face.as_ref().map(|f| f.joints);
        let body_axis = ann.face.as_ref().is_some_and(|f| f.body_axis);
        let c = artlab_geo::unimate::condition(&sk.heads, &sk.parents, &ann.labels, face, body_axis)?;
        Ok((c, ann))
    })?;
    let stats = um::stats(&artlab_engines::torch_pt::read_npy(&um::V3.run_dir(&models).join("dataset_stats.npy"))?, "general")?;
    let j = cond.canonical.order.len();
    let cache = m.rig_cache(rig_dir);
    let info_path = cache.with_extension("json");
    let total = frames_for(m.seconds);
    let made = MadeOnRig {
        id: m.id.clone(),
        prompt: m.prompt.clone(),
        seed: m.seed,
        cfg: m.cfg.unwrap_or(CFG),
        engine: UNIMATE_ENGINE.dir.to_string(),
        labels: cond.labels.clone(),
        label_source: ann.source.to_string(),
        facing: ann.face.as_ref().map(|f| f.source.clone()),
        body: ann.body,
        seconds: total as f32 / FPS,
        chain: CHAIN_VERSION,
    };
    let cached = std::fs::read_to_string(&info_path).ok().and_then(|s| serde_json::from_str::<MadeOnRig>(&s).ok());
    if cached.as_ref() != Some(&made) || !cache.is_file() {
        check_ready(r)?;
        let tok = T5Tokenizer::open(&UNIMATE.path(&models).join("flan-t5-base/tokenizer.json"))?;
        let base = Request {
            frames: FRAMES,
            cfg: m.cfg.unwrap_or(CFG),
            solver: Solver::default(),
            parents: cond.canonical.parents.clone(),
            rest: cond.canonical.positions.iter().map(|p| [p.x, p.y, p.z]).collect(),
            depths: cond.depths.clone(),
            relations: cond.relations.clone(),
            distances: cond.distances.clone(),
            spectral: cond.spectral.clone(),
            prompt: tok.encode(&m.prompt),
            labels: cond.labels.iter().map(|l| tok.encode(l)).collect(),
            noise: um::noise(m.seed, FRAMES * j * 12),
            known: vec![],
        };
        let work = cache.with_extension("work");
        std::fs::create_dir_all(&work)?;
        let _work_guard = super::WorkDirGuard(work.clone());
        // Motion expansion (docs/rig-and-moves.md#any-shape): each further 2 s clip starts from the last OVERLAP frames of the one
        // before, seeded facing +Z and turned back into the chain's frame afterwards (upstream's
        // `expand_motion_chain`); the chain keeps each seam once.
        let parts = segments_for(total);
        let parents = cond.canonical.parents.clone();
        let mut chain: Vec<f32> = Vec::with_capacity(total * j * 12);
        let mut prev: Vec<f32> = vec![];
        for i in 0..parts {
            let mut req = base.clone();
            let mut turn = None;
            if i > 0 {
                req.noise = um::noise(m.seed.wrapping_add(i as u64 * 0x9E37_79B9), FRAMES * j * 12);
                let tail_n = prev[(FRAMES - OVERLAP) * j * 12..].to_vec();
                let mut tail = tail_n.clone();
                stats.denormalize(&mut tail, j);
                let q = artlab_geo::unimate::facing_at(&tail, j, 0);
                artlab_geo::unimate::turn_facing(&mut tail, &parents, q);
                req.known = stats.renormalize(&tail, &tail_n, j);
                turn = Some(q);
            }
            let input = work.join(format!("cond-{}.bin", i + 1));
            let out = work.join(format!("features-{}.f32", i + 1));
            um::write_request(&input, &req, &stats)?;
            let cmd = um::generate_command(&r.unimate, &models, &um::V3, &input, &out);
            let log = if i == 0 { cache.with_extension("log.txt") } else { cache.with_extension(format!("log-{}.txt", i + 1)) };
            let (from, span) = (i as f32 / parts as f32, 1.0 / parts as f32);
            engine(&cmd, &log, cancel, "unimate.cpp", |line| {
                if let Some((phase, f)) = um::progress(line) {
                    let phase = if parts > 1 { format!("{phase} (part {} of {parts})", i + 1) } else { phase };
                    on(Progress::new(phase, Some(from + f * span)));
                }
                Control::Continue
            })
            .await?;
            let mut seg = um::read_raw(&out, j)?;
            anyhow::ensure!(seg.len() == FRAMES * j * 12, "unimate.cpp wrote {} values, not {}", seg.len(), FRAMES * j * 12);
            if let Some(q) = turn {
                let mut raw = seg.clone();
                stats.denormalize(&mut raw, j);
                artlab_geo::unimate::turn_facing(&mut raw, &parents, q.inverse());
                seg = stats.renormalize(&raw, &seg, j);
                chain.extend_from_slice(&seg[OVERLAP * j * 12..]);
            } else {
                chain.extend_from_slice(&seg);
            }
            prev = seg;
        }
        chain.truncate(total * j * 12);
        if parts > 1 {
            // Seams smoothed (an addition to upstream: later seams popped a few centimetres, docs/rig-and-moves.md#any-shape).
            let seams: Vec<usize> = (1..parts).map(|i| FRAMES + (i - 1) * (FRAMES - OVERLAP)).filter(|&s| s < total).collect();
            let mut raw = chain.clone();
            stats.denormalize(&mut raw, j);
            artlab_geo::unimate::smooth_seams(&mut raw, j, &seams, SEAM_SPAN);
            chain = stats.renormalize(&raw, &chain, j);
        }
        let bytes: Vec<u8> = chain.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&cache, bytes).with_context(|| format!("keeping {}", cache.display()))?;
        std::fs::write(&info_path, serde_json::to_string_pretty(&made)?)?;
        std::fs::remove_dir_all(&work).ok();
    }
    let features = um::read_features(&cache, j, &stats)?;
    let poses = cpu(|| artlab_geo::unimate::decode(&features, &cond.canonical));
    anyhow::ensure!(poses.len() == total, "{}: {} frames instead of {total}", cache.display(), poses.len());
    Ok((poses, made))
}

/// Frames of a UniMate move of `seconds` (2 to 6 s; one clip is 2 s).
pub fn frames_for(seconds: f32) -> usize {
    ((seconds.clamp(MIN_SECONDS, MAX_SECONDS) * FPS).round() as usize).max(FRAMES)
}

/// Clips needed for `frames`: the first gives FRAMES, each further one FRAMES − OVERLAP.
pub fn segments_for(frames: usize) -> usize {
    1 + frames.saturating_sub(FRAMES).div_ceil(FRAMES - OVERLAP)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clips_for_a_length() {
        assert_eq!((frames_for(2.0), segments_for(frames_for(2.0))), (60, 1));
        assert_eq!((frames_for(1.0), segments_for(frames_for(1.0))), (60, 1), "never shorter than one clip");
        assert_eq!((frames_for(3.6), segments_for(frames_for(3.6))), (108, 2));
        assert_eq!((frames_for(4.0), segments_for(frames_for(4.0))), (120, 3));
        assert_eq!((frames_for(9.0), segments_for(frames_for(9.0))), (180, 4), "at most 6 s");
    }
}
