//! A new move from a sentence (docs/rig-and-moves.md#new-moves-from-a-sentence): kimodo.cpp makes it on Kimodo's SOMA skeleton, and it is
//! packed like the presets into the Library (`moves/<id>/`), so the Moves step plays it on any rig.

use anyhow::{Context, Result, ensure};
use artlab_core::Library;
use artlab_core::moves::{MoveEngine, OwnMove, own_label};
use artlab_core::provenance::{FileRef, Record};
use artlab_engines::Progress;
use artlab_engines::catalog::{KIMODO, KIMODO_SOMA, Resolved};
use artlab_engines::kimodo;
use artlab_engines::process::Control;
use tokio_util::sync::CancellationToken;

use super::{On, cpu, engine, ready, weights_ready};

/// What to make.
#[derive(Debug, Clone)]
pub struct MoveJob {
    pub prompt: String,
    /// Kimodo 2 to 5 seconds, UniMate 2 to 6.
    pub seconds: f32,
    pub seed: u64,
    /// None: from the prompt (cycles such as walks stay in place and loop).
    pub in_place: Option<bool>,
    pub loop_: Option<bool>,
    pub label: Option<String>,
    /// Kimodo (humanoids, retargeted) or UniMate (made on each rig, docs/rig-and-moves.md#any-shape).
    pub engine: MoveEngine,
    /// UniMate's prompt strength (its CFG scale); None: 3. Kimodo ignores it.
    pub cfg: Option<f32>,
}

/// Whether a prompt reads like a cycle (a walk, a run, idling): those loop and stay in place.
pub fn looks_cyclic(prompt: &str) -> bool {
    let p = prompt.to_lowercase();
    [
        "walk", "run", "jog", "sprint", "idle", "sneak", "strafe", "march", "breath", "loop", "cycle", "swim", "fly", "flap", "slither",
        "trot", "gallop", "hop", "crawl",
    ]
    .iter()
    .any(|w| p.contains(w))
}

pub async fn run(r: &Resolved, lib: &Library, job: &MoveJob, on: On<'_>, cancel: &CancellationToken) -> Result<OwnMove> {
    if job.engine == MoveEngine::Unimate {
        return unimate(r, lib, job, on);
    }
    ready(&r.kimodo, KIMODO.label)?;
    weights_ready(&KIMODO_SOMA, &r.models_dir)?;
    let prompt = job.prompt.trim();
    ensure!(!prompt.is_empty(), "Describe the move, for example \"a person does a cartwheel\".");
    ensure!(prompt.len() <= 4096, "Keep the description under 4,096 characters.");
    let frames = ((job.seconds * kimodo::FPS).round() as u32).clamp(kimodo::MIN_FRAMES, kimodo::MAX_FRAMES);
    let label = job.label.clone().filter(|l| !l.trim().is_empty()).unwrap_or_else(|| own_label(prompt));
    let root = lib.root();
    let id = OwnMove::new_id(root, &label);
    let dir = OwnMove::dir(root, &id);
    let work = dir.join("work");
    std::fs::create_dir_all(&work)?;
    let _work_guard = super::WorkDirGuard(work.clone());
    let prompt_file = work.join("prompt.txt");
    std::fs::write(&prompt_file, prompt)?;
    let req = kimodo::MoveRequest { prompt_file, frames, steps: kimodo::STEPS, seed: job.seed, out_dir: work.join("out") };
    let started = std::time::Instant::now();
    on(Progress::new("Reading the sentence and making the move", None));
    let result = engine(&kimodo::generate_command(r, &req), &dir.join("log.txt"), cancel, "kimodo.cpp", |_| Control::Continue).await;
    if let Err(e) = result {
        std::fs::remove_dir_all(&dir).ok();
        return Err(e);
    }
    on(Progress::new("Packing the move", Some(0.95)));
    let (root_file, rot_file) = kimodo::outputs(&req.out_dir);
    let roots = kimodo::read_f32(&root_file).with_context(|| format!("reading {}", root_file.display()))?;
    let rots = kimodo::read_f32(&rot_file).with_context(|| format!("reading {}", rot_file.display()))?;
    let clip = cpu(|| -> Result<_> {
        let idle = artlab_geo::motion::Clip::from_npz(artlab_core::moves::clip_bytes("idle").context("the idle clip is missing")?)?;
        artlab_geo::motion::Clip::from_kimodo30(&roots, &rots, kimodo::FPS, &idle.tpose())
    })?;
    let clip_path = OwnMove::clip_path(root, &id);
    std::fs::write(&clip_path, clip.to_npz()?)?;
    std::fs::remove_dir_all(&work).ok();
    let cyclic = looks_cyclic(prompt);
    let m = OwnMove {
        id,
        label,
        prompt: prompt.to_string(),
        seconds: clip.frames() as f32 / kimodo::FPS,
        seed: job.seed,
        steps: kimodo::STEPS,
        in_place: job.in_place.unwrap_or(cyclic),
        loop_: job.loop_.unwrap_or(cyclic),
        created: chrono::Local::now(),
        engine: MoveEngine::Kimodo,
        cfg: None,
    };
    std::fs::write(dir.join("move.json"), serde_json::to_string_pretty(&m)?)?;
    let mut rec = Record::new(
        "move",
        "kimodo.cpp kmd-generate (Kimodo SOMA-RP v1.1)",
        FileRef::of(&clip_path)?,
        &["kimodo-soma-rp", "llama-3-kimodo", "kimodo.cpp"],
        serde_json::to_value(&m)?,
    );
    rec.engine_version = Some(KIMODO.commit.into());
    rec.models = KIMODO_SOMA
        .files
        .iter()
        .map(|f| artlab_core::provenance::ModelFile { role: f.name.into(), file: f.name.into(), sha256: Some(f.sha256.into()) })
        .collect();
    rec.seconds = Some(started.elapsed().as_secs_f64());
    rec.write()?;
    on(Progress::new("Done", Some(1.0)));
    Ok(m)
}

/// A UniMate move (docs/rig-and-moves.md#any-shape): only the sentence, seed and play rules go into the Library; each character's
/// Moves step makes it on its own rig (seconds) and keeps it beside the rig version. UniMate makes 2 s in one go;
/// longer moves (to 6 s) chain clips (docs/rig-and-moves.md#any-shape).
fn unimate(r: &Resolved, lib: &Library, job: &MoveJob, on: On<'_>) -> Result<OwnMove> {
    super::unimate_move::check_ready(r)?;
    let prompt = job.prompt.trim();
    ensure!(!prompt.is_empty(), "Describe the move, for example \"An object waves its right hand.\"");
    ensure!(prompt.len() <= 2048, "Keep the description under 2,048 characters.");
    let label = job.label.clone().filter(|l| !l.trim().is_empty()).unwrap_or_else(|| own_label(prompt));
    let root = lib.root();
    let id = OwnMove::new_id(root, &label);
    let dir = OwnMove::dir(root, &id);
    std::fs::create_dir_all(&dir)?;
    let cyclic = looks_cyclic(prompt);
    let m = OwnMove {
        id,
        label,
        prompt: prompt.to_string(),
        seconds: super::unimate_move::frames_for(job.seconds) as f32 / super::unimate_move::FPS,
        seed: job.seed,
        steps: 0,
        in_place: job.in_place.unwrap_or(cyclic),
        loop_: job.loop_.unwrap_or(cyclic),
        created: chrono::Local::now(),
        engine: MoveEngine::Unimate,
        cfg: job.cfg.map(|c| c.clamp(1.0, 10.0)),
    };
    let file = dir.join("move.json");
    std::fs::write(&file, serde_json::to_string_pretty(&m)?)?;
    let mut rec = Record::new(
        "move",
        "unimate.cpp (UniMate v3): the sentence, made on each character's rig when it plays",
        FileRef::of(&file)?,
        &["unimate", "flan-t5-base", "unimate.cpp"],
        serde_json::to_value(&m)?,
    );
    rec.engine_version = Some(artlab_engines::catalog::UNIMATE_ENGINE.dir.into());
    rec.write()?;
    on(Progress::new("Done", Some(1.0)));
    Ok(m)
}

#[cfg(test)]
mod tests {
    #[test]
    fn cycles_from_the_sentence() {
        assert!(super::looks_cyclic("A person walks forward slowly"));
        assert!(!super::looks_cyclic("a person does a cartwheel"));
    }
}
