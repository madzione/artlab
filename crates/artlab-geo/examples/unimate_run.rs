//! One UniMate move by hand (docs/rig-and-moves.md#any-shape): a rigged GLB and a sentence → the condition → `unimate-cli` →
//! denormalised features (`features.f32` [frames][joints][12]), the animated GLB and the condition in OUT_DIR.
//!
//!     cargo run --release -p artlab-geo --example unimate_run -- ENGINE MODELS_DIR RIGGED.glb OUT_DIR "An object walks." \
//!         [--seed N] [--cfg 3] [--euler N | --heun N] [--cpu] [--face A,B [--body-axis]] [--labels MAP.json] [--body fish]
use anyhow::{Context, Result, ensure};
use artlab_engines::t5_tokenizer::T5Tokenizer;
use artlab_engines::torch_pt::read_npy;
use artlab_engines::unimate::{self as um, Request, Solver};
use artlab_geo::unimate::{annotate, condition, skin_skeleton};
use std::path::Path;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(
        a.len() >= 6,
        "usage: unimate_run ENGINE MODELS_DIR RIGGED.glb OUT_DIR SENTENCE [--seed N] [--cfg S] [--euler N|--heun N] [--cpu]"
    );
    let (engine, models, glb, out, sentence) = (Path::new(&a[1]), Path::new(&a[2]), Path::new(&a[3]), Path::new(&a[4]), &a[5]);
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let seed: u64 = opt("--seed").map(|s| s.parse()).transpose()?.unwrap_or(1);
    let cfg: f32 = opt("--cfg").map(|s| s.parse()).transpose()?.unwrap_or(3.0);
    let solver = match (opt("--euler"), opt("--heun")) {
        (Some(n), _) => Solver::Euler { steps: n.parse()? },
        (_, Some(n)) => Solver::Heun { steps: n.parse()? },
        _ => Solver::default(),
    };
    std::fs::create_dir_all(out)?;

    let sk = skin_skeleton(&artlab_geo::glb::Glb::read(glb)?)?;
    // --body auto|four-legs|bird|fish|snake: the body type for the geometric labels (docs/rig-and-moves.md#any-shape).
    let body = opt("--body")
        .map(|s| artlab_geo::unimate::body::BodyType::parse(&s).context("--body auto|four-legs|bird|fish|snake"))
        .transpose()?
        .unwrap_or_default();
    let ann = annotate(&sk.names, &sk.parents, &sk.heads, body, &Default::default());
    // --face A,B (joint names; with --body-axis A is the head end, B the tail tip) overrides the labeller's pair.
    let by_name = |n: &str| sk.names.iter().position(|x| x == n);
    let manual = opt("--face").and_then(|s| s.split_once(',').and_then(|(x, y)| by_name(x).zip(by_name(y))));
    let face = manual.or(ann.face.as_ref().map(|f| f.joints));
    let body_axis = if manual.is_some() { a.iter().any(|x| x == "--body-axis") } else { ann.face.as_ref().is_some_and(|f| f.body_axis) };
    // --upstream: labels and facing pair from the upstream cond.npy beside the GLB (its examples), by raw joint name.
    let (labels, face, body_axis) = if a.iter().any(|x| x == "--upstream") {
        let v = read_npy(&glb.with_file_name("cond.npy"))?;
        let e = v.as_object().and_then(|o| o.values().next()).context("empty cond.npy")?;
        let strs = |k: &str| {
            e[k].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect::<Vec<_>>()).unwrap_or_default()
        };
        let (raw, clean) = (strs("joint_names"), strs("clean_joint_names"));
        let labels: Vec<String> =
            sk.names.iter().map(|n| raw.iter().position(|r| r == n).map(|i| clean[i].clone()).unwrap_or_else(|| "Bone".into())).collect();
        let idx = |k: &str| e["face_joint_idxs"][k].as_u64().and_then(|i| by_name(&raw[i as usize]));
        (labels, idx("r_hip").zip(idx("l_hip")), e["face_joint_idxs"]["body_axis"].as_bool().unwrap_or(false))
    } else if let Some(file) = opt("--labels") {
        // --labels FILE: a JSON map joint name → label (joints left out keep the labeller's label).
        let m: std::collections::HashMap<String, String> = serde_json::from_str(&std::fs::read_to_string(&file)?)?;
        let labels: Vec<String> = sk.names.iter().zip(&ann.labels).map(|(n, l)| m.get(n).cloned().unwrap_or_else(|| l.clone())).collect();
        let face = if manual.is_some() {
            face
        } else {
            artlab_geo::unimate::labels::resolve_face(&labels, &sk.names, &sk.heads).map(|f| f.joints)
        };
        (labels, face, body_axis)
    } else {
        (ann.labels.clone(), face, body_axis)
    };
    let c = condition(&sk.heads, &sk.parents, &labels, face, body_axis)?;
    let tok = T5Tokenizer::open(&artlab_engines::catalog::UNIMATE.path(models).join("flan-t5-base/tokenizer.json"))?;
    let stats = um::stats(&read_npy(&um::V3.run_dir(models).join("dataset_stats.npy"))?, "general")?;
    let j = c.canonical.order.len();
    let frames = 60;
    let req = Request {
        frames,
        cfg,
        solver,
        parents: c.canonical.parents.clone(),
        rest: c.canonical.positions.iter().map(|p| [p.x, p.y, p.z]).collect(),
        depths: c.depths.clone(),
        relations: c.relations.clone(),
        distances: c.distances.clone(),
        spectral: c.spectral.clone(),
        prompt: tok.encode(sentence),
        labels: c.labels.iter().map(|l| tok.encode(l)).collect(),
        noise: um::noise(seed, frames * j * 12),
        known: vec![],
    };
    println!(
        "{j} joints ({} labels), face {:?}, prompt {:?}",
        ann.source,
        ann.face.map(|f| f.source),
        tok.pieces(sentence).iter().map(|p| p.0.clone()).collect::<Vec<_>>()
    );
    let input = out.join("cond.bin");
    let feats = out.join("features.f32");
    um::write_request(&input, &req, &stats)?;
    let mut cmd = std::process::Command::new(engine);
    cmd.arg("--models").arg(artlab_engines::catalog::UNIMATE.path(models)).arg("--input").arg(&input).arg("--out").arg(&feats);
    if a.iter().any(|x| x == "--cpu") {
        cmd.arg("--cpu");
    }
    let st = cmd.status().context("running unimate-cli")?;
    ensure!(st.success(), "unimate-cli failed");
    let f = um::read_features(&feats, j, &stats)?;
    // A quick look: per channel group, the spread over frames.
    let at = |fr: usize, jt: usize, k: usize| f[(fr * j + jt) * 12 + k];
    let root_h: Vec<f32> = (0..frames).map(|fr| at(fr, 0, 1)).collect();
    let root_v: Vec<[f32; 3]> = (0..frames).map(|fr| [at(fr, 0, 9), at(fr, 0, 10), at(fr, 0, 11)]).collect();
    println!(
        "root height {:.3}..{:.3}, root velocity x̄ {:.4} z̄ {:.4} per frame",
        root_h.iter().copied().fold(f32::INFINITY, f32::min),
        root_h.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        root_v.iter().map(|v| v[0]).sum::<f32>() / frames as f32,
        root_v.iter().map(|v| v[2]).sum::<f32>() / frames as f32
    );
    // The move on the rig: decoded poses → one glTF animation on a copy of the rigged GLB.
    let poses = artlab_geo::unimate::decode(&f, &c.canonical);
    let mut g = artlab_geo::glb::Glb::read(glb)?;
    artlab_geo::rig::add_animation(&mut g, &sk, "unimate", &poses, 30.0, 1.0)?;
    g.write(&out.join("animated.glb"))?;
    // Consistency: forward kinematics of the decoded rotations against the positions the model predicts.
    let pred = artlab_geo::unimate::predicted_positions(&f, &c.canonical);
    let (mut sum, mut worst, mut n) = (0.0f32, 0.0f32, 0);
    for (pose, p) in poses.iter().zip(&pred) {
        for (a, b) in artlab_geo::retarget::posed_heads(&sk, pose).iter().zip(p) {
            let d = (*a - *b).length();
            sum += d;
            worst = worst.max(d);
            n += 1;
        }
    }
    let (mut base, mut nb) = (0.0f32, 0);
    for (pose, p) in poses.iter().zip(&pred) {
        let rest = artlab_geo::retarget::Pose { world: vec![glam::Quat::IDENTITY; sk.len()], root: pose.root };
        for (a, b) in artlab_geo::retarget::posed_heads(&sk, &rest).iter().zip(p) {
            base += (*a - *b).length();
            nb += 1;
        }
    }
    println!("  (the rest pose on the same root path: mean {:.1} cm)", 100.0 * base / nb as f32);
    // Articulation: the joints in the root's own frame against the rest pose (turns and travel taken out), and how
    // far the root turns (the largest angle from the first frame's root rotation).
    let (mut art, mut na, mut turn) = (0.0f32, 0, 0.0f32);
    let root = sk.parents.iter().position(|p| p.is_none()).unwrap();
    for pose in &poses {
        let h = artlab_geo::retarget::posed_heads(&sk, pose);
        let inv = pose.world[root].inverse();
        for b in 0..sk.len() {
            art += (inv * (h[b] - h[root]) - (sk.heads[b] - sk.heads[root])).length();
            na += 1;
        }
        turn = turn.max(pose.world[root].angle_between(poses[0].world[root]).to_degrees());
    }
    println!("articulation: mean {:.1} cm in the root's frame; root turns up to {turn:.0}°", 100.0 * art / na as f32);
    let height =
        sk.heads.iter().map(|h| h.y).fold(f32::NEG_INFINITY, f32::max) - sk.heads.iter().map(|h| h.y).fold(f32::INFINITY, f32::min);
    println!(
        "FK of the rotations vs predicted positions: mean {:.1} cm, max {:.1} cm (skeleton {:.2} m tall)",
        100.0 * sum / n as f32,
        100.0 * worst,
        height
    );
    let travel = poses.last().unwrap().root - poses[0].root;
    println!("decoded {} poses; root travel ({:+.3}, {:+.3}, {:+.3}) m", poses.len(), travel.x, travel.y, travel.z);
    let finite = f.iter().all(|x| x.is_finite());
    println!("features finite: {finite}, {} values", f.len());
    std::fs::write(
        out.join("condition.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "names": c.canonical.order.iter().map(|&o| &sk.names[o]).collect::<Vec<_>>(),
            "labels": c.labels, "parents": c.canonical.parents,
            "rest": req.rest, "frames": frames, "sentence": sentence, "seed": seed, "cfg": cfg,
        }))?,
    )?;
    Ok(())
}
