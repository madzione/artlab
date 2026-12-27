//! How smooth a chained UniMate move is at its seams (docs/rig-and-moves.md#any-shape): the cached features of a move on a rig
//! (`rig-N/moves/<id>-s<seed>.f32`, normalised) → per frame, the mean change of the joints' positions in the facing
//! frame, the root height and the facing's turn; the frames where a clip joins the chain are compared with the rest.
//!
//!     cargo run --release -p artlab-geo --example unimate_seams -- MODELS_DIR CACHE.f32 RIGGED.glb [OVERLAP]
use anyhow::{Context, Result};
use artlab_engines::unimate as um;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() >= 4, "usage: unimate_seams MODELS_DIR CACHE.f32 RIGGED.glb [OVERLAP]");
    let models = std::path::Path::new(&a[1]);
    let overlap: usize = a.get(4).map(|s| s.parse()).transpose()?.unwrap_or(10);
    let sk = artlab_geo::unimate::skin_skeleton(&artlab_geo::glb::Glb::read(std::path::Path::new(&a[3]))?)?;
    let j = sk.names.len();
    let stats = um::stats(&artlab_engines::torch_pt::read_npy(&um::V3.run_dir(models).join("dataset_stats.npy"))?, "general")?;
    let f = um::read_features(std::path::Path::new(&a[2]), j, &stats).context("reading the move")?;
    let frames = f.len() / (j * 12);
    let at = |fr: usize, k: usize, c: usize| f[(fr * j + k) * 12 + c];
    let mut steps = vec![];
    for t in 0..frames - 1 {
        let mut d = 0.0f32;
        for k in 1..j {
            let p0 = glam::Vec3::new(at(t, k, 0), at(t, k, 1), at(t, k, 2));
            let p1 = glam::Vec3::new(at(t + 1, k, 0), at(t + 1, k, 1), at(t + 1, k, 2));
            d += (p1 - p0).length();
        }
        let dh = (at(t + 1, 0, 1) - at(t, 0, 1)).abs();
        let turn = artlab_geo::unimate::facing_at(&f, j, t + 1).angle_between(artlab_geo::unimate::facing_at(&f, j, t)).to_degrees();
        steps.push((d / (j - 1) as f32, dh, turn));
    }
    // Seams: the chain's frame 59 → 60 is the first clip's end (its frames 50..59 were the second's pinned start),
    // so a jump would show where the second clip's own frames begin: 59 → 60, 109 → 110, …
    let seams: Vec<usize> = (1..).map(|i| 60 + (i - 1) * (60 - overlap) - 1).take_while(|&s| s + 1 < frames).collect();
    let mut sorted: Vec<f32> = steps.iter().map(|s| s.0).collect();
    sorted.sort_by(f32::total_cmp);
    let median = sorted[sorted.len() / 2];
    let p95 = sorted[sorted.len() * 95 / 100];
    println!(
        "{frames} frames, {j} joints; median joint step {:.2} cm, 95th percentile {:.1}× median (canonical units ×100)",
        100.0 * median,
        p95 / median
    );
    for &s in &seams {
        for t in s.saturating_sub(2)..(s + 3).min(steps.len()) {
            let (d, dh, turn) = steps[t];
            println!(
                "  {}{t:>3}→{:<3} joints {:.2} cm ({:.1}× median)  root height {:.2} cm  facing turn {:.2}°",
                if t == s { "*" } else { " " },
                t + 1,
                100.0 * d,
                d / median,
                100.0 * dh,
                turn
            );
        }
    }
    Ok(())
}
