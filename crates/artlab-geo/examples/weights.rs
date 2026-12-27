//! What the skin-weight clean-up does to a raw skin-tokens rig (docs/rig-and-moves.md): how many vertices it
//! touches, how much weight it moves, and between which body parts.
//!
//!     cargo run --release -p artlab-geo --example weights -- RAW.glb assets/motions/idle.npz [max_hops [close_share]]

use std::collections::HashMap;

use artlab_geo::glb::Glb;
use artlab_geo::motion::{Clip, SOMA77};
use artlab_geo::retarget::Character;
use artlab_geo::rig::{CLOSE_SHARE, clean_weights, read_rig};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(args.len() >= 3, "usage: weights RAW.glb idle.npz [max_hops [close_share]]");
    let hops: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(4);
    let raw = read_rig(&Glb::read(std::path::Path::new(&args[1]))?)?;
    let clip = Clip::read_npz(std::path::Path::new(&args[2]))?;
    let ch = Character::new(raw.skeleton.clone(), &clip, &raw.positions, &raw.influences)?;
    let role = |b: usize| SOMA77[ch.map[b]];
    let mut cleaned = raw.clone();
    let close: f32 = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(CLOSE_SHARE);
    let done = clean_weights(&mut cleaned, hops, close);
    let changed = done.touched;
    println!("close share {close}: {} vertices lost ≥ 1 % of their weight", done.moved);
    let n = raw.positions.len();
    println!(
        "{} vertices, {} bones; max hops {hops}: {changed} changed ({:.1} %)",
        n,
        raw.skeleton.len(),
        100.0 * changed as f32 / n as f32
    );

    // Per changed vertex: the weight that left (dropped bones' share of the total).
    let mut buckets = [0usize; 5]; // < 0.1 %, < 1 %, < 10 %, < 50 %, ≥ 50 %
    let mut pairs: HashMap<(String, String), (usize, f32)> = HashMap::new();
    let mut moved_total = 0.0;
    for (before, after) in raw.influences.iter().zip(&cleaned.influences) {
        if before == after {
            continue;
        }
        let total: f32 = before.iter().map(|x| x.1).sum();
        let dropped: Vec<(usize, f32)> = before.iter().copied().filter(|(b, _)| !after.iter().any(|(a, _)| a == b)).collect();
        let share = dropped.iter().map(|x| x.1).sum::<f32>() / total.max(1e-9);
        moved_total += share;
        let k = match share {
            s if s < 0.001 => 0,
            s if s < 0.01 => 1,
            s if s < 0.1 => 2,
            s if s < 0.5 => 3,
            _ => 4,
        };
        buckets[k] += 1;
        let main = after.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).map(|x| x.0).unwrap_or(0);
        for (b, w) in dropped {
            let e = pairs.entry((role(main).to_string(), role(b).to_string())).or_default();
            e.0 += 1;
            e.1 += w / total.max(1e-9);
        }
    }
    println!(
        "weight that left a changed vertex: <0.1 %: {}, 0.1–1 %: {}, 1–10 %: {}, 10–50 %: {}, ≥50 %: {}; mean {:.2} %",
        buckets[0],
        buckets[1],
        buckets[2],
        buckets[3],
        buckets[4],
        100.0 * moved_total / changed.max(1) as f32
    );
    // The real drops (≥ 1 % of a vertex): which bone the vertex sits nearest to (the rule's anchor).
    let tails = raw.skeleton.tails();
    let seg = |p: glam::Vec3, a: glam::Vec3, b: glam::Vec3| {
        let ab = b - a;
        let t = if ab.length_squared() == 0.0 { 0.0 } else { ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0) };
        (p - (a + ab * t)).length()
    };
    let mut anchors: HashMap<(String, String, String), usize> = HashMap::new();
    for ((p, before), after) in raw.positions.iter().zip(&raw.influences).zip(&cleaned.influences) {
        let total: f32 = before.iter().map(|x| x.1).sum();
        for &(b, w) in before.iter().filter(|(b, _)| !after.iter().any(|(a, _)| a == b)) {
            if w / total.max(1e-9) < 0.01 {
                continue;
            }
            let anchor = (0..raw.skeleton.len())
                .min_by(|&x, &y| seg(*p, raw.skeleton.heads[x], tails[x]).total_cmp(&seg(*p, raw.skeleton.heads[y], tails[y])));
            let main = after.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).map(|x| x.0).unwrap_or(0);
            *anchors.entry((role(anchor.unwrap_or(0)).into(), role(main).into(), role(b).into())).or_default() += 1;
        }
    }
    let mut anchors: Vec<_> = anchors.into_iter().collect();
    anchors.sort_by(|a, b| b.1.cmp(&a.1));
    println!("drops of ≥ 1 %: nearest bone / main part ← dropped bone: vertices");
    for ((a, m, d), n) in anchors.iter().take(12) {
        println!("  {a:>16} / {m:<14} ← {d:<16} {n:>4}");
    }
    let mut pairs: Vec<_> = pairs.into_iter().collect();
    pairs.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    println!("dropped (vertex's main part ← far bone): vertices, summed share");
    for ((main, far), (count, w)) in pairs.iter().take(15) {
        println!("  {main:>16} ← {far:<16} {count:>5}  {w:.1}");
    }
    Ok(())
}
