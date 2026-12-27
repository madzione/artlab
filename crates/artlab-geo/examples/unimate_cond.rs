//! Checks artlab's UniMate condition builder against upstream's `cond.npy` (docs/rig-and-moves.md#any-shape), number by number:
//! the topology arrays computed from the file's own parents must equal the file's.
//!
//!     cargo run --release -p artlab-geo --example unimate_cond -- COND.npy
use anyhow::{Context, Result, ensure};
use artlab_engines::torch_pt::{ndarray_f32, read_npy};
use artlab_geo::unimate::*;
use serde_json::Value;

fn ints(v: &Value) -> Vec<i64> {
    match v {
        Value::Array(a) => a.iter().filter_map(|x| x.as_i64()).collect(),
        Value::Object(_) => ndarray_f32(v).map(|(_, d)| d.into_iter().map(|x| x as i64).collect()).unwrap_or_default(),
        _ => vec![],
    }
}

fn main() -> Result<()> {
    let path = std::env::args().nth(1).context("usage: unimate_cond COND.npy")?;
    let file = read_npy(std::path::Path::new(&path))?;
    for (name, c) in file.as_object().context("cond.npy is not a dict")? {
        let parents: Vec<i32> = ints(&c["parents"]).into_iter().map(|p| p as i32).collect();
        let n = parents.len();
        println!("{name}: {n} joints");
        // Already in BFS order? (The file's offsets give the bone lengths for ties.)
        let (_, off) = ndarray_f32(&c["offsets"]).context("offsets")?;
        let lens: Vec<f32> = off.chunks(3).map(|o| (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt()).collect();
        let (order, _) = bfs_order(&parents, Some(&lens));
        println!("  joint order is BFS: {}", order == (0..n).collect::<Vec<_>>());
        let depths: Vec<i64> = joint_depths(&parents).into_iter().map(i64::from).collect();
        println!("  depths equal: {}", depths == ints(&c["joint_depths"]));
        let rel: Vec<i64> = edge_relations(&parents).into_iter().map(i64::from).collect();
        println!("  relations equal: {}", rel == ints(&c["joint_relations"]));
        let dist: Vec<i64> = graph_distances(&parents, 5).into_iter().map(i64::from).collect();
        println!("  graph distances equal: {}", dist == ints(&c["joint_graph_dists"]));
        let ei = edge_index(&parents);
        let ei: Vec<i64> = ei[0].iter().chain(&ei[1]).map(|&x| x as i64).collect();
        println!("  edge index equal: {}", ei == ints(&c["edge_indexs"]));
        let chains: Vec<Vec<i64>> = kinematic_chains(&parents).into_iter().map(|c| c.into_iter().map(|x| x as i64).collect()).collect();
        let theirs: Vec<Vec<i64>> = c["kinematic_chains"].as_array().map(|a| a.iter().map(ints).collect()).unwrap_or_default();
        println!("  kinematic chains equal: {}", chains == theirs);
        let (shape, spec) = ndarray_f32(&c["spectral_feats"]).context("spectral_feats")?;
        ensure!(shape == [n, 8], "spectral_feats {shape:?}");
        let (ours, note) = spectral_features(&parents, 8);
        let mut worst = 0.0f32;
        for col in 0..8 {
            let theirs: Vec<f32> = (0..n).map(|i| spec[i * 8 + col]).collect();
            let a: f32 = (0..n).map(|i| (ours[i][col] - theirs[i]).abs()).fold(0.0, f32::max);
            let b: f32 = (0..n).map(|i| (ours[i][col] + theirs[i]).abs()).fold(0.0, f32::max);
            let shared = note.shared.iter().any(|g| g.contains(&col));
            println!(
                "    column {col}: λ {:.6}  max diff up to sign {:.2e}{}",
                note.eigenvalues.get(col).unwrap_or(&0.0),
                a.min(b),
                if shared { "  (shared eigenvalue)" } else { "" }
            );
            if !shared {
                worst = worst.max(a.min(b));
            }
        }
        println!("  spectral features equal up to sign (unshared columns): worst {worst:.2e}");
        // A shared eigenvalue: the columns span one subspace; compare the projectors U·Uᵀ (basis-free).
        for g in &note.shared {
            let full = g.len() >= 2
                && g.last().copied().unwrap_or(0) + 1 < 8
                && note.eigenvalues.get(g.last().unwrap() + 1).is_none_or(|l| (l - note.eigenvalues[g[0]]).abs() > 1e-9);
            let mut d = 0.0f32;
            for i in 0..n {
                for j in 0..n {
                    let a: f32 = g.iter().map(|&c| ours[i][c] * ours[j][c]).sum();
                    let b: f32 = g.iter().map(|&c| spec[i * 8 + c] * spec[j * 8 + c]).sum();
                    d = d.max((a - b).abs());
                }
            }
            println!(
                "  shared columns {g:?}: projector diff {d:.2e}{}",
                if full { "" } else { " (the eigenvalue continues past column 7, so the split is arbitrary)" }
            );
        }
        let face = &c["face_joint_idxs"];
        let names: Vec<&str> = c["clean_joint_names"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect()).unwrap_or_default();
        let at = |k: &str| face[k].as_u64().map(|i| names.get(i as usize).copied().unwrap_or("?")).unwrap_or("-");
        println!("  facing pair: r {} / l {} (body axis {})", at("r_hip"), at("l_hip"), face["body_axis"]);

        // The geometric half: upstream's canonical GLB beside the cond, canonicalised again, must give tpos_first_frame.
        let dir = std::path::Path::new(&path).parent().context("no folder")?;
        let glb = std::fs::read_dir(dir)?.filter_map(|e| e.ok()).map(|e| e.path()).find(|p| p.extension().is_some_and(|x| x == "glb"));
        let Some(gp) = glb else { continue };
        let sk = skin_skeleton(&artlab_geo::glb::Glb::read(&gp)?)?;
        let raw: Vec<&str> = c["joint_names"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect()).unwrap_or_default();
        let idx = |k: &str| face[k].as_u64().and_then(|i| sk.names.iter().position(|nm| nm == raw[i as usize]));
        let pair = idx("r_hip").zip(idx("l_hip"));
        let can = canonical_rest(&sk.heads, &sk.parents, pair, face["body_axis"].as_bool().unwrap_or(false))?;
        let (_, tp) = ndarray_f32(&c["tpos_first_frame"]).context("tpos_first_frame")?;
        let (mut worst, mut matched, mut moved) = (0.0f32, 0, 0);
        for (k, &old) in can.order.iter().enumerate() {
            let Some(ci) = raw.iter().position(|nm| *nm == sk.names[old]) else { continue };
            matched += 1;
            moved += usize::from(k != ci);
            let theirs = glam::Vec3::new(tp[ci * 3], tp[ci * 3 + 1], tp[ci * 3 + 2]);
            worst = worst.max((can.positions[k] - theirs).abs().max_element());
        }
        // Moved, turned and scaled first: canonicalising must undo all of it.
        let q = glam::Quat::from_rotation_y(2.1);
        let moved_heads: Vec<glam::Vec3> = sk.heads.iter().map(|&p| q * p * 0.37 + glam::Vec3::new(5.0, 1.5, -2.0)).collect();
        let can2 = canonical_rest(&moved_heads, &sk.parents, pair, face["body_axis"].as_bool().unwrap_or(false))?;
        let at = |c: &Canonical, old: usize| c.positions[c.order.iter().position(|&o| o == old).unwrap()];
        let worst2 = (0..n).map(|o| (at(&can, o) - at(&can2, o)).abs().max_element()).fold(0.0f32, f32::max);
        let reordered = can.order != can2.order;
        println!(
            "  after a 120° turn, ×0.37 and a shift: worst diff {worst2:.2e}, scale {:.4}, turn {:.1}°{}",
            can2.scale,
            can2.rotation.angle_between(glam::Quat::IDENTITY).to_degrees(),
            if reordered { " (equal bones ordered differently)" } else { "" }
        );
        let (_, sf) = ndarray_f32(&c["scale_factor"]).unwrap_or((vec![], vec![f32::NAN]));
        println!(
            "  canonical rest from {}: {matched}/{n} joints by name, {moved} at another index, worst position diff {worst:.2e} \
             (our scale {:.4}, the cond's {:.4}; turn {:.1}°)",
            gp.file_name().unwrap_or_default().to_string_lossy(),
            can.scale,
            sf[0],
            can.rotation.angle_between(glam::Quat::IDENTITY).to_degrees()
        );
    }
    Ok(())
}
