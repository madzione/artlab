//! `chamfer A B [POINTS]`: how far two surfaces lie apart (docs/model-and-refine.md#vecshape--direct3d-v3). A and B are OBJ or GLB, in the
//! same frame (node transforms not applied). Samples POINTS (default 200,000) area-weighted on each surface and
//! projects them onto the other, exactly (parry3d's BVH). Distances are in % of A's bounding-box diagonal: the mean
//! each way, their average (the Chamfer distance), the 95th percentile, and the F-score at 0.2 % and 0.5 %.
use anyhow::{Context, Result};
use artlab_geo::mesh::{PolyMesh, V3, cross, len, sub};
use parry3d::math::Vector;
use parry3d::query::PointQuery;
use parry3d::shape::TriMesh;
use rayon::prelude::*;
use std::path::Path;

/// The project page's mesh files (`project-page-meshes` branch, gunzipped; read as its `site/mesh-reader.js` does):
/// positions in the model's own frame, before the viewer's centring and axes.
fn load_d3f2(d: &[u8]) -> Result<(Vec<V3>, Vec<[u32; 3]>)> {
    let u32_at = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
    let (count, tris) = (u32_at(4) as usize, u32_at(8) as usize);
    let mut off = 64usize;
    let points = |off: &mut usize, format: u32| -> Vec<f64> {
        let v: Vec<f64> = match format {
            0 => {
                *off = off.div_ceil(8) * 8;
                (0..count * 3).map(|i| f64::from_le_bytes(d[*off + 8 * i..*off + 8 * i + 8].try_into().unwrap())).collect()
            }
            0xffff_ffff => {
                (0..count * 3).map(|i| f32::from_le_bytes(d[*off + 4 * i..*off + 4 * i + 4].try_into().unwrap()) as f64).collect()
            }
            s => (0..count * 3)
                .map(|i| i32::from_le_bytes(d[*off + 4 * i..*off + 4 * i + 4].try_into().unwrap()) as f64 / s as f64)
                .collect(),
        };
        *off += count * 3 * if format == 0 { 8 } else { 4 };
        v
    };
    let pts = points(&mut off, u32_at(56));
    let _normals = points(&mut off, u32_at(60));
    anyhow::ensure!(off + tris * 12 == d.len(), "D3F2: unexpected length");
    let pos = pts.chunks_exact(3).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect();
    let idx = (0..tris).map(|t| [0, 1, 2].map(|k| u32_at(off + 12 * t + 4 * k))).collect();
    Ok((pos, idx))
}

fn load(p: &Path) -> Result<(Vec<V3>, Vec<[u32; 3]>)> {
    let head = std::fs::read(p)?;
    if head.starts_with(b"D3F2") {
        return load_d3f2(&head);
    }
    if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb")) {
        let glb = artlab_geo::glb::Glb::read(p)?;
        let (mut pos, mut tris) = (Vec::new(), Vec::new());
        for mesh in glb.json["meshes"].as_array().cloned().unwrap_or_default() {
            for pr in mesh["primitives"].as_array().cloned().unwrap_or_default() {
                let base = pos.len() as u32;
                let v = glb.read_vec3(pr["attributes"]["POSITION"].as_u64().context("POSITION")? as usize)?;
                let idx: Vec<u32> = match pr.get("indices").and_then(|v| v.as_u64()) {
                    Some(i) => glb.read_indices(i as usize)?,
                    None => (0..v.len() as u32).collect(),
                };
                pos.extend(v);
                tris.extend(idx.chunks_exact(3).map(|c| [c[0] + base, c[1] + base, c[2] + base]));
            }
        }
        Ok((pos, tris))
    } else {
        let m = PolyMesh::read_obj(p)?;
        let t = m.triangles();
        Ok((m.positions, t))
    }
}

/// `n` points on the surface, area-weighted, from a fixed-seed generator.
fn sample(pos: &[V3], tris: &[[u32; 3]], n: usize) -> Vec<V3> {
    let mut cum = Vec::with_capacity(tris.len());
    let mut total = 0.0f64;
    for t in tris {
        let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
        total += 0.5 * len(cross(sub(b, a), sub(c, a))) as f64;
        cum.push(total);
    }
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let k = cum.partition_point(|&c| c < rnd() * total).min(tris.len() - 1);
            let t = tris[k];
            let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
            let (mut u, mut v) = (rnd() as f32, rnd() as f32);
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            [0, 1, 2].map(|i| a[i] + u * (b[i] - a[i]) + v * (c[i] - a[i]))
        })
        .collect()
}

fn distances(from: &[V3], to: &TriMesh) -> Vec<f32> {
    from.par_iter()
        .map(|p| {
            let q = Vector::new(p[0], p[1], p[2]);
            let pr = to.project_local_point(q, false);
            (pr.point - q).length()
        })
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let fit = args.iter().any(|s| s == "--fit");
    let write = args.iter().position(|s| s == "--write").map(|i| args[i + 1].clone());
    let a: Vec<&String> =
        args.iter().enumerate().filter(|&(i, s)| i == 0 || (!s.starts_with("--") && args[i - 1] != "--write")).map(|(_, s)| s).collect();
    anyhow::ensure!(a.len() >= 3, "usage: chamfer A B [POINTS] [--fit] [--write B_FITTED.obj]");
    let n: usize = a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(200_000);
    let (pa, ta) = load(Path::new(a[1]))?;
    let (mut pb, tb) = load(Path::new(a[2]))?;
    let bounds = |p: &[V3]| PolyMesh { positions: p.to_vec(), faces: vec![] }.bounds();
    let (lo, hi) = bounds(&pa);
    let diag = len(sub(hi, lo));
    let mesh = |p: &[V3], t: &[[u32; 3]]| {
        TriMesh::new(p.iter().map(|v| Vector::new(v[0], v[1], v[2])).collect(), t.to_vec()).map_err(|e| anyhow::anyhow!("{e:?}"))
    };
    let ma = mesh(&pa, &ta)?;
    if fit {
        // B onto A by a uniform scale and an offset: first the boxes, then nearest-point passes (robust: pairs past
        // three times the median distance are left out).
        let (blo, bhi) = bounds(&pb);
        let ext = |l: V3, h: V3| (0..3).map(|i| h[i] - l[i]).fold(0.0f32, f32::max);
        let s0 = ext(lo, hi) / ext(blo, bhi);
        let (ca, cb) = ([0, 1, 2].map(|i| 0.5 * (lo[i] + hi[i])), [0, 1, 2].map(|i| 0.5 * (blo[i] + bhi[i])));
        let (mut s, mut t) = (s0 as f64, [0, 1, 2].map(|i| (ca[i] - s0 * cb[i]) as f64));
        let base = sample(&pb, &tb, 50_000);
        for _ in 0..12 {
            let p: Vec<[f64; 3]> = base.iter().map(|v| [0, 1, 2].map(|i| s * v[i] as f64 + t[i])).collect();
            let q: Vec<([f64; 3], f64)> = p
                .par_iter()
                .map(|v| {
                    let x = Vector::new(v[0] as f32, v[1] as f32, v[2] as f32);
                    let pr = ma.project_local_point(x, false);
                    ([pr.point.x as f64, pr.point.y as f64, pr.point.z as f64], (pr.point - x).length() as f64)
                })
                .collect();
            let mut ds: Vec<f64> = q.iter().map(|x| x.1).collect();
            ds.sort_by(f64::total_cmp);
            let cut = 3.0 * ds[ds.len() / 2];
            let keep: Vec<usize> = (0..p.len()).filter(|&k| q[k].1 <= cut).collect();
            let m = keep.len() as f64;
            let pm = [0, 1, 2].map(|i| keep.iter().map(|&k| p[k][i]).sum::<f64>() / m);
            let qm = [0, 1, 2].map(|i| keep.iter().map(|&k| q[k].0[i]).sum::<f64>() / m);
            let (mut num, mut den) = (0.0, 0.0);
            for &k in &keep {
                for i in 0..3 {
                    num += (p[k][i] - pm[i]) * (q[k].0[i] - qm[i]);
                    den += (p[k][i] - pm[i]).powi(2);
                }
            }
            let ds_ = num / den; // p' = ds·p + dt, composed onto (s, t)
            let dt = [0, 1, 2].map(|i| qm[i] - ds_ * pm[i]);
            s *= ds_;
            t = [0, 1, 2].map(|i| ds_ * t[i] + dt[i]);
        }
        println!("fit: B scaled by {s:.5}, moved by ({:+.4}, {:+.4}, {:+.4})", t[0], t[1], t[2]);
        for v in &mut pb {
            *v = [0, 1, 2].map(|i| (s * v[i] as f64 + t[i]) as f32);
        }
        if let Some(w) = &write {
            PolyMesh::from_triangles(pb.clone(), &tb).write_obj(Path::new(w))?;
        }
    }
    let mb = mesh(&pb, &tb)?;
    let (sa, sb) = (sample(&pa, &ta, n), sample(&pb, &tb, n));
    let mut ab = distances(&sa, &mb);
    let mut ba = distances(&sb, &ma);
    let pct = |d: &mut Vec<f32>| {
        d.sort_by(f32::total_cmp);
        let mean = d.iter().map(|&x| x as f64).sum::<f64>() / d.len() as f64;
        (100.0 * mean / diag as f64, 100.0 * d[d.len() * 95 / 100] as f64 / diag as f64)
    };
    let fscore = |ab: &[f32], ba: &[f32], t: f32| {
        let p = ab.iter().filter(|&&d| d < t * diag).count() as f64 / ab.len() as f64;
        let r = ba.iter().filter(|&&d| d < t * diag).count() as f64 / ba.len() as f64;
        if p + r > 0.0 { 2.0 * p * r / (p + r) } else { 0.0 }
    };
    let (f2, f5) = (fscore(&ab, &ba, 0.002), fscore(&ab, &ba, 0.005));
    let ((mab, p95ab), (mba, p95ba)) = (pct(&mut ab), pct(&mut ba));
    println!("A {} ({} tris)  B {} ({} tris)  diagonal {diag:.4}", a[1], ta.len(), a[2], tb.len());
    println!(
        "A→B mean {mab:.4} % p95 {p95ab:.4} %  B→A mean {mba:.4} % p95 {p95ba:.4} %  chamfer {:.4} %  F@0.2% {f2:.3}  F@0.5% {f5:.3}",
        0.5 * (mab + mba)
    );
    Ok(())
}
