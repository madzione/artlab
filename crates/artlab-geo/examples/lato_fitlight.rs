//! Calibrating LATO.2 (docs/game-ready.md#triangles-with-lato2): fit [`artlab_geo::lato::Light`] to a reference conditioning picture of
//! the same mesh (the LATO.2 demo Space's, which uses the same camera and crop): least squares of the reference's linear
//! brightness over the light terms, on interior pixels.
//! `lato_fitlight MESH.glb REFERENCE.png [OUT.png]` prints the fits; OUT.png is our render with the best one.
use anyhow::Result;
use artlab_geo::glb::Glb;
use artlab_geo::lato::{self, IMAGE, Light};

/// Least squares over the chosen terms (indices into light_terms), via normal equations.
fn fit(rows: &[([f64; 4], f64)], use_: &[usize]) -> (Vec<f64>, f64) {
    let k = use_.len();
    let mut a = vec![vec![0.0; k + 1]; k];
    for (t, y) in rows {
        for i in 0..k {
            for j in 0..k {
                a[i][j] += t[use_[i]] * t[use_[j]];
            }
            a[i][k] += t[use_[i]] * y;
        }
    }
    for c in 0..k {
        let p = (c..k).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs())).unwrap();
        a.swap(c, p);
        for r in 0..k {
            if r != c {
                let f = a[r][c] / a[c][c];
                for j in c..=k {
                    a[r][j] -= f * a[c][j];
                }
            }
        }
    }
    let x: Vec<f64> = (0..k).map(|i| a[i][k] / a[i][i]).collect();
    let mut err = 0.0;
    for (t, y) in rows {
        let e: f64 = (0..k).map(|i| x[i] * t[use_[i]]).sum();
        let d = 255.0 * (lato::srgb(0.78 * e) - lato::srgb(0.78 * y));
        err += d * d;
    }
    (x, (err / rows.len() as f64).sqrt())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let m = Glb::read(std::path::Path::new(&a[1]))?.textured_mesh()?;
    let p = lato::prepare(&m.positions, &m.triangles).unwrap();
    let reference = image::open(&a[2])?.to_rgb8();
    let g = lato::condition_geometry(&p);
    let (bx, by, size) = lato::crop_box(&g).unwrap();
    let interior = |x: i64, y: i64| {
        (-2..=2).all(|dy| {
            (-2..=2).all(|dx| {
                let (sx, sy) = (x + dx, y + dy);
                sx >= 0 && sy >= 0 && sx < IMAGE as i64 && sy < IMAGE as i64 && g.normal[(sy * IMAGE as i64 + sx) as usize].is_some()
            })
        })
    };
    let mut best: Option<(f64, Light)> = None;
    for shadows in [false, true] {
        let mut rows = vec![];
        for y in 0..IMAGE {
            for x in 0..IMAGE {
                let (sx, sy) = (
                    bx + ((x as f64 + 0.5) * size as f64 / IMAGE as f64) as i64,
                    by + ((y as f64 + 0.5) * size as f64 / IMAGE as f64) as i64,
                );
                if !interior(sx, sy) {
                    continue;
                }
                let t = lato::light_terms(&g, (sy * IMAGE as i64 + sx) as usize, shadows).unwrap();
                let v = reference.get_pixel(x, y)[1] as f64 / 255.0;
                rows.push((t, lato::srgb_to_linear(v) / 0.78));
            }
        }
        for terms in [vec![0, 1], vec![0, 1, 2], vec![0, 1, 3], vec![0, 1, 2, 3]] {
            let (c, rms) = fit(&rows, &terms);
            let mut l = Light { ambient: 0.0, sun: 0.0, sky: 0.0, facing: 0.0, shadows };
            for (i, &t) in terms.iter().enumerate() {
                match t {
                    0 => l.ambient = c[i],
                    1 => l.sun = c[i],
                    2 => l.sky = c[i],
                    _ => l.facing = c[i],
                }
            }
            println!("shadows {shadows:5} terms {terms:?}: {l:?}  rms {rms:.1} /255 over {} px", rows.len());
            if best.as_ref().is_none_or(|b| rms < b.0) {
                best = Some((rms, l));
            }
        }
    }
    let (rms, l) = best.unwrap();
    println!("best: {l:?} (rms {rms:.1})");
    if let Some(out) = a.get(3) {
        lato::crop_to_object(&lato::shade(&g, &l), &g).save(out)?;
    }
    Ok(())
}
