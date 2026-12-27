//! LATO.2 (docs/game-ready.md#triangles-with-lato2) on one mesh, end to end, outside the studio.
//! `lato_run MESH.glb OUTDIR ENGINE MODELS_DIR [--vertices N] [--seed S] [--image PNG] [--watertight VOXEL] [--tidy LONG]`
//! writes OUTDIR/condition.png, request.bin, result.bin and mesh.obj (in the input's frame), and prints the mesh's edge
//! statistics.
//! - `--image` uses a given 518² conditioning picture instead of artlab's render (e.g. the demo Space's).
//! - `--watertight VOXEL` feeds LATO.2 Game-ready's closed-up outer surface (voxel as a share of the size, e.g. 0.003)
//!   instead of the mesh itself: inner shells are gone.
//! - `--reuse` keeps an earlier result.bin in OUTDIR (only the repair runs again).
//! - `--tidy LONG` also runs Game-ready's repair on the result (stray edges over LONG × the median) → tidy.obj.
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Result, ensure};
use artlab_geo::gameready::{Source, tidy_triangles};
use artlab_geo::lato;
use artlab_geo::mesh::{PolyMesh, V3};

fn stats(label: &str, faces: &[Vec<u32>]) {
    let mut uses: HashMap<(u32, u32), u32> = HashMap::new();
    for t in faces {
        for k in 0..t.len() {
            let (x, y) = (t[k], t[(k + 1) % t.len()]);
            *uses.entry((x.min(y), x.max(y))).or_default() += 1;
        }
    }
    let n = uses.len().max(1) as f64;
    let boundary = uses.values().filter(|&&c| c == 1).count();
    let nonmanifold = uses.values().filter(|&&c| c > 2).count();
    println!(
        "{label}: {} faces; boundary edges {:.2} %, non-manifold edges {:.2} %",
        faces.len(),
        100.0 * boundary as f64 / n,
        100.0 * nonmanifold as f64 / n
    );
}

fn write_obj(path: &Path, pos: &[V3], faces: &[Vec<u32>]) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    for q in pos {
        writeln!(f, "v {} {} {}", q[0], q[1], q[2])?;
    }
    for t in faces {
        write!(f, "f")?;
        for i in t {
            write!(f, " {}", i + 1)?;
        }
        writeln!(f)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(
        a.len() >= 5,
        "usage: lato_run MESH.glb OUTDIR ENGINE MODELS_DIR [--vertices N] [--seed S] [--image PNG] [--watertight V] [--tidy L]"
    );
    let (mesh, out, engine, models) = (Path::new(&a[1]), PathBuf::from(&a[2]), &a[3], &a[4]);
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    std::fs::create_dir_all(&out)?;
    let t = std::time::Instant::now();
    let src = Source::load(mesh)?;
    let p = match opt("--watertight") {
        Some(v) => {
            let (water, rep) = src.watertight(v.parse()?);
            println!("watertight: {} triangles, {} pieces dropped", rep.triangles, rep.dropped_components);
            lato::prepare(&water.positions, &water.triangles())
        }
        None => lato::prepare(&src.high.positions, &src.high.triangles),
    }
    .ok_or_else(|| anyhow::anyhow!("empty mesh"))?;
    let img = match opt("--image") {
        Some(f) => image::open(f)?.to_rgb8(),
        None => lato::condition_render(&p),
    };
    img.save(out.join("condition.png"))?;
    lato::write_request(&out.join("request.bin"), &p, &img)?;
    println!("prepared {} active voxels in {:.1} s", p.active.len(), t.elapsed().as_secs_f64());

    let mut cmd = Command::new(engine);
    cmd.args(["--models", models, "--input"]).arg(out.join("request.bin")).arg("--out").arg(out.join("result.bin"));
    for k in ["--vertices", "--seed"] {
        if let Some(v) = opt(k) {
            cmd.args([k, &v]);
        }
    }
    if !(a.iter().any(|x| x == "--reuse") && out.join("result.bin").is_file()) {
        let st = cmd.status()?;
        ensure!(st.success(), "lato2-cli failed: {st}");
    }

    let g = lato::read_result(&out.join("result.bin"))?;
    let (pos, faces) = lato::to_mesh(&p, &g);
    let faces: Vec<Vec<u32>> = faces.iter().map(|f| f.to_vec()).collect();
    write_obj(&out.join("mesh.obj"), &pos, &faces)?;
    println!("{} vertices, {} edges predicted", pos.len(), g.edges.len());
    stats("raw", &faces);
    if let Some(l) = opt("--tidy") {
        let mut b = PolyMesh { positions: pos.clone(), faces: faces.clone() };
        artlab_geo::cleanup::remove_broken(&mut b, l.parse()?, 0.002);
        let mut fs: Vec<[u32; 3]> = b.faces.iter().map(|f| [f[0], f[1], f[2]]).collect();
        lato::orient(&b.positions, &mut fs);
        b.faces = fs.iter().map(|f| f.to_vec()).collect();
        conflicts("before fill", &b);
        let t = tidy_triangles(PolyMesh { positions: pos, faces }, &src, l.parse()?);
        conflicts("after", &t.mesh);
        println!("tidy: {:?}", t.clean);
        stats("tidy", &t.mesh.faces);
        write_obj(&out.join("tidy.obj"), &t.mesh.positions, &t.mesh.faces)?;
    }
    Ok(())
}

/// Diagnostics: edges two faces run the same way (winding conflicts), and the open loops' sizes.
#[allow(dead_code)]
fn conflicts(label: &str, m: &PolyMesh) {
    let mut dir: HashMap<(u32, u32), u32> = HashMap::new();
    for f in &m.faces {
        for k in 0..f.len() {
            *dir.entry((f[k], f[(k + 1) % f.len()])).or_default() += 1;
        }
    }
    let same = dir.iter().filter(|(_, c)| **c > 1).count();
    let mut sizes: Vec<usize> = artlab_geo::cleanup::boundary_loops(m).iter().map(|l| l.len()).collect();
    sizes.sort_unstable();
    println!("{label}: {same} same-direction edges; open loops {:?}", sizes);
    let (lo, hi) = m.bounds();
    for l in artlab_geo::cleanup::boundary_loops(m).iter().filter(|l| l.len() > 30) {
        let (mut a, mut b) = ([f32::MAX; 3], [f32::MIN; 3]);
        for &i in l {
            for k in 0..3 {
                a[k] = a[k].min(m.positions[i as usize][k]);
                b[k] = b[k].max(m.positions[i as usize][k]);
            }
        }
        let rel = |p: [f32; 3]| -> [f32; 3] { std::array::from_fn(|k| ((p[k] - lo[k]) / (hi[k] - lo[k]) * 100.0).round()) };
        println!("  loop of {}: box {:?} .. {:?} (% of the bounds)", l.len(), rel(a), rel(b));
    }
}
