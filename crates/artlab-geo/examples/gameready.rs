//! Command-line driver for the game-ready chain (docs/game-ready.md), for experiments
//! outside the studio. The studio's Game-ready step runs the same stages (`artlab_geo::gameready`).
//!
//!     cargo run --release -p artlab-geo --example gameready -- HIGH.glb OUTDIR NAME QUADS \
//!         [--voxel 0.003] [--size 2048] [--adaptivity 0] [--height 0] [--views DIR.svviews] [--autoremesher PATH]
//!
//! `--height 0` keeps the source's size and position.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use artlab_geo::gameready::{Placement, Source, build_lod, encode_maps, pixel_match, tidy, to_glb, write_quad_obj};
use artlab_geo::mesh::{PolyMesh, health};
use artlab_geo::pixel_match::{Settings as PmSettings, load_views, trust_image};

fn arg(args: &[String], name: &str, default: &str) -> String {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| default.to_string())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(
        args.len() >= 5,
        "usage: gameready HIGH.glb OUTDIR NAME QUADS [--voxel F] [--size N] [--adaptivity A] [--height M] [--autoremesher PATH]"
    );
    let (high_path, out, name) = (Path::new(&args[1]), PathBuf::from(&args[2]), &args[3]);
    let quads: u32 = args[4].parse()?;
    let voxel_frac: f32 = arg(&args, "--voxel", "0.003").parse()?;
    let size: u32 = arg(&args, "--size", "2048").parse()?;
    let adaptivity = arg(&args, "--adaptivity", "0");
    let height: f32 = arg(&args, "--height", "0").parse()?;
    let ar = arg(&args, "--autoremesher", "autoremesher");
    std::fs::create_dir_all(&out)?;
    let t0 = Instant::now();
    let lap = |label: &str, t: &mut Instant| {
        println!("[{:>6.1}s] {label} ({:.1}s)", t0.elapsed().as_secs_f32(), t.elapsed().as_secs_f32());
        *t = Instant::now();
    };
    let mut t = Instant::now();

    let src = Source::load(high_path)?;
    println!("high: {} triangles, extent {:.3}", src.high.triangles.len(), src.extent);
    lap("read high + build BVH", &mut t);

    let (water, rep) = src.watertight(voxel_frac);
    let water_obj = out.join(format!("{name}-watertight.obj"));
    water.write_obj(&water_obj)?;
    println!("watertight: {:?} grid {:?} dropped {}", health(&water), rep.dims, rep.dropped_components);
    lap("voxel remesh", &mut t);

    let quad_obj = out.join(format!("{name}-ar.obj"));
    let status = std::process::Command::new(&ar)
        .env("QT_QPA_PLATFORM", "offscreen")
        .args(["-i", water_obj.to_str().unwrap(), "-o", quad_obj.to_str().unwrap(), "--target-quads", &quads.to_string()])
        .args(["--adaptivity", &adaptivity])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .with_context(|| format!("running {ar}"))?;
    ensure!(status.success() && quad_obj.is_file(), "AutoRemesher failed: {status}");
    let raw = PolyMesh::read_obj(&quad_obj)?;
    println!("autoremesher: {:?}", health(&raw));
    lap("autoremesher", &mut t);

    let tidied = tidy(raw, &src);
    println!("clean: {:?}\nafter clean+project: {:?}", tidied.clean, tidied.health);
    lap("clean + relax/project", &mut t);

    let mut lod = build_lod(tidied, &src, size)?;
    println!("uv: {} charts, utilisation {:.0}%; bake misses {:.2}%", lod.uv.charts, lod.uv.utilization * 100.0, lod.baked.misses * 100.0);
    if let Some(dir) = args.iter().position(|a| a == "--views").and_then(|i| args.get(i + 1)) {
        let (views, scale) = load_views(Path::new(dir))?;
        let painted = pixel_match(&mut lod, &views, scale, &PmSettings::default());
        println!("pixel match: {:?} local colour {}", painted.views, painted.local_colour);
        trust_image(&painted.trust, size).save(out.join(format!("{name}-trust.png")))?;
        lap("pixel match", &mut t);
    }
    lod.baked.base_color.save(out.join(format!("{name}-base.png")))?;
    lod.baked.normal.save(out.join(format!("{name}-normal.png")))?;
    lap("unwrap + bake", &mut t);

    let place = if height > 0.0 {
        Placement::standing(src.bounds, height)
    } else {
        Placement { rot: artlab_geo::sheet::IDENTITY, scale: 1.0, offset: [0.0; 3] }
    };
    let maps = encode_maps(&lod, &src, true, 1024)?;
    let glb = to_glb(&lod, place, name, &maps);
    let glb_path = out.join(format!("{name}.glb"));
    glb.write(&glb_path)?;
    write_quad_obj(&out.join(format!("{name}-quads.obj")), &lod, place, Some(&format!("{name}-base.png")))?;
    let bytes = std::fs::metadata(&glb_path)?.len();
    println!("wrote {} ({} triangles, {:.1} MB)", glb_path.display(), glb.triangles(), bytes as f64 / 1e6);
    lap("write", &mut t);
    Ok(())
}
