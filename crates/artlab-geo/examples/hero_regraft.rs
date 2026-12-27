//! Graft a hero model's head onto its body again with today's `hero::graft` (the neck fit, the clean cut and the
//! stitched seam), to compare with the hero model as it was made. The head comes out of the hero model
//! itself: its triangles whose UVs are in the head's half of the atlas, already moved onto the body. `HERO_FIT=1` fits it
//! onto the old head first (`hero::fit_to_old_head`), `HERO_PAINT=1` repaints what its picture didn't see from the old
//! head (`hero::repaint_unseen`, the picture from `HERO.svviews/head.png`).
//!
//!     HERO_FIT=1 HERO_PAINT=1 cargo run --release -p artlab-geo --example hero_regraft -- BODY.glb HERO.glb OUT.glb

use anyhow::{Context, Result};
use artlab_geo::glb::{EmbeddedImage, Glb, TexturedGlb};
use artlab_geo::hero::{self, Graft};
use artlab_geo::mesh::TexturedMesh;

fn png(img: &image::RgbaImage) -> Result<EmbeddedImage> {
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png)?;
    Ok(EmbeddedImage { bytes: out.into_inner(), mime: "image/png" })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [body, hero_glb, out] = [0, 1, 2].map(|i| args.get(i).cloned());
    let (body, hero_glb, out) = (body.context("usage: BODY.glb HERO.glb OUT.glb")?, hero_glb.context("HERO.glb")?, out.context("OUT.glb")?);
    let body = Glb::read(body.as_ref())?.textured_mesh()?;
    let joined = Glb::read(hero_glb.as_ref())?.textured_mesh()?;
    let cut = hero::neck_cut(&body.positions).context("no neck on the body")?;
    // The atlas is the body's (w1 wide) and the head's side by side.
    let w1 = body.base_color.as_ref().context("body without paint")?.width();
    let atlas = joined.base_color.as_ref().context("hero model without paint")?;
    let (wt, w2) = (atlas.width(), atlas.width() - w1);
    let split = w1 as f32 / wt as f32;
    // The head's own square paint sits at the top of its side (the atlas is as tall as the taller of the two).
    let hh = w2.min(atlas.height());
    let head_img = image::imageops::crop_imm(atlas, w1, 0, w2, hh).to_image();
    let v_scale = atlas.height() as f32 / hh as f32;
    let mut head =
        TexturedMesh { positions: vec![], normals: vec![], uvs: vec![], triangles: vec![], base_color: Some(head_img), metal_rough: None };
    let mut map = vec![u32::MAX; joined.positions.len()];
    for t in joined.triangles.iter().filter(|t| t.iter().all(|&i| joined.uvs[i as usize][0] >= split - 1e-4)) {
        let nt = t.map(|i| {
            let i = i as usize;
            if map[i] == u32::MAX {
                map[i] = head.positions.len() as u32;
                head.positions.push(joined.positions[i]);
                head.normals.push(joined.normals[i]);
                let u = joined.uvs[i];
                head.uvs.push([(u[0] * wt as f32 - w1 as f32) / w2 as f32, u[1] * v_scale]);
            }
            map[i]
        });
        head.triangles.push(nt);
    }
    println!("neck {:.4}, head {} triangles", cut.neck, head.triangles.len());
    // Already in place. `HERO_FIT=1`: fitted onto the old head first (ICP); `HERO_PAINT=1`: the parts its own picture
    // (the hero model's `head.png`) didn't see painted from the old head.
    let mut g = Graft::NONE;
    if std::env::var_os("HERO_FIT").is_some() {
        let fit = hero::fit_to_old_head(&body, cut, &head.positions, g)?;
        println!(
            "fit: gap {:.5} -> {:.5} ({} rounds, taken {}), turn {:.2} deg, scale {:.4}, offset {:?}",
            fit.before,
            fit.after,
            fit.rounds,
            fit.taken,
            fit.graft.degrees(),
            fit.graft.scale,
            fit.graft.offset
        );
        g = fit.graft;
    }
    if std::env::var_os("HERO_PAINT").is_some() {
        let (views, scale) = artlab_geo::pixel_match::load_views(&std::path::Path::new(&hero_glb).with_extension("svviews"))?;
        let mut hv = views.into_iter().find(|v| v.name.starts_with("head")).context("no head picture beside the hero model")?;
        hv.cam_to_world = g.camera(hv.cam_to_world, scale, scale);
        let mut moved = head.clone();
        moved.positions = head.positions.iter().map(|&p| g.apply(p)).collect();
        moved.normals = head.normals.iter().map(|&n| g.turn(n)).collect();
        let rep = hero::repaint_unseen(&mut moved, &hv, &body, cut, scale)?;
        println!("repaint: {:.1} % kept (seen), {:.1} % from the old head", rep.seen * 100.0, rep.from_old * 100.0);
        head.base_color = moved.base_color;
        if let Some(p) = std::env::var_os("HERO_TRUST") {
            head.base_color = Some(image::DynamicImage::ImageLuma8(image::open(p)?.to_luma8()).to_rgba8());
        }
    }
    let grafted = hero::graft(&body, cut, &head, g)?;
    println!("neck stitched: {}", grafted.stitched);
    let m = grafted.mesh;
    let idx: Vec<u32> = m.triangles.iter().flatten().copied().collect();
    let glb = Glb::from_textured(TexturedGlb {
        name: "model",
        positions: &m.positions,
        normals: &m.normals,
        tangents: None,
        uvs: &m.uvs,
        indices: &idx,
        base_color: m.base_color.as_ref().map(png).transpose()?,
        metal_rough: None,
        normal_map: None,
        metallic: 0.0,
        roughness: 1.0,
    });
    glb.write(out.as_ref())?;
    println!("wrote {out}");
    // `HERO_PARTS=1`: also the body's and the head's triangles alone (`OUT-body.glb`, `OUT-head.glb`), to see whose a
    // piece is.
    if std::env::var_os("HERO_PARTS").is_some() {
        let w_body = w1 as f32 / m.base_color.as_ref().map_or(1, |b| b.width()) as f32;
        for (name, body_side) in [("body", true), ("head", false)] {
            let idx: Vec<u32> = m
                .triangles
                .iter()
                .filter(|t| t.iter().all(|&i| (m.uvs[i as usize][0] < w_body + 1e-4) == body_side))
                .flatten()
                .copied()
                .collect();
            let part = Glb::from_textured(TexturedGlb {
                name: "model",
                positions: &m.positions,
                normals: &m.normals,
                tangents: None,
                uvs: &m.uvs,
                indices: &idx,
                base_color: m.base_color.as_ref().map(png).transpose()?,
                metal_rough: None,
                normal_map: None,
                metallic: 0.0,
                roughness: 1.0,
            });
            let path = out.replace(".glb", &format!("-{name}.glb"));
            part.write(path.as_ref())?;
            println!("wrote {path}");
        }
    }
    Ok(())
}
