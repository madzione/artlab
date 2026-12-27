//! New paint on a model that keeps its mesh (Skins, docs/props-and-painting.md#skins): swap a material's pictures, or
//! write one GLB holding the original paint and every skin, switchable with glTF's
//! `KHR_materials_variants` (Blender, three.js and `<model-viewer>` list them by name).
//!
//! Works on any GLB whose primitives use material 0 (artlab's game-ready LODs, rigs and moves).

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

use crate::glb::{EmbeddedImage, Glb};

pub const VARIANTS: &str = "KHR_materials_variants";

/// The pictures of one paint. The normal map belongs to the shape; a skin may bring its own
/// (re-baked) or keep the model's (None).
#[derive(Clone)]
pub struct Paint {
    pub base: EmbeddedImage,
    pub metal_rough: Option<EmbeddedImage>,
    pub normal: Option<EmbeddedImage>,
}

/// Material 0's texture slots: (pointer inside the material, texture index).
fn slots(material: &Value) -> Vec<(&'static str, u64)> {
    let mut out = Vec::new();
    let pbr = &material["pbrMetallicRoughness"];
    if let Some(t) = pbr.get("baseColorTexture").and_then(|t| t["index"].as_u64()) {
        out.push(("base", t));
    }
    if let Some(t) = pbr.get("metallicRoughnessTexture").and_then(|t| t["index"].as_u64()) {
        out.push(("mr", t));
    }
    if let Some(t) = material.get("normalTexture").and_then(|t| t["index"].as_u64()) {
        out.push(("normal", t));
    }
    out
}

fn array<'a>(json: &'a mut Value, key: &str) -> &'a mut Vec<Value> {
    if !json[key].is_array() {
        json[key] = json!([]);
    }
    json[key].as_array_mut().expect("array")
}

/// Append `bytes` as a new buffer view, then an image and a texture using it (with the sampler of
/// texture `like`). Returns the texture index.
fn add_texture(g: &mut Glb, img: &EmbeddedImage, like: u64) -> usize {
    while !g.bin.len().is_multiple_of(4) {
        g.bin.push(0);
    }
    let view = array(&mut g.json, "bufferViews").len();
    let offset = g.bin.len();
    g.bin.extend_from_slice(&img.bytes);
    array(&mut g.json, "bufferViews").push(json!({"buffer": 0, "byteOffset": offset, "byteLength": img.bytes.len()}));
    let image = array(&mut g.json, "images").len();
    array(&mut g.json, "images").push(json!({"bufferView": view, "mimeType": img.mime}));
    let mut tex = json!({"source": image});
    if let Some(s) = g.json["textures"][like as usize].get("sampler") {
        tex["sampler"] = s.clone();
    }
    array(&mut g.json, "textures").push(tex);
    array(&mut g.json, "textures").len() - 1
}

/// Material 0 with its pictures replaced by `paint`'s (added to `g`), named `name`.
fn painted_material(g: &mut Glb, paint: &Paint, name: &str) -> Result<Value> {
    let mut m = g.json["materials"].get(0).cloned().context("the model has no material")?;
    for (slot, tex) in slots(&m) {
        let img = match slot {
            "base" => Some(&paint.base),
            "mr" => paint.metal_rough.as_ref(),
            _ => paint.normal.as_ref(),
        };
        if let Some(img) = img {
            let t = add_texture(g, img, tex);
            match slot {
                "base" => m["pbrMetallicRoughness"]["baseColorTexture"]["index"] = json!(t),
                "mr" => m["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"] = json!(t),
                _ => m["normalTexture"]["index"] = json!(t),
            }
        }
    }
    m["name"] = json!(name);
    Ok(m)
}

/// The same model with material 0's pictures swapped for `paint`'s. Mesh, skin and moves are kept.
pub fn repaint(glb: &Glb, paint: &Paint) -> Result<Glb> {
    let mut g = glb.clone();
    let m = g.json["materials"].get(0).cloned().context("the model has no material")?;
    for (slot, tex) in slots(&m) {
        let img = match slot {
            "base" => Some(&paint.base),
            "mr" => paint.metal_rough.as_ref(),
            _ => paint.normal.as_ref(),
        };
        let Some(img) = img else { continue };
        let image = g.json["textures"][tex as usize]["source"].as_u64().context("texture without an image")? as usize;
        while !g.bin.len().is_multiple_of(4) {
            g.bin.push(0);
        }
        let view = array(&mut g.json, "bufferViews").len();
        let offset = g.bin.len();
        g.bin.extend_from_slice(&img.bytes);
        array(&mut g.json, "bufferViews").push(json!({"buffer": 0, "byteOffset": offset, "byteLength": img.bytes.len()}));
        g.json["images"][image] = json!({"bufferView": view, "mimeType": img.mime});
    }
    g.repack()?;
    Ok(g)
}

/// One file with the original paint (`original` is its name in the variant list) and every
/// skin: each primitive on material 0 maps variant k to skin k's material.
pub fn with_variants(glb: &Glb, original: &str, skins: &[(String, Paint)]) -> Result<Glb> {
    ensure!(!glb.json["extensionsUsed"].as_array().is_some_and(|e| e.iter().any(|x| x == VARIANTS)), "the model already has variants");
    let mut g = glb.clone();
    let mut names = vec![original.to_string()];
    let mut mats = vec![0usize];
    for (name, paint) in skins {
        let m = painted_material(&mut g, paint, name)?;
        array(&mut g.json, "materials").push(m);
        mats.push(array(&mut g.json, "materials").len() - 1);
        names.push(name.clone());
    }
    let mappings: Vec<Value> = mats.iter().enumerate().map(|(v, &m)| json!({"material": m, "variants": [v]})).collect();
    let meshes = g.json["meshes"].as_array_mut().context("the model has no meshes")?;
    for mesh in meshes {
        for p in mesh["primitives"].as_array_mut().into_iter().flatten() {
            if p.get("material").and_then(|m| m.as_u64()).unwrap_or(0) == 0 {
                p["extensions"][VARIANTS] = json!({"mappings": mappings});
            }
        }
    }
    g.json["extensions"][VARIANTS] = json!({"variants": names.iter().map(|n| json!({"name": n})).collect::<Vec<_>>()});
    array(&mut g.json, "extensionsUsed").push(json!(VARIANTS));
    g.repack()?;
    Ok(g)
}

impl Glb {
    /// Rebuild the binary chunk from the buffer views still in use (by accessors and images), in
    /// order, dropping the rest (swapped-out pictures).
    pub fn repack(&mut self) -> Result<()> {
        let views = self.json["bufferViews"].as_array().cloned().unwrap_or_default();
        let mut used = vec![false; views.len()];
        for key in ["accessors", "images"] {
            for x in self.json[key].as_array().into_iter().flatten() {
                if let Some(v) = x.get("bufferView").and_then(|v| v.as_u64()).map(|v| v as usize) {
                    anyhow::ensure!(v < views.len(), "bufferView {v} out of range ({} views)", views.len());
                    used[v] = true;
                }
            }
        }
        let mut new_index = vec![usize::MAX; views.len()];
        let mut new_views = Vec::new();
        let mut bin = Vec::new();
        for (i, v) in views.iter().enumerate() {
            if !used[i] {
                continue;
            }
            let off = v.get("byteOffset").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            let len = v["byteLength"].as_u64().context("bufferView length")? as usize;
            let end = off.checked_add(len).context("bufferView range overflow")?;
            let bytes = self.bin.get(off..end).context("bufferView past the buffer")?;
            while !bin.len().is_multiple_of(4) {
                bin.push(0);
            }
            let mut nv = v.clone();
            nv["byteOffset"] = json!(bin.len());
            bin.extend_from_slice(bytes);
            new_index[i] = new_views.len();
            new_views.push(nv);
        }
        for key in ["accessors", "images"] {
            for x in self.json[key].as_array_mut().into_iter().flatten() {
                if let Some(v) = x.get("bufferView").and_then(|v| v.as_u64()).map(|v| v as usize) {
                    anyhow::ensure!(v < new_index.len(), "bufferView {v} out of range");
                    x["bufferView"] = json!(new_index[v]);
                }
            }
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        self.json["bufferViews"] = json!(new_views);
        self.json["buffers"] = json!([{"byteLength": bin.len()}]);
        self.bin = bin;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb::TexturedGlb;

    fn img(c: u8) -> EmbeddedImage {
        let mut out = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(4, 4, image::Rgb([c, c, c])).write_to(&mut out, image::ImageFormat::Png).unwrap();
        EmbeddedImage { bytes: out.into_inner(), mime: "image/png" }
    }

    fn model() -> Glb {
        Glb::from_textured(TexturedGlb {
            name: "m",
            positions: &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: &[[0.0, 0.0, 1.0]; 3],
            tangents: None,
            uvs: &[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            indices: &[0, 1, 2],
            base_color: Some(img(10)),
            metal_rough: Some(img(20)),
            normal_map: Some(img(30)),
            metallic: 0.0,
            roughness: 1.0,
        })
    }

    #[test]
    fn repaint_swaps_pictures_and_keeps_the_mesh() {
        let g = model();
        let r = repaint(&g, &Paint { base: img(200), metal_rough: None, normal: None }).unwrap();
        let back = Glb::parse(&r.to_bytes().unwrap()).unwrap();
        assert_eq!(back.textured_mesh().unwrap().positions, g.textured_mesh().unwrap().positions);
        let base = back.textured_mesh().unwrap().base_color.unwrap();
        assert_eq!(base.get_pixel(0, 0).0[0], 200);
        // The metal-roughness and normal pictures stay; the old base picture is gone from the file.
        assert_eq!(back.json["images"].as_array().unwrap().len(), 3);
        assert_eq!(back.json["bufferViews"].as_array().unwrap().len(), 4 + 3);
        assert_eq!(back.material_images().unwrap().metal_rough.unwrap().bytes, g.material_images().unwrap().metal_rough.unwrap().bytes);
    }

    #[test]
    fn variants_list_the_original_and_every_skin() {
        let g = model();
        let skins = vec![
            ("Gold".to_string(), Paint { base: img(100), metal_rough: Some(img(110)), normal: None }),
            ("Red".to_string(), Paint { base: img(150), metal_rough: None, normal: None }),
        ];
        let v = Glb::parse(&with_variants(&g, "Original", &skins).unwrap().to_bytes().unwrap()).unwrap();
        let names: Vec<&str> =
            v.json["extensions"][VARIANTS]["variants"].as_array().unwrap().iter().map(|x| x["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["Original", "Gold", "Red"]);
        assert_eq!(v.json["materials"].as_array().unwrap().len(), 3);
        let maps = &v.json["meshes"][0]["primitives"][0]["extensions"][VARIANTS]["mappings"];
        assert_eq!(maps[2]["material"], 2);
        // The Red skin kept the original metal-roughness texture.
        assert_eq!(
            v.json["materials"][2]["pbrMetallicRoughness"]["metallicRoughnessTexture"],
            v.json["materials"][0]["pbrMetallicRoughness"]["metallicRoughnessTexture"]
        );
        assert!(with_variants(&v, "x", &skins).is_err());
    }
}
