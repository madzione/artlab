//! Make a GLB's textures core glTF. pixal3d.cpp writes lossy WebP behind a *required*
//! `EXT_texture_webp`, which many readers refuse (Bevy, USD converters, Roblox). Re-encoding to
//! JPEG (or PNG where alpha is used) is core glTF and
//! survives every converter on the way to a game engine.

use std::io::Cursor;

use anyhow::{Context, Result};
use image::{DynamicImage, ImageFormat};
use serde_json::Value;

use crate::glb::Glb;

const WEBP_EXT: &str = "EXT_texture_webp";

fn has_alpha(img: &DynamicImage) -> bool {
    img.color().has_alpha() && img.to_rgba8().pixels().any(|p| p.0[3] < 250)
}

fn encode(img: &DynamicImage, jpeg_quality: u8) -> Result<(Vec<u8>, &'static str)> {
    let mut out = Cursor::new(Vec::new());
    if has_alpha(img) {
        img.write_to(&mut out, ImageFormat::Png)?;
        Ok((out.into_inner(), "image/png"))
    } else {
        let rgb = img.to_rgb8();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, jpeg_quality).encode_image(&rgb)?;
        Ok((out.into_inner(), "image/jpeg"))
    }
}

/// Slice of the BIN chunk a bufferView covers.
pub(crate) fn view_bytes<'a>(glb: &'a Glb, view: &Value) -> Result<&'a [u8]> {
    let off = view.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let len = view.get("byteLength").and_then(|v| v.as_u64()).context("bufferView without byteLength")? as usize;
    glb.bin.get(off..off + len).context("bufferView past the end of the buffer")
}

/// Re-encode every WebP image as JPEG/PNG and drop `EXT_texture_webp`. Returns how many images
/// changed. Rebuilds the binary chunk (bufferViews are repacked in order, 4-byte aligned).
pub fn webp_to_core(glb: &mut Glb, jpeg_quality: u8) -> Result<usize> {
    let images = glb.json.get("images").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let views = glb.json.get("bufferViews").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    // New bytes per bufferView index, for the images we re-encode.
    let mut replaced: std::collections::HashMap<usize, Vec<u8>> = Default::default();
    let mut new_mime: Vec<(usize, &'static str)> = Vec::new();
    for (i, img) in images.iter().enumerate() {
        if img.get("mimeType").and_then(|m| m.as_str()) != Some("image/webp") {
            continue;
        }
        let Some(v) = img.get("bufferView").and_then(|v| v.as_u64()).map(|v| v as usize) else { continue };
        let bytes = view_bytes(glb, views.get(v).context("image bufferView out of range")?)?;
        let decoded = image::load_from_memory_with_format(bytes, ImageFormat::WebP).with_context(|| format!("decoding image {i}"))?;
        let (enc, mime) = encode(&decoded, jpeg_quality)?;
        replaced.insert(v, enc);
        new_mime.push((i, mime));
    }

    // Textures: point `source` at the image the extension named, drop the extension.
    if let Some(textures) = glb.json.get_mut("textures").and_then(|v| v.as_array_mut()) {
        for t in textures {
            let src = t.get("extensions").and_then(|e| e.get(WEBP_EXT)).and_then(|e| e.get("source")).cloned();
            if let Some(src) = src {
                t["source"] = src;
            }
            if let Some(ext) = t.get_mut("extensions").and_then(|e| e.as_object_mut()) {
                ext.remove(WEBP_EXT);
                if ext.is_empty() {
                    t.as_object_mut().unwrap().remove("extensions");
                }
            }
        }
    }
    for key in ["extensionsUsed", "extensionsRequired"] {
        if let Some(list) = glb.json.get_mut(key).and_then(|v| v.as_array_mut()) {
            list.retain(|x| x.as_str() != Some(WEBP_EXT));
            if list.is_empty() {
                glb.json.as_object_mut().unwrap().remove(key);
            }
        }
    }
    if replaced.is_empty() {
        return Ok(0);
    }
    for (i, mime) in &new_mime {
        glb.json["images"][*i]["mimeType"] = Value::String((*mime).into());
    }

    repack(glb, &replaced)?;
    Ok(new_mime.len())
}

/// Rebuild the binary chunk with some bufferViews' bytes swapped; every view is re-laid out in order,
/// 4-byte aligned.
pub(crate) fn repack(glb: &mut Glb, replaced: &std::collections::HashMap<usize, Vec<u8>>) -> Result<()> {
    let views = glb.json.get("bufferViews").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut bin = Vec::with_capacity(glb.bin.len());
    let mut new_views = views.clone();
    for (i, v) in views.iter().enumerate() {
        let bytes: Vec<u8> = match replaced.get(&i) {
            Some(b) => b.clone(),
            None => view_bytes(glb, v)?.to_vec(),
        };
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        new_views[i]["byteOffset"] = Value::from(bin.len());
        new_views[i]["byteLength"] = Value::from(bytes.len());
        new_views[i]["buffer"] = Value::from(0);
        bin.extend_from_slice(&bytes);
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    glb.json["bufferViews"] = Value::Array(new_views);
    if let Some(b) = glb.json.get_mut("buffers").and_then(|b| b.get_mut(0)) {
        b["byteLength"] = Value::from(bin.len());
    }
    glb.bin = bin;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb::tests::triangle;
    use image::{Rgba, RgbaImage};

    fn webp(pixel: [u8; 4]) -> Vec<u8> {
        let img = RgbaImage::from_pixel(8, 8, Rgba(pixel));
        let mut out = Cursor::new(Vec::new());
        DynamicImage::ImageRgba8(img).write_to(&mut out, ImageFormat::WebP).unwrap();
        out.into_inner()
    }

    /// The test triangle plus two WebP images the way pixal3d.cpp writes them.
    fn with_webp() -> Glb {
        let mut g = triangle();
        let opaque = webp([200, 100, 50, 255]);
        let clear = webp([0, 0, 0, 0]);
        let mut views = g.json["bufferViews"].as_array().unwrap().clone();
        for bytes in [&opaque, &clear] {
            while g.bin.len() % 4 != 0 {
                g.bin.push(0);
            }
            views.push(serde_json::json!({"buffer": 0, "byteOffset": g.bin.len(), "byteLength": bytes.len()}));
            g.bin.extend_from_slice(bytes);
        }
        g.json["bufferViews"] = Value::Array(views);
        g.json["buffers"][0]["byteLength"] = Value::from(g.bin.len());
        g.json["images"] = serde_json::json!([{"bufferView": 2, "mimeType": "image/webp"}, {"bufferView": 3, "mimeType": "image/webp"}]);
        g.json["textures"] = serde_json::json!([
            {"extensions": {"EXT_texture_webp": {"source": 0}}},
            {"extensions": {"EXT_texture_webp": {"source": 1}}}
        ]);
        g.json["extensionsUsed"] = serde_json::json!(["EXT_texture_webp"]);
        g.json["extensionsRequired"] = serde_json::json!(["EXT_texture_webp"]);
        g
    }

    #[test]
    fn converts_and_keeps_geometry() {
        let mut g = with_webp();
        assert_eq!(webp_to_core(&mut g, 90).unwrap(), 2);
        let back = Glb::parse(&g.to_bytes().unwrap()).unwrap();
        assert_eq!(back.json["images"][0]["mimeType"], "image/jpeg");
        assert_eq!(back.json["images"][1]["mimeType"], "image/png");
        assert_eq!(back.json["textures"][1]["source"], 1);
        assert!(back.json["textures"][0].get("extensions").is_none());
        assert!(back.json.get("extensionsRequired").is_none());
        assert_eq!(back.read_vec3(0).unwrap()[1], [1.0, 0.0, 0.0]);
        let v = &back.json["bufferViews"][2];
        let (o, l) = (v["byteOffset"].as_u64().unwrap() as usize, v["byteLength"].as_u64().unwrap() as usize);
        let px = image::load_from_memory(&back.bin[o..o + l]).unwrap().to_rgb8();
        let p = px.get_pixel(4, 4).0;
        assert!((p[0] as i32 - 200).abs() < 8 && (p[1] as i32 - 100).abs() < 8);
        // Running again changes nothing.
        assert_eq!(webp_to_core(&mut g, 90).unwrap(), 0);
    }
}
