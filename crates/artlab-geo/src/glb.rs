//! A minimal GLB container: JSON chunk as a `serde_json::Value`, BIN chunk as bytes.
//! Edits are done in place on the binary buffer, so textures, materials and every byte we
//! don't touch are kept exactly as the engine wrote them.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

const MAGIC: u32 = 0x4654_6C67; // "glTF"
const CHUNK_JSON: u32 = 0x4E4F_534A;
const CHUNK_BIN: u32 = 0x004E_4942;

pub const FLOAT: u64 = 5126;

#[derive(Debug, Clone)]
pub struct Glb {
    pub json: Value,
    pub bin: Vec<u8>,
}

fn u32_at(b: &[u8], at: usize) -> Result<u32> {
    let s = b.get(at..at + 4).context("GLB truncated")?;
    Ok(u32::from_le_bytes(s.try_into().unwrap()))
}

impl Glb {
    pub fn parse(data: &[u8]) -> Result<Self> {
        ensure!(u32_at(data, 0)? == MAGIC, "not a GLB file");
        ensure!(u32_at(data, 4)? == 2, "only glTF 2.0 GLBs are supported");
        let total = u32_at(data, 8)? as usize;
        ensure!(total <= data.len(), "GLB length field past end of file");
        let mut at = 12;
        let mut json = None;
        let mut bin = Vec::new();
        while at + 8 <= total {
            let len = u32_at(data, at)? as usize;
            let kind = u32_at(data, at + 4)?;
            let body = data.get(at + 8..at + 8 + len).context("GLB chunk past end of file")?;
            match kind {
                CHUNK_JSON => json = Some(serde_json::from_slice(body).context("GLB JSON chunk")?),
                CHUNK_BIN if bin.is_empty() => bin = body.to_vec(),
                _ => {}
            }
            at += 8 + len;
        }
        Ok(Self { json: json.context("GLB has no JSON chunk")?, bin })
    }

    pub fn read(path: &std::path::Path) -> Result<Self> {
        Self::parse(&std::fs::read(path).with_context(|| format!("reading {}", path.display()))?)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut json = serde_json::to_vec(&self.json)?;
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let mut bin = self.bin.clone();
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let total = 12 + 8 + json.len() + if bin.is_empty() { 0 } else { 8 + bin.len() };
        let mut out = Vec::with_capacity(total);
        for v in [MAGIC, 2, total as u32, json.len() as u32, CHUNK_JSON] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&json);
        if !bin.is_empty() {
            out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
            out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
            out.extend_from_slice(&bin);
        }
        Ok(out)
    }

    pub fn write(&self, path: &std::path::Path) -> Result<()> {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let tmp = path.with_extension(format!("glb.{}-{}.tmp", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        let res = std::fs::write(&tmp, self.to_bytes()?).and_then(|_| std::fs::rename(&tmp, path));
        if let Err(e) = res {
            std::fs::remove_file(&tmp).ok();
            return Err(e.into());
        }
        Ok(())
    }

    fn arr(&self, key: &str) -> &[Value] {
        self.json.get(key).and_then(|v| v.as_array()).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Byte offset, count and stride of a plain (non-sparse) float VEC3/VEC4 accessor in the BIN chunk.
    pub fn float_rows(&self, accessor: usize, components: usize) -> Result<(usize, usize, usize)> {
        let a = self.arr("accessors").get(accessor).context("accessor index out of range")?;
        ensure!(a.get("componentType").and_then(|v| v.as_u64()) == Some(FLOAT), "accessor {accessor} is not float");
        ensure!(a.get("sparse").is_none(), "sparse accessors are not supported");
        let want = match components {
            3 => "VEC3",
            4 => "VEC4",
            _ => bail!("unsupported component count"),
        };
        ensure!(a.get("type").and_then(|v| v.as_str()) == Some(want), "accessor {accessor} is not {want}");
        let count = a.get("count").and_then(|v| v.as_u64()).context("accessor count")? as usize;
        let view_i = a.get("bufferView").and_then(|v| v.as_u64()).context("accessor has no bufferView")? as usize;
        let view = self.arr("bufferViews").get(view_i).context("bufferView out of range")?;
        ensure!(view.get("buffer").and_then(|v| v.as_u64()).unwrap_or(0) == 0, "only buffer 0 (the BIN chunk) is supported");
        let elem_bytes = components.checked_mul(4).context("accessor width overflow")?;
        let stride = view.get("byteStride").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(elem_bytes);
        let view_off = view.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let view_len = view.get("byteLength").and_then(|v| v.as_u64()).context("bufferView byteLength")? as usize;
        let view_end = view_off.checked_add(view_len).context("bufferView range overflow")?;
        ensure!(view_end <= self.bin.len(), "bufferView {view_i} runs past the buffer");
        let start =
            view_off.checked_add(a.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize).context("accessor offset overflow")?;
        if count > 0 {
            let end = count
                .checked_sub(1)
                .and_then(|n| n.checked_mul(stride))
                .and_then(|s| start.checked_add(s))
                .and_then(|o| o.checked_add(elem_bytes))
                .context("accessor range overflow")?;
            ensure!(end <= view_end, "accessor {accessor} runs past its bufferView");
        }
        Ok((start, count, stride))
    }

    pub fn read_vec3(&self, accessor: usize) -> Result<Vec<[f32; 3]>> {
        let (start, count, stride) = self.float_rows(accessor, 3)?;
        Ok((0..count)
            .map(|i| {
                let o = start + i * stride;
                let f = |k: usize| f32::from_le_bytes(self.bin[o + 4 * k..o + 4 * k + 4].try_into().unwrap());
                [f(0), f(1), f(2)]
            })
            .collect())
    }

    /// Rewrite the first 3 floats of every row of a float VEC3/VEC4 accessor in place.
    pub fn map_rows(&mut self, accessor: usize, components: usize, mut f: impl FnMut([f32; 3]) -> [f32; 3]) -> Result<()> {
        let (start, count, stride) = self.float_rows(accessor, components)?;
        for i in 0..count {
            let o = start + i * stride;
            let get = |b: &[u8], k: usize| f32::from_le_bytes(b[o + 4 * k..o + 4 * k + 4].try_into().unwrap());
            let v = f([get(&self.bin, 0), get(&self.bin, 1), get(&self.bin, 2)]);
            for (k, x) in v.iter().enumerate() {
                self.bin[o + 4 * k..o + 4 * k + 4].copy_from_slice(&x.to_le_bytes());
            }
        }
        Ok(())
    }

    /// Every (mesh, primitive) attribute accessor named `name`.
    pub fn attribute_accessors(&self, name: &str) -> Vec<usize> {
        let mut out = Vec::new();
        for m in self.arr("meshes") {
            for p in m.get("primitives").and_then(|v| v.as_array()).map(|v| v.as_slice()).unwrap_or(&[]) {
                if let Some(i) = p.get("attributes").and_then(|a| a.get(name)).and_then(|v| v.as_u64())
                    && !out.contains(&(i as usize))
                {
                    out.push(i as usize);
                }
            }
        }
        out
    }

    /// Recompute an accessor's `min`/`max` from its data (glTF requires them on POSITION).
    pub fn refresh_bounds(&mut self, accessor: usize) -> Result<()> {
        let rows = self.read_vec3(accessor)?;
        let (lo, hi) = if rows.is_empty() {
            ([0.0f32; 3], [0.0f32; 3])
        } else {
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];
            for r in &rows {
                for k in 0..3 {
                    lo[k] = lo[k].min(r[k]);
                    hi[k] = hi[k].max(r[k]);
                }
            }
            (lo, hi)
        };
        if let Some(a) = self.json.get_mut("accessors").and_then(|v| v.get_mut(accessor))
            && lo.iter().chain(&hi).all(|x| x.is_finite())
        {
            a["min"] = serde_json::json!(lo);
            a["max"] = serde_json::json!(hi);
        }
        Ok(())
    }

    /// Bounds over every POSITION accessor: (min, max).
    pub fn bounds(&self) -> Result<([f32; 3], [f32; 3])> {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for i in self.attribute_accessors("POSITION") {
            for r in self.read_vec3(i)? {
                for k in 0..3 {
                    lo[k] = lo[k].min(r[k]);
                    hi[k] = hi[k].max(r[k]);
                }
            }
        }
        ensure!(lo[0].is_finite(), "GLB has no positions");
        Ok((lo, hi))
    }

    /// Triangle count over all indexed primitives (non-indexed ones count vertices / 3).
    pub fn triangles(&self) -> usize {
        let accessors = self.arr("accessors");
        let count = |i: u64| accessors.get(i as usize).and_then(|a| a.get("count")).and_then(|c| c.as_u64()).unwrap_or(0);
        let mut n = 0;
        for m in self.arr("meshes") {
            for p in m.get("primitives").and_then(|v| v.as_array()).map(|v| v.as_slice()).unwrap_or(&[]) {
                if let Some(i) = p.get("indices").and_then(|v| v.as_u64()) {
                    n += count(i) / 3;
                } else if let Some(i) = p.get("attributes").and_then(|a| a.get("POSITION")).and_then(|v| v.as_u64()) {
                    n += count(i) / 3;
                }
            }
        }
        n as usize
    }

    pub fn has_node_transforms(&self) -> bool {
        self.arr("nodes").iter().any(|n| ["matrix", "translation", "rotation", "scale"].iter().any(|k| n.get(k).is_some()))
    }

    /// Stamp `asset.generator` and an `asset.extras` key, keeping any extras already there.
    pub fn stamp(&mut self, generator: &str, extras: &[(&str, Value)]) {
        let asset = self.json.as_object_mut().map(|o| o.entry("asset").or_insert_with(|| serde_json::json!({"version": "2.0"})));
        if let Some(asset) = asset {
            asset["generator"] = Value::String(generator.into());
            if !asset.get("extras").is_some_and(|e| e.is_object()) {
                asset["extras"] = serde_json::json!({});
            }
            for (k, v) in extras {
                asset["extras"][*k] = v.clone();
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A one-triangle GLB with POSITION + NORMAL, for tests.
    pub fn triangle() -> Glb {
        let pos: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let nrm: [[f32; 3]; 3] = [[0.0, 0.0, 1.0]; 3];
        let mut bin = Vec::new();
        for v in pos.iter().chain(nrm.iter()) {
            for x in v {
                bin.extend_from_slice(&x.to_le_bytes());
            }
        }
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 36}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}}]}],
            "nodes": [{"mesh": 0}],
            "scenes": [{"nodes": [0]}]
        });
        Glb { json, bin }
    }

    #[test]
    fn round_trip() {
        let g = triangle();
        let back = Glb::parse(&g.to_bytes().unwrap()).unwrap();
        assert_eq!(back.read_vec3(0).unwrap()[1], [1.0, 0.0, 0.0]);
        assert_eq!(back.triangles(), 1);
        assert_eq!(back.bounds().unwrap(), ([0.0, 0.0, 0.0], [1.0, 1.0, 0.0]));
        assert!(Glb::parse(b"nope").is_err());
    }

    #[test]
    fn stamp_keeps_extras() {
        let mut g = triangle();
        g.json["asset"]["extras"] = serde_json::json!({"keep": 1});
        g.stamp("artlab", &[("artlab_frame", serde_json::json!("y-up"))]);
        assert_eq!(g.json["asset"]["extras"]["keep"], 1);
        assert_eq!(g.json["asset"]["generator"], "artlab");
    }
}

/// One texture to embed: encoded bytes and their MIME type.
#[derive(Clone)]
pub struct EmbeddedImage {
    pub bytes: Vec<u8>,
    pub mime: &'static str,
}

/// Everything needed to write a single textured mesh as a GLB.
pub struct TexturedGlb<'a> {
    pub name: &'a str,
    pub positions: &'a [[f32; 3]],
    pub normals: &'a [[f32; 3]],
    pub tangents: Option<&'a [[f32; 4]]>,
    pub uvs: &'a [[f32; 2]],
    pub indices: &'a [u32],
    pub base_color: Option<EmbeddedImage>,
    pub metal_rough: Option<EmbeddedImage>,
    pub normal_map: Option<EmbeddedImage>,
    /// Used when there is no metal-roughness map.
    pub metallic: f32,
    pub roughness: f32,
}

impl Glb {
    pub fn from_textured(t: TexturedGlb) -> Glb {
        use serde_json::json;
        let mut bin: Vec<u8> = Vec::new();
        let mut views = Vec::new();
        let mut push = |bin: &mut Vec<u8>, bytes: &[u8], target: Option<u64>| -> usize {
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let mut v = json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": bytes.len()});
            if let Some(tg) = target {
                v["target"] = json!(tg);
            }
            bin.extend_from_slice(bytes);
            views.push(v);
            views.len() - 1
        };
        let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut accessors = Vec::new();
        let (lo, hi) = if t.positions.is_empty() {
            ([0.0f32; 3], [0.0f32; 3])
        } else {
            let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
            for p in t.positions {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
            (lo, hi)
        };
        let n = t.positions.len();
        let pv = push(&mut bin, &f32s(&t.positions.concat()), Some(34962));
        let mut pos_acc = json!({"bufferView": pv, "componentType": FLOAT, "count": n, "type": "VEC3"});
        if lo.iter().chain(&hi).all(|x| x.is_finite()) {
            pos_acc["min"] = json!(lo);
            pos_acc["max"] = json!(hi);
        }
        accessors.push(pos_acc);
        let nv = push(&mut bin, &f32s(&t.normals.concat()), Some(34962));
        accessors.push(json!({"bufferView": nv, "componentType": FLOAT, "count": n, "type": "VEC3"}));
        let uv = push(&mut bin, &f32s(&t.uvs.concat()), Some(34962));
        accessors.push(json!({"bufferView": uv, "componentType": FLOAT, "count": n, "type": "VEC2"}));
        let mut attributes = json!({"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2});
        if let Some(tan) = t.tangents {
            let tv = push(&mut bin, &f32s(&tan.concat()), Some(34962));
            accessors.push(json!({"bufferView": tv, "componentType": FLOAT, "count": n, "type": "VEC4"}));
            attributes["TANGENT"] = json!(accessors.len() - 1);
        }
        let idx_bytes: Vec<u8> = t.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let iv = push(&mut bin, &idx_bytes, Some(34963));
        accessors.push(json!({"bufferView": iv, "componentType": 5125, "count": t.indices.len(), "type": "SCALAR"}));
        let indices_acc = accessors.len() - 1;

        let mut images = Vec::new();
        let mut textures = Vec::new();
        let mut add_image = |bin: &mut Vec<u8>, img: EmbeddedImage| -> usize {
            let v = push(bin, &img.bytes, None);
            images.push(json!({"bufferView": v, "mimeType": img.mime}));
            textures.push(json!({"source": images.len() - 1, "sampler": 0}));
            textures.len() - 1
        };
        let mut pbr = json!({"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": t.metallic, "roughnessFactor": t.roughness});
        let mut material = json!({"name": format!("{}_material", t.name), "doubleSided": false});
        if let Some(img) = t.base_color {
            pbr["baseColorTexture"] = json!({"index": add_image(&mut bin, img)});
        }
        if let Some(img) = t.metal_rough {
            pbr["metallicRoughnessTexture"] = json!({"index": add_image(&mut bin, img)});
            pbr["metallicFactor"] = json!(1.0);
            pbr["roughnessFactor"] = json!(1.0);
        }
        if let Some(img) = t.normal_map {
            material["normalTexture"] = json!({"index": add_image(&mut bin, img)});
        }
        material["pbrMetallicRoughness"] = pbr;
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let mut json = json!({
            "asset": {"version": "2.0", "generator": concat!("artlab ", env!("CARGO_PKG_VERSION"))},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "name": t.name}],
            "meshes": [{"name": t.name, "primitives": [{"attributes": attributes, "indices": indices_acc, "material": 0}]}],
            "materials": [material],
            "accessors": accessors,
            "bufferViews": views,
            "buffers": [{"byteLength": bin.len()}],
        });
        if !images.is_empty() {
            json["images"] = json!(images);
            json["textures"] = json!(textures);
            json["samplers"] = json!([{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]);
        }
        Glb { json, bin }
    }

    /// Several GLBs as one, each part its own node and mesh with its own materials and images
    /// (a prop sheet's lineup, docs/props-and-painting.md#prop-sheets). Parts must not use node transforms.
    pub fn join(parts: &[(&str, &Glb)]) -> Result<Glb> {
        use serde_json::json;
        let mut bin: Vec<u8> = Vec::new();
        let mut out: serde_json::Map<String, Value> = serde_json::Map::new();
        for key in ["bufferViews", "accessors", "images", "textures", "samplers", "materials", "meshes", "nodes"] {
            out.insert(key.into(), json!([]));
        }
        let mut used: Vec<Value> = Vec::new();
        let len = |out: &serde_json::Map<String, Value>, k: &str| out[k].as_array().map(|a| a.len()).unwrap_or(0) as u64;
        // Shift every `key` index found under `v` by `by` (glTF's texture-info objects carry `index`).
        fn shift(v: &mut Value, key: &str, by: u64) {
            match v {
                Value::Object(m) => {
                    for (k, x) in m.iter_mut() {
                        if k == key {
                            if let Some(i) = x.as_u64() {
                                *x = json!(i + by);
                            }
                        } else {
                            shift(x, key, by);
                        }
                    }
                }
                Value::Array(a) => a.iter_mut().for_each(|x| shift(x, key, by)),
                _ => {}
            }
        }
        for (name, g) in parts {
            ensure!(!g.has_node_transforms(), "{name}: node transforms can't be joined");
            let base: Vec<u64> =
                ["bufferViews", "accessors", "images", "textures", "samplers", "materials"].iter().map(|k| len(&out, k)).collect();
            while !bin.len().is_multiple_of(4) {
                bin.push(0);
            }
            let offset = bin.len() as u64;
            bin.extend_from_slice(&g.bin);
            let arr = |k: &str| g.json.get(k).and_then(|v| v.as_array()).cloned().unwrap_or_default();
            for mut v in arr("bufferViews") {
                v["buffer"] = json!(0);
                v["byteOffset"] = json!(v.get("byteOffset").and_then(|o| o.as_u64()).unwrap_or(0) + offset);
                out["bufferViews"].as_array_mut().unwrap().push(v);
            }
            for mut a in arr("accessors") {
                if let Some(bv) = a.get("bufferView").and_then(|v| v.as_u64()) {
                    a["bufferView"] = json!(bv + base[0]);
                }
                out["accessors"].as_array_mut().unwrap().push(a);
            }
            for mut im in arr("images") {
                if let Some(bv) = im.get("bufferView").and_then(|v| v.as_u64()) {
                    im["bufferView"] = json!(bv + base[0]);
                }
                out["images"].as_array_mut().unwrap().push(im);
            }
            for mut t in arr("textures") {
                shift(&mut t, "source", base[2]);
                if let Some(s) = t.get("sampler").and_then(|v| v.as_u64()) {
                    t["sampler"] = json!(s + base[4]);
                }
                out["textures"].as_array_mut().unwrap().push(t);
            }
            for s in arr("samplers") {
                out["samplers"].as_array_mut().unwrap().push(s);
            }
            for mut m in arr("materials") {
                shift(&mut m, "index", base[3]);
                out["materials"].as_array_mut().unwrap().push(m);
            }
            let mut primitives = Vec::new();
            for mesh in arr("meshes") {
                for mut p in mesh["primitives"].as_array().cloned().unwrap_or_default() {
                    if let Some(attrs) = p["attributes"].as_object_mut() {
                        for v in attrs.values_mut() {
                            *v = json!(v.as_u64().unwrap_or(0) + base[1]);
                        }
                    }
                    if let Some(i) = p.get("indices").and_then(|v| v.as_u64()) {
                        p["indices"] = json!(i + base[1]);
                    }
                    if let Some(m) = p.get("material").and_then(|v| v.as_u64()) {
                        p["material"] = json!(m + base[5]);
                    }
                    primitives.push(p);
                }
            }
            let mesh_index = len(&out, "meshes");
            out["meshes"].as_array_mut().unwrap().push(json!({"name": name, "primitives": primitives}));
            out["nodes"].as_array_mut().unwrap().push(json!({"name": name, "mesh": mesh_index}));
            for e in arr("extensionsUsed") {
                if !used.contains(&e) {
                    used.push(e);
                }
            }
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let nodes: Vec<usize> = (0..parts.len()).collect();
        out.insert("asset".into(), json!({"version": "2.0", "generator": concat!("artlab ", env!("CARGO_PKG_VERSION"))}));
        out.insert("scene".into(), json!(0));
        out.insert("scenes".into(), json!([{"nodes": nodes}]));
        out.insert("buffers".into(), json!([{"byteLength": bin.len()}]));
        for key in ["images", "textures", "samplers"] {
            if out[key].as_array().is_some_and(|a| a.is_empty()) {
                out.remove(key);
            }
        }
        if !used.is_empty() {
            out.insert("extensionsUsed".into(), json!(used));
        }
        Ok(Glb { json: Value::Object(out), bin })
    }
}

#[cfg(test)]
mod writer_tests {
    use super::*;

    #[test]
    fn writes_a_readable_textured_glb() {
        let img = image::RgbaImage::from_pixel(4, 4, image::Rgba([10, 20, 30, 255]));
        let mut png = std::io::Cursor::new(Vec::new());
        img.write_to(&mut png, image::ImageFormat::Png).unwrap();
        let g = Glb::from_textured(TexturedGlb {
            name: "t",
            positions: &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            normals: &[[0., 0., 1.]; 3],
            tangents: Some(&[[1., 0., 0., 1.]; 3]),
            uvs: &[[0., 0.], [1., 0.], [0., 1.]],
            indices: &[0, 1, 2],
            base_color: Some(EmbeddedImage { bytes: png.into_inner(), mime: "image/png" }),
            metal_rough: None,
            normal_map: None,
            metallic: 0.0,
            roughness: 0.8,
        });
        let back = Glb::parse(&g.to_bytes().unwrap()).unwrap();
        assert_eq!(back.triangles(), 1);
        let m = back.textured_mesh().unwrap();
        assert_eq!(m.uvs[1], [1.0, 0.0]);
        assert_eq!(m.base_color.unwrap().get_pixel(0, 0).0, [10, 20, 30, 255]);
    }
}

#[cfg(test)]
mod join_tests {
    use super::*;

    fn textured(x: f32, rgb: [u8; 3]) -> Glb {
        let img = image::RgbaImage::from_pixel(2, 2, image::Rgba([rgb[0], rgb[1], rgb[2], 255]));
        let mut png = std::io::Cursor::new(Vec::new());
        img.write_to(&mut png, image::ImageFormat::Png).unwrap();
        Glb::from_textured(TexturedGlb {
            name: "p",
            positions: &[[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]],
            normals: &[[0., 0., 1.]; 3],
            tangents: None,
            uvs: &[[0., 0.], [1., 0.], [0., 1.]],
            indices: &[0, 1, 2],
            base_color: Some(EmbeddedImage { bytes: png.into_inner(), mime: "image/png" }),
            metal_rough: None,
            normal_map: None,
            metallic: 0.0,
            roughness: 0.8,
        })
    }

    #[test]
    fn joined_parts_keep_their_own_materials() {
        let (a, b) = (textured(0.0, [255, 0, 0]), textured(5.0, [0, 0, 255]));
        let j = Glb::parse(&Glb::join(&[("a", &a), ("b", &b)]).unwrap().to_bytes().unwrap()).unwrap();
        assert_eq!(j.triangles(), 2);
        assert_eq!(j.json["nodes"].as_array().unwrap().len(), 2);
        let mat_b = j.json["meshes"][1]["primitives"][0]["material"].as_u64().unwrap();
        let tex_b = j.json["materials"][mat_b as usize]["pbrMetallicRoughness"]["baseColorTexture"]["index"].as_u64().unwrap();
        assert_eq!(j.image_of_texture_for_test(tex_b).get_pixel(0, 0).0, [0, 0, 255, 255]);
        let pos = j.read_vec3(j.json["meshes"][1]["primitives"][0]["attributes"]["POSITION"].as_u64().unwrap() as usize).unwrap();
        assert_eq!(pos[0], [5.0, 0.0, 0.0]);
        assert_eq!(j.bounds().unwrap().1[0], 6.0);
    }

    #[test]
    fn handles_cyclic_nodes_and_rejects_oob_accessors() {
        let mut g = textured(0.0, [255, 0, 0]);
        // Create a 2-node cycle: node 0 -> child 1, node 1 -> child 0.
        g.json["nodes"] = serde_json::json!([
            { "mesh": 0, "children": [1] },
            { "children": [0] }
        ]);
        g.json["scenes"] = serde_json::json!([{ "nodes": [0] }]);
        // Walking node transforms must break the cycle rather than stack-overflowing.
        let m = g.textured_mesh().expect("cyclic node graph terminates safely");
        assert_eq!(m.triangles.len(), 1);

        // Out-of-bounds bufferView byteLength must return Err.
        let mut bad = textured(0.0, [0, 255, 0]);
        bad.json["bufferViews"][0]["byteLength"] = serde_json::json!(999_999_999u64);
        assert!(bad.read_vec3(0).is_err());
    }
}
