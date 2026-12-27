//! safetensors → GGUF conversion for the engines artlab builds itself (Hi3D, docs/model-and-refine.md#hi3d; later SUPRA-Tex and
//! LATO.2). Same rules as pixal3d.cpp's `tools/convert.py`, so its loader and ops read the result:
//! - tensor names are kept as they are, and GGUF dims are the safetensors shape reversed (ggml `ne[0]` is the last axis);
//! - a 5-D sparse-conv kernel `[Co, 3, 3, 3, Ci]` becomes `[Co, 27, Ci]` (ggml `ne [Ci, 27, Co]`, tap `kd*9 + kh*3 + kw`);
//! - vectors (biases, norms, gammas) are f32, as in `convert.py`: ggml's CPU backend can't add an f16 bias to f32;
//! - matrices keep their stored precision (Hi3D runs its adaLN and timestep MLP in f32 on purpose) unless
//!   [`Convert::matrices_f16`] asks for f16; [`Convert::q8_0`] picks matrices to store as Q8_0;
//! - I64 tensors (index tables) become I32.
//!
//! The safetensors header is parsed by hand (8-byte length + JSON); tensors are read and written one at a time.
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};

const ALIGN: u64 = 32;
const QK8_0: usize = 32;

/// ggml tensor types artlab writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q8_0,
    I32,
}

impl GgmlType {
    fn id(self) -> u32 {
        match self {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q8_0 => 8,
            GgmlType::I32 => 26,
        }
    }
    /// Bytes of one row of `n` elements.
    fn row_bytes(self, n: usize) -> usize {
        match self {
            GgmlType::F32 | GgmlType::I32 => 4 * n,
            GgmlType::F16 => 2 * n,
            GgmlType::Q8_0 => n / QK8_0 * (2 + QK8_0),
        }
    }
}

/// One tensor in a safetensors file.
#[derive(Debug, Clone)]
pub struct SafeTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Absolute byte range in the file.
    pub start: u64,
    pub end: u64,
}

/// The tensor table of a safetensors file (in file order).
pub fn read_safetensors_index(path: &Path) -> Result<Vec<SafeTensor>> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let n = u64::from_le_bytes(len);
    ensure!(n < 100 << 20, "{}: safetensors header of {n} bytes", path.display());
    let mut head = vec![0u8; n as usize];
    f.read_exact(&mut head)?;
    let json: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&head).context("safetensors header")?;
    let file_len = f.metadata()?.len();
    let base = 8u64.checked_add(n).context("header length overflow")?;
    ensure!(base <= file_len, "{}: safetensors header exceeds file length", path.display());
    let mut out = vec![];
    for (name, v) in json {
        if name == "__metadata__" {
            continue;
        }
        let dtype = v["dtype"].as_str().context("dtype")?.to_string();
        let shape = v["shape"].as_array().context("shape")?.iter().map(|d| d.as_u64().map(|d| d as usize)).collect::<Option<Vec<_>>>();
        let off = v["data_offsets"].as_array().context("data_offsets")?;
        ensure!(off.len() == 2, "{name}: data_offsets must have 2 elements");
        let (a, b) = (off[0].as_u64().context("offset")?, off[1].as_u64().context("offset")?);
        ensure!(a <= b, "{name}: inverted data_offsets ({a} > {b})");
        let start = base.checked_add(a).context("offset overflow")?;
        let end = base.checked_add(b).context("offset overflow")?;
        ensure!(end <= file_len, "{name}: data_offsets past end of file ({end} > {file_len})");
        out.push(SafeTensor { name, dtype, shape: shape.context("shape")?, start, end });
    }
    out.sort_by_key(|t| t.start);
    Ok(out)
}

pub(crate) fn read_bytes(f: &mut File, t: &SafeTensor) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; (t.end - t.start) as usize];
    f.seek(SeekFrom::Start(t.start))?;
    f.read_exact(&mut buf)?;
    Ok(buf)
}

pub(crate) fn to_f32(t: &SafeTensor, b: &[u8]) -> Result<Vec<f32>> {
    Ok(match t.dtype.as_str() {
        "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        "F16" => b.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        "BF16" => b.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        d => bail!("{}: can't read dtype {d} as floats", t.name),
    })
}

/// ggml's `quantize_row_q8_0_ref`: per block of 32, `d = max|x| / 127` (f16), `q = round(x / d)`.
pub fn quantize_q8_0(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / QK8_0 * (2 + QK8_0));
    for block in x.chunks_exact(QK8_0) {
        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        out.extend(block.iter().map(|v| ((v * id).round() as i8) as u8));
    }
    out
}

/// What to do with one checkpoint.
#[derive(Debug, Clone, Default)]
pub struct Convert {
    /// `general.architecture`.
    pub arch: String,
    /// `general.name`.
    pub name: String,
    /// Stored as `trellis.config_json` (pixal3d.cpp's key) when given.
    pub config_json: Option<String>,
    /// Store every float matrix (2-D or more) as f16; 1-D tensors stay as they are.
    pub matrices_f16: bool,
    /// Name prefixes of 2-D matrices to store as Q8_0 (rows must be a multiple of 32), e.g. `["blocks."]`.
    pub q8_0: Vec<String>,
    /// Drop tensors whose names start with one of these (e.g. CLIP's text half).
    pub skip: Vec<String>,
    /// Keep tensors whose names contain one of these in f32 even with `matrices_f16` (e.g. 2-D RMS gammas).
    pub keep_f32: Vec<String>,
}

/// What [`convert`] wrote.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Summary {
    pub tensors: usize,
    pub f32: usize,
    pub f16: usize,
    pub q8_0: usize,
    pub i32: usize,
    pub bytes: u64,
}

struct Plan {
    src: SafeTensor,
    dims: Vec<u64>, // ggml order (ne[0] first)
    ty: GgmlType,
    offset: u64,
    size: u64,
}

fn plan_tensor(t: &SafeTensor, c: &Convert) -> Result<(Vec<u64>, GgmlType)> {
    let mut shape = t.shape.clone();
    if shape.len() == 5 {
        ensure!(shape[1..4] == [3, 3, 3], "{}: 5-D tensor {:?} is not a 3x3x3 kernel", t.name, shape);
        shape = vec![shape[0], 27, shape[4]];
    }
    ensure!(shape.len() <= 4, "{}: {}-D tensors don't fit ggml", t.name, shape.len());
    let dims: Vec<u64> = shape.iter().rev().map(|&d| d as u64).collect();
    let matrix = shape.iter().filter(|&&d| d > 1).count() >= 2;
    let ty = match t.dtype.as_str() {
        "I64" | "I32" => GgmlType::I32,
        "F32" | "F16" | "BF16" => {
            if matrix && shape.len() == 2 && c.q8_0.iter().any(|p| t.name.starts_with(p.as_str())) && shape[1] % QK8_0 == 0 {
                GgmlType::Q8_0
            } else if !matrix || (t.dtype == "F32" && (!c.matrices_f16 || c.keep_f32.iter().any(|p| t.name.contains(p.as_str())))) {
                GgmlType::F32
            } else {
                GgmlType::F16
            }
        }
        d => bail!("{}: dtype {d} not handled", t.name),
    };
    Ok((dims, ty))
}

fn tensor_bytes(dims: &[u64], ty: GgmlType) -> u64 {
    if dims.is_empty() {
        return ty.row_bytes(1) as u64;
    }
    let rows: u64 = dims[1..].iter().product();
    ty.row_bytes(dims[0] as usize) as u64 * rows
}

fn put_str(w: &mut impl Write, s: &str) -> Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

fn put_kv_str(w: &mut impl Write, k: &str, v: &str) -> Result<()> {
    put_str(w, k)?;
    w.write_all(&8u32.to_le_bytes())?; // GGUF_TYPE_STRING
    put_str(w, v)
}

/// Convert `src` (safetensors) into `dst` (GGUF v3). Writes `dst.part` first and renames it when complete.
pub fn convert(src: &Path, dst: &Path, c: &Convert) -> Result<Summary> {
    let index = read_safetensors_index(src)?;
    let mut f = File::open(src)?;
    write_gguf(index, dst, c, &[], |t| read_bytes(&mut f, t))
}

/// Write `tensors` (in this order) into `dst` (GGUF v3), with `c`'s rules and `extra` string key/values next to
/// `general.*`. `load(t)` returns a tensor's elements as little-endian bytes of `t.dtype` in row-major order of
/// `t.shape`; only `name`, `dtype` and `shape` of each [`SafeTensor`] are used, so other sources (PyTorch checkpoints,
/// docs/game-ready.md#triangles-with-lato2) can describe their tensors with it too. Writes `dst.part` first and renames it when complete.
pub fn write_gguf(
    tensors: Vec<SafeTensor>,
    dst: &Path,
    c: &Convert,
    extra: &[(&str, String)],
    mut load: impl FnMut(&SafeTensor) -> Result<Vec<u8>>,
) -> Result<Summary> {
    let mut plans = vec![];
    let mut offset = 0u64;
    for t in tensors {
        if c.skip.iter().any(|p| t.name.starts_with(p.as_str())) {
            continue;
        }
        ensure!(t.name.len() < 64, "{}: name longer than GGML_MAX_NAME", t.name);
        let (dims, ty) = plan_tensor(&t, c)?;
        let size = tensor_bytes(&dims, ty);
        plans.push(Plan { src: t, dims, ty, offset, size });
        offset += size.div_ceil(ALIGN) * ALIGN;
    }
    let mut kvs = vec![("general.architecture", c.arch.clone()), ("general.name", c.name.clone())];
    if let Some(j) = &c.config_json {
        kvs.push(("trellis.config_json", j.clone()));
    }
    kvs.extend(extra.iter().map(|(k, v)| (*k, v.clone())));

    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let part = dst.with_extension(format!("gguf.{}-{}.part", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    let mut w = BufWriter::with_capacity(8 << 20, File::create(&part).with_context(|| format!("create {}", part.display()))?);
    w.write_all(b"GGUF")?;
    w.write_all(&3u32.to_le_bytes())?;
    w.write_all(&(plans.len() as u64).to_le_bytes())?;
    w.write_all(&(kvs.len() as u64).to_le_bytes())?;
    for (k, v) in &kvs {
        put_kv_str(&mut w, k, v)?;
    }
    let mut head = 4 + 4 + 8 + 8 + kvs.iter().map(|(k, v)| 8 + k.len() + 4 + 8 + v.len()).sum::<usize>() as u64;
    for p in &plans {
        put_str(&mut w, &p.src.name)?;
        w.write_all(&(p.dims.len() as u32).to_le_bytes())?;
        for d in &p.dims {
            w.write_all(&d.to_le_bytes())?;
        }
        w.write_all(&p.ty.id().to_le_bytes())?;
        w.write_all(&p.offset.to_le_bytes())?;
        head += 8 + p.src.name.len() as u64 + 4 + 8 * p.dims.len() as u64 + 4 + 8;
    }
    w.write_all(&vec![0u8; (head.div_ceil(ALIGN) * ALIGN - head) as usize])?;

    let mut s = Summary { tensors: plans.len(), ..Summary::default() };
    let mut written = 0u64;
    for p in &plans {
        let raw = load(&p.src)?;
        let data: Vec<u8> = match p.ty {
            GgmlType::I32 => match p.src.dtype.as_str() {
                "I32" => raw,
                _ => raw
                    .chunks_exact(8)
                    .map(|c| {
                        let v = i64::from_le_bytes(c.try_into().unwrap());
                        i32::try_from(v).map(|v| v.to_le_bytes()).with_context(|| format!("{}: {v} doesn't fit i32", p.src.name))
                    })
                    .collect::<Result<Vec<_>>>()?
                    .concat(),
            },
            GgmlType::F32 if p.src.dtype == "F32" => raw,
            GgmlType::F16 if p.src.dtype == "F16" => raw,
            GgmlType::F32 => to_f32(&p.src, &raw)?.iter().flat_map(|v| v.to_le_bytes()).collect(),
            GgmlType::F16 => to_f32(&p.src, &raw)?.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect(),
            GgmlType::Q8_0 => quantize_q8_0(&to_f32(&p.src, &raw)?),
        };
        ensure!(data.len() as u64 == p.size, "{}: {} bytes, expected {}", p.src.name, data.len(), p.size);
        ensure!(written == p.offset, "{}: offset drift", p.src.name);
        w.write_all(&data)?;
        let pad = p.size.div_ceil(ALIGN) * ALIGN - p.size;
        w.write_all(&vec![0u8; pad as usize])?;
        written += p.size + pad;
        match p.ty {
            GgmlType::F32 => s.f32 += 1,
            GgmlType::F16 => s.f16 += 1,
            GgmlType::Q8_0 => s.q8_0 += 1,
            GgmlType::I32 => s.i32 += 1,
        }
    }
    w.flush()?;
    drop(w);
    std::fs::rename(&part, dst)?;
    s.bytes = std::fs::metadata(dst)?.len();
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut head = serde_json::Map::new();
        let mut off = 0;
        for (name, dtype, shape, data) in tensors {
            head.insert(name.to_string(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [off, off + data.len()]}));
            off += data.len();
        }
        let head = serde_json::to_vec(&head).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(head.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&head).unwrap();
        for (.., data) in tensors {
            f.write_all(data).unwrap();
        }
    }

    fn f32s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// Minimal GGUF reader for the test: (name, dims, type, offset) per tensor and the data start.
    fn read_gguf(path: &Path) -> (Vec<(String, Vec<u64>, u32, u64)>, Vec<(String, String)>, Vec<u8>, u64) {
        let b = std::fs::read(path).unwrap();
        let mut p = 0usize;
        let u32_ = |p: &mut usize| {
            let v = u32::from_le_bytes(b[*p..*p + 4].try_into().unwrap());
            *p += 4;
            v
        };
        let u64_ = |p: &mut usize| {
            let v = u64::from_le_bytes(b[*p..*p + 8].try_into().unwrap());
            *p += 8;
            v
        };
        let str_ = |p: &mut usize| {
            let n = u64_(p) as usize;
            let s = String::from_utf8(b[*p..*p + n].to_vec()).unwrap();
            *p += n;
            s
        };
        assert_eq!(&b[0..4], b"GGUF");
        p += 4;
        assert_eq!(u32_(&mut p), 3);
        let nt = u64_(&mut p);
        let nk = u64_(&mut p);
        let mut kvs = vec![];
        for _ in 0..nk {
            let k = str_(&mut p);
            assert_eq!(u32_(&mut p), 8);
            kvs.push((k, str_(&mut p)));
        }
        let mut ts = vec![];
        for _ in 0..nt {
            let name = str_(&mut p);
            let nd = u32_(&mut p);
            let dims = (0..nd).map(|_| u64_(&mut p)).collect();
            let ty = u32_(&mut p);
            let off = u64_(&mut p);
            ts.push((name, dims, ty, off));
        }
        let data = (p as u64).div_ceil(ALIGN) * ALIGN;
        (ts, kvs, b.clone(), data)
    }

    #[test]
    fn q8_0_matches_ggml_reference() {
        let x: Vec<f32> = (0..32).map(|i| i as f32 - 16.0).collect();
        let q = quantize_q8_0(&x);
        assert_eq!(q.len(), 34);
        let d = f16::from_le_bytes([q[0], q[1]]).to_f32();
        assert!((d - 16.0 / 127.0).abs() < 1e-4);
        assert_eq!(q[2] as i8, -127); // -16 / d
        assert_eq!(q[2 + 16] as i8, 0);
        assert_eq!(q[33] as i8, (15.0f32 / d).round() as i8);
        assert!(quantize_q8_0(&[0.0; 32])[2..].iter().all(|&v| v == 0));
    }

    #[test]
    fn converts_names_shapes_and_types() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("m.safetensors");
        let conv: Vec<f32> = (0..2 * 27 * 3).map(|i| i as f32).collect();
        let lin: Vec<u8> = (0..64 * 2).flat_map(|i| f16::from_f32(i as f32 / 64.0).to_le_bytes()).collect();
        write_safetensors(
            &src,
            &[
                ("blocks.0.mlp.weight", "F16", vec![2, 64], lin),
                ("conv.weight", "F32", vec![2, 3, 3, 3, 3], f32s(&conv)),
                ("idx", "I64", vec![2, 3], (0..6i64).flat_map(|v| v.to_le_bytes()).collect()),
                ("norm.bias", "F32", vec![3], f32s(&[1.0, 2.0, 3.0])),
                ("text.weight", "F32", vec![1], f32s(&[9.0])),
            ],
        );
        let dst = dir.path().join("m.gguf");
        let c = Convert {
            arch: "hi3d".into(),
            name: "test".into(),
            config_json: Some("{}".into()),
            q8_0: vec!["blocks.".into()],
            skip: vec!["text.".into()],
            ..Convert::default()
        };
        let s = convert(&src, &dst, &c).unwrap();
        assert_eq!((s.tensors, s.q8_0, s.f32, s.i32), (4, 1, 2, 1));
        let (ts, kvs, b, data) = read_gguf(&dst);
        assert_eq!(kvs[0], ("general.architecture".into(), "hi3d".into()));
        assert_eq!(kvs[2].0, "trellis.config_json");
        let by = |n: &str| ts.iter().find(|t| t.0 == n).unwrap().clone();
        assert_eq!(by("blocks.0.mlp.weight").1, vec![64, 2]);
        assert_eq!(by("blocks.0.mlp.weight").2, 8);
        let (_, dims, ty, off) = by("conv.weight");
        assert_eq!((dims, ty), (vec![3, 27, 2], 0));
        let at = (data + off) as usize;
        assert_eq!(f32::from_le_bytes(b[at + 4..at + 8].try_into().unwrap()), 1.0); // order kept
        let (_, dims, ty, off) = by("idx");
        assert_eq!((dims, ty), (vec![3, 2], 26));
        let at = (data + off) as usize;
        assert_eq!(i32::from_le_bytes(b[at + 20..at + 24].try_into().unwrap()), 5);
        assert!(ts.iter().all(|t| t.3 % ALIGN == 0));
        assert!(!dst.with_extension("gguf.part").exists());
    }

    #[test]
    fn matrices_f16_leaves_vectors_alone() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("m.safetensors");
        write_safetensors(&src, &[("w", "F32", vec![2, 2], f32s(&[1.0, 2.0, 3.0, 4.0])), ("b", "F32", vec![2], f32s(&[5.0, 6.0]))]);
        let dst = dir.path().join("m.gguf");
        let s = convert(&src, &dst, &Convert { matrices_f16: true, ..Convert::default() }).unwrap();
        assert_eq!((s.f16, s.f32), (1, 1));
        // an f16 vector becomes f32
        write_safetensors(&src, &[("b16", "F16", vec![2], f16::from_f32(1.5).to_le_bytes().repeat(2))]);
        let s2 = convert(&src, &dir.path().join("v.gguf"), &Convert::default()).unwrap();
        assert_eq!((s2.f16, s2.f32), (0, 1));
        let (ts, _, b, data) = read_gguf(&dst);
        let w = ts.iter().find(|t| t.0 == "w").unwrap();
        let at = (data + w.3) as usize;
        assert_eq!(f16::from_le_bytes([b[at + 6], b[at + 7]]).to_f32(), 4.0);
    }
}

/// A GGUF's `general.architecture` (e.g. `qwen3vl`, `clip`, `gemma3`), read from its header; None when the file isn't
/// a GGUF or has none. Reads only the metadata before it (the key is normally the first), never the tensors.
pub fn architecture(path: &Path) -> Option<String> {
    metadata_string(path, "general.architecture")
}

/// One string key of a GGUF's metadata, read from its header.
pub fn metadata_string(path: &Path, key: &str) -> Option<String> {
    let mut f = std::io::BufReader::new(File::open(path).ok()?);
    let mut b4 = [0u8; 4];
    let mut b8 = [0u8; 8];
    f.read_exact(&mut b4).ok()?;
    if &b4 != b"GGUF" {
        return None;
    }
    f.read_exact(&mut b4).ok()?;
    let version = u32::from_le_bytes(b4);
    if version < 2 {
        return None;
    }
    f.read_exact(&mut b8).ok()?; // tensor count
    f.read_exact(&mut b8).ok()?;
    let kvs = u64::from_le_bytes(b8);
    fn u64_of(f: &mut impl Read) -> Option<u64> {
        let mut b = [0u8; 8];
        f.read_exact(&mut b).ok()?;
        Some(u64::from_le_bytes(b))
    }
    fn u32_of(f: &mut impl Read) -> Option<u32> {
        let mut b = [0u8; 4];
        f.read_exact(&mut b).ok()?;
        Some(u32::from_le_bytes(b))
    }
    fn string(f: &mut impl Read) -> Option<String> {
        let n = u64_of(f)?;
        if n > 1 << 20 {
            return None;
        }
        let mut s = vec![0u8; n as usize];
        f.read_exact(&mut s).ok()?;
        Some(String::from_utf8_lossy(&s).into_owned())
    }
    // Skip one value of type `t`; a string is returned.
    fn value(f: &mut (impl Read + Seek), t: u32, depth: u32) -> Option<Option<String>> {
        if depth > 8 {
            return None;
        }
        let fixed = match t {
            0 | 1 | 7 => 1i64,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => return Some(Some(string(f)?)),
            9 => {
                let inner = u32_of(f)?;
                let n = u64_of(f)?;
                if n > 10_000_000 {
                    return None;
                }
                let inner_fixed: Option<i64> = match inner {
                    0 | 1 | 7 => Some(1),
                    2 | 3 => Some(2),
                    4..=6 => Some(4),
                    10..=12 => Some(8),
                    _ => None,
                };
                if let Some(sz) = inner_fixed {
                    let total = (n as i64).checked_mul(sz)?;
                    f.seek(SeekFrom::Current(total)).ok()?;
                } else if inner == 8 {
                    // Skip string array without allocating Strings.
                    for _ in 0..n {
                        let slen = u64_of(f)?;
                        if slen > 1 << 24 {
                            return None;
                        }
                        f.seek(SeekFrom::Current(slen as i64)).ok()?;
                    }
                } else {
                    for _ in 0..n {
                        value(f, inner, depth + 1)?;
                    }
                }
                return Some(None);
            }
            _ => return None,
        };
        f.seek(SeekFrom::Current(fixed)).ok()?;
        Some(None)
    }
    for _ in 0..kvs.min(100_000) {
        let k = string(&mut f)?;
        let t = u32_of(&mut f)?;
        let v = value(&mut f, t, 0)?;
        if k == key {
            return v;
        }
    }
    None
}

#[cfg(test)]
mod header_tests {
    use super::*;

    #[test]
    fn reads_the_architecture_from_a_header() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.gguf");
        let mut b: Vec<u8> = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(3u64.to_le_bytes());
        let s = |b: &mut Vec<u8>, t: &str| {
            b.extend((t.len() as u64).to_le_bytes());
            b.extend(t.as_bytes());
        };
        s(&mut b, "general.alignment");
        b.extend(4u32.to_le_bytes());
        b.extend(32u32.to_le_bytes());
        s(&mut b, "tokenizer.ggml.tokens");
        b.extend(9u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        s(&mut b, "a");
        s(&mut b, "bc");
        s(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "qwen3vl");
        std::fs::write(&p, &b).unwrap();
        assert_eq!(architecture(&p).as_deref(), Some("qwen3vl"));
        std::fs::write(&p, b"not a gguf").unwrap();
        assert_eq!(architecture(&p), None);
    }

    #[test]
    fn rejects_malformed_safetensors_and_handles_scalar_tensors() {
        let dir = tempfile::tempdir().unwrap();
        let write_st = |name: &str, header: &str, data: &[u8]| -> std::path::PathBuf {
            let p = dir.path().join(name);
            let mut b = (header.len() as u64).to_le_bytes().to_vec();
            b.extend_from_slice(header.as_bytes());
            b.extend_from_slice(data);
            std::fs::write(&p, &b).unwrap();
            p
        };
        // Short data_offsets array (1 element instead of 2).
        let bad_len = write_st("bad_len.safetensors", r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0]}}"#, &[0; 4]);
        assert!(read_safetensors_index(&bad_len).is_err());

        // Inverted data_offsets (start > end).
        let inverted = write_st("inverted.safetensors", r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}}"#, &[0; 8]);
        assert!(read_safetensors_index(&inverted).is_err());

        // Out-of-bounds offset past EOF.
        let oob = write_st("oob.safetensors", r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,100]}}"#, &[0; 4]);
        assert!(read_safetensors_index(&oob).is_err());

        // 0-D scalar tensor: 1 element (4 bytes for F32).
        let scalar = write_st("scalar.safetensors", r#"{"s":{"dtype":"F32","shape":[],"data_offsets":[0,4]}}"#, &1.5f32.to_le_bytes());
        let st = read_safetensors_index(&scalar).unwrap();
        assert_eq!(st.len(), 1);
        assert_eq!(st[0].shape, Vec::<usize>::new());
        assert_eq!(tensor_bytes(&[], GgmlType::F32), 4);
    }
}
