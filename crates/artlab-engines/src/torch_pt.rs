//! Reading PyTorch checkpoints (`torch.save` zip files, e.g. UltraTex's `decoder.pt`, docs/textures.md) without Python and
//! **without executing them**: the pickle in `<root>/data.pkl` is interpreted by a small stack machine that knows only
//! the opcodes a state dict uses. Globals are never imported or called; the few constructors a state dict needs
//! (`torch._utils._rebuild_tensor_v2`, `_rebuild_parameter`, `collections.OrderedDict`, the `*Storage` types) are
//! recognised by name and turned into plain records, everything else stays an opaque value. The tensor bytes are
//! then read from `<root>/data/<key>` in the zip.
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};

/// Element types a checkpoint's storages can have (the ones artlab reads).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PtDtype {
    F32,
    F16,
    BF16,
    I64,
}

impl PtDtype {
    fn from_storage(name: &str) -> Option<Self> {
        Some(match name {
            "FloatStorage" => PtDtype::F32,
            "HalfStorage" => PtDtype::F16,
            "BFloat16Storage" => PtDtype::BF16,
            "LongStorage" => PtDtype::I64,
            _ => return None,
        })
    }
    pub fn size(self) -> usize {
        match self {
            PtDtype::F32 => 4,
            PtDtype::F16 | PtDtype::BF16 => 2,
            PtDtype::I64 => 8,
        }
    }
}

/// One tensor of a checkpoint: where its elements are, not the elements themselves.
#[derive(Debug, Clone, PartialEq)]
pub struct PtTensor {
    pub dtype: PtDtype,
    /// Storage key: the file `<root>/data/<key>` in the zip.
    pub storage: String,
    /// Offset into the storage, in elements.
    pub offset: usize,
    pub shape: Vec<usize>,
    /// In elements.
    pub stride: Vec<usize>,
}

impl PtTensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Debug, Clone, PartialEq)]
enum V {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Tuple(Vec<V>),
    List(Vec<V>),
    Dict(Vec<(V, V)>),
    Global(String, String),
    Storage(PtDtype, String),
    Tensor(PtTensor),
    /// `bytes` (BINBYTES, SHORT_BINBYTES): numpy keeps array data in them.
    Bytes(Vec<u8>),
    /// `numpy.dtype(descr)`, e.g. `f4`; the byte order from its BUILD state is put in front (`<f4`).
    Dtype(String),
    /// A numpy array (`_reconstruct` + BUILD, or `scalar`): dtype descr, shape and the raw C-order bytes.
    NdArray(String, Vec<usize>, Vec<u8>),
    Mark,
    Opaque,
}

fn int(v: &V) -> Result<i64> {
    match v {
        V::Int(i) => Ok(*i),
        V::Bool(b) => Ok(*b as i64),
        other => bail!("expected an integer, found {other:?}"),
    }
}

fn ints(v: &V) -> Result<Vec<usize>> {
    match v {
        V::Tuple(items) | V::List(items) => items.iter().map(|x| int(x).map(|i| i as usize)).collect(),
        other => bail!("expected a tuple of integers, found {other:?}"),
    }
}

/// `callable(*args)` for the few callables a state dict uses; nothing is ever imported or run.
fn reduce(callable: V, args: V) -> Result<V> {
    let V::Global(module, name) = callable else { return Ok(V::Opaque) };
    let args = match args {
        V::Tuple(a) => a,
        _ => return Ok(V::Opaque),
    };
    Ok(match (module.as_str(), name.as_str()) {
        ("torch._utils", "_rebuild_tensor_v2") | ("torch._utils", "_rebuild_tensor") => {
            ensure!(args.len() >= 4, "_rebuild_tensor with {} arguments", args.len());
            let V::Storage(dtype, storage) = &args[0] else { bail!("tensor without a storage: {:?}", args[0]) };
            V::Tensor(PtTensor {
                dtype: *dtype,
                storage: storage.clone(),
                offset: int(&args[1])? as usize,
                shape: ints(&args[2])?,
                stride: ints(&args[3])?,
            })
        }
        ("torch._utils", "_rebuild_parameter") | ("torch._utils", "_rebuild_parameter_with_state") => {
            args.into_iter().next().unwrap_or(V::Opaque)
        }
        ("collections", "OrderedDict") => V::Dict(vec![]),
        // numpy (`.npy` files with pickled objects): the array is filled in by its BUILD state.
        ("numpy.core.multiarray" | "numpy._core.multiarray", "_reconstruct") => V::NdArray(String::new(), vec![], vec![]),
        ("numpy", "dtype") => match args.first() {
            Some(V::Str(d)) => V::Dtype(d.clone()),
            _ => V::Opaque,
        },
        ("numpy.core.multiarray" | "numpy._core.multiarray", "scalar") => match (args.first(), args.get(1)) {
            (Some(V::Dtype(d)), Some(V::Bytes(b))) => V::NdArray(d.clone(), vec![], b.clone()),
            _ => V::Opaque,
        },
        _ => V::Opaque,
    })
}

/// Run the pickle and return the object it builds.
fn unpickle(data: &[u8]) -> Result<V> {
    let mut stack: Vec<V> = Vec::new();
    let mut memo: BTreeMap<u32, V> = BTreeMap::new();
    let mut i = 0usize;
    let take = |i: &mut usize, n: usize| -> Result<&[u8]> {
        let end = i.checked_add(n).filter(|&e| e <= data.len()).context("pickle ends early")?;
        let s = &data[*i..end];
        *i = end;
        Ok(s)
    };
    let u32le = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
    fn pop_mark(stack: &mut Vec<V>) -> Result<Vec<V>> {
        let at = stack.iter().rposition(|v| *v == V::Mark).context("pickle MARK missing")?;
        let items = stack.split_off(at + 1);
        stack.pop();
        Ok(items)
    }
    fn pop(stack: &mut Vec<V>) -> Result<V> {
        stack.pop().context("pickle stack underflow")
    }
    loop {
        let op = take(&mut i, 1)?[0];
        match op {
            0x80 => {
                take(&mut i, 1)?;
            } // PROTO
            0x95 => {
                take(&mut i, 8)?;
            } // FRAME
            b'.' => return pop(&mut stack), // STOP
            b'}' => stack.push(V::Dict(vec![])),
            b']' => stack.push(V::List(vec![])),
            b')' => stack.push(V::Tuple(vec![])),
            b'(' => stack.push(V::Mark),
            b'N' => stack.push(V::None),
            0x88 => stack.push(V::Bool(true)),
            0x89 => stack.push(V::Bool(false)),
            b'K' => {
                let b = take(&mut i, 1)?[0];
                stack.push(V::Int(b as i64))
            }
            b'M' => {
                let b = take(&mut i, 2)?;
                stack.push(V::Int(u16::from_le_bytes([b[0], b[1]]) as i64))
            }
            b'J' => {
                let b = take(&mut i, 4)?;
                stack.push(V::Int(i32::from_le_bytes(b.try_into().unwrap()) as i64))
            }
            0x8a => {
                // LONG1: little-endian two's complement of n bytes
                let n = take(&mut i, 1)?[0] as usize;
                ensure!(n <= 8, "LONG1 of {n} bytes");
                let b = take(&mut i, n)?;
                let mut v: i64 = 0;
                for (k, &x) in b.iter().enumerate() {
                    v |= (x as i64) << (8 * k);
                }
                if n > 0 && n < 8 && b[n - 1] & 0x80 != 0 {
                    v -= 1i64 << (8 * n);
                }
                stack.push(V::Int(v))
            }
            b'G' => {
                let b = take(&mut i, 8)?;
                stack.push(V::Float(f64::from_be_bytes(b.try_into().unwrap())))
            }
            b'X' => {
                let n = u32le(take(&mut i, 4)?) as usize;
                stack.push(V::Str(String::from_utf8_lossy(take(&mut i, n)?).into_owned()))
            }
            0x8c => {
                let n = take(&mut i, 1)?[0] as usize;
                stack.push(V::Str(String::from_utf8_lossy(take(&mut i, n)?).into_owned()))
            }
            b'B' => {
                let n = u32le(take(&mut i, 4)?) as usize;
                stack.push(V::Bytes(take(&mut i, n)?.to_vec()))
            }
            b'C' => {
                let n = take(&mut i, 1)?[0] as usize;
                stack.push(V::Bytes(take(&mut i, n)?.to_vec()))
            }
            0x8e => {
                // BINBYTES8
                let n = u64::from_le_bytes(take(&mut i, 8)?.try_into().unwrap()) as usize;
                stack.push(V::Bytes(take(&mut i, n)?.to_vec()))
            }
            b'q' => {
                let k = take(&mut i, 1)?[0] as u32;
                memo.insert(k, stack.last().context("BINPUT on empty stack")?.clone());
            }
            b'r' => {
                let k = u32le(take(&mut i, 4)?);
                memo.insert(k, stack.last().context("LONG_BINPUT on empty stack")?.clone());
            }
            0x94 => {
                let k = memo.len() as u32;
                memo.insert(k, stack.last().context("MEMOIZE on empty stack")?.clone());
            }
            b'h' => {
                let k = take(&mut i, 1)?[0] as u32;
                stack.push(memo.get(&k).cloned().context("BINGET of an unknown memo")?)
            }
            b'j' => {
                let k = u32le(take(&mut i, 4)?);
                stack.push(memo.get(&k).cloned().context("LONG_BINGET of an unknown memo")?)
            }
            b'c' => {
                // GLOBAL "module\nname\n": recorded, never imported.
                let mut line = || -> Result<String> {
                    let end = data[i..].iter().position(|&c| c == b'\n').context("GLOBAL without newline")?;
                    let s = String::from_utf8_lossy(&data[i..i + end]).into_owned();
                    i += end + 1;
                    Ok(s)
                };
                let (m, n) = (line()?, line()?);
                stack.push(V::Global(m, n))
            }
            0x93 => {
                let name = pop(&mut stack)?;
                let module = pop(&mut stack)?;
                match (module, name) {
                    (V::Str(m), V::Str(n)) => stack.push(V::Global(m, n)),
                    _ => stack.push(V::Opaque),
                }
            }
            b't' => {
                let items = pop_mark(&mut stack)?;
                stack.push(V::Tuple(items))
            }
            0x85 => {
                let a = pop(&mut stack)?;
                stack.push(V::Tuple(vec![a]))
            }
            0x86 => {
                let b = pop(&mut stack)?;
                let a = pop(&mut stack)?;
                stack.push(V::Tuple(vec![a, b]))
            }
            0x87 => {
                let c = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                let a = pop(&mut stack)?;
                stack.push(V::Tuple(vec![a, b, c]))
            }
            b'Q' => {
                // BINPERSID: torch's ('storage', <StorageType>, key, location, numel)
                let pid = pop(&mut stack)?;
                let v = match pid {
                    V::Tuple(t) if t.len() >= 3 && t[0] == V::Str("storage".into()) => match (&t[1], &t[2]) {
                        (V::Global(_, ty), V::Str(key)) => match PtDtype::from_storage(ty) {
                            Some(d) => V::Storage(d, key.clone()),
                            None => bail!("storage type {ty} is not supported"),
                        },
                        _ => V::Opaque,
                    },
                    _ => V::Opaque,
                };
                stack.push(v)
            }
            b'R' => {
                let args = pop(&mut stack)?;
                let callable = pop(&mut stack)?;
                stack.push(reduce(callable, args)?)
            }
            0x81 => {
                // NEWOBJ: cls.__new__(cls, *args), not run.
                pop(&mut stack)?;
                pop(&mut stack)?;
                stack.push(V::Opaque)
            }
            b'b' => {
                // BUILD: only a numpy array or dtype takes its state; anything else ignores it (OrderedDict metadata).
                let state = pop(&mut stack)?;
                mutate_top(&mut stack, &mut memo, |top| build(top, state))?;
            }
            b's' => {
                let v = pop(&mut stack)?;
                let k = pop(&mut stack)?;
                mutate_top(&mut stack, &mut memo, |top| {
                    if let V::Dict(d) = top {
                        d.push((k, v));
                    }
                    Ok(())
                })?;
            }
            b'u' => {
                let items = pop_mark(&mut stack)?;
                mutate_top(&mut stack, &mut memo, |top| {
                    if let V::Dict(d) = top {
                        let mut it = items.into_iter();
                        while let (Some(k), Some(v)) = (it.next(), it.next()) {
                            d.push((k, v));
                        }
                    }
                    Ok(())
                })?;
            }
            b'a' => {
                let v = pop(&mut stack)?;
                mutate_top(&mut stack, &mut memo, |top| {
                    if let V::List(l) = top {
                        l.push(v);
                    }
                    Ok(())
                })?;
            }
            b'e' => {
                let items = pop_mark(&mut stack)?;
                mutate_top(&mut stack, &mut memo, |top| {
                    if let V::List(l) = top {
                        l.extend(items);
                    }
                    Ok(())
                })?;
            }
            other => bail!("pickle opcode 0x{other:02x} at byte {} is not supported", i - 1),
        }
    }
}

/// Change the value on top of the stack and the memo entry it was put in, so a later GET sees the filled object
/// (a numpy array after its BUILD, a dict after its SETITEMS) and not the empty one it was memoised as. The entry is
/// the newest one equal to the value before the change: objects are put right after they are made.
fn mutate_top(stack: &mut [V], memo: &mut BTreeMap<u32, V>, f: impl FnOnce(&mut V) -> Result<()>) -> Result<()> {
    let Some(top) = stack.last_mut() else { bail!("pickle stack underflow") };
    let key = memo.iter().rev().find(|(_, v)| **v == *top).map(|(k, _)| *k);
    f(top)?;
    if let Some(k) = key {
        memo.insert(k, top.clone());
    }
    Ok(())
}

/// BUILD: only a numpy array or dtype takes its state; anything else ignores it (OrderedDict metadata).
fn build(top: &mut V, state: V) -> Result<()> {
    match (top, state) {
        // An object array (`np.save` of a dict is a 0-d one): its items come as a list; take them as they are.
        (top @ V::NdArray(..), V::Tuple(s)) if s.len() == 5 && matches!(s[4], V::List(_)) => {
            let V::List(items) = &s[4] else { unreachable!() };
            let zero_d = ints(&s[1]).map(|sh| sh.is_empty()).unwrap_or(false);
            *top = if zero_d && items.len() == 1 { items[0].clone() } else { V::List(items.clone()) };
        }
        (V::NdArray(dtype, shape, data), V::Tuple(s)) if s.len() == 5 => {
            // (version, shape, dtype, fortran_order, raw bytes)
            ensure!(!matches!(s[3], V::Bool(true)), "numpy arrays in Fortran order are not supported");
            *shape = ints(&s[1])?;
            if let V::Dtype(d) = &s[2] {
                *dtype = d.clone();
            }
            if let V::Bytes(b) = &s[4] {
                *data = b.clone();
            }
        }
        (V::Dtype(d), V::Tuple(s)) if s.len() >= 2 => {
            if let V::Str(order) = &s[1]
                && !d.starts_with(['<', '>', '|', '='])
            {
                *d = format!("{order}{d}");
            }
        }
        _ => {}
    }
    Ok(())
}

/// Every tensor in a pickled object, by its dotted key path (nested dicts are joined with '.', list items get their
/// index: `ema_state_dict.shadow_params.0`), and the paths in the order the pickle holds them.
fn collect(v: &V, prefix: &str, out: &mut BTreeMap<String, PtTensor>, order: &mut Vec<String>) {
    let key = |k: &str| if prefix.is_empty() { k.to_string() } else { format!("{prefix}.{k}") };
    match v {
        V::Tensor(t) => {
            if out.insert(prefix.to_string(), t.clone()).is_none() {
                order.push(prefix.to_string());
            }
        }
        V::List(items) => {
            for (k, val) in items.iter().enumerate() {
                collect(val, &key(&k.to_string()), out, order);
            }
        }
        V::Dict(items) => {
            for (k, val) in items {
                if let V::Str(k) = k {
                    collect(val, &key(k), out, order);
                }
            }
        }
        _ => {}
    }
}

/// An opened `torch.save` checkpoint.
pub struct Checkpoint {
    zip: zip::ZipArchive<File>,
    /// The folder every entry lives in (e.g. `decoder_step600`).
    root: String,
    pub tensors: BTreeMap<String, PtTensor>,
    /// The keys of `tensors` in the order the pickle holds them (a state dict's module order; parameter lists such as
    /// an EMA's `shadow_params` follow `model.parameters()`, which is that order without the aliases).
    pub order: Vec<String>,
    /// The whole pickled object as JSON (see [`to_json`]); LATO.2 keeps its model config next to the state dict.
    pub object: serde_json::Value,
}

/// A pickled value as JSON: dicts with string or integer keys become objects, tuples and lists arrays, tensors
/// `{"tensor": [shape], "dtype": "F32"}`, and anything opaque `null`.
fn to_json(v: &V) -> serde_json::Value {
    use serde_json::Value as J;
    match v {
        V::None | V::Mark | V::Opaque | V::Global(..) | V::Storage(..) | V::Bytes(..) => J::Null,
        V::Dtype(d) => J::String(d.clone()),
        V::NdArray(dtype, shape, data) => match ndarray_values(dtype, data) {
            Some(values) if values.len() == shape.iter().product::<usize>() => {
                serde_json::json!({ "ndarray": dtype, "shape": shape, "data": values })
            }
            _ => serde_json::json!({ "ndarray": dtype, "shape": shape, "data": null }),
        },
        V::Bool(b) => J::Bool(*b),
        V::Int(i) => J::from(*i),
        V::Float(f) => serde_json::Number::from_f64(*f).map(J::Number).unwrap_or(J::Null),
        V::Str(s) => J::String(s.clone()),
        V::Tuple(items) | V::List(items) => J::Array(items.iter().map(to_json).collect()),
        V::Dict(items) => J::Object(
            items
                .iter()
                .map(|(k, val)| {
                    let key = match k {
                        V::Str(s) => s.clone(),
                        V::Int(i) => i.to_string(),
                        other => format!("{other:?}"),
                    };
                    (key, to_json(val))
                })
                .collect(),
        ),
        V::Tensor(t) => serde_json::json!({ "tensor": t.shape, "dtype": format!("{:?}", t.dtype) }),
    }
}

/// A numpy array's elements as f64, for the dtypes artlab meets (`.npy` files of UniMate, docs/rig-and-moves.md#any-shape): floats, ints,
/// unsigned bytes and bools, little-endian (`<`, `|` or no byte order).
fn ndarray_values(dtype: &str, data: &[u8]) -> Option<Vec<f64>> {
    let d = dtype.trim_start_matches(['<', '|', '=']);
    if dtype.starts_with('>') {
        return None;
    }
    let each = |n: usize, f: &dyn Fn(&[u8]) -> f64| -> Option<Vec<f64>> {
        data.len().is_multiple_of(n).then(|| data.chunks_exact(n).map(f).collect())
    };
    match d {
        "f8" => each(8, &|b| f64::from_le_bytes(b.try_into().unwrap())),
        "f4" => each(4, &|b| f32::from_le_bytes(b.try_into().unwrap()) as f64),
        "f2" => each(2, &|b| f16::from_le_bytes([b[0], b[1]]).to_f64()),
        "i8" => each(8, &|b| i64::from_le_bytes(b.try_into().unwrap()) as f64),
        "i4" => each(4, &|b| i32::from_le_bytes(b.try_into().unwrap()) as f64),
        "i2" => each(2, &|b| i16::from_le_bytes([b[0], b[1]]) as f64),
        "u1" | "b1" => each(1, &|b| b[0] as f64),
        "i1" => each(1, &|b| b[0] as i8 as f64),
        _ => None,
    }
}

/// A `.npy` file as JSON. Plain arrays become `{"ndarray": dtype, "shape": […], "data": […]}`; object arrays
/// (`allow_pickle`, e.g. a saved dict) are read with the same pickle machine as checkpoints, never executed, and
/// numpy arrays inside them take the same form.
pub fn read_npy(path: &Path) -> Result<serde_json::Value> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    npy_json(&bytes).with_context(|| format!("reading {}", path.display()))
}

pub fn npy_json(bytes: &[u8]) -> Result<serde_json::Value> {
    ensure!(bytes.len() >= 10 && &bytes[..6] == b"\x93NUMPY", "not a .npy file");
    let (len, start): (usize, usize) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => {
            ensure!(bytes.len() >= 12, ".npy v2/v3 header is truncated");
            (u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize, 12)
        }
        v => bail!("unsupported .npy version {v}"),
    };
    let end = start.checked_add(len).filter(|&e| e <= bytes.len()).context(".npy header runs past the end")?;
    let header = String::from_utf8_lossy(&bytes[start..end]);
    let body = &bytes[end..];
    let field = |k: &str| -> Option<String> {
        let at = header.find(&format!("'{k}': "))? + k.len() + 4;
        let rest = &header[at..];
        let end = if rest.starts_with('(') { rest.find(')')? + 1 } else { rest.find(',')? };
        Some(rest[..end].trim().trim_matches('\'').to_string())
    };
    let descr = field("descr").context(".npy header without descr")?;
    ensure!(field("fortran_order").as_deref() == Some("False"), ".npy in Fortran order is not supported");
    if descr == "|O" {
        return Ok(to_json(&unpickle(body)?));
    }
    let shape: Vec<usize> = field("shape")
        .context(".npy header without shape")?
        .trim_matches(['(', ')'])
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse())
        .collect::<Result<_, _>>()
        .context(".npy shape")?;
    let values = ndarray_values(&descr, body).with_context(|| format!(".npy dtype {descr} is not supported"))?;
    ensure!(values.len() == shape.iter().product::<usize>(), ".npy holds {} values for shape {shape:?}", values.len());
    Ok(serde_json::json!({ "ndarray": descr, "shape": shape, "data": values }))
}

/// The f32 values of a `{"ndarray": …}` JSON value (see [`read_npy`]) and its shape.
pub fn ndarray_f32(v: &serde_json::Value) -> Option<(Vec<usize>, Vec<f32>)> {
    let shape = v.get("shape")?.as_array()?.iter().map(|d| d.as_u64().map(|d| d as usize)).collect::<Option<Vec<_>>>()?;
    let data = v.get("data")?.as_array()?.iter().map(|x| x.as_f64().map(|x| x as f32)).collect::<Option<Vec<_>>>()?;
    Some((shape, data))
}

impl Checkpoint {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut zip = zip::ZipArchive::new(file).with_context(|| format!("{} is not a torch.save zip", path.display()))?;
        let pkl = (0..zip.len())
            .filter_map(|k| zip.name_for_index(k).map(str::to_string))
            .find(|n| n.ends_with("/data.pkl"))
            .with_context(|| format!("{} has no data.pkl", path.display()))?;
        let root = pkl.trim_end_matches("/data.pkl").to_string();
        let mut bytes = Vec::new();
        zip.by_name(&pkl)?.read_to_end(&mut bytes)?;
        let obj = unpickle(&bytes).with_context(|| format!("reading {pkl}"))?;
        let mut tensors = BTreeMap::new();
        let mut order = vec![];
        collect(&obj, "", &mut tensors, &mut order);
        ensure!(!tensors.is_empty(), "{} holds no tensors", path.display());
        let object = to_json(&obj);
        Ok(Self { zip, root, tensors, order, object })
    }

    /// A tensor's elements as f32, in row-major order of its shape (strided views are gathered).
    pub fn read_f32(&mut self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensors.get(name).with_context(|| format!("no tensor {name}"))?.clone();
        let entry = format!("{}/data/{}", self.root, t.storage);
        let mut f = self.zip.by_name(&entry).with_context(|| format!("no storage {entry}"))?;
        let es = t.dtype.size();
        // The furthest element the view touches.
        let span = 1 + t.shape.iter().zip(&t.stride).map(|(&n, &s)| n.saturating_sub(1) * s).sum::<usize>();
        let start = t.offset * es;
        // Stored entries can't seek; skip to the view.
        std::io::copy(&mut (&mut f).take(start as u64), &mut std::io::sink())?;
        let mut raw = vec![0u8; span * es];
        f.read_exact(&mut raw).with_context(|| format!("{name}: storage too short"))?;
        let elem = |k: usize| -> f32 {
            let b = &raw[k * es..(k + 1) * es];
            match t.dtype {
                PtDtype::F32 => f32::from_le_bytes(b.try_into().unwrap()),
                PtDtype::F16 => f16::from_le_bytes([b[0], b[1]]).to_f32(),
                PtDtype::BF16 => bf16::from_le_bytes([b[0], b[1]]).to_f32(),
                PtDtype::I64 => i64::from_le_bytes(b.try_into().unwrap()) as f32,
            }
        };
        let n = t.numel();
        let mut out = Vec::with_capacity(n);
        let mut idx = vec![0usize; t.shape.len()];
        for _ in 0..n {
            out.push(elem(idx.iter().zip(&t.stride).map(|(i, s)| i * s).sum()));
            for d in (0..idx.len()).rev() {
                idx[d] += 1;
                if idx[d] < t.shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        Ok(out)
    }
}

/// Write `out`: a copy of the safetensors VAE at `vae` whose `decoder.*` tensors come from the state dict in
/// `decoder_pt` (names without the `decoder.` prefix), stored in the VAE's own float type. Every decoder tensor must be
/// replaced, with the same shape. Returns the number of tensors replaced.
pub fn vae_with_decoder(vae: &Path, decoder_pt: &Path, out: &Path) -> Result<usize> {
    let mut src = File::open(vae).with_context(|| format!("opening {}", vae.display()))?;
    let mut len = [0u8; 8];
    src.read_exact(&mut len)?;
    let hlen = u64::from_le_bytes(len) as usize;
    let mut hbytes = vec![0u8; hlen];
    src.read_exact(&mut hbytes)?;
    let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&hbytes)?;
    let data_start = 8 + hlen as u64;
    let mut ckpt = Checkpoint::open(decoder_pt)?;

    struct Entry {
        name: String,
        dtype: String,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }
    let mut entries = Vec::new();
    let mut replaced = 0;
    let mut names: Vec<&String> = header.keys().filter(|k| *k != "__metadata__").collect();
    names.sort();
    for name in names {
        let info = &header[name];
        let dtype = info["dtype"].as_str().context("dtype")?.to_string();
        let shape: Vec<usize> = info["shape"].as_array().context("shape")?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
        let off = info["data_offsets"].as_array().context("data_offsets")?;
        let (a, b) = (off[0].as_u64().unwrap_or(0), off[1].as_u64().unwrap_or(0));
        let bytes = match name.strip_prefix("decoder.") {
            Some(short) => {
                let t = ckpt.tensors.get(short).with_context(|| format!("{} lacks {short}", decoder_pt.display()))?;
                ensure!(t.shape == shape, "{short}: shape {:?} in the checkpoint, {:?} in the VAE", t.shape, shape);
                let v = ckpt.read_f32(short)?;
                replaced += 1;
                match dtype.as_str() {
                    "F32" => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                    "F16" => v.iter().flat_map(|x| f16::from_f32(*x).to_le_bytes()).collect(),
                    "BF16" => v.iter().flat_map(|x| bf16::from_f32(*x).to_le_bytes()).collect(),
                    other => bail!("{name}: decoder tensor of type {other}"),
                }
            }
            None => {
                let mut buf = vec![0u8; (b - a) as usize];
                src.seek(SeekFrom::Start(data_start + a))?;
                src.read_exact(&mut buf)?;
                buf
            }
        };
        entries.push(Entry { name: name.clone(), dtype, shape, bytes });
    }
    let wanted = ckpt.tensors.len();
    ensure!(replaced == wanted, "{} has {wanted} tensors but the VAE's decoder has {replaced}", decoder_pt.display());

    let mut head = serde_json::Map::new();
    if let Some(m) = header.get("__metadata__") {
        head.insert("__metadata__".into(), m.clone());
    }
    let mut at = 0usize;
    for e in &entries {
        head.insert(e.name.clone(), serde_json::json!({"dtype": e.dtype, "shape": e.shape, "data_offsets": [at, at + e.bytes.len()]}));
        at += e.bytes.len();
    }
    let mut hjson = serde_json::to_vec(&serde_json::Value::Object(head))?;
    while hjson.len() % 8 != 0 {
        hjson.push(b' ');
    }
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tmp =
        out.with_extension(format!("safetensors.{}-{}.part", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    let res = (|| -> Result<()> {
        let mut w = BufWriter::new(File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?);
        w.write_all(&(hjson.len() as u64).to_le_bytes())?;
        w.write_all(&hjson)?;
        for e in &entries {
            w.write_all(&e.bytes)?;
        }
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, out)?;
        Ok(())
    })();
    if res.is_err() {
        std::fs::remove_file(&tmp).ok();
    }
    res?;
    Ok(replaced)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pickle torch writes for `{"a.w": bf16 tensor of shape (2, 3), offset 4, row-major}` in an OrderedDict.
    fn state_dict_pickle() -> Vec<u8> {
        let mut p = vec![0x80, 2];
        p.extend(b"ccollections\nOrderedDict\nq\x00)Rq\x01(");
        let s = |p: &mut Vec<u8>, t: &str| {
            p.push(b'X');
            p.extend((t.len() as u32).to_le_bytes());
            p.extend(t.as_bytes());
        };
        s(&mut p, "a.w");
        p.extend(b"ctorch._utils\n_rebuild_tensor_v2\nq\x02(");
        p.push(b'(');
        s(&mut p, "storage");
        p.extend(b"ctorch\nBFloat16Storage\nq\x03");
        s(&mut p, "0");
        s(&mut p, "cpu");
        p.extend([b'K', 10, b't', b'Q']);
        p.extend([b'K', 4, b'K', 2, b'K', 3, 0x86, b'K', 3, b'K', 1, 0x86, 0x89]);
        p.extend(b"ccollections\nOrderedDict\n)R");
        p.extend(b"tR");
        p.extend(b"u}b.");
        p
    }

    #[test]
    fn reads_a_state_dict_without_running_it() {
        let v = unpickle(&state_dict_pickle()).unwrap();
        let (mut out, mut order) = (BTreeMap::new(), vec![]);
        collect(&v, "", &mut out, &mut order);
        assert_eq!(order, ["a.w"]);
        let t = &out["a.w"];
        assert_eq!((t.dtype, t.storage.as_str(), t.offset), (PtDtype::BF16, "0", 4));
        assert_eq!((t.shape.clone(), t.stride.clone()), (vec![2, 3], vec![3, 1]));
    }

    #[test]
    fn reads_a_pickled_numpy_dict() {
        // {"m": np.array([1.5, -2.0], dtype="<f4")}, as np.save(allow_pickle=True) writes it.
        let mut p = vec![0x80, 2, b'}', b'X', 1, 0, 0, 0, b'm'];
        p.extend(b"cnumpy._core.multiarray\n_reconstruct\ncnumpy\nndarray\nK\x00\x85C\x01b\x87R");
        p.extend(b"(K\x01K\x02\x85cnumpy\ndtype\nX\x02\x00\x00\x00f4\x89\x88\x87R(K\x03X\x01\x00\x00\x00<NNNK\x00K\x00K\x00tb\x89C\x08");
        p.extend(1.5f32.to_le_bytes());
        p.extend((-2.0f32).to_le_bytes());
        p.extend(b"tbs.");
        let mut npy = b"\x93NUMPY\x01\x00".to_vec();
        let head = "{'descr': '|O', 'fortran_order': False, 'shape': (), }\n";
        npy.extend((head.len() as u16).to_le_bytes());
        npy.extend(head.as_bytes());
        npy.extend(&p);
        let j = npy_json(&npy).unwrap();
        assert_eq!(ndarray_f32(&j["m"]), Some((vec![2], vec![1.5, -2.0])));
        assert_eq!(j["m"]["ndarray"], "<f4");
    }

    #[test]
    fn unknown_globals_stay_opaque() {
        // os.system("x") must never become anything but an opaque value.
        let mut p = vec![0x80, 2];
        p.extend(b"cos\nsystem\nX\x01\x00\x00\x00x\x85R.");
        assert_eq!(unpickle(&p).unwrap(), V::Opaque);
    }

    #[test]
    fn reads_tensor_bytes_from_the_zip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.pt");
        {
            let f = File::create(&path).unwrap();
            let mut z = zip::ZipWriter::new(f);
            let o: zip::write::SimpleFileOptions =
                zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
            z.start_file("ck/data.pkl", o).unwrap();
            z.write_all(&state_dict_pickle()).unwrap();
            z.start_file("ck/data/0", o).unwrap();
            for k in 0..10 {
                z.write_all(&bf16::from_f32(k as f32).to_le_bytes()).unwrap();
            }
            z.finish().unwrap();
        }
        let mut c = Checkpoint::open(&path).unwrap();
        assert_eq!(c.read_f32("a.w").unwrap(), vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    }

    #[test]
    fn rejects_truncated_npy_v2_and_bad_headers() {
        let dir = tempfile::tempdir().unwrap();
        // 11-byte .npy v2 header (needs at least 12 bytes for the u32 header length).
        let npy11 = dir.path().join("trunc_v2.npy");
        std::fs::write(&npy11, b"\x93NUMPY\x02\x00\x01\x00\x00").unwrap();
        assert!(read_npy(&npy11).is_err());

        // Header length exceeding file size.
        let npy_oob = dir.path().join("oob_v1.npy");
        std::fs::write(&npy_oob, b"\x93NUMPY\x01\x00\xff\x00{}").unwrap();
        assert!(read_npy(&npy_oob).is_err());

        // Bad magic.
        let bad = dir.path().join("bad.npy");
        std::fs::write(&bad, b"not a npy file").unwrap();
        assert!(read_npy(&bad).is_err());
    }
}
