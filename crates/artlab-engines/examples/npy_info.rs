//! What a `.npy` file holds, read without Python and without executing its pickle (docs/rig-and-moves.md#any-shape): the structure with
//! arrays shown as dtype and shape, and with `--full KEY.PATH` one value in full.
//!
//!     cargo run --release -p artlab-engines --example npy_info -- FILE.npy [--full a.b.c]
use anyhow::{Result, ensure};
use serde_json::Value;

fn brief(v: &Value) -> Value {
    match v {
        Value::Object(o) if o.contains_key("ndarray") => Value::String(format!(
            "{} {:?}",
            o["ndarray"].as_str().unwrap_or("?"),
            o["shape"].as_array().map(|s| s.len()).map(|_| &o["shape"])
        )),
        Value::Object(o) => Value::Object(o.iter().map(|(k, v)| (k.clone(), brief(v))).collect()),
        Value::Array(a) if a.len() > 8 => Value::String(format!("[{} items, first: {}]", a.len(), brief(&a[0]))),
        Value::Array(a) => Value::Array(a.iter().map(brief).collect()),
        other => other.clone(),
    }
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 2, "usage: npy_info FILE.npy [--full a.b.c]");
    let v = artlab_engines::torch_pt::read_npy(std::path::Path::new(&a[1]))?;
    if let Some(i) = a.iter().position(|x| x == "--full") {
        let mut cur = &v;
        for k in a[i + 1].split('.') {
            cur = cur.get(k).or_else(|| k.parse::<usize>().ok().and_then(|n| cur.get(n))).unwrap_or(&Value::Null);
        }
        println!("{}", serde_json::to_string(cur)?);
    } else {
        println!("{}", serde_json::to_string_pretty(&brief(&v))?);
    }
    Ok(())
}
