//! What a `torch.save` checkpoint holds, without executing it (docs/game-ready.md#triangles-with-lato2): the pickled object with tensors
//! shown as shapes, then every tensor with its dtype and shape and the total parameter count.
//!
//!     cargo run --release -p artlab-engines --example pt_info -- CKPT.pt [--no-tensors]
use anyhow::{Result, ensure};
use std::path::Path;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 2, "usage: pt_info CKPT.pt [--no-tensors]");
    let ck = artlab_engines::torch_pt::Checkpoint::open(Path::new(&a[1]))?;
    // The object minus the state dict, which the tensor list below shows better.
    let mut obj = ck.object.clone();
    if let Some(m) = obj.as_object_mut() {
        for k in ["state_dict", "model", "ema"] {
            if m.contains_key(k) {
                m.insert(k.into(), serde_json::Value::String("<tensors below>".into()));
            }
        }
    }
    println!("{}", serde_json::to_string_pretty(&obj)?);
    let mut total = 0usize;
    for (name, t) in &ck.tensors {
        total += t.numel();
        if !a.iter().any(|x| x == "--no-tensors") {
            println!("{name}\t{:?}\t{:?}", t.dtype, t.shape);
        }
    }
    println!("{} tensors, {:.1} M parameters", ck.tensors.len(), total as f64 / 1e6);
    Ok(())
}
