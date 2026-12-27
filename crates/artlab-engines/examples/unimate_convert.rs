//! UniMate's GGUFs by hand (docs/rig-and-moves.md#any-shape): pairs the EMA weights with their names and checks them, prints the
//! count and the stats, and with `--write` makes the GGUFs into the set's folder (`artlab install unimate` does the
//! same on install).
//!
//!     cargo run --release -p artlab-engines --example unimate_convert -- MODELS_DIR [--mixamo] [--write]
use anyhow::{Result, ensure};
use artlab_engines::catalog::{UNIMATE, UNIMATE_MIXAMO};
use artlab_engines::torch_pt::{Checkpoint, read_npy};
use artlab_engines::unimate::{MIXAMO, V3, convert_all, ema_tensors, stats};
use std::path::Path;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 2, "usage: unimate_convert MODELS_DIR [--mixamo] [--write]");
    let models = Path::new(&a[1]);
    let mixamo = a.iter().any(|x| x == "--mixamo");
    let (m, set) = if mixamo { (MIXAMO, &UNIMATE_MIXAMO) } else { (V3, &UNIMATE) };
    let run = m.run_dir(models);
    let ck = Checkpoint::open(&run.join(m.checkpoint))?;
    let t = ema_tensors(&ck)?;
    let n: usize = t.iter().map(|t| t.shape.iter().product::<usize>()).sum();
    let in_sd = ck.order.iter().filter(|k| k.starts_with("model_state_dict.")).count();
    println!(
        "{}: {} state-dict entries, {} parameters paired with EMA shadows, {n} values ({:.2} M)",
        m.dir,
        in_sd,
        t.len(),
        n as f64 / 1e6
    );
    for x in t.iter().take(4).chain(t.iter().filter(|x| x.name.contains("spectral_encoder.phi.0.w"))).chain(t.iter().rev().take(2)) {
        println!("  {}  {:?}  <- {}", x.name, x.shape, x.source);
    }
    // The GGUF must hold the EMA values, not the raw weights: compare the last tensor (the file's last bytes).
    let mut ck = ck;
    let last = t.last().unwrap();
    let ema = ck.read_f32(&last.source)?;
    let raw = ck.read_f32(&format!("model_state_dict.{}", &last.name[3..]))?;
    let diff = ema.iter().zip(&raw).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("{}: EMA {:?} raw {:?} (max |EMA - raw| {diff:.2e})", last.name, &ema[..3], &raw[..3]);
    if let Ok(bytes) = std::fs::read(m.gguf(models)) {
        let tail: Vec<f32> =
            bytes[bytes.len() - 4 * ema.len()..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        println!("  GGUF tail equals the EMA values: {}", tail == ema);
    }
    let js = read_npy(&run.join("dataset_stats.npy"))?;
    let keys: Vec<&String> = js.as_object().map(|o| o.keys().collect()).unwrap_or_default();
    println!("dataset_stats.npy keys: {keys:?}");
    for d in ["general", "mixamo", "truebones", "objaverse"] {
        match stats(&js, d) {
            Ok(s) => println!("  {d}: mean_root {:?}\n      std_local {:?}", &s.mean_root[..4], &s.std_local[..4]),
            Err(e) => println!("  {d}: {e}"),
        }
    }
    if a.iter().any(|x| x == "--write") {
        for (name, s) in convert_all(models, set, |i, n, name| println!("converting {name} ({}/{n})", i + 1))? {
            println!("{name}: {} tensors, {} bytes", s.tensors, s.bytes);
        }
    }
    Ok(())
}
