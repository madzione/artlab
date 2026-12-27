//! flan-t5's tokenizer on sentences (docs/rig-and-moves.md#any-shape): pieces and ids, as the unimate engine will get them.
//!
//!     cargo run --release -p artlab-engines --example t5_tokens -- TOKENIZER.json "An object walks." …
use anyhow::{Context, Result};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let t =
        artlab_engines::t5_tokenizer::T5Tokenizer::open(std::path::Path::new(a.get(1).context("usage: t5_tokens TOKENIZER.json TEXT…")?))?;
    for text in &a[2..] {
        let p = t.pieces(text);
        println!("{text:?}\n  {:?}\n  {:?}", p.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), t.encode(text));
    }
    Ok(())
}
