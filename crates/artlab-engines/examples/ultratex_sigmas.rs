//! Prints UltraTex's sampler times for sd-cli's `--sigmas` (docs/textures.md): `ultratex_sigmas VIEW_PX [STEPS]`.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let px: u32 = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(1024);
    let steps: usize = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(artlab_engines::ultratex::STEPS);
    let s: Vec<String> = artlab_engines::ultratex::schedule(steps, px).iter().map(|t| format!("{t:.6}")).collect();
    println!("{}", s.join(","));
}
