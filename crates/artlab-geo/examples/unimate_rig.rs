//! UniMate's condition for one of artlab's rigs (docs/rig-and-moves.md#any-shape): reads a rigged GLB with Unity Humanoid names
//! (the Rig step's output), labels the joints, takes the upper legs as the facing pair and prints the condition.
//!
//!     cargo run --release -p artlab-geo --example unimate_rig -- RIGGED.glb [OUT.json]
use anyhow::{Context, Result};
use artlab_geo::unimate::*;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let path = a.get(1).context("usage: unimate_rig RIGGED.glb [OUT.json]")?;
    let sk = skin_skeleton(&artlab_geo::glb::Glb::read(std::path::Path::new(path))?)?;
    let labels: Vec<String> = sk.names.iter().map(|n| humanoid_label(n).unwrap_or_else(|| UNKNOWN_LABEL.into())).collect();
    let find = |n: &str| sk.names.iter().position(|x| x == n);
    let face = find("RightUpperLeg").zip(find("LeftUpperLeg"));
    let c = condition(&sk.heads, &sk.parents, &labels, face, false)?;
    let k = &c.canonical;
    println!(
        "{} joints, facing pair {:?}, turn {:.1}°, scale {:.4} (diameter {:.3} m), ground {:.4}",
        k.order.len(),
        k.face.map(|(r, l)| (&c.labels[r], &c.labels[l])),
        k.rotation.angle_between(glam::Quat::IDENTITY).to_degrees(),
        k.scale,
        2.0 / k.scale,
        k.ground
    );
    println!(
        "max depth {}, shared eigenvalues {:?}, λ {:?}",
        c.depths.iter().max().unwrap_or(&0),
        c.eigen.shared,
        c.eigen.eigenvalues.iter().map(|l| (l * 1e4).round() / 1e4).collect::<Vec<_>>()
    );
    for (j, &old) in k.order.iter().enumerate() {
        let p = k.positions[j];
        println!(
            "  {j:2} {:<24} {:<22} parent {:>2}  depth {}  ({:+.3}, {:+.3}, {:+.3})",
            sk.names[old], c.labels[j], k.parents[j], c.depths[j], p.x, p.y, p.z
        );
    }
    if let Some(out) = a.get(2) {
        let j = serde_json::json!({
            "names": k.order.iter().map(|&o| &sk.names[o]).collect::<Vec<_>>(),
            "labels": c.labels, "parents": k.parents, "depths": c.depths,
            "tpos": k.positions.iter().map(|p| [p.x, p.y, p.z]).collect::<Vec<_>>(),
            "face": k.face, "scale": k.scale, "spectral": c.spectral,
        });
        std::fs::write(out, serde_json::to_string_pretty(&j)?)?;
    }
    Ok(())
}
