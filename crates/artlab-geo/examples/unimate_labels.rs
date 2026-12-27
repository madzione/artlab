//! UniMate's geometric labeller (docs/rig-and-moves.md#any-shape) on a rigged GLB: the labels the rest pose gives (as for skin-tokens'
//! `bone_N` names) next to the labels its names give (Unity names, or upstream's reviewed `clean_joint_names` when a
//! `cond.npy` sits beside the GLB), and the facing pair each picks.
//!
//!     cargo run --release -p artlab-geo --example unimate_labels -- RIGGED.glb [auto|four-legs|bird|fish|snake]
use anyhow::{Context, Result};
use artlab_geo::unimate::body::{BodyType, body_labels};
use artlab_geo::unimate::labels::{fill_unnamed_with, resolve_face};
use artlab_geo::unimate::{UNKNOWN_LABEL, humanoid_label, skin_skeleton};

fn main() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::args().nth(1).context("usage: unimate_labels RIGGED.glb")?);
    let sk = skin_skeleton(&artlab_geo::glb::Glb::read(&path)?)?;
    let parents: Vec<i32> = sk.parents.iter().map(|p| p.map_or(-1, |p| p as i32)).collect();
    // Reference labels: upstream's reviewed ones (by raw name) when its cond.npy is beside the GLB, else Unity names.
    let cond = path.with_file_name("cond.npy");
    let reference: Vec<String> = if cond.is_file() {
        let v = artlab_engines::torch_pt::read_npy(&cond)?;
        let e = v.as_object().and_then(|o| o.values().next()).context("empty cond")?;
        let strs = |k: &str| {
            e[k].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect::<Vec<_>>()).unwrap_or_default()
        };
        let (raw, clean) = (strs("joint_names"), strs("clean_joint_names"));
        sk.names.iter().map(|n| raw.iter().position(|r| r == n).map(|i| clean[i].clone()).unwrap_or_default()).collect()
    } else {
        sk.names.iter().map(|n| humanoid_label(n).unwrap_or_default()).collect()
    };
    println!("turned {:.1}° to line up the mirror plane", artlab_geo::unimate::labels::yaw_align(&sk.heads).0.to_degrees());
    let body = std::env::args().nth(2).and_then(|s| BodyType::parse(&s)).unwrap_or_default();
    let geo = fill_unnamed_with(&vec![UNKNOWN_LABEL.to_string(); sk.names.len()], || body_labels(&parents, &sk.heads, body));
    let raw: Vec<String> = (0..sk.names.len()).map(|j| format!("bone_{j}")).collect();
    let mut same = 0;
    for j in 0..sk.names.len() {
        let eq = geo[j] == reference[j];
        same += usize::from(eq);
        println!("  {j:2} {:<28} {:<24} {:<24}{}", sk.names[j], reference[j], geo[j], if eq { "" } else { "  ≠" });
    }
    println!("{same}/{} geometric labels equal the reference", sk.names.len());
    let f = resolve_face(&geo, &raw, &sk.heads);
    println!(
        "facing pair from the geometry: {:?}",
        f.map(|f| (&sk.names[f.joints.0], &sk.names[f.joints.1], geo[f.joints.0].clone(), geo[f.joints.1].clone(), f.source))
    );
    let r = resolve_face(&reference, &sk.names, &sk.heads);
    println!("facing pair from the reference: {:?}", r.map(|f| (reference[f.joints.0].clone(), reference[f.joints.1].clone(), f.source)));
    Ok(())
}
