//! skin-tokens.cpp's `skintokens-cli rig`: a skeleton and learned skin weights for a character mesh
//! (docs/rig-and-moves.md#the-rig). Its output has no UVs or material; the pipeline grafts the
//! rig onto the textured game-ready GLB (`artlab_geo::rig`).

use std::path::Path;

use crate::catalog::{Resolved, SKINTOKENS_F16};
use crate::process::Invocation;

pub fn rig_command(r: &Resolved, mesh: &Path, out: &Path) -> Invocation {
    let mut inv =
        Invocation::new(&r.skintokens).arg("rig").arg(SKINTOKENS_F16.path(&r.models_dir)).arg(mesh).arg(out).args(["--device", "vulkan"]);
    if let Some(dir) = r.skintokens.parent() {
        inv = inv.cwd(dir);
    }
    inv
}

/// skintokens-cli prints no progress while it generates; a line naming the output means it is done.
pub fn is_done(line: &str) -> bool {
    line.contains("skeleton and skin weights written")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rig_command_line() {
        let s = artlab_core::Settings { models_dir: "/m".into(), engines_dir: "/e".into(), ..Default::default() };
        let d = rig_command(&Resolved::new(&s), Path::new("/a/in.glb"), Path::new("/a/out.glb")).display();
        assert_eq!(d, "/e/skin-tokens-43aac7b/skintokens-cli rig /m/skintokens-f16 /a/in.glb /a/out.glb --device vulkan");
        assert!(is_done("learned skeleton and skin weights written to /x.glb"));
    }
}
