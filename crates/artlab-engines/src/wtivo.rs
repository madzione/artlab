//! wtivo-cli (docs/watertight.md): the watertight clean-up after Pixal3D. It reads trellis-cli's raw decode
//! (`PIXAL3D_DUMP_RAW`, before any fill or remesh) and the voxel PBR of its `--dump-post`, closes the surface by a graph
//! cut over Delaunay tetrahedra, contours it with FaithC and writes a post dump that post-replay only decimates and
//! paints (`--no-weld --no-fill --no-remesh`, [`crate::pixal3d::NO_REMESH`]).
use std::path::Path;

use crate::Progress;
use crate::catalog::Resolved;
use crate::process::Invocation;

/// Points on the field's level set that become tetrahedra: 12 M (upstream's) and 4 M looked the same on the axe, and
/// 4 M is less than half the time (docs/watertight.md#measured).
pub const POINTS: u32 = 4_000_000;
/// How much more closing an opening costs than following the walls behind it: 20 keeps the gaps between arm and body
/// and the tunic's hem open, 10 sealed them (docs/watertight.md#measured).
pub const LAMBDA_FILL: u32 = 20;

/// `raw` (the raw decode) + `post` (its voxel PBR) → `out`, a post dump with the closed mesh.
pub fn command(r: &Resolved, raw: &Path, post: &Path, out: &Path) -> Invocation {
    Invocation::new(&r.wtivo).arg("--in").arg(raw).arg("--post").arg(post).arg("--out").arg(out).args([
        "--points".to_string(),
        POINTS.to_string(),
        "--lambda-fill".into(),
        LAMBDA_FILL.to_string(),
    ])
}

/// Progress from one `[wtivo] [N/6]` line, printed when stage N is done: the share of the run reached (from the
/// character at 1536 on the GPU solver: field 10 s, points 1 s, tetrahedra 4 s, cut 5 s, contour 9 s) and what comes next.
pub fn progress(line: &str) -> Option<Progress> {
    let rest = line.trim().strip_prefix("[wtivo] ")?;
    if rest.starts_with("input ") {
        return Some(Progress::new("Measuring the surface", Some(0.01)));
    }
    let n: usize = rest.strip_prefix('[')?.split_once("/6]")?.0.parse().ok()?;
    const NEXT: [(f32, &str); 6] = [
        (0.33, "Placing points"),
        (0.36, "Tetrahedra"),
        (0.50, "Closing the surface"),
        (0.67, "Cutting it out"),
        (0.69, "Contouring"),
        (0.97, "Writing"),
    ];
    let (f, label) = NEXT.get(n.checked_sub(1)?)?;
    Some(Progress::new(*label, Some(*f)))
}

/// The result line: `[wtivo] watertight=yes bad_edges=0 V=8251478 F=16503100 | peak RAM 4.4 GiB`.
#[derive(Debug, Clone, PartialEq)]
pub struct Done {
    pub watertight: bool,
    pub bad_edges: u64,
    pub faces: u64,
    pub peak_gib: Option<f32>,
}

pub fn parse_done(line: &str) -> Option<Done> {
    let rest = line.trim().strip_prefix("[wtivo] watertight=")?;
    let field = |k: &str| rest.split_whitespace().find_map(|w| w.strip_prefix(k)).and_then(|v| v.parse().ok());
    Some(Done {
        watertight: rest.starts_with("yes"),
        bad_edges: field("bad_edges=")?,
        faces: field("F=")?,
        peak_gib: rest.split_once("peak RAM ").and_then(|(_, v)| v.split_whitespace().next()?.parse().ok()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_line() {
        let s = artlab_core::Settings { models_dir: "/m".into(), engines_dir: "/e".into(), ..Default::default() };
        let r = Resolved::new(&s);
        let inv = command(&r, Path::new("/a/model.raw.bin"), Path::new("/a/model.post.bin"), Path::new("/a/model.wtivo.bin"));
        assert_eq!(
            inv.display(),
            "/e/wtivo-7a0ac7c-e1/wtivo-cli --in /a/model.raw.bin --post /a/model.post.bin --out /a/model.wtivo.bin \
             --points 4000000 --lambda-fill 20"
        );
    }

    #[test]
    fn progress_and_result_from_real_lines() {
        let p = |l: &str| progress(l).map(|p| (p.phase, p.fraction.unwrap()));
        assert_eq!(p("[wtivo] input V=6434164 F=13108766 | res 1536, final 1536").unwrap().0, "Measuring the surface");
        assert_eq!(p("[wtivo] [1/6] thick field: 30282816 voxels, 0.30 GiB, 9.7s"), Some(("Placing points".into(), 0.33)));
        assert_eq!(p("[wtivo] [3/6] tetrahedra: 26689565 (13217453 shell), 4.1s").unwrap().0, "Closing the surface");
        assert_eq!(p("[wtivo] [6/6] contour: V=8251478 F=16503100, 8249471 cells (1950 split), bad edges 24 -> 0 -> 0").unwrap().1, 0.97);
        assert!(p("[wtivo] check: CPU 186.9s flow 436863666, GPU flow 436863666").is_none());
        assert!(p("[wtivo] [7/6] nonsense").is_none());
        assert!(p("WARNING: radv is not a conformant Vulkan implementation").is_none());
        assert_eq!(
            parse_done("[wtivo] watertight=yes bad_edges=0 V=8251478 F=16503100 | peak RAM 4.4 GiB"),
            Some(Done { watertight: true, bad_edges: 0, faces: 16_503_100, peak_gib: Some(4.4) })
        );
        assert!(!parse_done("[wtivo] watertight=no bad_edges=12 V=1 F=2 | peak RAM 1.0 GiB").unwrap().watertight);
        assert!(parse_done("[wtivo] kept the largest of 3 pieces: F=10, bad edges 0").is_none());
    }
}
