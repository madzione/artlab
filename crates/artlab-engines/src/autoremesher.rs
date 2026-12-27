//! AutoRemesher's headless CLI: watertight triangle OBJ in, quad OBJ out.
//!
//! Its quad count is approximate and not deterministic (the same input gave 6.2k–10k quads
//! for a target of 8k), so callers calibrate: run, compare, and retry once with a scaled target.

use std::path::PathBuf;

use crate::catalog::Resolved;
use crate::process::Invocation;

#[derive(Debug, Clone)]
pub struct RemeshRequest {
    pub input: PathBuf,
    pub output: PathBuf,
    pub target_quads: u32,
    /// 0 = uniform quads (best edge flow in the spike), 1 = denser where curved.
    pub adaptivity: f32,
}

pub fn command(r: &Resolved, req: &RemeshRequest) -> Invocation {
    Invocation::new(&r.autoremesher).env("QT_QPA_PLATFORM", "offscreen").arg("-i").arg(&req.input).arg("-o").arg(&req.output).args([
        "--target-quads",
        &req.target_quads.to_string(),
        "--adaptivity",
        &format!("{}", req.adaptivity),
    ])
}

/// The quad count from its report (`Quads: 6337`).
pub fn parse_quads(line: &str) -> Option<u32> {
    line.trim().strip_prefix("Quads:").and_then(|n| n.trim().parse().ok())
}

/// A second target that should land closer, given what the first one produced.
/// None when the first result is already within `tolerance` (e.g. 0.2 = ±20 %).
pub fn retarget(wanted: u32, asked: u32, got: u32, tolerance: f32) -> Option<u32> {
    if got == 0 {
        return Some(asked);
    }
    let ratio = got as f32 / wanted.max(1) as f32;
    if (ratio - 1.0).abs() <= tolerance {
        return None;
    }
    let per_asked = got as f32 / asked.max(1) as f32;
    Some(((wanted as f32 / per_asked).round() as u32).clamp(100, 400_000))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_and_report() {
        let s = artlab_core::Settings::default();
        let r = Resolved::new(&s);
        let inv = command(&r, &RemeshRequest { input: "a.obj".into(), output: "b.obj".into(), target_quads: 5000, adaptivity: 0.0 });
        let d = inv.display();
        assert!(d.ends_with("autoremesher -i a.obj -o b.obj --target-quads 5000 --adaptivity 0"), "{d}");
        assert!(inv.env.contains(&("QT_QPA_PLATFORM".into(), "offscreen".into())));
        assert_eq!(parse_quads("Quads: 6337"), Some(6337));
        assert_eq!(parse_quads("Non-quads: 12"), None);
    }

    #[test]
    fn retarget_scales_toward_the_budget() {
        assert_eq!(retarget(5000, 5000, 5400, 0.2), None);
        // Asked 5000, got 8000: ask for 3125 next time.
        assert_eq!(retarget(5000, 5000, 8000, 0.2), Some(3125));
        assert_eq!(retarget(5000, 5000, 2500, 0.2), Some(10_000));
        assert_eq!(retarget(5000, 4000, 0, 0.2), Some(4000));
    }
}
