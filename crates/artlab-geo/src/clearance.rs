//! Keeps the arms of a retargeted character out of its own body (docs/rig-and-moves.md#playing-human-moves).
//!
//! The clips come from a slim person. On a knight in plate or a round animal the same angles put a fist into the chest. So the
//! trunk, neck and head get a shell of capsules as thick as the character is there, and when a forearm or hand is inside, the
//! whole arm turns about its shoulder by the smallest angle that brings it out. The turns are spread over the frames around, so
//! that an arm glides along the body instead of jumping. Hips and legs have no shell: hands hang beside them.

use glam::{Quat, Vec3};

use crate::motion::SOMA77;
use crate::retarget::{Pose, Skeleton, posed_heads};

/// The part of a bone's skin that lies within its capsule. What sticks out further is a pauldron's edge or a lock of hair.
const TRUNK_SHARE: f32 = 0.8;
const HEAD_SHARE: f32 = 0.6;
const ARM_SHARE: f32 = 0.5;
/// Where along the forearm and the hand an arm is looked at.
const PROBES: [(bool, f32); 6] = [(false, 0.25), (false, 0.5), (false, 0.75), (false, 1.0), (true, 0.5), (true, 1.0)];
/// Frames before and after over which a turn comes and goes.
const SPREAD: isize = 5;
const TRIES: usize = 24;
/// No arm is turned further than this (radians): a hand a little inside the body looks better than an arm torn away from its move.
const MOST: f32 = 1.05;

struct Capsule {
    bone: usize,
    radius: f32,
}

/// The shell of one character and the arms it holds off.
pub struct BodyShell {
    capsules: Vec<Capsule>,
    arms: Vec<Arm>,
    /// From each bone's joint to its end, at rest.
    along: Vec<Vec3>,
}

struct Arm {
    upper: usize,
    fore: Capsule,
    hand: Capsule,
    /// The upper arm and all that hangs on it.
    turns: Vec<usize>,
}

/// The point of the line from `a` to `b` closest to `p`.
pub fn nearest_on(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    a + ab * ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0)
}

impl BodyShell {
    /// None when the rig lacks a whole arm.
    pub fn new(sk: &Skeleton, map: &[usize], vertices: &[Vec3], influences: &[Vec<(usize, f32)>]) -> Option<Self> {
        let along: Vec<Vec3> = sk.tails().iter().zip(&sk.heads).map(|(t, h)| *t - *h).collect();
        // How far the skin each bone carries is from it, sorted.
        let mut skin: Vec<Vec<f32>> = vec![vec![]; sk.len()];
        for (v, inf) in vertices.iter().zip(influences) {
            if let Some(&(b, _)) = inf.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
                skin[b].push(v.distance(nearest_on(*v, sk.heads[b], sk.heads[b] + along[b])));
            }
        }
        skin.iter_mut().for_each(|d| d.sort_by(f32::total_cmp));
        let capsule = |bone: usize, share: f32| {
            let d = &skin[bone];
            Capsule { bone, radius: if d.is_empty() { 0.0 } else { d[((d.len() - 1) as f32 * share) as usize] } }
        };
        // Bones that repeat their parent's part are hair, capes or fingers without a name of their own.
        let first = |b: usize| sk.parents[b].is_none_or(|p| map[p] != map[b]);
        let bone_of = |joint: String| (0..sk.len()).find(|&b| SOMA77[map[b]] == joint);
        let arms: Vec<Arm> = ["Left", "Right"]
            .iter()
            .map(|side| {
                let upper = bone_of(format!("{side}Arm"))?;
                let mut turns = vec![upper];
                turns.extend((upper + 1..sk.len()).filter(|&b| {
                    let mut p = sk.parents[b];
                    while p.is_some_and(|q| q > upper) {
                        p = sk.parents[p.unwrap()];
                    }
                    p == Some(upper)
                }));
                Some(Arm {
                    upper,
                    fore: capsule(bone_of(format!("{side}ForeArm"))?, ARM_SHARE),
                    hand: capsule(bone_of(format!("{side}Hand"))?, ARM_SHARE),
                    turns,
                })
            })
            .collect::<Option<_>>()?;
        let mut capsules: Vec<Capsule> = (0..sk.len())
            .filter(|&b| first(b))
            .filter_map(|b| match SOMA77[map[b]] {
                "Spine1" | "Spine2" | "Chest" => Some(capsule(b, TRUNK_SHARE)),
                "Neck1" | "Neck2" | "Head" => Some(capsule(b, HEAD_SHARE)),
                _ => None,
            })
            .filter(|c| c.radius > 0.0)
            .collect();
        // The character was built with its arms beside the body, so nowhere is the body thicker than the room they leave.
        let shell = BodyShell { capsules: vec![], arms, along };
        let rest = Pose { world: vec![Quat::IDENTITY; sk.len()], root: sk.heads[sk.root()] };
        for c in &mut capsules {
            for arm in &shell.arms {
                for (p, r) in shell.probes(arm, &sk.heads, &rest) {
                    let room = p.distance(nearest_on(p, sk.heads[c.bone], sk.heads[c.bone] + shell.along[c.bone])) - r;
                    c.radius = c.radius.min(room.max(0.0));
                }
            }
        }
        Some(BodyShell { capsules, ..shell })
    }

    /// Points of an arm in a pose, each with the arm's thickness there.
    fn probes(&self, arm: &Arm, at: &[Vec3], pose: &Pose) -> [(Vec3, f32); PROBES.len()] {
        PROBES.map(|(in_hand, share)| {
            let c = if in_hand { &arm.hand } else { &arm.fore };
            (at[c.bone] + pose.world[c.bone] * self.along[c.bone] * share, c.radius)
        })
    }

    /// The deepest any of `probes` is inside the shell: how deep, where, and which way is out.
    fn deepest(&self, probes: &[(Vec3, f32)], at: &[Vec3], pose: &Pose) -> Option<(f32, Vec3, Vec3)> {
        let mut worst: Option<(f32, Vec3, Vec3)> = None;
        for c in &self.capsules {
            let (a, b) = (at[c.bone], at[c.bone] + pose.world[c.bone] * self.along[c.bone]);
            for &(p, r) in probes {
                let away = p - nearest_on(p, a, b);
                let depth = c.radius + r - away.length();
                if depth > 1e-4 && worst.is_none_or(|w| depth > w.0) {
                    worst = Some((depth, p, away.normalize_or_zero()));
                }
            }
        }
        worst
    }

    /// The turn about the shoulder that brings an arm out of the shell in one pose (none: the identity).
    fn way_out(&self, arm: &Arm, at: &[Vec3], pose: &Pose) -> Quat {
        let shoulder = at[arm.upper];
        let as_posed = self.probes(arm, at, pose);
        let mut turn = Quat::IDENTITY;
        for _ in 0..TRIES {
            let now = as_posed.map(|(p, r)| (shoulder + turn * (p - shoulder), r));
            let Some((depth, p, out)) = self.deepest(&now, at, pose) else { break };
            let lever = p - shoulder;
            // Turning about this axis moves the point straight out, as fast as its distance from the shoulder allows. A point
            // right on the bone, or out along the arm itself, has no such axis: any sideways one will do for a start.
            let axis = lever.cross(out);
            let axis = if axis.length() > 0.05 * lever.length() { axis } else { lever.any_orthogonal_vector() };
            let speed = axis.length().max(0.2 * lever.length()).max(1e-6);
            turn = Quat::from_axis_angle(axis.normalize(), (1.05 * depth / speed).min(0.4)) * turn;
        }
        turn
    }

    /// Bring the arms out of the body in all `frames`. Returns the largest turn in degrees.
    pub fn clear(&self, sk: &Skeleton, frames: &mut [Pose]) -> f32 {
        let at: Vec<Vec<Vec3>> = frames.iter().map(|f| posed_heads(sk, f)).collect();
        let n = frames.len() as isize;
        let mut largest = 0.0f32;
        for arm in &self.arms {
            let need: Vec<Vec3> =
                frames.iter().zip(&at).map(|(f, at)| self.way_out(arm, at, f).to_scaled_axis().clamp_length_max(MOST)).collect();
            if need.iter().all(|t| *t == Vec3::ZERO) {
                continue;
            }
            // Around each frame, the turn that asks for most, less the further away it is; then evened out.
            let near = |t: isize| (-SPREAD..=SPREAD).map(move |d| ((t + d).clamp(0, n - 1) as usize, d));
            let strong: Vec<Vec3> = (0..n)
                .map(|t| {
                    near(t)
                        .map(|(i, d)| need[i] * (1.0 - (d.abs() as f32 / (SPREAD + 1) as f32).powi(2)))
                        .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
                        .unwrap()
                })
                .collect();
            for t in 0..n {
                let (sum, all) = near(t).fold((Vec3::ZERO, 0.0), |(s, w), (i, d)| {
                    let k = (SPREAD + 1 - d.abs()) as f32;
                    (s + strong[i] * k, w + k)
                });
                let turn = sum / all;
                largest = largest.max(turn.length().to_degrees());
                let turn = Quat::from_scaled_axis(turn);
                for &b in &arm.turns {
                    let q = &mut frames[t as usize].world[b];
                    *q = (turn * *q).normalize();
                }
            }
        }
        largest
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body_map::map_to_soma;
    use crate::retarget::tests::humanoid;

    /// The small person with a barrel of a trunk, 12 cm thick to each side.
    fn barrel() -> (Skeleton, BodyShell) {
        let sk = humanoid();
        let (map, _) = map_to_soma(&sk, Vec3::Y).unwrap();
        let (mut skin, mut carried) = (vec![], vec![]);
        for b in 1..4 {
            for k in 0..24 {
                let round = Quat::from_rotation_y(k as f32 * std::f32::consts::TAU / 24.0) * Vec3::X * 0.12;
                skin.push(sk.heads[b] + Vec3::Y * 0.05 + round);
                carried.push(vec![(b, 1.0)]);
            }
        }
        let shell = BodyShell::new(&sk, &map, &skin, &carried).unwrap();
        (sk, shell)
    }

    /// Standing, the left arm turned across the chest in the given frames.
    fn hugging(sk: &Skeleton, shell: &BodyShell, frames: usize, when: impl Fn(usize) -> bool) -> Vec<Pose> {
        (0..frames)
            .map(|t| {
                let mut f = Pose { world: vec![Quat::IDENTITY; sk.len()], root: sk.heads[0] };
                if when(t) {
                    shell.arms[0].turns.iter().for_each(|&b| f.world[b] = Quat::from_rotation_y(-3.0));
                }
                f
            })
            .collect()
    }

    fn depth(sk: &Skeleton, shell: &BodyShell, f: &Pose) -> f32 {
        let at = posed_heads(sk, f);
        shell.deepest(&shell.probes(&shell.arms[0], &at, f), &at, f).map_or(0.0, |d| d.0)
    }

    #[test]
    fn an_arm_in_the_chest_comes_out() {
        let (sk, shell) = barrel();
        assert_eq!(shell.arms[0].turns, [7, 8, 9]);
        let mut frames = hugging(&sk, &shell, 9, |_| true);
        assert!(depth(&sk, &shell, &frames[4]) > 0.02, "the pose starts inside the body");
        let turned = shell.clear(&sk, &mut frames);
        assert!(turned > 5.0, "{turned}");
        assert!(frames.iter().all(|f| depth(&sk, &shell, f) < 2e-3));
    }

    #[test]
    fn an_arm_that_is_clear_stays() {
        let (sk, shell) = barrel();
        let mut rest = hugging(&sk, &shell, 5, |_| false);
        assert_eq!(shell.clear(&sk, &mut rest), 0.0);
        assert!(rest.iter().all(|f| f.world.iter().all(|q| *q == Quat::IDENTITY)));
    }

    #[test]
    fn the_turn_comes_and_goes_smoothly() {
        let (sk, shell) = barrel();
        let mut frames = hugging(&sk, &shell, 40, |t| t == 20);
        let before = frames.clone();
        shell.clear(&sk, &mut frames);
        let turn: Vec<f32> = frames.iter().zip(&before).map(|(a, b)| a.world[7].angle_between(b.world[7]).to_degrees()).collect();
        let most = turn.iter().copied().fold(0.0, f32::max);
        assert!(turn.windows(2).all(|w| (w[0] - w[1]).abs() < 0.35 * most), "{turn:?}");
        assert!(turn[5] < 1e-2 && turn[35] < 1e-2, "far away nothing turns");
    }
}
