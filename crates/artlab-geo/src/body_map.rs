//! Which joint of Kimodo's human skeleton each bone of a rig follows (docs/rig-and-moves.md#playing-human-moves).
//!
//! skin-tokens.cpp makes up a skeleton for every mesh and calls its bones `bone_0…N`, so names and numbers say nothing. What a
//! body looks like as a tree does: two branches that reach the floor side by side are legs, the joint they meet in is the
//! pelvis, the branch that climbs highest from there is the trunk, and the longest branch leaving the trunk on either side is an
//! arm. A leg's two longest bones that follow each other are thigh and shin; an arm is counted back from where its fingers start. Bones that fit nowhere (hair, a cape, a sword) follow the bone they hang on.

use anyhow::{Context, Result, ensure};
use glam::{Mat3, Vec3};

use crate::motion::soma_index;
use crate::retarget::Skeleton;

/// A leg ends within this share of the skeleton's height above its lowest joint.
const FLOOR_BAND: f32 = 0.18;
/// A leg starts at least this share of the height above it (a toe or a spur doesn't).
const HIP_BAND: f32 = 0.25;

struct Shape<'a> {
    sk: &'a Skeleton,
    kids: Vec<Vec<usize>>,
    /// Height of every joint, and the lowest and highest joint of the branch below it.
    y: Vec<f32>,
    low: Vec<f32>,
    top: Vec<f32>,
}

impl<'a> Shape<'a> {
    fn new(sk: &'a Skeleton, up: Vec3) -> Self {
        let y: Vec<f32> = sk.heads.iter().map(|h| h.dot(up)).collect();
        let (mut low, mut top) = (y.clone(), y.clone());
        for b in (0..sk.len()).rev() {
            if let Some(p) = sk.parents[b] {
                low[p] = low[p].min(low[b]);
                top[p] = top[p].max(top[b]);
            }
        }
        Shape { sk, kids: sk.children(), y, low, top }
    }

    fn head(&self, b: usize) -> Vec3 {
        self.sk.heads[b]
    }

    /// The branch from `b` down to the joint that is the longest way along the bones, and how long that way is.
    fn longest(&self, b: usize) -> (Vec<usize>, f32) {
        let mut best = (vec![], 0.0);
        for &k in &self.kids[b] {
            let (path, l) = self.longest(k);
            let l = l + self.head(k).distance(self.head(b));
            if l > best.1 {
                best = (path, l);
            }
        }
        best.0.insert(0, b);
        best
    }

    /// Where the lower half of a limb's two long bones starts: `path[i]` → `path[i+1]` → `path[i+2]` are its long bones.
    fn long_pair(&self, path: &[usize]) -> Option<usize> {
        let l: Vec<f32> = path.windows(2).map(|w| self.head(w[0]).distance(self.head(w[1]))).collect();
        (0..l.len().checked_sub(1)?).max_by(|&a, &b| {
            // The product favours two bones of like length over a long one beside a stub.
            (l[a] * l[a + 1]).total_cmp(&(l[b] * l[b + 1]))
        })
    }

    /// Where an arm's upper bone starts. The hand is where fingers branch off, or the end of a short arm without any; an arm that
    /// goes on in one line (a mitten, extra twist bones) is read by its long bones.
    fn upper_arm(&self, path: &[usize]) -> Option<usize> {
        let hand = (2..path.len()).find(|&i| self.kids[path[i]].len() > 1).unwrap_or(path.len().checked_sub(1)?);
        if (2..=3).contains(&hand) { Some(hand - 2) } else { self.long_pair(path) }
    }
}

/// Which SOMA joint every rig bone follows, and the character's own directions (left, up, forward) as columns.
pub fn map_to_soma(sk: &Skeleton, up: Vec3) -> Result<(Vec<usize>, Mat3)> {
    ensure!(sk.len() >= 10, "the skeleton has only {} bones, too few for a human body", sk.len());
    let s = Shape::new(sk, up);
    let n = sk.len();
    let floor = s.y.iter().copied().fold(f32::INFINITY, f32::min);
    let tall = s.y.iter().copied().fold(f32::NEG_INFINITY, f32::max) - floor;
    ensure!(tall > 0.0, "the skeleton is flat");
    let flat = |v: Vec3| v - up * v.dot(up);

    // The legs: of all pairs of branches from one joint that reach the floor, the pair whose ends stand furthest apart.
    let end_of = |b: usize| *s.longest(b).0.last().unwrap();
    let mut legs: Option<(usize, usize, usize, f32)> = None;
    for p in 0..n {
        let down: Vec<usize> =
            s.kids[p].iter().copied().filter(|&k| s.low[k] <= floor + FLOOR_BAND * tall && s.y[k] >= floor + HIP_BAND * tall).collect();
        for (i, &a) in down.iter().enumerate() {
            for &b in &down[i + 1..] {
                let apart = flat(s.head(end_of(a)) - s.head(end_of(b))).length();
                if legs.is_none_or(|l| apart > l.3) {
                    legs = Some((p, a, b, apart));
                }
            }
        }
    }
    let (pelvis, leg_a, leg_b, _) = legs.context("no two legs that reach the floor were found")?;
    let across = flat(s.head(leg_a) - s.head(leg_b)).normalize_or_zero();
    ensure!(across != Vec3::ZERO, "the legs start in the same place");

    // Each leg's long bones, foot and toes. The toes say which way the character faces.
    let limb = |b: usize, what: &str| -> Result<(Vec<usize>, usize)> {
        let path = s.longest(b).0;
        let i = s.long_pair(&path).with_context(|| format!("{what} has fewer than three joints"))?;
        Ok((path, i))
    };
    let mut leg_paths = [limb(leg_a, "a leg")?, limb(leg_b, "a leg")?];
    let toes = leg_paths.iter().map(|(p, i)| flat(s.head(*p.last().unwrap()) - s.head(p[i + 2]))).sum::<Vec3>();
    let mut forward = across.cross(up);
    let facing = if toes.dot(forward).abs() > 0.01 * tall { toes } else { flat(Vec3::Z) };
    if facing.dot(forward) < 0.0 {
        forward = -forward;
    }
    let left = up.cross(forward);
    let frame = Mat3::from_cols(left, up, forward);
    if s.head(leg_a).dot(left) < s.head(leg_b).dot(left) {
        leg_paths.swap(0, 1);
    }

    // The trunk: up from the pelvis, or from a joint above it in the tree when the legs hang on a branch of their own.
    let mut role: Vec<Option<usize>> = vec![None; n];
    let joint = |name: &str| soma_index(name).expect("a SOMA joint");
    let mut from = pelvis;
    let mut trunk = Vec::new();
    loop {
        role[from] = Some(joint("Hips"));
        let above = s.kids[from]
            .iter()
            .copied()
            .filter(|&k| ![leg_a, leg_b].contains(&k) && role[k].is_none() && s.top[k] > s.y[pelvis] + 0.25 * tall)
            .max_by(|&a, &b| s.top[a].total_cmp(&s.top[b]));
        match (above, sk.parents[from]) {
            (Some(k), _) => {
                let mut b = Some(k);
                while let Some(j) = b {
                    trunk.push(j);
                    b = s.kids[j].iter().copied().max_by(|&a, &b| s.top[a].total_cmp(&s.top[b]));
                }
                break;
            }
            (None, Some(p)) => from = p,
            (None, None) => break,
        }
    }
    let mut b = pelvis;
    while let Some(p) = sk.parents[b] {
        role[p].get_or_insert(joint("Hips"));
        b = p;
    }
    ensure!(!trunk.is_empty(), "no spine was found above the legs");

    // The arms: on each side, the longest branch off the trunk that leads outwards.
    let mut arms: [Option<(usize, Vec<usize>, f32)>; 2] = [None, None];
    for (at, &j) in trunk.iter().enumerate() {
        for &k in s.kids[j].iter().filter(|k| !trunk.contains(k)) {
            let (path, _) = s.longest(k);
            let out = (s.head(*path.last().unwrap()) - s.head(j)).dot(left);
            let side = &mut arms[(out < 0.0) as usize];
            if path.len() >= 3 && side.as_ref().is_none_or(|a| out.abs() > a.2) {
                *side = Some((at, path, out.abs()));
            }
        }
    }
    let [Some(arm_l), Some(arm_r)] = arms else { anyhow::bail!("no two arms were found on the spine") };
    let chest = arm_l.0.max(arm_r.0);

    // Spine joints up to the chest spread over SOMA's three; what is left above is neck and head.
    let spine = ["Spine1", "Spine2", "Chest"];
    for (i, &j) in trunk[..=chest].iter().enumerate() {
        let k = match chest {
            0 => 0,
            1 => i * 2,
            _ => (i as f32 * 2.0 / chest as f32).round() as usize,
        };
        role[j] = Some(joint(spine[k]));
    }
    let above = &trunk[chest + 1..];
    // The head is where things start to branch (hair, a jaw, ears), else the joint before a bare tip, else the last one.
    let head = above
        .iter()
        .position(|&j| s.kids[j].len() > 1)
        .filter(|&i| i > 0 || above.len() == 1)
        .unwrap_or(above.len().saturating_sub(1).min(2));
    for (i, &j) in above.iter().enumerate() {
        role[j] = Some(joint(if i >= head {
            "Head"
        } else if i == 0 {
            "Neck1"
        } else {
            "Neck2"
        }));
    }

    for (side, (path, i)) in ["Left", "Right"].into_iter().zip(&leg_paths) {
        for &j in &path[..*i] {
            role[j] = Some(joint("Hips"));
        }
        for (k, part) in ["Leg", "Shin", "Foot", "ToeBase"].iter().enumerate() {
            if let Some(&j) = path.get(i + k) {
                role[j] = Some(joint(&format!("{side}{part}")));
            }
        }
    }
    for (side, (_, path, _)) in ["Left", "Right"].into_iter().zip([arm_l, arm_r]) {
        let i = s.upper_arm(&path).context("an arm has fewer than three joints")?;
        for &j in &path[..i] {
            role[j] = Some(joint(&format!("{side}Shoulder")));
        }
        for (k, part) in ["Arm", "ForeArm", "Hand"].iter().enumerate() {
            role[path[i + k]] = Some(joint(&format!("{side}{part}")));
        }
        let reach = (s.head(path[i + 2]) - s.head(path[i + 1])).normalize_or_zero();
        fingers(&s, path[i + 2], reach, forward, side, &mut role);
    }
    // Everything else follows what it hangs on (parents come first).
    for b in 0..n {
        if role[b].is_none() {
            role[b] = Some(sk.parents[b].and_then(|p| role[p]).unwrap_or(joint("Hips")));
        }
    }
    Ok((role.into_iter().flatten().collect(), frame))
}

/// The fingers of `hand`: the one that starts closest to the wrist is the thumb, the others follow from front to back (arms
/// hang with the palms towards the body, so the index finger is in front).
fn fingers(s: &Shape, hand: usize, reach: Vec3, forward: Vec3, side: &str, role: &mut [Option<usize>]) {
    let mut chains: Vec<Vec<usize>> = s.kids[hand].iter().map(|&k| s.longest(k).0).collect();
    let along = |c: &Vec<usize>| (s.head(c[0]) - s.head(hand)).dot(reach);
    let mut named: Vec<(&str, usize, Vec<usize>)> = Vec::new();
    if chains.len() >= 2 {
        let t = (0..chains.len()).min_by(|&a, &b| along(&chains[a]).total_cmp(&along(&chains[b]))).unwrap();
        named.push(("Thumb", 1, chains.remove(t)));
    }
    chains.sort_by(|a, b| s.head(b[0]).dot(forward).total_cmp(&s.head(a[0]).dot(forward)));
    let names: &[&str] = match chains.len() {
        1 => &["Middle"],
        2 => &["Index", "Ring"],
        3 => &["Index", "Middle", "Ring"],
        _ => &["Index", "Middle", "Ring", "Pinky"],
    };
    // SOMA counts the bone in the palm as a finger's first; rigs start at the knuckle, its second.
    named.extend(names.iter().zip(chains).map(|(&n, c)| (n, 2, c)));
    for (finger, first, chain) in named {
        for (k, &j) in chain.iter().take(3).enumerate() {
            role[j] = soma_index(&format!("{side}Hand{finger}{}", first + k));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::SOMA77;
    use crate::retarget::tests::humanoid;

    fn names(sk: &Skeleton) -> Vec<&'static str> {
        map_to_soma(sk, Vec3::Y).unwrap().0.into_iter().map(|j| SOMA77[j]).collect()
    }

    #[test]
    fn a_human_tree_is_read_by_its_shape() {
        let sk = humanoid();
        let (_, frame) = map_to_soma(&sk, Vec3::Y).unwrap();
        assert!((frame - Mat3::IDENTITY).to_cols_array().iter().all(|v| v.abs() < 1e-5), "faces +z, left is +x: {frame:?}");
        assert_eq!(
            names(&sk),
            [
                "Hips",
                "Spine1",
                "Spine2",
                "Chest",
                "Neck1",
                "Head",
                "LeftShoulder",
                "LeftArm",
                "LeftForeArm",
                "LeftHand",
                "RightShoulder",
                "RightArm",
                "RightForeArm",
                "RightHand",
                "LeftLeg",
                "LeftShin",
                "LeftFoot",
                "LeftToeBase",
                "RightLeg",
                "RightShin",
                "RightFoot",
                "RightToeBase"
            ]
        );
    }

    #[test]
    fn a_turned_body_keeps_its_left() {
        let mut sk = humanoid();
        for h in &mut sk.heads {
            *h = Vec3::new(-h.x, h.y, -h.z);
        }
        let (_, frame) = map_to_soma(&sk, Vec3::Y).unwrap();
        assert!((frame.z_axis + Vec3::Z).length() < 1e-5 && (frame.x_axis + Vec3::X).length() < 1e-5);
        assert_eq!(names(&sk)[7], "LeftArm", "turning round doesn't swap the sides");
    }

    #[test]
    fn hair_and_capes_follow_what_they_hang_on() {
        let mut sk = humanoid();
        for (p, h) in [(5usize, [0.1, 1.75, 0.0]), (5, [-0.1, 1.75, 0.0]), (3, [0.0, 1.2, -0.2])] {
            sk.names.push("extra".into());
            sk.parents.push(Some(p));
            sk.heads.push(Vec3::from(h));
        }
        let n = names(&sk);
        assert_eq!(&n[22..], ["Head", "Head", "Chest"]);
        assert_eq!((n[4], n[5]), ("Neck1", "Head"));
    }

    #[test]
    fn five_fingers_are_told_apart() {
        let mut sk = humanoid();
        let hand = sk.heads[9];
        let reach = (sk.heads[9] - sk.heads[8]).normalize();
        // Thumb near the wrist, then four knuckles from front to back; two bones each.
        for (along, z) in [(0.03, 0.04), (0.09, 0.03), (0.09, 0.01), (0.09, -0.01), (0.09, -0.03)] {
            let knuckle = hand + reach * along + Vec3::Z * z;
            for (p, h) in [(9, knuckle), (sk.len(), knuckle + reach * 0.03)] {
                sk.names.push("finger".into());
                sk.parents.push(Some(p));
                sk.heads.push(h);
            }
        }
        let n = names(&sk);
        assert_eq!(n[9], "LeftHand");
        assert_eq!((n[22], n[23]), ("LeftHandThumb1", "LeftHandThumb2"));
        assert_eq!((n[24], n[26], n[28], n[30]), ("LeftHandIndex2", "LeftHandMiddle2", "LeftHandRing2", "LeftHandPinky2"));
    }

    #[test]
    fn long_collarbones_are_no_upper_arms() {
        let mut sk = humanoid();
        for (shoulder, side) in [(6, 1.0), (10, -1.0)] {
            sk.heads[shoulder] = Vec3::new(0.02 * side, 1.45, 0.0);
            for (k, at) in [[0.3, 1.45, 0.0], [0.4, 1.35, 0.0], [0.45, 1.3, 0.0]].into_iter().enumerate() {
                sk.heads[shoulder + 1 + k] = Vec3::new(at[0] * side, at[1], at[2]);
            }
        }
        assert_eq!(names(&sk)[6..10], ["LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"]);
    }

    #[test]
    fn a_snake_is_not_a_human() {
        let n = 12;
        let sk = Skeleton {
            names: vec!["s".into(); n],
            parents: (0..n).map(|i| i.checked_sub(1)).collect(),
            heads: (0..n).map(|i| Vec3::new(0.0, 0.1 + 0.001 * i as f32, i as f32)).collect(),
        };
        assert!(map_to_soma(&sk, Vec3::Y).is_err());
    }
}
