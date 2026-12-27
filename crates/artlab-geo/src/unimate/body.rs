//! Body types for rigs without anatomical names (docs/rig-and-moves.md#any-shape): skin-tokens' `bone_N` rigs are labelled from their
//! rest pose, and upstream's geometric rules ([`super::labels::parse_labels`]) only know legs, arms, wings and ears.
//! UniMate needs labels that say what the body is: the shark of upstream's examples only swims with its body axis
//! (Root / Spine / Tail / Head) **and** its fins labelled, either alone leaves it static. The person picks the
//! body type on the Rig card (preset from the asset's description, [`BodyType::guess`]), and these rules label the
//! same geometry for it.
//!
//! - **Auto:** upstream's geometric rules, unchanged.
//! - **Four legs / Bird:** upstream's rules, then the vocabulary upstream's reviewed quadruped (`unitree_go2`:
//!   Front / Back Hip, Thigh, Shin, Foot) and bird (`eagle`: a whole `Wing` per side) use.
//! - **Fish / Snake:** the body axis (the midline path with the longest reach front to back): the root, then Spine
//!   and Head (+ Jaw at the tip) on the shorter side, Spine and Tail on the longer one; midline branches off the tail
//!   are Tail, other midline branches are fins (Dorsal above the axis); side limbs are Pectoral Fin (the front pair)
//!   and Pelvic Fin. A snake gets the axis only, and its facing comes from the head and tail ends.

use super::labels::{MIDLINE_TOL, children, extent, median, mirror, parse_labels, subtree, yaw_align};
use glam::Vec3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BodyType {
    #[default]
    Auto,
    FourLegs,
    Bird,
    Fish,
    Snake,
}

impl BodyType {
    pub const ALL: [BodyType; 5] = [BodyType::Auto, BodyType::FourLegs, BodyType::Bird, BodyType::Fish, BodyType::Snake];

    /// The id used in files and on the command line.
    pub fn id(self) -> &'static str {
        match self {
            BodyType::Auto => "auto",
            BodyType::FourLegs => "four-legs",
            BodyType::Bird => "bird",
            BodyType::Fish => "fish",
            BodyType::Snake => "snake",
        }
    }

    /// The name shown in the studio.
    pub fn label(self) -> &'static str {
        match self {
            BodyType::Auto => "Auto",
            BodyType::FourLegs => "Four legs",
            BodyType::Bird => "Bird",
            BodyType::Fish => "Fish",
            BodyType::Snake => "Snake",
        }
    }

    /// Labels to offer in the label editor for this body type (upstream's vocabulary; own text is allowed too).
    pub fn suggestions(self) -> &'static [&'static str] {
        const COMMON: &[&str] = &["Root", "Hips", "Spine", "Chest", "Neck", "Head", "Jaw", "Tail", "Bone"];
        match self {
            BodyType::Auto => &[
                "Root",
                "Hips",
                "Spine",
                "Chest",
                "Neck",
                "Head",
                "Jaw",
                "Tail",
                "Left Shoulder",
                "Right Shoulder",
                "Left Upper Arm",
                "Right Upper Arm",
                "Left Forearm",
                "Right Forearm",
                "Left Hand",
                "Right Hand",
                "Left Thigh",
                "Right Thigh",
                "Left Shin",
                "Right Shin",
                "Left Foot",
                "Right Foot",
                "Left Wing",
                "Right Wing",
                "Left Ear",
                "Right Ear",
                "Antenna",
                "Leaf",
                "Bone",
            ],
            BodyType::FourLegs => &[
                "Root",
                "Hips",
                "Spine",
                "Chest",
                "Neck",
                "Head",
                "Jaw",
                "Left Ear",
                "Right Ear",
                "Tail",
                "Left Front Hip",
                "Right Front Hip",
                "Left Front Thigh",
                "Right Front Thigh",
                "Left Front Shin",
                "Right Front Shin",
                "Left Front Foot",
                "Right Front Foot",
                "Left Back Hip",
                "Right Back Hip",
                "Left Back Thigh",
                "Right Back Thigh",
                "Left Back Shin",
                "Right Back Shin",
                "Left Back Foot",
                "Right Back Foot",
                "Bone",
            ],
            BodyType::Bird => &[
                "Root",
                "Hips",
                "Spine",
                "Neck",
                "Head",
                "Jaw",
                "Tail",
                "Left Wing",
                "Right Wing",
                "Left Thigh",
                "Right Thigh",
                "Left Shin",
                "Right Shin",
                "Left Foot",
                "Right Foot",
                "Left Toe",
                "Right Toe",
                "Bone",
            ],
            BodyType::Fish => &[
                "Root",
                "Spine",
                "Head",
                "Jaw",
                "Tail",
                "Dorsal Fin",
                "Fin",
                "Left Pectoral Fin",
                "Right Pectoral Fin",
                "Left Pelvic Fin",
                "Right Pelvic Fin",
                "Bone",
            ],
            BodyType::Snake => COMMON,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|b| b.id() == s.trim().to_lowercase())
    }

    /// A guess from the asset's name or description ("a 3d anime style fish from the side" → Fish): the first word
    /// that names an animal of a known kind. Auto when none does.
    pub fn guess(text: &str) -> Self {
        const FISH: &[&str] = &[
            "fish",
            "fishes",
            "shark",
            "sharks",
            "whale",
            "whales",
            "dolphin",
            "dolphins",
            "goldfish",
            "koi",
            "carp",
            "salmon",
            "trout",
            "tuna",
            "piranha",
            "orca",
            "manta",
            "ray",
            "eel",
            "eels",
            "seahorse",
            "guppy",
            "betta",
            "clownfish",
            "swordfish",
            "pufferfish",
            "catfish",
            "mermaid",
        ];
        const SNAKE: &[&str] = &["snake", "snakes", "serpent", "serpents", "worm", "worms", "python", "cobra", "viper", "naga"];
        const BIRD: &[&str] = &[
            "bird", "birds", "eagle", "hawk", "falcon", "owl", "parrot", "crow", "raven", "pigeon", "dove", "chicken", "hen", "rooster",
            "duck", "goose", "swan", "penguin", "seagull", "gull", "sparrow", "robin", "phoenix", "griffin", "bat", "flamingo", "toucan",
            "peacock", "turkey", "ostrich",
        ];
        const FOUR: &[&str] = &[
            "dog",
            "dogs",
            "puppy",
            "cat",
            "cats",
            "kitten",
            "horse",
            "pony",
            "unicorn",
            "wolf",
            "fox",
            "cow",
            "bull",
            "ox",
            "pig",
            "boar",
            "sheep",
            "goat",
            "lamb",
            "deer",
            "elk",
            "moose",
            "reindeer",
            "lion",
            "tiger",
            "leopard",
            "cheetah",
            "panther",
            "bear",
            "rabbit",
            "bunny",
            "hare",
            "mouse",
            "rat",
            "hamster",
            "squirrel",
            "raccoon",
            "elephant",
            "rhino",
            "hippo",
            "giraffe",
            "zebra",
            "camel",
            "donkey",
            "lizard",
            "gecko",
            "crocodile",
            "alligator",
            "turtle",
            "tortoise",
            "frog",
            "toad",
            "dinosaur",
            "dragon",
            "quadruped",
            "hound",
            "beast",
        ];
        for w in text.to_lowercase().split(|c: char| !c.is_alphanumeric()) {
            for (words, body) in [(FISH, BodyType::Fish), (SNAKE, BodyType::Snake), (BIRD, BodyType::Bird), (FOUR, BodyType::FourLegs)] {
                if words.contains(&w) {
                    return body;
                }
            }
        }
        BodyType::Auto
    }
}

/// Labels for a rig without anatomical names (`""` where the rules say nothing; the caller keeps its placeholder
/// there), for the body type the person chose.
pub fn body_labels(parents: &[i32], rest: &[Vec3], body: BodyType) -> Vec<String> {
    match body {
        BodyType::Auto => parse_labels(parents, rest),
        BodyType::FourLegs => four_legs(parents, rest, parse_labels(parents, rest)),
        BodyType::Bird => bird(parse_labels(parents, rest)),
        BodyType::Fish => axis_labels(parents, rest, true).unwrap_or_else(|| parse_labels(parents, rest)),
        BodyType::Snake => axis_labels(parents, rest, false).unwrap_or_else(|| parse_labels(parents, rest)),
    }
}

/// `Left Upper Arm` → (`Left `, `Upper Arm`).
fn split_side(l: &str) -> (&str, &str) {
    for s in ["Left ", "Right "] {
        if let Some(r) = l.strip_prefix(s) {
            return (s, r);
        }
    }
    ("", l)
}

/// A four-legged body (upstream's reviewed Go2: Front / Back Hip, Thigh, Shin, Foot). Upstream's rules find the legs
/// (and call the front ones arms when they hang from a joint ahead of the hips); here each leg is a side limb from
/// the trunk, front or back by where it hangs against the head (or against upstream's arms, without a head), and
/// its main chain is named by its length: Hip, Thigh, Shin, Foot when it has four joints or more.
fn four_legs(parents: &[i32], rest: &[Vec3], labels: Vec<String>) -> Vec<String> {
    let leg_part = |l: &str| matches!(split_side(l).1, "Shoulder" | "Upper Arm" | "Thigh");
    let sided = |j: usize| !split_side(&labels[j]).0.is_empty();
    // Limb roots: a leg part whose parent has no side.
    let roots: Vec<usize> =
        (0..labels.len()).filter(|&j| leg_part(&labels[j]) && (parents[j] < 0 || !sided(parents[j] as usize))).collect();
    if roots.len() < 2 {
        return labels;
    }
    let mean = |v: &[usize]| v.iter().map(|&j| rest[j]).sum::<Vec3>() / v.len().max(1) as f32;
    let flat = |v: Vec3| Vec3::new(v.x, 0.0, v.z);
    let arms: Vec<usize> = roots.iter().copied().filter(|&j| split_side(&labels[j]).1 != "Thigh").collect();
    let hind: Vec<usize> = roots.iter().copied().filter(|&j| split_side(&labels[j]).1 == "Thigh").collect();
    let head = labels.iter().position(|l| l == "Head");
    let forward = match head {
        Some(h) => flat(rest[h] - mean(&roots)),
        None if !arms.is_empty() && !hind.is_empty() => flat(mean(&arms) - mean(&hind)),
        None => Vec3::ZERO,
    }
    .normalize_or_zero();
    if forward == Vec3::ZERO {
        return labels;
    }
    let along: Vec<f32> = roots.iter().map(|&j| rest[j].dot(forward)).collect();
    let (lo, hi) = along.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
    let mid = 0.5 * (lo + hi);
    let ext = extent(rest);
    let kids = children(parents);
    let sizes: Vec<usize> = (0..labels.len()).map(|j| subtree(&kids, j).len()).collect();
    let mut out = labels.clone();
    for (&r, &a) in roots.iter().zip(&along) {
        // Legs hanging from one spot (the span is under 5 % of the rig): upstream's arms are the front ones.
        let front = if hi - lo > 0.05 * ext { a > mid } else { arms.contains(&r) };
        let (side, _) = split_side(&labels[r]);
        let end = if front { "Front" } else { "Back" };
        let mut chain = vec![r];
        let mut seen = vec![false; kids.len()];
        seen[r] = true;
        while let Some(&next) = kids[*chain.last().unwrap()].iter().filter(|&&k| !seen[k]).max_by_key(|&&k| sizes[k]) {
            seen[next] = true;
            chain.push(next);
        }
        let names: &[&str] = match chain.len() {
            1 => &["Thigh"],
            2 => &["Thigh", "Shin"],
            3 => &["Thigh", "Shin", "Foot"],
            _ => &["Hip", "Thigh", "Shin", "Foot"],
        };
        for j in subtree(&kids, r) {
            out[j] = format!("{side}{end} Toe");
        }
        for (i, &j) in chain.iter().enumerate() {
            out[j] = format!("{side}{end} {}", names.get(i).copied().unwrap_or("Toe"));
        }
    }
    out
}

/// A bird's limbs that don't reach the ground are its wings, whole (upstream's reviewed eagle).
fn bird(labels: Vec<String>) -> Vec<String> {
    labels
        .into_iter()
        .map(|l| {
            let (side, part) = split_side(&l);
            let arm = matches!(part, "Shoulder" | "Upper Arm" | "Forearm" | "Hand" | "Ear") || part.ends_with("Finger");
            if !side.is_empty() && arm { format!("{side}Wing") } else { l }
        })
        .collect()
}

/// Midline tolerance for the body-axis rules, of the rig's extent, for joints without a mirror partner:
/// skin-tokens' axes wander more than upstream's 2 % (the fish's spine is 2.4 % off its mirror plane, its jaw tip
/// 4 %). A joint with a partner on the other side is a side limb however close it is (the shark's pelvic fins: 4.7 %).
const AXIS_MIDLINE_TOL: f32 = 0.06;
/// Along the tail side, the joints in the first 45 % of its reach are Spine, the rest Tail (upstream's shark: three
/// Spine, four Tail).
const SPINE_SHARE: f32 = 0.45;

/// The Fish and Snake rules (see the module docs); None when the rig has no midline root to hang an axis on.
fn axis_labels(parents: &[i32], rest: &[Vec3], fins: bool) -> Option<Vec<String>> {
    let n = parents.len();
    if n < 3 {
        return None;
    }
    let (_, p) = yaw_align(rest);
    let ext = extent(&p);
    let kids = children(parents);
    // The mirror plane: X or Z, whichever mirrors more joints (as upstream).
    let mut plane = (0usize, 0.0f32, 0usize);
    for axis in [0usize, 2] {
        let center = median(p.iter().map(|x| x[axis]).collect());
        let (_, count) = mirror(&p, axis, center, ext);
        if axis == 0 || count > plane.2 {
            plane = (axis, center, count);
        }
    }
    let (lat, center, _) = plane;
    let fwd = if lat == 0 { 2 } else { 0 };
    let (partner, _) = mirror(&p, lat, center, ext);
    let mid: Vec<bool> = (0..n)
        .map(|j| {
            let off = (p[j][lat] - center).abs();
            let paired = partner[j].is_some_and(|k| k != j && (p[k][lat] - center) * (p[j][lat] - center) < 0.0);
            off <= MIDLINE_TOL * ext || (off <= AXIS_MIDLINE_TOL * ext && !paired)
        })
        .collect();
    let root = parents.iter().position(|&x| x < 0)?;
    if !mid[root] {
        return None;
    }
    // Midline joints joined to the root through midline joints.
    let mut on = vec![false; n];
    let mut stack = vec![root];
    while let Some(j) = stack.pop() {
        on[j] = true;
        stack.extend(kids[j].iter().copied().filter(|&k| mid[k]));
    }
    let chain_up = |mut j: usize| {
        let mut v = vec![j];
        let mut seen = vec![false; n];
        seen[j] = true;
        while parents[j] >= 0 && (parents[j] as usize) < n {
            j = parents[j] as usize;
            if seen[j] {
                break;
            }
            seen[j] = true;
            v.push(j);
        }
        v
    };
    // The body axis: the two joints furthest apart front to back, and the path between them.
    let nodes: Vec<usize> = (0..n).filter(|&j| on[j]).collect();
    let mut ends = (root, root, 0.0f32);
    for (i, &a) in nodes.iter().enumerate() {
        for &b in &nodes[i + 1..] {
            let d = (p[a][fwd] - p[b][fwd]).abs();
            if d > ends.2 {
                ends = (a, b, d);
            }
        }
    }
    if ends.2 <= 0.1 * ext {
        return None;
    }
    let (ua, ub) = (chain_up(ends.0), chain_up(ends.1));
    let pivot = *ua.iter().find(|j| ub.contains(j))?;
    let side_a: Vec<usize> = ua.iter().copied().take_while(|&j| j != pivot).collect::<Vec<_>>().into_iter().rev().collect();
    let side_b: Vec<usize> = ub.iter().copied().take_while(|&j| j != pivot).collect::<Vec<_>>().into_iter().rev().collect();
    // The head is the shorter side from the pivot (the root sits in the body's front half: upstream's shark, our fish).
    let reach = |s: &[usize]| s.last().map_or(0.0, |&e| (p[e][fwd] - p[pivot][fwd]).abs());
    let (head_side, tail_side) = if reach(&side_a) <= reach(&side_b) { (side_a, side_b) } else { (side_b, side_a) };
    let tail_end = *tail_side.last()?;
    let forward_sign = -(p[tail_end][fwd] - p[pivot][fwd]).signum();
    let mut forward = Vec3::ZERO;
    forward[fwd] = forward_sign;
    let left = Vec3::Y.cross(forward);

    let mut out = vec![String::new(); n];
    for j in chain_up(pivot) {
        out[j] = "Root".into();
    }
    let k = head_side.len();
    for (i, &j) in head_side.iter().enumerate() {
        out[j] = if k >= 2 && i == k - 1 {
            "Jaw"
        } else if i + 2 >= k {
            "Head"
        } else {
            "Spine"
        }
        .into();
    }
    let total = reach(&tail_side).max(1e-6);
    for &j in &tail_side {
        out[j] = if (p[j][fwd] - p[pivot][fwd]).abs() <= SPINE_SHARE * total { "Spine" } else { "Tail" }.into();
    }
    // Branches off the axis: midline ones (fins along the back and belly, tail lobes) and side limbs.
    let axis: Vec<usize> = head_side.iter().chain(&tail_side).copied().chain([pivot]).collect();
    let mut limbs: Vec<(usize, usize)> = vec![]; // (limb root, the axis joint it hangs from)
    let mut queue: Vec<usize> = axis.clone();
    while let Some(a) = queue.pop() {
        for &c in &kids[a] {
            if axis.contains(&c) {
                continue;
            }
            if mid[c] && on[c] {
                // A midline branch: tail lobes off the tail, fins elsewhere (a snake keeps its placeholder).
                let label = if out[a] == "Tail" {
                    "Tail"
                } else if !fins {
                    ""
                } else if p[c].y >= p[a].y {
                    "Dorsal Fin"
                } else {
                    "Fin"
                };
                for j in subtree(&kids, c) {
                    out[j] = label.into();
                }
            } else if !mid[c] {
                limbs.push((c, a));
            }
        }
    }
    if fins {
        // Per side, the limb that hangs nearest the head is the pectoral fin; the others are pelvic fins.
        let head_end = head_side.last().copied().unwrap_or(pivot);
        let from_head = |j: usize| (p[j][fwd] - p[head_end][fwd]).abs();
        for side in ["Left", "Right"] {
            let mut mine: Vec<usize> =
                limbs.iter().map(|&(c, _)| c).filter(|&c| ((p[c] - p[pivot]).dot(left) > 0.0) == (side == "Left")).collect();
            mine.sort_by(|&a, &b| from_head(a).total_cmp(&from_head(b)));
            for (i, &c) in mine.iter().enumerate() {
                let part = if i == 0 { "Pectoral Fin" } else { "Pelvic Fin" };
                for j in subtree(&kids, c) {
                    out[j] = format!("{side} {part}");
                }
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unimate::labels::resolve_face;

    /// A fish along −X (head) / +X (tail), turned 20° about Y: root, a head and jaw ahead, four spine/tail joints
    /// behind with a forked tail, a dorsal fin, and two fin pairs.
    fn fish() -> (Vec<i32>, Vec<Vec3>) {
        let mut parents = vec![];
        let mut pos = vec![];
        let mut add = |p: i32, x: f32, y: f32, z: f32| {
            parents.push(p);
            pos.push(Vec3::new(x, y, z));
            parents.len() as i32 - 1
        };
        let root = add(-1, 0.0, 0.5, 0.0);
        let head = add(root, -0.3, 0.5, 0.0);
        add(head, -0.5, 0.45, 0.0);
        let mut a = root;
        for x in [0.3f32, 0.6, 0.9, 1.2] {
            a = add(a, x, 0.5, 0.0);
        }
        add(a, 1.4, 0.7, 0.0);
        add(a, 1.4, 0.3, 0.0);
        add(4, 0.4, 0.9, 0.0); // a dorsal fin on the second joint behind the root
        for (x, y, z) in [(0.05f32, 0.4, 0.25), (0.05, 0.4, -0.25), (0.4, 0.2, 0.2), (0.4, 0.2, -0.2)] {
            let l = add(root, x, y, z);
            add(l, x + 0.1, y - 0.1, z * 1.5);
        }
        let q = glam::Quat::from_rotation_y(20f32.to_radians());
        (parents, pos.into_iter().map(|p| q * p).collect())
    }

    #[test]
    fn a_fish_gets_its_axis_and_fins() {
        let (parents, pos) = fish();
        let got = body_labels(&parents, &pos, BodyType::Fish);
        assert_eq!(&got[..3], ["Root", "Head", "Jaw"]);
        assert_eq!(&got[3..7], ["Spine", "Spine", "Tail", "Tail"]);
        assert_eq!(&got[7..9], ["Tail", "Tail"]);
        assert_eq!(got[9], "Dorsal Fin");
        // Head along −X: its left is +Z (turned with the fish).
        assert_eq!(&got[10..14], ["Left Pectoral Fin", "Left Pectoral Fin", "Right Pectoral Fin", "Right Pectoral Fin"]);
        assert_eq!(&got[14..18], ["Left Pelvic Fin", "Left Pelvic Fin", "Right Pelvic Fin", "Right Pelvic Fin"]);
        let raw: Vec<String> = (0..parents.len()).map(|j| format!("bone_{j}")).collect();
        let f = resolve_face(&got, &raw, &pos).unwrap();
        assert_eq!((f.joints, f.source.as_str()), ((12, 10), "pectoral fin"));
        // A snake: the axis only, faced by head and tail.
        let snake = body_labels(&parents, &pos, BodyType::Snake);
        assert_eq!(&snake[..7], ["Root", "Head", "Jaw", "Spine", "Spine", "Tail", "Tail"]);
        assert!(snake[10..].iter().all(|l| l.is_empty()));
        assert!(resolve_face(&snake, &raw, &pos).unwrap().body_axis);
    }

    #[test]
    fn near_midline_joints_without_a_partner_stay_on_the_axis() {
        // The fish's jaw tip 4 % to one side stays the jaw; pelvic fins pulled in to 4.5 % still pair across.
        let (parents, mut pos) = fish();
        let q = glam::Quat::from_rotation_y(20f32.to_radians());
        pos[2] += q * Vec3::new(0.0, 0.0, 0.075);
        for (j, s) in [(14usize, 1.0f32), (16, -1.0)] {
            let mut v = q.inverse() * pos[j];
            v.z = 0.085 * s;
            pos[j] = q * v;
        }
        let got = body_labels(&parents, &pos, BodyType::Fish);
        assert_eq!(got[2], "Jaw");
        assert_eq!((got[14].as_str(), got[16].as_str()), ("Left Pelvic Fin", "Right Pelvic Fin"));
    }

    #[test]
    fn own_labels_win_and_move_the_facing() {
        let (parents, pos) = fish();
        let names: Vec<String> = (0..parents.len()).map(|j| format!("bone_{j}")).collect();
        let par: Vec<Option<usize>> = parents.iter().map(|&p| (p >= 0).then_some(p as usize)).collect();
        let none = crate::unimate::OwnLabels::new();
        let a = crate::unimate::annotate(&names, &par, &pos, BodyType::Fish, &none);
        assert_eq!((a.source, a.face.as_ref().unwrap().source.as_str()), ("geometry", "pectoral fin"));
        // The person calls the pectoral fins plain fins: the pelvic pair faces instead.
        let own: crate::unimate::OwnLabels =
            [("bone_10", "Fin"), ("bone_11", "Fin"), ("bone_12", "Fin"), ("bone_13", "Fin"), ("bone_5", " ")]
                .iter()
                .map(|(j, l)| (j.to_string(), l.to_string()))
                .collect();
        let b = crate::unimate::annotate(&names, &par, &pos, BodyType::Fish, &own);
        assert_eq!(b.source, "geometry + own");
        assert_eq!((b.labels[10].as_str(), b.suggested[10].as_str()), ("Fin", "Left Pectoral Fin"));
        assert_eq!(b.labels[5], a.labels[5], "an empty label leaves the joint to the body type");
        assert_eq!(b.face.unwrap().source, "pelvic fin");
    }

    #[test]
    fn four_legs_front_and_back() {
        // A quadruped along +Z: hips, spine, chest, head; three-joint legs from the hips and the chest (upstream's
        // rules call the front ones arms).
        let mut parents = vec![-1, 0, 1, 2];
        let mut pos = vec![Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.4), Vec3::new(0.0, 1.0, 0.8), Vec3::new(0.0, 1.3, 1.2)];
        for attach in [0usize, 2] {
            for sx in [1.0f32, -1.0] {
                let z = pos[attach].z;
                let base = pos.len() as i32;
                parents.extend([attach as i32, base, base + 1]);
                pos.extend([Vec3::new(0.2 * sx, 0.9, z), Vec3::new(0.2 * sx, 0.45, z), Vec3::new(0.2 * sx, 0.0, z + 0.05)]);
            }
        }
        let got = body_labels(&parents, &pos, BodyType::FourLegs);
        assert_eq!(&got[4..7], ["Left Back Thigh", "Left Back Shin", "Left Back Foot"]);
        assert_eq!(&got[10..13], ["Left Front Thigh", "Left Front Shin", "Left Front Foot"]);
        assert_eq!(&got[13..16], ["Right Front Thigh", "Right Front Shin", "Right Front Foot"]);
        // A Go2: four-joint legs all from the base, the head ahead (+Z): Hip, Thigh, Shin, Foot, front by the head.
        let mut parents = vec![-1, 0];
        let mut pos = vec![Vec3::new(0.0, 0.5, 0.0), Vec3::new(0.0, 0.6, 0.35)];
        for (sx, sz) in [(-1.0f32, 1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, -1.0)] {
            let base = pos.len() as i32;
            parents.extend([0, base, base + 1, base + 2]);
            pos.extend([
                Vec3::new(0.05 * sx, 0.5, 0.2 * sz),
                Vec3::new(0.1 * sx, 0.5, 0.2 * sz),
                Vec3::new(0.12 * sx, 0.25, 0.2 * sz),
                Vec3::new(0.12 * sx, 0.0, 0.2 * sz),
            ]);
        }
        let got = body_labels(&parents, &pos, BodyType::FourLegs);
        assert_eq!(&got[2..6], ["Right Front Hip", "Right Front Thigh", "Right Front Shin", "Right Front Foot"]);
        assert_eq!(&got[6..10], ["Left Back Hip", "Left Back Thigh", "Left Back Shin", "Left Back Foot"]);
        let raw: Vec<String> = (0..parents.len()).map(|j| format!("bone_{j}")).collect();
        assert_eq!(resolve_face(&got, &raw, &pos).unwrap().source, "back hip");
    }

    #[test]
    fn a_bird_has_whole_wings() {
        let l = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let quad = l(&["Hips", "Left Upper Arm", "Left Forearm", "Left Index Finger", "Left Thigh", "Left Shin", "Left Foot", "Head"]);
        assert_eq!(bird(quad), l(&["Hips", "Left Wing", "Left Wing", "Left Wing", "Left Thigh", "Left Shin", "Left Foot", "Head"]));
    }

    #[test]
    fn guesses_from_the_description() {
        assert_eq!(BodyType::guess("a 3d anime style fish from the side"), BodyType::Fish);
        assert_eq!(BodyType::guess("A cute red dragon, chibi"), BodyType::FourLegs);
        assert_eq!(BodyType::guess("knight in armour"), BodyType::Auto);
        assert_eq!(BodyType::guess("an eagle"), BodyType::Bird);
        assert_eq!(BodyType::parse("four-legs"), Some(BodyType::FourLegs));
    }
}
