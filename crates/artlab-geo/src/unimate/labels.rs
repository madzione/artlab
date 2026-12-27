//! Joint labels and the facing pair for rigs without anatomical names (docs/rig-and-moves.md#any-shape): skin-tokens names its
//! bones `bone_N`, which upstream's rule cleaner turns into the placeholder `Bone`, so its geometric labeller does
//! the work. Ports of `data_process/joint_annotation/skeleton_parse.py` (`parse_labels`), `structure_rule.py`
//! (`fill_unnamed`) and `face_select_rule.py` (`resolve_face_joints`), keeping upstream's tolerances and tie rules
//! (first maximum wins; Python's iteration order over small-int sets is ascending).
//!
//! The 36 KB name cleaner for *named* rigs isn't ported: artlab's rigs either carry Unity Humanoid names
//! ([`super::humanoid_label`]) or skin-tokens' numbers.

use glam::Vec3;

const MIRROR_TOL: f32 = 0.03; // of the rig's extent
pub(super) const MIDLINE_TOL: f32 = 0.02;
const FLOOR_TOL: f32 = 0.1;
const FINGERS: [&str; 5] = ["Thumb Finger", "Index Finger", "Middle Finger", "Ring Finger", "Pinky Finger"];

pub(super) fn children(parents: &[i32]) -> Vec<Vec<usize>> {
    let mut kids = vec![vec![]; parents.len()];
    for (j, &p) in parents.iter().enumerate() {
        if p >= 0 {
            kids[p as usize].push(j);
        }
    }
    kids
}

/// Joint `j` and everything below it, in upstream's (stack) order.
pub(super) fn subtree(kids: &[Vec<usize>], j: usize) -> Vec<usize> {
    let (mut out, mut stack) = (vec![], vec![j]);
    while let Some(k) = stack.pop() {
        out.push(k);
        stack.extend(kids[k].iter().copied());
    }
    out
}

/// The first index of the largest value (Python's `max` with a key).
fn first_max<T: Copy>(items: impl IntoIterator<Item = T>, key: impl Fn(T) -> f32) -> Option<T> {
    let mut best: Option<(T, f32)> = None;
    for it in items {
        let k = key(it);
        if best.is_none_or(|(_, b)| k > b) {
            best = Some((it, k));
        }
    }
    best.map(|(it, _)| it)
}

fn main_path(kids: &[Vec<usize>], sizes: &[usize], j: usize) -> Vec<usize> {
    let mut path = vec![j];
    let mut seen = vec![false; kids.len()];
    if j < seen.len() {
        seen[j] = true;
    }
    while let Some(next) = first_max(kids[*path.last().unwrap()].iter().copied().filter(|&k| !seen[k]), |k| sizes[k] as f32) {
        seen[next] = true;
        path.push(next);
    }
    path
}

pub(super) fn median(mut v: Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// Joint → mirrored joint along `axis` (or none), and how many off-midline joints found one.
pub(super) fn mirror(p: &[Vec3], axis: usize, center: f32, ext: f32) -> (Vec<Option<usize>>, usize) {
    let mut out = vec![None; p.len()];
    let mut count = 0;
    for (i, a) in p.iter().enumerate() {
        let (m, d) = p
            .iter()
            .enumerate()
            .map(|(k, b)| {
                let mut q = *b;
                q[axis] = 2.0 * center - q[axis];
                (k, (*a - q).length())
            })
            .fold((0, f32::INFINITY), |best, x| if x.1 < best.1 { x } else { best });
        let ok = d <= MIRROR_TOL * ext;
        if ok {
            out[i] = Some(m);
            if (a[axis] - center).abs() > MIDLINE_TOL * ext {
                count += 1;
            }
        }
    }
    (out, count)
}

/// The rig's extent (largest side of its bounding box), as upstream measures tolerances by it.
pub(super) fn extent(p: &[Vec3]) -> f32 {
    let (lo, hi) = p.iter().fold((Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)), |(lo, hi), &x| (lo.min(x), hi.max(x)));
    let ext = (hi - lo).max_element().max(0.0);
    if ext > 0.0 { ext } else { 1.0 }
}

/// How many off-midline joints mirror across X or Z (the better of the two), and their summed mirror error.
fn symmetry_score(p: &[Vec3]) -> (usize, f32) {
    let ext = extent(p);
    let mut best = (0usize, f32::INFINITY);
    for axis in [0usize, 2] {
        let center = median(p.iter().map(|x| x[axis]).collect());
        let (m, count) = mirror(p, axis, center, ext);
        let err: f32 = m
            .iter()
            .enumerate()
            .filter_map(|(i, k)| k.map(|k| (i, k)))
            .filter(|&(i, _)| (p[i][axis] - center).abs() > MIDLINE_TOL * ext)
            .map(|(i, k)| {
                let mut q = p[k];
                q[axis] = 2.0 * center - q[axis];
                (p[i] - q).length()
            })
            .sum();
        if count > best.0 || (count == best.0 && err < best.1) {
            best = (count, err);
        }
    }
    best
}

/// **An addition to upstream:** the turn about Y (radians, within ±45°) that lines the rig's mirror plane up with
/// X or Z, and the rest positions turned by it. Upstream only tests the X and Z planes, so a rig that stands turned
/// (skin-tokens rigs of Pixal3D models often do: the fish of docs/rig-and-moves.md#any-shape is turned 21°) mirrors nothing and gets
/// no labels and no facing pair. A turn is only taken when it mirrors more joints than none, so a rig that already
/// lines up keeps upstream's labels exactly.
pub fn yaw_align(rest: &[Vec3]) -> (f32, Vec<Vec3>) {
    let turn = |a: f32| -> Vec<Vec3> {
        let q = glam::Quat::from_rotation_y(a);
        rest.iter().map(|&x| q * x).collect()
    };
    let at_zero = symmetry_score(rest);
    let score = |a: f32| symmetry_score(&turn(a));
    let better = |a: (usize, f32), b: (usize, f32)| a.0 > b.0 || (a.0 == b.0 && a.1 < b.1);
    let mut best = (0.0f32, at_zero);
    for deg in -45..45 {
        let a = (deg as f32).to_radians();
        let s = score(a);
        if better(s, best.1) {
            best = (a, s);
        }
    }
    // Refine to a tenth of a degree around the best whole degree.
    let coarse = best.0;
    for k in -10..=10 {
        let a = coarse + (k as f32 * 0.1).to_radians();
        let s = score(a);
        if better(s, best.1) {
            best = (a, s);
        }
    }
    if best.1.0 > at_zero.0 { (best.0, turn(best.0)) } else { (0.0, rest.to_vec()) }
}

struct Limb {
    root: usize,
    attach: usize,
    path: Vec<usize>,
    sub: Vec<usize>,
    floor: bool,
    top: f32,
    crowd: bool,
}

/// Body-part labels from the rest pose alone (Y up, the asset facing +Z unless it lies sideways): `""` where the
/// geometry says nothing. Upstream's `parse_labels`, step by step: symmetry, limbs, trunk, facing, segments.
pub fn parse_labels(parents: &[i32], rest: &[Vec3]) -> Vec<String> {
    let n = parents.len();
    let mut out = vec![String::new(); n];
    if n < 3 {
        return out;
    }
    let (_, aligned) = yaw_align(rest);
    let p = &aligned[..];
    let ext = extent(p);
    let kids = children(parents);
    let sizes: Vec<usize> = (0..n).map(|j| subtree(&kids, j).len()).collect();

    // 1. symmetry: X or Z, whichever mirrors more joints (X on a tie).
    let mut best: Option<(usize, f32, usize)> = None;
    for axis in [0usize, 2] {
        let center = median(p.iter().map(|x| x[axis]).collect());
        let (_, count) = mirror(p, axis, center, ext);
        if best.is_none_or(|b| count > b.2) {
            best = Some((axis, center, count));
        }
    }
    let (lat, center, mirrored) = best.unwrap();
    if mirrored < 2 {
        return out;
    }
    let fwd_axis = if lat == 0 { 2 } else { 0 };
    let midline: Vec<bool> = p.iter().map(|x| (x[lat] - center).abs() <= MIDLINE_TOL * ext).collect();
    let floor = p.iter().map(|x| x.y).fold(f32::INFINITY, f32::min);

    // 2. limbs: an off-midline joint with a midline parent.
    let mut limbs: Vec<Limb> = vec![];
    for j in 0..n {
        let par = parents[j];
        if midline[j] || par < 0 || !midline[par as usize] {
            continue;
        }
        let sub = subtree(&kids, j);
        let low = sub.iter().map(|&k| p[k].y).fold(f32::INFINITY, f32::min);
        let top = sub.iter().map(|&k| p[k].y).fold(f32::NEG_INFINITY, f32::max);
        limbs.push(Limb {
            root: j,
            attach: par as usize,
            path: main_path(&kids, &sizes, j),
            sub,
            floor: low - floor <= FLOOR_TOL * ext,
            top,
            crowd: false,
        });
    }
    if limbs.is_empty() {
        return out;
    }

    // 3. trunk
    let attaches = |pred: &dyn Fn(&Limb) -> bool, limbs: &[Limb]| {
        let mut a: Vec<usize> = limbs.iter().filter(|l| pred(l)).map(|l| l.attach).collect();
        a.sort();
        a.dedup();
        a
    };
    let leg_attach = attaches(&|l: &Limb| l.floor, &limbs);
    let hips = if !leg_attach.is_empty() {
        first_max(leg_attach.iter().copied(), |a| limbs.iter().filter(|l| l.floor && l.attach == a).count() as f32)
    } else if midline[0] {
        Some(0)
    } else {
        None
    };
    let mid_nodes: Vec<usize> = (0..n).filter(|&j| midline[j]).collect();
    let head = first_max(mid_nodes.iter().copied(), |j| p[j].y);
    let mut trunk: Vec<usize> = vec![];
    if let (Some(h), Some(hd)) = (hips, head) {
        let (mut a, mut chain) = (hd as i32, vec![]);
        let mut steps = 0usize;
        while a >= 0 && (a as usize) < n && midline[a as usize] && steps < n {
            steps += 1;
            chain.push(a as usize);
            if a as usize == h {
                break;
            }
            a = parents[a as usize];
        }
        if chain.last() == Some(&h) {
            chain.reverse();
            trunk = chain;
        }
    }
    let is_arm = |l: &Limb| !l.floor && trunk.contains(&l.attach) && Some(l.attach) != hips && Some(l.attach) != head;
    let is_ear = |l: &Limb| !l.floor && head.is_some() && Some(l.attach) == head;

    // Crowds of five or more limbs from one joint: left alone, unless they hang below it (tentacles).
    let mut by_attach: Vec<(usize, Vec<usize>)> = vec![];
    for (k, l) in limbs.iter().enumerate() {
        match by_attach.iter_mut().find(|(a, _)| *a == l.attach) {
            Some((_, g)) => g.push(k),
            None => by_attach.push((l.attach, vec![k])),
        }
    }
    for (a, group) in &by_attach {
        if group.len() >= 5 {
            let hang = group.iter().all(|&k| p[*limbs[k].path.last().unwrap()].y < p[*a].y);
            for &k in group {
                limbs[k].crowd = true;
                if hang && !limbs[k].floor {
                    for &j in &limbs[k].sub {
                        out[j] = "Tentacle".into();
                    }
                }
            }
        }
    }
    let legs: Vec<usize> = (0..limbs.len()).filter(|&k| limbs[k].floor && !limbs[k].crowd).collect();
    let mut arms: Vec<usize> = (0..limbs.len()).filter(|&k| is_arm(&limbs[k]) && !limbs[k].crowd).collect();
    let ears: Vec<usize> = (0..limbs.len()).filter(|&k| is_ear(&limbs[k]) && !limbs[k].crowd).collect();

    // 4. facing: +Z when the lateral axis is X (exports face +Z); a vote between +X and −X when it is Z.
    let mut votes: Vec<f32> = vec![];
    for &k in &legs {
        let path = &limbs[k].path;
        if path.len() >= 3 {
            let v = p[path[path.len() - 1]][fwd_axis] - p[path[path.len() - 2]][fwd_axis];
            if v.abs() > 0.03 * ext {
                votes.push(v.signum());
            }
        }
    }
    if let Some(hd) = head {
        for &k in kids[hd].iter().filter(|&&k| midline[k]) {
            let v = p[k][fwd_axis] - p[hd][fwd_axis];
            if v.abs() > 0.03 * ext {
                votes.push(v.signum());
            }
        }
    }
    let mut tails = vec![];
    if let Some(h) = hips {
        for &k in &kids[h] {
            if midline[k] && !trunk.contains(&k) {
                tails.push(k);
                let v = p[*main_path(&kids, &sizes, k).last().unwrap()][fwd_axis] - p[h][fwd_axis];
                if v.abs() > 0.05 * ext {
                    votes.push(-v.signum());
                }
            }
        }
    }
    if let (Some(h), Some(hd)) = (hips, head) {
        let v = p[hd][fwd_axis] - p[h][fwd_axis];
        if v.abs() > 0.15 * ext {
            votes = vec![v.signum()];
        }
    }
    let sign = if fwd_axis == 2 || votes.iter().sum::<f32>() >= 0.0 { 1.0 } else { -1.0 };
    let mut forward = Vec3::ZERO;
    forward[fwd_axis] = sign;
    let left = Vec3::Y.cross(forward);
    let origin = p[hips.unwrap_or(0)];
    let side = |j: usize| if (p[j] - origin).dot(left) > 0.0 { "Left" } else { "Right" };

    // 5. labels
    if let Some(h) = hips {
        out[h] = "Hips".into();
        let mut a = parents[h];
        let mut steps = 0usize;
        while a >= 0 && (a as usize) < n && steps < n {
            steps += 1;
            out[a as usize] = "Root".into();
            a = parents[a as usize];
        }
    }
    if !trunk.is_empty() {
        let top_arm = trunk.iter().enumerate().filter(|&(_, &j)| arms.iter().any(|&k| limbs[k].attach == j)).map(|(i, _)| i).max();
        for (i, &j) in trunk.iter().enumerate().skip(1) {
            out[j] = if Some(j) == head {
                "Head"
            } else if top_arm.is_some_and(|t| i > t) {
                "Neck"
            } else {
                "Spine"
            }
            .into();
        }
        if let Some(hd) = head {
            for k in subtree(&kids, hd).into_iter().skip(1) {
                if midline[k] {
                    out[k] = "Head".into();
                }
            }
        }
    }
    for &t in &tails {
        for k in subtree(&kids, t) {
            if midline[k] {
                out[k] = "Tail".into();
            }
        }
    }
    // A body whose head is ahead of the hips more than above them is horizontal: front legs are arm chains, and with
    // only one leg pair its other limb pair is wings.
    let horizontal = match (hips, head) {
        (Some(h), Some(hd)) => {
            let d = p[hd] - p[h];
            d[fwd_axis].abs() > d.y.abs()
        }
        _ => false,
    };
    let mut front: Vec<usize> = vec![];
    let leg_attach: Vec<usize> = {
        let mut a: Vec<usize> = legs.iter().map(|&k| limbs[k].attach).collect();
        a.sort();
        a.dedup();
        a
    };
    if leg_attach.len() >= 2
        && head.is_some()
        && let Some(h) = hips
    {
        let fa = first_max(leg_attach.iter().copied(), |a| (p[a] - p[h]).dot(forward)).unwrap();
        if fa != h {
            front = legs.iter().copied().filter(|&k| limbs[k].attach == fa).collect();
        }
    }
    for &k in &front {
        let l = &limbs[k];
        let s = side(l.root);
        let mut names = vec!["Upper Arm", "Forearm", "Hand", "Finger"];
        if l.path.len() > 4 {
            names.insert(0, "Shoulder");
        }
        for (i, &j) in l.path.iter().enumerate() {
            out[j] = format!("{s} {}", names[i.min(names.len() - 1)]);
        }
        for &j in &l.sub {
            if out[j].is_empty() {
                out[j] = format!("{s} Finger");
            }
        }
    }
    let legs: Vec<usize> = legs.into_iter().filter(|k| !front.contains(k)).collect();
    if horizontal && front.is_empty() {
        for &k in &arms {
            let s = side(limbs[k].root);
            for &j in &limbs[k].sub {
                out[j] = format!("{s} Wing");
            }
        }
        arms.clear();
    }
    for &k in &legs {
        let l = &limbs[k];
        let names: Vec<&str> = match l.path.len() {
            1 => vec!["Thigh"],
            2 => vec!["Thigh", "Shin"],
            3 => vec!["Thigh", "Shin", "Foot"],
            4 => vec!["Thigh", "Shin", "Foot", "Toe"],
            m => ["Thigh", "Shin", "Foot"].into_iter().chain(std::iter::repeat_n("Toe", m - 3)).collect(),
        };
        let s = side(l.root);
        for (&j, name) in l.path.iter().zip(&names) {
            out[j] = format!("{s} {name}");
        }
        let has_foot = names.contains(&"Foot");
        for &j in &l.sub {
            if out[j].is_empty() {
                out[j] = if has_foot { format!("{s} Toe") } else { String::new() };
            }
        }
    }
    for &k in &arms {
        let l = &limbs[k];
        let path = &l.path;
        let s = side(l.root);
        let hand_i = path
            .iter()
            .enumerate()
            .find(|&(i, &j)| i >= 2 && kids[j].len() >= 2)
            .map(|(i, _)| i)
            .unwrap_or_else(|| if path.len() >= 4 { 3 } else { path.len() - 1 }.min(path.len() - 1));
        let seg = ["Hand", "Forearm", "Upper Arm", "Shoulder"];
        for i in (0..=hand_i).rev() {
            out[path[i]] = format!("{s} {}", seg[(hand_i - i).min(3)]);
        }
        let hand = path[hand_i];
        let fingers = kids[hand].clone();
        label_fingers(&mut out, &kids, p, &fingers, s);
        if path.len() > hand_i + 1 && fingers.len() == 1 {
            for &j in &path[hand_i + 1..] {
                out[j] = format!("{s} Finger");
            }
        }
    }
    for &k in &ears {
        let l = &limbs[k];
        if l.top > p[l.attach].y {
            let s = side(l.root);
            for &j in &l.sub {
                out[j] = format!("{s} Ear");
            }
        }
    }
    out
}

fn label_fingers(out: &mut [String], kids: &[Vec<usize>], p: &[Vec3], fingers: &[usize], s: &str) {
    let chains: Vec<Vec<usize>> = fingers.iter().map(|&f| subtree(kids, f)).collect();
    if fingers.len() < 3 {
        for c in &chains {
            for &k in c {
                out[k] = format!("{s} Finger");
            }
        }
        return;
    }
    let base: Vec<Vec3> = fingers.iter().map(|&f| p[f]).collect();
    // The thumb: the base farthest from the mean of the others; then by distance from it.
    let dist: Vec<f32> = (0..base.len())
        .map(|i| {
            let others: Vec<Vec3> = base.iter().enumerate().filter(|&(k, _)| k != i).map(|(_, b)| *b).collect();
            (base[i] - others.iter().copied().sum::<Vec3>() / others.len() as f32).length()
        })
        .collect();
    let thumb = first_max(0..base.len(), |i| dist[i]).unwrap();
    let mut order: Vec<usize> = (0..base.len()).collect();
    order.sort_by(|&a, &b| (base[a] - base[thumb]).length().total_cmp(&(base[b] - base[thumb]).length()));
    let names: Vec<&str> = if fingers.len() > 5 {
        vec!["Finger"; fingers.len()]
    } else if fingers.len() == 5 {
        FINGERS.to_vec()
    } else {
        std::iter::once("Thumb Finger").chain(FINGERS[1..fingers.len()].iter().copied()).collect()
    };
    for (rank, &i) in order.iter().enumerate() {
        for &k in &chains[i] {
            out[k] = format!("{s} {}", names[rank.min(names.len() - 1)]);
        }
    }
}

/// `Left Foot End` → (`Left`, `Foot`): the side and the part without ` End`.
fn part(label: &str) -> (&str, &str) {
    let (side, rest) = if let Some(r) = label.strip_prefix("Left ") {
        ("Left", r)
    } else if let Some(r) = label.strip_prefix("Right ") {
        ("Right", r)
    } else {
        ("", label)
    };
    (side, rest.strip_suffix(" End").unwrap_or(rest))
}

/// Upstream's `fill_unnamed`: a rig whose labels are mostly the placeholder takes the geometric labels for them
/// (where the geometry gives one); a rig with names keeps its placeholders.
pub fn fill_unnamed(labels: &[String], parents: &[i32], rest: &[Vec3]) -> Vec<String> {
    fill_unnamed_with(labels, || parse_labels(parents, rest))
}

/// [`fill_unnamed`] with another source for the placeholders' labels (a body type's rules, [`super::body`]).
pub fn fill_unnamed_with(labels: &[String], proposal: impl FnOnce() -> Vec<String>) -> Vec<String> {
    let bone: Vec<bool> = labels.iter().map(|l| part(l).1 == super::UNKNOWN_LABEL).collect();
    if labels.is_empty() || bone.iter().filter(|&&b| b).count() as f32 <= 0.5 * labels.len() as f32 {
        return labels.to_vec();
    }
    let proposal = proposal();
    labels.iter().zip(proposal).zip(bone).map(|((l, p), b)| if b && !p.is_empty() { p } else { l.clone() }).collect()
}

/// Facing-pair parts, best first (upstream's `SYMMETRIC_PAIR_PRIORITY`).
const PAIR_PRIORITY: [&str; 70] = [
    "Thigh",
    "Shoulder",
    "Front Shoulder",
    "Back Hip",
    "Hip",
    "Scapula",
    "Upper Arm",
    "Arm",
    "Front Leg",
    "Hind Leg",
    "Middle Leg",
    "Back Leg",
    "Wing",
    "Leg",
    "Pectoral Fin",
    "Pelvic Fin",
    "Fin",
    "Gill",
    "Pincer",
    "Mandible",
    "Large Mandible",
    "Lower Mandible",
    "Stinger",
    "Claw",
    "Hand Claw",
    "Antenna",
    "Forearm",
    "Shin",
    "Knee",
    "Elbow",
    "Ankle",
    "Wrist",
    "Hand",
    "Palm",
    "Foot",
    "Heel",
    "Front Paw",
    "Back Paw",
    "Paw",
    "Front Hoof",
    "Rear Hoof",
    "Hoof",
    "Fetlock",
    "Cannon",
    "Metacarpus",
    "Pastern",
    "Toe",
    "Thumb Finger",
    "Index Finger",
    "Middle Finger",
    "Ring Finger",
    "Pinky Finger",
    "Finger",
    "Neck",
    "Eye",
    "Eyeball",
    "Eyelid",
    "Eyebrow",
    "Ear",
    "Horn",
    "Cheek",
    "Whisker",
    "Fang",
    "Barbel",
    "Tentacle",
    "Feather",
    "Tail",
    "",
    "",
    "",
];
const TAIL_KEYWORDS: [&str; 2] = ["Tail", "Tail Twist"];
const HEAD_KEYWORDS: [&str; 11] =
    ["Head", "Skull", "Skull Base", "Head End", "Jaw", "Upper Jaw", "Lower Jaw", "Tongue", "Muzzle", "Nose", "Chin"];

/// `Thigh 1` → `Thigh`.
fn strip_trailing_num(s: &str) -> &str {
    let t = s.trim_end_matches(|c: char| c.is_ascii_digit());
    if t.len() < s.len() && t.ends_with(char::is_whitespace) { t.trim_end() } else { s }
}

fn digit_runs(s: &str) -> Vec<&str> {
    s.split(|c: char| !c.is_ascii_digit()).filter(|r| !r.is_empty()).collect()
}

/// The facing pair upstream's rules pick.
#[derive(Debug, Clone, PartialEq)]
pub struct FacePair {
    /// (right, left), or (head end, tail tip) with `body_axis`.
    pub joints: (usize, usize),
    pub body_axis: bool,
    /// The part (`thigh`, `shoulder`, …, or `body_axis`).
    pub source: String,
}

/// Horizontal separation in the rest pose, the condition the facing needs (upstream's `_separated`).
pub fn separated(a: Vec3, b: Vec3) -> bool {
    let across = (a - b) / (a - b).length().max(1e-8);
    Vec3::Y.cross(across).length() > 1e-6
}

/// Upstream's `resolve_face_joints`: the best `Right X` / `Left X` pair (mirrored joints matched by the digits of
/// their names) whose joints are horizontally apart, else the head and tail ends for a body axis, else none.
pub fn resolve_face(labels: &[String], raw: &[String], rest: &[Vec3]) -> Option<FacePair> {
    let mut right: Vec<(String, Vec<usize>)> = vec![];
    let mut left: Vec<(String, Vec<usize>)> = vec![];
    for (i, l) in labels.iter().enumerate() {
        let (map, rest) = if let Some(r) = l.strip_prefix("Right ") {
            (&mut right, r)
        } else if let Some(r) = l.strip_prefix("Left ") {
            (&mut left, r)
        } else {
            continue;
        };
        let key = strip_trailing_num(rest).to_string();
        match map.iter_mut().find(|(k, _)| *k == key) {
            Some((_, v)) => v.push(i),
            None => map.push((key, vec![i])),
        }
    }
    let common: Vec<&String> = right.iter().map(|(k, _)| k).filter(|k| left.iter().any(|(l, _)| l == *k)).collect();
    let mut ordered: Vec<String> =
        PAIR_PRIORITY.iter().filter(|p| !p.is_empty() && common.iter().any(|c| c == p)).map(|s| s.to_string()).collect();
    let mut rest_parts: Vec<String> = common.iter().filter(|c| !PAIR_PRIORITY.contains(&c.as_str())).map(|c| c.to_string()).collect();
    rest_parts.sort();
    ordered.extend(rest_parts);
    // Pairs are matched in the frame where the rig mirrors across X or Z (a turned rig, see [`yaw_align`]).
    let (_, aligned) = yaw_align(rest);
    for suffix in ordered {
        let r = &right.iter().find(|(k, _)| *k == suffix).unwrap().1;
        let l = &left.iter().find(|(k, _)| *k == suffix).unwrap().1;
        let (ri, li) = match_pair(r, l, raw, &aligned);
        if separated(rest[ri], rest[li]) {
            return Some(FacePair { joints: (ri, li), body_axis: false, source: suffix.to_lowercase() });
        }
    }
    let (mut tail, mut head) = (None, None);
    for (i, l) in labels.iter().enumerate() {
        let base = strip_trailing_num(l);
        if TAIL_KEYWORDS.contains(&base) {
            tail = Some(i);
        }
        if HEAD_KEYWORDS.contains(&base) {
            head = Some(i);
        }
    }
    match (head, tail) {
        (Some(h), Some(t)) => Some(FacePair { joints: (h, t), body_axis: true, source: "body_axis".into() }),
        _ => None,
    }
}

/// Upstream's `_match_pair_by_suffix`: one right and one left joint with the same digits in their raw names (all of
/// them, then all but the last group), else the first of each side.
///
/// **One change:** when the names can't tell (skin-tokens' `bone_N`: one digit group each, so upstream's second tier
/// matches anything), the first right joint is paired with the left joint that mirrors it best: the one whose
/// separation is most purely along one horizontal axis. Upstream would pair a quadruped's front-right hip with
/// its back-left one when all four legs hang from one joint, a diagonal that turns the facing by tens of degrees.
fn match_pair(r: &[usize], l: &[usize], raw: &[String], rest: &[Vec3]) -> (usize, usize) {
    if r.len() == 1 && l.len() == 1 {
        return (r[0], l[0]);
    }
    let unnamed = |i: usize| digit_runs(&raw[i]).len() <= 1;
    if r.iter().chain(l).all(|&i| unnamed(i)) {
        let off_mirror = |a: Vec3, b: Vec3| {
            let v = a - b;
            let lateral = v.x.abs().max(v.z.abs());
            (v.length_squared() - lateral * lateral).max(0.0).sqrt()
        };
        let ri = r[0];
        let li = l.iter().copied().min_by(|&a, &b| off_mirror(rest[ri], rest[a]).total_cmp(&off_mirror(rest[ri], rest[b]))).unwrap_or(l[0]);
        return (ri, li);
    }
    for drop_last in [false, true] {
        let sig = |i: usize| {
            let mut d = digit_runs(&raw[i]);
            if drop_last {
                d.pop();
            }
            d
        };
        for &ri in r {
            if let Some(&li) = l.iter().find(|&&li| sig(li) == sig(ri)) {
                return (ri, li);
            }
        }
    }
    (r[0], l[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stick humanoid facing +Z (left at +X): hips, spine ×2, neck, head; arms of shoulder, upper arm, forearm,
    /// hand with three fingers; legs of thigh, shin, foot, toe.
    fn humanoid() -> (Vec<i32>, Vec<Vec3>, Vec<&'static str>) {
        let mut parents = vec![];
        let mut pos = vec![];
        let mut want = vec![];
        let mut add = |p: i32, x: f32, y: f32, z: f32, w: &'static str| {
            parents.push(p);
            pos.push(Vec3::new(x, y, z));
            want.push(w);
            parents.len() as i32 - 1
        };
        let hips = add(-1, 0.0, 1.0, 0.0, "Hips");
        let s1 = add(hips, 0.0, 1.15, 0.0, "Spine");
        let s2 = add(s1, 0.0, 1.3, 0.0, "Spine");
        let neck = add(s2, 0.0, 1.5, 0.0, "Neck");
        add(neck, 0.0, 1.65, 0.0, "Head");
        for (sx, side) in [(1.0f32, "Left"), (-1.0, "Right")] {
            let names: [&'static str; 8] = if side == "Left" {
                ["Left Shoulder", "Left Upper Arm", "Left Forearm", "Left Hand", "Left Thigh", "Left Shin", "Left Foot", "Left Toe"]
            } else {
                ["Right Shoulder", "Right Upper Arm", "Right Forearm", "Right Hand", "Right Thigh", "Right Shin", "Right Foot", "Right Toe"]
            };
            let sh = add(s2, 0.1 * sx, 1.45, 0.0, names[0]);
            let ua = add(sh, 0.2 * sx, 1.45, 0.0, names[1]);
            let fa = add(ua, 0.45 * sx, 1.45, 0.0, names[2]);
            let hand = add(fa, 0.7 * sx, 1.45, 0.0, names[3]);
            let (thumb, index, middle): (&'static str, &'static str, &'static str) = if side == "Left" {
                ("Left Thumb Finger", "Left Index Finger", "Left Middle Finger")
            } else {
                ("Right Thumb Finger", "Right Index Finger", "Right Middle Finger")
            };
            add(hand, 0.74 * sx, 1.45, 0.06, thumb);
            add(hand, 0.8 * sx, 1.45, 0.01, index);
            add(hand, 0.8 * sx, 1.45, -0.02, middle);
            let th = add(hips, 0.1 * sx, 0.95, 0.0, names[4]);
            let sn = add(th, 0.1 * sx, 0.5, 0.0, names[5]);
            let ft = add(sn, 0.1 * sx, 0.08, 0.0, names[6]);
            add(ft, 0.1 * sx, 0.0, 0.15, names[7]);
        }
        (parents, pos, want)
    }

    #[test]
    fn geometric_labels_of_a_stick_humanoid() {
        let (parents, pos, want) = humanoid();
        let got = parse_labels(&parents, &pos);
        for (j, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g, w, "joint {j}");
        }
        // bone_N names → placeholders → all filled; the thighs face.
        let raw: Vec<String> = (0..parents.len()).map(|j| format!("bone_{j}")).collect();
        let filled = fill_unnamed(&vec![super::super::UNKNOWN_LABEL.to_string(); parents.len()], &parents, &pos);
        assert_eq!(filled, got);
        let f = resolve_face(&filled, &raw, &pos).unwrap();
        assert_eq!((filled[f.joints.0].as_str(), filled[f.joints.1].as_str(), f.body_axis), ("Right Thigh", "Left Thigh", false));
    }

    #[test]
    fn a_turned_rig_keeps_its_labels() {
        // The stick humanoid turned 25° about Y mirrors across neither X nor Z; lined up first, it labels as before.
        let (parents, pos, want) = humanoid();
        let q = glam::Quat::from_rotation_y(25f32.to_radians());
        let turned: Vec<Vec3> = pos.iter().map(|&p| q * p).collect();
        let (angle, _) = yaw_align(&turned);
        assert!((angle.to_degrees() + 25.0).abs() < 1.0, "turned back by {}°", angle.to_degrees());
        let got = parse_labels(&parents, &turned);
        for (j, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g, w, "joint {j}");
        }
        let raw: Vec<String> = (0..parents.len()).map(|j| format!("bone_{j}")).collect();
        let f = resolve_face(&got, &raw, &turned).unwrap();
        assert_eq!((got[f.joints.0].as_str(), got[f.joints.1].as_str()), ("Right Thigh", "Left Thigh"));
        // A rig that already lines up isn't turned.
        assert_eq!(yaw_align(&pos).0, 0.0);
    }

    #[test]
    fn a_quadruped_gets_front_legs_as_arms() {
        // Body along +Z (head ahead), four legs to the floor: front legs become arm chains.
        let mut parents = vec![-1, 0, 1, 2]; // hips, spine, chest, head (forward and up)
        let mut pos = vec![Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.4), Vec3::new(0.0, 1.0, 0.8), Vec3::new(0.0, 1.3, 1.2)];
        for attach in [0usize, 2] {
            for sx in [1.0f32, -1.0] {
                let z = pos[attach].z;
                let base = pos.len() as i32;
                parents.extend([attach as i32, base, base + 1]);
                pos.extend([Vec3::new(0.2 * sx, 0.9, z), Vec3::new(0.2 * sx, 0.45, z), Vec3::new(0.2 * sx, 0.0, z + 0.05)]);
            }
        }
        let got = parse_labels(&parents, &pos);
        assert_eq!(&got[..4], ["Hips", "Spine", "Spine", "Head"]);
        assert_eq!(&got[4..7], ["Left Thigh", "Left Shin", "Left Foot"]);
        assert_eq!(&got[10..13], ["Left Upper Arm", "Left Forearm", "Left Hand"]);
        assert_eq!(&got[13..16], ["Right Upper Arm", "Right Forearm", "Right Hand"]);
        let raw: Vec<String> = (0..parents.len()).map(|j| format!("bone_{j}")).collect();
        let f = resolve_face(&got, &raw, &pos).unwrap();
        assert_eq!(f.source, "thigh");
    }

    #[test]
    fn four_legs_from_one_joint_pair_across_not_diagonally() {
        // A Go2-like body: every leg hangs from the base; bone_N names can't tell front from back.
        let mut parents = vec![-1];
        let mut pos = vec![Vec3::new(0.0, 0.5, 0.0)];
        for (sx, sz) in [(-1.0f32, 1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, -1.0)] {
            let base = pos.len() as i32;
            parents.extend([0, base, base + 1]);
            pos.extend([Vec3::new(0.1 * sx, 0.5, 0.2 * sz), Vec3::new(0.12 * sx, 0.25, 0.2 * sz), Vec3::new(0.12 * sx, 0.0, 0.2 * sz)]);
        }
        let labels = parse_labels(&parents, &pos);
        let raw: Vec<String> = (0..parents.len()).map(|j| format!("bone_{j}")).collect();
        let f = resolve_face(&labels, &raw, &pos).unwrap();
        let (r, l) = f.joints;
        assert_eq!((labels[r].as_str(), labels[l].as_str()), ("Right Thigh", "Left Thigh"));
        assert!((pos[r].z - pos[l].z).abs() < 1e-6, "a front-right joint pairs with the front-left one, not the back-left");
    }

    #[test]
    fn pairs_by_priority_and_body_axis() {
        let l = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let pos = vec![Vec3::new(-1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(-1.0, 1.0, 0.0), Vec3::new(1.0, 1.0, 0.0)];
        let labels = l(&["Right Hand", "Left Hand", "Right Shoulder", "Left Shoulder"]);
        let raw = l(&["a", "b", "c", "d"]);
        assert_eq!(resolve_face(&labels, &raw, &pos).unwrap().joints, (2, 3));
        // Vertically stacked shoulders define no facing: the hands are taken.
        let stacked = vec![pos[0], pos[1], Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 2.0, 0.0)];
        assert_eq!(resolve_face(&labels, &raw, &stacked).unwrap().joints, (0, 1));
        let snake = l(&["Spine", "Tail 2", "Tail 3", "Head"]);
        let f = resolve_face(&snake, &raw, &pos).unwrap();
        assert_eq!((f.joints, f.body_axis), ((3, 2), true));
        assert_eq!(strip_trailing_num("Thigh 12"), "Thigh");
        assert_eq!(strip_trailing_num("Tail3"), "Tail3");
    }
}
