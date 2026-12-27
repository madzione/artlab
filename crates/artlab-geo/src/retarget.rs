//! Play a move on a character's own skeleton (docs/rig-and-moves.md#playing-human-moves).
//!
//! A clip says how every joint of Kimodo's skeleton turns away from its T-pose. A rig's bone follows the joint
//! [`crate::body_map`] gave it: first the bone's rest direction is swung onto the T-pose (characters stand in an A-pose), then it
//! takes the joint's turn, seen in the character's own directions. The hips travel in proportion to the legs. What comes after
//! works on the posed frames and doesn't care where they came from, so UniMate's moves go through it too: arms out of the body,
//! travel removed, a cycle cut out and closed, feet on the floor.

use anyhow::{Result, ensure};
use glam::{Mat3, Quat, Vec3};

use crate::body_map::map_to_soma;
use crate::clearance::BodyShell;
use crate::motion::{Clip, SOMA77, SOMA77_PARENTS, soma_index};

/// A point of the skin at rest and the bones that carry it.
pub type SkinPoint = (Vec3, Vec<(usize, f32)>);

/// A skeleton at rest: parents come before their children; `heads` are the joints in model space.
#[derive(Debug, Clone)]
pub struct Skeleton {
    pub names: Vec<String>,
    pub parents: Vec<Option<usize>>,
    pub heads: Vec<Vec3>,
}

impl Skeleton {
    pub fn len(&self) -> usize {
        self.parents.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parents.is_empty()
    }

    pub fn children(&self) -> Vec<Vec<usize>> {
        let mut kids = vec![Vec::new(); self.len()];
        for (b, p) in self.parents.iter().enumerate() {
            if let Some(p) = p {
                kids[*p].push(b);
            }
        }
        kids
    }

    pub fn root(&self) -> usize {
        self.parents.iter().position(Option::is_none).unwrap_or(0)
    }

    /// Where each bone ends. glTF only knows joints: a bone reaches to the middle of the joints below it, and a last bone goes
    /// on in its parent's direction for half the parent's length.
    pub fn tails(&self) -> Vec<Vec3> {
        self.children()
            .iter()
            .enumerate()
            .map(|(b, kids)| match (kids.len(), self.parents[b]) {
                (0, Some(p)) => self.heads[b] + (self.heads[b] - self.heads[p]) * 0.5,
                (0, None) => self.heads[b],
                (n, _) => kids.iter().map(|&k| self.heads[k]).sum::<Vec3>() / n as f32,
            })
            .collect()
    }
}

/// One frame on a skeleton: how far every bone is turned from its rest, in model space, and where the root is.
#[derive(Debug, Clone)]
pub struct Pose {
    pub world: Vec<Quat>,
    pub root: Vec3,
}

/// Where a pose puts the joints.
pub fn posed_heads(sk: &Skeleton, pose: &Pose) -> Vec<Vec3> {
    let mut at = vec![pose.root; sk.len()];
    for b in 0..sk.len() {
        if let Some(p) = sk.parents[b] {
            at[b] = at[p] + pose.world[p] * (sk.heads[b] - sk.heads[p]);
        }
    }
    at
}

/// Where a pose puts points of the skin (each carried by its bones in proportion to their weights).
pub fn skin_points(sk: &Skeleton, pose: &Pose, points: &[SkinPoint]) -> Vec<Vec3> {
    let at = posed_heads(sk, pose);
    let carry = |p: Vec3, b: usize| at[b] + pose.world[b] * (p - sk.heads[b]);
    points.iter().map(|(p, inf)| inf.iter().map(|&(b, w)| carry(*p, b) * w).sum()).collect()
}

/// The turn of every bone relative to its parent, which is what a glTF node stores.
pub fn local_rotations(sk: &Skeleton, pose: &Pose) -> Vec<Quat> {
    (0..sk.len()).map(|b| sk.parents[b].map_or(pose.world[b], |p| (pose.world[p].inverse() * pose.world[b]).normalize())).collect()
}

/// For each bone, the turn that takes it from the character's rest into Kimodo's T-pose. Arms and legs swing until they point
/// the way the T-pose's do. A foot only turns about the vertical, so a flat sole stays flat. Hands go with the forearm, and
/// the trunk, the head and everything that merely hangs on keep the way the character was built.
fn into_tpose(sk: &Skeleton, map: &[usize], frame: Mat3, tpose: &[Vec3]) -> Vec<Quat> {
    let up = frame.y_axis;
    let mut out = vec![Quat::IDENTITY; sk.len()];
    for b in 0..sk.len() {
        let parent = sk.parents[b];
        let inherited = parent.map_or(Quat::IDENTITY, |p| out[p]);
        let name = SOMA77[map[b]];
        let part = name.trim_start_matches("Left").trim_start_matches("Right");
        let next = match part {
            "Arm" => "ForeArm",
            "ForeArm" => "Hand",
            "Leg" => "Shin",
            "Shin" => "Foot",
            "Foot" => "ToeBase",
            _ if part.starts_with("Hand") || part.starts_with("Toe") => {
                out[b] = inherited;
                continue;
            }
            // Extras turn with what they hang on; the trunk's own bones aren't turned at all.
            _ => {
                out[b] = if parent.is_some_and(|p| map[p] == map[b]) { inherited } else { Quat::IDENTITY };
                continue;
            }
        };
        let side = &name[..name.len() - part.len()];
        let goal = soma_index(&format!("{side}{next}")).expect("a SOMA joint");
        let end = (b + 1..sk.len()).find(|&k| sk.parents[k] == Some(b) && map[k] == goal);
        let Some(end) = end.filter(|_| parent.is_none_or(|p| map[p] != map[b])) else {
            out[b] = inherited;
            continue;
        };
        let mut have = sk.heads[end] - sk.heads[b];
        let mut want = frame * (tpose[goal] - tpose[map[b]]);
        if part == "Foot" {
            have -= up * have.dot(up);
            want -= up * want.dot(up);
        }
        out[b] = match (have.try_normalize(), want.try_normalize()) {
            (Some(h), Some(w)) => Quat::from_rotation_arc(h, w),
            _ => inherited,
        };
    }
    out
}

/// A character ready to be moved.
pub struct Character {
    pub skeleton: Skeleton,
    /// The SOMA joint each bone follows. Without a human body all follow the hips.
    pub map: Vec<usize>,
    /// The character's left, up and forward.
    pub axes: Mat3,
    /// See [`into_tpose`]; empty without a human body.
    pub align: Vec<Quat>,
    /// Points that stand on the floor: the soles, or samples of the whole skin when no feet are known.
    pub soles: Vec<SkinPoint>,
    /// Points close to the bones of trunk, head and limbs: when a character sits down or falls, these mustn't sink in.
    pub body: Vec<SkinPoint>,
    /// The lowest point at rest, and the height from there.
    pub floor: f32,
    pub height: f32,
    /// Keeps the arms out of the body. None without two whole arms.
    pub shell: Option<BodyShell>,
}

/// The parts of the body that stand on the floor.
fn is_foot(joint: usize) -> bool {
    SOMA77[joint].ends_with("Foot") || SOMA77[joint].contains("Toe")
}

/// The bone that carries most of a point.
fn main_bone(inf: &[(usize, f32)]) -> Option<usize> {
    inf.iter().max_by(|a, b| a.1.total_cmp(&b.1)).map(|i| i.0)
}

impl Character {
    fn measured(sk: &Skeleton, vertices: &[Vec3]) -> Result<(f32, f32)> {
        ensure!(!sk.is_empty(), "the rig has no bones");
        let (lo, hi) = vertices.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| (lo.min(v.y), hi.max(v.y)));
        ensure!(hi > lo, "the rig has no skin");
        Ok((lo, hi - lo))
    }

    /// A human character. `clip` is any Kimodo clip: they all share the T-pose this needs.
    pub fn new(sk: Skeleton, clip: &Clip, vertices: &[Vec3], influences: &[Vec<(usize, f32)>]) -> Result<Self> {
        let (floor, height) = Self::measured(&sk, vertices)?;
        let (map, axes) = map_to_soma(&sk, Vec3::Y)?;
        let align = into_tpose(&sk, &map, axes, &clip.tpose());
        // The soles: under each foot, the lowest point of every small square of floor.
        let cell = height * 0.012;
        let mut lowest = std::collections::BTreeMap::<(bool, i32, i32), usize>::new();
        for (i, (v, inf)) in vertices.iter().zip(influences).enumerate() {
            let Some(b) = main_bone(inf).filter(|&b| is_foot(map[b])) else { continue };
            let key = (SOMA77[map[b]].starts_with("Left"), (v.x / cell).floor() as i32, (v.z / cell).floor() as i32);
            let best = lowest.entry(key).or_insert(i);
            if v.y < vertices[*best].y {
                *best = i;
            }
        }
        let point = |i: usize| (vertices[i], influences[i].clone());
        let soles = lowest.into_values().map(point).collect();
        // The body: for every bone some points no further from it than half of its skin is, so capes and hair stay out.
        let tails = sk.tails();
        let mut around: Vec<Vec<(f32, usize)>> = vec![vec![]; sk.len()];
        for (i, (v, inf)) in vertices.iter().zip(influences).enumerate() {
            if let Some(b) = main_bone(inf).filter(|&b| !is_foot(map[b])) {
                around[b].push((v.distance(crate::clearance::nearest_on(*v, sk.heads[b], tails[b])), i));
            }
        }
        let body = around
            .iter_mut()
            .flat_map(|near| {
                near.sort_by(|a, b| a.0.total_cmp(&b.0));
                let half = near.len().div_ceil(2);
                near[..half].iter().step_by(half.div_ceil(12).max(1)).map(|x| point(x.1)).collect::<Vec<_>>()
            })
            .collect();
        let shell = BodyShell::new(&sk, &map, vertices, influences);
        Ok(Character { skeleton: sk, map, axes, align, soles, body, floor, height, shell })
    }

    /// A character of any shape, for moves made on its own skeleton. No feet are known, so whatever is lowest stands on the floor.
    pub fn any_shape(sk: Skeleton, vertices: &[Vec3], influences: &[Vec<(usize, f32)>]) -> Result<Self> {
        let (floor, height) = Self::measured(&sk, vertices)?;
        let each = vertices.len().div_ceil(3000).max(1);
        let soles = vertices.iter().copied().zip(influences.iter().cloned()).step_by(each).collect();
        let map = vec![0; sk.len()];
        Ok(Character { skeleton: sk, map, axes: Mat3::IDENTITY, align: vec![], soles, body: vec![], floor, height, shell: None })
    }

    /// The joint the body turns about: the last of the bones that follow the hips on the way to the legs.
    fn pelvis(&self) -> usize {
        let leg = soma_index("LeftLeg").expect("a SOMA joint");
        let mut b = self.map.iter().position(|&j| j == leg);
        while let Some(at) = b {
            if self.map[at] == 0 {
                return at;
            }
            b = self.skeleton.parents[at];
        }
        self.skeleton.root()
    }

    /// How far the lowest of the points that may touch the floor is above it.
    fn gap(&self, pose: &Pose) -> f32 {
        let low = |points: &[SkinPoint]| skin_points(&self.skeleton, pose, points).iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
        low(&self.soles).min(low(&self.body)) - self.floor
    }
}

/// How to play a move.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayOptions {
    /// Without its travel: the game moves the character.
    pub in_place: bool,
    /// As a loop: its best cycle is cut out and closed.
    pub loop_cycle: bool,
    /// With `loop_cycle`: nothing is cut, only the end is led back to the start.
    pub keep_whole: bool,
    /// Keep the character on the floor.
    pub ground: bool,
    /// Keep the arms out of the body.
    pub clear_arms: bool,
}

/// Length of a leg of Kimodo's skeleton or a rig, hip to ankle.
fn leg_length(at: impl Fn(&str) -> Option<Vec3>) -> Option<f32> {
    let (hip, knee, ankle) = (at("LeftLeg")?, at("LeftShin")?, at("LeftFoot")?);
    Some(hip.distance(knee) + knee.distance(ankle))
}

/// The clip's frames on the character, as they come.
pub fn pose_frames(ch: &Character, clip: &Clip) -> Vec<Pose> {
    let sk = &ch.skeleton;
    let turn = Quat::from_mat3(&ch.axes);
    let tpose = clip.tpose();
    let ours = leg_length(|n| Some(sk.heads[ch.map.iter().position(|&j| SOMA77[j] == n)?]));
    let theirs = leg_length(|n| Some(tpose[soma_index(n)?]));
    let ratio = ours.zip(theirs).filter(|(_, b)| *b > 1e-6).map_or(1.0, |(a, b)| a / b);
    let (pelvis, root) = (ch.pelvis(), sk.root());
    // Standing height of Kimodo's hips, whose moves have the floor at zero.
    let stands = tpose[0].y - tpose.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
    let start = clip.hips.first().copied().unwrap_or_default();
    clip.rotations
        .iter()
        .zip(&clip.hips)
        .map(|(joints, hips)| {
            let world: Vec<Quat> = (0..sk.len())
                .map(|b| (turn * joints[ch.map[b]] * turn.inverse() * ch.align.get(b).copied().unwrap_or(Quat::IDENTITY)).normalize())
                .collect();
            let went = Vec3::new(hips.x - start.x, hips.y - stands, hips.z - start.z) * ratio;
            // The root may sit away from the pelvis (at the feet, say): it goes where it carries the pelvis to its place.
            let root_at = sk.heads[pelvis] + ch.axes * went - world[root] * (sk.heads[pelvis] - sk.heads[root]);
            Pose { world, root: root_at }
        })
        .collect()
}

/// The largest value within `r` frames, then averaged over as many: a curve that is nowhere below the one it is made from and
/// has no corners. A loop's ends know each other.
fn cover(v: &[f32], r: usize, looped: bool) -> Vec<f32> {
    let n = v.len() as isize;
    let at = |i: isize| if looped { i.rem_euclid(n) } else { i.clamp(0, n - 1) } as usize;
    let r = r as isize;
    let high: Vec<f32> = (0..n).map(|t| (-r..=r).map(|d| v[at(t + d)]).fold(f32::NEG_INFINITY, f32::max)).collect();
    (0..n).map(|t| (-r..=r).map(|d| high[at(t + d)]).sum::<f32>() / (2 * r + 1) as f32).collect()
}

/// Frames a lift out of the floor takes to come and go.
const LIFT_FRAMES: usize = 3;

/// Raise the frames that sink into the floor, gently.
fn raise(ch: &Character, frames: &mut [Pose], looped: bool) {
    let sunk: Vec<f32> = frames.iter().map(|f| (-ch.gap(f)).max(0.0)).collect();
    if sunk.iter().any(|&s| s > 0.0) {
        for (f, up) in frames.iter_mut().zip(cover(&sunk, LIFT_FRAMES, looped)) {
            f.root.y += up;
        }
    }
}

/// Put a move on the floor: all of it down when it never touches it, then the frames that sink in up. Jumps stay in the air.
fn ground(ch: &Character, frames: &mut [Pose]) {
    let nearest = frames.iter().map(|f| ch.gap(f)).fold(f32::INFINITY, f32::min);
    if nearest.is_finite() && nearest > 0.0 {
        frames.iter_mut().for_each(|f| f.root.y -= nearest);
    }
    raise(ch, frames, false);
}

/// Frames to each side over which travel is told from sway.
const TRAVEL_FRAMES: isize = 12;

/// Take the travel out and leave the sway: what is left is how the hips move about their own smoothed path.
fn stay_in_place(frames: &mut [Pose], home: Vec3) {
    let n = frames.len() as isize;
    let path: Vec<Vec3> = frames.iter().map(|f| Vec3::new(f.root.x, 0.0, f.root.z)).collect();
    // Beyond its ends the path goes on as it came, mirrored through the end point, so a steady walk leaves nothing over.
    let at = |i: isize| -> Vec3 {
        let end = if i < 0 { 0 } else { n - 1 };
        if (0..n).contains(&i) { path[i as usize] } else { path[end as usize] * 2.0 - path[(2 * end - i).clamp(0, n - 1) as usize] }
    };
    for (t, f) in frames.iter_mut().enumerate() {
        let mean = (-TRAVEL_FRAMES..=TRAVEL_FRAMES).map(|d| at(t as isize + d)).sum::<Vec3>() / (2 * TRAVEL_FRAMES + 1) as f32;
        let sway = path[t] - mean;
        f.root.x = home.x + sway.x;
        f.root.z = home.z + sway.z;
    }
}

/// Which frames are under way, for moves that travel: walks start and stop, and a cycle must not hold either.
fn under_way(frames: &[Pose], height: f32) -> Vec<bool> {
    let flat: Vec<Vec3> = frames.iter().map(|f| Vec3::new(f.root.x, 0.0, f.root.z)).collect();
    let (Some(first), Some(last)) = (flat.first(), flat.last()) else { return vec![] };
    if first.distance(*last) < 0.4 * height {
        return vec![true; frames.len()];
    }
    let n = flat.len();
    let speed: Vec<f32> = (0..n)
        .map(|t| {
            let (a, b) = (t.saturating_sub(4), (t + 4).min(n - 1));
            flat[a].distance(flat[b]) / (b - a).max(1) as f32
        })
        .collect();
    let mut sorted = speed.clone();
    sorted.sort_by(f32::total_cmp);
    let usual = sorted[n * 3 / 4];
    speed.iter().map(|&s| s > 0.7 * usual).collect()
}

/// The cycle that closes best: its first frame and the one that looks the same again, by where the joints are and how they are
/// moving. The second is left out when the loop plays.
fn find_cycle(ch: &Character, frames: &[Pose], usable: &[bool]) -> (usize, usize) {
    let n = frames.len();
    let shortest = (n / 4).max(10);
    if n <= shortest + 2 {
        return (0, n.saturating_sub(1));
    }
    let sk = &ch.skeleton;
    let joints: Vec<Vec<Vec3>> = frames
        .iter()
        .map(|f| {
            let away = Vec3::new(f.root.x, 0.0, f.root.z);
            posed_heads(sk, f).into_iter().map(|p| p - away).collect()
        })
        .collect();
    let speed = |t: usize, j: usize| joints[(t + 1).min(n - 1)][j] - joints[t.max(1) - 1][j];
    let unlike = |a: usize, b: usize| -> f32 {
        (0..sk.len()).map(|j| joints[a][j].distance_squared(joints[b][j]) + 4.0 * speed(a, j).distance_squared(speed(b, j))).sum()
    };
    let mut best = (0, n - 1, f32::INFINITY);
    for a in (1..n - 1).filter(|&a| usable[a]) {
        for b in (a + shortest..n - 1).filter(|&b| usable[b]) {
            // Of two that close alike the longer has more life in it.
            let score = unlike(a, b) * (1.25 - 0.25 * (b - a) as f32 / n as f32);
            if score < best.2 {
                best = (a, b, score);
            }
        }
    }
    (best.0, best.1)
}

/// Close a loop. The last frame should look like the first; what it is off by is worked off over the `over` frames before it,
/// so the move keeps its own motion up to the seam. The last frame is then the first again and is dropped.
fn close_loop(frames: &mut Vec<Pose>, over: usize) {
    let Some(end) = frames.pop() else { return };
    let Some(first) = frames.first().cloned() else {
        frames.push(end);
        return;
    };
    let off: Vec<Quat> = first.world.iter().zip(&end.world).map(|(a, b)| shortest(*a * b.inverse())).collect();
    let shift = first.root - end.root;
    let n = frames.len();
    let over = over.min(n - 1).max(1);
    for k in 1..over {
        let share = ease(1.0 - k as f32 / over as f32);
        let f = &mut frames[n - k];
        for (q, d) in f.world.iter_mut().zip(&off) {
            *q = (Quat::IDENTITY.slerp(*d, share) * *q).normalize();
        }
        f.root += shift * share;
    }
}

fn shortest(q: Quat) -> Quat {
    if q.w < 0.0 { -q } else { q }
}

/// From 0 to 1 with a soft start and end.
fn ease(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    0.5 - 0.5 * (std::f32::consts::PI * t).cos()
}

/// Play a clip on a character.
pub fn play(ch: &Character, clip: &Clip, opts: PlayOptions) -> Vec<Pose> {
    play_measured(ch, clip, opts).0
}

/// [`play`], and the furthest an arm was swung out of the body, in degrees.
pub fn play_measured(ch: &Character, clip: &Clip, opts: PlayOptions) -> (Vec<Pose>, f32) {
    play_poses(ch, pose_frames(ch, clip), opts)
}

/// The same for frames that are on the rig already.
pub fn play_poses(ch: &Character, mut frames: Vec<Pose>, opts: PlayOptions) -> (Vec<Pose>, f32) {
    if frames.is_empty() {
        return (frames, 0.0);
    }
    let swung = match &ch.shell {
        Some(shell) if opts.clear_arms => shell.clear(&ch.skeleton, &mut frames),
        _ => 0.0,
    };
    let usable = under_way(&frames, ch.height);
    if opts.in_place {
        stay_in_place(&mut frames, ch.skeleton.heads[ch.skeleton.root()]);
    }
    let looped = opts.loop_cycle && frames.len() > 3;
    if looped && !opts.keep_whole {
        let (a, b) = find_cycle(ch, &frames, &usable);
        frames.truncate(b + 1);
        frames.drain(..a);
    }
    if opts.ground {
        ground(ch, &mut frames);
    }
    if looped {
        // A cut cycle nearly closes by itself; a whole move may end in another pose and needs longer to come back.
        let over = if opts.keep_whole { (frames.len() / 3).clamp(6, 24) } else { (frames.len() / 3).clamp(4, 10) };
        close_loop(&mut frames, over);
        if opts.ground {
            raise(ch, &mut frames, true);
        }
    }
    (frames, swung)
}

/// How a played move behaves on a rig (docs/rig-and-moves.md#which-one-for-humans). Rigs are in metres.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Measures {
    /// How fast a foot slides while it is on the floor, cm/s. None when no foot is known or none ever touches it.
    pub slide: Option<f32>,
    /// How much of the time a foot is on the floor (0..1).
    pub contact: Option<f32>,
    /// How deep the lowest sole is in the floor, cm, on average.
    pub below: Option<f32>,
    /// How much the joints shake: the mean size of their jerk, m/s³.
    pub jitter: f32,
    /// For a loop: the step from the last frame to the first, in ordinary steps. 1 can't be seen.
    pub seam: Option<f32>,
}

/// A sole closer to the floor than this is on it, in metres.
const TOUCHING: f32 = 0.02;

/// Measure `frames`. Sliding only means something for frames that still travel; `looped` asks for the seam.
pub fn measure(ch: &Character, frames: &[Pose], fps: f32, looped: bool) -> Measures {
    let sk = &ch.skeleton;
    let joints: Vec<Vec<Vec3>> = frames.iter().map(|f| posed_heads(sk, f)).collect();
    let step = |a: &[Vec3], b: &[Vec3]| a.iter().zip(b).map(|(p, q)| p.distance(*q)).sum::<f32>() / a.len().max(1) as f32;
    let mean = |v: &[f32]| (!v.is_empty()).then(|| v.iter().sum::<f32>() / v.len() as f32);
    let jerks: Vec<f32> = joints
        .windows(4)
        .map(|w| (0..sk.len()).map(|j| (w[3][j] - w[0][j] + (w[1][j] - w[2][j]) * 3.0).length()).sum::<f32>() / sk.len().max(1) as f32)
        .collect();
    let mut out = Measures { jitter: mean(&jerks).unwrap_or(0.0) * fps.powi(3), ..Default::default() };
    if looped && frames.len() > 2 {
        let mut steps: Vec<f32> = joints.windows(2).map(|w| step(&w[0], &w[1])).collect();
        steps.sort_by(f32::total_cmp);
        out.seam = Some(step(&joints[joints.len() - 1], &joints[0]) / steps[steps.len() / 2].max(1e-6));
    }
    // Each foot on its own.
    let of_side = |side: &str| -> Vec<SkinPoint> {
        let mine = |b: usize| is_foot(ch.map[b]) && SOMA77[ch.map[b]].starts_with(side);
        ch.soles.iter().filter(|(_, inf)| main_bone(inf).is_some_and(mine)).cloned().collect()
    };
    let (mut touching, mut feet, mut slides) = (0usize, 0usize, Vec::new());
    let mut lowest = vec![f32::INFINITY; frames.len()];
    for soles in [of_side("Left"), of_side("Right")].into_iter().filter(|s| !s.is_empty()) {
        let at: Vec<Vec<Vec3>> = frames.iter().map(|f| skin_points(sk, f, &soles)).collect();
        let low: Vec<usize> = at.iter().map(|p| (0..p.len()).min_by(|&a, &b| p[a].y.total_cmp(&p[b].y)).unwrap()).collect();
        let over = |t: usize| at[t][low[t]].y - ch.floor;
        for t in 0..frames.len() {
            lowest[t] = lowest[t].min(over(t));
            feet += 1;
            touching += (over(t) < TOUCHING) as usize;
            if t + 1 < frames.len() && over(t) < TOUCHING && over(t + 1) < TOUCHING {
                let went = at[t + 1][low[t]] - at[t][low[t]];
                slides.push(went.x.hypot(went.z) * fps * 100.0);
            }
        }
    }
    if feet > 0 {
        out.slide = mean(&slides);
        out.contact = Some(touching as f32 / feet as f32);
        out.below = mean(&lowest.iter().map(|l| (-l).max(0.0) * 100.0).collect::<Vec<_>>());
    }
    out
}

/// Whether two joints of Kimodo's skeleton hang together (for drawing it).
pub fn soma_parent(joint: usize) -> Option<usize> {
    usize::try_from(SOMA77_PARENTS[joint]).ok()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A small person in an A-pose who faces +z, one bone after the other: hips, spine, spine, chest, neck, head; shoulder,
    /// arm, forearm, hand on the left (+x), then on the right; thigh, shin, foot, toes on the left, then on the right.
    pub fn humanoid() -> Skeleton {
        let trunk = [("hips", 1.0), ("s1", 1.1), ("s2", 1.2), ("chest", 1.35), ("neck", 1.5), ("head", 1.6)];
        let mut sk = Skeleton { names: vec![], parents: vec![], heads: vec![] };
        let mut add = |name: &str, parent: Option<usize>, at: Vec3| {
            sk.names.push(name.into());
            sk.parents.push(parent);
            sk.heads.push(at);
            sk.names.len() - 1
        };
        for (i, (name, y)) in trunk.into_iter().enumerate() {
            add(name, i.checked_sub(1), Vec3::Y * y);
        }
        let limbs = [
            (3, [("shoulder", [0.05, 1.45, 0.0]), ("arm", [0.18, 1.45, 0.0]), ("fore", [0.36, 1.27, 0.0]), ("hand", [0.52, 1.11, 0.0])]),
            (0, [("leg", [0.1, 0.95, 0.0]), ("shin", [0.1, 0.5, 0.02]), ("foot", [0.1, 0.08, 0.0]), ("toe", [0.1, 0.02, 0.12])]),
        ];
        for (from, bones) in limbs {
            for side in [1.0, -1.0] {
                let mut parent = from;
                for (name, at) in bones {
                    parent = add(name, Some(parent), Vec3::new(at[0] * side, at[1], at[2]));
                }
            }
        }
        sk
    }

    fn at_rest(sk: &Skeleton) -> Pose {
        Pose { world: vec![Quat::IDENTITY; sk.len()], root: sk.heads[sk.root()] }
    }

    /// The same person with one sole point under each foot.
    fn standing() -> Character {
        let sk = humanoid();
        let (map, axes) = map_to_soma(&sk, Vec3::Y).unwrap();
        let soles = [16, 20].map(|b| (Vec3::new(sk.heads[b].x, 0.0, 0.05), vec![(b, 1.0)])).to_vec();
        Character { skeleton: sk, map, axes, align: vec![], soles, body: vec![], floor: 0.0, height: 1.7, shell: None }
    }

    #[test]
    fn an_a_pose_is_swung_into_the_t_pose() {
        let idle = Clip::from_npz(include_bytes!("../../../assets/motions/idle.npz")).unwrap();
        let sk = humanoid();
        let (map, axes) = map_to_soma(&sk, Vec3::Y).unwrap();
        let tpose = idle.tpose();
        let align = into_tpose(&sk, &map, axes, &tpose);
        for (b, end) in [(7, 8), (8, 9), (11, 12), (14, 15), (18, 19)] {
            let now = align[b] * (sk.heads[end] - sk.heads[b]).normalize();
            let want = (tpose[map[end]] - tpose[map[b]]).normalize();
            assert!(now.dot(want) > 0.9999, "bone {b}: {now} vs {want}");
        }
        assert_eq!(align[9], align[8], "the hand goes with the forearm");
        assert_eq!(align[3], Quat::IDENTITY, "the chest stays as built");
        // A foot may turn sideways but never tips.
        assert!((align[16] * Vec3::Y).dot(Vec3::Y) > 0.9999);
    }

    #[test]
    fn local_turns_add_up_to_the_pose() {
        let sk = humanoid();
        let pose = Pose {
            world: (0..sk.len()).map(|b| Quat::from_euler(glam::EulerRot::XYZ, 0.1 * b as f32, 0.3, -0.05 * b as f32)).collect(),
            root: Vec3::Y,
        };
        let local = local_rotations(&sk, &pose);
        let mut world: Vec<Quat> = vec![];
        for b in 0..sk.len() {
            world.push(sk.parents[b].map_or(local[b], |p| world[p] * local[b]));
            assert!(world[b].angle_between(pose.world[b]) < 1e-3);
        }
    }

    #[test]
    fn a_person_on_a_root_at_the_floor_moves_about_the_pelvis() {
        // The same body hung on an extra bone between the feet.
        let mut sk = humanoid();
        sk.names.insert(0, "root".into());
        sk.heads.insert(0, Vec3::ZERO);
        sk.parents = std::iter::once(None).chain(sk.parents.iter().map(|p| Some(p.map_or(0, |p| p + 1)))).collect();
        let idle = Clip::from_npz(include_bytes!("../../../assets/motions/idle.npz")).unwrap();
        let skin: Vec<Vec3> = sk.heads.clone();
        let inf: Vec<Vec<(usize, f32)>> = (0..sk.len()).map(|b| vec![(b, 1.0)]).collect();
        let ch = Character::new(sk, &idle, &skin, &inf).unwrap();
        assert_eq!(ch.pelvis(), 1);
        let mut clip = idle.clone();
        clip.rotations.iter_mut().for_each(|f| f[0] = Quat::from_rotation_x(1.0));
        let pose = &pose_frames(&ch, &clip)[0];
        let pelvis = posed_heads(&ch.skeleton, pose)[1];
        assert!(pelvis.x.abs() < 1e-3 && pelvis.z.abs() < 1e-3, "bending over doesn't move the pelvis: {pelvis}");
    }

    #[test]
    fn feet_stay_on_the_floor_and_jumps_leave_it() {
        let ch = standing();
        let rest = at_rest(&ch.skeleton);
        let height = |y: f32| Pose { root: rest.root + Vec3::Y * y, ..rest.clone() };
        // Floating all through: set down. A jump in between stays as high as it was.
        let mut jump: Vec<Pose> = (0..30).map(|t| height(0.05 + if (10..20).contains(&t) { 0.4 } else { 0.0 })).collect();
        ground(&ch, &mut jump);
        assert!(ch.gap(&jump[0]).abs() < 1e-5 && (ch.gap(&jump[15]) - 0.4).abs() < 1e-5);
        // One frame deep in the floor: no frame is left below it, and the ones around come up with it.
        let mut dip: Vec<Pose> = (0..30).map(|t| height(if t == 15 { -0.1 } else { 0.0 })).collect();
        ground(&ch, &mut dip);
        assert!(dip.iter().all(|f| ch.gap(f) > -1e-5));
        assert!(ch.gap(&dip[14]) > 0.05 && ch.gap(&dip[2]).abs() < 1e-5);
    }

    #[test]
    fn a_walk_in_place_keeps_its_sway_only() {
        let ch = standing();
        let rest = at_rest(&ch.skeleton);
        let sway = |t: usize| 0.03 * (t as f32 * std::f32::consts::TAU / 25.0).sin();
        let mut walk: Vec<Pose> =
            (0..100).map(|t| Pose { root: rest.root + Vec3::new(sway(t), 0.0, 0.05 * t as f32), ..rest.clone() }).collect();
        stay_in_place(&mut walk, rest.root);
        for (t, f) in walk.iter().enumerate().skip(20).take(60) {
            assert!(f.root.z.abs() < 1e-4 && (f.root.x - sway(t)).abs() < 2e-3, "{t}: {}", f.root);
        }
    }

    #[test]
    fn the_cycle_of_a_repeating_move_is_found_and_closes() {
        let ch = standing();
        let rest = at_rest(&ch.skeleton);
        // Legs swinging with a period of 24 frames, not quite the same each time.
        let frames: Vec<Pose> = (0..100)
            .map(|t| {
                let mut f = rest.clone();
                let a = (t as f32 * std::f32::consts::TAU / 24.0).sin() * (0.5 + 0.0005 * t as f32);
                (14..18).for_each(|b| f.world[b] = Quat::from_rotation_x(a));
                (18..22).for_each(|b| f.world[b] = Quat::from_rotation_x(-a));
                f
            })
            .collect();
        let (a, b) = find_cycle(&ch, &frames, &[true; 100]);
        assert_eq!((b - a) % 24, 0, "{a}..{b}");
        let opts = PlayOptions { in_place: true, loop_cycle: true, keep_whole: false, ground: true, clear_arms: true };
        let (played, _) = play_poses(&ch, frames.clone(), opts);
        assert_eq!(played.len() % 24, 0);
        let seam = measure(&ch, &played, 30.0, true).seam.unwrap();
        assert!(seam < 1.8, "{seam}");
        // Kept whole, every frame but the closing one stays.
        assert_eq!(play_poses(&ch, frames, PlayOptions { keep_whole: true, ..opts }).0.len(), 99);
    }

    #[test]
    fn an_end_that_is_off_is_led_back_to_the_start() {
        let mut frames: Vec<Pose> = (0..41)
            .map(|t| Pose { world: vec![Quat::from_rotation_x(0.01 * t as f32)], root: Vec3::Y * (1.0 + 0.002 * t as f32) })
            .collect();
        close_loop(&mut frames, 20);
        assert_eq!(frames.len(), 40);
        assert!(frames[39].world[0].angle_between(frames[0].world[0]) < 0.02 && (frames[39].root.y - 1.0).abs() < 0.002);
        assert!((frames[10].root.y - 1.02).abs() < 1e-6, "what is far from the seam is left alone");
    }

    #[test]
    fn sliding_shaking_and_seams_are_measured() {
        let ch = standing();
        let rest = at_rest(&ch.skeleton);
        let glide =
            |v: f32| -> Vec<Pose> { (0..30).map(|t| Pose { root: rest.root + Vec3::X * v * t as f32 / 30.0, ..rest.clone() }).collect() };
        let still = measure(&ch, &glide(0.0), 30.0, false);
        assert_eq!((still.slide, still.contact, still.seam), (Some(0.0), Some(1.0), None));
        assert!(still.below.unwrap() < 1e-3 && still.jitter < 1e-3);
        // Half a metre a second is 50 cm/s; back to the start it is 29 steps at once.
        let moving = measure(&ch, &glide(0.5), 30.0, true);
        assert!((moving.slide.unwrap() - 50.0).abs() < 0.5 && (moving.seam.unwrap() - 29.0).abs() < 0.5, "{moving:?}");
        let mut shaking = glide(0.0);
        shaking.iter_mut().step_by(2).for_each(|f| f.root.x += 0.02);
        assert!(measure(&ch, &shaking, 30.0, false).jitter > 100.0);
    }
}
