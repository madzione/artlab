//! UniMate's skeleton condition (docs/rig-and-moves.md#any-shape): the topology half, ported from upstream's
//! `data_process/utils/topology.py` and `skeleton.py::bfs_reorder_joints` so the arrays equal those in upstream's
//! `cond.npy` for the same tree. All functions take the parent of each joint (`-1` for the root).
//!
//! - [`bfs_order`]: the canonical joint order (breadth first from the root, children by subtree size, largest first,
//!   then by bone length, shortest first);
//! - [`joint_depths`], [`edge_relations`] (`self 0, parent 1, child 2, sibling 3, none 4, end effector 5`, the leaf's
//!   diagonal), [`graph_distances`] (hops, clamped at `max_path_len`), [`edge_index`], [`kinematic_chains`];
//! - [`spectral_features`]: the first `k` non-trivial eigenvectors of the symmetric normalised Laplacian
//!   `I − D^−½ A D^−½`, each scaled to unit length, zero-padded to `k` columns. Eigenvectors have no fixed sign (the
//!   model's SignNet doesn't care); a column is only defined up to its sign, and within an eigenvalue shared by
//!   several columns only up to a rotation (see [`EigenNote`]).

pub mod body;
pub mod labels;

use anyhow::{Result, bail, ensure};
use glam::{Quat, Vec3};

/// A skeleton's rest pose in UniMate's canonical frame (upstream's `canonicalize_anim` on the T-pose): joints in
/// [`bfs_order`], turned about Y so the facing pair's forward (`Y × (right − left)`) points along +Z, the root moved
/// to X = Z = 0, scaled so the bone-length-weighted leaf-to-leaf diameter is 2, and the lowest joint put on Y = 0.
#[derive(Debug, Clone, PartialEq)]
pub struct Canonical {
    /// `order[new] = old` joint index.
    pub order: Vec<usize>,
    /// Parents in the new order (`-1` for the root).
    pub parents: Vec<i32>,
    /// Rest positions in the canonical frame, new order (upstream's `tpos_first_frame`).
    pub positions: Vec<Vec3>,
    /// The facing pair (right, left) in the new order, when there is one.
    pub face: Option<(usize, usize)>,
    /// What was applied, in this order: `p' = (rotation · p − (x, 0, z)) · scale − (0, ground, 0)`.
    pub rotation: Quat,
    pub root_xz: [f32; 2],
    pub scale: f32,
    pub ground: f32,
}

impl Canonical {
    /// A point of the original frame (a mesh vertex) in the canonical one.
    pub fn apply(&self, p: Vec3) -> Vec3 {
        let r = self.rotation * p - Vec3::new(self.root_xz[0], 0.0, self.root_xz[1]);
        r * self.scale - Vec3::Y * self.ground
    }
}

/// Upstream's `MIN_SKELETON_DIAMETER`-style guard: a skeleton this small can't be scaled.
const MIN_DIAMETER: f32 = 1e-8;

/// The canonical rest pose of a Y-up skeleton (`heads` are global rest positions, `parents` by index). `face` is
/// the facing pair (right, left) by the same indices; `body_axis` means the pair runs along the body (head, tail),
/// as for snakes, and is turned −90° about Y first. Without a pair the facing is left as it is.
pub fn canonical_rest(heads: &[Vec3], parents: &[Option<usize>], face: Option<(usize, usize)>, body_axis: bool) -> Result<Canonical> {
    let n = heads.len();
    ensure!(n >= 2 && parents.len() == n, "a skeleton needs at least two joints");
    ensure!(parents.iter().filter(|p| p.is_none()).count() == 1, "the skeleton must have exactly one root");
    let raw: Vec<i32> = parents.iter().map(|p| p.map_or(-1, |p| p as i32)).collect();
    let bone = |j: usize| parents[j].map_or(heads[j].length(), |p| (heads[j] - heads[p]).length());
    let lens: Vec<f32> = (0..n).map(bone).collect();
    let (order, new_parents) = bfs_order(&raw, Some(&lens));
    let mut new_of = vec![0usize; n];
    for (k, &o) in order.iter().enumerate() {
        new_of[o] = k;
    }
    let mut pos: Vec<Vec3> = order.iter().map(|&o| heads[o]).collect();
    let face = face.map(|(r, l)| (new_of[r], new_of[l]));

    // Facing: the turn about Y that takes forward = Y × across onto +Z.
    let mut rotation = Quat::IDENTITY;
    if let Some((r, l)) = face {
        let across = (pos[r] - pos[l]).normalize_or_zero();
        let mut forward = Vec3::Y.cross(across);
        if forward.length() <= 1e-6 {
            bail!("the facing pair has no horizontal separation; the facing direction is undefined");
        }
        forward = forward.normalize();
        if body_axis {
            forward = Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2) * forward;
        }
        rotation = if forward.dot(Vec3::Z) < -1.0 + 1e-9 {
            Quat::from_rotation_y(std::f32::consts::PI)
        } else {
            Quat::from_rotation_arc(forward, Vec3::Z)
        };
        for p in pos.iter_mut() {
            *p = rotation * *p;
        }
    }
    // The root at X = Z = 0.
    let root_xz = [pos[0].x, pos[0].z];
    for p in pos.iter_mut() {
        p.x -= root_xz[0];
        p.z -= root_xz[1];
    }
    // Diameter 2 (bone lengths don't change under the turn and the shift).
    let lens_new: Vec<f32> = order.iter().map(|&o| lens[o]).collect();
    let diameter = tree_diameter(&new_parents, &lens_new);
    ensure!(diameter.is_finite() && diameter > MIN_DIAMETER, "degenerate skeleton: leaf-to-leaf diameter {diameter:.3e}");
    let scale = 2.0 / diameter;
    for p in pos.iter_mut() {
        *p *= scale;
    }
    // On the ground.
    let ground = pos.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
    for p in pos.iter_mut() {
        p.y -= ground;
    }
    Ok(Canonical { order, parents: new_parents, positions: pos, face, rotation, root_xz, scale, ground })
}

/// Bone-length-weighted leaf-to-leaf diameter: the farthest joint from joint 0, then the farthest from that one
/// (upstream's two-pass `get_skeleton_diameter`; the root's own offset doesn't count).
pub fn tree_diameter(parents: &[i32], bone_lengths: &[f32]) -> f32 {
    let n = parents.len();
    let mut adj = vec![vec![]; n];
    for (i, &p) in parents.iter().enumerate() {
        if p >= 0 {
            adj[p as usize].push((i, bone_lengths[i]));
            adj[i].push((p as usize, bone_lengths[i]));
        }
    }
    let farthest = |start: usize| {
        let mut dist = vec![f32::NAN; n];
        dist[start] = 0.0;
        let mut queue = vec![start];
        let (mut best, mut far) = (start, 0.0f32);
        let mut k = 0;
        while k < queue.len() {
            let u = queue[k];
            k += 1;
            for &(v, w) in &adj[u] {
                if !dist[v].is_nan() {
                    continue;
                }
                dist[v] = dist[u] + w;
                queue.push(v);
                if dist[v] > far {
                    far = dist[v];
                    best = v;
                }
            }
        }
        (best, far)
    };
    let (u, _) = farthest(0);
    farthest(u).1
}

/// The skin's skeleton of any GLB (joints may have rest rotations, unlike skin-tokens'): names, parents among the skin's
/// joints, and global rest positions.
pub fn skin_skeleton(glb: &crate::glb::Glb) -> Result<crate::retarget::Skeleton> {
    use anyhow::{Context, ensure};
    let skin = glb.json["skins"].get(0).context("the GLB has no skin")?;
    let joints: Vec<usize> =
        skin["joints"].as_array().context("skin without joints")?.iter().filter_map(|j| j.as_u64()).map(|j| j as usize).collect();
    let nodes = glb.json["nodes"].as_array().context("no nodes")?;
    for &j in &joints {
        ensure!(j < nodes.len(), "skin joint node {j} out of range ({} nodes)", nodes.len());
    }
    let mut parent_node = vec![None; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        for c in n.get("children").and_then(|c| c.as_array()).into_iter().flatten() {
            if let Some(c) = c.as_u64().map(|v| v as usize) {
                ensure!(c < nodes.len(), "node child {c} out of range ({} nodes)", nodes.len());
                parent_node[c] = Some(i);
            }
        }
    }
    let global = |mut i: usize| -> Result<glam::Mat4> {
        let mut m = crate::rig::node_matrix(&nodes[i]);
        let mut steps = 0usize;
        while let Some(p) = parent_node[i] {
            steps += 1;
            ensure!(steps <= nodes.len(), "cyclic node hierarchy in GLB");
            m = crate::rig::node_matrix(&nodes[p]) * m;
            i = p;
        }
        Ok(m)
    };
    let mut parents = Vec::with_capacity(joints.len());
    for &j in &joints {
        let mut p = parent_node[j];
        let mut steps = 0usize;
        let mut found = None;
        while let Some(n) = p {
            steps += 1;
            ensure!(steps <= nodes.len(), "cyclic node hierarchy in GLB");
            if let Some(k) = joints.iter().position(|&x| x == n) {
                found = Some(k);
                break;
            }
            p = parent_node[n];
        }
        parents.push(found);
    }
    let mut heads = Vec::with_capacity(joints.len());
    for &j in &joints {
        heads.push(global(j)?.w_axis.truncate());
    }
    Ok(crate::retarget::Skeleton {
        names: joints.iter().map(|&j| nodes[j]["name"].as_str().unwrap_or("bone").to_string()).collect(),
        parents,
        heads,
    })
}

// ------------------------------------------------------------------------------------------------ labels

/// A humanoid joint's UniMate label from its Unity Humanoid name (`bone_names`, docs/rig-and-moves.md), in the words the Mixamo
/// part of the training data uses (upstream's `MIXAMO_MAP`): `LeftUpperLeg` → `Left Thigh`, `Chest` → `Spine`,
/// `RightIndexProximal` → `Right Index Finger`. `None` for a name that isn't a Unity body bone.
pub fn humanoid_label(unity: &str) -> Option<String> {
    let plain = match unity {
        "Hips" => Some("Hips"),
        "Spine" | "Chest" | "UpperChest" => Some("Spine"),
        "Neck" => Some("Neck"),
        "Head" => Some("Head"),
        _ => None,
    };
    if let Some(p) = plain {
        return Some(p.into());
    }
    let (side, rest) = unity.strip_prefix("Left").map(|r| ("Left", r)).or_else(|| unity.strip_prefix("Right").map(|r| ("Right", r)))?;
    let part = match rest {
        "Shoulder" => "Shoulder",
        "UpperArm" => "Upper Arm",
        "LowerArm" => "Forearm",
        "Hand" => "Hand",
        "UpperLeg" => "Thigh",
        "LowerLeg" => "Shin",
        "Foot" => "Foot",
        "Toes" => "Toe",
        "Eye" => "Eye",
        _ => {
            let finger = ["Thumb", "Index", "Middle", "Ring", "Little"].into_iter().find(|f| rest.starts_with(f))?;
            let phalanx = &rest[finger.len()..];
            if !["Proximal", "Intermediate", "Distal", "Metacarpal"].contains(&phalanx) {
                return None;
            }
            return Some(format!("{side} {} Finger", if finger == "Little" { "Pinky" } else { finger }));
        }
    };
    Some(format!("{side} {part}"))
}

/// The label for a joint nothing names (upstream's sentinel for rig noise with no recognisable anatomy). On a rig
/// that is mostly unnamed, [`labels::fill_unnamed`] replaces it with geometric labels.
pub const UNKNOWN_LABEL: &str = "Bone";

/// The labels and the facing pair of one of artlab's rigs.
#[derive(Debug, Clone, PartialEq)]
pub struct Annotation {
    /// One per joint, in the skeleton's order: the person's own labels over the rules' ones.
    pub labels: Vec<String>,
    /// The rules' labels (Unity names or the body type's), before the person's own.
    pub suggested: Vec<String>,
    pub face: Option<labels::FacePair>,
    /// Where the labels came from: `unity` (the Rig step's Unity Humanoid names) or `geometry` (skin-tokens'
    /// `bone_N`, labelled from the rest pose); `+ own` when the person named some joints.
    pub source: &'static str,
    /// The body type the geometric labels were made for (Auto for Unity-named rigs).
    pub body: body::BodyType,
}

/// The person's own joint labels (joint name → label; docs/rig-and-moves.md#any-shape), kept with the rig.
pub type OwnLabels = std::collections::BTreeMap<String, String>;

/// Label a rig the way upstream's offline rules would (`--annotate rule`): Unity names → Mixamo's labels, numbered
/// placeholders → geometric labels when they are most of the rig, then the facing pair (thighs first; for a rig
/// whose pair has no horizontal separation there is none, and the facing is left as it is). `body` picks the rules
/// for the geometric labels ([`body::body_labels`]); Unity-named rigs ignore it. `own` replaces the label of each
/// joint it names (upstream's review step) before the facing pair is picked; empty labels are ignored.
pub fn annotate(names: &[String], parents: &[Option<usize>], heads: &[Vec3], body: body::BodyType, own: &OwnLabels) -> Annotation {
    let p: Vec<i32> = parents.iter().map(|x| x.map_or(-1, |x| x as i32)).collect();
    let named: Vec<String> = names.iter().map(|n| humanoid_label(n).unwrap_or_else(|| UNKNOWN_LABEL.into())).collect();
    let unity = named.iter().filter(|l| *l != UNKNOWN_LABEL).count() * 2 > names.len();
    let body = if unity { body::BodyType::Auto } else { body };
    let suggested = labels::fill_unnamed_with(&named, || body::body_labels(&p, heads, body));
    let mut mine = false;
    let labels: Vec<String> = names
        .iter()
        .zip(&suggested)
        .map(|(n, s)| match own.get(n).map(|l| l.trim()).filter(|l| !l.is_empty()) {
            Some(l) => {
                mine |= l != s;
                l.to_string()
            }
            None => s.clone(),
        })
        .collect();
    let face = labels::resolve_face(&labels, names, heads);
    let source = match (unity, mine) {
        (true, false) => "unity",
        (true, true) => "unity + own",
        (false, false) => "geometry",
        (false, true) => "geometry + own",
    };
    Annotation { labels, suggested, face, source, body }
}

// ------------------------------------------------------------------------------------------------ the condition

/// Everything the denoiser reads about one skeleton (upstream's cond entry as `create_sample_condition` uses it),
/// joints in [`bfs_order`]: rest positions in the canonical frame, the graph arrays, the spectral features and one
/// label per joint (embedded by the engine's T5).
#[derive(Debug, Clone, PartialEq)]
pub struct Condition {
    pub canonical: Canonical,
    pub labels: Vec<String>,
    pub depths: Vec<u32>,
    /// Row-major `[J·J]`.
    pub relations: Vec<u8>,
    /// Row-major `[J·J]`, clamped at [`MAX_PATH_LEN`].
    pub distances: Vec<u16>,
    /// `[J][SPECTRAL]`.
    pub spectral: Vec<Vec<f32>>,
    pub eigen: EigenNote,
}

/// Graph distances are clamped here (`max_path_len` of the released models).
pub const MAX_PATH_LEN: u16 = 5;
/// Spectral columns (`max_freqs`).
pub const SPECTRAL: usize = 8;
/// The released models are padded to this many joints (`dataset.max_joints`).
pub const MAX_JOINTS: usize = 71;

/// The condition of a Y-up skeleton with one label per joint (old order) and its facing pair (right, left).
pub fn condition(
    heads: &[Vec3],
    parents: &[Option<usize>],
    labels: &[String],
    face: Option<(usize, usize)>,
    body_axis: bool,
) -> Result<Condition> {
    ensure!(labels.len() == heads.len(), "{} labels for {} joints", labels.len(), heads.len());
    ensure!(heads.len() <= MAX_JOINTS, "{} joints; UniMate takes at most {MAX_JOINTS}", heads.len());
    let canonical = canonical_rest(heads, parents, face, body_axis)?;
    let p = &canonical.parents;
    let (spectral, eigen) = spectral_features(p, SPECTRAL);
    Ok(Condition {
        labels: canonical.order.iter().map(|&o| labels[o].clone()).collect(),
        depths: joint_depths(p),
        relations: edge_relations(p),
        distances: graph_distances(p, MAX_PATH_LEN),
        spectral,
        eigen,
        canonical,
    })
}

// ------------------------------------------------------------------------------------------------ decoding

/// Upstream's 6D → rotation (`rotation_6d_to_matrix_np`): the two vectors are the matrix's first two columns,
/// Gram–Schmidt'ed; a degenerate vector decodes to the identity.
pub fn rot6d_to_mat(v: &[f32]) -> glam::Mat3 {
    let a = Vec3::new(v[0], v[1], v[2]);
    let b = Vec3::new(v[3], v[4], v[5]);
    let (na, nb) = (a.length(), b.length());
    if !(na > 1e-6 && nb > 1e-6) || !a.is_finite() || !b.is_finite() || (a / na).cross(b / nb).length() <= 1e-6 {
        return glam::Mat3::IDENTITY;
    }
    let x = a / na;
    let z = x.cross(b).normalize();
    let y = z.cross(x);
    glam::Mat3::from_cols(x, y, z)
}

/// The rotation nearest to `m` (maximising tr(Rᵀ m), the chordal mean of matrices summed into `m`): the top
/// eigenvector of Bar-Itzhack's 4×4 matrix, the same result as upstream's SVD projection `U·Vᵀ`.
/// The 6D form [`rot6d_to_mat`] reads: the matrix's first two columns.
pub fn mat_to_rot6d(m: glam::Mat3) -> [f32; 6] {
    [m.x_axis.x, m.x_axis.y, m.x_axis.z, m.y_axis.x, m.y_axis.y, m.y_axis.z]
}

/// Frame `f`'s facing (the root slot's rotation, channels 3..9 of joint 0) of `[frames][joints][12]` features.
pub fn facing_at(features: &[f32], joints: usize, f: usize) -> Quat {
    let r = &features[f * joints * 12..];
    Quat::from_mat3(&rot6d_to_mat(&r[3..9])).normalize()
}

/// Upstream's `rotate_unimate_facing` (motion expansion, docs/rig-and-moves.md#any-shape): the features re-expressed in a world turned
/// by `q` (new world = `q` · old). The facing F maps world → facing frame ([`decode`]), so it becomes F · q⁻¹; the
/// slots of the root's children hold the root's world rotation W, which becomes q · W. Positions and velocities
/// live in the facing frame and stay. `q = facing_at(…, 0)` turns frame 0 to face +Z (upstream's
/// `realign_unimate_clip`); `q.inverse()` turns it back. `parents` in UniMate's joint order.
pub fn turn_facing(features: &mut [f32], parents: &[i32], q: Quat) {
    let j = parents.len();
    let frames = features.len() / (12 * j);
    let q_inv = q.inverse();
    for f in 0..frames {
        for (k, &p) in parents.iter().enumerate() {
            let at = (f * j + k) * 12;
            let slot = &mut features[at + 3..at + 9];
            let m = Quat::from_mat3(&rot6d_to_mat(slot)).normalize();
            let turned = if k == 0 {
                m * q_inv
            } else if p == 0 {
                q * m
            } else {
                continue;
            };
            slot.copy_from_slice(&mat_to_rot6d(glam::Mat3::from_quat(turned.normalize())));
        }
    }
}

/// **An addition to upstream** (docs/rig-and-moves.md#any-shape): smooth the seams of a chained move. At each seam `s` (the first frame
/// a clip makes freely after its pinned overlap), the jump beyond the motion's own velocity
/// (`x[s] − (2·x[s−1] − x[s−2])`, per channel) is taken out and faded back in over `span` frames, so the new clip
/// keeps its motion but starts where the last one was heading. Measured on the fish, later seams popped 3–7 cm in
/// root height in one frame. Works on denormalised `[frames][joints][12]` features; 6D rotations are re-read
/// through [`rot6d_to_mat`], which orthonormalises them.
pub fn smooth_seams(features: &mut [f32], joints: usize, seams: &[usize], span: usize) {
    let frames = features.len() / (12 * joints);
    let row = joints * 12;
    for &s in seams {
        if s < 2 || s >= frames || span == 0 {
            continue;
        }
        for c in 0..row {
            let x = |f: usize| features[f * row + c];
            let jump = x(s) - (2.0 * x(s - 1) - x(s - 2));
            for i in 0..span.min(frames - s) {
                features[(s + i) * row + c] -= jump * (1.0 - i as f32 / span as f32);
            }
        }
    }
}

pub fn nearest_rotation(m: glam::Mat3) -> Quat {
    let b = |i: usize, j: usize| m.col(j)[i] as f64;
    let k = [
        [b(0, 0) + b(1, 1) + b(2, 2), b(2, 1) - b(1, 2), b(0, 2) - b(2, 0), b(1, 0) - b(0, 1)],
        [b(2, 1) - b(1, 2), b(0, 0) - b(1, 1) - b(2, 2), b(0, 1) + b(1, 0), b(0, 2) + b(2, 0)],
        [b(0, 2) - b(2, 0), b(0, 1) + b(1, 0), -b(0, 0) + b(1, 1) - b(2, 2), b(1, 2) + b(2, 1)],
        [b(1, 0) - b(0, 1), b(0, 2) + b(2, 0), b(1, 2) + b(2, 1), -b(0, 0) - b(1, 1) + b(2, 2)],
    ];
    let flat: Vec<f64> = k.iter().flatten().copied().collect();
    let (_, vecs) = jacobi_eigen(&flat, 4);
    let col = 3; // ascending eigenvalues: the largest is last
    let (w, x, y, z) = (vecs[col], vecs[4 + col], vecs[8 + col], vecs[12 + col]);
    Quat::from_xyzw(x as f32, y as f32, z as f32, w as f32).normalize()
}

/// The joint positions the model predicts (channels 0..3, root-relative in the facing frame; upstream's
/// `recover_unimate_joint_pos_from_ric`), per frame, in the skeleton's own order and frame. Compared with forward
/// kinematics of [`decode`]'s rotations they tell whether the rotations were decoded right (docs/rig-and-moves.md#any-shape).
pub fn predicted_positions(features: &[f32], c: &Canonical) -> Vec<Vec<Vec3>> {
    let j = c.order.len();
    let frames = features.len() / (12 * j);
    let at = |f: usize, k: usize| &features[(f * j + k) * 12..(f * j + k + 1) * 12];
    let r_inv = c.rotation.inverse();
    let back = |p: Vec3| r_inv * ((p + Vec3::Y * c.ground) / c.scale + Vec3::new(c.root_xz[0], 0.0, c.root_xz[1]));
    let mut root_xz = Vec3::ZERO;
    let mut out = vec![];
    for f in 0..frames {
        if f > 0 {
            let r = at(f - 1, 0);
            let facing = Quat::from_mat3(&rot6d_to_mat(&r[3..9])).normalize();
            let v = facing.inverse() * Vec3::new(r[9], 0.0, r[11]);
            root_xz += Vec3::new(v.x, 0.0, v.z);
        }
        let facing = Quat::from_mat3(&rot6d_to_mat(&at(f, 0)[3..9])).normalize().inverse();
        let mut pos = vec![Vec3::ZERO; j];
        for (k, &old) in c.order.iter().enumerate() {
            let p = if k == 0 {
                Vec3::new(root_xz.x, at(f, 0)[1], root_xz.z)
            } else {
                let x = at(f, k);
                facing * Vec3::new(x[0], x[1], x[2]) + Vec3::new(root_xz.x, 0.0, root_xz.z)
            };
            pos[old] = back(p);
        }
        out.push(pos);
    }
    out
}

/// The frames of a generated move on the skeleton it was made for: upstream's `recover_unimate_anim_from_rot`, then
/// back from the canonical frame. `features` are denormalised `[frames][joints][12]` in UniMate's joint order; the
/// poses come out in the skeleton's own order, world rotations (rest = identity, as skin-tokens' joints) and the
/// root's position, ready for `rig::add_animation` and the play rules.
///
/// - Each joint's rotation sits in its children's slots (HML order); a joint with several children takes their
///   chordal mean, a leaf the identity. With identity rest rotations the T-pose-relative rotation upstream stores
///   *is* the local rotation.
/// - The root path: X/Z from the root's velocity channels (in the facing frame of channel 3:9) summed up, Y from
///   the root's height channel.
/// - Canonical → original: rotations conjugated by the facing turn, positions turned back, unscaled and shifted.
pub fn decode(features: &[f32], c: &Canonical) -> Vec<crate::retarget::Pose> {
    let j = c.order.len();
    let frames = features.len() / (12 * j);
    let at = |f: usize, k: usize| &features[(f * j + k) * 12..(f * j + k + 1) * 12];
    let r_inv = c.rotation.inverse();
    let mut out = Vec::with_capacity(frames);
    let mut root_xz = Vec3::ZERO;
    for f in 0..frames {
        // Local rotations in UniMate's order.
        let mut sum = vec![glam::Mat3::ZERO; j];
        let mut has_child = vec![false; j];
        for k in 1..j {
            let p = c.parents[k] as usize;
            sum[p] += rot6d_to_mat(&at(f, k)[3..9]);
            has_child[p] = true;
        }
        let local: Vec<Quat> = (0..j).map(|k| if has_child[k] { nearest_rotation(sum[k]) } else { Quat::IDENTITY }).collect();
        let mut world_c = vec![Quat::IDENTITY; j];
        for k in 0..j {
            world_c[k] = if c.parents[k] < 0 { local[k] } else { world_c[c.parents[k] as usize] * local[k] };
        }
        // Root position: the velocity of the previous frame, turned from its facing frame into the world.
        if f > 0 {
            let r = at(f - 1, 0);
            let facing = Quat::from_mat3(&rot6d_to_mat(&r[3..9])).normalize();
            let v = facing.inverse() * Vec3::new(r[9], 0.0, r[11]);
            root_xz += Vec3::new(v.x, 0.0, v.z);
        }
        let root_c = Vec3::new(root_xz.x, at(f, 0)[1], root_xz.z);
        let root = r_inv * ((root_c + Vec3::Y * c.ground) / c.scale + Vec3::new(c.root_xz[0], 0.0, c.root_xz[1]));
        let mut world = vec![Quat::IDENTITY; j];
        for (k, &old) in c.order.iter().enumerate() {
            world[old] = (r_inv * world_c[k] * c.rotation).normalize();
        }
        out.push(crate::retarget::Pose { world, root });
    }
    out
}

/// Breadth-first joint order from the root: `order[new] = old`, and the parents in the new order. `bone_lengths`
/// (by old index) break ties between equal subtrees, as upstream's offsets do; `None` keeps the input order.
pub fn bfs_order(parents: &[i32], bone_lengths: Option<&[f32]>) -> (Vec<usize>, Vec<i32>) {
    let n = parents.len();
    let mut children = vec![vec![]; n];
    let mut root = None;
    for (j, &p) in parents.iter().enumerate() {
        if p < 0 {
            root = Some(j);
        } else {
            children[p as usize].push(j);
        }
    }
    let Some(root) = root else { return ((0..n).collect(), parents.to_vec()) };
    let bfs = |children: &[Vec<usize>]| {
        let mut out = vec![root];
        let mut k = 0;
        while k < out.len() {
            out.extend(children[out[k]].iter().copied());
            k += 1;
        }
        out
    };
    let mut size = vec![1usize; n];
    for &node in bfs(&children).iter().rev() {
        for &c in &children[node] {
            size[node] += size[c];
        }
    }
    // Quantized total-order key: groups mirrored limbs differing only by float noise while remaining strictly transitive.
    let quant_len = |x: f32| -> i64 { if !x.is_finite() { i64::MAX } else { (x as f64 * 1e4).round() as i64 } };
    for ch in children.iter_mut() {
        // Stable, like Python's sort: equal keys keep the file's order.
        ch.sort_by_key(|&a| (std::cmp::Reverse(size[a]), bone_lengths.map_or(0, |l| quant_len(l[a]))));
    }
    let order = bfs(&children);
    let mut new_of = vec![0usize; n];
    for (new, &old) in order.iter().enumerate() {
        new_of[old] = new;
    }
    let new_parents = order.iter().map(|&old| if parents[old] < 0 { -1 } else { new_of[parents[old] as usize] as i32 }).collect();
    (order, new_parents)
}

/// Depth of each joint (root 0).
pub fn joint_depths(parents: &[i32]) -> Vec<u32> {
    let n = parents.len();
    let mut d: Vec<Option<u32>> = parents.iter().enumerate().map(|(j, &p)| (p < 0 || p as usize == j).then_some(0)).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for j in 0..n {
            if d[j].is_none()
                && let Some(pd) = d.get(parents[j] as usize).copied().flatten()
            {
                d[j] = Some(pd + 1);
                changed = true;
            }
        }
    }
    d.into_iter().map(|x| x.unwrap_or(0)).collect()
}

pub const REL_SELF: u8 = 0;
pub const REL_PARENT: u8 = 1;
pub const REL_CHILD: u8 = 2;
pub const REL_SIBLING: u8 = 3;
pub const REL_NONE: u8 = 4;
pub const REL_END_EFFECTOR: u8 = 5;

/// Pairwise relation of joint `j` as seen from joint `i`, row-major `[i * n + j]`.
pub fn edge_relations(parents: &[i32]) -> Vec<u8> {
    let n = parents.len();
    let mut leaf = vec![true; n];
    for &p in parents {
        if p >= 0 {
            leaf[p as usize] = false;
        }
    }
    let mut r = vec![REL_NONE; n * n];
    for i in 0..n {
        let pi = parents[i];
        for j in 0..n {
            let pj = parents[j];
            r[i * n + j] = if i == j {
                REL_SELF
            } else if pj == i as i32 {
                REL_CHILD
            } else if j as i32 == pi && pi != -1 {
                REL_PARENT
            } else if pi != -1 && pj == pi {
                REL_SIBLING
            } else {
                REL_NONE
            };
        }
        if leaf[i] {
            r[i * n + i] = REL_END_EFFECTOR;
        }
    }
    r
}

/// Hops between every two joints along the tree, clamped at `max_path_len` (5 in UniMate), row-major.
pub fn graph_distances(parents: &[i32], max_path_len: u16) -> Vec<u16> {
    let n = parents.len();
    let mut adj = vec![vec![]; n];
    for (c, &p) in parents.iter().enumerate() {
        if p >= 0 {
            adj[c].push(p as usize);
            adj[p as usize].push(c);
        }
    }
    let mut out = vec![max_path_len; n * n];
    for s in 0..n {
        let mut dist = vec![u16::MAX; n];
        dist[s] = 0;
        let mut q = std::collections::VecDeque::from([s]);
        while let Some(u) = q.pop_front() {
            if dist[u] >= max_path_len {
                continue;
            }
            for &v in &adj[u] {
                if dist[v] > dist[u] + 1 {
                    dist[v] = dist[u] + 1;
                    q.push_back(v);
                }
            }
        }
        for j in 0..n {
            out[s * n + j] = dist[j].min(max_path_len);
        }
    }
    out
}

/// PyG-style undirected edges `[2][2·(J−1)]`: parent→child for every child in joint order, then child→parent.
pub fn edge_index(parents: &[i32]) -> [Vec<usize>; 2] {
    let (p, c): (Vec<usize>, Vec<usize>) =
        parents.iter().enumerate().filter(|&(j, &p)| p >= 0 && p as usize != j).map(|(j, &p)| (p as usize, j)).unzip();
    [[p.clone(), c.clone()].concat(), [c, p].concat()]
}

/// Root-to-leaf chains, highest child index first (upstream's `h_first`): the first child continues the chain, every
/// other child starts a new one at its parent.
pub fn kinematic_chains(parents: &[i32]) -> Vec<Vec<usize>> {
    let n = parents.len();
    let mut children = vec![vec![]; n];
    for (j, &p) in parents.iter().enumerate() {
        if j != 0 && p >= 0 {
            children[p as usize].push(j);
        }
    }
    for c in children.iter_mut() {
        c.sort_by(|a, b| b.cmp(a));
    }
    fn walk(chain: Vec<usize>, j: usize, children: &[Vec<usize>], out: &mut Vec<Vec<usize>>) {
        let mut chain = chain;
        chain.push(j);
        match children[j].as_slice() {
            [] => out.push(chain),
            [only] => walk(chain, *only, children, out),
            [first, rest @ ..] => {
                walk(chain, *first, children, out);
                for &c in rest {
                    walk(vec![j], c, children, out);
                }
            }
        }
    }
    let mut out = vec![];
    if n > 0 {
        walk(vec![], 0, &children, &mut out);
    }
    out
}

/// Where the spectral features are not unique beyond their sign: columns whose eigenvalue another column (or the
/// first one left out) shares, so any rotation within that group is as valid as upstream's LAPACK choice.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EigenNote {
    pub eigenvalues: Vec<f64>,
    /// Groups of column indices with one eigenvalue (within 1e-9).
    pub shared: Vec<Vec<usize>>,
}

/// The first `k` non-trivial eigenvectors of the symmetric normalised Laplacian, unit length, as `[joint][k]`
/// (zero columns when the skeleton has fewer than `k + 1` joints). Signs follow a fixed rule (each column's largest
/// entry positive) so runs are repeatable; compare with upstream's only up to sign.
pub fn spectral_features(parents: &[i32], k: usize) -> (Vec<Vec<f32>>, EigenNote) {
    let n = parents.len();
    let mut lap = vec![0.0f64; n * n];
    let mut deg = vec![0.0f64; n];
    for (c, &p) in parents.iter().enumerate() {
        if p >= 0 && p as usize != c {
            deg[c] += 1.0;
            deg[p as usize] += 1.0;
        }
    }
    for i in 0..n {
        lap[i * n + i] = 1.0;
    }
    for (c, &p) in parents.iter().enumerate() {
        if p >= 0 && p as usize != c {
            let p = p as usize;
            let w = -1.0 / (deg[c].sqrt() * deg[p].sqrt());
            lap[c * n + p] = w;
            lap[p * n + c] = w;
        }
    }
    let (vals, vecs) = jacobi_eigen(&lap, n);
    let take = k.min(n.saturating_sub(1));
    let mut feats = vec![vec![0.0f32; k]; n];
    let mut note = EigenNote::default();
    for col in 0..take {
        let src = col + 1; // skip the trivial eigenvector (eigenvalue 0)
        note.eigenvalues.push(vals[src].max(0.0));
        let v: Vec<f64> = (0..n).map(|i| vecs[i * n + src]).collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let big = v.iter().copied().fold(0.0f64, |m, x| if x.abs() > m.abs() { x } else { m });
        let s = if norm > 1e-12 { big.signum() / norm } else { 0.0 };
        for i in 0..n {
            feats[i][col] = (v[i] * s) as f32;
        }
    }
    // Columns sharing an eigenvalue (including with the first column not taken, which makes the split arbitrary).
    let mut col = 0;
    while col < take {
        let mut end = col + 1;
        while end < n - 1 && (vals[end + 1] - vals[col + 1]).abs() < 1e-9 {
            end += 1;
        }
        if end - col > 1 {
            note.shared.push((col..end.min(take)).collect());
        }
        col = end;
    }
    (feats, note)
}

/// Eigenvalues (ascending) and eigenvectors (column `c` of the row-major `[n·n]` result) of a symmetric matrix, by
/// cyclic Jacobi rotations. Skeletons have at most 71 joints, so this converges in a few sweeps.
pub fn jacobi_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut m = a.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..100 {
        let off: f64 = (0..n).flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| m[i * n + j].powi(2)).sum();
        if off < 1e-30 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = m[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let (app, aqq) = (m[p * n + p], m[q * n + q]);
                let theta = (aqq - app) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (mkp, mkq) = (m[k * n + p], m[k * n + q]);
                    m[k * n + p] = c * mkp - s * mkq;
                    m[k * n + q] = s * mkp + c * mkq;
                }
                for k in 0..n {
                    let (mpk, mqk) = (m[p * n + k], m[q * n + k]);
                    m[p * n + k] = c * mpk - s * mqk;
                    m[q * n + k] = s * mpk + c * mqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| m[a * n + a].total_cmp(&m[b * n + b]));
    let vals = idx.iter().map(|&i| m[i * n + i]).collect();
    let mut vecs = vec![0.0f64; n * n];
    for (c, &i) in idx.iter().enumerate() {
        for r in 0..n {
            vecs[r * n + c] = v[r * n + i];
        }
    }
    (vals, vecs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seams_lose_their_jump_and_keep_their_motion() {
        // One joint, one channel moving 1 per frame, with a jump of 5 at frame 4.
        let mut f = vec![0.0f32; 10 * 12];
        for t in 0..10 {
            f[t * 12] = t as f32 + if t >= 4 { 5.0 } else { 0.0 };
        }
        smooth_seams(&mut f, 1, &[4], 3);
        let x: Vec<f32> = (0..10).map(|t| f[t * 12]).collect();
        assert_eq!(&x[..5], [0.0, 1.0, 2.0, 3.0, 4.0], "the seam continues the motion");
        assert!((x[9] - 14.0).abs() < 1e-6, "after the span the clip's own values are back");
        assert!(x.windows(2).all(|w| w[1] > w[0]), "still moving forward: {x:?}");
    }

    #[test]
    fn turning_the_facing_realigns_and_comes_back() {
        // Three joints (root, a child of the root, a grandchild), two frames with turned facings.
        let parents = [-1, 0, 1];
        let mut f = vec![0.0f32; 2 * 3 * 12];
        for (fr, yaw) in [(0usize, 0.7f32), (1, 1.1)] {
            let face = Quat::from_rotation_y(yaw);
            let w = Quat::from_rotation_x(0.3) * Quat::from_rotation_y(-yaw);
            for (k, m) in [(0usize, face), (1, w), (2, Quat::from_rotation_z(0.2))] {
                let at = (fr * 3 + k) * 12;
                f[at..at + 3].copy_from_slice(&[0.1 * k as f32, 0.5, 0.2]);
                f[at + 3..at + 9].copy_from_slice(&mat_to_rot6d(glam::Mat3::from_quat(m)));
                f[at + 9..at + 12].copy_from_slice(&[0.01, 0.0, 0.03]);
            }
        }
        let orig = f.clone();
        let q = facing_at(&f, 3, 0);
        turn_facing(&mut f, &parents, q);
        assert!(facing_at(&f, 3, 0).angle_between(Quat::IDENTITY) < 1e-4, "frame 0 faces +Z");
        // The root's world rotation turns with the world; positions, velocities and deeper joints stay.
        let w0 = Quat::from_mat3(&rot6d_to_mat(&orig[12 + 3..12 + 9]));
        let w1 = Quat::from_mat3(&rot6d_to_mat(&f[12 + 3..12 + 9]));
        assert!(w1.angle_between(q * w0) < 1e-4);
        for k in [0usize, 1, 2, 9, 10, 11, 24 + 3, 24 + 8] {
            assert!((f[k] - orig[k]).abs() < 1e-6, "channel {k}");
        }
        turn_facing(&mut f, &parents, q.inverse());
        assert!(f.iter().zip(&orig).all(|(a, b)| (a - b).abs() < 1e-4), "turning back restores the clip");
    }

    // A small tree: 0 → 1 → 2, 0 → 3 → 4 → 5, 0 → 6.
    const P: [i32; 7] = [-1, 0, 1, 0, 3, 4, 0];

    #[test]
    fn bfs_puts_big_subtrees_first() {
        // Old order with the big branch last: root 0, leaf 1, chain 2→3→4, chain 5→6.
        let parents = [-1, 0, 0, 2, 3, 0, 5];
        let (order, newp) = bfs_order(&parents, None);
        assert_eq!(order, [0, 2, 5, 1, 3, 6, 4]);
        assert_eq!(newp, [-1, 0, 0, 0, 1, 2, 4]);
        // Bone length breaks the tie between the two-joint chain and nothing else of its size.
        let (order, _) = bfs_order(&[-1, 0, 0], Some(&[0.0, 2.0, 1.0]));
        assert_eq!(order, [0, 2, 1]);
    }

    #[test]
    fn relations_distances_chains() {
        let n = P.len();
        let r = edge_relations(&P);
        assert_eq!(r[0], REL_SELF);
        assert_eq!(r[2 * n + 2], REL_END_EFFECTOR);
        assert_eq!(r[1], REL_CHILD); // from 0, joint 1 is a child
        assert_eq!(r[n], REL_PARENT); // from 1, joint 0 is the parent
        assert_eq!(r[n + 3], REL_SIBLING);
        assert_eq!(r[2 * n + 4], REL_NONE);
        let d = graph_distances(&P, 5);
        assert_eq!(d[2 * n + 5], 5); // 2-1-0-3-4-5 is 5 hops
        assert_eq!(d[2 * n + 6], 3);
        assert_eq!(joint_depths(&P), [0, 1, 2, 1, 2, 3, 1]);
        assert_eq!(edge_index(&P), [vec![0, 1, 0, 3, 4, 0, 1, 2, 3, 4, 5, 6], vec![1, 2, 3, 4, 5, 6, 0, 1, 0, 3, 4, 0]]);
        assert_eq!(kinematic_chains(&P), [vec![0, 6], vec![0, 3, 4, 5], vec![0, 1, 2]]);
    }

    #[test]
    fn rotations_from_6d_and_chordal_means() {
        assert_eq!(rot6d_to_mat(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]), glam::Mat3::IDENTITY);
        let q = Quat::from_euler(glam::EulerRot::XYZ, 0.3, -1.1, 2.0);
        let m = glam::Mat3::from_quat(q);
        let six = [m.x_axis.x, m.x_axis.y, m.x_axis.z, m.y_axis.x * 2.0, m.y_axis.y * 2.0, m.y_axis.z * 2.0];
        assert!(Quat::from_mat3(&rot6d_to_mat(&six)).angle_between(q) < 1e-5);
        // The sum of copies (and of near copies) projects back onto the rotation, not its transpose.
        assert!(nearest_rotation(m * 3.0).angle_between(q) < 1e-5);
        let a = glam::Mat3::from_quat(q * Quat::from_rotation_x(0.05));
        let b = glam::Mat3::from_quat(q * Quat::from_rotation_x(-0.05));
        assert!(nearest_rotation(a + b).angle_between(q) < 1e-4);
        assert!(nearest_rotation(glam::Mat3::from_quat(Quat::from_rotation_z(3.0))).angle_between(Quat::from_rotation_z(3.0)) < 1e-5);
    }

    #[test]
    fn spectral_features_are_laplacian_eigenvectors() {
        let (f, note) = spectral_features(&P, 8);
        assert_eq!(f.len(), 7);
        assert!(f.iter().all(|r| r.len() == 8 && r[6] == 0.0 && r[7] == 0.0), "6 non-trivial columns, then zeros");
        // Unit length, and L·v = λ·v.
        let deg = [3.0f64, 2.0, 1.0, 2.0, 2.0, 1.0, 1.0];
        for (c, &lam) in note.eigenvalues.iter().enumerate() {
            let v: Vec<f64> = f.iter().map(|r| r[c] as f64).collect();
            assert!((v.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-5);
            for i in 0..7 {
                let mut lv = v[i];
                for (j, &p) in P.iter().enumerate() {
                    if p == i as i32 || P[i] == j as i32 {
                        lv -= v[j] / (deg[i] * deg[j]).sqrt();
                    }
                }
                assert!((lv - lam * v[i]).abs() < 1e-5, "column {c} row {i}: {lv} vs {}", lam * v[i]);
            }
        }
        assert!(note.eigenvalues.windows(2).all(|w| w[0] <= w[1] + 1e-12));
    }
}
