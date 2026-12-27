//! Rigged GLBs (docs/rig-and-moves.md#the-rig): read skin-tokens.cpp's rig, clean its weights,
//! graft the skin onto the textured game-ready GLB (which the engine's output lacks: no UVs, no
//! material, no images), and append one glTF animation per move.

use anyhow::{Context, Result, bail, ensure};
use glam::{Mat4, Quat, Vec3};
use serde_json::{Value, json};

use crate::glb::Glb;
use crate::retarget::{Pose, Skeleton, local_rotations};

const U16: u64 = 5123;
const U8: u64 = 5121;
const FLOAT: u64 = 5126;

/// What skin-tokens.cpp produced: the skeleton and the per-vertex influences.
#[derive(Debug, Clone)]
pub struct Rig {
    pub skeleton: Skeleton,
    /// Rest vertex positions of the rigged mesh (to check they match the textured mesh).
    pub positions: Vec<Vec3>,
    /// Up to four (bone, weight) per vertex, bones in skeleton order.
    pub influences: Vec<Vec<(usize, f32)>>,
}

impl Glb {
    fn accessor_ints(&self, accessor: usize, comps: usize) -> Result<Vec<u32>> {
        let a = &self.json["accessors"][accessor];
        let count = a["count"].as_u64().context("count")? as usize;
        let size = match a["componentType"].as_u64() {
            Some(U8) => 1,
            Some(U16) => 2,
            Some(5125) => 4,
            other => bail!("unsupported integer accessor type {other:?}"),
        };
        let view = &self.json["bufferViews"][a["bufferView"].as_u64().context("bufferView")? as usize];
        let stride = view.get("byteStride").and_then(|v| v.as_u64()).unwrap_or((comps * size) as u64) as usize;
        let start = view.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize
            + a.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let mut out = Vec::with_capacity(count * comps);
        for i in 0..count {
            for k in 0..comps {
                let o = start + i * stride + k * size;
                let b = self.bin.get(o..o + size).context("accessor past buffer")?;
                out.push(match size {
                    1 => b[0] as u32,
                    2 => u16::from_le_bytes([b[0], b[1]]) as u32,
                    _ => u32::from_le_bytes(b.try_into().unwrap()),
                });
            }
        }
        Ok(out)
    }

    /// Append raw bytes as a buffer view (4-byte aligned); returns the view index.
    pub fn push_view(&mut self, bytes: &[u8], target: Option<u64>) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let mut v = json!({"buffer": 0, "byteOffset": self.bin.len(), "byteLength": bytes.len()});
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        self.bin.extend_from_slice(bytes);
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let views = self.json.as_object_mut().unwrap().entry("bufferViews").or_insert(json!([]));
        views.as_array_mut().unwrap().push(v);
        let n = views.as_array().unwrap().len() - 1;
        self.json["buffers"] = json!([{"byteLength": self.bin.len()}]);
        n
    }

    /// Append an accessor; returns its index.
    pub fn push_accessor(&mut self, a: Value) -> usize {
        let accs = self.json.as_object_mut().unwrap().entry("accessors").or_insert(json!([]));
        accs.as_array_mut().unwrap().push(a);
        accs.as_array().unwrap().len() - 1
    }

    fn push_floats(&mut self, data: &[f32], ty: &str, count: usize, minmax: Option<(Vec<f32>, Vec<f32>)>) -> usize {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view = self.push_view(&bytes, None);
        let mut a = json!({"bufferView": view, "componentType": FLOAT, "count": count, "type": ty});
        if let Some((lo, hi)) = minmax {
            a["min"] = json!(lo);
            a["max"] = json!(hi);
        }
        self.push_accessor(a)
    }
}

pub(crate) fn node_matrix(n: &Value) -> Mat4 {
    if let Some(m) = n.get("matrix").and_then(|m| m.as_array()) {
        let v: Vec<f32> = m.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
        if v.len() == 16 {
            return Mat4::from_cols_slice(&v);
        }
    }
    let f = |k: &str, d: &[f32]| -> Vec<f32> {
        n.get(k)
            .and_then(|v| v.as_array())
            .filter(|a| a.len() == d.len())
            .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect())
            .unwrap_or_else(|| d.to_vec())
    };
    let (t, r, s) = (f("translation", &[0.0; 3]), f("rotation", &[0.0, 0.0, 0.0, 1.0]), f("scale", &[1.0; 3]));
    Mat4::from_scale_rotation_translation(Vec3::new(s[0], s[1], s[2]), Quat::from_xyzw(r[0], r[1], r[2], r[3]), Vec3::new(t[0], t[1], t[2]))
}

/// Read the skeleton and weights skin-tokens.cpp wrote.
pub fn read_rig(glb: &Glb) -> Result<Rig> {
    let skin = glb.json["skins"].get(0).context("the rigged GLB has no skin")?;
    let joints: Vec<usize> = skin["joints"]
        .as_array()
        .context("skin without joints")?
        .iter()
        .map(|j| j.as_u64().map(|v| v as usize).context("invalid joint index"))
        .collect::<Result<_>>()?;
    let nodes = glb.json["nodes"].as_array().context("no nodes")?;
    for &j in &joints {
        ensure!(j < nodes.len(), "skin joint node {j} out of range ({} nodes)", nodes.len());
    }
    let mut parent_node = vec![None; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        for c in n.get("children").and_then(|c| c.as_array()).into_iter().flatten() {
            let c = c.as_u64().context("invalid child node index")? as usize;
            ensure!(c < nodes.len(), "node child {c} out of range ({} nodes)", nodes.len());
            parent_node[c] = Some(i);
        }
    }
    let global = |mut i: usize| -> Result<Mat4> {
        let mut m = node_matrix(&nodes[i]);
        let mut steps = 0usize;
        while let Some(p) = parent_node[i] {
            steps += 1;
            ensure!(steps <= nodes.len(), "cyclic node hierarchy in rigged GLB");
            m = node_matrix(&nodes[p]) * m;
            i = p;
        }
        Ok(m)
    };
    for &j in &joints {
        let m = node_matrix(&nodes[j]);
        let (_, r, _) = m.to_scale_rotation_translation();
        ensure!(r.angle_between(Quat::IDENTITY) < 1e-4, "joint {j} has a rest rotation; expected skin-tokens' translation-only joints");
    }
    let index_of = |node: usize| joints.iter().position(|&j| j == node);
    let mut parents: Vec<Option<usize>> = Vec::with_capacity(joints.len());
    for &j in &joints {
        let mut p = parent_node[j];
        let mut steps = 0usize;
        let mut found = None;
        while let Some(n) = p {
            steps += 1;
            ensure!(steps <= nodes.len(), "cyclic node hierarchy in rigged GLB");
            if let Some(k) = index_of(n) {
                found = Some(k);
                break;
            }
            p = parent_node[n];
        }
        parents.push(found);
    }
    for (k, p) in parents.iter().enumerate() {
        ensure!(p.is_none_or(|p| p < k), "skin joints are not ordered parents first");
    }
    let mut heads = Vec::with_capacity(joints.len());
    for &j in &joints {
        heads.push(global(j)?.w_axis.truncate());
    }
    let skeleton =
        Skeleton { names: joints.iter().map(|&j| nodes[j]["name"].as_str().unwrap_or("bone").to_string()).collect(), parents, heads };
    let prim = glb.json["meshes"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|m| m["primitives"].as_array().into_iter().flatten())
        .find(|p| p["attributes"].get("JOINTS_0").is_some())
        .context("the rigged GLB has no skinned primitive")?;
    let attr = |k: &str| prim["attributes"][k].as_u64().map(|v| v as usize).context(format!("no {k}"));
    let positions: Vec<Vec3> = glb.read_vec3(attr("POSITION")?)?.into_iter().map(Vec3::from).collect();
    let js = glb.accessor_ints(attr("JOINTS_0")?, 4)?;
    let ws = glb.read_floats(attr("WEIGHTS_0")?, 4)?;
    ensure!(js.len() == positions.len() * 4 && ws.len() == js.len(), "skin attribute counts don't match the vertices");
    let mut influences = Vec::with_capacity(positions.len());
    for v in 0..positions.len() {
        let mut row = Vec::new();
        for k in 0..4 {
            let w = ws[v * 4 + k];
            if w > 0.0 {
                let j = js[v * 4 + k] as usize;
                ensure!(j < joints.len(), "JOINTS_0 index {j} out of range ({} joints)", joints.len());
                row.push((j, w));
            }
        }
        influences.push(row);
    }
    Ok(Rig { skeleton, positions, influences })
}

/// Bones this many steps apart in the skeleton still share skin: from one fingertip to the next it is 4.
pub const MAX_HOPS: usize = 4;
/// So do bones that are nearly as close to the skin as its nearest one, by this share of the skeleton's size. An arm hanging
/// beside the waist is nearer to it than the hips are, and 5 % took weight from the hips there; 10 % was enough for the two
/// characters measured (docs/rig-and-moves.md#the-rig), the rest is for stouter ones. The mistakes this is about are half a body away.
pub const CLOSE_SHARE: f32 = 0.15;

/// What the clean-up did.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Cleaned {
    /// Vertices that lost a weight, however small.
    pub touched: usize,
    /// Vertices that lost 1 % or more and so move differently.
    pub moved: usize,
}

/// Steps between any two bones of the skeleton.
fn hops_between(sk: &Skeleton) -> Vec<Vec<usize>> {
    let mut hops = vec![vec![0usize; sk.len()]; sk.len()];
    // Parents come first, so a bone is one step further from everything known so far than its parent is.
    for b in 0..sk.len() {
        for other in 0..b {
            let d = sk.parents[b].map_or(usize::MAX, |p| hops[p][other].saturating_add(1));
            hops[b][other] = d;
            hops[other][b] = d;
        }
    }
    hops
}

/// Take away weights that tie skin to another part of the body, as when a fingertip hangs a little on a toe and is drawn out
/// into a spike once the hand moves. A weight goes when its bone is more than `max_hops` steps from the bone nearest to the
/// vertex and also not beside the vertex (`close_share`). The others make up for it.
pub fn clean_weights(rig: &mut Rig, max_hops: usize, close_share: f32) -> Cleaned {
    let sk = &rig.skeleton;
    let (hops, tails) = (hops_between(sk), sk.tails());
    let (lo, hi) = sk.heads.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), h| (lo.min(*h), hi.max(*h)));
    let beside = close_share * lo.distance(hi);
    let mut done = Cleaned::default();
    for (v, inf) in rig.positions.iter().zip(&mut rig.influences) {
        let away: Vec<f32> = (0..sk.len()).map(|b| v.distance(crate::clearance::nearest_on(*v, sk.heads[b], tails[b]))).collect();
        let Some(home) = (0..sk.len()).min_by(|&a, &b| away[a].total_cmp(&away[b])) else { continue };
        let belongs = |b: usize| hops[home][b] <= max_hops || away[b] <= away[home] + beside;
        let all: f32 = inf.iter().map(|i| i.1).sum();
        let kept: f32 = inf.iter().filter(|i| belongs(i.0)).map(|i| i.1).sum();
        // Nothing to hold on to: better the weights it came with than none.
        if kept <= 0.0 || inf.iter().all(|i| belongs(i.0)) {
            continue;
        }
        done.touched += 1;
        done.moved += (all - kept >= 0.01 * all) as usize;
        inf.retain(|i| belongs(i.0));
        inf.iter_mut().for_each(|i| i.1 *= all / kept);
    }
    done
}

/// The textured GLB (one mesh, one primitive, ours) with `rig`'s skeleton and weights added: bone
/// nodes, a skin with inverse bind matrices, JOINTS_0 / WEIGHTS_0. Its vertices must be the rig's.
pub fn graft(textured: &Glb, rig: &Rig) -> Result<Glb> {
    let mut g = textured.clone();
    ensure!(g.json["meshes"].as_array().map(|m| m.len()) == Some(1), "expected one mesh in the textured GLB");
    ensure!(g.json["meshes"][0]["primitives"].as_array().map(|p| p.len()) == Some(1), "expected one primitive");
    let pos_acc = g.json["meshes"][0]["primitives"][0]["attributes"]["POSITION"].as_u64().context("no POSITION")? as usize;
    let pos: Vec<Vec3> = g.read_vec3(pos_acc)?.into_iter().map(Vec3::from).collect();
    ensure!(
        pos.len() == rig.positions.len(),
        "the rig has {} vertices, the model {}: the rig belongs to another mesh",
        rig.positions.len(),
        pos.len()
    );
    let worst = pos.iter().zip(&rig.positions).map(|(a, b)| (*a - *b).length()).fold(0.0, f32::max);
    ensure!(worst < 1e-3, "the rig's vertices moved by up to {worst} m: it belongs to another mesh");
    let sk = &rig.skeleton;

    let mut joints: Vec<u8> = Vec::with_capacity(pos.len() * 8);
    let mut weights: Vec<f32> = Vec::with_capacity(pos.len() * 4);
    for inf in &rig.influences {
        let mut v = inf.clone();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v.truncate(4);
        let total: f32 = v.iter().map(|x| x.1).sum::<f32>().max(1e-12);
        for k in 0..4 {
            let (b, w) = v.get(k).copied().unwrap_or((0, 0.0));
            joints.extend((b as u16).to_le_bytes());
            weights.push(w / total);
        }
    }
    let jv = g.push_view(&joints, Some(34962));
    let ja = g.push_accessor(json!({"bufferView": jv, "componentType": U16, "count": pos.len(), "type": "VEC4"}));
    let wa = g.push_floats(&weights, "VEC4", pos.len(), None);
    g.json["meshes"][0]["primitives"][0]["attributes"]["JOINTS_0"] = json!(ja);
    g.json["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"] = json!(wa);

    let base = g.json["nodes"].as_array().context("no nodes")?.len();
    let kids = sk.children();
    for b in 0..sk.len() {
        let t = match sk.parents[b] {
            Some(p) => sk.heads[b] - sk.heads[p],
            None => sk.heads[b],
        };
        let mut n = json!({"name": sk.names[b], "translation": t.to_array()});
        if !kids[b].is_empty() {
            n["children"] = json!(kids[b].iter().map(|c| base + c).collect::<Vec<_>>());
        }
        g.json["nodes"].as_array_mut().unwrap().push(n);
    }
    let ibm: Vec<f32> = sk.heads.iter().flat_map(|h| Mat4::from_translation(-*h).to_cols_array()).collect();
    let ia = g.push_floats(&ibm, "MAT4", sk.len(), None);
    let root = base + sk.root();
    g.json["skins"] = json!([{"joints": (0..sk.len()).map(|b| base + b).collect::<Vec<_>>(), "inverseBindMatrices": ia, "skeleton": root}]);
    // The skinned mesh node: glTF ignores its transform, the joints place the vertices.
    let mesh_node = g.json["nodes"].as_array().unwrap().iter().position(|n| n.get("mesh").is_some()).context("no mesh node")?;
    g.json["nodes"][mesh_node]["skin"] = json!(0);
    g.json["scenes"][0]["nodes"].as_array_mut().context("no scene")?.push(json!(root));
    Ok(g)
}

/// Append one animation (`frames` at `fps`, played `speed`× faster) to a grafted GLB.
pub fn add_animation(g: &mut Glb, sk: &Skeleton, name: &str, frames: &[Pose], fps: f32, speed: f32) -> Result<()> {
    ensure!(!frames.is_empty(), "{name}: no frames");
    let joints: Vec<usize> =
        g.json["skins"][0]["joints"].as_array().context("no skin")?.iter().map(|j| j.as_u64().unwrap_or(0) as usize).collect();
    ensure!(joints.len() == sk.len(), "the skin and the skeleton differ");
    let step = 1.0 / (fps * speed.max(0.05));
    let times: Vec<f32> = (0..frames.len()).map(|t| t as f32 * step).collect();
    let last = *times.last().unwrap();
    let ta = g.push_floats(&times, "SCALAR", times.len(), Some((vec![0.0], vec![last])));
    let locals: Vec<Vec<Quat>> = frames.iter().map(|p| local_rotations(sk, p)).collect();
    let mut samplers = Vec::new();
    let mut channels = Vec::new();
    for b in 0..sk.len() {
        // Keep consecutive quaternions in the same hemisphere so interpolation takes the short way.
        let mut prev = Quat::IDENTITY;
        let data: Vec<f32> = locals
            .iter()
            .flat_map(|l| {
                let mut q = l[b];
                if q.dot(prev) < 0.0 {
                    q = -q;
                }
                prev = q;
                q.to_array()
            })
            .collect();
        let a = g.push_floats(&data, "VEC4", frames.len(), None);
        samplers.push(json!({"input": ta, "output": a, "interpolation": "LINEAR"}));
        channels.push(json!({"sampler": samplers.len() - 1, "target": {"node": joints[b], "path": "rotation"}}));
    }
    let root = sk.root();
    let roots: Vec<f32> = frames.iter().flat_map(|p| p.root.to_array()).collect();
    let a = g.push_floats(&roots, "VEC3", frames.len(), None);
    samplers.push(json!({"input": ta, "output": a, "interpolation": "LINEAR"}));
    channels.push(json!({"sampler": samplers.len() - 1, "target": {"node": joints[root], "path": "translation"}}));
    let anims = g.json.as_object_mut().unwrap().entry("animations").or_insert(json!([]));
    anims.as_array_mut().unwrap().push(json!({"name": name, "samplers": samplers, "channels": channels}));
    Ok(())
}

/// Rest vertex positions and influences of a grafted / rigged GLB's skinned mesh.
pub fn skinned_vertices(rig: &Rig) -> (Vec<Vec3>, Vec<Vec<(usize, f32)>>) {
    (rig.positions.clone(), rig.influences.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skin_lets_go_of_bones_elsewhere() {
        let rig = |at: [f32; 3], inf: Vec<(usize, f32)>| Rig {
            skeleton: crate::retarget::tests::humanoid(),
            positions: vec![Vec3::from(at)],
            influences: vec![inf],
        };
        // At the left hand (bone 9), with a share of the left toes (17).
        let mut hand = rig([0.53, 1.1, 0.0], vec![(9, 0.6), (8, 0.2), (17, 0.2)]);
        assert_eq!(clean_weights(&mut hand, MAX_HOPS, CLOSE_SHARE), Cleaned { touched: 1, moved: 1 });
        let kept = &hand.influences[0];
        assert!(kept.len() == 2 && (kept[0].1 - 0.75).abs() < 1e-6 && (kept[1].1 - 0.25).abs() < 1e-6, "{kept:?}");
        // A trace of a weight goes too but isn't counted as a change.
        let mut trace = rig([0.53, 1.1, 0.0], vec![(9, 0.999), (17, 0.001)]);
        assert_eq!(clean_weights(&mut trace, MAX_HOPS, CLOSE_SHARE), Cleaned { touched: 1, moved: 0 });
        // At the waist beside a hand held to it, the hips are far in steps but near.
        let mut waist = rig([0.48, 1.1, 0.0], vec![(9, 0.5), (0, 0.5)]);
        assert_eq!(clean_weights(&mut waist, MAX_HOPS, 0.3), Cleaned::default());
        assert_eq!(clean_weights(&mut waist, MAX_HOPS, 0.05).moved, 1);
    }
}
