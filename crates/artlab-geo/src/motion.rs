//! Motion clips: Kimodo's SOMA skeleton moves (docs/rig-and-moves.md).
//!
//! The clips are packed Kimodo clips (`assets/motions/*.npz`, see NOTICE; NVIDIA claims no ownership of
//! Kimodo's outputs): per frame the 77 SOMA joints'
//! world rotations *away from SOMA's T-pose* as half-precision (w, x, y, z) quaternions, the hips
//! track, and frame 0's joint positions. SOMA's frame is glTF's: x = the character's left, y up,
//! z forward.
//!
//! skin-tokens.cpp retargets Kimodo's own skeleton-only GLB (30 of the 77 joints, "SOMA30") onto
//! the skeleton it generated for a character; [`Clip::soma30_glb`] writes that file.

use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use glam::{Mat3, Quat, Vec3};
use serde_json::json;

use crate::glb::Glb;

/// SOMA 77-joint order as Kimodo writes it (`kimodo.skeleton.definitions.SOMASkeleton77`).
pub const SOMA77: [&str; 77] = [
    "Hips",
    "Spine1",
    "Spine2",
    "Chest",
    "Neck1",
    "Neck2",
    "Head",
    "HeadEnd",
    "Jaw",
    "LeftEye",
    "RightEye",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "LeftHandThumb1",
    "LeftHandThumb2",
    "LeftHandThumb3",
    "LeftHandThumbEnd",
    "LeftHandIndex1",
    "LeftHandIndex2",
    "LeftHandIndex3",
    "LeftHandIndex4",
    "LeftHandIndexEnd",
    "LeftHandMiddle1",
    "LeftHandMiddle2",
    "LeftHandMiddle3",
    "LeftHandMiddle4",
    "LeftHandMiddleEnd",
    "LeftHandRing1",
    "LeftHandRing2",
    "LeftHandRing3",
    "LeftHandRing4",
    "LeftHandRingEnd",
    "LeftHandPinky1",
    "LeftHandPinky2",
    "LeftHandPinky3",
    "LeftHandPinky4",
    "LeftHandPinkyEnd",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "RightHandThumb1",
    "RightHandThumb2",
    "RightHandThumb3",
    "RightHandThumbEnd",
    "RightHandIndex1",
    "RightHandIndex2",
    "RightHandIndex3",
    "RightHandIndex4",
    "RightHandIndexEnd",
    "RightHandMiddle1",
    "RightHandMiddle2",
    "RightHandMiddle3",
    "RightHandMiddle4",
    "RightHandMiddleEnd",
    "RightHandRing1",
    "RightHandRing2",
    "RightHandRing3",
    "RightHandRing4",
    "RightHandRingEnd",
    "RightHandPinky1",
    "RightHandPinky2",
    "RightHandPinky3",
    "RightHandPinky4",
    "RightHandPinkyEnd",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "LeftToeBase",
    "LeftToeEnd",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "RightToeBase",
    "RightToeEnd",
];

pub const SOMA77_PARENTS: [i32; 77] = [
    -1, 0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 3, 11, 12, 13, 14, 15, 16, 17, 14, 19, 20, 21, 22, 14, 24, 25, 26, 27, 14, 29, 30, 31, 32, 14, 34,
    35, 36, 37, 3, 39, 40, 41, 42, 43, 44, 45, 42, 47, 48, 49, 50, 42, 52, 53, 54, 55, 42, 57, 58, 59, 60, 42, 62, 63, 64, 65, 0, 67, 68,
    69, 70, 0, 72, 73, 74, 75,
];

/// The 30 joints of Kimodo's SOMA30 export, in skin-tokens.cpp's order (`retarget.cpp`).
pub const SOMA30: [&str; 30] = [
    "Hips",
    "Spine1",
    "Spine2",
    "Chest",
    "Neck1",
    "Neck2",
    "Head",
    "Jaw",
    "LeftEye",
    "RightEye",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "LeftHandThumbEnd",
    "LeftHandMiddleEnd",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "RightHandThumbEnd",
    "RightHandMiddleEnd",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "LeftToeBase",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "RightToeBase",
];

pub fn soma_index(name: &str) -> Option<usize> {
    SOMA77.iter().position(|n| *n == name)
}

/// A clip: world rotations away from the T-pose per frame and joint, and the hips track.
#[derive(Debug, Clone)]
pub struct Clip {
    pub fps: f32,
    /// `[frame][joint]`, 77 joints.
    pub rotations: Vec<Vec<Quat>>,
    /// Frame 0's joint positions (metres).
    pub joints0: Vec<Vec3>,
    /// Hips position per frame.
    pub hips: Vec<Vec3>,
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as f32;
    sign * match exp {
        0 => frac * 2f32.powi(-24),
        31 => {
            if frac == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        e => (1.0 + frac / 1024.0) * 2f32.powi(e - 15),
    }
}

/// One `.npy` array: (shape, values as f32). Little-endian f2 / f4, C order only.
pub fn read_npy(bytes: &[u8]) -> Result<(Vec<usize>, Vec<f32>)> {
    ensure!(bytes.len() >= 10 && &bytes[..6] == b"\x93NUMPY", "not a .npy array");
    let (major, header_len, start): (u8, usize, usize) = match bytes[6] {
        1 => (1, u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => {
            ensure!(bytes.len() >= 12, ".npy v2/v3 header is truncated");
            (2, u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12)
        }
        v => bail!("unsupported .npy version {v}"),
    };
    let _ = major;
    let header_end = start.checked_add(header_len).filter(|&e| e <= bytes.len()).context(".npy header runs past the end")?;
    let header = std::str::from_utf8(&bytes[start..header_end])?;
    ensure!(header.contains("'fortran_order': False"), ".npy in Fortran order is not supported");
    let descr = header.split("'descr':").nth(1).and_then(|s| s.split('\'').nth(1)).context("no descr")?;
    let shape_txt =
        header.split("'shape':").nth(1).and_then(|s| s.split('(').nth(1)).and_then(|s| s.split(')').next()).context("no shape")?;
    let shape: Vec<usize> = shape_txt.split(',').map(str::trim).filter(|s| !s.is_empty()).map(|s| s.parse()).collect::<Result<_, _>>()?;
    let count: usize = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).context(".npy shape overflow")?;
    let data = &bytes[header_end..];
    let values = match descr {
        "<f2" => {
            let need = count.checked_mul(2).context(".npy size overflow")?;
            ensure!(data.len() >= need, ".npy is short");
            data.chunks_exact(2).take(count).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
        }
        "<f4" => {
            let need = count.checked_mul(4).context(".npy size overflow")?;
            ensure!(data.len() >= need, ".npy is short");
            data.chunks_exact(4).take(count).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        }
        d => bail!("unsupported .npy dtype {d}"),
    };
    Ok((shape, values))
}

impl Clip {
    /// A packed clip (`quats`, `joints0`, `hips`, `fps`), as in `assets/motions`.
    pub fn read_npz(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_npz(&bytes).with_context(|| format!("reading {}", path.display()))
    }

    /// A packed clip from the bytes of its `.npz`.
    pub fn from_npz(bytes: &[u8]) -> Result<Self> {
        let mut zip = zip::ZipArchive::new(std::io::Cursor::new(bytes))?;
        let mut get = |name: &str| -> Result<(Vec<usize>, Vec<f32>)> {
            let mut f = zip.by_name(&format!("{name}.npy")).with_context(|| format!("the clip has no {name}"))?;
            let mut buf = Vec::new();
            f.read_to_end(&mut buf)?;
            read_npy(&buf)
        };
        let (qs, q) = get("quats")?;
        let (js, j) = get("joints0")?;
        let (hs, h) = get("hips")?;
        let (_, fps) = get("fps")?;
        ensure!(qs.len() == 3 && qs[1] == 77 && qs[2] == 4, "quats must be [frames, 77, 4], got {qs:?}");
        ensure!(js == [77, 3] && hs.len() == 2 && hs[0] == qs[0] && hs[1] == 3, "joints0/hips shapes don't match");
        let frames = qs[0];
        ensure!(frames > 0, "the clip has no frames");
        let rotations = (0..frames)
            .map(|t| {
                (0..77)
                    .map(|k| {
                        let o = (t * 77 + k) * 4;
                        Quat::from_xyzw(q[o + 1], q[o + 2], q[o + 3], q[o]).normalize()
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            fps: fps.first().copied().filter(|f| *f > 0.0).unwrap_or(30.0),
            rotations,
            joints0: j.chunks_exact(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect(),
            hips: h.chunks_exact(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect(),
        })
    }

    pub fn frames(&self) -> usize {
        self.rotations.len()
    }

    /// SOMA's T-pose joint positions (hips at the origin), recovered from frame 0:
    /// Kimodo poses joints as `x_j = x_parent + G_parent · (N_j − N_parent)`.
    pub fn tpose(&self) -> Vec<Vec3> {
        let mut n = vec![Vec3::ZERO; 77];
        for j in 1..77 {
            let p = SOMA77_PARENTS[j] as usize;
            n[j] = n[p] + Mat3::from_quat(self.rotations[0][p]).transpose() * (self.joints0[j] - self.joints0[p]);
        }
        n
    }

    /// Kimodo's SOMA30 skeleton-only GLB for this clip: T-pose rest (node translations, no
    /// rotations), local rotation tracks for every joint and the hips' translation track.
    pub fn soma30_glb(&self) -> Glb {
        let idx: Vec<usize> = SOMA30.iter().map(|n| soma_index(n).expect("SOMA30 ⊂ SOMA77")).collect();
        // Parent in SOMA30: the nearest ancestor that is one of the 30.
        let parent30: Vec<i32> = idx
            .iter()
            .map(|&j| {
                let mut p = SOMA77_PARENTS[j];
                while p >= 0 && !idx.contains(&(p as usize)) {
                    p = SOMA77_PARENTS[p as usize];
                }
                if p < 0 { -1 } else { idx.iter().position(|&k| k == p as usize).unwrap() as i32 }
            })
            .collect();
        let tpose = self.tpose();
        let frames = self.frames();
        let mut bin: Vec<u8> = Vec::new();
        let mut views = Vec::new();
        let mut accessors = Vec::new();
        let mut push = |bin: &mut Vec<u8>, data: &[f32], ty: &str, count: usize, minmax: Option<(f32, f32)>| -> usize {
            while !bin.len().is_multiple_of(4) {
                bin.push(0);
            }
            views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": data.len() * 4}));
            bin.extend(data.iter().flat_map(|v| v.to_le_bytes()));
            let mut a = json!({"bufferView": views.len() - 1, "componentType": 5126, "count": count, "type": ty});
            if let Some((lo, hi)) = minmax {
                a["min"] = json!([lo]);
                a["max"] = json!([hi]);
            }
            accessors.push(a);
            accessors.len() - 1
        };
        let times: Vec<f32> = (0..frames).map(|t| t as f32 / self.fps).collect();
        let time_acc = push(&mut bin, &times, "SCALAR", frames, Some((0.0, *times.last().unwrap())));
        let mut samplers = Vec::new();
        let mut channels = Vec::new();
        for (k, &j) in idx.iter().enumerate() {
            let rot: Vec<f32> = (0..frames)
                .flat_map(|t| {
                    let g = self.rotations[t][j];
                    let local = if parent30[k] < 0 { g } else { (self.rotations[t][idx[parent30[k] as usize]].inverse() * g).normalize() };
                    local.to_array()
                })
                .collect();
            let a = push(&mut bin, &rot, "VEC4", frames, None);
            samplers.push(json!({"input": time_acc, "output": a, "interpolation": "LINEAR"}));
            channels.push(json!({"sampler": samplers.len() - 1, "target": {"node": k, "path": "rotation"}}));
        }
        let hips: Vec<f32> = self.hips.iter().flat_map(|h| h.to_array()).collect();
        let a = push(&mut bin, &hips, "VEC3", frames, None);
        samplers.push(json!({"input": time_acc, "output": a, "interpolation": "LINEAR"}));
        channels.push(json!({"sampler": samplers.len() - 1, "target": {"node": 0, "path": "translation"}}));

        let nodes: Vec<serde_json::Value> = idx
            .iter()
            .enumerate()
            .map(|(k, &j)| {
                let t = if parent30[k] < 0 { self.hips[0] } else { tpose[j] - tpose[idx[parent30[k] as usize]] };
                let children: Vec<usize> = (0..idx.len()).filter(|&c| parent30[c] == k as i32).collect();
                let mut n = json!({"name": SOMA30[k], "translation": t.to_array()});
                if !children.is_empty() {
                    n["children"] = json!(children);
                }
                n
            })
            .collect();
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let json = json!({
            "asset": {"version": "2.0", "generator": concat!("artlab ", env!("CARGO_PKG_VERSION"))},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": nodes,
            "animations": [{"name": "clip", "samplers": samplers, "channels": channels}],
            "accessors": accessors,
            "bufferViews": views,
            "buffers": [{"byteLength": bin.len()}],
        });
        Glb { json, bin }
    }
}

/// Parents of [`SOMA30`] as kimodo.cpp lists them (`src/skeleton.hpp`, `soma30_parents`).
pub const SOMA30_PARENTS: [i32; 30] =
    [-1, 0, 1, 2, 3, 4, 5, 6, 6, 6, 3, 10, 11, 12, 13, 13, 3, 16, 17, 18, 19, 19, 0, 22, 23, 24, 0, 26, 27, 28];

impl Clip {
    /// A clip from kimodo.cpp's output (`kmd-generate`, docs/rig-and-moves.md#new-moves-from-a-sentence): per frame the root (hips)
    /// position and the 30 SOMA control joints' local rotations (x, y, z, w), at `fps`. The 47
    /// joints Kimodo doesn't predict (fingers, toe and eye ends) follow their nearest predicted
    /// ancestor rigidly; `tpose` (77 joints, from a preset clip) gives the bone offsets.
    pub fn from_kimodo30(root: &[f32], local_xyzw: &[f32], fps: f32, tpose: &[Vec3]) -> Result<Self> {
        ensure!(tpose.len() == 77, "the T-pose must have 77 joints");
        let frames = root.len() / 3;
        ensure!(frames > 0 && root.len() == frames * 3, "the root track is empty or ragged");
        ensure!(
            local_xyzw.len() == frames * 30 * 4,
            "expected {} rotations for {frames} frames of 30 joints, got {}",
            frames * 30,
            local_xyzw.len() / 4
        );
        let idx30: Vec<usize> = SOMA30.iter().map(|n| soma_index(n).expect("SOMA30 ⊂ SOMA77")).collect();
        // For each of the 77: the predicted joint whose world rotation it takes.
        let source: Vec<usize> = (0..77)
            .map(|j| {
                let mut k: i32 = j;
                while k >= 0 {
                    if let Some(p) = idx30.iter().position(|&i| i == k as usize) {
                        return p;
                    }
                    k = SOMA77_PARENTS[k as usize];
                }
                0
            })
            .collect();
        let mut rotations = Vec::with_capacity(frames);
        for t in 0..frames {
            let mut world30 = [Quat::IDENTITY; 30];
            for j in 0..30 {
                let o = (t * 30 + j) * 4;
                let l = Quat::from_xyzw(local_xyzw[o], local_xyzw[o + 1], local_xyzw[o + 2], local_xyzw[o + 3]).normalize();
                world30[j] = match SOMA30_PARENTS[j] {
                    p if p >= 0 => (world30[p as usize] * l).normalize(),
                    _ => l,
                };
            }
            rotations.push((0..77).map(|j| world30[source[j]]).collect::<Vec<Quat>>());
        }
        let hips: Vec<Vec3> = root.chunks_exact(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
        // Frame 0's joints: x_j = x_parent + G_parent · (N_j − N_parent).
        let mut joints0 = vec![Vec3::ZERO; 77];
        joints0[0] = hips[0];
        for j in 1..77 {
            let p = SOMA77_PARENTS[j] as usize;
            joints0[j] = joints0[p] + rotations[0][p] * (tpose[j] - tpose[p]);
        }
        Ok(Self { fps, rotations, joints0, hips })
    }

    /// The clip packed like the presets (`quats` as half floats (w, x, y, z), `joints0`, `hips`,
    /// `fps`), readable by [`Clip::from_npz`].
    pub fn to_npz(&self) -> Result<Vec<u8>> {
        use std::io::Write;
        fn npy(descr: &str, shape: &[usize], data: &[u8]) -> Vec<u8> {
            let dims = match shape.len() {
                1 => format!("({},)", shape[0]),
                _ => format!("({})", shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")),
            };
            let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {dims}, }}");
            while (10 + header.len() + 1) % 64 != 0 {
                header.push(' ');
            }
            header.push('\n');
            let mut out = b"\x93NUMPY\x01\x00".to_vec();
            out.extend_from_slice(&(header.len() as u16).to_le_bytes());
            out.extend_from_slice(header.as_bytes());
            out.extend_from_slice(data);
            out
        }
        let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let frames = self.frames();
        // Full precision: generated clips are small, and halves would cost the hand a few tenths of a degree.
        let quats: Vec<f32> = self.rotations.iter().flatten().flat_map(|q| [q.w, q.x, q.y, q.z]).collect();
        let joints: Vec<f32> = self.joints0.iter().flat_map(|v| v.to_array()).collect();
        let hips: Vec<f32> = self.hips.iter().flat_map(|v| v.to_array()).collect();
        let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let opts: zip::write::SimpleFileOptions =
            zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        for (name, shape, data) in [
            ("quats.npy", vec![frames, 77, 4], f32s(&quats)),
            ("joints0.npy", vec![77, 3], f32s(&joints)),
            ("hips.npy", vec![frames, 3], f32s(&hips)),
            ("fps.npy", vec![1], f32s(&[self.fps])),
        ] {
            zip.start_file(name, opts)?;
            zip.write_all(&npy("<f4", &shape, &data))?;
        }
        Ok(zip.finish()?.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kimodo30_output_packs_like_a_preset() {
        let idle = Clip::from_npz(include_bytes!("../../../assets/motions/idle.npz")).unwrap();
        let tpose = idle.tpose();
        // Two frames: rest, then the hips 10 cm forward and the left forearm bent 90° about y.
        let root = [0.0, 0.9, 0.0, 0.0, 0.9, 0.1];
        let mut local = vec![0.0f32; 2 * 30 * 4];
        for k in 0..60 {
            local[k * 4 + 3] = 1.0;
        }
        let fore = SOMA30.iter().position(|n| *n == "LeftForeArm").unwrap();
        let q = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        local[(30 + fore) * 4..(30 + fore) * 4 + 4].copy_from_slice(&[q.x, q.y, q.z, q.w]);
        let clip = Clip::from_kimodo30(&root, &local, 30.0, &tpose).unwrap();
        assert_eq!((clip.frames(), clip.rotations[0].len()), (2, 77));
        // At rest the joints are the T-pose moved to the hips.
        for j in 0..77 {
            assert!((clip.joints0[j] - (tpose[j] - tpose[0] + Vec3::new(0.0, 0.9, 0.0))).length() < 1e-5, "joint {j}");
        }
        // The hand and its fingers turn with the forearm; the other hand doesn't.
        let hand = soma_index("LeftHand").unwrap();
        let finger = soma_index("LeftHandIndex2").unwrap();
        assert!(clip.rotations[1][hand].angle_between(q) < 1e-5 && clip.rotations[1][finger].angle_between(q) < 1e-5);
        assert!(clip.rotations[1][soma_index("RightHand").unwrap()].angle_between(Quat::IDENTITY) < 1e-5);
        // Packed and read back.
        let back = Clip::from_npz(&clip.to_npz().unwrap()).unwrap();
        assert_eq!(back.frames(), 2);
        assert!((back.hips[1] - Vec3::new(0.0, 0.9, 0.1)).length() < 1e-6);
        assert!(back.rotations[1][finger].angle_between(q) < 1e-5);
        assert_eq!(back.fps, 30.0);
    }

    #[test]
    fn f16_and_npy() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert!((f16_to_f32(0x3555) - 0.333).abs() < 1e-3);
        let mut npy = b"\x93NUMPY\x01\x00".to_vec();
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }";
        let pad = 64 - (10 + header.len() + 1) % 64;
        let h = format!("{header}{}\n", " ".repeat(pad));
        npy.extend((h.len() as u16).to_le_bytes());
        npy.extend(h.as_bytes());
        for v in 0..6 {
            npy.extend((v as f32).to_le_bytes());
        }
        let (shape, vals) = read_npy(&npy).unwrap();
        assert_eq!(shape, vec![2, 3]);
        assert_eq!(vals[5], 5.0);
    }

    #[test]
    fn soma30_is_a_subtree_with_hand_endpoints_on_the_hand() {
        let clip = Clip {
            fps: 30.0,
            rotations: vec![vec![Quat::IDENTITY; 77]; 2],
            joints0: (0..77).map(|j| Vec3::new(j as f32 * 0.01, 1.0, 0.0)).collect(),
            hips: vec![Vec3::new(0.0, 1.0, 0.0); 2],
        };
        let g = clip.soma30_glb();
        let nodes = g.json["nodes"].as_array().unwrap();
        assert_eq!(nodes.len(), 30);
        // LeftHand (13) has the thumb and middle endpoints (14, 15) as children.
        assert_eq!(nodes[13]["children"], json!([14, 15]));
        assert_eq!(g.json["animations"][0]["channels"].as_array().unwrap().len(), 31);
        Glb::parse(&g.to_bytes().unwrap()).unwrap();
    }
}
