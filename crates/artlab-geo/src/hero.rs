//! Hero face (docs/props-and-painting.md#hero-face): a full-body model with a high-detail head grafted on. The head is found
//! from the model's own shape (the neck is the narrowest slice under the head), cropped from the
//! picture, built again on its own (by the caller: upscale, Pixal3D), and put back here: placed on
//! the body's head, the body's head dropped, both atlases in one texture.

use anyhow::{Context, Result, ensure};
use glam::{DMat3, DMat4, DVec3, Quat, Vec3};
use image::{Rgba, RgbaImage};

use crate::mesh::{TexturedMesh, V3};
use crate::pixel_match::{View, to_view_space};
use rayon::prelude::*;

/// Slices the top of the model is cut into, and the share of its height they cover.
const SLICES: usize = 48;
const BAND: f32 = 0.4;
const MIN_SLICE_POINTS: usize = 12;
/// A slice this much wider than the narrowest one below the head is the shoulders (or a collar).
const SHOULDER_RATIO: f32 = 1.6;
/// The crop round the head's pixels, as a share of its size; shifted down a little (chin and
/// neck matter more than air above the hair).
pub const CROP_PAD: f64 = 1.3;
pub const CROP_DROP: f64 = 0.05;
/// How far below the neck the new head's own neck reaches into the body, as a share of the head's height.
pub const OVERLAP: f32 = 0.12;
/// Above the cut, the new head's neck turns from the body's neck outline back to its own over this share of the
/// head's height; below it, it tucks into the body's neck at [`TUCK`] of the body's radius.
pub const NECK_BLEND: f32 = 0.08;
pub const TUCK: f32 = 0.9;
/// Directions round the neck its outline is measured in, and the slab (share of the head's height) measured.
const NECK_BINS: usize = 36;
const NECK_SLAB: f32 = 0.03;
/// Below the cut, the head's pieces outside its neck that lie within this share of the head's height of the body's
/// surface, or lie flat (their normal within ~45° of up or down; hair hangs), are the shoulders and collar its crop
/// showed, built as a ragged sheet; the body has its own there.
pub const ON_BODY: f32 = 0.06;
pub const FLAT: f32 = 0.7;
pub const SKIN_NEAR: f32 = 1.15;
pub const SKIN_FAR: f32 = 1.4;
/// The head's neck, cut along the body's cut, is what lies within this many times the body's neck outline.
pub const NECK_REACH: f32 = 1.25;
/// Gaps in a cut ring (a triangle the cut didn't take) up to this share of the neck's radius are bridged.
pub const NECK_GAP: f32 = 0.35;

/// Where the head starts: the neck's height and the top of the head.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeadCut {
    pub neck: f32,
    pub top: f32,
}

/// The neck: the narrowest slice (in x) below the head's widest part and above the shoulders, in
/// the top 40 % of the model. None when the outline never narrows (a hood, a helmet on a cape).
pub fn neck_cut(positions: &[V3]) -> Option<HeadCut> {
    let (lo, hi) = positions.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), p| (lo.min(p[1]), hi.max(p[1])));
    let h = hi - lo;
    if h <= 0.0 {
        return None;
    }
    let step = h * BAND / SLICES as f32;
    let mut xs: Vec<Vec<f32>> = vec![Vec::new(); SLICES];
    for p in positions {
        let k = ((hi - p[1]) / step) as usize;
        if k < SLICES {
            xs[k].push(p[0]);
        }
    }
    // Width per slice, from the top down (2nd to 98th percentile, so a stray vertex doesn't count).
    let width: Vec<Option<f32>> = xs
        .iter_mut()
        .map(|v| {
            if v.len() < MIN_SLICE_POINTS {
                return None;
            }
            v.sort_by(f32::total_cmp);
            let at = |q: f32| v[((v.len() - 1) as f32 * q) as usize];
            Some(at(0.98) - at(0.02))
        })
        .collect();
    // From the top: the head widens until the outline clearly narrows; that is where the neck starts.
    let mut head_w = 0.0f32;
    let mut start = None;
    for (k, w) in width.iter().enumerate() {
        let Some(w) = *w else { continue };
        if w > head_w {
            head_w = w;
        } else if w < head_w * 0.8 {
            start = Some(k);
            break;
        }
    }
    // Then the narrowest slice before the outline widens past the shoulders' ratio.
    let mut best: Option<(usize, f32)> = None;
    for (k, w) in width.iter().enumerate().skip(start?) {
        let Some(w) = *w else { continue };
        match best {
            Some((_, b)) if w > b * SHOULDER_RATIO => break,
            Some((_, b)) if w >= b => {}
            _ => best = Some((k, w)),
        }
    }
    let (k, neck_w) = best?;
    // A real neck is clearly narrower than the head.
    if neck_w > head_w * 0.85 {
        return None;
    }
    Some(HeadCut { neck: hi - (k as f32 + 0.5) * step, top: hi })
}

/// The pixel box (x0, y0, x1, y1) of the vertices above `neck` seen through `view`.
pub fn head_box(positions: &[V3], neck: f32, view: &View, mesh_scale: f64) -> Option<[f64; 4]> {
    let w2c = view.cam_to_world.inverse();
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut any = false;
    for p in positions.iter().filter(|p| p[1] > neck) {
        let (x, y, d) = view.project_cam(w2c.transform_point3(to_view_space(*p, mesh_scale)));
        if d <= 0.0 {
            continue;
        }
        b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
        any = true;
    }
    any.then_some(b)
}

/// A square crop (x0, y0, side) round `b`, padded, shifted down a little and kept inside a
/// `width`×`height` picture.
pub fn crop_square(b: [f64; 4], width: u32, height: u32) -> (u32, u32, u32) {
    let side = ((b[2] - b[0]).max(b[3] - b[1]) * CROP_PAD).round().max(16.0).min(width.min(height) as f64);
    let cx = (b[0] + b[2]) / 2.0;
    let cy = (b[1] + b[3]) / 2.0 + side * CROP_DROP;
    let x0 = (cx - side / 2.0).round().clamp(0.0, width as f64 - side);
    let y0 = (cy - side / 2.0).round().clamp(0.0, height as f64 - side);
    (x0 as u32, y0 as u32, side as u32)
}

/// A uniform scale, a turn and an offset (model units): `p' = R·p · scale + offset`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Graft {
    pub scale: f32,
    pub offset: V3,
    /// The turn as a quaternion (x, y, z, w); none is (0, 0, 0, 1).
    pub rotation: [f32; 4],
}

impl Graft {
    pub const NONE: Graft = Graft { scale: 1.0, offset: [0.0; 3], rotation: [0.0, 0.0, 0.0, 1.0] };

    pub fn quat(&self) -> Quat {
        Quat::from_array(self.rotation).normalize()
    }

    pub fn apply(&self, p: V3) -> V3 {
        (self.quat() * Vec3::from(p) * self.scale + Vec3::from(self.offset)).to_array()
    }

    /// A normal turned with the head.
    pub fn turn(&self, n: V3) -> V3 {
        (self.quat() * Vec3::from(n)).to_array()
    }

    /// `next` after `self`.
    pub fn then(&self, next: &Graft) -> Graft {
        let o = next.quat() * Vec3::from(self.offset) * next.scale + Vec3::from(next.offset);
        Graft { scale: self.scale * next.scale, offset: o.to_array(), rotation: (next.quat() * self.quat()).normalize().to_array() }
    }

    /// The turn in degrees.
    pub fn degrees(&self) -> f32 {
        self.quat().to_axis_angle().1.to_degrees()
    }

    /// A camera of the new head's pictures, moved with it, in the body's view space: views
    /// project the moved head exactly as the original camera saw the head.
    pub fn camera(&self, cam_to_world: DMat4, head_mesh_scale: f64, body_mesh_scale: f64) -> DMat4 {
        let o = to_view_space(self.offset, body_mesh_scale);
        // View space is (x, −z, y) of the model's: the turn in it is A·R·Aᵀ.
        let a = DMat3::from_cols(DVec3::X, DVec3::Z, -DVec3::Y);
        let r = a * DMat3::from_quat(self.quat().as_dquat()) * a.transpose();
        DMat4::from_translation(o)
            * DMat4::from_scale(DVec3::splat(self.scale as f64 * head_mesh_scale / body_mesh_scale))
            * DMat4::from_mat3(r)
            * cam_to_world
    }
}

fn head_bounds(positions: &[V3], neck: f32) -> Option<(V3, V3)> {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for p in positions.iter().filter(|p| p[1] > neck) {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
        any = true;
    }
    any.then_some((lo, hi))
}

/// The move putting the new head (above its own `head_neck`) onto the body's head (above `body_neck`):
/// the same height above the neck, the same centre in x and z, the necks at one height.
pub fn place_on(body: &[V3], body_neck: f32, head: &[V3], head_neck: f32) -> Option<Graft> {
    let (blo, bhi) = head_bounds(body, body_neck)?;
    let (hlo, hhi) = head_bounds(head, head_neck)?;
    let hh = hhi[1] - head_neck;
    if hh <= 0.0 {
        return None;
    }
    let scale = (bhi[1] - body_neck) / hh;
    let c = |lo: V3, hi: V3, k: usize| (lo[k] + hi[k]) * 0.5;
    Some(Graft {
        scale,
        offset: [c(blo, bhi, 0) - c(hlo, hhi, 0) * scale, body_neck - head_neck * scale, c(blo, bhi, 2) - c(hlo, hhi, 2) * scale],
        rotation: Graft::NONE.rotation,
    })
}

/// A neck's outline at one height: its centre in x and z, and its radius in each of [`NECK_BINS`] directions: the
/// innermost surface in a thin slab (hair hanging round the neck lies outside it; the 10th percentile, so a stray
/// vertex doesn't count). Directions without one take their neighbours'.
#[derive(Debug, Clone)]
struct NeckOutline {
    centre: [f32; 2],
    radius: Vec<f32>,
}

fn bin_of(dx: f32, dz: f32) -> usize {
    let a = dz.atan2(dx).rem_euclid(std::f32::consts::TAU);
    ((a / std::f32::consts::TAU * NECK_BINS as f32) as usize).min(NECK_BINS - 1)
}

impl NeckOutline {
    fn at(positions: &[V3], y: f32, slab: f32) -> Option<Self> {
        let ring: Vec<&V3> = positions.iter().filter(|p| (p[1] - y).abs() <= slab).collect();
        if ring.len() < MIN_SLICE_POINTS {
            return None;
        }
        // The centre: of the inner half of the points round their mean (hair to one side mustn't pull it).
        let mean = |pts: &[&V3]| {
            let n = pts.len().max(1) as f32;
            [pts.iter().map(|p| p[0]).sum::<f32>() / n, pts.iter().map(|p| p[2]).sum::<f32>() / n]
        };
        let m0 = mean(&ring);
        let mut by_dist: Vec<(f32, &V3)> = ring.iter().map(|p| ((p[0] - m0[0]).powi(2) + (p[2] - m0[1]).powi(2), *p)).collect();
        by_dist.sort_by(|a, b| a.0.total_cmp(&b.0));
        let inner: Vec<&V3> = by_dist.iter().take(by_dist.len().div_ceil(2)).map(|(_, p)| *p).collect();
        let (lo, hi) = inner.iter().fold(([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]), |(lo, hi), p| {
            ([lo[0].min(p[0]), lo[1].min(p[2])], [hi[0].max(p[0]), hi[1].max(p[2])])
        });
        let centre = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5];
        let mut per_bin: Vec<Vec<f32>> = vec![Vec::new(); NECK_BINS];
        for p in ring {
            let (dx, dz) = (p[0] - centre[0], p[2] - centre[1]);
            per_bin[bin_of(dx, dz)].push((dx * dx + dz * dz).sqrt());
        }
        let mut radius: Vec<f32> = per_bin
            .iter_mut()
            .map(|r| {
                r.sort_by(f32::total_cmp);
                r.get(r.len() / 10).copied().unwrap_or(0.0)
            })
            .collect();
        // Fill empty directions from the nearest filled ones on either side.
        let filled: Vec<usize> = (0..NECK_BINS).filter(|&b| radius[b] > 0.0).collect();
        if filled.len() < NECK_BINS / 4 {
            return None;
        }
        let r = radius.clone();
        for (b, out) in radius.iter_mut().enumerate().filter(|(b, _)| r[*b] <= 0.0) {
            let dist = |f: usize| (f + NECK_BINS - b) % NECK_BINS;
            let next = *filled.iter().min_by_key(|&&f| dist(f)).unwrap();
            let prev = *filled.iter().min_by_key(|&&f| (b + NECK_BINS - f) % NECK_BINS).unwrap();
            let (dn, dp) = (dist(next) as f32, ((b + NECK_BINS - prev) % NECK_BINS) as f32);
            *out = (r[next] * dp + r[prev] * dn) / (dn + dp);
        }
        Some(Self { centre, radius })
    }

    fn radius_towards(&self, dx: f32, dz: f32) -> f32 {
        self.radius[bin_of(dx, dz)]
    }
}

/// Fit the moved head's neck to the body's (docs/props-and-painting.md#hero-face): at
/// the cut its outline becomes the body's, direction by direction, so the two meet without a gap or a step; above,
/// it turns back to its own shape over [`NECK_BLEND`] of the head's height; below, where it reaches into the body,
/// it is pulled in to [`TUCK`] of the body's radius. Only the neck's own surface moves: what lies well outside it
/// (hair hanging round the neck, a collar) is left as it is, fading out between [`SKIN_NEAR`] and [`SKIN_FAR`] times
/// the neck's radius. Returns, per vertex, whether it belongs to the neck (false for what lies outside it below the
/// cut: hair, a collar), or None when either neck's outline couldn't be measured (nothing moved).
pub fn fit_neck(head: &mut [V3], body: &[V3], cut: HeadCut) -> Option<Vec<bool>> {
    let hh = (cut.top - cut.neck).max(1e-6);
    let slab = NECK_SLAB * hh;
    let b = NeckOutline::at(body, cut.neck - slab, slab)?;
    let h = NeckOutline::at(head, cut.neck, slab)?;
    let blend = NECK_BLEND * hh;
    let mut neck = vec![true; head.len()];
    for (p, is_neck) in head.iter_mut().zip(neck.iter_mut()).filter(|(p, _)| p[1] < cut.neck + blend) {
        let (dx, dz) = (p[0] - h.centre[0], p[2] - h.centre[1]);
        let r = (dx * dx + dz * dz).sqrt();
        let own = h.radius_towards(dx, dz).max(1e-6);
        let target = b.radius_towards(dx, dz);
        let skin = ((SKIN_FAR - r / own) / (SKIN_FAR - SKIN_NEAR)).clamp(0.0, 1.0);
        // Below the cut only what is wholly on the neck counts as neck; the rest is hair or a collar.
        *is_neck = p[1] >= cut.neck || skin >= 1.0;
        if skin <= 0.0 {
            continue;
        }
        // Above the cut: from the body's outline (w = 1) to the head's own (w = 0); below it, tucked inside.
        let (w, scale_to) = if p[1] >= cut.neck {
            let t = (p[1] - cut.neck) / blend;
            (1.0 - t * t * (3.0 - 2.0 * t), target)
        } else {
            let t = ((cut.neck - p[1]) / (0.3 * OVERLAP * hh)).min(1.0);
            (1.0, target * (1.0 - (1.0 - TUCK) * t))
        };
        let fitted = if p[1] >= cut.neck { r * scale_to / own } else { (r * scale_to / own).min(scale_to) };
        let w = w * skin;
        let new_r = r + (fitted - r) * w;
        let cx = h.centre[0] + (b.centre[0] - h.centre[0]) * w;
        let cz = h.centre[1] + (b.centre[1] - h.centre[1]) * w;
        let (ux, uz) = if r > 1e-9 { (dx / r, dz / r) } else { (0.0, 0.0) };
        p[0] = cx + ux * new_r;
        p[2] = cz + uz * new_r;
    }
    Some(neck)
}

/// A mesh cut along a level: what was kept, and the cut's own edges (pairs of new corners on the level).
struct Clipped {
    pos: Vec<V3>,
    nrm: Vec<V3>,
    uv: Vec<[f32; 2]>,
    tris: Vec<[u32; 3]>,
    ring: Vec<[u32; 2]>,
}

/// The triangles `select` picks, cut along the level `y` (new corners interpolated), the part below it kept
/// (`keep_below`) or the part above; the triangles it doesn't pick are kept whole.
fn clip(
    pos: &[V3],
    nrm: &[V3],
    uv: &[[f32; 2]],
    tris: &[[u32; 3]],
    y: f32,
    keep_below: bool,
    select: &dyn Fn(&[u32; 3]) -> bool,
) -> Clipped {
    let (mut pos, mut nrm, mut uv) = (pos.to_vec(), nrm.to_vec(), uv.to_vec());
    let mut out = Vec::new();
    let mut ring = Vec::new();
    let mut cuts: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
    let mut cut_at = |a: u32, b: u32, pos: &mut Vec<V3>, nrm: &mut Vec<V3>, uv: &mut Vec<[f32; 2]>| -> u32 {
        let key = (a.min(b), a.max(b));
        if let Some(&i) = cuts.get(&key) {
            return i;
        }
        let (pa, pb) = (pos[key.0 as usize], pos[key.1 as usize]);
        let t = ((y - pa[1]) / (pb[1] - pa[1])).clamp(0.0, 1.0);
        let lerp3 = |a: V3, b: V3| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
        let n = lerp3(nrm[key.0 as usize], nrm[key.1 as usize]);
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
        let (ua, ub) = (uv[key.0 as usize], uv[key.1 as usize]);
        let mut p = lerp3(pa, pb);
        p[1] = y;
        pos.push(p);
        nrm.push([n[0] / len, n[1] / len, n[2] / len]);
        uv.push([ua[0] + (ub[0] - ua[0]) * t, ua[1] + (ub[1] - ua[1]) * t]);
        let i = pos.len() as u32 - 1;
        cuts.insert(key, i);
        i
    };
    for t in tris {
        if !select(t) {
            out.push(*t);
            continue;
        }
        let inside = t.map(|i| (pos[i as usize][1] < y) == keep_below);
        match inside.iter().filter(|u| **u).count() {
            3 => out.push(*t),
            0 => {}
            n => {
                // Rotate so the odd corner out comes first, keeping the winding.
                let k = (0..3).find(|&k| inside[k] == (n == 1)).unwrap();
                let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                let ab = cut_at(a, b, &mut pos, &mut nrm, &mut uv);
                let ac = cut_at(a, c, &mut pos, &mut nrm, &mut uv);
                if n == 1 {
                    out.push([a, ab, ac]);
                } else {
                    out.push([ab, b, c]);
                    out.push([ab, c, ac]);
                }
                ring.push([ab, ac]);
            }
        }
    }
    Clipped { pos, nrm, uv, tris: out, ring }
}

/// The body's triangles below `y`, the ones crossing it cut along it (new corners interpolated), so the body ends
/// in a clean ring at the neck instead of a ragged edge of whole triangles.
fn below(m: &TexturedMesh, y: f32) -> (Vec<V3>, Vec<V3>, Vec<[f32; 2]>, Vec<[u32; 3]>, Vec<[u32; 2]>) {
    let c = clip(&m.positions, &m.normals, &m.uvs, &m.triangles, y, true, &|_| true);
    (c.pos, c.nrm, c.uv, c.tris, c.ring)
}

/// Closed loops of cut edges (corners split for the texture joined), open chains joined across gaps up to `gap`: per
/// loop, one corner index per point in order.
fn loops(pos: &[V3], edges: &[[u32; 2]], gap: f32) -> Vec<Vec<u32>> {
    use std::collections::{HashMap, HashSet};
    let mut next: HashMap<[i64; 3], Vec<[i64; 3]>> = HashMap::new();
    let mut rep: HashMap<[i64; 3], u32> = HashMap::new();
    for e in edges {
        let (ka, kb) = (weld_key(pos[e[0] as usize]), weld_key(pos[e[1] as usize]));
        if ka == kb {
            continue;
        }
        rep.entry(ka).or_insert(e[0]);
        rep.entry(kb).or_insert(e[1]);
        next.entry(ka).or_default().push(kb);
        next.entry(kb).or_default().push(ka);
    }
    // Chains: walks along unused edges, from the open ends first, then round what is left (closed loops).
    let mut used: HashSet<([i64; 3], [i64; 3])> = HashSet::new();
    let mut keys: Vec<[i64; 3]> = next.keys().copied().collect();
    keys.sort();
    keys.sort_by_key(|k| next[k].len() != 1);
    let mut chains: Vec<(Vec<[i64; 3]>, bool)> = Vec::new();
    for start in keys {
        let mut path = vec![start];
        let mut cur = start;
        let mut closed = false;
        while let Some(&k) = next[&cur].iter().find(|k| !used.contains(&(cur, **k)) && !used.contains(&(**k, cur))) {
            used.insert((cur, k));
            if k == start {
                closed = true;
                break;
            }
            path.push(k);
            cur = k;
        }
        if path.len() >= 2 {
            chains.push((path, closed));
        }
    }
    // Open chains joined end to end across gaps up to `gap` (where the cut missed a triangle), nearest first.
    let at = |k: &[i64; 3]| Vec3::from(pos[rep[k] as usize]);
    loop {
        let open: Vec<usize> = (0..chains.len()).filter(|&i| !chains[i].1).collect();
        let mut best: Option<(f32, usize, usize, bool)> = None;
        for &i in &open {
            let end = at(chains[i].0.last().unwrap());
            for &j in &open {
                let (s, e) = (at(&chains[j].0[0]), at(chains[j].0.last().unwrap()));
                // i's end to j's start, or to j's end (j reversed); i to itself closes it.
                for (d, rev) in [(end.distance(s), false), (end.distance(e), true)] {
                    if (i != j || !rev) && d <= gap && best.is_none_or(|b| d < b.0) {
                        best = Some((d, i, j, rev));
                    }
                }
            }
        }
        let Some((_, i, j, rev)) = best else { break };
        if i == j {
            chains[i].1 = true;
            continue;
        }
        let mut tail = std::mem::take(&mut chains[j].0);
        if rev {
            tail.reverse();
        }
        chains[i].0.extend(tail);
        chains.remove(j);
    }
    chains.into_iter().filter(|(c, closed)| *closed && c.len() >= 3).map(|(c, _)| c.iter().map(|k| rep[k]).collect()).collect()
}

/// The loop round the neck: of the loops that go round `centre` (in x and z) once with their normals pointing out, the
/// one nearest `radius` on average.
fn neck_loop(pos: &[V3], nrm: &[V3], loops: &[Vec<u32>], centre: [f32; 2], radius: f32) -> Option<Vec<u32>> {
    let angle = |i: u32| (pos[i as usize][2] - centre[1]).atan2(pos[i as usize][0] - centre[0]);
    loops
        .iter()
        .filter_map(|l| {
            let mut turn = 0.0f32;
            for k in 0..l.len() {
                let d = angle(l[(k + 1) % l.len()]) - angle(l[k]);
                turn += (d + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            }
            if (turn.abs() - std::f32::consts::TAU).abs() > 0.5 {
                return None;
            }
            // The outer skin (a neck can have an inner wall too): its normals point away from the centre.
            let out: f32 = l
                .iter()
                .map(|&i| {
                    let (p, n) = (pos[i as usize], nrm[i as usize]);
                    n[0] * (p[0] - centre[0]) + n[2] * (p[2] - centre[1])
                })
                .sum();
            if out <= 0.0 {
                return None;
            }
            let r = l.iter().map(|&i| (pos[i as usize][0] - centre[0]).hypot(pos[i as usize][2] - centre[1])).sum::<f32>() / l.len() as f32;
            Some(((r - radius).abs(), l))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, l)| {
            // Counter-clockwise round the centre (seen from above: increasing angle).
            let mut area = 0.0f32;
            for k in 0..l.len() {
                let (p, q) = (pos[l[k] as usize], pos[l[(k + 1) % l.len()] as usize]);
                area += (p[0] - centre[0]) * (q[2] - centre[1]) - (q[0] - centre[0]) * (p[2] - centre[1]);
            }
            let mut l = l.clone();
            if area < 0.0 {
                l.reverse();
            }
            l
        })
}

/// A strip of triangles joining two loops round the same centre (both counter-clockwise): each step goes on along
/// the loop whose next point comes first by angle. Indices are into `a` (0..) then `b` (a.len()..).
fn zip_loops(a: &[V3], b: &[V3], centre: [f32; 2]) -> Vec<[u32; 3]> {
    let angle = |p: V3| (p[2] - centre[1]).atan2(p[0] - centre[0]);
    // Start both at the point nearest angle −π, unwrap the angles so they rise.
    let unwrap = |pts: &[V3]| -> (usize, Vec<f32>) {
        let start = (0..pts.len()).min_by(|&i, &j| angle(pts[i]).total_cmp(&angle(pts[j]))).unwrap_or(0);
        let mut out = Vec::with_capacity(pts.len() + 1);
        let mut prev = angle(pts[start]);
        let mut acc = prev;
        out.push(acc);
        for k in 1..=pts.len() {
            let a = angle(pts[(start + k) % pts.len()]);
            acc += (a - prev + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            prev = a;
            out.push(acc);
        }
        (start, out)
    };
    let ((sa, ta), (sb, tb)) = (unwrap(a), unwrap(b));
    let (na, nb) = (a.len(), b.len());
    let ia = |k: usize| ((sa + k) % na) as u32;
    let ib = |k: usize| (na + (sb + k) % nb) as u32;
    let (mut i, mut j) = (0usize, 0usize);
    let mut tris = Vec::with_capacity(na + nb);
    while i < na || j < nb {
        let step_a = j >= nb || (i < na && ta[i + 1] <= tb[j + 1]);
        if step_a {
            tris.push([ia(i), ia(i + 1), ib(j)]);
            i += 1;
        } else {
            tris.push([ia(i), ib(j + 1), ib(j)]);
            j += 1;
        }
    }
    tris
}
/// Positions as keys that join corners split for the texture (glTF repeats a vertex along UV seams).
fn weld_key(p: V3) -> [i64; 3] {
    p.map(|c| (c as f64 * 1e6).round() as i64)
}

/// The body's triangles less the scraps the cut leaves (shards at the collarbones): pieces not joined
/// to the rest that touch the cut and lie wholly above `reach`, where the new head's own neck and hair are (the tips
/// of hair hanging past the neck, a collar's edge). The biggest piece always stays; longer hair reaching lower too.
fn drop_cut_scraps(pos: &[V3], tris: Vec<[u32; 3]>, neck: f32, reach: f32) -> Vec<[u32; 3]> {
    let piece = pieces(pos, &tris);
    // Per piece: triangles, lowest point, whether it reaches the cut.
    let eps = (neck - reach).abs() * 1e-3;
    let mut stats: std::collections::HashMap<usize, (usize, f32, bool)> = std::collections::HashMap::new();
    for (t, &root) in tris.iter().zip(&piece) {
        let e = stats.entry(root).or_insert((0, f32::INFINITY, false));
        e.0 += 1;
        for &i in t {
            let y = pos[i as usize][1];
            e.1 = e.1.min(y);
            e.2 |= y >= neck - eps;
        }
    }
    let biggest = stats.iter().max_by_key(|(_, v)| v.0).map(|(k, _)| *k);
    tris.into_iter()
        .zip(piece)
        .filter(|(_, root)| {
            let (_, low, at_cut) = stats[root];
            Some(*root) == biggest || !(at_cut && low > reach)
        })
        .map(|(t, _)| t)
        .collect()
}

/// The head's triangles less its pieces that lie wholly below the cut (fragments of the sheet its crop's shoulders
/// made, cut loose from the rest); hair crossing the cut stays.
fn drop_low_pieces(pos: &[V3], tris: Vec<[u32; 3]>, neck: f32) -> Vec<[u32; 3]> {
    let piece = pieces(pos, &tris);
    let mut top: std::collections::HashMap<usize, f32> = std::collections::HashMap::new();
    for (t, &root) in tris.iter().zip(&piece) {
        let e = top.entry(root).or_insert(f32::NEG_INFINITY);
        *e = t.iter().fold(*e, |m, &i| m.max(pos[i as usize][1]));
    }
    tris.into_iter().zip(piece).filter(|(_, root)| top[root] >= neck).map(|(t, _)| t).collect()
}

/// Which connected piece each triangle belongs to (a root index; corners split for the texture joined).
fn pieces(pos: &[V3], tris: &[[u32; 3]]) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..pos.len()).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let union = |parent: &mut Vec<usize>, a: usize, b: usize| {
        let (ra, rb) = (find(parent, a), find(parent, b));
        if ra != rb {
            parent[ra] = rb;
        }
    };
    let mut first: std::collections::HashMap<[i64; 3], usize> = std::collections::HashMap::new();
    for (i, p) in pos.iter().enumerate() {
        let j = *first.entry(weld_key(*p)).or_insert(i);
        union(&mut parent, i, j);
    }
    for t in tris {
        union(&mut parent, t[0] as usize, t[1] as usize);
        union(&mut parent, t[0] as usize, t[2] as usize);
    }
    tris.iter().map(|t| find(&mut parent, t[0] as usize)).collect()
}

/// Which of `points` (only those with y in `band`) lie within `d` of a vertex of the triangles `tris` (a grid of
/// cells `d` wide holds the vertices).
fn on_surface(points: &[V3], pos: &[V3], tris: &[[u32; 3]], d: f32, band: (f32, f32)) -> Vec<bool> {
    let mut out = vec![false; points.len()];
    if d <= 0.0 {
        return out;
    }
    let cell = |p: V3| p.map(|c| (c / d).floor() as i64);
    let mut grid: std::collections::HashMap<[i64; 3], Vec<V3>> = std::collections::HashMap::new();
    let mut seen = vec![false; pos.len()];
    for &i in tris.iter().flatten() {
        let p = pos[i as usize];
        if !std::mem::replace(&mut seen[i as usize], true) && p[1] > band.0 - d && p[1] < band.1 + d {
            grid.entry(cell(p)).or_default().push(p);
        }
    }
    for (p, o) in points.iter().zip(out.iter_mut()).filter(|(p, _)| p[1] >= band.0 && p[1] < band.1) {
        let c = cell(*p);
        *o = (-1..=1).any(|x| {
            (-1..=1).any(|y| {
                (-1..=1).any(|z| {
                    grid.get(&[c[0] + x, c[1] + y, c[2] + z])
                        .is_some_and(|v| v.iter().any(|q| (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2) <= d * d))
                })
            })
        });
    }
    out
}

/// Vertex normals of `positions` from the triangles round each corner (area-weighted, corners split for the texture
/// joined), for the vertices `changed` marks; the others keep theirs.
fn renormal(positions: &[V3], triangles: &[[u32; 3]], normals: &mut [V3], changed: &[bool]) {
    let mut acc: std::collections::HashMap<[i64; 3], [f64; 3]> = std::collections::HashMap::new();
    for t in triangles.iter().filter(|t| t.iter().any(|&i| changed[i as usize])) {
        let [a, b, c] = t.map(|i| positions[i as usize].map(|v| v as f64));
        let (u, v) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
        let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        for &i in t {
            let e = acc.entry(weld_key(positions[i as usize])).or_insert([0.0; 3]);
            (0..3).for_each(|k| e[k] += n[k]);
        }
    }
    for (i, n) in normals.iter_mut().enumerate().filter(|(i, _)| changed[*i]) {
        if let Some(s) = acc.get(&weld_key(positions[i])) {
            let len = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
            if len > 1e-20 {
                *n = s.map(|v| (v / len) as f32);
            }
        }
    }
}

/// What [`graft`] made: the joined model, and whether the head's neck was stitched to the body's (else it reaches into it).
#[derive(Debug, Clone)]
pub struct Grafted {
    pub mesh: TexturedMesh,
    pub stitched: bool,
}

/// The body below the neck (cut cleanly along it, less the scraps the cut leaves) plus the new head moved by `g`, its
/// neck fitted to the body's with [`fit_neck`], cut along the same level and stitched to the body's ring with a thin
/// strip painted from the body's side; the head's hair hanging below the cut stays. Where no ring is found on either
/// side, the head's neck reaches [`OVERLAP`] × the head's height into the body's instead. One mesh with one texture:
/// the two atlases side by side.
pub fn graft(body: &TexturedMesh, body_cut: HeadCut, head: &TexturedMesh, g: Graft) -> Result<Grafted> {
    let (bb, hb) = (body.base_color.as_ref(), head.base_color.as_ref());
    ensure!(bb.is_some() && hb.is_some(), "both models need their paint");
    let (bb, hb) = (bb.unwrap(), hb.unwrap());
    let (w1, w2) = (bb.width(), hb.width());
    let hgt = bb.height().max(hb.height());
    let wt = (w1 + w2) as f32;
    let mut out = TexturedMesh { positions: vec![], normals: vec![], uvs: vec![], triangles: vec![], base_color: None, metal_rough: None };
    let mut take = |pos: &[V3],
                    nrm: &[V3],
                    uvs: &[[f32; 2]],
                    tris: &[[u32; 3]],
                    keep: &dyn Fn(&[u32; 3]) -> bool,
                    uv: &dyn Fn([f32; 2]) -> [f32; 2]| {
        let mut map = vec![u32::MAX; pos.len()];
        for t in tris.iter().filter(|t| keep(t)) {
            let nt = t.map(|i| {
                if map[i as usize] == u32::MAX {
                    map[i as usize] = out.positions.len() as u32;
                    out.positions.push(pos[i as usize]);
                    out.normals.push(nrm[i as usize]);
                    out.uvs.push(uv(uvs[i as usize]));
                }
                map[i as usize]
            });
            out.triangles.push(nt);
        }
    };
    let reach = body_cut.neck - OVERLAP * (body_cut.top - body_cut.neck);
    let (bpos, bnrm, buv, btris, bring) = below(body, body_cut.neck);
    let btris = drop_cut_scraps(&bpos, btris, body_cut.neck, reach);
    let body_uv = |u: [f32; 2]| [u[0] * w1 as f32 / wt, u[1] * bb.height() as f32 / hgt as f32];
    let head_uv = |u: [f32; 2]| [(w1 as f32 + u[0] * w2 as f32) / wt, u[1] * hb.height() as f32 / hgt as f32];
    take(&bpos, &bnrm, &buv, &btris, &|_| true, &body_uv);
    let placed: Vec<V3> = head.positions.iter().map(|&p| g.apply(p)).collect();
    let turned: Vec<V3> = head.normals.iter().map(|&n| g.turn(n)).collect();
    let mut moved = placed.clone();
    // Only the neck's surface is fitted. Below the cut the head's crop showed some shoulders and collar, built as a
    // ragged sheet over the body's own (the shards at the collarbones): what of it lies on the body goes. Hair
    // hanging free stays: it covers the ends of the body's hair the cut leaves (dropping all of it left a flat line).
    let fitted = fit_neck(&mut moved, &body.positions, body_cut);
    let neck = fitted.clone().unwrap_or_else(|| vec![true; moved.len()]);
    let hh = body_cut.top - body_cut.neck;
    let near = on_surface(&moved, &bpos, &btris, ON_BODY * hh, (reach - ON_BODY * hh, body_cut.neck));
    let shoulder: Vec<bool> =
        (0..moved.len()).map(|i| !neck[i] && moved[i][1] < body_cut.neck && (near[i] || turned[i][1].abs() > FLAT)).collect();
    // The fitted neck's shading follows its new shape (its old normals drew a line at the cut).
    let changed: Vec<bool> = moved.iter().zip(&placed).map(|(a, b)| a != b).collect();
    let mut head_normals = turned;
    renormal(&moved, &head.triangles, &mut head_normals, &changed);
    // The head's neck cut along the body's cut too, the two rings stitched with a thin strip: one surface, where an
    // overlap tucked inside the body showed as a zigzag of two skins at the cut. Without a ring on either side (no neck
    // fit, a neck the cut misses) the head's neck reaches into the body's as before.
    let slab = NECK_SLAB * hh;
    let outline = NeckOutline::at(&body.positions, body_cut.neck - slab, slab);
    let hc = if let (Some(_), Some(o)) = (&fitted, &outline) {
        // The neck's triangles: their centres within [`NECK_REACH`] of the body's neck outline (hair round it lies further out).
        let on_neck = |t: &[u32; 3]| {
            let p = t.iter().fold([0.0f32; 3], |s, &i| std::array::from_fn(|k| s[k] + moved[i as usize][k] / 3.0));
            let (dx, dz) = (p[0] - o.centre[0], p[2] - o.centre[1]);
            (dx * dx + dz * dz).sqrt() <= NECK_REACH * o.radius_towards(dx, dz)
        };
        clip(&moved, &head_normals, &head.uvs, &head.triangles, body_cut.neck, false, &on_neck)
    } else {
        Clipped { pos: moved.clone(), nrm: head_normals.clone(), uv: head.uvs.clone(), tris: head.triangles.clone(), ring: vec![] }
    };
    let is_shoulder = |i: u32| shoulder.get(i as usize).copied().unwrap_or(false);
    let centre_y = |t: &[u32; 3]| t.iter().map(|&i| hc.pos[i as usize][1]).sum::<f32>() / 3.0;
    let keep_head = |tris: &[[u32; 3]]| -> Vec<[u32; 3]> {
        let kept: Vec<[u32; 3]> =
            tris.iter().filter(|t| centre_y(t) > reach && t.iter().filter(|&&i| is_shoulder(i)).count() < 2).copied().collect();
        drop_low_pieces(&hc.pos, kept, body_cut.neck)
    };
    let used = |n: usize, tris: &[[u32; 3]]| {
        let mut u = vec![false; n];
        tris.iter().flatten().for_each(|&i| u[i as usize] = true);
        u
    };
    let strip = outline.as_ref().and_then(|o| {
        let radius = o.radius.iter().sum::<f32>() / o.radius.len() as f32;
        let gap = NECK_GAP * radius;
        let kept = keep_head(&hc.tris);
        let (bu, hu) = (used(bpos.len(), &btris), used(hc.pos.len(), &kept));
        let bring: Vec<[u32; 2]> = bring.iter().filter(|e| bu[e[0] as usize] && bu[e[1] as usize]).copied().collect();
        let hring: Vec<[u32; 2]> = hc.ring.iter().filter(|e| hu[e[0] as usize] && hu[e[1] as usize]).copied().collect();
        let a = neck_loop(&bpos, &bnrm, &loops(&bpos, &bring, gap), o.centre, radius)?;
        let b = neck_loop(&hc.pos, &hc.nrm, &loops(&hc.pos, &hring, gap), o.centre, radius)?;
        Some((kept, a, b, o.centre))
    });
    match &strip {
        Some((kept, _, _, _)) => take(&hc.pos, &hc.nrm, &hc.uv, kept, &|_| true, &head_uv),
        None => {
            let kept = keep_head(&head.triangles);
            take(&moved, &head_normals, &head.uvs, &kept, &|_| true, &head_uv);
        }
    }
    let stitched = strip.is_some();
    if let Some((_, a, b, centre)) = strip {
        // The strip's paint is the body's at its ring (each head-ring point takes its nearest body-ring point's).
        let (pa, pb): (Vec<V3>, Vec<V3>) = (a.iter().map(|&i| bpos[i as usize]).collect(), b.iter().map(|&i| hc.pos[i as usize]).collect());
        let base = out.positions.len() as u32;
        for &i in &a {
            out.positions.push(bpos[i as usize]);
            out.normals.push(bnrm[i as usize]);
            out.uvs.push(body_uv(buv[i as usize]));
        }
        for (k, &i) in b.iter().enumerate() {
            let p = pb[k];
            let nearest = (0..pa.len())
                .min_by(|&x, &y| {
                    let d = |q: V3| (q[0] - p[0]).powi(2) + (q[2] - p[2]).powi(2);
                    d(pa[x]).total_cmp(&d(pa[y]))
                })
                .unwrap_or(0);
            out.positions.push(p);
            out.normals.push(hc.nrm[i as usize]);
            out.uvs.push(body_uv(buv[a[nearest] as usize]));
        }
        for t in zip_loops(&pa, &pb, centre) {
            let [p, q, r] = t.map(|i| Vec3::from(out.positions[(base + i) as usize]));
            let n = (q - p).cross(r - p);
            let c = (p + q + r) / 3.0;
            let outward = Vec3::new(c.x - centre[0], 0.0, c.z - centre[1]);
            let t = t.map(|i| base + i);
            out.triangles.push(if n.dot(outward) < 0.0 { [t[0], t[2], t[1]] } else { t });
        }
    }
    ensure!(!out.triangles.is_empty(), "nothing left after the graft");
    let side_by_side = |a: &RgbaImage, b: &RgbaImage| {
        let mut img = RgbaImage::from_pixel(w1 + w2, hgt, Rgba([0, 0, 0, 255]));
        if a.width() == w1 {
            image::imageops::replace(&mut img, a, 0, 0);
        } else {
            image::imageops::replace(&mut img, &image::imageops::resize(a, w1, a.height(), image::imageops::FilterType::Triangle), 0, 0);
        }
        if b.width() == w2 {
            image::imageops::replace(&mut img, b, w1 as i64, 0);
        } else {
            image::imageops::replace(
                &mut img,
                &image::imageops::resize(b, w2, b.height(), image::imageops::FilterType::Triangle),
                w1 as i64,
                0,
            );
        }
        img
    };
    out.base_color = Some(side_by_side(bb, hb));
    // Metal-roughness: the same layout (a missing one reads as fully rough, not metal).
    let plain = |w: u32, h: u32| RgbaImage::from_pixel(w, h, Rgba([0, 255, 0, 255]));
    let mr1 = body
        .metal_rough
        .clone()
        .map(|m| image::imageops::resize(&m, w1, bb.height(), image::imageops::FilterType::Triangle))
        .unwrap_or_else(|| plain(w1, bb.height()));
    let mr2 = head
        .metal_rough
        .clone()
        .map(|m| image::imageops::resize(&m, w2, hb.height(), image::imageops::FilterType::Triangle))
        .unwrap_or_else(|| plain(w2, hb.height()));
    if body.metal_rough.is_some() || head.metal_rough.is_some() {
        out.metal_rough = Some(side_by_side(&mr1, &mr2));
    }
    Ok(Grafted { mesh: out, stitched })
}

/// Points of the new head [`fit_to_old_head`] uses at most, the share of closest pairs it keeps each round, and how
/// far it may turn (degrees) or scale (share) the placement before it is refused.
pub const FIT_SAMPLES: usize = 20_000;
pub const FIT_TRIM: f32 = 0.7;
pub const FIT_MAX_DEGREES: f32 = 15.0;
pub const FIT_MAX_SCALE: f32 = 0.15;
pub const FIT_ROUNDS: usize = 200;

/// How [`fit_to_old_head`] went: the placement it gives, the root-mean-square gap (model units, over the kept pairs)
/// before and after, and whether the fit was taken (false: refused, the placement stays as it was).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeadFit {
    pub graft: Graft,
    pub before: f32,
    pub after: f32,
    pub rounds: usize,
    pub taken: bool,
}

/// The scale, turn and offset taking `from` onto `to` best (least squares; Umeyama via Horn's quaternion).
fn similarity(from: &[Vec3], to: &[Vec3]) -> Option<Graft> {
    let n = from.len().min(to.len());
    if n < 3 {
        return None;
    }
    let mf = from[..n].iter().copied().sum::<Vec3>() / n as f32;
    let mt = to[..n].iter().copied().sum::<Vec3>() / n as f32;
    // m = Σ (t − mt)(f − mf)ᵀ, the matrix `unimate::nearest_rotation` takes.
    let mut m = glam::Mat3::ZERO;
    let mut spread = 0.0;
    for (f, t) in from[..n].iter().zip(&to[..n]) {
        let (a, b) = (*f - mf, *t - mt);
        m += glam::Mat3::from_cols(b * a.x, b * a.y, b * a.z);
        spread += a.length_squared();
    }
    if spread <= 1e-20 {
        return None;
    }
    let r = crate::unimate::nearest_rotation(m);
    let along: f32 = from[..n].iter().zip(&to[..n]).map(|(f, t)| (*t - mt).dot(r * (*f - mf))).sum();
    let s = along / spread;
    (s > 0.0).then(|| Graft { scale: s, offset: (mt - r * mf * s).to_array(), rotation: r.to_array() })
}

/// The new head, placed by `g`, fitted onto the old head's surface (the body's triangles above the neck) by ICP
/// with a scale: each round every sample point of the new head pairs with the closest point of the old surface,
/// the closest [`FIT_TRIM`] of the pairs are kept (the new hair needn't follow the old), and the best scale, turn
/// and offset for them are taken. Only the head above the band [`fit_neck`] reshapes takes part. Refused (the
/// placement `g` kept) when it would turn the head more than [`FIT_MAX_DEGREES`] or scale it more than
/// [`FIT_MAX_SCALE`], or when it doesn't close the gap.
pub fn fit_to_old_head(body: &TexturedMesh, cut: HeadCut, head: &[V3], g: Graft) -> Result<HeadFit> {
    let hh = (cut.top - cut.neck).max(1e-6);
    let old: Vec<[u32; 3]> =
        body.triangles.iter().filter(|t| t.iter().all(|&i| body.positions[i as usize][1] > cut.neck)).copied().collect();
    ensure!(old.len() >= 3, "the body has no head above the neck");
    let surface = crate::cleanup::Surface::new(&body.positions, &old)?;
    let above = cut.neck + NECK_BLEND * hh;
    let idx: Vec<usize> = (0..head.len()).filter(|&i| g.apply(head[i])[1] > above).collect();
    ensure!(idx.len() >= 100, "too little of the new head above the neck to fit");
    let step = idx.len().div_ceil(FIT_SAMPLES);
    let from: Vec<Vec3> = idx.iter().step_by(step).map(|&i| Vec3::from(head[i])).collect();

    let pairs = |g: &Graft| -> (Vec<Vec3>, Vec<Vec3>, f32) {
        let mut d: Vec<(f32, Vec3, Vec3)> = from
            .par_iter()
            .map(|&f| {
                let p = g.apply(f.to_array());
                let q = Vec3::from(surface.closest(p));
                (q.distance_squared(Vec3::from(p)), f, q)
            })
            .collect();
        d.sort_by(|a, b| a.0.total_cmp(&b.0));
        d.truncate(((d.len() as f32 * FIT_TRIM) as usize).max(3));
        let rms = (d.iter().map(|x| x.0 as f64).sum::<f64>() / d.len() as f64).sqrt() as f32;
        let (f, q) = d.into_iter().map(|x| (x.1, x.2)).unzip();
        (f, q, rms)
    };
    let (mut f, mut q, before) = pairs(&g);
    let mut cur = g;
    let mut rms = before;
    let mut rounds = 0;
    for _ in 0..FIT_ROUNDS {
        let Some(next) = similarity(&f, &q) else { break };
        let (nf, nq, nrms) = pairs(&next);
        rounds += 1;
        let done = nrms >= rms * (1.0 - 1e-4);
        if nrms <= rms {
            (cur, rms, f, q) = (next, nrms, nf, nq);
        }
        if done {
            break;
        }
    }
    let turn = (cur.quat() * g.quat().inverse()).to_axis_angle().1.to_degrees();
    let scale = cur.scale / g.scale;
    let taken = rms < before && turn <= FIT_MAX_DEGREES && (scale - 1.0).abs() <= FIT_MAX_SCALE;
    Ok(HeadFit { graft: if taken { cur } else { g }, before, after: if taken { rms } else { before }, rounds, taken })
}

/// How far (share of the head's height) the new head's surface may lie from the old head's and still take its
/// paint where its own picture didn't see it; the old paint fades out from half of that.
pub const OLD_REACH: f32 = 0.3;
/// Facing (normal · direction to the head's camera) from which the head keeps its own paint, fully from the second.
pub const SEEN_FACING: (f64, f64) = (0.05, 0.2);
/// A texel is in sight of the head's picture when within this share of the body's size of the nearest surface there
/// (Pixel Match's tolerance when it paints the body).
pub const SEEN_DEPTH: f64 = 0.004;
/// The shift taking the old paint towards the new head's colours is whole where the surface faces the head's camera at
/// more than −first and gone below −second (the back of the head).
pub const SHIFT_FADE: (f32, f32) = (0.2, 0.6);

/// What [`repaint_unseen`] did: shares of the new head's painted texels that kept their own paint (seen by the head's
/// picture), and that took the old head's.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct Repaint {
    pub seen: f32,
    pub from_old: f32,
}

/// How much of each texel the head's picture saw (0..1): in sight (nothing of the head in front of it), facing the
/// camera, inside the picture's cut-out. Unlike Pixel Match no band round edges is faded: the head's paint already
/// came from this picture, and only what it never showed is to be replaced.
fn seen_by(
    texels: &crate::pixel_match::Texels,
    view: &View,
    view_pos: &[DVec3],
    triangles: &[[u32; 3]],
    tolerance: f64,
    outward: f64,
) -> Vec<(f32, f32, [f32; 3])> {
    use crate::pixel_match::{sample, smoothstep, view_raster};
    let r = view_raster(view, view_pos, triangles);
    let w2c = view.cam_to_world.inverse();
    // Depths are in the camera's units, which the head's move may have scaled.
    let tol = tolerance * w2c.transform_vector3(DVec3::X).length();
    let (w, h) = (view.image.width(), view.image.height());
    let cam = view.position();
    texels
        .points
        .par_iter()
        .zip(&texels.normals)
        .map(|(&p, &n)| {
            let f = n.dot((cam - p).normalize_or_zero());
            let facing = if outward != 0.0 { f * outward } else { f.abs() };
            let (x, y, depth) = view.project_cam(w2c.transform_point3(p));
            if depth <= 0.0 || x < 0.0 || y < 0.0 || x >= w as f64 || y >= h as f64 {
                return (0.0, facing as f32, [0.0; 3]);
            }
            let (ix, iy) = (x as u32, y as u32);
            if depth > r.depth[(iy * w + ix) as usize] as f64 + tol {
                return (0.0, facing as f32, [0.0; 3]);
            }
            let c = sample(&view.image, x, y);
            let matte = view.image.get_pixel(ix, iy).0[3] as f64 / 255.0;
            (
                (smoothstep(facing, SEEN_FACING.0, SEEN_FACING.1) * smoothstep(matte, 0.3, 0.7)) as f32,
                facing as f32,
                [c[0] as f32, c[1] as f32, c[2] as f32],
            )
        })
        .collect()
}

/// Where the new head's own picture saw it, the head takes the picture's colours (Pixal3D's paint there is close to them,
/// but not under the hair, where it guessed); elsewhere (the back and the sides, which Pixal3D made up
/// from a front crop) it takes the old head's paint, which the body's build painted from all its views: the colour at
/// the closest point of the body's old head. Where the new surface strays from the old by more than [`OLD_REACH`],
/// the head keeps its own paint, colour-matched to the old head's.
///
/// `head` is already moved onto the body (model units); `head_view` is its picture with the camera moved with it, in
/// the body's view space (`body_scale`).
pub fn repaint_unseen(head: &mut TexturedMesh, head_view: &View, body: &TexturedMesh, cut: HeadCut, body_scale: f64) -> Result<Repaint> {
    use crate::pixel_match::{PaintMesh, Texels, fit_colour_match, sample};
    let hh = (cut.top - cut.neck).max(1e-6);
    let old_paint = body.base_color.as_ref().context("the body has no paint")?;
    let own_paint = head.base_color.as_mut().context("the new head has no paint")?;
    ensure!(own_paint.width() == own_paint.height(), "the new head's paint isn't square");
    let size = own_paint.width();
    let mesh = PaintMesh { positions: &head.positions, normals: &head.normals, uvs: &head.uvs, triangles: &head.triangles };
    let view_pos = mesh.view_positions(body_scale);
    let texels = Texels::new(&mesh, &view_pos, size);
    let body_size = size_of(&body.positions) as f64 / body_scale;
    let looked = seen_by(&texels, head_view, &view_pos, &head.triangles, SEEN_DEPTH * body_size, mesh.outward_sign());
    let seen: Vec<f32> = looked.iter().map(|x| x.0).collect();
    let facing: Vec<f32> = looked.iter().map(|x| x.1).collect();
    // The picture's own colours only where Pixel Match would trust it (facing it squarely, away from edges; its depth
    // tolerance and inner-edge step are shares of the painted mesh, here the body's size as when the body is painted):
    // at grazing angles and at the hair's edges it smears. The wider seen zone keeps the head's own paint.
    let d = crate::pixel_match::Settings::default();
    let ratio = body_size / (size_of(&head.positions) as f64 / body_scale);
    let s = crate::pixel_match::Settings {
        local_colour: false,
        align: false,
        depth_tolerance: d.depth_tolerance * ratio,
        inner_jump: d.inner_jump * ratio,
        ..d
    };
    let (trusted, _) = crate::pixel_match::view_weights(&texels, head_view, &view_pos, &head.triangles, &s, mesh.outward_sign());

    // The old head above the cut: below it is the neck's skin, whose colour the new hair's tips mustn't take.
    let old: Vec<[u32; 3]> =
        body.triangles.iter().filter(|t| t.iter().all(|&i| body.positions[i as usize][1] > cut.neck)).copied().collect();
    ensure!(old.len() >= 3, "the body has no head above the neck");
    let surface = crate::cleanup::Surface::new(&body.positions, &old)?;
    let reach = OLD_REACH * hh;
    let (ow, oh) = (old_paint.width() as f64, old_paint.height() as f64);
    // Per texel: its own colour, the old head's there, and how near the old surface is (1 near, 0 far).
    let found: Vec<([f32; 3], [f32; 3], f32)> = (0..texels.index.len())
        .into_par_iter()
        .map(|t| {
            let i = texels.index[t];
            let own = own_paint.get_pixel(i % size, i / size).0;
            let own = [own[0] as f32, own[1] as f32, own[2] as f32];
            let tri = head.triangles[texels.face[t] as usize];
            let b = texels.bary[t];
            let p = (0..3).fold(Vec3::ZERO, |s, k| s + Vec3::from(head.positions[tri[k] as usize]) * b[k]);
            let Some((q, f, w)) = surface.closest_on(p.to_array()) else { return (own, own, 0.0) };
            let ot = old[f as usize];
            let near = 1.0 - smooth((p.distance(Vec3::from(q)) - 0.5 * reach) / (0.5 * reach));
            let uv = (0..3).fold([0.0f64; 2], |s, k| {
                let u = body.uvs[ot[k] as usize];
                [s[0] + u[0] as f64 * w[k] as f64, s[1] + u[1] as f64 * w[k] as f64]
            });
            let c = sample(old_paint, uv[0] * ow, uv[1] * oh);
            (own, [c[0] as f32, c[1] as f32, c[2] as f32], near)
        })
        .collect();
    // The head's own paint where neither its picture nor the old head can stand in, matched to the old head's palette
    // (fitted where the old head is near and the picture didn't see).
    let own: Vec<[f32; 3]> = found.iter().map(|x| x.0).collect();
    let old_rgb: Vec<[f32; 3]> = found.iter().map(|x| x.1).collect();
    let trust_old: Vec<f32> = found.iter().zip(&seen).map(|(x, &w)| x.2 * (1.0 - w)).collect();
    let (gain, off) = fit_colour_match(&own, &old_rgb, &trust_old);
    // The old paint shifted towards the new head's colours, the gap measured where the picture saw both and spread
    // over the surface (the old skin is paler at the jaw than the new face it meets); the shift fades out towards the
    // back, which the picture's colours say nothing about.
    let trust_new: Vec<f32> = found.iter().zip(&seen).map(|(x, &w)| x.2 * w).collect();
    let shift = crate::pixel_match::local_colour_offset(&head.positions, &head.triangles, &texels, &old_rgb, &own, &trust_new)
        .unwrap_or_else(|| vec![[0.0; 3]; own.len()]);
    let (mut kept, mut taken) = (0usize, 0usize);
    for (t, ((own, old, near), &w)) in found.iter().zip(&seen).enumerate() {
        let w = w.clamp(0.0, 1.0);
        let wp = trusted[t].clamp(0.0, w);
        let fade = smooth((facing[t] + SHIFT_FADE.1) / (SHIFT_FADE.1 - SHIFT_FADE.0));
        let old: [f32; 3] = std::array::from_fn(|k| (old[k] + shift[t][k] * fade).clamp(0.0, 255.0));
        let matched: [f32; 3] = std::array::from_fn(|k| (own[k] * gain[k] + off[k]).clamp(0.0, 255.0));
        let elsewhere: [f32; 3] = std::array::from_fn(|k| old[k] * near + matched[k] * (1.0 - near));
        let i = texels.index[t];
        let px = own_paint.get_pixel_mut(i % size, i / size);
        for k in 0..3 {
            px.0[k] = (looked[t].2[k] * wp + own[k] * (w - wp) + elsewhere[k] * (1.0 - w)).round().clamp(0.0, 255.0) as u8;
        }
        kept += (w >= 0.5) as usize;
        taken += (w < 0.5 && *near >= 0.5) as usize;
    }
    // The gutter round each chart still holds the old paint, which texture filtering pulls in along the charts' edges.
    let mut covered = vec![false; (size * size) as usize];
    texels.index.iter().for_each(|&i| covered[i as usize] = true);
    fill_gutter(own_paint, &mut covered, GUTTER_PX);
    let n = texels.index.len().max(1) as f32;
    Ok(Repaint { seen: kept as f32 / n, from_old: taken as f32 / n })
}

/// Texels the repaint spreads into round each chart.
pub const GUTTER_PX: u32 = 4;

/// Grow the `covered` texels of `img` outwards by `rounds` texels: each uncovered texel next to covered ones takes
/// their mean.
fn fill_gutter(img: &mut RgbaImage, covered: &mut [bool], rounds: u32) {
    let (w, h) = (img.width() as i64, img.height() as i64);
    for _ in 0..rounds {
        let mut grown = Vec::new();
        for y in 0..h {
            for x in 0..w {
                if covered[(y * w + x) as usize] {
                    continue;
                }
                let (mut sum, mut n) = ([0u32; 3], 0u32);
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx >= 0 && ny >= 0 && nx < w && ny < h && covered[(ny * w + nx) as usize] {
                        let p = img.get_pixel(nx as u32, ny as u32).0;
                        (0..3).for_each(|k| sum[k] += p[k] as u32);
                        n += 1;
                    }
                }
                if n > 0 {
                    grown.push((x as u32, y as u32, sum.map(|s| (s / n) as u8)));
                }
            }
        }
        for (x, y, c) in grown {
            let p = img.get_pixel_mut(x, y);
            p.0[..3].copy_from_slice(&c);
            covered[(y as i64 * w + x as i64) as usize] = true;
        }
    }
}

/// The longest side of the points' bounding box.
fn size_of(points: &[V3]) -> f32 {
    let (lo, hi) = points.iter().fold(([f32::MAX; 3], [f32::MIN; 3]), |(lo, hi), p| {
        (std::array::from_fn(|k| lo[k].min(p[k])), std::array::from_fn(|k| hi[k].max(p[k])))
    });
    (0..3).map(|k| hi[k] - lo[k]).fold(0.0f32, f32::max).max(1e-6)
}

/// 0 below 0, 1 above 1, smooth between.
fn smooth(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A body picture with the head blanked out (alpha 0 inside the head's box and above the neck's
/// line), so Pixel Match leaves the head to the head's own sharper picture.
pub fn mask_head(img: &mut RgbaImage, head_px: [f64; 4], neck_row: f64) {
    let pad = (head_px[2] - head_px[0]) * 0.1;
    let (x0, x1) = ((head_px[0] - pad).floor().max(0.0) as u32, ((head_px[2] + pad).ceil() as u32).min(img.width()));
    let y1 = (neck_row.ceil().max(0.0) as u32).min(img.height());
    for y in 0..y1 {
        for x in x0..x1 {
            img.get_pixel_mut(x, y).0[3] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A figure of boxes: legs and body up to 1.4, a neck 0.1 wide to 1.5, a head 0.3 wide to 1.8.
    fn figure() -> Vec<V3> {
        let mut pts = Vec::new();
        let mut boxy = |x0: f32, x1: f32, y0: f32, y1: f32| {
            for i in 0..=20 {
                for j in 0..=10 {
                    let (x, y) = (x0 + (x1 - x0) * j as f32 / 10.0, y0 + (y1 - y0) * i as f32 / 20.0);
                    pts.push([x, y, 0.1]);
                    pts.push([x, y, -0.1]);
                }
            }
        };
        boxy(-0.3, 0.3, 0.0, 1.4);
        boxy(-0.05, 0.05, 1.4, 1.5);
        boxy(-0.15, 0.15, 1.5, 1.8);
        pts
    }

    #[test]
    fn the_neck_is_found_between_head_and_shoulders() {
        let cut = neck_cut(&figure()).expect("a neck");
        assert!((1.4..1.5).contains(&cut.neck), "{cut:?}");
        assert!((cut.top - 1.8).abs() < 1e-6);
        // A plain block has no neck.
        let block: Vec<V3> = (0..2000).map(|i| [((i % 10) as f32) * 0.05, (i / 10) as f32 * 0.01, 0.0]).collect();
        assert!(neck_cut(&block).is_none());
    }

    #[test]
    fn a_head_twice_as_big_lands_on_the_body() {
        let body = figure();
        let cut = neck_cut(&body).unwrap();
        // The same figure's head, scaled 2× and moved: the head model of a crop.
        let head: Vec<V3> = body.iter().map(|p| [p[0] * 2.0 + 5.0, p[1] * 2.0 - 1.0, p[2] * 2.0 + 0.3]).collect();
        let hcut = neck_cut(&head).unwrap();
        let g = place_on(&body, cut.neck, &head, hcut.neck).unwrap();
        assert!((g.scale - 0.5).abs() < 0.02, "{g:?}");
        let top = g.apply([5.0, 1.8 * 2.0 - 1.0, 0.3]);
        assert!(top[0].abs() < 1e-3 && (top[1] - 1.8).abs() < 0.02 && top[2].abs() < 1e-3, "{top:?}");
    }

    /// A ring of `n` points of radius `r(angle)` round (`cx`, `cz`) at each of the heights.
    fn tube(cx: f32, cz: f32, r: impl Fn(f32) -> f32, ys: &[f32]) -> Vec<V3> {
        let mut pts = Vec::new();
        for &y in ys {
            for k in 0..72 {
                let a = k as f32 / 72.0 * std::f32::consts::TAU;
                pts.push([cx + a.cos() * r(a), y, cz + a.sin() * r(a)]);
            }
        }
        pts
    }

    #[test]
    fn the_heads_neck_meets_the_bodys_and_tucks_in_below() {
        let ys: Vec<f32> = (0..=40).map(|i| 1.0 + i as f32 * 0.025).collect(); // 1.0 to 2.0
        let cut = HeadCut { neck: 1.5, top: 2.0 };
        // The body's neck: an ellipse round the origin, with hair hanging behind it (z < 0) to 1.4.
        let mut body = tube(0.0, 0.0, |a| 0.10 + 0.03 * a.cos().abs(), &ys);
        let hair_ys: Vec<f32> = ys.iter().copied().filter(|y| *y >= 1.4).collect();
        body.extend(tube(0.0, 0.0, |_| 0.25, &hair_ys).into_iter().filter(|p| p[2] < -0.1));
        // The head's neck: thinner and off-centre, with its own hair behind.
        let mut head = tube(0.02, -0.01, |_| 0.07, &ys);
        let skin = head.len();
        head.extend(tube(0.02, -0.01, |_| 0.22, &hair_ys).into_iter().filter(|p| p[2] < -0.1));
        // And a collar below the cut, well outside the neck.
        let collar = head.len();
        head.extend(tube(0.02, -0.01, |_| 0.2, &[1.45, 1.475]));
        let before = head.clone();
        let neck = fit_neck(&mut head, &body, cut).expect("both necks measured");
        assert!(neck[..skin].iter().all(|n| *n), "the neck is neck");
        // Hair and the collar below the cut aren't (the body has its own there); hair above it stays.
        assert!((skin..head.len()).all(|k| neck[k] == (before[k][1] >= cut.neck)), "only the neck reaches below the cut");
        let head = &head[..collar];
        let radius = |p: &V3| (p[0] * p[0] + p[2] * p[2]).sqrt();
        for (k, (p, q)) in head.iter().zip(&before).enumerate() {
            if k >= skin {
                assert_eq!(p, q, "hair round the neck stays as it is");
                continue;
            }
            let a = p[2].atan2(p[0]);
            let body_r = 0.10 + 0.03 * a.cos().abs();
            if (p[1] - cut.neck).abs() < 1e-4 {
                // At the cut: on the body's outline (within a direction's spread).
                assert!((radius(p) - body_r).abs() < 0.006, "at the cut {p:?}: {} vs {body_r}", radius(p));
            } else if p[1] < cut.neck {
                assert!(radius(p) <= body_r + 1e-3, "below the cut {p:?} pokes out: {} vs {body_r}", radius(p));
            } else if p[1] >= cut.neck + NECK_BLEND * 0.5 + 1e-4 {
                assert_eq!(p, q, "the head above the blend keeps its shape");
            }
        }
    }

    #[test]
    fn scraps_the_cut_leaves_go_and_the_rest_stays() {
        // Quads (two triangles each) as separate pieces: the body (big, from 0 to the cut at 1.0), a hair tip
        // touching the cut and ending above reach (0.9), a strand reaching below reach, a piece not at the cut.
        let mut pos = Vec::new();
        let mut tris = Vec::new();
        let mut quad = |y0: f32, y1: f32, x: f32, n: usize| {
            for k in 0..n {
                let b = pos.len() as u32;
                let (a, c) = (y0 + (y1 - y0) * k as f32 / n as f32, y0 + (y1 - y0) * (k + 1) as f32 / n as f32);
                pos.extend([[x, a, 0.0], [x + 0.1, a, 0.0], [x, c, 0.0], [x + 0.1, c, 0.0]]);
                tris.extend([[b, b + 1, b + 2], [b + 1, b + 3, b + 2]]);
            }
        };
        quad(0.0, 1.0, 0.0, 1); // the body
        quad(0.95, 1.0, 1.0, 1); // a hair tip: goes
        quad(0.5, 1.0, 2.0, 1); // a long strand: stays
        quad(0.4, 0.6, 3.0, 1); // below, not at the cut: stays
        // Make the body the biggest piece.
        let body_extra: Vec<[u32; 3]> = (0..6).map(|_| [0, 1, 2]).collect();
        tris.extend(body_extra);
        let kept = drop_cut_scraps(&pos, tris.clone(), 1.0, 0.9);
        assert_eq!(kept.len(), tris.len() - 2);
        assert!(kept.iter().all(|t| pos[t[0] as usize][0] != 1.0));
    }

    #[test]
    fn points_on_the_surface_are_found() {
        let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let pts = [[0.02, 0.5, 0.0], [0.5, 0.5, 0.5], [0.0, 1.02, 0.0], [0.0, 5.0, 0.0]];
        let near = on_surface(&pts, &pos, &[[0, 1, 2]], 0.05, (0.0, 2.0));
        // The first is 0.5 from any vertex (vertices only), the third is on one; the last is outside the band.
        assert_eq!(near, vec![false, false, true, false]);
    }

    #[test]
    fn pieces_wholly_below_the_cut_go() {
        let pos = vec![[0.0, 0.9, 0.0], [1.0, 0.9, 0.0], [0.0, 1.1, 0.0], [5.0, 0.8, 0.0], [6.0, 0.8, 0.0], [5.0, 0.95, 0.0]];
        let kept = drop_low_pieces(&pos, vec![[0, 1, 2], [3, 4, 5]], 1.0);
        assert_eq!(kept, vec![[0, 1, 2]]);
    }

    #[test]
    fn renormal_follows_the_new_shape() {
        // A flat square in z = 0 whose normals point the wrong way; marked changed, they turn to +z.
        let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
        let tris = vec![[0, 1, 2], [1, 3, 2]];
        let mut n = vec![[1.0, 0.0, 0.0]; 4];
        renormal(&pos, &tris, &mut n, &[true, true, false, true]);
        assert_eq!(n[0], [0.0, 0.0, 1.0]);
        assert_eq!(n[2], [1.0, 0.0, 0.0], "unchanged vertices keep theirs");
    }

    #[test]
    fn the_body_ends_in_a_clean_ring() {
        let m = TexturedMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 2.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            triangles: vec![[0, 1, 2], [1, 3, 2]],
            base_color: None,
            metal_rough: None,
        };
        let (pos, _, uv, tris, _) = below(&m, 1.0);
        let used: Vec<V3> = tris.iter().flatten().map(|&i| pos[i as usize]).collect();
        assert!(used.iter().all(|p| p[1] <= 1.0 + 1e-6));
        assert!(used.iter().filter(|p| (p[1] - 1.0).abs() < 1e-6).count() >= 2, "the cut reaches the plane");
        // The cut corners take the UVs half way up.
        assert!(tris.iter().flatten().any(|&i| (uv[i as usize][1] - 0.5).abs() < 1e-6));
        // Area below the plane: half the quad.
        let area: f32 = tris
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| pos[i as usize]);
                ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs() * 0.5
            })
            .sum();
        assert!((area - 1.0).abs() < 1e-5, "{area}");
    }

    #[test]
    fn crops_stay_inside_the_picture() {
        assert_eq!(crop_square([100.0, 50.0, 200.0, 150.0], 1024, 1024), (85, 42, 130));
        let (x0, y0, s) = crop_square([0.0, 0.0, 900.0, 990.0], 1024, 1024);
        assert!(x0 + s <= 1024 && y0 + s <= 1024);
    }

    fn known() -> Graft {
        let r = Quat::from_euler(glam::EulerRot::YXZ, 0.2, -0.1, 0.05);
        Graft { scale: 1.3, offset: [0.1, -0.2, 0.3], rotation: r.to_array() }
    }

    fn cloud() -> Vec<Vec3> {
        (0..200).map(|i| Vec3::new(((i * 37) % 17) as f32 * 0.1, ((i * 11) % 13) as f32 * 0.07, ((i * 7) % 19) as f32 * 0.05)).collect()
    }

    #[test]
    fn similarity_finds_a_known_move() {
        let g = known();
        let from = cloud();
        let to: Vec<Vec3> = from.iter().map(|p| Vec3::from(g.apply(p.to_array()))).collect();
        let f = similarity(&from, &to).unwrap();
        for p in &from {
            assert!(Vec3::from(f.apply(p.to_array())).distance(Vec3::from(g.apply(p.to_array()))) < 1e-4);
        }
        assert!((f.scale - 1.3).abs() < 1e-4 && (f.degrees() - g.degrees()).abs() < 0.01, "{f:?}");
    }

    #[test]
    fn then_is_one_after_the_other() {
        let (a, b) = (known(), Graft { scale: 0.7, offset: [0.0, 1.0, 0.0], rotation: Quat::from_rotation_x(0.4).to_array() });
        let c = a.then(&b);
        for p in cloud() {
            let one = Vec3::from(b.apply(a.apply(p.to_array())));
            assert!(one.distance(Vec3::from(c.apply(p.to_array()))) < 1e-5);
        }
    }

    #[test]
    fn the_moved_camera_sees_the_moved_head_where_it_saw_the_head() {
        let g = known();
        let cam = DMat4::look_at_rh(DVec3::new(0.3, -3.0, 0.5), DVec3::ZERO, DVec3::Z).inverse();
        let (hs, bs) = (0.8, 1.1);
        let moved = g.camera(cam, hs, bs);
        for p in cloud() {
            let a = cam.inverse().transform_point3(to_view_space(p.to_array(), hs));
            let b = moved.inverse().transform_point3(to_view_space(g.apply(p.to_array()), bs));
            // Same direction from the camera (the scale only changes the distance).
            assert!(a.normalize().distance(b.normalize()) < 1e-6, "{a} {b}");
        }
    }

    #[test]
    fn icp_puts_a_moved_head_back() {
        // A lumpy "head" above a neck at y = 0 on a stub of body; the new head is the same shape, moved a little.
        let mut m =
            TexturedMesh { positions: vec![], normals: vec![], uvs: vec![], triangles: vec![], base_color: None, metal_rough: None };
        let (rings, segs) = (40, 48);
        for r in 0..=rings {
            let v = r as f32 / rings as f32;
            let y = -0.2 + 1.2 * v;
            for s in 0..segs {
                let a = s as f32 / segs as f32 * std::f32::consts::TAU;
                let rad = if y < 0.0 {
                    0.15
                } else {
                    0.15 + 0.35 * (std::f32::consts::PI * (y / 1.0).min(1.0)).sin() * (1.0 + 0.2 * (3.0 * a).cos())
                };
                m.positions.push([rad * a.cos(), y, rad * a.sin()]);
                m.normals.push([a.cos(), 0.0, a.sin()]);
                m.uvs.push([0.0; 2]);
            }
        }
        for r in 0..rings {
            for s in 0..segs {
                let (a, b) = (r * segs + s, r * segs + (s + 1) % segs);
                let (c, d) = (a + segs, b + segs);
                m.triangles.push([a as u32, c as u32, b as u32]);
                m.triangles.push([b as u32, c as u32, d as u32]);
            }
        }
        let cut = HeadCut { neck: 0.0, top: 1.0 };
        let off = Graft { scale: 1.05, offset: [0.03, 0.02, -0.02], rotation: Quat::from_rotation_y(0.12).to_array() };
        let fit = fit_to_old_head(&m, cut, &m.positions, off).unwrap();
        assert!(fit.taken && fit.after < fit.before * 0.2, "{fit:?}");
        assert!(fit.graft.degrees() < 1.5 && (fit.graft.scale - 1.0).abs() < 0.02, "{fit:?}");
    }

    /// An open tube from `y0` to `y1` of radius `r` (normals out), painted plain.
    fn cylinder(y0: f32, y1: f32, r: impl Fn(f32) -> f32, rings: usize, segs: usize) -> TexturedMesh {
        let mut m = TexturedMesh {
            positions: vec![],
            normals: vec![],
            uvs: vec![],
            triangles: vec![],
            base_color: Some(RgbaImage::from_pixel(8, 8, Rgba([200, 150, 120, 255]))),
            metal_rough: None,
        };
        for k in 0..=rings {
            let y = y0 + (y1 - y0) * k as f32 / rings as f32;
            for s in 0..segs {
                let a = s as f32 / segs as f32 * std::f32::consts::TAU;
                m.positions.push([r(y) * a.cos(), y, r(y) * a.sin()]);
                m.normals.push([a.cos(), 0.0, a.sin()]);
                m.uvs.push([s as f32 / segs as f32, k as f32 / rings as f32]);
            }
        }
        for k in 0..rings {
            for s in 0..segs {
                let (a, b) = ((k * segs + s) as u32, (k * segs + (s + 1) % segs) as u32);
                m.triangles.push([a, a + segs as u32, b]);
                m.triangles.push([b, a + segs as u32, b + segs as u32]);
            }
        }
        m
    }

    #[test]
    fn loops_bridge_small_gaps() {
        let n = 24;
        let pos: Vec<V3> = (0..n)
            .map(|i| {
                let a = i as f32 / n as f32 * std::f32::consts::TAU;
                [a.cos(), 0.0, a.sin()]
            })
            .collect();
        // Two edges missing: the cut missed two triangles.
        let edges: Vec<[u32; 2]> = (0..n as u32).filter(|&i| i != 5 && i != 17).map(|i| [i, (i + 1) % n as u32]).collect();
        let step = std::f32::consts::TAU / n as f32;
        assert!(loops(&pos, &edges, 0.5 * step).is_empty());
        let l = loops(&pos, &edges, 1.5 * step);
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].len(), n);
        let found = neck_loop(&pos, &pos, &l, [0.0, 0.0], 1.0).unwrap();
        assert_eq!(found.len(), n);
    }

    #[test]
    fn zip_joins_two_rings_all_round() {
        let ring = |n: usize, r: f32, turn: f32| -> Vec<V3> {
            (0..n)
                .map(|i| {
                    let a = i as f32 / n as f32 * std::f32::consts::TAU + turn;
                    [r * a.cos(), 0.0, r * a.sin()]
                })
                .collect()
        };
        let (a, b) = (ring(20, 1.0, 0.0), ring(13, 1.02, 0.1));
        let tris = zip_loops(&a, &b, [0.0, 0.0]);
        assert_eq!(tris.len(), 33);
        // Every edge of both rings is in exactly one strip triangle.
        let mut edges = std::collections::HashMap::new();
        for t in &tris {
            for k in 0..3 {
                let (x, y) = (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]));
                *edges.entry((x, y)).or_insert(0) += 1;
            }
        }
        for i in 0..20u32 {
            let e = (i.min((i + 1) % 20), i.max((i + 1) % 20));
            assert_eq!(edges.get(&e), Some(&1), "{e:?}");
        }
        for i in 0..13u32 {
            let (x, y) = (20 + i, 20 + (i + 1) % 13);
            assert_eq!(edges.get(&(x.min(y), x.max(y))), Some(&1));
        }
    }

    #[test]
    fn the_head_is_stitched_to_the_body_without_a_gap() {
        // The body's neck tube up to y = 1.4, the head's from 0.7 (a bit wider: fit_neck takes it to the body's).
        let body = cylinder(0.0, 1.4, |_| 0.2, 140, 48);
        let head = cylinder(0.7, 1.4, |_| 0.22, 70, 40);
        let cut = HeadCut { neck: 0.805, top: 1.4 };
        let out = graft(&body, cut, &head, Graft::NONE).unwrap();
        assert!(out.stitched);
        let m = &out.mesh;
        // Welded, no edge at the cut is open: the strip closes the two rings.
        let mut edges: std::collections::HashMap<([i64; 3], [i64; 3]), u32> = std::collections::HashMap::new();
        for t in &m.triangles {
            for k in 0..3 {
                let (a, b) = (weld_key(m.positions[t[k] as usize]), weld_key(m.positions[t[(k + 1) % 3] as usize]));
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        let open_at_cut = edges
            .iter()
            .filter(|((a, b), n)| **n == 1 && (a[1] as f32 * 1e-6 - 0.805).abs() < 1e-3 && (b[1] as f32 * 1e-6 - 0.805).abs() < 1e-3)
            .count();
        assert_eq!(open_at_cut, 0);
        // Nothing of the head's neck is left below the cut.
        let w1 = body.base_color.as_ref().unwrap().width() as f32 / (8.0 + 8.0);
        assert!(m.triangles.iter().flatten().all(|&i| m.uvs[i as usize][0] < w1 + 1e-4 || m.positions[i as usize][1] >= 0.805 - 1e-4));
    }
}
