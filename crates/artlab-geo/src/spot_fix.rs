//! Fix a spot (docs/props-and-painting.md#fix-a-spot): repairs small places of the full model that someone marked.
//!
//! A spot is a ball around a point of the surface. **Fill** cuts out what is in it and closes the opening with a new patch,
//! **Smooth** moves what is there, **Repaint** only paints. Both of the first two aim for the same thing, the surface with the least
//! bending that joins the untouched one around it without a crease. All shapes come first, then every patch gets room of its own in
//! the texture, and last all spots are painted from the model's pictures in one go.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result};
use glam::{DMat3, DVec2, DVec3};
use image::{Rgba, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::glb::{EmbeddedImage, Glb, TexturedGlb};
use crate::mesh::{TexturedMesh, V3, add, cross, dot, len, norm, scale, sub};
use crate::pixel_match::{PaintMesh, Raster, Settings as PmSettings, Texels, View, rasterize, sample, smoothstep, view_weights, weld};

/// A spot's radius as a share of the model's height.
pub const SIZE_MIN: f32 = 0.005;
pub const SIZE_MAX: f32 = 0.08;
pub const SIZE_DEFAULT: f32 = 0.025;
/// How far Smooth goes towards the smoothest surface.
pub const STRENGTH_MIN: f32 = 0.1;
pub const STRENGTH_MAX: f32 = 1.0;
pub const STRENGTH_DEFAULT: f32 = 0.6;
pub const MAX_SPOTS: usize = 64;
/// New paint runs out at this many radii from a spot's middle.
pub const SEAM_REACH: f32 = 1.3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Fill,
    Smooth,
    Repaint,
}

impl Mode {
    pub const ALL: [Mode; 3] = [Mode::Fill, Mode::Smooth, Mode::Repaint];

    pub fn label(self) -> &'static str {
        match self {
            Mode::Fill => "Fill hole",
            Mode::Smooth => "Smooth",
            Mode::Repaint => "Repaint",
        }
    }
}

/// A place to fix, as people's files have it: everything but the point may be left out.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Spot {
    pub point: V3,
    pub size: f32,
    pub mode: Mode,
    pub strength: f32,
}

impl Default for Spot {
    fn default() -> Self {
        // No point: told by `checked`.
        Spot { point: [f32::NAN; 3], size: SIZE_DEFAULT, mode: Mode::Fill, strength: STRENGTH_DEFAULT }
    }
}

impl Spot {
    /// The spot, if it makes sense. A strength out of range is brought into it; a size out of range is more likely meant in other
    /// units, so that is an error.
    pub fn checked(self) -> std::result::Result<Self, String> {
        if !self.point.iter().all(|c| c.is_finite()) {
            return Err("a spot needs a point: [x, y, z] on the model".into());
        }
        if !(SIZE_MIN * 0.999..=SIZE_MAX * 1.001).contains(&self.size) {
            return Err(format!("a spot's size is a share of the model's height from {SIZE_MIN} to {SIZE_MAX}, not {}", self.size));
        }
        let strength = if self.strength.is_finite() { self.strength.clamp(STRENGTH_MIN, STRENGTH_MAX) } else { STRENGTH_DEFAULT };
        Ok(Spot { strength, ..self })
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpotReport {
    pub mode: Mode,
    /// Fill: triangles taken out, openings closed, and how many of those with an even patch and not just a fan.
    pub cut: usize,
    pub capped: usize,
    pub even: usize,
    /// Smooth: vertices moved, and how far at most (in the model's units).
    pub smoothed: usize,
    pub moved: f32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FixReport {
    pub spots: Vec<SpotReport>,
    /// Patches with room of their own in the texture.
    pub own_squares: usize,
    /// The texture's new size, if it had to grow for them.
    pub texture_grown: Option<(u32, u32)>,
    pub repainted_texels: usize,
}

impl FixReport {
    /// Whether the model is any different.
    pub fn changed(&self) -> bool {
        self.repainted_texels > 0 || self.spots.iter().any(|s| s.capped > 0 || s.cut > 0 || s.smoothed > 0)
    }
}

/// How tall a model is.
pub fn height(positions: &[V3]) -> f32 {
    let (lo, hi) = positions.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p[1]), hi.max(p[1])));
    (hi - lo).max(0.0)
}

fn d3(p: V3) -> DVec3 {
    DVec3::from(p.map(f64::from))
}

/// Do all `spots` to `m`. `views` are the pictures the model was built from, with the scale of their frame; without them nothing is
/// painted.
pub fn apply(m: &mut TexturedMesh, spots: &[Spot], views: Option<(&[View], f64)>) -> FixReport {
    let tall = height(&m.positions);
    let mut report = FixReport::default();
    let mut patches = vec![];
    for s in spots {
        let radius = s.size * tall;
        report.spots.push(match s.mode {
            Mode::Fill => fill(m, s.point, radius, &mut patches),
            Mode::Smooth => smooth(m, s.point, radius, s.strength),
            Mode::Repaint => SpotReport { mode: Mode::Repaint, ..Default::default() },
        });
    }
    // A later spot may have cut into an earlier one's patch; what is left of it keeps its room.
    let room = make_room(m, &patches);
    report.own_squares = room.squares.len();
    report.texture_grown = room.grown.map(|(w, _, h)| (w, h));
    if report.spots.iter().any(|s| s.cut > 0) {
        drop_unused(m);
    }
    if let Some((views, mesh_scale)) = views {
        let balls: Vec<(V3, f32)> = spots.iter().map(|s| (s.point, s.size * tall)).collect();
        report.repainted_texels = repaint(m, &balls, views, mesh_scale);
    }
    report
}

/// Take out vertices no triangle has any more. Left in, they would still count for how large the model is.
fn drop_unused(m: &mut TexturedMesh) {
    let mut used = vec![false; m.positions.len()];
    m.triangles.iter().flatten().for_each(|&i| used[i as usize] = true);
    let mut next = 0;
    let new: Vec<u32> = used
        .iter()
        .map(|u| {
            next += u32::from(*u);
            next.wrapping_sub(1)
        })
        .collect();
    m.triangles.iter_mut().flatten().for_each(|i| *i = new[*i as usize]);
    let keep = |v: usize| used.get(v).copied().unwrap_or(false);
    for list in [&mut m.positions, &mut m.normals] {
        let mut v = 0..;
        list.retain(|_| keep(v.next().unwrap()));
    }
    let mut v = 0..;
    m.uvs.retain(|_| keep(v.next().unwrap()));
}

// ---------------------------------------------------------------------------------------------- the smoothest surface

/// A piece of surface as a net of points, some of which may move.
struct Net {
    at: Vec<DVec3>,
    free: Vec<bool>,
    around: Vec<Vec<usize>>,
}

impl Net {
    fn new(at: Vec<DVec3>, free: Vec<bool>, triangles: impl Iterator<Item = [usize; 3]>) -> Self {
        let mut around: Vec<Vec<usize>> = vec![vec![]; at.len()];
        for [a, b, c] in triangles {
            for (p, q) in [(a, b), (b, c), (c, a)] {
                around[p].push(q);
                around[q].push(p);
            }
        }
        around.iter_mut().for_each(|n| {
            n.sort_unstable();
            n.dedup();
        });
        Net { at, free, around }
    }

    /// Move the free points where the net bends least. How much it bends at a point is how far that is from the mean of its
    /// neighbours, the near ones counting more; at the fixed points next to free ones this is what joins the old surface smoothly.
    fn relax(&mut self) {
        let shares: Vec<Vec<(usize, f64)>> = (0..self.at.len())
            .map(|v| {
                let near: Vec<(usize, f64)> =
                    self.around[v].iter().map(|&n| (n, 1.0 / self.at[v].distance(self.at[n]).max(1e-9))).collect();
                let all: f64 = near.iter().map(|n| n.1).sum();
                near.into_iter().map(|(n, w)| (n, w / all)).collect()
            })
            .collect();
        let bend = |x: &[DVec3], v: usize| x[v] - shares[v].iter().map(|&(n, w)| x[n] * w).sum::<DVec3>();
        // First as a soap film (each point the mean of its neighbours), which is quick and a good start.
        for _ in 0..200 {
            let next: Vec<DVec3> = (0..self.at.len())
                .into_par_iter()
                .map(|v| if self.free[v] && !shares[v].is_empty() { self.at[v] - bend(&self.at, v) } else { self.at[v] })
                .collect();
            self.at = next;
        }
        // Then the least sum of squared bends, over the free points and those beside them, by conjugate gradients.
        let counts: Vec<bool> =
            (0..self.at.len()).map(|v| !shares[v].is_empty() && (self.free[v] || self.around[v].iter().any(|&n| self.free[n]))).collect();
        // Who has a point among its neighbours, and with what share.
        let mut in_mean_of: Vec<Vec<(usize, f64)>> = vec![vec![]; self.at.len()];
        for v in (0..self.at.len()).filter(|&v| counts[v]) {
            shares[v].iter().for_each(|&(n, w)| in_mean_of[n].push((v, w)));
        }
        let slope = |x: &[DVec3]| -> Vec<DVec3> {
            let bends: Vec<DVec3> = (0..x.len()).into_par_iter().map(|v| if counts[v] { bend(x, v) } else { DVec3::ZERO }).collect();
            let of = |v: usize| bends[v] - in_mean_of[v].iter().map(|&(u, w)| bends[u] * w).sum::<DVec3>();
            (0..x.len()).into_par_iter().map(|v| if self.free[v] { of(v) } else { DVec3::ZERO }).collect()
        };
        let total = |a: &[DVec3], b: &[DVec3]| a.iter().zip(b).map(|(a, b)| *a * *b).sum::<DVec3>();
        let ratio = |a: DVec3, b: DVec3| DVec3::from_array(std::array::from_fn(|k| if b[k] > 1e-300 { a[k] / b[k] } else { 0.0 }));
        let mut left: Vec<DVec3> = slope(&self.at).iter().map(|s| -*s).collect();
        let mut way = left.clone();
        let mut size = total(&left, &left);
        let enough = size.element_sum() * 1e-12;
        for _ in 0..3000 {
            if size.element_sum() <= enough {
                break;
            }
            let change = slope(&way);
            let step = ratio(size, total(&way, &change));
            self.at.iter_mut().zip(&way).for_each(|(p, w)| *p += *w * step);
            left.iter_mut().zip(&change).for_each(|(l, c)| *l -= *c * step);
            let next = total(&left, &left);
            let keep = ratio(next, size);
            way.iter_mut().zip(&left).for_each(|(w, l)| *w = *l + *w * keep);
            size = next;
        }
    }
}

/// Triangles that hang together with the one nearest to `centre`, among those `inside` says are in.
fn connected(m: &TexturedMesh, place: &[u32], inside: &[bool], centre: V3) -> Vec<bool> {
    let mut at_place: HashMap<u32, Vec<usize>> = HashMap::new();
    for t in (0..m.triangles.len()).filter(|&t| inside[t]) {
        m.triangles[t].iter().for_each(|&i| at_place.entry(place[i as usize]).or_default().push(t));
    }
    let far = |t: usize| m.triangles[t].iter().map(|&i| len(sub(m.positions[i as usize], centre))).fold(f32::MAX, f32::min);
    let first = (0..m.triangles.len()).filter(|&t| inside[t]).min_by(|&a, &b| far(a).total_cmp(&far(b)));
    let mut out = vec![false; inside.len()];
    let mut next: Vec<usize> = first.into_iter().collect();
    while let Some(t) = next.pop() {
        if !std::mem::replace(&mut out[t], true) {
            next.extend(m.triangles[t].iter().flat_map(|&i| &at_place[&place[i as usize]]).filter(|&&n| !out[n]));
        }
    }
    out
}

/// Smooth normals at each vertex, larger triangles counting more and seams not at all.
fn normals_at(m: &TexturedMesh, place: &[u32], count: usize) -> Vec<V3> {
    let mut sum = vec![[0.0f32; 3]; count];
    for t in &m.triangles {
        let [a, b, c] = t.map(|i| m.positions[i as usize]);
        let n = cross(sub(b, a), sub(c, a));
        t.iter().for_each(|&i| sum[place[i as usize] as usize] = add(sum[place[i as usize] as usize], n));
    }
    place.iter().map(|&p| norm(sum[p as usize])).collect()
}

/// Fresh normals for the vertices for which `touched` holds; the others keep the engine's.
fn renew_normals(m: &mut TexturedMesh, touched: impl Fn(usize) -> bool) {
    let (place, count) = weld(&m.positions);
    let fresh = normals_at(m, &place, count);
    let mut near = vec![false; count];
    for t in m.triangles.iter().filter(|t| t.iter().any(|&i| touched(i as usize))) {
        t.iter().for_each(|&i| near[place[i as usize] as usize] = true);
    }
    m.normals.resize(m.positions.len(), [0.0; 3]);
    for v in (0..fresh.len()).filter(|&v| near[place[v] as usize]) {
        m.normals[v] = fresh[v];
    }
}

// ---------------------------------------------------------------------------------------------- smooth

fn smooth(m: &mut TexturedMesh, centre: V3, radius: f32, strength: f32) -> SpotReport {
    let mut report = SpotReport { mode: Mode::Smooth, ..Default::default() };
    let (place, _) = weld(&m.positions);
    let far = |i: u32| len(sub(m.positions[i as usize], centre));
    let inside: Vec<bool> = m.triangles.par_iter().map(|t| t.iter().any(|&i| far(i) < radius)).collect();
    let ours = connected(m, &place, &inside, centre);
    // The net: the triangles in the ball and two rings around them, which stay.
    let mut wanted: HashSet<u32> = HashSet::new();
    let mut take = ours.clone();
    for _ in 0..3 {
        m.triangles.iter().zip(&take).filter(|(_, t)| **t).for_each(|(t, _)| wanted.extend(t.map(|i| place[i as usize])));
        take = m.triangles.par_iter().map(|t| t.iter().any(|&i| wanted.contains(&place[i as usize]))).collect();
    }
    let mut number: HashMap<u32, usize> = HashMap::new();
    let (mut at, mut free) = (vec![], vec![]);
    let triangles: Vec<[usize; 3]> = m
        .triangles
        .iter()
        .zip(&take)
        .filter(|(_, t)| **t)
        .map(|(t, _)| {
            t.map(|i| {
                *number.entry(place[i as usize]).or_insert_with(|| {
                    at.push(d3(m.positions[i as usize]));
                    free.push(false);
                    at.len() - 1
                })
            })
        })
        .collect();
    for t in (0..ours.len()).filter(|&t| ours[t]) {
        m.triangles[t].iter().filter(|&&i| far(i) < radius).for_each(|&i| free[number[&place[i as usize]]] = true);
    }
    if !free.contains(&true) {
        return report;
    }
    let mut net = Net::new(at, free, triangles.into_iter());
    let before = net.at.clone();
    net.relax();
    let mut moved: HashMap<u32, V3> = HashMap::new();
    for (&p, &k) in number.iter().filter(|(_, k)| net.free[**k]) {
        let d = before[k].distance(d3(centre)) / radius as f64;
        // All of it in the middle, nothing at the ring, and no crease at either.
        let share = strength as f64 * (1.0 - smoothstep(d, 0.0, 1.0));
        let to = before[k] + (net.at[k] - before[k]) * share;
        report.moved = report.moved.max(to.distance(before[k]) as f32);
        moved.insert(p, to.as_vec3().to_array());
    }
    report.smoothed = moved.len();
    for (v, p) in place.iter().enumerate() {
        if let Some(to) = moved.get(p) {
            m.positions[v] = *to;
        }
    }
    renew_normals(m, |v| moved.contains_key(&place[v]));
    report
}

// ---------------------------------------------------------------------------------------------- fill

/// A new piece of surface over an opening.
struct Patch {
    /// All its vertices, its rim first. None is shared with the model, so they can have a place of their own in the texture.
    vertices: Vec<u32>,
    /// The model's vertices along the opening, in the rim's order.
    rim: Vec<u32>,
    normal: V3,
}

fn fill(m: &mut TexturedMesh, centre: V3, radius: f32, patches: &mut Vec<Patch>) -> SpotReport {
    let mut report = SpotReport { mode: Mode::Fill, ..Default::default() };
    let (place, _) = weld(&m.positions);
    let middle = |t: &[u32; 3]| scale(t.iter().map(|&i| m.positions[i as usize]).fold([0.0; 3], add), 1.0 / 3.0);
    let inside: Vec<bool> = m.triangles.par_iter().map(|t| len(sub(middle(t), centre)) < radius).collect();
    let mut cut = connected(m, &place, &inside, centre);
    // Loose bits that lie in the ball as a whole go too. Another surface that only passes through it stays.
    let crossing: HashSet<u32> =
        m.triangles.iter().zip(&inside).filter(|(_, i)| !**i).flat_map(|(t, _)| t.map(|i| place[i as usize])).collect();
    let mut rest: Vec<bool> = inside.iter().zip(&cut).map(|(i, c)| *i && !c).collect();
    while rest.contains(&true) {
        let piece = connected(m, &place, &rest, centre);
        let of_piece = || m.triangles.iter().zip(&piece).filter(|(_, p)| **p).flat_map(|(t, _)| t.iter());
        if of_piece().all(|&i| !crossing.contains(&place[i as usize])) {
            cut.iter_mut().zip(&piece).for_each(|(c, p)| *c |= p);
        }
        rest.iter_mut().zip(&piece).for_each(|(r, p)| *r &= !p);
    }
    report.cut = cut.iter().filter(|c| **c).count();
    if report.cut == 0 {
        return report;
    }
    let gone: Vec<[u32; 3]> = m.triangles.iter().zip(&cut).filter(|(_, c)| **c).map(|(t, _)| *t).collect();
    let mut stays = cut.iter().map(|c| !c);
    m.triangles.retain(|_| stays.next().unwrap());
    let first_new = m.positions.len();
    for rim in openings(&gone, &m.triangles, &place) {
        let points: Vec<DVec3> = rim.iter().map(|&i| d3(m.positions[i as usize])).collect();
        let normal = facing(&points);
        let (inner, triangles) = match even_patch(&points) {
            Some(p) => {
                report.even += 1;
                p
            }
            None => {
                let n = rim.len();
                (vec![points.iter().sum::<DVec3>() / n as f64], (0..n).map(|k| [k, (k + 1) % n, n]).collect())
            }
        };
        let base = m.positions.len() as u32;
        let all: Vec<DVec3> = points.iter().chain(&inner).copied().collect();
        // Every new vertex starts with the texture's place of the rim vertex nearest to it.
        for p in &all {
            let near = (0..rim.len()).min_by(|&a, &b| points[a].distance_squared(*p).total_cmp(&points[b].distance_squared(*p))).unwrap();
            m.positions.push(p.as_vec3().to_array());
            m.uvs.push(m.uvs[rim[near] as usize]);
            m.normals.push(normal.as_vec3().to_array());
        }
        m.triangles.extend(triangles.iter().map(|t| t.map(|i| base + i as u32)));
        settle(m, base as usize, rim.len(), inner.len());
        patches.push(Patch { vertices: (base..base + all.len() as u32).collect(), rim, normal: normal.as_vec3().to_array() });
        report.capped += 1;
    }
    renew_normals(m, |v| v >= first_new);
    report
}

/// The rims of what was cut out: closed rings of vertices, in the direction a patch needs to face like the old surface. Where the
/// model was open already there is nothing to join, so such a rim is no ring and is left.
fn openings(gone: &[[u32; 3]], kept: &[[u32; 3]], place: &[u32]) -> Vec<Vec<u32>> {
    let sides = |t: &[u32; 3]| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])];
    let at = |i: u32| place[i as usize];
    let ends: HashSet<(u32, u32)> = kept.iter().flat_map(sides).map(|(a, b)| (at(a), at(b))).collect();
    // From each place along the rim, the vertices to go on to.
    let mut on: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    let mut starts = vec![];
    for (a, b) in gone.iter().flat_map(sides).filter(|&(a, b)| at(a) != at(b) && ends.contains(&(at(b), at(a)))) {
        on.entry(at(a)).or_default().push((a, b));
        starts.push(at(a));
    }
    let mut rings = vec![];
    for start in starts {
        let mut path: Vec<u32> = vec![];
        let mut here = start;
        while let Some((a, b)) = on.get_mut(&here).and_then(Vec::pop) {
            path.push(a);
            here = at(b);
            // Two openings may touch in a point: whenever the way comes back to where it was, that much is a ring.
            if let Some(k) = path.iter().position(|&v| at(v) == here) {
                let ring = path.split_off(k);
                if ring.len() >= 3 {
                    rings.push(ring);
                }
            }
        }
    }
    rings
}

/// The mean direction a ring of points faces, by the area it spans.
fn facing(ring: &[DVec3]) -> DVec3 {
    let mid = ring.iter().sum::<DVec3>() / ring.len() as f64;
    let next = ring.iter().cycle().skip(1);
    ring.iter().zip(next).map(|(a, b)| (*a - mid).cross(*b - mid)).sum::<DVec3>().try_normalize().unwrap_or(DVec3::Z)
}

/// Two directions across `n`, so that seen against it they are right and up.
fn across(n: DVec3) -> (DVec3, DVec3) {
    let right = n.any_orthonormal_vector();
    (right, n.cross(right))
}

/// An even net over a ring: new points inside it and triangles over ring and points, numbered in this order. None when the ring,
/// laid flat, crosses itself.
fn even_patch(ring: &[DVec3]) -> Option<(Vec<DVec3>, Vec<[usize; 3]>)> {
    use spade::{ConstrainedDelaunayTriangulation, Point2, Triangulation};
    let n = ring.len();
    let mid = ring.iter().sum::<DVec3>() / n as f64;
    let (right, up) = across(facing(ring));
    let flat: Vec<DVec2> = ring.iter().map(|p| DVec2::new((*p - mid).dot(right), (*p - mid).dot(up))).collect();
    let side = |k: usize| (flat[k], flat[(k + 1) % n]);
    let turn = |a: DVec2, b: DVec2, c: DVec2| (b - a).perp_dot(c - a);
    for i in 0..n {
        for j in i + 1..n {
            let ((a, b), (c, d)) = (side(i), side(j));
            // Neighbours share a point; they only cross when one folds back over the other.
            let folded = (j == i + 1 && turn(a, b, d).abs() < 1e-12 && (d - b).dot(a - b) > 0.0)
                || (i == 0 && j == n - 1 && turn(c, d, b).abs() < 1e-12 && (c - a).dot(b - a) > 0.0);
            let apart = j == i + 1 || (i == 0 && j == n - 1);
            let crossed = turn(a, b, c) * turn(a, b, d) <= 0.0 && turn(c, d, a) * turn(c, d, b) <= 0.0;
            if folded || (!apart && crossed) {
                return None;
            }
        }
    }
    let inside = |p: DVec2| {
        (0..n)
            .filter(|&k| {
                let (a, b) = side(k);
                (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x)
            })
            .count()
            % 2
            == 1
    };
    let to_side = |p: DVec2| {
        (0..n)
            .map(|k| {
                let (a, b) = side(k);
                let t = ((p - a).dot(b - a) / (b - a).length_squared().max(1e-300)).clamp(0.0, 1.0);
                p.distance(a + (b - a) * t)
            })
            .fold(f64::MAX, f64::min)
    };
    // Points as far apart as the ring's are, each row between those of the one before, and at most a few thousand.
    let (lo, hi) = flat.iter().fold((DVec2::MAX, DVec2::MIN), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    let usual = (0..n).map(|k| side(k).0.distance(side(k).1)).sum::<f64>() / n as f64;
    let gap = usual.max(((hi - lo).element_product() / 4000.0).sqrt()).max(1e-12);
    let (columns, rows) = (((hi.x - lo.x) / gap) as usize + 1, ((hi.y - lo.y) / (gap * 0.866)) as usize + 1);
    let inner: Vec<DVec2> = (0..rows * columns)
        .map(|k| (k % columns, k / columns))
        .map(|(x, y)| lo + DVec2::new((x as f64 + 0.5 * (y % 2) as f64) * gap, (y as f64 + 0.5) * gap * 0.866))
        .filter(|p| inside(*p) && to_side(*p) > 0.55 * gap)
        .collect();

    let mut net = ConstrainedDelaunayTriangulation::<Point2<f64>>::new();
    let mut number = HashMap::new();
    let mut handles = vec![];
    for (k, p) in flat.iter().chain(&inner).enumerate() {
        let h = net.insert(Point2::new(p.x, p.y)).ok()?;
        if number.insert(h, k).is_some() {
            // Two of the ring's points in one place.
            return None;
        }
        handles.push(h);
    }
    for k in 0..n {
        let (a, b) = (handles[k], handles[(k + 1) % n]);
        if !net.can_add_constraint(a, b) {
            return None;
        }
        net.add_constraint(a, b);
    }
    let triangles: Vec<[usize; 3]> = net
        .inner_faces()
        .filter_map(|f| {
            let t = f.vertices().map(|v| number[&v.fix()]);
            let p = f.vertices().map(|v| DVec2::new(v.position().x, v.position().y));
            let t = if turn(p[0], p[1], p[2]) < 0.0 { [t[0], t[2], t[1]] } else { t };
            inside((p[0] + p[1] + p[2]) / 3.0).then_some(t)
        })
        .collect();
    // A closed ring over a disc: every point used, and just as many triangles as that takes.
    (triangles.len() == n + 2 * inner.len() - 2).then(|| (inner.iter().map(|p| mid + right * p.x + up * p.y).collect(), triangles))
}

/// Move a patch's inner vertices so that it continues the surface around it. `base` is its first vertex, `rim` and `inner` how many
/// of each it has.
fn settle(m: &mut TexturedMesh, base: usize, rim: usize, inner: usize) {
    let (place, _) = weld(&m.positions);
    let mut wanted: HashSet<u32> = place[base..base + rim + inner].iter().copied().collect();
    let mut take = vec![false; m.triangles.len()];
    for _ in 0..2 {
        take = m.triangles.par_iter().map(|t| t.iter().any(|&i| wanted.contains(&place[i as usize]))).collect();
        m.triangles.iter().zip(&take).filter(|(_, t)| **t).for_each(|(t, _)| wanted.extend(t.map(|i| place[i as usize])));
    }
    let free_places: HashSet<u32> = place[base + rim..base + rim + inner].iter().copied().collect();
    let mut number: HashMap<u32, usize> = HashMap::new();
    let (mut at, mut free) = (vec![], vec![]);
    let triangles: Vec<[usize; 3]> = m
        .triangles
        .iter()
        .zip(&take)
        .filter(|(_, t)| **t)
        .map(|(t, _)| {
            t.map(|i| {
                let p = place[i as usize];
                *number.entry(p).or_insert_with(|| {
                    at.push(d3(m.positions[i as usize]));
                    free.push(free_places.contains(&p));
                    at.len() - 1
                })
            })
        })
        .collect();
    let mut net = Net::new(at, free, triangles.into_iter());
    net.relax();
    for v in base + rim..base + rim + inner {
        m.positions[v] = net.at[number[&place[v]]].as_vec3().to_array();
    }
}

// ---------------------------------------------------------------------------------------------- room in the texture

/// Texels between a patch and its neighbours in the texture.
const GAP: u32 = 3;
const SQUARE_MIN: u32 = 16;
const SQUARE_MAX: u32 = 256;

/// Where the patches went in the texture.
#[derive(Default)]
struct Room {
    /// Left, top and side of each square.
    squares: Vec<[u32; 3]>,
    /// Width, old height and new height, when the texture was too full.
    grown: Option<(u32, u32, u32)>,
}

impl Room {
    /// `img` with the same strip added at the bottom, whatever its size, in one colour.
    fn grow(&self, img: &RgbaImage, colour: Rgba<u8>) -> Option<RgbaImage> {
        let (_, from, to) = self.grown?;
        let h = (img.height() as u64 * to as u64).div_ceil(from as u64) as u32;
        let mut out = RgbaImage::from_pixel(img.width(), h, colour);
        image::imageops::replace(&mut out, img, 0, 0);
        Some(out)
    }
}

fn texel(img: &RgbaImage, uv: [f32; 2]) -> [f64; 4] {
    sample(img, uv[0] as f64 * img.width() as f64, uv[1] as f64 * img.height() as f64)
}

/// Draw all of a mesh's triangles in its texture.
fn atlas(m: &TexturedMesh, w: u32, h: u32) -> Raster {
    let uv = |t: usize| m.triangles[t].map(|i| m.uvs[i as usize]).map(|[u, v]| [u as f64 * w as f64, v as f64 * h as f64]);
    rasterize(m.triangles.len(), |t| (uv(t), [0.0; 3]), w, h)
}

/// Give each patch a square of the texture, laid out as seen from the front and coloured from its rim inwards.
fn make_room(m: &mut TexturedMesh, patches: &[Patch]) -> Room {
    let mut room = Room::default();
    let Some(base) = m.base_color.clone() else { return room };
    if patches.is_empty() {
        return room;
    }
    let (w, h) = base.dimensions();
    // As many texels for a patch as the model has for a surface of its size.
    let (mut texels, mut surface) = (0.0f64, 0.0f64);
    for t in &m.triangles {
        let [a, b, c] = t.map(|i| m.positions[i as usize]);
        let [p, q, r] = t.map(|i| m.uvs[i as usize]);
        surface += len(cross(sub(b, a), sub(c, a))) as f64;
        texels += (((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])).abs() * (w * h) as f32) as f64;
    }
    let per_unit = (texels / surface.max(1e-12)).sqrt();
    let laid: Vec<(Vec<DVec2>, f64)> = patches
        .iter()
        .map(|p| {
            let (right, up) = across(d3(p.normal));
            let flat: Vec<DVec2> =
                p.vertices.iter().map(|&v| d3(m.positions[v as usize])).map(|q| DVec2::new(q.dot(right), -q.dot(up))).collect();
            let lo = flat.iter().fold(DVec2::MAX, |a, b| a.min(*b));
            let hi = flat.iter().fold(DVec2::MIN, |a, b| a.max(*b));
            (flat.iter().map(|q| *q - lo).collect(), (hi - lo).max_element().max(1e-9))
        })
        .collect();
    let sides: Vec<u32> =
        laid.iter().map(|(_, size)| ((size * per_unit).ceil() as u32 + 2).clamp(SQUARE_MIN, SQUARE_MAX.min(w - 2 * GAP))).collect();

    let r = atlas(m, w, h);
    let mut taken: Vec<bool> = r.face.iter().map(|f| *f != crate::pixel_match::NONE).collect();
    let mut found: Vec<Option<[u32; 3]>> = sides.iter().map(|&side| free_square(&mut taken, w, h, side)).collect();
    // What doesn't fit goes side by side into a strip added below.
    let (mut x, mut y, mut row) = (GAP, h + GAP, 0);
    for (f, &side) in found.iter_mut().zip(&sides).filter(|(f, _)| f.is_none()) {
        if x + side + GAP > w {
            (x, y, row) = (GAP, y + row + GAP, 0);
        }
        *f = Some([x, y, side]);
        x += side + GAP;
        row = row.max(side);
    }
    room.squares = found.into_iter().flatten().collect();
    let bottom = room.squares.iter().map(|s| s[1] + s[2] + GAP).max().unwrap_or(0);
    let mut tall = h;
    if bottom > h {
        // An eighth more at least, so that the next fix finds room in it.
        tall = bottom.max(h + h / 8).next_multiple_of(4);
        room.grown = Some((w, h, tall));
        m.uvs.iter_mut().for_each(|uv| uv[1] *= h as f32 / tall as f32);
        m.base_color = room.grow(&base, Rgba([128, 128, 128, 255]));
        m.metal_rough = m.metal_rough.as_ref().and_then(|i| room.grow(i, Rgba([0, 200, 0, 255])));
    }
    // Colours are read before a patch moves away from its rim's place.
    let old = (m.base_color.clone(), m.metal_rough.clone());
    for ((patch, (flat, size)), &[left, top, side]) in patches.iter().zip(&laid).zip(&room.squares) {
        let k = (side as f64 - 2.0) / size;
        let at: Vec<DVec2> = flat.iter().map(|p| DVec2::new(left as f64 + 1.0, top as f64 + 1.0) + *p * k).collect();
        for (img, from) in [(&mut m.base_color, &old.0), (&mut m.metal_rough, &old.1)] {
            let (Some(img), Some(from)) = (img, from) else { continue };
            let known: Vec<(DVec2, [f64; 4])> = patch.rim.iter().zip(&at).map(|(&v, p)| (*p, texel(from, m.uvs[v as usize]))).collect();
            // The other map may be of another size.
            let (sx, sy) = (img.width() as f64 / w as f64, img.height() as f64 / tall as f64);
            let span = |from: u32, scale: f64, end: u32| {
                ((from - GAP + 1) as f64 * scale) as u32..(((from + side + GAP - 1) as f64 * scale).ceil() as u32).min(end)
            };
            for y in span(top, sy, img.height()) {
                for x in span(left, sx, img.width()) {
                    let here = DVec2::new((x as f64 + 0.5) / sx, (y as f64 + 0.5) / sy);
                    let (sum, all) = known.iter().fold(([0.0; 4], 0.0), |(s, all), (p, c)| {
                        let w = 1.0 / (p.distance_squared(here) + 0.25);
                        (std::array::from_fn(|k| s[k] + c[k] * w), all + w)
                    });
                    img.put_pixel(x, y, Rgba(sum.map(|v| (v / all).round() as u8)));
                }
            }
        }
        for (&v, p) in patch.vertices.iter().zip(&at) {
            m.uvs[v as usize] = [(p.x / w as f64) as f32, (p.y / tall as f64) as f32];
        }
    }
    room
}

/// A free square with a gap around it, which is then taken.
fn free_square(taken: &mut [bool], w: u32, h: u32, side: u32) -> Option<[u32; 3]> {
    let (w, h, need) = (w as usize, h as usize, (side + 2 * GAP) as usize);
    if need > w || need > h {
        return None;
    }
    // For every texel, the side of the largest free square that ends there.
    let mut free = vec![0u32; w];
    for y in 0..h {
        let mut corner = 0;
        for x in 0..w {
            let above = free[x];
            let left = if x > 0 { free[x - 1] } else { 0 };
            free[x] = if taken[y * w + x] {
                0
            } else if x == 0 || y == 0 {
                1
            } else {
                1 + above.min(left).min(corner)
            };
            corner = above;
            if free[x] as usize >= need {
                let (left, top) = (x + 1 - need, y + 1 - need);
                (top..=y).for_each(|row| taken[row * w + left..=row * w + x].fill(true));
                return Some([left as u32 + GAP, top as u32 + GAP, side]);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------------------------- repaint

/// When a picture is trusted within a marked spot: nearly always. What made Pixel Match leave the place alone, an edge close by or a
/// surface seen at an angle, is what someone marked it for.
pub fn trust_picture() -> PmSettings {
    PmSettings {
        facing_low: 0.05,
        facing_high: 0.2,
        edge_px: 1,
        cutout_edge: 0.0,
        inner_edge: 0.0,
        local_colour: false,
        align: false,
        ..PmSettings::default()
    }
}

/// Texels a spot's own band must have for its colours to be compared there.
const BAND_ENOUGH: usize = 30;

/// Paint all `spots` (middle and radius) from the pictures. Returns how many texels changed.
fn repaint(m: &mut TexturedMesh, spots: &[(V3, f32)], views: &[View], mesh_scale: f64) -> usize {
    let Some(mut img) = m.base_color.take() else { return 0 };
    let (w, h) = img.dimensions();
    let mesh = PaintMesh { positions: &m.positions, normals: &m.normals, uvs: &m.uvs, triangles: &m.triangles };
    let view_pos = mesh.view_positions(mesh_scale);
    let r = atlas(m, w, h);
    // How far out in each spot a point of the surface is, in radii.
    let out = |p: V3| spots.iter().map(move |(c, r)| len(sub(p, *c)) / r);
    let near: Vec<bool> = m
        .triangles
        .par_iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| m.positions[i as usize]);
            let mid = scale(add(add(a, b), c), 1.0 / 3.0);
            let own = [a, b, c].iter().map(|p| len(sub(*p, mid))).fold(0.0, f32::max);
            spots.iter().any(|(c, r)| len(sub(mid, *c)) < r * SEAM_REACH + own)
        })
        .collect();
    let mut texels = Texels { size: w, index: vec![], face: vec![], bary: vec![], points: vec![], normals: vec![] };
    let mut place: Vec<V3> = vec![];
    for i in (0..r.face.len()).filter(|&i| r.seen(i) && near[r.face[i] as usize]) {
        let (t, b) = (m.triangles[r.face[i] as usize].map(|v| v as usize), r.bary[i]);
        let mix = |of: &[V3]| (0..3).fold([0.0; 3], |s, k| add(s, scale(of[t[k]], b[k])));
        let p = mix(&m.positions);
        if out(p).all(|d| d >= SEAM_REACH) {
            continue;
        }
        texels.index.push(i as u32);
        texels.face.push(r.face[i]);
        texels.bary.push(b);
        texels.points.push((0..3).map(|k| view_pos[t[k]] * b[k] as f64).sum());
        texels.normals.push(crate::pixel_match::to_view_space(mix(&m.normals), 1.0).normalize_or_zero());
        place.push(p);
    }
    let n = texels.index.len();
    let outward = mesh.outward_sign();
    let (mut sum, mut share, mut doubt) = (vec![[0.0f32; 3]; n], vec![0.0f32; n], vec![1.0f32; n]);
    for view in views {
        let (trust, colour) = view_weights(&texels, view, &view_pos, &m.triangles, &trust_picture(), outward);
        for t in 0..n {
            let say = trust[t] * trust[t];
            (0..3).for_each(|k| sum[t][k] += say * colour[t][k]);
            share[t] += say;
            doubt[t] *= 1.0 - trust[t];
        }
    }
    let photo: Vec<[f32; 3]> = sum.iter().zip(&share).map(|(c, s)| c.map(|v| v / s.max(1e-6))).collect();
    let paint: Vec<[f32; 3]> =
        texels.index.iter().map(|&i| img.get_pixel(i % w, i / w).0).map(|c| [c[0], c[1], c[2]].map(f32::from)).collect();

    // Pictures are a little lighter or darker than the model's paint. How much shows in the band outside each ring, where both are
    // known and the old paint stays.
    let in_band = |t: usize, s: usize| (1.0..SEAM_REACH).contains(&out(place[t]).nth(s).unwrap()) && doubt[t] < 0.5;
    let bands: Vec<Vec<usize>> = (0..spots.len()).map(|s| (0..n).filter(|&t| in_band(t, s)).collect()).collect();
    let together: Vec<usize> = bands.iter().flatten().copied().collect();
    let gain = |band: &[usize], k: usize| -> f32 {
        let mut v: Vec<f32> = band.iter().filter(|&&t| photo[t][k] > 12.0).map(|&t| paint[t][k] / photo[t][k]).collect();
        if v.len() < BAND_ENOUGH / 2 {
            return 1.0;
        }
        v.sort_by(f32::total_cmp);
        v[v.len() / 2].clamp(0.6, 1.6)
    };
    let gains: Vec<[f32; 3]> =
        bands.iter().map(|b| if b.len() >= BAND_ENOUGH { b } else { &together }).map(|b| std::array::from_fn(|k| gain(b, k))).collect();

    let mut changed = HashMap::new();
    for t in 0..n {
        // The spot it is deepest in decides.
        let (s, d) = out(place[t]).enumerate().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        let new = (1.0 - doubt[t]) * (1.0 - smoothstep(d as f64, 1.0, SEAM_REACH as f64) as f32);
        if new <= 0.0 {
            continue;
        }
        let i = texels.index[t];
        let px = img.get_pixel_mut(i % w, i / w);
        for k in 0..3 {
            px.0[k] = (photo[t][k] * gains[s][k] * new + paint[t][k] * (1.0 - new)).round().clamp(0.0, 255.0) as u8;
        }
        changed.insert(i, px.0);
    }
    let painted = changed.len();
    // Carry the new colours over the edges of their charts, or the old ones shimmer through along the seams.
    for _ in 0..GAP {
        let mut beside: HashMap<u32, ([u32; 3], u32)> = HashMap::new();
        for (&i, c) in &changed {
            let (x, y) = (i % w, i / w);
            let around = [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)];
            for o in around.into_iter().flatten().filter(|o| !r.seen(*o as usize) && !changed.contains_key(o)) {
                let e = beside.entry(o).or_default();
                (0..3).for_each(|k| e.0[k] += c[k] as u32);
                e.1 += 1;
            }
        }
        for (i, (sum, n)) in beside {
            let px = img.get_pixel_mut(i % w, i / w);
            (0..3).for_each(|k| px.0[k] = (sum[k] / n) as u8);
            changed.insert(i, px.0);
        }
    }
    m.base_color = Some(img);
    painted
}

// ---------------------------------------------------------------------------------------------- pointing at a model

/// Finds what of a model is under the pointer.
pub struct Picker {
    shape: parry3d::shape::TriMesh,
    pub height: f32,
}

impl Picker {
    pub fn new(positions: &[V3], triangles: &[[u32; 3]]) -> Result<Self> {
        let points = positions.iter().map(|p| parry3d::math::Vector::new(p[0], p[1], p[2])).collect();
        let shape = parry3d::shape::TriMesh::new(points, triangles.to_vec()).context("the model has no surface to point at")?;
        Ok(Picker { shape, height: height(positions) })
    }

    pub fn load(path: &Path) -> Result<Self> {
        let m = Glb::read(path)?.textured_mesh()?;
        Self::new(&m.positions, &m.triangles)
    }

    /// The first point of the surface along a ray, and its normal there, towards where the ray comes from.
    pub fn cast(&self, origin: V3, dir: V3) -> Option<(V3, V3)> {
        use parry3d::math::Vector;
        use parry3d::query::RayCast;
        let dir = norm(dir);
        let ray = parry3d::query::Ray::new(Vector::new(origin[0], origin[1], origin[2]), Vector::new(dir[0], dir[1], dir[2]));
        let hit = self.shape.cast_local_ray_and_get_normal(&ray, f32::MAX, false)?;
        let n = [hit.normal.x, hit.normal.y, hit.normal.z];
        let towards = if dot(n, dir) > 0.0 { scale(n, -1.0) } else { n };
        Some((add(origin, scale(dir, hit.time_of_impact)), towards))
    }
}

/// The ray through a place in a view's picture (pixels), in the model's own upright frame: where it starts and where it goes.
pub fn view_ray(view: &View, mesh_scale: f64, x: f64, y: f64) -> (V3, V3) {
    let f = view.focal_px();
    let (w, h) = (view.image.width() as f64, view.image.height() as f64);
    let ahead = DMat3::from_mat4(view.cam_to_world) * DVec3::new((x - w / 2.0) / f, (h / 2.0 - y) / f, -1.0);
    // Back from the cameras' frame, where the model's y is z and its z is −y.
    let upright = |v: DVec3| DVec3::new(v.x, v.z, -v.y);
    let from = upright(view.position()) * mesh_scale;
    (from.as_vec3().to_array(), upright(ahead).normalize().as_vec3().to_array())
}

// ---------------------------------------------------------------------------------------------- files

/// Fix the model in the file `src` and write it to `out`. What the fix leaves alone stays as it was stored.
pub fn fix_file(src: &Path, out: &Path, spots: &[Spot], views: Option<(&[View], f64)>) -> Result<FixReport> {
    let stored = Glb::read(src)?;
    let mut m = stored.textured_mesh()?;
    let images = stored.material_images()?;
    let before = (m.base_color.clone(), m.metal_rough.clone());
    let report = apply(&mut m, spots, views);
    let jpeg = |img: &RgbaImage| -> Result<EmbeddedImage> {
        let mut bytes = vec![];
        let rgb = image::DynamicImage::ImageRgba8(img.clone()).to_rgb8();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 95).encode_image(&rgb)?;
        Ok(EmbeddedImage { bytes, mime: "image/jpeg" })
    };
    let keep = |new: &Option<RgbaImage>, old: &Option<RgbaImage>, stored: Option<EmbeddedImage>| -> Result<Option<EmbeddedImage>> {
        match new {
            Some(img) if Some(img) != old.as_ref() => Ok(Some(jpeg(img)?)),
            _ => Ok(stored),
        }
    };
    // A normal map holds nothing for the new strip but has to keep up with its size.
    let normal_map = match (images.normal, report.texture_grown) {
        (Some(n), Some((_, to))) => {
            let from = before.0.as_ref().map_or(to, |b| b.height());
            let flat = Room { squares: vec![], grown: Some((0, from, to)) };
            let grown = flat.grow(&image::load_from_memory(&n.bytes)?.to_rgba8(), Rgba([128, 128, 255, 255])).context("no strip")?;
            let mut bytes = std::io::Cursor::new(vec![]);
            image::DynamicImage::ImageRgba8(grown).to_rgb8().write_to(&mut bytes, image::ImageFormat::Png)?;
            Some(EmbeddedImage { bytes: bytes.into_inner(), mime: "image/png" })
        }
        (n, _) => n,
    };
    let indices: Vec<u32> = m.triangles.iter().flatten().copied().collect();
    let mut glb = Glb::from_textured(TexturedGlb {
        name: "model",
        positions: &m.positions,
        normals: &m.normals,
        tangents: None,
        uvs: &m.uvs,
        indices: &indices,
        base_color: keep(&m.base_color, &before.0, images.base_color)?,
        metal_rough: keep(&m.metal_rough, &before.1, images.metal_rough)?,
        normal_map,
        metallic: images.metallic,
        roughness: images.roughness,
    });
    if let Some(extras) = stored.json["asset"].get("extras") {
        glb.json["asset"]["extras"] = extras.clone();
    }
    glb.write(out)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SKIN: [u8; 4] = [190, 130, 100, 255];

    /// A closed ball of radius 1 made of a bent grid on each side of a cube, with a deep dent in front. Its texture is full of
    /// charts in the upper half; the lower is free.
    fn dented_ball() -> TexturedMesh {
        const N: usize = 24;
        let mut m = TexturedMesh {
            positions: vec![],
            normals: vec![],
            uvs: vec![],
            triangles: vec![],
            base_color: Some(RgbaImage::from_fn(192, 128, |_, y| Rgba(if y < 64 { SKIN } else { [0, 0, 0, 255] }))),
            metal_rough: None,
        };
        for side in 0..6 {
            let (axis, sign) = (side / 2, if side % 2 == 0 { 1.0f32 } else { -1.0 });
            let base = m.positions.len() as u32;
            for i in 0..=N * N + 2 * N {
                let (a, b) = ((i % (N + 1)) as f32 / N as f32, (i / (N + 1)) as f32 / N as f32);
                let mut p = [0.0; 3];
                (p[axis], p[(axis + 1) % 3], p[(axis + 2) % 3]) = (sign, 2.0 * a - 1.0, 2.0 * b - 1.0);
                let p = norm(p);
                let d = len(sub(p, [0.0, 0.0, 1.0]));
                m.positions.push(if d < 0.2 { scale(p, 0.6) } else { p });
                m.uvs.push([(side as f32 + 0.1 + 0.8 * a) / 6.0, 0.02 + 0.46 * b]);
            }
            for i in 0..N * N {
                let k = base + (i / N * (N + 1) + i % N) as u32;
                let (l, u) = (k + 1, k + N as u32 + 1);
                let two = [[k, l, u + 1], [k, u + 1, u]];
                m.triangles.extend(if sign > 0.0 { two } else { two.map(|t| [t[0], t[2], t[1]]) });
            }
        }
        let (place, count) = weld(&m.positions);
        m.normals = normals_at(&m, &place, count);
        m
    }

    /// Edges that don't have exactly one triangle on either side.
    fn open_edges(m: &TexturedMesh) -> usize {
        let (place, _) = weld(&m.positions);
        let mut uses: HashMap<(u32, u32), i32> = HashMap::new();
        for t in &m.triangles {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let (a, b) = (place[a as usize], place[b as usize]);
                *uses.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
            }
        }
        uses.values().filter(|u| **u != 0).count()
    }

    fn front_depth(m: &TexturedMesh) -> f32 {
        Picker::new(&m.positions, &m.triangles).unwrap().cast([0.01, 0.012, 5.0], [0.0, 0.0, -1.0]).unwrap().0[2]
    }

    #[test]
    fn a_dent_is_cut_out_and_closed_in_the_ball_s_own_shape() {
        let mut m = dented_ball();
        assert_eq!(open_edges(&m), 0);
        assert!(front_depth(&m) < 0.7);
        let old = m.positions.clone();
        let mut patches = vec![];
        let done = fill(&mut m, [0.0, 0.0, 0.85], 0.5, &mut patches);
        assert!(done.cut > 0 && (done.capped, done.even) == (1, 1), "{done:?}");
        assert_eq!(open_edges(&m), 0, "closed, and facing the same way all over");
        let front = front_depth(&m);
        assert!((front - 1.0).abs() < 0.03, "the patch is as round as the ball: {front}");
        assert_eq!(m.positions[..old.len()], old[..], "what was there stays where it was");
        assert!(patches[0].vertices.iter().all(|&v| dot(m.normals[v as usize], norm(m.positions[v as usize])) > 0.95));
        assert_eq!((m.uvs.len(), m.normals.len()), (m.positions.len(), m.positions.len()));
        // It moves into the free half of the texture and is coloured like its rim.
        let room = make_room(&mut m, &patches);
        assert!(room.squares.len() == 1 && room.grown.is_none());
        let img = m.base_color.as_ref().unwrap();
        for &v in &patches[0].vertices {
            assert!(m.uvs[v as usize][1] > 0.5);
            assert_eq!(texel(img, m.uvs[v as usize]).map(|c| c.round() as u8), SKIN);
        }
    }

    #[test]
    fn nothing_is_left_of_what_was_cut_out() {
        let mut m = dented_ball();
        let spot = Spot { point: [0.0, 0.0, 0.7], size: 0.24, ..Default::default() };
        let done = apply(&mut m, &[spot], None);
        assert!(done.changed() && done.own_squares == 1, "{done:?}");
        let mut used = vec![false; m.positions.len()];
        m.triangles.iter().flatten().for_each(|&i| used[i as usize] = true);
        assert!(used.iter().all(|u| *u));
        assert!(m.positions.iter().all(|p| len(*p) > 0.9), "the dent's vertices are gone");
        assert_eq!((m.uvs.len(), m.normals.len(), open_edges(&m)), (m.positions.len(), m.positions.len(), 0));
    }

    #[test]
    fn a_full_texture_grows() {
        let mut m = dented_ball();
        m.uvs.iter_mut().for_each(|uv| *uv = [uv[0], uv[1] * 2.0]);
        m.base_color = Some(RgbaImage::from_pixel(192, 128, Rgba(SKIN)));
        m.metal_rough = Some(RgbaImage::from_pixel(96, 64, Rgba([0, 90, 0, 255])));
        let before = m.uvs.clone();
        let mut patches = vec![];
        fill(&mut m, [0.0, 0.0, 0.85], 0.5, &mut patches);
        let room = make_room(&mut m, &patches);
        let (w, from, to) = room.grown.expect("no square of this size is free");
        assert_eq!((w, from, m.base_color.as_ref().unwrap().dimensions()), (192, 128, (192, to)));
        assert_eq!(m.metal_rough.as_ref().unwrap().height(), to.div_ceil(2));
        // Everything else is still at its pixel.
        assert!((m.uvs[100][1] * to as f32 - before[100][1] * 128.0).abs() < 1e-3);
        let mr = m.metal_rough.as_ref().unwrap();
        assert!(patches[0].vertices.iter().all(|&v| (texel(mr, m.uvs[v as usize])[1] - 90.0).abs() < 1.5));
    }

    #[test]
    fn a_dent_is_smoothed_out_by_as_much_as_asked() {
        let whole = |strength: f32| {
            let mut m = dented_ball();
            let old = m.positions.clone();
            let done = smooth(&mut m, [0.0, 0.0, 0.7], 0.6, strength);
            assert!(done.smoothed > 0 && done.moved > 0.0);
            let far = |p: &V3| len(sub(*p, [0.0, 0.0, 0.7])) >= 0.6;
            assert!(old.iter().zip(&m.positions).all(|(a, b)| !far(a) || a == b));
            assert_eq!((m.triangles.len(), open_edges(&m)), (dented_ball().triangles.len(), 0));
            front_depth(&m)
        };
        let (half, full) = (whole(0.5), whole(1.0));
        assert!(full > 0.9 && half < full && half > 0.7, "{half} {full}");
    }

    #[test]
    fn a_ring_is_covered_evenly_unless_it_is_twisted() {
        let ring = |f: &dyn Fn(f64) -> DVec3| -> Vec<DVec3> { (0..20).map(|k| f(k as f64 * std::f64::consts::TAU / 20.0)).collect() };
        let round = ring(&|a| DVec3::new(a.cos(), 0.0, -a.sin()));
        let (inner, triangles) = even_patch(&round).unwrap();
        let all: Vec<DVec3> = round.iter().chain(&inner).copied().collect();
        let areas: Vec<DVec3> = triangles.iter().map(|t| (all[t[1]] - all[t[0]]).cross(all[t[2]] - all[t[0]]) / 2.0).collect();
        assert!(inner.len() > 10 && areas.iter().all(|a| a.y > 0.0), "all face the way the ring does");
        let disc = 10.0 * (std::f64::consts::TAU / 20.0).sin();
        assert!((areas.iter().sum::<DVec3>().y - disc).abs() < 1e-9);
        assert!(even_patch(&ring(&|a| DVec3::new(a.sin(), (2.0 * a).sin(), 0.0))).is_none());
    }

    #[test]
    fn spots_paint_from_the_picture_in_the_model_s_light() {
        let mut m = dented_ball();
        // The picture is darker than the paint by a fifth and has a dark pupil in the middle.
        let picture = RgbaImage::from_fn(400, 400, |x, y| {
            let pupil = (x as f64 - 200.0).hypot(y as f64 - 200.0) < 12.0;
            Rgba(if pupil { [10, 10, 10, 255] } else { [152, 104, 80, 255] })
        });
        let view = View { image: picture, cam_to_world: crate::pixel_match::gauge_camera(), fov_x: 1.2, name: "front".into() };
        let spot = Spot { point: [0.0, 0.0, 0.8], size: 0.35, mode: Mode::Repaint, ..Default::default() };
        let done = apply(&mut m, &[spot], Some((&[view], 1.0)));
        assert!(done.changed() && done.repainted_texels > 100);
        let colours: Vec<[u8; 4]> = m.base_color.unwrap().pixels().map(|p| p.0).collect();
        assert!(colours.iter().any(|c| c[0] < 40 && c[0] > 0), "the pupil is there");
        let skin = |c: &[u8; 4]| c[0].abs_diff(SKIN[0]) < 4 && c[1].abs_diff(SKIN[1]) < 4;
        let odd = colours[..192 * 64].iter().filter(|c| !skin(c) && c[0] > 60).count();
        assert!(odd < done.repainted_texels / 4, "no pale disc around it: {odd} of {}", done.repainted_texels);
    }

    #[test]
    fn a_ray_finds_the_pixel_it_was_sent_through() {
        let view =
            View { image: RgbaImage::new(300, 200), cam_to_world: crate::pixel_match::gauge_camera(), fov_x: 0.9, name: String::new() };
        let (from, dir) = view_ray(&view, 2.0, 210.5, 60.25);
        let p = add(from, scale(dir, 3.0));
        let (x, y, _) = view.project_cam(view.cam_to_world.inverse().transform_point3(crate::pixel_match::to_view_space(p, 2.0)));
        assert!((x - 210.5).abs() < 1e-2 && (y - 60.25).abs() < 1e-2, "{x} {y}");
    }

    #[test]
    fn a_spot_needs_no_more_than_a_point() {
        let read = |s: &str| serde_json::from_str::<Spot>(s).unwrap().checked();
        let plain = read(r#"{"point": [0, 1, 2]}"#).unwrap();
        assert_eq!((plain.mode, plain.size, plain.strength), (Mode::Fill, SIZE_DEFAULT, STRENGTH_DEFAULT));
        assert_eq!(read(r#"{"point": [0, 1, 2], "mode": "smooth", "strength": 9}"#).unwrap().strength, STRENGTH_MAX);
        assert!(read(r#"{"point": [0, 1, 2], "size": 3}"#).unwrap_err().contains("height"));
        assert!(read(r#"{"mode": "smooth"}"#).unwrap_err().contains("point"));
    }
}
