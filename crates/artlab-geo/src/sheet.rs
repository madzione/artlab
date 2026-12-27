//! A prop sheet taken apart (docs/props-and-painting.md#prop-sheets): one model of a picture with a grid of props becomes a list of
//! props, each with the turn that stands it up and faces it to the front.
//!
//! The sheet is upright as all models are (y up, the picture's camera towards +z, its left at −x), and the parts are never moved
//! themselves: the cameras saved with the sheet still fit them, and a turn is only applied where a prop is placed.

use std::collections::HashMap;

use rayon::prelude::*;

use crate::mesh::{TexturedMesh, V3, dot};

/// A loose part with less than this share of the sheet's triangles is a crumb: too small to be a prop by itself.
pub const CRUMB_SHARE: f32 = 0.01;
/// Boxes this close to each other, as a share of the sheet's size, touch.
pub const TOUCH: f32 = 0.01;
/// How far a prop may be tipped (degrees, about x and about the depth axis) to stand up. Sheets are drawn from 15 to 37° above and
/// hardly rolled; with much more room than that, a prop would be laid on its side.
pub const TILT_X_LIMIT: f32 = 45.0;
pub const TILT_Z_LIMIT: f32 = 20.0;
/// A prop is turned to the front only if its footprint gets smaller by more than this. Round props reach 3 %, soft ones 9 %, boxes 16 %
/// and more.
pub const YAW_WORTH: f32 = 0.10;
/// Closer than this to a turn of 45°, the front and a side are as good as each other.
pub const YAW_TIE: f32 = 5.0;

/// A rotation, row by row.
pub type Mat3 = [[f32; 3]; 3];

pub const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// `m` applied to a point.
pub fn apply(m: &Mat3, p: V3) -> V3 {
    m.map(|row| dot(row, p))
}

/// `b` first, then `a`.
pub fn mul(a: &Mat3, b: &Mat3) -> Mat3 {
    a.map(|row| std::array::from_fn(|c| (0..3).map(|k| row[k] * b[k][c]).sum()))
}

/// Tipped back or forward about x, then rolled about z.
pub fn tilt(x_deg: f32, z_deg: f32) -> Mat3 {
    let ((sx, cx), (sz, cz)) = (x_deg.to_radians().sin_cos(), z_deg.to_radians().sin_cos());
    mul(&[[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], &[[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
}

/// Turned about the vertical.
pub fn yaw(deg: f32) -> Mat3 {
    let (s, c) = deg.to_radians().sin_cos();
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}

/// Things that belong together, found pair by pair.
struct Groups(Vec<usize>);

impl Groups {
    fn new(n: usize) -> Self {
        Groups((0..n).collect())
    }
    fn of(&mut self, mut i: usize) -> usize {
        while self.0[i] != i {
            self.0[i] = self.0[self.0[i]];
            i = self.0[i];
        }
        i
    }
    fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.of(a), self.of(b));
        self.0[a.max(b)] = a.min(b);
    }
    /// The members of each group; groups and members in order.
    fn lists(&mut self) -> Vec<Vec<usize>> {
        let mut at = HashMap::new();
        let mut out: Vec<Vec<usize>> = vec![];
        for i in 0..self.0.len() {
            let k = *at.entry(self.of(i)).or_insert(out.len());
            if k == out.len() {
                out.push(vec![]);
            }
            out[k].push(i);
        }
        out
    }
}

/// A part seen from the front: left, bottom, right, top.
pub type Front = [f32; 4];

/// How far two boxes overlap along x and y; negative is a gap.
fn overlap(a: &Front, b: &Front) -> [f32; 2] {
    [a[2].min(b[2]) - a[0].max(b[0]), a[3].min(b[3]) - a[1].max(b[1])]
}

/// Which loose parts make up each prop. Parts of some size belong together when their boxes touch in the picture: a lid and its
/// chest. Crumbs come second and never join two props: a heap of them that touches a prop goes to the one it overlaps most, and one
/// by itself is only a prop if the whole heap has some size (a pile of coins). `triangles` is each part's size.
pub fn props_of(boxes: &[Front], triangles: &[usize], touch: f32, crumb_share: f32) -> Vec<Vec<usize>> {
    let some_size = crumb_share * triangles.iter().sum::<usize>() as f32;
    let crumb = |i: usize| (triangles[i] as f32) < some_size;
    let near = |a: usize, b: usize| overlap(&boxes[a], &boxes[b]).iter().all(|d| *d >= -touch);
    let mut groups = Groups::new(boxes.len());
    for a in 0..boxes.len() {
        for b in a + 1..boxes.len() {
            if crumb(a) == crumb(b) && near(a, b) {
                groups.join(a, b);
            }
        }
    }
    let (heaps, mut props): (Vec<_>, Vec<_>) = groups.lists().into_iter().partition(|g| crumb(g[0]));
    let whole = props.len();
    for heap in heaps {
        // How much of the heap lies on a prop, counting a mere touch as next to nothing.
        let on = |prop: &Vec<usize>| -> f32 {
            let pairs = heap.iter().flat_map(|&h| prop.iter().map(move |&p| (h, p))).filter(|&(h, p)| near(h, p));
            pairs.map(|(h, p)| overlap(&boxes[h], &boxes[p]).iter().map(|d| (d + touch).max(1e-6)).product::<f32>()).sum()
        };
        let best = (0..whole).map(|k| (k, on(&props[k]))).max_by(|a, b| a.1.total_cmp(&b.1)).filter(|b| b.1 > 0.0);
        if let Some((k, _)) = best {
            props[k].extend(heap);
        } else if heap.iter().map(|&i| triangles[i]).sum::<usize>() as f32 >= some_size {
            props.push(heap);
        }
    }
    props.iter_mut().for_each(|p| p.sort_unstable());
    props
}

/// The order in which one reads: row by row from the top, each from the left. Rows are the division of all heights into groups that
/// fits best, where one more row has to be worth it, so a row may sag or hold things of different sizes.
pub fn reading_order(centres: &[[f32; 2]], heights: &[f32]) -> Vec<usize> {
    /// What a row costs, in squared typical heights.
    const ROW: f32 = 0.2;
    let n = centres.len();
    if n == 0 {
        return vec![];
    }
    let mut sizes = heights.to_vec();
    sizes.sort_by(f32::total_cmp);
    let unit = sizes[n / 2].max(1e-9);
    let mut down: Vec<usize> = (0..n).collect();
    down.sort_by(|&a, &b| centres[b][1].total_cmp(&centres[a][1]));
    let y: Vec<f32> = down.iter().map(|&i| centres[i][1] / unit).collect();
    let scatter = |row: &[f32]| {
        let mean = row.iter().sum::<f32>() / row.len() as f32;
        row.iter().map(|v| (v - mean).powi(2)).sum::<f32>()
    };
    // The cheapest division of the first `end` things, and where its last row starts.
    let mut best: Vec<(f32, usize)> = vec![(0.0, 0)];
    for end in 1..=n {
        let last_row = |start: usize| (best[start].0 + ROW + scatter(&y[start..end]), start);
        best.push((0..end).map(last_row).min_by(|a, b| a.0.total_cmp(&b.0)).unwrap());
    }
    let mut rows = vec![];
    let mut end = n;
    while end > 0 {
        let start = best[end].1;
        let mut row = down[start..end].to_vec();
        row.sort_by(|&a, &b| centres[a][0].total_cmp(&centres[b][0]));
        rows.push(row);
        end = start;
    }
    rows.into_iter().rev().flatten().collect()
}

/// The points that stick out furthest in many directions evenly spread. A turned shape's box only depends on these, and there are
/// a few hundred of them instead of a hundred thousand.
fn outermost(points: &[V3]) -> Vec<V3> {
    const DIRECTIONS: usize = 1500;
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    let mut found: Vec<usize> = (0..DIRECTIONS)
        .into_par_iter()
        .filter_map(|k| {
            let y = 1.0 - (2 * k + 1) as f32 / DIRECTIONS as f32;
            let (s, c) = (golden * k as f32).sin_cos();
            let r = (1.0 - y * y).sqrt();
            let dir = [r * c, y, r * s];
            (0..points.len()).max_by(|&a, &b| dot(points[a], dir).total_cmp(&dot(points[b], dir)))
        })
        .collect();
    found.sort_unstable();
    found.dedup();
    found.into_iter().map(|i| points[i]).collect()
}

/// Volume of the upright box around turned points.
fn box_volume(points: &[V3], turn: &Mat3) -> f32 {
    turn.iter()
        .map(|axis| {
            let (lo, hi) = points.iter().map(|p| dot(*axis, *p)).fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
            (hi - lo).max(1e-6)
        })
        .product()
}

/// The tilt within the given limits that gives the tightest box: the best of a coarse grid, then ever smaller steps from there. Of
/// tilts that are as good as each other (a ball's), the smaller one.
fn tightest(points: &[V3], x_limit: f32, z_limit: f32) -> (f32, f32) {
    const COARSE: f32 = 2.5;
    let points = outermost(points);
    if points.is_empty() {
        return (0.0, 0.0);
    }
    let cost = |x: f32, z: f32| box_volume(&points, &tilt(x, z)) * (1.0 + 1e-4 * (x.abs() + z.abs()));
    let steps = |limit: f32| {
        let n = (limit / COARSE) as i32;
        (-n..=n).map(|k| k as f32 * COARSE)
    };
    let grid: Vec<(f32, f32)> = steps(x_limit).flat_map(|x| steps(z_limit).map(move |z| (x, z))).collect();
    let mut best = grid.into_par_iter().map(|(x, z)| (cost(x, z), x, z)).min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    let mut step = COARSE / 2.0;
    while step > 0.02 {
        let around = [(step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)];
        let next = around
            .iter()
            .map(|(dx, dz)| ((best.1 + dx).clamp(-x_limit, x_limit), (best.2 + dz).clamp(-z_limit, z_limit)))
            .map(|(x, z)| (cost(x, z), x, z))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        if next.0 < best.0 {
            best = next;
        } else {
            step /= 2.0;
        }
    }
    (best.1, best.2)
}

/// How to tip a prop (degrees, for [`tilt`]) so that it stands.
pub fn standing_tilt(points: &[V3]) -> (f32, f32) {
    tightest(points, TILT_X_LIMIT, TILT_Z_LIMIT)
}

/// The same without a roll. A picture taken from above tips a model about x only, and with a roll to play with, the tightest box
/// leans whatever isn't a box: characters with their arms out came out rolled by 10 to 19°.
pub fn best_pitch(points: &[V3]) -> f32 {
    tightest(points, TILT_X_LIMIT, 0.0).0
}

/// The turn about the vertical, at most 45° either way, that gives a standing prop the smallest footprint, and by what share it is
/// smaller than without. The smallest rectangle around a shape has a side along one of the edges of its hull, so only those are tried.
pub fn front_turn(points: &[V3]) -> (f32, f32) {
    let hull = hull(&points.iter().map(|p| [p[0], p[2]]).collect::<Vec<_>>());
    let area = |deg: f32| {
        let (s, c) = deg.to_radians().sin_cos();
        let size = |a: f32, b: f32| {
            let (lo, hi) = hull.iter().map(|p| a * p[0] + b * p[1]).fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
            hi - lo
        };
        size(c, s) * size(-s, c)
    };
    if hull.len() < 3 {
        return (0.0, 0.0);
    }
    let (as_is, mut best) = (area(0.0), (0.0, area(0.0)));
    for (i, p) in hull.iter().enumerate() {
        let q = hull[(i + 1) % hull.len()];
        let edge = (q[1] - p[1]).atan2(q[0] - p[0]).to_degrees();
        let turn = edge - (edge / 90.0).round() * 90.0;
        let a = area(turn);
        if a < best.1 {
            best = (turn, a);
        }
    }
    (best.0, 1.0 - best.1 / as_is.max(1e-12))
}

/// The convex hull of points in the plane, going round.
fn hull(points: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut sorted = points.to_vec();
    sorted.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    sorted.dedup();
    let half = |points: &mut dyn Iterator<Item = [f32; 2]>| {
        let mut out: Vec<[f32; 2]> = vec![];
        for p in points {
            while let [.., a, b] = out[..] {
                if (b[0] - a[0]) * (p[1] - a[1]) > (b[1] - a[1]) * (p[0] - a[0]) {
                    break;
                }
                out.pop();
            }
            out.push(p);
        }
        out.pop();
        out
    };
    let mut out = half(&mut sorted.iter().copied());
    out.extend(half(&mut sorted.iter().rev().copied()));
    out
}

/// Whether a prop turned by this much may as well show its side.
pub fn is_tie(deg: f32) -> bool {
    deg.abs() > 45.0 - YAW_TIE
}

/// Names for `count` props: those given, in reading order, then `prop_NN` after the place in the sheet. No name comes twice, since
/// props are files: a second barrel is `barrel_2`.
pub fn prop_names(count: usize, given: &[String]) -> Vec<String> {
    let mut names: Vec<String> = Vec::with_capacity(count);
    for i in 0..count {
        let free = |name: &String| !names.contains(name);
        let name = match given.get(i) {
            Some(g) => std::iter::once(g.clone()).chain((2..).map(|k| format!("{g}_{k}"))).find(free),
            None => (i + 1..).map(|k| format!("prop_{k:02}")).find(free),
        };
        names.extend(name);
    }
    names
}

/// One prop of a sheet.
#[derive(Debug, Clone)]
pub struct Prop {
    pub name: String,
    /// Which of the sheet's triangles it consists of.
    pub triangles: Vec<usize>,
    /// How it is tipped to stand (degrees, for [`tilt`]).
    pub tilt: (f32, f32),
    /// How it is turned to the front (degrees); 0 when that isn't worth it.
    pub yaw: f32,
    /// What the best turn takes off its footprint.
    pub yaw_gain: f32,
    /// It was turned, but its side may be the front.
    pub yaw_tie: bool,
    /// The person's own turn (degrees), on top of it all.
    pub extra_turn: f32,
}

impl Prop {
    /// All its turns in one.
    pub fn rotation(&self) -> Mat3 {
        mul(&yaw(self.yaw + self.extra_turn), &tilt(self.tilt.0, self.tilt.1))
    }
}

#[derive(Debug, Clone)]
pub struct Split {
    pub props: Vec<Prop>,
    pub loose_parts: usize,
    /// Loose parts that belong to no prop.
    pub crumbs: usize,
}

/// The triangles of each piece that hangs together. glTF repeats a vertex along the seams of its texture, so vertices count as one
/// when they are in the same place.
pub fn loose_parts(mesh: &TexturedMesh) -> Vec<Vec<usize>> {
    let mut first_at = HashMap::with_capacity(mesh.positions.len());
    let place: Vec<usize> =
        mesh.positions.iter().enumerate().map(|(i, p)| *first_at.entry(p.map(|c| (c + 0.0).to_bits())).or_insert(i)).collect();
    let mut groups = Groups::new(mesh.positions.len());
    for t in &mesh.triangles {
        let [a, b, c] = t.map(|i| place[i as usize]);
        groups.join(a, b);
        groups.join(a, c);
    }
    let mut part_of = HashMap::new();
    let mut parts: Vec<Vec<usize>> = vec![];
    for (i, t) in mesh.triangles.iter().enumerate() {
        let k = *part_of.entry(groups.of(place[t[0] as usize])).or_insert(parts.len());
        if k == parts.len() {
            parts.push(vec![]);
        }
        parts[k].push(i);
    }
    parts
}

/// The corners of some of a mesh's triangles.
fn corners<'a>(mesh: &'a TexturedMesh, triangles: &'a [usize]) -> impl Iterator<Item = V3> + 'a {
    triangles.iter().flat_map(|&t| mesh.triangles[t]).map(|i| mesh.positions[i as usize])
}

/// Take a sheet apart. `names` are the props' names in reading order, `turns` the person's own turns by name. With `straighten` off
/// the props are only found, not stood up or turned.
pub fn split(mesh: &TexturedMesh, names: &[String], turns: &HashMap<String, f32>, straighten: bool) -> Split {
    let front = |triangles: &[usize]| {
        corners(mesh, triangles)
            .fold([f32::MAX, f32::MAX, f32::MIN, f32::MIN], |b, p| [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])])
    };
    let parts = loose_parts(mesh);
    let boxes: Vec<Front> = parts.par_iter().map(|p| front(p)).collect();
    let sizes: Vec<usize> = parts.iter().map(Vec::len).collect();
    let all = boxes
        .iter()
        .fold([f32::MAX, f32::MAX, f32::MIN, f32::MIN], |a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]);
    let touch = TOUCH * (all[2] - all[0]).max(all[3] - all[1]).max(0.0);
    let groups = props_of(&boxes, &sizes, touch, CRUMB_SHARE);
    let used: usize = groups.iter().map(Vec::len).sum();

    let triangles: Vec<Vec<usize>> = groups
        .iter()
        .map(|g| {
            let mut t: Vec<usize> = g.iter().flat_map(|&p| parts[p].iter().copied()).collect();
            t.sort_unstable();
            t
        })
        .collect();
    let seen: Vec<Front> = triangles.iter().map(|t| front(t)).collect();
    let centres: Vec<[f32; 2]> = seen.iter().map(|b| [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0]).collect();
    let heights: Vec<f32> = seen.iter().map(|b| b[3] - b[1]).collect();
    let props = reading_order(&centres, &heights)
        .into_iter()
        .zip(prop_names(triangles.len(), names))
        .map(|(i, name)| {
            let mut prop = Prop {
                extra_turn: turns.get(&name).copied().unwrap_or(0.0),
                name,
                triangles: triangles[i].clone(),
                tilt: (0.0, 0.0),
                yaw: 0.0,
                yaw_gain: 0.0,
                yaw_tie: false,
            };
            if straighten {
                let points: Vec<V3> = corners(mesh, &prop.triangles).collect();
                prop.tilt = standing_tilt(&points);
                let stand = tilt(prop.tilt.0, prop.tilt.1);
                let (turn, gain) = front_turn(&points.iter().map(|p| apply(&stand, *p)).collect::<Vec<_>>());
                prop.yaw_gain = gain;
                if gain > YAW_WORTH {
                    prop.yaw = turn;
                    prop.yaw_tie = is_tie(turn);
                }
            }
            prop
        })
        .collect();
    Split { props, loose_parts: parts.len(), crumbs: parts.len() - used }
}

/// A prop as a mesh of its own, where it was in the sheet and with the sheet's textures.
pub fn prop_mesh(sheet: &TexturedMesh, prop: &Prop) -> TexturedMesh {
    let mut out = TexturedMesh {
        positions: vec![],
        normals: vec![],
        uvs: vec![],
        triangles: Vec::with_capacity(prop.triangles.len()),
        base_color: sheet.base_color.clone(),
        metal_rough: sheet.metal_rough.clone(),
    };
    let mut new_index: HashMap<u32, u32> = HashMap::new();
    for &t in &prop.triangles {
        let corner = sheet.triangles[t].map(|old| {
            *new_index.entry(old).or_insert_with(|| {
                let i = old as usize;
                out.positions.push(sheet.positions[i]);
                out.normals.extend(sheet.normals.get(i));
                out.uvs.extend(sheet.uvs.get(i));
                out.positions.len() as u32 - 1
            })
        });
        out.triangles.push(corner);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box of the given size as a mesh, twelve triangles, turned and then moved.
    fn block(mesh: &mut TexturedMesh, size: V3, turn: &Mat3, at: V3) {
        let base = mesh.positions.len() as u32;
        for k in 0..8 {
            let p = std::array::from_fn(|c| if k >> c & 1 == 1 { size[c] / 2.0 } else { -size[c] / 2.0 });
            let q = apply(turn, p);
            mesh.positions.push(std::array::from_fn(|c| q[c] + at[c]));
            mesh.normals.push([0.0, 1.0, 0.0]);
            mesh.uvs.push([0.0, 0.0]);
        }
        for [a, b, c, d] in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
            mesh.triangles.extend([[a, b, c], [a, c, d]].map(|t: [u32; 3]| t.map(|i| i + base)));
        }
    }

    fn empty() -> TexturedMesh {
        TexturedMesh { positions: vec![], normals: vec![], uvs: vec![], triangles: vec![], base_color: None, metal_rough: None }
    }

    #[test]
    fn turns_follow_each_other() {
        let both = mul(&yaw(90.0), &tilt(90.0, 0.0));
        let p = apply(&both, [0.0, 1.0, 0.0]);
        // Up is tipped to the front, and the front is turned to +x.
        assert!((p[0] - 1.0).abs() < 1e-6 && p[1].abs() < 1e-6 && p[2].abs() < 1e-6, "{p:?}");
    }

    #[test]
    fn parts_find_their_prop() {
        let chest = [0.0, 0.0, 2.0, 1.0];
        let lid = [0.0, 1.005, 2.0, 1.4];
        let lamp = [4.0, 0.0, 5.0, 2.0];
        // One crumb lies across both, mostly on the lamp; one is alone; ten make a heap of some size.
        let (between, alone) = ([1.9, 0.5, 5.0, 0.6], [9.0, 9.0, 9.1, 9.1]);
        let heap = [7.0, 0.0, 7.5, 0.2];
        let mut boxes = vec![chest, between, lid, lamp, alone];
        let mut sizes = vec![5000, 40, 700, 4000, 40];
        boxes.extend([heap; 10]);
        sizes.extend([40; 10]);
        let props = props_of(&boxes, &sizes, 0.01, 0.01);
        assert_eq!(props, [vec![0, 2], vec![1, 3], (5..15).collect()]);
    }

    #[test]
    fn rows_may_sag_and_hold_different_sizes() {
        // Three rows of three from the top left; each prop a little lower than the one before.
        let centres: Vec<[f32; 2]> = (0..9).map(|i| [(i % 3) as f32 * 2.0, -((i / 3) as f32) * 1.6 - (i % 3) as f32 * 0.15]).collect();
        let shuffled = [4, 0, 8, 2, 6, 1, 7, 3, 5];
        let order = reading_order(&shuffled.map(|i: usize| centres[i]), &[1.0, 0.4, 1.0, 1.2, 1.0, 0.9, 1.0, 0.6, 1.0]);
        assert_eq!(order.iter().map(|&i| shuffled[i]).collect::<Vec<_>>(), (0..9).collect::<Vec<_>>());
        assert!(reading_order(&[], &[]).is_empty());
    }

    #[test]
    fn a_sheet_is_taken_apart_and_stood_up() {
        // Two boxes as a camera 25° above sees them: tipped towards it. The second is also turned by 30°, the lid is loose.
        let mut sheet = empty();
        let tipped = tilt(25.0, 0.0);
        block(&mut sheet, [1.0, 0.6, 0.5], &mul(&tipped, &yaw(30.0)), [3.0, 0.0, 0.0]);
        block(&mut sheet, [0.8, 1.2, 0.8], &tipped, [0.0, 0.0, 0.0]);
        block(&mut sheet, [0.2, 0.2, 0.2], &tipped, [0.0, 0.55, 0.0]);
        let turns = HashMap::from([("crate".to_string(), 90.0)]);
        let found = split(&sheet, &["cupboard".into(), "crate".into()], &turns, true);
        assert_eq!((found.loose_parts, found.crumbs, found.props.len()), (3, 0, 2));
        let [cupboard, chest] = &found.props[..] else { panic!() };
        assert_eq!((cupboard.name.as_str(), cupboard.triangles.len(), chest.name.as_str()), ("cupboard", 24, "crate"));
        assert!((chest.tilt.0 + 25.0).abs() < 0.2 && chest.tilt.1.abs() < 0.2, "{:?}", chest.tilt);
        assert!((chest.yaw + 30.0).abs() < 0.2 && chest.yaw_gain > YAW_WORTH && !chest.yaw_tie, "{chest:?}");
        // The whole turn undoes the picture's, but for the quarter that was asked for.
        let up = apply(&chest.rotation(), apply(&tipped, [0.0, 1.0, 0.0]));
        assert!(up[1] > 0.9999);
        let own = prop_mesh(&sheet, chest);
        assert_eq!((own.positions.len(), own.triangles.len()), (8, 12));
        assert!(own.positions.iter().all(|p| p[0] > 2.0), "it stays where it was");
        // Not straightened, they are the same props.
        let plain = split(&sheet, &[], &HashMap::new(), false);
        assert_eq!((plain.props[1].rotation(), &plain.props[1].triangles), (IDENTITY, &chest.triangles));
    }

    #[test]
    fn round_things_are_left_as_they_are() {
        let ball: Vec<V3> = (0..2000)
            .map(|k| {
                let y = 1.0 - (2 * k + 1) as f32 / 2000.0;
                let (s, c) = (2.4 * k as f32).sin_cos();
                [(1.0 - y * y).sqrt() * c, y, (1.0 - y * y).sqrt() * s]
            })
            .collect();
        assert!(front_turn(&ball).1 < 0.03);
        assert_eq!(front_turn(&[]), (0.0, 0.0));
        assert_eq!(standing_tilt(&[]), (0.0, 0.0));
    }

    #[test]
    fn a_pitch_ignores_the_roll() {
        let mut m = empty();
        block(&mut m, [1.0, 2.0, 0.6], &tilt(-18.0, 0.0), [0.0; 3]);
        assert!((best_pitch(&m.positions) - 18.0).abs() < 0.2);
    }

    #[test]
    fn a_turn_close_to_45_is_a_tie() {
        assert!(is_tie(-42.0) && is_tie(45.0) && !is_tie(38.0));
    }

    #[test]
    fn no_name_comes_twice() {
        let names = |count, given: &[&str]| prop_names(count, &given.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(names(3, &["prop_02"]), ["prop_02", "prop_03", "prop_04"]);
        assert_eq!(names(3, &["barrel", "barrel"]), ["barrel", "barrel_2", "prop_03"]);
        assert_eq!(names(1, &["pot", "pan"]), ["pot"]);
    }
}
