//! Things taken out of a picture (docs/image-studio.md#extract): SAM 3's masks have 288 × 288 cells whatever the picture's size.
//! [`fit`] gives one BEN3's outline, and [`lift`] makes the transparent picture from it, without the
//! old background's colour in its rim.

use image::{GrayImage, Luma, Rgba, RgbaImage, imageops};

/// Cells of a SAM 3 mask along each side.
pub const MASK_CELLS: u32 = 288;

/// Left, top, right, bottom (exclusive), in pixels.
pub type Box2 = [u32; 4];

/// The box around everything at least half inside `mask`.
pub fn bounds(mask: &GrayImage) -> Option<Box2> {
    let mut b = [u32::MAX, u32::MAX, 0, 0];
    for (x, y, v) in mask.enumerate_pixels() {
        if v.0[0] >= 128 {
            b = [b[0].min(x), b[1].min(y), b[2].max(x + 1), b[3].max(y + 1)];
        }
    }
    (b[2] > 0).then_some(b)
}

/// `b` with `by` pixels more on every side, inside a picture of `w` × `h`.
pub fn grown(b: Box2, by: u32, w: u32, h: u32) -> Box2 {
    [b[0].saturating_sub(by), b[1].saturating_sub(by), (b[2] + by).min(w), (b[3] + by).min(h)]
}

/// A SAM 3 mask (its own cells) over a picture of `w` × `h`.
pub fn enlarged(cells: &GrayImage, w: u32, h: u32) -> GrayImage {
    imageops::resize(cells, w, h, imageops::FilterType::Triangle)
}

/// How sure a SAM 3 mask is (0 to 255) at a place in the picture, given in shares of its width and height.
pub fn sure_at(cells: &GrayImage, x: f32, y: f32) -> f32 {
    let (w, h) = cells.dimensions();
    let (fx, fy) = ((x * w as f32 - 0.5).clamp(0.0, w as f32 - 1.0), (y * h as f32 - 0.5).clamp(0.0, h as f32 - 1.0));
    let (x0, y0) = (fx as u32, fy as u32);
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    let at = |x: u32, y: u32| cells.get_pixel(x.min(w - 1), y.min(h - 1)).0[0] as f32;
    let row = |y: u32| at(x0, y) * (1.0 - tx) + at(x0 + 1, y) * tx;
    row(y0) * (1.0 - ty) + row(y0 + 1) * ty
}

/// The box a mask fills in a picture of `w` × `h`.
fn filled(cells: &GrayImage, w: u32, h: u32) -> Option<Box2> {
    let (cw, ch) = cells.dimensions();
    let [x0, y0, x1, y1] = bounds(cells)?;
    Some([x0 * w / cw, y0 * h / ch, (x1 * w).div_ceil(cw), (y1 * h).div_ceil(ch)])
}

/// The thing under a mask, cut out roughly and at most `side` pixels big: enough to recognise it in a list.
pub fn small(picture: &RgbaImage, cells: &GrayImage, side: u32) -> Option<RgbaImage> {
    let (w, h) = picture.dimensions();
    let [x0, y0, x1, y1] = filled(cells, w, h)?;
    let (bw, bh) = ((x1 - x0).max(1), (y1 - y0).max(1));
    let k = (side as f32 / bw.max(bh) as f32).min(1.0);
    let (sw, sh) = (((bw as f32 * k) as u32).max(1), ((bh as f32 * k) as u32).max(1));
    let part = imageops::crop_imm(picture, x0, y0, bw, bh);
    let mut out = imageops::thumbnail(&*part, sw, sh);
    for (x, y, p) in out.enumerate_pixels_mut() {
        let (px, py) = (x0 as f32 + (x as f32 + 0.5) / k, y0 as f32 + (y as f32 + 0.5) / k);
        let a = ((sure_at(cells, px / w as f32, py / h as f32) - 64.0) / 128.0).clamp(0.0, 1.0);
        p.0[3] = (p.0[3] as f32 * a) as u8;
    }
    Some(out)
}

/// `cells` without its small holes, a harness on a dog: the cut-out fills them where they are solid, and a line around them would look like
/// scribble.
fn closed(cells: &GrayImage) -> GrayImage {
    const PINHOLE: usize = 300;
    let (w, h) = cells.dimensions();
    let mut out = cells.clone();
    let mut seen = vec![false; (w * h) as usize];
    for start in 0..w * h {
        if seen[start as usize] || cells.get_pixel(start % w, start / w).0[0] >= 128 {
            continue;
        }
        seen[start as usize] = true;
        let (mut hole, mut at, mut border) = (vec![start], 0, false);
        while at < hole.len() {
            let (x, y) = (hole[at] % w, hole[at] / w);
            at += 1;
            border |= x == 0 || y == 0 || x + 1 == w || y + 1 == h;
            for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
                if nx < w && ny < h && !seen[(ny * w + nx) as usize] && cells.get_pixel(nx, ny).0[0] < 128 {
                    seen[(ny * w + nx) as usize] = true;
                    hole.push(ny * w + nx);
                }
            }
        }
        if !border && hole.len() <= PINHOLE {
            hole.iter().for_each(|k| out.put_pixel(k % w, k / w, Luma([255])));
        }
    }
    out
}

/// A mask as something to lay over a picture shown at `w` × `h`: filled faintly in `colour`, with a line along its edge. Only
/// the part it covers, and where that is.
pub fn lit(cells: &GrayImage, w: u32, h: u32, colour: [u8; 3]) -> Option<(Box2, RgbaImage)> {
    const LINE: f32 = 1.5;
    let cells = &closed(cells);
    let b = grown(filled(cells, w, h)?, 2, w, h);
    let inside =
        |x: f32, y: f32| x >= 0.0 && y >= 0.0 && x < w as f32 && y < h as f32 && sure_at(cells, x / w as f32, y / h as f32) >= 128.0;
    let [r, g, bl] = colour;
    let img = RgbaImage::from_fn(b[2] - b[0], b[3] - b[1], |x, y| {
        let (x, y) = ((b[0] + x) as f32 + 0.5, (b[1] + y) as f32 + 0.5);
        if !inside(x, y) {
            return Rgba([r, g, bl, 0]);
        }
        let edge = (-1..=1).any(|dx| (-1..=1).any(|dy| !inside(x + dx as f32 * LINE, y + dy as f32 * LINE)));
        Rgba([r, g, bl, if edge { 255 } else { 56 }])
    });
    Some((b, img))
}

/// How much two masks of one size share of what both cover, 0 to 1.
pub fn overlap(a: &GrayImage, b: &GrayImage) -> f32 {
    let (mut both, mut any) = (0u32, 0u32);
    for (p, q) in a.pixels().zip(b.pixels()) {
        let (p, q) = (p.0[0] >= 128, q.0[0] >= 128);
        both += u32::from(p && q);
        any += u32::from(p || q);
    }
    if any == 0 { 0.0 } else { both as f32 / any as f32 }
}

/// Red outlines around the things under `masks` (their own cells) for a picture of `w` × `h`, transparent elsewhere: they show
/// an edit what to take out. At most 1024 pixels wide.
pub fn outlines(masks: &[GrayImage], w: u32, h: u32) -> RgbaImage {
    let k = (1024.0 / w.max(h) as f32).min(1.0);
    let (w, h) = (((w as f32 * k) as u32).max(1), ((h as f32 * k) as u32).max(1));
    let r = (w.max(h) / 200).max(2);
    let mut out = RgbaImage::new(w, h);
    for m in masks {
        let near = crate::studio::grow_by(&enlarged(m, w, h), r);
        let line = crate::studio::grow_by(&near, r);
        for ((o, a), b) in out.pixels_mut().zip(line.pixels()).zip(near.pixels()) {
            if a.0[0] >= 128 && b.0[0] < 128 {
                *o = Rgba([255, 0, 0, 255]);
            }
        }
    }
    out
}

/// Where a picture may change when the things under `masks` (their own cells) are taken out of it: the things, a wide soft
/// rim, and wherever `drawn` differs clearly from `original` (their shadows). White is changed; about 512 pixels wide.
pub fn emptied(masks: &[GrayImage], original: &RgbaImage, drawn: &RgbaImage) -> GrayImage {
    let (w, h) = original.dimensions();
    let k = (512.0 / w.max(h) as f32).min(1.0);
    let (sw, sh) = (((w as f32 * k) as u32).max(1), ((h as f32 * k) as u32).max(1));
    let (uw, uh) = (sw as usize, sh as usize);
    let mut core = vec![0.0f32; uw * uh];
    for m in masks {
        for (c, v) in core.iter_mut().zip(enlarged(m, sw, sh).pixels()) {
            *c = c.max(f32::from(v.0[0] >= 128));
        }
    }
    // Everything a thing is within 14 pixels of (of 512), softly.
    let rim = blur(&core, uw, uh, 14);
    let small = |p: &RgbaImage| imageops::thumbnail(p, sw, sh);
    let (o, d) = (small(original), small(drawn));
    // An edit shifts the whole picture's tone a little: what changed is what differs more than most of it does.
    let diff: [Vec<f32>; 3] = std::array::from_fn(|c| {
        let raw: Vec<f32> = o.pixels().zip(d.pixels()).map(|(o, d)| d.0[c] as f32 - o.0[c] as f32).collect();
        let mut sorted = raw.clone();
        sorted.sort_by(f32::total_cmp);
        let mid = sorted[sorted.len() / 2];
        blur(&raw.iter().map(|v| v - mid).collect::<Vec<_>>(), uw, uh, 4)
    });
    let changed: Vec<f32> = (0..uw * uh)
        .map(|i| {
            let most = diff.iter().map(|c| c[i].abs()).fold(0.0, f32::max);
            ((most - 14.0) / 16.0).clamp(0.0, 1.0)
        })
        .collect();
    let changed = blur(&changed, uw, uh, 4);
    GrayImage::from_fn(sw, sh, |x, y| {
        let i = (y * sw + x) as usize;
        let v = (rim[i] * 12.0).min(1.0).max((changed[i] * 2.0).min(1.0));
        Luma([(v * 255.0).round() as u8])
    })
}

/// `drawn` in the tones of `original`: an edit redraws the whole picture a little greener or harder, which shows where only
/// a part of it is kept. How far it is off is measured where nothing changed (`changed` is black) and carried into the rest.
pub fn toned(original: &RgbaImage, drawn: &RgbaImage, changed: &GrayImage) -> RgbaImage {
    let (sw, sh) = changed.dimensions();
    let (uw, uh) = (sw as usize, sh as usize);
    let small = |p: &RgbaImage| imageops::thumbnail(p, sw, sh);
    let (o, d) = (small(original), small(drawn));
    let same: Vec<f32> = changed.pixels().map(|v| f32::from(v.0[0] < 8)).collect();
    let n: f32 = same.iter().sum();
    if n < (uw * uh) as f32 * 0.05 {
        return drawn.clone();
    }
    // Contrast for the whole picture, then what is still off, from nearby.
    let mut gain = [1.0f32; 3];
    let mut mean = [0.0f32; 3];
    let near = (uw.max(uh) / 24).max(4);
    let weight: Vec<Vec<f32>> = [near, near * 6].iter().map(|r| blur(&same, uw, uh, *r)).collect();
    let mut off = vec![[0.0f32; 3]; uw * uh];
    for c in 0..3 {
        let stats = |p: &RgbaImage| {
            let sum = |f: &dyn Fn(f32) -> f32| p.pixels().zip(&same).map(|(v, w)| f(v.0[c] as f32) * w).sum::<f32>() / n;
            let m = sum(&|v| v);
            (m, sum(&|v| (v - m) * (v - m)).sqrt())
        };
        let ((mo, so), (md, sd)) = (stats(&o), stats(&d));
        gain[c] = (so / sd.max(1.0)).clamp(0.7, 1.4);
        mean[c] = md;
        let left: Vec<f32> = (0..uw * uh)
            .map(|i| {
                let (x, y) = ((i % uw) as u32, (i / uw) as u32);
                (o.get_pixel(x, y).0[c] as f32 - md - (d.get_pixel(x, y).0[c] as f32 - md) * gain[c]) * same[i]
            })
            .collect();
        let sums: Vec<Vec<f32>> = [near, near * 6].iter().map(|r| blur(&left, uw, uh, *r)).collect();
        for (i, v) in off.iter_mut().enumerate() {
            // From close by where something unchanged is close by, else from further away, else what the picture is off as a whole.
            let mut value = mo - md;
            for k in [1, 0] {
                let t = (weight[k][i] * 8.0).min(1.0);
                value = value * (1.0 - t) + sums[k][i] / weight[k][i].max(1e-4) * t;
            }
            v[c] = value;
        }
    }
    let (w, h) = drawn.dimensions();
    let at = |x: u32, y: u32, c: usize| off[y as usize * uw + x as usize][c];
    RgbaImage::from_fn(w, h, |x, y| {
        let p = drawn.get_pixel(x, y).0;
        // Between the small picture's pixels.
        let (fx, fy) = (
            ((x as f32 + 0.5) * sw as f32 / w as f32 - 0.5).clamp(0.0, sw as f32 - 1.0),
            ((y as f32 + 0.5) * sh as f32 / h as f32 - 0.5).clamp(0.0, sh as f32 - 1.0),
        );
        let (x0, y0) = (fx as u32, fy as u32);
        let (x1, y1, tx, ty) = ((x0 + 1).min(sw - 1), (y0 + 1).min(sh - 1), fx.fract(), fy.fract());
        let mut q = p;
        for c in 0..3 {
            let a = at(x0, y0, c) * (1.0 - tx) + at(x1, y0, c) * tx;
            let b = at(x0, y1, c) * (1.0 - tx) + at(x1, y1, c) * tx;
            let v = mean[c] + (p[c] as f32 - mean[c]) * gain[c] + a * (1.0 - ty) + b * ty;
            q[c] = v.round().clamp(0.0, 255.0) as u8;
        }
        Rgba(q)
    })
}

/// The picture without the things under `masks`: `drawn` (an edit of all of it) where they and their shadows were, in the
/// original's tones, and `original` everywhere else.
pub fn without(masks: &[GrayImage], original: &RgbaImage, drawn: &RgbaImage) -> RgbaImage {
    let first = toned(original, drawn, &emptied(masks, original, drawn));
    // In the right tones it is clearer what changed.
    let changed = emptied(masks, original, &first);
    crate::studio::paste_into(original, &toned(original, drawn, &changed), &changed)
}

/// Whether the things under `masks` are gone from `drawn`: most of what they covered looks different now.
pub fn gone(masks: &[GrayImage], original: &RgbaImage, drawn: &RgbaImage) -> bool {
    let n = 256;
    let small = |p: &RgbaImage| imageops::thumbnail(p, n, n);
    let (o, d) = (small(original), small(drawn));
    masks.iter().all(|m| {
        let m = enlarged(m, n, n);
        let (mut all, mut changed) = (0u32, 0u32);
        for ((m, o), d) in m.pixels().zip(o.pixels()).zip(d.pixels()) {
            if m.0[0] >= 128 {
                all += 1;
                changed += u32::from((0..3).any(|c| o.0[c].abs_diff(d.0[c]) > 24));
            }
        }
        changed * 5 >= all * 2
    })
}

/// Means over (2r + 1)² windows, cut off at the borders.
fn blur(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut mid = vec![0.0f32; src.len()];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let mut sum: f64 = row[..r.min(w)].iter().map(|v| *v as f64).sum();
        for x in 0..w {
            if x + r < w {
                sum += row[x + r] as f64;
            }
            if x > r {
                sum -= row[x - r - 1] as f64;
            }
            let n = (x + r).min(w - 1) - x.saturating_sub(r) + 1;
            mid[y * w + x] = (sum / n as f64) as f32;
        }
    }
    let mut out = vec![0.0f32; src.len()];
    let mut sums = vec![0.0f64; w];
    for y in 0..r.min(h) {
        for x in 0..w {
            sums[x] += mid[y * w + x] as f64;
        }
    }
    for y in 0..h {
        let n = (y + r).min(h - 1) - y.saturating_sub(r) + 1;
        for x in 0..w {
            if y + r < h {
                sums[x] += mid[(y + r) * w + x] as f64;
            }
            if y > r {
                sums[x] -= mid[(y - r - 1) * w + x] as f64;
            }
            out[y * w + x] = (sums[x] / n as f64) as f32;
        }
    }
    out
}

/// Holes of a mask that BEN3 sees as solid are filled up to this share of the thing: a dark strap SAM 3 missed, not a
/// thing held in front.
const HOLE_SHARE: f32 = 0.03;

/// The alpha of the thing `mask` marks (certainty, 128 and up inside). SAM 3 says what belongs to it; `matte`, BEN3's
/// alpha of the same picture, draws the outline where there is background beside it, down to single hairs. Where BEN3
/// sees something solid on both sides (a ball in a dog's mouth), the mask's own line stays, smoothed. `cell` is the
/// width of one mask cell in pixels.
pub fn fit(mask: &GrayImage, matte: Option<&GrayImage>, cell: f32) -> GrayImage {
    let (w, h) = mask.dimensions();
    let (uw, uh) = (w as usize, h as usize);
    let cell = cell.max(1.0);
    let mut inside: Vec<bool> = mask.pixels().map(|v| v.0[0] >= 128).collect();
    let matte = matte.filter(|m| m.dimensions() == (w, h));
    if let Some(m) = matte {
        fill_holes(&mut inside, uw, uh, m);
    }
    let hard: Vec<f32> = inside.iter().map(|&v| f32::from(v)).collect();
    let steps = |v: f32, k: f32| ((v - 0.5) * k + 0.5).clamp(0.0, 1.0);
    let soft = blur(&hard, uw, uh, (cell * 0.75).round().max(1.0) as usize);
    // SAM 3's outline can be off by a cell or two; fur stands out further.
    let r = (cell * 3.0).round().max(3.0) as usize;
    let near = blur(&hard, uw, uh, r);
    let open = matte.map(|m| blur(&m.pixels().map(|v| 1.0 - v.0[0] as f32 / 255.0).collect::<Vec<_>>(), uw, uh, r));
    // Solid for BEN3 but well away from the mask: a neighbour. Beside one, nothing outside the mask is taken.
    let neighbour = matte.map(|m| {
        let core: Vec<f32> = m.pixels().zip(&near).map(|(v, n)| f32::from(v.0[0] >= 128 && *n <= 0.001)).collect();
        blur(&core, uw, uh, r * 3 / 2)
    });
    GrayImage::from_fn(w, h, |x, y| {
        let k = (y * w + x) as usize;
        let own = steps(soft[k], cell.clamp(1.0, 4.0));
        let v = match (matte, open.as_ref().zip(neighbour.as_ref())) {
            _ if near[k] <= 0.001 => 0.0,
            _ if near[k] >= 0.999 => 1.0,
            (Some(m), Some((open, neighbour))) => {
                // How much background BEN3 sees around here: an eighth of the window is plenty to trust its line.
                let mut trust = (open[k] * 8.0 - 0.1).clamp(0.0, 1.0);
                let mut edge = m.get_pixel(x, y).0[0] as f32 / 255.0;
                if !inside[k] {
                    trust *= 1.0 - (neighbour[k] * 50.0).min(1.0);
                    // Haze further out than fur reaches fades away.
                    edge *= (near[k] * 6.0).min(1.0);
                }
                edge * trust + own * (1.0 - trust)
            }
            _ => own,
        };
        Luma([(v * 255.0).round() as u8])
    })
}

/// Fill what `inside` encloses when it is small and solid in `matte`.
fn fill_holes(inside: &mut [bool], w: usize, h: usize, matte: &GrayImage) {
    let most = inside.iter().filter(|v| **v).count() as f32 * HOLE_SHARE;
    let mut seen = inside.to_vec();
    for start in 0..inside.len() {
        if seen[start] {
            continue;
        }
        let (mut hole, mut open, mut solid) = (vec![start], false, 0u64);
        seen[start] = true;
        let mut i = 0;
        while i < hole.len() {
            let k = hole[i];
            i += 1;
            solid += matte.as_raw()[k] as u64;
            let (x, y) = (k % w, k / w);
            open |= x == 0 || y == 0 || x + 1 == w || y + 1 == h;
            let around = [(x > 0).then(|| k - 1), (x + 1 < w).then(|| k + 1), (y > 0).then(|| k - w), (y + 1 < h).then(|| k + w)];
            for n in around.into_iter().flatten() {
                if !seen[n] {
                    seen[n] = true;
                    hole.push(n);
                }
            }
        }
        if !open && hole.len() as f32 <= most && solid / hole.len() as u64 > 200 {
            hole.into_iter().for_each(|k| inside[k] = true);
        }
    }
}

/// The picture with `alpha`, its half-transparent rim in the thing's own colour: what is solid nearby spreads outwards,
/// so none of the old background shines through on a new one.
pub fn lift(picture: &RgbaImage, alpha: &GrayImage) -> RgbaImage {
    let (w, h) = picture.dimensions();
    let mut out = picture.clone();
    for (o, a) in out.pixels_mut().zip(alpha.pixels()) {
        o.0[3] = (o.0[3] as u32 * a.0[0] as u32 / 255) as u8;
    }
    let mut known: Vec<bool> = alpha.pixels().map(|a| a.0[0] >= 250).collect();
    let mut rim: Vec<u32> = (0..w * h).filter(|&k| (1..250).contains(&alpha.as_raw()[k as usize])).collect();
    while !rim.is_empty() {
        let mut next = Vec::new();
        let mut done = Vec::new();
        for &k in &rim {
            let (x, y) = (k % w, k / w);
            let (mut sum, mut n) = ([0u32; 3], 0);
            for yy in y.saturating_sub(1)..(y + 2).min(h) {
                for xx in x.saturating_sub(1)..(x + 2).min(w) {
                    if known[(yy * w + xx) as usize] {
                        let q = out.get_pixel(xx, yy).0;
                        (0..3).for_each(|c| sum[c] += q[c] as u32);
                        n += 1;
                    }
                }
            }
            if n == 0 { next.push(k) } else { done.push((k, sum.map(|s| (s / n) as f32))) }
        }
        if done.is_empty() {
            break;
        }
        for (k, solid) in done {
            let q = out.get_pixel_mut(k % w, k / w);
            let own = alpha.as_raw()[k as usize] as f32 / 255.0;
            for c in 0..3 {
                q.0[c] = (q.0[c] as f32 * own + solid[c] * (1.0 - own)).round() as u8;
            }
            known[k as usize] = true;
        }
        rim = next;
    }
    out
}

/// `picture` cut to its visible part with `margin` (a share of its longer side) around it.
pub fn cropped(picture: &RgbaImage, margin: f32) -> Option<RgbaImage> {
    let alpha = GrayImage::from_fn(picture.width(), picture.height(), |x, y| Luma([picture.get_pixel(x, y).0[3]]));
    let b = bounds(&alpha)?;
    let pad = ((b[2] - b[0]).max(b[3] - b[1]) as f32 * margin).round() as u32;
    // The margin is there on every side, also where the thing touches the picture's border.
    let mut out = RgbaImage::from_pixel(b[2] - b[0] + 2 * pad, b[3] - b[1] + 2 * pad, Rgba([0; 4]));
    imageops::replace(&mut out, &imageops::crop_imm(picture, b[0], b[1], b[2] - b[0], b[3] - b[1]).to_image(), pad as i64, pad as i64);
    Some(out)
}

/// Room beside a cut-out for its missing parts, as a share of its longer side. Where the picture ended, more is missing.
const ROOM: f32 = 0.3;
const ROOM_AT_THE_EDGE: f32 = 1.0;

/// The sides (left, top, right, bottom) on which a thing `area` ends where the `w`×`h` picture does. The masks are a cell or two off.
pub fn at_the_edge(area: Box2, w: u32, h: u32) -> [bool; 4] {
    let near = (w.max(h) as f32 / MASK_CELLS as f32 * 1.5).ceil() as u32;
    [area[0] <= near, area[1] <= near, area[2] + near >= w, area[3] + near >= h]
}

/// Like [`with_room`], also returning the padded canvas's unscaled dimensions (at the cut-out's own pixel scale,
/// before enlarging to `pixels`).
pub fn with_room_sized(cut: &RgbaImage, edge: [bool; 4], pixels: u64) -> Option<(RgbaImage, (u32, u32))> {
    let cut = cropped(cut, 0.0)?;
    let (w, h) = cut.dimensions();
    let [left, top, right, bottom] = edge.map(|e| (w.max(h) as f32 * if e { ROOM_AT_THE_EDGE } else { ROOM }).round() as u32);
    let mut wide = RgbaImage::new(w + left + right, h + top + bottom);
    imageops::replace(&mut wide, &cut, left as i64, top as i64);
    let unscaled = wide.dimensions();
    let k = (pixels as f64 / (unscaled.0 as f64 * unscaled.1 as f64)).sqrt();
    if k <= 1.0 {
        return Some((wide, unscaled));
    }
    let to = |v: u32| (v as f64 * k).round() as u32;
    Some((imageops::resize(&wide, to(unscaled.0), to(unscaled.1), imageops::FilterType::Lanczos3), unscaled))
}

/// A cut-out with room around it for what is missing, enlarged to about `pixels` when it is smaller: on a small, tight picture the
/// model fills gaps and stops at the old outline (docs/image-studio.md#complete-and-background). None when nothing is visible.
pub fn with_room(cut: &RgbaImage, edge: [bool; 4], pixels: u64) -> Option<RgbaImage> {
    with_room_sized(cut, edge, pixels).map(|(img, _)| img)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_cut_out_gets_room_and_pixels() {
        assert_eq!(at_the_edge([68, 221, 200, 700], 1400, 700), [false, false, false, true]);
        assert_eq!(at_the_edge([4, 3, 1398, 500], 1400, 700), [true, true, true, false]);
        let mut cut = RgbaImage::new(120, 220);
        imageops::replace(&mut cut, &RgbaImage::from_pixel(100, 200, Rgba([9, 9, 9, 255])), 10, 10);
        // 60 on three sides and 200 below the 100 × 200 that are visible.
        assert_eq!(with_room(&cut, [false, false, false, true], 100).unwrap().dimensions(), (220, 460));
        let (big, unscaled) = with_room_sized(&cut, [false, false, false, true], 4 * 220 * 460).unwrap();
        assert_eq!((big.dimensions(), unscaled), ((440, 920), (220, 460)));
        assert_eq!((big.get_pixel(220, 100).0[3], big.get_pixel(220, 300).0[3], big.get_pixel(220, 540).0[3]), (0, 255, 0));
        assert!(with_room(&RgbaImage::new(5, 5), [false; 4], 100).is_none());
    }

    fn disc(r: f32, dx: f32) -> GrayImage {
        GrayImage::from_fn(400, 400, |x, y| Luma([if (x as f32 - 200.0 - dx).hypot(y as f32 - 200.0) < r { 255 } else { 0 }]))
    }

    fn wrong(a: &GrayImage, b: &GrayImage) -> usize {
        a.pixels().zip(b.pixels()).filter(|(p, q)| (p.0[0] >= 128) != (q.0[0] >= 128)).count()
    }

    #[test]
    fn ben3_draws_the_outline_beside_background() {
        let (truth, mask) = (disc(120.0, 0.0), disc(118.0, 3.0));
        assert!(wrong(&mask, &truth) > 1000);
        assert_eq!(wrong(&fit(&mask, Some(&truth), 4.0), &truth), 0);
        // Without BEN3 the mask stays what it is, only smoother.
        assert!(wrong(&fit(&mask, None, 4.0), &mask) < 60);
    }

    #[test]
    fn a_neighbour_ben3_takes_too_stays_out() {
        // BEN3 sees one solid shape, SAM 3 only its left half.
        let both = disc(120.0, 0.0);
        let half = GrayImage::from_fn(400, 400, |x, y| if x < 200 { *both.get_pixel(x, y) } else { Luma([0]) });
        let out = fit(&half, Some(&both), 4.0);
        assert_eq!((out.get_pixel(150, 200).0[0], out.get_pixel(206, 200).0[0], out.get_pixel(280, 200).0[0]), (255, 0, 0));
    }

    #[test]
    fn a_neighbour_beside_open_background_leaves_no_scrap() {
        // Two discs that touch, with background around both; the mask is the left one.
        let at = |x: u32, y: u32, cx: f32| (x as f32 - cx).hypot(y as f32 - 200.0) < 80.0;
        let both = GrayImage::from_fn(400, 400, |x, y| Luma([if at(x, y, 120.0) || at(x, y, 278.0) { 255 } else { 0 }]));
        let left = GrayImage::from_fn(400, 400, |x, y| Luma([if at(x, y, 120.0) { 255 } else { 0 }]));
        assert!(wrong(&fit(&left, Some(&both), 4.0), &left) < 60);
    }

    #[test]
    fn small_solid_holes_are_filled_and_real_ones_stay() {
        let truth = disc(120.0, 0.0);
        let hole =
            |r: f32| {
                GrayImage::from_fn(400, 400, |x, y| {
                    if (x as f32 - 200.0).hypot(y as f32 - 200.0) < r { Luma([0]) } else { *truth.get_pixel(x, y) }
                })
            };
        assert_eq!(fit(&hole(15.0), Some(&truth), 1.0).get_pixel(200, 200).0[0], 255);
        assert_eq!(fit(&hole(15.0), Some(&hole(15.0)), 1.0).get_pixel(200, 200).0[0], 0, "BEN3 sees through it");
        assert_eq!(fit(&hole(60.0), Some(&truth), 1.0).get_pixel(200, 200).0[0], 0, "too big for a missed strap");
    }

    #[test]
    fn the_rim_takes_the_things_own_colour() {
        let pic = RgbaImage::from_fn(9, 3, |x, _| if x < 4 { Rgba([200, 0, 0, 255]) } else { Rgba([0, 0, 200, 255]) });
        let alpha = GrayImage::from_fn(9, 3, |x, _| Luma([[255, 255, 255, 255, 60, 0, 0, 0, 0][x as usize]]));
        let out = lift(&pic, &alpha);
        assert!(out.get_pixel(4, 1).0[0] > 120, "{:?}", out.get_pixel(4, 1));
        assert_eq!(out.get_pixel(4, 1).0[3], 60);
        assert_eq!(out.get_pixel(0, 1).0, [200, 0, 0, 255]);
    }

    #[test]
    fn what_changes_is_the_thing_and_its_shadow() {
        let grey = |v: u8| Rgba([v, v, v, 255]);
        let thing = |x: u32, y: u32| (100..140).contains(&x) && (100..180).contains(&y);
        let shadow = |x: u32, y: u32| (200..260).contains(&x) && (150..180).contains(&y);
        let before = RgbaImage::from_fn(400, 300, |x, y| if thing(x, y) { grey(20) } else { grey(if shadow(x, y) { 60 } else { 180 }) });
        // The edit took both away and made everything a little brighter.
        let after = RgbaImage::from_pixel(400, 300, grey(188));
        let mask = GrayImage::from_fn(400, 300, |x, y| Luma([if thing(x, y) { 255 } else { 0 }]));
        assert!(gone(&[mask.clone()], &before, &after) && !gone(&[mask.clone()], &before, &before));
        let out = emptied(&[mask], &before, &after);
        let at = |x, y| out.get_pixel(x, y).0[0];
        assert_eq!((at(120, 140), at(230, 165), at(350, 50)), (255, 255, 0));
    }

    #[test]
    fn the_new_part_takes_the_pictures_tones() {
        // Ground that gets lighter to the right, with a dark thing on it; the edit takes it out but tints everything green.
        let ground = |x: u32| 90.0 + x as f32 * 0.2;
        let thing = |x: u32, y: u32| (150..250).contains(&x) && (100..200).contains(&y);
        let before = RgbaImage::from_fn(400, 300, |x, y| {
            let v = if thing(x, y) { 15 } else { ground(x) as u8 };
            Rgba([v, v, v, 255])
        });
        let after = RgbaImage::from_fn(400, 300, |x, _| Rgba([ground(x) as u8 - 20, ground(x) as u8 + 25, ground(x) as u8 - 15, 255]));
        let mask = GrayImage::from_fn(288, 288, |x, y| Luma([if thing(x * 400 / 288, y * 300 / 288) { 255 } else { 0 }]));
        let out = without(&[mask], &before, &after);
        for (x, y) in [(200, 150), (155, 105), (245, 195)] {
            let p = out.get_pixel(x, y).0;
            assert!((0..3).all(|c| (p[c] as f32 - ground(x)).abs() < 6.0), "{x},{y}: {p:?} for {}", ground(x));
        }
        assert_eq!(out.get_pixel(20, 20), before.get_pixel(20, 20));
    }

    #[test]
    fn outlines_run_around_the_thing() {
        let mask = GrayImage::from_fn(288, 288, |x, y| Luma([if (100..200).contains(&x) && (100..200).contains(&y) { 255 } else { 0 }]));
        let out = outlines(&[mask], 2048, 2048);
        assert_eq!(out.dimensions(), (1024, 1024));
        let alpha = |x, y| out.get_pixel(x, y).0[3];
        // The left side of the thing is at 100 of 288 cells: 355 of 1024 pixels.
        assert_eq!((alpha(500, 500), alpha(357, 500), alpha(347, 500), alpha(330, 500)), (0, 0, 255, 0));
    }

    #[test]
    fn overlaps() {
        let half = GrayImage::from_fn(10, 1, |x, _| Luma([if x < 5 { 255 } else { 0 }]));
        let all = GrayImage::from_pixel(10, 1, Luma([200]));
        assert_eq!((overlap(&half, &all), overlap(&all, &all), overlap(&GrayImage::new(2, 2), &GrayImage::new(2, 2))), (0.5, 1.0, 0.0));
        assert_eq!(enlarged(&all, 40, 7).dimensions(), (40, 7));
    }

    #[test]
    fn crops_with_a_margin_even_at_the_border() {
        let pic = RgbaImage::from_fn(100, 50, |x, y| if x < 40 && y < 20 { Rgba([9, 9, 9, 255]) } else { Rgba([0; 4]) });
        assert_eq!(cropped(&pic, 0.1).unwrap().dimensions(), (48, 28));
        assert!(cropped(&RgbaImage::new(4, 4), 0.1).is_none());
        assert!(bounds(&GrayImage::new(4, 4)).is_none());
    }

    #[test]
    fn a_mask_lights_up_its_thing_and_cuts_it_small() {
        // The left half of the picture, from a quarter to three quarters of its height.
        let cells = GrayImage::from_fn(288, 288, |x, y| Luma([if x < 144 && (72..216).contains(&y) { 255 } else { 0 }]));
        assert!(sure_at(&cells, 0.25, 0.5) == 255.0 && sure_at(&cells, 0.75, 0.5) == 0.0);
        let (b, img) = lit(&cells, 400, 200, [255, 0, 0]).unwrap();
        assert_eq!((b, img.dimensions()), ([0, 48, 202, 152], (202, 104)));
        let a = |x: u32, y: u32| img.get_pixel(x - b[0], y - b[1]).0[3];
        // Faint inside, a line at the edge (also along the picture's own), nothing outside.
        assert_eq!((a(100, 100), a(199, 100), a(0, 100), a(201, 100)), (56, 255, 255, 0));
        // A pinhole gets no line, a gap one can see through does.
        let mut holed = cells.clone();
        let dug = |c: &mut GrayImage, x: u32, y: u32, n: u32| (0..n * n).for_each(|k| c.put_pixel(x + k % n, y + k / n, Luma([0])));
        dug(&mut holed, 40, 100, 6);
        dug(&mut holed, 80, 100, 30);
        let (_, img) = lit(&holed, 288, 288, [255, 0, 0]).unwrap();
        assert_eq!((img.get_pixel(42, 103 - 70).0[3], img.get_pixel(95, 115 - 70).0[3]), (56, 0));
        let pic = RgbaImage::from_pixel(4000, 2000, Rgba([9, 8, 7, 255]));
        let s = small(&pic, &cells, 96).unwrap();
        assert_eq!((s.dimensions(), s.get_pixel(40, 20).0), ((96, 48), [9, 8, 7, 255]));
        assert!(lit(&GrayImage::new(288, 288), 10, 10, [0; 3]).is_none() && small(&pic, &GrayImage::new(288, 288), 96).is_none());
    }
}
