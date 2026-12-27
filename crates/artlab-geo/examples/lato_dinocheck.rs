//! Debugging LATO.2 (docs/game-ready.md#triangles-with-lato2): are lato2-cli's DINOv2 tokens (LATO2_DINO_OUT) meaningful for the picture?
//! `lato_dinocheck DINO.bin PICTURE.png` — mean cosine similarity of patch tokens within the background, within the
//! object, and across; a working DINOv2 separates them clearly.
use anyhow::Result;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let b = std::fs::read(&a[1])?;
    let t: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let img = image::open(&a[2])?.to_rgb8();
    let (g, d) = (37usize, 1024usize);
    let tok = |i: usize| &t[(5 + i) * d..(6 + i) * d];
    let obj: Vec<bool> = (0..g * g)
        .map(|i| {
            let (px, py) = ((i % g) * 14, (i / g) * 14);
            let mut s = 0u32;
            for y in py..py + 14 {
                for x in px..px + 14 {
                    s += img.get_pixel(x as u32, y as u32)[1] as u32;
                }
            }
            s / 196 > 40
        })
        .collect();
    let cos = |x: &[f32], y: &[f32]| {
        let (mut xy, mut xx, mut yy) = (0f64, 0f64, 0f64);
        for k in 0..d {
            xy += (x[k] * y[k]) as f64;
            xx += (x[k] * x[k]) as f64;
            yy += (y[k] * y[k]) as f64;
        }
        xy / (xx * yy).sqrt()
    };
    let mut acc = [(0f64, 0u64); 3];
    for i in 0..g * g {
        for j in (i + 1)..g * g {
            let k = match (obj[i], obj[j]) {
                (false, false) => 0,
                (true, true) => 1,
                _ => 2,
            };
            acc[k].0 += cos(tok(i), tok(j));
            acc[k].1 += 1;
        }
    }
    println!("object patches: {} of {}", obj.iter().filter(|&&o| o).count(), g * g);
    for (k, name) in ["background-background", "object-object", "object-background"].iter().enumerate() {
        println!("{name}: mean cosine {:.3}", acc[k].0 / acc[k].1.max(1) as f64);
    }
    println!("cls vs register 0: {:.3}", cos(&t[..d], &t[d..2 * d]));
    if let Some(other) = a.get(3) {
        let b2 = std::fs::read(other)?;
        let t2: Vec<f32> = b2.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let (mut so, mut no, mut sb, mut nb) = (0f64, 0u32, 0f64, 0u32);
        for i in 0..g * g {
            let c = cos(tok(i), &t2[(5 + i) * d..(6 + i) * d]);
            if obj[i] {
                so += c;
                no += 1
            } else {
                sb += c;
                nb += 1
            }
        }
        println!(
            "same patch, other picture: object {:.3}, background {:.3}, cls {:.3}",
            so / no as f64,
            sb / nb as f64,
            cos(&t[..d], &t2[..d])
        );
    }
    Ok(())
}
