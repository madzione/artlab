//! Saving a copy of a picture with the words it was made from inside the file (docs/image-studio.md, Finish ›
//! Save a copy): PNG text chunks ("parameters", read by most picture tools, and "artlab" with the
//! record), a JPEG comment, or WebP XMP. Lossless WebP; JPEG has no alpha, so a cut-out goes on white.

use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use image::{ImageEncoder, RgbaImage};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Format {
    #[default]
    Png,
    Webp,
    Jpeg,
}

impl Format {
    pub fn ext(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Webp => "webp",
            Self::Jpeg => "jpg",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Png => "PNG",
            Self::Webp => "WebP",
            Self::Jpeg => "JPEG",
        }
    }
}

/// What goes in the file besides the pixels: a line of text and the record as JSON (both may be empty).
#[derive(Debug, Clone, Default)]
pub struct Words {
    pub parameters: String,
    pub json: String,
}

/// The picture as `format` bytes, with `words` inside.
pub fn encode(img: &RgbaImage, format: Format, quality: u8, words: &Words) -> Result<Vec<u8>> {
    let (w, h) = img.dimensions();
    let mut out = Vec::new();
    match format {
        Format::Png => {
            let mut enc = png::Encoder::new(&mut out, w, h);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            for (key, text) in [("parameters", &words.parameters), ("artlab", &words.json)] {
                if text.is_empty() {
                    continue;
                }
                if text.chars().all(|c| (c as u32) < 0x100 && c != '\0') {
                    enc.add_text_chunk(key.into(), text.clone())?;
                } else {
                    enc.add_itxt_chunk(key.into(), text.clone())?;
                }
            }
            let mut wr = enc.write_header()?;
            wr.write_image_data(img.as_raw())?;
            wr.finish()?;
        }
        Format::Jpeg => {
            let rgb = on_white(img);
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality.clamp(1, 100)).write_image(
                rgb.as_raw(),
                w,
                h,
                image::ExtendedColorType::Rgb8,
            )?;
            let text = if words.parameters.is_empty() { &words.json } else { &words.parameters };
            if !text.is_empty() {
                // A COM segment right after the start marker; one segment holds at most 65533 bytes.
                let bytes = text.as_bytes();
                let bytes = &bytes[..bytes.len().min(65533)];
                let mut seg = vec![0xFF, 0xFE];
                seg.extend_from_slice(&((bytes.len() + 2) as u16).to_be_bytes());
                seg.extend_from_slice(bytes);
                out.splice(2..2, seg);
            }
        }
        Format::Webp => {
            let mut plain = Vec::new();
            image::codecs::webp::WebPEncoder::new_lossless(&mut plain).write_image(img.as_raw(), w, h, image::ExtendedColorType::Rgba8)?;
            out = if words.parameters.is_empty() && words.json.is_empty() {
                plain
            } else {
                webp_with_xmp(&plain, w, h, img.pixels().any(|p| p.0[3] < 255), &xmp(words))?
            };
        }
    }
    Ok(out)
}

/// Write the picture to `path` in `format` with `words` inside.
pub fn save(img: &RgbaImage, path: &Path, format: Format, quality: u8, words: &Words) -> Result<()> {
    let bytes = encode(img, format, quality, words)?;
    let mut f = std::fs::File::create(path).with_context(|| format!("writing {}", path.display()))?;
    f.write_all(&bytes)?;
    Ok(())
}

fn on_white(img: &RgbaImage) -> image::RgbImage {
    image::RgbImage::from_fn(img.width(), img.height(), |x, y| {
        let p = img.get_pixel(x, y).0;
        let a = p[3] as u32;
        let mix = |c: u8| ((c as u32 * a + 255 * (255 - a)) / 255) as u8;
        image::Rgb([mix(p[0]), mix(p[1]), mix(p[2])])
    })
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// An XMP packet: the parameters as the description, the record in artlab's own property.
fn xmp(words: &Words) -> String {
    format!(
        concat!(
            "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>",
            "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
            "<rdf:Description rdf:about=\"\" xmlns:dc=\"http://purl.org/dc/elements/1.1/\" xmlns:artlab=\"https://artlab.invalid/ns/1.0/\">",
            "<dc:description><rdf:Alt><rdf:li xml:lang=\"x-default\">{}</rdf:li></rdf:Alt></dc:description>",
            "<artlab:record>{}</artlab:record>",
            "</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>"
        ),
        escape(&words.parameters),
        escape(&words.json)
    )
}

/// A simple (VP8L) WebP turned into an extended one (VP8X) with an XMP chunk.
fn webp_with_xmp(plain: &[u8], w: u32, h: u32, alpha: bool, xmp: &str) -> Result<Vec<u8>> {
    ensure!(plain.len() > 12 && &plain[..4] == b"RIFF" && &plain[8..12] == b"WEBP", "not a WebP stream");
    let image_chunk = &plain[12..];
    let mut body = Vec::new();
    body.extend_from_slice(b"WEBP");
    body.extend_from_slice(b"VP8X");
    body.extend_from_slice(&10u32.to_le_bytes());
    body.push(if alpha { 0x10 } else { 0 } | 0x04);
    body.extend_from_slice(&[0, 0, 0]);
    body.extend_from_slice(&(w - 1).to_le_bytes()[..3]);
    body.extend_from_slice(&(h - 1).to_le_bytes()[..3]);
    body.extend_from_slice(image_chunk);
    let x = xmp.as_bytes();
    body.extend_from_slice(b"XMP ");
    body.extend_from_slice(&(x.len() as u32).to_le_bytes());
    body.extend_from_slice(x);
    if x.len() % 2 == 1 {
        body.push(0);
    }
    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pic() -> RgbaImage {
        RgbaImage::from_fn(40, 30, |x, y| image::Rgba([x as u8 * 6, y as u8 * 8, 90, if x < 5 { 0 } else { 255 }]))
    }

    #[test]
    fn words_go_inside_each_format() {
        let words = Words { parameters: "a red fox — größer\nSteps: 20, Seed: 7".into(), json: "{\"seed\":7}".into() };
        // PNG: both chunks read back, the pixels unchanged.
        let png_bytes = encode(&pic(), Format::Png, 90, &words).unwrap();
        let dec = png::Decoder::new(std::io::Cursor::new(&png_bytes)).read_info().unwrap();
        let info = dec.info();
        let utf8: Vec<_> = info.utf8_text.iter().map(|t| (t.keyword.clone(), t.get_text().unwrap())).collect();
        let latin: Vec<_> = info.uncompressed_latin1_text.iter().map(|t| (t.keyword.clone(), t.text.clone())).collect();
        assert!(utf8.iter().any(|(k, t)| k == "parameters" && t.contains("größer")), "{utf8:?}");
        assert!(latin.iter().any(|(k, t)| k == "artlab" && t == "{\"seed\":7}"), "{latin:?}");
        assert_eq!(image::load_from_memory(&png_bytes).unwrap().to_rgba8(), pic());
        // JPEG: the comment after the start marker, still a picture.
        let jpg = encode(&pic(), Format::Jpeg, 90, &words).unwrap();
        assert_eq!(&jpg[..4], &[0xFF, 0xD8, 0xFF, 0xFE]);
        assert!(jpg.windows(9).any(|w| w == b"Steps: 20"));
        assert_eq!(image::load_from_memory(&jpg).unwrap().to_rgb8().dimensions(), (40, 30));
        // WebP: extended, with XMP, lossless with its alpha.
        let webp = encode(&pic(), Format::Webp, 90, &words).unwrap();
        assert_eq!(&webp[12..16], b"VP8X");
        assert!(webp.windows(4).any(|w| w == b"XMP "));
        assert_eq!(u32::from_le_bytes(webp[4..8].try_into().unwrap()) as usize, webp.len() - 8);
        assert_eq!(image::load_from_memory(&webp).unwrap().to_rgba8(), pic());
    }
}
