//! Pictures read the way a viewer shows them. A phone photo is often stored sideways, with an EXIF
//! orientation tag that says how to turn it; `image::open` and the engines (stb_image in sd.cpp and
//! pixal3d.cpp) ignore that tag, so the picture went in turned. Read pictures with [`open`] and
//! [`dimensions`], and hand a file to an engine through [`upright`].

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use image::{DynamicImage, ImageDecoder, ImageReader, ImageResult, metadata::Orientation};

fn decoder(path: &Path) -> ImageResult<impl ImageDecoder> {
    ImageReader::open(path)?.with_guessed_format()?.into_decoder()
}

/// How the file says it must be turned to be seen upright (none when it can't be read or says nothing).
pub fn orientation(path: &Path) -> Orientation {
    decoder(path).and_then(|mut d| d.orientation()).unwrap_or(Orientation::NoTransforms)
}

/// Whether the picture's pixels must be turned or flipped to be seen upright.
pub fn needs_turning(path: &Path) -> bool {
    orientation(path) != Orientation::NoTransforms
}

/// The picture, turned upright.
pub fn open(path: impl AsRef<Path>) -> ImageResult<DynamicImage> {
    let mut d = decoder(path.as_ref())?;
    let o = d.orientation().unwrap_or(Orientation::NoTransforms);
    let mut img = DynamicImage::from_decoder(d)?;
    img.apply_orientation(o);
    Ok(img)
}

/// Width and height as the picture is seen upright (without decoding the pixels).
pub fn dimensions(path: impl AsRef<Path>) -> ImageResult<(u32, u32)> {
    let mut d = decoder(path.as_ref())?;
    let (w, h) = d.dimensions();
    Ok(if swaps_sides(d.orientation().unwrap_or(Orientation::NoTransforms)) { (h, w) } else { (w, h) })
}

fn swaps_sides(o: Orientation) -> bool {
    matches!(o, Orientation::Rotate90 | Orientation::Rotate270 | Orientation::Rotate90FlipH | Orientation::Rotate270FlipH)
}

/// `path` itself when it is upright already, else an upright PNG copy of it in `dir` (named after `name`),
/// for engines that read the file themselves.
pub fn upright(path: &Path, dir: &Path, name: &str) -> Result<PathBuf> {
    if !needs_turning(path) {
        return Ok(path.to_path_buf());
    }
    let img = open(path).with_context(|| format!("reading {}", path.display()))?;
    let out = dir.join(format!("{name}-upright.png"));
    img.save_with_format(&out, image::ImageFormat::Png).with_context(|| format!("writing {}", out.display()))?;
    Ok(out)
}

/// [`upright`] for several files, numbered.
pub fn upright_all(paths: &[PathBuf], dir: &Path, name: &str) -> Result<Vec<PathBuf>> {
    paths.iter().enumerate().map(|(i, p)| upright(p, dir, &format!("{name}-{i}"))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A JPEG of `w`×`h` with an EXIF orientation tag `tag` (1–8), left half red, right half blue.
    fn tagged_jpeg(w: u32, h: u32, tag: u8) -> Vec<u8> {
        let img = image::RgbImage::from_fn(w, h, |x, _| if x < w / 2 { image::Rgb([255, 0, 0]) } else { image::Rgb([0, 0, 255]) });
        let mut jpg = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut jpg), image::ImageFormat::Jpeg).unwrap();
        // APP1 Exif, little-endian TIFF, one IFD entry: Orientation (0x0112), SHORT, 1, tag.
        let mut tiff = b"II*\0\x08\0\0\0".to_vec();
        tiff.extend_from_slice(&[1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, tag, 0, 0, 0, 0, 0, 0, 0]);
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend_from_slice(&tiff);
        let len = (app1.len() + 2) as u16;
        let mut out = jpg[..2].to_vec();
        out.extend_from_slice(&[0xFF, 0xE1]);
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(&app1);
        out.extend_from_slice(&jpg[2..]);
        out
    }

    #[test]
    fn a_sideways_photo_is_read_upright() {
        let dir = std::env::temp_dir().join(format!("artlab-picture-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("photo.jpg");
        std::fs::write(&p, tagged_jpeg(64, 32, 6)).unwrap();
        assert!(needs_turning(&p));
        assert_eq!(dimensions(&p).unwrap(), (32, 64));
        let img = open(&p).unwrap().to_rgb8();
        assert_eq!(img.dimensions(), (32, 64));
        // Turned a quarter clockwise: the red left half is now on top.
        assert!(img.get_pixel(16, 4).0[0] > 200 && img.get_pixel(16, 60).0[2] > 200);
        let up = upright(&p, &dir, "start").unwrap();
        assert_ne!(up, p);
        assert!(!needs_turning(&up));
        assert_eq!(image::image_dimensions(&up).unwrap(), (32, 64));

        let flat = dir.join("flat.jpg");
        std::fs::write(&flat, tagged_jpeg(64, 32, 1)).unwrap();
        assert!(!needs_turning(&flat));
        assert_eq!(upright(&flat, &dir, "x").unwrap(), flat);
        std::fs::remove_dir_all(&dir).ok();
    }
}
