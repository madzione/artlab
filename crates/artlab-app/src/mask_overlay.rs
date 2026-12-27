//! A painted mask over a picture, seen while it is being painted (Image › Inpaint, the 3D brush).
//!
//! bevy_egui turns every texture update into a new GPU image and draws nothing with it until the render world has it, a
//! frame later (docs/video-studio.md#engine). A stroke changes the mask in every frame, so an overlay updated in place stayed
//! invisible until the mouse button came up (docs/studio-ui.md#drawing-changing-textures). Each change goes into a texture that isn't on
//! screen instead, and is shown from the next frame on.

use bevy_egui::egui;
use egui::Color32;
use image::GrayImage;

const SLOTS: usize = 3;

/// Frames a written texture waits before it is shown.
const SETTLE: u64 = 1;

/// The longer side of the overlay during a stroke: a 4 MP mask in full would take too long in every frame.
const STROKE_SIDE: u32 = 1024;

#[derive(Clone)]
struct Slot {
    tex: egui::TextureHandle,
    /// The egui frame it was written in.
    written: u64,
}

#[derive(Clone, Default)]
pub struct MaskOverlay {
    slots: Vec<Slot>,
    shown: Option<usize>,
    dirty: bool,
    /// The last one written was made smaller, for a stroke.
    rough: bool,
}

impl MaskOverlay {
    /// The mask has changed.
    pub fn touch(&mut self) {
        self.dirty = true;
    }

    /// The mask as a texture, each value in `colour`'s colour; `painting`: a stroke is going on. None for the first frame.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        mask: &GrayImage,
        painting: bool,
        colour: impl Fn(u8) -> Color32,
    ) -> Option<egui::TextureHandle> {
        let now = ctx.cumulative_frame_nr();
        if self.dirty || self.slots.is_empty() || (self.rough && !painting) {
            let (w, h) = mask.dimensions();
            let k = if painting { w.max(h).div_ceil(STROKE_SIDE).max(1) } else { 1 };
            self.write(ctx, image(mask, k, colour), now);
            self.dirty = false;
            self.rough = k > 1;
        }
        let newest = (0..self.slots.len()).max_by_key(|&i| self.slots[i].written);
        let ready = (0..self.slots.len()).filter(|&i| self.slots[i].written + SETTLE <= now).max_by_key(|&i| self.slots[i].written);
        self.shown = ready.or(self.shown);
        if self.shown != newest {
            ctx.request_repaint();
        }
        self.shown.map(|i| self.slots[i].tex.clone())
    }

    fn write(&mut self, ctx: &egui::Context, img: egui::ColorImage, now: u64) {
        if self.slots.len() < SLOTS {
            let tex = ctx.load_texture(format!("mask-overlay-{}", self.slots.len()), img, egui::TextureOptions::LINEAR);
            self.slots.push(Slot { tex, written: now });
        } else if let Some(i) = (0..SLOTS).filter(|&i| Some(i) != self.shown).min_by_key(|&i| self.slots[i].written) {
            self.slots[i].tex.set(img, egui::TextureOptions::LINEAR);
            self.slots[i].written = now;
        }
    }
}

/// The mask in colour, every `k`th pixel of it.
fn image(mask: &GrayImage, k: u32, colour: impl Fn(u8) -> Color32) -> egui::ColorImage {
    let (w, h) = mask.dimensions();
    let table: Vec<Color32> = (0..=255).map(colour).collect();
    let (sw, sh) = (w.div_ceil(k), h.div_ceil(k));
    let raw = mask.as_raw();
    let mut px = Vec::with_capacity(sw as usize * sh as usize);
    for y in 0..sh {
        let row = (y as u64 * h as u64 / sh as u64) as usize * w as usize;
        px.extend((0..sw).map(|x| table[raw[row + (x as u64 * w as u64 / sw as u64) as usize] as usize]));
    }
    egui::ColorImage::new([sw as usize, sh as usize], px)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stroke_is_seen_while_it_is_painted() {
        let ctx = egui::Context::default();
        let mut mask = GrayImage::new(3000, 1500);
        let mut o = MaskOverlay::default();
        let mut on_screen = Vec::new();
        for frame in 0..8u32 {
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                mask.put_pixel(frame, 0, image::Luma([255]));
                o.touch();
                let written = |o: &MaskOverlay, t: &egui::TextureHandle| o.slots.iter().find(|s| s.tex.id() == t.id()).unwrap().written;
                let t = o.show(ui.ctx(), &mask, true, |v| if v > 0 { Color32::RED } else { Color32::TRANSPARENT });
                on_screen.push(t.map(|t| (ui.ctx().cumulative_frame_nr() - written(&o, &t), t.size())));
            });
            out.textures_delta.clear();
        }
        // Nothing for the first frame; from then on the frame before's, never one the GPU doesn't have yet.
        assert_eq!(on_screen[0], None);
        assert!(on_screen[1..].iter().all(|s| *s == Some((1, [1000, 500]))), "{on_screen:?}");
        // The button is up: the whole mask, once.
        let mut last = None;
        for _ in 0..2 {
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| last = o.show(ui.ctx(), &mask, false, |_| Color32::RED));
            out.textures_delta.clear();
        }
        assert_eq!(last.unwrap().size(), [3000, 1500]);
        assert!(!o.dirty && !o.rough);
    }

    #[test]
    fn a_smaller_overlay_covers_the_whole_mask() {
        let mut m = GrayImage::new(5, 3);
        m.put_pixel(4, 1, image::Luma([255]));
        m.put_pixel(3, 1, image::Luma([255]));
        let img = image(&m, 2, |v| if v > 0 { Color32::RED } else { Color32::TRANSPARENT });
        assert_eq!(img.size, [3, 2]);
        assert_eq!(img.pixels.iter().filter(|p| **p == Color32::RED).count(), 1);
    }
}
