//! Image › Finish (docs/image-studio.md, tool 06): bigger, cut out, saved. Three cards; the one picked decides
//! the button. Upscale with Real-ESRGAN (seconds) or Redraw details (Qwen-Image at low strength on the
//! enlarged picture, minutes); cut out with BEN3 or Qwen-Image's own RGBA; save a copy as PNG, WebP or
//! JPEG with the words and seed inside. A 3D asset's picture is never changed: results go into a new
//! picture asset.

use std::path::PathBuf;

use artlab_geo::export::{Format, Words};
use artlab_pipeline::{ImageJob, ImageTool, Transparency, image_studio};
use bevy_egui::egui;
use egui::{Color32, RichText, Sense, Stroke, pos2, vec2};

use super::{Follow, Source};
use crate::state::Studio;
use crate::theme::{self, ACCENT, CARD, LINE, TEXT, TEXT2, WARN, icon};
use crate::ui::{random_seed, thumb, truncate};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Card {
    #[default]
    Upscale,
    CutOut,
    Save,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum View {
    Before,
    #[default]
    After,
    Side,
}

/// The sentence that asks Qwen-Image for the subject alone with its own alpha. It has to name the subject:
/// "keep the subject, make the background transparent" came back almost empty (docs/image-studio.md).
pub fn qwen_cutout(subject: &str) -> String {
    format!("Extract the {} from the picture, as it is", subject.trim().trim_end_matches('.'))
}

/// The subject of a picture's words: the first phrase, without its article ("A large antique brass globe on a
/// carved wooden stand, warm light" → "large antique brass globe on a carved wooden stand").
pub fn subject_of(words: &str) -> String {
    let first = words.split([',', '.', ';', '\n']).next().unwrap_or("").trim();
    let lower = first.to_lowercase();
    let rest = ["a ", "an ", "the "].iter().find(|a| lower.starts_with(*a)).map_or(first, |a| &first[a.len()..]);
    let mut c = rest.chars();
    c.next().map(|f| f.to_lowercase().collect::<String>() + c.as_str()).unwrap_or_default()
}

#[derive(Clone)]
pub struct FinishForm {
    pub source: Option<Source>,
    last_shown: Option<PathBuf>,
    pub card: Card,
    /// Upscale: Real-ESRGAN (false) or Redraw details (true).
    pub redraw: bool,
    pub scale: u32,
    pub strength: f32,
    /// Cut out: BEN3 (false) or Qwen-Image RGBA (true).
    pub qwen: bool,
    /// Qwen RGBA: what to keep (named in the sentence).
    pub subject: String,
    pub crop: bool,
    pub format: Format,
    pub quality: u8,
    pub words: bool,
    pub view: View,
    /// Start-up hook: which card and choice (`ARTLAB_FINISH=upscale|redraw|cutout|qwen|save`), and run.
    pub demo: Option<(String, bool)>,
}

impl Default for FinishForm {
    fn default() -> Self {
        Self {
            source: None,
            last_shown: None,
            card: Card::Upscale,
            redraw: false,
            scale: 2,
            strength: image_studio::REDRAW_STRENGTH,
            qwen: false,
            subject: String::new(),
            crop: false,
            format: Format::Png,
            quality: 92,
            words: true,
            view: View::After,
            demo: None,
        }
    }
}

impl FinishForm {
    fn size(&self) -> (u32, u32) {
        self.source.as_ref().and_then(|s| artlab_geo::picture::dimensions(&s.file).ok()).unwrap_or((1024, 1024))
    }

    /// The upscaled size: ×2/×4 for Real-ESRGAN; Redraw is capped at 2048² pixels.
    fn upscaled(&self) -> (u32, u32) {
        let (w, h) = self.size();
        if self.redraw { image_studio::fit_pixels(w * 2, h * 2) } else { (w * self.scale, h * self.scale) }
    }
}

/// What the Qwen cut-out keeps, guessed from the picture's words (else its name).
fn subject_in(studio: &Studio, src: &Source) -> String {
    subject_of(
        &super::words_of(&src.file)
            .unwrap_or_else(|| studio.assets.iter().find(|a| a.id == src.asset).map_or_else(String::new, |a| a.name.clone())),
    )
}

/// Reset (docs/studio-ui.md#start-over): every card's choices as at first, on the same picture and card.
pub(crate) fn reset(studio: &mut Studio) {
    let subject = studio.pics.finish.source.as_ref().map_or_else(String::new, |src| subject_in(studio, src));
    let old = studio.pics.finish.clone();
    studio.pics.finish =
        FinishForm { source: old.source, last_shown: old.last_shown, card: old.card, view: old.view, subject, ..Default::default() };
}

pub(super) fn sync(studio: &mut Studio) {
    let f = &studio.pics.finish;
    match super::follow(studio, f.source.as_ref(), f.last_shown.as_ref()) {
        Follow::Same => {}
        Follow::Gone => studio.pics.finish.source = None,
        Follow::Repin(src) => {
            let subject = subject_in(studio, &src);
            let f = &mut studio.pics.finish;
            f.last_shown = Some(src.file.clone());
            f.subject = subject;
            f.source = Some(src);
            f.view = View::Before;
            if let Some((what, go)) = f.demo.take() {
                match what.as_str() {
                    "redraw" => (f.card, f.redraw) = (Card::Upscale, true),
                    "cutout" => (f.card, f.qwen, f.crop) = (Card::CutOut, false, true),
                    "qwen" => (f.card, f.qwen) = (Card::CutOut, true),
                    "save" => f.card = Card::Save,
                    _ => (f.card, f.redraw) = (Card::Upscale, false),
                }
                if go {
                    run(studio);
                }
            }
        }
        Follow::OtherVersion(p) => {
            studio.pics.finish.view = View::After;
            studio.pics.finish.last_shown = Some(p);
        }
        Follow::Picked(src) => {
            let f = &mut studio.pics.finish;
            f.last_shown = Some(src.file.clone());
            f.source = Some(src);
            f.view = View::Before;
        }
        Follow::Back(p) => studio.pics.finish.last_shown = p,
    }
}

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    sync(studio);
    theme::workspace_panel(
        ui,
        studio,
        icon::MAGIC_WAND,
        "Finish",
        "Make the picture bigger, cut it out, or save a copy with its words and seed inside.",
        |ui, studio| form(ui, studio, ctx),
        footer,
    );
}

/// A card: a header that picks it, its choices below when picked.
fn card(ui: &mut egui::Ui, on: bool, glyph: &str, title: &str, sub: &str, body: impl FnOnce(&mut egui::Ui)) -> bool {
    let resp = egui::Frame::new()
        .fill(*CARD)
        .corner_radius(12)
        .stroke(Stroke::new(if on { 1.5 } else { 1.0 }, if on { *ACCENT } else { *LINE }))
        .inner_margin(egui::Margin::same(12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(RichText::new(glyph).size(18.0).color(if on { *ACCENT } else { *TEXT2 }));
                ui.vertical(|ui| {
                    ui.label(RichText::new(title).font(theme::medium(14.0)).color(if on { *TEXT } else { *TEXT2 }));
                    ui.label(theme::weak(sub));
                });
            });
            if on {
                ui.add_space(8.0);
                body(ui);
            }
        })
        .response;
    let head = egui::Rect::from_min_size(resp.rect.min, vec2(resp.rect.width(), 52.0));
    ui.add_space(8.0);
    !on && ui.interact(head, ui.id().with(("finish-card", title)), Sense::click()).clicked()
}

fn form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    // Redraw and the Qwen cut-out draw with the set in use.
    crate::setup::chip(ui, studio, artlab_core::settings::SetModel::QwenImage);
    ui.add_space(6.0);
    let src = studio.pics.finish.source.clone();
    super::source_card(ui, studio, ctx, src.as_ref(), "results become its versions", "results make a new picture");
    if studio.pics.finish.source.is_none() {
        return;
    }
    ui.add_space(8.0);
    let qwen = crate::ui::qwen_ready(studio);
    let f = &mut studio.pics.finish;
    let (w, h) = f.size();
    let (uw, uh) = f.upscaled();
    let mut pick = None;

    let on = f.card == Card::Upscale;
    if card(ui, on, icon::ARROWS_OUT, "Upscale", &format!("{w} × {h} → {uw} × {uh}"), |ui| {
        theme::segmented(ui, &mut f.redraw, &[(false, "Real-ESRGAN", "sharp, seconds"), (true, "Redraw details", "new detail, minutes")]);
        ui.add_space(6.0);
        if f.redraw {
            ui.label(theme::weak("Qwen-Image redraws the enlarged picture lightly: new fine detail, the picture stays the same. Twice the size, up to 2048 × 2048."));
            theme::slider_row(ui, "How much may change", &format!("{:.2}", f.strength), &mut f.strength, 0.15..=0.6)
                .on_hover_text("Low keeps it close; high invents more (letters and faces may change)");
            if !qwen {
                ui.label(RichText::new("Needs Qwen-Image 2.1 (Setup)").size(11.5).color(*WARN));
            }
            if uw * uh <= w * h {
                ui.label(RichText::new("Already 2048 × 2048 or bigger: use Real-ESRGAN.").size(11.5).color(*WARN));
            }
        } else {
            theme::segmented(ui, &mut f.scale, &[(2, "×2", ""), (4, "×4", "")]);
            ui.label(theme::weak("Real-ESRGAN x4plus: sharpens what is there, invents nothing. A cut-out keeps its alpha."));
            if w.max(h) * f.scale > 8192 {
                ui.label(RichText::new("Over 8192 pixels a side: pick ×2.").size(11.5).color(*WARN));
            }
        }
    }) {
        pick = Some(Card::Upscale);
    }

    let on = f.card == Card::CutOut;
    if card(ui, on, icon::SELECTION_BACKGROUND, "Cut out", "a transparent background", |ui| {
        theme::segmented(ui, &mut f.qwen, &[(false, "BEN3", "sharp, a second"), (true, "Qwen RGBA", "hair, glass, smoke")]);
        ui.add_space(6.0);
        if f.qwen {
            ui.label(theme::weak("What to keep"));
            theme::text_box(ui, &mut f.subject, "e.g. brass globe on its wooden stand", 1);
            ui.label(theme::weak("Qwen-Image draws it again with its own alpha: soft see-through edges, but redrawn, so small things may change. Name the subject: without it the result comes back empty."));
            if !qwen {
                ui.label(RichText::new("Needs Qwen-Image 2.1 (Setup)").size(11.5).color(*WARN));
            }
        } else {
            theme::toggle_row(ui, &mut f.crop, "Crop to the subject", "with a small margin; off keeps the picture's size", true);
        }
    }) {
        pick = Some(Card::CutOut);
    }

    let on = f.card == Card::Save;
    if card(ui, on, icon::FLOPPY_DISK, "Save a copy", "PNG, WebP or JPEG, anywhere", |ui| {
        theme::segmented(ui, &mut f.format, &[(Format::Png, "PNG", ""), (Format::Webp, "WebP", "lossless"), (Format::Jpeg, "JPEG", "")]);
        if f.format == Format::Jpeg {
            let mut q = f.quality as f32;
            theme::slider_row(ui, "Quality", &format!("{}", f.quality), &mut q, 60.0..=100.0);
            f.quality = q.round() as u8;
            ui.label(theme::weak("JPEG has no transparency: a cut-out goes on white."));
        }
        theme::toggle_row(ui, &mut f.words, "Words and seed in the file", "read by most picture tools (\"parameters\")", true);
    }) {
        pick = Some(Card::Save);
    }
    if let Some(c) = pick {
        f.card = c;
    }
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio) {
    let f = &studio.pics.finish;
    let qwen = crate::ui::qwen_ready(studio);
    let (w, h) = f.size();
    let (uw, uh) = f.upscaled();
    let (label, ready) = match f.card {
        Card::Upscale if f.redraw => ("Redraw details".to_string(), qwen && uw * uh > w * h),
        Card::Upscale => (format!("Upscale ×{}", f.scale), w.max(h) * f.scale <= 8192),
        Card::CutOut if f.qwen => ("Cut out with Qwen".to_string(), qwen && !f.subject.trim().is_empty()),
        Card::CutOut => ("Cut out".to_string(), true),
        Card::Save => (format!("Save as {}…", f.format.label()), true),
    };
    let est = f.source.as_ref().and_then(|src| job(studio, src, String::new())).map(|j| studio.runner.estimate_image(&j));
    crate::ws::footer_note(
        ui,
        if f.card == Card::Save {
            "A copy on disk; the Library keeps its own"
        } else {
            "Keeps the original · the result becomes a new version"
        },
    );
    let ready = ready && f.source.is_some();
    let r = match est {
        Some(est) => crate::ui::run_button(ui, &label, est, ready),
        None => theme::run_button(ui, &label, "", ready),
    };
    if r.clicked() {
        run(studio);
    }
}

/// The picked card as a job on `src`, the picture called `name`; None for Save a copy, which runs nothing.
fn job(studio: &Studio, src: &Source, name: String) -> Option<ImageJob> {
    let f = &studio.pics.finish;
    let (steps, edit_steps, guidance) = super::recipe_draw(studio);
    Some(match f.card {
        Card::Save => return None,
        Card::Upscale if f.redraw => ImageJob {
            tool: ImageTool::Redraw,
            prompt: name,
            steps,
            cfg_scale: guidance,
            seed: Some(random_seed() % 1_000_000),
            source: Some(src.file.clone()),
            strength: f.strength,
            scale: 2,
            ..Default::default()
        },
        Card::Upscale => {
            ImageJob { tool: ImageTool::Upscale, prompt: name, source: Some(src.file.clone()), scale: f.scale, ..Default::default() }
        }
        Card::CutOut if f.qwen => ImageJob {
            tool: ImageTool::Edit,
            prompt: qwen_cutout(&f.subject),
            typed: format!("{name} (cut out)"),
            steps: edit_steps,
            cfg_scale: guidance,
            seed: Some(random_seed() % 1_000_000),
            source: Some(src.file.clone()),
            transparent: Transparency::Qwen,
            ..Default::default()
        },
        Card::CutOut => {
            ImageJob { tool: ImageTool::CutOut, prompt: name, source: Some(src.file.clone()), crop: f.crop, ..Default::default() }
        }
    })
}

/// Run the picked card.
pub(super) fn run(studio: &mut Studio) {
    let f = &studio.pics.finish;
    let Some(src) = f.source.clone() else { return };
    let name = studio.assets.iter().find(|a| a.id == src.asset).map_or_else(String::new, |a| a.name.clone());
    // Redraw details draws from the picture's own words.
    let redraw = f.card == Card::Upscale && f.redraw;
    let words = if redraw { super::words_of(&src.file) } else { None };
    let Some(job) = job(studio, &src, words.unwrap_or_else(|| name.clone())) else { return save(studio, &src, &name) };
    if let Some(id) = super::queue(studio, src.into.clone(), vec![job]) {
        if let Some(s) = studio.pics.finish.source.as_mut() {
            s.into = Some(id);
        }
        studio.pics.finish.view = View::After;
        studio.pics.finish.last_shown = None;
    }
}

/// "parameters" in the usual form: the words, then "Steps: …, Seed: …, Size: …".
pub fn parameters(s: &serde_json::Value) -> String {
    let words = s["typed"].as_str().or(s["prompt"].as_str()).unwrap_or("").trim().to_string();
    let mut out = words;
    if let Some(n) = s["typed_negative"].as_str().or(s["negative_prompt"].as_str()).filter(|n| !n.trim().is_empty()) {
        out.push_str(&format!("\nNegative prompt: {}", n.trim()));
    }
    let mut parts = Vec::new();
    if let Some(st) = s["style_name"].as_str().filter(|n| !n.trim().is_empty()) {
        parts.push(format!("Style: {}", st.trim()));
    }
    if let Some(n) = s["steps"].as_u64() {
        parts.push(format!("Steps: {n}"));
    }
    parts.push("Sampler: euler".into());
    if let Some(g) = s["cfg_scale"].as_f64() {
        parts.push(format!("CFG scale: {g}"));
    }
    if let Some(n) = s["seed"].as_u64() {
        parts.push(format!("Seed: {n}"));
    }
    if let (Some(w), Some(h)) = (s["width"].as_u64(), s["height"].as_u64()) {
        parts.push(format!("Size: {w}x{h}"));
    }
    if let Some(t) = s["tool"].as_str() {
        parts.push(format!("Tool: {t}"));
    }
    parts.push("Model: Qwen-Image 2.1".into());
    format!("{out}\n{}", parts.join(", "))
}

/// "Dog 1!" as a file's name: "dog-1".
pub(super) fn file_stem(name: &str) -> String {
    let stem: String = name.chars().map(|c| if c.is_alphanumeric() { c.to_ascii_lowercase() } else { '-' }).collect();
    let stem = stem.split('-').filter(|s| !s.is_empty()).take(6).collect::<Vec<_>>().join("-");
    if stem.is_empty() { "picture".into() } else { stem }
}

/// Save a copy: written to the asset's work folder, then the file dialog puts it where the person wants.
fn save(studio: &mut Studio, src: &Source, name: &str) {
    let f = &studio.pics.finish;
    let format = f.format;
    let img = match artlab_geo::picture::open(&src.file) {
        Ok(i) => i.to_rgba8(),
        Err(e) => return studio.toast(format!("Couldn't read the picture: {e}"), true),
    };
    let words = if f.words {
        let rec = artlab_core::provenance::Record::read(&src.file);
        Words {
            parameters: rec.as_ref().map(|r| parameters(&r.settings)).unwrap_or_default(),
            json: rec.and_then(|r| serde_json::to_string(&r).ok()).unwrap_or_default(),
        }
    } else {
        Words::default()
    };
    let work = studio.runner.library().dir(&src.asset).join(".work");
    let tmp = work.join(format!("copy.{}", format.ext()));
    if let Err(e) = std::fs::create_dir_all(&work)
        .map_err(anyhow::Error::from)
        .and_then(|_| artlab_geo::export::save(&img, &tmp, format, f.quality, &words))
    {
        return studio.toast(format!("Couldn't write the copy: {e:#}"), true);
    }
    let file = format!("{}.{}", file_stem(name), format.ext());
    let filter: (&'static str, &'static [&'static str]) = match format {
        Format::Png => ("PNG", &["png"]),
        Format::Webp => ("WebP", &["webp"]),
        Format::Jpeg => ("JPEG", &["jpg", "jpeg"]),
    };
    if std::env::var_os("ARTLAB_SAVE_TO").is_some() {
        // Headless check: no dialog, straight to the folder named.
        let to = PathBuf::from(std::env::var_os("ARTLAB_SAVE_TO").unwrap()).join(&file);
        match std::fs::copy(&tmp, &to) {
            Ok(_) => studio.toast(format!("Saved {}", to.display()), false),
            Err(e) => studio.toast(format!("{e}"), true),
        }
        return;
    }
    crate::ui::pick_file(studio, crate::state::FilePurpose::SaveAs { src: tmp, name: file, filter });
}

// ------------------------------------------------------------------------------------------ canvas

pub(super) fn stage(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    a: &artlab_core::Asset,
    pic: Option<&(usize, PathBuf)>,
    task: Option<&(artlab_pipeline::TaskId, crate::state::TaskView)>,
    stage: egui::Rect,
) {
    sync(studio);
    let Some(src) = studio.pics.finish.source.clone() else {
        return super::canvas::picture(ui, studio, ctx, a, pic, task, stage);
    };
    let after = pic.filter(|(_, p)| *p != src.file);
    let has_after = after.is_some() || task.is_some();
    let mut view = if has_after { studio.pics.finish.view } else { View::Before };
    match view {
        View::After => super::canvas::picture(ui, studio, ctx, a, pic, task, stage),
        View::Before => {
            let shown = (0usize, src.file.clone());
            super::canvas::picture(ui, studio, ctx, a, Some(&shown), None, stage);
        }
        View::Side => side(ui, studio, ctx, &src.file, after.map(|(_, p)| p), stage),
    }
    made_from(ui, studio, pic, stage);
    if has_after {
        super::stage_switch(
            ui,
            stage,
            &mut view,
            &[(View::Before, "Before", ""), (View::After, "After", ""), (View::Side, "Side by side", "")],
        );
        studio.pics.finish.view = view;
    }
    if view != View::Before {
        let drawing = task.is_some_and(|(_, t)| t.state == crate::state::TaskState::Running);
        super::work_on_this(ui, studio, stage, "Finish", &src, pic, drawing);
    }
}

fn side(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, before: &std::path::Path, after: Option<&PathBuf>, stage: egui::Rect) {
    ui.painter().rect_filled(stage, 12, *theme::PANEL);
    let halves = [
        egui::Rect::from_min_max(stage.min + vec2(12.0, 60.0), pos2(stage.center().x - 6.0, stage.max.y - 12.0)),
        egui::Rect::from_min_max(pos2(stage.center().x + 6.0, stage.min.y + 60.0), stage.max - vec2(12.0, 12.0)),
    ];
    for (r, p) in halves.into_iter().zip([Some(before), after.map(|p| p.as_path())]) {
        let Some(p) = p else { continue };
        let Some(t) = thumb(ctx, &mut studio.textures, p, 2048) else { continue };
        let (w, h) = studio.meta.image_info(p).map_or((1, 1), |(w, h, _)| (w, h));
        let k = (r.width() / w as f32).min(r.height() / h as f32);
        let pr = egui::Rect::from_center_size(r.center(), vec2(w as f32, h as f32) * k);
        theme::checker(ui.painter(), pr);
        ui.painter().image(t.id(), pr, egui::Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
        let g = ui.painter().layout_no_wrap(format!("{w} × {h}"), theme::medium(12.0), theme::OVER);
        let lab = egui::Rect::from_center_size(pr.center_bottom() + vec2(0.0, -16.0), g.size() + vec2(14.0, 6.0));
        ui.painter().rect_filled(lab, 6, theme::shade(190));
        ui.painter().galley(lab.min + vec2(7.0, 3.0), g, theme::OVER);
    }
}

/// "Made from: <picture> v2 ← <picture> v1", from the records, at the stage's lower left.
fn made_from(ui: &mut egui::Ui, studio: &mut Studio, pic: Option<&(usize, PathBuf)>, stage: egui::Rect) {
    let Some((_, mut p)) = pic.cloned() else { return };
    let lib = studio.runner.library();
    let mut chain = Vec::new();
    for _ in 0..4 {
        let Some(rec) = studio.meta.record(&p) else { break };
        let Some(input) = rec.inputs.first().map(|i| i.path.clone()) else { break };
        let Some(a) = studio.assets.iter().find(|a| input.starts_with(lib.dir(&a.id))) else { break };
        let v = input.file_stem().map(|s| s.to_string_lossy().trim_start_matches("picture-").to_string()).unwrap_or_default();
        chain.push(format!("{} v{v}", truncate(&a.name, 22)));
        p = input;
    }
    if chain.is_empty() {
        return;
    }
    let text = format!("Made from {}", chain.join(" ← "));
    let g = ui.painter().layout_no_wrap(text, egui::FontId::proportional(11.5), theme::OVER2);
    let r = egui::Rect::from_min_size(stage.left_bottom() + vec2(12.0, -34.0), g.size() + vec2(14.0, 8.0));
    ui.painter().rect_filled(r, 7, theme::shade(190));
    ui.painter().galley(r.min + vec2(7.0, 4.0), g, theme::OVER2);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subject_from_words() {
        assert_eq!(
            subject_of("A large antique brass globe on a carved wooden stand, warm candle light"),
            "large antique brass globe on a carved wooden stand"
        );
        assert_eq!(subject_of("The knight. In armour"), "knight");
        assert_eq!(qwen_cutout("red fox."), "Extract the red fox from the picture, as it is");
    }

    #[test]
    fn parameters_line() {
        let s = serde_json::json!({"typed": "a red fox", "steps": 20, "cfg_scale": 4.0, "seed": 7, "width": 1024, "height": 768, "tool": "generate"});
        assert_eq!(
            parameters(&s),
            "a red fox\nSteps: 20, Sampler: euler, CFG scale: 4, Seed: 7, Size: 1024x768, Tool: generate, Model: Qwen-Image 2.1"
        );
    }
}
