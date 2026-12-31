//! The studio's look (docs/studio-ui.md): a dark and a light theme, one ember accent, Fira Sans, Phosphor icons, and the
//! small widgets every workspace shares (segmented control, toggle row, slider row, value tiles,
//! chips, the run button).

use std::sync::atomic::{AtomicBool, Ordering};

use artlab_core::settings::Theme;
use bevy::prelude::{Mut, Window};
use bevy::window::WindowTheme;
use bevy_egui::egui;
use egui::epaint::FontColorTransferFunction;
use egui::text::{CCursor, CCursorRange};
use egui::text_edit::TextEditState;
use egui::{
    Align2, Color32, CornerRadius, FontFamily, FontId, Id, Margin, Response, RichText, Sense, Stroke, StrokeKind, Ui, Vec2, pos2, vec2,
};

pub use egui_phosphor::regular as icon;

/// The colours of one theme (docs/studio-ui.md#look).
pub struct Palette {
    pub bg: Color32,
    pub panel: Color32,
    pub card: Color32,
    pub card_hi: Color32,
    pub line: Color32,
    pub text: Color32,
    pub text2: Color32,
    pub text3: Color32,
    pub accent: Color32,
    pub accent_dim: Color32,
    pub accent_mid: Color32,
    pub ok: Color32,
    pub warn: Color32,
    pub info: Color32,
    pub bad: Color32,
    side: Color32,
    hair: Color32,
    edge: Color32,
    picked: Color32,
    on_text: Color32,
    checker: [Color32; 2],
    hatch: Color32,
    cut: Color32,
    viewer: Color32,
}

const fn rgb(hex: u32) -> Color32 {
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

pub const DARK: Palette = Palette {
    bg: rgb(0x0B0C0F),
    panel: rgb(0x15161B),
    card: rgb(0x1D1F26),
    card_hi: rgb(0x262932),
    line: rgb(0x2A2D36),
    text: rgb(0xECEDF1),
    text2: rgb(0xA3A7B3),
    text3: rgb(0x6E7280),
    accent: EMBER,
    accent_dim: rgb(0x5A2E16),
    accent_mid: rgb(0x9A481C),
    ok: rgb(0x3DDC97),
    warn: rgb(0xFFC145),
    info: rgb(0x5AB8FF),
    bad: rgb(0xFF6B5E),
    side: rgb(0x111217),
    hair: rgb(0x23252D),
    edge: rgb(0x3A3E4A),
    picked: rgb(0x26180F),
    on_text: rgb(0x555862),
    checker: [rgb(0x22242B), rgb(0x1A1C22)],
    hatch: rgb(0x16171C),
    cut: Color32::from_rgba_premultiplied(0, 0, 0, 150),
    viewer: rgb(0x121317),
};

/// Light: the same steps the other way round. The accent and the state colours are darker, so they read as text.
const LIGHT: Palette = Palette {
    bg: rgb(0xD3D6DD),
    panel: rgb(0xEBEDF1),
    card: rgb(0xDFE2E8),
    card_hi: rgb(0xD0D4DC),
    line: rgb(0xBCC1CC),
    text: rgb(0x14161B),
    text2: rgb(0x363B46),
    text3: rgb(0x4A505C),
    accent: rgb(0xA03804),
    accent_dim: rgb(0xFFC8A6),
    accent_mid: rgb(0xF7A679),
    ok: rgb(0x04603B),
    warn: rgb(0x6B4500),
    info: rgb(0x0D4F8C),
    bad: rgb(0xA02212),
    side: rgb(0xE2E5EA),
    hair: rgb(0xD3D7DE),
    edge: rgb(0x9BA1AF),
    picked: rgb(0xFADFCD),
    on_text: rgb(0xB4B8C4),
    checker: [rgb(0xF0F1F4), rgb(0xD6D9E0)],
    hatch: rgb(0xCFD3DB),
    cut: Color32::from_rgba_premultiplied(194, 196, 199, 166),
    viewer: rgb(0xCBCFD7),
};

/// Things found in a picture (Image › Extract), each in its own colour, over the picture and in the list; the same in both
/// themes, light enough for [`ON_THING`].
pub const THINGS: [Color32; 8] =
    [EMBER, rgb(0x5AB8FF), rgb(0x3DDC97), rgb(0xFFC145), rgb(0xE58BFF), rgb(0xFF7F8E), rgb(0x4FE3E3), rgb(0xC6E05A)];
pub const ON_THING: Color32 = rgb(0x101114);
/// Modal dim backdrop (Setup, Save record).
pub const BACKDROP: Color32 = Color32::from_rgba_premultiplied(4, 4, 6, 185);
/// Film stage backdrop (stays dark in both themes).
pub const FILM_BG: Color32 = rgb(0x0C0C0E);
/// Sketch pad sheet (always white paper, as Qwen-Image 2.1 reads sketches).
pub const SKETCH_PAPER: Color32 = rgb(0xFFFFFF);
/// Tint applied to live generation previews under progress text.
pub const PREVIEW_TINT: Color32 = Color32::from_gray(200);
/// Disk-use bar colours, distinguishable in order (downloads, own files, 3D, Image, Music, Video).
pub const DISK_DOWNLOADS: Color32 = rgb(0xEB6834);
pub const DISK_OWN: Color32 = rgb(0x9085E9);
pub const DISK_3D: Color32 = rgb(0x199E70);
pub const DISK_IMAGE: Color32 = rgb(0x3987E5);
pub const DISK_MUSIC: Color32 = rgb(0xC98500);
pub const DISK_VIDEO: Color32 = rgb(0xD55181);

static LIGHT_ON: AtomicBool = AtomicBool::new(false);

/// Whether the light theme is on.
pub fn is_light() -> bool {
    LIGHT_ON.load(Ordering::Relaxed)
}

fn palette() -> &'static Palette {
    static PALETTES: [Palette; 2] = [DARK, LIGHT];
    &PALETTES[is_light() as usize]
}

/// A colour token: `*TEXT` is the text colour of the theme that is on.
pub struct Tone(fn(&'static Palette) -> &'static Color32);

impl std::ops::Deref for Tone {
    type Target = Color32;

    fn deref(&self) -> &Color32 {
        (self.0)(palette())
    }
}

pub static BG: Tone = Tone(|p| &p.bg);
pub static PANEL: Tone = Tone(|p| &p.panel);
pub static CARD: Tone = Tone(|p| &p.card);
pub static CARD_HI: Tone = Tone(|p| &p.card_hi);
pub static LINE: Tone = Tone(|p| &p.line);
pub static TEXT: Tone = Tone(|p| &p.text);
pub static TEXT2: Tone = Tone(|p| &p.text2);
pub static TEXT3: Tone = Tone(|p| &p.text3);
/// Text, icons and outlines in the accent; what is filled with it is [`EMBER`].
pub static ACCENT: Tone = Tone(|p| &p.accent);
pub static ACCENT_DIM: Tone = Tone(|p| &p.accent_dim);
/// Between the two: a fill [`TEXT`] stays readable on (progress bars).
pub static ACCENT_MID: Tone = Tone(|p| &p.accent_mid);
pub static OK: Tone = Tone(|p| &p.ok);
pub static WARN: Tone = Tone(|p| &p.warn);
pub static INFO: Tone = Tone(|p| &p.info);
pub static BAD: Tone = Tone(|p| &p.bad);
/// Setup's list of pages, and boxes set into its pages.
pub static SIDE: Tone = Tone(|p| &p.side);
/// Lines between the rows of a table.
pub static HAIR: Tone = Tone(|p| &p.hair);
/// The outline of a card that isn't there yet ("New set").
pub static EDGE: Tone = Tone(|p| &p.edge);
/// The card that is picked, under its accent outline.
pub static PICKED: Tone = Tone(|p| &p.picked);
/// Under the stripes of the room a picture is extended into.
pub static HATCH: Tone = Tone(|p| &p.hatch);
/// Over the part of a waveform or timeline the trim leaves out.
pub static CUT: Tone = Tone(|p| &p.cut);
/// Behind the 3D model.
pub static VIEWER: Tone = Tone(|p| &p.viewer);

// The same in both themes: the accent as a fill with dark ink on it, and what lies over pictures and film (light on a
// dark shade, whatever the picture is).
pub const EMBER: Color32 = rgb(0xFF7A2F);
/// [`EMBER`] under the pointer.
pub const EMBER_HI: Color32 = rgb(0xFF8E4C);
pub const ON_EMBER: Color32 = rgb(0x1A0E06);
/// Text and marks on a dark shade over a picture.
pub const OVER: Color32 = DARK.text;
pub const OVER2: Color32 = DARK.text2;
/// Warning text and marks on a dark shade over a picture or waveform card.
pub const OVER_WARN: Color32 = DARK.warn;
/// The empty part of a progress line on such a shade.
pub const OVER_LINE: Color32 = DARK.line;

/// `c` at the opacity `k`. bevy_egui blends in linear light what egui multiplied in gamma space, which turns light colours
/// grey, so in the light theme they are multiplied in linear light too.
pub fn faded(c: Color32, k: f32) -> Color32 {
    if !is_light() {
        return c.gamma_multiply(k);
    }
    // By hand: egui's own way from `Rgba` to `Color32` goes back to multiplying in gamma space.
    let c = egui::Rgba::from(c);
    let part = |v: f32| egui::ecolor::gamma_u8_from_linear_f32(v * k);
    Color32::from_rgba_premultiplied(part(c.r()), part(c.g()), part(c.b()), (c.a() * k * 255.0).round() as u8)
}

/// A dark shade under words over a picture. Stronger in the light theme, where the ground may be white: linear blending
/// makes it grey there.
pub fn shade(alpha: u8) -> Color32 {
    let a = alpha as f32 / 255.0;
    Color32::from_black_alpha(if is_light() { ((1.0 - (1.0 - a).powf(2.2)) * 255.0).round() as u8 } else { alpha })
}

/// Put the theme `choice` means on, for egui, the tokens and the window's frame. Called every frame.
pub fn follow(ctx: &egui::Context, choice: Theme, window: &mut Mut<Window>) {
    let light = match choice {
        Theme::System => crate::desktop::light().unwrap_or(false),
        Theme::Dark => false,
        Theme::Light => true,
    };
    LIGHT_ON.store(light, Ordering::Relaxed);
    let (theme, frame) = if light { (egui::Theme::Light, WindowTheme::Light) } else { (egui::Theme::Dark, WindowTheme::Dark) };
    if ctx.theme() != theme {
        ctx.set_theme(theme);
        ctx.request_repaint();
    }
    if window.window_theme != Some(frame) {
        window.window_theme = Some(frame);
    }
}

const FIRA_REGULAR: &[u8] = include_bytes!("../assets/fonts/FiraSans-Regular.ttf");
pub(crate) const FIRA_MEDIUM: &[u8] = include_bytes!("../assets/fonts/FiraSans-Medium.ttf");
const FIRA_SEMIBOLD: &[u8] = include_bytes!("../assets/fonts/FiraSans-SemiBold.ttf");
/// The app icon (lab flask, Ember), shown in the top bar and on empty screens.
pub const APP_ICON_PNG: &[u8] = include_bytes!("../assets/icons/artlab-128.png");

fn family(name: &str) -> FontFamily {
    FontFamily::Name(name.into())
}

pub fn medium(size: f32) -> FontId {
    FontId::new(size, family("medium"))
}

pub fn semibold(size: f32) -> FontId {
    FontId::new(size, family("semibold"))
}

/// Text in the semibold face.
pub fn bold(text: impl Into<String>, size: f32) -> RichText {
    RichText::new(text).font(semibold(size)).color(*TEXT)
}

pub fn weak(text: impl Into<String>) -> RichText {
    RichText::new(text).size(11.5).color(*TEXT3)
}

pub fn dim(text: impl Into<String>) -> RichText {
    RichText::new(text).size(12.0).color(*TEXT2)
}

/// Fonts, colours and spacing for the whole studio. Called once.
pub fn apply(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    for (name, bytes) in [("fira", FIRA_REGULAR), ("fira-medium", FIRA_MEDIUM), ("fira-semibold", FIRA_SEMIBOLD)] {
        fonts.font_data.insert(name.into(), egui::FontData::from_static(bytes).into());
    }
    let defaults = fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
    fonts.families.insert(FontFamily::Proportional, std::iter::once("fira".to_string()).chain(defaults.iter().cloned()).collect());
    for (fam, face) in [("medium", "fira-medium"), ("semibold", "fira-semibold")] {
        fonts.families.insert(family(fam), std::iter::once(face.to_string()).chain(defaults.iter().cloned()).collect());
    }
    egui_phosphor::add_to_fonts(&mut fonts, egui_phosphor::Variant::Regular);
    // The icons in the medium and semibold faces too (headers and buttons carry icons).
    for fam in ["medium", "semibold"] {
        if let Some(keys) = fonts.families.get_mut(&family(fam)) {
            keys.insert(1, "phosphor".into());
        }
    }
    // Last of all, the system's fonts for other scripts (Chinese, Japanese, Korean, Arabic …).
    crate::fonts::add_fallbacks(&mut fonts);
    ctx.set_fonts(fonts);
    for (theme, p) in [(egui::Theme::Dark, &DARK), (egui::Theme::Light, &LIGHT)] {
        ctx.style_mut_of(theme, |s| style(s, theme, p));
    }
}

fn style(s: &mut egui::Style, theme: egui::Theme, p: &Palette) {
    use egui::TextStyle::*;
    s.text_styles = [
        (Heading, semibold(16.0)),
        (Body, FontId::proportional(13.5)),
        (Button, FontId::proportional(13.5)),
        (Small, FontId::proportional(11.5)),
        (Monospace, FontId::monospace(12.5)),
    ]
    .into();
    s.spacing.item_spacing = vec2(8.0, 6.0);
    s.spacing.button_padding = vec2(10.0, 5.0);
    s.spacing.interact_size = vec2(36.0, 24.0);
    s.spacing.slider_rail_height = 4.0;
    s.spacing.combo_width = 120.0;
    // Labels are text, not widgets: selectable ones swallow clicks meant for the card or row
    // they sit on (the Advanced fold, picture cards).
    s.interaction.selectable_labels = false;
    if theme == egui::Theme::Light {
        // Fading to a light ground comes out as a grey band (see `faded`).
        s.spacing.scroll.fade.strength = 0.0;
    }
    let v = &mut s.visuals;
    *v = theme.default_visuals();
    if theme == egui::Theme::Light {
        // Dark letters blended in linear light come out thin and pale (see `faded`); this gives them their weight back.
        v.text_options.color_transfer_function = FontColorTransferFunction::TwoCoverageMinusCoverageSq;
        // Hints in empty fields and controls that are off: egui fades them, which leaves too little here.
        v.weak_text_color = Some(rgb(0x626875));
        v.disabled_alpha = 0.62;
    }
    v.override_text_color = None;
    v.panel_fill = p.bg;
    v.window_fill = p.panel;
    v.window_stroke = Stroke::new(1.0, p.line);
    v.window_corner_radius = CornerRadius::same(12);
    v.menu_corner_radius = CornerRadius::same(8);
    v.extreme_bg_color = p.card;
    v.faint_bg_color = p.card;
    v.code_bg_color = p.card;
    v.hyperlink_color = p.accent;
    v.warn_fg_color = p.warn;
    v.error_fg_color = p.bad;
    // Picked rows in dropdowns, selected text and progress-bar text sit on `bg_fill` in
    // `stroke`'s colour: the text colour on a dim orange, never orange on orange.
    v.selection.bg_fill = p.accent_dim;
    v.selection.stroke = Stroke::new(1.0, p.text);
    v.text_cursor.stroke = Stroke::new(2.0, p.accent);
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = p.panel;
    w.noninteractive.weak_bg_fill = p.panel;
    w.noninteractive.bg_stroke = Stroke::new(1.0, p.line);
    w.noninteractive.fg_stroke = Stroke::new(1.0, p.text2);
    for (state, fill, text) in [(&mut w.inactive, p.card, p.text), (&mut w.hovered, p.card_hi, p.text), (&mut w.active, p.card_hi, p.text)]
    {
        state.bg_fill = p.line;
        state.weak_bg_fill = fill;
        state.bg_stroke = Stroke::NONE;
        state.fg_stroke = Stroke::new(1.0, text);
        state.corner_radius = CornerRadius::same(8);
        state.expansion = 0.0;
    }
    w.hovered.bg_stroke = Stroke::new(1.0, p.line);
    w.active.bg_stroke = Stroke::new(1.0, p.accent);
    w.open.weak_bg_fill = p.card_hi;
    w.open.bg_stroke = Stroke::new(1.0, p.line);
    w.open.corner_radius = CornerRadius::same(8);
}

// ------------------------------------------------------------------------------------- frames

/// A rounded panel (the control panel and the right panel).
pub fn panel_frame() -> egui::Frame {
    egui::Frame::new().fill(*PANEL).corner_radius(14).inner_margin(Margin::same(16))
}

/// A card inside a panel.
pub fn card() -> egui::Frame {
    egui::Frame::new().fill(*CARD).corner_radius(10).inner_margin(Margin::symmetric(12, 10))
}

/// A floating box over the viewer.
pub fn float() -> egui::Frame {
    egui::Frame::new().fill(faded(*PANEL, 0.94)).stroke(Stroke::new(1.0, *LINE)).corner_radius(10).inner_margin(Margin::symmetric(12, 8))
}

/// "ADVANCED", "WHAT DO YOU WANT?": a small heading in caps.
pub fn section(ui: &mut Ui, text: &str) {
    ui.add_space(6.0);
    ui.label(RichText::new(text.to_uppercase()).font(medium(11.0)).color(*TEXT3).extra_letter_spacing(0.6));
}

/// A section heading that opens and closes (ADVANCED ⌃). The whole row is one click target.
pub fn fold(ui: &mut Ui, id: impl std::hash::Hash + std::fmt::Debug, text: &str, default_open: bool) -> bool {
    let id = ui.make_persistent_id(id);
    let mut open = ui.data_mut(|d| *d.get_persisted_mut_or(id, default_open));
    ui.add_space(6.0);
    let (rect, r) = ui.allocate_exact_size(vec2(ui.available_width(), 20.0), Sense::click());
    if r.clicked() {
        open = !open;
        ui.data_mut(|d| d.insert_persisted(id, open));
    }
    let colour = if r.hovered() { *TEXT2 } else { *TEXT3 };
    let caret = if open { icon::CARET_UP } else { icon::CARET_DOWN };
    let mut job = egui::text::LayoutJob::single_section(
        text.to_uppercase(),
        egui::TextFormat { font_id: medium(11.0), color: colour, extra_letter_spacing: 0.6, ..Default::default() },
    );
    job.wrap.max_width = f32::INFINITY;
    let title = ui.painter().layout_job(job);
    ui.painter().galley(pos2(rect.left(), rect.center().y - title.size().y / 2.0), title, colour);
    ui.painter().text(pos2(rect.right(), rect.center().y), Align2::RIGHT_CENTER, caret, FontId::proportional(13.5), colour);
    if r.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    open
}

/// The control panel of a workspace: a header (with Start over, docs/studio-ui.md#start-over), the controls (scrolling) and a footer kept
/// at the bottom (the run button).
pub fn workspace_panel(
    ui: &mut Ui,
    c: &mut crate::state::Studio,
    glyph: &str,
    title: &str,
    help: &str,
    content: impl FnOnce(&mut Ui, &mut crate::state::Studio),
    footer: impl FnOnce(&mut Ui, &mut crate::state::Studio),
) {
    panel_frame().show(ui, |ui| {
        ui.set_min_size(ui.available_size());
        ui.horizontal(|ui| {
            ui.label(RichText::new(glyph).size(18.0).color(*ACCENT));
            ui.label(bold(title, 16.5));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if !help.is_empty() {
                    ui.label(RichText::new(icon::QUESTION).color(*TEXT3)).on_hover_text(help);
                }
                crate::fresh::header(ui, c);
            });
        });
        ui.add_space(4.0);
        egui::Panel::bottom(egui::Id::new(("ws-footer", title)))
            .frame(egui::Frame::new().inner_margin(Margin { top: 8, ..Default::default() }))
            .show_separator_line(false)
            .resizable(false)
            .show(ui, |ui| footer(ui, c));
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.set_width(ui.available_width() - 4.0);
            content(ui, c);
        });
    });
}

// ------------------------------------------------------------------------------------ widgets

/// One row of choices; the picked one is light. Each choice: (value, label, optional second line).
pub fn segmented<T: PartialEq + Copy>(ui: &mut Ui, value: &mut T, choices: &[(T, &str, &str)]) -> bool {
    segmented_enabled(ui, value, choices, &|_| None)
}

/// Like [`segmented`], with choices that can be switched off (`why` says why).
pub fn segmented_enabled<'a, T: PartialEq + Copy>(
    ui: &mut Ui,
    value: &mut T,
    choices: &[(T, &str, &str)],
    why: &dyn Fn(T) -> Option<&'a str>,
) -> bool {
    segmented_shapes(ui, value, choices, why, &|_| None)
}

/// Like [`segmented_enabled`], with a small outline before the labels of choices that are a picture shape
/// (`shape`: width and height, any scale).
pub fn segmented_shapes<'a, T: PartialEq + Copy>(
    ui: &mut Ui,
    value: &mut T,
    choices: &[(T, &str, &str)],
    why: &dyn Fn(T) -> Option<&'a str>,
    shape: &dyn Fn(T) -> Option<(u32, u32)>,
) -> bool {
    let tall = choices.iter().any(|c| !c.2.is_empty());
    let h = if tall { 44.0 } else { 32.0 };
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), h + 6.0), Sense::hover());
    ui.painter().rect_filled(rect, 10, *CARD);
    let n = choices.len().max(1) as f32;
    let w = (rect.width() - 6.0) / n;
    let mut changed = false;
    for (i, (v, label, sub)) in choices.iter().enumerate() {
        let cell = egui::Rect::from_min_size(pos2(rect.min.x + 3.0 + w * i as f32, rect.min.y + 3.0), vec2(w, h));
        let blocked = why(*v);
        let r = ui.interact(cell, ui.id().with(("seg", i, *label)), if blocked.is_some() { Sense::hover() } else { Sense::click() });
        let on = *value == *v;
        if on {
            ui.painter().rect_filled(cell, 8, *TEXT);
        } else if r.hovered() && blocked.is_none() {
            ui.painter().rect_filled(cell, 8, *CARD_HI);
        }
        let (fg, fg2) = match (on, blocked.is_some()) {
            (true, _) => (*PANEL, palette().on_text),
            (false, true) => (*TEXT3, *TEXT3),
            (false, false) => (*TEXT2, *TEXT3),
        };
        let font = if on { medium(13.0) } else { FontId::proportional(13.0) };
        if let Some(s) = shape(*v) {
            let galley = ui.painter().layout_no_wrap(label.to_string(), font, fg);
            let left = cell.center().x - (SHAPE_ICON + SHAPE_GAP + galley.size().x) / 2.0;
            shape_outline(ui.painter(), pos2(left + SHAPE_ICON / 2.0, cell.center().y), s, fg);
            ui.painter().galley(pos2(left + SHAPE_ICON + SHAPE_GAP, cell.center().y - galley.size().y / 2.0), galley, fg);
        } else if sub.is_empty() {
            ui.painter().text(cell.center(), Align2::CENTER_CENTER, *label, font, fg);
        } else {
            ui.painter().text(cell.center() - vec2(0.0, 8.0), Align2::CENTER_CENTER, *label, font, fg);
            ui.painter().text(cell.center() + vec2(0.0, 9.0), Align2::CENTER_CENTER, *sub, FontId::proportional(10.5), fg2);
        }
        let r = match blocked {
            Some(w) => r.on_hover_text(w),
            None => r,
        };
        if r.clicked() && !on {
            *value = *v;
            changed = true;
        }
    }
    changed
}

/// A `Ui` in `r` that leaves the outer one's cursor where it is: for buttons inside a row of a list.
pub fn child(ui: &mut egui::Ui, r: egui::Rect, layout: egui::Layout) -> egui::Ui {
    ui.new_child(egui::UiBuilder::new().max_rect(r).layout(layout))
}

/// A tab row in a darker strip (Generate · Edit · Cut out; Assets · Versions).
pub fn tabs<T: PartialEq + Copy>(ui: &mut Ui, value: &mut T, choices: &[(T, &str)]) -> bool {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 38.0), Sense::hover());
    ui.painter().rect_filled(rect, 10, *BG);
    let w = (rect.width() - 8.0) / choices.len().max(1) as f32;
    let mut changed = false;
    for (i, (v, label)) in choices.iter().enumerate() {
        let cell = egui::Rect::from_min_size(pos2(rect.min.x + 4.0 + w * i as f32, rect.min.y + 4.0), vec2(w, 30.0));
        let r = ui.interact(cell, ui.id().with(("tab", i, *label)), Sense::click());
        let on = *value == *v;
        if on {
            ui.painter().rect_filled(cell, 7, if choices.len() > 2 { *TEXT } else { *CARD_HI });
        } else if r.hovered() {
            ui.painter().rect_filled(cell, 7, *CARD);
        }
        let fg = match (on, choices.len() > 2) {
            (true, true) => *PANEL,
            (true, false) => *TEXT,
            _ => *TEXT2,
        };
        ui.painter().text(cell.center(), Align2::CENTER_CENTER, *label, if on { medium(13.0) } else { FontId::proportional(13.0) }, fg);
        if r.clicked() && !on {
            *value = *v;
            changed = true;
        }
    }
    changed
}

/// A choice card in a grid ("Prop · One object").
pub fn option_card(ui: &mut Ui, size: Vec2, selected: bool, enabled: bool, glyph: &str, title: &str, sub: &str) -> Response {
    let (rect, r) = ui.allocate_exact_size(size, if enabled { Sense::click() } else { Sense::hover() });
    let fill = if selected {
        faded(*ACCENT_DIM, 0.45)
    } else if r.hovered() && enabled {
        *CARD_HI
    } else {
        *CARD
    };
    ui.painter().rect_filled(rect, 10, fill);
    if selected {
        ui.painter().rect_stroke(rect, 10, Stroke::new(1.5, *ACCENT), StrokeKind::Inside);
    }
    let (fg, fg2) = match (selected, enabled) {
        (true, _) => (*ACCENT, *TEXT2),
        (false, true) => (*TEXT, *TEXT3),
        (false, false) => (*TEXT3, *TEXT3),
    };
    let p = ui.painter_at(rect.shrink2(vec2(6.0, 0.0)));
    p.text(rect.min + vec2(12.0, 16.0), Align2::LEFT_CENTER, format!("{glyph}  {title}"), medium(14.0), fg);
    p.text(rect.min + vec2(12.0, 35.0), Align2::LEFT_CENTER, sub, FontId::proportional(11.5), fg2);
    r
}

/// A switch drawn like the mockup's (orange when on).
pub fn switch(ui: &mut Ui, on: &mut bool, enabled: bool) -> Response {
    let (rect, mut r) = ui.allocate_exact_size(vec2(34.0, 20.0), if enabled { Sense::click() } else { Sense::hover() });
    if r.clicked() {
        *on = !*on;
        r.mark_changed();
    }
    let t = ui.ctx().animate_bool_responsive(r.id, *on);
    let off = if enabled { *LINE } else { *CARD_HI };
    let fill = lerp_colour(off, if enabled { EMBER } else { *ACCENT_DIM }, t);
    ui.painter().rect_filled(rect, 10, fill);
    let x = egui::lerp((rect.left() + 10.0)..=(rect.right() - 10.0), t);
    ui.painter().circle_filled(pos2(x, rect.center().y), 7.0, if enabled { OVER } else { *TEXT3 });
    r
}

fn lerp_colour(a: Color32, b: Color32, t: f32) -> Color32 {
    let l = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgb(l(a.r(), b.r()), l(a.g(), b.g()), l(a.b(), b.b()))
}

/// A card with a title, a second line and a switch at the right.
pub fn toggle_row(ui: &mut Ui, on: &mut bool, title: &str, sub: &str, enabled: bool) -> Response {
    let inner = card().show(ui, |ui| {
        ui.set_width(ui.available_width());
        let text_w = ui.available_width() - 48.0;
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.set_width(text_w);
                ui.label(RichText::new(title).size(13.5).color(if enabled { *TEXT } else { *TEXT3 }));
                if !sub.is_empty() {
                    ui.label(weak(sub));
                }
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| switch(ui, on, enabled)).inner
        })
        .inner
    });
    inner.inner
}

/// Where a Before/After split's line stands over a picture at `r` (`stage`: the part on screen), as a screen x.
/// `at` is the line's place across the picture (0 to 1); dragging with the left button moves it. `resp` is the
/// stage's response (it must sense drags).
pub fn split_x(resp: &Response, r: egui::Rect, stage: egui::Rect, at: &mut f32) -> f32 {
    let seen = r.intersect(stage);
    if resp.dragged_by(egui::PointerButton::Primary)
        && let Some(p) = resp.interact_pointer_pos()
    {
        *at = split_at(p.x, r);
    }
    if resp.hovered() || resp.dragged_by(egui::PointerButton::Primary) {
        resp.ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    // Zoomed in, the line stays where it can be reached.
    let x = r.min.x + *at * r.width();
    if seen.width() > 0.0 { x.clamp(seen.min.x, seen.max.x) } else { x }
}

/// A pointer's place across the picture at `r`, 0 to 1.
fn split_at(x: f32, r: egui::Rect) -> f32 {
    ((x - r.min.x) / r.width().max(1.0)).clamp(0.0, 1.0)
}

/// The split's line at `x` with its handle, over the part of the picture on screen.
pub fn split_line(painter: &egui::Painter, r: egui::Rect, stage: egui::Rect, x: f32) {
    let seen = r.intersect(stage);
    // A dark edge, so it reads on a white picture too.
    let edge = Color32::from_black_alpha(150);
    painter.vline(x, seen.y_range(), Stroke::new(4.0, edge));
    painter.vline(x, seen.y_range(), Stroke::new(2.0, OVER));
    let c = pos2(x, seen.center().y);
    painter.circle(c, 14.0, OVER, Stroke::new(1.0, edge));
    painter.text(c, Align2::CENTER_CENTER, icon::ARROWS_HORIZONTAL, FontId::proportional(16.0), DARK.bg);
}

/// A label with its value at the right, then a slider over the full width.
pub fn slider_row(ui: &mut Ui, label: &str, value_text: &str, value: &mut f32, range: std::ops::RangeInclusive<f32>) -> Response {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).color(*TEXT));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| ui.label(RichText::new(value_text).font(medium(13.0))));
    });
    let w = ui.available_width();
    slider(ui, value, range, w)
}

/// A slider like the mockup's: a thin grey rail, orange up to the value, a round white handle.
/// Click or drag anywhere on it; arrow keys nudge it when it has focus.
pub fn slider(ui: &mut Ui, value: &mut f32, range: std::ops::RangeInclusive<f32>, width: f32) -> Response {
    let (lo, hi) = (*range.start(), *range.end());
    let handle = 8.0;
    let (rect, mut r) = ui.allocate_exact_size(vec2(width, 22.0), Sense::click_and_drag());
    let x0 = rect.left() + handle;
    let x1 = rect.right() - handle;
    let span = (x1 - x0).max(1.0);
    if let Some(p) = r.interact_pointer_pos().filter(|_| r.dragged() || r.clicked() || r.drag_started()) {
        let t = ((p.x - x0) / span).clamp(0.0, 1.0);
        let v = lo + (hi - lo) * t;
        if v != *value {
            *value = v;
            r.mark_changed();
        }
    }
    if r.has_focus() {
        let step = (hi - lo) / 100.0;
        let (left, right) = ui.input(|i| (i.key_pressed(egui::Key::ArrowLeft), i.key_pressed(egui::Key::ArrowRight)));
        if left || right {
            *value = (*value + if right { step } else { -step }).clamp(lo, hi);
            r.mark_changed();
        }
    }
    let t = if hi > lo { ((*value - lo) / (hi - lo)).clamp(0.0, 1.0) } else { 0.0 };
    let cy = rect.center().y;
    let cx = x0 + span * t;
    let rail = egui::Rect::from_min_max(pos2(x0, cy - 2.0), pos2(x1, cy + 2.0));
    let p = ui.painter();
    p.rect_filled(rail, 2, *LINE);
    p.rect_filled(egui::Rect::from_min_max(rail.min, pos2(cx, rail.max.y)), 2, EMBER);
    let grow = if r.dragged() {
        1.5
    } else if r.hovered() {
        0.8
    } else {
        0.0
    };
    p.circle_filled(pos2(cx, cy + 1.0), handle + grow + 1.0, Color32::from_black_alpha(90));
    p.circle(pos2(cx, cy), handle + grow, OVER, Stroke::new(1.0, Color32::from_rgb(0xC9, 0xCB, 0xD2)));
    r
}

/// A small box with a caption and a value (Seed, Steps, Height …); `body` draws the value.
pub fn tile<R>(ui: &mut Ui, width: f32, caption: &str, body: impl FnOnce(&mut Ui) -> R) -> R {
    egui::Frame::new()
        .fill(*CARD)
        .corner_radius(8)
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_width(width - 20.0);
            // Caption over value, whatever the row around it lays out.
            ui.vertical(|ui| {
                ui.set_width(width - 20.0);
                ui.label(RichText::new(caption).size(10.5).color(*TEXT3));
                body(ui)
            })
            .inner
        })
        .inner
}

/// Tiles side by side, sharing the row.
pub fn tile_width(ui: &Ui, n: usize) -> f32 {
    let gap = ui.spacing().item_spacing.x;
    ((ui.available_width() - gap * (n as f32 - 1.0)) / n as f32 - 1.0).floor()
}

/// The side of the square a picture shape's outline is fitted in, and the gap to its label.
const SHAPE_ICON: f32 = 14.0;
const SHAPE_GAP: f32 = 6.0;

/// The outline's size for a picture shape: its longer side fills the icon, the shorter one stays visible.
fn shape_size((w, h): (u32, u32)) -> Vec2 {
    let (w, h) = (w.max(1) as f32, h.max(1) as f32);
    let long = w.max(h);
    vec2((w / long * SHAPE_ICON).max(4.0), (h / long * SHAPE_ICON).max(4.0))
}

/// A small outline of a picture shape, e.g. a wide one for 16:9.
fn shape_outline(painter: &egui::Painter, center: egui::Pos2, shape: (u32, u32), colour: Color32) {
    let rect = egui::Rect::from_center_size(center, shape_size(shape));
    painter.rect_stroke(rect, 2, Stroke::new(1.3, colour), StrokeKind::Inside);
}

/// A rounded pill; picked ones have an orange outline.
pub fn chip(ui: &mut Ui, text: &str, selected: bool) -> Response {
    shape_chip(ui, text, None, selected)
}

/// A compact clickable pill badge with fixed allocation (never changes size or jitters on hover).
pub fn pill(ui: &mut Ui, text: &str, fg: Color32, stroke: Color32) -> Response {
    let galley = ui.painter().layout_no_wrap(text.to_string(), medium(11.5), fg);
    let size = vec2(galley.size().x + 20.0, 24.0);
    let (rect, r) = ui.allocate_exact_size(size, Sense::click());
    let fill = if r.hovered() { *CARD_HI } else { *CARD };
    ui.painter().rect_filled(rect, 12, fill);
    ui.painter().rect_stroke(rect, 12, Stroke::new(1.0, stroke), StrokeKind::Inside);
    ui.painter().galley(rect.center() - galley.size() / 2.0, galley, fg);
    if r.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    r
}

/// A [`chip`] that picks a picture shape: a small outline of it (width and height, any scale) before the label.
pub fn shape_chip(ui: &mut Ui, text: &str, shape: Option<(u32, u32)>, selected: bool) -> Response {
    let font = FontId::proportional(12.5);
    let colour = if selected { *ACCENT } else { *TEXT2 };
    let galley = ui.painter().layout_no_wrap(text.to_string(), font, colour);
    let lead = if shape.is_some() { SHAPE_ICON + SHAPE_GAP } else { 0.0 };
    let size = vec2(galley.size().x + lead + 22.0, 26.0);
    let (rect, r) = ui.allocate_exact_size(size, Sense::click());
    let fill = if selected {
        faded(*ACCENT_DIM, 0.5)
    } else if r.hovered() {
        *CARD_HI
    } else {
        *CARD
    };
    ui.painter().rect_filled(rect, 13, fill);
    if selected {
        ui.painter().rect_stroke(rect, 13, Stroke::new(1.0, *ACCENT), StrokeKind::Inside);
    }
    if let Some(s) = shape {
        shape_outline(ui.painter(), pos2(rect.min.x + 11.0 + SHAPE_ICON / 2.0, rect.center().y), s, colour);
    }
    ui.painter().galley(rect.center() + vec2(lead / 2.0, 0.0) - galley.size() / 2.0, galley, *TEXT);
    r
}

/// A small tag ("Proven wording", "Qwen-Image 2.1") inside a text box.
pub fn tag(ui: &mut Ui, text: &str, on: bool) -> Response {
    let font = FontId::proportional(11.5);
    let colour = if on { *ACCENT } else { *TEXT2 };
    let galley = ui.painter().layout_no_wrap(text.to_string(), font, colour);
    let (rect, r) = ui.allocate_exact_size(vec2(galley.size().x + 16.0, 22.0), Sense::click());
    ui.painter().rect_filled(
        rect,
        6,
        if on {
            faded(*ACCENT_DIM, 0.5)
        } else if r.hovered() {
            *CARD_HI
        } else {
            *CARD
        },
    );
    ui.painter().galley(rect.center() - galley.size() / 2.0, galley, colour);
    r
}

/// The big orange button at the bottom of a control panel. `estimate` is shown in a pill ("~25 min").
pub fn run_button(ui: &mut Ui, text: &str, estimate: &str, enabled: bool) -> Response {
    let (rect, r) = ui.allocate_exact_size(vec2(ui.available_width(), 46.0), if enabled { Sense::click() } else { Sense::hover() });
    let fill = match (enabled, r.hovered()) {
        (false, _) => *ACCENT_DIM,
        (true, true) => EMBER_HI,
        (true, false) => EMBER,
    };
    ui.painter().rect_filled(rect, 10, fill);
    let fg = if enabled { ON_EMBER } else { *TEXT3 };
    let title = ui.painter().layout_no_wrap(text.to_string(), semibold(15.0), fg);
    let pill = (!estimate.is_empty()).then(|| ui.painter().layout_no_wrap(estimate.to_string(), medium(11.5), fg));
    let pill_w = pill.as_ref().map_or(0.0, |p| p.size().x + 14.0 + 8.0);
    let x = rect.center().x - (title.size().x + pill_w) / 2.0;
    let tw = title.size().x;
    ui.painter().galley(pos2(x, rect.center().y - title.size().y / 2.0), title, fg);
    if let Some(p) = pill {
        let pr = egui::Rect::from_min_size(pos2(x + tw + 8.0, rect.center().y - 10.0), vec2(p.size().x + 14.0, 20.0));
        ui.painter().rect_filled(pr, 10, Color32::from_black_alpha(if enabled { 40 } else { 60 }));
        ui.painter().galley(pr.center() - p.size() / 2.0, p, fg);
    }
    r
}

/// A square button with one icon (the viewer's tools, the brush palette).
pub fn icon_button(ui: &mut Ui, glyph: &str, on: bool, hint: &str) -> Response {
    let (rect, r) = ui.allocate_exact_size(vec2(32.0, 32.0), Sense::click());
    if on {
        ui.painter().circle_filled(rect.center(), 15.0, EMBER);
    } else if r.hovered() {
        ui.painter().rect_filled(rect, 8, *CARD_HI);
    }
    let fg = if on { ON_EMBER } else { *TEXT2 };
    ui.painter().text(rect.center(), Align2::CENTER_CENTER, glyph, FontId::proportional(17.0), fg);
    r.on_hover_text(hint)
}

/// A flat text button with an icon (draw again · mirror · brush).
pub fn link(ui: &mut Ui, glyph: &str, text: &str, enabled: bool) -> Response {
    let colour = if enabled { *TEXT2 } else { *TEXT3 };
    let label = if glyph.is_empty() { text.to_string() } else { format!("{glyph} {text}") };
    // Never broken inside: in a wrapped row a link that doesn't fit moves to the next line whole. A label that
    // wraps takes the row's full width and widens the panel, so everything below it overflows.
    let text = egui::Label::new(RichText::new(label).size(12.5).color(colour)).wrap_mode(egui::TextWrapMode::Extend);
    let r = ui.add_enabled(enabled, text.sense(Sense::click()));
    if r.hovered() && enabled {
        ui.painter().hline(r.rect.x_range(), r.rect.bottom(), Stroke::new(1.0, *TEXT3));
    }
    r
}

/// A plain button with an optional icon.
pub fn button(ui: &mut Ui, glyph: &str, text: &str, enabled: bool) -> Response {
    let label = if glyph.is_empty() { text.to_string() } else { format!("{glyph}  {text}") };
    ui.add_enabled(enabled, egui::Button::new(RichText::new(label).size(13.0)).min_size(vec2(0.0, 28.0)))
}

/// A light button (Export, Make 3D on a picture).
pub fn light_button(ui: &mut Ui, glyph: &str, text: &str, enabled: bool) -> Response {
    let label = if glyph.is_empty() { text.to_string() } else { format!("{glyph}  {text}") };
    let b = egui::Button::new(RichText::new(label).font(medium(13.0)).color(if enabled { *PANEL } else { *TEXT3 }))
        .fill(if enabled { *TEXT } else { *CARD })
        .corner_radius(8)
        .min_size(vec2(0.0, 30.0));
    ui.add_enabled(enabled, b)
}

/// An orange button (Make 3D on a picture tile).
pub fn accent_button(ui: &mut Ui, glyph: &str, text: &str, enabled: bool) -> Response {
    let label = if glyph.is_empty() { text.to_string() } else { format!("{glyph}  {text}") };
    let b = egui::Button::new(RichText::new(label).font(medium(12.5)).color(ON_EMBER))
        .fill(if enabled { EMBER } else { *ACCENT_DIM })
        .corner_radius(7)
        .min_size(vec2(0.0, 26.0));
    ui.add_enabled(enabled, b)
}

/// The words of a card that opens a menu of others: `name` and `tail` (its version) over `sub`, with "Change" on the
/// right. A long name is cut short, never the tail, and nothing runs under "Change".
pub fn change_words(ui: &mut Ui, name: &str, tail: &str, sub: &str) {
    let width = |ui: &Ui, text: &str, font: FontId| ui.painter().layout_no_wrap(text.to_string(), font, Color32::WHITE).size().x;
    let change = width(ui, "Change", egui::TextStyle::Body.resolve(ui.style()));
    let room = (ui.available_width() - change - 2.0 * ui.spacing().item_spacing.x).max(40.0);
    ui.vertical(|ui| {
        ui.set_max_width(room);
        let font = medium(13.5);
        let tail_w = width(ui, tail, font.clone());
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.scope(|ui| {
                ui.set_max_width((room - tail_w - 1.0).max(20.0));
                ui.add(egui::Label::new(RichText::new(name).font(font.clone())).truncate());
            });
            if !tail.is_empty() {
                ui.label(RichText::new(tail).font(font));
            }
        });
        ui.add(egui::Label::new(weak(sub)).truncate());
    });
    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| ui.label(RichText::new("Change").color(*ACCENT)));
}

/// A thin progress line (accent on a grey rail).
pub fn progress_line(ui: &mut Ui, width: f32, fraction: f32) {
    let (rect, _) = ui.allocate_exact_size(vec2(width, 4.0), Sense::hover());
    ui.painter().rect_filled(rect, 2, *LINE);
    let mut done = rect;
    done.set_width(rect.width() * fraction.clamp(0.0, 1.0));
    ui.painter().rect_filled(done, 2, EMBER);
}

/// A text box with a frame and an orange outline while typing.
pub fn text_box(ui: &mut Ui, text: &mut String, hint: &str, rows: usize) -> Response {
    let id = ui.next_auto_id();
    text_box_at(ui, id, text, hint, rows)
}

/// A [`text_box`] that [`put_in`] can put a picture's name into: `id` is its own, whatever stands above it.
pub fn words_box(ui: &mut Ui, id: Id, text: &mut String, hint: &str, rows: usize) -> Response {
    // Words set from elsewhere (an idea, the prompt helper) go on at their end, not where the old ones were clicked.
    if !same_words(ui.ctx(), id, text) {
        set_cursor(ui.ctx(), id, text, text.chars().count());
    }
    let r = text_box_at(ui, id, text, hint, rows);
    remember_words(ui.ctx(), id, text);
    r
}

/// Put `name` where the cursor of the [`words_box`] `id` is or last was (at the end if it was never in it), with the
/// spaces it needs, and go on typing behind it.
pub fn put_in(ctx: &egui::Context, id: Id, text: &mut String, name: &str) {
    let state = TextEditState::load(ctx, id).filter(|_| same_words(ctx, id, text));
    let at = state.and_then(|s| s.cursor.char_range()).map_or(usize::MAX, |r| r.primary.index.0);
    let at = insert_word(text, at, name);
    set_cursor(ctx, id, text, at);
    remember_words(ctx, id, text);
    ctx.memory_mut(|m| m.request_focus(id));
}

/// `word` put into `text` before character `at`; returns the character after it and its space.
fn insert_word(text: &mut String, at: usize, word: &str) -> usize {
    let at = at.min(text.chars().count());
    let byte = text.char_indices().nth(at).map_or(text.len(), |(b, _)| b);
    let before = text[..byte].chars().next_back();
    let after = text[byte..].chars().next();
    let lead = if before.is_none_or(|c| c.is_whitespace() || "([{\"'“‘„«".contains(c)) { "" } else { " " };
    let tail = if after.is_none_or(char::is_alphanumeric) || after == Some('@') { " " } else { "" };
    text.insert_str(byte, &format!("{lead}{word}{tail}"));
    // Over a space that was there already.
    at + lead.len() + word.chars().count() + if after == Some(' ') { 1 } else { tail.len() }
}

fn set_cursor(ctx: &egui::Context, id: Id, text: &str, at: usize) {
    let mut state = TextEditState::load(ctx, id).unwrap_or_default();
    state.cursor.set_char_range(Some(CCursorRange::one(CCursor::new(at.min(text.chars().count())))));
    state.store(ctx, id);
}

/// Whether `text` is what the box last held (only a hash is kept: hidden assets' words must not stay in memory).
fn same_words(ctx: &egui::Context, id: Id, text: &str) -> bool {
    ctx.data(|d| d.get_temp::<Id>(id.with("words"))) == Some(Id::new(text))
}

fn remember_words(ctx: &egui::Context, id: Id, text: &str) {
    ctx.data_mut(|d| d.insert_temp(id.with("words"), Id::new(text)));
}

fn text_box_at(ui: &mut Ui, id: Id, text: &mut String, hint: &str, rows: usize) -> Response {
    let focused = ui.memory(|m| m.has_focus(id));
    egui::Frame::new()
        .fill(*CARD)
        .corner_radius(10)
        .stroke(Stroke::new(1.0, if focused { *ACCENT } else { *LINE }))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.add(
                egui::TextEdit::multiline(text)
                    .id(id)
                    .hint_text(hint)
                    .desired_rows(rows)
                    .desired_width(f32::INFINITY)
                    .frame(egui::Frame::NONE)
                    .font(FontId::proportional(13.5)),
            )
        })
        .inner
}

/// One line of text in the text box's frame (a name).
pub fn text_line(ui: &mut Ui, text: &mut String, hint: &str) -> Response {
    let id = ui.next_auto_id();
    let focused = ui.memory(|m| m.has_focus(id));
    egui::Frame::new()
        .fill(*CARD)
        .corner_radius(10)
        .stroke(Stroke::new(1.0, if focused { *ACCENT } else { *LINE }))
        .inner_margin(Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.add(
                egui::TextEdit::singleline(text)
                    .id(id)
                    .hint_text(hint)
                    .desired_width(f32::INFINITY)
                    .frame(egui::Frame::NONE)
                    .font(FontId::proportional(13.5)),
            )
        })
        .inner
}

/// A number with − and + buttons (How many, Tries).
pub fn stepper(ui: &mut Ui, value: &mut u32, range: std::ops::RangeInclusive<u32>) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        if ui.add(egui::Button::new(RichText::new(icon::MINUS).color(*TEXT2)).frame(false)).clicked() && *value > *range.start() {
            *value -= 1;
            changed = true;
        }
        let w = ui.available_width() - 28.0;
        ui.add_sized([w.max(20.0), 22.0], egui::Label::new(RichText::new(value.to_string()).font(medium(15.0))));
        if ui.add(egui::Button::new(RichText::new(icon::PLUS).color(*TEXT2)).frame(false)).clicked() && *value < *range.end() {
            *value += 1;
            changed = true;
        }
    });
    changed
}

/// A status dot and text (GPU · idle).
pub fn dot(ui: &mut Ui, colour: Color32) {
    let (rect, _) = ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
    ui.painter().circle_filled(rect.center(), 4.0, colour);
}

/// A checkered backdrop for cut-out pictures.
pub fn checker(painter: &egui::Painter, rect: egui::Rect) {
    let [under, square] = palette().checker;
    painter.rect_filled(rect, 0, under);
    let s = 12.0;
    let (nx, ny) = ((rect.width() / s).ceil() as i32, (rect.height() / s).ceil() as i32);
    for y in 0..ny {
        for x in 0..nx {
            if (x + y) % 2 == 0 {
                let r = egui::Rect::from_min_size(rect.min + vec2(x as f32 * s, y as f32 * s), vec2(s, s)).intersect(rect);
                painter.rect_filled(r, 0, square);
            }
        }
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;

    #[test]
    fn the_split_follows_the_pointer_within_the_picture() {
        let r = egui::Rect::from_min_size(pos2(100.0, 0.0), vec2(400.0, 300.0));
        assert_eq!(split_at(200.0, r), 0.25);
        assert_eq!(split_at(0.0, r), 0.0);
        assert_eq!(split_at(900.0, r), 1.0);
    }

    /// Press on the picture and drag: the line goes along, and stays where it is let go.
    #[test]
    fn dragging_on_the_stage_moves_the_line() {
        use egui::{Event, PointerButton, Rect};
        let ctx = egui::Context::default();
        let stage = Rect::from_min_size(egui::Pos2::ZERO, vec2(800.0, 600.0));
        let pic = Rect::from_min_size(pos2(200.0, 100.0), vec2(400.0, 400.0));
        let (mut at, mut x) = (0.5, 0.0);
        let mut frame = |events: Vec<Event>| {
            let input = egui::RawInput { screen_rect: Some(stage), events, ..Default::default() };
            let mut out = ctx.run_ui(input, |ui| {
                let resp = ui.interact(stage, ui.id().with("stage"), Sense::click_and_drag());
                x = split_x(&resp, pic, stage, &mut at);
            });
            out.textures_delta.clear();
            x
        };
        let button = |p, pressed| Event::PointerButton { pos: p, button: PointerButton::Primary, pressed, modifiers: Default::default() };
        assert_eq!(frame(vec![]), 400.0, "the middle at first");
        frame(vec![Event::PointerMoved(pos2(400.0, 300.0))]);
        frame(vec![button(pos2(400.0, 300.0), true)]);
        frame(vec![Event::PointerMoved(pos2(340.0, 300.0))]);
        assert_eq!(frame(vec![Event::PointerMoved(pos2(300.0, 310.0))]), 300.0);
        assert_eq!(frame(vec![Event::PointerMoved(pos2(20.0, 310.0))]), 200.0, "not past the picture's edge");
        frame(vec![Event::PointerMoved(pos2(500.0, 310.0))]);
        frame(vec![button(pos2(500.0, 310.0), false)]);
        assert_eq!(frame(vec![Event::PointerMoved(pos2(250.0, 310.0))]), 500.0, "let go: it stays");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// WCAG contrast of two opaque colours.
    fn contrast(a: Color32, b: Color32) -> f32 {
        let lum = |c: Color32| {
            let [r, g, b, _] = egui::Rgba::from(c).to_array();
            0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05
        };
        let (a, b) = (lum(a), lum(b));
        a.max(b) / a.min(b)
    }

    #[test]
    fn words_read_in_both_themes() {
        // Light has no headroom to lose: small dark letters on a light ground need more.
        for (theme, p, small, state) in [("dark", &DARK, 3.0, 4.0), ("light", &LIGHT, 5.0, 4.5)] {
            for (on, ground) in [("bg", p.bg), ("panel", p.panel), ("card", p.card)] {
                for (what, c, least) in [
                    ("text", p.text, 7.0),
                    ("text2", p.text2, 4.5),
                    ("text3", p.text3, small),
                    ("accent", p.accent, state),
                    ("ok", p.ok, state),
                    ("warn", p.warn, state),
                    ("info", p.info, state),
                    ("bad", p.bad, state),
                ] {
                    let k = contrast(c, ground);
                    assert!(k >= least, "{theme}: {what} on {on} is {k:.1}, needs {least}");
                }
            }
            assert!(contrast(p.text, p.accent_mid) >= 4.5, "{theme}: words on a progress bar");
            assert!(contrast(p.text, p.accent_dim) >= 4.5, "{theme}: words on a picked row");
        }
        assert!(contrast(ON_EMBER, EMBER) >= 4.5);
    }

    #[test]
    fn a_name_goes_in_with_the_spaces_it_needs() {
        for (text, at, want, cursor) in [
            ("", 0, "@fox ", 5),
            ("the end", usize::MAX, "the end @fox ", 13),
            ("the end ", 8, "the end @fox ", 13),
            ("put  on it", 4, "put @fox on it", 9),
            ("put on it", 4, "put @fox on it", 9),
            ("put on it", 3, "put @fox on it", 9),
            ("like , and", 5, "like @fox, and", 9),
            ("(so)", 1, "(@fox so)", 6),
            ("größer für dich", 11, "größer für @fox dich", 16),
        ] {
            let mut t = text.to_string();
            let c = insert_word(&mut t, at, "@fox");
            assert_eq!((t.as_str(), c), (want, cursor), "{text:?} at {at}");
        }
    }

    /// Click into the words, leave them, press a name: it goes where the cursor was, and typing goes on behind it.
    #[test]
    fn a_name_goes_where_the_cursor_was() {
        use egui::{Event, Modifiers, PointerButton, Pos2};
        let ctx = egui::Context::default();
        let id = Id::new("some words");
        let mut text = "put on it".to_string();
        let frame = |text: &mut String, events: Vec<Event>, name: Option<&str>| {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, vec2(400.0, 300.0))),
                events,
                ..Default::default()
            };
            let mut at = egui::Rect::NOTHING;
            let mut out = ctx.run_ui(input, |ui| {
                at = words_box(ui, id, text, "", 2).rect;
                if let Some(n) = name {
                    put_in(ui.ctx(), id, text, n);
                }
            });
            out.textures_delta.clear();
            at
        };
        let click = |p: Pos2, pressed| Event::PointerButton { pos: p, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE };
        let r = frame(&mut text, vec![], None);
        let start = r.left_top() + vec2(1.0, 8.0);
        let away = pos2(200.0, 280.0);
        for p in [start, away] {
            frame(&mut text, vec![Event::PointerMoved(p)], None);
            frame(&mut text, vec![click(p, true)], None);
            frame(&mut text, vec![click(p, false)], None);
        }
        frame(&mut text, vec![], Some("@fox"));
        assert_eq!(text, "@fox put on it");
        frame(&mut text, vec![], None);
        frame(&mut text, vec![Event::Text("may ".into())], None);
        assert_eq!(text, "@fox may put on it");
        // An idea replaces the words: the next name goes behind it.
        text = "Dress it like ".into();
        frame(&mut text, vec![], None);
        frame(&mut text, vec![], Some("@hat"));
        assert_eq!(text, "Dress it like @hat ");
    }

    #[test]
    fn shape_icons_look_like_their_shape() {
        assert_eq!(shape_size((1328, 1328)), vec2(SHAPE_ICON, SHAPE_ICON));
        let (wide, tall) = (shape_size((16, 9)), shape_size((9, 16)));
        assert!((wide.x / wide.y - 16.0 / 9.0).abs() < 0.01 && wide.x == SHAPE_ICON);
        assert_eq!((wide.x, wide.y), (tall.y, tall.x));
        assert_eq!(shape_size((4000, 10)).y, 4.0, "a very long frame still shows");
    }
}
