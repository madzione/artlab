//! Visual Art Style Picker modal & compact card section (docs/image-studio.md#art-styles):
//! shared across Image › Generate, Image › Compose, Image › Edit, and 3D › Picture so users can
//! browse big visual thumbnails of bundled starter styles and custom user styles from any picture tool.

use std::path::PathBuf;

use artlab_core::styles::{ArtStyle, STYLE_CATEGORIES};
use artlab_pipeline::StyleFollow;
use bevy_egui::egui;
use egui::{Align2, Margin, Rect, RichText, Sense, Stroke, pos2, vec2};

use crate::state::{Mode, Studio};
use crate::theme::{self, ACCENT, CARD, CARD_HI, LINE, PANEL, TEXT, TEXT2, TEXT3, icon};
use crate::ui::{thumb, truncate};

/// Which form's art style slot the Visual Style Browser modal is picking for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StyleTarget {
    ImageGenerate,
    ImageCompose,
    ImageEdit,
    ThreeDPicture,
}

/// State of the floating Visual Art Style Browser modal.
#[derive(Debug, Clone)]
pub struct StylePickerModal {
    pub target: StyleTarget,
    pub search: String,
    /// `""` = All, `"__my__"` = My styles, `"__builtin__"` = Built-in, or a category name.
    pub filter: String,
}

impl StylePickerModal {
    pub fn for_target(target: StyleTarget) -> Self {
        Self { target, search: String::new(), filter: String::new() }
    }
}

/// Resolve an optional style id from `Studio::pics.styles` into the fields an `ImageJob` or `PictureTweaks` needs.
pub(crate) fn resolve_fields(studio: &Studio, style_id: Option<&str>) -> (Option<String>, String, String, String, Vec<PathBuf>) {
    match style_id.and_then(|id| studio.pics.styles.iter().find(|(s, _)| s.id == id)) {
        Some((s, paths)) => (Some(s.id.clone()), s.name.clone(), s.description.clone(), s.negative.clone(), paths.clone()),
        None => (None, String::new(), String::new(), String::new(), Vec::new()),
    }
}

fn current_slot(studio: &Studio, target: StyleTarget) -> (Option<String>, StyleFollow) {
    match target {
        StyleTarget::ImageGenerate => (studio.pics.form.style_id.clone(), studio.pics.form.style_follow),
        StyleTarget::ImageCompose => (studio.pics.compose.style_id.clone(), studio.pics.compose.style_follow),
        StyleTarget::ImageEdit => (studio.pics.edit.style_id.clone(), studio.pics.edit.style_follow),
        StyleTarget::ThreeDPicture => (studio.gen_form.style_id.clone(), studio.gen_form.style_follow),
    }
}

fn set_slot_id(studio: &mut Studio, target: StyleTarget, id: Option<String>) {
    match target {
        StyleTarget::ImageGenerate => studio.pics.form.style_id = id,
        StyleTarget::ImageCompose => studio.pics.compose.style_id = id,
        StyleTarget::ImageEdit => studio.pics.edit.style_id = id,
        StyleTarget::ThreeDPicture => studio.gen_form.style_id = id,
    }
}

fn set_slot_follow(studio: &mut Studio, target: StyleTarget, follow: StyleFollow) {
    match target {
        StyleTarget::ImageGenerate => studio.pics.form.style_follow = follow,
        StyleTarget::ImageCompose => studio.pics.compose.style_follow = follow,
        StyleTarget::ImageEdit => studio.pics.edit.style_follow = follow,
        StyleTarget::ThreeDPicture => studio.gen_form.style_follow = follow,
    }
}

/// Compact "Art style" picker card rendered in a tool panel; clicking it opens the visual thumbnail browser modal.
pub(crate) fn section(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, target: StyleTarget) {
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        theme::section(ui, "Art style");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if theme::link(ui, icon::PALETTE, "Manage", true)
                .on_hover_text("Open the Art Style Library to create, edit or import styles")
                .clicked()
            {
                studio.mode = Mode::Image;
                studio.pics.tool = super::PicTool::Styles;
            }
        });
    });

    let (cur_id, mut cur_follow) = current_slot(studio, target);
    let picked = cur_id.as_deref().and_then(|id| studio.pics.styles.iter().find(|(s, _)| s.id == id)).cloned();
    let count = studio.pics.styles.len();

    let mut clear = false;
    let card_resp = theme::card()
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                if let Some((style, paths)) = &picked {
                    if let Some(first) = paths.first()
                        && let Some(t) = thumb(ctx, &mut studio.textures, first, 128)
                    {
                        ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(40.0, 40.0)).corner_radius(6));
                    } else {
                        let (r, _) = ui.allocate_exact_size(vec2(40.0, 40.0), Sense::hover());
                        ui.painter().rect_filled(r, 6, *CARD_HI);
                    }
                    ui.vertical(|ui| {
                        ui.label(RichText::new(truncate(&style.name, 22)).font(theme::medium(13.0)).color(*TEXT));
                        let tag = if style.builtin {
                            format!("Starter · {}", style.display_category())
                        } else {
                            format!("Custom · {} ref{}", paths.len(), if paths.len() == 1 { "" } else { "s" })
                        };
                        ui.label(theme::weak(tag));
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(egui::Button::new(RichText::new(icon::X).color(*TEXT2)).frame(false))
                            .on_hover_text("Clear art style")
                            .clicked()
                        {
                            clear = true;
                        }
                    });
                } else {
                    ui.label(RichText::new(icon::PALETTE).size(16.0).color(*ACCENT));
                    ui.vertical(|ui| {
                        ui.label(RichText::new("Browse art styles…").font(theme::medium(12.5)).color(*TEXT));
                        ui.label(theme::weak(format!("{count} ready to pick (starters + custom)")));
                    });
                }
            });
        })
        .response
        .interact(Sense::click())
        .on_hover_text("Open visual art style gallery");

    if clear {
        set_slot_id(studio, target, None);
        return;
    }
    if card_resp.clicked() {
        studio.pics.style_picker = Some(StylePickerModal::for_target(target));
    }

    if picked.is_some() {
        ui.add_space(4.0);
        if theme::segmented(
            ui,
            &mut cur_follow,
            &[
                (StyleFollow::Subtle, "Subtle", "loose mood"),
                (StyleFollow::Balanced, "Balanced", "style match"),
                (StyleFollow::Strong, "Strong", "tight look"),
            ],
        ) {
            set_slot_follow(studio, target, cur_follow);
        }
        // If the user already ran Improve wording before picking a style, offer a one-time clean-up to strip
        // photographic/camera/medium wording so the prompt stays portable across any art style without re-running.
        let (helper_target, has_words, has_pics) = match target {
            StyleTarget::ImageGenerate => (Some(crate::state::HelperFor::Generate), !studio.pics.form.prompt.trim().is_empty(), true),
            StyleTarget::ImageEdit => {
                (Some(crate::state::HelperFor::Edit), !studio.pics.edit.sentence.trim().is_empty(), studio.pics.edit.source.is_some())
            }
            StyleTarget::ImageCompose => (
                Some(crate::state::HelperFor::Compose),
                !studio.pics.compose.sentence.trim().is_empty(),
                !studio.pics.compose.pictures.is_empty(),
            ),
            StyleTarget::ThreeDPicture => (None, false, false),
        };
        if let Some(ht) = helper_target
            && has_words
            && has_pics
            && super::helper::helper_ready(studio)
        {
            let busy = studio.helper.as_ref().is_some_and(|h| !h.done);
            ui.add_space(4.0);
            if theme::link(ui, icon::MAGIC_WAND, "Make wording style-neutral", !busy)
                .on_hover_text(
                    "Removes photographic, camera, or medium words from your description once so you can switch freely between any art styles (with Undo)",
                )
                .clicked()
            {
                super::helper::run_improve(studio, ht);
            }
        }
    }
}

/// Floating Visual Art Style Browser modal (rendered over either Image Studio or 3D Studio).
pub(crate) fn window(ctx: &egui::Context, studio: &mut Studio) {
    let Some(mut modal) = studio.pics.style_picker.clone() else { return };
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        studio.pics.style_picker = None;
        return;
    }

    let screen = ctx.content_rect();
    // Dim backdrop; click outside to close.
    egui::Area::new(egui::Id::new("style-picker-backdrop")).fixed_pos(screen.min).order(egui::Order::Middle).show(ctx, |ui| {
        let resp = ui.allocate_response(screen.size(), Sense::click());
        ui.painter().rect_filled(screen, 0, theme::BACKDROP);
        if resp.clicked() {
            studio.pics.style_picker = None;
        }
    });
    if studio.pics.style_picker.is_none() {
        return;
    }

    let win_w = (screen.width() - 80.0).clamp(620.0, 960.0);
    let win_h = (screen.height() - 80.0).clamp(440.0, 680.0);
    let mut keep_open = true;
    let mut chosen: Option<Option<String>> = None;
    let mut open_manager = false;

    let (active_id, _) = current_slot(studio, modal.target);
    let all_styles: Vec<(ArtStyle, Vec<PathBuf>)> = studio.pics.styles.clone();
    let user_count = all_styles.iter().filter(|(s, _)| !s.builtin).count();
    let builtin_count = all_styles.iter().filter(|(s, _)| s.builtin).count();

    egui::Window::new("Choose an art style")
        .id(egui::Id::new("art-style-picker-modal"))
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .fixed_size(vec2(win_w, win_h))
        .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
        .order(egui::Order::Foreground)
        .frame(egui::Frame::new().fill(*PANEL).stroke(Stroke::new(1.0, *LINE)).corner_radius(14).inner_margin(Margin::same(16)))
        .show(ctx, |ui| {
            // Top bar: title + search + actions.
            ui.horizontal(|ui| {
                ui.label(RichText::new(icon::PALETTE).size(18.0).color(*ACCENT));
                ui.label(theme::bold("Choose an art style", 16.0));
                ui.label(theme::weak(format!("· {} available", all_styles.len())));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if theme::icon_button(ui, icon::X, false, "Close (Esc)").clicked() {
                        keep_open = false;
                    }
                    if theme::button(ui, icon::PLUS, "Create / Manage", true).clicked() {
                        open_manager = true;
                        keep_open = false;
                    }
                    if active_id.is_some() && theme::button(ui, icon::MINUS, "No style", true).clicked() {
                        chosen = Some(None);
                        keep_open = false;
                    }
                    ui.add_sized(
                        vec2(190.0, 28.0),
                        egui::TextEdit::singleline(&mut modal.search).hint_text(format!("{}  Search styles…", icon::MAGNIFYING_GLASS)),
                    );
                });
            });

            ui.add_space(10.0);

            // Category & source filter pills.
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                if theme::tag(ui, &format!("All ({})", all_styles.len()), modal.filter.is_empty()).clicked() {
                    modal.filter.clear();
                }
                if user_count > 0 && theme::tag(ui, &format!("My styles ({user_count})"), modal.filter == "__my__").clicked() {
                    modal.filter = "__my__".into();
                }
                if theme::tag(ui, &format!("Starter ({builtin_count})"), modal.filter == "__builtin__").clicked() {
                    modal.filter = "__builtin__".into();
                }
                for cat in STYLE_CATEGORIES {
                    if theme::tag(ui, cat, modal.filter == cat).clicked() {
                        modal.filter = cat.into();
                    }
                }
            });

            ui.add_space(10.0);
            ui.separator();
            ui.add_space(10.0);

            let q = modal.search.trim().to_lowercase();
            let filtered: Vec<&(ArtStyle, Vec<PathBuf>)> = all_styles
                .iter()
                .filter(|(s, _)| match modal.filter.as_str() {
                    "" => true,
                    "__my__" => !s.builtin,
                    "__builtin__" => s.builtin,
                    cat => s.display_category().eq_ignore_ascii_case(cat),
                })
                .filter(|(s, _)| {
                    q.is_empty()
                        || s.name.to_lowercase().contains(&q)
                        || s.description.to_lowercase().contains(&q)
                        || s.display_category().to_lowercase().contains(&q)
                })
                .collect();

            if filtered.is_empty() {
                let r = ui.available_rect_before_wrap();
                crate::ws::image::hint(ui, r, "No art styles match your filter.");
                return;
            }

            let avail_w = (ui.available_width() - 14.0).max(400.0);
            let gap = 12.0;
            let cols = ((avail_w + gap) / 190.0).floor().max(3.0) as usize;
            let card_w = ((avail_w - gap * (cols.saturating_sub(1) as f32)) / cols as f32).floor().max(140.0);
            let thumb_side = (card_w - 16.0).max(120.0);

            egui::ScrollArea::vertical().id_salt("style-picker-grid").auto_shrink([false, false]).show(ui, |ui| {
                for row_items in filtered.chunks(cols) {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = gap;
                        for (style, paths) in row_items {
                            let is_active = active_id.as_deref() == Some(style.id.as_str());
                            let stroke = if is_active { Stroke::new(2.0, *ACCENT) } else { Stroke::new(1.0, *LINE) };
                            let resp = egui::Frame::new()
                                .fill(*CARD)
                                .stroke(stroke)
                                .corner_radius(10)
                                .inner_margin(Margin::same(8))
                                .show(ui, |ui| {
                                    ui.vertical(|ui| {
                                        ui.set_width(thumb_side);
                                        ui.spacing_mut().item_spacing.y = 4.0;
                                        let (tr, _) = ui.allocate_exact_size(vec2(thumb_side, thumb_side), Sense::empty());
                                        if let Some(first) = paths.first()
                                            && let Some(tex) = thumb(ctx, &mut studio.textures, first, 320)
                                        {
                                            ui.put(
                                                tr,
                                                egui::Image::new(&tex).fit_to_exact_size(vec2(thumb_side, thumb_side)).corner_radius(8),
                                            );
                                        } else {
                                            ui.painter().rect_filled(tr, 8, *CARD_HI);
                                            ui.painter().text(
                                                tr.center(),
                                                Align2::CENTER_CENTER,
                                                icon::PALETTE,
                                                egui::FontId::proportional(28.0),
                                                *TEXT3,
                                            );
                                        }
                                        ui.painter().rect_stroke(tr, 8, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);

                                        if !style.builtin {
                                            let pill =
                                                if paths.len() > 1 { format!("Custom · {}", paths.len()) } else { "Custom".to_string() };
                                            let pw = (pill.chars().count() as f32 * 6.0 + 12.0).clamp(48.0, thumb_side - 12.0);
                                            let pr = Rect::from_min_size(pos2(tr.min.x + 6.0, tr.max.y - 22.0), vec2(pw, 16.0));
                                            ui.painter().rect_filled(pr, 4, theme::BACKDROP);
                                            ui.painter().text(pr.center(), Align2::CENTER_CENTER, pill, theme::medium(9.5), theme::OVER);
                                        }

                                        if is_active {
                                            let chk = Rect::from_min_size(pos2(tr.max.x - 24.0, tr.min.y + 6.0), vec2(18.0, 18.0));
                                            ui.painter().rect_filled(chk, 9, *ACCENT);
                                            ui.painter().text(
                                                chk.center(),
                                                Align2::CENTER_CENTER,
                                                icon::CHECK,
                                                egui::FontId::proportional(11.0),
                                                theme::ON_EMBER,
                                            );
                                        }

                                        ui.add_space(2.0);
                                        ui.add(
                                            egui::Label::new(RichText::new(&style.name).font(theme::semibold(13.0)).color(*TEXT))
                                                .truncate(),
                                        );
                                        ui.add(egui::Label::new(theme::weak(style.display_category())).truncate());
                                    });
                                })
                                .response
                                .interact(Sense::click())
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text(format!("{}\n\n{}", style.name, style.summary()));
                            if resp.hovered() && !is_active {
                                ui.painter().rect_stroke(resp.rect, 10, Stroke::new(1.5, *ACCENT), egui::StrokeKind::Inside);
                            }
                            if resp.clicked() {
                                chosen = Some(Some(style.id.clone()));
                                keep_open = false;
                            }
                        }
                    });
                    ui.add_space(gap);
                }
            });
        });

    if let Some(pick) = chosen {
        set_slot_id(studio, modal.target, pick);
    }
    if open_manager {
        studio.mode = Mode::Image;
        studio.pics.tool = super::PicTool::Styles;
    }
    studio.pics.style_picker = if keep_open { Some(modal) } else { None };
}
