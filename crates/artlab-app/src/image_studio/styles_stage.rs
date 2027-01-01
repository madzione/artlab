//! Center stage for Image › Styles (docs/image-studio.md#art-styles):
//! visual Art Style Library displaying both bundled starter styles (ready out of the box) and
//! user-created custom styles, with category filters, live generation progress & preview, inline
//! rename/edit, adding/regenerating/removing refs, duplicating starters, lightbox inspection, and
//! one-click selection for Image › Generate.

use std::path::PathBuf;

use artlab_core::Asset;
use artlab_core::plan::Step;
use artlab_core::styles::{ArtStyle, DEFAULT_REF_SUBJECTS, MAX_REFS, STYLE_CATEGORIES, StyleRefSource};
use bevy_egui::egui;
use egui::{Align2, Margin, Rect, RichText, Sense, Stroke, pos2, vec2};

use super::styles::{InspectRef, LibraryFilter, StyleTab, active_style_task, import_refs_into, run_add_ref};
use super::{PicTool, canvas};
use crate::state::{FilePurpose, Studio, TaskState};
use crate::theme::{self, ACCENT, CARD, CARD_HI, LINE, PANEL, TEXT, TEXT2, icon};
use crate::ui::{thumb, truncate};

const HEADER: f32 = 34.0;

pub(super) fn stage(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, rect: Rect) {
    let area = rect.shrink2(vec2(20.0, 16.0));
    let total = studio.pics.styles.len();
    let user_count = studio.pics.styles.iter().filter(|(s, _)| !s.builtin).count();
    let builtin_count = total.saturating_sub(user_count);

    // Top stage header.
    let header_r = Rect::from_min_size(area.min, vec2(area.width(), HEADER));
    ui.scope_builder(egui::UiBuilder::new().max_rect(header_r).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        ui.label(theme::bold("Art style library", 15.0));
        ui.label(theme::weak(format!("{builtin_count} starter · {user_count} custom")));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            if theme::link(ui, icon::UPLOAD_SIMPLE, "Import picture…", true).clicked() {
                studio.pics.style_form.tab = StyleTab::Import;
                crate::ui::pick_file(studio, FilePurpose::StyleRef);
            }
            ui.add_sized(
                vec2(180.0, 26.0),
                egui::TextEdit::singleline(&mut studio.pics.style_form.search)
                    .hint_text(format!("{}  Filter styles…", icon::MAGNIFYING_GLASS)),
            );
        });
    });

    let mut top = header_r.max.y + 8.0;

    // Filter pills row (All / My styles / Starter + categories).
    let filter_r = Rect::from_min_size(pos2(area.min.x, top), vec2(area.width(), 28.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(filter_r).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        let f = &mut studio.pics.style_form;
        if theme::tag(ui, &format!("All ({total})"), f.filter == LibraryFilter::All && f.category_filter.is_empty()).clicked() {
            f.filter = LibraryFilter::All;
            f.category_filter.clear();
        }
        if theme::tag(ui, &format!("My styles ({user_count})"), f.filter == LibraryFilter::Mine).clicked() {
            f.filter = LibraryFilter::Mine;
            f.category_filter.clear();
        }
        if theme::tag(ui, &format!("Starter ({builtin_count})"), f.filter == LibraryFilter::Builtin).clicked() {
            f.filter = LibraryFilter::Builtin;
            f.category_filter.clear();
        }
        ui.separator();
        for cat in STYLE_CATEGORIES {
            let on = f.category_filter == cat;
            if theme::tag(ui, cat, on).clicked() {
                if on {
                    f.category_filter.clear();
                } else {
                    f.filter = LibraryFilter::All;
                    f.category_filter = cat.into();
                }
            }
        }
    });
    top = filter_r.max.y + 8.0;

    // Active generation / import progress banner with live preview thumbnail.
    if let Some((tid, tv)) = active_style_task(studio) {
        let preview_tex = (tv.state == TaskState::Running).then(|| canvas::preview(studio, ctx, tid)).flatten();
        let banner_h = if preview_tex.is_some() { 96.0 } else { 56.0 };
        let banner = Rect::from_min_size(pos2(area.min.x, top), vec2(area.width(), banner_h));
        ui.painter().rect_filled(banner, 10, *CARD);
        ui.painter().rect_stroke(banner, 10, Stroke::new(1.0, *ACCENT), egui::StrokeKind::Inside);
        ui.scope_builder(egui::UiBuilder::new().max_rect(banner.shrink2(vec2(14.0, 10.0))), |ui| {
            ui.horizontal(|ui| {
                if let Some(tex) = &preview_tex {
                    ui.add(egui::Image::new(tex).fit_to_exact_size(vec2(74.0, 74.0)).corner_radius(8));
                    ui.add_space(6.0);
                }
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        ui.add(egui::Spinner::new().size(13.0).color(*ACCENT));
                        let phase = tv.progress.as_ref().map(|p| p.phase.as_str()).unwrap_or(tv.label.as_str());
                        let frac = tv.progress.as_ref().and_then(|p| p.fraction);
                        let pct = frac.map(|f| format!(" · {:.0}%", f * 100.0)).unwrap_or_default();
                        ui.label(RichText::new(format!("{phase}{pct}")).font(theme::semibold(12.5)).color(*TEXT));
                        if let Some(eta) = tv.progress.as_ref().and_then(|p| p.eta_secs) {
                            ui.label(theme::weak(format!("· {} left", crate::ui::about(f64::from(eta)))));
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if theme::link(ui, icon::X, "Cancel", true).clicked() {
                                studio.runner.cancel(tid);
                            }
                        });
                    });
                    ui.add_space(4.0);
                    let frac = tv.progress.as_ref().and_then(|p| p.fraction).unwrap_or(0.05).clamp(0.0, 1.0);
                    ui.add(egui::ProgressBar::new(frac).desired_height(5.0));
                });
            });
        });
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
        top = banner.max.y + 10.0;
    }

    let body = Rect::from_min_max(pos2(area.min.x, top), area.max);
    ui.painter().rect_filled(body, 12, *PANEL);
    ui.painter().rect_stroke(body, 12, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);

    // If inspecting a single reference image, show the full-stage inspection view.
    if let Some(insp) = studio.pics.style_form.inspect.clone() {
        inspect_view(ui, studio, ctx, body, insp);
        return;
    }

    let query = studio.pics.style_form.search.trim().to_lowercase();
    let filter = studio.pics.style_form.filter;
    let cat_filter = studio.pics.style_form.category_filter.clone();
    let styles: Vec<(ArtStyle, Vec<PathBuf>)> = studio
        .pics
        .styles
        .iter()
        .filter(|(s, _)| match filter {
            LibraryFilter::All => true,
            LibraryFilter::Mine => !s.builtin,
            LibraryFilter::Builtin => s.builtin,
        })
        .filter(|(s, _)| cat_filter.is_empty() || s.display_category().eq_ignore_ascii_case(&cat_filter))
        .filter(|(s, _)| {
            query.is_empty()
                || s.name.to_lowercase().contains(&query)
                || s.description.to_lowercase().contains(&query)
                || s.notes.to_lowercase().contains(&query)
                || s.display_category().to_lowercase().contains(&query)
        })
        .cloned()
        .collect();

    if styles.is_empty() {
        let msg = if filter == LibraryFilter::Mine && user_count == 0 {
            "No custom art styles yet.\nGenerate a new style on the left, import reference pictures, or click Customize on any starter style."
        } else {
            "No art styles match your filter."
        };
        crate::ws::image::hint(ui, body, msg);
        return;
    }

    let inner = body.shrink2(vec2(14.0, 12.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(inner), |ui| {
        egui::ScrollArea::vertical().id_salt("image-styles-library").auto_shrink([false, false]).show(ui, |ui| {
            for (style, paths) in &styles {
                style_card(ui, studio, ctx, style, paths);
                ui.add_space(10.0);
            }
        });
    });
}

fn style_card(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, style: &ArtStyle, paths: &[PathBuf]) {
    let selected = studio.pics.form.style_id.as_deref() == Some(style.id.as_str());
    let stroke = if selected { Stroke::new(1.5, *ACCENT) } else { Stroke::new(1.0, *LINE) };
    egui::Frame::new().fill(*CARD).stroke(stroke).corner_radius(10).inner_margin(Margin::same(12)).show(ui, |ui| {
        ui.set_width(ui.available_width());

        // Title row + primary actions.
        ui.horizontal(|ui| {
            let is_renaming = !style.builtin && studio.pics.style_form.renaming.as_ref().is_some_and(|(id, _)| id == &style.id);
            if is_renaming {
                let mut commit = false;
                let mut cancel = false;
                if let Some((_, buf)) = &mut studio.pics.style_form.renaming {
                    let r = ui.add_sized(vec2(220.0, 26.0), egui::TextEdit::singleline(buf));
                    if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        commit = true;
                    }
                    if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        cancel = true;
                    }
                }
                if theme::button(ui, icon::CHECK, "Save", true).clicked() {
                    commit = true;
                }
                if theme::link(ui, icon::X, "Cancel", true).clicked() {
                    cancel = true;
                }
                if commit && let Some((id, new_name)) = studio.pics.style_form.renaming.take() {
                    match studio.runner.rename_style(&id, &new_name) {
                        Ok(_) => studio.refresh_assets(),
                        Err(e) => studio.toast(format!("{e:#}"), true),
                    }
                } else if cancel {
                    studio.pics.style_form.renaming = None;
                }
            } else {
                ui.label(RichText::new(&style.name).font(theme::semibold(14.5)).color(*TEXT));
                let badge = if style.builtin {
                    format!("· Starter · {}", style.display_category())
                } else {
                    let count = paths.len();
                    format!("· {} · {count} ref{}", style.display_category(), if count == 1 { "" } else { "s" })
                };
                ui.label(theme::weak(badge));
                if style.hidden {
                    ui.label(RichText::new(format!("{} hidden", icon::EYE_SLASH)).size(11.5).color(*theme::WARN));
                }
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if style.builtin {
                    if theme::button(ui, icon::COPY, "Customize", true)
                        .on_hover_text("Duplicate into My styles so you can edit its description or add/regenerate reference images")
                        .clicked()
                    {
                        match studio.runner.duplicate_style(&style.id, None, studio.show_hidden) {
                            Ok(copy) => {
                                studio.refresh_assets();
                                studio.toast(format!("Created customizable copy “{}”.", copy.name), false);
                            }
                            Err(e) => studio.toast(format!("{e:#}"), true),
                        }
                    }
                } else {
                    if theme::icon_button(ui, icon::TRASH, false, "Move art style to trash").clicked() {
                        match studio.runner.delete_style(&style.id) {
                            Ok(()) => {
                                if studio.pics.form.style_id.as_deref() == Some(style.id.as_str()) {
                                    studio.pics.form.style_id = None;
                                }
                                studio.refresh_assets();
                                studio.toast(format!("Moved art style “{}” to trash.", style.name), false);
                            }
                            Err(e) => studio.toast(format!("{e:#}"), true),
                        }
                    }
                    let is_editing = studio.pics.style_form.editing.as_ref().is_some_and(|(id, _, _, _)| id == &style.id);
                    if theme::icon_button(ui, icon::SLIDERS_HORIZONTAL, is_editing, "Edit style description, leave out and notes").clicked()
                    {
                        if is_editing {
                            studio.pics.style_form.editing = None;
                        } else {
                            studio.pics.style_form.editing =
                                Some((style.id.clone(), style.description.clone(), style.negative.clone(), style.notes.clone()));
                        }
                    }
                    if theme::icon_button(ui, icon::PENCIL_SIMPLE, false, "Rename art style").clicked() {
                        studio.pics.style_form.renaming = Some((style.id.clone(), style.name.clone()));
                    }
                }
                let btn_label = if selected { "Selected · Generate" } else { "Use in Generate" };
                if theme::accent_button(ui, icon::SPARKLE, btn_label, true)
                    .on_hover_text("Pick this art style in Image › Generate")
                    .clicked()
                {
                    studio.pics.form.style_id = Some(style.id.clone());
                    studio.pics.tool = PicTool::Generate;
                }
            });
        });

        // Style description / leave-out / notes.
        ui.add_space(4.0);
        if !style.description.trim().is_empty() {
            ui.label(RichText::new(style.description.trim()).size(12.5).color(*TEXT2));
        }
        if !style.negative.trim().is_empty() {
            ui.label(theme::weak(format!("Leave out: {}", style.negative.trim())));
        }
        if !style.notes.trim().is_empty() {
            ui.label(theme::weak(format!("Notes: {}", style.notes.trim())));
        }

        // Inline editor when toggled open (user styles only).
        let is_editing = !style.builtin && studio.pics.style_form.editing.as_ref().is_some_and(|(id, _, _, _)| id == &style.id);
        if is_editing {
            ui.add_space(8.0);
            ui.separator();
            ui.add_space(6.0);
            let mut save = false;
            let mut cancel = false;
            if let Some((_, desc, neg, notes)) = &mut studio.pics.style_form.editing {
                ui.label(theme::weak("Style description"));
                theme::text_box(ui, desc, "Visual style traits…", 3);
                ui.add_space(4.0);
                ui.label(theme::weak("Leave out (negative prompt)"));
                theme::text_box(ui, neg, "e.g. photorealistic, 3D render", 1);
                ui.add_space(4.0);
                ui.label(theme::weak("Notes"));
                theme::text_box(ui, notes, "Optional notes", 1);
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if theme::accent_button(ui, icon::CHECK, "Save changes", true).clicked() {
                        save = true;
                    }
                    if theme::link(ui, icon::X, "Cancel", true).clicked() {
                        cancel = true;
                    }
                });
            }
            if save && let Some((id, desc, neg, notes)) = studio.pics.style_form.editing.take() {
                match studio.runner.update_style_details(&id, desc, neg, notes) {
                    Ok(_) => {
                        studio.refresh_assets();
                        studio.toast("Style details updated.", false);
                    }
                    Err(e) => studio.toast(format!("{e:#}"), true),
                }
            } else if cancel {
                studio.pics.style_form.editing = None;
            }
        }

        // Reference images strip.
        ui.add_space(10.0);
        let tile_sz = 128.0;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(8.0, 8.0);
            for (i, (ref_meta, path)) in style.refs.iter().zip(paths.iter()).enumerate() {
                let (r, resp) = ui.allocate_exact_size(vec2(tile_sz, tile_sz), Sense::click());
                if let Some(tex) = thumb(ctx, &mut studio.textures, path, 256) {
                    ui.put(r, egui::Image::new(&tex).fit_to_exact_size(vec2(tile_sz, tile_sz)).corner_radius(8));
                } else {
                    ui.painter().rect_filled(r, 8, *CARD_HI);
                }
                let border = if resp.hovered() { Stroke::new(1.5, *ACCENT) } else { Stroke::new(1.0, *LINE) };
                ui.painter().rect_stroke(r, 8, border, egui::StrokeKind::Inside);

                let badge = if style.builtin {
                    "Starter"
                } else if ref_meta.is_generated() {
                    "Generated"
                } else {
                    "Imported"
                };
                let badge_r = Rect::from_min_size(pos2(r.min.x + 5.0, r.max.y - 20.0), vec2(62.0, 15.0));
                ui.painter().rect_filled(badge_r, 4, theme::BACKDROP);
                ui.painter().text(badge_r.center(), Align2::CENTER_CENTER, badge, theme::medium(9.5), theme::OVER);

                let hover_info = match &ref_meta.source {
                    StyleRefSource::Generated { seed, .. } if style.builtin => {
                        format!("{}\nBuilt-in starter · seed {seed}\nClick to inspect full size", ref_meta.subject)
                    }
                    StyleRefSource::Generated { seed, .. } => {
                        format!("{}\nGenerated · seed {seed}\nClick to inspect, regenerate or remove", ref_meta.subject)
                    }
                    StyleRefSource::Imported { original_file, .. } => {
                        let src = original_file.as_deref().unwrap_or("Imported");
                        format!("{}\nImported ({src})\nClick to inspect or remove", ref_meta.subject)
                    }
                };
                if resp.on_hover_text(hover_info).clicked() {
                    studio.pics.style_form.inspect = Some(InspectRef { style_id: style.id.clone(), ref_index: i });
                }
            }

            // "+ Add ref" slot for editable user styles under MAX_REFS.
            if !style.builtin && paths.len() < MAX_REFS {
                let (r, resp) = ui.allocate_exact_size(vec2(tile_sz, tile_sz), Sense::click());
                let fill = if resp.hovered() { *CARD_HI } else { theme::faded(*PANEL, 0.7) };
                ui.painter().rect_filled(r, 8, fill);
                ui.painter().rect_stroke(r, 8, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
                ui.painter().text(
                    r.center() - vec2(0.0, 10.0),
                    Align2::CENTER_CENTER,
                    icon::PLUS,
                    egui::FontId::proportional(20.0),
                    *TEXT2,
                );
                ui.painter().text(r.center() + vec2(0.0, 12.0), Align2::CENTER_CENTER, "Add ref", theme::medium(11.5), *TEXT2);
                let resp = resp.on_hover_text("Generate or import another reference image for this style");
                add_ref_popup(&resp, studio, ctx, style);
            }
        });
    });
}

fn add_ref_popup(anchor: &egui::Response, studio: &mut Studio, ctx: &egui::Context, style: &ArtStyle) {
    let qwen_ok = crate::ui::qwen_ready(studio);
    let has_desc = !style.description.trim().is_empty();
    let lib = studio.runner.library();
    let pics: Vec<(Asset, PathBuf)> = studio
        .assets
        .iter()
        .filter_map(|o| o.current(Step::Picture).map(|r| (o.clone(), lib.abs(o, r))))
        .filter(|(_, p)| p.is_file())
        .take(30)
        .collect();
    egui::Popup::menu(anchor).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(240.0);
        ui.label(RichText::new("Generate new reference").font(theme::semibold(12.0)).color(*TEXT));
        let default_subj = DEFAULT_REF_SUBJECTS
            .iter()
            .find(|c| !style.refs.iter().any(|r| r.subject.eq_ignore_ascii_case(c)))
            .copied()
            .unwrap_or(DEFAULT_REF_SUBJECTS[0]);
        theme::text_box(ui, &mut studio.pics.style_form.add_ref_subject, default_subj, 2);
        ui.add_space(4.0);
        let gen_btn = theme::accent_button(ui, icon::SPARKLE, "Generate ref", qwen_ok && has_desc).on_hover_text(if !has_desc {
            "Add a style description first (Edit button)"
        } else if !qwen_ok {
            "Set up Qwen-Image 2.1 in Setup first"
        } else {
            "Draw a new showcase reference image in this style"
        });
        if gen_btn.clicked() {
            let subj = std::mem::take(&mut studio.pics.style_form.add_ref_subject);
            run_add_ref(studio, &style.id, subj, None);
            ui.close();
        }
        ui.separator();
        if ui.button(format!("{}  Import from file…", icon::UPLOAD_SIMPLE)).clicked() {
            crate::ui::pick_file(studio, FilePurpose::AddStyleRef(style.id.clone()));
            ui.close();
        }
        if !pics.is_empty() {
            ui.menu_button(format!("{}  Import from Library", icon::IMAGE), |ui| {
                ui.set_min_width(220.0);
                egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
                    for (o, p) in &pics {
                        let row = ui.horizontal(|ui| {
                            if let Some(t) = thumb(ctx, &mut studio.textures, p, 96) {
                                ui.add(egui::Image::new(&t).fit_to_exact_size(vec2(24.0, 24.0)).corner_radius(4));
                            }
                            ui.selectable_label(false, truncate(&o.name, 24))
                        });
                        if row.inner.clicked() {
                            import_refs_into(studio, style.id.clone(), vec![(p.clone(), Some(o.id.clone()), o.name.clone())]);
                            ui.close();
                        }
                    }
                });
            });
        }
    });
}

fn inspect_view(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, body: Rect, insp: InspectRef) {
    let found = studio
        .pics
        .styles
        .iter()
        .find(|(s, _)| s.id == insp.style_id)
        .and_then(|(s, paths)| Some((s.clone(), s.refs.get(insp.ref_index)?.clone(), paths.get(insp.ref_index)?.clone())));
    let Some((style, ref_meta, path)) = found else {
        studio.pics.style_form.inspect = None;
        return;
    };

    let inner = body.shrink2(vec2(16.0, 12.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(inner), |ui| {
        ui.horizontal(|ui| {
            if theme::button(ui, icon::ARROW_LEFT, "Back to library", true).clicked() {
                studio.pics.style_form.inspect = None;
            }
            ui.add_space(6.0);
            ui.label(
                RichText::new(format!("{} · Ref {} of {}", style.name, insp.ref_index + 1, style.refs.len()))
                    .font(theme::semibold(14.0))
                    .color(*TEXT),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if !style.builtin {
                    if theme::button(ui, icon::TRASH, "Remove ref", true).clicked() {
                        match studio.runner.remove_style_ref(&style.id, insp.ref_index) {
                            Ok(_) => {
                                studio.pics.style_form.inspect = None;
                                studio.refresh_assets();
                                studio.toast("Reference image moved to trash.", false);
                            }
                            Err(e) => studio.toast(format!("{e:#}"), true),
                        }
                    }
                    let can_regen = crate::ui::qwen_ready(studio) && !style.description.trim().is_empty();
                    if theme::button(ui, icon::ARROWS_CLOCKWISE, "Regenerate", can_regen)
                        .on_hover_text("Draw this reference image again with a fresh seed")
                        .clicked()
                    {
                        run_add_ref(studio, &style.id, ref_meta.subject.clone(), Some(insp.ref_index));
                        studio.pics.style_form.inspect = None;
                    }
                }
                if theme::icon_button(ui, icon::ARROW_SQUARE_OUT, false, "Open image file").clicked() {
                    crate::ui::open_path(&path);
                }
            });
        });

        ui.add_space(8.0);
        let avail = ui.available_rect_before_wrap();
        let img_area = Rect::from_min_max(avail.min, pos2(avail.max.x, (avail.max.y - 44.0).max(avail.min.y + 80.0)));
        if let Some(tex) = thumb(ctx, &mut studio.textures, &path, 1536) {
            let sz = tex.size_vec2();
            let scale = (img_area.width() / sz.x).min(img_area.height() / sz.y).min(1.0);
            let draw_r = Rect::from_center_size(img_area.center(), sz * scale);
            ui.put(draw_r, egui::Image::new(&tex).fit_to_exact_size(draw_r.size()).corner_radius(8));
            ui.painter().rect_stroke(draw_r, 8, Stroke::new(1.0, *LINE), egui::StrokeKind::Inside);
        } else {
            crate::ws::image::hint(ui, img_area, "This reference picture can't be read.");
        }

        let footer_r = Rect::from_min_max(pos2(avail.min.x, img_area.max.y + 6.0), avail.max);
        ui.scope_builder(egui::UiBuilder::new().max_rect(footer_r), |ui| {
            let detail = match &ref_meta.source {
                StyleRefSource::Generated { seed, model_set, turbo, .. } => {
                    let mode = if *turbo { "Fast" } else { "Standard" };
                    format!("Subject: {}  ·  Generated ({mode}, {model_set}, seed {seed})", ref_meta.subject)
                }
                StyleRefSource::Imported { original_file, .. } => {
                    let src = original_file.as_deref().unwrap_or("file");
                    format!("Subject: {}  ·  Imported from {src}", ref_meta.subject)
                }
            };
            ui.label(theme::weak(detail));
        });
    });
}
