//! Merge and split UI for single-step media assets (pictures, music and videos):
//! - Quick 1-click split from any version's context menu ("Make vN its own picture/song/video")
//! - Move a version into another existing asset of the same kind ("Move vN into another …")
//! - Gallery card context menu actions ("Merge into …", "Merge with…", "Split versions…")
//! - Modal dialogs for Merge, Split (selected into one, or each into its own), and Move.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use artlab_core::merge_split::media_step;
use artlab_core::plan::Want;
use artlab_core::{Asset, AssetId};
use bevy_egui::egui;
use egui::{Align2, Margin, RichText, Sense, Stroke, vec2};

use crate::state::Studio;
use crate::theme::{self, ACCENT, CARD, CARD_HI, LINE, PANEL, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::ui::{thumb, truncate};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitMode {
    /// Selected versions become one new asset; at least one stays in the original.
    Selected,
    /// Every version becomes its own separate asset (the current version stays in the original).
    All,
}

#[derive(Debug, Clone)]
pub enum Dialog {
    /// Merge one or more assets into `target` (same `Want`: Picture, Music, or Video).
    Merge { target: AssetId, selected: BTreeSet<AssetId>, search: String },
    /// Split versions out of `source` into one new asset, or split every version into its own asset.
    Split { source: AssetId, mode: SplitMode, selected: BTreeSet<usize>, name: String },
    /// Move specific version(s) from `source` into another existing asset of the same kind.
    Move { source: AssetId, indices: Vec<usize>, target: Option<AssetId>, search: String },
}

impl Dialog {
    /// Whether this dialog references `id` (used by `hidden::in_use`).
    pub fn holds(&self, id: &str) -> bool {
        match self {
            Dialog::Merge { target, selected, .. } => target == id || selected.contains(id),
            Dialog::Split { source, .. } => source == id,
            Dialog::Move { source, target, .. } => source == id || target.as_deref() == Some(id),
        }
    }
}

pub(crate) fn noun(want: Want) -> (&'static str, &'static str) {
    match want {
        Want::Picture => ("picture", "pictures"),
        Want::Music => ("song", "songs"),
        Want::Video => ("video", "videos"),
        _ => ("asset", "assets"),
    }
}

fn asset_preview(studio: &Studio, a: &Asset) -> Option<PathBuf> {
    let step = media_step(a.want)?;
    let rel = a.current(step)?;
    let path = studio.runner.library().abs(a, rel);
    match a.want {
        Want::Picture => Some(path),
        Want::Video => crate::video_studio::poster(&path),
        _ => None,
    }
}

fn version_count(a: &Asset) -> usize {
    media_step(a.want).and_then(|s| a.step(s)).map_or(0, |r| r.versions.len())
}

fn stop_playback_if_needed(studio: &mut Studio, ids: &[&str]) {
    let lib = studio.runner.library();
    let dirs: Vec<PathBuf> = ids.iter().map(|id| lib.dir(id)).collect();
    let touches = |p: &Path| dirs.iter().any(|d| p.starts_with(d));
    if studio.music.player.state().file.as_deref().is_some_and(touches) {
        studio.music.player.stop();
    }
    if studio.video.play.frames.as_ref().is_some_and(|f| touches(&f.file)) {
        studio.video.play.stop();
    }
}

fn after_change(studio: &mut Studio, want: Want, focus: Option<&str>, removed: &[String]) {
    let gone = |id: &str| removed.iter().any(|r| r == id);
    let gone_dirs: Vec<PathBuf> = removed.iter().map(|id| studio.runner.library().dir(id)).collect();
    let in_gone = |p: &Path| gone_dirs.iter().any(|d| p.starts_with(d));
    if studio.pics.form.sketch.base.as_deref().is_some_and(in_gone) {
        studio.pics.form.sketch.base = None;
    }
    if let Some(d) = &mut studio.pics.form.draft
        && d.sketch.base.as_deref().is_some_and(in_gone)
    {
        d.sketch.base = None;
    }
    if studio.pics.edit.source.as_ref().is_some_and(|s| gone(&s.asset) || s.into.as_deref().is_some_and(gone)) {
        studio.pics.edit.source = None;
    }
    if studio.pics.inpaint.source.as_ref().is_some_and(|s| gone(&s.asset) || s.into.as_deref().is_some_and(gone)) {
        studio.pics.inpaint.source = None;
    }
    if studio.pics.extend.source.as_ref().is_some_and(|s| gone(&s.asset) || s.into.as_deref().is_some_and(gone)) {
        studio.pics.extend.source = None;
    }
    if studio.pics.extract.source.as_ref().is_some_and(|s| gone(&s.asset) || s.into.as_deref().is_some_and(gone)) {
        studio.pics.extract.source = None;
    }
    if studio.pics.finish.source.as_ref().is_some_and(|s| gone(&s.asset) || s.into.as_deref().is_some_and(gone)) {
        studio.pics.finish.source = None;
    }
    if studio.video.edit.source.as_ref().is_some_and(|(id, _)| gone(id)) {
        studio.video.edit.source = None;
    }
    if studio.music.renaming.as_ref().is_some_and(|(id, _)| gone(id)) {
        studio.music.renaming = None;
    }
    if studio.video.renaming.as_ref().is_some_and(|(id, _)| gone(id)) {
        studio.video.renaming = None;
    }
    if studio.selected.as_deref().is_some_and(gone) {
        studio.selected = focus.filter(|_| want.in_3d()).map(String::from);
    }

    studio.textures.clear();
    studio.meta.clear();
    studio.gallery.clear_caches();
    if want == Want::Music {
        studio.music.waves.clear();
    }
    studio.refresh_assets();

    if let Some(id) = focus {
        match want {
            Want::Picture => crate::image_studio::show_picture(studio, id, None),
            Want::Music => crate::music_studio::show_music(studio, id, None),
            Want::Video => crate::video_studio::show_video(studio, id, None),
            _ => {}
        }
    }
}

/// Open the Merge dialog with `target` as destination and `preselect` optionally already checked.
pub(crate) fn open_merge(studio: &mut Studio, target: AssetId, preselect: Option<AssetId>) {
    let mut selected = BTreeSet::new();
    if let Some(id) = preselect
        && id != target
    {
        selected.insert(id);
    }
    studio.merge_split = Some(Dialog::Merge { target, selected, search: String::new() });
}

/// Open the Split dialog for `source`.
pub(crate) fn open_split(studio: &mut Studio, source: AssetId) {
    studio.merge_split = Some(Dialog::Split { source, mode: SplitMode::Selected, selected: BTreeSet::new(), name: String::new() });
}

/// Open the Move dialog for `indices` of `source`.
pub(crate) fn open_move(studio: &mut Studio, source: AssetId, indices: Vec<usize>) {
    studio.merge_split = Some(Dialog::Move { source, indices, target: None, search: String::new() });
}

/// Immediately split one version `index` of `a` into its own asset and open the new asset.
pub(crate) fn split_one(studio: &mut Studio, a: &Asset, index: usize) {
    if studio.active_task(&a.id).is_some() {
        studio.toast("This asset is busy; wait for its run to finish (or cancel it).", true);
        return;
    }
    let Some(step) = media_step(a.want) else { return };
    let num = a.step(step).map_or(index + 1, |r| r.number(index));
    stop_playback_if_needed(studio, &[&a.id]);
    match studio.runner.library().split_versions(&a.id, &[index], None) {
        Ok(res) => {
            let created = &res.created[0];
            let new_id = created.id.clone();
            let new_name = created.name.clone();
            after_change(studio, a.want, Some(&new_id), &[]);
            studio.toast(format!("Split v{num} into \"{new_name}\"."), false);
        }
        Err(e) => studio.toast(format!("Couldn't split v{num}: {e:#}"), true),
    }
}

/// Version context-menu entries shared by Image, Music and Video studios.
/// Returns `true` if a menu action was clicked and handled immediately.
pub(crate) fn version_menu_items(ui: &mut egui::Ui, studio: &mut Studio, a: &Asset, index: usize, busy: bool) {
    let Some(step) = media_step(a.want) else { return };
    let total = a.step(step).map_or(0, |r| r.versions.len());
    let num = a.step(step).map_or(index + 1, |r| r.number(index));
    let (one, _) = noun(a.want);
    let has_other = studio.assets.iter().any(|o| o.id != a.id && o.want == a.want);

    if total > 1 {
        let hint = if busy {
            "Busy: wait for its run to finish (or cancel it)".to_string()
        } else {
            format!("Move v{num} out into a new {one} of its own; the other versions stay here")
        };
        if ui
            .add_enabled(!busy, egui::Button::new(format!("{}  Make v{num} its own {one}", icon::ARROWS_SPLIT)))
            .on_hover_text(hint)
            .clicked()
        {
            split_one(studio, a, index);
            ui.close();
        }
    }
    if has_other {
        let hint = if busy {
            "Busy: wait for its run to finish (or cancel it)".to_string()
        } else {
            format!("Move v{num} as a new version into another {one}")
        };
        if ui
            .add_enabled(!busy, egui::Button::new(format!("{}  Move v{num} to another {one}…", icon::ARROWS_MERGE)))
            .on_hover_text(hint)
            .clicked()
        {
            open_move(studio, a.id.clone(), vec![index]);
            ui.close();
        }
    }
}

/// Gallery card context-menu entries for merging and splitting (`Picture`, `Music`, `Video`).
pub(crate) fn card_menu_items(ui: &mut egui::Ui, studio: &mut Studio, a: &Asset, open_id: Option<&str>, busy: bool) {
    let Some(step) = media_step(a.want) else { return };
    let count = a.step(step).map_or(0, |r| r.versions.len());
    let has_other = studio.assets.iter().any(|o| o.id != a.id && o.want == a.want);
    let open_other = open_id.filter(|&id| id != a.id).and_then(|id| {
        studio
            .assets
            .iter()
            .find(|o| o.id == id && o.want == a.want)
            .map(|o| (o.id.clone(), o.name.clone(), studio.active_task(&o.id).is_some()))
    });
    if !has_other && count <= 1 {
        return;
    }
    let (one, many) = noun(a.want);
    ui.separator();
    if let Some((oid, oname, obusy)) = open_other {
        let can = !busy && !obusy;
        let hint = if !can {
            "Busy: wait for the run to finish (or cancel it)".to_string()
        } else {
            format!("Add this {one}'s versions to \"{oname}\"")
        };
        if ui
            .add_enabled(can, egui::Button::new(format!("{}  Merge into \"{}\"…", icon::ARROWS_MERGE, truncate(&oname, 18))))
            .on_hover_text(hint)
            .clicked()
        {
            open_merge(studio, oid, Some(a.id.clone()));
            ui.close();
        }
    }
    if has_other {
        let hint = if busy {
            "Busy: wait for its run to finish (or cancel it)".to_string()
        } else {
            format!("Combine other {many} into \"{}\" as versions of it", a.name)
        };
        if ui.add_enabled(!busy, egui::Button::new(format!("{}  Merge with…", icon::ARROWS_MERGE))).on_hover_text(hint).clicked() {
            open_merge(studio, a.id.clone(), None);
            ui.close();
        }
    }
    if count > 1 {
        let hint = if busy {
            "Busy: wait for its run to finish (or cancel it)".to_string()
        } else {
            format!("Take one or more versions out into {many} of their own")
        };
        if ui.add_enabled(!busy, egui::Button::new(format!("{}  Split versions…", icon::ARROWS_SPLIT))).on_hover_text(hint).clicked() {
            open_split(studio, a.id.clone());
            ui.close();
        }
    }
}

/// Render the active Merge, Split, or Move modal window (if any).
pub(crate) fn window(ctx: &egui::Context, studio: &mut Studio) {
    let Some(dialog) = studio.merge_split.clone() else { return };
    match dialog {
        Dialog::Merge { .. } => merge_modal(ctx, studio),
        Dialog::Split { .. } => split_modal(ctx, studio),
        Dialog::Move { .. } => move_modal(ctx, studio),
    }
}

fn draw_thumb(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context, want: Want, preview: Option<&Path>, rect: egui::Rect) {
    ui.painter().rect_filled(rect, 6, *PANEL);
    match preview.and_then(|p| thumb(ctx, &mut studio.textures, p, 128)) {
        Some(t) => {
            crate::ui::picture_in(ui, &t, rect, false);
        }
        None => {
            let glyph = match want {
                Want::Music => icon::MUSIC_NOTES,
                Want::Video => icon::FILM_STRIP,
                _ => icon::IMAGE,
            };
            ui.painter().text(rect.center(), Align2::CENTER_CENTER, glyph, egui::FontId::proportional(18.0), *TEXT3);
        }
    }
}

fn merge_modal(ctx: &egui::Context, studio: &mut Studio) {
    let Some(Dialog::Merge { mut target, mut selected, mut search }) = studio.merge_split.clone() else { return };
    let Some(target_asset) = studio.assets.iter().find(|a| a.id == target).cloned() else {
        studio.merge_split = None;
        return;
    };
    let want = target_asset.want;
    let (one, many) = noun(want);
    let target_versions = version_count(&target_asset);
    let target_busy = studio.active_task(&target_asset.id).is_some();

    let candidates: Vec<(Asset, Option<PathBuf>, bool)> = studio
        .assets
        .iter()
        .filter(|a| a.id != target && a.want == want)
        .map(|a| (a.clone(), asset_preview(studio, a), studio.active_task(&a.id).is_some()))
        .collect();
    // Prune any selected id that vanished or became busy.
    selected.retain(|id| candidates.iter().any(|(a, _, busy)| &a.id == id && !*busy));

    let mut close = false;
    let mut run = false;
    let mut swap_to: Option<AssetId> = None;

    egui::Modal::new("merge-assets".into()).frame(theme::panel_frame().inner_margin(Margin::same(18))).show(ctx, |ui| {
        ui.set_width(480.0);
        ui.label(theme::bold(format!("{}  Merge {many}", icon::ARROWS_MERGE), 15.5));
        ui.add_space(4.0);
        let note = if want == Want::Music {
            format!(
                "Versions of the checked {many} move into \"{}\". Their boards combine, and records that include them will point to it.",
                truncate(&target_asset.name, 34)
            )
        } else {
            format!("Versions of the checked {many} move into \"{}\". Their boards combine.", truncate(&target_asset.name, 34))
        };
        ui.add(egui::Label::new(theme::dim(note)).wrap());
        ui.add_space(8.0);

        // Target card header.
        let t_prev = asset_preview(studio, &target_asset);
        egui::Frame::new().fill(*CARD_HI).corner_radius(8).stroke(Stroke::new(1.0, *ACCENT)).inner_margin(Margin::same(8)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                let (tr, _) = ui.allocate_exact_size(vec2(44.0, 44.0), Sense::hover());
                draw_thumb(ui, studio, ctx, want, t_prev.as_deref(), tr);
                ui.vertical(|ui| {
                    ui.label(theme::weak("Keep as target"));
                    ui.label(RichText::new(truncate(&target_asset.name, 42)).font(theme::semibold(13.5)).color(*TEXT));
                    ui.label(theme::weak(format!("{target_versions} version{}", if target_versions == 1 { "" } else { "s" })));
                });
            });
        });

        ui.add_space(8.0);
        if candidates.len() > 6 {
            theme::text_box(ui, &mut search, &format!("{}  Filter {many}", icon::MAGNIFYING_GLASS), 1);
            ui.add_space(6.0);
        }

        let q = search.trim().to_lowercase();
        let filtered: Vec<&(Asset, Option<PathBuf>, bool)> = candidates
            .iter()
            .filter(|(a, _, _)| q.is_empty() || a.name.to_lowercase().contains(&q) || a.description.to_lowercase().contains(&q))
            .collect();

        if filtered.is_empty() {
            ui.label(theme::weak(if candidates.is_empty() { format!("No other {many} to merge.") } else { "Nothing matches.".into() }));
        } else {
            egui::ScrollArea::vertical().id_salt("merge-list").max_height(300.0).auto_shrink([false, false]).show(ui, |ui| {
                for (a, prev, busy) in filtered {
                    let mut checked = selected.contains(&a.id);
                    egui::Frame::new()
                        .fill(if checked { *CARD_HI } else { *CARD })
                        .corner_radius(8)
                        .stroke(Stroke::new(1.0, if checked { *ACCENT } else { *LINE }))
                        .inner_margin(Margin::same(6))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                let swap_w = if *busy { 0.0 } else { 82.0 };
                                let main_w = (ui.available_width() - swap_w).max(120.0);
                                let main = ui
                                    .allocate_ui(vec2(main_w, 42.0), |ui| {
                                        ui.horizontal_centered(|ui| {
                                            let (glyph, col) = if checked { (icon::CHECK_CIRCLE, *ACCENT) } else { (icon::CIRCLE, *TEXT3) };
                                            ui.label(RichText::new(glyph).size(18.0).color(col));
                                            let (tr, _) = ui.allocate_exact_size(vec2(40.0, 40.0), Sense::hover());
                                            draw_thumb(ui, studio, ctx, want, prev.as_deref(), tr);
                                            ui.vertical(|ui| {
                                                let n = version_count(a);
                                                ui.label(RichText::new(truncate(&a.name, 30)).font(theme::medium(13.0)).color(*TEXT));
                                                let sub = if *busy {
                                                    "Busy — wait for run to finish".to_string()
                                                } else if a.hidden {
                                                    format!("{n} version{} · hidden", if n == 1 { "" } else { "s" })
                                                } else {
                                                    format!("{n} version{}", if n == 1 { "" } else { "s" })
                                                };
                                                ui.label(theme::weak(sub));
                                            });
                                        });
                                    })
                                    .response;
                                let click = ui.interact(main.rect, ui.id().with(("merge-row", &a.id)), Sense::click());
                                let click = match prev.as_deref() {
                                    Some(p) => crate::ui::peek(click, ctx, &mut studio.textures, p, &a.name, egui::RectAlign::RIGHT_START),
                                    None => click.on_hover_text(&a.name),
                                };
                                if !*busy && click.clicked() {
                                    checked = !checked;
                                }
                                if !*busy {
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if ui
                                            .add(egui::Button::new(RichText::new("Make target").size(11.0).color(*TEXT3)).frame(false))
                                            .on_hover_text(format!("Merge into \"{}\" instead", a.name))
                                            .clicked()
                                        {
                                            swap_to = Some(a.id.clone());
                                        }
                                    });
                                }
                            });
                        });
                    if checked {
                        selected.insert(a.id.clone());
                    } else {
                        selected.remove(&a.id);
                    }
                    ui.add_space(4.0);
                }
            });
        }

        ui.add_space(8.0);
        let added_versions: usize = candidates.iter().filter(|(a, _, _)| selected.contains(&a.id)).map(|(a, _, _)| version_count(a)).sum();
        let any_src_hidden = candidates.iter().any(|(a, _, _)| selected.contains(&a.id) && a.hidden);
        if !selected.is_empty() {
            let total = target_versions + added_versions;
            ui.label(theme::dim(format!(
                "Adds {added_versions} version{} from {} {} into \"{}\" ({total} version{} total).",
                if added_versions == 1 { "" } else { "s" },
                selected.len(),
                if selected.len() == 1 { one } else { many },
                truncate(&target_asset.name, 26),
                if total == 1 { "" } else { "s" }
            )));
            if any_src_hidden && !target_asset.hidden {
                ui.label(
                    RichText::new(format!(
                        "{}  Includes a hidden {one}: \"{}\" will become hidden too.",
                        icon::WARNING,
                        truncate(&target_asset.name, 26)
                    ))
                    .size(12.0)
                    .color(*WARN),
                );
            }
        }
        ui.add_space(10.0);
        let can_merge = !target_busy && !selected.is_empty();
        ui.horizontal(|ui| {
            let label = if selected.len() <= 1 {
                format!("Merge into \"{}\"", truncate(&target_asset.name, 22))
            } else {
                format!("Merge {} {many}", selected.len() + 1)
            };
            if theme::accent_button(ui, icon::ARROWS_MERGE, &label, can_merge).clicked() {
                run = true;
            }
            if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                close = true;
            }
        });
    });

    if let Some(new_target) = swap_to {
        selected.remove(&new_target);
        selected.insert(target);
        target = new_target;
    }

    if run {
        let sources: Vec<String> = selected.iter().cloned().collect();
        let mut touched: Vec<&str> = vec![target.as_str()];
        touched.extend(sources.iter().map(String::as_str));
        stop_playback_if_needed(studio, &touched);
        match studio.runner.library().merge_assets(&target, &sources) {
            Ok(res) => {
                let name = res.target.name.clone();
                let id = res.target.id.clone();
                after_change(studio, want, Some(&id), &sources);
                let mut msg =
                    format!("Merged {} version{} into \"{name}\".", res.moved_versions, if res.moved_versions == 1 { "" } else { "s" });
                if res.updated_records > 0 {
                    msg.push_str(&format!(" Updated {} record{}.", res.updated_records, if res.updated_records == 1 { "" } else { "s" }));
                }
                studio.toast(msg, false);
            }
            Err(e) => studio.toast(format!("Couldn't merge: {e:#}"), true),
        }
        studio.merge_split = None;
    } else if close {
        studio.merge_split = None;
    } else {
        studio.merge_split = Some(Dialog::Merge { target, selected, search });
    }
}

fn split_modal(ctx: &egui::Context, studio: &mut Studio) {
    let Some(Dialog::Split { source, mut mode, mut selected, mut name }) = studio.merge_split.clone() else { return };
    let Some(a) = studio.assets.iter().find(|x| x.id == source).cloned() else {
        studio.merge_split = None;
        return;
    };
    let Some(step) = media_step(a.want) else {
        studio.merge_split = None;
        return;
    };
    let lib = studio.runner.library();
    let versions: Vec<(usize, usize, PathBuf)> = a
        .step(step)
        .map(|r| r.versions.iter().enumerate().map(|(i, rel)| (i, r.number(i), lib.abs(&a, rel))).collect())
        .unwrap_or_default();
    let total = versions.len();
    if total <= 1 {
        studio.merge_split = None;
        return;
    }
    let current = a.step(step).and_then(|r| r.current);
    let busy = studio.active_task(&a.id).is_some();
    let (one, many) = noun(a.want);
    selected.retain(|&i| i < total);

    let mut close = false;
    let mut run = false;

    egui::Modal::new("split-asset".into()).frame(theme::panel_frame().inner_margin(Margin::same(18))).show(ctx, |ui| {
        ui.set_width(480.0);
        ui.label(theme::bold(format!("{}  Split \"{}\"", icon::ARROWS_SPLIT, truncate(&a.name, 34)), 15.5));
        ui.add_space(6.0);
        theme::segmented(
            ui,
            &mut mode,
            &[
                (SplitMode::Selected, "Selected into one", "Move chosen versions into one new asset"),
                (SplitMode::All, "Each into its own", "Make every version its own separate asset"),
            ],
        );
        ui.add_space(8.0);

        if mode == SplitMode::Selected {
            ui.label(theme::dim(format!(
                "Pick which versions to move into a new {one}. At least one version stays in \"{}\".",
                truncate(&a.name, 26)
            )));
        } else {
            let keep_idx = current.unwrap_or(0);
            let keep_num = versions.get(keep_idx).map_or(1, |v| v.1);
            ui.add(
                egui::Label::new(theme::dim(format!(
                    "Keeps v{keep_num} in \"{}\" and makes {} new {many} for the remaining versions.",
                    truncate(&a.name, 26),
                    total - 1
                )))
                .wrap(),
            );
        }
        ui.add_space(6.0);

        egui::ScrollArea::vertical().id_salt("split-list").max_height(280.0).auto_shrink([false, false]).show(ui, |ui| {
            for (idx, num, path) in versions.iter().rev() {
                let mut checked = selected.contains(idx);
                let highlighted = mode == SplitMode::Selected && checked;
                let resp = egui::Frame::new()
                    .fill(if highlighted { *CARD_HI } else { *CARD })
                    .corner_radius(8)
                    .stroke(Stroke::new(1.0, if highlighted { *ACCENT } else { *LINE }))
                    .inner_margin(Margin::same(6))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            if mode == SplitMode::Selected {
                                let (glyph, col) = if checked { (icon::CHECK_CIRCLE, *ACCENT) } else { (icon::CIRCLE, *TEXT3) };
                                ui.label(RichText::new(glyph).size(18.0).color(col));
                            }
                            let preview = match a.want {
                                Want::Picture => Some(path.clone()),
                                Want::Video => crate::video_studio::poster(path),
                                _ => None,
                            };
                            if a.want == Want::Music {
                                let (wr, _) = ui.allocate_exact_size(vec2(72.0, 34.0), Sense::hover());
                                ui.painter().rect_filled(wr, 5, *PANEL);
                                if let Some(w) = studio.music.waves.ready(path, ctx) {
                                    crate::music_studio::wave::draw(ui.painter(), wr.shrink(3.0), &w.peaks, None, *TEXT2, *TEXT2);
                                }
                            } else {
                                let size = if a.want == Want::Video { vec2(60.0, 38.0) } else { vec2(44.0, 44.0) };
                                let (tr, _) = ui.allocate_exact_size(size, Sense::hover());
                                draw_thumb(ui, studio, ctx, a.want, preview.as_deref(), tr);
                            }
                            ui.vertical(|ui| {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new(format!("v{num}")).font(theme::semibold(13.0)).color(*TEXT));
                                    if current == Some(*idx) {
                                        ui.label(RichText::new(icon::STAR).size(11.0).color(*ACCENT)).on_hover_text("In use");
                                    }
                                    if mode == SplitMode::All && current.unwrap_or(0) == *idx {
                                        ui.label(theme::weak("stays here"));
                                    }
                                });
                                if let Some(rec) = studio.meta.record(path) {
                                    let text = match a.want {
                                        Want::Picture => crate::image_studio::summary(&rec.settings),
                                        Want::Music => crate::music_studio::summary(&rec.settings),
                                        Want::Video => crate::video_studio::summary(&rec.settings),
                                        _ => String::new(),
                                    };
                                    if !text.is_empty() {
                                        ui.add(egui::Label::new(theme::weak(truncate(&text, 56))).truncate());
                                    }
                                }
                            });
                        });
                    })
                    .response;
                let preview = match a.want {
                    Want::Picture => Some(path.clone()),
                    Want::Video => crate::video_studio::poster(path),
                    _ => None,
                };
                let sense = if mode == SplitMode::Selected { Sense::click() } else { Sense::hover() };
                let click = ui.interact(resp.rect, ui.id().with(("split-row", idx)), sense);
                if let Some(p) = preview.as_deref() {
                    crate::ui::peek(click.clone(), ctx, &mut studio.textures, p, &format!("v{num}"), egui::RectAlign::RIGHT_START);
                }
                if mode == SplitMode::Selected {
                    if click.clicked() {
                        checked = !checked;
                    }
                    if checked {
                        selected.insert(*idx);
                    } else {
                        selected.remove(idx);
                    }
                }
                ui.add_space(4.0);
            }
        });

        if mode == SplitMode::Selected {
            ui.add_space(6.0);
            let default_hint = if selected.len() == 1 {
                let idx = *selected.iter().next().unwrap();
                let num = versions.iter().find(|(i, _, _)| *i == idx).map_or(idx + 1, |v| v.1);
                format!("{} v{num}", a.name)
            } else {
                format!("{} (split)", a.name)
            };
            ui.label(theme::weak(format!("Name of the new {one} (optional)")));
            theme::text_box(ui, &mut name, &default_hint, 1);
            if selected.len() >= total {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "{}  Leave at least one version in \"{}\", or switch to \"Each into its own\".",
                        icon::WARNING,
                        truncate(&a.name, 22)
                    ))
                    .size(12.0)
                    .color(*WARN),
                );
            }
        }

        ui.add_space(10.0);
        let can_run = !busy && (mode == SplitMode::All || (!selected.is_empty() && selected.len() < total));
        let label = match mode {
            SplitMode::Selected => format!("Split into new {one}"),
            SplitMode::All => format!("Split into {total} {many}"),
        };
        ui.horizontal(|ui| {
            if theme::accent_button(ui, icon::ARROWS_SPLIT, &label, can_run).clicked() {
                run = true;
            }
            if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                close = true;
            }
        });
    });

    if run {
        stop_playback_if_needed(studio, &[&a.id]);
        let lib = studio.runner.library();
        let res = match mode {
            SplitMode::Selected => {
                let idxs: Vec<usize> = selected.iter().copied().collect();
                let custom = name.trim();
                lib.split_versions(&a.id, &idxs, (!custom.is_empty()).then_some(custom))
            }
            SplitMode::All => lib.split_all_versions(&a.id),
        };
        match res {
            Ok(res) => {
                let focus = if mode == SplitMode::Selected { res.created.first().map(|c| c.id.clone()) } else { Some(a.id.clone()) };
                let msg = if res.created.len() == 1 {
                    format!(
                        "Split {} version{} into \"{}\".",
                        res.moved_versions,
                        if res.moved_versions == 1 { "" } else { "s" },
                        res.created[0].name
                    )
                } else {
                    format!("Split \"{}\" into {} separate {many}.", a.name, res.created.len() + 1)
                };
                after_change(studio, a.want, focus.as_deref(), &[]);
                studio.toast(msg, false);
            }
            Err(e) => studio.toast(format!("Couldn't split: {e:#}"), true),
        }
        studio.merge_split = None;
    } else if close {
        studio.merge_split = None;
    } else {
        studio.merge_split = Some(Dialog::Split { source, mode, selected, name });
    }
}

fn move_modal(ctx: &egui::Context, studio: &mut Studio) {
    let Some(Dialog::Move { source, indices, mut target, mut search }) = studio.merge_split.clone() else { return };
    let Some(src) = studio.assets.iter().find(|a| a.id == source).cloned() else {
        studio.merge_split = None;
        return;
    };
    let Some(step) = media_step(src.want) else {
        studio.merge_split = None;
        return;
    };
    let want = src.want;
    let (one, many) = noun(want);
    let src_total = version_count(&src);
    let src_busy = studio.active_task(&src.id).is_some();
    let ver_label = if indices.len() == 1 {
        let i = indices[0];
        let n = src.step(step).map_or(i + 1, |r| r.number(i));
        format!("v{n}")
    } else {
        format!("{} versions", indices.len())
    };

    let candidates: Vec<(Asset, Option<PathBuf>, bool)> = studio
        .assets
        .iter()
        .filter(|a| a.id != source && a.want == want)
        .map(|a| (a.clone(), asset_preview(studio, a), studio.active_task(&a.id).is_some()))
        .collect();
    if let Some(tid) = &target
        && !candidates.iter().any(|(a, _, busy)| &a.id == tid && !*busy)
    {
        target = None;
    }

    let mut close = false;
    let mut run = false;

    egui::Modal::new("move-version".into()).frame(theme::panel_frame().inner_margin(Margin::same(18))).show(ctx, |ui| {
        ui.set_width(460.0);
        ui.label(theme::bold(format!("{}  Move {ver_label} of \"{}\"", icon::ARROWS_MERGE, truncate(&src.name, 28)), 15.5));
        ui.add_space(4.0);
        ui.label(theme::dim(format!("Pick the {one} to add {ver_label} to as a new version.")));
        ui.add_space(8.0);

        if candidates.len() > 6 {
            theme::text_box(ui, &mut search, &format!("{}  Filter {many}", icon::MAGNIFYING_GLASS), 1);
            ui.add_space(6.0);
        }

        let q = search.trim().to_lowercase();
        let filtered: Vec<&(Asset, Option<PathBuf>, bool)> = candidates
            .iter()
            .filter(|(a, _, _)| q.is_empty() || a.name.to_lowercase().contains(&q) || a.description.to_lowercase().contains(&q))
            .collect();

        if filtered.is_empty() {
            ui.label(theme::weak(if candidates.is_empty() { format!("No other {many} available.") } else { "Nothing matches.".into() }));
        } else {
            egui::ScrollArea::vertical().id_salt("move-list").max_height(300.0).auto_shrink([false, false]).show(ui, |ui| {
                for (a, prev, busy) in filtered {
                    let chosen = target.as_deref() == Some(a.id.as_str());
                    let resp = egui::Frame::new()
                        .fill(if chosen { *CARD_HI } else { *CARD })
                        .corner_radius(8)
                        .stroke(Stroke::new(1.0, if chosen { *ACCENT } else { *LINE }))
                        .inner_margin(Margin::same(6))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                let (tr, _) = ui.allocate_exact_size(vec2(40.0, 40.0), Sense::hover());
                                draw_thumb(ui, studio, ctx, want, prev.as_deref(), tr);
                                ui.vertical(|ui| {
                                    let n = version_count(a);
                                    ui.label(RichText::new(truncate(&a.name, 36)).font(theme::medium(13.0)).color(*TEXT));
                                    let sub = if *busy {
                                        "Busy — wait for run to finish".to_string()
                                    } else {
                                        format!("{n} version{}", if n == 1 { "" } else { "s" })
                                    };
                                    ui.label(theme::weak(sub));
                                });
                            });
                        })
                        .response;
                    let click = ui.interact(resp.rect, ui.id().with(("move-row", &a.id)), Sense::click());
                    let click = match prev.as_deref() {
                        Some(p) => crate::ui::peek(click, ctx, &mut studio.textures, p, &a.name, egui::RectAlign::RIGHT_START),
                        None => click.on_hover_text(&a.name),
                    };
                    if !*busy && click.clicked() {
                        target = Some(a.id.clone());
                    }
                    if !*busy && click.double_clicked() {
                        target = Some(a.id.clone());
                        run = true;
                    }
                    ui.add_space(4.0);
                }
            });
        }

        if let Some(tid) = &target
            && let Some((dst, _, _)) = candidates.iter().find(|(a, _, _)| &a.id == tid)
        {
            ui.add_space(6.0);
            if indices.len() >= src_total {
                ui.add(
                    egui::Label::new(theme::dim(format!(
                        "This is the only version of \"{}\", so it will be merged into \"{}\".",
                        truncate(&src.name, 22),
                        truncate(&dst.name, 22)
                    )))
                    .wrap(),
                );
            } else {
                ui.add(
                    egui::Label::new(theme::dim(format!(
                        "Moves {ver_label} into \"{}\". The remaining versions stay in \"{}\".",
                        truncate(&dst.name, 22),
                        truncate(&src.name, 22)
                    )))
                    .wrap(),
                );
            }
            if src.hidden && !dst.hidden {
                ui.label(
                    RichText::new(format!(
                        "{}  \"{}\" is hidden: \"{}\" will become hidden too.",
                        icon::WARNING,
                        truncate(&src.name, 20),
                        truncate(&dst.name, 20)
                    ))
                    .size(12.0)
                    .color(*WARN),
                );
            }
        }

        ui.add_space(10.0);
        let can_move = !src_busy && target.is_some();
        ui.horizontal(|ui| {
            if theme::accent_button(ui, icon::ARROWS_MERGE, &format!("Move {ver_label}"), can_move).clicked() {
                run = true;
            }
            if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                close = true;
            }
        });
    });

    if run && let Some(tid) = target {
        stop_playback_if_needed(studio, &[&source, &tid]);
        match studio.runner.library().move_versions(&source, &tid, &indices) {
            Ok(res) => {
                let removed = if res.source_removed { vec![source.clone()] } else { Vec::new() };
                let dst_id = res.target.id.clone();
                let dst_name = res.target.name.clone();
                after_change(studio, want, Some(&dst_id), &removed);
                studio.toast(format!("Moved {ver_label} into \"{dst_name}\"."), false);
            }
            Err(e) => studio.toast(format!("Couldn't move {ver_label}: {e:#}"), true),
        }
        studio.merge_split = None;
    } else if close {
        studio.merge_split = None;
    } else {
        studio.merge_split = Some(Dialog::Move { source, indices, target, search });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use artlab_core::plan::{Have, Step};
    use artlab_core::{Library, StepState};

    #[test]
    fn split_one_splits_version_and_opens_new_asset() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib"));
        let mut a = lib.create(Have::Idea, Want::Picture, "forest", "forest", 1, vec![Step::Picture]).unwrap();
        for _ in 1..=2 {
            let rel = lib.next_version_path(&a, Step::Picture, ".png");
            image::RgbImage::new(8, 8).save(lib.abs(&a, &rel)).unwrap();
            lib.set_step(&mut a, Step::Picture, StepState::Done, Some(rel), None).unwrap();
        }
        let mut s = crate::state::tests::studio_in(dir.path());
        s.refresh_assets();
        let loaded = s.assets.iter().find(|x| x.id == a.id).unwrap().clone();
        split_one(&mut s, &loaded, 1);

        assert_eq!(s.assets.len(), 2);
        let new_id = s.pics.shown.as_ref().map(|(id, _)| id.clone()).unwrap();
        assert_ne!(new_id, a.id);
        assert_eq!(lib.load(&a.id).unwrap().step(Step::Picture).unwrap().versions.len(), 1);
        assert_eq!(lib.load(&new_id).unwrap().step(Step::Picture).unwrap().versions.len(), 1);
    }

    #[test]
    fn hidden_clear_closes_open_merge_split_dialog() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib"));
        let secret = lib.clone().hiding(true).create(Have::Idea, Want::Picture, "secret", "secret", 1, vec![Step::Picture]).unwrap();
        let ctx = egui::Context::default();
        let mut viewer = crate::viewer::ViewerState::default();
        let mut s = crate::state::tests::studio_in(dir.path());
        crate::hidden::show(&mut s, &mut viewer, &ctx, true);
        open_split(&mut s, secret.id.clone());
        assert!(s.merge_split.as_ref().is_some_and(|d| d.holds(&secret.id)));

        crate::hidden::show(&mut s, &mut viewer, &ctx, false);
        assert!(s.merge_split.is_none());
    }
}
