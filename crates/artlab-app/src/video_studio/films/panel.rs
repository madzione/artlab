//! Left control panel for Video › Films: Film switcher, `Shot & generate` (with Text, Start/End frame,
//! `@references` and Continue generation modes, spoken lines, takes, and audio/join controls) and
//! `Film look & cast` (shared look, pinned `@references`, working size, and batch generation).

use artlab_core::films::{ClipKind, FilmRefKind, FrameSource, ShotGenMode, TrackKind, Transition};
use artlab_core::plan::Step;
use artlab_pipeline::video::SPOKEN;
use bevy_egui::egui;
use egui::{Align2, FontId, Id, Margin, RichText, Sense, Stroke, StrokeKind, vec2};

use super::{
    FilmPick, FilmTab, all, clock, create_new, generate_all_planned, generate_shot, keep, open, open_render, remove_clip,
    select_single_clip, show_film, vol_db,
};
use crate::state::{FilePurpose, Studio};
use crate::theme::{self, ACCENT, CARD, LINE, OK, PICKED, SIDE, TEXT, TEXT2, TEXT3, icon};
use crate::ui::{thumb, truncate};

pub(crate) fn show(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    theme::workspace_panel(
        ui,
        studio,
        icon::FILM_STRIP,
        "Films",
        "Build longer, cohesive films: share look and @cast references across shots, chain start/end frames, mix multiple video and audio tracks, and render one final video.",
        |ui, studio| body(ui, studio, ctx),
        footer,
    );
}

fn body(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    // Film picker row + New button
    let films: Vec<(String, String)> = all(studio).map(|a| (a.id.clone(), a.name.clone())).collect();
    let current_id = studio.video.films.open.clone();
    let current_name = films.iter().find(|(id, _)| Some(id) == current_id.as_ref()).map_or("No film yet", |(_, n)| n.as_str());

    let mut pick_film: Option<String> = None;
    let mut make_new = false;
    let mut delete_film = false;
    let has_open = current_id.is_some();
    ui.horizontal(|ui| {
        let extra = if has_open { 98.0 } else { 68.0 };
        let combo_w = (ui.available_width() - extra).max(110.0);
        egui::ComboBox::from_id_salt("film-selector").width(combo_w).selected_text(truncate(current_name, 24)).show_ui(ui, |ui| {
            for (id, name) in &films {
                if ui.selectable_label(Some(id) == current_id.as_ref(), name).clicked() {
                    pick_film = Some(id.clone());
                }
            }
        });
        if ui.add_sized(vec2(58.0, 26.0), egui::Button::new(format!("{} New", icon::PLUS))).clicked() {
            make_new = true;
        }
        if has_open && theme::icon_button(ui, icon::TRASH, false, "Move this film to the trash…").clicked() {
            delete_film = true;
        }
    });
    if let Some(id) = pick_film {
        show_film(studio, &id);
    }
    if make_new {
        create_new(studio, "");
    }
    if delete_film && let Some(a) = open(studio) {
        crate::ui::ask_delete(studio, &a, None);
    }

    if studio.video.films.open.is_none() {
        ui.add_space(12.0);
        theme::card().show(ui, |ui| {
            ui.label(theme::bold("Start your first film", 14.0));
            ui.label(theme::dim(
                "Chain generated shots with shared look, pinned @cast references, start/end frames, and multi-track audio.",
            ));
            ui.add_space(6.0);
            ui.add(egui::TextEdit::singleline(&mut studio.video.films.new_title).hint_text("Film title (e.g. Windward Delivery)"));
            ui.add_space(4.0);
            if theme::run_button(ui, "Create film", "", true).clicked() {
                let name = std::mem::take(&mut studio.video.films.new_title);
                create_new(studio, &name);
            }
        });
        return;
    }

    ui.add_space(4.0);
    theme::tabs(ui, &mut studio.video.films.tab, &[(FilmTab::Shot, "Shot & generate"), (FilmTab::Film, "Film look & cast")]);
    ui.add_space(4.0);

    match studio.video.films.tab {
        FilmTab::Film => film_tab(ui, studio, ctx),
        FilmTab::Shot => shot_tab(ui, studio, ctx),
    }
}

fn film_tab(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    theme::section(ui, "Film title");
    ui.add(egui::TextEdit::singleline(&mut studio.video.films.title).desired_width(ui.available_width()).hint_text("Film title"));

    theme::section(ui, "Frame shape & working size");
    ui.horizontal_wrapped(|ui| {
        for (shape, dims) in [("16:9", (16, 9)), ("9:16", (9, 16)), ("1:1", (1, 1)), ("21:9", (21, 9))] {
            let on = studio.video.films.info.shape == shape;
            if theme::shape_chip(ui, shape, Some(dims), on).clicked() {
                studio.video.films.info.shape = shape.into();
            }
        }
        ui.label(theme::weak(format!("{} fps", studio.video.films.info.fps)));
    });
    ui.add_space(2.0);
    theme::segmented(ui, &mut studio.video.films.info.short, &[(480, "480p Draft", "fast iteration"), (768, "768p Full", "final takes")]);

    theme::section(ui, "Shared look & style");
    ui.label(theme::weak("Applied to every shot in this film so lighting, palette and camera stay cohesive."));
    theme::words_box(
        ui,
        Id::new("film-shared-look"),
        &mut studio.video.films.info.look,
        "Lighting, colour palette, lens feel, animation or film stock shared across all shots…",
        4,
    );

    theme::section(ui, "Film cast & world (@references)");
    let mut unpin: Option<String> = None;
    theme::card().show(ui, |ui| {
        ui.set_width(ui.available_width());
        if studio.video.films.info.cast.is_empty() {
            ui.label(theme::weak("Pin pictures, clips or voices so shots can mention @tag for the same character, location or voice."));
        } else {
            ui.horizontal_wrapped(|ui| {
                let cast_snapshot = studio.video.films.info.cast.clone();
                for r in &cast_snapshot {
                    egui::Frame::new()
                        .fill(*SIDE)
                        .stroke(Stroke::new(1.0, *LINE))
                        .corner_radius(8)
                        .inner_margin(Margin::symmetric(6, 4))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 5.0;
                                if r.kind == FilmRefKind::Picture
                                    && let Some(t) = thumb(ctx, &mut studio.textures, &r.file, 64)
                                {
                                    let (ir, _) = ui.allocate_exact_size(vec2(18.0, 18.0), Sense::hover());
                                    crate::ui::picture_in(ui, &t, ir, false);
                                } else {
                                    let g = match r.kind {
                                        FilmRefKind::Audio => icon::MUSIC_NOTE,
                                        FilmRefKind::Video => icon::FILM_STRIP,
                                        FilmRefKind::Picture => icon::IMAGE,
                                    };
                                    ui.label(RichText::new(g).size(12.0).color(*ACCENT));
                                }
                                ui.label(RichText::new(format!("@{}", r.tag)).font(theme::semibold(11.5)).color(*ACCENT));
                                ui.label(RichText::new(truncate(&r.name, 14)).size(11.5).color(*TEXT2));
                                if ui.add(egui::Button::new(RichText::new(icon::X).size(10.0).color(*TEXT3)).frame(false)).clicked() {
                                    unpin = Some(r.id.clone());
                                }
                            });
                        });
                }
            });
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui.button(format!("{} Gallery", icon::SQUARES_FOUR)).clicked() {
                studio.video.films.picking = Some(FilmPick::CastRef);
            }
            if ui.button(format!("{} File", icon::FOLDER_OPEN)).clicked() {
                crate::ui::pick_file(studio, FilePurpose::FilmRef);
            }
        });
    });
    if let Some(rid) = unpin {
        studio.video.films.info.cast.retain(|r| r.id != rid);
    }

    let shots = studio.video.films.info.story_shot_indices();
    ui.horizontal(|ui| {
        theme::section(ui, &format!("Story sequence ({} · {})", shots.len(), clock(studio.video.films.info.duration())));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button(format!("{} Shot", icon::PLUS)).on_hover_text("Add a new shot to the timeline").clicked() {
                let id = studio.video.films.info.add_planned_shot(ShotGenMode::Text, None, "", 5.0);
                select_single_clip(&mut studio.video.films, Some(id));
                studio.video.films.tab = FilmTab::Shot;
                keep(studio);
            }
        });
    });
    let mut select_shot: Option<String> = None;
    let mut gen_shot: Option<String> = None;
    let mut del_shot: Option<String> = None;
    let selected = studio.video.films.selected_clip.clone();
    let shots = studio.video.films.info.story_shot_indices();
    for (num, idx) in shots.iter().enumerate() {
        let c = studio.video.films.info.clips[*idx].clone();
        let is_sel = selected.as_deref() == Some(c.id.as_str());
        let mut inner_acted = false;
        let resp = egui::Frame::new()
            .fill(if is_sel { *PICKED } else { *CARD })
            .stroke(Stroke::new(1.0, if is_sel { *ACCENT } else { *LINE }))
            .corner_radius(9)
            .inner_margin(Margin::symmetric(9, 6))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("{}", num + 1)).font(theme::semibold(11.5)).color(*ACCENT));
                    ui.vertical(|ui| {
                        ui.label(RichText::new(truncate(&c.name, 19)).font(theme::medium(12.5)).color(*TEXT));
                        ui.label(theme::weak(format!(
                            "{:.1} s · {} · {}",
                            c.duration,
                            c.gen_mode.short(),
                            if c.is_planned() { "Planned" } else { "Ready" }
                        )));
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if theme::icon_button(ui, icon::TRASH, false, "Remove this shot from the sequence").clicked() {
                            del_shot = Some(c.id.clone());
                            inner_acted = true;
                        }
                        if c.is_planned() && ui.small_button("Generate").clicked() {
                            gen_shot = Some(c.id.clone());
                            inner_acted = true;
                        }
                    });
                });
            })
            .response;
        if !inner_acted && ui.interact(resp.rect, ui.id().with(("seq-shot", &c.id)), Sense::click()).clicked() {
            select_shot = Some(c.id);
        }
    }
    if let Some(cid) = del_shot {
        remove_clip(studio, &cid);
    } else if let Some(cid) = gen_shot {
        generate_shot(studio, &cid);
    } else if let Some(cid) = select_shot {
        select_single_clip(&mut studio.video.films, Some(cid));
        studio.video.films.tab = FilmTab::Shot;
    }
}

fn shot_tab(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let Some(clip_id) = studio.video.films.selected_clip.clone() else {
        theme::card().show(ui, |ui| {
            ui.label(theme::dim("Select any shot or audio clip on the timeline to configure how it is generated or mixed."));
        });
        return;
    };
    let Some(clip_idx) = studio.video.films.info.clips.iter().position(|c| c.id == clip_id) else {
        return;
    };
    let track_id = studio.video.films.info.clips[clip_idx].track_id.clone();
    let track = studio.video.films.info.tracks.iter().find(|t| t.id == track_id).cloned();

    // Audio track clip inspector
    if track.as_ref().is_some_and(|t| t.kind == TrackKind::Audio) {
        let tr = track.unwrap();
        let mut del = false;
        let mut do_ungroup = false;
        let is_grouped = studio.video.films.info.clips[clip_idx].group_id.is_some();
        let c = &mut studio.video.films.info.clips[clip_idx];
        theme::card().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(theme::bold(truncate(&c.name, 22), 14.0));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if theme::icon_button(ui, icon::TRASH, false, "Remove clip from timeline").clicked() {
                        del = true;
                    }
                    ui.label(RichText::new(&tr.code).font(theme::semibold(11.0)).color(*ACCENT));
                });
            });
            ui.horizontal(|ui| {
                ui.label(theme::weak(format!("{} – {} ({:.1} s)", clock(c.start), clock(c.end()), c.duration)));
                if is_grouped {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button(format!("{} Ungroup", icon::LINK_BREAK))
                            .on_hover_text("Ungroup to slide or edit this audio line independently (for J/L-cuts)")
                            .clicked()
                        {
                            do_ungroup = true;
                        }
                    });
                }
            });
        });
        if del {
            remove_clip(studio, &clip_id);
            return;
        }
        if do_ungroup {
            studio.video.films.info.ungroup_clip(&clip_id);
            keep(studio);
            studio.toast("Ungrouped clip — audio can now slide independently", false);
        }
        let clip_snap = studio.video.films.info.clips[clip_idx].clone();
        let src_dur = super::clip_source_duration(studio, &clip_snap);
        let c = &mut studio.video.films.info.clips[clip_idx];
        theme::section(ui, "Audio controls");
        let mut vol = c.volume;
        if theme::slider_row(ui, "Clip level", &vol_db(vol), &mut vol, 0.0..=1.5).changed() {
            c.volume = vol;
        }
        let max_dur = src_dur.unwrap_or(60.0).max(c.duration).max(60.0) as f32;
        let mut dur = c.duration as f32;
        let dur_lbl = if dur >= 60.0 { clock(dur as f64) } else { format!("{dur:.1} s") };
        if theme::slider_row(ui, "Length", &dur_lbl, &mut dur, 0.5..=max_dur).changed() {
            c.duration = (dur as f64 * 10.0).round() / 10.0;
        }
        let mut fi = c.fade_in as f32;
        if theme::slider_row(ui, "Fade in", &format!("{fi:.1} s"), &mut fi, 0.0..=4.0).changed() {
            c.fade_in = (fi as f64 * 10.0).round() / 10.0;
        }
        let mut fo = c.fade_out as f32;
        if theme::slider_row(ui, "Fade out", &format!("{fo:.1} s"), &mut fo, 0.0..=4.0).changed() {
            c.fade_out = (fo as f64 * 10.0).round() / 10.0;
        }
        let pan_lbl = if c.pan.abs() < 0.05 {
            "Center".to_string()
        } else if c.pan < 0.0 {
            format!("L {:.0}%", -c.pan * 100.0)
        } else {
            format!("R {:.0}%", c.pan * 100.0)
        };
        theme::slider_row(ui, "Stereo pan", &pan_lbl, &mut c.pan, -1.0..=1.0);
        theme::toggle_row(ui, &mut c.duck, "Auto-duck under dialogue", "Dips while voices speak on A1 / V1", true);
        theme::toggle_row(ui, &mut c.looped, "Loop to fill length", "Repeats smoothly to bridge cuts", true);
        return;
    }

    // V2 Cutaway / Title inspector
    if track.as_ref().is_some_and(|t| !t.story) {
        let mut del = false;
        let c = &mut studio.video.films.info.clips[clip_idx];
        theme::card().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(theme::bold(truncate(&c.name, 22), 14.0));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if theme::icon_button(ui, icon::TRASH, false, "Remove from timeline").clicked() {
                        del = true;
                    }
                });
            });
            ui.label(theme::weak(format!(
                "{} · starts {}",
                if c.kind == ClipKind::Title { "Title overlay" } else { "Cutaway" },
                clock(c.start)
            )));
        });
        if del {
            remove_clip(studio, &clip_id);
            return;
        }
        if c.kind == ClipKind::Title {
            theme::section(ui, "Title text");
            ui.add(egui::TextEdit::singleline(&mut c.title_text).desired_width(ui.available_width()).hint_text("Main title"));
            ui.add(egui::TextEdit::singleline(&mut c.subtitle_text).desired_width(ui.available_width()).hint_text("Subtitle"));
        }
        theme::section(ui, "Timing & opacity");
        let mut dur = c.duration as f32;
        if theme::slider_row(ui, "Duration", &format!("{dur:.1} s"), &mut dur, 0.5..=20.0).changed() {
            c.duration = (dur as f64 * 10.0).round() / 10.0;
        }
        let mut op = c.opacity * 100.0;
        if theme::slider_row(ui, "Opacity", &format!("{op:.0}%"), &mut op, 10.0..=100.0).changed() {
            c.opacity = op / 100.0;
        }
        return;
    }

    // ── V1 Story Shot Generator ──
    let story = studio.video.films.info.story_shot_indices();
    let shot_pos = story.iter().position(|&i| i == clip_idx).unwrap_or(0);
    let prev_shot = shot_pos.checked_sub(1).map(|p| studio.video.films.info.clips[story[p]].clone());
    let next_shot = story.get(shot_pos + 1).map(|&i| studio.video.films.info.clips[i].clone());
    let clip_snapshot = studio.video.films.info.clips[clip_idx].clone();
    let is_planned = clip_snapshot.is_planned();

    // Shot title + status pill + delete button
    let mut del_this = false;
    ui.horizontal(|ui| {
        let badge_text = format!("Shot {}", shot_pos + 1);
        egui::Frame::new().fill(theme::EMBER).corner_radius(5).inner_margin(Margin::symmetric(6, 2)).show(ui, |ui| {
            ui.label(RichText::new(badge_text).font(theme::semibold(11.0)).color(theme::ON_EMBER));
        });
        ui.add(
            egui::TextEdit::singleline(&mut studio.video.films.info.clips[clip_idx].name)
                .desired_width((ui.available_width() - 94.0).max(90.0))
                .hint_text("Shot name"),
        );
        let (st, col) = if is_planned { ("Planned", *ACCENT) } else { ("Ready", *OK) };
        ui.label(RichText::new(st).font(theme::semibold(11.0)).color(col));
        if theme::icon_button(ui, icon::TRASH, false, "Remove this shot from the film").clicked() {
            del_this = true;
        }
    });
    if del_this {
        remove_clip(studio, &clip_id);
        return;
    }

    // Takes switcher (when backed by a video asset with versions)
    if let Some(asset_id) = &clip_snapshot.asset
        && let Some(asset) = studio.assets.iter().find(|a| &a.id == asset_id).cloned()
        && let Some(rec) = asset.step(Step::Video)
        && !rec.versions.is_empty()
    {
        theme::section(ui, &format!("Takes for Shot {}", shot_pos + 1));
        let cur_idx = clip_snapshot.version.or(rec.current);
        ui.horizontal_wrapped(|ui| {
            for i in 0..rec.versions.len() {
                let num = rec.number(i);
                let on = cur_idx == Some(i);
                let label = if on { format!("v{num} {}", icon::STAR) } else { format!("v{num}") };
                if theme::chip(ui, &label, on).clicked() {
                    let asset_id_match = studio.video.films.info.clips[clip_idx].asset.clone();
                    studio.video.films.info.clips[clip_idx].version = Some(i);
                    if let Some(a_clip) = studio.video.films.info.clip_audio_partner_mut(&clip_id)
                        && a_clip.asset == asset_id_match
                    {
                        a_clip.version = Some(i);
                    }
                    keep(studio);
                }
            }
        });
    }

    // 4-way "How to generate this shot" selector
    theme::section(ui, "How to generate this shot");
    let card_w = ((ui.available_width() - 8.0) / 2.0).floor();
    let cur_mode = studio.video.films.info.clips[clip_idx].gen_mode;
    let mut next_mode = cur_mode;
    for pair in ShotGenMode::ALL.chunks(2) {
        ui.horizontal(|ui| {
            for &m in pair {
                let enabled = m != ShotGenMode::Continue || prev_shot.is_some();
                let glyph = match m {
                    ShotGenMode::Text => icon::TEXT_T,
                    ShotGenMode::Frames => icon::FILM_SLATE,
                    ShotGenMode::References => icon::USERS_THREE,
                    ShotGenMode::Continue => icon::ARROW_LINE_RIGHT,
                };
                let r = theme::option_card(ui, vec2(card_w, 50.0), cur_mode == m, enabled, glyph, m.label(), m.sub());
                if enabled && r.clicked() {
                    next_mode = m;
                }
            }
        });
    }
    if next_mode != cur_mode {
        let c = &mut studio.video.films.info.clips[clip_idx];
        if cur_mode == ShotGenMode::Continue && matches!(c.start_frame, Some(FrameSource::PrevLast)) {
            c.start_frame = None;
        }
        c.gen_mode = next_mode;
        if next_mode == ShotGenMode::Continue {
            if prev_shot.is_some() {
                c.start_frame = Some(FrameSource::PrevLast);
            }
            c.transition = Transition::Cut;
            c.trans_dur = 0.0;
        }
    }

    // Mode-specific controls
    let mode = studio.video.films.info.clips[clip_idx].gen_mode;
    let prompt_id = Id::new(("film-shot-prompt", &clip_id));
    match mode {
        ShotGenMode::Text => {
            theme::card().show(ui, |ui| {
                let has_look = !studio.video.films.info.look.trim().is_empty();
                ui.label(theme::weak(if has_look {
                    "Generates from words + your film's Shared look. Switch to Start / End frame or @references for tight visual continuity."
                } else {
                    "Generates from words. Set a Shared look in Film look & cast so all shots share one visual style."
                }));
            });
        }
        ShotGenMode::Frames => {
            theme::section(ui, "Start & end frames");
            let slot_w = ((ui.available_width() - 8.0) / 2.0).floor();
            let prev_poster = prev_shot.as_ref().and_then(|p| super::clip_file(studio, p)).and_then(|p| super::super::poster(&p));
            let next_poster = next_shot.as_ref().and_then(|p| super::clip_file(studio, p)).and_then(|p| super::super::poster(&p));
            let sf = studio.video.films.info.clips[clip_idx].start_frame.clone();
            let ef = studio.video.films.info.clips[clip_idx].end_frame.clone();

            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                frame_slot(
                    ui,
                    studio,
                    ctx,
                    slot_w,
                    true,
                    &clip_id,
                    clip_idx,
                    sf.as_ref(),
                    prev_shot.is_some().then_some(shot_pos),
                    prev_poster.as_deref(),
                );
                frame_slot(
                    ui,
                    studio,
                    ctx,
                    slot_w,
                    false,
                    &clip_id,
                    clip_idx,
                    ef.as_ref(),
                    next_shot.is_some().then_some(shot_pos + 2),
                    next_poster.as_deref(),
                );
            });
        }
        ShotGenMode::References => {
            theme::section(ui, "References in this shot (click @tag to insert)");
            let cast = studio.video.films.info.cast.clone();
            let mut toggle_tag: Option<String> = None;
            theme::card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    let active_refs = &studio.video.films.info.clips[clip_idx].refs;
                    for r in &cast {
                        let on = active_refs.contains(&r.tag);
                        if theme::chip(ui, &format!("@{}", r.tag), on).clicked() {
                            toggle_tag = Some(r.tag.clone());
                        }
                    }
                    if prev_shot.is_some() {
                        let on = active_refs.iter().any(|t| t == "prev_shot");
                        if theme::chip(ui, "@prev_shot", on)
                            .on_hover_text("Pass the previous shot's clip as a motion & character reference")
                            .clicked()
                        {
                            toggle_tag = Some("prev_shot".into());
                        }
                    }
                });
                if cast.is_empty() && prev_shot.is_none() {
                    ui.label(theme::weak("Pin characters, locations or voices in Film look & cast first."));
                }
                if ui.small_button(format!("{} Pin another @ref…", icon::PLUS)).clicked() {
                    studio.video.films.picking = Some(FilmPick::CastRef);
                }
            });
            if let Some(tag) = toggle_tag {
                let c = &mut studio.video.films.info.clips[clip_idx];
                if !c.refs.contains(&tag) {
                    c.refs.push(tag.clone());
                    theme::put_in(ui.ctx(), prompt_id, &mut c.prompt, &format!("@{tag}"));
                } else {
                    c.refs.retain(|t| t != &tag);
                }
            }
        }
        ShotGenMode::Continue => {
            egui::Frame::new()
                .fill(theme::faded(*OK, 0.12))
                .stroke(Stroke::new(1.0, theme::faded(*OK, 0.45)))
                .corner_radius(9)
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let pname = prev_shot.as_ref().map_or("previous shot", |p| p.name.as_str());
                    ui.label(
                        RichText::new(format!("Continues from Shot {shot_pos} ({})", truncate(pname, 20)))
                            .font(theme::semibold(12.0))
                            .color(*OK),
                    );
                    ui.label(theme::weak(
                        "Automatically pulls the previous shot's final frame as the start and keeps camera, light and place continuous.",
                    ));
                });
        }
    }

    // Prompt box
    theme::section(ui, if mode == ShotGenMode::Continue { "What happens next" } else { "What happens" });
    let hint = if mode == ShotGenMode::Continue {
        "Describe how the same shot continues without cutting…"
    } else {
        "Describe the action, camera movement and emotion…"
    };
    theme::words_box(ui, prompt_id, &mut studio.video.films.info.clips[clip_idx].prompt, hint, 3);

    // Spoken line & shot sound
    ui.horizontal(|ui| {
        theme::section(ui, "Spoken line & shot sound");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.checkbox(&mut studio.video.films.info.clips[clip_idx].silent, "Silent");
        });
    });
    if studio.video.films.info.clips[clip_idx].silent {
        ui.label(theme::weak("Generated silent — score this shot on tracks A1–A3."));
    } else {
        theme::card().show(ui, |ui| {
            let c = &mut studio.video.films.info.clips[clip_idx];
            ui.horizontal(|ui| {
                let speaker_w = (ui.available_width() - 96.0).max(90.0);
                ui.add(egui::TextEdit::singleline(&mut c.speaker).desired_width(speaker_w).hint_text("Speaker"));
                egui::ComboBox::from_id_salt(("film-lang", &clip_id)).width(84.0).selected_text(&c.language).show_ui(ui, |ui| {
                    for &l in SPOKEN {
                        ui.selectable_value(&mut c.language, l.to_string(), l);
                    }
                });
            });
            ui.add(egui::TextEdit::singleline(&mut c.dialogue).desired_width(ui.available_width()).hint_text("Spoken line…"));
            ui.add(
                egui::TextEdit::singleline(&mut c.sound_prompt)
                    .desired_width(ui.available_width())
                    .hint_text("Ambience / foley sound in this shot…"),
            );
        });
    }

    // Shot length + Fast/Full
    ui.add_space(2.0);
    let mut secs = studio.video.films.info.clips[clip_idx].duration as f32;
    if theme::slider_row(ui, "Shot length", &format!("{secs:.1} s"), &mut secs, 2.0..=10.0).changed() {
        let new_dur = (secs as f64 * 10.0).round() / 10.0;
        let old_end = studio.video.films.info.clips[clip_idx].end();
        studio.video.films.info.clips[clip_idx].duration = new_dur;
        if let Some(a_clip) = studio.video.films.info.clip_audio_partner_mut(&clip_id)
            && (a_clip.end() - old_end).abs() < 0.08
        {
            a_clip.duration = new_dur;
        }
        let delta = studio.video.films.info.clips[clip_idx].end() - old_end;
        // Shift following V1 shots (and any clips grouped with them) so the story chain stays contiguous.
        let mut shifted_groups = std::collections::HashSet::new();
        for &si in &story {
            if si != clip_idx && studio.video.films.info.clips[si].start >= old_end - 0.05 {
                if let Some(g) = studio.video.films.info.clips[si].group_id.clone() {
                    shifted_groups.insert(g);
                }
                let s = &mut studio.video.films.info.clips[si];
                s.start = ((s.start + delta).max(0.0) * 10.0).round() / 10.0;
            }
        }
        if !shifted_groups.is_empty() {
            for (ci, c) in studio.video.films.info.clips.iter_mut().enumerate() {
                if !story.contains(&ci) && c.group_id.as_deref().is_some_and(|g| shifted_groups.contains(g)) {
                    c.start = ((c.start + delta).max(0.0) * 10.0).round() / 10.0;
                }
            }
        }
    }
    theme::segmented(ui, &mut studio.video.films.info.clips[clip_idx].fast, &[(true, "Fast", "6 steps"), (false, "Full", "30 steps")]);

    // Collapsible Join transition & grouped clip audio controls
    if theme::fold(ui, ("film-shot-mix", &clip_id), "Join transition & clip audio", studio.video.films.mix_open) {
        studio.video.films.mix_open = true;
        let mut select_audio: Option<String> = None;
        let mut do_ungroup = false;
        let paired_audio = studio.video.films.info.clip_audio_partner(&clip_id).map(|a| {
            let tcode = studio.video.films.info.tracks.iter().find(|t| t.id == a.track_id).map_or_else(|| "A1".into(), |t| t.code.clone());
            (a.id.clone(), tcode, a.volume)
        });
        theme::card().show(ui, |ui| {
            let c = &mut studio.video.films.info.clips[clip_idx];
            ui.label(theme::weak("Join from previous shot"));
            theme::segmented(
                ui,
                &mut c.transition,
                &[(Transition::Cut, "Cut", ""), (Transition::Crossfade, "Crossfade", ""), (Transition::FadeBlack, "Fade in", "")],
            );
            if c.transition != Transition::Cut {
                let mut td = c.trans_dur as f32;
                if theme::slider_row(ui, "Transition length", &format!("{td:.1} s"), &mut td, 0.2..=1.5).changed() {
                    c.trans_dur = (td as f64 * 10.0).round() / 10.0;
                }
            }
            ui.add_space(4.0);
            if let Some((aid, tcode, mut vol)) = paired_audio {
                ui.horizontal(|ui| {
                    ui.label(theme::weak(format!("{}  Grouped clip audio on {tcode}", icon::LINK)));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Ungroup").on_hover_text("Separate clip audio so it can slide independently").clicked() {
                            do_ungroup = true;
                        }
                        if ui.small_button("Edit audio").on_hover_text("Inspect fades, pan and ducking on the audio clip").clicked() {
                            select_audio = Some(aid.clone());
                        }
                    });
                });
                if theme::slider_row(ui, "Clip audio gain", &vol_db(vol), &mut vol, 0.0..=1.5).changed()
                    && let Some(a) = studio.video.films.info.clips.iter_mut().find(|c| c.id == aid)
                {
                    a.volume = vol;
                }
            } else {
                ui.label(theme::weak(if is_planned {
                    "Clip audio will be placed on an audio track and grouped automatically when generated."
                } else {
                    "No grouped clip audio (silent or ungrouped)."
                }));
            }
        });
        if do_ungroup {
            studio.video.films.info.ungroup_clip(&clip_id);
            keep(studio);
            studio.toast("Ungrouped clip — video and audio can now move independently", false);
        } else if let Some(aid) = select_audio {
            select_single_clip(&mut studio.video.films, Some(aid));
        }
    } else {
        studio.video.films.mix_open = false;
    }
}

#[allow(clippy::too_many_arguments)]
fn frame_slot(
    ui: &mut egui::Ui,
    studio: &mut Studio,
    ctx: &egui::Context,
    w: f32,
    is_start: bool,
    clip_id: &str,
    clip_idx: usize,
    src: Option<&FrameSource>,
    adj_num: Option<usize>,
    adj_poster: Option<&std::path::Path>,
) {
    let inner_w = (w - 14.0).max(80.0);
    egui::Frame::new().fill(*CARD).stroke(Stroke::new(1.0, *LINE)).corner_radius(9).inner_margin(Margin::same(6)).show(ui, |ui| {
        ui.vertical(|ui| {
            ui.set_width(inner_w);
            ui.set_max_width(inner_w);
            ui.label(RichText::new(if is_start { "Start (first frame)" } else { "End (last frame)" }).size(11.0).color(*TEXT2));
            let ph = (inner_w * 9.0 / 16.0).clamp(52.0, 84.0);
            let (rect, _) = ui.allocate_exact_size(vec2(inner_w, ph), Sense::hover());
            ui.painter().rect_filled(rect, 6, *SIDE);
            ui.painter().rect_stroke(rect, 6, Stroke::new(1.0, if src.is_some() { *ACCENT } else { *theme::EDGE }), StrokeKind::Inside);
            let preview_path: Option<&std::path::Path> = match src {
                Some(FrameSource::PrevLast) | Some(FrameSource::NextFirst) => adj_poster,
                Some(FrameSource::File { path, .. }) => Some(path.as_path()),
                None => None,
            };
            if let Some(t) = preview_path.and_then(|p| thumb(ctx, &mut studio.textures, p, 256)) {
                crate::ui::picture_in(ui, &t, rect, false);
            }
            let caption = match src {
                Some(FrameSource::PrevLast) => format!("Shot {} · last frame", adj_num.unwrap_or(1)),
                Some(FrameSource::NextFirst) => format!("Shot {} · first frame", adj_num.unwrap_or(2)),
                Some(FrameSource::File { label, .. }) => truncate(label, 18),
                None => {
                    if is_start {
                        "None (free start)".into()
                    } else {
                        "Optional target".into()
                    }
                }
            };
            let bg_r = egui::Rect::from_min_max(egui::pos2(rect.min.x + 2.0, rect.max.y - 18.0), rect.max - vec2(2.0, 2.0));
            if src.is_some() {
                ui.painter().rect_filled(bg_r, 4, theme::shade(190));
                ui.painter().text(bg_r.center(), Align2::CENTER_CENTER, caption, FontId::proportional(10.0), theme::OVER);
            } else {
                ui.painter().text(rect.center(), Align2::CENTER_CENTER, caption, FontId::proportional(10.5), *TEXT3);
            }

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
                if let Some(n) = adj_num {
                    let linked =
                        if is_start { matches!(src, Some(FrameSource::PrevLast)) } else { matches!(src, Some(FrameSource::NextFirst)) };
                    let lbl = if is_start { format!("← Shot {n}") } else { format!("Shot {n} →") };
                    let btn = egui::Button::new(RichText::new(lbl).size(10.5).color(if linked { *ACCENT } else { *TEXT2 }))
                        .fill(if linked { *PICKED } else { *SIDE });
                    if ui.add(btn).clicked() {
                        let c = &mut studio.video.films.info.clips[clip_idx];
                        if is_start {
                            c.start_frame = Some(FrameSource::PrevLast);
                        } else {
                            c.end_frame = Some(FrameSource::NextFirst);
                        }
                    }
                }
                if ui.small_button("Gallery").clicked() {
                    studio.video.films.picking = Some(FilmPick::Frame { clip_id: clip_id.to_string(), start: is_start });
                }
                if src.is_some()
                    && ui
                        .add(egui::Button::new(RichText::new(icon::X).size(10.5).color(*TEXT3)).frame(false))
                        .on_hover_text("Clear")
                        .clicked()
                {
                    let c = &mut studio.video.films.info.clips[clip_idx];
                    if is_start {
                        c.start_frame = None;
                    } else {
                        c.end_frame = None;
                    }
                }
            });
            if ui.small_button(format!("{} From file…", icon::FOLDER_OPEN)).clicked() {
                crate::ui::pick_file(studio, FilePurpose::FilmFrame { clip_id: clip_id.to_string(), start: is_start });
            }
        });
    });
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio) {
    if studio.video.films.open.is_none() {
        return;
    }
    let shots = studio.video.films.info.story_shot_indices();
    let planned = shots.iter().filter(|&&i| studio.video.films.info.clips[i].is_planned()).count();
    let dur = studio.video.films.info.duration();

    if studio.video.films.tab == FilmTab::Shot
        && let Some(cid) = studio.video.films.selected_clip.clone()
        && let Some(pos) = shots.iter().position(|&i| studio.video.films.info.clips[i].id == cid)
    {
        let c = studio.video.films.info.clips[shots[pos]].clone();
        let est = match (c.gen_mode, c.fast) {
            (ShotGenMode::References, true) => "~4 min",
            (ShotGenMode::References, false) => "~10 min",
            (_, true) => "~2 min",
            (_, false) => "~9 min",
        };
        ui.horizontal(|ui| {
            ui.label(theme::weak(format!(
                "{}p · {} · {}",
                studio.video.films.info.short,
                if c.fast { "Fast" } else { "Full" },
                c.gen_mode.short()
            )));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(theme::weak(format!("{:.1} s", c.duration)));
            });
        });
        let label = if c.is_planned() { format!("Generate Shot {}", pos + 1) } else { format!("Generate new take for Shot {}", pos + 1) };
        if theme::run_button(ui, &label, est, true).clicked() {
            generate_shot(studio, &cid);
        }
        return;
    }

    ui.horizontal(|ui| {
        ui.label(theme::weak(format!(
            "{} shot{}{} · {}",
            shots.len(),
            if shots.len() == 1 { "" } else { "s" },
            if planned > 0 { format!(" ({planned} planned)") } else { String::new() },
            clock(dur)
        )));
        let v_n = studio.video.films.info.tracks.iter().filter(|t| t.kind == TrackKind::Video).count();
        let a_n = studio.video.films.info.tracks.iter().filter(|t| t.kind == TrackKind::Audio).count();
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(theme::weak(format!("{v_n}V · {a_n}A")));
        });
    });

    if planned > 0 {
        let lbl = format!("{}  Generate {planned} planned shot{}", icon::SPARKLE, if planned == 1 { "" } else { "s" });
        if ui
            .add_sized(
                vec2(ui.available_width(), 34.0),
                egui::Button::new(RichText::new(lbl).font(theme::medium(13.0)).color(*ACCENT))
                    .fill(*PICKED)
                    .stroke(Stroke::new(1.0, *ACCENT)),
            )
            .clicked()
        {
            generate_all_planned(studio);
        }
        ui.add_space(4.0);
    }

    let ready_any = shots.iter().any(|&i| !studio.video.films.info.clips[i].is_planned());
    let est = format!("~{} s", (dur * 0.55).round().max(5.0) as u32);
    if theme::run_button(ui, "Render final video…", &est, ready_any).clicked() {
        open_render(studio);
    }
}
