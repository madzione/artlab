//! Start over (docs/studio-ui.md#start-over): every tool's panel has it in its header. One click empties what was typed, picked and drawn
//! and puts the settings back to the defaults, so the next output starts clean; the menu beside it does one of the two, or
//! takes the last one back. Nothing made is touched, and a tool that works on a picture or clip keeps it.

use std::collections::HashMap;
use std::mem::swap;

use artlab_core::AssetId;
use artlab_core::plan::{Have, Step};
use bevy_egui::egui;

use crate::extras::MoveForm;
use crate::image_studio::{self as pics, PicTool};
use crate::music_studio::{self as music, MusicTool, Page};
use crate::state::{BrushState, CreateForm, GenForm, HelperFor, ImageTab, Mode, ModelPicks, Studio, Workspace};
use crate::theme::{self, icon};
use crate::video_studio::{self as video, VideoPanel};

/// What Start over takes away.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum What {
    All,
    /// Words, pictures, marks: the settings stay.
    Inputs,
    /// The settings: words, pictures and marks stay.
    Settings,
}

impl What {
    pub fn inputs(self) -> bool {
        self != What::Settings
    }

    pub fn settings(self) -> bool {
        self != What::Inputs
    }
}

/// A tool with a form of its own; in 3D the ones kept per asset name it.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Tool {
    Create,
    Draw,
    Brush(AssetId),
    Upscale,
    Views,
    Model,
    GameReady(AssetId),
    Skins(AssetId),
    Rig(AssetId),
    Pic(PicTool),
    Music(MusicTool),
    /// Music › Records: a record not made yet, the cover of one, or its track list.
    Record(Page),
    Video(VideoPanel),
}

type Swap = Box<dyn FnMut(&mut Studio, &egui::Context) + Send + Sync>;

/// The way back from the last Start over: it swaps the form as it was with the one there now, so undoing twice brings
/// back what was typed in between.
pub struct Undo {
    tool: Tool,
    swap: Swap,
}

/// The tool on screen (None: it has nothing to clear).
fn tool(studio: &Studio) -> Option<Tool> {
    let asset = || studio.selected_asset().map(|a| a.id.clone());
    Some(match studio.mode {
        Mode::Image => Tool::Pic(studio.pics.tool),
        // What is on a saved record isn't an input to clear.
        Mode::Music if studio.music.tool == MusicTool::Records => match studio.music.records.page {
            Page::Songs if studio.music.records.open.is_some() => return None,
            page => Tool::Record(page),
        },
        Mode::Music => Tool::Music(studio.music.tool),
        // References and Generate are one form. A saved film isn't an input to clear.
        Mode::Video if studio.video.tool == VideoPanel::Films => return None,
        Mode::Video if studio.video.tool == VideoPanel::References => Tool::Video(VideoPanel::Generate),
        Mode::Video => Tool::Video(studio.video.tool),
        Mode::ThreeD => match studio.workspace {
            Workspace::Create => Tool::Create,
            Workspace::Image => match studio.image_tab {
                ImageTab::Generate => Tool::Draw,
                ImageTab::Edit => Tool::Brush(studio.edit.as_ref()?.asset.clone()),
                ImageTab::Upscale => Tool::Upscale,
                ImageTab::Cutout => return None,
            },
            Workspace::Views => Tool::Views,
            Workspace::Model => Tool::Model,
            Workspace::GameReady => Tool::GameReady(asset()?),
            Workspace::Paint => Tool::Skins(asset()?),
            Workspace::Rig => Tool::Rig(asset()?),
        },
    })
}

impl Tool {
    /// Whether it has inputs, and settings.
    fn has(&self) -> (bool, bool) {
        match self {
            Tool::Upscale | Tool::Views | Tool::Model | Tool::GameReady(_) => (false, true),
            Tool::Pic(PicTool::Finish) | Tool::Music(MusicTool::Finish) | Tool::Video(VideoPanel::Finish) => (false, true),
            Tool::Skins(_) | Tool::Record(Page::Songs) => (true, false),
            _ => (true, true),
        }
    }

    /// The boxes of its the prompt helper may be writing for.
    fn helped(&self) -> &'static [HelperFor] {
        match self {
            Tool::Pic(PicTool::Generate) => &[HelperFor::Generate],
            Tool::Pic(PicTool::Edit) => &[HelperFor::Edit],
            Tool::Pic(PicTool::Inpaint) => &[HelperFor::Inpaint],
            Tool::Pic(PicTool::Compose) => &[HelperFor::Compose],
            Tool::Music(MusicTool::Generate) => &[HelperFor::MusicWords, HelperFor::Lyrics, HelperFor::Blend],
            Tool::Record(Page::Songs) => &[HelperFor::ArtistStyle],
            Tool::Record(Page::Cover) => &[HelperFor::Cover],
            Tool::Record(Page::TrackList) => &[HelperFor::TrackList],
            Tool::Video(VideoPanel::Generate) => &[HelperFor::VideoWords],
            Tool::Video(VideoPanel::Extend) => &[HelperFor::VideoNext],
            Tool::Video(VideoPanel::Edit) => &[HelperFor::VideoEdit],
            _ => &[],
        }
    }
}

/// Start over at the right of a tool's header, and its menu.
pub fn header(ui: &mut egui::Ui, studio: &mut Studio) {
    let Some(tool) = tool(studio) else { return };
    let (inputs, settings) = tool.has();
    let undo = studio.start_over.as_ref().is_some_and(|u| u.tool == tool);
    let mut what = None;
    let mut back = false;
    ui.spacing_mut().item_spacing.x = 6.0;
    // Right to left: the menu's arrow comes first.
    if undo || (inputs && settings) {
        let r = theme::link(ui, icon::CARET_DOWN, "", true).on_hover_text("Clear or reset only a part, or undo");
        egui::Popup::menu(&r).show(|ui| {
            if inputs && settings {
                if ui.button(format!("{}  Clear the inputs, keep the settings", icon::ERASER)).clicked() {
                    what = Some(What::Inputs);
                }
                if ui.button(format!("{}  Reset the settings, keep the inputs", icon::SLIDERS_HORIZONTAL)).clicked() {
                    what = Some(What::Settings);
                }
            }
            if undo {
                back = ui
                    .button(format!("{}  Undo the last one", icon::ARROW_U_UP_LEFT))
                    .on_hover_text("Brings back the form as it was; press it again to swap back")
                    .clicked();
            }
        });
    }
    let (label, hint) = match (inputs, settings) {
        (true, true) => ("Start over", "Clear the inputs and put the settings back to the defaults. Nothing you made is touched."),
        (true, false) => ("Clear", "Clear the inputs. Nothing you made is touched."),
        _ => ("Reset", "Put the settings back to the defaults. Nothing you made is touched."),
    };
    // Beside a long title (Create) only the arrow fits.
    let text = format!("{} {label}", icon::ARROW_COUNTER_CLOCKWISE);
    let w = ui.painter().layout_no_wrap(text, egui::FontId::proportional(12.5), *theme::TEXT2).size().x;
    let (shown, hint) = if w + 8.0 <= ui.available_width() { (label, hint.to_string()) } else { ("", format!("{label}. {hint}")) };
    if theme::link(ui, icon::ARROW_COUNTER_CLOCKWISE, shown, true).on_hover_text(hint).clicked() {
        what = Some(What::All);
    }
    let ctx = ui.ctx().clone();
    if let Some(what) = what {
        start_over(studio, &ctx, what);
    } else if back && let Some(mut u) = studio.start_over.take() {
        (u.swap)(studio, &ctx);
        studio.start_over = Some(u);
    }
}

/// Start over in the tool on screen, keeping what was there for Undo.
pub fn start_over(studio: &mut Studio, ctx: &egui::Context, what: What) {
    let Some(tool) = tool(studio) else { return };
    if what.inputs() {
        // An answer still on its way would fill the box again.
        if let Some(h) = studio.helper.take_if(|h| tool.helped().contains(&h.target))
            && !h.done
        {
            studio.runner.cancel(h.task);
        }
        studio.change_ask.clear();
        studio.change_look = None;
    }
    let swap = clear(studio, ctx, &tool, what);
    studio.start_over = swap.map(|swap| Undo { tool, swap });
    ctx.request_repaint();
}

/// Put `new` where `at` points; the way back swaps the two.
fn put<T: Send + Sync + 'static>(studio: &mut Studio, new: T, at: fn(&mut Studio) -> &mut T) -> Swap {
    let mut other = new;
    swap(at(studio), &mut other);
    Box::new(move |s, _| swap(at(s), &mut other))
}

fn swap_entry<V>(map: &mut HashMap<AssetId, V>, id: &AssetId, other: &mut Option<V>) {
    let now = map.remove(id);
    if let Some(v) = std::mem::replace(other, now) {
        map.insert(id.clone(), v);
    }
}

fn clear(studio: &mut Studio, ctx: &egui::Context, tool: &Tool, what: What) -> Option<Swap> {
    let settings = studio.runner.settings();
    Some(match tool {
        Tool::Create => {
            let mut f = studio.create.clone();
            let mut model = studio.picture_model;
            if what.inputs() {
                f.description.clear();
                f.picture = None;
            }
            if what.settings() {
                let d = CreateForm::default();
                // A picture that stays is what it starts from.
                let have = if f.picture.is_some() { Have::Picture } else { d.have };
                f = CreateForm { have, description: f.description, picture: f.picture, ..d };
                model = settings.picture.model;
            }
            let mut form = put(studio, f, |s| &mut s.create);
            let mut drawn = put(studio, model, |s| &mut s.picture_model);
            Box::new(move |s, c| {
                form(s, c);
                drawn(s, c);
            })
        }
        Tool::Draw => {
            let mut f = studio.gen_form.clone();
            let mut model = studio.picture_model;
            if what.inputs() {
                f.prompt.clear();
                (f.synced, f.negative) = (None, None);
            }
            if what.settings() {
                f = GenForm { prompt: f.prompt, synced: f.synced, negative: f.negative, ..GenForm::new(&settings) };
                model = settings.picture.model;
            }
            let mut form = put(studio, f, |s| &mut s.gen_form);
            let mut drawn = put(studio, model, |s| &mut s.picture_model);
            Box::new(move |s, c| {
                form(s, c);
                drawn(s, c);
            })
        }
        Tool::Brush(_) => {
            let e = studio.edit.as_ref()?;
            let mut n = BrushState::new(&e.asset, e.step, &e.picture).ok()?;
            n.first = e.first.clone();
            if e.step == Step::Back {
                n.tries = 1;
            }
            if !what.settings() {
                (n.radius, n.whole, n.strength, n.tries, n.eraser) = (e.radius, e.whole, e.strength, e.tries, e.eraser);
            }
            if !what.inputs() {
                (n.instruction, n.mask, n.compare) = (e.instruction.clone(), e.mask.clone(), e.compare);
                n.sync_painted();
            }
            let old = e.kept();
            studio.edit = Some(old);
            put(studio, Some(n), |s| &mut s.edit)
        }
        Tool::Upscale => put(studio, 2, |s| &mut s.upscale),
        Tool::Views => {
            let mut front = put(studio, None, |s| &mut s.views_front);
            let mut form = put(studio, Default::default(), |s| &mut s.views_form);
            Box::new(move |s, c| {
                front(s, c);
                form(s, c);
            })
        }
        Tool::Model => {
            let mut other = ModelPicks::saved(&settings);
            other.swap(studio);
            Box::new(move |s, _| other.swap(s))
        }
        Tool::GameReady(id) => {
            // Without an entry the panel fills it from the saved defaults.
            let (id, mut form) = (id.clone(), None);
            swap_entry(&mut studio.game_forms, &id, &mut form);
            let mut quick = crate::ws::gameready::quick(ctx, &id, Some(false));
            let mut faces = put(studio, settings.finish.faces, |s| &mut s.finish_faces);
            Box::new(move |s, c| {
                swap_entry(&mut s.game_forms, &id, &mut form);
                quick = crate::ws::gameready::quick(c, &id, Some(quick));
                faces(s, c);
            })
        }
        Tool::Skins(id) => {
            let (id, mut form) = (id.clone(), None);
            swap_entry(&mut studio.skin_forms, &id, &mut form);
            Box::new(move |s, _| swap_entry(&mut s.skin_forms, &id, &mut form))
        }
        Tool::Rig(id) => {
            let id = id.clone();
            let mut f = studio.move_forms.get(&id).cloned().unwrap_or_default();
            if what.inputs() {
                f.prompt.clear();
            }
            if what.settings() {
                f = MoveForm { prompt: f.prompt, ..Default::default() };
            }
            let mut form = Some(f);
            swap_entry(&mut studio.move_forms, &id, &mut form);
            // Without entries the panel goes by the rig there is, or the asset.
            let (mut any, mut body, mut from, mut picks) = (None, None, None, None);
            let settings = what.settings();
            let mut rest = move |s: &mut Studio, id: &AssetId| {
                if settings {
                    swap_entry(&mut s.rig_any, id, &mut any);
                    swap_entry(&mut s.rig_body, id, &mut body);
                    swap_entry(&mut s.rig_from, id, &mut from);
                    swap_entry(&mut s.move_picks, id, &mut picks);
                }
            };
            rest(studio, &id);
            Box::new(move |s, _| {
                swap_entry(&mut s.move_forms, &id, &mut form);
                rest(s, &id);
            })
        }
        Tool::Pic(PicTool::Generate) => {
            let mut f = studio.pics.form.clone();
            f.start_over(what, pics::GenerateForm::fresh(studio));
            put(studio, f, |s| &mut s.pics.form)
        }
        Tool::Pic(PicTool::Edit) => {
            let mut f = studio.pics.edit.clone();
            f.start_over(what, pics::EditForm::fresh(studio));
            put(studio, f, |s| &mut s.pics.edit)
        }
        Tool::Pic(PicTool::Inpaint) => {
            let mut f = studio.pics.inpaint.kept();
            swap(&mut f, &mut studio.pics.inpaint);
            f.start_over(what);
            put(studio, f, |s| &mut s.pics.inpaint)
        }
        Tool::Pic(PicTool::Compose) => {
            let mut f = studio.pics.compose.clone();
            f.start_over(what, pics::ComposeForm::fresh(studio));
            put(studio, f, |s| &mut s.pics.compose)
        }
        Tool::Pic(PicTool::Extend) => {
            let mut f = studio.pics.extend.clone();
            f.start_over(what);
            put(studio, f, |s| &mut s.pics.extend)
        }
        Tool::Pic(PicTool::Extract) => {
            for t in studio.pics.extract.searches() {
                studio.runner.cancel(t);
            }
            let old = studio.pics.extract.kept();
            let mut f = old.clone();
            studio.pics.extract = old;
            f.start_over(what);
            put(studio, f, |s| &mut s.pics.extract)
        }
        Tool::Pic(PicTool::Styles) => {
            let mut f = studio.pics.style_form.clone();
            f.start_over(what, pics::StyleForm::fresh(studio));
            put(studio, f, |s| &mut s.pics.style_form)
        }
        Tool::Pic(PicTool::Finish) => {
            let mut other = studio.pics.finish.clone();
            pics::finish::reset(studio);
            Box::new(move |s, _| swap(&mut s.pics.finish, &mut other))
        }
        Tool::Music(MusicTool::Generate) => {
            let mut f = studio.music.form.clone();
            f.start_over(what, music::GenerateForm::fresh(studio));
            put(studio, f, |s| &mut s.music.form)
        }
        Tool::Music(MusicTool::Separate) => {
            let mut f = studio.music.separate.clone();
            f.start_over(what);
            put(studio, f, |s| &mut s.music.separate)
        }
        Tool::Music(MusicTool::Voice) => {
            let mut f = studio.music.voice.clone();
            f.start_over(what);
            put(studio, f, |s| &mut s.music.voice)
        }
        Tool::Music(MusicTool::Records) => return None,
        Tool::Record(Page::Songs) => {
            let mut other = music::clear_new(studio);
            Box::new(move |s, _| {
                // The record made or opened meanwhile has a form of its own.
                if s.music.records.open.is_none() {
                    swap(&mut s.music.records.form, &mut other);
                }
            })
        }
        Tool::Record(Page::Cover) => {
            let mut f = studio.music.records.cover.clone();
            f.start_over(what);
            put(studio, f, |s| &mut s.music.records.cover)
        }
        Tool::Record(Page::TrackList) => {
            let mut f = studio.music.records.list.clone();
            f.start_over(what);
            put(studio, f, |s| &mut s.music.records.list)
        }
        // Both Finish forms take the whole piece again when they see it isn't theirs.
        Tool::Music(MusicTool::Finish) => put(studio, Default::default(), |s| &mut s.music.finish),
        Tool::Video(VideoPanel::Films) => return None,
        Tool::Video(VideoPanel::Finish) => put(studio, Default::default(), |s| &mut s.video.finish),
        Tool::Video(VideoPanel::Generate | VideoPanel::References) => {
            let mut other = studio.video.form.clone();
            let fresh = video::VideoForm::fresh(studio);
            studio.video.form.start_over(what, fresh);
            Box::new(move |s, _| {
                swap(&mut s.video.form, &mut other);
                // Extend's box isn't part of it.
                swap(&mut s.video.form.next, &mut other.next);
            })
        }
        Tool::Video(VideoPanel::Extend) => {
            let d = video::VideoForm::fresh(studio);
            let f = &studio.video.form;
            let mut next = if what.inputs() { String::new() } else { f.next.clone() };
            let (mut seconds, mut fast) = if what.settings() { (d.seconds, d.fast) } else { (f.seconds, f.fast) };
            let mut go = move |s: &mut Studio, _: &egui::Context| {
                let f = &mut s.video.form;
                swap(&mut f.next, &mut next);
                swap(&mut f.seconds, &mut seconds);
                swap(&mut f.fast, &mut fast);
            };
            go(studio, ctx);
            Box::new(go)
        }
        Tool::Video(VideoPanel::Edit) => {
            let mut e = studio.video.edit.clone();
            e.start_over(what);
            let mut edit = put(studio, e, |s| &mut s.video.edit);
            // The quality, tries, seed and LoRAs are Generate's too.
            let mut f = if what.settings() { video::VideoForm::fresh(studio) } else { studio.video.form.clone() };
            studio.video.form.swap_quality(&mut f);
            Box::new(move |s, c| {
                edit(s, c);
                s.video.form.swap_quality(&mut f);
            })
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use artlab_core::Library;
    use artlab_core::plan::Want;
    use artlab_core::settings::SetModel;
    use artlab_geo::marks::{Mark, MarkColour, Shape};

    use crate::image_studio::Source;
    use crate::state::{Helper, tests::studio_in};

    fn undo(s: &mut Studio, ctx: &egui::Context) {
        let mut u = s.start_over.take().expect("something to undo");
        (u.swap)(s, ctx);
        s.start_over = Some(u);
    }

    /// The Library of `dir` with one character that has a picture.
    fn studio(dir: &std::path::Path) -> (Studio, AssetId, std::path::PathBuf) {
        let lib = Library::new(dir.join("lib"));
        let mut a = lib.create(Have::Idea, Want::Character, "a knight", "a knight", 1, vec![Step::Picture]).unwrap();
        let pic = lib.dir(&a.id).join("picture-1.png");
        image::RgbImage::new(64, 32).save(&pic).unwrap();
        lib.set_step(&mut a, Step::Picture, artlab_core::StepState::Done, Some("picture-1.png".into()), None).unwrap();
        let mut s = studio_in(dir);
        s.selected = Some(a.id.clone());
        (s, a.id, pic)
    }

    #[test]
    fn the_generate_tools_start_over_whole_or_in_part() {
        let dir = tempfile::tempdir().unwrap();
        let (mut s, _, pic) = studio(dir.path());
        let ctx = egui::Context::default();
        // The defaults are the set in use's, not artlab's own numbers.
        s.model_sets.get_mut(SetModel::QwenImage).sets[0].recipe.standard.steps = Some(33);
        s.model_sets.get_mut(SetModel::H3).sets[0].recipe.standard.steps = Some(17);

        s.mode = Mode::Image;
        let fill = |s: &mut Studio| {
            let f = &mut s.pics.form;
            (f.prompt, f.negative, f.as_version) = ("a fox".into(), Some("text".into()), true);
            (f.full, f.shape, f.steps, f.batch) = (true, 3, 50, 7);
            f.loras = vec![("x.safetensors".into(), 0.5)];
            f.sketch.on = true;
            f.sketch.base = Some(pic.clone());
            f.sketch.follow = artlab_pipeline::SketchFollow::Close;
        };
        fill(&mut s);
        start_over(&mut s, &ctx, What::Inputs);
        let f = &s.pics.form;
        assert!(f.prompt.is_empty() && f.negative.is_none() && !f.as_version);
        assert!(f.sketch.on && f.sketch.base.is_none() && f.sketch.follow == artlab_pipeline::SketchFollow::Close);
        assert_eq!((f.full, f.shape, f.steps, f.batch, f.loras.len()), (true, 3, 50, 7, 1));
        fill(&mut s);
        start_over(&mut s, &ctx, What::Settings);
        let f = &s.pics.form;
        assert_eq!((f.prompt.as_str(), f.as_version), ("a fox", true));
        assert!(f.sketch.on && f.sketch.base.is_some() && f.sketch.follow == artlab_pipeline::SketchFollow::Balanced);
        assert_eq!((f.full, f.shape, f.steps, f.batch, f.loras.len()), (false, 0, 33, 2, 0));
        fill(&mut s);
        start_over(&mut s, &ctx, What::All);
        assert_eq!((s.pics.form.prompt.as_str(), s.pics.form.steps, s.pics.form.full), ("", 33, false));
        assert!(!s.pics.form.sketch.on && s.pics.form.sketch.base.is_none());
        // Undo gives it back, and what was typed since isn't lost either.
        s.pics.form.prompt = "a wolf".into();
        undo(&mut s, &ctx);
        assert_eq!((s.pics.form.prompt.as_str(), s.pics.form.steps, s.pics.form.batch), ("a fox", 50, 7));
        undo(&mut s, &ctx);
        assert_eq!(s.pics.form.prompt, "a wolf");

        // A helper still writing for the box is stopped: its answer would fill it again. One for another tool goes on.
        let helper = |target| {
            Some(Helper {
                task: 9999,
                target,
                before: String::new(),
                done: false,
                change: false,
                lyrics_write: false,
                note: None,
                video: None,
            })
        };
        s.helper = helper(HelperFor::Lyrics);
        start_over(&mut s, &ctx, What::All);
        assert!(s.helper.is_some());
        s.helper = helper(HelperFor::Generate);
        start_over(&mut s, &ctx, What::All);
        assert!(s.helper.is_none());

        s.mode = Mode::Music;
        let f = &mut s.music.form;
        (f.words, f.name, f.vocals, f.lyrics, f.seconds) = ("harp".into(), "Song".into(), true, "[Verse]\nla".into(), 120.0);
        start_over(&mut s, &ctx, What::Settings);
        let f = &s.music.form;
        assert_eq!((f.vocals, f.lyrics.as_str(), f.seconds), (true, "[Verse]\nla", 30.0), "lyrics that stay keep their box");
        start_over(&mut s, &ctx, What::All);
        let f = &s.music.form;
        assert!(f.words.is_empty() && f.name.is_empty() && f.lyrics.is_empty() && !f.vocals);

        s.mode = Mode::Video;
        s.video.tool = VideoPanel::References;
        let fill = |s: &mut Studio| {
            let f = &mut s.video.form;
            (f.words, f.start, f.shape, f.seconds, f.steps, f.fast) = ("a fox".into(), Some(pic.clone()), "picture", 9.0, 40, false);
            f.refs = vec![(pic.clone(), "fox".into())];
            f.next = "it runs".into();
        };
        fill(&mut s);
        start_over(&mut s, &ctx, What::Inputs);
        let f = &s.video.form;
        assert!(f.words.is_empty() && f.start.is_none() && f.refs.is_empty());
        assert_eq!((f.shape, f.seconds, f.steps, f.fast), ("16:9", 9.0, 40, false), "no picture, no picture's shape");
        fill(&mut s);
        start_over(&mut s, &ctx, What::Settings);
        let f = &s.video.form;
        assert!(f.start.is_some() && f.words == "a fox");
        assert_eq!((f.shape, f.seconds, f.steps, f.fast), ("picture", 5.0, 17, true));
        fill(&mut s);
        start_over(&mut s, &ctx, What::All);
        let f = &mut s.video.form;
        assert!(f.words.is_empty() && f.refs.is_empty());
        assert_eq!((f.steps, f.next.as_str()), (17, "it runs"), "Extend's box is Extend's");
        f.next = "it stops".into();
        undo(&mut s, &ctx);
        assert_eq!((s.video.form.words.as_str(), s.video.form.next.as_str()), ("a fox", "it stops"));

        s.video.tool = VideoPanel::Extend;
        start_over(&mut s, &ctx, What::All);
        let f = &s.video.form;
        assert_eq!((f.next.as_str(), f.seconds, f.fast, f.words.as_str()), ("", 5.0, true, "a fox"));
        undo(&mut s, &ctx);
        assert_eq!((s.video.form.next.as_str(), s.video.form.seconds, s.video.form.fast), ("it stops", 9.0, false));

        s.video.tool = VideoPanel::Edit;
        s.video.edit.source = Some(("v".into(), pic.clone()));
        (s.video.edit.words, s.video.edit.new_sound, s.video.edit.sound) = ("a wolf".into(), true, "rain".into());
        start_over(&mut s, &ctx, What::Settings);
        assert!(s.video.edit.new_sound && s.video.edit.words == "a wolf" && s.video.form.fast);
        start_over(&mut s, &ctx, What::All);
        let e = &s.video.edit;
        assert!(e.source.is_some() && e.words.is_empty() && e.sound.is_empty() && !e.new_sound);
        assert_eq!(s.video.form.words, "a fox", "Generate's words are Generate's");

        s.video.tool = VideoPanel::Finish;
        s.video.finish.aim(&pic, 8.0);
        (s.video.finish.start, s.video.finish.looped) = (3.0, true);
        start_over(&mut s, &ctx, What::All);
        s.video.finish.aim(&pic, 8.0);
        assert_eq!((s.video.finish.start, s.video.finish.end, s.video.finish.looped), (0.0, 8.0, false), "the whole clip again");
        s.mode = Mode::Music;
        s.music.tool = MusicTool::Separate;
        s.music.separate.external = Some(pic.clone());
        s.music.separate.overlap = 2;
        start_over(&mut s, &ctx, What::Inputs);
        assert!(s.music.separate.external.is_none() && s.music.separate.overlap == 2);
        undo(&mut s, &ctx);
        assert!(s.music.separate.external.is_some());
        start_over(&mut s, &ctx, What::Settings);
        assert!(s.music.separate.external.is_some() && s.music.separate.overlap == artlab_pipeline::SEPARATE_OVERLAP);
        s.music.tool = MusicTool::Voice;
        s.music.voice.design_instruct = "warm alto".into();
        s.music.voice.pitch_shift = 12;
        start_over(&mut s, &ctx, What::Inputs);
        assert!(s.music.voice.design_instruct.is_empty() && s.music.voice.pitch_shift == 12);
        undo(&mut s, &ctx);
        assert_eq!(s.music.voice.design_instruct, "warm alto");
        start_over(&mut s, &ctx, What::Settings);
        assert_eq!((s.music.voice.design_instruct.as_str(), s.music.voice.pitch_shift), ("warm alto", 0));
        s.music.tool = MusicTool::Finish;
        s.music.finish.aim(&pic, 20.0);
        (s.music.finish.end, s.music.finish.fade_in) = (9.0, 2.0);
        start_over(&mut s, &ctx, What::All);
        s.music.finish.aim(&pic, 20.0);
        assert_eq!((s.music.finish.end, s.music.finish.fade_in), (20.0, 0.0));
        undo(&mut s, &ctx);
        assert_eq!((s.music.finish.end, s.music.finish.fade_in), (9.0, 2.0));
    }

    #[test]
    fn the_picture_tools_keep_their_picture() {
        let dir = tempfile::tempdir().unwrap();
        let (mut s, id, pic) = studio(dir.path());
        let ctx = egui::Context::default();
        s.mode = Mode::Image;
        let src = || Some(Source { asset: id.clone(), file: pic.clone(), into: None });

        s.pics.tool = PicTool::Edit;
        let circle = Mark { shape: Shape::Circle { a: [2.0, 2.0], b: [8.0, 8.0] }, colour: MarkColour::Red };
        let e = &mut s.pics.edit;
        (e.source, e.sentence, e.marks, e.borrow, e.tries) = (src(), "bluer".into(), vec![circle], vec![pic.clone()], 4);
        start_over(&mut s, &ctx, What::Settings);
        let e = &s.pics.edit;
        assert_eq!((e.sentence.as_str(), e.marks.len(), e.borrow.len(), e.tries), ("bluer", 1, 1, 2));
        start_over(&mut s, &ctx, What::All);
        let e = &s.pics.edit;
        assert!(e.source.is_some() && e.sentence.is_empty() && e.marks.is_empty() && e.borrow.is_empty());
        undo(&mut s, &ctx);
        assert_eq!((s.pics.edit.sentence.as_str(), s.pics.edit.marks.len()), ("bluer", 1));

        s.pics.tool = PicTool::Inpaint;
        s.pics.inpaint.source = src();
        start_over(&mut s, &ctx, What::All);
        let f = &mut s.pics.inpaint;
        f.masks[0].mask.put_pixel(3, 3, image::Luma([255]));
        (f.sentence, f.radius, f.strength) = ("a hat".into(), 99.0, 0.4);
        let painted = |s: &Studio| s.pics.inpaint.masks[0].mask.pixels().filter(|p| p.0[0] > 0).count();
        start_over(&mut s, &ctx, What::Settings);
        assert_eq!((painted(&s), s.pics.inpaint.radius, s.pics.inpaint.strength), (1, 6.0, 0.9));
        start_over(&mut s, &ctx, What::Inputs);
        assert_eq!((painted(&s), s.pics.inpaint.sentence.as_str(), s.pics.inpaint.source.is_some()), (0, "", true));
        undo(&mut s, &ctx);
        assert_eq!((painted(&s), s.pics.inpaint.sentence.as_str()), (1, "a hat"));

        s.pics.tool = PicTool::Compose;
        s.pics.compose.add(pic.clone(), "knight");
        (s.pics.compose.sentence, s.pics.compose.full) = ("@knight".into(), true);
        start_over(&mut s, &ctx, What::All);
        assert!(s.pics.compose.pictures.is_empty() && s.pics.compose.sentence.is_empty() && !s.pics.compose.full);

        s.pics.tool = PicTool::Extend;
        let f = &mut s.pics.extend;
        (f.source, f.sentence, f.zoom_out, f.shape) = (src(), "sea".into(), true, 2);
        start_over(&mut s, &ctx, What::All);
        let f = &s.pics.extend;
        assert!(f.source.is_some() && f.sentence.is_empty() && !f.zoom_out && f.shape == 0);

        s.pics.tool = PicTool::Extract;
        let f = &mut s.pics.extract;
        (f.source, f.words, f.complete) = (src(), "dog".into(), true);
        start_over(&mut s, &ctx, What::Settings);
        assert_eq!((s.pics.extract.words.as_str(), s.pics.extract.complete), ("dog", false));
        start_over(&mut s, &ctx, What::All);
        assert!(s.pics.extract.source.is_some() && s.pics.extract.words.is_empty());
        undo(&mut s, &ctx);
        assert_eq!(s.pics.extract.words, "dog");

        s.pics.tool = PicTool::Styles;
        let f = &mut s.pics.style_form;
        (f.name, f.description, f.ref_count) = ("Ink".into(), "sumi ink".into(), 4);
        start_over(&mut s, &ctx, What::Settings);
        assert_eq!(
            (s.pics.style_form.name.as_str(), s.pics.style_form.description.as_str(), s.pics.style_form.ref_count),
            ("Ink", "sumi ink", 1)
        );
        start_over(&mut s, &ctx, What::Inputs);
        assert!(s.pics.style_form.name.is_empty() && s.pics.style_form.description.is_empty());
        undo(&mut s, &ctx);
        assert_eq!(s.pics.style_form.description, "sumi ink");

        s.pics.tool = PicTool::Finish;
        let f = &mut s.pics.finish;
        (f.source, f.scale, f.crop, f.subject) = (src(), 4, true, "x".into());
        start_over(&mut s, &ctx, What::All);
        let f = &s.pics.finish;
        assert_eq!((f.source.is_some(), f.scale, f.crop, f.subject.as_str()), (true, 2, false, "knight"));
    }

    #[test]
    fn the_3d_workspaces_go_back_to_the_saved_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let (mut s, id, pic) = studio(dir.path());
        let ctx = egui::Context::default();
        s.mode = Mode::ThreeD;

        s.workspace = Workspace::Create;
        (s.create.have, s.create.want, s.create.picture) = (Have::Picture, Want::Prop, Some(pic.clone()));
        start_over(&mut s, &ctx, What::Settings);
        assert_eq!((s.create.have, s.create.want, s.create.picture.is_some()), (Have::Picture, Want::Character, true));
        s.create.want = Want::Prop;
        start_over(&mut s, &ctx, What::All);
        assert_eq!((s.create.have, s.create.want, s.create.picture.is_none()), (Have::Idea, Want::Character, true));

        (s.workspace, s.image_tab) = (Workspace::Image, ImageTab::Generate);
        (s.gen_form.prompt, s.gen_form.count) = ("a barrel".into(), 8);
        start_over(&mut s, &ctx, What::All);
        assert_eq!((s.gen_form.prompt.as_str(), s.gen_form.count), ("", 4));

        s.image_tab = ImageTab::Edit;
        let mut e = BrushState::new(&id, Step::Picture, &pic).unwrap();
        (e.instruction, e.strength) = ("rusty".into(), 0.3);
        e.stamp(egui::pos2(10.0, 10.0), egui::pos2(12.0, 10.0));
        s.edit = Some(e);
        start_over(&mut s, &ctx, What::Settings);
        assert!(s.edit.as_ref().is_some_and(|e| e.painted() && e.instruction == "rusty" && e.strength > 0.3));
        start_over(&mut s, &ctx, What::All);
        assert!(s.edit.as_ref().is_some_and(|e| !e.painted() && e.instruction.is_empty() && e.picture == pic));
        undo(&mut s, &ctx);
        assert!(s.edit.as_ref().is_some_and(|e| e.painted()));

        s.image_tab = ImageTab::Upscale;
        s.upscale = 4;
        start_over(&mut s, &ctx, What::All);
        assert_eq!(s.upscale, 2);
        undo(&mut s, &ctx);
        assert_eq!(s.upscale, 4);

        s.workspace = Workspace::Model;
        let saved = (s.model_res, s.model_engine, s.texture_px, s.model_form.atlas);
        (s.model_res, s.texture_px, s.model_form.atlas, s.model_form.hero) = (1536, 2048, 1024, true);
        start_over(&mut s, &ctx, What::All);
        assert_eq!((s.model_res, s.model_engine, s.texture_px, s.model_form.atlas), saved);
        undo(&mut s, &ctx);
        assert_eq!((s.model_res, s.model_form.hero), (1536, true));

        s.workspace = Workspace::Views;
        s.views_form.tries = 6;
        start_over(&mut s, &ctx, What::All);
        assert_eq!(s.views_form, Default::default());
        undo(&mut s, &ctx);
        assert_eq!(s.views_form.tries, 6);

        s.workspace = Workspace::GameReady;
        s.game_forms.insert(id.clone(), s.settings_edit.game_ready.options(artlab_core::gameready::Kind::Prop));
        crate::ws::gameready::quick(&ctx, &id, Some(true));
        start_over(&mut s, &ctx, What::All);
        assert!(!s.game_forms.contains_key(&id) && !crate::ws::gameready::quick(&ctx, &id, None));
        undo(&mut s, &ctx);
        assert!(s.game_forms.contains_key(&id) && crate::ws::gameready::quick(&ctx, &id, None));

        s.workspace = Workspace::Rig;
        s.rig_any.insert(id.clone(), true);
        s.move_picks.insert(id.clone(), vec!["jump".into()]);
        s.move_forms.insert(id.clone(), MoveForm { prompt: "bows".into(), cfg: 7.0, ..Default::default() });
        start_over(&mut s, &ctx, What::Inputs);
        assert!(s.rig_any.contains_key(&id) && s.move_forms[&id].prompt.is_empty() && s.move_forms[&id].cfg == 7.0);
        undo(&mut s, &ctx);
        start_over(&mut s, &ctx, What::Settings);
        assert!(s.rig_any.is_empty() && s.move_picks.is_empty());
        assert_eq!((s.move_forms[&id].prompt.as_str(), s.move_forms[&id].cfg), ("bows", 3.0));
        undo(&mut s, &ctx);
        assert!(s.rig_any[&id] && s.move_picks[&id] == ["jump"]);

        s.workspace = Workspace::Paint;
        s.skin_forms.insert(id.clone(), crate::extras::SkinForm { instruction: "gold".into(), ..Default::default() });
        start_over(&mut s, &ctx, What::All);
        assert!(s.skin_forms.is_empty());
        undo(&mut s, &ctx);
        assert_eq!(s.skin_forms[&id].instruction, "gold");
    }
}
