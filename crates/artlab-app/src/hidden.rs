//! Hidden assets (docs/hidden-assets.md#hiding). An asset hidden from its Gallery card's menu is left out of `Studio::assets`, which every
//! Gallery, picker and list reads, until the eye at the top of the Gallery shows hidden ones. While they are shown,
//! whatever is made is hidden too, from the moment it is queued. Hiding them again (the eye, or Ctrl+H) also clears
//! what the tools hold: words, pictures, marks, the players, messages. The studio always starts with them hidden.

use std::path::Path;

use artlab_core::Asset;
use bevy_egui::egui;

use crate::image_studio::PicState;
use crate::state::{CreateForm, GenForm, Studio};
use crate::vault::{Ask, Why};
use crate::viewer::ViewerState;

/// Show hidden assets, or hide them again. Encrypted ones are shown once the password is given (docs/hidden-assets.md#encryption).
pub fn show(studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context, on: bool) {
    if on && studio.runner.vault().exists {
        studio.vault.ask = Some(Ask::new(Why::Show));
        return;
    }
    show_now(studio, viewer, ctx, on);
}

pub(crate) fn show_now(studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context, on: bool) {
    studio.show_hidden = on;
    studio.runner.hide_new(on);
    studio.refresh_assets();
    if !on {
        clear(studio, viewer, ctx);
        studio.toasts.retain(|t| !t.hidden);
        studio.notes.retain(|t| !t.hidden);
        studio.notes_seen = studio.notes_seen.min(studio.notes.len());
        // Last: until here the files that are cleared away are still found.
        studio.runner.vault_close();
    }
    ctx.request_repaint();
}

/// Ctrl+H hides them again, from anywhere (a text box would take it as Backspace otherwise). It never shows them.
pub fn shortcut(studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context) {
    if studio.show_hidden && ctx.input_mut(|i| i.consume_key(egui::Modifiers::CTRL, egui::Key::H)) {
        show(studio, viewer, ctx, false);
    }
}

/// Hide one asset, or stop hiding it (the card's menu). To encrypt it, the password is asked for unless hidden assets
/// are shown; then it is encrypted (or taken out) when they are hidden again.
pub fn set(studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context, a: &Asset, hidden: bool) {
    let encrypted = studio.runner.vault().exists;
    if hidden && encrypted && !studio.show_hidden {
        studio.vault.ask = Some(Ask::new(Why::Hide(a.id.clone())));
        return;
    }
    set_now(studio, viewer, ctx, a, hidden);
    if encrypted {
        let what = if hidden { "It is encrypted" } else { "It leaves the encrypted folder" };
        studio.toast(format!("{what} when you hide the hidden assets again."), false);
    }
}

pub(crate) fn set_now(studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context, a: &Asset, hidden: bool) {
    // A record takes its songs along (docs/music-studio.md#records).
    let ids = match studio.runner.library().set_hidden_with_songs(&a.id, hidden) {
        Ok(ids) => ids,
        Err(e) => return studio.toast(format!("{e:#}"), true),
    };
    let goes = hidden && !studio.show_hidden;
    let with: Vec<Asset> = studio.assets.iter().filter(|x| ids.contains(&x.id)).cloned().collect();
    let open = goes && with.iter().any(|a| in_use(studio, a));
    // Marked here already, so the refresh doesn't report it as hidden by a run.
    for x in studio.assets.iter_mut().filter(|x| ids.contains(&x.id)) {
        x.hidden = hidden;
    }
    studio.refresh_assets();
    if !goes {
        return;
    }
    if open {
        clear(studio, viewer, ctx);
    }
    // Start over's Undo may still hold its words or files.
    studio.start_over = None;
    let about = |text: &str| with.iter().any(|a| text.contains(&a.id) || text.contains(&format!("\"{}\"", a.name)));
    studio.toasts.retain(|t| !about(&t.text));
    studio.notes.retain(|t| !about(&t.text));
    studio.notes_seen = studio.notes_seen.min(studio.notes.len());
    let what = if with.len() > 1 { "Hidden with its songs." } else { "Hidden." };
    studio.toast(format!("{what} The eye at the top of the Gallery shows hidden assets."), false);
}

/// Whether a studio has `a` open, or a tool still holds one of its files or its words.
fn in_use(studio: &Studio, a: &Asset) -> bool {
    let dir = studio.runner.library().dir(&a.id);
    let file = |p: &Path| p.starts_with(&dir);
    let id = |x: Option<&str>| x == Some(a.id.as_str());
    let words = |w: &str| !w.trim().is_empty() && [a.description.trim(), a.prompt.trim()].contains(&w.trim());
    let (p, m, v) = (&studio.pics, &studio.music, &studio.video);
    let shown = [&p.shown, &m.shown, &v.shown].into_iter().flatten().any(|(x, _)| *x == a.id);
    let sources = [&p.edit.source, &p.inpaint.source, &p.extend.source, &p.extract.source, &p.finish.source];
    let r = &m.records;
    let style = a.record.as_ref().is_some_and(|i| {
        !i.style.trim().is_empty() && [Some(&r.form.style), m.form.style.as_ref()].into_iter().flatten().any(|s| s.trim() == i.style.trim())
    });
    let film_in_use = id(v.films.open.as_deref())
        || v.films.info.clips.iter().any(|c| id(c.asset.as_deref()) || c.file.as_deref().is_some_and(file))
        || v.films.info.cast.iter().any(|r| id(r.asset.as_deref()) || file(&r.file))
        || words(&v.films.info.look)
        || words(&v.films.title)
        || words(&v.films.new_title)
        || v.films.renaming_track.as_ref().is_some_and(|(_, t)| words(t))
        || v.films.renaming_group.as_ref().is_some_and(|(_, t)| words(t));
    shown
        || style
        || film_in_use
        || m.player.state().file.as_deref().is_some_and(file)
        || m.separate.external.as_deref().is_some_and(file)
        || m.separate_mix.keys().any(|(id, _)| id == &a.id)
        || m.separate_tasks.iter().any(|t| t.source_asset.as_deref() == Some(a.id.as_str()))
        || m.voice.external_vocals.as_deref().is_some_and(file)
        || m.voice.external_voice.as_deref().is_some_and(file)
        || m.voice.import_file.as_deref().is_some_and(file)
        || id(m.voice.target_song_vocals.as_deref())
        || m.voice_tasks.iter().any(|t| t.source_asset.as_deref() == Some(a.id.as_str()))
        || words(&m.voice.design_name)
        || words(&m.voice.design_instruct)
        || words(&m.voice.design_text)
        || words(&m.voice.import_name)
        || words(&m.voice.import_text)
        || words(&m.voice.import_notes)
        || words(&m.voice.external_voice_text)
        || v.play.frames.as_ref().is_some_and(|f| file(&f.file))
        || [&r.open, &r.playing, &r.first_song, &m.form.record].into_iter().any(|x| id(x.as_deref()))
        || r.save.as_ref().is_some_and(|s| s.record == a.id)
        || m.renaming.as_ref().is_some_and(|(x, _)| *x == a.id)
        || v.renaming.as_ref().is_some_and(|(x, _)| *x == a.id)
        || studio.edit.as_ref().is_some_and(|e| e.asset == a.id || file(&e.picture) || file(&e.first))
        || studio.fix.as_ref().is_some_and(|f| f.asset == a.id || file(&f.model))
        || studio.straighten.as_ref().is_some_and(|s| s.asset == a.id || file(&s.model))
        || studio.merge_split.as_ref().is_some_and(|d| d.holds(&a.id))
        || studio.skin_forms.contains_key(&a.id)
        || studio.move_forms.contains_key(&a.id)
        || studio.prop_names.contains_key(&a.id)
        || m.form.draft.as_ref().is_some_and(|d| id(d.record.as_deref()))
        || id(studio.selected.as_deref())
        || sources.into_iter().flatten().any(|s| s.asset == a.id || id(s.into.as_deref()))
        || p.extracted.as_ref().is_some_and(|x| x.holds(&a.id))
        || id(p.compose.into.as_deref())
        || p.compose.pictures.iter().any(|(f, _)| file(f))
        || p.compose.draft.as_ref().is_some_and(|d| words(&d.sentence) || id(d.into.as_deref()) || d.pictures.iter().any(|(f, _)| file(f)))
        || p.edit.borrow.iter().any(|f| file(f))
        || v.edit.source.as_ref().is_some_and(|(x, _)| *x == a.id)
        || v.edit.pictures.iter().chain(&v.form.refs).any(|(f, _)| file(f))
        || [&v.form.start, &v.form.end, &studio.create.picture].into_iter().flatten().any(|f| file(f))
        || v.finish.music.as_ref().is_some_and(|(f, _)| file(f))
        || [&studio.create.description, &studio.gen_form.prompt, &p.form.prompt, &p.compose.sentence, &m.form.words, &v.form.words]
            .into_iter()
            .any(|w| words(w))
        || p.form.sketch.base.as_deref().is_some_and(file)
        || p.form.draft.as_ref().is_some_and(|d| words(&d.prompt) || d.sketch.base.as_deref().is_some_and(file))
        || p.style_form.import_sources.iter().any(|(f, aid, _)| file(f) || id(aid.as_deref()))
        || [
            &p.style_form.name,
            &p.style_form.description,
            &p.style_form.notes,
            &p.style_form.import_name,
            &p.style_form.import_description,
            &p.style_form.import_notes,
            &p.style_form.search,
            &p.style_form.add_ref_subject,
        ]
        .into_iter()
        .any(|w| words(w))
        || m.form.draft.as_ref().is_some_and(|d| words(&d.words))
        || m.form.lyrics_draft.as_ref().is_some_and(|d| words(&d.theme))
        || v.form.draft.as_ref().is_some_and(|d| words(&d.words))
}

/// Empty the tools of every studio, as at start: nothing typed, picked, marked or playing stays. The open tools and
/// tabs stay as they are, and so does the selected asset if it isn't hidden.
fn clear(studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context) {
    if let Some(h) = studio.helper.take().filter(|h| !h.done) {
        studio.runner.cancel(h.task);
    }
    for t in studio.pics.extract.searches() {
        studio.runner.cancel(t);
    }
    crate::fix::close(studio);
    let p = &studio.pics;
    studio.pics = PicState { tool: p.tool, tab: p.tab, ..PicState::new() };
    studio.pics.styles = studio.runner.list_styles(studio.show_hidden);
    let m = &mut studio.music;
    m.player.stop();
    m.waves.clear();
    (m.form, m.separate, m.voice, m.finish, m.shown, m.renaming) = Default::default();
    m.separate_mix.clear();
    m.separate_tasks.clear();
    m.voice_tasks.clear();
    m.voices = studio.runner.list_voices(studio.show_hidden);
    m.records = crate::music_studio::RecordsState::new();
    let v = &mut studio.video;
    v.play.stop();
    v.films = crate::video_studio::films::FilmsState::new();
    (v.form, v.edit, v.finish, v.shown, v.renaming, v.picking) = Default::default();
    studio.create = CreateForm::default();
    studio.gen_form = GenForm::new(&studio.runner.settings());
    studio.views_form.side_wording = None;
    studio.change_ask.clear();
    studio.change_look = None;
    studio.start_over = None;
    studio.skin_forms.clear();
    studio.move_forms.clear();
    studio.prop_names.clear();
    studio.game_forms.clear();
    studio.rig_any.clear();
    studio.rig_body.clear();
    studio.rig_from.clear();
    studio.move_picks.clear();
    studio.inputs.clear();
    studio.seeds.clear();
    studio.reports.clear();
    studio.lato_reach.clear();
    studio.skins.clear();
    studio.skin_blocked.clear();
    studio.rig_reports.clear();
    studio.rig_labels.clear();
    studio.move_reports.clear();
    studio.views_reports.clear();
    studio.model_details.clear();
    studio.split_reports.clear();
    studio.sheet_reports.clear();
    studio.meta.clear();
    (studio.edit, studio.straighten, studio.delete_ask, studio.merge_split, studio.file_pick, studio.image_preview) = Default::default();
    studio.gallery.clear_words();
    studio.gallery.clear_caches();
    crate::state::follow_recipes(studio, None);

    let lib = studio.runner.library();
    let gone: Vec<_> = studio.hidden.iter().map(|id| lib.dir(id)).collect();
    let found = lib.extract_work();
    let sketches = lib.sketch_work();
    let vault_styles = lib.vault_styles_root();
    studio.textures.retain(|(file, _), _| {
        !gone.iter().any(|d| file.starts_with(d))
            && !file.starts_with(&found)
            && !file.starts_with(&sketches)
            && !vault_styles.as_ref().is_some_and(|vs| file.starts_with(vs))
    });
    // Every text box's Undo still has the words.
    ctx.data_mut(|d| d.remove_by_type::<egui::text_edit::TextEditState>());

    if studio.selected_asset().is_none() {
        studio.selected = studio.assets.iter().find(|a| a.want.in_3d()).map(|a| a.id.clone());
    }
    viewer.show(None);
    viewer.clear_normals();
    viewer.compare = None;
    viewer.error = None;
    viewer.follow_step = None;
    viewer.follow_latest = true;
    studio.shown_for = None;
}

#[cfg(test)]
mod tests {
    use super::*;
    use artlab_core::Library;
    use artlab_core::plan::{Have, Step, Want};

    /// The whole way on a Library of its own: what is listed, what new work becomes, and what is left once they are hidden.
    #[test]
    fn nothing_hidden_is_left_in_sight() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib"));
        let pic = dir.path().join("p.png");
        image::RgbImage::new(8, 8).save(&pic).unwrap();
        let plain = lib.create(Have::Idea, Want::Picture, "a barrel", "a barrel", 1, vec![Step::Picture]).unwrap();
        let secret = lib.create(Have::Idea, Want::Picture, "a secret", "a secret", 1, vec![Step::Picture]).unwrap();
        lib.set_hidden(&secret.id, true).unwrap();

        let ctx = egui::Context::default();
        let mut viewer = ViewerState::default();
        let mut s = crate::state::tests::studio_in(dir.path());
        let ids = |s: &Studio| s.assets.iter().map(|a| a.id.clone()).collect::<Vec<_>>();
        assert_eq!(ids(&s), std::slice::from_ref(&plain.id));
        assert!(s.out_of_sight(Some(&secret.id)) && !s.out_of_sight(Some(&plain.id)));

        show(&mut s, &mut viewer, &ctx, true);
        assert_eq!(s.assets.len(), 2);
        let made = s.runner.import_picture(&pic).unwrap();
        assert!(made.hidden);
        s.refresh_assets();
        crate::image_studio::show_picture(&mut s, &made.id, None);
        s.selected = Some(secret.id.clone());
        s.pics.form.prompt = "words".into();
        s.pics.compose.pictures.push((lib.dir(&made.id).join("picture-1.png"), "p".into()));
        s.pics.extract.words = "words".into();
        s.pics.extract.behind = "words".into();
        s.pics.extract_tasks.push(77);
        s.video.form.words = "words".into();
        s.music.form.lyrics = "words".into();
        s.create.description = "words".into();
        s.gen_form.prompt = "words".into();
        s.gallery.search = "words".into();
        crate::fresh::start_over(&mut s, &ctx, crate::fresh::What::Inputs);
        s.create.description = "words".into();
        s.toast("about it", true);
        let text = egui::Id::new("a text box");
        ctx.data_mut(|d| d.insert_temp(text, egui::text_edit::TextEditState::default()));

        show(&mut s, &mut viewer, &ctx, false);
        assert_eq!(ids(&s), std::slice::from_ref(&plain.id));
        assert!(s.pics.shown.is_none() && s.pics.form.prompt.is_empty() && s.pics.compose.pictures.is_empty());
        assert!(s.pics.extract.words.is_empty() && s.pics.extract.behind.is_empty() && s.pics.extracted.is_none());
        // An Extract run that fails only now would name what it was taking out.
        let late = artlab_pipeline::Event {
            task: 77,
            label: artlab_pipeline::EXTRACTING.into(),
            asset: None,
            step: None,
            kind: artlab_pipeline::EventKind::Failed("Nothing is left of the secret".into()),
        };
        assert!(crate::image_studio::extract_event(&mut s, &late));
        s.pics.extract_tasks.push(77);
        assert!(!crate::image_studio::extract_event(&mut s, &late), "one of this form's is told");
        assert!(s.video.form.words.is_empty() && s.music.form.lyrics.is_empty());
        assert!(s.create.description.is_empty() && s.gen_form.prompt.is_empty() && s.gallery.search.is_empty());
        assert_eq!(s.selected.as_deref(), Some(plain.id.as_str()));
        assert!(s.toasts.is_empty() && s.notes.is_empty());
        assert!(s.start_over.is_none(), "Start over's Undo would bring them back");
        assert!(ctx.data(|d| d.get_temp::<egui::text_edit::TextEditState>(text)).is_none(), "Undo would bring the words back");
        assert!(!s.runner.import_picture(&pic).unwrap().hidden);

        // Hiding one asset: a tool that doesn't hold it keeps its words, one that does is emptied.
        s.refresh_assets();
        let other = s.assets.iter().find(|a| a.id != plain.id).unwrap().clone();
        s.pics.form.prompt = "mine".into();
        set(&mut s, &mut viewer, &ctx, &other, true);
        assert_eq!((ids(&s), s.pics.form.prompt.as_str()), (vec![plain.id.clone()], "mine"));
        crate::image_studio::show_picture(&mut s, &plain.id, None);
        set(&mut s, &mut viewer, &ctx, &plain, true);
        assert!(s.assets.is_empty() && s.pics.form.prompt.is_empty() && s.selected.is_none());

        // A run on an asset that wasn't hidden, while hidden ones are shown, hides it and says so.
        lib.set_hidden(&plain.id, false).unwrap();
        show(&mut s, &mut viewer, &ctx, true);
        let mut a = lib.load(&plain.id).unwrap();
        s.runner.library().set_step(&mut a, Step::Picture, artlab_core::StepState::Cancelled, None, None).unwrap();
        s.refresh_assets();
        assert!(lib.load(&plain.id).unwrap().hidden);
        assert!(s.toasts.iter().any(|t| t.text.contains("a barrel")));
    }
}
