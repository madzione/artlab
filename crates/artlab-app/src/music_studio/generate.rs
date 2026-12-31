//! Music › Generate (docs/music-studio.md): music from a description, instrumental or a song with lyrics, made by ACE Music
//! V1 Flash through audio.cpp. One press is one or more tries: one music asset, each try a version, seeds in a row.

use artlab_core::plan::Step;
use artlab_core::records::{Joined, RecordInfo, join_words};
use artlab_core::{Asset, AssetId};
use artlab_engines::audiocpp::{self, MAX_SECONDS, MIN_SECONDS};
use artlab_engines::catalog::AUDIOCPP;
use artlab_pipeline::{MUSIC_LANGUAGES, MusicBrief, MusicJob, MusicSampler, RecordBrief, WordsJob, WordsTask};
use bevy_egui::egui;
use egui::RichText;

use crate::fresh::What;
use crate::state::{HelperFor, Studio};
use crate::theme::{self, ACCENT, BG, LINE, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::ui::random_seed;

/// Starting points for music styles (a chip fills the description).
pub const STARTERS: [(&str, &str); 6] = [
    ("Indie Rock", "upbeat indie rock, jangly electric guitars, driving bassline, crisp acoustic drums, bright and anthemic, 128 BPM"),
    ("Pop", "modern synth-pop, catchy electric piano hook, tight funky bass, punchy drums, shimmering pads, polished and upbeat, 118 BPM"),
    ("Hip Hop", "mellow boom-bap hip hop, warm Rhodes electric piano, jazzy guitar chords, swinging snare, deep bassline, 88 BPM"),
    (
        "Jazz",
        "late-night cool jazz quartet, smoky tenor saxophone, walking upright bass, brushed drums, rich piano voicings, relaxed swing, 98 BPM",
    ),
    (
        "Folk",
        "intimate acoustic folk, fingerpicked steel-string guitar, warm cello harmonies, soft brushed snare, heartfelt and organic, 92 BPM",
    ),
    (
        "Electronic",
        "melodic deep house, warm analog synth chords, four-on-the-floor kick, rolling bassline, crisp hi-hats, uplifting groove, 124 BPM",
    ),
];

/// Tracks helper-written (or loaded) lyrics so clicking "Write lyrics" again writes a fresh take from the user's
/// original theme instead of locking in the previous draft word-for-word.
#[derive(Clone, Default)]
pub struct LyricsDraft {
    /// The user's original theme or lines before the helper wrote into the box (empty if started blank).
    pub theme: String,
    /// The exact lyrics text last produced or loaded; if the user edits `GenerateForm::lyrics`, this stops matching.
    pub generated: String,
    /// Earlier drafts from this sequence, passed to the helper so it avoids repeating them.
    pub avoid: Vec<String>,
}

/// Section tags the lyrics box offers (ACE Music reads them as song structure).
pub const SECTIONS: [&str; 6] = ["Intro", "Verse", "Pre-Chorus", "Chorus", "Bridge", "Outro"];

/// Length presets, seconds.
pub const LENGTHS: [(f32, &str); 4] = [(30.0, "0:30"), (60.0, "1:00"), (120.0, "2:00"), (180.0, "3:00")];

#[derive(Clone)]
pub struct GenerateForm {
    /// New versions of the song in the player (true), or a new song (false).
    pub as_version: bool,
    /// A new song's name (empty: from the description).
    pub name: String,
    /// The record it is for (docs/music-studio.md#records); `words` are then what is the song's own beside the record's artist style.
    pub record: Option<AssetId>,
    /// The artist style of the version the form was filled from, where the record has another one now.
    pub style: Option<String>,
    pub joined: Joined,
    /// What the helper made of style and words, and what it made it from (style, words, sung or not).
    pub blend: String,
    pub blend_of: (String, String, bool),
    /// The blend is open for changes.
    pub blend_open: bool,
    pub words: String,
    pub vocals: bool,
    pub lyrics: String,
    /// Tracks helper-written or loaded lyrics so pressing "Write lyrics" again produces a fresh draft.
    pub lyrics_draft: Option<LyricsDraft>,
    pub language: String,
    pub seconds: f32,
    pub tries: u32,
    pub fixed_seed: bool,
    pub seed: u64,
    pub steps: u32,
    pub sampler: MusicSampler,
    pub loop_depth: u32,
    pub score: bool,
    /// The player's song and version (as `MusicState::shown` names them) the form was last filled from: with New
    /// version the form follows the player, so picking another song or version loads its settings.
    pub loaded: Option<(String, Option<usize>)>,
    /// A New song draft put aside on switching to New version (words typed but not made yet); back on New song it
    /// returns, else New song starts empty.
    pub draft: Option<Box<GenerateForm>>,
}

impl Default for GenerateForm {
    fn default() -> Self {
        Self {
            as_version: false,
            name: String::new(),
            record: None,
            style: None,
            joined: Joined::default(),
            blend: String::new(),
            blend_of: Default::default(),
            blend_open: false,
            words: String::new(),
            vocals: false,
            lyrics: String::new(),
            lyrics_draft: None,
            language: "auto".into(),
            seconds: 30.0,
            tries: 1,
            fixed_seed: false,
            seed: 42,
            steps: audiocpp::STEPS,
            sampler: MusicSampler::Ab3,
            loop_depth: audiocpp::LOOP_DEPTH,
            score: false,
            loaded: None,
            draft: None,
        }
    }
}

impl GenerateForm {
    /// An empty form with the set in use's steps.
    pub(crate) fn fresh(studio: &Studio) -> Self {
        let mut f = Self::default();
        f.follow(&studio.recipe(artlab_core::settings::SetModel::AceMusic));
        f
    }

    /// Steps as the set's recipe says.
    pub(crate) fn follow(&mut self, r: &artlab_core::settings::Recipe) {
        self.steps = r.standard.run_steps().unwrap_or(artlab_pipeline::MUSIC_STEPS);
    }

    /// Start over (docs/studio-ui.md#start-over): the name, words and lyrics go (for a new song), the settings become `fresh`'s, or both.
    /// Lyrics that stay keep their box open.
    pub(crate) fn start_over(&mut self, what: What, fresh: Self) {
        let old = self.clone();
        *self = match what {
            What::All => fresh,
            What::Inputs => Self {
                as_version: false,
                name: String::new(),
                // The record stays: the next song for it is one click away.
                style: None,
                blend: String::new(),
                blend_of: Default::default(),
                blend_open: false,
                words: String::new(),
                lyrics: String::new(),
                lyrics_draft: None,
                loaded: None,
                draft: None,
                ..old
            },
            What::Settings => {
                let keep_lyrics = old.vocals && !old.lyrics.trim().is_empty();
                Self {
                    as_version: old.as_version,
                    name: old.name,
                    record: old.record,
                    style: old.style,
                    joined: old.joined,
                    blend: old.blend,
                    blend_of: old.blend_of,
                    words: old.words,
                    vocals: keep_lyrics,
                    lyrics: old.lyrics,
                    lyrics_draft: keep_lyrics.then_some(old.lyrics_draft).flatten(),
                    loaded: old.loaded,
                    draft: old.draft,
                    ..fresh
                }
            }
        };
    }

    /// The job for one try from `seed`, on `record` as it is.
    fn job_on(&self, seed: u64, record: Option<&RecordInfo>) -> MusicJob {
        let job = self.job(seed);
        let (Some(id), Some(info)) = (&self.record, record) else { return job };
        let style = self.style.clone().unwrap_or_else(|| info.style.clone());
        let info = RecordInfo { style, joined: self.joined, ..info.clone() };
        let mut job = job.on_record(id, &info, &self.words);
        if job.blends() && self.blend_fits(&info.style) {
            job.words = self.blend.trim().to_string();
        }
        job
    }

    /// Whether the blend was made from the style and words there are now.
    fn blend_fits(&self, style: &str) -> bool {
        !self.blend.trim().is_empty() && self.blend_of == self.blend_key(style)
    }

    fn blend_key(&self, style: &str) -> (String, String, bool) {
        (style.trim().to_string(), self.words.trim().to_string(), self.vocals)
    }

    /// The job for one try from `seed`, for no record.
    pub fn job(&self, seed: u64) -> MusicJob {
        MusicJob {
            words: self.words.trim().to_string(),
            lyrics: if self.vocals { self.lyrics.trim().to_string() } else { String::new() },
            seconds: self.seconds.clamp(MIN_SECONDS, MAX_SECONDS),
            language: self.language.clone(),
            seed: Some(seed),
            steps: self.steps,
            sampler: self.sampler,
            loop_depth: self.loop_depth,
            score: self.score,
            ..Default::default()
        }
    }

    /// Fill the form from a version's job (New version, Use these settings, More like this).
    pub fn take(&mut self, job: &MusicJob) {
        self.words = job.own_words().to_string();
        self.vocals = !job.instrumental();
        self.record = job.record.as_ref().map(|r| r.id.clone());
        self.style = job.record.as_ref().map(|r| r.style.clone());
        self.joined = job.record.as_ref().map(|r| r.joined).unwrap_or_default();
        self.blend_open = false;
        if self.joined == Joined::Blended && !job.words.trim().is_empty() {
            self.blend = job.words.clone();
            self.blend_of = self.blend_key(&self.style.clone().unwrap_or_default());
        } else {
            self.blend.clear();
        }
        self.lyrics = job.lyrics.clone();
        self.lyrics_draft =
            (!job.lyrics.trim().is_empty()).then(|| LyricsDraft { theme: String::new(), generated: job.lyrics.clone(), avoid: Vec::new() });
        self.language = job.language.clone();
        self.seconds = job.seconds;
        self.steps = job.steps;
        self.sampler = job.sampler;
        self.loop_depth = job.loop_depth;
        self.score = job.score;
        if let Some(s) = job.seed {
            self.seed = s;
        }
    }

    /// Lyrics asked for but none written.
    fn missing_lyrics(&self) -> bool {
        self.vocals && self.lyrics.trim().is_empty()
    }

    /// Whether the lyrics box currently holds an unedited helper-written (or loaded) draft.
    pub fn lyrics_is_draft(&self) -> bool {
        self.lyrics_draft.as_ref().is_some_and(|d| d.generated == self.lyrics)
    }

    /// What "Write lyrics" sends as `(theme_or_lines, avoid_lyrics)`: when the box holds an unedited previous draft,
    /// reuse the original theme and pass prior drafts to avoid instead of locking the previous lyrics in word-for-word.
    pub fn lyrics_request(&self) -> (String, Vec<String>) {
        if let Some(d) = self.lyrics_draft.as_ref().filter(|d| d.generated == self.lyrics) {
            let mut avoid = d.avoid.clone();
            if !d.generated.trim().is_empty() && !avoid.iter().any(|x| x == &d.generated) {
                avoid.push(d.generated.clone());
            }
            if avoid.len() > 3 {
                avoid.drain(..avoid.len() - 3);
            }
            (d.theme.clone(), avoid)
        } else {
            (self.lyrics.clone(), Vec::new())
        }
    }

    /// Remember that `generated` was written by the helper over `before`.
    pub fn record_generated_lyrics(&mut self, before: &str, generated: &str) {
        if let Some(d) = self.lyrics_draft.as_mut().filter(|d| d.generated == before) {
            if !before.trim().is_empty() && !d.avoid.iter().any(|x| x == before) {
                d.avoid.push(before.to_string());
                if d.avoid.len() > 3 {
                    d.avoid.drain(..d.avoid.len() - 3);
                }
            }
            d.generated = generated.to_string();
        } else {
            self.lyrics_draft = Some(LyricsDraft { theme: before.to_string(), generated: generated.to_string(), avoid: Vec::new() });
        }
    }

    /// Keep `lyrics_draft` consistent when Undo restores `restored`.
    pub fn undo_lyrics_draft(&mut self, restored: &str) {
        let Some(d) = self.lyrics_draft.as_mut() else { return };
        if restored == d.theme {
            self.lyrics_draft = None;
        } else if d.avoid.last().is_some_and(|prev| prev == restored) {
            d.avoid.pop();
            d.generated = restored.to_string();
        } else {
            self.lyrics_draft = None;
        }
    }
}

pub(crate) fn ready(studio: &Studio) -> bool {
    studio.ready(AUDIOCPP.id) && studio.set_ready(artlab_core::settings::SetModel::AceMusic)
}

pub(super) fn panel(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let ctx = ctx.clone();
    theme::workspace_panel(
        ui,
        studio,
        icon::SPARKLE,
        "Generate",
        "Music from a description, made by ACE Music V1 Flash on this machine (audio.cpp, Vulkan). Each press makes one or more tries: one piece in the Gallery with a version per seed.",
        |ui, s| form(ui, s, &ctx),
        footer,
    );
}

fn form(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    if !ready(studio) {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            let what =
                if studio.ready(AUDIOCPP.id) { "ACE Music V1 Flash isn't set up" } else { "audio.cpp is missing from this copy of artlab" };
            ui.label(RichText::new(format!("{}  {what}", icon::WARNING)).color(*WARN));
            ui.label(theme::weak("Music needs ACE Music V1 Flash: download it in Setup › Music, or choose a file of your own there."));
            if theme::link(ui, icon::GEAR_SIX, "Open Setup", true).clicked() {
                crate::ui::open_setup(studio);
            }
        });
        ui.add_space(6.0);
    }
    crate::setup::chip(ui, studio, artlab_core::settings::SetModel::AceMusic);
    record(ui, studio, ctx);
    ui.add_space(6.0);
    song(ui, studio);
    let on = picked(studio);
    let f = &mut studio.music.form;
    ui.add_space(6.0);
    if on.is_some() {
        theme::section(ui, "This song");
        theme::text_box(ui, &mut f.words, "What is its own: e.g. a slow ballad at 72 BPM, felt piano and a distant choir, no drums", 4);
    } else {
        theme::section(ui, "Description");
        theme::text_box(
            ui,
            &mut f.words,
            "e.g. warm indie rock in D major, jangly electric guitars, driving bass, crisp drums, 124 BPM, nostalgic",
            4,
        );
        ui.horizontal_wrapped(|ui| {
            for (name, words) in STARTERS {
                if theme::chip(ui, name, f.words == words).on_hover_text(words).clicked() {
                    f.words = words.to_string();
                }
            }
        });
        ui.label(theme::weak("Genre, instruments, mood, tempo (BPM), key and voice describe it best."));
    }
    crate::image_studio::helper_row(ui, studio, ctx, HelperFor::MusicWords);
    if let Some((a, info)) = &on {
        with_style(ui, studio, a, info);
    }
    let f = &mut studio.music.form;

    ui.add_space(6.0);
    theme::section(ui, "Vocals");
    theme::segmented(ui, &mut f.vocals, &[(false, "Instrumental", "no singing"), (true, "With vocals", "your lyrics")]);
    if f.vocals {
        ui.add_space(4.0);
        theme::text_box(ui, &mut f.lyrics, "[Verse]\nTwo coffee cups left on the windowsill\n[Chorus]\n…", 7);
        ui.horizontal_wrapped(|ui| {
            for s in SECTIONS {
                if theme::chip(ui, &format!("[{s}]"), false).on_hover_text("Add this section at the end").clicked() {
                    if !f.lyrics.is_empty() && !f.lyrics.ends_with('\n') {
                        f.lyrics.push('\n');
                    }
                    f.lyrics.push_str(&format!("[{s}]\n"));
                }
            }
        });
        fit_note(ui, &studio.music.form);
        crate::image_studio::helper_row(ui, studio, ctx, HelperFor::Lyrics);
        let f = &mut studio.music.form;
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Language").color(*TEXT));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let shown = if f.language == "auto" { "Detect".to_string() } else { audiocpp::language_name(&f.language).to_string() };
                egui::ComboBox::from_id_salt("music-language").selected_text(shown).width(150.0).show_ui(ui, |ui| {
                    ui.selectable_value(&mut f.language, "auto".to_string(), "Detect");
                    for (code, name) in MUSIC_LANGUAGES {
                        ui.selectable_value(&mut f.language, code.to_string(), name);
                    }
                });
            });
        });
        if f.missing_lyrics() {
            ui.label(RichText::new("Write the lyrics, or pick Instrumental.").size(11.5).color(*WARN));
        }
    }

    let f = &mut studio.music.form;
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        theme::section(ui, "Length");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add(
                egui::DragValue::new(&mut f.seconds)
                    .range(MIN_SECONDS..=MAX_SECONDS)
                    .speed(1.0)
                    .custom_formatter(|v, _| artlab_pipeline::music::clock(v))
                    .custom_parser(parse_clock),
            )
            .on_hover_text("5 s to 10 min; drag, or type 1:30");
        });
    });
    ui.horizontal_wrapped(|ui| {
        for (secs, label) in LENGTHS {
            if theme::chip(ui, label, (f.seconds - secs).abs() < 0.5).clicked() {
                f.seconds = secs;
            }
        }
    });

    ui.add_space(6.0);
    let tw = theme::tile_width(ui, 2);
    ui.horizontal(|ui| {
        theme::tile(ui, tw, "Tries", |ui| theme::stepper(ui, &mut f.tries, 1..=4));
        theme::tile(ui, tw, "Seed", |ui| {
            ui.horizontal(|ui| {
                if f.fixed_seed {
                    ui.add(egui::DragValue::new(&mut f.seed).range(0..=u32::MAX as u64));
                } else {
                    ui.label(RichText::new("random").font(theme::medium(13.0)));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let hint = if f.fixed_seed { "Pick seeds at random" } else { "Start from a seed you choose" };
                    let colour = if f.fixed_seed { *TEXT3 } else { *ACCENT };
                    if ui.add(egui::Button::new(RichText::new(icon::SHUFFLE).color(colour)).frame(false)).on_hover_text(hint).clicked() {
                        f.fixed_seed = !f.fixed_seed;
                    }
                });
            });
        });
    });

    if theme::fold(ui, "music-gen-adv", "Advanced", false) {
        let f = &mut studio.music.form;
        let mut s = f.steps as f32;
        if theme::slider_row(ui, "Steps", &format!("{}", f.steps), &mut s, 8.0..=30.0).changed() {
            f.steps = s.round() as u32;
        }
        ui.label(theme::weak("The flow steps that turn the plan into sound. Flash is made for 15; more is slower, rarely better."));
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Sampler").color(*TEXT));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                theme::segmented(ui, &mut f.sampler, &[(MusicSampler::Ab3, "AB3", ""), (MusicSampler::Euler, "Euler", "")]);
            });
        });
        ui.add_space(4.0);
        let mut d = f.loop_depth as f32;
        if theme::slider_row(ui, "Plan depth", &format!("{}", f.loop_depth), &mut d, 1.0..=3.0).changed() {
            f.loop_depth = d.round() as u32;
        }
        ui.label(theme::weak("How carefully the song's plan is worked out before it is made (ACE Music's loop depth, 2 by default)."));
        ui.add_space(4.0);
        theme::toggle_row(ui, &mut f.score, "Score the result", "ACE Music rates its own try (shown in the record)", true);
    }
}

/// The record picked, if it is in sight.
pub(crate) fn picked(studio: &Studio) -> Option<(Asset, RecordInfo)> {
    let id = studio.music.form.record.as_ref()?;
    let a = studio.assets.iter().find(|a| &a.id == id)?;
    Some((a.clone(), a.record.clone()?))
}

/// The artist style the song is made with, on the record picked.
pub(crate) fn style(studio: &Studio) -> Option<String> {
    let (_, info) = picked(studio)?;
    Some(studio.music.form.style.clone().unwrap_or(info.style)).filter(|s| !s.trim().is_empty())
}

/// What ACE Music would read, as far as it is known: the words, with a record's style joined to them.
pub(crate) fn read_by_model(studio: &Studio, vocals: bool) -> String {
    let f = &studio.music.form;
    match style(studio) {
        Some(s) if f.joined == Joined::Blended && f.blend_fits(&s) => f.blend.trim().to_string(),
        Some(s) => join_words(&s, &f.words, vocals),
        None => f.words.trim().to_string(),
    }
}

/// Pick a record (or none) for the song in the form.
fn pick(studio: &mut Studio, id: Option<AssetId>) {
    let joined = id.as_ref().and_then(|id| studio.assets.iter().find(|a| &a.id == id)).and_then(|a| a.record.as_ref()).map(|r| r.joined);
    let f = &mut studio.music.form;
    (f.record, f.style, f.joined, f.blend_open) = (id, None, joined.unwrap_or_default(), false);
    f.blend.clear();
}

/// New song on `record` (its page, a Gallery card).
pub(crate) fn new_on(studio: &mut Studio, record: &str) {
    let f = &studio.music.form;
    if f.as_version || !f.words.trim().is_empty() && f.record.as_deref() != Some(record) {
        to_new(studio);
    }
    pick(studio, Some(record.to_string()));
}

/// RECORD: which one the song is for.
fn record(ui: &mut egui::Ui, studio: &mut Studio, ctx: &egui::Context) {
    let on = picked(studio);
    if on.is_none() && studio.music.form.record.is_some() {
        // Deleted, or hidden since.
        pick(studio, None);
    }
    if on.is_none() && super::all_records(studio).next().is_none() {
        return;
    }
    ui.add_space(6.0);
    let mut none = false;
    ui.horizontal(|ui| {
        theme::section(ui, "Record");
        if on.is_some() {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                none = theme::link(ui, icon::X, "No record", true).clicked();
            });
        }
    });
    let (r, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 46.0), egui::Sense::click());
    ui.painter().rect_filled(r, 10, if resp.hovered() { *theme::CARD_HI } else { *theme::CARD });
    if let Some((a, info)) = &on {
        let cover = super::cover_of(studio, a);
        let cr = egui::Rect::from_min_size(r.min + egui::vec2(7.0, 7.0), egui::vec2(32.0, 32.0));
        super::cover_in(ui, studio, ctx, cover.as_ref(), cr, 128);
        let p = ui.painter();
        let x = r.min.x + 50.0;
        let name = crate::ui::truncate(&a.name, 28);
        p.text(egui::pos2(x, r.min.y + 15.0), egui::Align2::LEFT_CENTER, name, theme::semibold(13.5), *TEXT);
        let song = target(studio).map(|t| t.0).and_then(|id| info.songs.iter().position(|s| s.id() == Some(&id)));
        let place = match song {
            Some(i) => format!("song {}", i + 1),
            None => format!("this will be song {}", info.songs.len() + 1),
        };
        let by = if info.artist.is_empty() { String::new() } else { format!("{} · ", crate::ui::truncate(&info.artist, 18)) };
        p.text(egui::pos2(x, r.min.y + 32.0), egui::Align2::LEFT_CENTER, format!("{by}{place}"), egui::FontId::proportional(11.5), *TEXT3);
    } else {
        let p = ui.painter();
        p.text(egui::pos2(r.min.x + 14.0, r.center().y), egui::Align2::LEFT_CENTER, "No record", egui::FontId::proportional(13.5), *TEXT2);
    }
    ui.painter().text(
        egui::pos2(r.max.x - 12.0, r.center().y),
        egui::Align2::RIGHT_CENTER,
        icon::CARET_DOWN,
        egui::FontId::proportional(12.0),
        *TEXT3,
    );
    let resp = resp.on_hover_text("The song goes on this record and starts from its artist style");
    let id = on.as_ref().map(|(a, _)| a.id.clone());
    if let Some(to) = super::records::menu(studio, ctx, &resp, id.as_deref(), Some("No record")) {
        pick(studio, to);
    } else if none {
        pick(studio, None);
    }
}

/// WITH THE ARTIST STYLE: as written or blended by the helper, and what ACE Music reads.
fn with_style(ui: &mut egui::Ui, studio: &mut Studio, a: &Asset, info: &RecordInfo) {
    ui.add_space(6.0);
    theme::section(ui, "With the artist style");
    if studio.music.form.style.as_ref().is_some_and(|s| s.trim() == info.style.trim()) {
        studio.music.form.style = None;
    }
    let Some(style) = style(studio) else {
        ui.label(theme::weak("This record has no artist style yet, so ACE Music reads only the words above."));
        if theme::link(ui, icon::PENCIL_SIMPLE, "Write one on its page", true).clicked() {
            super::show_record(studio, &a.id);
        }
        return;
    };
    if studio.music.form.style.is_some() {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("This version was made with an older artist style, which is used here too.").size(11.5).color(*WARN));
            if theme::link(ui, "", "Take the record's style as it is now", true).clicked() {
                studio.music.form.style = None;
            }
        });
        ui.add_space(4.0);
    }
    let f = &mut studio.music.form;
    let ways = [(Joined::AsWritten, "As written", "style, then song"), (Joined::Blended, "Blended", "the helper joins them")];
    if theme::segmented(ui, &mut f.joined, &ways) {
        // Remembered for the record's next song, whoever makes it.
        let joined = f.joined;
        f.blend_open = false;
        super::records::change(studio, &a.id, |r| {
            r.joined = joined;
            Ok(())
        });
    }
    ui.add_space(4.0);
    let f = &studio.music.form;
    let blended = f.joined == Joined::Blended;
    let fits = f.blend_fits(&style);
    let running = studio.helper.as_ref().filter(|h| !h.done && h.target == HelperFor::Blend).map(|h| h.task);
    let busy = studio.helper.as_ref().is_some_and(|h| !h.done);
    let ready = crate::image_studio::helper_ready(studio);
    let has = !f.words.trim().is_empty();
    let mut ask = false;
    egui::Frame::new().fill(*BG).stroke(egui::Stroke::new(1.0, *LINE)).corner_radius(10).inner_margin(egui::Margin::symmetric(11, 9)).show(
        ui,
        |ui| {
            ui.set_width(ui.available_width());
            ui.label(theme::weak("What ACE Music reads"));
            if blended && (fits || studio.music.form.blend_open) {
                if studio.music.form.blend_open {
                    ui.add(
                        egui::TextEdit::multiline(&mut studio.music.form.blend)
                            .desired_rows(5)
                            .desired_width(f32::INFINITY)
                            .font(egui::FontId::proportional(12.5)),
                    );
                    // It is the person's text now, for the words there are.
                    let key = studio.music.form.blend_key(&style);
                    studio.music.form.blend_of = key;
                } else {
                    ui.add(egui::Label::new(RichText::new(studio.music.form.blend.trim()).size(12.5).color(*TEXT2)).wrap());
                }
            } else if blended {
                let text = if !ready {
                    "Blending needs the prompt helper (Setup)."
                } else if studio.music.form.blend.trim().is_empty() {
                    "The helper makes one description of both when the song is made; where they disagree, the song wins."
                } else {
                    "The words changed: the helper blends them again when the song is made."
                };
                ui.add(egui::Label::new(RichText::new(text).size(12.5).color(*TEXT3)).wrap());
            } else {
                let f = &studio.music.form;
                let text = join_words(&style, &f.words, f.vocals);
                ui.add(egui::Label::new(RichText::new(text).size(12.5).color(*TEXT2)).wrap());
            }
            if !blended {
                return;
            }
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                if let Some(t) = running {
                    ui.add(egui::Spinner::new().size(12.0).color(*ACCENT));
                    ui.label(RichText::new("Blending …").size(12.5).color(*ACCENT));
                    if theme::link(ui, icon::X, "Stop", true).clicked() {
                        studio.runner.cancel(t);
                    }
                    return;
                }
                let f = &mut studio.music.form;
                if fits || f.blend_open {
                    let (glyph, text) = if f.blend_open { (icon::CHECK, "Done") } else { (icon::PENCIL_SIMPLE, "Edit") };
                    if theme::link(ui, glyph, text, true).clicked() {
                        f.blend_open = !f.blend_open;
                    }
                }
                let text = if fits { "Blend again" } else { "Blend now" };
                let hint = format!(
                    "One description of the artist style and this song, to read and change before the run ({})",
                    crate::ui::about(studio.runner.estimate_words(WordsTask::Blend).seconds)
                );
                ask = theme::link(ui, icon::ARROWS_CLOCKWISE, text, ready && has && !busy).on_hover_text(hint).clicked();
                crate::image_studio::wording_menu(ui, studio, HelperFor::Blend);
            });
        },
    );
    if ask {
        let f = &mut studio.music.form;
        f.blend_open = false;
        f.blend_of = f.blend_key(&style);
        let job = WordsJob {
            task: WordsTask::Blend,
            text: f.words.trim().to_string(),
            music: Some(MusicBrief { vocals: f.vocals, seconds: f.seconds, ..Default::default() }),
            record: Some(RecordBrief { style, ..Default::default() }),
            ..Default::default()
        };
        // Shown as fitting only once the answer is there.
        f.blend.clear();
        crate::image_studio::ask_helper(studio, HelperFor::Blend, job);
    }
}

/// The song a press adds versions to: the one in the player, when New version is picked.
pub(super) fn target(studio: &Studio) -> Option<(String, String)> {
    if !studio.music.form.as_version {
        return None;
    }
    super::shown(studio).map(|(a, _)| (a.id, a.name))
}

/// SONG: a new song (with an optional name), or new versions of the one in the player: changed words or lyrics are
/// still the same song. New version fills the form from the version in the player (and follows it when another one
/// is picked); New song starts empty (or with the draft put aside).
fn song(ui: &mut egui::Ui, studio: &mut Studio) {
    let open = super::shown(studio);
    theme::section(ui, "Song");
    let f = &mut studio.music.form;
    if open.is_none() {
        f.as_version = false;
    }
    let switched = theme::segmented_enabled(
        ui,
        &mut f.as_version,
        &[(false, "New song", "its own card"), (true, "New version", "of the open song")],
        &|v| (v && open.is_none()).then_some("Open a song first: its new versions go with it"),
    );
    if switched {
        if studio.music.form.as_version {
            studio.music.form.as_version = false;
            to_version(studio, true);
        } else {
            to_new(studio);
        }
    } else if studio.music.form.as_version && studio.music.form.loaded != studio.music.shown {
        load_shown(studio);
    }
    ui.add_space(4.0);
    let f = &mut studio.music.form;
    match (&open, f.as_version) {
        (Some((a, file)), true) => {
            let from = file.as_ref().map_or(String::new(), |(i, _)| {
                let n = a.step(Step::Music).map_or(i + 1, |s| s.number(*i));
                format!(" Filled in from v{n}: change the words or lyrics.")
            });
            ui.label(theme::weak(format!("Adds versions to “{}”.{from}", crate::ui::truncate(&a.name, 40))));
        }
        _ => {
            theme::text_line(ui, &mut f.name, "Name (optional; else the description)");
        }
    }
}

/// The job of the version in the player, if it has one.
fn shown_job(studio: &Studio) -> Option<MusicJob> {
    let (_, file) = super::shown(studio)?;
    let rec = artlab_pipeline::music::origin_record(&file?.1)?;
    MusicJob::from_record(&rec.settings)
}

/// Fill the form from the version in the player (the seed mode stays as it is).
fn load_shown(studio: &mut Studio) {
    if let Some(job) = shown_job(studio) {
        crate::setup::restore_set(studio, artlab_core::settings::SetModel::AceMusic, job.set.as_deref());
        studio.music.form.take(&job);
        let f = &mut studio.music.form;
        if f.record.is_some() && !studio.assets.iter().any(|a| Some(&a.id) == f.record.as_ref() && a.record.is_some()) {
            // Its record is gone: the whole description stays.
            (f.record, f.style, f.words) = (None, None, job.words.clone());
        }
    }
    studio.music.form.loaded = studio.music.shown.clone();
}

/// New version, with the form filled from the version in the player and its seed (`same_seed`: change the words and
/// hear the same take; else new seeds). Words typed for a new song and not made yet are put aside first.
pub(super) fn to_version(studio: &mut Studio, same_seed: bool) {
    let f = &mut studio.music.form;
    if !f.as_version {
        let made = shown_job(studio).map(|j| j.words);
        let f = &mut studio.music.form;
        if !f.words.trim().is_empty() && made.as_deref() != Some(f.words.trim()) {
            f.draft = Some(Box::new(GenerateForm { draft: None, loaded: None, ..f.clone() }));
        }
    }
    load_shown(studio);
    let f = &mut studio.music.form;
    f.as_version = true;
    f.fixed_seed = same_seed;
}

/// New song: the draft put aside, else an empty form.
fn to_new(studio: &mut Studio) {
    let draft = studio.music.form.draft.take();
    let record = studio.music.form.record.clone();
    let fresh = draft.is_none();
    studio.music.form = draft.map_or_else(|| GenerateForm::fresh(studio), |d| *d);
    if fresh && record.is_some() {
        pick(studio, record);
    }
    studio.music.form.as_version = false;
}

/// Under the lyrics: how many sung lines there are, and about how many fit the length.
fn fit_note(ui: &mut egui::Ui, f: &GenerateForm) {
    let now = artlab_pipeline::words::count_sung(&f.lyrics);
    if now == 0 {
        return;
    }
    let fits = artlab_pipeline::words::sung_lines(f.seconds);
    let len = artlab_pipeline::music::clock(f.seconds as f64);
    let (text, colour) = if now as f32 > fits as f32 * 1.25 {
        (format!("{now} sung lines · about {fits} fit {len}: the song may end first (Shorten, or make it longer)"), *WARN)
    } else if (now as f32) < fits as f32 * 0.6 {
        (format!("{now} sung lines · about {fits} fit {len}: the music may run on after them (Extend)"), *TEXT3)
    } else {
        (format!("{now} sung lines · about {fits} fit {len}"), *TEXT3)
    };
    ui.add(egui::Label::new(RichText::new(text).size(11.5).color(colour)).wrap());
}

/// "1:30" or "90" → seconds.
pub(super) fn parse_clock(s: &str) -> Option<f64> {
    let s = s.trim();
    match s.split_once(':') {
        Some((m, sec)) => Some(m.trim().parse::<f64>().ok()? * 60.0 + sec.trim().parse::<f64>().ok()?),
        None => s.trim_end_matches('s').trim().parse().ok(),
    }
}

fn footer(ui: &mut egui::Ui, studio: &mut Studio) {
    let f = &studio.music.form;
    let n = f.tries;
    let kind = if f.vocals { "song" } else { "instrumental" };
    let len = artlab_pipeline::music::clock(f.seconds as f64);
    let note = if f.fixed_seed {
        format!("{n} × {len} {kind} · seeds {} – {}", f.seed, f.seed + n as u64 - 1)
    } else {
        format!("{n} × {len} {kind} · random seeds")
    };
    let note = match target(studio) {
        Some((_, name)) => format!("{note} · versions of “{}”", crate::ui::truncate(&name, 24)),
        None => match picked(studio) {
            Some((a, info)) => format!("{note} · song {} of “{}”", info.songs.len() + 1, crate::ui::truncate(&a.name, 20)),
            None => note,
        },
    };
    crate::ws::footer_note(ui, &note);
    ui.add_space(4.0);
    let on = picked(studio).map(|p| p.1);
    let f = &studio.music.form;
    let job = f.job_on(0, on.as_ref());
    let mut est = studio.runner.estimate_music(&job).times(n);
    if job.blends() {
        est = est.plus(studio.runner.estimate_words(WordsTask::Blend));
    }
    let helper = !job.blends() || crate::image_studio::helper_ready(studio);
    let ok = !f.words.trim().is_empty() && !f.missing_lyrics() && helper && ready(studio);
    let text = if n == 1 { "Generate".to_string() } else { format!("Generate {n}") };
    if crate::ui::run_button(ui, &text, est, ok).clicked() {
        run(studio);
    }
}

/// The tries on the GPU queue, all as versions of one music asset (a new one, or the open song with New version);
/// it goes in the player.
pub(super) fn run(studio: &mut Studio) {
    let target = target(studio).map(|(id, _)| id);
    let new_song = target.is_none();
    let on = picked(studio);
    let f = &studio.music.form;
    let name = f.name.trim().to_string();
    let first = if f.fixed_seed { f.seed } else { random_seed() % 1_000_000 };
    let info = on.as_ref().map(|(_, r)| r);
    let (n, jobs): (u32, Vec<MusicJob>) = (f.tries.max(1), (0..f.tries.max(1)).map(|t| f.job_on(first + t as u64, info)).collect());
    if let (Some((a, r)), Some(song)) = (&on, &target)
        && !r.holds(song)
    {
        // New versions for a record put the song on it.
        super::put(studio, &a.id, song, true);
    }
    let mut into: Option<String> = target;
    let set = studio.set_in_use(artlab_core::settings::SetModel::AceMusic).name.clone();
    for mut job in jobs {
        job.set.get_or_insert_with(|| set.clone());
        match studio.runner.music(into.as_deref(), &name, job) {
            Ok((a, _)) => into = Some(a.id),
            Err(e) => {
                studio.toast(format!("{e:#}"), true);
                break;
            }
        }
    }
    if let Some(id) = into {
        if studio.music.form.fixed_seed {
            studio.music.form.seed += n as u64;
        }
        if new_song {
            // The name was this song's; the next new one gets its own.
            studio.music.form.name.clear();
        }
        studio.refresh_assets();
        super::show_music(studio, &id, None);
        // The form is what was just sent: New version mustn't refill it from the song's current version.
        studio.music.form.loaded = studio.music.shown.clone();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_text_reads_back() {
        assert_eq!(parse_clock("1:30"), Some(90.0));
        assert_eq!(parse_clock("45"), Some(45.0));
        assert_eq!(parse_clock("45 s"), Some(45.0));
        assert_eq!(parse_clock("x"), None);
    }

    #[test]
    fn a_song_on_a_record_starts_from_its_style() {
        let mut f =
            GenerateForm { words: "slow piano".into(), record: Some("r".into()), vocals: true, lyrics: "la".into(), ..Default::default() };
        let info = RecordInfo { style: "dark synthwave".into(), ..Default::default() };
        let j = f.job_on(1, Some(&info));
        assert_eq!((j.words.as_str(), j.own_words()), ("dark synthwave. slow piano", "slow piano"));
        // Blended: by the helper in the run, unless there is a blend of just these words.
        f.joined = Joined::Blended;
        assert!(f.job_on(1, Some(&info)).blends());
        (f.blend, f.blend_of) = ("A slow piano piece.".into(), f.blend_key("dark synthwave"));
        let j = f.job_on(1, Some(&info));
        assert_eq!((j.words.as_str(), j.blends()), ("A slow piano piece.", false));
        f.words.push_str(", no drums");
        assert!(f.job_on(1, Some(&info)).blends(), "a blend of other words isn't used");

        // A version brings back its record, own words, style and blend.
        let mut g = GenerateForm::default();
        g.take(&j);
        assert_eq!((g.record.as_deref(), g.words.as_str(), g.style.as_deref()), (Some("r"), "slow piano", Some("dark synthwave")));
        assert_eq!(g.job_on(1, Some(&RecordInfo::default())).words, "A slow piano piece.", "its style is the one it was made with");
        g.start_over(What::Inputs, GenerateForm::default());
        assert!(g.record.is_some() && g.words.is_empty() && g.style.is_none() && g.blend.is_empty());
    }

    #[test]
    fn instrumental_sends_no_lyrics_and_seeds_count_up() {
        let f = GenerateForm { words: " harp ".into(), lyrics: "[Verse]\nla".into(), vocals: false, ..Default::default() };
        let j = f.job(7);
        assert!(j.instrumental());
        assert_eq!((j.words.as_str(), j.seed), ("harp", Some(7)));
        let mut g = GenerateForm::default();
        g.take(&MusicJob { lyrics: "la la".into(), seconds: 90.0, ..j });
        assert!(g.vocals);
        assert_eq!((g.seconds, g.seed), (90.0, 7));
    }
}
