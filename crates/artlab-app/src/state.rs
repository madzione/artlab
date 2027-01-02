//! Studio state: the runner, what the Library holds, running tasks, the open workspace and the
//! contents of each workspace's form.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use artlab_core::gameready::GameReadyOptions;
use artlab_core::plan::{Have, Step, Want};
use artlab_core::provenance::Record;
use artlab_core::settings::Theme;
use artlab_core::{Asset, AssetId, Settings, Stale};
use artlab_engines::Progress;
use artlab_engines::catalog::ComponentStatus;
use artlab_pipeline::{
    Event, EventKind, FrontChoice, GameReadyReport, ModelDetail, MoveReport, RigReport, Runner, SheetReadyReport, SplitReport, TaskId,
    ViewsReport,
};
use bevy::prelude::*;
use bevy_egui::egui;

use crate::viewer::ViewerState;

#[derive(Debug, Clone, PartialEq)]
pub enum TaskState {
    Queued,
    Running,
    Done,
    Failed(String),
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct TaskView {
    pub label: String,
    pub asset: Option<AssetId>,
    pub step: Option<Step>,
    pub progress: Option<Progress>,
    pub state: TaskState,
    pub updated: Instant,
}

impl TaskView {
    pub fn active(&self) -> bool {
        matches!(self.state, TaskState::Queued | TaskState::Running)
    }
}

/// The studio's two halves (docs/image-studio.md): 3D (the asset pipeline) and the Image studio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    #[default]
    ThreeD,
    Image,
    Music,
    Video,
}

/// The workspaces on the rail (docs/studio-ui.md).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Workspace {
    #[default]
    Create,
    Image,
    Views,
    Model,
    GameReady,
    Paint,
    Rig,
}

impl Workspace {
    pub const ALL: [Workspace; 7] =
        [Workspace::Create, Workspace::Image, Workspace::Views, Workspace::Model, Workspace::GameReady, Workspace::Paint, Workspace::Rig];

    pub fn label(self) -> &'static str {
        match self {
            Workspace::Create => "Create",
            Workspace::Image => "Picture",
            Workspace::Views => "Views",
            Workspace::Model => "Model",
            Workspace::GameReady => "Game-ready",
            Workspace::Paint => "Paint",
            Workspace::Rig => "Rig & moves",
        }
    }

    pub fn glyph(self) -> &'static str {
        use crate::theme::icon;
        match self {
            Workspace::Create => icon::LIGHTNING,
            Workspace::Image => icon::IMAGE,
            Workspace::Views => icon::COPY,
            Workspace::Model => icon::CUBE,
            Workspace::GameReady => icon::GAME_CONTROLLER,
            Workspace::Paint => icon::PAINT_BRUSH,
            Workspace::Rig => icon::PERSON_SIMPLE_RUN,
        }
    }

    /// The workspace that works on a step (the pipeline strip opens it).
    pub fn of_step(step: Step) -> Self {
        match step {
            Step::Picture | Step::Cutout | Step::Music | Step::Video => Workspace::Image,
            Step::Back => Workspace::Views,
            Step::Model | Step::Split | Step::Finished => Workspace::Model,
            Step::GameReady => Workspace::GameReady,
            Step::Rig | Step::Animate => Workspace::Rig,
        }
    }

    /// Whether the middle of the window is a 2D canvas (else the 3D viewer).
    pub fn canvas(self) -> bool {
        matches!(self, Workspace::Create | Workspace::Image | Workspace::Views)
    }
}

/// Create's quality presets: named bundles of the per-step settings (docs/studio-ui.md).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quality {
    Draft,
    Balanced,
    Best,
}

impl Quality {
    /// (four views, 3D detail).
    pub fn bundle(self) -> (bool, u32) {
        match self {
            Quality::Draft => (false, 1024),
            Quality::Balanced => (true, 1024),
            Quality::Best => (true, 1536),
        }
    }
}

#[derive(Clone)]
pub struct CreateForm {
    pub have: Have,
    pub want: Want,
    pub description: String,
    pub use_recipe: bool,
    pub fixed_seed: bool,
    pub seed: u64,
    pub stop_after: Option<Step>,
    pub picture: Option<PathBuf>,
    pub quality: Quality,
    /// Skip the background removal: the whole picture is built (a scene, a diorama).
    pub whole_picture: bool,
}

impl Default for CreateForm {
    fn default() -> Self {
        Self {
            have: Have::Idea,
            want: Want::Character,
            description: String::new(),
            use_recipe: true,
            fixed_seed: false,
            seed: 42,
            stop_after: None,
            picture: None,
            quality: Quality::Balanced,
            whole_picture: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageTab {
    Generate,
    Edit,
    Upscale,
    Cutout,
}

/// Picture shapes (Image · generate).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Aspect {
    Square,
    Portrait,
    Landscape,
    Wide,
}

impl Aspect {
    pub const ALL: [Aspect; 4] = [Aspect::Square, Aspect::Portrait, Aspect::Landscape, Aspect::Wide];
    pub fn label(self) -> &'static str {
        match self {
            Aspect::Square => "1:1",
            Aspect::Portrait => "3:4",
            Aspect::Landscape => "4:3",
            Aspect::Wide => "16:9",
        }
    }
    /// Width and height for a picture whose longer side is about `long`, in steps of 64.
    pub fn size(self, long: u32) -> (u32, u32) {
        let r = |v: f32| ((v / 64.0).round() as u32 * 64).max(256);
        let l = long as f32;
        match self {
            Aspect::Square => (long, long),
            Aspect::Portrait => (r(l * 0.75), long),
            Aspect::Landscape => (long, r(l * 0.75)),
            Aspect::Wide => (long, r(l * 9.0 / 16.0)),
        }
    }
}

/// Image · generate: a batch of pictures from one description.
#[derive(Clone)]
pub struct GenForm {
    pub prompt: String,
    /// The text last put into `prompt` for the person (from Create or a picked asset); while
    /// the prompt still reads like this it follows the selected asset.
    pub synced: Option<String>,
    pub use_recipe: bool,
    /// Whose proven wording a picture on its own gets (the "picture" goal has none of its own).
    pub recipe_for: artlab_core::plan::Want,
    pub negative: Option<String>,
    pub aspect: Aspect,
    pub count: u32,
    pub fixed_seed: bool,
    pub seed: u64,
    pub steps: u32,
    pub cfg: f32,
    pub sampler: String,
    /// The model steps, guidance and sampler were last set for (they reset when it changes).
    pub for_model: Option<artlab_core::settings::ImageModel>,
    /// Optional art style from the Art Style Library applied to 3D › Picture.
    pub style_id: Option<String>,
    pub style_follow: artlab_pipeline::StyleFollow,
}

impl GenForm {
    pub fn new(settings: &Settings) -> Self {
        Self {
            prompt: String::new(),
            synced: None,
            use_recipe: true,
            recipe_for: artlab_core::plan::Want::Prop,
            negative: None,
            aspect: Aspect::Square,
            count: 4,
            fixed_seed: false,
            seed: 81723,
            steps: settings.picture.qwen_steps,
            cfg: settings.picture.qwen_cfg_scale,
            sampler: "euler".into(),
            for_model: None,
            style_id: None,
            style_follow: artlab_pipeline::StyleFollow::Balanced,
        }
    }
}

/// Model workspace choices for the next build.
#[derive(Clone)]
pub struct ModelForm {
    /// What a picture on its own becomes when it is built in 3D here (a new asset).
    pub from_picture: artlab_core::plan::Want,
    pub four_views: bool,
    pub refine: bool,
    pub hero: bool,
    pub fixed_seed: bool,
    pub seed: u64,
    pub gss: f32,
    /// Flow steps of the shape and of the texture (12: the engine's own).
    pub shape_steps: u32,
    pub texture_steps: u32,
    /// The full-detail model's texture size.
    pub atlas: u32,
    /// The clean-up after the decode (docs/watertight.md).
    pub cleanup: artlab_core::settings::Cleanup,
}

/// Everything the Model workspace's panel sets.
#[derive(Clone)]
pub struct ModelPicks {
    pub form: ModelForm,
    pub res: u32,
    pub refine_res: u32,
    pub refine_faces: u32,
    pub refine_engine: artlab_core::settings::RefineEngine,
    pub engine: artlab_core::settings::ModelEngine,
    pub vecshape_detail: bool,
    pub vecshape_paint: bool,
    pub texture_px: u32,
}

impl ModelPicks {
    /// As the saved defaults have it (at start, and after Reset).
    pub fn saved(settings: &Settings) -> Self {
        let m = &settings.model;
        Self {
            form: ModelForm {
                from_picture: Want::Prop,
                // VecShape + Direct3D-V3 as the default engine takes one picture (docs/model-and-refine.md#the-chain).
                four_views: m.engine != artlab_core::settings::ModelEngine::D3v3,
                refine: false,
                hero: false,
                fixed_seed: false,
                seed: 42,
                gss: m.gss,
                shape_steps: 12,
                texture_steps: 12,
                atlas: 2048,
                cleanup: m.cleanup,
            },
            res: m.res,
            refine_res: 0,
            refine_faces: artlab_engines::hi3d::FACES,
            refine_engine: m.refine_engine,
            engine: m.engine,
            vecshape_detail: m.vecshape_detail,
            vecshape_paint: m.vecshape_paint,
            texture_px: artlab_engines::ultratex::VIEW_PX,
        }
    }

    /// Swap them with the studio's.
    pub fn swap(&mut self, s: &mut Studio) {
        use std::mem::swap;
        swap(&mut self.form, &mut s.model_form);
        swap(&mut self.res, &mut s.model_res);
        swap(&mut self.refine_res, &mut s.refine_res);
        swap(&mut self.refine_faces, &mut s.refine_faces);
        swap(&mut self.refine_engine, &mut s.refine_engine);
        swap(&mut self.engine, &mut s.model_engine);
        swap(&mut self.vecshape_detail, &mut s.vecshape_detail);
        swap(&mut self.vecshape_paint, &mut s.vecshape_paint);
        swap(&mut self.texture_px, &mut s.texture_px);
    }
}

/// Straighten on the Model card (docs/model-and-refine.md#straighten).
#[derive(Debug, Clone, PartialEq)]
pub struct StraightenForm {
    pub asset: AssetId,
    pub model: PathBuf,
    pub x: f32,
    pub z: f32,
    /// The guessed tip about x, when Auto has run.
    pub guess: Option<f32>,
}

impl StraightenForm {
    /// The turn as the viewer shows it (the same rotation `artlab_geo::sheet::tilt` makes: about x, then z).
    pub fn quat(&self) -> bevy::prelude::Quat {
        use bevy::prelude::Quat;
        Quat::from_rotation_z(self.z.to_radians()) * Quat::from_rotation_x(self.x.to_radians())
    }
}

/// Something waiting for "Move to the trash?" (docs/studio-ui.md).
#[derive(Debug, Clone)]
pub struct DeleteAsk {
    pub asset: AssetId,
    /// A step's version (index into its versions), or None for the whole asset.
    pub version: Option<(Step, usize)>,
    /// What it is, for the question ("3D model v2").
    pub what: String,
    /// Later versions made from it ("Game-ready v1"), or for a move the characters that play it.
    pub used_by: Vec<String>,
    /// One of the Library's own moves (its id) instead of anything of `asset`.
    pub own_move: Option<String>,
    /// One separated stem of `asset`: `(version_unit, stem_key)`.
    pub stem: Option<(String, String)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetsTab {
    Assets,
    Versions,
}

/// Where the prompt helper's answer goes (docs/prompt-helper.md).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HelperFor {
    /// Image › Generate's description (Improve wording or Describe a picture).
    Generate,
    /// Image › Edit's sentence.
    Edit,
    /// Image › Inpaint's sentence.
    Inpaint,
    /// Image › Compose's sentence.
    Compose,
    /// Music › Generate's description.
    MusicWords,
    /// Music › Generate's lyrics.
    Lyrics,
    /// Video › Generate's and References' words (MiniMax H3's shot-and-sound form).
    VideoWords,
    /// Video › Extend's "What happens next", from the clip's last frame and what it showed.
    VideoNext,
    /// Video › Edit's "What should change?" (H3's editing form), from the clip's frames and the pictures.
    VideoEdit,
    /// Music › Records' artist style (docs/music-studio.md#records).
    ArtistStyle,
    /// What a record's cover shows.
    Cover,
    /// Music › Generate: the artist style and the song's words in one description.
    Blend,
    /// Songs thought up for a record.
    TrackList,
    /// Image › Styles (Create tab): extracted visual art style description from a picture.
    StyleCreateDesc,
    /// Image › Styles (Import tab): extracted visual art style description from a picture.
    StyleImportDesc,
}

/// The prompt helper's run: the task, where its answer goes, and the words before it (for Undo).
#[derive(Debug, Clone)]
pub struct Helper {
    pub task: TaskId,
    pub target: HelperFor,
    pub before: String,
    /// The answer, once in (kept for Undo until the words are changed again).
    pub done: bool,
    /// Change wording (docs/prompt-helper.md#your-own-instructions): the answer only replaces the words.
    pub change: bool,
    /// True when this run is Music › Generate "Write lyrics" (not Shorten, Extend, or Change wording).
    pub lyrics_write: bool,
    /// Change wording from the result: what the helper saw in it and took for the wish.
    pub note: Option<String>,
    /// Video's spoken lines, sound, music and length before it (the answer has them in its words), for Undo.
    pub video: Option<(Vec<artlab_pipeline::VideoLine>, String, String, f32)>,
}

pub struct Toast {
    pub text: String,
    pub error: bool,
    pub at: Instant,
    /// Said while hidden assets were shown: it goes when they do (docs/hidden-assets.md#hiding).
    pub hidden: bool,
}

#[derive(Resource)]
pub struct Studio {
    pub runner: Arc<Runner>,
    events: Mutex<mpsc::Receiver<Event>>,
    /// The Library's assets, newest first, without the hidden ones unless `show_hidden`: every list and picker reads this.
    pub assets: Vec<Asset>,
    /// Hidden assets are shown, and what is made is hidden (docs/hidden-assets.md#hiding; `crate::hidden::show` switches it).
    pub show_hidden: bool,
    /// The hidden assets, shown or not (encrypted ones once they have been seen: a message may still come about them).
    pub hidden: HashSet<AssetId>,
    /// The password window and what it waits for (docs/hidden-assets.md#encryption).
    pub vault: crate::vault::VaultState,
    pub selected: Option<AssetId>,
    pub tasks: BTreeMap<TaskId, TaskView>,
    pub status: Vec<ComponentStatus>,
    pub mode: Mode,
    pub workspace: Workspace,
    /// The workspace the viewer was last pointed for (to show the right model on a switch).
    pub shown_for: Option<(Workspace, Option<AssetId>)>,
    pub image_tab: ImageTab,
    pub show_setup: bool,
    /// Setup's pages, Undo and caches (docs/setup-and-models.md#model-sets).
    pub setup: crate::setup::SetupState,
    /// The model sets as saved (a copy, for the chips and recipes; `sets_changed` renews it).
    pub model_sets: artlab_core::settings::AllSets,
    /// Whether each model's set in use has its files (`refresh_status` renews it).
    pub sets_ready: [bool; 4],
    /// The prompt helper's instructions of the person's own, as saved (docs/prompt-helper.md#your-own-instructions; `sets_changed` renews
    /// it).
    pub instructions: artlab_core::wording::Instructions,
    /// Change wording's "what should change", as typed.
    pub change_ask: String,
    /// Change wording's "Look at the result", switched by hand for this result (docs/prompt-helper.md#change-wording-from-the-result).
    pub change_look: Option<(PathBuf, bool)>,
    /// What the last Start over took away, for its Undo (docs/studio-ui.md#start-over).
    pub start_over: Option<crate::fresh::Undo>,
    pub create: CreateForm,
    pub gen_form: GenForm,
    pub model_form: ModelForm,
    /// Views: the front to draw from on the next run (None: decided by the picture).
    pub views_front: Option<FrontChoice>,
    /// Views: tries per side, keep the one facing right, side wording, back threshold.
    pub views_form: artlab_pipeline::ViewTweaks,
    /// Views: the side whose tries are listed under the cards.
    pub views_side: artlab_pipeline::Side,
    /// Rig: "Any shape" picked per asset.
    pub rig_any: HashMap<AssetId, bool>,
    /// Rig: the body type picked per asset before its any-shape rig exists (docs/rig-and-moves.md#any-shape; afterwards it lives in
    /// rig.json).
    pub rig_body: HashMap<AssetId, artlab_geo::unimate::body::BodyType>,
    /// Rig: the model rigged, picked per asset (Game-ready or the full 3D model).
    pub rig_from: HashMap<AssetId, artlab_pipeline::RigFrom>,
    /// Image · upscale: 2 or 4.
    pub upscale: u32,
    /// Waiting for the person to confirm a delete.
    pub delete_ask: Option<DeleteAsk>,
    /// Merge, split, or move-version modal dialog.
    pub merge_split: Option<crate::merge_split::Dialog>,
    pub assets_tab: AssetsTab,
    /// The right panel's grouping and search, shared by 3D and Image (docs/image-studio.md).
    pub gallery: crate::gallery::GalleryState,
    /// The prompt helper's last run (Improve wording, Describe a picture).
    pub helper: Option<Helper>,
    pub settings_edit: Settings,
    pub toasts: Vec<Toast>,
    /// Every message shown, newest last (the bell).
    pub notes: Vec<Toast>,
    pub notes_seen: usize,
    pub textures: crate::meta_cache::TextureCache,
    pub meta: crate::meta_cache::MetaCache,
    pub logo: Option<egui::TextureHandle>,
    pub themed: bool,
    /// The theme chosen in Setup (docs/studio-ui.md#look).
    pub theme: Theme,
    pub finish_faces: u32,
    /// 3D detail for the next model (Create and the Model workspace); starts at the saved default.
    pub model_res: u32,
    /// The model that draws the next picture (Create and Image); starts at the saved default.
    pub picture_model: artlab_core::settings::ImageModel,
    /// Refine detail's grid (512 / 1024 / 1536); 0: the model's own detail.
    pub refine_res: u32,
    /// Refine detail's face count (`hi3d::FACE_CHOICES`); starts at `hi3d::FACES`.
    pub refine_faces: u32,
    /// Refine detail's engine (Hi3D or Direct3D-V3, docs/model-and-refine.md#vecshape--direct3d-v3); starts at the saved default.
    pub refine_engine: artlab_core::settings::RefineEngine,
    /// The Model step's engine for one picture (Pixal3D or VecShape + Direct3D-V3, docs/model-and-refine.md#the-chain); starts at the
    /// saved default.
    pub model_engine: artlab_core::settings::ModelEngine,
    /// VecShape builds: Direct3D-V3's fine detail and UltraTex's paint (docs/model-and-refine.md#the-switches); start at the saved
    /// defaults.
    pub vecshape_detail: bool,
    pub vecshape_paint: bool,
    /// UltraTex's pixels per view for retexture (512 / 1024 / 2048).
    pub texture_px: u32,
    /// Game-ready choices per asset (filled from the saved defaults on first view).
    pub game_forms: HashMap<AssetId, GameReadyOptions>,
    /// Game-ready reports by GLB path (read once).
    pub reports: HashMap<PathBuf, Option<GameReadyReport>>,
    /// How big a mesh LATO.2 can make of a 3D model, by model GLB: worked out on a thread (seconds), then kept.
    #[allow(clippy::type_complexity)]
    pub lato_reach: HashMap<PathBuf, Arc<Mutex<Option<Result<artlab_pipeline::LatoReach, String>>>>>,
    /// The Image studio's live preview of the picture being drawn: its task, step and PNG bytes (docs/image-studio.md).
    pub image_preview: Option<(TaskId, u32, Arc<Vec<u8>>)>,
    /// Where the line of a Before/After split stands across the picture (0 to 1), in every tool that has one.
    pub split: f32,
    /// The Image studio: its tool, form, the picture on its canvas and the Gallery (docs/image-studio.md).
    pub pics: crate::image_studio::PicState,
    /// The Music studio (docs/music-studio.md).
    pub music: crate::music_studio::MusicState,
    /// The Video studio (docs/video-studio.md).
    pub video: crate::video_studio::VideoState,
    /// A file dialog running on its own thread (it blocks), and what the file is for.
    pub file_pick: Option<(FilePurpose, Mutex<mpsc::Receiver<Vec<PathBuf>>>)>,
    /// Setup component id → the task installing it.
    pub installs: HashMap<String, TaskId>,
    /// Image · edit: the picture being painted on.
    pub edit: Option<BrushState>,
    /// The Fix-a-spot session, when open.
    pub fix: Option<crate::fix::FixState>,
    /// Straighten on the Model card: the model it turns and the angles (degrees about x, about the depth axis).
    pub straighten: Option<StraightenForm>,
    /// Skins per game-ready GLB, and why a game-ready version can't have skins (read once per refresh).
    pub skins: HashMap<PathBuf, Vec<artlab_pipeline::Skin>>,
    pub skin_blocked: HashMap<PathBuf, Option<String>>,
    pub skin_forms: HashMap<AssetId, crate::extras::SkinForm>,
    pub move_forms: HashMap<AssetId, crate::extras::MoveForm>,
    /// The Library's own moves (made from sentences), read once per refresh.
    pub own_moves: Option<Vec<artlab_core::moves::OwnMove>>,
    /// Moves picked per asset for the Moves step.
    pub move_picks: HashMap<AssetId, Vec<String>>,
    /// Recorded inputs (provenance) by file, for spotting out-of-date versions; cleared with the asset list.
    pub inputs: HashMap<PathBuf, Vec<PathBuf>>,
    /// Seeds of pictures, by file (read once from their records).
    pub seeds: HashMap<PathBuf, Option<u64>>,
    /// Rig and moves reports by GLB path (read once; a version's files never change).
    pub rig_reports: HashMap<PathBuf, Option<RigReport>>,
    /// Rig: UniMate's labels per rig file (the label editor, docs/rig-and-moves.md#any-shape); dropped when the body or a label changes.
    pub rig_labels: HashMap<PathBuf, Option<artlab_pipeline::RigLabels>>,
    pub move_reports: HashMap<PathBuf, Vec<MoveReport>>,
    pub views_reports: HashMap<PathBuf, Option<ViewsReport>>,
    pub model_details: HashMap<PathBuf, Option<ModelDetail>>,
    pub split_reports: HashMap<PathBuf, Option<SplitReport>>,
    pub sheet_reports: HashMap<PathBuf, Option<SheetReadyReport>>,
    /// Prop names being edited on a sheet's props list.
    pub prop_names: HashMap<AssetId, Vec<String>>,
}

/// What a file dialog's answer is for.
#[derive(Debug, Clone)]
pub enum FilePurpose {
    /// The picture Create starts from.
    CreatePicture,
    /// Save a copy of this file (Export).
    Export(PathBuf),
    /// A picture of the person's own for one view of an asset (Views).
    OwnView(AssetId, artlab_pipeline::ViewSlot),
    /// A picture file to edit (Image · edit → Change → From a file): it becomes a picture asset.
    EditPicture,
    /// Save a copy of `src` where the person says (`name` suggested; filter label and extensions).
    SaveAs { src: PathBuf, name: String, filter: (&'static str, &'static [&'static str]) },
    /// Image › Inpaint: a mask PNG to bring in.
    LoadMask,
    /// Image › Generate: a sketch picture to bring in.
    LoadSketch,
    /// Image › Styles: reference picture(s) to import into a new art style.
    StyleRef,
    /// Image › Styles: reference picture(s) to import into an existing art style.
    AddStyleRef(String),
    /// Image › Extract: the folder these pictures go into, and what each is called there (without an ending).
    SavePictures(Vec<(PathBuf, String)>),
    /// Image › Compose: a picture file to add.
    ComposePicture,
    /// Image studio: picture files to bring in as picture assets.
    ImportPictures,
    /// Image › Generate: a picture to describe (the prompt helper).
    DescribePicture,
    /// Image › Styles: a picture whose visual art style is extracted by the prompt helper.
    DescribeStyle(HelperFor),
    /// Video › Generate and References: a clip to describe (docs/prompt-helper.md#describe-a-video).
    DescribeVideo,
    /// Music › Generate and Records' artist style: a song to describe (docs/prompt-helper.md#describe-a-song).
    DescribeSong(HelperFor),
    /// Music › Records: a picture for this record's cover.
    RecordCover(AssetId),
    /// Save the record…: the folder its own folder goes into.
    RecordFolder,
    /// Music › Separate: an audio file on disk to separate into stems.
    SeparateAudio,
    /// Music studio: audio files of the person's own to bring in as music assets.
    ImportMusic,
    /// Music › Separate: the folder all separated stems go into (`(src, filename_without_ext)`).
    SaveStems(Vec<(PathBuf, String)>),
    /// Music › Voice designer: an existing audio sample to import as a reusable Voice.
    VoiceSample,
    /// Music › Voice convert: an external isolated vocals file on disk.
    ConvertVocals,
    /// Music › Voice convert: an external target voice audio sample on disk.
    ConvertVoiceRef,
    /// Video: a picture, clip or sound for a slot (start, end, reference, soundtrack).
    VideoMedia(crate::video_studio::Slot),
    /// Video studio: clips of the person's own to bring in as video assets.
    ImportVideos,
    /// Video › Advanced: a LoRA file.
    VideoLora,
    /// Video › Finish: save version `index` of `asset` as `kind`, `name` suggested.
    VideoSave { asset: AssetId, index: usize, kind: crate::video_studio::SaveKind, name: String },
    /// Video › Films: choose output file for rendering the final film video.
    FilmRenderOut { name: String, codec: artlab_pipeline::FilmCodec },
    /// Video › Films: pick a Start or End frame picture for a shot from disk.
    FilmFrame { clip_id: String, start: bool },
    /// Video › Films: pin a picture, video or sound reference from disk into `@cast`.
    FilmRef,
    /// Setup: a model file, a folder or an engine of the person's own.
    Setup(crate::setup::Pick),
}

/// The model sets changed (Setup, or a model chip): the studios' forms follow the set in use. Steps and guidance
/// change only when the set's recipe did, so a step count set by hand survives other changes in Setup.
pub(crate) fn sets_changed(studio: &mut Studio) {
    use artlab_core::settings::SetModel::{AceMusic, H3, QwenImage};
    let before = [studio.recipe(QwenImage), studio.recipe(H3), studio.recipe(AceMusic)];
    let s = studio.runner.settings();
    studio.model_sets = s.model_sets;
    studio.instructions = s.helper_instructions;
    follow_recipes(studio, Some(&before));
}

/// Put the set's Standard steps and guidance into the forms (`before`: only where the recipe changed).
pub(crate) fn follow_recipes(studio: &mut Studio, before: Option<&[artlab_core::settings::Recipe; 3]>) {
    use artlab_core::settings::SetModel::{AceMusic, H3, QwenImage};
    let q = studio.recipe(QwenImage);
    if before.is_none_or(|b| b[0] != q) {
        let steps = q.standard.run_steps().unwrap_or(artlab_pipeline::image_studio::DRAFT_STEPS);
        let edit_steps = q.standard.edit_steps.unwrap_or(artlab_pipeline::image_studio::EDIT_STEPS);
        let guidance = q.standard.guidance.unwrap_or(artlab_pipeline::image_studio::CFG_SCALE);
        let p = &mut studio.pics;
        p.form.follow(&q);
        p.style_form.follow(&q);
        (p.edit.steps, p.edit.guidance) = (edit_steps, guidance);
        (p.compose.steps, p.compose.guidance) = (steps, guidance);
        (studio.gen_form.steps, studio.gen_form.cfg) = (steps, guidance);
    }
    let v = studio.recipe(H3);
    if before.is_none_or(|b| b[1] != v) {
        studio.video.form.follow(&v);
    }
    let a = studio.recipe(AceMusic);
    if before.is_none_or(|b| b[2] != a) {
        studio.music.form.follow(&a);
    }
}

impl Studio {
    /// `hidden`: start with hidden assets shown (`artlab --hidden`, or `ARTLAB_HIDDEN=1` for screenshots).
    pub fn new(hidden: bool) -> anyhow::Result<Self> {
        Self::new_with(Settings::default_path(), hidden)
    }

    #[cfg(test)]
    pub(crate) fn for_test(settings_path: PathBuf) -> anyhow::Result<Self> {
        Self::new_with(settings_path, false)
    }

    fn new_with(settings_path: PathBuf, hidden: bool) -> anyhow::Result<Self> {
        let hidden = hidden || std::env::var_os("ARTLAB_HIDDEN").is_some();
        let (tx, rx) = mpsc::channel();
        let runner = Runner::new(settings_path, move |e| {
            tx.send(e).ok();
        })?;
        // Encrypted ones are shown once the password is given.
        let mut vault = crate::vault::VaultState::default();
        if hidden && runner.vault().exists {
            vault.ask = Some(crate::vault::Ask::new(crate::vault::Why::Show));
        }
        let hidden = hidden && vault.ask.is_none();
        runner.hide_new(hidden);
        let settings = runner.settings();
        let model = ModelPicks::saved(&settings);
        let mut s = Self {
            assets: Vec::new(),
            show_hidden: hidden,
            hidden: HashSet::new(),
            vault,
            selected: None,
            tasks: BTreeMap::new(),
            status: Vec::new(),
            mode: if settings.video.open_in_video {
                Mode::Video
            } else if settings.music.open_in_music {
                Mode::Music
            } else if settings.image.open_in_image {
                Mode::Image
            } else {
                Mode::ThreeD
            },
            workspace: Workspace::Create,
            shown_for: None,
            image_tab: ImageTab::Generate,
            show_setup: false,
            setup: Default::default(),
            model_sets: settings.model_sets.clone(),
            sets_ready: [false; 4],
            instructions: settings.helper_instructions.clone(),
            change_ask: String::new(),
            change_look: None,
            start_over: None,
            create: CreateForm::default(),
            gen_form: GenForm::new(&settings),
            model_form: model.form,
            views_front: None,
            views_form: artlab_pipeline::ViewTweaks::default(),
            views_side: artlab_pipeline::Side::Left,
            rig_any: HashMap::new(),
            rig_body: HashMap::new(),
            rig_from: HashMap::new(),
            upscale: 2,
            delete_ask: None,
            merge_split: None,
            assets_tab: AssetsTab::Assets,
            gallery: crate::gallery::GalleryState::default(),
            helper: None,
            finish_faces: settings.finish.faces,
            model_res: model.res,
            picture_model: settings.picture.model,
            refine_res: model.refine_res,
            refine_faces: model.refine_faces,
            refine_engine: model.refine_engine,
            model_engine: model.engine,
            vecshape_detail: model.vecshape_detail,
            vecshape_paint: model.vecshape_paint,
            texture_px: model.texture_px,
            game_forms: HashMap::new(),
            reports: HashMap::new(),
            lato_reach: HashMap::new(),
            image_preview: None,
            split: 0.5,
            pics: crate::image_studio::PicState::new(),
            music: crate::music_studio::MusicState::new(),
            video: crate::video_studio::VideoState::new(),
            // `ARTLAB_THEME=system|dark|light` (for screenshots).
            theme: std::env::var("ARTLAB_THEME").ok().and_then(|t| Theme::from_id(&t)).unwrap_or(settings.theme),
            settings_edit: settings,
            toasts: Vec::new(),
            notes: Vec::new(),
            notes_seen: 0,
            textures: crate::meta_cache::TextureCache::default(),
            meta: crate::meta_cache::MetaCache::default(),
            logo: None,
            themed: false,
            file_pick: None,
            installs: HashMap::new(),
            edit: None,
            fix: None,
            straighten: None,
            skins: HashMap::new(),
            skin_blocked: HashMap::new(),
            skin_forms: HashMap::new(),
            move_forms: HashMap::new(),
            own_moves: None,
            move_picks: HashMap::new(),
            inputs: HashMap::new(),
            seeds: HashMap::new(),
            rig_reports: HashMap::new(),
            rig_labels: HashMap::new(),
            move_reports: HashMap::new(),
            views_reports: HashMap::new(),
            model_details: HashMap::new(),
            split_reports: HashMap::new(),
            sheet_reports: HashMap::new(),
            prop_names: HashMap::new(),
            events: Mutex::new(rx),
            runner: Arc::new(runner),
        };
        s.refresh_assets();
        s.refresh_status();
        follow_recipes(&mut s, None);
        // `ARTLAB_SELECT=<asset id>` picks an asset at start (for screenshots and docs).
        let want = std::env::var("ARTLAB_SELECT").ok().filter(|id| s.assets.iter().any(|a| &a.id == id));
        s.selected = want.or_else(|| s.assets.iter().find(|a| a.want.in_3d()).map(|a| a.id.clone()));
        // Start where the selected asset's work is: its 3D model when it has one.
        if s.selected_asset().is_some_and(|a| a.latest_done().is_some_and(|d| d.is_model())) {
            s.workspace = Workspace::Model;
        }
        // First run with nothing installed: open Setup straight away.
        s.show_setup = s.status.iter().any(|c| !c.ready && !c.optional);
        // `ARTLAB_WORKSPACE=create|image|edit|cutout|views|model|game|paint|rig` opens a workspace at start,
        // `ARTLAB_OPEN=labels` opens the Rig card's joint labels; `ARTLAB_OPEN=setup|fix|brush|straighten` a window or session
        // (for screenshots and docs).
        match std::env::var("ARTLAB_WORKSPACE").as_deref() {
            Ok("create") => s.workspace = Workspace::Create,
            Ok("image") => s.workspace = Workspace::Image,
            Ok("edit") => (s.workspace, s.image_tab) = (Workspace::Image, ImageTab::Edit),
            Ok("cutout") => (s.workspace, s.image_tab) = (Workspace::Image, ImageTab::Cutout),
            Ok("upscale") => (s.workspace, s.image_tab) = (Workspace::Image, ImageTab::Upscale),
            Ok("views") => s.workspace = Workspace::Views,
            Ok("model") => s.workspace = Workspace::Model,
            Ok("game") => s.workspace = Workspace::GameReady,
            Ok("paint") => s.workspace = Workspace::Paint,
            Ok("rig") => s.workspace = Workspace::Rig,
            _ => {}
        }
        // `ARTLAB_MODE=image|3d` and `ARTLAB_TOOL=generate|edit|inpaint|compose|extend|extract|finish` (screenshots and docs).
        match std::env::var("ARTLAB_MODE").as_deref() {
            Ok("image") => s.mode = Mode::Image,
            Ok("3d") => s.mode = Mode::ThreeD,
            Ok("music") => s.mode = Mode::Music,
            Ok("video") => s.mode = Mode::Video,
            _ => {}
        }
        // `ARTLAB_SKETCH=<png>` (or `1` for an empty pad) opens Image › Generate with Sketch switched on.
        if let Ok(sketch) = std::env::var("ARTLAB_SKETCH") {
            (s.mode, s.pics.tool) = (Mode::Image, crate::image_studio::PicTool::Generate);
            let p = PathBuf::from(&sketch);
            if p.is_file() {
                crate::image_studio::sketch::load_file(&mut s, p);
            } else {
                s.pics.form.sketch.on = true;
            }
        }
        // `ARTLAB_GENERATE="…"` starts Image › Generate with these words (a batch of one; screenshots of the live preview).
        if let Ok(words) = std::env::var("ARTLAB_GENERATE") {
            (s.mode, s.pics.tool) = (Mode::Image, crate::image_studio::PicTool::Generate);
            s.pics.form.prompt = words;
            s.pics.form.batch = 1;
            crate::image_studio::run_generate(&mut s);
        }
        // `ARTLAB_EDIT="…"` opens Image › Edit with this sentence, `ARTLAB_EDIT_MARKS='[…]'` (marks as JSON, picture
        // pixels) drawn on, `ARTLAB_EDIT_RUN=1` runs one try (screenshots and checks of the whole path).
        if let Ok(words) = std::env::var("ARTLAB_EDIT") {
            (s.mode, s.pics.tool) = (Mode::Image, crate::image_studio::PicTool::Edit);
            let marks = std::env::var("ARTLAB_EDIT_MARKS").ok().and_then(|j| serde_json::from_str(&j).ok()).unwrap_or_default();
            s.pics.edit.demo =
                Some((words, marks, std::env::var_os("ARTLAB_EDIT_RUN").is_some() || std::env::var_os("ARTLAB_RUN").is_some()));
        }
        // `ARTLAB_INPAINT="…"` opens Image › Inpaint with this sentence and `ARTLAB_INPAINT_MASK=<png>` loaded;
        // `ARTLAB_RUN=1` runs one try.
        if let Ok(words) = std::env::var("ARTLAB_INPAINT") {
            (s.mode, s.pics.tool) = (Mode::Image, crate::image_studio::PicTool::Inpaint);
            let mask = std::env::var_os("ARTLAB_INPAINT_MASK").map(PathBuf::from);
            s.pics.inpaint.demo = Some((words, mask, std::env::var_os("ARTLAB_RUN").is_some()));
        }
        // `ARTLAB_COMPOSE="…"` with `ARTLAB_COMPOSE_PICTURES=a,b,c` (asset ids or files) opens Image › Compose.
        if let Ok(words) = std::env::var("ARTLAB_COMPOSE") {
            (s.mode, s.pics.tool) = (Mode::Image, crate::image_studio::PicTool::Compose);
            let lib = s.runner.library();
            let files = std::env::var("ARTLAB_COMPOSE_PICTURES")
                .unwrap_or_default()
                .split(',')
                .filter(|x| !x.is_empty())
                .filter_map(|x| {
                    let p = PathBuf::from(x);
                    if p.is_file() {
                        return Some(p);
                    }
                    let a = lib.load(x).ok()?;
                    a.current(Step::Picture).map(|r| lib.abs(&a, r))
                })
                .collect();
            s.pics.compose.demo = Some((words, files, std::env::var_os("ARTLAB_RUN").is_some()));
        }
        // `ARTLAB_EXTEND="…"` (may be empty) with `ARTLAB_EXTEND_SHAPE=16:9|9:16|4:3|3:2|1:1|zoom` opens Image › Extend.
        if let Ok(words) = std::env::var("ARTLAB_EXTEND") {
            (s.mode, s.pics.tool) = (Mode::Image, crate::image_studio::PicTool::Extend);
            let shape = std::env::var("ARTLAB_EXTEND_SHAPE").unwrap_or_else(|_| "16:9".into());
            s.pics.extend.demo = Some((words, shape, std::env::var_os("ARTLAB_RUN").is_some()));
        }
        // `ARTLAB_EXTRACT="dog, ball"`, `everything` or `@x,y;x,y` (picture pixels) opens Image › Extract and looks for it;
        // `ARTLAB_RUN=1` then takes out what was found, `ARTLAB_EXTRACT_EXTRAS=complete,background` with the extras.
        if let Ok(what) = std::env::var("ARTLAB_EXTRACT") {
            (s.mode, s.pics.tool) = (Mode::Image, crate::image_studio::PicTool::Extract);
            let extras = std::env::var("ARTLAB_EXTRACT_EXTRAS").unwrap_or_default();
            (s.pics.extract.complete, s.pics.extract.background) = (extras.contains("complete"), extras.contains("background"));
            s.pics.extract.demo = Some((what, std::env::var_os("ARTLAB_RUN").is_some()));
        }
        // `ARTLAB_FINISH=upscale|redraw|cutout|qwen|save` opens Image › Finish on that card (`ARTLAB_RUN` runs it).
        if let Ok(what) = std::env::var("ARTLAB_FINISH") {
            (s.mode, s.pics.tool) = (Mode::Image, crate::image_studio::PicTool::Finish);
            s.pics.finish.demo = Some((what, std::env::var_os("ARTLAB_RUN").is_some()));
        }
        if matches!(std::env::var("ARTLAB_OPEN").as_deref(), Ok("versions" | "history")) {
            s.pics.tab = crate::image_studio::GalleryTab::Versions;
        }
        if !matches!(s.mode, Mode::Music | Mode::Video)
            && let Some(t) = std::env::var("ARTLAB_TOOL").ok().and_then(|t| crate::image_studio::PicTool::from_key(&t))
        {
            (s.mode, s.pics.tool) = (Mode::Image, t);
        }
        // In the Image studio `ARTLAB_SELECT` puts that asset's picture on the canvas.
        if s.mode == Mode::Image
            && let Ok(id) = std::env::var("ARTLAB_SELECT")
            && s.assets.iter().any(|a| a.id == id)
        {
            s.pics.shown = Some((id, None));
        }
        // `ARTLAB_MUSIC="…"` opens Music › Generate with these words (`ARTLAB_MUSIC_LYRICS` for a song,
        // `ARTLAB_MUSIC_SECONDS`, `ARTLAB_MUSIC_VERSION=1` for New version, `ARTLAB_MUSIC_NAME`, `ARTLAB_RUN=1` makes
        // one try); `ARTLAB_TOOL=generate|finish`, `ARTLAB_SELECT` the
        // piece in the player, `ARTLAB_PLAY=1` plays it (screenshots and checks of the whole path; docs/music-studio.md).
        if let Ok(words) = std::env::var("ARTLAB_MUSIC") {
            s.mode = Mode::Music;
            let f = &mut s.music.form;
            f.words = words;
            if let Ok(l) = std::env::var("ARTLAB_MUSIC_LYRICS") {
                (f.vocals, f.lyrics) = (true, l.replace("\\n", "\n"));
            }
            if let Some(secs) = std::env::var("ARTLAB_MUSIC_SECONDS").ok().and_then(|v| v.parse().ok()) {
                f.seconds = secs;
            }
            f.as_version = std::env::var_os("ARTLAB_MUSIC_VERSION").is_some();
            if let Ok(n) = std::env::var("ARTLAB_MUSIC_NAME") {
                f.name = n;
            }
            if std::env::var_os("ARTLAB_RUN").is_some() {
                f.tries = 1;
                s.music.demo_run = true;
            }
        }
        if s.mode == Mode::Music {
            if let Some(t) = std::env::var("ARTLAB_TOOL").ok().and_then(|t| crate::music_studio::MusicTool::from_key(&t)) {
                s.music.tool = t;
            }
            if let Ok(id) = std::env::var("ARTLAB_SELECT")
                && let Some(want) = s.assets.iter().find(|a| a.id == id).map(|a| a.want)
            {
                match want {
                    Want::Music => s.music.shown = Some((id, None)),
                    // A record's page; `ARTLAB_RECORD=cover|songs|save` its other screens.
                    Want::Record if s.music.tool == crate::music_studio::MusicTool::Generate => crate::music_studio::new_song(&mut s, &id),
                    Want::Record => {
                        crate::music_studio::show_record(&mut s, &id);
                        match std::env::var("ARTLAB_RECORD").as_deref() {
                            Ok("cover") => s.music.records.page = crate::music_studio::Page::Cover,
                            Ok("songs") => s.music.records.page = crate::music_studio::Page::TrackList,
                            Ok("save") => crate::music_studio::save_record(&mut s, &id),
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
            // The hook's words are the new version's: New version mustn't refill them from the song.
            if std::env::var_os("ARTLAB_MUSIC").is_some() {
                s.music.form.loaded = s.music.shown.clone();
            }
            if matches!(std::env::var("ARTLAB_OPEN").as_deref(), Ok("versions" | "history")) {
                s.music.tab = crate::image_studio::GalleryTab::Versions;
            }
            s.music.demo_play = std::env::var_os("ARTLAB_PLAY").is_some();
            // `ARTLAB_VOLUME=0` plays without sound (checks of playback on a machine with a person nearby).
            if let Some(v) = std::env::var("ARTLAB_VOLUME").ok().and_then(|v| v.parse::<f32>().ok()) {
                s.music.volume = v.clamp(0.0, 1.0);
                s.music.player.set_volume(s.music.volume);
            }
        }
        // `ARTLAB_VIDEO="…"` opens Video › Generate with these words (`ARTLAB_VIDEO_START=<picture or asset id>`,
        // `ARTLAB_VIDEO_SECONDS`, `ARTLAB_VIDEO_FULL=1` for full steps, `ARTLAB_RUN=1` makes one try);
        // `ARTLAB_TOOL=generate|references|edit|extend|finish` (Edit takes the words too), `ARTLAB_SELECT` the video in the player, `ARTLAB_PLAY=1`
        // plays it (screenshots and checks of the whole path; docs/video-studio.md).
        if let Ok(words) = std::env::var("ARTLAB_VIDEO") {
            s.mode = Mode::Video;
            let lib = s.runner.library();
            s.video.edit.words = words.clone();
            let f = &mut s.video.form;
            f.words = words;
            if let Some(secs) = std::env::var("ARTLAB_VIDEO_SECONDS").ok().and_then(|v| v.parse().ok()) {
                f.seconds = secs;
            }
            f.fast = std::env::var_os("ARTLAB_VIDEO_FULL").is_none();
            if let Ok(x) = std::env::var("ARTLAB_VIDEO_START") {
                let p = PathBuf::from(&x);
                f.start =
                    if p.is_file() { Some(p) } else { lib.load(&x).ok().and_then(|a| a.current(Step::Picture).map(|r| lib.abs(&a, r))) };
                f.shape = "picture";
            }
            if std::env::var_os("ARTLAB_RUN").is_some() {
                f.tries = 1;
                s.video.demo_run = true;
            }
        }
        if s.mode == Mode::Video {
            if let Some(t) = std::env::var("ARTLAB_TOOL").ok().and_then(|t| crate::video_studio::VideoPanel::from_key(&t)) {
                s.video.tool = t;
            }
            if let Ok(id) = std::env::var("ARTLAB_SELECT")
                && let Some(want) = s.assets.iter().find(|a| a.id == id).map(|a| a.want)
            {
                match want {
                    Want::Video => s.video.shown = Some((id, None)),
                    Want::Film => crate::video_studio::films::show_film(&mut s, &id),
                    _ => {}
                }
            }
            if matches!(std::env::var("ARTLAB_OPEN").as_deref(), Ok("versions" | "history")) {
                s.video.tab = crate::image_studio::GalleryTab::Versions;
            }
            s.video.demo_play = std::env::var_os("ARTLAB_PLAY").is_some();
            if let Some(v) = std::env::var("ARTLAB_VOLUME").ok().and_then(|v| v.parse::<f32>().ok()) {
                let v = v.clamp(0.0, 1.0);
                s.video.play.set_volume(v);
                s.video.films.set_volume(v);
            }
        }
        // `ARTLAB_NEW_VERSION=1` picks New version in Generate (Image, Music, Video): the form fills from the
        // `ARTLAB_SELECT` asset's version in the player as the switch does (checks and screenshots).
        if std::env::var_os("ARTLAB_NEW_VERSION").is_some() {
            match s.mode {
                Mode::Music => s.music.form.as_version = true,
                Mode::Video => s.video.form.as_version = true,
                Mode::Image => match s.pics.tool {
                    crate::image_studio::PicTool::Compose => s.pics.compose.as_version = true,
                    _ => s.pics.form.as_version = true,
                },
                _ => {}
            }
        }
        // `ARTLAB_BOARD=<name>` shows one board in the Image studio's Gallery.
        if let Ok(b) = std::env::var("ARTLAB_BOARD") {
            s.gallery.group = crate::gallery::Group::Board(b);
        }
        // `ARTLAB_VIEWS_SIDE=right` lists the right side's tries in Views (for screenshots).
        if std::env::var("ARTLAB_VIEWS_SIDE").as_deref() == Ok("right") {
            s.views_side = artlab_pipeline::Side::Right;
        }
        match std::env::var("ARTLAB_OPEN").as_deref() {
            Ok("create") => s.workspace = Workspace::Create,
            Ok("setup") => {
                // `ARTLAB_SETUP=<page>` (overview, 3d, image, video, music, helper, instructions, engines, folders, defaults, licences)
                // and `ARTLAB_SETUP_SET=<name>` (the set shown on a model page), for screenshots.
                crate::setup::open(&mut s);
                if let Ok(p) = std::env::var("ARTLAB_SETUP") {
                    crate::setup::open_at(&mut s, crate::setup::page_named(&p));
                }
                if let (Ok(n), crate::setup::Page::Model(m)) = (std::env::var("ARTLAB_SETUP_SET"), s.setup.page) {
                    s.setup.shown.insert(m, n);
                }
                // `ARTLAB_SETUP_TASK=<task>` (image, image-edit, describe, music, lyrics, video, video-edit, describe-video, change, change-result) and
                // `ARTLAB_SETUP_OPEN=<name>`: Helper instructions at a task, one of the person's open
                // (docs/prompt-helper.md#your-own-instructions).
                if let Some(t) = std::env::var("ARTLAB_SETUP_TASK").ok().and_then(|t| artlab_core::wording::WordingTask::from_key(&t)) {
                    s.setup.wording_task = t;
                }
                s.setup.wording_open = std::env::var("ARTLAB_SETUP_OPEN").ok();
                // `ARTLAB_SETUP_ROW=<download id>`: a 3D row opened.
                if let Ok(id) = std::env::var("ARTLAB_SETUP_ROW") {
                    s.setup.open = artlab_engines::catalog::WEIGHT_SETS.iter().find(|w| w.id == id).map(|w| w.id);
                }
            }
            Ok("delete") => {
                if let Some(a) = s.selected_asset().cloned()
                    && let Some(i) = a.step(Step::Model).and_then(|r| r.current)
                {
                    let lib = s.runner.library();
                    let used_by = lib
                        .used_by(&a, Step::Model, i)
                        .into_iter()
                        .map(|(st, k)| format!("{} v{}", st.label(), a.step(st).map_or(k + 1, |r| r.number(k))))
                        .collect();
                    let what = format!("3D model v{}", a.step(Step::Model).map_or(i + 1, |r| r.number(i)));
                    s.delete_ask =
                        Some(DeleteAsk { asset: a.id.clone(), version: Some((Step::Model, i)), what, used_by, own_move: None, stem: None });
                }
            }
            Ok("fix") => {
                s.workspace = Workspace::Paint;
                let lib = s.runner.library();
                let model = s.selected_asset().and_then(|a| a.current(Step::Model).map(|r| lib.abs(a, r)));
                if let (Some(id), Some(m)) = (s.selected.clone(), model) {
                    s.fix = Some(crate::fix::FixState::new(&id, &m));
                }
            }
            Ok("straighten") => {
                s.workspace = Workspace::Model;
                let lib = s.runner.library();
                let model = s.selected_asset().and_then(|a| a.current(Step::Model).map(|r| lib.abs(a, r)));
                if let (Some(asset), Some(model)) = (s.selected.clone(), model) {
                    let guess = artlab_pipeline::straighten_guess(&model).ok().map(|(x, _)| x);
                    s.straighten = Some(StraightenForm { asset, model, x: guess.unwrap_or(0.0), z: 0.0, guess });
                }
            }
            Ok("brush") => {
                (s.workspace, s.image_tab) = (Workspace::Image, ImageTab::Edit);
                let lib = s.runner.library();
                let pic = s.selected_asset().and_then(|a| a.current(Step::Picture).map(|r| lib.abs(a, r)));
                if let (Some(id), Some(p)) = (s.selected.clone(), pic) {
                    s.edit = BrushState::new(&id, Step::Picture, &p).ok();
                    if let Some(b) = &mut s.edit {
                        // A sample stroke, so a screenshot shows what painting looks like.
                        let (w, h) = (b.mask.width() as f32, b.mask.height() as f32);
                        b.stamp(egui::pos2(w * 0.45, h * 0.3), egui::pos2(w * 0.55, h * 0.45));
                    }
                }
            }
            _ => {}
        }
        Ok(s)
    }

    pub fn refresh_assets(&mut self) {
        let lib = self.runner.library();
        let all = lib.list();
        for a in &all {
            if a.hidden {
                self.hidden.insert(a.id.clone())
            } else {
                self.hidden.remove(&a.id)
            };
        }
        // Shown before and hidden now: a run made while hidden assets are shown hid it. Say so, or it seems lost later.
        let newly: Vec<String> = (all.iter().filter(|a| a.hidden))
            .filter(|a| self.show_hidden && self.assets.iter().any(|b| b.id == a.id && !b.hidden))
            .map(|a| a.name.clone())
            .collect();
        // One that is hidden no more, but still in the encrypted folder, comes when it is out: its files move until then.
        self.assets = all.into_iter().filter(|a| self.show_hidden || !(a.hidden || lib.encrypted(&a.id))).collect();
        self.music.voices = self.runner.list_voices(self.show_hidden);
        self.pics.styles = self.runner.list_styles(self.show_hidden);
        let valid_style = |id: &Option<String>| id.as_deref().is_some_and(|x| self.pics.styles.iter().any(|(s, _)| s.id == x));
        if self.pics.form.style_id.is_some() && !valid_style(&self.pics.form.style_id) {
            self.pics.form.style_id = None;
        }
        if self.pics.compose.style_id.is_some() && !valid_style(&self.pics.compose.style_id) {
            self.pics.compose.style_id = None;
        }
        if self.pics.edit.style_id.is_some() && !valid_style(&self.pics.edit.style_id) {
            self.pics.edit.style_id = None;
        }
        if self.gen_form.style_id.is_some() && !valid_style(&self.gen_form.style_id) {
            self.gen_form.style_id = None;
        }
        for name in newly {
            self.toast(format!("\"{name}\" is hidden now, like all you make while hidden assets are shown."), false);
        }
        self.setup.disk = None;
        self.meta.invalidate();
        self.inputs.clear();
        self.music.records.forget_rows();
        self.skins.clear();
        self.skin_blocked.clear();
        self.own_moves = None;
    }

    /// Whether the current version of `step` is built on something no longer current.
    pub fn stale(&mut self, a: &Asset, step: Step) -> Option<Stale> {
        let dir = self.runner.library().dir(&a.id);
        let cache = &mut self.inputs;
        a.stale(step, &mut |rel| cache.entry(dir.join(rel)).or_insert_with_key(|p| Record::inputs_of(p)).clone())
    }

    /// The model the viewer should show for `a`: the most finished one that is up to date.
    pub fn shown_model(&mut self, a: &Asset) -> Option<PathBuf> {
        let lib = self.runner.library();
        let dir = lib.dir(&a.id);
        let cache = &mut self.inputs;
        a.shown_model(&mut |rel| cache.entry(dir.join(rel)).or_insert_with_key(|p| Record::inputs_of(p)).clone()).map(|r| lib.abs(a, r))
    }

    /// The seed a picture was drawn with (from its record).
    pub fn seed_of(&mut self, picture: &std::path::Path) -> Option<u64> {
        if let Some(&v) = self.seeds.get(picture) {
            return v;
        }
        let v = self.meta.record(picture).and_then(|r| r.settings.get("seed").and_then(|s| s.as_u64()));
        self.seeds.insert(picture.to_path_buf(), v);
        v
    }

    pub fn rig_report(&mut self, glb: &std::path::Path) -> Option<RigReport> {
        self.rig_reports.entry(glb.to_path_buf()).or_insert_with(|| RigReport::beside(glb)).clone()
    }

    /// UniMate's labels of a rig (read once; [`Studio::forget_rig`] after a change).
    pub fn rig_labels(&mut self, glb: &std::path::Path, asset: &artlab_core::Asset) -> Option<artlab_pipeline::RigLabels> {
        self.rig_labels
            .entry(glb.to_path_buf())
            .or_insert_with(|| {
                artlab_pipeline::rig_labels(glb, asset).map_err(|e| tracing::warn!("labels of {}: {e:#}", glb.display())).ok()
            })
            .clone()
    }

    /// Read a rig's report and labels again (its body type or labels changed).
    pub fn forget_rig(&mut self, glb: &std::path::Path) {
        self.rig_reports.remove(glb);
        self.rig_labels.remove(glb);
    }

    pub fn views_report(&mut self, glb: &std::path::Path) -> Option<ViewsReport> {
        self.views_reports.entry(glb.to_path_buf()).or_insert_with(|| ViewsReport::beside(glb)).clone()
    }

    pub fn model_detail(&mut self, glb: &std::path::Path) -> Option<ModelDetail> {
        self.model_details.entry(glb.to_path_buf()).or_insert_with(|| ModelDetail::of(glb)).clone()
    }

    pub fn split_report(&mut self, glb: &std::path::Path) -> Option<SplitReport> {
        self.split_reports.entry(glb.to_path_buf()).or_insert_with(|| SplitReport::beside(glb)).clone()
    }

    pub fn sheet_report(&mut self, glb: &std::path::Path) -> Option<SheetReadyReport> {
        self.sheet_reports.entry(glb.to_path_buf()).or_insert_with(|| SheetReadyReport::beside(glb)).clone()
    }

    pub fn game_report(&mut self, glb: &std::path::Path) -> Option<GameReadyReport> {
        self.reports.entry(glb.to_path_buf()).or_insert_with(|| GameReadyReport::beside(glb)).clone()
    }

    /// LATO.2's reach on a 3D model: None while it is being worked out (the first call starts that).
    pub fn lato_reach(&mut self, model: &std::path::Path, ctx: &egui::Context) -> Option<Result<artlab_pipeline::LatoReach, String>> {
        let slot = self.lato_reach.entry(model.to_path_buf()).or_insert_with(|| {
            let slot = Arc::new(Mutex::new(None));
            let (out, path, ctx) = (slot.clone(), model.to_path_buf(), ctx.clone());
            std::thread::spawn(move || {
                let r = artlab_pipeline::lato_reach(&path).map_err(|e| format!("{e:#}"));
                *out.lock().unwrap() = Some(r);
                ctx.request_repaint();
            });
            slot
        });
        slot.lock().unwrap().clone()
    }

    pub fn moves_report(&mut self, glb: &std::path::Path) -> Vec<MoveReport> {
        self.move_reports.entry(glb.to_path_buf()).or_insert_with(|| artlab_pipeline::moves_beside(glb).unwrap_or_default()).clone()
    }

    pub fn refresh_status(&mut self) {
        self.status = self.runner.status();
        self.setup.disk = None;
        let r = artlab_engines::catalog::Resolved::new(&self.runner.settings());
        self.sets_ready = [r.qwen_image().is_ok(), r.h3(false, false).is_ok(), r.ace_music().is_ok(), r.helper(None).is_some()];
    }

    /// Whether the set in use for `m` has all its files (Qwen-Image, H3, ACE Music, helper).
    pub fn set_ready(&self, m: artlab_core::settings::SetModel) -> bool {
        use artlab_core::settings::SetModel::*;
        self.sets_ready[match m {
            QwenImage => 0,
            H3 => 1,
            AceMusic => 2,
            Helper => 3,
        }]
    }

    pub fn selected_asset(&self) -> Option<&Asset> {
        let id = self.selected.as_ref()?;
        self.assets.iter().find(|a| &a.id == id)
    }

    pub fn toast(&mut self, text: impl Into<String>, error: bool) {
        let text = text.into();
        let hidden = self.show_hidden;
        self.notes.push(Toast { text: text.clone(), error, at: Instant::now(), hidden });
        if self.notes.len() > 50 {
            self.notes.remove(0);
            self.notes_seen = self.notes_seen.saturating_sub(1);
        }
        self.toasts.push(Toast { text, error, at: Instant::now(), hidden });
    }

    /// Whether `asset` is hidden and hidden ones aren't shown: messages about it say nothing of it.
    pub fn out_of_sight(&self, asset: Option<&str>) -> bool {
        !self.show_hidden && asset.is_some_and(|a| self.hidden.contains(a))
    }

    /// The running or queued task for `asset`, if any.
    pub fn active_task(&self, asset: &str) -> Option<(TaskId, &TaskView)> {
        current_task(&self.tasks, |t| t.asset.as_deref() == Some(asset))
    }

    /// The running or queued task working on `step` of `asset`.
    pub fn step_task(&self, asset: &str, step: Step) -> Option<(TaskId, TaskView)> {
        current_task(&self.tasks, |t| t.asset.as_deref() == Some(asset) && t.step == Some(step)).map(|(id, t)| (id, t.clone()))
    }

    pub fn all_ready(&self) -> bool {
        self.status.iter().all(|c| c.ready || c.optional)
    }

    pub fn ready(&self, id: &str) -> bool {
        self.status.iter().any(|c| c.id == id && c.ready)
    }
}

/// Among the active tasks that match: the running one, else the oldest queued (the next to start). A refine or hero
/// face queued after a build must not hide the build's progress behind "Waiting for the GPU".
fn current_task(tasks: &BTreeMap<TaskId, TaskView>, matches: impl Fn(&TaskView) -> bool) -> Option<(TaskId, &TaskView)> {
    let mut found = tasks.iter().filter(|(_, t)| t.active() && matches(t));
    let first = found.clone().next();
    found.find(|(_, t)| t.state == TaskState::Running).or(first).map(|(id, t)| (*id, t))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A Studio with its settings and Library (`lib`) in `dir`, never the person's own.
    pub(crate) fn studio_in(dir: &std::path::Path) -> Studio {
        // Tests run side by side and the variable is the process's: one at a time.
        static ONE: Mutex<()> = Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let config = dir.join("config/artlab");
        std::fs::create_dir_all(&config).unwrap();
        let settings = Settings { library_dir: dir.join("lib"), ..Default::default() };
        settings.save_to(&config.join("settings.json")).unwrap();
        unsafe { std::env::set_var("XDG_CONFIG_HOME", dir.join("config")) };
        Studio::new(false).unwrap()
    }
}

#[cfg(test)]
mod task_tests {
    use super::*;

    fn view(step: Step, state: TaskState) -> TaskView {
        TaskView { label: String::new(), asset: Some("a".into()), step: Some(step), progress: None, state, updated: Instant::now() }
    }

    #[test]
    fn running_task_wins_over_a_later_queued_one() {
        let mut tasks = BTreeMap::new();
        tasks.insert(1, view(Step::Model, TaskState::Done));
        tasks.insert(2, view(Step::Model, TaskState::Running));
        tasks.insert(3, view(Step::Model, TaskState::Queued));
        assert_eq!(current_task(&tasks, |t| t.step == Some(Step::Model)).map(|(id, _)| id), Some(2));
        tasks.get_mut(&2).unwrap().state = TaskState::Done;
        tasks.insert(4, view(Step::Model, TaskState::Queued));
        assert_eq!(current_task(&tasks, |t| t.step == Some(Step::Model)).map(|(id, _)| id), Some(3));
    }
}

/// Apply runner events to the studio state (every frame; cheap when idle).
pub fn pump_events(mut studio: ResMut<Studio>, mut viewer: ResMut<ViewerState>) {
    let events: Vec<Event> = {
        let rx = studio.events.lock().unwrap_or_else(|e| e.into_inner());
        rx.try_iter().collect()
    };
    if events.is_empty() {
        studio.tasks.retain(|_, t| t.active() || t.updated.elapsed().as_secs() < 30);
        return;
    }
    let mut assets_changed = false;
    let mut status_changed = false;
    for e in events {
        let quiet = crate::image_studio::extract_event(&mut studio, &e)
            || crate::image_studio::style_event(&mut studio, &e)
            || crate::music_studio::separate_event(&mut studio, &e)
            || crate::music_studio::voice_event(&mut studio, &e);
        let entry = studio.tasks.entry(e.task).or_insert_with(|| TaskView {
            label: e.label.clone(),
            asset: e.asset.clone(),
            step: e.step,
            progress: None,
            state: TaskState::Queued,
            updated: Instant::now(),
        });
        entry.updated = Instant::now();
        if e.step.is_some() {
            entry.step = e.step;
        }
        match &e.kind {
            EventKind::Queued => entry.state = TaskState::Queued,
            EventKind::Started => {
                entry.state = TaskState::Running;
                entry.progress = None;
                assets_changed |= e.asset.is_some();
            }
            EventKind::Progress(p) => {
                entry.state = TaskState::Running;
                entry.progress = Some(p.clone());
            }
            EventKind::Preview { step, png } => {
                entry.state = TaskState::Running;
                studio.image_preview = Some((e.task, *step, png.clone()));
            }
            EventKind::Found(_) => {}
            EventKind::Words(w) => {
                if let Some(h) = studio.helper.clone().filter(|h| h.task == e.task) {
                    crate::image_studio::helper_answer(&mut studio, &h, w.clone());
                    if let Some(h) = &mut studio.helper {
                        h.done = true;
                        h.note = w.note.clone();
                    }
                }
            }
            EventKind::StepDone(step) => {
                entry.progress = None;
                assets_changed = true;
                if *step == Step::GameReady {
                    // A LATO.2 run may have measured the model's ceiling.
                    studio.lato_reach.clear();
                }
                // A new model for the asset on screen: show it.
                if step.is_model() && e.asset == studio.selected {
                    viewer.follow_step = Some(*step);
                }
            }
            EventKind::MoveMade(id) => {
                // Pick the new move for the asset it was made from, so "Make the moves" plays it.
                if let Some(a) = e.asset.clone() {
                    let picks = studio
                        .move_picks
                        .entry(a)
                        .or_insert_with(|| artlab_core::moves::DEFAULT_MOVES.iter().map(|s| s.to_string()).collect());
                    if !picks.contains(id) {
                        picks.push(id.clone());
                    }
                }
                if !studio.out_of_sight(e.asset.as_deref()) {
                    studio.toast(format!("New move ready: {id}. Make the moves to put it on the character."), false);
                }
            }
            EventKind::VoiceMade(_) | EventKind::StyleMade(_) => {
                assets_changed = true;
            }
            EventKind::Finished => {
                entry.state = TaskState::Done;
                if studio.image_preview.as_ref().is_some_and(|(t, _, _)| *t == e.task) {
                    studio.image_preview = None;
                }
                assets_changed |= e.asset.is_some();
                crate::music_studio::record_saved(&mut studio, e.task, true);
                let helper = studio.helper.as_ref().is_some_and(|h| h.task == e.task);
                if e.asset.is_none() && !helper && !quiet {
                    status_changed = true;
                    // A rebuild may have dropped engine paths pinned to an older build; keep Setup's copy in step,
                    // or its Save would write them back.
                    studio.settings_edit.engines = studio.runner.settings().engines;
                    let msg = format!("{} finished", e.label);
                    studio.toast(msg, false);
                }
            }
            EventKind::Failed(msg) => {
                entry.state = TaskState::Failed(msg.clone());
                if studio.image_preview.as_ref().is_some_and(|(t, _, _)| *t == e.task) {
                    studio.image_preview = None;
                }
                crate::music_studio::record_saved(&mut studio, e.task, false);
                if studio.helper.as_ref().is_some_and(|h| h.task == e.task) {
                    studio.helper = None;
                }
                assets_changed = true;
                status_changed |= e.asset.is_none();
                let quiet = quiet || studio.out_of_sight(e.asset.as_deref());
                let msg = if quiet { format!("{}: stopped", e.label) } else { format!("{}: {msg}", e.label) };
                studio.toast(msg, true);
            }
            EventKind::Cancelled => {
                entry.state = TaskState::Cancelled;
                if studio.image_preview.as_ref().is_some_and(|(t, _, _)| *t == e.task) {
                    studio.image_preview = None;
                }
                crate::music_studio::record_saved(&mut studio, e.task, false);
                if studio.helper.as_ref().is_some_and(|h| h.task == e.task) {
                    studio.helper = None;
                }
                assets_changed = true;
                status_changed |= e.asset.is_none();
            }
        }
    }
    if assets_changed {
        studio.refresh_assets();
    }
    if status_changed {
        studio.refresh_status();
    }
    // Forget finished tasks after a while so the task list stays short.
    studio.tasks.retain(|_, t| t.active() || t.updated.elapsed().as_secs() < 30);
}

/// Before / after on Image · edit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compare {
    Before,
    After,
    Split,
}

/// Image · edit: the picture being changed and the stroke painted on it.
#[derive(Clone)]
pub struct BrushState {
    pub asset: AssetId,
    /// Picture or Back.
    pub step: Step,
    /// The picture shown and changed (every try starts from it).
    pub picture: PathBuf,
    /// The picture the session was opened with: the tries strip lists the versions made after it, so picking
    /// one to edit on keeps its siblings and later rounds in view.
    pub first: PathBuf,
    /// White where painted, at the picture's own size.
    pub mask: image::GrayImage,
    /// Brush radius in picture pixels.
    pub radius: f32,
    pub instruction: String,
    /// Change the whole picture (no stroke) instead of the painted area.
    pub whole: bool,
    /// How much the painted area may change.
    pub strength: f32,
    pub tries: u32,
    pub eraser: bool,
    pub compare: Compare,
    /// Masks before each stroke (Undo).
    pub history: Vec<image::GrayImage>,
    /// Last stroke point while dragging, in picture pixels.
    pub last: Option<egui::Pos2>,
    overlay: crate::mask_overlay::MaskOverlay,
    /// Cached flag: whether any pixel of `mask` is painted (avoids scanning millions of pixels per frame).
    has_paint: bool,
}

impl BrushState {
    /// A copy to go back to: without the strokes' Undo (big), and with a texture of its own.
    pub fn kept(&self) -> Self {
        Self { history: Vec::new(), overlay: Default::default(), ..self.clone() }
    }

    pub fn new(asset: &str, step: Step, picture: &std::path::Path) -> anyhow::Result<Self> {
        let (w, h) = artlab_geo::picture::dimensions(picture)?;
        Ok(Self {
            asset: asset.to_string(),
            step,
            picture: picture.to_path_buf(),
            first: picture.to_path_buf(),
            mask: image::GrayImage::new(w, h),
            radius: (w.max(h) as f32 / 40.0).max(6.0),
            instruction: String::new(),
            whole: false,
            strength: artlab_geo::brush::STRENGTH,
            tries: 2,
            eraser: false,
            compare: Compare::Before,
            history: Vec::new(),
            last: None,
            overlay: Default::default(),
            has_paint: false,
        })
    }

    /// Remember the mask before a new stroke (Undo goes back to it).
    pub fn begin_stroke(&mut self) {
        self.history.push(self.mask.clone());
        if self.history.len() > 30 {
            self.history.remove(0);
        }
    }

    pub fn undo(&mut self) {
        if let Some(m) = self.history.pop() {
            self.mask = m;
            self.has_paint = self.mask.pixels().any(|p| p.0[0] > 0);
            self.overlay.touch();
        }
    }

    /// Paint (or erase) a round brush along the segment `from` → `to` (picture pixels).
    pub fn stamp(&mut self, from: egui::Pos2, to: egui::Pos2) {
        let (w, h) = (self.mask.width() as i64, self.mask.height() as i64);
        let r = self.radius;
        let value = if self.eraser { 0 } else { 255 };
        let steps = ((to - from).length() / (r * 0.25).max(1.0)).ceil().max(1.0) as usize;
        for k in 0..=steps {
            let c = from + (to - from) * (k as f32 / steps as f32);
            let (x0, x1) = (((c.x - r).floor() as i64).max(0), ((c.x + r).ceil() as i64).min(w - 1));
            let (y0, y1) = (((c.y - r).floor() as i64).max(0), ((c.y + r).ceil() as i64).min(h - 1));
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let (dx, dy) = (x as f32 + 0.5 - c.x, y as f32 + 0.5 - c.y);
                    if dx * dx + dy * dy <= r * r {
                        self.mask.put_pixel(x as u32, y as u32, image::Luma([value]));
                    }
                }
            }
        }
        self.has_paint = if self.eraser { self.mask.pixels().any(|p| p.0[0] > 0) } else { true };
        self.overlay.touch();
    }

    /// Go on from another version (a try picked to edit on): the instruction and settings stay, and so does the
    /// painted area when the picture has the same size.
    pub fn move_to(&mut self, picture: &std::path::Path) {
        let size = artlab_geo::picture::dimensions(picture).ok();
        if size != Some(self.mask.dimensions()) {
            let (w, h) = size.unwrap_or(self.mask.dimensions());
            self.mask = image::GrayImage::new(w, h);
            self.radius = (w.max(h) as f32 / 40.0).max(6.0);
            self.history.clear();
            self.has_paint = false;
        }
        self.picture = picture.to_path_buf();
        self.compare = Compare::Before;
        self.last = None;
        self.overlay.touch();
    }

    pub fn clear(&mut self) {
        self.begin_stroke();
        self.mask.pixels_mut().for_each(|p| p.0[0] = 0);
        self.has_paint = false;
        self.overlay.touch();
    }

    pub fn painted(&self) -> bool {
        self.has_paint
    }

    pub fn sync_painted(&mut self) {
        self.has_paint = self.mask.pixels().any(|p| p.0[0] > 0);
    }

    /// The painted area as a translucent ember texture.
    pub fn overlay(&mut self, ctx: &egui::Context) -> Option<egui::TextureHandle> {
        let e = crate::theme::EMBER;
        let fill = egui::Color32::from_rgba_unmultiplied(e.r(), e.g(), e.b(), 150);
        self.overlay.show(ctx, &self.mask, self.last.is_some(), |v| if v > 0 { fill } else { egui::Color32::TRANSPARENT })
    }
}
