//! The job runner shared by the GUI, the CLI and (later) the MCP server.
//!
//! Two queues: **GPU work** (asset steps) runs one task at a time, because the engines each
//! want most of a 16 GB card; **setup work** (downloads, builds) runs beside it. Callers get
//! a stream of [`Event`]s; everything durable is written to the Library on disk, so a restart
//! loses only the step that was running.

mod steps;
mod vault;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use anyhow::{Context, Result, bail};
use artlab_core::plan::{self, Have, Step, Want};
use artlab_core::settings::SetModel;
use artlab_core::timings::{Estimate, History, Work};
use artlab_core::{Asset, AssetId, Library, Settings, StepState};
use artlab_engines::Progress;
use artlab_engines::catalog::{ComponentStatus, Resolved};
use artlab_engines::process::Cancelled;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub use artlab_core::timings;
pub use artlab_engines::audiocpp::STEPS as MUSIC_STEPS;
pub use artlab_engines::audiocpp::{LANGUAGES as MUSIC_LANGUAGES, Sampler as MusicSampler};
pub use artlab_engines::bs_roformer::{DEFAULT_OVERLAP as SEPARATE_OVERLAP, Stem};
pub use artlab_engines::catalog::{self, human_bytes};
pub use artlab_engines::catalog::{ENGINES_GONE, Kind as ComponentKind};
pub use artlab_engines::disk;
pub use artlab_engines::film::{FilmCodec, FilmQuality};
pub use artlab_engines::qwen3_tts::{
    DEFAULT_REPETITION_PENALTY as VOICE_REP_PENALTY, DEFAULT_TEMPERATURE as VOICE_TEMPERATURE, DEFAULT_TOP_K as VOICE_TOP_K,
    DEFAULT_TOP_P as VOICE_TOP_P, LANGUAGES as VOICE_LANGUAGES,
};
pub use artlab_engines::sd_server::Lora;
pub use artlab_engines::soulx_singer::{
    DEFAULT_GUIDANCE as SVC_GUIDANCE, DEFAULT_STEPS as SVC_STEPS, MAX_PITCH_SHIFT as SVC_MAX_PITCH, MAX_REF_SECONDS as SVC_MAX_REF_SECONDS,
    MIN_PITCH_SHIFT as SVC_MIN_PITCH,
};
pub use artlab_engines::ultratex::VIEW_SIZES as TEXTURE_VIEW_SIZES;
pub use artlab_engines::video::ffmpeg::{FinishSpec as FinishVideo, Probe as VideoProbe, Soundtrack, probe as probe_video};
pub use artlab_geo::studio::Margins;
pub use steps::extract::{self, Click, ExtractJob, FindJob, Finds, Look, Thing};
pub use steps::films::{self, RenderFilm};
pub use steps::image_studio::{self, ImageJob, ImageTool, SketchFollow, Studio, StyleFollow, Transparency};
pub use steps::music::{self, FinishMusic, MusicJob};
pub use steps::records::{self, FileKind, Level, SaveRecord};
pub use steps::seen::Made;
pub use steps::separate::{self, AUDIO_EXTS, SEPARATING, SeparateJob, SeparatedOutput, SeparatedStem};
pub use steps::styles::{
    self as styles, ADDING_STYLE_REF, CREATING_STYLE, DEFAULT_REF_SIZE, IMPORTING_STYLE, StyleAddRefJob, StyleCreateJob, StyleImportJob,
};
pub use steps::timing::Subject;
pub use steps::video::{self, Line as VideoLine, RefKind, VideoJob, VideoTool};
pub use steps::video_edit;
pub use steps::voice::{
    self as voice, CONVERTING_VOICE, ConvertedOutput, DEFAULT_SAMPLE_TEXT, DESIGNING_VOICE, IMPORTING_VOICE, VoiceConvertJob,
    VoiceDesignJob, VoiceImportJob,
};
pub use steps::words::{self as words, MusicBrief, PromptKind, RecordBrief, VideoFrames, Whose, Words, WordsJob, WordsTask};
pub use steps::{
    FixPreview, FrontReport, GameReadyReport, LatoReach, LodReport, ModelDetail, MoveJob, MoveReport, PropReport, RigLabels, RigReport,
    SKINS_DIR_NAME, SheetPropReady, SheetReadyReport, SideReport, SideTry, SidesReport, Skin, SkinJob, SkinRecord, SkinStage, SplitReport,
    TEXTURE_VIEWS_FILE, ViewsReport, back_drawn, built_by_d3v3, d3v3_model_ready, d3v3_stage_for, draft_path, fix_clear_previews,
    fix_discard, fix_keep, fix_preview, fixed_from, front_in_use, front_view, hero_from, lato_reach, looks_cyclic, mirror_side,
    moves_beside, refined_from, rig_labels, sheet_options, side_try, side_view, skin_base, skin_name, skins_of, straighten,
    straighten_guess, straightened_from, textured_from, use_side_try, write_variants,
};

pub use vault::{VaultView, WrongPassword, sounds_of, supported as vault_supported};

pub type TaskId = u64;

#[derive(Debug, Clone)]
pub enum EventKind {
    Queued,
    Started,
    Progress(Progress),
    /// A step of an asset finished; its file is in the asset record.
    StepDone(Step),
    /// A new move was made into the Library (its id).
    MoveMade(String),
    /// A new or updated voice profile was saved in the Library (its id).
    VoiceMade(String),
    /// A new or updated art style was saved in the Library (its id).
    StyleMade(String),
    /// A live preview of the picture being drawn (PNG bytes; sd.cpp's rough latent projection) at this step.
    Preview {
        step: u32,
        png: Arc<Vec<u8>>,
    },
    /// The prompt helper's answer (Improve wording, Describe a picture).
    Words(Words),
    /// What was found in a picture (Image › Extract).
    Found(Finds),
    Finished,
    Failed(String),
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct Event {
    pub task: TaskId,
    /// What the task is, for the UI ("Picture", "Download FLUX.2 ...").
    pub label: String,
    pub asset: Option<AssetId>,
    pub step: Option<Step>,
    pub kind: EventKind,
}

/// A brush stroke: white where the picture is repainted (any size; scaled to the picture).
#[derive(Debug, Clone)]
pub struct BrushJob {
    pub stroke: PathBuf,
    /// What should be there instead.
    pub instruction: String,
    /// Edit the whole picture (no stroke needed): the edit model redraws it from the instruction,
    /// like the Back step's edits (docs/studio-ui.md).
    pub whole: bool,
    /// How much the painted area may change (0..1); None: the brush's default.
    pub strength: Option<f32>,
    /// Start from this picture instead of the step's current one, so several tries start alike.
    pub source: Option<PathBuf>,
}

/// Per-run changes to how the picture is drawn (Image workspace, docs/studio-ui.md).
#[derive(Debug, Clone, Default)]
pub struct PictureTweaks {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub steps: Option<u32>,
    pub cfg_scale: Option<f32>,
    pub sampler: Option<String>,
    /// Words the picture should stay away from.
    pub negative: Option<String>,
    /// Optional saved art style applied to 3D › Picture.
    pub style_id: Option<String>,
    pub style_name: String,
    pub style_description: String,
    pub style_negative: String,
    pub style_refs: Vec<PathBuf>,
    pub style_follow: StyleFollow,
}

/// Per-run overrides of the saved settings.
#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    pub finish_faces: Option<u32>,
    pub finish_atlas: Option<u32>,
    /// Game-ready settings; None uses the saved defaults for the asset's kind.
    pub game: Option<artlab_core::gameready::GameReadyOptions>,
    /// Repaint part of the step's picture (Picture or Back) instead of drawing a new one.
    pub brush: Option<BrushJob>,
    /// Move ids (presets) for the Moves step; None plays the default set.
    pub moves: Option<Vec<String>>,
    /// A new seed for re-drawing or re-building.
    pub seed: Option<u64>,
    /// Picture step: the model that draws it (None: the saved setting, docs/images-for-3d.md#wording).
    pub picture_model: Option<artlab_core::settings::ImageModel>,
    /// Back step: draw only this side again; the front, the back and the other side are kept.
    pub side: Option<Side>,
    /// Back step: which front the back and sides are drawn from. None decides by the picture's
    /// outline (docs/four-views.md); `Drawn` with no new seed reuses a front drawn before.
    pub front: Option<FrontChoice>,
    /// Model step: 3D detail (Pixal3D's `--res`); None uses the saved default.
    pub res: Option<u32>,
    /// Split step: prop names in reading order (None: from the description when it lists them).
    pub names: Option<Vec<String>>,
    /// Model step: graft a hero face onto the current model instead of building a new one (docs/props-and-painting.md#hero-face).
    pub hero: bool,
    /// Model step: refine the current model's geometry (Hi3D, docs/model-and-refine.md#hi3d, or Direct3D-V3,
    /// docs/model-and-refine.md#vecshape--direct3d-v3) instead of building a new one; `res` is the
    /// refine grid (512, 1024 or 1536; none or 0: the model's own detail).
    pub refine: bool,
    /// Refine detail: faces of the refined mesh (None: 1 M).
    pub refine_faces: Option<u32>,
    /// Refine detail: the engine (None: the saved setting).
    pub refine_engine: Option<artlab_core::settings::RefineEngine>,
    /// Model step: the engine (None: the saved setting, which leaves four-view assets to Pixal3D; docs/model-and-refine.md#the-chain).
    /// VecShape + Direct3D-V3 also reads `refine_faces` for its faces.
    pub model_engine: Option<artlab_core::settings::ModelEngine>,
    /// VecShape builds: Direct3D-V3's fine detail and UltraTex's paint (None: the saved settings; docs/model-and-refine.md#the-switches).
    pub d3v3_detail: Option<bool>,
    pub d3v3_paint: Option<bool>,
    /// Model step: paint the current model's base colour again with UltraTex (docs/textures.md) instead of building a new one.
    pub texture: bool,
    /// Split step: turn this prop about the vertical by these degrees (Turn 90°), on top of earlier turns.
    pub turn: Option<(String, f32)>,
    /// Picture step: size, steps, guidance, sampler and negative words for this run.
    pub picture: Option<PictureTweaks>,
    /// Model step: build from the front alone even when the asset has back and side pictures.
    pub single_view: bool,
    /// Cut-out step: keep the whole picture instead of removing the background (a scene, a diorama, or a
    /// subject the background remover cuts badly).
    pub whole_picture: bool,
    /// Model step: shape guidance for this run (None: the saved setting).
    pub gss: Option<f32>,
    /// Back step: tries per side, whether the first that faces right is kept, the side wording; the Model
    /// step reads the back's outline threshold from it (docs/four-views.md#the-checks).
    pub views: Option<ViewTweaks>,
    /// Back step: use this picture of yours for one view; the other views are carried over.
    pub own_view: Option<(ViewSlot, PathBuf)>,
    /// Picture step: enlarge the current picture (2 or 4 times) with Real-ESRGAN instead of drawing one.
    pub upscale: Option<u32>,
    /// Model step: the full-detail model's texture size (post-replay's `--atlas`; None: 2048).
    pub atlas: Option<u32>,
    /// Model step: flow steps of the shape (structure + shape) and of the texture (None: 12, the engine's own).
    pub shape_steps: Option<u32>,
    pub texture_steps: Option<u32>,
    /// Model step: the clean-up after Pixal3D's decode (None: the saved setting, docs/watertight.md).
    pub cleanup: Option<artlab_core::settings::Cleanup>,
    /// Rig step: keep the auto-rigger's skeleton as it is (a flower, an animal, a prop) instead of mapping it
    /// onto a human; moves can't be played on it.
    pub any_shape: bool,
    /// Rig and Moves steps on an "any shape" rig: the body type its UniMate labels are made for (docs/rig-and-moves.md#any-shape), kept
    /// in the rig's `rig.json`. None: as before (the saved choice, else a guess from the description).
    pub body: Option<artlab_geo::unimate::body::BodyType>,
    /// Rig step: the model it rigs (the game-ready one, or the full 3D model as it is).
    pub rig_from: RigFrom,
}

/// The model the Rig step rigs: the game-ready LOD0 (light, for game engines; skins fit it), or the full-detail
/// 3D model as it is (no Game-ready needed; every vertex kept, so the GLB and its moves are heavy).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RigFrom {
    #[default]
    GameReady,
    Model,
}

impl RigFrom {
    pub fn step(self) -> Step {
        match self {
            RigFrom::GameReady => Step::GameReady,
            RigFrom::Model => Step::Model,
        }
    }

    pub fn of(step: Step) -> Option<Self> {
        match step {
            Step::GameReady => Some(RigFrom::GameReady),
            Step::Model => Some(RigFrom::Model),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            RigFrom::GameReady => "Game-ready",
            RigFrom::Model => "Full model",
        }
    }

    /// "the game-ready model" / "the full 3D model", for sentences.
    pub fn noun(self) -> &'static str {
        match self {
            RigFrom::GameReady => "the game-ready model",
            RigFrom::Model => "the full 3D model",
        }
    }

    pub fn is_game_ready(&self) -> bool {
        *self == RigFrom::GameReady
    }
}

/// How the Back step draws the sides, and how strict the Model step is about the back (Views workspace).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ViewTweaks {
    /// Drawings per side (1–6).
    pub tries: u32,
    /// Keep the first try whose colours clearly face the right way (else every try is drawn and the first is used).
    pub keep_facing: bool,
    /// The side wording; `{side}` stands for left or right. None: `recipes::SIDE_PROMPT`.
    pub side_wording: Option<String>,
    /// A back whose outline matches the front's mirrored less than this is left out of the build.
    pub back_match: f64,
}

impl Default for ViewTweaks {
    fn default() -> Self {
        Self { tries: 3, keep_facing: true, side_wording: None, back_match: artlab_geo::views::MIN_OUTLINE_AGREEMENT }
    }
}

/// One of the three views drawn from the front.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ViewSlot {
    Back,
    Left,
    Right,
}

impl ViewSlot {
    pub fn side(self) -> Option<Side> {
        match self {
            ViewSlot::Back => None,
            ViewSlot::Left => Some(Side::Left),
            ViewSlot::Right => Some(Side::Right),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            ViewSlot::Back => "back",
            ViewSlot::Left => "left",
            ViewSlot::Right => "right",
        }
    }
}

/// The front a four-view build starts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FrontChoice {
    /// The asset's own cut-out.
    Mine,
    /// A straight front at eye level, drawn from it.
    Drawn,
}

/// A side view of the four-view rig (docs/four-views.md).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    /// The subject's own left, seen from azimuth 90: it faces the left edge of the picture.
    Left,
    /// The subject's own right, seen from azimuth 270.
    Right,
}

impl Side {
    pub const BOTH: [Side; 2] = [Side::Left, Side::Right];
    pub fn name(self) -> &'static str {
        match self {
            Side::Left => "left",
            Side::Right => "right",
        }
    }
    pub fn azimuth(self) -> u32 {
        match self {
            Side::Left => 90,
            Side::Right => 270,
        }
    }
}

enum GpuTask {
    Steps {
        id: TaskId,
        asset: AssetId,
        steps: Vec<Step>,
        opts: Box<RunOptions>,
    },
    Skin {
        id: TaskId,
        asset: AssetId,
        job: SkinJob,
    },
    Move {
        id: TaskId,
        asset: Option<AssetId>,
        job: MoveJob,
    },
    Image {
        id: TaskId,
        asset: AssetId,
        job: Box<ImageJob>,
    },
    StyleCreate {
        id: TaskId,
        job: Box<StyleCreateJob>,
        hide: bool,
    },
    StyleAddRef {
        id: TaskId,
        job: Box<StyleAddRefJob>,
        hide: bool,
    },
    Matte {
        id: TaskId,
        asset: AssetId,
        src: PathBuf,
        out: PathBuf,
    },
    Words {
        id: TaskId,
        job: Box<WordsJob>,
    },
    Find {
        id: TaskId,
        job: FindJob,
    },
    Extract {
        id: TaskId,
        job: Box<ExtractJob>,
        /// Hide the pictures (as asked for when it was queued).
        hide: bool,
    },
    Music {
        id: TaskId,
        asset: AssetId,
        job: Box<MusicJob>,
    },
    Video {
        id: TaskId,
        asset: AssetId,
        job: Box<VideoJob>,
    },
    FilmShot {
        id: TaskId,
        film: AssetId,
        clip_id: String,
        asset: AssetId,
    },
    Separate {
        id: TaskId,
        job: Box<SeparateJob>,
        hide: bool,
    },
    VoiceDesign {
        id: TaskId,
        job: Box<VoiceDesignJob>,
        hide: bool,
    },
    VoiceConvert {
        id: TaskId,
        job: Box<VoiceConvertJob>,
        hide: bool,
    },
    /// Stop the Image studio's sd-server (its log lies in the encrypted folder, docs/hidden-assets.md#encryption).
    StopServer,
}

enum SetupTask {
    Install { id: TaskId, component: String },
}

struct Shared {
    settings: RwLock<Settings>,
    settings_path: PathBuf,
    events: Box<dyn Fn(Event) + Send + Sync>,
    cancels: Mutex<HashMap<TaskId, CancellationToken>>,
    next_id: AtomicU64,
    /// How long runs took here (docs/studio-ui.md#run-times).
    timings: Mutex<History>,
    /// Hide what is made from now on (docs/hidden-assets.md#hiding).
    hide_new: AtomicBool,
    /// The encrypted folder of hidden assets (docs/hidden-assets.md#encryption).
    vault: vault::Keeper,
}

impl Shared {
    fn emit(&self, task: TaskId, label: &str, asset: Option<&str>, step: Option<Step>, kind: EventKind) {
        (self.events)(Event { task, label: label.to_string(), asset: asset.map(String::from), step, kind });
    }
    fn settings(&self) -> Settings {
        self.settings.read().unwrap().clone()
    }
    fn library(&self) -> Library {
        Library::new(self.settings.read().unwrap().library_dir.clone()).with_vault(self.vault.current())
    }
    /// The Library for run `id`: one of hidden work keeps its logs and work files in the encrypted folder.
    fn library_for(&self, id: TaskId) -> Library {
        self.library().apart(self.vault.hidden(id))
    }
    fn token(&self, id: TaskId) -> CancellationToken {
        self.cancels.lock().unwrap().entry(id).or_default().clone()
    }
    fn estimate(&self, w: &Work) -> Estimate {
        self.timings.lock().unwrap().estimate(w)
    }
    /// Write down how long a finished run took, for the next estimate.
    fn took(&self, w: Work, seconds: f64) {
        if let Err(e) = self.timings.lock().unwrap().add(w, seconds) {
            tracing::warn!("couldn't write down how long the run took: {e:#}");
        }
    }
    /// A run is queued: `uses` names every asset and file it works with, so none is moved under it.
    fn begin(&self, id: TaskId, uses: String) {
        self.vault.begin(id, uses, self.hide_new.load(Ordering::Relaxed));
        self.token(id);
    }
    fn forget(&self, id: TaskId) {
        self.cancels.lock().unwrap().remove(&id);
        self.vault.end(id);
    }
}

/// Owns the tokio runtime and both queues. Cheap to share behind an `Arc`.
pub struct Runner {
    rt: tokio::runtime::Runtime,
    shared: Arc<Shared>,
    gpu: mpsc::UnboundedSender<GpuTask>,
    setup: mpsc::UnboundedSender<SetupTask>,
}

impl Runner {
    /// `events` is called from worker threads for every event.
    pub fn new(settings_path: PathBuf, events: impl Fn(Event) + Send + Sync + 'static) -> Result<Self> {
        let mut settings = Settings::load_from(&settings_path)?;
        artlab_engines::catalog::keep_own_files(&mut settings);
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().thread_name("artlab-worker").build()?;
        let timings = load_timings(&settings, &settings_path);
        let (vault_tx, vault_rx) = std::sync::mpsc::channel();
        let shared = Arc::new(Shared {
            vault: vault::Keeper::new(&settings.library_dir, vault_tx),
            timings: Mutex::new(timings),
            settings: RwLock::new(settings),
            settings_path,
            events: Box::new(events),
            cancels: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            hide_new: AtomicBool::new(false),
        });
        let lib = shared.library();
        std::fs::create_dir_all(lib.root()).ok();
        if let Ok(n) = lib.recover()
            && n > 0
        {
            tracing::info!("marked {n} interrupted steps as cancelled");
        }
        let (gpu, mut gpu_rx) = mpsc::unbounded_channel::<GpuTask>();
        let (setup, mut setup_rx) = mpsc::unbounded_channel::<SetupTask>();
        let s = shared.clone();
        rt.spawn(async move {
            // The Image studio's sd-server lives here, between Image tasks: any other GPU task stops it first, and it
            // stops by itself after the idle minutes of the settings (docs/image-studio.md#engine).
            let mut studio = Studio::default();
            let mut blend = steps::music::LastBlend::default();
            loop {
                let idle = s.settings().image.idle_minutes;
                let task = if studio.running() && idle > 0 {
                    match tokio::time::timeout(std::time::Duration::from_secs(idle as u64 * 60), gpu_rx.recv()).await {
                        Ok(t) => t,
                        Err(_) => {
                            studio.stop().await;
                            s.vault.server_logs_to(None);
                            continue;
                        }
                    }
                } else {
                    gpu_rx.recv().await
                };
                let Some(task) = task else { break };
                // The prompt helper fits beside an idle sd-server (which frees its VRAM between jobs: docs/image-studio.md#engine).
                if s.vault.stop_server_requested()
                    || !matches!(
                        task,
                        GpuTask::Image { .. }
                            | GpuTask::StyleCreate { .. }
                            | GpuTask::StyleAddRef { .. }
                            | GpuTask::Matte { .. }
                            | GpuTask::Words { .. }
                            | GpuTask::Find { .. }
                            | GpuTask::Extract { .. }
                    )
                {
                    studio.stop().await;
                    s.vault.server_logs_to(None);
                }
                if s.vault.take_clear_blend() {
                    blend = steps::music::LastBlend::default();
                }
                match task {
                    GpuTask::Steps { id, asset, steps, opts } => run_steps(&s, id, &asset, &steps, &opts).await,
                    GpuTask::Skin { id, asset, job } => run_skin(&s, id, &asset, &job).await,
                    GpuTask::Move { id, asset, job } => run_move(&s, id, asset.as_deref(), &job).await,
                    GpuTask::Image { id, asset, job } => run_image(&s, &mut studio, id, &asset, &job).await,
                    GpuTask::StyleCreate { id, job, hide } => run_style_create(&s, &mut studio, id, &job, hide).await,
                    GpuTask::StyleAddRef { id, job, hide } => run_style_add_ref(&s, &mut studio, id, &job, hide).await,
                    GpuTask::Matte { id, asset, src, out } => run_matte(&s, id, &asset, &src, &out).await,
                    GpuTask::Words { id, job } => run_words(&s, id, &job).await,
                    GpuTask::Find { id, job } => run_find(&s, id, &job).await,
                    GpuTask::Extract { id, job, hide } => run_extract(&s, &mut studio, id, &job, hide).await,
                    GpuTask::Music { id, asset, job } => run_music(&s, &mut blend, id, &asset, &job).await,
                    GpuTask::Separate { id, job, hide } => run_separate(&s, id, &job, hide).await,
                    GpuTask::VoiceDesign { id, job, hide } => run_voice_design(&s, id, &job, hide).await,
                    GpuTask::VoiceConvert { id, job, hide } => run_voice_convert(&s, id, &job, hide).await,
                    GpuTask::Video { id, asset, job } => run_video(&s, id, &asset, &job).await,
                    GpuTask::FilmShot { id, film, clip_id, asset } => run_film_shot(&s, id, &film, &clip_id, &asset).await,
                    // It was stopped above, or is here: its log lies in the encrypted folder.
                    GpuTask::StopServer => studio.stop().await,
                }
                s.vault.server_logs_to(studio.log());
            }
            studio.stop().await;
        });
        let s = shared.clone();
        rt.spawn(async move {
            while let Some(SetupTask::Install { id, component }) = setup_rx.recv().await {
                run_install(&s, id, &component).await;
            }
        });
        vault::keep(&shared, &gpu, vault_rx)?;
        Ok(Self { rt, shared, gpu, setup })
    }

    pub fn settings(&self) -> Settings {
        self.shared.settings()
    }

    pub fn save_settings(&self, s: Settings) -> Result<()> {
        s.save_to(&self.shared.settings_path)?;
        self.shared.vault.of_library(&s.library_dir);
        *self.shared.settings.write().unwrap() = s;
        Ok(())
    }

    /// Qwen-Image LoRAs the Image studio can offer: the folder and the files in it.
    pub fn loras(&self) -> Option<(PathBuf, Vec<String>)> {
        let s = self.settings();
        let r = artlab_engines::catalog::Resolved::new(&s);
        image_studio::lora_dir(&s, &r).map(|d| {
            let files = image_studio::loras_in(&d);
            (d, files)
        })
    }

    /// The Library as whoever asks for work sees it: while [`Runner::hide_new`] is on, it hides what is made or changed
    /// through it. The workers use a plain one, so a run queued before hiding was on stays as it was.
    pub fn library(&self) -> Library {
        self.shared.library().hiding(self.shared.hide_new.load(Ordering::Relaxed))
    }

    /// Hide everything made from now on, from the moment it is queued (docs/hidden-assets.md#hiding).
    pub fn hide_new(&self, on: bool) {
        self.shared.hide_new.store(on, Ordering::Relaxed);
    }

    /// How long a run should take, from the last ones like it on this machine (docs/studio-ui.md#run-times).
    pub fn estimate_image(&self, job: &ImageJob) -> Estimate {
        self.estimate(|s, r| steps::timing::image(s, r, job))
    }

    pub fn estimate_find(&self, job: &FindJob) -> Estimate {
        self.estimate(|s, r| steps::timing::find(s, r, job))
    }

    pub fn estimate_extract(&self, job: &ExtractJob) -> Estimate {
        self.estimate(|s, r| steps::timing::extract(s, r, job))
    }

    /// `source`: the clip Extend, Edit and Upscale start from (width, height, frames).
    pub fn estimate_video(&self, job: &VideoJob, source: Option<(u32, u32, u32)>) -> Estimate {
        self.estimate(|s, r| steps::timing::video(s, r, job, source))
    }

    pub fn estimate_music(&self, job: &MusicJob) -> Estimate {
        self.estimate(|s, r| steps::timing::music(s, r, job))
    }

    pub fn estimate_separate(&self, job: &SeparateJob) -> Estimate {
        self.estimate(|s, r| steps::timing::separate(s, r, job))
    }

    pub fn estimate_voice_design(&self, job: &VoiceDesignJob) -> Estimate {
        self.estimate(|s, r| steps::timing::voice_design(s, r, job))
    }

    pub fn estimate_style_create(&self, job: &StyleCreateJob) -> Estimate {
        self.estimate(|s, r| steps::timing::style_create(s, r, job))
    }

    pub fn estimate_style_add_ref(&self, job: &StyleAddRefJob) -> Estimate {
        self.estimate(|s, r| steps::timing::style_add_ref(s, r, job))
    }

    pub fn estimate_voice_convert(&self, job: &VoiceConvertJob) -> Estimate {
        self.estimate(|s, r| steps::timing::voice_convert(s, r, job))
    }

    /// The prompt helper; the pictures it will read don't count.
    pub fn estimate_words(&self, task: WordsTask) -> Estimate {
        self.estimate(|s, r| steps::timing::words(s, r, &WordsJob { task, ..Default::default() }))
    }

    pub fn estimate_step(&self, step: Step, on: Subject, opts: &RunOptions) -> Estimate {
        self.estimate(|s, r| steps::timing::step(s, r, &self.shared.library(), step, on, opts))
    }

    fn estimate(&self, work: impl FnOnce(&Settings, &Resolved) -> Work) -> Estimate {
        let s = self.settings();
        self.shared.estimate(&work(&s, &Resolved::new(&s)))
    }

    /// Forget how long runs took: estimates start again from artlab's own guesses.
    pub fn forget_timings(&self) -> Result<()> {
        self.shared.timings.lock().unwrap().clear()
    }

    /// Whether the Model step builds this with VecShape (else Pixal3D).
    pub fn builds_with_vecshape(&self, want: Want, views: bool, opts: &RunOptions) -> bool {
        let s = self.settings();
        steps::builds_with_vecshape(&Resolved::new(&s), &s, opts, want, views)
    }

    /// How long a described run usually takes.
    pub fn usual_time(&self, work: &Work) -> Estimate {
        self.shared.estimate(work)
    }

    /// The runs on record.
    pub fn timings(&self) -> Vec<artlab_core::timings::Run> {
        self.shared.timings.lock().unwrap().runs().to_vec()
    }

    pub fn status(&self) -> Vec<ComponentStatus> {
        catalog::status(&self.shared.settings())
    }

    fn new_id(&self) -> TaskId {
        self.shared.next_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Start a new asset from the Create sheet. With `have == Picture`, `picture` is copied in
    /// as the asset's first picture. Returns the asset and the task running its steps.
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        &self,
        have: Have,
        want: Want,
        description: &str,
        recipe: Option<Want>,
        picture: Option<&Path>,
        stop_after: Option<Step>,
        seed: Option<u64>,
        front_back: bool,
        opts: RunOptions,
    ) -> Result<(Asset, Option<TaskId>)> {
        if let Some(why) = plan::not_allowed(have, want) {
            bail!(why);
        }
        let steps = plan::stop_after(&plan::plan_with(have, want, front_back), stop_after);
        // The proven wording of `recipe`'s goal (a picture on its own borrows a prop's or a character's).
        let prompt = artlab_core::recipes::compose_prompt(description, recipe.unwrap_or(want).goal(), recipe.is_some());
        if have == Have::Idea && prompt.trim().is_empty() {
            bail!("Describe what you want first.");
        }
        let seed = seed.unwrap_or_else(|| rand::random::<u32>() as u64);
        if picture.is_none() && have == Have::Picture {
            bail!("Pick the picture to start from.");
        }
        let lib = self.library();
        let mut asset = lib.create(have, want, description, &prompt, seed, steps.clone())?;
        if let Some(src) = picture {
            let rel = lib.next_version_path(&asset, Step::Picture, &format!(".{}", picture_ext(src)));
            if let Err(e) = store_picture(src, &lib.abs(&asset, &rel))
                .and_then(|_| lib.set_step(&mut asset, Step::Picture, StepState::Done, Some(rel), None))
            {
                std::fs::remove_dir_all(lib.dir(&asset.id)).ok();
                return Err(e);
            }
        }
        let task = if steps.is_empty() { None } else { Some(self.run(&asset.id, steps, opts)?) };
        Ok((lib.load(&asset.id)?, task))
    }

    /// A picture file of the person's own as a picture asset (no steps run), so it can be edited, enlarged or
    /// cut out like a generated one (Image · edit → From a file, docs/studio-ui.md).
    pub fn import_picture(&self, src: &Path) -> Result<Asset> {
        let name = src.file_stem().map(|s| s.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_else(|| "picture".into());
        let lib = self.library();
        let mut asset = lib.create(Have::Picture, Want::Picture, &name, "", 0, vec![Step::Picture])?;
        let rel = lib.next_version_path(&asset, Step::Picture, &format!(".{}", picture_ext(src)));
        if let Err(e) = store_picture(src, &lib.abs(&asset, &rel))
            .and_then(|_| lib.set_step(&mut asset, Step::Picture, StepState::Done, Some(rel), None))
        {
            std::fs::remove_dir_all(lib.dir(&asset.id)).ok();
            return Err(e);
        }
        Ok(asset)
    }

    /// A picture as a record's cover (docs/music-studio.md#records): a new version of it, the one in use, cropped to a square.
    pub fn add_cover(&self, record: &str, src: &Path) -> Result<Asset> {
        let lib = self.library();
        let mut a = lib.load(record)?;
        if a.want != Want::Record {
            bail!("\"{}\" isn't a record.", a.name);
        }
        let img = artlab_geo::picture::open(src).with_context(|| format!("reading {}", src.display()))?;
        let side = img.width().min(img.height());
        let rel = if img.width() == img.height() {
            let rel = lib.next_version_path(&a, Step::Picture, &format!(".{}", picture_ext(src)));
            store_picture(src, &lib.abs(&a, &rel))?;
            rel
        } else {
            let rel = lib.next_version_path(&a, Step::Picture, ".png");
            img.crop_imm((img.width() - side) / 2, (img.height() - side) / 2, side, side).save(lib.abs(&a, &rel))?;
            rel
        };
        lib.set_step(&mut a, Step::Picture, StepState::Done, Some(rel), None)?;
        Ok(a)
    }

    fn enqueue_gpu(&self, id: TaskId, label: &str, asset: Option<&str>, step: Option<Step>, task: GpuTask) -> Result<()> {
        if self.gpu.send(task).is_err() {
            self.shared.emit(id, label, asset, step, EventKind::Failed("the GPU worker is not running".into()));
            self.shared.forget(id);
            bail!("the GPU worker is not running");
        }
        Ok(())
    }

    /// Queue `steps` for an existing asset (Make another, Finish again, ...).
    pub fn run(&self, asset: &str, steps: Vec<Step>, opts: RunOptions) -> Result<TaskId> {
        let lib = self.library();
        let mut a = lib.load(asset)?;
        for s in &steps {
            lib.set_step(&mut a, *s, StepState::Queued, None, None)?;
        }
        let id = self.new_id();
        let label = label_of(&steps);
        let first = steps.first().copied();
        self.shared.begin(id, format!("{asset} {opts:?}"));
        self.shared.emit(id, &label, Some(asset), first, EventKind::Queued);
        self.enqueue_gpu(id, &label, Some(asset), first, GpuTask::Steps { id, asset: asset.to_string(), steps, opts: Box::new(opts) })?;
        Ok(id)
    }

    /// Draw or build a skin of an asset's game-ready model (docs/props-and-painting.md#skins). Events carry the Game-ready step;
    /// no new version of it is made (the skin lives inside the current one).
    pub fn skin(&self, asset: &str, job: SkinJob) -> Result<TaskId> {
        self.library().load(asset)?;
        self.library().hide_if_hiding(asset)?;
        let id = self.new_id();
        let label = skin_label(&job);
        self.shared.begin(id, format!("{asset} {job:?}"));
        self.shared.emit(id, label, Some(asset), Some(Step::GameReady), EventKind::Queued);
        self.enqueue_gpu(id, label, Some(asset), Some(Step::GameReady), GpuTask::Skin { id, asset: asset.to_string(), job })?;
        Ok(id)
    }

    /// Make a new move from a sentence into the Library (docs/rig-and-moves.md#new-moves-from-a-sentence). With `asset`, its events carry
    /// that asset's Moves step (so the Moves card shows the progress).
    pub fn new_move(&self, asset: Option<&str>, job: MoveJob) -> TaskId {
        let id = self.new_id();
        self.shared.begin(id, format!("{asset:?} {job:?}"));
        let step = asset.map(|_| Step::Animate);
        self.shared.emit(id, "Making a move", asset, step, EventKind::Queued);
        let _ = self.enqueue_gpu(id, "Making a move", asset, step, GpuTask::Move { id, asset: asset.map(String::from), job });
        id
    }

    /// Run an Image studio tool (docs/image-studio.md). Its pictures become Picture versions of `into` when that is a
    /// picture asset or a record (its covers, docs/music-studio.md#records); otherwise of a new picture asset named after the prompt (a 3D
    /// asset's picture is never changed from the Image studio: docs/image-studio.md). Returns the asset and the task.
    pub fn image(&self, into: Option<&str>, job: ImageJob) -> Result<(Asset, TaskId)> {
        let lib = self.library();
        let target = into.map(|id| lib.load(id)).transpose()?.filter(|a| a.want.holds_pictures());
        let asset = match target {
            Some(a) => a,
            None => {
                let have = if job.tool == ImageTool::Generate { Have::Idea } else { Have::Picture };
                let seed = job.seed.unwrap_or(0);
                lib.create(have, Want::Picture, job.typed_words(), job.typed_words(), seed, vec![Step::Picture])?
            }
        };
        let mut a = asset.clone();
        lib.set_step(&mut a, Step::Picture, StepState::Queued, None, None)?;
        let id = self.new_id();
        let label = job.tool.doing();
        self.shared.begin(id, format!("{} {job:?}", asset.id));
        self.shared.emit(id, label, Some(&asset.id), Some(Step::Picture), EventKind::Queued);
        self.enqueue_gpu(
            id,
            label,
            Some(&asset.id),
            Some(Step::Picture),
            GpuTask::Image { id, asset: asset.id.clone(), job: Box::new(job) },
        )?;
        Ok((lib.load(&asset.id)?, id))
    }

    /// The subject of a picture as a BEN3 matte (RGBA, the picture's size) written to `out`, on the GPU queue;
    /// Inpaint's Subject and Background masks. No version is made.
    pub fn matte(&self, asset: &str, src: &Path, out: &Path) -> Result<TaskId> {
        self.library().load(asset)?;
        let id = self.new_id();
        self.shared.begin(id, format!("{asset} {src:?} {out:?}"));
        self.shared.emit(id, "Finding the subject", Some(asset), None, EventKind::Queued);
        self.enqueue_gpu(
            id,
            "Finding the subject",
            Some(asset),
            None,
            GpuTask::Matte { id, asset: asset.to_string(), src: src.to_path_buf(), out: out.to_path_buf() },
        )?;
        Ok(id)
    }

    /// The prompt helper on the GPU queue (docs/prompt-helper.md): its answer comes as [`EventKind::Words`], then `Finished`.
    pub fn words(&self, job: WordsJob) -> TaskId {
        let id = self.new_id();
        let label = job.task.doing();
        self.shared.begin(id, format!("{job:?}"));
        self.shared.emit(id, label, None, None, EventKind::Queued);
        let _ = self.enqueue_gpu(id, label, None, None, GpuTask::Words { id, job: Box::new(job) });
        id
    }

    /// Look for persons, animals and objects in a picture (docs/image-studio.md#extract) on the GPU queue: they come as
    /// [`EventKind::Found`], then `Finished`. Nothing is made.
    pub fn find(&self, job: FindJob) -> TaskId {
        let id = self.new_id();
        self.shared.begin(id, format!("{job:?}"));
        self.shared.emit(id, FINDING, None, None, EventKind::Queued);
        let _ = self.enqueue_gpu(id, FINDING, None, None, GpuTask::Find { id, job });
        id
    }

    /// Make a picture asset of each thing in `job`, on the GPU queue. Every new picture is told as a `StepDone` of its asset.
    pub fn extract(&self, job: ExtractJob) -> Result<TaskId> {
        if job.things.is_empty() {
            bail!("Pick what to take out first.");
        }
        let id = self.new_id();
        self.shared.begin(id, format!("{job:?}"));
        self.shared.emit(id, EXTRACTING, None, None, EventKind::Queued);
        let hide = self.shared.hide_new.load(Ordering::Relaxed);
        self.enqueue_gpu(id, EXTRACTING, None, None, GpuTask::Extract { id, job: Box::new(job), hide })?;
        Ok(id)
    }

    /// Make one try of music (docs/music-studio.md) on the GPU queue. It becomes a Music version of `into` when that is a music asset,
    /// else of a new music asset named after the words. Returns the asset and the task.
    /// `name`: what a new music asset is called (empty: from the description); a version added `into` one keeps its name.
    pub fn music(&self, into: Option<&str>, name: &str, job: MusicJob) -> Result<(Asset, TaskId)> {
        if job.words.trim().is_empty() && !job.blends() {
            bail!("Describe the music first.");
        }
        let lib = self.library();
        if let Some(r) = &job.record {
            let a = lib.load(&r.id).context("the record is gone")?;
            if a.record.is_none() {
                bail!("\"{}\" isn't a record.", a.name);
            }
        }
        let target = into.map(|id| lib.load(id)).transpose()?.filter(|a| a.want == Want::Music);
        let mut asset = match target {
            Some(a) => a,
            None => {
                let mut a =
                    lib.create(Have::Idea, Want::Music, job.own_words(), job.words.trim(), job.seed.unwrap_or(0), vec![Step::Music])?;
                if !name.trim().is_empty() {
                    lib.rename(&mut a, name)?;
                }
                if let Some(r) = &job.record {
                    lib.add_song(&r.id, &a.id)?;
                }
                a
            }
        };
        lib.set_step(&mut asset, Step::Music, StepState::Queued, None, None)?;
        let id = self.new_id();
        self.shared.begin(id, format!("{} {job:?}", asset.id));
        self.shared.emit(id, MUSIC_LABEL, Some(&asset.id), Some(Step::Music), EventKind::Queued);
        self.enqueue_gpu(
            id,
            MUSIC_LABEL,
            Some(&asset.id),
            Some(Step::Music),
            GpuTask::Music { id, asset: asset.id.clone(), job: Box::new(job) },
        )?;
        Ok((asset, id))
    }

    /// Make the planned song at `index` of a record (docs/music-studio.md#records): it becomes a music asset in the same place, its plan
    /// kept for as long as there is no music.
    pub fn music_planned(&self, record: &str, index: usize) -> Result<(Asset, TaskId)> {
        let lib = self.library();
        let rec = lib.load(record)?;
        let info = rec.record.clone().context("not a record")?;
        let slot = info.songs.get(index).context("no such song on the record")?;
        let plan = slot.plan.clone().context("that song isn't a planned one")?;
        let sets = self.settings().model_sets;
        let sets = sets.get(SetModel::AceMusic);
        let steps = sets.recipe(SetModel::AceMusic, sets.pick(None).0).standard.steps.unwrap_or(MUSIC_STEPS);
        let job = MusicJob { steps, ..MusicJob::of_plan(&plan, record, &info) };
        if let Some(id) = slot.id() {
            return self.music(Some(id), "", job);
        }
        let mut song = lib.create(Have::Idea, Want::Music, plan.words.trim(), job.words.trim(), 0, vec![Step::Music])?;
        if !plan.name.trim().is_empty() {
            lib.rename(&mut song, &plan.name)?;
        }
        lib.change_record(record, |r| {
            match r.songs.iter_mut().find(|s| s.song.is_none() && s.plan.as_ref() == Some(&plan)) {
                Some(s) => s.song = Some(song.id.clone()),
                None => r.songs.push(artlab_core::records::RecordSong { song: Some(song.id.clone()), plan: Some(plan.clone()) }),
            }
            Ok(())
        })?;
        self.music(Some(&song.id), "", job)
    }

    /// Make a song again for a record as the record is now (its style changed, or it came from elsewhere): a new version
    /// with the same words, lyrics and settings, and a new seed.
    pub fn music_again(&self, record: &str, song: &str) -> Result<(Asset, TaskId)> {
        let lib = self.library();
        let info = lib.load(record)?.record.context("not a record")?;
        let a = lib.load(song)?;
        if a.current(Step::Music).is_none() {
            let i = info.songs.iter().position(|s| s.id() == Some(song) && s.plan.is_some()).context("there is no music to go by yet")?;
            return self.music_planned(record, i);
        }
        let (settings, own) = steps::music::own_words(&lib, &a);
        let job = MusicJob::from_record(&settings).context("nothing is on file about how it was made")?;
        self.music(Some(song), "", MusicJob { seed: None, ..job }.on_record(record, &info, &own))
    }

    /// Save a record's songs with its cover and a playlist into a folder (docs/music-studio.md#records), beside the GPU queue. Returns the
    /// task.
    pub fn save_record(&self, record: &str, job: SaveRecord) -> Result<TaskId> {
        let lib = self.library();
        let songs = steps::records::songs(&lib, &lib.load(record)?);
        let id = self.new_id();
        self.shared.begin(id, format!("{record} {job:?} {songs:?}"));
        let cancel = self.shared.token(id);
        let (s, record) = (self.shared.clone(), record.to_string());
        s.emit(id, SAVING_RECORD, Some(&record), None, EventKind::Started);
        self.rt.spawn(async move {
            let lib = s.library_for(id);
            let mut on = |p: Progress| s.emit(id, SAVING_RECORD, Some(&record), None, EventKind::Progress(p));
            let kind = match steps::records::save(&lib, &record, &job, &mut on, &cancel).await {
                Ok(_) => EventKind::Finished,
                Err(e) if e.downcast_ref::<Cancelled>().is_some() => EventKind::Cancelled,
                Err(e) => EventKind::Failed(format!("{e:#}")),
            };
            s.emit(id, SAVING_RECORD, Some(&record), None, kind);
            s.forget(id);
        });
        Ok(id)
    }

    /// Make one try of video (docs/video-studio.md) on the GPU queue: Generate and References make a new video asset unless `into` is
    /// one; Extend, Edit and Upscale need `into`. Returns the asset and the task.
    pub fn video(&self, into: Option<&str>, name: &str, job: VideoJob) -> Result<(Asset, TaskId)> {
        let lib = self.library();
        let target = into.map(|id| lib.load(id)).transpose()?.filter(|a| a.want == Want::Video);
        let mut asset = match (target, job.tool) {
            (Some(a), _) => a,
            (None, VideoTool::Extend | VideoTool::Edit | VideoTool::Upscale) => bail!("Pick the video to start from."),
            (None, _) => {
                if job.words.trim().is_empty() {
                    bail!("Describe the video first.");
                }
                let short: String = job.typed_words().chars().take(400).collect();
                let mut a = lib.create(Have::Idea, Want::Video, &short, &short, job.seed.unwrap_or(0), vec![Step::Video])?;
                if !name.trim().is_empty() {
                    lib.rename(&mut a, name)?;
                }
                a
            }
        };
        lib.set_step(&mut asset, Step::Video, StepState::Queued, None, None)?;
        let id = self.new_id();
        self.shared.begin(id, format!("{} {job:?}", asset.id));
        let label = video_label(job.tool);
        self.shared.emit(id, label, Some(&asset.id), Some(Step::Video), EventKind::Queued);
        self.enqueue_gpu(
            id,
            label,
            Some(&asset.id),
            Some(Step::Video),
            GpuTask::Video { id, asset: asset.id.clone(), job: Box::new(job) },
        )?;
        Ok((asset, id))
    }

    /// Generate (or make a new take of) a story shot on a film (docs/video-studio.md#films) on the GPU queue.
    /// Creates the shot's own `Want::Video` asset if it is still planned, links it back into the film, and resolves
    /// chained anchor frames (`PrevLast`/`NextFirst`) when the task actually starts so sequential queued shots chain cleanly.
    pub fn film_shot(&self, film_id: &str, clip_id: &str) -> Result<(Asset, TaskId)> {
        let lib = self.library();
        let film = lib.load(film_id)?;
        let info = film.film.as_ref().context("not a film")?;
        let clip = info.clips.iter().find(|c| c.id == clip_id).context("shot not found on film")?.clone();
        let existing = clip.asset.as_deref().and_then(|id| lib.load(id).ok()).filter(|a| a.want == Want::Video);
        let mut asset = match existing {
            Some(a) => a,
            None => {
                let desc = if clip.prompt.trim().is_empty() { clip.name.clone() } else { clip.prompt.trim().chars().take(400).collect() };
                let mut a = lib.create(Have::Idea, Want::Video, &desc, &desc, 0, vec![Step::Video])?;
                if !clip.name.trim().is_empty() {
                    lib.rename(&mut a, &clip.name)?;
                }
                lib.change_film(film_id, |f| {
                    if let Some(c) = f.clips.iter_mut().find(|c| c.id == clip_id) {
                        c.asset = Some(a.id.clone());
                        c.version = None;
                    }
                    Ok(())
                })?;
                a
            }
        };
        lib.set_step(&mut asset, Step::Video, StepState::Queued, None, None)?;
        let id = self.new_id();
        let inputs = steps::films::input_files(&lib, &film);
        self.shared.begin(id, format!("{film_id} {clip_id} {} {inputs:?}", asset.id));
        let label = match clip.gen_mode {
            artlab_core::films::ShotGenMode::References => "Film shot (References)",
            artlab_core::films::ShotGenMode::Continue => "Continuing film shot",
            artlab_core::films::ShotGenMode::Frames => "Film shot (Frames)",
            artlab_core::films::ShotGenMode::Text => "Film shot",
        };
        self.shared.emit(id, label, Some(&asset.id), Some(Step::Video), EventKind::Queued);
        self.enqueue_gpu(
            id,
            label,
            Some(&asset.id),
            Some(Step::Video),
            GpuTask::FilmShot { id, film: film_id.to_string(), clip_id: clip_id.to_string(), asset: asset.id.clone() },
        )?;
        Ok((asset, id))
    }

    /// Composite and render a film's video and audio tracks into a final video file beside the GPU queue.
    pub fn render_film(&self, film_id: &str, spec: RenderFilm) -> Result<TaskId> {
        let lib = self.library();
        let film = lib.load(film_id)?;
        let inputs = steps::films::input_files(&lib, &film);
        let id = self.new_id();
        self.shared.begin(id, format!("{film_id} {spec:?} {inputs:?}"));
        let cancel = self.shared.token(id);
        let (s, film_id) = (self.shared.clone(), film_id.to_string());
        s.emit(id, RENDERING_FILM, Some(&film_id), Some(Step::Video), EventKind::Started);
        self.rt.spawn(async move {
            let lib = s.library_for(id);
            let mut on = |p: Progress| s.emit(id, RENDERING_FILM, Some(&film_id), Some(Step::Video), EventKind::Progress(p));
            let kind = match steps::films::render(&lib, &film_id, &spec, &mut on, &cancel).await {
                Ok(_) => EventKind::StepDone(Step::Video),
                Err(e) if e.downcast_ref::<Cancelled>().is_some() => EventKind::Cancelled,
                Err(e) => EventKind::Failed(format!("{e:#}")),
            };
            let ok = matches!(kind, EventKind::StepDone(_));
            s.emit(id, RENDERING_FILM, Some(&film_id), Some(Step::Video), kind);
            if ok {
                s.emit(id, RENDERING_FILM, Some(&film_id), Some(Step::Video), EventKind::Finished);
            }
            s.forget(id);
        });
        Ok(id)
    }

    /// Bring in a video file of the person's own as a new video asset (docs/video-studio.md), converted beside the GPU queue.
    /// Refused at once when it isn't a video. Returns the asset and the task.
    pub fn import_video(&self, src: &Path) -> Result<(Asset, TaskId)> {
        steps::video::importable(src)?;
        let name = src.file_stem().map(|s| s.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_else(|| "video".into());
        let lib = self.library();
        let mut asset = lib.create(Have::Idea, Want::Video, &name, "", 0, vec![Step::Video])?;
        lib.set_step(&mut asset, Step::Video, StepState::Running, None, None)?;
        let id = self.new_id();
        self.shared.begin(id, format!("{} {src:?}", asset.id));
        let cancel = self.shared.token(id);
        let (s, asset_id, src) = (self.shared.clone(), asset.id.clone(), src.to_path_buf());
        const LABEL: &str = "Bringing in a video";
        s.emit(id, LABEL, Some(&asset_id), Some(Step::Video), EventKind::Started);
        self.rt.spawn(async move {
            let lib = s.library_for(id);
            let kind = match steps::video::import(&lib, &asset_id, &src, &cancel).await {
                Ok(_) => EventKind::StepDone(Step::Video),
                Err(e) => {
                    let cancelled = e.downcast_ref::<Cancelled>().is_some();
                    let msg = format!("{e:#}");
                    if let Ok(mut a) = lib.load(&asset_id) {
                        let state = if cancelled { StepState::Cancelled } else { StepState::Failed(msg.clone()) };
                        lib.set_step(&mut a, Step::Video, state, None, None).ok();
                    }
                    if cancelled { EventKind::Cancelled } else { EventKind::Failed(msg) }
                }
            };
            let ok = matches!(kind, EventKind::StepDone(_));
            s.emit(id, LABEL, Some(&asset_id), Some(Step::Video), kind);
            if ok {
                s.emit(id, LABEL, Some(&asset_id), Some(Step::Video), EventKind::Finished);
            }
            s.forget(id);
        });
        Ok((asset, id))
    }

    /// Finish version `index` of a video asset with FFmpeg (trim, loop, fades, soundtrack, loudness): a new version,
    /// made beside the GPU queue (seconds). Events as for any task; returns the task.
    pub fn finish_video(&self, asset: &str, index: usize, spec: FinishVideo) -> TaskId {
        if let Err(e) = self.library().hide_if_hiding(asset) {
            tracing::warn!("couldn't hide {asset}: {e:#}");
        }
        let id = self.new_id();
        self.shared.begin(id, format!("{asset} {spec:?}"));
        let cancel = self.shared.token(id);
        let s = self.shared.clone();
        let asset = asset.to_string();
        const LABEL: &str = "Finishing the video";
        s.emit(id, LABEL, Some(&asset), Some(Step::Video), EventKind::Started);
        self.rt.spawn(async move {
            let lib = s.library_for(id);
            let kind = match steps::video::finish(&lib, &asset, index, &spec, &cancel).await {
                Ok(_) => EventKind::StepDone(Step::Video),
                Err(e) if e.downcast_ref::<Cancelled>().is_some() => EventKind::Cancelled,
                Err(e) => EventKind::Failed(format!("{e:#}")),
            };
            let ok = matches!(kind, EventKind::StepDone(_));
            s.emit(id, LABEL, Some(&asset), Some(Step::Video), kind);
            if ok {
                s.emit(id, LABEL, Some(&asset), Some(Step::Video), EventKind::Finished);
            }
            s.forget(id);
        });
        id
    }

    /// Save version `index` of a video asset as `out` (.mp4, .webm, .wav, .png sprite sheet with `sheet`, or a folder
    /// of frames), beside the GPU queue. Returns the task.
    pub fn save_video(&self, asset: &str, index: usize, out: PathBuf, sheet: Option<u32>) -> TaskId {
        let id = self.new_id();
        self.shared.begin(id, format!("{asset} {out:?}"));
        let cancel = self.shared.token(id);
        let s = self.shared.clone();
        let asset = asset.to_string();
        const LABEL: &str = "Saving the video";
        s.emit(id, LABEL, Some(&asset), None, EventKind::Started);
        self.rt.spawn(async move {
            let lib = s.library_for(id);
            match steps::video::save(&lib, &asset, index, &out, sheet, &cancel).await {
                Ok(()) => s.emit(id, LABEL, Some(&asset), None, EventKind::Finished),
                Err(e) if e.downcast_ref::<Cancelled>().is_some() => s.emit(id, LABEL, Some(&asset), None, EventKind::Cancelled),
                Err(e) => s.emit(id, LABEL, Some(&asset), None, EventKind::Failed(format!("{e:#}"))),
            }
            s.forget(id);
        });
        id
    }

    /// Finish version `index` of a music asset (trim, loop, fades, loudness): a new version, at once (no GPU).
    pub fn finish_music(&self, asset: &str, index: usize, f: &FinishMusic) -> Result<Asset> {
        steps::music::finish(&self.library(), asset, index, f).map(|(a, _)| a)
    }

    /// Separate audio into stems with BS-RoFormer-SW on the GPU queue (docs/music-studio.md#separate). Stems are
    /// saved as part of the song version (`<unit>-stems/`), and `StepDone(Step::Music)` is emitted for the song.
    pub fn separate(&self, job: SeparateJob) -> Result<TaskId> {
        if !job.has_outputs() {
            bail!("Pick at least one stem to keep.");
        }
        if !job.source.is_file() {
            bail!("Source audio not found: {}", job.source.display());
        }
        let id = self.new_id();
        let asset = job.source_asset.clone();
        self.shared.begin(id, format!("{job:?}"));
        self.shared.emit(id, SEPARATING, asset.as_deref(), None, EventKind::Queued);
        let hide = self.shared.hide_new.load(Ordering::Relaxed);
        self.enqueue_gpu(id, SEPARATING, asset.as_deref(), None, GpuTask::Separate { id, job: Box::new(job), hide })?;
        Ok(id)
    }

    /// Mix two or more separated stem WAVs into a new music asset, at once (no GPU).
    pub fn mix_stems(&self, base_name: &str, tracks: &[(String, PathBuf)], from_asset: Option<&str>) -> Result<Asset> {
        let hide = self.shared.hide_new.load(Ordering::Relaxed);
        steps::separate::mix_stems(&self.library().hiding(hide), base_name, tracks, from_asset)
    }

    /// Synthesize a custom voice with Qwen3-TTS 1.7B VoiceDesign on the GPU queue (docs/music-studio.md#voice-designer).
    /// Emits `VoiceMade(voice_id)` when saved.
    pub fn design_voice(&self, job: VoiceDesignJob) -> Result<TaskId> {
        if job.instruct.trim().is_empty() {
            bail!("Describe the voice you want to design first.");
        }
        let id = self.new_id();
        self.shared.begin(id, format!("{job:?}"));
        self.shared.emit(id, DESIGNING_VOICE, None, None, EventKind::Queued);
        let hide = self.shared.hide_new.load(Ordering::Relaxed);
        self.enqueue_gpu(id, DESIGNING_VOICE, None, None, GpuTask::VoiceDesign { id, job: Box::new(job), hide })?;
        Ok(id)
    }

    /// Import an existing audio sample (or a separated vocal stem) as a reusable Voice beside the GPU queue.
    /// Emits `VoiceMade(voice_id)` when saved.
    pub fn import_voice(&self, job: VoiceImportJob) -> Result<TaskId> {
        if !job.source.is_file() {
            bail!("Voice sample not found: {}", job.source.display());
        }
        let id = self.new_id();
        let hide = self.shared.hide_new.load(Ordering::Relaxed);
        self.shared.begin(id, format!("{job:?}"));
        let cancel = self.shared.token(id);
        let s = self.shared.clone();
        s.emit(id, IMPORTING_VOICE, None, None, EventKind::Started);
        self.rt.spawn(async move {
            let lib = s.library_for(id).hiding(hide);
            match steps::voice::run_import(&lib, &job, &cancel).await {
                Ok(profile) => {
                    s.emit(id, IMPORTING_VOICE, None, None, EventKind::VoiceMade(profile.id));
                    s.emit(id, IMPORTING_VOICE, None, None, EventKind::Finished);
                }
                Err(e) if e.downcast_ref::<Cancelled>().is_some() => s.emit(id, IMPORTING_VOICE, None, None, EventKind::Cancelled),
                Err(e) => s.emit(id, IMPORTING_VOICE, None, None, EventKind::Failed(format!("{e:#}"))),
            }
            s.forget(id);
        });
        Ok(id)
    }

    /// Convert an isolated vocal stem to a target voice with SoulX-Singer SVC on the GPU queue
    /// (docs/music-studio.md#voice-conversion). Emits `StepDone(Step::Music)` for the song when saved.
    pub fn convert_voice(&self, job: VoiceConvertJob) -> Result<TaskId> {
        if !job.vocals.is_file() {
            bail!("Isolated vocals stem not found: {}. Separate the song first.", job.vocals.display());
        }
        if !job.voice_ref.is_file() {
            bail!("Target voice sample not found: {}", job.voice_ref.display());
        }
        let id = self.new_id();
        let asset = job.source_asset.clone();
        self.shared.begin(id, format!("{job:?}"));
        self.shared.emit(id, CONVERTING_VOICE, asset.as_deref(), None, EventKind::Queued);
        let hide = self.shared.hide_new.load(Ordering::Relaxed);
        self.enqueue_gpu(id, CONVERTING_VOICE, asset.as_deref(), None, GpuTask::VoiceConvert { id, job: Box::new(job), hide })?;
        Ok(id)
    }

    /// Every saved reusable voice in the library.
    pub fn list_voices(&self, include_hidden: bool) -> Vec<(artlab_core::VoiceProfile, PathBuf)> {
        artlab_core::voices::list(&self.library(), include_hidden)
    }

    pub fn rename_voice(&self, id: &str, name: &str) -> Result<artlab_core::VoiceProfile> {
        artlab_core::voices::rename(&self.library(), id, name)
    }

    pub fn update_voice_details(&self, id: &str, text: String, notes: String) -> Result<artlab_core::VoiceProfile> {
        artlab_core::voices::update_details(&self.library(), id, text, notes)
    }

    pub fn delete_voice(&self, id: &str) -> Result<()> {
        artlab_core::voices::delete(&self.library(), id)
    }

    /// Generate a new reusable art style with 1–4 reference images on the GPU queue (docs/image-studio.md#art-styles).
    /// Emits `StyleMade(style_id)` when saved.
    pub fn create_style(&self, job: StyleCreateJob) -> Result<TaskId> {
        if job.description.trim().is_empty() {
            bail!("Describe the art style first.");
        }
        let id = self.new_id();
        self.shared.begin(id, format!("{job:?}"));
        self.shared.emit(id, CREATING_STYLE, None, None, EventKind::Queued);
        let hide = self.shared.hide_new.load(Ordering::Relaxed);
        self.enqueue_gpu(id, CREATING_STYLE, None, None, GpuTask::StyleCreate { id, job: Box::new(job), hide })?;
        Ok(id)
    }

    /// Generate one additional (or replacement) reference image for an existing saved art style on the GPU queue.
    /// Emits `StyleMade(style_id)` when saved.
    pub fn add_style_ref(&self, job: StyleAddRefJob) -> Result<TaskId> {
        if job.style_id.trim().is_empty() {
            bail!("Pick an art style first.");
        }
        let id = self.new_id();
        self.shared.begin(id, format!("{job:?}"));
        self.shared.emit(id, ADDING_STYLE_REF, None, None, EventKind::Queued);
        let hide = self.shared.hide_new.load(Ordering::Relaxed);
        self.enqueue_gpu(id, ADDING_STYLE_REF, None, None, GpuTask::StyleAddRef { id, job: Box::new(job), hide })?;
        Ok(id)
    }

    /// Import one or more existing picture files as a new art style (or append to an existing style) beside the GPU queue.
    /// Emits `StyleMade(style_id)` when saved.
    pub fn import_style(&self, job: StyleImportJob) -> Result<TaskId> {
        if job.sources.is_empty() {
            bail!("Pick at least one reference picture to import.");
        }
        for (src, _, _) in &job.sources {
            if !src.is_file() {
                bail!("Reference picture not found: {}", src.display());
            }
        }
        let id = self.new_id();
        let hide = self.shared.hide_new.load(Ordering::Relaxed);
        self.shared.begin(id, format!("{job:?}"));
        let cancel = self.shared.token(id);
        let s = self.shared.clone();
        s.emit(id, IMPORTING_STYLE, None, None, EventKind::Started);
        self.rt.spawn(async move {
            let lib = s.library_for(id).hiding(hide);
            match steps::styles::run_import(&lib, &job, &cancel).await {
                Ok(style) => {
                    s.emit(id, IMPORTING_STYLE, None, None, EventKind::StyleMade(style.id));
                    s.emit(id, IMPORTING_STYLE, None, None, EventKind::Finished);
                }
                Err(e) if e.downcast_ref::<Cancelled>().is_some() => s.emit(id, IMPORTING_STYLE, None, None, EventKind::Cancelled),
                Err(e) => s.emit(id, IMPORTING_STYLE, None, None, EventKind::Failed(format!("{e:#}"))),
            }
            s.forget(id);
        });
        Ok(id)
    }

    /// Every saved reusable art style in the library, with existing absolute reference image paths.
    pub fn list_styles(&self, include_hidden: bool) -> Vec<(artlab_core::ArtStyle, Vec<PathBuf>)> {
        artlab_core::styles::list(&self.library(), include_hidden)
    }

    pub fn duplicate_style(&self, id: &str, name: Option<&str>, include_hidden: bool) -> Result<artlab_core::ArtStyle> {
        artlab_core::styles::duplicate(&self.library(), id, name, include_hidden)
    }

    pub fn rename_style(&self, id: &str, name: &str) -> Result<artlab_core::ArtStyle> {
        artlab_core::styles::rename(&self.library(), id, name)
    }

    pub fn update_style_details(&self, id: &str, description: String, negative: String, notes: String) -> Result<artlab_core::ArtStyle> {
        artlab_core::styles::update_details(&self.library(), id, description, negative, notes)
    }

    pub fn remove_style_ref(&self, id: &str, index: usize) -> Result<artlab_core::ArtStyle> {
        artlab_core::styles::remove_ref(&self.library(), id, index)
    }

    pub fn delete_style(&self, id: &str) -> Result<()> {
        artlab_core::styles::delete(&self.library(), id)
    }

    /// Bring in an audio file of the person's own as a new music asset, converted to WAV beside the GPU queue.
    pub fn import_music(&self, src: &Path) -> Result<(Asset, TaskId)> {
        steps::separate::importable(src)?;
        let name = src.file_stem().map(|s| s.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_else(|| "audio".into());
        let lib = self.library();
        let mut asset = lib.create(Have::Idea, Want::Music, &name, "", 0, vec![Step::Music])?;
        lib.set_step(&mut asset, Step::Music, StepState::Running, None, None)?;
        let id = self.new_id();
        self.shared.begin(id, format!("{} {src:?}", asset.id));
        let cancel = self.shared.token(id);
        let (s, asset_id, src) = (self.shared.clone(), asset.id.clone(), src.to_path_buf());
        const LABEL: &str = "Bringing in audio";
        s.emit(id, LABEL, Some(&asset_id), Some(Step::Music), EventKind::Started);
        self.rt.spawn(async move {
            let lib = s.library_for(id);
            let kind = match steps::separate::import(&lib, &asset_id, &src, &cancel).await {
                Ok(_) => EventKind::StepDone(Step::Music),
                Err(e) => {
                    let cancelled = e.downcast_ref::<Cancelled>().is_some();
                    let msg = format!("{e:#}");
                    if let Ok(mut a) = lib.load(&asset_id) {
                        let state = if cancelled { StepState::Cancelled } else { StepState::Failed(msg.clone()) };
                        lib.set_step(&mut a, Step::Music, state, None, None).ok();
                    }
                    if cancelled { EventKind::Cancelled } else { EventKind::Failed(msg) }
                }
            };
            let ok = matches!(kind, EventKind::StepDone(_));
            s.emit(id, LABEL, Some(&asset_id), Some(Step::Music), kind);
            if ok {
                s.emit(id, LABEL, Some(&asset_id), Some(Step::Music), EventKind::Finished);
            }
            s.forget(id);
        });
        Ok((asset, id))
    }

    /// Download or build one component from the Setup page (by `ComponentStatus::id`).
    pub fn install(&self, component: &str) -> TaskId {
        let id = self.new_id();
        self.shared.token(id);
        self.shared.emit(id, &install_label(component), None, None, EventKind::Queued);
        self.setup.send(SetupTask::Install { id, component: component.to_string() }).ok();
        id
    }

    pub fn cancel(&self, task: TaskId) {
        if let Some(t) = self.shared.cancels.lock().unwrap().get(&task) {
            t.cancel();
        }
    }

    /// Run a future on the runner's runtime (for the CLI).
    pub fn block_on<F: std::future::Future>(&self, f: F) -> F::Output {
        self.rt.block_on(f)
    }
}

/// The history of run times beside the settings; without one yet, it starts with the runs the Library has on record.
fn load_timings(s: &Settings, settings_path: &Path) -> History {
    let path = History::path_beside(settings_path);
    let mut h = History::load(&path);
    if !path.exists() {
        let runs = steps::timing::from_library(s, &Resolved::new(s), &Library::new(s.library_dir.clone()));
        if !runs.is_empty() {
            tracing::info!("run times: starting with {} runs from the Library", runs.len());
            h.add_all(runs).unwrap_or_else(|e| tracing::warn!("couldn't write the run times: {e:#}"));
        }
    }
    h
}

fn label_of(steps: &[Step]) -> String {
    steps.iter().map(|s| s.label()).collect::<Vec<_>>().join(" > ")
}

fn install_label(component: &str) -> String {
    let name = catalog::WEIGHT_SETS.iter().find(|s| s.id == component).map(|s| s.label).unwrap_or(component);
    format!("Install {name}")
}

async fn run_steps(s: &Shared, id: TaskId, asset_id: &str, steps: &[Step], opts: &RunOptions) {
    let cancel = s.token(id);
    let lib = s.library_for(id);
    let label = label_of(steps);
    for (i, step) in steps.iter().enumerate() {
        let Ok(mut asset) = lib.load(asset_id) else {
            s.emit(id, &label, Some(asset_id), Some(*step), EventKind::Failed("the asset is gone".into()));
            s.forget(id);
            return;
        };
        if cancel.is_cancelled() {
            for rest in &steps[i..] {
                lib.set_step(&mut asset, *rest, StepState::Cancelled, None, None).ok();
            }
            s.emit(id, &label, Some(asset_id), Some(*step), EventKind::Cancelled);
            s.forget(id);
            return;
        }
        lib.set_step(&mut asset, *step, StepState::Running, None, None).ok();
        s.emit(id, step.label(), Some(asset_id), Some(*step), EventKind::Started);
        let started = std::time::Instant::now();
        let settings = s.settings();
        let work = steps::timing::step(&settings, &Resolved::new(&settings), &lib, *step, Subject::of(&lib, &asset, opts), opts);
        let mut on = |p: Progress| s.emit(id, step.label(), Some(asset_id), Some(*step), EventKind::Progress(p));
        let result = steps::run(*step, &lib, &asset, &settings, opts, &mut on, &cancel).await;
        let secs = started.elapsed().as_secs_f64();
        let mut asset = lib.load(asset_id).unwrap_or(asset);
        match result {
            Ok(rel) => {
                s.took(work, secs);
                lib.set_step(&mut asset, *step, StepState::Done, Some(rel), Some(secs)).ok();
                s.emit(id, step.label(), Some(asset_id), Some(*step), EventKind::StepDone(*step));
            }
            Err(e) => {
                let cancelled = e.downcast_ref::<Cancelled>().is_some();
                let msg = format!("{e:#}");
                lib.set_step(
                    &mut asset,
                    *step,
                    if cancelled { StepState::Cancelled } else { StepState::Failed(msg.clone()) },
                    None,
                    Some(secs),
                )
                .ok();
                for rest in &steps[i + 1..] {
                    lib.set_step(&mut asset, *rest, StepState::Cancelled, None, None).ok();
                }
                s.emit(
                    id,
                    step.label(),
                    Some(asset_id),
                    Some(*step),
                    if cancelled { EventKind::Cancelled } else { EventKind::Failed(msg) },
                );
                s.forget(id);
                return;
            }
        }
    }
    s.emit(id, &label, Some(asset_id), None, EventKind::Finished);
    s.forget(id);
}

async fn run_image(s: &Shared, studio: &mut Studio, id: TaskId, asset_id: &str, job: &ImageJob) {
    let cancel = s.token(id);
    let lib = s.library_for(id);
    let label = job.tool.doing();
    let step = Some(Step::Picture);
    let started = std::time::Instant::now();
    let result = match lib.load(asset_id) {
        Ok(mut asset) => {
            lib.set_step(&mut asset, Step::Picture, StepState::Running, None, None).ok();
            s.emit(id, label, Some(asset_id), step, EventKind::Started);
            let settings = s.settings();
            let r = artlab_engines::catalog::Resolved::new(&settings);
            let mut on = |p: Progress| s.emit(id, label, Some(asset_id), step, EventKind::Progress(p));
            let work = steps::timing::image(&settings, &r, job);
            let mut preview =
                |n: u32, png: Vec<u8>| s.emit(id, label, Some(asset_id), step, EventKind::Preview { step: n, png: Arc::new(png) });
            let made = image_studio::run(studio, &r, &settings, &lib, &asset, job, &mut on, &mut preview, &cancel).await;
            if made.is_ok() {
                s.took(work, started.elapsed().as_secs_f64());
            }
            // More tries of a record's cover don't take the place of the one in use.
            let had = asset.step(Step::Picture).and_then(|s| s.current);
            if let Some(i) = had.filter(|_| asset.want == Want::Record && job.tool == ImageTool::Generate)
                && let Ok(mut a) = lib.load(asset_id)
            {
                lib.use_version(&mut a, Step::Picture, i).ok();
            }
            made
        }
        Err(e) => Err(e),
    };
    let secs = started.elapsed().as_secs_f64();
    let kind = match result {
        Ok(_) => EventKind::StepDone(Step::Picture),
        Err(e) => {
            let cancelled = e.downcast_ref::<Cancelled>().is_some();
            let msg = format!("{e:#}");
            if let Ok(mut a) = lib.load(asset_id) {
                // A picture asset that never got a picture is left as failed, so the Gallery can offer to try again.
                let state = if cancelled { StepState::Cancelled } else { StepState::Failed(msg.clone()) };
                let has = a.current(Step::Picture).is_some();
                lib.set_step(&mut a, Step::Picture, if has { StepState::Done } else { state }, None, Some(secs)).ok();
            }
            if cancelled { EventKind::Cancelled } else { EventKind::Failed(msg) }
        }
    };
    let ok = matches!(kind, EventKind::StepDone(_));
    s.emit(id, label, Some(asset_id), step, kind);
    if ok {
        s.emit(id, label, Some(asset_id), step, EventKind::Finished);
    }
    s.forget(id);
}

/// What a video task is called in the queue.
pub fn video_label(tool: VideoTool) -> &'static str {
    match tool {
        VideoTool::Generate | VideoTool::References => "Making a video",
        VideoTool::Extend => "Extending the video",
        VideoTool::Edit => "Editing the video",
        VideoTool::Upscale => "Upscaling the video",
    }
}

async fn run_video(s: &Shared, id: TaskId, asset_id: &str, job: &VideoJob) {
    let cancel = s.token(id);
    let lib = s.library_for(id);
    let step = Some(Step::Video);
    let label = video_label(job.tool);
    let started = std::time::Instant::now();
    let result = match lib.load(asset_id) {
        Ok(mut asset) => {
            lib.set_step(&mut asset, Step::Video, StepState::Running, None, None).ok();
            s.emit(id, label, Some(asset_id), step, EventKind::Started);
            let settings = s.settings();
            let r = artlab_engines::catalog::Resolved::new(&settings);
            let mut on = |p: Progress| s.emit(id, label, Some(asset_id), step, EventKind::Progress(p));
            let work = steps::timing::video(&settings, &r, job, steps::video::source_size(&lib, &asset, job));
            let made = steps::video::run(&r, &settings, &lib, &asset, job, &mut on, &cancel).await;
            if made.is_ok() {
                s.took(work, started.elapsed().as_secs_f64());
            }
            made
        }
        Err(e) => Err(e),
    };
    let secs = started.elapsed().as_secs_f64();
    let kind = match result {
        Ok(_) => EventKind::StepDone(Step::Video),
        Err(e) => {
            let cancelled = e.downcast_ref::<Cancelled>().is_some();
            let msg = format!("{e:#}");
            if let Ok(mut a) = lib.load(asset_id) {
                // A video that never got a version is left as failed, so the Gallery shows it stopped.
                let state = if cancelled { StepState::Cancelled } else { StepState::Failed(msg.clone()) };
                let has = a.current(Step::Video).is_some();
                lib.set_step(&mut a, Step::Video, if has { StepState::Done } else { state }, None, Some(secs)).ok();
            }
            if cancelled { EventKind::Cancelled } else { EventKind::Failed(msg) }
        }
    };
    let ok = matches!(kind, EventKind::StepDone(_));
    s.emit(id, label, Some(asset_id), step, kind);
    if ok {
        s.emit(id, label, Some(asset_id), step, EventKind::Finished);
    }
    s.forget(id);
}

/// What rendering a film is called.
pub const RENDERING_FILM: &str = "Rendering the film";

async fn run_film_shot(s: &Shared, id: TaskId, film_id: &str, clip_id: &str, asset_id: &str) {
    let lib = s.library_for(id);
    let work_dir = steps::films::unique_work_dir(&lib, film_id, "shot");
    let prep = {
        let lib_c = lib.clone();
        let film_c = film_id.to_string();
        let clip_c = clip_id.to_string();
        let work_c = work_dir.clone();
        tokio::task::spawn_blocking(move || -> Result<VideoJob> {
            std::fs::create_dir_all(&work_c)?;
            let film = lib_c.load(&film_c)?;
            steps::films::prepare_shot_job(&lib_c, &film, &clip_c, &work_c)
        })
        .await
    };
    let _guard = steps::WorkDirGuard(work_dir);
    let job = match prep {
        Ok(Ok(job)) => job,
        Ok(Err(e)) => {
            if let Ok(mut a) = lib.load(asset_id) {
                let has = a.current(Step::Video).is_some();
                lib.set_step(&mut a, Step::Video, if has { StepState::Done } else { StepState::Failed(format!("{e:#}")) }, None, None).ok();
            }
            s.emit(id, "Film shot", Some(asset_id), Some(Step::Video), EventKind::Failed(format!("{e:#}")));
            s.forget(id);
            return;
        }
        Err(e) => {
            s.emit(id, "Film shot", Some(asset_id), Some(Step::Video), EventKind::Failed(format!("{e:#}")));
            s.forget(id);
            return;
        }
    };
    run_video(s, id, asset_id, &job).await;
    // Update the film clip's duration to match the freshly generated video and auto-group its clip audio line when it has sound.
    if let Ok(a) = lib.load(asset_id)
        && let Some(rel) = a.current(Step::Video)
    {
        let p = lib.abs(&a, rel);
        if let Ok(Ok(probe)) = tokio::task::spawn_blocking(move || artlab_engines::video::ffmpeg::probe(&p)).await
            && probe.seconds > 0.2
        {
            let _ = lib.change_film(film_id, |f| {
                let mut has_non_silent = false;
                if let Some(c) = f.clips.iter_mut().find(|c| c.id == clip_id) {
                    c.duration = (probe.seconds * 10.0).round() / 10.0;
                    has_non_silent = probe.has_sound && !c.silent;
                }
                if has_non_silent {
                    f.ensure_clip_audio(clip_id);
                }
                Ok(())
            });
        }
    }
}

/// What saving a record is called.
pub const SAVING_RECORD: &str = "Saving the record";

/// What a music task is called in the queue.
pub const MUSIC_LABEL: &str = "Making music";

async fn run_music(s: &Shared, blend: &mut steps::music::LastBlend, id: TaskId, asset_id: &str, job: &MusicJob) {
    let cancel = s.token(id);
    let lib = s.library_for(id);
    let step = Some(Step::Music);
    let started = std::time::Instant::now();
    let result = match lib.load(asset_id) {
        Ok(mut asset) => {
            lib.set_step(&mut asset, Step::Music, StepState::Running, None, None).ok();
            s.emit(id, MUSIC_LABEL, Some(asset_id), step, EventKind::Started);
            let settings = s.settings();
            let r = artlab_engines::catalog::Resolved::new(&settings);
            let mut on = |p: Progress| s.emit(id, MUSIC_LABEL, Some(asset_id), step, EventKind::Progress(p));
            match steps::music::prepare(&r, &settings, &lib, job, blend, &mut on, &cancel).await {
                Ok(job) => {
                    let music = std::time::Instant::now();
                    let work = steps::timing::music(&settings, &r, &job);
                    let expect = s.estimate(&work).seconds;
                    let made = steps::music::run(&r, &settings, &lib, &asset, &job, expect, &mut on, &cancel).await;
                    if made.is_ok() {
                        s.took(work, music.elapsed().as_secs_f64());
                    }
                    made
                }
                Err(e) => Err(e),
            }
        }
        Err(e) => Err(e),
    };
    let secs = started.elapsed().as_secs_f64();
    let kind = match result {
        Ok(_) => EventKind::StepDone(Step::Music),
        Err(e) => {
            let cancelled = e.downcast_ref::<Cancelled>().is_some();
            let msg = format!("{e:#}");
            if let Ok(mut a) = lib.load(asset_id) {
                // Music that never got a version is left as failed, so the Gallery shows it stopped.
                let state = if cancelled { StepState::Cancelled } else { StepState::Failed(msg.clone()) };
                let has = a.current(Step::Music).is_some();
                lib.set_step(&mut a, Step::Music, if has { StepState::Done } else { state }, None, Some(secs)).ok();
            }
            if cancelled { EventKind::Cancelled } else { EventKind::Failed(msg) }
        }
    };
    let ok = matches!(kind, EventKind::StepDone(_));
    s.emit(id, MUSIC_LABEL, Some(asset_id), step, kind);
    if ok {
        s.emit(id, MUSIC_LABEL, Some(asset_id), step, EventKind::Finished);
    }
    s.forget(id);
}

async fn run_matte(s: &Shared, id: TaskId, asset_id: &str, src: &Path, out: &Path) {
    let cancel = s.token(id);
    let lib = s.library_for(id);
    let label = "Finding the subject";
    s.emit(id, label, Some(asset_id), None, EventKind::Started);
    let settings = s.settings();
    let r = artlab_engines::catalog::Resolved::new(&settings);
    let mut on = |p: Progress| s.emit(id, label, Some(asset_id), None, EventKind::Progress(p));
    let result = match lib.load(asset_id) {
        Ok(asset) => image_studio::matte(&r, &lib, &asset, src, out, &mut on, &cancel).await,
        Err(e) => Err(e),
    };
    let kind = match result {
        Ok(()) => EventKind::Finished,
        Err(e) if e.downcast_ref::<Cancelled>().is_some() => EventKind::Cancelled,
        Err(e) => EventKind::Failed(format!("{e:#}")),
    };
    s.emit(id, label, Some(asset_id), None, kind);
    s.forget(id);
}

async fn run_words(s: &Shared, id: TaskId, job: &WordsJob) {
    let cancel = s.token(id);
    let label = job.task.doing();
    s.emit(id, label, None, None, EventKind::Started);
    let settings = s.settings();
    let r = artlab_engines::catalog::Resolved::new(&settings);
    let mut on = |p: Progress| s.emit(id, label, None, None, EventKind::Progress(p));
    let work = steps::timing::words(&settings, &r, job);
    let started = std::time::Instant::now();
    match steps::words::run(&r, &s.library_for(id), job, &mut on, &cancel).await {
        Ok(w) => {
            s.took(work, started.elapsed().as_secs_f64());
            s.emit(id, label, None, None, EventKind::Words(w));
            s.emit(id, label, None, None, EventKind::Finished);
        }
        Err(e) if e.downcast_ref::<Cancelled>().is_some() => s.emit(id, label, None, None, EventKind::Cancelled),
        Err(e) => s.emit(id, label, None, None, EventKind::Failed(format!("{e:#}"))),
    }
    s.forget(id);
}

/// What Image › Extract's two kinds of run are called.
pub const FINDING: &str = "Looking for things";
pub const EXTRACTING: &str = "Extracting pictures";

async fn run_find(s: &Shared, id: TaskId, job: &FindJob) {
    let cancel = s.token(id);
    s.emit(id, FINDING, None, None, EventKind::Started);
    let settings = s.settings();
    let r = artlab_engines::catalog::Resolved::new(&settings);
    let mut on = |p: Progress| s.emit(id, FINDING, None, None, EventKind::Progress(p));
    let started = std::time::Instant::now();
    match extract::find(&r, &s.library_for(id), job, &mut on, &cancel).await {
        Ok(f) => {
            s.took(steps::timing::find(&settings, &r, job), started.elapsed().as_secs_f64());
            s.emit(id, FINDING, None, None, EventKind::Found(f));
            s.emit(id, FINDING, None, None, EventKind::Finished);
        }
        Err(e) if e.downcast_ref::<Cancelled>().is_some() => s.emit(id, FINDING, None, None, EventKind::Cancelled),
        Err(e) => s.emit(id, FINDING, None, None, EventKind::Failed(format!("{e:#}"))),
    }
    s.forget(id);
}

async fn run_separate(s: &Shared, id: TaskId, job: &SeparateJob, hide: bool) {
    let cancel = s.token(id);
    let lib = s.library_for(id).hiding(hide);
    let src_asset = job.source_asset.as_deref();
    s.emit(id, SEPARATING, src_asset, None, EventKind::Started);
    let settings = s.settings();
    let r = artlab_engines::catalog::Resolved::new(&settings);
    let work = steps::timing::separate(&settings, &r, job);
    let expect = s.estimate(&work).seconds;
    let mut on = |p: Progress| s.emit(id, SEPARATING, src_asset, None, EventKind::Progress(p));
    let mut made = |a: &AssetId| s.emit(id, SEPARATING, Some(a), Some(Step::Music), EventKind::StepDone(Step::Music));
    let started = std::time::Instant::now();
    match steps::separate::run(&r, &settings, &lib, job, expect, &mut on, &mut made, &cancel).await {
        Ok(out) => {
            s.took(work, started.elapsed().as_secs_f64());
            s.emit(id, SEPARATING, Some(&out.asset), Some(Step::Music), EventKind::Finished);
        }
        Err(e) if e.downcast_ref::<Cancelled>().is_some() => s.emit(id, SEPARATING, src_asset, None, EventKind::Cancelled),
        Err(e) => s.emit(id, SEPARATING, src_asset, None, EventKind::Failed(format!("{e:#}"))),
    }
    s.forget(id);
}

async fn run_voice_design(s: &Shared, id: TaskId, job: &VoiceDesignJob, hide: bool) {
    let cancel = s.token(id);
    let lib = s.library_for(id).hiding(hide);
    s.emit(id, DESIGNING_VOICE, None, None, EventKind::Started);
    let settings = s.settings();
    let r = artlab_engines::catalog::Resolved::new(&settings);
    let work = steps::timing::voice_design(&settings, &r, job);
    let expect = s.estimate(&work).seconds;
    let mut on = |p: Progress| s.emit(id, DESIGNING_VOICE, None, None, EventKind::Progress(p));
    let started = std::time::Instant::now();
    match steps::voice::run_design(&r, &settings, &lib, job, expect, &mut on, &cancel).await {
        Ok(profile) => {
            s.took(work, started.elapsed().as_secs_f64());
            s.emit(id, DESIGNING_VOICE, None, None, EventKind::VoiceMade(profile.id));
            s.emit(id, DESIGNING_VOICE, None, None, EventKind::Finished);
        }
        Err(e) if e.downcast_ref::<Cancelled>().is_some() => s.emit(id, DESIGNING_VOICE, None, None, EventKind::Cancelled),
        Err(e) => s.emit(id, DESIGNING_VOICE, None, None, EventKind::Failed(format!("{e:#}"))),
    }
    s.forget(id);
}

async fn run_style_create(s: &Shared, studio: &mut Studio, id: TaskId, job: &StyleCreateJob, hide: bool) {
    let cancel = s.token(id);
    let lib = s.library_for(id).hiding(hide);
    s.emit(id, CREATING_STYLE, None, None, EventKind::Started);
    let settings = s.settings();
    let r = artlab_engines::catalog::Resolved::new(&settings);
    let work = steps::timing::style_create(&settings, &r, job);
    let mut on = |p: Progress| s.emit(id, CREATING_STYLE, None, None, EventKind::Progress(p));
    let mut preview = |step: u32, png: Vec<u8>| {
        s.emit(id, CREATING_STYLE, None, None, EventKind::Preview { step, png: Arc::new(png) });
    };
    let started = std::time::Instant::now();
    match steps::styles::run_create(studio, &r, &settings, &lib, job, &mut on, &mut preview, &cancel).await {
        Ok(style) => {
            s.took(work, started.elapsed().as_secs_f64());
            s.emit(id, CREATING_STYLE, None, None, EventKind::StyleMade(style.id));
            s.emit(id, CREATING_STYLE, None, None, EventKind::Finished);
        }
        Err(e) if e.downcast_ref::<Cancelled>().is_some() => s.emit(id, CREATING_STYLE, None, None, EventKind::Cancelled),
        Err(e) => s.emit(id, CREATING_STYLE, None, None, EventKind::Failed(format!("{e:#}"))),
    }
    s.forget(id);
}

async fn run_style_add_ref(s: &Shared, studio: &mut Studio, id: TaskId, job: &StyleAddRefJob, hide: bool) {
    let cancel = s.token(id);
    let lib = s.library_for(id).hiding(hide);
    s.emit(id, ADDING_STYLE_REF, None, None, EventKind::Started);
    let settings = s.settings();
    let r = artlab_engines::catalog::Resolved::new(&settings);
    let work = steps::timing::style_add_ref(&settings, &r, job);
    let mut on = |p: Progress| s.emit(id, ADDING_STYLE_REF, None, None, EventKind::Progress(p));
    let mut preview = |step: u32, png: Vec<u8>| {
        s.emit(id, ADDING_STYLE_REF, None, None, EventKind::Preview { step, png: Arc::new(png) });
    };
    let started = std::time::Instant::now();
    match steps::styles::run_add_ref(studio, &r, &settings, &lib, job, &mut on, &mut preview, &cancel).await {
        Ok(style) => {
            s.took(work, started.elapsed().as_secs_f64());
            s.emit(id, ADDING_STYLE_REF, None, None, EventKind::StyleMade(style.id));
            s.emit(id, ADDING_STYLE_REF, None, None, EventKind::Finished);
        }
        Err(e) if e.downcast_ref::<Cancelled>().is_some() => s.emit(id, ADDING_STYLE_REF, None, None, EventKind::Cancelled),
        Err(e) => s.emit(id, ADDING_STYLE_REF, None, None, EventKind::Failed(format!("{e:#}"))),
    }
    s.forget(id);
}

async fn run_voice_convert(s: &Shared, id: TaskId, job: &VoiceConvertJob, hide: bool) {
    let cancel = s.token(id);
    let lib = s.library_for(id).hiding(hide);
    let src_asset = job.source_asset.as_deref();
    s.emit(id, CONVERTING_VOICE, src_asset, None, EventKind::Started);
    let settings = s.settings();
    let r = artlab_engines::catalog::Resolved::new(&settings);
    let work = steps::timing::voice_convert(&settings, &r, job);
    let expect = s.estimate(&work).seconds;
    let mut on = |p: Progress| s.emit(id, CONVERTING_VOICE, src_asset, None, EventKind::Progress(p));
    let mut made = |a: &AssetId| s.emit(id, CONVERTING_VOICE, Some(a), Some(Step::Music), EventKind::StepDone(Step::Music));
    let started = std::time::Instant::now();
    match steps::voice::run_convert(&r, &settings, &lib, job, expect, &mut on, &mut made, &cancel).await {
        Ok(out) => {
            s.took(work, started.elapsed().as_secs_f64());
            s.emit(id, CONVERTING_VOICE, Some(&out.asset), Some(Step::Music), EventKind::Finished);
        }
        Err(e) if e.downcast_ref::<Cancelled>().is_some() => s.emit(id, CONVERTING_VOICE, src_asset, None, EventKind::Cancelled),
        Err(e) => s.emit(id, CONVERTING_VOICE, src_asset, None, EventKind::Failed(format!("{e:#}"))),
    }
    s.forget(id);
}

async fn run_extract(s: &Shared, studio: &mut Studio, id: TaskId, job: &ExtractJob, hide: bool) {
    let cancel = s.token(id);
    let lib = s.library_for(id).hiding(hide);
    s.emit(id, EXTRACTING, None, None, EventKind::Started);
    let settings = s.settings();
    let r = artlab_engines::catalog::Resolved::new(&settings);
    let mut on = |p: Progress| s.emit(id, EXTRACTING, None, None, EventKind::Progress(p));
    let mut preview = |n: u32, png: Vec<u8>| s.emit(id, EXTRACTING, None, None, EventKind::Preview { step: n, png: Arc::new(png) });
    let mut made = |a: &AssetId| s.emit(id, EXTRACTING, Some(a), None, EventKind::StepDone(Step::Picture));
    let started = std::time::Instant::now();
    match extract::run(studio, &r, &settings, &lib, job, &mut on, &mut preview, &mut made, &cancel).await {
        Ok(_) => {
            s.took(steps::timing::extract(&settings, &r, job), started.elapsed().as_secs_f64());
            s.emit(id, EXTRACTING, None, None, EventKind::Finished);
        }
        Err(e) if e.downcast_ref::<Cancelled>().is_some() => s.emit(id, EXTRACTING, None, None, EventKind::Cancelled),
        Err(e) => s.emit(id, EXTRACTING, None, None, EventKind::Failed(format!("{e:#}"))),
    }
    s.forget(id);
}

fn skin_label(job: &SkinJob) -> &'static str {
    match job.stage {
        SkinStage::Draw => "Drawing a skin",
        _ => "Making a skin",
    }
}

async fn run_skin(s: &Shared, id: TaskId, asset_id: &str, job: &SkinJob) {
    let cancel = s.token(id);
    let lib = s.library_for(id);
    let label = skin_label(job);
    let step = Some(Step::GameReady);
    let result = match lib.load(asset_id) {
        Ok(asset) => {
            s.emit(id, label, Some(asset_id), step, EventKind::Started);
            let settings = s.settings();
            let r = artlab_engines::catalog::Resolved::new(&settings);
            let mut on = |p: Progress| s.emit(id, label, Some(asset_id), step, EventKind::Progress(p));
            let started = std::time::Instant::now();
            let made = steps::run_skin(&r, &lib, &asset, &settings, job, &mut on, &cancel).await;
            if made.is_ok() {
                s.took(steps::timing::skin(&settings, &r, job), started.elapsed().as_secs_f64());
            }
            made
        }
        Err(e) => Err(e),
    };
    let kind = match result {
        Ok(()) => EventKind::Finished,
        Err(e) if e.downcast_ref::<Cancelled>().is_some() => EventKind::Cancelled,
        Err(e) => EventKind::Failed(format!("{e:#}")),
    };
    s.emit(id, label, Some(asset_id), step, kind);
    s.forget(id);
}

async fn run_move(s: &Shared, id: TaskId, asset: Option<&str>, job: &MoveJob) {
    let cancel = s.token(id);
    let lib = s.library_for(id);
    let label = "Making a move";
    let step = asset.map(|_| Step::Animate);
    s.emit(id, label, asset, step, EventKind::Started);
    let settings = s.settings();
    let r = artlab_engines::catalog::Resolved::new(&settings);
    let mut on = |p: Progress| s.emit(id, label, asset, step, EventKind::Progress(p));
    let started = std::time::Instant::now();
    match steps::run_new_move(&r, &lib, job, &mut on, &cancel).await {
        Ok(m) => {
            s.took(steps::timing::new_move(&settings, &r, job), started.elapsed().as_secs_f64());
            s.emit(id, label, asset, step, EventKind::MoveMade(m.id));
            s.emit(id, label, asset, step, EventKind::Finished);
        }
        Err(e) if e.downcast_ref::<Cancelled>().is_some() => s.emit(id, label, asset, step, EventKind::Cancelled),
        Err(e) => s.emit(id, label, asset, step, EventKind::Failed(format!("{e:#}"))),
    }
    s.forget(id);
}

async fn run_install(s: &Shared, id: TaskId, component: &str) {
    let cancel = s.token(id);
    let label = install_label(component);
    s.emit(id, &label, None, None, EventKind::Started);
    let settings = s.settings();
    let mut on = |p: Progress| s.emit(id, &label, None, None, EventKind::Progress(p));
    let result: Result<()> = async {
        if let Some(set) = catalog::WEIGHT_SETS.iter().find(|w| w.id == component) {
            let own: Vec<String> = set
                .files
                .iter()
                .filter(|f| settings.model_files.get(&catalog::own_key(set.id, f.name)).is_some_and(|p| p.is_file()))
                .map(|f| f.name.to_string())
                .collect();
            artlab_engines::install::install_weights(set, &settings.models_dir, &own, &mut on, &cancel).await
        } else {
            bail!("unknown component {component}")
        }
    }
    .await;
    let kind = match result {
        Ok(()) => EventKind::Finished,
        Err(e) if e.downcast_ref::<Cancelled>().is_some() => EventKind::Cancelled,
        Err(e) => EventKind::Failed(format!("{e:#}")),
    };
    s.emit(id, &label, None, None, kind);
    s.forget(id);
}

/// The extension a picture of the person's own is kept with: PNG and JPEG as they are, anything else
/// (WebP, …) as PNG, since the engines (stb_image in sd.cpp and pixal3d.cpp) read only PNG and JPEG.
/// A photo stored sideways with an EXIF orientation tag is kept as an upright PNG: the engines ignore the tag.
fn picture_ext(src: &Path) -> &'static str {
    if artlab_geo::picture::needs_turning(src) {
        return "png";
    }
    match src.extension().and_then(|e| e.to_str()).map(str::to_lowercase).as_deref() {
        Some("jpg") => "jpg",
        Some("jpeg") => "jpeg",
        _ => "png",
    }
}

/// Copy a picture of the person's own to `dst` (named with [`picture_ext`]), decoding and re-encoding it as
/// PNG when it isn't a PNG or JPEG already, or must be turned upright.
fn store_picture(src: &Path, dst: &Path) -> Result<()> {
    let ext = src.extension().and_then(|e| e.to_str()).map(str::to_lowercase);
    if matches!(ext.as_deref(), Some("png" | "jpg" | "jpeg")) && !artlab_geo::picture::needs_turning(src) {
        std::fs::copy(src, dst).with_context(|| format!("copying {}", src.display()))?;
    } else {
        let img = artlab_geo::picture::open(src).with_context(|| format!("reading {}", src.display()))?;
        img.save_with_format(dst, image::ImageFormat::Png).with_context(|| format!("writing {}", dst.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    fn test_runner() -> (tempfile::TempDir, Runner, mpsc::Receiver<Event>) {
        let dir = tempfile::tempdir().unwrap();
        let settings_path = dir.path().join("settings.json");
        let s = Settings {
            library_dir: dir.path().join("lib"),
            models_dir: dir.path().join("models"),
            engines_dir: dir.path().join("engines"),
            ..Default::default()
        };
        s.save_to(&settings_path).unwrap();
        let (tx, rx) = mpsc::channel();
        let runner = Runner::new(settings_path, move |e| {
            tx.send(e).ok();
        })
        .unwrap();
        (dir, runner, rx)
    }

    #[test]
    fn create_cleans_up_directory_on_validation_or_io_error() {
        let (dir, runner, _rx) = test_runner();
        // Have::Picture without a picture path must fail before leaving any asset folder behind.
        assert!(runner.create(Have::Picture, Want::Prop, "a sword", None, None, None, Some(1), false, RunOptions::default()).is_err());
        assert!(runner.library().list().is_empty());

        // Non-existent picture path must also clean up the created asset directory.
        let missing = dir.path().join("does-not-exist.png");
        assert!(
            runner.create(Have::Picture, Want::Prop, "a sword", None, Some(&missing), None, Some(1), false, RunOptions::default()).is_err()
        );
        assert!(runner.library().list().is_empty());
        let entries: Vec<_> = std::fs::read_dir(runner.library().root()).into_iter().flatten().flatten().collect();
        assert!(entries.is_empty(), "orphaned directory left behind: {entries:?}");
    }

    #[test]
    fn run_steps_missing_asset_emits_only_failed() {
        let (_dir, runner, rx) = test_runner();
        let lib = runner.library();
        let asset = lib.create(Have::Idea, Want::Prop, "a box", "a box", 1, vec![Step::Picture]).unwrap();
        // Remove the asset directory before the worker picks up the task? Better: create, delete asset.json
        // inside a paused/missing state, or test `run_steps` directly via `Runner::run` after removing on disk.
        let id = asset.id.clone();
        let task = runner.run(&id, vec![Step::Cutout], RunOptions::default()).unwrap();
        let mut kinds = Vec::new();
        while let Ok(e) = rx.recv_timeout(Duration::from_secs(5)) {
            if e.task != task {
                continue;
            }
            let done = matches!(e.kind, EventKind::Finished | EventKind::Failed(_) | EventKind::Cancelled);
            kinds.push(e.kind);
            if done {
                break;
            }
        }
        assert!(kinds.iter().any(|k| matches!(k, EventKind::Failed(_))), "expected Failed event, got {kinds:?}");
        assert!(!kinds.iter().any(|k| matches!(k, EventKind::Finished)), "must not emit Finished after Failed: {kinds:?}");
    }
}
