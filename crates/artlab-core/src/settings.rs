//! User settings, stored as JSON at `$XDG_CONFIG_HOME/artlab/settings.json`.
//! Every field has a default, so an old or partial file still loads.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

pub use crate::model_sets::{
    AllSets, Draw, Fast, FastWay, HelperRecipe, ModelSet, ModelSets, Recipe, Role, SetModel, Source, ThinkingBudget, ThinkingEffort,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Settings {
    /// How the studio looks: dark, light, or as the desktop is (docs/studio-ui.md#look).
    pub theme: Theme,
    /// Where assets (pictures, models, records) are written. The Library lists this folder.
    pub library_dir: PathBuf,
    /// Model weights. Engines look for their files in fixed subfolders (`flux2-klein/`, `pixal3d-sv/`).
    pub models_dir: PathBuf,
    /// The engines that came with this artlab ([`engines_dir`]): found at start, never saved.
    #[serde(skip)]
    pub engines_dir: PathBuf,
    /// "My models" (docs/setup-and-models.md#my-models): folders with model files of the person's own. The files of sets on
    /// "Automatic" are found in them and in `models_dir`, subfolders included; Setup's file menus offer the rest.
    #[serde(default)]
    pub model_folders: Vec<PathBuf>,
    /// Files of the person's own in place of a download's (docs/setup-and-models.md#model-sets: FLUX.2 klein), "<download id>/<file name>"
    /// → path.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub model_files: std::collections::BTreeMap<String, PathBuf>,
    /// Programs of the person's own; empty means "the one that came with artlab".
    pub engines: EnginePaths,
    pub picture: PictureDefaults,
    /// Edits of a picture (back, sides, straight front, brush).
    pub edit: EditDefaults,
    pub model: ModelDefaults,
    pub finish: FinishDefaults,
    pub game_ready: crate::gameready::GameReadyDefaults,
    /// The Image studio (docs/image-studio.md).
    #[serde(default)]
    pub image: ImageDefaults,
    /// The Music studio (docs/music-studio.md).
    #[serde(default)]
    pub music: MusicDefaults,
    /// The Video studio (docs/video-studio.md).
    #[serde(default)]
    pub video: VideoDefaults,
    /// Model sets (docs/setup-and-models.md#model-sets): per model, the named ways to fill its files and the set each studio uses.
    #[serde(default)]
    pub model_sets: AllSets,
    /// False in settings from before artlab had a download for Qwen-Image 2.1 and ACE Music, whose Default was found in the
    /// model folders: `artlab_engines::catalog::keep_own_files` makes those files sets of their own, once.
    #[serde(default)]
    pub defaults_are_downloads: bool,
    /// The prompt helper's instructions of the person's own, and which one runs per task (docs/prompt-helper.md#your-own-instructions).
    #[serde(default, skip_serializing_if = "is_default")]
    pub helper_instructions: crate::wording::Instructions,
}

/// The studio's colours (docs/studio-ui.md#look).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Theme {
    /// As the desktop is; dark where it doesn't say.
    #[default]
    System,
    Dark,
    Light,
}

impl Theme {
    pub const ALL: [Self; 3] = [Self::System, Self::Dark, Self::Light];

    pub fn label(self) -> &'static str {
        match self {
            Self::System => "System",
            Self::Dark => "Dark",
            Self::Light => "Light",
        }
    }

    /// As stored and typed on the command line.
    pub fn id(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Dark => "dark",
            Self::Light => "light",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.id() == id)
    }
}

fn is_default<T: Default + PartialEq>(v: &T) -> bool {
    *v == T::default()
}

/// Programs of the person's own, each in place of the one that came with artlab.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct EnginePaths {
    pub sd_cli: Option<PathBuf>,
    pub trellis_cli: Option<PathBuf>,
    pub post_replay: Option<PathBuf>,
    pub autoremesher: Option<PathBuf>,
    pub skintokens: Option<PathBuf>,
    pub kimodo: Option<PathBuf>,
    /// hi3d.cpp's `hi3d-cli` (Refine detail, docs/model-and-refine.md#hi3d).
    #[serde(default)]
    pub hi3d: Option<PathBuf>,
    /// lato2.cpp's `lato2-cli` (Game-ready triangle meshes, docs/game-ready.md#triangles-with-lato2).
    #[serde(default)]
    pub lato2: Option<PathBuf>,
    /// unimate.cpp's `unimate-cli` (new moves for any skeleton, docs/rig-and-moves.md#any-shape).
    #[serde(default)]
    pub unimate: Option<PathBuf>,
    /// artlab's WTiVo port, `wtivo-cli` (the watertight clean-up, docs/watertight.md).
    #[serde(default)]
    pub wtivo: Option<PathBuf>,
    /// d3v3.cpp's `d3v3-cli` (Direct3D-V3, Refine detail, docs/model-and-refine.md#vecshape--direct3d-v3).
    #[serde(default)]
    pub d3v3: Option<PathBuf>,
    /// d3v3.cpp's `vecshape-cli` (VecShape, the Model step's second engine, docs/model-and-refine.md#the-chain); empty: the one beside
    /// `d3v3`.
    #[serde(default)]
    pub vecshape: Option<PathBuf>,
    /// stable-diffusion.cpp's `sd-server` (the Image studio, docs/image-studio.md#engine); empty: the one beside `sd_cli`.
    #[serde(default)]
    pub sd_server: Option<PathBuf>,
    /// llama.cpp's `llama-server` (the prompt helper, docs/prompt-helper.md).
    #[serde(default)]
    pub llama_server: Option<PathBuf>,
    /// audio.cpp's `audiocpp_cli` (the Music studio, docs/music-studio.md).
    #[serde(default)]
    pub audiocpp: Option<PathBuf>,
    /// sam3.cpp's `sam3-cli` (Extract in the Image studio, docs/image-studio.md#extract).
    #[serde(default)]
    pub sam3: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct PictureDefaults {
    /// Which model draws the picture from the description (docs/images-for-3d.md#wording).
    pub model: ImageModel,
    pub width: u32,
    pub height: u32,
    /// FLUX.2 klein: steps when the picture feeds a 3D build (it is distilled; 4 is enough).
    pub steps: u32,
    /// FLUX.2 klein: steps when the picture is the end product.
    pub picture_only_steps: u32,
    /// FLUX.2 klein's guidance and sampler.
    pub cfg_scale: f32,
    pub sampler: String,
    /// Qwen-Image 2.1 is not distilled: it needs real steps and guidance (docs/images-for-3d.md#wording). Its files are
    /// those of its set in use (`model_sets`).
    pub qwen_steps: u32,
    pub qwen_cfg_scale: f32,
}

impl Default for PictureDefaults {
    fn default() -> Self {
        Self {
            model: ImageModel::QwenImage21,
            width: 1024,
            height: 1024,
            steps: 4,
            picture_only_steps: 8,
            cfg_scale: 1.0,
            sampler: "euler".into(),
            qwen_steps: 20,
            qwen_cfg_scale: 4.0,
        }
    }
}

/// Which model draws a picture or an edit (docs/images-for-3d.md#the-picture-models). The picture and the edits (back, sides,
/// straight front, brush) each have their own choice.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum ImageModel {
    /// Qwen-Image 2.1 with Qwen3-VL 8B: artlab's download or files of the person's own (the set in use).
    #[serde(rename = "qwen-image-2.1")]
    QwenImage21,
    /// FLUX.2 klein 4B (Apache-2.0); also the fallback when Qwen-Image 2.1 isn't found.
    #[serde(rename = "flux2-klein")]
    Flux2Klein,
}

impl ImageModel {
    pub const ALL: [Self; 2] = [Self::QwenImage21, Self::Flux2Klein];

    pub fn label(self) -> &'static str {
        match self {
            Self::QwenImage21 => "Qwen-Image 2.1",
            Self::Flux2Klein => "FLUX.2 klein",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct EditDefaults {
    pub model: ImageModel,
    /// Before docs/setup-and-models.md#model-sets: the folder with Qwen-Image 2.1's files. Read once into `model_folders`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qwen_image_dir: Option<PathBuf>,
    /// Qwen-Image 2.1 is not distilled: it needs real steps and guidance (docs/images-for-3d.md#steps-and-guidance).
    pub qwen_steps: u32,
    pub qwen_cfg_scale: f32,
}

impl Default for EditDefaults {
    fn default() -> Self {
        Self { model: ImageModel::QwenImage21, qwen_image_dir: None, qwen_steps: 12, qwen_cfg_scale: 4.0 }
    }
}

/// The Image studio (docs/image-studio.md). Its model files are Qwen-Image 2.1's set in use (`model_sets`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ImageDefaults {
    /// Before docs/setup-and-models.md#model-sets: Qwen-Image 2.1's LoRA folder. Read once into `model_sets` (Default's LoRA folder).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_dir: Option<PathBuf>,
    /// Stop the server after this many idle minutes (it holds ~6 GB of RAM while it runs; 0: never).
    pub idle_minutes: u32,
    /// The studio opens in the Image studio (it remembers the last mode, docs/image-studio.md).
    pub open_in_image: bool,
}

impl Default for ImageDefaults {
    fn default() -> Self {
        Self { lora_dir: None, idle_minutes: 10, open_in_image: false }
    }
}

/// The Music studio (docs/music-studio.md): ACE Music V1 Flash through audio.cpp.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct MusicDefaults {
    /// Before docs/setup-and-models.md#model-sets: the folder with ACE Music V1 Flash's GGUF (or the file). Read once into `model_folders`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ace_dir: Option<PathBuf>,
    /// Before docs/setup-and-models.md#model-sets: flow solver steps. Read once into ACE Music's Default recipe when not the model's own
    /// 15.
    #[serde(skip_serializing)]
    pub steps: u32,
    /// CPU threads for audio.cpp.
    pub threads: u32,
    /// The studio opens in the Music studio (it remembers the last mode).
    pub open_in_music: bool,
}

impl Default for MusicDefaults {
    fn default() -> Self {
        Self { ace_dir: None, steps: 15, threads: 8, open_in_music: false }
    }
}

/// The Video studio (docs/video-studio.md): MiniMax H3 through stable-diffusion.cpp. Its files are H3's set in use
/// (`model_sets`); the person's own files (a finetune, another text encoder) are sets of their own.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct VideoDefaults {
    /// Before docs/setup-and-models.md#model-sets: the person's own FL2VA transformer, Ref2VA transformer and text encoder. Read once into
    /// a set "My H3 files" (Default stays artlab's), which the Video studio then uses.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transformer: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_transformer: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoder: Option<PathBuf>,
    /// Before docs/setup-and-models.md#model-sets: H3's LoRA folder. Read once into `model_sets` (Default's LoRA folder).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_dir: Option<PathBuf>,
    /// The studio opens in the Video studio (it remembers the last mode).
    pub open_in_video: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ModelDefaults {
    /// Structure guidance. 10 keeps thin parts (trellis-cli's own default 7.5 can drop a sword blade).
    pub gss: f32,
    /// Exact attention. Required on Vulkan/RADV: Pixal3D's flash-attention path gives garbage there.
    pub no_fa: bool,
    /// 3D detail: Pixal3D's geometry grid (`--res`), see [`ModelRes`] and docs/architecture.md "3D quality setting".
    pub res: u32,
    /// What cleans up Pixal3D's raw decode (docs/watertight.md).
    pub cleanup: Cleanup,
    /// Which engine Refine detail runs (docs/model-and-refine.md#the-chain): Direct3D-V3 by default.
    /// Stored as `refine_with`: the older key `refine_engine` held Hi3D, then the default, and is left
    /// unread so saved settings move to the new default.
    #[serde(rename = "refine_with")]
    pub refine_engine: RefineEngine,
    /// Which engine builds a model from one picture (docs/model-and-refine.md#the-chain): VecShape + Direct3D-V3 since the blind A/B.
    pub engine: ModelEngine,
    /// VecShape builds: Direct3D-V3 adds the picture's fine detail (off: VecShape's own 512-grid shape;
    /// docs/model-and-refine.md#the-switches).
    pub vecshape_detail: bool,
    /// VecShape builds: UltraTex paints the model (off: a grey model to paint later with Texture; docs/model-and-refine.md#the-switches).
    pub vecshape_paint: bool,
}

impl Default for ModelDefaults {
    fn default() -> Self {
        Self {
            gss: 10.0,
            no_fa: true,
            res: ModelRes::HIGH,
            cleanup: Cleanup::Watertight,
            refine_engine: RefineEngine::D3v3,
            engine: ModelEngine::D3v3,
            vecshape_detail: true,
            vecshape_paint: true,
        }
    }
}

/// The engine of Refine detail: Hi3D v1.0 (docs/model-and-refine.md#hi3d) or Direct3D-V3 1.1
/// (docs/model-and-refine.md#vecshape--direct3d-v3), the default; Hi3D
/// while Direct3D-V3 is not installed.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum RefineEngine {
    Hi3d,
    #[default]
    D3v3,
}

impl RefineEngine {
    pub const ALL: [Self; 2] = [Self::Hi3d, Self::D3v3];

    pub fn label(self) -> &'static str {
        match self {
            Self::Hi3d => "Hi3D",
            Self::D3v3 => "Direct3D-V3",
        }
    }

    /// As stored in records and typed on the command line.
    pub fn id(self) -> &'static str {
        match self {
            Self::Hi3d => "hi3d",
            Self::D3v3 => "d3v3",
        }
    }
}

/// The engine of the Model step: Pixal3D (one or four pictures, docs/model-and-refine.md#pixal3d, docs/four-views.md) or VecShape →
/// Direct3D-V3 (one picture, painted by UltraTex; docs/model-and-refine.md#the-chain). VecShape + Direct3D-V3 is the default since the
/// blind A/B (7 of 9); four-view builds and prop sheets stay Pixal3D's, and so does everything while it is not installed.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ModelEngine {
    Pixal3d,
    #[default]
    D3v3,
}

impl ModelEngine {
    pub const ALL: [Self; 2] = [Self::Pixal3d, Self::D3v3];

    pub fn label(self) -> &'static str {
        match self {
            Self::Pixal3d => "Pixal3D",
            Self::D3v3 => "VecShape",
        }
    }

    /// As stored in records and typed on the command line.
    pub fn id(self) -> &'static str {
        match self {
            Self::Pixal3d => "pixal3d",
            Self::D3v3 => "d3v3",
        }
    }
}

/// The clean-up after Pixal3D's decode (docs/watertight.md). Watertight is the default since the blind A/B (docs/watertight.md#measured:
/// as good or better on 10 of 11 models); without wtivo-cli the model step falls back to Pixal3D's own.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Cleanup {
    /// pixal3d.cpp's own: fill holes, the narrow-band remesh (twice), drop pieces.
    Pixal3d,
    /// artlab's WTiVo port (`wtivo-cli`): one closed surface by a graph cut over tetrahedra, then FaithC contouring;
    /// post-replay only decimates and paints.
    #[default]
    Watertight,
}

impl Cleanup {
    pub const ALL: [Self; 2] = [Self::Pixal3d, Self::Watertight];

    pub fn label(self) -> &'static str {
        match self {
            Self::Pixal3d => "Pixal3D",
            Self::Watertight => "Watertight",
        }
    }

    /// As stored in records and typed on the command line.
    pub fn id(self) -> &'static str {
        match self {
            Self::Pixal3d => "pixal3d",
            Self::Watertight => "watertight",
        }
    }
}

/// Pixal3D's geometry resolution (`--res`): the size of the 3D grid, not of the picture. The
/// cascade needs 1024 or more (there is no res-512 texture flow); 1536 is upstream's default and
/// reuses the 1024 flows at a finer grid. Values are kept to whole grid cells (multiples of 16).
pub struct ModelRes;

impl ModelRes {
    pub const STANDARD: u32 = 1024;
    pub const HIGH: u32 = 1536;
    pub const MIN: u32 = 1024;
    pub const MAX: u32 = 1536;
    /// The named choices, for menus.
    pub const CHOICES: [(u32, &'static str); 2] = [(Self::STANDARD, "Standard"), (Self::HIGH, "High")];

    /// `res` if pixal3d.cpp takes it, else why not.
    pub fn check(res: u32) -> Result<u32, String> {
        if !(Self::MIN..=Self::MAX).contains(&res) {
            return Err(format!("3D detail must be between {} and {} (got {res})", Self::MIN, Self::MAX));
        }
        if !res.is_multiple_of(16) {
            return Err(format!("3D detail must be a multiple of 16 (got {res}; try {})", res / 16 * 16));
        }
        Ok(res)
    }

    /// The nearest value pixal3d.cpp takes.
    pub fn sane(res: u32) -> u32 {
        (res.clamp(Self::MIN, Self::MAX) + 8) / 16 * 16
    }

    /// "Standard (1024)", "High (1536)", or "Custom (1280)".
    pub fn label(res: u32) -> String {
        let name = Self::CHOICES.iter().find(|c| c.0 == res).map(|c| c.1).unwrap_or("Custom");
        format!("{name} ({res})")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct FinishDefaults {
    pub faces: u32,
    pub atlas: u32,
}

impl Default for FinishDefaults {
    fn default() -> Self {
        Self { faces: 30_000, atlas: 2048 }
    }
}

/// The person's music folder, as the desktop has it.
pub fn music_dir() -> PathBuf {
    let dirs = directories::UserDirs::new();
    dirs.as_ref()
        .and_then(|u| u.audio_dir().map(Path::to_path_buf))
        .or_else(|| dirs.as_ref().map(|u| u.home_dir().join("Music")))
        .unwrap_or_default()
}

/// The person's videos folder, as the desktop has it.
pub fn videos_dir() -> PathBuf {
    let dirs = directories::UserDirs::new();
    dirs.as_ref()
        .and_then(|u| u.video_dir().map(Path::to_path_buf))
        .or_else(|| dirs.as_ref().map(|u| u.home_dir().join("Videos")))
        .unwrap_or_default()
}

fn dirs() -> Option<directories::ProjectDirs> {
    directories::ProjectDirs::from("", "", "artlab")
}

/// The folder with the engines that came with this artlab (docs/engines-and-packaging.md): `$ARTLAB_ENGINES`, else `engines/` beside the
/// binary (the layout `packaging/build.sh` makes and `install.sh` installs), else, for a binary cargo built in a source
/// checkout, the checkout's `dist/engines/`. When none is there, the place beside the binary, so messages can name it.
pub fn engines_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("ARTLAB_ENGINES").filter(|d| !d.is_empty()) {
        return PathBuf::from(d);
    }
    let exe = std::env::current_exe().and_then(|p| p.canonicalize()).unwrap_or_default();
    engines_beside(&exe)
}

fn engines_beside(exe: &Path) -> PathBuf {
    let beside = exe.parent().unwrap_or(Path::new("")).join("engines");
    if beside.is_dir() {
        return beside;
    }
    let checkout = exe.ancestors().find(|a| a.file_name().is_some_and(|n| n == "target")).and_then(Path::parent);
    checkout.map(|c| c.join("dist/engines")).unwrap_or(beside)
}

impl Default for Settings {
    fn default() -> Self {
        let data = dirs().map(|d| d.data_dir().to_path_buf()).unwrap_or_else(|| PathBuf::from(".artlab"));
        let library =
            directories::UserDirs::new().and_then(|u| u.picture_dir().map(|p| p.join("artlab"))).unwrap_or_else(|| data.join("library"));
        Self {
            theme: Theme::default(),
            library_dir: library,
            models_dir: data.join("models"),
            engines_dir: engines_dir(),
            model_folders: Vec::new(),
            model_files: Default::default(),
            engines: EnginePaths::default(),
            picture: PictureDefaults::default(),
            edit: EditDefaults::default(),
            model: ModelDefaults::default(),
            finish: FinishDefaults::default(),
            game_ready: Default::default(),
            image: ImageDefaults::default(),
            music: MusicDefaults::default(),
            video: VideoDefaults::default(),
            model_sets: AllSets::default(),
            defaults_are_downloads: true,
            helper_instructions: Default::default(),
        }
    }
}

/// Folders the search for model files passes over (docs/setup-and-models.md#my-models): LoRAs, which look like models, and hidden ones.
pub fn passed_over(folder_name: &str) -> bool {
    folder_name.starts_with('.') || folder_name.to_lowercase().starts_with("lora")
}

/// Add `dir` to "My models", unless one of them holds it already (subfolders are searched too).
pub fn add_model_folder(folders: &mut Vec<PathBuf>, dir: PathBuf) {
    let held = folders
        .iter()
        .any(|f| dir.strip_prefix(f).is_ok_and(|rest| !rest.components().any(|c| passed_over(&c.as_os_str().to_string_lossy()))));
    if !held {
        folders.push(dir);
    }
}

impl Settings {
    pub fn default_path() -> PathBuf {
        dirs().map(|d| d.config_dir().join("settings.json")).unwrap_or_else(|| PathBuf::from("artlab-settings.json"))
    }

    /// Load from `path`; a missing file gives the defaults. Keys from before docs/setup-and-models.md#model-sets are read into the model
    /// sets.
    pub fn load_from(path: &Path) -> Result<Self> {
        match std::fs::read_to_string(path) {
            Ok(text) => {
                let mut s: Self = serde_json::from_str(&text).with_context(|| format!("reading {}", path.display()))?;
                s.migrate();
                Ok(s)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }

    /// Move the keys from before the model sets (docs/setup-and-models.md#model-sets) into them, once: the old keys are emptied, so the
    /// next save writes only the new form. Returns whether anything moved.
    pub fn migrate(&mut self) -> bool {
        let mut moved = false;
        let sets = &mut self.model_sets;
        if let Some(d) = self.edit.qwen_image_dir.take() {
            sets.qwen_image.folder.get_or_insert(d);
            moved = true;
        }
        if let Some(d) = self.image.lora_dir.take() {
            sets.qwen_image.normalize();
            sets.qwen_image.sets[0].lora_dir.get_or_insert(d);
            moved = true;
        }
        if let Some(d) = self.music.ace_dir.take() {
            sets.ace_music.folder.get_or_insert(d);
            moved = true;
        }
        // The two models' own folders (until docs/setup-and-models.md#my-models) are model folders like the others.
        for m in [SetModel::QwenImage, SetModel::AceMusic] {
            let Some(d) = sets.get_mut(m).folder.take() else { continue };
            if m == SetModel::AceMusic && d.is_file() {
                // ACE Music's could be the file itself.
                sets.get_mut(m).normalize();
                sets.get_mut(m).sets[0].files.entry("model".into()).or_insert(Source::File(d));
            } else {
                add_model_folder(&mut self.model_folders, d);
            }
            moved = true;
        }
        if self.music.steps != MusicDefaults::default().steps {
            sets.ace_music.normalize();
            sets.ace_music.sets[0].recipe.standard.steps.get_or_insert(self.music.steps);
            self.music.steps = MusicDefaults::default().steps;
            moved = true;
        }
        // Qwen-Image's steps and guidance for 3D pictures and edits now come from the set (docs/setup-and-models.md#model-sets).
        let (pic, ed) = (PictureDefaults::default(), EditDefaults::default());
        if self.picture.qwen_steps != pic.qwen_steps
            || self.picture.qwen_cfg_scale != pic.qwen_cfg_scale
            || self.edit.qwen_steps != ed.qwen_steps
            || self.edit.qwen_cfg_scale != ed.qwen_cfg_scale
        {
            sets.qwen_image.normalize();
            let std = &mut sets.qwen_image.sets[0].recipe.standard;
            if self.picture.qwen_steps != pic.qwen_steps {
                std.steps.get_or_insert(self.picture.qwen_steps);
            }
            if self.edit.qwen_steps != ed.qwen_steps {
                std.edit_steps.get_or_insert(self.edit.qwen_steps);
            }
            if self.picture.qwen_cfg_scale != pic.qwen_cfg_scale {
                std.guidance.get_or_insert(self.picture.qwen_cfg_scale);
            } else if self.edit.qwen_cfg_scale != ed.qwen_cfg_scale {
                std.guidance.get_or_insert(self.edit.qwen_cfg_scale);
            }
            (self.picture.qwen_steps, self.picture.qwen_cfg_scale) = (pic.qwen_steps, pic.qwen_cfg_scale);
            (self.edit.qwen_steps, self.edit.qwen_cfg_scale) = (ed.qwen_steps, ed.qwen_cfg_scale);
            moved = true;
        }
        if let Some(d) = self.video.lora_dir.take() {
            sets.h3.normalize();
            sets.h3.sets[0].lora_dir.get_or_insert(d);
            moved = true;
        }
        let own: Vec<(&str, PathBuf)> = [
            ("fl2va", self.video.transformer.take()),
            ("ref2va", self.video.ref_transformer.take()),
            ("encoder", self.video.encoder.take()),
        ]
        .into_iter()
        .filter_map(|(role, p)| p.map(|p| (role, p)))
        .collect();
        if !own.is_empty() {
            let h3 = &mut sets.h3;
            h3.normalize();
            let i = h3.add("My H3 files");
            for (role, p) in own {
                h3.sets[i].files.insert(role.into(), Source::File(p));
            }
            h3.in_use = h3.sets[i].name.clone();
            moved = true;
        }
        sets.normalize();
        moved
    }

    pub fn load() -> Result<Self> {
        Self::load_from(&Self::default_path())
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension(format!("json.{}-{}.tmp", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        let res = std::fs::write(&tmp, serde_json::to_string_pretty(self)?).and_then(|_| std::fs::rename(&tmp, path));
        if let Err(e) = res {
            std::fs::remove_file(&tmp).ok();
            return Err(e.into());
        }
        Ok(())
    }

    pub fn save(&self) -> Result<()> {
        self.save_to(&Self::default_path())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engines_lie_beside_the_binary_or_in_the_checkout() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        // Installed or unpacked: engines/ beside the program.
        std::fs::create_dir_all(d.join("lib/artlab/engines")).unwrap();
        assert_eq!(engines_beside(&d.join("lib/artlab/artlab")), d.join("lib/artlab/engines"));
        // Built by cargo, the tests and examples too: the checkout's dist/engines.
        for exe in ["src/target/release/artlab", "src/target/debug/deps/artlab-1", "src/target/debug/examples/x"] {
            assert_eq!(engines_beside(&d.join(exe)), d.join("src/dist/engines"));
        }
        // None there: the place it should be.
        assert_eq!(engines_beside(&d.join("bin/artlab")), d.join("bin/engines"));
    }

    #[test]
    fn the_engines_folder_is_never_saved() {
        let s = Settings { engines_dir: "/somewhere/else".into(), ..Default::default() };
        let text = serde_json::to_string(&s).unwrap();
        assert!(!text.contains("engines_dir"));
        // Settings from before (docs/engines-and-packaging.md) name a folder and builds artlab no longer uses.
        let old = r#"{"engines_dir": "/old/engines", "engines": {"sd_ultratex": "/old/sd-cli", "sd_video": "/old/video/sd-cli", "llama_music": null}}"#;
        let s: Settings = serde_json::from_str(old).unwrap();
        assert_eq!(s.engines_dir, engines_dir());
        assert_eq!(s.engines, EnginePaths::default());
    }

    #[test]
    fn round_trips_and_fills_missing_fields() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s.json");
        assert_eq!(Settings::load_from(&path).unwrap(), Settings::default());
        std::fs::write(&path, r#"{"finish": {"faces": 5000}}"#).unwrap();
        let s = Settings::load_from(&path).unwrap();
        assert_eq!(s.finish.faces, 5000);
        assert_eq!(s.finish.atlas, 2048);
        assert_eq!(s.edit.model, ImageModel::QwenImage21);
        s.save_to(&path).unwrap();
        assert_eq!(Settings::load_from(&path).unwrap(), s);
        std::fs::write(&path, r#"{"edit": {"model": "flux2-klein", "qwen_image_dir": "/q"}}"#).unwrap();
        let s = Settings::load_from(&path).unwrap();
        assert_eq!((s.edit.model, s.edit.qwen_steps), (ImageModel::Flux2Klein, 12));
        // Settings from before the picture's model choice get the default, Qwen-Image 2.1 (FLUX.2 klein when its files are missing).
        assert_eq!((s.picture.model, s.picture.steps), (ImageModel::QwenImage21, 4));
        std::fs::write(&path, r#"{"picture": {"model": "flux2-klein"}}"#).unwrap();
        assert_eq!(Settings::load_from(&path).unwrap().picture.model, ImageModel::Flux2Klein);
        std::fs::write(&path, r#"{"picture": {"model": "qwen-image-2.1", "steps": 4}}"#).unwrap();
        let s = Settings::load_from(&path).unwrap();
        assert_eq!((s.picture.model, s.picture.qwen_steps, s.picture.width), (ImageModel::QwenImage21, 20, 1024));
        // Settings from before the 3D detail setting get the default (High, measured in docs/model-and-refine.md#3d-detail).
        std::fs::write(&path, r#"{"model": {"gss": 10.0, "no_fa": true}}"#).unwrap();
        assert_eq!(Settings::load_from(&path).unwrap().model.res, ModelRes::HIGH);
        // … and the clean-up: watertight since the blind A/B (docs/watertight.md#measured), unless one was chosen.
        assert_eq!(Settings::load_from(&path).unwrap().model.cleanup, Cleanup::Watertight);
        // Refine detail: Direct3D-V3 since docs/model-and-refine.md#the-switches; the old key held Hi3D, then the default, and is left
        // unread.
        std::fs::write(&path, r#"{"model": {"refine_engine": "hi3d"}}"#).unwrap();
        assert_eq!(Settings::load_from(&path).unwrap().model.refine_engine, RefineEngine::D3v3);
        std::fs::write(&path, r#"{"model": {"refine_with": "hi3d"}}"#).unwrap();
        assert_eq!(Settings::load_from(&path).unwrap().model.refine_engine, RefineEngine::Hi3d);
        // VecShape builds: fine detail and paint on unless turned off (docs/model-and-refine.md#the-switches).
        let m = Settings::load_from(&path).unwrap().model;
        assert!(m.vecshape_detail && m.vecshape_paint);
        std::fs::write(&path, r#"{"model": {"vecshape_paint": false}}"#).unwrap();
        let m = Settings::load_from(&path).unwrap().model;
        assert!(m.vecshape_detail && !m.vecshape_paint);
        std::fs::write(&path, r#"{"model": {"cleanup": "pixal3d"}}"#).unwrap();
        assert_eq!(Settings::load_from(&path).unwrap().model.cleanup, Cleanup::Pixal3d);
        std::fs::write(&path, r#"{"engines": {"wtivo": "/w/wtivo-cli"}}"#).unwrap();
        assert_eq!(Settings::load_from(&path).unwrap().engines.wtivo.as_deref(), Some(Path::new("/w/wtivo-cli")));
    }

    #[test]
    fn the_theme_follows_the_desktop_unless_one_is_chosen() {
        assert_eq!(serde_json::from_str::<Settings>("{}").unwrap().theme, Theme::System);
        for t in Theme::ALL {
            let s: Settings = serde_json::from_str(&format!(r#"{{"theme": "{}"}}"#, t.id())).unwrap();
            assert_eq!((s.theme, Theme::from_id(t.id())), (t, Some(t)));
        }
    }

    #[test]
    fn a_folder_per_model_becomes_a_model_folder() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s.json");
        let load = |ace: &Path| {
            let text = serde_json::json!({"model_folders": ["/home/me/models"], "model_sets": {
                "qwen-image-2.1": {"folder": "/home/me/models"}, "ace-music": {"folder": ace}}});
            std::fs::write(&path, text.to_string()).unwrap();
            Settings::load_from(&path).unwrap()
        };
        // Inside a model folder already: nothing to add.
        let s = load(Path::new("/home/me/models/ACE-Music-V1-Flash-GGUF"));
        assert_eq!(s.model_folders, [Path::new("/home/me/models")]);
        s.save_to(&path).unwrap();
        assert!(!std::fs::read_to_string(&path).unwrap().contains("\"folder\""));
        assert_eq!(Settings::load_from(&path).unwrap(), s);
        // Where the search doesn't look, or elsewhere: one more folder.
        assert_eq!(load(Path::new("/home/me/models/.ace")).model_folders.len(), 2);
        assert_eq!(load(Path::new("/mnt/ace")).model_folders.len(), 2);
        // The file itself: Default's file.
        let file = dir.path().join("ace.gguf");
        std::fs::write(&file, b"x").unwrap();
        let s = load(&file);
        assert_eq!(s.model_folders.len(), 1);
        assert_eq!(s.model_sets.ace_music.sets[0].files["model"], Source::File(file));
    }

    #[test]
    fn old_model_keys_move_into_the_sets_once() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s.json");
        std::fs::write(
            &path,
            r#"{"edit": {"qwen_image_dir": "/home/me/models"}, "image": {"lora_dir": "/home/me/models/lora"},
                "music": {"ace_dir": "/a", "steps": 20},
                "video": {"encoder": "/m/sakura.gguf", "transformer": "/m/fl2va.gguf", "lora_dir": "/l/h3"}}"#,
        )
        .unwrap();
        let s = Settings::load_from(&path).unwrap();
        let q = &s.model_sets.qwen_image;
        assert_eq!(s.model_folders, [Path::new("/home/me/models"), Path::new("/a")]);
        assert!(q.folder.is_none() && s.model_sets.ace_music.folder.is_none());
        assert_eq!(q.sets[0].lora_dir.as_deref(), Some(Path::new("/home/me/models/lora")));
        let ace = &s.model_sets.ace_music;
        assert_eq!(ace.recipe(SetModel::AceMusic, ace.default_set()).standard.steps, Some(20));
        // The person's own H3 files become a set of their own, in use; Default stays artlab's downloads.
        let h3 = &s.model_sets.h3;
        assert_eq!(h3.in_use, "My H3 files");
        let mine = h3.get("My H3 files").unwrap();
        assert_eq!(h3.source(mine, "encoder"), Source::File("/m/sakura.gguf".into()));
        assert_eq!(h3.source(mine, "ref2va"), Source::Download);
        assert_eq!(h3.source(h3.default_set(), "fl2va"), Source::Download);
        assert_eq!(h3.lora_dir(mine).as_deref(), Some(Path::new("/l/h3")));
        assert!(s.edit.qwen_image_dir.is_none() && s.video.encoder.is_none() && s.music.ace_dir.is_none());
        // Saved, the old keys are gone and loading again changes nothing.
        s.save_to(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains("qwen_image_dir") && !text.contains("\"transformer\"") && !text.contains("ace_dir"), "{text}");
        assert_eq!(Settings::load_from(&path).unwrap(), s);
        // Settings with no old keys get one Default set per model.
        let d = Settings::default();
        assert!(SetModel::ALL.iter().all(|m| d.model_sets.get(*m).sets.len() == 1 && d.model_sets.get(*m).in_use == "Default"));
    }

    #[test]
    fn model_res_takes_whole_grid_cells_in_range() {
        assert_eq!(ModelRes::check(1024), Ok(1024));
        assert_eq!(ModelRes::check(1280), Ok(1280));
        assert!(ModelRes::check(512).is_err());
        assert!(ModelRes::check(1030).is_err());
        assert!(ModelRes::check(ModelRes::MAX + 16).is_err());
        assert_eq!(ModelRes::sane(1030), 1024);
        assert_eq!(ModelRes::sane(1290), 1296);
        assert_eq!(ModelRes::sane(4000), ModelRes::MAX);
        assert_eq!(ModelRes::label(1536), "High (1536)");
        assert_eq!(ModelRes::label(1280), "Custom (1280)");
    }
}
