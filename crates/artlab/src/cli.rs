//! The command line: the same Library, steps and installs as the studio.

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;

use anyhow::{Context, Result, bail, ensure};
use artlab_core::gameready::{GameReadyOptions, Kind, Remesher};
use artlab_core::plan::{Have, Step, Want};
use artlab_core::settings::{SetModel, Source};
use artlab_core::{Settings, StepState};
use artlab_pipeline::{Event, EventKind, RunOptions, Runner, TaskId, human_bytes};
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "artlab",
    version,
    about = "Sentence → picture → 3D model, and music, locally. No arguments opens the studio.",
    after_help = "Music by ACE Music (https://acemusic.ai): ACE Music v1 Flash, run by audio.cpp."
)]
pub struct Args {
    /// Settings file (default: ~/.config/artlab/settings.json).
    #[arg(long, global = true)]
    pub settings: Option<PathBuf>,
    /// Hide what this command makes or changes; `list` shows hidden assets too; without a command, the studio opens with
    /// them shown.
    #[arg(long, global = true)]
    pub hidden: bool,
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum WantArg {
    Picture,
    Prop,
    /// A prop sheet: several props in one picture, split after the 3D model.
    Props,
    Character,
}

impl From<WantArg> for Want {
    fn from(w: WantArg) -> Self {
        match w {
            WantArg::Picture => Want::Picture,
            WantArg::Prop => Want::Prop,
            WantArg::Props => Want::Props,
            WantArg::Character => Want::Character,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum PromptKindArg {
    Picture,
    Edit,
    Music,
    Lyrics,
    Video,
    VideoEdit,
}

#[derive(Subcommand)]
pub enum WordingCmd {
    List,
    Show { task: String, name: Option<String> },
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum ImageModelArg {
    #[value(name = "qwen-image-2.1")]
    QwenImage21,
    #[value(name = "flux2-klein")]
    Flux2Klein,
}

impl From<ImageModelArg> for artlab_core::settings::ImageModel {
    fn from(m: ImageModelArg) -> Self {
        match m {
            ImageModelArg::QwenImage21 => Self::QwenImage21,
            ImageModelArg::Flux2Klein => Self::Flux2Klein,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum CleanupArg {
    Pixal3d,
    Watertight,
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum ThemeArg {
    System,
    Dark,
    Light,
}

impl From<ThemeArg> for artlab_core::settings::Theme {
    fn from(t: ThemeArg) -> Self {
        match t {
            ThemeArg::System => Self::System,
            ThemeArg::Dark => Self::Dark,
            ThemeArg::Light => Self::Light,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum RefineEngineArg {
    Hi3d,
    D3v3,
}

impl From<RefineEngineArg> for artlab_core::settings::RefineEngine {
    fn from(e: RefineEngineArg) -> Self {
        match e {
            RefineEngineArg::Hi3d => Self::Hi3d,
            RefineEngineArg::D3v3 => Self::D3v3,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ModelEngineArg {
    Pixal3d,
    D3v3,
}

impl From<ModelEngineArg> for artlab_core::settings::ModelEngine {
    fn from(e: ModelEngineArg) -> Self {
        match e {
            ModelEngineArg::Pixal3d => Self::Pixal3d,
            ModelEngineArg::D3v3 => Self::D3v3,
        }
    }
}

/// A part of a build turned on or off (VecShape's fine detail and paint, docs/model-and-refine.md#the-switches).
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum OnOff {
    On,
    Off,
}

impl From<OnOff> for bool {
    fn from(v: OnOff) -> Self {
        v == OnOff::On
    }
}

impl From<CleanupArg> for artlab_core::settings::Cleanup {
    fn from(c: CleanupArg) -> Self {
        match c {
            CleanupArg::Pixal3d => Self::Pixal3d,
            CleanupArg::Watertight => Self::Watertight,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum RigFromArg {
    GameReady,
    Model,
}

impl From<RigFromArg> for artlab_pipeline::RigFrom {
    fn from(f: RigFromArg) -> Self {
        match f {
            RigFromArg::GameReady => Self::GameReady,
            RigFromArg::Model => Self::Model,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum FrontArg {
    Mine,
    Drawn,
}

impl From<FrontArg> for artlab_pipeline::FrontChoice {
    fn from(f: FrontArg) -> Self {
        match f {
            FrontArg::Mine => artlab_pipeline::FrontChoice::Mine,
            FrontArg::Drawn => artlab_pipeline::FrontChoice::Drawn,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, ValueEnum)]
pub(crate) enum EngineArg {
    Kimodo,
    Unimate,
}

impl std::fmt::Display for EngineArg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if *self == EngineArg::Kimodo { "kimodo" } else { "unimate" })
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum SideArg {
    Left,
    Right,
}

impl From<SideArg> for artlab_pipeline::Side {
    fn from(s: SideArg) -> Self {
        match s {
            SideArg::Left => artlab_pipeline::Side::Left,
            SideArg::Right => artlab_pipeline::Side::Right,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum StepArg {
    Picture,
    Cutout,
    /// The back picture (more views: the 3D model is built from four views).
    Back,
    Model,
    /// Split a prop sheet's 3D model into its props.
    Split,
    /// The old quick finish (post-replay decimation, triangles only).
    Finished,
    /// Clean quads, baked maps, real height, LODs for props.
    GameReady,
    /// A skeleton and skin weights for a character.
    Rig,
    /// Preset moves on the rig (see --moves).
    Animate,
}

impl From<StepArg> for Step {
    fn from(s: StepArg) -> Self {
        match s {
            StepArg::Picture => Step::Picture,
            StepArg::Cutout => Step::Cutout,
            StepArg::Back => Step::Back,
            StepArg::Model => Step::Model,
            StepArg::Split => Step::Split,
            StepArg::Finished => Step::Finished,
            StepArg::GameReady => Step::GameReady,
            StepArg::Rig => Step::Rig,
            StepArg::Animate => Step::Animate,
        }
    }
}

#[derive(Subcommand)]
pub enum Command {
    /// What is installed and what is missing.
    Status,
    /// The Image studio (docs/image-studio.md): draw, edit, inpaint, compose, extend or redraw pictures with Qwen-Image 2.1;
    /// upscale (Real-ESRGAN) or cut out (BEN3). The pictures become versions of a picture asset (`--into`), or
    /// of a new one. `extract "dog, ball"` makes a new picture of each thing found in --source (SAM 3).
    Image {
        #[arg(value_enum)]
        tool: ImageToolArg,
        /// What to draw, or what to change (upscale and cutout take none).
        #[arg(default_value = "")]
        prompt: String,
        /// Add the pictures to this picture asset instead of making a new one.
        #[arg(long)]
        into: Option<String>,
        /// Generate: a sketch that guides the picture's layout and shapes (a file, or an asset: its current picture).
        #[arg(long)]
        sketch: Option<String>,
        /// Generate, with --sketch: how closely to follow the sketch (default: balanced).
        #[arg(long, value_enum, default_value_t = SketchFollowArg::Balanced)]
        sketch_follow: SketchFollowArg,
        /// Generate, compose, edit: apply a saved or bundled starter art style (id or exact name; see `artlab style list`).
        #[arg(long)]
        style: Option<String>,
        /// Generate, compose, edit, with --style: how strongly to follow the art style (default: balanced).
        #[arg(long, value_enum, default_value_t = StyleFollowArg::Balanced)]
        style_follow: StyleFollowArg,
        /// Edit, inpaint, extend: the picture to work on (a file, or an asset: its current picture).
        #[arg(long)]
        source: Option<String>,
        /// Edit: marks drawn on the picture (a PNG, transparent where nothing is drawn).
        #[arg(long)]
        marks: Option<PathBuf>,
        /// Inpaint: white where the picture is redrawn.
        #[arg(long)]
        mask: Option<PathBuf>,
        /// Compose: the pictures in order (files or assets); edit: pictures to borrow from.
        #[arg(long, value_delimiter = ',')]
        pictures: Vec<String>,
        /// Generate, compose: the size, e.g. 1024x1024, 2048x2048, 1696x2528 (default 1024², compose: picture 1's shape).
        #[arg(long)]
        size: Option<String>,
        /// Extend: pixels added left,top,right,bottom.
        #[arg(long, value_delimiter = ',')]
        extend: Option<Vec<u32>>,
        #[arg(long)]
        steps: Option<u32>,
        #[arg(long)]
        guidance: Option<f32>,
        #[arg(long)]
        seed: Option<u64>,
        /// Generate: pictures in one run.
        #[arg(long, default_value_t = 1)]
        batch: u32,
        /// Words to stay away from.
        #[arg(long, default_value = "")]
        negative: String,
        /// A transparent picture: `cutout` (drawn on plain grey, cut out with BEN3) or `qwen` (Qwen's RGBA mode).
        #[arg(long, value_enum)]
        transparent: Option<TransparentArg>,
        /// Inpaint: how much the area may change (0..1, default 1).
        #[arg(long)]
        strength: Option<f32>,
        /// Let the change blend into the whole picture instead of keeping the rest exactly.
        #[arg(long)]
        blend: bool,
        /// A LoRA from the LoRA folder, as FILE:STRENGTH (repeatable).
        #[arg(long)]
        lora: Vec<String>,
        /// Upscale: 2 or 4; redraw: how many times bigger (up to 2048×2048 pixels).
        #[arg(long, default_value_t = 2)]
        scale: u32,
        /// Cut out: crop to the subject.
        #[arg(long)]
        crop: bool,
        /// Extract: take whatever the prompt helper sees in the picture instead of naming it.
        #[arg(long)]
        everything: bool,
        /// Extract: the one thing at this pixel, X,Y (repeatable: more pixels of the same thing).
        #[arg(long)]
        at: Vec<String>,
        /// Extract, with --at: a pixel X,Y that doesn't belong to the thing (repeatable).
        #[arg(long)]
        not: Vec<String>,
        /// Extract: only list what is found.
        #[arg(long)]
        list: bool,
        /// Extract: only these numbers of the list, e.g. 1,3. With --at the first is taken, the others are other readings of it.
        #[arg(long, value_delimiter = ',')]
        pick: Vec<usize>,
        /// Extract: also draw what was hidden or cut off, as a second version of each picture (invented by Qwen-Image 2.1).
        #[arg(long)]
        complete: bool,
        /// Extract: also make the scene without the things.
        #[arg(long)]
        background: bool,
        /// Extract, with --background: what lies behind them ("a lawn of long, uneven grass"; default: the prompt helper looks).
        #[arg(long, default_value = "")]
        behind: String,
        /// Draw Fast, as the set's recipe says (Default: Qwen-Image 2.1 Turbo, 8 steps, guidance 1).
        #[arg(long)]
        turbo: bool,
        /// The Qwen-Image 2.1 set to draw with (`artlab sets`; default: the one in use).
        #[arg(long)]
        set: Option<String>,
        /// The helper's instruction (docs/prompt-helper.md#your-own-instructions): one of yours by name, or `artlab` (default: what Setup
        /// picks).
        #[arg(long)]
        wording: Option<String>,
    },
    /// Reusable art styles for Image › Generate (docs/image-studio.md#art-styles): generate reference images with
    /// Qwen-Image 2.1 or import existing pictures, then generate new pictures in that style (`image generate --style`).
    Style {
        #[command(subcommand)]
        cmd: crate::style_cli::StyleCmd,
    },
    /// The Music studio (docs/music-studio.md): music from words with ACE Music V1 Flash (run by audio.cpp), and finishing it
    /// (trim, seamless loop, fades, loudness). Music by ACE Music, https://acemusic.ai.
    Music {
        #[command(subcommand)]
        cmd: MusicCmd,
    },
    /// Records in the Music studio (docs/music-studio.md#records): singles, EPs and albums with an artist style, a cover and songs in
    /// order.
    Record {
        #[command(subcommand)]
        cmd: crate::record_cli::RecordCmd,
    },
    /// The Video studio (docs/video-studio.md): video with sound from MiniMax H3 (run by stable-diffusion.cpp): from words, a start
    /// and/or end picture, or references; extend, upscale and finish clips. MiniMax H3's licence excludes use in the
    /// EU, UK, US and South Korea unless MiniMax licensed you (Setup lists it).
    Video {
        #[command(subcommand)]
        cmd: VideoCmd,
    },
    /// Films in the Video studio (docs/video-studio.md#films): longer, cohesive multi-shot films with shared look,
    /// pinned @references, start/end frame chaining, multiple video/audio tracks and final video rendering.
    Film {
        #[command(subcommand)]
        cmd: crate::film_cli::FilmCmd,
    },
    /// Download or build one component (ids from `status`). Asks first unless --yes.
    Install {
        component: String,
        #[arg(long)]
        yes: bool,
    },
    /// Make something new: a picture, a prop or a character.
    Create {
        /// What it should be.
        description: Option<String>,
        #[arg(long, value_enum, default_value = "character")]
        want: WantArg,
        /// Start from this picture instead of drawing one.
        #[arg(long)]
        picture: Option<PathBuf>,
        #[arg(long, value_enum)]
        stop_after: Option<StepArg>,
        #[arg(long)]
        seed: Option<u64>,
        /// Send the description as typed, without the goal's proven wording.
        #[arg(long)]
        raw_prompt: bool,
        /// Also draw the back and both sides from the picture, and build the 3D model from all four
        /// (needs the pixal3d-mv download).
        #[arg(long, alias = "more-views")]
        front_back: bool,
        /// 3D detail: Pixal3D's geometry grid, 1024 (standard) to 1536 (high), a multiple of 16.
        /// Default: the saved setting (`artlab settings --res`).
        #[arg(long, value_parser = parse_res)]
        res: Option<u32>,
        /// The model that draws the picture (default: the saved setting, `artlab settings --picture-model`).
        #[arg(long, value_enum)]
        picture_model: Option<ImageModelArg>,
        /// Apply a saved or bundled starter art style when drawing the picture (id or exact name; `artlab style list`).
        #[arg(long)]
        style: Option<String>,
        /// With --style: how strongly to follow the art style (default: balanced).
        #[arg(long, value_enum, default_value_t = StyleFollowArg::Balanced)]
        style_follow: StyleFollowArg,
    },
    /// Repaint part of a picture: white in the mask is redrawn as the instruction says (a new version).
    Brush {
        asset: String,
        /// What should be in the painted area.
        instruction: String,
        /// The stroke: a picture, white where to repaint (any size; scaled to the picture).
        #[arg(long)]
        mask: PathBuf,
        /// Repaint the back picture instead of the front.
        #[arg(long)]
        back: bool,
        #[arg(long)]
        seed: Option<u64>,
    },
    /// Run steps again on an existing asset (each makes a new version).
    Run {
        asset: String,
        #[arg(value_enum, required = true)]
        steps: Vec<StepArg>,
        /// Quick finish: target triangle count. With `--refine`: faces of the refined mesh (default 1000000,
        /// 50000 to 4000000).
        #[arg(long)]
        faces: Option<u32>,
        #[arg(long)]
        seed: Option<u64>,
        #[command(flatten)]
        game: GameArgs,
        /// Animate: move ids, comma-separated (see `artlab moves`); default idle,walk,run,jump,wave.
        #[arg(long, value_delimiter = ',')]
        moves: Option<Vec<String>>,
        /// Back: draw only this side again (left or right); the back and the other side are kept.
        #[arg(long, value_enum)]
        side: Option<SideArg>,
        /// Back: draw back and sides from this front: `mine` (the cut-out) or `drawn` (a straight
        /// front drawn from it; a new one with --seed). Default: decided by the picture's outline.
        #[arg(long, value_enum)]
        front: Option<FrontArg>,
        /// Split: prop names in reading order, comma-separated (default: from the description when it lists them).
        #[arg(long, value_delimiter = ',')]
        names: Option<Vec<String>>,
        /// 3D detail: Pixal3D's geometry grid, 1024 (standard) to 1536 (high), a multiple of 16.
        /// Default: the saved setting (`artlab settings --res`).
        #[arg(long, value_parser = parse_res)]
        res: Option<u32>,
        /// Model: graft a hero face onto the current 3D model (its head built again from an upscaled crop).
        #[arg(long, conflicts_with_all = ["refine", "retexture"])]
        hero: bool,
        /// Model: refine the current 3D model's geometry at this grid (512, 1024 or 1536; `--refine` alone: the model's
        /// own 3D detail, so a 1536 model is refined at 1536).
        #[arg(long, num_args = 0..=1, default_missing_value = "0", value_parser = parse_refine, conflicts_with_all = ["hero", "retexture", "res"])]
        refine: Option<u32>,
        /// Model: the engine of --refine: `hi3d` (Hi3D v1.0) or `d3v3` (Direct3D-V3 1.1; needs `artlab install d3v3`,
        /// docs/model-and-refine.md#vecshape--direct3d-v3). Default: the saved setting.
        #[arg(long, value_enum, requires = "refine")]
        refine_engine: Option<RefineEngineArg>,
        /// Model: the engine that builds it: `pixal3d` (one or four pictures) or `d3v3` (VecShape + Direct3D-V3 from the
        /// cut-out alone, painted by UltraTex; needs `artlab install vecshape`, `d3v3` and `ultratex`,
        /// docs/model-and-refine.md#the-chain; `--detail off` and `--paint off` leave out Direct3D-V3 or UltraTex). `--res` 1536 ends the
        /// cascade at 1536, below at 1024; `--faces` sets its faces (default 1000000). Default: the saved setting, which
        /// leaves assets with a back picture to Pixal3D.
        #[arg(long, value_enum, conflicts_with_all = ["refine", "retexture", "hero"])]
        engine: Option<ModelEngineArg>,
        /// Model, VecShape builds: Direct3D-V3's fine detail (`off`: VecShape's own 512-grid shape, ~3 min, no normal
        /// map). Default: the saved setting (`artlab settings --vecshape-detail`), on.
        #[arg(long, value_enum, conflicts_with_all = ["refine", "retexture", "hero"])]
        detail: Option<OnOff>,
        /// Model, VecShape builds: UltraTex's paint (`off`: a grey model; paint it later with `--retexture`). Default: the
        /// saved setting (`artlab settings --vecshape-paint`), on.
        #[arg(long, value_enum, conflicts_with_all = ["refine", "retexture", "hero"])]
        paint: Option<OnOff>,
        /// Model: paint the current 3D model's base colour, metal and roughness again with UltraTex from the asset's
        /// picture (a new Model version; geometry unchanged), at 512, 1024 or 2048 pixels per view (`--retexture`
        /// alone: 1024 where the view fits, else 512). Needs `artlab install ultratex`.
        #[arg(long, num_args = 0..=1, default_missing_value = "auto", value_parser = parse_texture_px, conflicts_with_all = ["hero", "refine", "res"])]
        retexture: Option<u32>,
        /// Picture: the model that draws it (default: the saved setting).
        #[arg(long, value_enum)]
        picture_model: Option<ImageModelArg>,
        /// Picture: enlarge the current picture 2 or 4 times (Real-ESRGAN) instead of drawing a new one.
        #[arg(long, value_parser = parse_upscale)]
        upscale: Option<u32>,
        /// Model: texture size of the full-detail model (512–8192, default 2048).
        #[arg(long)]
        atlas: Option<u32>,
        /// Model: flow steps of the shape (default 12; needs pixal3d.cpp built with artlab's flow-steps patch).
        #[arg(long)]
        shape_steps: Option<u32>,
        /// Model: flow steps of the texture (default 12).
        #[arg(long)]
        texture_steps: Option<u32>,
        /// Model: the clean-up after the decode: `pixal3d` (its own) or `watertight` (one closed surface, finer relief,
        /// ~30 s more, docs/watertight.md). Default: the saved setting.
        #[arg(long, value_enum)]
        cleanup: Option<CleanupArg>,
        /// Rig: keep the auto-rigger's skeleton as it is (a flower, an animal, a prop); no moves.
        #[arg(long)]
        any_shape: bool,
        /// Rig: the model it rigs, `game-ready` (default; LOD0, light) or `model` (the full 3D model as it is, no
        /// Game-ready needed; every vertex kept, so the rigged GLB and its moves are heavy, ~50 s for 260k vertices).
        #[arg(long, value_enum)]
        from: Option<RigFromArg>,
        /// Cut-out: keep the whole picture instead of removing the background (a scene, a diorama, or a subject the
        /// background remover cuts badly).
        #[arg(long)]
        whole: bool,
        /// Rig / animate on an any-shape rig: the body type UniMate labels it for (auto, four-legs, bird, fish, snake);
        /// kept with the rig. Default: the saved choice, else a guess from the description.
        #[arg(long, value_parser = parse_body)]
        body: Option<artlab_geo::unimate::body::BodyType>,
        /// Back: drawings per side (1–6, default 3).
        #[arg(long)]
        side_tries: Option<u32>,
        /// Back: draw every try and use the first (default: keep the first that faces the right way).
        #[arg(long)]
        all_tries: bool,
        /// Back: the side wording; `{side}` stands for left or right.
        #[arg(long)]
        side_wording: Option<String>,
        /// Back/Model: the back's outline must match the front's mirrored at least this much (default 0.8).
        #[arg(long)]
        back_match: Option<f64>,
        /// Back: use your own picture for one view, e.g. `--own left=photo.png` (back, left or right).
        #[arg(long, value_parser = parse_own)]
        own: Option<(artlab_pipeline::ViewSlot, PathBuf)>,
    },
    /// Use another kept try for a side of the current back (see the `kept` tries in `back-N-sides.json`).
    UseSide {
        asset: String,
        #[arg(value_enum)]
        side: SideArg,
        /// The try's number (1-based).
        try_no: u32,
    },
    /// How long runs took on this machine, per model and settings: what the time estimates come from.
    Times {
        /// Forget them: estimates start again from artlab's own guesses.
        #[arg(long)]
        clear: bool,
    },
    /// Delete one of your own moves (made with `new-move`; see `artlab moves`). Its files go to the desktop trash;
    /// characters that play it keep it until their moves are made again.
    DeleteMove {
        /// The move's id, e.g. my-a-person-waves.
        id: String,
        /// Don't ask.
        #[arg(long)]
        yes: bool,
    },
    /// Delete a version of a step, or the whole asset (files go to the desktop trash).
    Delete {
        asset: String,
        /// The step whose version to delete; leave it out to delete the whole asset.
        #[arg(value_enum)]
        step: Option<StepArg>,
        /// The version's number (as shown, e.g. 3 for model-3); default: the one in use.
        version: Option<usize>,
        /// Don't ask.
        #[arg(long)]
        yes: bool,
    },
    /// Turn one prop of a split sheet about the vertical (it faced sideways); its game-ready version is re-made.
    Turn {
        asset: String,
        /// The prop's name (see the split's props.json).
        prop: String,
        #[arg(long, default_value_t = 90.0, allow_negative_numbers = true)]
        degrees: f32,
    },
    /// Fix spots on the 3D model (fill a pocket, smooth a bump, repaint from the picture). SPOTS is a
    /// JSON list: [{"point": [x, y, z], "size": 0.025, "mode": "fill|smooth|repaint", "strength": 0.6}],
    /// points in the model file's units, size a share of its height. Without --keep only a preview is written.
    Fix {
        asset: String,
        spots: PathBuf,
        /// Keep the result as a new version of the 3D model.
        #[arg(long)]
        keep: bool,
        /// Also copy the preview here (to look at it elsewhere).
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// A new skin for the game-ready model: the front is redrawn with the change, the model's saved shape painted
    /// again from it and baked onto the game-ready LODs (same mesh, so the rig fits).
    Skin {
        asset: String,
        /// What to change, e.g. "make the armour gold".
        instruction: String,
        /// The skin's name (default: from the change).
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        seed: Option<u64>,
        /// Only draw the new front (to look at it); build later with --picture.
        #[arg(long)]
        draw_only: bool,
        /// Build from this drawn front instead of drawing one.
        #[arg(long)]
        picture: Option<PathBuf>,
    },
    /// Stand the current 3D model up when it came out tipped (a picture taken from above or below): a new Model
    /// version, its pictures' cameras turned with it. Without angles the tilt is guessed (tightest bounding box).
    Straighten {
        asset: String,
        /// Degrees about x: positive tips the top towards the front (−45 to 45).
        #[arg(long, allow_hyphen_values = true)]
        x: Option<f32>,
        /// Degrees about the depth axis: positive rolls its top towards its own right (−20 to 20).
        #[arg(long, allow_hyphen_values = true)]
        z: Option<f32>,
        /// Only print the guessed angles.
        #[arg(long)]
        guess: bool,
    },
    /// Flip a drawn side left to right in place, when it faces the wrong way.
    Mirror {
        asset: String,
        #[arg(value_enum)]
        side: SideArg,
    },
    /// UniMate's labels on the asset's current rig (docs/rig-and-moves.md#any-shape): list them, or set your own (`bone_5=Tail`; an empty
    /// label gives the joint back to the body type), or `--reset` all of them.
    Labels {
        asset: String,
        /// JOINT=LABEL pairs.
        set: Vec<String>,
        #[arg(long, conflicts_with = "set")]
        reset: bool,
    },
    /// The moves the Animate step can play: the presets and the Library's own.
    Moves,
    /// Make a new move from a sentence, for every character in the Library (Kimodo: humanoids; UniMate: any rig, made
    /// on each rig when it plays, docs/rig-and-moves.md#any-shape); play it with
    /// `run <asset> animate --moves <id>`.
    NewMove {
        /// What happens, e.g. "a person does a cartwheel".
        prompt: String,
        /// Length: Kimodo 2 to 5 s (default 4), UniMate 2 to 6 s (default 2; longer moves chain 2 s clips).
        #[arg(long)]
        seconds: Option<f32>,
        #[arg(long)]
        seed: Option<u64>,
        /// The move's name in lists (default: the sentence's first words).
        #[arg(long)]
        label: Option<String>,
        /// Loop it (trim to its best cycle) and keep it in place; default: when the sentence reads like a cycle.
        #[arg(long, conflicts_with = "once")]
        cycle: bool,
        /// Which model: kimodo (default; humanoid rigs, 2–5 s) or unimate (any rig, 2 s; "An object …" sentences).
        #[arg(long, value_enum, default_value_t = EngineArg::Kimodo)]
        engine: EngineArg,
        /// Play it once and let it travel.
        #[arg(long)]
        once: bool,
        /// UniMate: prompt strength (its CFG scale, 1 to 10; default 3). Raise it (5 to 7) when a move comes out
        /// static or ignores the sentence.
        #[arg(long)]
        strength: Option<f32>,
    },
    /// List assets, newest first (hidden ones only with --hidden).
    List,
    /// Merge one or more pictures, songs or videos into one target asset (same kind). All versions move into TARGET,
    /// boards combine, Music records are updated, and the merged source folders are removed.
    Merge {
        /// The asset that keeps its name and receives all versions.
        target: String,
        /// One or more assets of the same kind to merge into TARGET.
        #[arg(required = true)]
        sources: Vec<String>,
    },
    /// Split versions out of a picture, song or video into a new asset of its own (or move them into `--into`).
    /// Pass version numbers as shown (e.g. `2 3` for v2 and v3), or `--all` to make every version its own asset.
    Split {
        /// The asset to split versions out of.
        asset: String,
        /// Version numbers to split out (as shown, e.g. 2 for v2). Leave empty with `--all`.
        #[arg(conflicts_with = "all")]
        versions: Vec<usize>,
        /// Make every version its own separate asset (keeps the current version in ASSET).
        #[arg(long)]
        all: bool,
        /// Name of the newly created asset (default: "<name> vN").
        #[arg(long, conflicts_with_all = ["all", "into"])]
        name: Option<String>,
        /// Move the chosen versions into an existing asset of the same kind instead of creating a new one.
        #[arg(long, conflicts_with = "all")]
        into: Option<String>,
    },
    /// Hide assets: they leave the Gallery, the pickers and `list` until hidden ones are asked for. Their files stay
    /// in the library folder, encrypted if a password is set (`artlab encrypt on`).
    Hide {
        #[arg(required = true)]
        assets: Vec<String>,
    },
    /// Stop hiding assets.
    Unhide {
        #[arg(required = true)]
        assets: Vec<String>,
    },
    /// Encrypt hidden assets with a password (docs/hidden-assets.md#encryption). Without a word after it: whether they are. The password
    /// is asked for, or read from standard input, one per line; commands with --hidden need it too.
    Encrypt {
        #[command(subcommand)]
        cmd: Option<EncryptCmd>,
    },
    /// The prompt helper (docs/prompt-helper.md#your-own-instructions): the prompt with one change and the rest word for word (printed).
    /// With --result it looks at what came of the prompt first (of a song, the ACE-Step Captioner listens), and WHAT may say what is off.
    Change {
        /// What should change ("night instead of day"), or with --result what is off ("the art style isn't what I wanted").
        what: String,
        /// The prompt as it stands (default with --result: the one it was made from).
        #[arg(long, required_unless_present_any = ["prompt_file", "result"])]
        prompt: Option<String>,
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        /// The picture, video or song made from the prompt: an asset, or a file.
        #[arg(long)]
        result: Option<String>,
        /// The asset's version to look at (default: the one in use).
        #[arg(long, requires = "result")]
        version: Option<usize>,
        /// What kind of prompt it is (default: what the result was made with, else picture).
        #[arg(long, value_enum)]
        kind: Option<PromptKindArg>,
        /// The helper's instruction: one of yours by name, or `artlab` (default: what Setup picks).
        #[arg(long)]
        wording: Option<String>,
    },
    /// The prompt helper's instructions (docs/prompt-helper.md#your-own-instructions): `artlab wording` lists them; `show TASK [NAME]`
    /// prints one (artlab's without NAME). TASK: image, image-edit, describe, music, lyrics, blend, track-list, cover, video, video-edit,
    /// describe-video, change, change-result.
    Wording {
        #[command(subcommand)]
        cmd: Option<WordingCmd>,
    },
    /// Model sets (docs/setup-and-models.md#model-sets): named ways to fill a model's files (Qwen-Image 2.1, MiniMax H3, ACE Music, the
    /// prompt helper), each with its own Standard and Fast recipe. MODEL is image, video, music or helper (or the model's key).
    Sets {
        #[command(subcommand)]
        cmd: Option<SetsCmd>,
    },
    /// Show or change settings.
    Settings {
        /// The studio's colours: system (as the desktop is), dark or light.
        #[arg(long, value_enum)]
        theme: Option<ThemeArg>,
        #[arg(long)]
        library_dir: Option<PathBuf>,
        #[arg(long)]
        models_dir: Option<PathBuf>,
        #[arg(long)]
        sd_cli: Option<PathBuf>,
        #[arg(long)]
        trellis_cli: Option<PathBuf>,
        #[arg(long)]
        post_replay: Option<PathBuf>,
        #[arg(long)]
        autoremesher: Option<PathBuf>,
        #[arg(long)]
        skintokens: Option<PathBuf>,
        /// A folder with model files of your own, searched with its subfolders (repeatable): the files
        /// of sets on "auto" are found there.
        #[arg(long, value_name = "DIR", aliases = ["qwen-image-dir", "ace-music-dir"])]
        model_folder: Vec<PathBuf>,
        /// Stop looking in this folder of yours (repeatable; nothing is deleted).
        #[arg(long, value_name = "DIR")]
        forget_model_folder: Vec<PathBuf>,
        /// Which model draws the picture from the description.
        #[arg(long, value_enum)]
        picture_model: Option<ImageModelArg>,
        /// Which model draws edits (back, sides, straight front, brush).
        #[arg(long, value_enum)]
        edit_model: Option<ImageModelArg>,
        /// The default 3D detail (see `create --res`).
        #[arg(long, value_parser = parse_res)]
        res: Option<u32>,
        /// The engine that builds models from one picture by default (docs/model-and-refine.md#vecshape--direct3d-v3).
        #[arg(long, value_enum)]
        model_engine: Option<ModelEngineArg>,
        /// VecShape builds by default: Direct3D-V3's fine detail on or off (docs/model-and-refine.md#the-switches).
        #[arg(long, value_enum)]
        vecshape_detail: Option<OnOff>,
        /// VecShape builds by default: UltraTex's paint on or off (docs/model-and-refine.md#the-switches).
        #[arg(long, value_enum)]
        vecshape_paint: Option<OnOff>,
        /// The engine of Refine detail by default.
        #[arg(long, value_enum)]
        refine_engine: Option<RefineEngineArg>,
        /// audio.cpp's `audiocpp_cli` (default: the one that came with artlab).
        #[arg(long)]
        audiocpp: Option<PathBuf>,
        /// Your own MiniMax H3 text encoder (e.g. an uncensored Qwen3-VL-32B GGUF; default: the installed one).
        #[arg(long)]
        video_encoder: Option<PathBuf>,
        /// Your own H3 FL2VA transformer (a finetune; default: the installed one).
        #[arg(long)]
        video_transformer: Option<PathBuf>,
        /// Your own H3 Ref2VA transformer (default: the installed one).
        #[arg(long)]
        video_ref_transformer: Option<PathBuf>,
    },
}

/// Common options of a video try.
#[derive(clap::Args, Clone)]
pub struct VideoOpts {
    /// Length in seconds, 4 to 15 (on H3's frame grid).
    #[arg(long, default_value_t = 5.0)]
    seconds: f32,
    /// Ambience and effects (H3's soundscape).
    #[arg(long, default_value = "")]
    sound: String,
    /// Music under it.
    #[arg(long, default_value = "")]
    music: String,
    /// A spoken line: LANGUAGE:WORDS or WHO|LANGUAGE:WORDS (repeatable), e.g. "the knight|German:Halt!".
    #[arg(long)]
    say: Vec<String>,
    /// No sound.
    #[arg(long)]
    silent: bool,
    /// 16:9, 9:16, 1:1, 4:3, 3:4, 21:9, or picture (the start picture's shape). Default: picture with a start or
    /// end picture, else 16:9.
    #[arg(long)]
    shape: Option<String>,
    /// The short side: 480 (quicker) or 768 (H3's own).
    #[arg(long, default_value_t = 480)]
    short: u32,
    /// Standard steps instead of the set's Fast (in Default: the 8-step Turbo LoRA).
    #[arg(long)]
    full: bool,
    /// Steps with --full (default: the set's, 30 in Default).
    #[arg(long)]
    steps: Option<u32>,
    /// The MiniMax H3 set to draw with (`artlab sets`; default: the one in use).
    #[arg(long)]
    set: Option<String>,
    #[arg(long)]
    seed: Option<u64>,
    /// Tries, each a version (seeds in a row).
    #[arg(long, default_value_t = 1)]
    tries: u32,
    /// A LoRA of yours: FILE:STRENGTH (repeatable).
    #[arg(long)]
    lora: Vec<String>,
    /// Add the tries to this video asset as new versions instead of making a new one.
    #[arg(long)]
    into: Option<String>,
    /// The new video's name (default: from the description).
    #[arg(long, default_value = "", conflicts_with = "into")]
    name: String,
}

#[derive(Subcommand)]
pub enum SetsCmd {
    /// Every model's sets, their files and recipes (the default).
    List,
    /// A new set: Default with a name (every file "as Default" until you change it).
    New {
        model: String,
        name: String,
    },
    /// Set one file of a set: a path, `default` (as Default), `download` (artlab's) or `auto`
    /// (found by name in your model folders).
    File {
        model: String,
        set: String,
        role: String,
        path: String,
    },
    /// Change how a set draws; values left out stay. `--fast turbo|builtin|lora:FILE:STRENGTH`.
    Recipe {
        model: String,
        set: String,
        #[arg(long)]
        steps: Option<u32>,
        /// Image: steps of edits, inpaints and the 3D picture edits.
        #[arg(long)]
        edit_steps: Option<u32>,
        #[arg(long)]
        guidance: Option<f32>,
        #[arg(long)]
        shift: Option<f32>,
        /// Sigmas high to low, ending at 0, comma-separated (a distillation's own schedule).
        #[arg(long)]
        sigmas: Option<String>,
        #[arg(long)]
        fast: Option<String>,
        #[arg(long)]
        fast_steps: Option<u32>,
        #[arg(long)]
        fast_guidance: Option<f32>,
        #[arg(long)]
        fast_shift: Option<f32>,
        #[arg(long)]
        fast_sigmas: Option<String>,
        /// The set's own LoRA folder (`none`: the model's).
        #[arg(long)]
        lora_dir: Option<PathBuf>,
        /// Prompt helper: enable or disable thinking (`on` or `off`).
        #[arg(long)]
        thinking: Option<String>,
        /// Prompt helper: reasoning effort (`auto`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`).
        #[arg(long)]
        effort: Option<String>,
        /// Prompt helper: thinking token budget (`unlimited`, or a number such as `2048`).
        #[arg(long)]
        thinking_budget: Option<String>,
        /// Prompt helper: context window in tokens (`-c`, default 16384).
        #[arg(long)]
        context: Option<u32>,
        /// Forget the set's own recipe (it runs as Default again).
        #[arg(long)]
        reset: bool,
    },
    /// The set the studio uses from now on.
    Use {
        model: String,
        set: String,
    },
    Rename {
        model: String,
        set: String,
        name: String,
    },
    Delete {
        model: String,
        set: String,
    },
}

#[derive(Subcommand)]
pub enum VideoCmd {
    /// Make a video from words, optionally from a start picture, to an end picture, or both (the same: a loop).
    Generate {
        /// What happens ("a red fox trots through fresh snow at dawn, the camera follows low").
        words: String,
        /// The first frame (a picture file or an Image/3D asset id).
        #[arg(long)]
        start: Option<String>,
        /// The last frame.
        #[arg(long)]
        end: Option<String>,
        /// End where it starts: the start picture is the end picture too.
        #[arg(long = "loop", requires = "start")]
        loop_: bool,
        /// Upscale in the same run: a second pass up to 768p (not with start/end pictures).
        #[arg(long, alias = "sharper")]
        upscale: bool,
        #[command(flatten)]
        o: VideoOpts,
    },
    /// Make a video from references: name them in the words as @1, @2 … in the order given ("@1 walks into @2").
    Refs {
        words: String,
        /// Pictures, clips and sounds (files or asset ids), up to 9 pictures, 3 clips and 3 sounds.
        #[arg(long = "ref", required = true)]
        refs: Vec<String>,
        /// Upscale in the same run: a second pass up to 768p.
        #[arg(long, alias = "sharper")]
        upscale: bool,
        #[command(flatten)]
        o: VideoOpts,
    },
    /// Continue a version: what happens next (the new part starts on its last frame, in the same shot; one version, the whole video longer).
    Extend {
        asset: String,
        words: String,
        /// The version to continue (its number; default: the one in use).
        #[arg(long)]
        version: Option<usize>,
        #[command(flatten)]
        o: VideoOpts,
    },
    /// Change one thing in a version and keep the rest: "replace the fox with a wolf", "make it autumn", "the fox becomes
    /// @1" (clips up to 15 s; a new version, as long as the clip).
    Edit {
        asset: String,
        /// What should change (or the helper's form from `video words --edit`).
        words: String,
        /// A picture of what to put in, named in the words as @1, @2 … (a file or an asset id; repeatable).
        #[arg(long = "ref")]
        refs: Vec<String>,
        #[arg(long)]
        version: Option<usize>,
        /// Make the sound anew instead of keeping the clip's.
        #[arg(long)]
        new_sound: bool,
        /// With --new-sound: ambience and effects.
        #[arg(long, default_value = "", requires = "new_sound")]
        sound: String,
        /// With --new-sound: music under it.
        #[arg(long, default_value = "", requires = "new_sound")]
        music: String,
        /// The short side at most: 480 (quicker) or 768 (slower, for clips that large).
        #[arg(long, default_value_t = 480)]
        short: u32,
        /// Standard steps instead of the set's Fast (in Default: the 8-step Turbo LoRA).
        #[arg(long)]
        full: bool,
        #[arg(long)]
        steps: Option<u32>,
        #[arg(long)]
        seed: Option<u64>,
        /// Tries, each a version (seeds in a row).
        #[arg(long, default_value_t = 1)]
        tries: u32,
    },
    /// A version again at a larger size, keeping its sound: by a factor (the latent upscaler and a few steps; 480p
    /// clips) or, with --to, a 768p clip to 1080p or 1440p (Open-H3-Regenerate-2K; ~25–50 min for 4 s). With --quick
    /// in a minute or a few (RelayVSR): the same take, sharper.
    #[command(alias = "sharpen")]
    Upscale {
        asset: String,
        #[arg(long)]
        version: Option<usize>,
        /// The size to reach, as a factor of the clip's (1.2 to 2).
        #[arg(long, default_value_t = 1.6, conflicts_with = "to")]
        scale: f32,
        /// A 768p version to this short side instead: 1080 or 1440 (needs minimax-h3-regen2k, or relayvsr with --quick).
        #[arg(long, value_parser = clap::builder::TypedValueParser::map(clap::builder::PossibleValuesParser::new(["1080", "1440"]), |s: String| s.parse::<u32>().unwrap_or(1440)))]
        to: Option<u32>,
        /// With --to: draw the details anew (the model card's 3 steps from 0.909) instead of keeping the take.
        #[arg(long, requires = "to")]
        redraw: bool,
        /// RelayVSR instead (needs relayvsr): twice the size, or with --to a 768p version to 1080 or 1440.
        #[arg(long, conflicts_with_all = ["redraw", "full", "scale"])]
        quick: bool,
        /// Full steps instead of the Turbo LoRA's schedule (by a factor only).
        #[arg(long)]
        full: bool,
    },
    /// Finish a version: trim, loop without a seam, fade, change its soundtrack, set its loudness (a new version).
    Finish {
        asset: String,
        #[arg(long)]
        version: Option<usize>,
        /// Keep from START to END seconds.
        #[arg(long, value_delimiter = ',')]
        trim: Option<Vec<f64>>,
        /// Cross-fade the end into the start over this many seconds.
        #[arg(long = "loop")]
        loop_xfade: Option<f64>,
        #[arg(long, default_value_t = 0.0)]
        fade_in: f64,
        #[arg(long, default_value_t = 0.0)]
        fade_out: f64,
        /// No sound.
        #[arg(long, conflicts_with_all = ["music", "under"])]
        mute: bool,
        /// A sound in place of the clip's (a file or a music asset id).
        #[arg(long, conflicts_with = "under")]
        music: Option<String>,
        /// A sound under the clip's: FILE_OR_ASSET[:LEVEL] (level 0..1, default 0.5).
        #[arg(long)]
        under: Option<String>,
        /// Integrated loudness in LUFS, e.g. -14.
        #[arg(long, allow_hyphen_values = true)]
        loudness: Option<f64>,
    },
    /// Save a version: .mp4, .webm, .wav (the sound), .png with --sheet N (every Nth frame), or a folder of frames.
    Save {
        asset: String,
        file: PathBuf,
        #[arg(long)]
        version: Option<usize>,
        #[arg(long)]
        sheet: Option<u32>,
    },
    /// Bring in a video file of yours as a new video (kept as MP4 at 24 fps), to extend, upscale, finish or refer to.
    Import { file: PathBuf },
    /// The prompt helper (docs/prompt-helper.md): the words in MiniMax H3's form (printed). With --start / --end / --loop,
    /// looks at the keyframe picture(s); with --extend, what happens next in that video, from its last frame and what it was
    /// made from; with --edit, the change spelled out, from its frames.
    Words {
        words: String,
        /// Start picture (first frame): a file or a Library asset id.
        #[arg(long, conflicts_with_all = ["extend", "edit"])]
        start: Option<String>,
        /// End picture (last frame): a file or a Library asset id.
        #[arg(long, conflicts_with_all = ["extend", "edit"])]
        end: Option<String>,
        /// End on the start picture (seamless loop).
        #[arg(long = "loop", requires = "start", conflicts_with_all = ["end", "extend", "edit"])]
        loop_: bool,
        /// Only the picture: for a clip without sound.
        #[arg(long, conflicts_with_all = ["extend", "edit"])]
        silent: bool,
        #[arg(long)]
        extend: Option<String>,
        #[arg(long, conflicts_with = "extend")]
        edit: Option<String>,
        /// With --edit: the pictures the words name as @1, @2 …
        #[arg(long = "ref", requires = "edit")]
        refs: Vec<String>,
        /// With --edit: the sound is made anew.
        #[arg(long, requires = "edit")]
        new_sound: bool,
        /// The version of the video to extend or edit (default: the one in use).
        #[arg(long)]
        version: Option<usize>,
        #[arg(long, default_value_t = 5.0)]
        seconds: f32,
        /// The helper's instruction (docs/prompt-helper.md#your-own-instructions): one of yours by name, or `artlab` (default: what Setup
        /// picks).
        #[arg(long)]
        wording: Option<String>,
    },
    /// The prompt helper (docs/prompt-helper.md#describe-a-video): the prompt for a clip like this one, from its picture and what is said
    /// in it (printed).
    Describe {
        /// A video of the Library, or a video file.
        video: String,
        /// The version to describe (default: the one in use).
        #[arg(long)]
        version: Option<usize>,
        /// Only the picture: for a new clip without sound.
        #[arg(long)]
        silent: bool,
        /// The helper's instruction (docs/prompt-helper.md#your-own-instructions): one of yours by name, or `artlab` (default: what Setup
        /// picks).
        #[arg(long)]
        wording: Option<String>,
    },
    /// Give a video the name it is shown by.
    Rename { asset: String, name: String },
}

#[derive(Subcommand)]
#[command(after_help = "Music by ACE Music (https://acemusic.ai).")]
pub enum MusicCmd {
    /// The ACE-Step Captioner (docs/prompt-helper.md#describe-a-song): the description for a piece like this one (printed).
    Describe {
        /// Music of the Library, or a sound file (or a video with sound).
        song: String,
        /// The version to describe (default: the one in use).
        #[arg(long)]
        version: Option<usize>,
    },
    /// Make music from a description, instrumental or sung: each try a version of one music asset.
    Generate {
        /// The music: genre, mood, instruments, tempo, voice ("a calm harp theme for a forest village").
        words: String,
        /// Lyrics, with section labels like [Verse] and [Chorus] on their own lines (none: instrumental).
        #[arg(long, default_value = "")]
        lyrics: String,
        /// Read the lyrics from this file instead.
        #[arg(long, conflicts_with = "lyrics")]
        lyrics_file: Option<PathBuf>,
        /// The length asked for, 5 to 600 seconds (the music may end a little earlier).
        #[arg(long, default_value_t = 30.0)]
        seconds: f32,
        /// The lyrics' language: a code such as en, de, ja, or auto.
        #[arg(long, default_value = "auto")]
        language: String,
        /// Tries, each a version (seeds in a row).
        #[arg(long, default_value_t = 1)]
        tries: u32,
        #[arg(long)]
        seed: Option<u64>,
        /// Flow solver steps (default: the set's, the model's 15 in Default).
        #[arg(long)]
        steps: Option<u32>,
        /// The ACE Music set to make it with (`artlab sets`; default: the one in use).
        #[arg(long)]
        set: Option<String>,
        #[arg(long, value_enum, default_value = "ab3")]
        sampler: SamplerArg,
        /// How often the planner's core runs over each token, 1 (quicker) to 3 (default 2).
        #[arg(long, default_value_t = 2)]
        depth: u32,
        /// Write an ABC score before the music.
        #[arg(long)]
        score: bool,
        /// Add the tries to this music asset as new versions (changed words or lyrics, same song) instead of making a new one.
        #[arg(long)]
        into: Option<String>,
        /// The new song's name (default: from the description); with --into the song keeps its own.
        #[arg(long, default_value = "", conflicts_with = "into")]
        name: String,
        /// Make it for this record (docs/music-studio.md#records): the words are the song's own, and the record's artist style is added.
        #[arg(long)]
        record: Option<String>,
        /// With --record: the prompt helper joins the style and the words into one description.
        #[arg(long, requires = "record")]
        blend: bool,
    },
    /// Give a song the name it is shown by (the description stays).
    Rename { asset: String, name: String },
    /// Separate a song or audio file into six stems with BS-RoFormer-SW (vocals, drums, bass, guitar, piano, other,
    /// and optional instrumental). Stems are saved as part of the song version (external files are imported as a song).
    Separate {
        /// Music asset in the Library, or an audio/video file on disk.
        song: String,
        /// The version to separate when `song` is in the Library (default: the one in use).
        #[arg(long)]
        version: Option<usize>,
        /// Stems to keep: vocals, drums, bass, guitar, piano, other, instrumental (default: all six stems).
        #[arg(long, value_delimiter = ',')]
        stems: Option<Vec<String>>,
        /// Also create an Instrumental stem (sum of drums, bass, guitar, piano and other).
        #[arg(long)]
        instrumental: bool,
        /// Overlapping inference windows: 4 (best, default), 2 (fast) or 1 (draft).
        #[arg(long, default_value_t = artlab_pipeline::SEPARATE_OVERLAP)]
        overlap: u32,
        /// Optional folder to also copy the separated stem WAV files into.
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    /// Bring an audio file (WAV, FLAC, MP3, OGG, Opus, M4A, AAC, AIFF) into the Music studio.
    Import { file: PathBuf },
    /// Finish a version: trim, make it loop without a seam, fade, set its loudness (a new version).
    Finish {
        asset: String,
        /// The version to finish (its number, as in v3; default: the one in use).
        #[arg(long)]
        version: Option<usize>,
        /// Keep from START to END seconds.
        #[arg(long, value_delimiter = ',')]
        trim: Option<Vec<f64>>,
        /// Cross-fade the end into the start over this many seconds, so it loops without a seam.
        #[arg(long = "loop")]
        loop_xfade: Option<f64>,
        #[arg(long, default_value_t = 0.0)]
        fade_in: f64,
        #[arg(long, default_value_t = 0.0)]
        fade_out: f64,
        /// Integrated loudness in LUFS, e.g. -14 (peaks stay under -1 dBFS).
        #[arg(long, allow_hyphen_values = true)]
        loudness: Option<f64>,
    },
    /// The prompt helper (docs/prompt-helper.md): turn an idea into a full description for ACE Music (printed).
    Words {
        /// The idea ("dark cyberpunk club track").
        words: String,
        /// A song with vocals (default: instrumental).
        #[arg(long)]
        vocals: bool,
        #[arg(long, default_value_t = 30.0)]
        seconds: f32,
        /// The song is on this record (docs/music-studio.md#records): write only what is its own beside the artist style.
        #[arg(long, conflicts_with = "artist")]
        record: Option<String>,
        /// Write an artist style, for all songs of a record.
        #[arg(long)]
        artist: bool,
        /// The helper's instruction (docs/prompt-helper.md#your-own-instructions): one of yours by name, or `artlab` (default: what Setup
        /// picks).
        #[arg(long)]
        wording: Option<String>,
    },
    /// The prompt helper (docs/prompt-helper.md): write lyrics with section labels for a song (printed).
    Lyrics {
        /// The song's description.
        words: String,
        /// A theme, or lines of your own to keep.
        #[arg(long, default_value = "")]
        theme: String,
        /// The song's length; the lyrics are sized to it.
        #[arg(long, default_value_t = 60.0)]
        seconds: f32,
        /// A language code such as en, de, ja, or auto (the language of your words).
        #[arg(long, default_value = "auto")]
        language: String,
        /// Shorten the lyrics in --theme or --lyrics-file instead (the song ended before they did).
        #[arg(long, conflicts_with = "extend")]
        shorten: bool,
        /// Extend the lyrics in --theme or --lyrics-file instead (the song ran on after them).
        #[arg(long)]
        extend: bool,
        /// Read the theme or the lyrics from this file.
        #[arg(long, conflicts_with = "theme")]
        lyrics_file: Option<PathBuf>,
        /// The helper's instruction (docs/prompt-helper.md#your-own-instructions): one of yours by name, or `artlab` (default: what Setup
        /// picks).
        #[arg(long)]
        wording: Option<String>,
    },
    /// Save a copy of a version as a WAV file.
    Save {
        asset: String,
        file: PathBuf,
        #[arg(long)]
        version: Option<usize>,
        /// 16 or 24.
        #[arg(long, default_value_t = 16)]
        bits: u16,
    },
    /// Reusable voices for singing voice conversion (docs/music-studio.md#voice-designer): design with Qwen3-TTS 1.7B
    /// VoiceDesign or import existing audio samples (+ optional transcript).
    Voice {
        #[command(subcommand)]
        cmd: crate::voice_cli::VoiceCmd,
    },
    /// Convert a separated song's vocals (or an isolated vocal file) to another voice with SoulX-Singer SVC
    /// (docs/music-studio.md#voice-conversion).
    Convert {
        /// A separated song in the Library, or an isolated vocals audio file on disk.
        song: String,
        /// Target voice: a saved voice id/name (`artlab music voice list`) or an audio sample file on disk.
        #[arg(long)]
        voice: String,
        /// Song version whose separated stems to use (default: the one in use).
        #[arg(long)]
        version: Option<usize>,
        /// Save converted vocals only instead of mixing back with accompaniment stems.
        #[arg(long)]
        vocals_only: bool,
        /// Pitch shift in semitones (−24 to +24; use −12, 0, or +12 to stay in key with accompaniment).
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        pitch_shift: i32,
        /// Automatically match target voice's median pitch when pitch_shift is 0.
        #[arg(long)]
        auto_pitch_shift: bool,
        /// Extra vocal mix level adjustment in dB (−12 to +12).
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        vocal_gain: f32,
        /// Do not auto-match converted vocals loudness to the original vocals stem.
        #[arg(long)]
        no_match_level: bool,
        /// Flow-matching denoising steps (default 32).
        #[arg(long, default_value_t = artlab_pipeline::SVC_STEPS)]
        steps: u32,
        /// Classifier-free guidance scale (default 3.0; 0 disables guidance).
        #[arg(long, default_value_t = artlab_pipeline::SVC_GUIDANCE)]
        guidance: f32,
        #[arg(long)]
        seed: Option<u64>,
        /// Optional transcript/notes when passing an external audio sample as --voice.
        #[arg(long, default_value = "")]
        voice_text: String,
    },
}

#[derive(Clone, Copy, ValueEnum)]
pub enum SamplerArg {
    Ab3,
    Euler,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum ImageToolArg {
    Generate,
    Edit,
    Inpaint,
    Compose,
    Extend,
    Upscale,
    Cutout,
    Redraw,
    /// The prompt helper (Gemma 4 12B Heretic): rewrite the words for Qwen-Image 2.1 (with --pictures: an edit of
    /// those pictures).
    Words,
    /// The prompt helper: describe the picture --source in words to draw from.
    Describe,
    /// Persons, animals and objects of --source as transparent pictures of their own (docs/image-studio.md#extract).
    Extract,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum TransparentArg {
    Cutout,
    Qwen,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum SketchFollowArg {
    Close,
    Balanced,
    Loose,
}

impl From<SketchFollowArg> for artlab_pipeline::SketchFollow {
    fn from(f: SketchFollowArg) -> Self {
        match f {
            SketchFollowArg::Close => Self::Close,
            SketchFollowArg::Balanced => Self::Balanced,
            SketchFollowArg::Loose => Self::Loose,
        }
    }
}

#[derive(ValueEnum, Clone, Copy, Debug)]
pub enum StyleFollowArg {
    Subtle,
    Balanced,
    Strong,
}

impl From<StyleFollowArg> for artlab_pipeline::StyleFollow {
    fn from(f: StyleFollowArg) -> Self {
        match f {
            StyleFollowArg::Subtle => Self::Subtle,
            StyleFollowArg::Balanced => Self::Balanced,
            StyleFollowArg::Strong => Self::Strong,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum KindArg {
    Prop,
    Character,
}

/// Game-ready overrides; anything left out comes from the saved defaults for the asset's kind.
#[derive(clap::Args, Default)]
pub struct GameArgs {
    /// Game-ready: prop (with LODs) or character (default: what the asset was made as).
    #[arg(long, value_enum)]
    kind: Option<KindArg>,
    /// Game-ready: triangle budget of LOD0.
    #[arg(long)]
    triangles: Option<u32>,
    /// Game-ready: texture size (512, 1024, 2048, 4096).
    #[arg(long)]
    texture: Option<u32>,
    /// Game-ready: height in metres.
    #[arg(long)]
    height: Option<f32>,
    /// Game-ready: colour map only, no normal or metallic-roughness map.
    #[arg(long)]
    no_surface_maps: bool,
    /// Game-ready: no LOD1/LOD2 for props.
    #[arg(long)]
    no_lods: bool,
    /// Game-ready: keep the generated paint (no Pixel Match from the source picture).
    #[arg(long)]
    no_pixel_match: bool,
    /// Game-ready: what lays out the mesh, AutoRemesher's quads (default) or LATO.2's triangles. LATO.2 can't go
    /// past a ceiling each model sets (printed before the run); the budget is capped there.
    #[arg(long, value_enum)]
    remesher: Option<RemesherArg>,
}

#[derive(clap::ValueEnum, Clone, Copy)]
pub enum RemesherArg {
    Autoremesher,
    Lato2,
}

impl GameArgs {
    fn options(&self, s: &Settings, want: Want) -> Option<GameReadyOptions> {
        let given = self.kind.is_some()
            || self.triangles.is_some()
            || self.texture.is_some()
            || self.height.is_some()
            || self.no_surface_maps
            || self.no_lods
            || self.no_pixel_match
            || self.remesher.is_some();
        if !given {
            return None;
        }
        let mut o = match self.kind {
            Some(KindArg::Prop) => s.game_ready.options(Kind::Prop),
            Some(KindArg::Character) => s.game_ready.options(Kind::Character),
            None if want == Want::Props => artlab_pipeline::sheet_options(s),
            None => s.game_ready.options(Kind::of(want)),
        };
        o.triangles = self.triangles.unwrap_or(o.triangles);
        o.texture = self.texture.unwrap_or(o.texture);
        o.height_m = self.height.unwrap_or(o.height_m);
        o.surface_maps &= !self.no_surface_maps;
        o.lods &= !self.no_lods;
        o.pixel_match &= !self.no_pixel_match;
        if let Some(m) = self.remesher {
            o.remesher = match m {
                RemesherArg::Autoremesher => Remesher::AutoRemesher,
                RemesherArg::Lato2 => Remesher::Lato2,
            };
        }
        Some(o.sane())
    }
}

#[derive(clap::Subcommand, Clone, Copy, PartialEq)]
pub enum EncryptCmd {
    /// Set a password: hidden assets are encrypted from now on. Prints the recovery key, once.
    On,
    /// Take every hidden asset out of the encrypted folder again; they stay hidden.
    Off,
    /// Change the password.
    Password,
    /// Forgotten: a new password with the recovery key.
    Recover,
}

/// A password, not shown while it is typed; from a pipe, its next line.
fn secret(what: &str) -> Result<String> {
    if std::io::stdin().is_terminal() {
        let pw = rpassword::prompt_password(format!("{what}: "))?;
        ensure!(!pw.is_empty(), "{what}: password cannot be empty");
        return Ok(pw);
    }
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    let line = line.trim_end_matches(['\n', '\r']).to_string();
    ensure!(!line.is_empty(), "{what}: nothing came on standard input");
    Ok(line)
}

fn new_secret() -> Result<String> {
    let new = secret("New password")?;
    if std::io::stdin().is_terminal() {
        ensure!(secret("New password again")? == new, "The two aren't the same.");
    }
    Ok(new)
}

fn encrypt(runner: &Runner, cmd: Option<EncryptCmd>) -> Result<()> {
    let exists = runner.vault().exists;
    if let Some(c) = cmd.filter(|c| *c != EncryptCmd::On) {
        ensure!(exists, "Hidden assets aren't encrypted; `artlab encrypt on` sets a password.");
        match c {
            EncryptCmd::Off => {
                runner.vault_off(&secret("Password")?)?;
                println!("Hidden assets aren't encrypted any more. They are still hidden.");
            }
            EncryptCmd::Password => {
                runner.vault_password(&secret("Password")?, &new_secret()?)?;
                println!("The password is changed. The recovery key stays the same.");
            }
            _ => {
                runner.vault_recover(&secret("Recovery key")?, &new_secret()?)?;
                println!("The password is changed.");
            }
        }
        return Ok(());
    }
    if cmd.is_none() {
        println!("Hidden assets {}.", if exists { "are encrypted" } else { "aren't encrypted; `artlab encrypt on` sets a password" });
        return Ok(());
    }
    ensure!(!exists, "Hidden assets are encrypted already; `artlab encrypt password` changes the password.");
    let key = runner.vault_create(&new_secret()?)?;
    println!("Recovery key: {key}");
    eprintln!("It opens hidden assets if you forget the password. artlab doesn't keep it: write it down now.");
    eprintln!("If you lose both the password and the key, the assets are lost.");
    Ok(())
}

fn set_hidden(runner: &Runner, assets: &[String], hidden: bool) -> Result<()> {
    let lib = runner.library();
    // All or none: a mistyped id is named before anything changes.
    for id in assets {
        lib.load(id)?;
    }
    for id in assets {
        for id in lib.set_hidden_with_songs(id, hidden)? {
            println!("{} {id}", if hidden { "hidden" } else { "no longer hidden:" });
        }
    }
    Ok(())
}

/// Before a LATO.2 Game-ready run: how big a mesh LATO.2 can make of the asset's model (docs/game-ready.md#triangles-with-lato2).
fn lato_reach_note(runner: &artlab_pipeline::Runner, asset: &str, budget: u32) {
    let lib = runner.library();
    let Some(model) = lib.load(asset).ok().and_then(|a| a.current(Step::Model).map(|r| lib.abs(&a, r))) else { return };
    match artlab_pipeline::lato_reach(&model) {
        Ok(r) => {
            let how = if r.measured { "measured" } else { "estimated; a run that hits it measures it" };
            println!("LATO.2 reaches about {} triangles on this model ({how}).", r.triangles());
            if budget > r.triangles() + r.triangles() / 20 {
                println!("  The budget ({budget}) is above that: expect about {} triangles.", r.triangles());
            }
        }
        Err(e) => println!("LATO.2's reach on this model is unknown: {e:#}"),
    }
}

fn parse_own(v: &str) -> Result<(artlab_pipeline::ViewSlot, PathBuf), String> {
    let (slot, path) = v.split_once('=').ok_or("expected VIEW=PICTURE, e.g. left=photo.png")?;
    let slot = match slot {
        "back" => artlab_pipeline::ViewSlot::Back,
        "left" => artlab_pipeline::ViewSlot::Left,
        "right" => artlab_pipeline::ViewSlot::Right,
        _ => return Err(format!("{slot}: back, left or right")),
    };
    let abs = std::path::absolute(path).map_err(|e| format!("{path}: {e}"))?;
    Ok((slot, abs))
}

fn parse_upscale(v: &str) -> Result<u32, String> {
    match v.parse::<u32>() {
        Ok(2) => Ok(2),
        Ok(4) => Ok(4),
        _ => Err(format!("{v}: expected 2 or 4")),
    }
}

fn parse_res(v: &str) -> Result<u32, String> {
    artlab_core::settings::ModelRes::check(v.parse().map_err(|_| format!("not a number: {v}"))?)
}

fn runner(settings: Option<PathBuf>) -> Result<(Runner, mpsc::Receiver<Event>)> {
    let (tx, rx) = mpsc::channel();
    let path = settings.unwrap_or_else(Settings::default_path);
    let runner = Runner::new(path, move |e| {
        tx.send(e).ok();
    })?;
    Ok((runner, rx))
}

/// What is found in a picture (Image › Extract); the words nothing was found for are told.
fn find_things(runner: &Runner, rx: &mpsc::Receiver<Event>, job: artlab_pipeline::FindJob) -> Result<Vec<artlab_pipeline::Thing>> {
    let id = runner.find(job);
    let mut found = None;
    for e in rx.iter().filter(|e| e.task == id) {
        match e.kind {
            EventKind::Progress(p) => eprintln!("  {}", p.phase),
            EventKind::Found(f) => found = Some(f),
            EventKind::Failed(m) => anyhow::bail!("{m}"),
            EventKind::Cancelled => anyhow::bail!("cancelled"),
            EventKind::Finished => break,
            _ => {}
        }
    }
    let f = found.context("no answer")?;
    for m in &f.missing {
        eprintln!("  no {m} found");
    }
    eprintln!("  {:.1} s", f.seconds);
    Ok(f.things)
}

/// Print progress for `task` until it ends. Returns whether it succeeded.
pub(crate) fn follow(rx: &mpsc::Receiver<Event>, task: TaskId) -> bool {
    follow_made(rx, task).0
}

/// [`follow`], and the assets that got something new.
fn follow_made(rx: &mpsc::Receiver<Event>, task: TaskId) -> (bool, Vec<String>) {
    let mut made: Vec<String> = Vec::new();
    let ok = follow_with(rx, task, &mut |a| {
        if !made.iter().any(|m| m == a) {
            made.push(a.to_string());
        }
    });
    (ok, made)
}

fn follow_with(rx: &mpsc::Receiver<Event>, task: TaskId, made: &mut dyn FnMut(&str)) -> bool {
    let tty = std::io::stderr().is_terminal();
    let mut last_phase = String::new();
    for e in rx.iter() {
        if e.task != task {
            continue;
        }
        match &e.kind {
            EventKind::Started => eprintln!("▶ {}", e.label),
            EventKind::Progress(p) => {
                let pct = p.fraction.map(|f| format!("{:3.0}%", f * 100.0)).unwrap_or_default();
                let eta = p.eta_secs.map(|s| format!("  ~{s:.0}s left")).unwrap_or_default();
                if tty {
                    eprint!("\r\x1b[K  {pct} {}{eta}", p.phase);
                    std::io::stderr().flush().ok();
                } else if p.phase != last_phase {
                    eprintln!("  {pct} {}", p.phase);
                }
                last_phase = p.phase.clone();
            }
            EventKind::StepDone(s) => {
                if tty {
                    eprint!("\r\x1b[K");
                }
                eprintln!("✔ {}", s.label());
                if let Some(a) = &e.asset {
                    made(a);
                }
            }
            EventKind::Finished => {
                if tty {
                    eprint!("\r\x1b[K");
                }
                eprintln!("✔ {}", e.label);
                return true;
            }
            EventKind::Failed(msg) => {
                eprintln!("\n✘ {}: {msg}", e.label);
                return false;
            }
            EventKind::Cancelled => {
                eprintln!("\n✘ {}: cancelled", e.label);
                return false;
            }
            EventKind::MoveMade(id) => eprintln!("✔ new move {id}"),
            EventKind::Queued
            | EventKind::Preview { .. }
            | EventKind::Words(_)
            | EventKind::Found(_)
            | EventKind::VoiceMade(_)
            | EventKind::StyleMade(_) => {}
        }
    }
    false
}

/// Follow every task in `tasks` in order; if one fails, cancel all remaining queued tasks before returning an error.
pub(crate) fn follow_all(runner: &Runner, rx: &mpsc::Receiver<Event>, tasks: &[TaskId], msg: &str) -> Result<()> {
    for (i, &task) in tasks.iter().enumerate() {
        if !follow(rx, task) {
            for &rest in &tasks[i + 1..] {
                runner.cancel(rest);
            }
            bail!("{msg}");
        }
    }
    Ok(())
}

fn confirm(question: &str) -> bool {
    if !std::io::stdin().is_terminal() {
        eprintln!("Refusing without --yes: there is nobody to ask.");
        return false;
    }
    eprint!("{question} [y/N] ");
    std::io::stderr().flush().ok();
    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer).ok();
    matches!(answer.trim().to_lowercase().as_str(), "y" | "yes")
}

pub fn run(cmd: Command, settings: Option<PathBuf>, hidden: bool) -> Result<()> {
    let (runner, rx) = runner(settings)?;
    let locked = runner.vault().exists;
    let setup = matches!(cmd, Command::Encrypt { .. } | Command::Settings { .. } | Command::Status | Command::Install { .. });
    if locked && !setup && (hidden || matches!(cmd, Command::Hide { .. } | Command::Unhide { .. })) {
        runner.vault_open(&secret("Password of hidden assets")?)?;
    }
    runner.hide_new(hidden);
    let done = run_command(cmd, hidden, &runner, &rx);
    // Everything where it belongs, and locked again.
    runner.vault_finish();
    for (note, _) in runner.vault_notes() {
        eprintln!("{note}");
    }
    let unknown = done.as_ref().is_err_and(|e| format!("{e:#}").contains("asset.json"));
    if locked && !hidden && unknown {
        return done.context("no such asset (hidden ones are encrypted: use --hidden)");
    }
    done
}

fn run_command(cmd: Command, hidden: bool, runner: &Runner, rx: &mpsc::Receiver<Event>) -> Result<()> {
    match cmd {
        Command::Status => {
            for c in runner.status() {
                let mark = if c.ready {
                    "✔"
                } else if c.optional {
                    "○"
                } else {
                    "✘"
                };
                let size = if c.bytes > 0 { format!(", {}", human_bytes(c.bytes)) } else { String::new() };
                let opt = if c.optional { " (optional)" } else { "" };
                println!("{mark} {:<16} {}{size}{opt}", c.id, c.label);
                println!("    from: {}", c.route);
                println!("    licence: {}", c.licence);
                for m in c.missing.iter().take(4) {
                    println!("    missing: {m}");
                }
            }
        }
        Command::Install { component, yes } => {
            let Some(c) = runner.status().into_iter().find(|c| c.id == component) else {
                bail!("unknown component {component}; see `artlab status`");
            };
            if c.ready {
                println!("{} is already installed.", c.label);
                return Ok(());
            }
            if c.kind == artlab_pipeline::ComponentKind::Engine {
                bail!("{} comes with artlab, but isn't in this copy: {}. {}", c.label, c.missing.join(", "), artlab_pipeline::ENGINES_GONE);
            }
            println!("About to install: {}", c.label);
            println!("  from:    {}", c.route);
            if c.bytes > 0 {
                println!("  size:    {}", human_bytes(c.bytes));
            }
            println!("  licence: {}", c.licence);
            if !yes && !confirm("Continue?") {
                println!("Nothing installed.");
                return Ok(());
            }
            let id = runner.install(&component);
            ensure!(follow(rx, id), "install failed");
        }
        Command::Create {
            description,
            want,
            picture,
            stop_after,
            seed,
            raw_prompt,
            front_back,
            res,
            picture_model,
            style,
            style_follow,
        } => {
            let have = if picture.is_some() { Have::Picture } else { Have::Idea };
            let picture_tweaks = match style.as_deref() {
                Some(q) => {
                    let lib = runner.library();
                    let (s, paths) = artlab_core::styles::resolve(&lib, q, hidden)?;
                    Some(artlab_pipeline::PictureTweaks {
                        style_id: Some(s.id),
                        style_name: s.name,
                        style_description: s.description,
                        style_negative: s.negative,
                        style_refs: paths,
                        style_follow: style_follow.into(),
                        ..Default::default()
                    })
                }
                None => None,
            };
            let (asset, task) = runner.create(
                have,
                want.into(),
                description.as_deref().unwrap_or(""),
                (!raw_prompt).then_some(want.into()),
                picture.as_deref(),
                stop_after.map(Into::into),
                seed,
                front_back,
                RunOptions { res, picture_model: picture_model.map(Into::into), picture: picture_tweaks, ..Default::default() },
            )?;
            println!("asset {}", asset.id);
            println!("folder {}", runner.library().dir(&asset.id).display());
            if let Some(task) = task {
                let ok = follow(rx, task);
                print_files(runner, &asset.id)?;
                ensure!(ok, "create failed");
            }
        }
        Command::Turn { asset, prop, degrees } => {
            let lib = runner.library();
            let a = lib.load(&asset)?;
            let split = a.current(Step::Split).map(|rel| lib.abs(&a, rel)).context("this asset has no split props")?;
            let report = artlab_pipeline::SplitReport::beside(&split).context("the split's props.json is missing")?;
            if !report.props.iter().any(|p| p.name == prop) {
                bail!(
                    "no prop called {prop}; the props are: {}",
                    report.props.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(", ")
                );
            }
            let mut steps = vec![Step::Split];
            let mut opts = RunOptions { turn: Some((prop, degrees)), ..Default::default() };
            if let Some(gr) = a.current(Step::GameReady).map(|rel| lib.abs(&a, rel)) {
                opts.game = artlab_pipeline::SheetReadyReport::beside(&gr).map(|s| s.options);
                steps.push(Step::GameReady);
            }
            let task = runner.run(&asset, steps, opts)?;
            let ok = follow(rx, task);
            print_files(runner, &asset)?;
            ensure!(ok, "turn failed");
        }
        Command::Fix { asset, spots, keep, out } => {
            let lib = runner.library();
            let a = lib.load(&asset)?;
            let text = std::fs::read_to_string(&spots).with_context(|| format!("reading {}", spots.display()))?;
            let spots: Vec<artlab_geo::spot_fix::Spot> = serde_json::from_str(&text).context("the spots file")?;
            let started = std::time::Instant::now();
            let preview = artlab_pipeline::fix_preview(&lib, &a, None, &spots)?;
            println!("{}", serde_json::to_string_pretty(&preview.report)?);
            eprintln!("patched in {:.1} s", started.elapsed().as_secs_f64());
            if let Some(o) = &out {
                std::fs::copy(&preview.file, o)?;
                println!("copied to {}", o.display());
            }
            if keep {
                let rel = artlab_pipeline::fix_keep(&lib, &asset, &preview.file, &spots, &[preview.report])?;
                println!("kept as {}", lib.abs(&a, &rel).display());
            } else {
                artlab_pipeline::fix_discard(&lib, &a, &preview.file);
                println!("preview only (use --keep to keep it)");
            }
        }
        Command::Skin { asset, instruction, name, seed, draw_only, picture } => {
            use artlab_pipeline::{SkinJob, SkinStage};
            let seed = seed.unwrap_or_else(|| {
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() % 1_000_000).unwrap_or(1)
            });
            let stage = match (draw_only, picture) {
                (true, _) => SkinStage::Draw,
                (false, Some(p)) => SkinStage::Build { picture: std::path::absolute(p)? },
                (false, None) => SkinStage::DrawAndBuild,
            };
            let draw = matches!(stage, SkinStage::Draw);
            let task = runner.skin(&asset, SkinJob { instruction, name, seed, stage })?;
            ensure!(follow(rx, task), "skin failed");
            let lib = runner.library();
            let a = lib.load(&asset)?;
            if draw {
                println!("drawn: {}", artlab_pipeline::draft_path(&lib, &a, seed).display());
            } else if let Some(gr) = a.current(Step::GameReady).map(|r| lib.abs(&a, r)) {
                for s in artlab_pipeline::skins_of(&gr) {
                    println!("{:<24} {}", s.record.name, s.glb().display());
                }
            }
        }
        Command::Straighten { asset, x, z, guess } => {
            let lib = runner.library();
            let a = lib.load(&asset)?;
            let model = a.current(Step::Model).map(|rel| lib.abs(&a, rel)).context("this asset has no 3D model")?;
            let (x, z) = match (x, z) {
                (None, None) => {
                    let (gx, gz) = artlab_pipeline::straighten_guess(&model)?;
                    println!("guessed tilt: x {gx:.1}°, z {gz:.1}°");
                    (gx, gz)
                }
                (x, z) => (x.unwrap_or(0.0), z.unwrap_or(0.0)),
            };
            if !guess {
                let rel = artlab_pipeline::straighten(&lib, &asset, x, z)?;
                println!("straightened (x {x:.1}°, z {z:.1}°): {}", lib.abs(&a, &rel).display());
            }
        }
        Command::Mirror { asset, side } => {
            let lib = runner.library();
            let a = lib.load(&asset)?;
            let back = a.current(Step::Back).map(|rel| lib.abs(&a, rel)).context("this asset has no back picture")?;
            artlab_pipeline::mirror_side(&back, side.into())?;
            println!("mirrored {}", artlab_pipeline::side_view(&back, side.into()).display());
        }
        Command::Labels { asset, set, reset } => {
            let lib = runner.library();
            let a = lib.load(&asset)?;
            let rig = a.current(Step::Rig).map(|rel| lib.abs(&a, rel)).context("this asset has no rig")?;
            if reset {
                artlab_pipeline::RigReport::set_labels(&rig, None)?;
            } else if !set.is_empty() {
                let pairs: Vec<(String, String)> = set
                    .iter()
                    .map(|s| {
                        s.split_once('=')
                            .map(|(j, l)| (j.trim().to_string(), l.trim().to_string()))
                            .with_context(|| format!("{s}: write JOINT=LABEL"))
                    })
                    .collect::<Result<_>>()?;
                let names = artlab_pipeline::rig_labels(&rig, &a)?.names;
                for (j, _) in &pairs {
                    anyhow::ensure!(names.contains(j), "{j}: no such joint (the rig has {})", names.join(", "));
                }
                artlab_pipeline::RigReport::set_labels(&rig, Some(&pairs))?;
            }
            let l = artlab_pipeline::rig_labels(&rig, &a)?;
            println!("body type: {}", l.body.label());
            for (j, n) in l.names.iter().enumerate() {
                let mark = if l.own(j) { format!("  (yours; {}: {})", l.body.label(), l.suggested[j]) } else { String::new() };
                println!("  {n:<24} {}{mark}", l.labels[j]);
            }
            match &l.face {
                Some(f) if f.body_axis => {
                    println!("faces along the body: {} (head end) to {} (tail tip)", l.names[f.joints.0], l.names[f.joints.1])
                }
                Some(f) => println!("faces by {} (right) and {} (left), {}", l.names[f.joints.0], l.names[f.joints.1], f.source),
                None => println!("no facing pair: name a Left / Right pair, or a Head and a Tail"),
            }
        }
        Command::UseSide { asset, side, try_no } => {
            let lib = runner.library();
            let a = lib.load(&asset)?;
            let back = a.current(Step::Back).map(|rel| lib.abs(&a, rel)).context("this asset has no back picture")?;
            artlab_pipeline::use_side_try(&back, side.into(), try_no)?;
            println!("using try {try_no}: {}", artlab_pipeline::side_view(&back, side.into()).display());
        }
        Command::DeleteMove { id, yes } => {
            let lib = runner.library();
            // A move whose making failed isn't listed, but can go too.
            let label = artlab_core::moves::own_moves(lib.root()).into_iter().find(|m| m.id == id).map_or(id.clone(), |m| m.label);
            ensure!(
                artlab_core::moves::OwnMove::dir(lib.root(), &id).join("move.json").is_file(),
                "{id} is not one of your own moves (see `artlab moves`)"
            );
            if !yes && !confirm(&format!("Move the move \"{label}\" ({id}) to the trash?")) {
                return Ok(());
            }
            lib.delete_move(&id)?;
            println!("moved the move \"{label}\" to the trash");
        }
        Command::Delete { asset, step, version, yes } => {
            let lib = runner.library();
            let mut a = lib.load(&asset)?;
            let what = match step {
                None => format!("the whole asset {} ({})", a.name, a.id),
                Some(st) => {
                    let st: Step = st.into();
                    let rec = a.step(st).with_context(|| format!("{} has no versions", st.label()))?;
                    let idx = match version {
                        Some(n) => (0..rec.versions.len()).find(|&i| rec.number(i) == n).with_context(|| format!("no version {n}"))?,
                        None => rec.current.context("no version in use")?,
                    };
                    let users: Vec<String> = lib
                        .used_by(&a, st, idx)
                        .into_iter()
                        .map(|(s, i)| format!("{} v{}", s.label(), a.step(s).map_or(i + 1, |r| r.number(i))))
                        .collect();
                    let mut w = format!("{} v{}", st.label(), rec.number(idx));
                    if !users.is_empty() {
                        w += &format!(" (used by {})", users.join(", "));
                    }
                    w
                }
            };
            if !yes && !confirm(&format!("Move {what} to the trash?")) {
                return Ok(());
            }
            match step {
                None => lib.delete_asset(&asset)?,
                Some(st) => {
                    let st: Step = st.into();
                    let rec = a.step(st).context("no versions")?;
                    let idx = match version {
                        Some(n) => (0..rec.versions.len()).find(|&i| rec.number(i) == n).context("no such version")?,
                        None => rec.current.context("no version in use")?,
                    };
                    lib.delete_version(&mut a, st, idx)?;
                }
            }
            println!("moved {what} to the trash");
        }
        Command::Run {
            asset,
            steps,
            faces,
            seed,
            game,
            moves,
            side,
            front,
            res,
            names,
            hero,
            refine,
            retexture,
            picture_model,
            upscale,
            atlas,
            shape_steps,
            texture_steps,
            cleanup,
            refine_engine,
            engine,
            detail,
            paint,
            any_shape,
            from,
            whole,
            body,
            side_tries,
            all_tries,
            side_wording,
            back_match,
            own,
        } => {
            let steps: Vec<Step> = steps.into_iter().map(Into::into).collect();
            let want = runner.library().load(&asset)?.want;
            let game = game.options(&runner.settings(), want);
            if steps.contains(&Step::GameReady)
                && want != Want::Props
                && let Some(g) = game.as_ref().filter(|g| g.remesher == Remesher::Lato2)
            {
                lato_reach_note(runner, &asset, g.triangles);
            }
            let views = (side_tries.is_some() || all_tries || side_wording.is_some() || back_match.is_some()).then(|| {
                let d = artlab_pipeline::ViewTweaks::default();
                artlab_pipeline::ViewTweaks {
                    tries: side_tries.unwrap_or(d.tries),
                    keep_facing: !all_tries,
                    side_wording,
                    back_match: back_match.unwrap_or(d.back_match),
                }
            });
            let effective_engine = engine.map(Into::into).unwrap_or(runner.settings().model.engine);
            let task = runner.run(
                &asset,
                steps,
                RunOptions {
                    finish_faces: faces,
                    seed,
                    game,
                    moves,
                    side: side.map(Into::into),
                    front: front.map(Into::into),
                    // Texture reads `res` as pixels per view; 0 asks for its default.
                    res: if retexture.is_some() { retexture.filter(|px| *px > 0) } else { refine.or(res) },
                    names,
                    hero,
                    refine: refine.is_some(),
                    refine_faces: faces.filter(|_| refine.is_some() || effective_engine == artlab_core::settings::ModelEngine::D3v3),
                    refine_engine: refine_engine.map(Into::into),
                    model_engine: engine.map(Into::into),
                    d3v3_detail: detail.map(Into::into),
                    d3v3_paint: paint.map(Into::into),
                    texture: retexture.is_some(),
                    picture_model: picture_model.map(Into::into),
                    upscale,
                    atlas,
                    shape_steps,
                    texture_steps,
                    cleanup: cleanup.map(Into::into),
                    any_shape,
                    rig_from: from.map(Into::into).unwrap_or_default(),
                    whole_picture: whole,
                    body,
                    views,
                    own_view: own,
                    ..Default::default()
                },
            )?;
            let ok = follow(rx, task);
            print_files(runner, &asset)?;
            ensure!(ok, "run failed");
        }
        Command::Music { cmd } => music(runner, rx, cmd, hidden)?,
        Command::Record { cmd } => crate::record_cli::run(runner, rx, cmd, hidden)?,
        Command::Video { cmd } => video(runner, rx, cmd)?,
        Command::Film { cmd } => crate::film_cli::run(runner, rx, cmd, hidden)?,
        Command::Style { cmd } => crate::style_cli::run(cmd, runner, rx, hidden)?,
        Command::Image {
            tool,
            prompt,
            into,
            sketch,
            sketch_follow,
            style,
            style_follow,
            source,
            marks,
            mask,
            pictures,
            size,
            extend,
            steps,
            guidance,
            seed,
            batch,
            negative,
            transparent,
            strength,
            blend,
            lora,
            scale,
            crop,
            everything,
            at,
            not,
            list,
            pick,
            complete,
            background,
            behind,
            turbo,
            set,
            wording,
        } => {
            use artlab_pipeline::{ImageJob, ImageTool, Lora, Margins, Transparency, image_studio};
            let recipe = set_recipe(&runner.settings(), SetModel::QwenImage, set.as_deref())?;
            let lib = runner.library();
            // A file, or an asset's current picture.
            let picture = |s: &str| -> Result<PathBuf> {
                let p = PathBuf::from(s);
                if p.is_file() {
                    // Records name their inputs; a relative path would mean nothing from the Library.
                    return Ok(std::path::absolute(&p)?);
                }
                let a = lib.load(s).with_context(|| format!("{s} is neither a picture file nor an asset"))?;
                let rel = a.current(Step::Picture).with_context(|| format!("{s} has no picture"))?;
                Ok(lib.abs(&a, rel))
            };
            if matches!(tool, ImageToolArg::Words | ImageToolArg::Describe) {
                use artlab_pipeline::{WordsJob, WordsTask};
                let (task, pics) = match tool {
                    ImageToolArg::Describe => {
                        (WordsTask::Describe, vec![picture(source.as_deref().context("describe needs --source FILE|asset")?)?])
                    }
                    _ if pictures.is_empty() => (WordsTask::Improve, vec![]),
                    _ => (WordsTask::ImproveEdit, pictures.iter().map(|p| picture(p)).collect::<Result<Vec<_>>>()?),
                };
                let style_neutral = matches!(tool, ImageToolArg::Words) && style.is_some();
                let w = ask_helper(
                    runner,
                    rx,
                    WordsJob { task, text: prompt, pictures: pics, style_neutral, ..Default::default() },
                    wording.as_deref(),
                )?;
                println!("{}", w.text);
                if let Some(r) = &w.ratio {
                    eprintln!("shape: {r}");
                }
                if let Some(f) = w.follow {
                    eprintln!("shape: like picture {f}");
                }
                eprintln!("{:.1} s", w.seconds);
                return Ok(());
            }
            if matches!(tool, ImageToolArg::Extract) {
                use artlab_pipeline::{Click, ExtractJob, FindJob, Look};
                let from = source.as_deref().context("extract needs --source FILE|asset")?;
                let source = picture(from)?;
                let click = |s: &String, on: bool| -> Result<Click> {
                    let (x, y) = s.split_once(',').with_context(|| format!("{s}: give a pixel as X,Y"))?;
                    Ok(Click { x: x.trim().parse()?, y: y.trim().parse()?, on })
                };
                let look = if !at.is_empty() {
                    let on = at.iter().map(|s| click(s, true));
                    Look::Clicks(on.chain(not.iter().map(|s| click(s, false))).collect::<Result<_>>()?)
                } else if everything {
                    Look::Everything
                } else {
                    anyhow::ensure!(!prompt.trim().is_empty(), "Say what to take out (\"dog, ball\"), or give --everything or --at X,Y.");
                    Look::Words(prompt.split(',').map(|w| w.trim().to_string()).filter(|w| !w.is_empty()).collect())
                };
                let clicked = matches!(look, Look::Clicks(_));
                let mut things = find_things(runner, rx, FindJob { source: source.clone(), look })?;
                // A clicked thing takes the words as its name.
                if clicked && !prompt.trim().is_empty() {
                    things.iter_mut().for_each(|t| t.name = prompt.trim().to_string());
                }
                for (i, t) in things.iter().enumerate() {
                    let [x0, y0, x1, y1] = t.area;
                    println!("{:>3}  {:<28} {}×{} at {x0},{y0}  {:.0}%", i + 1, t.name, x1 - x0, y1 - y0, t.score * 100.0);
                }
                anyhow::ensure!(!things.is_empty(), "Nothing found.");
                if list {
                    return Ok(());
                }
                if clicked && pick.is_empty() {
                    // The other readings of the click.
                    things.truncate(1);
                }
                if !pick.is_empty() {
                    let n = things.len();
                    things = pick
                        .iter()
                        .map(|p| {
                            let i = p.checked_sub(1).filter(|i| *i < n);
                            Ok(things[i.with_context(|| format!("--pick {p}: the list has {n}"))?].clone())
                        })
                        .collect::<Result<_>>()?;
                }
                let boards = if PathBuf::from(from).is_file() { vec![] } else { lib.load(from)?.boards };
                let task = runner.extract(ExtractJob { source, things, complete, background, behind, turbo, seed, set, boards })?;
                let (ok, made) = follow_made(rx, task);
                for id in made {
                    let a = runner.library().load(&id)?;
                    if let Some(rel) = a.current(Step::Picture) {
                        println!("{}  {}", a.id, runner.library().abs(&a, rel).display());
                    }
                }
                ensure!(ok, "extract failed");
                return Ok(());
            }
            let tool = match tool {
                ImageToolArg::Generate => ImageTool::Generate,
                ImageToolArg::Edit => ImageTool::Edit,
                ImageToolArg::Inpaint => ImageTool::Inpaint,
                ImageToolArg::Compose => ImageTool::Compose,
                ImageToolArg::Extend => ImageTool::Extend,
                ImageToolArg::Upscale => ImageTool::Upscale,
                ImageToolArg::Cutout => ImageTool::CutOut,
                ImageToolArg::Redraw => ImageTool::Redraw,
                ImageToolArg::Words | ImageToolArg::Describe | ImageToolArg::Extract => unreachable!("answered above"),
            };
            // Upscale and cut out name the new picture asset after their source.
            let prompt = if prompt.trim().is_empty() && !tool.draws() {
                source.as_deref().and_then(|s| lib.load(s).ok().map(|a| a.name)).unwrap_or_else(|| "picture".into())
            } else {
                prompt
            };
            let (width, height) = match &size {
                Some(s) => {
                    let (w, h) = s.split_once(['x', '×']).with_context(|| format!("--size {s}: give it as WIDTHxHEIGHT"))?;
                    (w.trim().parse()?, h.trim().parse()?)
                }
                None => (0, 0),
            };
            let loras = lora
                .iter()
                .map(|l| {
                    let (file, k) = l.rsplit_once(':').unwrap_or((l.as_str(), "1"));
                    Ok(Lora { path: file.to_string(), multiplier: k.parse().with_context(|| format!("--lora {l}: FILE:STRENGTH"))? })
                })
                .collect::<Result<Vec<_>>>()?;
            let edits = matches!(tool, ImageTool::Edit | ImageTool::Inpaint | ImageTool::Extend);
            let (style_id, style_name, style_description, style_negative, style_refs) = match style.as_deref() {
                Some(q) => {
                    let (s, paths) = artlab_core::styles::resolve(&lib, q, hidden)?;
                    (Some(s.id), s.name, s.description, s.negative, paths)
                }
                None => (None, String::new(), String::new(), String::new(), Vec::new()),
            };
            let job = ImageJob {
                tool,
                prompt,
                negative,
                width,
                height,
                steps: steps.unwrap_or(if edits && tool != ImageTool::Extend {
                    recipe.standard.edit_steps.unwrap_or(image_studio::EDIT_STEPS)
                } else {
                    recipe.standard.steps.unwrap_or(image_studio::DRAFT_STEPS)
                }),
                cfg_scale: guidance.or(recipe.standard.guidance).unwrap_or(image_studio::CFG_SCALE),
                seed,
                batch,
                transparent: match transparent {
                    None => Transparency::None,
                    Some(TransparentArg::Cutout) => Transparency::CutOut,
                    Some(TransparentArg::Qwen) => Transparency::Qwen,
                },
                sketch: sketch.as_deref().map(picture).transpose()?,
                sketch_follow: sketch_follow.into(),
                style_id,
                style_name,
                style_description,
                style_negative,
                style_refs,
                style_follow: style_follow.into(),
                source: source.as_deref().map(picture).transpose()?,
                marks: marks.map(std::path::absolute).transpose()?,
                mask: mask.map(std::path::absolute).transpose()?,
                strength: strength.unwrap_or(if tool == ImageTool::Redraw { image_studio::REDRAW_STRENGTH } else { 1.0 }),
                keep_outside: !blend,
                references: pictures.iter().map(|p| picture(p)).collect::<Result<Vec<_>>>()?,
                margins: match extend.as_deref() {
                    None => Margins::default(),
                    Some([left, top, right, bottom]) => Margins { left: *left, top: *top, right: *right, bottom: *bottom },
                    Some(_) => anyhow::bail!("--extend takes four numbers: left,top,right,bottom"),
                },
                loras,
                scale,
                crop,
                turbo,
                set,
                ..Default::default()
            };
            let (asset, task) = runner.image(into.as_deref(), job)?;
            println!("asset {}", asset.id);
            let ok = follow(rx, task);
            let a = runner.library().load(&asset.id)?;
            if let Some(rec) = a.step(Step::Picture) {
                for v in &rec.versions {
                    println!("  {}", runner.library().abs(&a, v).display());
                }
            }
            ensure!(ok, "image failed");
        }
        Command::Brush { asset, instruction, mask, back, seed } => {
            let step = if back { Step::Back } else { Step::Picture };
            let brush = Some(artlab_pipeline::BrushJob {
                stroke: std::path::absolute(mask)?,
                instruction,
                whole: false,
                strength: None,
                source: None,
            });
            let task = runner.run(&asset, vec![step], RunOptions { brush, seed, ..Default::default() })?;
            let ok = follow(rx, task);
            print_files(runner, &asset)?;
            ensure!(ok, "brush failed");
        }
        Command::Times { clear: true } => {
            let n = runner.timings().len();
            runner.forget_timings()?;
            println!("forgot {n} runs");
        }
        Command::Times { clear: false } => {
            let runs = runner.timings();
            let mut seen: Vec<&artlab_core::timings::Work> = Vec::new();
            for r in runs.iter().rev() {
                if seen.contains(&&r.work) {
                    continue;
                }
                seen.push(&r.work);
                let n = runs.iter().filter(|o| o.work == r.work).count();
                let settings = r.work.settings.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", ");
                println!("{:>6.0} s  {:<16} {}  {}", runner.usual_time(&r.work).seconds, r.work.kind, r.work.model, r.work.size);
                println!("          {n} run{}, last {}; {settings}", if n == 1 { "" } else { "s" }, r.at.format("%Y-%m-%d"));
            }
            if runs.is_empty() {
                println!("no runs on record yet");
            }
        }
        Command::Moves => {
            for p in artlab_core::moves::presets() {
                let flags = [(p.loops() && !p.keep_whole(), "loops"), (p.keep_whole(), "loops whole"), (p.in_place(), "in place")]
                    .iter()
                    .filter(|f| f.0)
                    .map(|f| f.1)
                    .collect::<Vec<_>>()
                    .join(", ");
                println!("{:<16} {:<20} {flags}", p.id, p.label);
            }
            for m in artlab_core::moves::own_moves(runner.library().root()) {
                let flags =
                    [(m.loop_, "loops"), (m.in_place, "in place")].iter().filter(|f| f.0).map(|f| f.1).collect::<Vec<_>>().join(", ");
                let strength = m.cfg.map(|c| format!(", strength {c:.1}")).unwrap_or_default();
                println!("{:<16} {:<20} {flags}  ({}{strength}: \"{}\")", m.id, m.label, m.engine.label(), m.prompt);
            }
        }
        Command::NewMove { prompt, seconds, seed, label, cycle, once, engine, strength } => {
            let seconds = seconds.unwrap_or(if matches!(engine, EngineArg::Unimate) { 2.0 } else { 4.0 });
            let seed = seed.unwrap_or_else(|| {
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() % 1_000_000).unwrap_or(1)
            });
            let flag = if cycle {
                Some(true)
            } else if once {
                Some(false)
            } else {
                None
            };
            let engine = match engine {
                EngineArg::Kimodo => artlab_core::moves::MoveEngine::Kimodo,
                EngineArg::Unimate => artlab_core::moves::MoveEngine::Unimate,
            };
            let job = artlab_pipeline::MoveJob { prompt, seconds, seed, in_place: flag, loop_: flag, label, engine, cfg: strength };
            let task = runner.new_move(None, job);
            ensure!(follow(rx, task), "new move failed");
        }
        Command::Sets { cmd } => sets(runner, cmd.unwrap_or(SetsCmd::List))?,
        Command::Change { what, prompt, prompt_file, result, version, kind, wording } => {
            use artlab_pipeline::{Made, PromptKind, WordsJob, WordsTask};
            let lib = runner.library();
            let file = result.map(|r| version_file(&lib, &r, version)).transpose()?;
            let kind = match kind {
                Some(PromptKindArg::Picture) => PromptKind::Picture,
                Some(PromptKindArg::Edit) => PromptKind::PictureEdit,
                Some(PromptKindArg::Music) => PromptKind::MusicDescription,
                Some(PromptKindArg::Lyrics) => PromptKind::Lyrics,
                Some(PromptKindArg::Video) => PromptKind::Video,
                Some(PromptKindArg::VideoEdit) => PromptKind::VideoEdit,
                None => file.as_deref().map_or(PromptKind::Picture, Made::kind),
            };
            let made = file.map(|f| Made::of(&f, kind).unwrap_or(Made { file: f, ..Default::default() }));
            let text = match (prompt_file, prompt, &made) {
                (Some(f), _, _) => std::fs::read_to_string(&f).with_context(|| format!("reading {}", f.display()))?,
                (_, Some(p), _) => p.replace("\\n", "\n"),
                (_, _, Some(m)) if !m.prompt.is_empty() => m.prompt.clone(),
                _ => anyhow::bail!("give the prompt with --prompt: the result doesn't say what it was made from"),
            };
            let task = if made.is_some() { WordsTask::ChangeSeen(kind) } else { WordsTask::Change(kind) };
            let w = ask_helper(runner, rx, WordsJob { task, text, change: what, made, ..Default::default() }, wording.as_deref())?;
            println!("{}", w.text);
            if let Some(n) = &w.note {
                eprintln!("{n}");
            }
            eprintln!("{:.1} s", w.seconds);
        }
        Command::Wording { cmd } => wording(runner, cmd.unwrap_or(WordingCmd::List))?,
        Command::List => {
            let lib = runner.library();
            for a in lib.list().into_iter().filter(|a| hidden || !a.hidden) {
                let stems = match a.stems_status() {
                    Some(artlab_core::StemsStatus::Current { count, .. }) => format!("  [{count} stems]"),
                    Some(artlab_core::StemsStatus::Outdated { from_number, .. }) => format!("  [stems outdated: v{from_number}]"),
                    None => String::new(),
                };
                let voice = (a.want == Want::Music)
                    .then(|| a.current(Step::Music).and_then(|rel| artlab_core::provenance::Record::read(&lib.abs(&a, rel))))
                    .flatten()
                    .filter(|r| r.settings["tool"].as_str() == Some("voice_convert"))
                    .map(|r| {
                        let name = r.settings["voice_name"].as_str().filter(|n| !n.trim().is_empty()).unwrap_or("target voice");
                        format!("  [voice: {name}]")
                    })
                    .unwrap_or_default();
                let mark = if a.hidden { "  (hidden)" } else { "" };
                println!("{:<48} {:<12} {}{stems}{voice}{mark}", a.id, a.status_line(), a.name);
            }
        }
        Command::Merge { target, sources } => {
            let lib = runner.library();
            let res = lib.merge_assets(&target, &sources)?;
            let step = artlab_core::merge_split::media_step(res.target.want);
            let total = step.and_then(|s| res.target.step(s)).map_or(0, |r| r.versions.len());
            println!(
                "merged {} asset{} ({} version{}) into {} ({}; {} version{} total)",
                res.merged_assets,
                if res.merged_assets == 1 { "" } else { "s" },
                res.moved_versions,
                if res.moved_versions == 1 { "" } else { "s" },
                res.target.id,
                res.target.name,
                total,
                if total == 1 { "" } else { "s" }
            );
            if res.updated_records > 0 {
                println!("updated {} record{}", res.updated_records, if res.updated_records == 1 { "" } else { "s" });
            }
        }
        Command::Split { asset, versions, all, name, into } => {
            let lib = runner.library();
            if all {
                let res = lib.split_all_versions(&asset)?;
                println!(
                    "split {} into {} separate assets (kept {} in {})",
                    res.source.name,
                    res.created.len() + 1,
                    res.source
                        .step(artlab_core::merge_split::media_step(res.source.want).unwrap())
                        .and_then(|r| r.current_number())
                        .map_or_else(|| "1 version".into(), |n| format!("v{n}")),
                    res.source.id,
                );
                for c in &res.created {
                    println!("  {:<48} {}", c.id, c.name);
                }
            } else {
                ensure!(!versions.is_empty(), "Give at least one version number to split (e.g. `artlab split <asset> 2`), or pass --all.");
                let a = lib.load(&asset)?;
                let step = artlab_core::merge_split::media_step(a.want)
                    .with_context(|| format!("Only pictures, music and videos can be split (\"{}\" is a {}).", a.name, a.want.label()))?;
                let rec = a.step(step).with_context(|| format!("\"{}\" has no versions.", a.name))?;
                let mut indices = Vec::with_capacity(versions.len());
                for &n in &versions {
                    let idx = (0..rec.versions.len())
                        .find(|&i| rec.number(i) == n)
                        .with_context(|| format!("\"{}\" has no version v{n}.", a.name))?;
                    indices.push(idx);
                }
                if let Some(target) = into {
                    let res = lib.move_versions(&asset, &target, &indices)?;
                    println!(
                        "moved {} version{} into {} ({}){}",
                        res.moved_versions,
                        if res.moved_versions == 1 { "" } else { "s" },
                        res.target.id,
                        res.target.name,
                        if res.source_removed { " (source merged)" } else { "" }
                    );
                } else {
                    let res = lib.split_versions(&asset, &indices, name.as_deref())?;
                    for c in &res.created {
                        println!(
                            "split {} version{} into {} ({})",
                            res.moved_versions,
                            if res.moved_versions == 1 { "" } else { "s" },
                            c.id,
                            c.name
                        );
                    }
                }
            }
        }
        Command::Encrypt { cmd } => encrypt(runner, cmd)?,
        Command::Hide { assets } => set_hidden(runner, &assets, true)?,
        Command::Unhide { assets } => set_hidden(runner, &assets, false)?,
        Command::Settings {
            theme,
            library_dir,
            models_dir,
            sd_cli,
            trellis_cli,
            post_replay,
            autoremesher,
            skintokens,
            model_folder,
            forget_model_folder,
            picture_model,
            edit_model,
            res,
            model_engine,
            refine_engine,
            vecshape_detail,
            vecshape_paint,
            audiocpp,
            video_encoder,
            video_transformer,
            video_ref_transformer,
        } => {
            let mut s = runner.settings();
            let mut changed = false;
            let mut set = |slot: &mut PathBuf, v: Option<PathBuf>| {
                if let Some(v) = v {
                    *slot = v;
                    changed = true;
                }
            };
            set(&mut s.library_dir, library_dir);
            set(&mut s.models_dir, models_dir);
            for (slot, v) in [
                (&mut s.engines.sd_cli, sd_cli),
                (&mut s.engines.trellis_cli, trellis_cli),
                (&mut s.engines.post_replay, post_replay),
                (&mut s.engines.autoremesher, autoremesher),
                (&mut s.engines.skintokens, skintokens),
                (&mut s.engines.audiocpp, audiocpp),
            ] {
                if v.is_some() {
                    *slot = v;
                    changed = true;
                }
            }
            for d in forget_model_folder {
                let d = std::path::absolute(d)?;
                let n = s.model_folders.len();
                s.model_folders.retain(|f| *f != d);
                ensure!(s.model_folders.len() < n, "{} isn't one of your model folders", d.display());
                changed = true;
            }
            for d in model_folder {
                let d = std::path::absolute(d)?;
                ensure!(d.is_dir(), "{} isn't a folder", d.display());
                artlab_core::settings::add_model_folder(&mut s.model_folders, d);
                changed = true;
            }
            // Your own H3 files go into the set in use, or into a set "My H3 files" (Default stays artlab's downloads).
            let own: Vec<(&str, PathBuf)> = [("encoder", video_encoder), ("fl2va", video_transformer), ("ref2va", video_ref_transformer)]
                .into_iter()
                .filter_map(|(role, p)| p.map(|p| (role, p)))
                .collect();
            if !own.is_empty() {
                let h3 = &mut s.model_sets.h3;
                let i = match h3.index_of(&h3.in_use.clone()).filter(|i| *i > 0) {
                    Some(i) => i,
                    None => h3.index_of("My H3 files").unwrap_or_else(|| h3.add("My H3 files")),
                };
                for (role, p) in own {
                    h3.sets[i].files.insert(role.into(), Source::File(std::path::absolute(p)?));
                }
                h3.in_use = h3.sets[i].name.clone();
                println!("MiniMax H3 set in use: {}", h3.in_use);
                changed = true;
            }
            if let Some(t) = theme {
                s.theme = t.into();
                changed = true;
            }
            if let Some(m) = picture_model {
                s.picture.model = m.into();
                changed = true;
            }
            if let Some(m) = edit_model {
                s.edit.model = m.into();
                changed = true;
            }
            if let Some(e) = model_engine {
                s.model.engine = e.into();
                changed = true;
            }
            if let Some(e) = refine_engine {
                s.model.refine_engine = e.into();
                changed = true;
            }
            if let Some(v) = vecshape_detail {
                s.model.vecshape_detail = v.into();
                changed = true;
            }
            if let Some(v) = vecshape_paint {
                s.model.vecshape_paint = v.into();
                changed = true;
            }
            if let Some(r) = res {
                s.model.res = r;
                changed = true;
            }
            if changed {
                runner.save_settings(s.clone())?;
            }
            println!("{}", serde_json_pretty(&s));
        }
    }
    Ok(())
}

/// The prompt helper's answer to `job` (docs/prompt-helper.md), with its progress on stderr.
/// Ask the prompt helper; `wording` names the instruction (docs/prompt-helper.md#your-own-instructions: one of the person's, or `artlab`;
/// none: what Setup picks, without LoRAs).
pub(crate) fn ask_helper(
    runner: &Runner,
    rx: &mpsc::Receiver<Event>,
    mut job: artlab_pipeline::WordsJob,
    wording: Option<&str>,
) -> Result<artlab_pipeline::Words> {
    use artlab_pipeline::EventKind;
    let ins = runner.settings().helper_instructions;
    let task = job.task.wording();
    job.instruction = match (wording, task) {
        (_, None) => None,
        (None, Some(task)) => ins.pick(task, &[]).text(),
        (Some(n), _) if n.eq_ignore_ascii_case("artlab") => None,
        (Some(n), Some(task)) => Some(
            ins.find(task, n).with_context(|| format!("no instruction named {n} for {} (`artlab wording`)", task.label()))?.text.clone(),
        ),
    };
    if job.instruction.as_deref().is_some_and(|t| t.trim().is_empty()) {
        job.instruction = None;
    }
    let id = runner.words(job);
    let tty = std::io::stderr().is_terminal();
    let mut answer = None;
    let mut last_phase = String::new();
    for e in rx.iter().filter(|e| e.task == id) {
        match e.kind {
            EventKind::Progress(p) => {
                if tty {
                    eprint!("\r\x1b[K  {}", p.phase);
                    std::io::stderr().flush().ok();
                } else if p.phase != last_phase {
                    eprintln!("  {}", p.phase);
                }
                last_phase = p.phase;
            }
            EventKind::Words(w) => answer = Some(w),
            EventKind::Failed(m) => anyhow::bail!("{m}"),
            EventKind::Cancelled => anyhow::bail!("cancelled"),
            EventKind::Finished => break,
            _ => {}
        }
    }
    if tty {
        eprintln!();
    }
    answer.context("no answer")
}

/// A file, or the file an asset id stands for: a picture's or Image version in use, a video's, a song's.
pub(crate) fn media_file(lib: &artlab_core::Library, s: &str) -> Result<PathBuf> {
    let p = PathBuf::from(s);
    if p.is_file() {
        return Ok(std::fs::canonicalize(p)?);
    }
    let a = lib.load(s).with_context(|| format!("{s}: neither a file nor an asset"))?;
    let rel = match a.want {
        Want::Music => a.current(Step::Music),
        Want::Video => a.current(Step::Video),
        _ => a.current(Step::Picture),
    }
    .with_context(|| format!("{s} has nothing made yet"))?;
    Ok(lib.abs(&a, rel))
}

/// A file, or a version of an asset by its number (none: the one in use).
fn version_file(lib: &artlab_core::Library, s: &str, n: Option<usize>) -> Result<PathBuf> {
    let (Some(n), false) = (n, Path::new(s).is_file()) else { return media_file(lib, s) };
    let a = lib.load(s).with_context(|| format!("{s}: neither a file nor an asset"))?;
    let step = match a.want {
        Want::Music => Step::Music,
        Want::Video => Step::Video,
        _ => Step::Picture,
    };
    let rec = a.step(step).with_context(|| format!("{s} has nothing made yet"))?;
    let i = (0..rec.versions.len()).find(|i| rec.number(*i) == n).with_context(|| format!("{s} has no v{n}"))?;
    Ok(lib.abs(&a, &rec.versions[i]))
}

/// `artlab video …` (docs/video-studio.md).
/// `--ref` pictures of an edit, named @1, @2 … in the order given.
fn edit_pictures(lib: &artlab_core::Library, refs: &[String]) -> Result<Vec<(PathBuf, String)>> {
    use artlab_pipeline::RefKind;
    let named = refs.iter().enumerate().map(|(i, r)| {
        let f = media_file(lib, r)?;
        ensure!(RefKind::of(&f) == Some(RefKind::Picture), "{}: --ref takes pictures", f.display());
        Ok((f, (i + 1).to_string()))
    });
    named.collect()
}

fn video(runner: &Runner, rx: &mpsc::Receiver<Event>, cmd: VideoCmd) -> Result<()> {
    use artlab_pipeline::{FinishVideo, RefKind, Soundtrack, VideoJob, VideoLine, VideoTool, video::tag_references};
    let lib = runner.library();
    let version = |id: &str, number: Option<usize>| -> Result<(artlab_core::Asset, usize)> {
        let a = lib.load(id)?;
        ensure!(a.want == Want::Video, "{id} isn't a video");
        let rec = a.step(Step::Video).with_context(|| format!("{id} has no video yet"))?;
        let i = match number {
            Some(n) => (0..rec.versions.len()).find(|i| rec.number(*i) == n).with_context(|| format!("{id} has no v{n}"))?,
            None => rec.current.context("no version in use")?,
        };
        Ok((a, i))
    };
    let base = |o: &VideoOpts, words: &str| -> Result<VideoJob> {
        let lines = o
            .say
            .iter()
            .map(|l| {
                let (head, words) = l.split_once(':').with_context(|| format!("--say {l}: LANGUAGE:WORDS or WHO|LANGUAGE:WORDS"))?;
                let (who, language) = head.rsplit_once('|').unwrap_or(("", head));
                Ok(VideoLine { who: who.trim().into(), language: language.trim().into(), words: words.trim().into() })
            })
            .collect::<Result<Vec<_>>>()?;
        let loras = o
            .lora
            .iter()
            .map(|l| {
                let (file, k) = l.rsplit_once(':').unwrap_or((l.as_str(), "1"));
                Ok((std::path::absolute(file)?, k.parse::<f32>().with_context(|| format!("--lora {l}: FILE:STRENGTH"))?))
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(matches!(o.short, 384..=1024), "--short: 480 or 768");
        Ok(VideoJob {
            words: words.to_string(),
            sound: o.sound.clone(),
            music: o.music.clone(),
            lines,
            silent: o.silent,
            seconds: o.seconds,
            shape: o.shape.clone().unwrap_or_else(|| "16:9".into()),
            short: o.short,
            fast: !o.full,
            steps: o.steps,
            set: o.set.clone(),
            loras,
            ..Default::default()
        })
    };
    // Run `tries` tries of `job` into `into`, follow them, list the versions.
    let run = |job: VideoJob, o: &VideoOpts, into: Option<String>| -> Result<()> {
        let first = o.seed.unwrap_or_else(|| (artlab_engines_seed() % 1_000_000) as u64);
        let mut into = into;
        let mut tasks = Vec::new();
        for t in 0..o.tries.max(1) {
            let (a, task) = runner.video(into.as_deref(), &o.name, VideoJob { seed: Some(first + t as u64), ..job.clone() })?;
            if t == 0 {
                println!("{}", a.id);
            }
            into = Some(a.id);
            tasks.push(task);
        }
        follow_all(runner, rx, &tasks, "making the video failed")?;
        print_videos(&lib, &into.expect("one try at least"))
    };
    match cmd {
        VideoCmd::Generate { words, start, end, loop_, upscale, o } => {
            let start = start.map(|s| media_file(&lib, &s)).transpose()?;
            let end = if loop_ { start.clone() } else { end.map(|s| media_file(&lib, &s)).transpose()? };
            let mut job = VideoJob { tool: VideoTool::Generate, start, end, upscale, ..base(&o, &words)? };
            if o.shape.is_none() && (job.start.is_some() || job.end.is_some()) {
                job.shape = "picture".into();
            }
            run(job, &o, o.into.clone())?;
        }
        VideoCmd::Refs { words, refs, upscale, o } => {
            let mut job = VideoJob { tool: VideoTool::References, upscale, ..base(&o, &words)? };
            let mut names = Vec::new();
            for (i, r) in refs.iter().enumerate() {
                let f = media_file(&lib, r)?;
                let kind = RefKind::of(&f).with_context(|| format!("{}: a picture, a clip or a sound", f.display()))?;
                match kind {
                    RefKind::Picture => job.pictures.push(f),
                    RefKind::Video => job.videos.push(f),
                    RefKind::Sound => job.sounds.push(f),
                }
                names.push(((i + 1).to_string(), kind));
            }
            job.typed = job.words.clone();
            job.words = tag_references(&job.words, &names);
            eprintln!("{}", job.words);
            run(job, &o, o.into.clone())?;
        }
        VideoCmd::Extend { asset, words, version: v, o } => {
            let (a, i) = version(&asset, v)?;
            let job = VideoJob { tool: VideoTool::Extend, from: Some(i), ..base(&o, &words)? };
            run(job, &o, Some(a.id))?;
        }
        VideoCmd::Edit { asset, words, refs, version: v, new_sound, sound, music, short, full, steps, seed, tries } => {
            let (a, i) = version(&asset, v)?;
            let pictures = edit_pictures(&lib, &refs)?;
            let first = seed.unwrap_or_else(|| (artlab_engines_seed() % 1_000_000) as u64);
            let job = VideoJob {
                tool: VideoTool::Edit,
                words: artlab_pipeline::video_edit::tag_pictures(&words, &pictures),
                typed: words,
                pictures: pictures.into_iter().map(|(p, _)| p).collect(),
                from: Some(i),
                new_sound,
                sound,
                music,
                short,
                fast: !full,
                steps,
                ..Default::default()
            };
            let tasks = (0..tries.max(1) as u64)
                .map(|t| Ok(runner.video(Some(&a.id), "", VideoJob { seed: Some(first + t), ..job.clone() })?.1))
                .collect::<Result<Vec<_>>>()?;
            follow_all(runner, rx, &tasks, "editing the video failed")?;
            print_videos(&lib, &a.id)?;
        }
        VideoCmd::Upscale { asset, version: v, scale, to, redraw, quick, full } => {
            let (a, i) = version(&asset, v)?;
            let job = VideoJob { tool: VideoTool::Upscale, from: Some(i), scale, to, redraw, quick, fast: !full, ..Default::default() };
            let (_, task) = runner.video(Some(&a.id), "", job)?;
            if !follow(rx, task) {
                bail!("upscaling the video failed");
            }
            print_videos(&lib, &a.id)?;
        }
        VideoCmd::Finish { asset, version: v, trim, loop_xfade, fade_in, fade_out, mute, music, under, loudness } => {
            let (a, i) = version(&asset, v)?;
            ensure!(trim.as_ref().is_none_or(|t| t.len() == 2), "--trim START,END (seconds)");
            let soundtrack = match (mute, music, under) {
                (true, _, _) => Soundtrack::Mute,
                (_, Some(m), _) => Soundtrack::Replace(media_file(&lib, &m)?),
                (_, _, Some(u)) => {
                    let (f, k) = match u.rsplit_once(':') {
                        Some((f, k)) if k.parse::<f32>().is_ok() => (f.to_string(), k.parse::<f32>()?),
                        _ => (u.clone(), 0.5),
                    };
                    Soundtrack::Mix(media_file(&lib, &f)?, k.clamp(0.0, 1.0))
                }
                _ => Soundtrack::Keep,
            };
            let spec = FinishVideo { trim: trim.map(|t| (t[0], t[1])), loop_xfade, fade_in, fade_out, soundtrack, loudness };
            let task = runner.finish_video(&a.id, i, spec.clone());
            if !follow(rx, task) {
                bail!("finishing the video failed");
            }
            let a = lib.load(&a.id)?;
            let p = lib.abs(&a, a.current(Step::Video).context("no version made")?);
            println!("{}  ({})", p.display(), spec.describe());
        }
        VideoCmd::Save { asset, file, version: v, sheet } => {
            let (a, i) = version(&asset, v)?;
            let task = runner.save_video(&a.id, i, file.clone(), sheet);
            if !follow(rx, task) {
                bail!("saving the video failed");
            }
            println!("{}", file.display());
        }
        VideoCmd::Import { file } => {
            let (a, task) = runner.import_video(&file)?;
            println!("{}", a.id);
            if !follow(rx, task) {
                bail!("bringing in the video failed");
            }
            print_videos(&lib, &a.id)?;
        }
        VideoCmd::Words { words, start, end, loop_, silent, extend, edit, refs, new_sound, version: v, seconds, wording } => {
            use artlab_pipeline::{WordsJob, WordsTask, words as helper};
            let clip = |id: &str| -> Result<PathBuf> {
                let (a, i) = version(id, v)?;
                Ok(lib.abs(&a, &a.step(Step::Video).context("no video")?.versions[i]))
            };
            let job = match (extend, edit) {
                (Some(id), _) => artlab_pipeline::video::next_words(&lib, &clip(&id)?, &words, seconds)?,
                (_, Some(id)) => {
                    let pictures = edit_pictures(&lib, &refs)?;
                    artlab_pipeline::video_edit::edit_words(&lib, &clip(&id)?, &words, &pictures, new_sound, "", "")?
                }
                _ => {
                    let start = start.map(|s| media_file(&lib, &s)).transpose()?;
                    let end = if loop_ { None } else { end.map(|s| media_file(&lib, &s)).transpose()? };
                    let (frames, pictures) = helper::video_keyframe_pictures(start.as_deref(), end.as_deref(), loop_);
                    let text = helper::video_words_ask(&words, seconds, silent, &[], "", "", &[], frames);
                    WordsJob { task: WordsTask::VideoWords, text, pictures, ..Default::default() }
                }
            };
            let w = ask_helper(runner, rx, job, wording.as_deref())?;
            println!("{}", w.text);
            eprintln!("{:.1} s", w.seconds);
        }
        VideoCmd::Describe { video, version: v, silent, wording } => {
            use artlab_pipeline::{WordsJob, WordsTask};
            let file = PathBuf::from(&video);
            let clip = if file.is_file() {
                std::path::absolute(&file)?
            } else {
                let (a, i) = version(&video, v).with_context(|| format!("{video} is neither a video file nor a video of the Library"))?;
                lib.abs(&a, &a.step(Step::Video).context("no video")?.versions[i])
            };
            let job = WordsJob { task: WordsTask::DescribeVideo, clip: Some(clip), silent, ..Default::default() };
            let w = ask_helper(runner, rx, job, wording.as_deref())?;
            println!("{}", w.text);
            eprintln!("{:.1} s for {:.1} s of video", w.seconds, w.length.unwrap_or_default());
        }
        VideoCmd::Rename { asset, name } => {
            let mut a = lib.load(&asset)?;
            ensure!(a.want == Want::Video, "{asset} isn't a video");
            lib.rename(&mut a, &name)?;
            println!("{}  {}", a.id, a.name);
        }
    }
    Ok(())
}

/// `artlab wording …` (docs/prompt-helper.md#your-own-instructions).
fn wording(runner: &Runner, cmd: WordingCmd) -> Result<()> {
    use artlab_core::wording::{Choice, WordingTask};
    let s = runner.settings();
    let ins = &s.helper_instructions;
    match cmd {
        WordingCmd::List => {
            for t in WordingTask::ALL {
                let runs = match ins.choice(t) {
                    Choice::Auto => "automatic".to_string(),
                    Choice::Artlab => "artlab's".to_string(),
                    Choice::Mine(n) => n,
                };
                println!("{:<14} {:<20} runs: {runs}", t.key(), t.label());
                for i in ins.of(t) {
                    let loras = if i.loras.is_empty() { String::new() } else { format!("  for {}", i.loras.join(", ")) };
                    println!("              {}  ({} words){loras}", i.name, i.text.split_whitespace().count());
                }
            }
        }
        WordingCmd::Show { task, name } => {
            let t = WordingTask::from_key(&task).with_context(|| {
                let all: Vec<&str> = WordingTask::ALL.iter().map(|t| t.key()).collect();
                format!("no task {task}: {}", all.join(", "))
            })?;
            match name {
                None => println!("{}", artlab_pipeline::words::builtin(&artlab_pipeline::catalog::Resolved::new(&s), t)?),
                Some(n) => println!("{}", ins.find(t, &n).with_context(|| format!("no instruction named {n} for {}", t.label()))?.text),
            }
        }
    }
    Ok(())
}

/// Every version of a video asset with its length and size.
fn print_videos(lib: &artlab_core::Library, id: &str) -> Result<()> {
    let a = lib.load(id)?;
    for rel in a.step(Step::Video).map(|r| r.versions.clone()).unwrap_or_default() {
        let p = lib.abs(&a, &rel);
        let info = artlab_pipeline::probe_video(&p)
            .map(|q| format!("{:.1} s  {}×{}{}", q.seconds, q.width, q.height, if q.has_sound { "  ♪" } else { "" }))
            .unwrap_or_default();
        println!("{}  {info}", p.display());
    }
    Ok(())
}

/// `artlab music …` (docs/music-studio.md).
fn music(runner: &Runner, rx: &mpsc::Receiver<Event>, cmd: MusicCmd, show_hidden: bool) -> Result<()> {
    use artlab_pipeline::{FinishMusic, MusicJob, MusicSampler, music::clock};
    let lib = runner.library();
    // A music asset and the index of version `number` (default: the one in use).
    let version = |id: &str, number: Option<usize>| -> Result<(artlab_core::Asset, usize)> {
        let a = lib.load(id)?;
        ensure!(a.want == Want::Music, "{id} isn't music");
        let rec = a.step(Step::Music).with_context(|| format!("{id} has no music yet"))?;
        let i = match number {
            Some(n) => (0..rec.versions.len()).find(|i| rec.number(*i) == n).with_context(|| format!("{id} has no v{n}"))?,
            None => rec.current.context("no version in use")?,
        };
        Ok((a, i))
    };
    match cmd {
        MusicCmd::Describe { song, version: v } => {
            use artlab_pipeline::{WordsJob, WordsTask};
            let file = PathBuf::from(&song);
            let clip = if file.is_file() {
                std::path::absolute(&file)?
            } else {
                let (a, i) = version(&song, v).with_context(|| format!("{song} is neither a sound file nor music of the Library"))?;
                lib.abs(&a, &a.step(Step::Music).context("no music")?.versions[i])
            };
            let job = WordsJob { task: WordsTask::DescribeSong, clip: Some(clip), ..Default::default() };
            let w = ask_helper(runner, rx, job, None)?;
            println!("{}", w.text);
            eprintln!("{:.1} s for {:.0} s of music", w.seconds, w.length.unwrap_or_default());
        }
        MusicCmd::Words { words, vocals, seconds, record, artist, wording } => {
            use artlab_pipeline::{MusicBrief, Whose, WordsJob, WordsTask};
            let whose = match record {
                Some(r) => Whose::OnRecord(lib.load(&r)?.record.context("not a record")?.style),
                None if artist => Whose::Artist,
                None => Whose::Song,
            };
            let brief = MusicBrief { vocals, seconds, whose, ..Default::default() };
            let job = WordsJob { task: WordsTask::MusicWords, text: words, music: Some(brief), ..Default::default() };
            let w = ask_helper(runner, rx, job, wording.as_deref())?;
            println!("{}", w.text);
            eprintln!("{:.1} s", w.seconds);
        }
        MusicCmd::Lyrics { words, theme, seconds, language, shorten, extend, lyrics_file, wording } => {
            use artlab_pipeline::{MusicBrief, WordsJob, WordsTask};
            let theme = match lyrics_file {
                Some(f) => std::fs::read_to_string(&f).with_context(|| format!("reading {}", f.display()))?,
                None => theme.replace("\\n", "\n"),
            };
            let task = match (shorten, extend) {
                (true, _) => WordsTask::ShortenLyrics,
                (_, true) => WordsTask::ExtendLyrics,
                _ => WordsTask::Lyrics,
            };
            let brief = MusicBrief { vocals: true, seconds, language, lyrics: theme, ..Default::default() };
            let w = ask_helper(runner, rx, WordsJob { task, text: words, music: Some(brief), ..Default::default() }, wording.as_deref())?;
            println!("{}", w.text);
            eprintln!("{:.1} s", w.seconds);
        }
        MusicCmd::Rename { asset, name } => {
            let mut a = lib.load(&asset)?;
            ensure!(a.want == Want::Music, "{asset} isn't music");
            lib.rename(&mut a, &name)?;
            println!("{}  {}", a.id, a.name);
        }
        MusicCmd::Import { file } => {
            let (a, task) = runner.import_music(&file)?;
            ensure!(follow(rx, task), "importing the audio failed");
            let a = lib.load(&a.id)?;
            let rel = a.current(Step::Music).context("no audio imported")?;
            let p = lib.abs(&a, rel);
            let len = artlab_core::sound::seconds_of(&p).map(clock).unwrap_or_default();
            println!("{}  {}  {len}", a.id, p.display());
        }
        MusicCmd::Separate { song, version: v, stems, instrumental, overlap, out_dir } => {
            use artlab_pipeline::{SeparateJob, Stem};
            let file = PathBuf::from(&song);
            let (source, source_asset, source_name, source_version_index, source_version) = if file.is_file() {
                let abs = std::path::absolute(&file)?;
                let name = abs.file_stem().map(|s| s.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_else(|| "audio".into());
                (abs, None, name, None, None)
            } else {
                let (a, i) = version(&song, v).with_context(|| format!("{song} is neither a sound file nor music of the Library"))?;
                let rec = a.step(Step::Music).context("no music")?;
                let path = lib.abs(&a, &rec.versions[i]);
                let ver = format!("v{}", rec.number(i));
                (path, Some(a.id), a.name, Some(i), Some(ver))
            };
            let mut want_stems = Vec::new();
            let mut want_inst = instrumental;
            match stems {
                Some(list) => {
                    for item in list {
                        let k = item.trim().to_ascii_lowercase();
                        if k == "instrumental" {
                            want_inst = true;
                        } else if k == "all" {
                            for s in Stem::ALL {
                                if !want_stems.contains(&s) {
                                    want_stems.push(s);
                                }
                            }
                        } else if let Some(s) = Stem::from_key(&k) {
                            if !want_stems.contains(&s) {
                                want_stems.push(s);
                            }
                        } else {
                            bail!("unknown stem {item:?}; choose vocals, drums, bass, guitar, piano, other, instrumental or all");
                        }
                    }
                }
                None => {
                    want_stems = Stem::ALL.to_vec();
                }
            }
            let seconds = artlab_core::sound::seconds_of(&source).unwrap_or(0.0);
            let job = SeparateJob {
                source,
                source_asset,
                source_name: source_name.clone(),
                source_version_index,
                source_version,
                stems: want_stems,
                instrumental: want_inst,
                overlap: overlap.clamp(1, 8),
                seconds,
            };
            let task = runner.separate(job)?;
            let (ok, made) = follow_made(rx, task);
            ensure!(ok, "separating the audio failed");
            if let Some(dir) = &out_dir {
                std::fs::create_dir_all(dir)?;
            }
            let id = made.into_iter().next().context("no separated song recorded")?;
            let a = lib.load(&id)?;
            let idx = source_version_index.or_else(|| a.step(Step::Music).and_then(|r| r.current)).context("no music version")?;
            let vs = a.version_stems(idx).context("no separated stems saved")?;
            let ver = a.step(Step::Music).map_or(idx + 1, |r| r.number(idx));
            for entry in &vs.stems {
                let p = lib.abs(&a, &entry.file);
                let len = artlab_core::sound::seconds_of(&p).map(clock).unwrap_or_default();
                if let Some(dir) = &out_dir {
                    let dst = dir.join(format!("{}.wav", entry.key));
                    std::fs::copy(&p, &dst)?;
                    println!("{}  v{ver}  {:<12}  {}  ({len}) -> {}", a.id, entry.key, p.display(), dst.display());
                } else {
                    println!("{}  v{ver}  {:<12}  {}  ({len})", a.id, entry.key, p.display());
                }
            }
        }
        MusicCmd::Generate {
            words,
            lyrics,
            lyrics_file,
            seconds,
            language,
            tries,
            seed,
            steps,
            set,
            sampler,
            depth,
            score,
            into,
            name,
            record,
            blend,
        } => {
            let recipe = set_recipe(&runner.settings(), SetModel::AceMusic, set.as_deref())?;
            let lyrics = match lyrics_file {
                Some(f) => std::fs::read_to_string(&f).with_context(|| format!("reading {}", f.display()))?,
                None => lyrics.replace("\\n", "\n"),
            };
            let language = language.trim().to_lowercase();
            ensure!(
                language == "auto" || artlab_pipeline::MUSIC_LANGUAGES.iter().any(|(c, _)| *c == language),
                "--language {language}: one of auto, {}",
                artlab_pipeline::MUSIC_LANGUAGES.iter().map(|(c, _)| *c).collect::<Vec<_>>().join(", ")
            );
            let first = seed.unwrap_or_else(|| (artlab_engines_seed() % 1_000_000) as u64);
            let mut into = into;
            let mut tasks = Vec::new();
            for t in 0..tries.max(1) {
                let job = MusicJob {
                    words: words.clone(),
                    lyrics: lyrics.clone(),
                    seconds,
                    language: language.clone(),
                    seed: Some(first + t as u64),
                    steps: steps.or(recipe.standard.steps).unwrap_or(artlab_pipeline::MUSIC_STEPS),
                    sampler: match sampler {
                        SamplerArg::Ab3 => MusicSampler::Ab3,
                        SamplerArg::Euler => MusicSampler::Euler,
                    },
                    loop_depth: depth,
                    score,
                    set: set.clone(),
                    ..Default::default()
                };
                let job = match &record {
                    Some(r) => crate::record_cli::for_record(&lib, r, blend, job)?,
                    None => job,
                };
                let (a, task) = runner.music(into.as_deref(), &name, job)?;
                if t == 0 {
                    println!("{}", a.id);
                }
                into = Some(a.id);
                tasks.push(task);
            }
            follow_all(runner, rx, &tasks, "making the music failed")?;
            let id = into.expect("one try at least");
            let a = lib.load(&id)?;
            for rel in a.step(Step::Music).map(|r| r.versions.clone()).unwrap_or_default() {
                let p = lib.abs(&a, &rel);
                let len = artlab_core::sound::seconds_of(&p).map(clock).unwrap_or_default();
                println!("{}  {len}", p.display());
            }
        }
        MusicCmd::Finish { asset, version: v, trim, loop_xfade, fade_in, fade_out, loudness } => {
            let (a, i) = version(&asset, v)?;
            ensure!(trim.as_ref().is_none_or(|t| t.len() == 2), "--trim START,END (seconds)");
            let f = FinishMusic { trim: trim.map(|t| (t[0], t[1])), loop_xfade, fade_in, fade_out, loudness };
            let a = runner.finish_music(&a.id, i, &f)?;
            let rel = a.current(Step::Music).context("no version made")?;
            let p = lib.abs(&a, rel);
            let rec = artlab_core::provenance::Record::read(&p);
            let reached = rec.as_ref().and_then(|r| r.settings["loudness"].as_f64()).map(|l| format!(", {l:.1} LUFS")).unwrap_or_default();
            println!("{}  {}{reached}  ({})", p.display(), artlab_core::sound::seconds_of(&p).map(clock).unwrap_or_default(), f.describe());
        }
        MusicCmd::Save { asset, file, version: v, bits } => {
            let (a, i) = version(&asset, v)?;
            let src = lib.abs(&a, &a.step(Step::Music).unwrap().versions[i]);
            let s = artlab_core::sound::Sound::read(&src)?;
            let rec = artlab_core::provenance::Record::read(&src);
            let words = rec.as_ref().and_then(|r| r.settings["words"].as_str()).unwrap_or_default();
            let ace = rec.as_ref().is_none_or(|r| r.licences.iter().any(|l| l.component.starts_with("ACE Music")));
            let comment = if ace { format!("AI-generated with ACE Music v1 Flash (acemusic.ai). {words}") } else { a.description.clone() };
            s.write(&file, bits, &[("INAM", a.name.clone()), ("ICMT", comment)])?;
            println!("{}", file.display());
        }
        MusicCmd::Voice { cmd } => {
            crate::voice_cli::run_voice(cmd, runner, rx, show_hidden)?;
        }
        MusicCmd::Convert {
            song,
            voice,
            version: v,
            vocals_only,
            pitch_shift,
            auto_pitch_shift,
            vocal_gain,
            no_match_level,
            steps,
            guidance,
            seed,
            voice_text,
        } => {
            crate::voice_cli::run_convert(
                runner,
                rx,
                show_hidden,
                song,
                voice,
                v,
                vocals_only,
                pitch_shift,
                auto_pitch_shift,
                vocal_gain,
                no_match_level,
                steps,
                guidance,
                seed,
                voice_text,
            )?;
        }
    }
    Ok(())
}

/// A seed from the clock, for tries the person didn't give one.
fn artlab_engines_seed() -> u32 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos() ^ d.as_secs() as u32).unwrap_or(42)
}

fn serde_json_pretty(s: &Settings) -> String {
    serde_json::to_string_pretty(s).unwrap_or_else(|_| format!("{s:#?}"))
}

fn print_files(runner: &Runner, id: &str) -> Result<()> {
    let lib = runner.library();
    let a = lib.load(id)?;
    for step in Step::ALL {
        if let Some(rec) = a.step(step) {
            let file = rec.current_file().map(|f| lib.abs(&a, f).display().to_string()).unwrap_or_default();
            let state = match &rec.state {
                StepState::Done => "done".to_string(),
                StepState::Failed(m) => format!("failed: {m}"),
                other => format!("{other:?}").to_lowercase(),
            };
            let secs = rec.seconds.map(|s| format!(" ({s:.0}s)")).unwrap_or_default();
            println!("{:<9} {state}{secs} {file}", step.label());
        }
    }
    Ok(())
}

/// Texture's pixels per view: 512, 1024 or 2048, or `auto` (0: the step's default).
fn parse_texture_px(s: &str) -> Result<u32, String> {
    match s.trim() {
        "auto" => Ok(0),
        v => v
            .parse()
            .ok()
            .filter(|px| artlab_pipeline::TEXTURE_VIEW_SIZES.contains(px))
            .ok_or_else(|| "Textures come at 512, 1024 or 2048 pixels per view".to_string()),
    }
}

/// Refine detail's grid: 512, 1024 or 1536 (0: the model's own detail).
fn parse_refine(s: &str) -> Result<u32, String> {
    match s.trim() {
        "0" => Ok(0),
        "512" => Ok(512),
        "1024" => Ok(1024),
        "1536" => Ok(1536),
        _ => Err("Refine detail runs at 512, 1024 or 1536".into()),
    }
}

fn parse_body(s: &str) -> Result<artlab_geo::unimate::body::BodyType, String> {
    artlab_geo::unimate::body::BodyType::parse(s).ok_or_else(|| format!("{s}: one of auto, four-legs, bird, fish, snake"))
}

/// The recipe of `model`'s set `name` (None: the one in use); an unknown name is an error here.
pub(crate) fn set_recipe(s: &Settings, model: SetModel, name: Option<&str>) -> Result<artlab_core::settings::Recipe> {
    let sets = s.model_sets.get(model);
    if let Some(n) = name
        && sets.get(n).is_none()
    {
        bail!("{} has no set called {n}: {}", model.label(), sets.sets.iter().map(|s| s.name.as_str()).collect::<Vec<_>>().join(", "));
    }
    let (set, _) = sets.pick(name);
    Ok(sets.recipe(model, set))
}

fn set_model(key: &str) -> Result<SetModel> {
    SetModel::from_key(key).with_context(|| format!("{key}: one of image, video, music, helper"))
}

fn sigma_list(s: &str) -> Result<Vec<f32>> {
    let v = s
        .split(',')
        .map(|x| x.trim().parse::<f32>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("--sigmas: numbers, comma-separated")?;
    ensure!(v.len() > 1 && v.windows(2).all(|w| w[0] >= w[1]), "--sigmas: at least two, high to low");
    Ok(v)
}

fn sets(runner: &Runner, cmd: SetsCmd) -> Result<()> {
    use artlab_core::settings::{FastWay, Source};
    use artlab_pipeline::catalog::{Check, Resolved};
    let mut s = runner.settings();
    let find = |s: &Settings, model: SetModel, name: &str| -> Result<usize> {
        let sets = s.model_sets.get(model);
        sets.sets.iter().position(|x| x.name.eq_ignore_ascii_case(name)).with_context(|| {
            format!(
                "{} has no set called {name}: {}",
                model.label(),
                sets.sets.iter().map(|s| s.name.as_str()).collect::<Vec<_>>().join(", ")
            )
        })
    };
    match cmd {
        SetsCmd::List => {
            let r = Resolved::new(&s);
            println!("Model folders: {}", r.model_folders.iter().map(|f| f.display().to_string()).collect::<Vec<_>>().join(", "));
            for model in SetModel::ALL {
                let sets = s.model_sets.get(model);
                println!("{} ({}, {})", model.label(), model.studio(), model.key());
                for set in &sets.sets {
                    let recipe = sets.recipe(model, set);
                    let mark = if set.name == sets.in_use { "●" } else { "○" };
                    let mut line = format!("  {mark} {}", set.name);
                    if model == SetModel::Helper {
                        line += &format!("  · {}", recipe.helper.summary());
                    } else if model.has_recipe() {
                        let st = &recipe.standard;
                        line += &format!(
                            "  · Standard {} steps{}{}",
                            st.run_steps().unwrap_or(0),
                            st.guidance.map(|g| format!(", guidance {g}")).unwrap_or_default(),
                            st.shift.map(|g| format!(", shift {g}")).unwrap_or_default()
                        );
                        if model.has_fast() {
                            line += &format!("  · {}", recipe.fast_summary(model));
                        }
                    }
                    println!("{line}");
                    for f in r.role_files(model, set) {
                        let from = if f.as_default { "as Default".to_string() } else { f.source.label().to_lowercase() };
                        let (mark, what) = match &f.check {
                            Check::Ok(t) => ("✓", t.clone()),
                            Check::Warn(t) => ("!", t.clone()),
                            Check::Missing(t) => ("✗", t.clone()),
                        };
                        let file = f.path.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
                        println!("      {:<20} {:<18} {mark} {file}  ({what})", f.role.label, from);
                    }
                    if let Some(d) = sets.lora_dir(set) {
                        println!("      {:<20} {}", "LoRA folder", d.display());
                    }
                }
            }
            return Ok(());
        }
        SetsCmd::New { model, name } => {
            let m = set_model(&model)?;
            let sets = s.model_sets.get_mut(m);
            let i = sets.add(&name);
            println!("{}: new set {} (as Default until you change it)", m.label(), sets.sets[i].name);
        }
        SetsCmd::File { model, set, role, path } => {
            let m = set_model(&model)?;
            let i = find(&s, m, &set)?;
            let r = m
                .role(&role)
                .with_context(|| format!("{role}: one of {}", m.roles().iter().map(|r| r.key).collect::<Vec<_>>().join(", ")))?;
            let src = match path.as_str() {
                "default" => None,
                "download" => Some(Source::Download),
                "auto" | "folder" => {
                    ensure!(m.can_find(), "artlab doesn't look for {}'s files by itself", m.label());
                    Some(Source::Folder)
                }
                p => {
                    let p = std::path::absolute(p)?;
                    match artlab_pipeline::catalog::check_file(m, r.key, &p) {
                        Check::Missing(why) => bail!("{}: {why}", p.display()),
                        Check::Warn(why) => println!("note: {why}"),
                        Check::Ok(_) => {}
                    }
                    Some(Source::File(p))
                }
            };
            let set = &mut s.model_sets.get_mut(m).sets[i];
            match src {
                Some(src) => {
                    set.files.insert(r.key.into(), src);
                }
                None => {
                    set.files.remove(r.key);
                }
            }
            println!("{} › {} › {}: set", m.label(), set.name, r.label);
        }
        SetsCmd::Recipe {
            model,
            set,
            steps,
            edit_steps,
            guidance,
            shift,
            sigmas,
            fast,
            fast_steps,
            fast_guidance,
            fast_shift,
            fast_sigmas,
            lora_dir,
            thinking,
            effort,
            thinking_budget,
            context,
            reset,
        } => {
            use artlab_core::settings::{ThinkingBudget, ThinkingEffort};
            let m = set_model(&model)?;
            let has_fast_flag =
                fast.is_some() || fast_steps.is_some() || fast_guidance.is_some() || fast_shift.is_some() || fast_sigmas.is_some();
            let has_draw_flag = steps.is_some()
                || edit_steps.is_some()
                || guidance.is_some()
                || shift.is_some()
                || sigmas.is_some()
                || has_fast_flag
                || lora_dir.is_some();
            let has_helper_flag = thinking.is_some() || effort.is_some() || thinking_budget.is_some() || context.is_some();
            if has_helper_flag {
                ensure!(m == SetModel::Helper, "--thinking, --effort, --thinking-budget and --context are only for the prompt helper");
            }
            if has_draw_flag {
                ensure!(m != SetModel::Helper, "Prompt helper sets take --thinking, --effort, --thinking-budget and --context");
            }
            if has_fast_flag {
                ensure!(m.has_fast(), "{} has no Fast", m.label());
            }
            for (flag, v) in [("--steps", steps), ("--edit-steps", edit_steps), ("--fast-steps", fast_steps)] {
                if let Some(n) = v {
                    ensure!(n > 0, "{flag} must be at least 1");
                }
            }
            for (flag, v) in
                [("--guidance", guidance), ("--shift", shift), ("--fast-guidance", fast_guidance), ("--fast-shift", fast_shift)]
            {
                if let Some(x) = v {
                    ensure!(x.is_finite() && x >= 0.0, "{flag} must be a non-negative finite number");
                }
            }
            let thinking_val = thinking
                .as_deref()
                .map(|v| match v.trim().to_ascii_lowercase().as_str() {
                    "on" | "true" | "yes" | "1" => Ok(true),
                    "off" | "false" | "no" | "0" => Ok(false),
                    _ => bail!("--thinking: use `on` or `off`"),
                })
                .transpose()?;
            let effort_val = effort
                .as_deref()
                .map(|v| {
                    ThinkingEffort::parse(v).with_context(|| format!("--effort {v}: use auto, minimal, low, medium, high, xhigh or max"))
                })
                .transpose()?;
            let budget_val = thinking_budget
                .as_deref()
                .map(|v| {
                    ThinkingBudget::parse(v)
                        .with_context(|| format!("--thinking-budget {v}: use `unlimited` or a non-negative token count"))
                })
                .transpose()?;
            if let Some(c) = context {
                ensure!(c >= 2_048, "--context must be at least 2048");
            }
            let i = find(&s, m, &set)?;
            let set = &mut s.model_sets.get_mut(m).sets[i];
            if reset {
                set.recipe = Default::default();
            }
            let rec = &mut set.recipe;
            rec.standard.steps = steps.or(rec.standard.steps);
            rec.standard.edit_steps = edit_steps.or(rec.standard.edit_steps);
            rec.standard.guidance = guidance.or(rec.standard.guidance);
            rec.standard.shift = shift.or(rec.standard.shift);
            if let Some(v) = sigmas {
                rec.standard.sigmas = if v == "none" { None } else { Some(sigma_list(&v)?) };
            }
            if let Some(f) = fast {
                rec.fast.way = Some(match f.as_str() {
                    "turbo" => FastWay::Turbo,
                    "builtin" | "built-in" | "built_in" => FastWay::BuiltIn,
                    other => {
                        let rest = other.strip_prefix("lora:").context("--fast turbo, builtin or lora:FILE:STRENGTH")?;
                        let (file, k) = rest.rsplit_once(':').unwrap_or((rest, "1"));
                        let file = std::path::absolute(file)?;
                        ensure!(file.is_file(), "{} isn't there", file.display());
                        let strength: f32 = k.parse().context("--fast lora:FILE:STRENGTH")?;
                        ensure!(strength.is_finite(), "--fast lora strength must be finite");
                        FastWay::Lora { file, strength }
                    }
                });
            }
            rec.fast.draw.steps = fast_steps.or(rec.fast.draw.steps);
            rec.fast.draw.guidance = fast_guidance.or(rec.fast.draw.guidance);
            rec.fast.draw.shift = fast_shift.or(rec.fast.draw.shift);
            if let Some(v) = fast_sigmas {
                rec.fast.draw.sigmas = if v == "none" { None } else { Some(sigma_list(&v)?) };
            }
            if let Some(d) = lora_dir {
                set.lora_dir = (d.as_os_str() != "none").then(|| std::path::absolute(d)).transpose()?;
            }
            rec.helper.thinking = thinking_val.or(rec.helper.thinking);
            rec.helper.effort = effort_val.or(rec.helper.effort);
            rec.helper.thinking_budget = budget_val.or(rec.helper.thinking_budget);
            rec.helper.context = context.or(rec.helper.context);
            let name = set.name.clone();
            let sets = s.model_sets.get(m);
            let full = sets.recipe(m, sets.get(&name).unwrap());
            if m == SetModel::Helper {
                println!("{} › {name}: {}", m.label(), full.helper.summary());
            } else {
                println!(
                    "{} › {name}: Standard {} steps{}",
                    m.label(),
                    full.standard.run_steps().unwrap_or(0),
                    if m.has_fast() { format!(" · {}", full.fast_summary(m)) } else { String::new() }
                );
            }
        }
        SetsCmd::Use { model, set } => {
            let m = set_model(&model)?;
            let i = find(&s, m, &set)?;
            let sets = s.model_sets.get_mut(m);
            sets.in_use = sets.sets[i].name.clone();
            println!("{} uses {}", m.studio(), sets.in_use);
        }
        SetsCmd::Rename { model, set, name } => {
            let m = set_model(&model)?;
            let i = find(&s, m, &set)?;
            s.model_sets.get_mut(m).rename(i, &name).map_err(anyhow::Error::msg)?;
        }
        SetsCmd::Delete { model, set } => {
            let m = set_model(&model)?;
            let i = find(&s, m, &set)?;
            ensure!(s.model_sets.get_mut(m).delete(i), "Default can't be deleted");
        }
    }
    s.model_sets.normalize();
    runner.save_settings(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn clap_rejects_conflicting_model_flags_and_invalid_upscale() {
        // Conflicting model mode flags are rejected at parse time.
        assert!(Args::try_parse_from(["artlab", "run", "a1", "model", "--hero", "--refine"]).is_err());
        assert!(Args::try_parse_from(["artlab", "run", "a1", "model", "--refine", "1024", "--retexture", "512"]).is_err());
        assert!(Args::try_parse_from(["artlab", "run", "a1", "model", "--refine", "1024", "--res", "512"]).is_err());
        assert!(Args::try_parse_from(["artlab", "run", "a1", "model", "--retexture", "512", "--res", "1024"]).is_err());
        assert!(Args::try_parse_from(["artlab", "run", "a1", "model", "--hero", "--retexture"]).is_err());

        // --upscale accepts only 2 or 4 (rejects 3).
        assert!(Args::try_parse_from(["artlab", "run", "a1", "picture", "--upscale", "3"]).is_err());
        assert!(Args::try_parse_from(["artlab", "run", "a1", "picture", "--upscale", "2"]).is_ok());
        assert!(Args::try_parse_from(["artlab", "run", "a1", "picture", "--upscale", "4"]).is_ok());

        // Merge and split argument validation.
        assert!(Args::try_parse_from(["artlab", "merge", "target"]).is_err());
        assert!(Args::try_parse_from(["artlab", "merge", "target", "src1", "src2"]).is_ok());
        assert!(Args::try_parse_from(["artlab", "split", "a1", "2", "3", "--name", "Favs"]).is_ok());
        assert!(Args::try_parse_from(["artlab", "split", "a1", "--all"]).is_ok());
        assert!(Args::try_parse_from(["artlab", "split", "a1", "2", "--into", "other"]).is_ok());
        assert!(Args::try_parse_from(["artlab", "split", "a1", "2", "--all"]).is_err());
        assert!(Args::try_parse_from(["artlab", "split", "a1", "--all", "--name", "x"]).is_err());
        assert!(Args::try_parse_from(["artlab", "split", "a1", "2", "--into", "b", "--name", "x"]).is_err());

        // Helper set recipe flags.
        assert!(
            Args::try_parse_from([
                "artlab",
                "sets",
                "recipe",
                "helper",
                "Glimmer",
                "--thinking",
                "on",
                "--effort",
                "low",
                "--thinking-budget",
                "4096",
                "--context",
                "32768",
            ])
            .is_ok()
        );
    }

    #[test]
    fn prop_sheet_game_args_preserve_sheet_defaults() {
        let s = Settings::default();
        let sheet = artlab_pipeline::sheet_options(&s);
        let args = GameArgs {
            kind: None,
            triangles: None,
            texture: None,
            height: Some(0.5),
            no_surface_maps: false,
            no_lods: false,
            no_pixel_match: false,
            remesher: None,
        };
        let opts = args.options(&s, Want::Props).unwrap();
        assert_eq!(opts.triangles, sheet.triangles);
        assert_eq!(opts.texture, sheet.texture);
        assert!((opts.height_m - 0.5).abs() < 1e-6);
    }

    #[test]
    fn helpers_produce_valid_json_and_absolute_paths() {
        let s = Settings::default();
        let json = serde_json_pretty(&s);
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        assert!(parsed.is_object());

        let (slot, p) = parse_own("left=relative/photo.png").unwrap();
        assert_eq!(slot, artlab_pipeline::ViewSlot::Left);
        assert!(p.is_absolute(), "expected absolute path, got {}", p.display());
    }
}
