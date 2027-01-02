//! Persons, animals and objects of one picture as pictures of their own (docs/image-studio.md#extract). [`find`] looks for
//! them with SAM 3 and makes nothing; [`run`] makes a picture asset of each chosen one, and on request completes what was
//! hidden and draws the scene without them (both with Qwen-Image 2.1's Edit).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use artlab_core::plan::{Have, Step, Want};
use artlab_core::provenance::{FileRef, ModelFile, Record};
use artlab_core::settings::SetModel;
use artlab_core::{Asset, AssetId, Library, Settings, StepState};
use artlab_engines::catalog::{BEN3, Resolved, SAM3, SAM3_ENGINE};
use artlab_engines::llama::{Ask, Session};
use artlab_engines::process::Cancelled;
pub use artlab_engines::sam3::Click;
use artlab_engines::sam3::{self, Question};
use artlab_engines::{Progress, ben3};
use artlab_geo::extract::{self as geo, Box2};
use image::{GrayImage, Luma, RgbaImage};
use tokio_util::sync::CancellationToken;

use super::image_studio::{self, EditWay, ImageJob, ImageTool, Studio, Transparency};
use super::{On, ready, weights_ready};

/// What to look for.
#[derive(Debug, Clone, PartialEq)]
pub enum Look {
    /// Whatever is in the picture: the prompt helper names it, SAM 3 finds it by those names.
    Everything,
    /// Every instance of each of these.
    Words(Vec<String>),
    /// The one thing at these clicks (in the picture's pixels). After a single click other readings of it follow: a man is
    /// also his shirt.
    Clicks(Vec<Click>),
    /// The one thing in this box: left, top, right, bottom.
    Box([f32; 4]),
}

#[derive(Debug, Clone, PartialEq)]
pub struct FindJob {
    pub source: PathBuf,
    pub look: Look,
}

/// Something found in a picture.
#[derive(Debug, Clone, PartialEq)]
pub struct Thing {
    /// "dog", or "dog 2" when there are several.
    pub name: String,
    /// SAM 3's mask: 288 × 288 cells over the whole picture, 128 and up inside. A work file, gone after a day.
    pub mask: PathBuf,
    /// It alone, small, to recognise it by. A work file as well.
    pub small: PathBuf,
    pub score: f32,
    /// Where it is, in the picture's pixels.
    pub area: Box2,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Finds {
    pub things: Vec<Thing>,
    /// The words nothing was found for.
    pub missing: Vec<String>,
    pub seconds: f32,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ExtractJob {
    pub source: PathBuf,
    pub things: Vec<Thing>,
    /// Also draw what was hidden or cut off, as a second version of each picture.
    pub complete: bool,
    /// Also make the scene without the things.
    pub background: bool,
    /// What lies behind them, for the background; empty: the prompt helper looks.
    pub behind: String,
    /// Draw both Fast (docs/setup-and-models.md#model-sets).
    pub turbo: bool,
    pub seed: Option<u64>,
    /// The Qwen-Image 2.1 set; None: the one in use.
    pub set: Option<String>,
    /// Boards the new pictures go on.
    pub boards: Vec<String>,
}

impl ExtractJob {
    pub fn draws(&self) -> bool {
        self.complete || self.background
    }
}

/// Two masks sharing this much are one thing found under two names.
const SAME: f32 = 0.7;

/// The most that is listed.
const MOST: usize = 60;

/// The biggest reading of a click is the whole thing, unless the model doubts it more than this: the whole man for his shirt
/// has 0.31, a dog's half with the ball in its mouth 0.17 (docs/image-studio.md#extract).
const WHOLE: f32 = 0.3;

/// Looking for everything, what takes less than this share of the picture is left out, and what a kind has more of: single
/// grapes of a stall. Asked for by name they are found.
const SMALL: f32 = 0.004;
const OF_A_KIND: usize = 8;

/// The longer side of a found thing's small picture.
const SMALL_SIDE: u32 = 96;

/// The most names the helper is asked for.
const NAMES: usize = 14;

/// What a clicked thing is called.
pub const UNNAMED: &str = "thing";

const BEHIND: &str = "You describe the background of a picture, for somebody who paints over what stands in front of it.";

const LIST: &str = "You name what is in a picture, so that each thing can be cut out of it.";

fn list_ask() -> String {
    format!(
        "Which kinds of persons, animals and objects in this picture might someone want as a picture of their own? Name each kind once, in \
         English, one to three plain words in the singular, the most important first, at most {NAMES}. Tell persons apart when they look \
         different (\"woman in red\", \"boy\"). Leave out the ground, sky, walls and other background, and parts of things. Write one name \
         per line and nothing else."
    )
}

/// The names in the helper's answer.
fn names(answer: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for l in answer.lines() {
        let l = l.trim_start_matches(|c: char| c.is_ascii_digit() || "-*•.) ".contains(c)).trim_end_matches(['.', ',', ' ', '*']);
        let l = l.trim_matches('"').to_lowercase();
        // A sentence isn't a name.
        if !l.is_empty() && l.split_whitespace().count() <= 5 && !l.ends_with(':') && !out.contains(&l) {
            out.push(l);
        }
    }
    out.truncate(NAMES);
    out
}

struct Seen {
    name: String,
    file: PathBuf,
    small: PathBuf,
    cells: GrayImage,
    score: f32,
    bounds: Box2,
}

/// One entry per thing: found under two names, the surer one stays. In the order of the names, from left to right,
/// numbered where a name has several.
fn sorted(found: Vec<Seen>, w: u32, h: u32) -> Vec<Thing> {
    let mut kept: Vec<Seen> = Vec::new();
    let mut order: Vec<String> = Vec::new();
    for f in found {
        if !order.contains(&f.name) {
            order.push(f.name.clone());
        }
        match kept.iter().position(|k| geo::overlap(&k.cells, &f.cells) > SAME) {
            Some(i) if kept[i].score >= f.score => {}
            Some(i) => kept[i] = f,
            None => kept.push(f),
        }
    }
    let at = |n: &str| order.iter().position(|o| o == n).unwrap_or(usize::MAX);
    kept.sort_by_key(|k| (at(&k.name), k.bounds[0] + k.bounds[2]));
    kept.truncate(MOST);
    (0..kept.len())
        .map(|i| {
            let k = &kept[i];
            let of = |s: &[Seen]| s.iter().filter(|o| o.name == k.name).count();
            let name = if of(&kept) > 1 { format!("{} {}", k.name, of(&kept[..=i])) } else { k.name.clone() };
            thing(name, k, w, h)
        })
        .collect()
}

fn share(b: &Box2) -> f32 {
    ((b[2] - b[0]) * (b[3] - b[1])) as f32 / (geo::MASK_CELLS * geo::MASK_CELLS) as f32
}

/// What is worth listing when nobody asked for it by name.
fn big_ones(mut found: Vec<Seen>) -> Vec<Seen> {
    found.retain(|f| share(&f.bounds) >= SMALL);
    let all: Vec<(String, f32)> = found.iter().map(|f| (f.name.clone(), share(&f.bounds))).collect();
    found.retain(|f| all.iter().filter(|(n, s)| *n == f.name && *s > share(&f.bounds)).count() < OF_A_KIND);
    found
}

/// The readings of a click (the biggest first): the likely one, then the others.
fn readings(mut found: Vec<Seen>) -> Vec<Seen> {
    if let Some(i) = found.iter().position(|f| f.score >= WHOLE) {
        let likely = found.remove(i);
        found.insert(0, likely);
    }
    let mut out: Vec<Seen> = Vec::new();
    for f in found {
        if !out.iter().any(|o| geo::overlap(&o.cells, &f.cells) > 0.9) {
            out.push(f);
        }
    }
    out
}

fn thing(name: String, s: &Seen, w: u32, h: u32) -> Thing {
    let cells = geo::MASK_CELLS;
    let [x0, y0, x1, y1] = s.bounds;
    let area = [x0 * w / cells, y0 * h / cells, (x1 * w).div_ceil(cells), (y1 * h).div_ceil(cells)];
    Thing { name, mask: s.file.clone(), small: s.small.clone(), score: s.score, area }
}

/// Whether SAM 3 can run: the engine and its model.
pub fn installed(r: &Resolved) -> Result<()> {
    ready(&r.sam3, SAM3_ENGINE.label)?;
    weights_ready(&SAM3, &r.models_dir)
}

/// A folder of its own for each search (the studio and the command line may look at the same time); those of yesterday go.
fn work_dir(lib: &Library) -> Result<PathBuf> {
    let all = lib.extract_work();
    let day = std::time::Duration::from_secs(24 * 3600);
    for e in std::fs::read_dir(&all).into_iter().flatten().flatten() {
        if e.metadata().and_then(|m| m.modified()).is_ok_and(|t| t.elapsed().is_ok_and(|a| a > day)) {
            std::fs::remove_dir_all(e.path()).ok();
        }
    }
    let dir = all.join(format!("{}-{:08x}", chrono::Local::now().format("%Y%m%d-%H%M%S"), rand::random::<u32>()));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// One question to the prompt helper about `picture`.
#[allow(clippy::too_many_arguments)]
async fn ask_helper(
    r: &Resolved,
    picture: &Path,
    dir: &Path,
    log: &Path,
    system: &str,
    text: String,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<String> {
    let model = r.helper(None).context("Find everything needs the prompt helper (Setup). Or say what to look for.")?;
    ensure!(model.mmproj.is_some(), "Looking at a picture needs the prompt helper's vision file (mmproj). Open Setup to install it.");
    on(Progress::new("Looking at the picture", None));
    let helper = r.recipe(SetModel::Helper).helper;
    let ask = Ask {
        system: system.into(),
        text,
        pictures: vec![super::words::small_copy(picture, dir, 0)?],
        temperature: 0.2,
        seed: Some(1),
        ..Default::default()
    }
    .with_helper(250, &helper);
    let session = Session::start(&r.llama_server, &model, log, on, cancel).await?;
    let answer = session.ask(&ask, on, cancel).await;
    session.stop().await;
    Ok(super::words::plain(&answer?.text))
}

/// Look for things in a picture.
pub async fn find(r: &Resolved, lib: &Library, job: &FindJob, on: On<'_>, cancel: &CancellationToken) -> Result<Finds> {
    let started = std::time::Instant::now();
    installed(r)?;
    let img = artlab_geo::picture::open(&job.source).with_context(|| format!("reading {}", job.source.display()))?;
    let (w, h) = (img.width(), img.height());
    let dir = work_dir(lib)?;
    // SAM 3 sees no transparency, and reads neither WebP nor a phone's sideways photo.
    let png = dir.join("picture.png");
    artlab_geo::brush::opaque(&img).save(&png)?;
    let words = match &job.look {
        Look::Everything => {
            let names = names(&ask_helper(r, &png, &dir, &lib.logs().join("llama.log"), LIST, list_ask(), on, cancel).await?);
            ensure!(!names.is_empty(), "The helper named nothing in this picture. Say what to look for.");
            names
        }
        Look::Words(w) => {
            let w: Vec<String> = w.iter().map(|w| w.trim().to_string()).filter(|w| !w.is_empty()).collect();
            ensure!(!w.is_empty(), "Say what to look for.");
            w
        }
        _ => vec![],
    };
    let questions: Vec<Question> = match &job.look {
        Look::Clicks(c) => vec![Question::Clicks(c.clone())],
        Look::Box(b) => vec![Question::Box(*b)],
        _ => words.iter().cloned().map(Question::Words).collect(),
    };
    on(Progress::new("Looking for things", None));
    let n = questions.len();
    let looking = |i: usize| match words.get(i) {
        Some(w) => Progress::new(format!("Looking for {w}"), Some(i as f32 / n as f32)),
        None => Progress::new("Looking", None),
    };
    let answers = sam3::ask(r, &png, &questions, &dir, &lib.logs().join("sam3.log"), |i| on(looking(i)), cancel).await?;
    let (mut seen, mut missing) = (vec![], vec![]);
    let rgba = img.to_rgba8();
    for (i, found) in answers.into_iter().enumerate() {
        let name = words.get(i).cloned().unwrap_or_else(|| UNNAMED.into());
        let before = seen.len();
        for f in found {
            let cells = image::open(&f.mask).with_context(|| format!("reading {}", f.mask.display()))?.to_luma8();
            if let Some(bounds) = geo::bounds(&cells) {
                let small = f.mask.with_extension("small.png");
                if let Some(s) = geo::small(&rgba, &cells, SMALL_SIDE) {
                    s.save(&small)?;
                }
                seen.push(Seen { name: name.clone(), file: f.mask, small, cells, score: f.score, bounds });
            }
        }
        // What the helper named and SAM 3 doesn't see isn't worth telling.
        if seen.len() == before && matches!(job.look, Look::Words(_)) {
            missing.push(name);
        }
    }
    let things = match &job.look {
        Look::Clicks(_) | Look::Box(_) => readings(seen).iter().map(|s| thing(s.name.clone(), s, w, h)).collect(),
        Look::Everything => sorted(big_ones(seen), w, h),
        Look::Words(_) => sorted(seen, w, h),
    };
    let seconds = started.elapsed().as_secs_f32();
    tracing::info!("found {} things for {n} questions in {seconds:.1} s", things.len());
    Ok(Finds { things, missing, seconds })
}

/// BEN3's outline of a crop, when BEN3 is there.
async fn outline(
    r: &Resolved,
    lib: &Library,
    asset: &Asset,
    crop: &Path,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<Option<GrayImage>> {
    if !r.trellis_cli.is_file() || !BEN3.missing(&r.models_dir).is_empty() || !ben3::missing_gguf(&r.models_dir).is_empty() {
        return Ok(None);
    }
    let out = crop.with_file_name("extract-matte.png");
    match image_studio::matte(r, lib, asset, crop, &out, on, cancel).await {
        Ok(()) => {
            let m = image::open(&out)?.to_rgba8();
            Ok(Some(GrayImage::from_fn(m.width(), m.height(), |x, y| Luma([m.get_pixel(x, y).0[3]]))))
        }
        Err(e) if e.downcast_ref::<Cancelled>().is_some() => Err(e),
        // The mask's own line is still there.
        Err(e) => {
            tracing::warn!("BEN3 gave no outline: {e:#}");
            Ok(None)
        }
    }
}

/// One thing as a new picture asset, transparent around it.
async fn take_out(
    r: &Resolved,
    lib: &Library,
    job: &ExtractJob,
    pic: &RgbaImage,
    thing: &Thing,
    on: On<'_>,
    cancel: &CancellationToken,
) -> Result<Asset> {
    let started = std::time::Instant::now();
    let cells = image::open(&thing.mask).context("What was found is gone. Look for it again.")?.to_luma8();
    let (w, h) = pic.dimensions();
    let mask = geo::enlarged(&cells, w, h);
    let found = geo::bounds(&mask).with_context(|| format!("Nothing is left of {}", thing.name))?;
    let cell = w.max(h) as f32 / geo::MASK_CELLS as f32;
    // Room around it: BEN3 needs to see background beside the thing, and the mask may end a cell or two too early.
    let pad = ((found[2] - found[0]).max(found[3] - found[1]) as f32 * 0.1).max(cell * 4.0) as u32;
    let [x0, y0, x1, y1] = geo::grown(found, pad, w, h);
    let crop = image::imageops::crop_imm(pic, x0, y0, x1 - x0, y1 - y0).to_image();
    let mask = image::imageops::crop_imm(&mask, x0, y0, x1 - x0, y1 - y0).to_image();

    let mut asset = lib.create(Have::Picture, Want::Picture, &thing.name, "", job.seed.unwrap_or(0), vec![Step::Picture])?;
    let made = async {
        if !job.boards.is_empty() {
            asset.boards = job.boards.clone();
            lib.save(&asset)?;
        }
        let file = super::work_dir(lib, &asset)?.join("extract-crop.png");
        crop.save(&file)?;
        let matte = outline(r, lib, &asset, &file, on, cancel).await?;
        let out = geo::lift(&crop, &geo::fit(&mask, matte.as_ref(), cell));
        let out = geo::cropped(&out, 0.04).with_context(|| format!("Nothing is left of {}", thing.name))?;
        let rel = lib.next_version_path(&asset, Step::Picture, ".png");
        let to = lib.abs(&asset, &rel);
        out.save(&to)?;
        let mut keys = vec!["sam3", "sam3.cpp"];
        if matte.is_some() {
            keys.extend(["ben3", "pixal3d.cpp"]);
        }
        let settings = serde_json::json!({
            "tool": "extract", "typed": thing.name, "score": thing.score, "area": thing.area,
            "width": out.width(), "height": out.height(), "outline": if matte.is_some() { "BEN3" } else { "SAM 3" },
        });
        let mut rec = Record::new("picture", "sam3.cpp sam3-cli", FileRef::of(&to)?, &keys, settings);
        rec.engine_version = Some(SAM3_ENGINE.version.into());
        rec.models.push(ModelFile { role: "segmentation".into(), file: sam3::weights(r).display().to_string(), sha256: None });
        rec.inputs.push(FileRef::of(&job.source)?);
        rec.inherit_licences(&job.source);
        rec.seconds = Some(started.elapsed().as_secs_f64());
        rec.write()?;
        lib.set_step(&mut asset, Step::Picture, StepState::Done, Some(rel), rec.seconds)
    }
    .await;
    match made {
        Ok(()) => Ok(asset),
        Err(e) => Err(failed(lib, &mut asset, e)),
    }
}

/// Leave an asset that got no picture marked as such.
fn failed(lib: &Library, asset: &mut Asset, e: anyhow::Error) -> anyhow::Error {
    let state = if e.downcast_ref::<Cancelled>().is_some() { StepState::Cancelled } else { StepState::Failed(format!("{e:#}")) };
    let has = lib.load(&asset.id).is_ok_and(|a| a.current(Step::Picture).is_some());
    lib.set_step(asset, Step::Picture, if has { StepState::Done } else { state }, None, None).ok();
    e
}

/// The Edit both extras are drawn with.
fn edit(r: &Resolved, job: &ExtractJob, source: PathBuf, prompt: String, typed: &str) -> ImageJob {
    let standard = r.with_set(SetModel::QwenImage, job.set.as_deref()).recipe(SetModel::QwenImage).standard;
    ImageJob {
        tool: ImageTool::Edit,
        prompt,
        typed: typed.into(),
        source: Some(source),
        steps: standard.edit_steps.unwrap_or(image_studio::EDIT_STEPS),
        cfg_scale: standard.guidance.unwrap_or(image_studio::CFG_SCALE),
        seed: job.seed,
        turbo: job.turbo,
        set: job.set.clone(),
        ..Default::default()
    }
}

/// "dog 2" is a dog.
fn kind(name: &str) -> &str {
    name.trim_end_matches(|c: char| c.is_ascii_digit()).trim_end()
}

/// The whole thing is asked for, not "only the missing parts": then the model filled gaps and stopped at the old outline. Called a
/// "cut-out", it came back on purple.
fn complete_prompt(name: &str) -> String {
    let k = kind(name);
    let (this, whole) =
        if k == UNNAMED { ("what is shown here".into(), "it whole".into()) } else { (format!("this {k}"), format!("the whole {k}")) };
    format!(
        "Something stood in front of {this}, so large parts are missing. Show {whole}, complete from top to bottom and from side to side, \
         with every part that belongs to it, also the hidden ones: the full body with all its limbs, if it has one. It fits into the picture \
         with space on every side. What is already there stays the same, in the same pose, and the \
         new parts have its materials, details and colours. Plain light grey background."
    )
}

/// What to call it when it is to go: "the fox with a satchel" left the fox and took the satchel. The outline says which one is meant.
fn bare(name: &str) -> &str {
    let k = kind(name);
    k.split_once(" with ").map_or(k, |(it, _)| it.trim())
}

/// "the dog, the ball and the man", each kind once. None when nobody named them.
fn named(things: &[Thing]) -> Option<String> {
    let mut names: Vec<String> = Vec::new();
    for t in things {
        let k = bare(&t.name);
        let several = things.iter().filter(|o| bare(&o.name) == k).count() > 1;
        let n = if several { format!("every {k}") } else { format!("the {k}") };
        if k != UNNAMED && !names.contains(&n) {
            names.push(n);
        }
    }
    match names.as_slice() {
        [] => None,
        [one] => Some(one.clone()),
        [most @ .., last] => Some(format!("{} and {last}", most.join(", "))),
    }
}

/// The things have to be named: asked to remove "everything inside the outlines", the model removed the outlines. What lies
/// behind them (`behind`) keeps the filled place from getting smooth.
fn empty_prompt(things: &[Thing], behind: &str) -> String {
    let what = named(things).unwrap_or_else(|| "what stands".into());
    let behind = match behind.trim().trim_end_matches('.') {
        "" => "The scene behind continues there, in the same sharp detail.".to_string(),
        b => format!("Behind it continues, in the same sharp detail: {b}."),
    };
    format!("Remove {what} inside the red outlines, with all shadows. {behind}")
}

fn behind_ask(things: &[Thing]) -> String {
    format!(
        "Imagine this picture without {}. In one plain sentence of at most 30 words, say what is seen in that place then: the ground and the \
         surroundings directly behind, with their texture, unevenness, colour and light. Only what is really around there; name nothing that \
         was removed. Write only the sentence.",
        named(things).unwrap_or_else(|| "the main thing in it".into())
    )
}

/// Make the pictures. `made` hears of every asset as soon as it has a new picture.
#[allow(clippy::too_many_arguments)]
pub async fn run(
    studio: &mut Studio,
    r: &Resolved,
    s: &Settings,
    lib: &Library,
    job: &ExtractJob,
    on: On<'_>,
    on_preview: &mut (dyn FnMut(u32, Vec<u8>) + Send),
    made: &mut (dyn FnMut(&AssetId) + Send),
    cancel: &CancellationToken,
) -> Result<Vec<AssetId>> {
    ensure!(!job.things.is_empty(), "Pick what to take out first.");
    let pic = artlab_geo::picture::open(&job.source).with_context(|| format!("reading {}", job.source.display()))?.to_rgba8();
    let n = job.things.len();
    let mut assets = Vec::new();
    for (i, t) in job.things.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(Cancelled.into());
        }
        let phase = if n > 1 { format!("Taking out {} ({} of {n})", t.name, i + 1) } else { format!("Taking out {}", t.name) };
        on(Progress::new(phase.clone(), Some(i as f32 / n as f32)));
        let mut inner = |_: Progress| on(Progress::new(phase.clone(), Some((i as f32 + 0.5) / n as f32)));
        let a = take_out(r, lib, job, &pic, t, &mut inner, cancel).await?;
        made(&a.id);
        assets.push(a);
    }
    if job.complete {
        for (a, t) in assets.iter_mut().zip(&job.things) {
            let source = lib.abs(a, a.current(Step::Picture).context("the picture is gone")?);
            let e = ImageJob {
                transparent: Transparency::CutOut,
                way: EditWay::Complete(geo::at_the_edge(t.area, pic.width(), pic.height())),
                keep_outside: false,
                ..edit(r, job, source, complete_prompt(&t.name), &t.name)
            };
            let phase = format!("Completing {}", t.name);
            let mut inner = |p: Progress| on(Progress { phase: phase.clone(), ..p });
            image_studio::run(studio, r, s, lib, a, &e, &mut inner, on_preview, cancel).await?;
            made(&a.id);
        }
    }
    let mut ids: Vec<AssetId> = assets.into_iter().map(|a| a.id).collect();
    if job.background {
        let mut a = lib.create(Have::Picture, Want::Picture, "Background", "", job.seed.unwrap_or(0), vec![Step::Picture])?;
        let drawn = async {
            a.boards = job.boards.clone();
            lib.save(&a)?;
            let cells = job
                .things
                .iter()
                .map(|t| Ok(image::open(&t.mask).context("What was found is gone. Look for it again.")?.to_luma8()))
                .collect::<Result<Vec<_>>>()?;
            let work = super::work_dir(lib, &a)?;
            let marks = work.join("extract-outlines.png");
            geo::outlines(&cells, pic.width(), pic.height()).save(&marks)?;
            let mut behind = job.behind.clone();
            if behind.trim().is_empty() && r.helper(None).is_some_and(|h| h.mmproj.is_some()) && r.llama_server.is_file() {
                let log = lib.logs().join("llama.log");
                let mut quiet = |_: Progress| on(Progress::new("Looking at the background", None));
                match ask_helper(r, &job.source, &work, &log, BEHIND, behind_ask(&job.things), &mut quiet, cancel).await {
                    Ok(b) => behind = b.lines().next().unwrap_or_default().to_string(),
                    Err(e) if e.downcast_ref::<Cancelled>().is_some() => return Err(e),
                    Err(e) => tracing::warn!("the helper didn't say what is behind: {e:#}"),
                }
            }
            let mut e = ImageJob {
                marks: Some(marks),
                way: EditWay::Empty(cells.clone()),
                keep_outside: true,
                seed: Some(job.seed.unwrap_or_else(|| rand::random::<u32>() as u64 % 1_000_000)),
                ..edit(r, job, job.source.clone(), empty_prompt(&job.things, &behind), "Background")
            };
            let mut inner = |p: Progress| on(Progress { phase: "Drawing the background".into(), ..p });
            for last in [false, true] {
                let made = image_studio::run(studio, r, s, lib, &a, &e, &mut inner, on_preview, cancel).await?;
                a = lib.load(&a.id)?;
                let now = image::open(lib.abs(&a, made.last().context("no picture was drawn")?))?.to_rgba8();
                if geo::gone(&cells, &pic, &now) {
                    break;
                }
                // A white cat in snow looks alike before and after: only once more, and the person judges.
                if last {
                    tracing::warn!("something may still stand in the background picture");
                }
                e.seed = e.seed.map(|n| n + 1);
            }
            anyhow::Ok(())
        }
        .await;
        if let Err(e) = drawn {
            return Err(failed(lib, &mut a, e));
        }
        made(&a.id);
        ids.push(a.id);
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seen(name: &str, x: std::ops::Range<u32>, score: f32) -> Seen {
        let cells = GrayImage::from_fn(288, 288, |cx, cy| Luma([if x.contains(&cx) && (72..144).contains(&cy) { 255 } else { 0 }]));
        let bounds = geo::bounds(&cells).unwrap();
        Seen { name: name.into(), file: format!("{name}-{}.png", x.start).into(), small: PathBuf::new(), cells, score, bounds }
    }

    #[test]
    fn one_entry_per_thing_from_left_to_right() {
        let things = sorted(
            vec![seen("dog", 200..240, 0.9), seen("dog", 10..60, 0.8), seen("ball", 100..110, 0.7), seen("puppy", 11..60, 0.95)],
            576,
            288,
        );
        let names: Vec<_> = things.iter().map(|t| t.name.as_str()).collect();
        // The left dog is the surer puppy; the other keeps its plain name.
        assert_eq!(names, ["dog", "ball", "puppy"]);
        assert_eq!(things[0].area, [400, 72, 480, 144]);
        let two = sorted(vec![seen("dog", 200..240, 0.9), seen("dog", 10..60, 0.8)], 288, 288);
        assert_eq!(two.iter().map(|t| (t.name.as_str(), t.area[0])).collect::<Vec<_>>(), [("dog 1", 10), ("dog 2", 200)]);
    }

    #[test]
    fn a_click_takes_the_whole_unless_doubted() {
        let widths = |v: Vec<Seen>| readings(v).iter().map(|s| s.bounds[2] - s.bounds[0]).collect::<Vec<_>>();
        assert_eq!(widths(vec![seen("a", 0..200, 0.31), seen("a", 0..100, 0.9), seen("a", 0..40, 0.8)]), [200, 100, 40]);
        assert_eq!(widths(vec![seen("a", 0..200, 0.17), seen("a", 0..100, 0.85), seen("a", 0..98, 0.9)]), [100, 200]);
        assert_eq!(widths(vec![]), [0u32; 0]);
    }

    #[test]
    fn everything_leaves_out_what_is_small_or_too_many() {
        let mut v: Vec<Seen> = (0..12).map(|i| seen("grape", i * 24..i * 24 + 6 + i, 0.9)).collect();
        v.push(seen("seed", 0..2, 0.9));
        v.push(seen("man", 0..90, 0.9));
        let left = big_ones(v);
        // The eight widest of the twelve grapes.
        assert_eq!(left.iter().filter(|s| s.name == "grape").map(|s| s.bounds[2] - s.bounds[0]).min(), Some(10));
        assert_eq!(left.len(), 9);
    }

    #[test]
    fn reads_the_helpers_names() {
        let a = "1. Woman in red\n- dog\n* Dog.\n\"traffic light\"\nHere is a list of the things that I can see:\n\n";
        assert_eq!(names(a), ["woman in red", "dog", "traffic light"]);
        assert_eq!(names(&(0..30).map(|i| format!("t{i}x\n")).collect::<String>()).len(), NAMES);
    }

    #[test]
    fn prompts_name_the_kinds() {
        let t = |n: &str| Thing { name: n.into(), mask: PathBuf::new(), small: PathBuf::new(), score: 1.0, area: [0; 4] };
        assert_eq!(named(&[t("fox with a satchel"), t("woman in red 2")]).unwrap(), "the fox and the woman in red");
        let p = complete_prompt("dog 2");
        assert!(p.starts_with("Something stood in front of this dog, ") && p.contains("Show the whole dog, "), "{p}");
        assert!(complete_prompt("thing").contains("in front of what is shown here, so large parts are missing. Show it whole, "));
        let p = empty_prompt(&[t("dog 1"), t("dog 2"), t("ball"), t("man")], "Long grass.");
        assert!(
            p.starts_with("Remove every dog, the ball and the man inside the red outlines") && p.ends_with("detail: Long grass."),
            "{p}"
        );
        assert!(empty_prompt(&[t("thing")], "").starts_with("Remove what stands inside"));
    }

    #[tokio::test]
    async fn takes_things_out_without_ben3() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        let s = Settings { library_dir: d.join("lib"), models_dir: d.join("models"), engines_dir: d.join("engines"), ..Default::default() };
        let r = Resolved::new(&s);
        let lib = Library::new(s.library_dir.clone());
        // A red square on white, 576 × 576.
        let inside = |x: u32, y: u32| (100..300).contains(&x) && (200..400).contains(&y);
        let src = d.join("src.png");
        RgbaImage::from_fn(576, 576, |x, y| image::Rgba(if inside(x, y) { [200, 0, 0, 255] } else { [255; 4] })).save(&src).unwrap();
        let mask = d.join("m.png");
        GrayImage::from_fn(288, 288, |x, y| Luma([if inside(x * 2, y * 2) { 255 } else { 0 }])).save(&mask).unwrap();
        let job = ExtractJob {
            source: src.clone(),
            things: vec![Thing { name: "square".into(), mask, small: PathBuf::new(), score: 0.9, area: [100, 200, 300, 400] }],
            boards: vec!["Shapes".into()],
            ..Default::default()
        };
        let mut heard = vec![];
        let ids = run(
            &mut Studio::default(),
            &r,
            &s,
            &lib,
            &job,
            &mut |_| {},
            &mut |_, _| {},
            &mut |id| heard.push(id.clone()),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(ids, heard);
        let a = lib.load(&ids[0]).unwrap();
        assert_eq!((a.name.as_str(), a.boards.as_slice()), ("square", ["Shapes".to_string()].as_slice()));
        let file = lib.abs(&a, a.current(Step::Picture).unwrap());
        let out = image::open(&file).unwrap().to_rgba8();
        // The square with its 4 % margin, give or take the soft line.
        assert!((210..=224).contains(&out.width()) && (210..=224).contains(&out.height()), "{:?}", out.dimensions());
        assert_eq!((out.get_pixel(108, 108).0, out.get_pixel(1, 1).0[3]), ([200, 0, 0, 255], 0));
        let rec = Record::read(&file).unwrap();
        assert_eq!((rec.settings["tool"].as_str(), rec.inputs[0].path.as_path()), (Some("extract"), src.as_path()));

        // Masks that are gone are said to be, and the asset doesn't look finished.
        let gone = ExtractJob { things: vec![Thing { mask: d.join("no.png"), ..job.things[0].clone() }], ..job };
        let e = run(&mut Studio::default(), &r, &s, &lib, &gone, &mut |_| {}, &mut |_, _| {}, &mut |_| {}, &CancellationToken::new()).await;
        assert!(e.unwrap_err().to_string().contains("Look for it again"));
        assert_eq!(lib.list().len(), 1);
    }
}
