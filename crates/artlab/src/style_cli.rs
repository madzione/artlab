//! `artlab style …` (docs/image-studio.md#art-styles):
//! Art style library (12 bundled starter styles + custom generated or imported styles), used by
//! `artlab image generate|compose|edit --style <style>` and `artlab create --style <style>`.

use std::path::PathBuf;
use std::sync::mpsc;

use anyhow::{Context, Result, bail, ensure};
use artlab_core::plan::Step;
use artlab_core::settings::SetModel;
use artlab_core::styles::{self, DEFAULT_REF_SUBJECTS, MAX_REFS, StyleRefSource, builtin_presets};
use artlab_pipeline::{
    DEFAULT_REF_SIZE, Event, EventKind, Lora, Runner, StyleAddRefJob, StyleCreateJob, StyleImportJob, WordsJob, WordsTask, image_studio,
};
use clap::Subcommand;

#[derive(Subcommand)]
pub enum StyleCmd {
    /// List all available art styles (custom styles + bundled starter library).
    List,
    /// Show details and reference image paths for an art style.
    Show {
        /// Art style id or exact name.
        style: String,
    },
    /// List the 12 bundled starter art styles.
    Presets,
    /// Extract strictly the visual art style traits from a picture using the prompt helper (printed).
    Describe {
        /// A picture file on disk, or an asset id in the Library.
        picture: String,
    },
    /// Create a new custom art style with 1–4 generated reference images (Qwen-Image 2.1).
    Create {
        /// Visual style description (optional when --preset is given).
        #[arg(default_value = "")]
        description: String,
        /// Start from a built-in starter style by id or name (`artlab style presets`).
        #[arg(long)]
        preset: Option<String>,
        /// Style name (derived from preset or description when omitted).
        #[arg(long, default_value = "")]
        name: String,
        /// Optional category (Illustration, Painting, Comic & Anime, Print & Ink, Retro & 3D).
        #[arg(long, default_value = "")]
        category: String,
        /// Optional style-specific words to leave out.
        #[arg(long)]
        negative: Option<String>,
        /// Optional notes.
        #[arg(long, default_value = "")]
        notes: String,
        /// Number of reference images to generate (1–4, default 1; ignored if --subject is given).
        #[arg(long, default_value_t = 1)]
        refs: usize,
        /// Custom showcase subject(s) to draw in this style (repeatable, up to 4).
        #[arg(long = "subject")]
        subjects: Vec<String>,
        /// Reference image size, e.g. 1024x1024 (default 1024x1024).
        #[arg(long)]
        size: Option<String>,
        #[arg(long)]
        steps: Option<u32>,
        #[arg(long)]
        guidance: Option<f32>,
        #[arg(long)]
        seed: Option<u64>,
        /// Draw Fast, as the set's recipe says (Default: Qwen-Image 2.1 Turbo).
        #[arg(long)]
        turbo: bool,
        /// A LoRA from the LoRA folder, as FILE:STRENGTH (repeatable).
        #[arg(long)]
        lora: Vec<String>,
        /// The Qwen-Image 2.1 set to draw with (`artlab sets`; default: the one in use).
        #[arg(long)]
        set: Option<String>,
    },
    /// Generate or import another reference image into an existing custom art style (or regenerate one with --replace).
    AddRef {
        /// Custom art style id or exact name.
        style: String,
        /// Import an existing picture file or Library asset instead of generating with Qwen-Image.
        #[arg(long)]
        from: Option<String>,
        /// Showcase subject to render (default: next unused showcase subject).
        #[arg(long, default_value = "")]
        subject: String,
        /// Regenerate an existing reference image in place (1-based index, e.g. 1).
        #[arg(long, conflicts_with = "from")]
        replace: Option<usize>,
        /// Reference image size when generating, e.g. 1024x1024.
        #[arg(long)]
        size: Option<String>,
        #[arg(long)]
        steps: Option<u32>,
        #[arg(long)]
        guidance: Option<f32>,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long)]
        turbo: bool,
        #[arg(long)]
        lora: Vec<String>,
        #[arg(long)]
        set: Option<String>,
    },
    /// Create a new custom art style by importing 1–4 existing image files or Library pictures (no GPU).
    Import {
        /// One to four picture files on disk or picture asset ids in the Library.
        #[arg(required = true)]
        sources: Vec<String>,
        /// Style name (default: first picture's name).
        #[arg(long, default_value = "")]
        name: String,
        /// Optional category.
        #[arg(long, default_value = "")]
        category: String,
        /// Optional visual style description paired with the reference images.
        #[arg(long, default_value = "")]
        description: String,
        /// Optional style-specific words to leave out.
        #[arg(long, default_value = "")]
        negative: String,
        /// Optional notes.
        #[arg(long, default_value = "")]
        notes: String,
    },
    /// Duplicate a bundled starter style (or custom style) into an editable custom copy in the Library.
    Duplicate {
        /// Art style id or exact name.
        style: String,
        /// Optional name for the copy.
        #[arg(long)]
        name: Option<String>,
    },
    /// Rename a custom art style.
    Rename {
        /// Custom art style id or exact name.
        style: String,
        name: String,
    },
    /// Update description, leave-out words, or notes on a custom art style.
    Edit {
        /// Custom art style id or exact name.
        style: String,
        #[arg(long)]
        description: Option<String>,
        #[arg(long)]
        negative: Option<String>,
        #[arg(long)]
        notes: Option<String>,
    },
    /// Move one reference image (1-based index) of a custom art style to the trash.
    RemoveRef {
        /// Custom art style id or exact name.
        style: String,
        /// 1-based reference image index (see `artlab style show <style>`).
        index: usize,
    },
    /// Move a custom art style to the trash.
    Delete {
        /// Custom art style id or exact name.
        style: String,
    },
}

fn follow_style(rx: &mpsc::Receiver<Event>, task: u64) -> Result<Option<String>> {
    let mut made: Option<String> = None;
    let mut last_phase = String::new();
    while let Ok(ev) = rx.recv() {
        if ev.task != task {
            continue;
        }
        match ev.kind {
            EventKind::Progress(p) => {
                if p.phase != last_phase {
                    eprintln!("  {}", p.phase);
                    last_phase = p.phase;
                }
            }
            EventKind::StyleMade(id) => made = Some(id),
            EventKind::Finished => return Ok(made),
            EventKind::Failed(msg) => bail!("{msg}"),
            EventKind::Cancelled => bail!("cancelled"),
            _ => {}
        }
    }
    bail!("runner disconnected before task finished")
}

fn parse_size(size: Option<&str>) -> Result<(u32, u32)> {
    match size {
        Some(s) => {
            let (w, h) = s.split_once(['x', '×']).with_context(|| format!("--size {s}: give it as WIDTHxHEIGHT"))?;
            Ok((w.trim().parse()?, h.trim().parse()?))
        }
        None => Ok((DEFAULT_REF_SIZE, DEFAULT_REF_SIZE)),
    }
}

fn parse_loras(lora: &[String]) -> Result<Vec<Lora>> {
    lora.iter()
        .map(|l| {
            let (file, k) = l.rsplit_once(':').unwrap_or((l.as_str(), "1"));
            Ok(Lora { path: file.to_string(), multiplier: k.parse().with_context(|| format!("--lora {l}: FILE:STRENGTH"))? })
        })
        .collect()
}

fn resolve_picture(lib: &artlab_core::Library, s: &str, show_hidden: bool) -> Result<(PathBuf, Option<String>, String)> {
    let p = PathBuf::from(s);
    if p.is_file() {
        let abs = std::path::absolute(&p)?;
        let label = abs.file_stem().map(|n| n.to_string_lossy().replace(['_', '-'], " ")).unwrap_or_else(|| "Reference".into());
        return Ok((abs, None, label));
    }
    let a = lib.load(s).with_context(|| format!("{s} is neither a picture file nor an asset in the Library"))?;
    ensure!(show_hidden || !a.hidden, "{s} is hidden (pass --hidden)");
    let rel = a.current(Step::Picture).with_context(|| format!("{s} has no picture"))?;
    Ok((lib.abs(&a, rel), Some(a.id), a.name))
}

pub fn run(cmd: StyleCmd, runner: &Runner, rx: &mpsc::Receiver<Event>, show_hidden: bool) -> Result<()> {
    let lib = runner.library();
    match cmd {
        StyleCmd::List => {
            let all = runner.list_styles(show_hidden);
            for (s, paths) in all {
                let kind = if s.builtin { "starter" } else { "custom" };
                let hid = if s.hidden { " [hidden]" } else { "" };
                println!(
                    "{:<24}  {:<20}  [{kind}, {}, {} ref{}]{hid}  {}",
                    s.id,
                    s.name,
                    s.display_category(),
                    paths.len(),
                    if paths.len() == 1 { "" } else { "s" },
                    s.summary()
                );
            }
        }
        StyleCmd::Show { style } => {
            let (s, paths) = styles::resolve(&lib, &style, show_hidden)?;
            println!("id:          {}", s.id);
            println!("name:        {}", s.name);
            println!("category:    {}", s.display_category());
            println!("origin:      {}", if s.builtin { "bundled starter (read-only)" } else { "custom" });
            if !s.description.is_empty() {
                println!("description: {}", s.description);
            }
            if !s.negative.is_empty() {
                println!("negative:    {}", s.negative);
            }
            if !s.notes.is_empty() {
                println!("notes:       {}", s.notes);
            }
            if s.hidden {
                println!("hidden:      yes");
            }
            println!("references ({}):", s.refs.len());
            for (i, (r, p)) in s.refs.iter().zip(paths.iter()).enumerate() {
                let kind = match &r.source {
                    StyleRefSource::Generated { seed, turbo, .. } => {
                        format!("generated, {}, seed {seed}", if *turbo { "fast" } else { "standard" })
                    }
                    StyleRefSource::Imported { original_file, .. } => {
                        format!("imported ({})", original_file.as_deref().unwrap_or("file"))
                    }
                };
                println!("  {}. {}  [{}]  {}", i + 1, p.display(), kind, r.subject);
            }
        }
        StyleCmd::Presets => {
            for p in builtin_presets() {
                println!("{:<20}  {:<20}  [{:<13}]  {}", p.id, p.name, p.category, p.description);
            }
        }
        StyleCmd::Describe { picture } => {
            let (path, _, _) = resolve_picture(&lib, &picture, show_hidden)?;
            let task = runner.words(WordsJob { task: WordsTask::DescribeStyle, pictures: vec![path], ..Default::default() });
            let mut answer = None;
            while let Ok(ev) = rx.recv() {
                if ev.task != task {
                    continue;
                }
                match ev.kind {
                    EventKind::Words(w) => answer = Some(w),
                    EventKind::Finished => break,
                    EventKind::Failed(msg) => bail!("{msg}"),
                    EventKind::Cancelled => bail!("cancelled"),
                    _ => {}
                }
            }
            let w = answer.context("prompt helper finished without a style description")?;
            println!("{}", w.text);
            eprintln!("{:.1} s", w.seconds);
        }
        StyleCmd::Create {
            description,
            preset,
            name,
            category,
            negative,
            notes,
            refs,
            subjects,
            size,
            steps,
            guidance,
            seed,
            turbo,
            lora,
            set,
        } => {
            let picked = match preset.as_deref() {
                Some(q) => Some(
                    styles::find_preset(q)
                        .with_context(|| format!("Unknown starter style {q:?}. List them with `artlab style presets`."))?,
                ),
                None => None,
            };
            let desc = if !description.trim().is_empty() {
                description
            } else if let Some(p) = picked {
                p.description.clone()
            } else {
                bail!("Give a style description or pick --preset NAME (see `artlab style presets`).");
            };
            let final_name = if !name.trim().is_empty() {
                name
            } else if let Some(p) = picked {
                format!("{} (Custom)", p.name)
            } else {
                String::new()
            };
            let final_cat = if !category.trim().is_empty() {
                category
            } else if let Some(p) = picked {
                p.category.clone()
            } else {
                String::new()
            };
            let final_neg = negative.unwrap_or_else(|| picked.map_or_else(String::new, |p| p.negative.clone()));
            let subjects = if !subjects.is_empty() {
                ensure!(subjects.len() <= MAX_REFS, "At most {MAX_REFS} reference images per art style.");
                subjects
            } else {
                let n = refs.clamp(1, MAX_REFS);
                DEFAULT_REF_SUBJECTS[..n].iter().map(|s| (*s).to_string()).collect()
            };
            let (width, height) = parse_size(size.as_deref())?;
            let loras = parse_loras(&lora)?;
            let recipe = crate::cli::set_recipe(&runner.settings(), SetModel::QwenImage, set.as_deref())?;
            let job = StyleCreateJob {
                name: final_name,
                category: final_cat,
                description: desc,
                negative: final_neg,
                notes,
                subjects,
                width,
                height,
                steps: steps.unwrap_or(recipe.standard.steps.unwrap_or(image_studio::DRAFT_STEPS)),
                cfg_scale: guidance.or(recipe.standard.guidance).unwrap_or(image_studio::CFG_SCALE),
                turbo,
                seed,
                loras,
                set,
            };
            let task = runner.create_style(job)?;
            let id = follow_style(rx, task)?.context("style creation completed without saving a style")?;
            let (s, paths) = styles::resolve(&lib, &id, true)?;
            println!("{}  {}  ({} ref{})", s.id, s.name, paths.len(), if paths.len() == 1 { "" } else { "s" });
            for p in paths {
                println!("  {}", p.display());
            }
        }
        StyleCmd::AddRef { style, from, subject, replace, size, steps, guidance, seed, turbo, lora, set } => {
            let (prof, _) = styles::resolve(&lib, &style, show_hidden)?;
            ensure!(!prof.builtin, "Built-in starter styles are read-only; run `artlab style duplicate {:?}` first.", prof.id);
            if let Some(src) = from {
                let (path, asset_id, default_label) = resolve_picture(&lib, &src, show_hidden)?;
                let subj = if subject.trim().is_empty() { default_label } else { subject };
                let task = runner.import_style(StyleImportJob {
                    name: String::new(),
                    category: String::new(),
                    description: String::new(),
                    negative: String::new(),
                    notes: String::new(),
                    sources: vec![(path, asset_id, subj)],
                    into_style_id: Some(prof.id.clone()),
                })?;
                let id = follow_style(rx, task)?.context("style ref import completed without updating style")?;
                let (updated, paths) = styles::resolve(&lib, &id, true)?;
                println!("{}  {}  ({} ref{})", updated.id, updated.name, paths.len(), if paths.len() == 1 { "" } else { "s" });
                if let Some(last) = paths.last() {
                    println!("  {}", last.display());
                }
                return Ok(());
            }
            let replace_index = match replace {
                Some(n) => Some(n.checked_sub(1).context("--replace takes a 1-based reference number (1..)")?),
                None => None,
            };
            let (width, height) = parse_size(size.as_deref())?;
            let loras = parse_loras(&lora)?;
            let recipe = crate::cli::set_recipe(&runner.settings(), SetModel::QwenImage, set.as_deref())?;
            let job = StyleAddRefJob {
                style_id: prof.id,
                subject,
                replace_index,
                width,
                height,
                steps: steps.unwrap_or(recipe.standard.steps.unwrap_or(image_studio::DRAFT_STEPS)),
                cfg_scale: guidance.or(recipe.standard.guidance).unwrap_or(image_studio::CFG_SCALE),
                turbo,
                seed,
                loras,
                set,
            };
            let task = runner.add_style_ref(job)?;
            let id = follow_style(rx, task)?.context("style ref generation completed without updating style")?;
            let (updated, paths) = styles::resolve(&lib, &id, true)?;
            println!("{}  {}  ({} ref{})", updated.id, updated.name, paths.len(), if paths.len() == 1 { "" } else { "s" });
            for p in paths {
                println!("  {}", p.display());
            }
        }
        StyleCmd::Import { sources, name, category, description, negative, notes } => {
            ensure!(sources.len() <= MAX_REFS, "At most {MAX_REFS} reference images per art style.");
            let resolved: Vec<_> = sources.iter().map(|s| resolve_picture(&lib, s, show_hidden)).collect::<Result<_>>()?;
            let task = runner.import_style(StyleImportJob {
                name,
                category,
                description,
                negative,
                notes,
                sources: resolved,
                into_style_id: None,
            })?;
            let id = follow_style(rx, task)?.context("style import completed without saving a style")?;
            let (s, paths) = styles::resolve(&lib, &id, true)?;
            println!("{}  {}  ({} ref{})", s.id, s.name, paths.len(), if paths.len() == 1 { "" } else { "s" });
            for p in paths {
                println!("  {}", p.display());
            }
        }
        StyleCmd::Duplicate { style, name } => {
            let copy = runner.duplicate_style(&style, name.as_deref(), show_hidden)?;
            println!("{}  {}  ({} ref{})", copy.id, copy.name, copy.refs.len(), if copy.refs.len() == 1 { "" } else { "s" });
        }
        StyleCmd::Rename { style, name } => {
            let (prof, _) = styles::resolve(&lib, &style, show_hidden)?;
            let updated = runner.rename_style(&prof.id, &name)?;
            println!("{}  {}", updated.id, updated.name);
        }
        StyleCmd::Edit { style, description, negative, notes } => {
            let (prof, _) = styles::resolve(&lib, &style, show_hidden)?;
            let updated = runner.update_style_details(
                &prof.id,
                description.unwrap_or(prof.description),
                negative.unwrap_or(prof.negative),
                notes.unwrap_or(prof.notes),
            )?;
            println!("{}  {}", updated.id, updated.name);
        }
        StyleCmd::RemoveRef { style, index } => {
            let (prof, _) = styles::resolve(&lib, &style, show_hidden)?;
            let idx = index.checked_sub(1).context("Reference index starts at 1.")?;
            let updated = runner.remove_style_ref(&prof.id, idx)?;
            println!("Removed reference #{index} from {} ({} remaining).", updated.name, updated.refs.len());
        }
        StyleCmd::Delete { style } => {
            let (prof, _) = styles::resolve(&lib, &style, show_hidden)?;
            runner.delete_style(&prof.id)?;
            println!("Moved art style {} ({}) to trash.", prof.id, prof.name);
        }
    }
    Ok(())
}
