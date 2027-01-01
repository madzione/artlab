//! Reusable art styles for Image › Generate, Compose, Edit, and 3D › Picture (docs/image-studio.md#art-styles):
//! artlab ships a bundled starter library of 18 curated art styles with pre-generated reference images
//! (`assets/styles/`), ready to pick out of the box. Users can also create custom art styles with 1–4
//! generated or imported reference images, or duplicate any starter style to customize it.
//!
//! User styles live in `<library>/styles/<id>/` (or `<vault>/styles/<id>/` when created while hidden assets
//! are shown and encrypted) with `style.json`, `ref-1.png`..`ref-N.png`, and `ref-N.png.provenance.json`.
//! Bundled starter reference images are materialized lazily to `<library>/.builtin-styles/<id>.jpg`.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};

use crate::{AssetId, Library};

/// Folder name inside the library (or vault) where user-saved art styles live.
pub const STYLES_DIR: &str = "styles";
/// Cache folder inside the library where bundled starter style reference images are materialized for engines.
pub const BUILTIN_CACHE_DIR: &str = ".builtin-styles";
/// Filename of the style metadata inside each user style folder.
pub const META_FILE: &str = "style.json";
/// Maximum reference images kept per art style (leaves room beside a sketch/edits inside Qwen-Image's 10-ref cap).
pub const MAX_REFS: usize = 4;

/// Categories used to organize bundled starter styles and user styles in the visual picker.
pub const STYLE_CATEGORIES: [&str; 6] = ["Illustration", "Painting", "Comic & Anime", "Print & Ink", "Retro & 3D", "Photo & Film"];

/// Default showcase subjects used when generating reference images for a new custom style:
/// self-contained subjects (still life, study, cosy corner, creature) that clearly showcase brushwork,
/// linework, lighting and palette without colliding with common landscape or portrait prompts.
pub const DEFAULT_REF_SUBJECTS: [&str; MAX_REFS] = [
    "a still life of handmade ceramic vessels, an open sketchbook, and citrus fruit on a rustic wooden table in warm light",
    "a sunlit wooden table by an open window with a steaming ceramic cup, wildflowers in a glass jar, and soft shadows",
    "a solitary red fox sitting on a mossy stone beside wild ferns in a quiet woodland clearing",
    "a lantern-lit stone archway beside calm water at twilight with autumn leaves and soft mist",
];

/// Bundled starter reference images compiled into artlab (like `assets/motions` in `crate::moves`).
macro_rules! builtin_images {
    ($($id:literal),* $(,)?) => {
        const BUILTIN_IMAGES: &[(&str, &[u8])] = &[$(($id, include_bytes!(concat!("../../../assets/styles/", $id, ".jpg")))),*];
    };
}

builtin_images!(
    "modern-anime",
    "animated-3d-film",
    "2d-classic-animation",
    "fantasy-concept-art",
    "gouache-storybook",
    "watercolor-wash",
    "oil-impasto",
    "cyberpunk-neon",
    "cinematic-35mm-film",
    "ukiyo-e-woodblock",
    "charcoal-ink",
    "retro-risograph",
    "art-nouveau-poster",
    "cel-shaded-anime",
    "noir-graphic-novel",
    "isometric-pixel",
    "clay-diorama",
    "low-poly-stylized",
);

/// Metadata for one bundled starter art style read from `assets/styles/presets.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct BuiltinPreset {
    pub id: String,
    pub name: String,
    pub category: String,
    pub description: String,
    #[serde(default)]
    pub negative: String,
    #[serde(default)]
    pub subject: String,
    #[serde(default)]
    pub seed: u64,
}

#[derive(Debug, Deserialize)]
struct BuiltinCatalogue {
    styles: Vec<BuiltinPreset>,
}

fn catalogue() -> &'static [BuiltinPreset] {
    static READ: OnceLock<BuiltinCatalogue> = OnceLock::new();
    &READ
        .get_or_init(|| {
            serde_json::from_str(include_str!("../../../assets/styles/presets.json")).expect("assets/styles/presets.json is valid")
        })
        .styles
}

/// Every bundled starter art style, in catalogue order.
pub fn builtin_presets() -> &'static [BuiltinPreset] {
    catalogue()
}

/// Look up a bundled starter style by id or case-insensitive name.
pub fn find_preset(query: &str) -> Option<&'static BuiltinPreset> {
    let q = query.trim();
    if q.is_empty() {
        return None;
    }
    catalogue().iter().find(|p| p.id.eq_ignore_ascii_case(q) || p.name.eq_ignore_ascii_case(q))
}

/// Raw JPEG bytes of a bundled starter style's reference image.
pub fn builtin_image_bytes(id: &str) -> Option<&'static [u8]> {
    BUILTIN_IMAGES.iter().find(|(k, _)| *k == id).map(|(_, b)| *b)
}

/// Ensure the bundled starter reference image for `id` exists on disk inside `<library>/.builtin-styles/<id>.jpg`
/// so both the UI texture cache and `sd-server`/`sd-cli` can read it by path.
pub fn materialize_builtin_ref(lib: &Library, id: &str) -> Result<PathBuf> {
    let bytes = builtin_image_bytes(id).with_context(|| format!("unknown built-in art style {id:?}"))?;
    let dir = lib.root().join(BUILTIN_CACHE_DIR);
    let path = dir.join(format!("{id}.jpg"));
    if std::fs::metadata(&path).is_ok_and(|m| m.is_file() && m.len() == bytes.len() as u64) {
        return Ok(path);
    }
    std::fs::create_dir_all(&dir)?;
    static N: AtomicU64 = AtomicU64::new(0);
    let tmp = dir.join(format!("{id}.{}-{}.tmp", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let res = std::fs::write(&tmp, bytes).and_then(|_| std::fs::rename(&tmp, &path));
    if let Err(e) = res {
        std::fs::remove_file(&tmp).ok();
        return Err(e).with_context(|| format!("materializing built-in style {}", path.display()));
    }
    Ok(path)
}

fn builtin_to_art_style(lib: &Library, p: &BuiltinPreset) -> Option<(ArtStyle, Vec<PathBuf>)> {
    let path = materialize_builtin_ref(lib, &p.id).ok()?;
    let epoch: DateTime<Local> = DateTime::<chrono::Utc>::UNIX_EPOCH.with_timezone(&Local);
    let style = ArtStyle {
        id: p.id.clone(),
        name: p.name.clone(),
        category: p.category.clone(),
        created: epoch,
        description: p.description.clone(),
        negative: p.negative.clone(),
        notes: String::new(),
        refs: vec![StyleRef {
            file: format!("{}.jpg", p.id),
            subject: p.subject.clone(),
            source: StyleRefSource::Generated {
                prompt: format!("{}, {}", p.subject, p.description),
                seed: p.seed,
                turbo: true,
                model_set: "Built-in starter".into(),
            },
            created: epoch,
        }],
        hidden: false,
        builtin: true,
    };
    Some((style, vec![path]))
}

/// How one reference image inside an art style was created.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StyleRefSource {
    /// Generated by Qwen-Image 2.1 specifically to showcase this style.
    Generated {
        prompt: String,
        #[serde(default)]
        seed: u64,
        #[serde(default)]
        turbo: bool,
        #[serde(default)]
        model_set: String,
    },
    /// Imported from an image file on disk or captured from a Library picture asset.
    Imported {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        original_file: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        from_asset: Option<AssetId>,
    },
}

/// One reference image belonging to an [`ArtStyle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StyleRef {
    /// Filename relative to the style directory (e.g. `"ref-1.png"`).
    pub file: String,
    /// Subject depicted in this reference image.
    #[serde(default)]
    pub subject: String,
    pub source: StyleRefSource,
    pub created: DateTime<Local>,
}

impl StyleRef {
    pub fn is_generated(&self) -> bool {
        matches!(self.source, StyleRefSource::Generated { .. })
    }
}

/// One reusable art style (either a user-saved style in the Library or a bundled starter style).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtStyle {
    pub id: String,
    pub name: String,
    /// Optional category (`"Illustration"`, `"Painting"`, `"Comic & Anime"`, `"Print & Ink"`, `"Retro & 3D"`, or `"Custom"`).
    #[serde(default)]
    pub category: String,
    pub created: DateTime<Local>,
    /// Visual style description (medium, brushwork, palette, lighting, texture).
    #[serde(default)]
    pub description: String,
    /// Optional style-specific words to leave out when negative prompting is active.
    #[serde(default)]
    pub negative: String,
    /// Optional user notes.
    #[serde(default)]
    pub notes: String,
    /// Reference images demonstrating this art style (1..=[`MAX_REFS`]).
    #[serde(default)]
    pub refs: Vec<StyleRef>,
    #[serde(default)]
    pub hidden: bool,
    /// True for bundled read-only starter styles shipped with artlab.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub builtin: bool,
}

impl ArtStyle {
    /// Short one-line summary for cards and pickers.
    pub fn summary(&self) -> String {
        if !self.description.trim().is_empty() {
            self.description.trim().to_string()
        } else if !self.notes.trim().is_empty() {
            self.notes.trim().to_string()
        } else {
            format!("{} reference image{}", self.refs.len(), if self.refs.len() == 1 { "" } else { "s" })
        }
    }

    pub fn display_category(&self) -> &str {
        if self.category.trim().is_empty() { "Custom" } else { self.category.trim() }
    }

    /// Whether at least one reference image was generated (vs. all imported).
    pub fn has_generated_refs(&self) -> bool {
        self.refs.iter().any(StyleRef::is_generated)
    }
}

/// Generate a unique, file-name-safe style id for `name`.
pub fn new_id(lib: &Library, name: &str) -> String {
    let created = Local::now();
    let slug = if lib.hides_new() { String::new() } else { crate::library::slug(name, 28) };
    let base = format!("style-{}-{}", created.format("%Y%m%d-%H%M%S"), if slug.is_empty() { "s" } else { &slug });
    let mut id = base.clone();
    let mut n = 2usize;
    while find_dir(lib, &id).is_some() || lib.root().join(STYLES_DIR).join(&id).exists() || builtin_image_bytes(&id).is_some() {
        id = format!("{base}-{n}");
        n += 1;
    }
    id
}

/// Next unused reference image filename inside `dir` (`ref-1.png`, `ref-2.png`, ...).
pub fn next_ref_filename(dir: &Path, existing: &[StyleRef]) -> String {
    let mut n = 1usize;
    loop {
        let name = format!("ref-{n}.png");
        let taken = existing.iter().any(|r| r.file == name) || dir.join(&name).exists();
        if !taken {
            return name;
        }
        n += 1;
    }
}

/// Validate a reference image filename (must be a plain single image filename inside the style folder).
pub fn valid_ref_file(file: &str) -> bool {
    Library::valid_id(file) && (file.ends_with(".png") || file.ends_with(".jpg") || file.ends_with(".jpeg"))
}

/// Where a new user style with `id` is created: in the vault when hiding + vault open, else `<library>/styles/<id>`.
pub fn target_dir(lib: &Library, id: &str) -> Result<PathBuf> {
    if !Library::valid_id(id) {
        bail!("{id:?} is not a valid art style id");
    }
    Ok(lib.styles_root().join(id))
}

/// Locate an existing user art style folder (checking open vault first, then plain library).
pub fn find_dir(lib: &Library, id: &str) -> Option<PathBuf> {
    if !Library::valid_id(id) {
        return None;
    }
    if let Some(vault_root) = lib.vault_styles_root() {
        let p = vault_root.join(id);
        if p.join(META_FILE).is_file() {
            return Some(p);
        }
    }
    let plain = lib.root().join(STYLES_DIR).join(id);
    if plain.join(META_FILE).is_file() { Some(plain) } else { None }
}

/// Atomically write `style.json` into `dir`.
pub fn write_style(dir: &Path, style: &ArtStyle) -> Result<()> {
    static N: AtomicU64 = AtomicU64::new(0);
    if !Library::valid_id(&style.id) {
        bail!("{:?} is not a valid art style id", style.id);
    }
    let mut to_save = style.clone();
    to_save.builtin = false;
    std::fs::create_dir_all(dir)?;
    let path = dir.join(META_FILE);
    let tmp = dir.join(format!("{META_FILE}.{}-{}.tmp", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let json = serde_json::to_string_pretty(&to_save)?;
    let res = std::fs::write(&tmp, json).and_then(|_| std::fs::rename(&tmp, &path));
    if let Err(e) = res {
        std::fs::remove_file(&tmp).ok();
        return Err(e).with_context(|| format!("writing {}", path.display()));
    }
    Ok(())
}

/// Existing absolute paths for all valid reference images of `style` inside `dir`.
pub fn ref_paths_in(dir: &Path, style: &ArtStyle) -> Vec<PathBuf> {
    style.refs.iter().filter(|r| valid_ref_file(&r.file)).map(|r| dir.join(&r.file)).filter(|p| p.is_file()).collect()
}

fn read_dir_styles(root: &Path, out: &mut Vec<(ArtStyle, Vec<PathBuf>)>) {
    let Ok(entries) = std::fs::read_dir(root) else { return };
    for entry in entries.flatten() {
        let dir = entry.path();
        let meta = dir.join(META_FILE);
        if !meta.is_file() {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&meta) else { continue };
        let Ok(mut style) = serde_json::from_str::<ArtStyle>(&text) else { continue };
        if !Library::valid_id(&style.id) {
            continue;
        }
        style.builtin = false;
        style.refs.retain(|r| valid_ref_file(&r.file) && dir.join(&r.file).is_file());
        let paths = ref_paths_in(&dir, &style);
        out.push((style, paths));
    }
}

/// User-saved art styles only (newest first). Hidden styles are included only when `include_hidden` is true.
pub fn list_user(lib: &Library, include_hidden: bool) -> Vec<(ArtStyle, Vec<PathBuf>)> {
    let mut out = Vec::new();
    read_dir_styles(&lib.root().join(STYLES_DIR), &mut out);
    if include_hidden && let Some(vault_root) = lib.vault_styles_root() {
        read_dir_styles(&vault_root, &mut out);
    }
    out.retain(|(s, _)| include_hidden || !s.hidden);
    out.sort_by(|a, b| b.0.created.cmp(&a.0.created).then_with(|| a.0.id.cmp(&b.0.id)));
    out
}

/// Bundled starter art styles with materialized reference image paths.
pub fn list_builtin(lib: &Library) -> Vec<(ArtStyle, Vec<PathBuf>)> {
    catalogue().iter().filter_map(|p| builtin_to_art_style(lib, p)).collect()
}

/// Every available art style: user-saved styles (newest first), followed by all bundled starter styles.
pub fn list(lib: &Library, include_hidden: bool) -> Vec<(ArtStyle, Vec<PathBuf>)> {
    let mut out = list_user(lib, include_hidden);
    out.extend(list_builtin(lib));
    out
}

/// Load a single art style by `id` or exact case-insensitive name (checks user styles first, then built-in starters).
pub fn resolve(lib: &Library, query: &str, include_hidden: bool) -> Result<(ArtStyle, Vec<PathBuf>)> {
    let q = query.trim();
    if q.is_empty() {
        bail!("Art style name or id is empty.");
    }
    // 1. Direct user style id.
    if Library::valid_id(q)
        && let Some(dir) = find_dir(lib, q)
    {
        let mut style: ArtStyle = serde_json::from_str(&std::fs::read_to_string(dir.join(META_FILE))?)?;
        style.builtin = false;
        if !include_hidden && style.hidden {
            bail!("Art style {q:?} is hidden (pass --hidden to use hidden styles).");
        }
        style.refs.retain(|r| valid_ref_file(&r.file) && dir.join(&r.file).is_file());
        let paths = ref_paths_in(&dir, &style);
        return Ok((style, paths));
    }
    // 2. Direct built-in starter id.
    if let Some(p) = catalogue().iter().find(|p| p.id.eq_ignore_ascii_case(q))
        && let Some(item) = builtin_to_art_style(lib, p)
    {
        return Ok(item);
    }
    // 3. Exact case-insensitive name across user styles first, then built-in starters.
    let user_matches: Vec<_> = list_user(lib, include_hidden).into_iter().filter(|(s, _)| s.name.eq_ignore_ascii_case(q)).collect();
    match user_matches.len() {
        1 => return Ok(user_matches.into_iter().next().unwrap()),
        n if n > 1 => bail!("{n} saved art styles are named {q:?}; pass the style id instead."),
        _ => {}
    }
    if let Some(p) = catalogue().iter().find(|p| p.name.eq_ignore_ascii_case(q))
        && let Some(item) = builtin_to_art_style(lib, p)
    {
        return Ok(item);
    }
    bail!("No art style matching {q:?}. List available styles with `artlab style list`.")
}

/// Duplicate any style (built-in starter or user-saved) into a customizable user style in the Library.
pub fn duplicate(lib: &Library, id: &str, new_name: Option<&str>, include_hidden: bool) -> Result<ArtStyle> {
    let (src, paths) = resolve(lib, id, include_hidden)?;
    let name: String = match new_name.map(str::trim).filter(|n| !n.is_empty()) {
        Some(n) => n.chars().take(60).collect(),
        None => {
            if src.builtin {
                format!("{} (Custom)", src.name).chars().take(60).collect()
            } else {
                format!("{} copy", src.name).chars().take(60).collect()
            }
        }
    };
    let new_style_id = new_id(lib, &name);
    let dir = target_dir(lib, &new_style_id)?;
    std::fs::create_dir_all(&dir)?;

    let mut copied_refs = Vec::new();
    for (ref_meta, src_path) in src.refs.iter().zip(paths.iter()) {
        let ext = src_path.extension().and_then(|e| e.to_str()).unwrap_or("png").to_ascii_lowercase();
        let filename = format!("ref-{}.{}", copied_refs.len() + 1, if ext == "jpg" || ext == "jpeg" { "jpg" } else { "png" });
        let dst_path = dir.join(&filename);
        std::fs::copy(src_path, &dst_path)?;
        let src_prov = crate::provenance::Record::path_for(src_path);
        if src_prov.is_file() {
            std::fs::copy(&src_prov, crate::provenance::Record::path_for(&dst_path)).ok();
        }
        let mut r = ref_meta.clone();
        r.file = filename;
        copied_refs.push(r);
    }

    let copy = ArtStyle {
        id: new_style_id,
        name,
        category: src.category,
        created: Local::now(),
        description: src.description,
        negative: src.negative,
        notes: src.notes,
        refs: copied_refs,
        hidden: lib.hides_new(),
        builtin: false,
    };
    write_style(&dir, &copy)?;
    Ok(copy)
}

/// Rename a user-saved art style.
pub fn rename(lib: &Library, id: &str, name: &str) -> Result<ArtStyle> {
    if builtin_image_bytes(id).is_some() {
        bail!("Built-in starter styles are read-only; duplicate it first to customize.");
    }
    let clean = name.trim();
    if clean.is_empty() {
        bail!("Art style name cannot be empty.");
    }
    let dir = find_dir(lib, id).with_context(|| format!("art style {id:?} not found"))?;
    let mut style: ArtStyle = serde_json::from_str(&std::fs::read_to_string(dir.join(META_FILE))?)?;
    style.name = clean.chars().take(60).collect();
    write_style(&dir, &style)?;
    Ok(style)
}

/// Update description, negative prompt, and notes on a user-saved art style.
pub fn update_details(lib: &Library, id: &str, description: String, negative: String, notes: String) -> Result<ArtStyle> {
    if builtin_image_bytes(id).is_some() {
        bail!("Built-in starter styles are read-only; duplicate it first to customize.");
    }
    let dir = find_dir(lib, id).with_context(|| format!("art style {id:?} not found"))?;
    let mut style: ArtStyle = serde_json::from_str(&std::fs::read_to_string(dir.join(META_FILE))?)?;
    style.description = description;
    style.negative = negative;
    style.notes = notes;
    write_style(&dir, &style)?;
    Ok(style)
}

/// Remove one reference image (by 0-based index) from a user-saved art style and move its files to trash.
pub fn remove_ref(lib: &Library, id: &str, index: usize) -> Result<ArtStyle> {
    if builtin_image_bytes(id).is_some() {
        bail!("Built-in starter styles are read-only; duplicate it first to customize.");
    }
    let dir = find_dir(lib, id).with_context(|| format!("art style {id:?} not found"))?;
    let mut style: ArtStyle = serde_json::from_str(&std::fs::read_to_string(dir.join(META_FILE))?)?;
    if index >= style.refs.len() {
        bail!("Reference index {} out of range (style has {} reference(s)).", index + 1, style.refs.len());
    }
    let removed = style.refs.remove(index);
    write_style(&dir, &style)?;
    if valid_ref_file(&removed.file) {
        let p = dir.join(&removed.file);
        if p.is_file() {
            lib.discard_path(&p).ok();
        }
        let prov = crate::provenance::Record::path_for(&p);
        if prov.is_file() {
            lib.discard_path(&prov).ok();
        }
    }
    Ok(style)
}

/// Move a user-saved art style folder to the trash.
pub fn delete(lib: &Library, id: &str) -> Result<()> {
    if builtin_image_bytes(id).is_some() {
        bail!("Built-in starter styles cannot be deleted.");
    }
    let dir = find_dir(lib, id).with_context(|| format!("art style {id:?} not found"))?;
    lib.discard_path(&dir)?;
    Ok(())
}

/// Short default name from a style description when the caller left the name blank.
pub fn default_name(description: &str) -> String {
    let words: Vec<&str> =
        description.split(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-').filter(|w| !w.is_empty()).take(4).collect();
    if words.is_empty() {
        return "Art Style".into();
    }
    let joined = words.join(" ");
    let mut chars = joined.chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()).chars().take(48).collect(),
        None => "Art Style".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_starter_library_loads_and_duplicates() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib"));

        let builtins = list_builtin(&lib);
        assert_eq!(builtins.len(), 18);
        for (s, paths) in &builtins {
            assert!(s.builtin);
            assert_eq!(paths.len(), 1);
            assert!(paths[0].is_file(), "materialized ref for {}", s.id);
            assert!(!s.description.is_empty());
            assert!(!s.category.is_empty());
        }

        // Resolve built-in by id and by name.
        let (by_id, p1) = resolve(&lib, "ukiyo-e-woodblock", false).unwrap();
        assert_eq!(by_id.name, "Ukiyo-e Woodblock");
        assert_eq!(p1.len(), 1);
        let (by_name, _) = resolve(&lib, "oil impasto", false).unwrap();
        assert_eq!(by_name.id, "oil-impasto");

        // Built-in styles are read-only.
        assert!(rename(&lib, "oil-impasto", "Other").is_err());
        assert!(delete(&lib, "oil-impasto").is_err());

        // Duplicate creates an editable user copy.
        let copy = duplicate(&lib, "oil-impasto", Some("My Impasto"), false).unwrap();
        assert!(!copy.builtin);
        assert_eq!(copy.name, "My Impasto");
        assert_eq!(copy.refs.len(), 1);
        assert_eq!(list_user(&lib, false).len(), 1);
        assert_eq!(list(&lib, false).len(), 19);
    }

    #[test]
    fn round_trip_list_resolve_edit_remove_ref_and_delete() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib"));
        let id = new_id(&lib, "Custom Gouache");
        let sdir = target_dir(&lib, &id).unwrap();
        std::fs::create_dir_all(&sdir).unwrap();
        std::fs::write(sdir.join("ref-1.png"), b"\x89PNG\r\n\x1a\n").unwrap();
        std::fs::write(sdir.join("ref-2.png"), b"\x89PNG\r\n\x1a\n").unwrap();
        let style = ArtStyle {
            id: id.clone(),
            name: "Custom Gouache".into(),
            category: "Illustration".into(),
            created: Local::now(),
            description: "warm matte gouache storybook painting".into(),
            negative: "photorealistic".into(),
            notes: "for cosy village scenes".into(),
            refs: vec![
                StyleRef {
                    file: "ref-1.png".into(),
                    subject: "harbour cottage".into(),
                    source: StyleRefSource::Generated {
                        prompt: "harbour cottage, warm matte gouache".into(),
                        seed: 42,
                        turbo: true,
                        model_set: "Default".into(),
                    },
                    created: Local::now(),
                },
                StyleRef {
                    file: "ref-2.png".into(),
                    subject: "fox on bridge".into(),
                    source: StyleRefSource::Imported { original_file: Some("fox.png".into()), from_asset: None },
                    created: Local::now(),
                },
            ],
            hidden: false,
            builtin: false,
        };
        write_style(&sdir, &style).unwrap();

        let user_items = list_user(&lib, false);
        assert_eq!(user_items.len(), 1);
        assert_eq!(user_items[0].0.id, id);
        assert_eq!(user_items[0].1.len(), 2);

        let (by_name, paths) = resolve(&lib, "custom gouache", false).unwrap();
        assert_eq!(by_name.id, id);
        assert_eq!(paths.len(), 2);

        let renamed = rename(&lib, &id, "Folk Gouache").unwrap();
        assert_eq!(renamed.name, "Folk Gouache");

        let updated = update_details(&lib, &id, "dry brush folk gouache".into(), "3D render".into(), "updated".into()).unwrap();
        assert_eq!(updated.description, "dry brush folk gouache");
        assert_eq!(updated.negative, "3D render");
        assert_eq!(updated.notes, "updated");

        let after_rm = remove_ref(&lib, &id, 0).unwrap();
        assert_eq!(after_rm.refs.len(), 1);
        assert_eq!(after_rm.refs[0].file, "ref-2.png");
        assert!(!sdir.join("ref-1.png").exists());

        // Hidden style stays out of plain list unless include_hidden is true.
        let hid = new_id(&lib, "Secret Style");
        let hdir = target_dir(&lib, &hid).unwrap();
        std::fs::create_dir_all(&hdir).unwrap();
        std::fs::write(hdir.join("ref-1.png"), b"\x89PNG\r\n\x1a\n").unwrap();
        write_style(
            &hdir,
            &ArtStyle {
                id: hid.clone(),
                name: "Secret Style".into(),
                category: String::new(),
                created: Local::now(),
                description: "secret".into(),
                negative: String::new(),
                notes: String::new(),
                refs: vec![StyleRef {
                    file: "ref-1.png".into(),
                    subject: "test".into(),
                    source: StyleRefSource::Imported { original_file: None, from_asset: None },
                    created: Local::now(),
                }],
                hidden: true,
                builtin: false,
            },
        )
        .unwrap();
        assert_eq!(list_user(&lib, false).len(), 1);
        assert_eq!(list_user(&lib, true).len(), 2);
        assert!(resolve(&lib, &hid, false).is_err());
        assert!(resolve(&lib, &hid, true).is_ok());

        // Reject path traversal ids.
        assert!(target_dir(&lib, "../escape").is_err());
        assert!(find_dir(&lib, "..").is_none());
        assert!(!valid_ref_file("../ref-1.png"));
        assert!(valid_ref_file("ref-1.png"));

        // Starter preset lookup works by id or name, and every bundled preset has embedded bytes & a valid category.
        assert_eq!(builtin_presets().len(), 18);
        for p in builtin_presets() {
            assert!(builtin_image_bytes(&p.id).is_some_and(|b| !b.is_empty()), "missing embedded image for {}", p.id);
            assert!(STYLE_CATEGORIES.contains(&p.category.as_str()), "unknown category {} on {}", p.category, p.id);
        }
        assert!(find_preset("modern-anime").is_some());
        assert!(find_preset("3D Animated Film").is_some());
        assert!(find_preset("ukiyo-e-woodblock").is_some());
        assert!(find_preset("Oil Impasto").is_some());
        assert!(find_preset("does-not-exist").is_none());

        delete(&lib, &id).unwrap();
        assert_eq!(list_user(&lib, false).len(), 0);
    }
}
