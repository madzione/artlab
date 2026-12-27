//! Model sets (docs/setup-and-models.md#model-sets): named ways to fill a model's files, each with its own Standard and Fast recipe.
//!
//! A *model* is what a studio draws with (Qwen-Image 2.1, MiniMax H3, ACE Music, the prompt helper). It has *roles*,
//! the files one run needs. A *set* says where each role's file comes from: artlab's download, found by name in the
//! model folders, or one file of the person's own. Every model has the set "Default" (what artlab
//! downloads); another set stores only what differs from Default, so a new one starts
//! as "Default with a name". The set in use is the studio's: picking one in any tool picks it for all of them.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

pub const DEFAULT: &str = "Default";

/// The models that have sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SetModel {
    #[serde(rename = "qwen-image-2.1")]
    QwenImage,
    #[serde(rename = "minimax-h3")]
    H3,
    #[serde(rename = "ace-music")]
    AceMusic,
    #[serde(rename = "helper")]
    Helper,
}

/// One file a run needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Role {
    /// As stored in settings and records.
    pub key: &'static str,
    pub label: &'static str,
    /// What file fits, in plain words (the file menu's hint).
    pub hint: &'static str,
}

const fn role(key: &'static str, label: &'static str, hint: &'static str) -> Role {
    Role { key, label, hint }
}

const QWEN_ROLES: &[Role] = &[
    role("diffusion", "Diffusion model", "a Qwen-Image 2.1 diffusion model or a finetune of it (.safetensors or .gguf)"),
    role("vae", "VAE", "Qwen-Image 2.1's VAE (.safetensors)"),
    role("text_encoder", "Text encoder", "Qwen3-VL 8B Instruct (.gguf or .safetensors)"),
    role("vision", "Vision projector", "Qwen3-VL 8B's mmproj (.gguf)"),
];
const H3_ROLES: &[Role] = &[
    role("fl2va", "FL2VA transformer", "a MiniMax H3 FL2VA transformer or a finetune of it (.gguf or .safetensors)"),
    role("ref2va", "Ref2VA transformer", "a MiniMax H3 Ref2VA transformer, for References and Edit (.gguf or .safetensors)"),
    role("encoder", "Text encoder", "the 32B MiniMax H3 text encoder, Qwen3-VL layout (.gguf or .safetensors)"),
    role("vae", "Video VAE", "MiniMax H3's video VAE (.safetensors)"),
    role("sound_vae", "Sound VAE", "MiniMax H3's sound VAE (.safetensors)"),
    role("flash_fl2va", "Fast FL2VA transformer", "HyperFlow H3 Flash FL2VA or a few-step H3 like it, for Fast (.gguf or .safetensors)"),
    role("flash_ref2va", "Fast Ref2VA transformer", "HyperFlow H3 Flash Ref2VA, for Fast in References and Edit (.gguf or .safetensors)"),
];
const ACE_ROLES: &[Role] = &[role("model", "ACE Music model", "ACE Music V1 Flash as one GGUF")];
const HELPER_ROLES: &[Role] = &[
    role("model", "Language model", "an instruction-tuned GGUF llama.cpp runs (Gemma 4 12B Heretic by default)"),
    role("vision", "Vision projector", "the model's mmproj GGUF, to read pictures"),
];

impl SetModel {
    pub const ALL: [Self; 4] = [Self::QwenImage, Self::H3, Self::AceMusic, Self::Helper];

    /// As stored in settings, records and typed on the command line.
    pub fn key(self) -> &'static str {
        match self {
            Self::QwenImage => "qwen-image-2.1",
            Self::H3 => "minimax-h3",
            Self::AceMusic => "ace-music",
            Self::Helper => "helper",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.key() == key || m.label().eq_ignore_ascii_case(key) || m.studio().eq_ignore_ascii_case(key))
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::QwenImage => "Qwen-Image 2.1",
            Self::H3 => "MiniMax H3",
            Self::AceMusic => "ACE Music V1 Flash",
            Self::Helper => "Gemma 4 12B Heretic",
        }
    }

    /// Where the model is used.
    pub fn studio(self) -> &'static str {
        match self {
            Self::QwenImage => "Image",
            Self::H3 => "Video",
            Self::AceMusic => "Music",
            Self::Helper => "Prompt helper",
        }
    }

    pub fn roles(self) -> &'static [Role] {
        match self {
            Self::QwenImage => QWEN_ROLES,
            Self::H3 => H3_ROLES,
            Self::AceMusic => ACE_ROLES,
            Self::Helper => HELPER_ROLES,
        }
    }

    pub fn role(self, key: &str) -> Option<Role> {
        self.roles().iter().copied().find(|r| r.key == key)
    }

    /// Whether a role's menu offers "Automatic": artlab knows these files by their names.
    pub fn can_find(self) -> bool {
        matches!(self, Self::QwenImage | Self::AceMusic)
    }

    /// Whether the studio has a Fast quality the set's recipe defines.
    pub fn has_fast(self) -> bool {
        matches!(self, Self::QwenImage | Self::H3)
    }

    /// What the model's Turbo is called: Qwen-Image 2.1 Turbo, HyperFlow H3 Flash (docs/video-studio.md#fast-is-hyperflow-h3-flash).
    pub fn turbo_name(self) -> &'static str {
        match self {
            Self::H3 => "HyperFlow",
            _ => "Turbo",
        }
    }

    /// Whether runs take a recipe at all (the helper only answers).
    pub fn has_recipe(self) -> bool {
        !matches!(self, Self::Helper)
    }

    /// Today's values (docs/image-studio.md, docs/music-studio.md, docs/video-studio.md): what a set draws with unless it says otherwise.
    /// The engines' and pipeline's constants are checked against these in their tests.
    pub fn base_recipe(self) -> Recipe {
        match self {
            Self::QwenImage => Recipe {
                standard: Draw {
                    steps: Some(20),
                    edit_steps: Some(12),
                    guidance: Some(4.0),
                    sampler: Some("euler".into()),
                    ..Default::default()
                },
                fast: Fast { way: Some(FastWay::Turbo), draw: Draw { steps: Some(8), guidance: Some(1.0), ..Default::default() } },
            },
            // Fast: HyperFlow H3 Flash at 6 steps on its own schedule (docs/video-studio.md#fast-is-hyperflow-h3-flash).
            Self::H3 => Recipe {
                standard: Draw { steps: Some(30), ..Default::default() },
                fast: Fast { way: Some(FastWay::Turbo), draw: Draw { steps: Some(6), ..Default::default() } },
            },
            Self::AceMusic => Recipe { standard: Draw { steps: Some(15), ..Default::default() }, fast: Fast::default() },
            Self::Helper => Recipe::default(),
        }
    }
}

/// HyperFlow H3 Flash's own schedules (sd.cpp's `hyperflow-h3-flash-4|6|8`, which already hold the video shift 12),
/// for H3's Turbo at 4, 6 or 8 steps; other step counts run sd.cpp's default schedule.
pub fn hyperflow_sigmas(steps: u32) -> Option<&'static [f32]> {
    match steps {
        4 => Some(&[1.0, 0.962_575_85, 0.755_781_9, 0.312_497_85, 0.0]),
        6 => Some(&[1.0, 0.982_655_94, 0.914_642_6, 0.674_755_7, 0.385_223_75, 0.159_055_34, 0.0]),
        8 => Some(&[1.0, 0.993_909_8, 0.984_287_5, 0.966_063_7, 0.923_076_9, 0.834_942_34, 0.696_852_03, 0.468_753_34, 0.0]),
        _ => None,
    }
}

/// Where a role's file comes from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// artlab's download: what Default takes unless the person changed it.
    Download,
    /// Found by name in the model folders (Qwen-Image 2.1, ACE Music; docs/setup-and-models.md#my-models).
    Folder,
    /// One file of the person's own.
    File(PathBuf),
}

impl Source {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Download => "artlab's download",
            Self::Folder => "Automatic",
            Self::File(_) => "This file",
        }
    }
}

/// How a set draws: steps, guidance, shift, sampler, sigmas. None: as the set it builds on.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Draw {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    /// Image: the steps of edits, inpaints and the 3D picture edits (fewer than a new picture's).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edit_steps: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guidance: Option<f32>,
    /// Flow shift (MiniMax H3); None on a complete recipe: the engine's own.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shift: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    /// Custom sigmas, high to low, ending at 0 (a distillation's own schedule, e.g. HyperFlow's); they set the steps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sigmas: Option<Vec<f32>>,
}

impl Draw {
    /// This, with what it leaves open taken from `base`.
    pub fn over(&self, base: &Draw) -> Draw {
        Draw {
            steps: self.steps.or(base.steps),
            edit_steps: self.edit_steps.or(base.edit_steps),
            guidance: self.guidance.or(base.guidance),
            shift: self.shift.or(base.shift),
            sampler: self.sampler.clone().or_else(|| base.sampler.clone()),
            sigmas: self.sigmas.clone().or_else(|| base.sigmas.clone()),
        }
    }

    pub fn is_empty(&self) -> bool {
        *self == Draw::default()
    }

    /// The steps a run takes: the sigmas' when set (one fewer than their count).
    pub fn run_steps(&self) -> Option<u32> {
        match &self.sigmas {
            Some(s) if s.len() > 1 => Some(s.len() as u32 - 1),
            _ => self.steps,
        }
    }
}

/// What "Fast" means for a set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FastWay {
    /// The model's Turbo file: Qwen-Image 2.1 Turbo; for H3, HyperFlow H3 Flash (docs/video-studio.md#fast-is-hyperflow-h3-flash; before,
    /// the Turbo LoRA).
    Turbo,
    /// A LoRA of the person's own at this strength (e.g. PDMD on H3).
    Lora { file: PathBuf, strength: f32 },
    /// The set is already few-step (a "turbo" merge, HyperFlow): fewer steps, nothing added.
    BuiltIn,
}

impl FastWay {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Turbo => "Turbo",
            Self::Lora { .. } => "A LoRA of mine",
            Self::BuiltIn => "Built in",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Fast {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub way: Option<FastWay>,
    #[serde(flatten)]
    pub draw: Draw,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Recipe {
    #[serde(skip_serializing_if = "Draw::is_empty")]
    pub standard: Draw,
    #[serde(skip_serializing_if = "Fast::is_empty")]
    pub fast: Fast,
}

impl Fast {
    pub fn is_empty(&self) -> bool {
        *self == Fast::default()
    }
}

impl Recipe {
    pub fn is_empty(&self) -> bool {
        *self == Recipe::default()
    }

    pub fn over(&self, base: &Recipe) -> Recipe {
        Recipe {
            standard: self.standard.over(&base.standard),
            fast: Fast { way: self.fast.way.clone().or_else(|| base.fast.way.clone()), draw: self.fast.draw.over(&base.fast.draw) },
        }
    }

    /// One line for the set cards and the chip's menu: "Fast: Turbo · 8 steps", "Fast: HyperFlow · 6 steps".
    pub fn fast_summary(&self, m: SetModel) -> String {
        let steps = self.fast.draw.run_steps().map(|n| format!(" · {n} steps")).unwrap_or_default();
        match &self.fast.way {
            Some(FastWay::Turbo) | None => format!("Fast: {}{steps}", m.turbo_name()),
            Some(FastWay::Lora { file, strength }) => format!(
                "Fast: {} at {strength:.2}{steps}",
                file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "a LoRA".into())
            ),
            Some(FastWay::BuiltIn) => format!("Fast: built in{steps}"),
        }
    }
}

/// One named way to fill a model's roles.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelSet {
    pub name: String,
    /// The roles whose file differs from Default (in Default: from artlab's download), by role key.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub files: BTreeMap<String, Source>,
    /// The set's LoRA folder; None: Default's (the model's).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_dir: Option<PathBuf>,
    /// What differs from Default's recipe (in Default: from today's values).
    #[serde(skip_serializing_if = "Recipe::is_empty")]
    pub recipe: Recipe,
}

impl ModelSet {
    pub fn named(name: &str) -> Self {
        Self { name: name.to_string(), ..Default::default() }
    }

    /// Files of the person's own (the set cards' "2 files of your own").
    pub fn own_files(&self) -> usize {
        self.files.values().filter(|s| matches!(s, Source::File(_))).count()
    }
}

/// A model's sets and the one in use.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelSets {
    /// Before docs/setup-and-models.md#my-models: a folder for this model alone. Read once into `Settings::model_folders`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub folder: Option<PathBuf>,
    /// Default first, always.
    pub sets: Vec<ModelSet>,
    /// The set the studio uses, by name.
    #[serde(rename = "use")]
    pub in_use: String,
}

impl Default for ModelSets {
    fn default() -> Self {
        Self { folder: None, sets: vec![ModelSet::named(DEFAULT)], in_use: DEFAULT.into() }
    }
}

impl ModelSets {
    /// Default first and present, names unique and not blank, the set in use one that exists.
    pub fn normalize(&mut self) {
        match self.sets.iter().position(|s| s.name == DEFAULT) {
            Some(0) => {}
            Some(i) => {
                let d = self.sets.remove(i);
                self.sets.insert(0, d);
            }
            None => self.sets.insert(0, ModelSet::named(DEFAULT)),
        }
        let mut seen: Vec<String> = Vec::new();
        for s in &mut self.sets {
            let base = if s.name.trim().is_empty() { "Set".to_string() } else { s.name.trim().to_string() };
            let mut name = base.clone();
            let mut n = 2;
            while seen.iter().any(|x| x.eq_ignore_ascii_case(&name)) {
                name = format!("{base} {n}");
                n += 1;
            }
            s.name = name.clone();
            seen.push(name);
        }
        if self.get(&self.in_use).is_none() {
            self.in_use = DEFAULT.into();
        }
    }

    pub fn default_set(&self) -> &ModelSet {
        &self.sets[0]
    }

    pub fn get(&self, name: &str) -> Option<&ModelSet> {
        self.sets.iter().find(|s| s.name == name)
    }

    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.sets.iter().position(|s| s.name == name)
    }

    /// The set named `name`, else the one in use; whether the named one was found.
    pub fn pick(&self, name: Option<&str>) -> (&ModelSet, bool) {
        match name {
            Some(n) => match self.get(n) {
                Some(s) => (s, true),
                None => (self.default_set(), false),
            },
            None => (self.get(&self.in_use).unwrap_or(self.default_set()), true),
        }
    }

    /// Where `role`'s file comes from in `set`.
    pub fn source(&self, set: &ModelSet, role: &str) -> Source {
        set.files.get(role).or_else(|| self.default_set().files.get(role)).cloned().unwrap_or(Source::Download)
    }

    /// Whether `set` takes `role` from Default ("As Default").
    pub fn as_default(&self, set: &ModelSet, role: &str) -> bool {
        set.name != DEFAULT && !set.files.contains_key(role)
    }

    /// The whole recipe of `set`: its own values over Default's over today's.
    pub fn recipe(&self, model: SetModel, set: &ModelSet) -> Recipe {
        let base = self.default_set().recipe.over(&model.base_recipe());
        if set.name == DEFAULT { base } else { set.recipe.over(&base) }
    }

    pub fn lora_dir(&self, set: &ModelSet) -> Option<PathBuf> {
        set.lora_dir.clone().or_else(|| self.default_set().lora_dir.clone())
    }

    /// `base`, or `base 2`, `base 3` … whichever no set has yet.
    pub fn unique_name(&self, base: &str) -> String {
        let base = if base.trim().is_empty() { "New set" } else { base.trim() };
        let taken = |n: &str| self.sets.iter().any(|s| s.name.eq_ignore_ascii_case(n));
        if !taken(base) {
            return base.to_string();
        }
        (2..).map(|n| format!("{base} {n}")).find(|n| !taken(n)).unwrap()
    }

    /// A new set: Default with a name (every role "As Default"). Returns its index.
    pub fn add(&mut self, name: &str) -> usize {
        let name = self.unique_name(name);
        self.sets.push(ModelSet::named(&name));
        self.sets.len() - 1
    }

    /// A copy of set `i` (Default's copy keeps what Default holds, so it stays the same when Default changes later
    /// only where it was changed already). Returns the copy's index.
    pub fn duplicate(&mut self, i: usize) -> usize {
        let mut s = self.sets[i].clone();
        s.name = self.unique_name(&format!("{} copy", s.name));
        self.sets.push(s);
        self.sets.len() - 1
    }

    /// Rename set `i` (not Default); the set in use follows.
    pub fn rename(&mut self, i: usize, name: &str) -> Result<(), String> {
        let name = name.trim();
        if i == 0 {
            return Err("Default keeps its name.".into());
        }
        if name.is_empty() {
            return Err("A set needs a name.".into());
        }
        if self.sets.iter().enumerate().any(|(j, s)| j != i && s.name.eq_ignore_ascii_case(name)) {
            return Err(format!("There is a set called {name} already."));
        }
        if self.in_use == self.sets[i].name {
            self.in_use = name.to_string();
        }
        self.sets[i].name = name.to_string();
        Ok(())
    }

    /// Delete set `i` (not Default); the studio goes back to Default if it used it.
    pub fn delete(&mut self, i: usize) -> bool {
        if i == 0 || i >= self.sets.len() {
            return false;
        }
        let gone = self.sets.remove(i);
        if self.in_use == gone.name {
            self.in_use = DEFAULT.into();
        }
        true
    }
}

/// Every model's sets.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AllSets {
    #[serde(rename = "qwen-image-2.1")]
    pub qwen_image: ModelSets,
    #[serde(rename = "minimax-h3")]
    pub h3: ModelSets,
    #[serde(rename = "ace-music")]
    pub ace_music: ModelSets,
    pub helper: ModelSets,
}

impl AllSets {
    pub fn get(&self, m: SetModel) -> &ModelSets {
        match m {
            SetModel::QwenImage => &self.qwen_image,
            SetModel::H3 => &self.h3,
            SetModel::AceMusic => &self.ace_music,
            SetModel::Helper => &self.helper,
        }
    }

    pub fn get_mut(&mut self, m: SetModel) -> &mut ModelSets {
        match m {
            SetModel::QwenImage => &mut self.qwen_image,
            SetModel::H3 => &mut self.h3,
            SetModel::AceMusic => &mut self.ace_music,
            SetModel::Helper => &mut self.helper,
        }
    }

    pub fn normalize(&mut self) {
        for m in SetModel::ALL {
            self.get_mut(m).normalize();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_set_takes_what_it_leaves_open_from_default() {
        let mut h3 = ModelSets::default();
        let i = h3.add("HyperFlow H3 Flash");
        h3.sets[i].files.insert("fl2va".into(), Source::File("/m/hf-fl2va.gguf".into()));
        h3.sets[i].recipe.fast = Fast { way: Some(FastWay::BuiltIn), draw: Draw { steps: Some(6), ..Default::default() } };
        h3.sets[i].recipe.standard.steps = Some(8);
        let set = h3.sets[i].clone();
        assert_eq!(h3.source(&set, "fl2va"), Source::File("/m/hf-fl2va.gguf".into()));
        assert_eq!(h3.source(&set, "encoder"), Source::Download);
        assert!(h3.as_default(&set, "encoder") && !h3.as_default(&set, "fl2va"));
        let r = h3.recipe(SetModel::H3, &set);
        assert_eq!((r.standard.steps, r.fast.draw.steps, r.fast.draw.shift), (Some(8), Some(6), None));
        assert_eq!(r.fast.way, Some(FastWay::BuiltIn));
        assert_eq!(r.fast_summary(SetModel::H3), "Fast: built in · 6 steps");
        // Default's own change reaches every set that leaves the role open.
        h3.sets[0].files.insert("encoder".into(), Source::File("/m/sakura.gguf".into()));
        assert_eq!(h3.source(&set, "encoder"), Source::File("/m/sakura.gguf".into()));
        let d = h3.default_set().clone();
        assert_eq!(h3.recipe(SetModel::H3, &d).standard.steps, Some(30));
        assert_eq!(h3.recipe(SetModel::H3, &d).fast_summary(SetModel::H3), "Fast: HyperFlow · 6 steps");
    }

    #[test]
    fn names_stay_unique_and_the_set_in_use_exists() {
        let mut s = ModelSets::default();
        let a = s.add("UC");
        assert_eq!(s.add("uc"), 2);
        assert_eq!(s.sets[2].name, "uc 2");
        s.in_use = "UC".into();
        s.rename(a, "Qwen-Image 2.1 UC").unwrap();
        assert_eq!(s.in_use, "Qwen-Image 2.1 UC");
        assert!(s.rename(a, "Default").is_err() && s.rename(0, "x").is_err());
        let c = s.duplicate(a);
        assert_eq!(s.sets[c].name, "Qwen-Image 2.1 UC copy");
        assert!(s.delete(a) && !s.delete(0));
        assert_eq!(s.in_use, DEFAULT);
        assert_eq!(s.pick(Some("gone")), (s.default_set(), false));
        let mut odd = ModelSets { folder: None, sets: vec![ModelSet::named("A"), ModelSet::named("A")], in_use: "B".into() };
        odd.normalize();
        let names: Vec<_> = odd.sets.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, [DEFAULT, "A", "A 2"]);
        assert_eq!(odd.in_use, DEFAULT);
    }

    #[test]
    fn round_trips_compactly() {
        let mut all = AllSets::default();
        let i = all.h3.add("PDMD");
        all.h3.sets[i].recipe.fast.way = Some(FastWay::Lora { file: "/l/pdmd.safetensors".into(), strength: 1.0 });
        all.h3.sets[i].recipe.fast.draw.steps = Some(4);
        let text = serde_json::to_string(&all).unwrap();
        assert!(text.contains(r#""fast":{"way":{"lora":{"file":"/l/pdmd.safetensors","strength":1.0}},"steps":4}"#), "{text}");
        assert!(!text.contains("standard"), "{text}");
        let back: AllSets = serde_json::from_str(&text).unwrap();
        assert_eq!(back, all);
        let file: ModelSet = serde_json::from_str(r#"{"name":"x","files":{"vae":"download","fl2va":{"file":"/a.gguf"}}}"#).unwrap();
        assert_eq!(file.files["vae"], Source::Download);
        assert_eq!(file.own_files(), 1);
    }
}
