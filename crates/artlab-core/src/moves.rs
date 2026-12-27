//! The moves a human character can make: the presets that come with artlab (docs/rig-and-moves.md#playing-human-moves) and the
//! ones people make from a sentence.

use serde::Deserialize;

/// The presets' clips, built into the program.
macro_rules! clips {
    ($($id:literal),* $(,)?) => {
        const CLIPS: &[(&str, &[u8])] = &[$(($id, include_bytes!(concat!("../../../assets/motions/", $id, ".npz")))),*];
    };
}

clips!(
    "idle",
    "idle_look",
    "walk",
    "walk_woman",
    "run",
    "sprint",
    "jump",
    "wave",
    "hook",
    "jab",
    "one_two",
    "combo",
    "guard",
    "kick",
    "dance",
    "robot_dance",
    "sit",
    "sneak",
    "crouch_walk",
    "zombie_walk",
    "strafe_left",
    "strafe_right",
    "hit",
    "death",
    "collapse",
    "cheer",
    "roll",
    "bow",
    "pick_up",
    "sword_swing",
    "cast_spell",
);

/// The clip (`.npz`) of a preset.
pub fn clip_bytes(id: &str) -> Option<&'static [u8]> {
    CLIPS.iter().find(|(c, _)| *c == id).map(|(_, bytes)| *bytes)
}

/// What becomes of a clip's length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Play {
    /// Played from start to end: a jump.
    Once,
    /// The cycle that closes best is cut out and loops: a walk.
    Cycle,
    /// Loops with every frame, its end led back to its start: standing about.
    Whole,
}

/// A move and how to play it.
#[derive(Debug, Clone, Deserialize)]
pub struct Preset {
    pub id: String,
    pub label: String,
    pub seconds: f32,
    pub play: Play,
    /// Whether the travel is taken out, because the game moves the character. A preset's is when it loops.
    #[serde(default)]
    pub stays: Option<bool>,
    /// How much faster than Kimodo made it. Its punches are slow.
    #[serde(default = "as_made")]
    pub speed: f32,
}

fn as_made() -> f32 {
    1.0
}

impl Preset {
    pub fn in_place(&self) -> bool {
        self.stays.unwrap_or(self.loops())
    }
    pub fn loops(&self) -> bool {
        self.play != Play::Once
    }
    pub fn keep_whole(&self) -> bool {
        self.play == Play::Whole
    }
}

#[derive(Debug, Deserialize)]
struct Catalogue {
    moves: Vec<Preset>,
    renamed: std::collections::BTreeMap<String, String>,
}

fn catalogue() -> &'static Catalogue {
    static READ: std::sync::OnceLock<Catalogue> = std::sync::OnceLock::new();
    READ.get_or_init(|| serde_json::from_str(include_str!("../../../assets/motions/presets.json")).expect("presets.json is valid"))
}

/// Every preset, in the order it is offered.
pub fn presets() -> Vec<Preset> {
    catalogue().moves.clone()
}

/// A preset by its id, or by the id an earlier version gave it.
pub fn preset(id: &str) -> Option<Preset> {
    let c = catalogue();
    let id = c.renamed.get(id).map_or(id, String::as_str);
    c.moves.iter().find(|m| m.id == id).cloned()
}

/// What a new character gets when nothing is picked.
pub const DEFAULT_MOVES: [&str; 5] = ["idle", "walk", "run", "jump", "wave"];

/// Moves made from a sentence live in the Library, for every character: `<library>/moves/<id>/move.json`. A Kimodo
/// move (kimodo.cpp, docs/rig-and-moves.md#new-moves-from-a-sentence) has its `clip.npz` beside it (packed like the presets, retargeted
/// onto each rig); a UniMate move (docs/rig-and-moves.md#any-shape) keeps only the sentence and seed: its frames are made on each rig the
/// first time that rig plays it, and kept beside the rig version.
pub const OWN_DIR: &str = "moves";
/// Own moves' ids start with this, so they never clash with a preset.
pub const OWN_PREFIX: &str = "my-";

/// Which model makes an own move.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MoveEngine {
    /// NVIDIA Kimodo: one clip on its human skeleton, retargeted onto each humanoid rig.
    #[default]
    Kimodo,
    /// UniMate: made on each rig's own skeleton, humanoid or not.
    Unimate,
}

impl MoveEngine {
    pub fn label(self) -> &'static str {
        match self {
            MoveEngine::Kimodo => "Kimodo",
            MoveEngine::Unimate => "UniMate",
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, Deserialize, PartialEq)]
pub struct OwnMove {
    pub id: String,
    pub label: String,
    /// The sentence it was made from.
    pub prompt: String,
    pub seconds: f32,
    pub seed: u64,
    pub steps: u32,
    pub in_place: bool,
    /// Trim to its best repeating cycle (a walk), else play it once.
    #[serde(rename = "loop")]
    pub loop_: bool,
    pub created: chrono::DateTime<chrono::Local>,
    /// Absent in older records: those moves are Kimodo's.
    #[serde(default)]
    pub engine: MoveEngine,
    /// UniMate's prompt strength (its CFG scale; docs/rig-and-moves.md#any-shape): None is upstream's 3. Raise it (5 to 7) when a
    /// move comes out static or ignores the sentence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg: Option<f32>,
}

impl OwnMove {
    /// As a preset, for the Moves step's play rules.
    pub fn preset(&self) -> Preset {
        Preset {
            id: self.id.clone(),
            label: self.label.clone(),
            seconds: self.seconds,
            stays: Some(self.in_place),
            play: if self.loop_ { Play::Cycle } else { Play::Once },
            speed: 1.0,
        }
    }

    pub fn dir(library: &std::path::Path, id: &str) -> std::path::PathBuf {
        library.join(OWN_DIR).join(id)
    }

    pub fn clip_path(library: &std::path::Path, id: &str) -> std::path::PathBuf {
        Self::dir(library, id).join("clip.npz")
    }

    /// Where a UniMate move's frames for one rig are kept: `<rig version folder>/moves/<id>-s<seed>.f32`.
    pub fn rig_cache(&self, rig_dir: &std::path::Path) -> std::path::PathBuf {
        rig_dir.join(OWN_DIR).join(format!("{}-s{}.f32", self.id, self.seed))
    }

    /// Whether every character can play it (a Kimodo move needs a humanoid rig).
    pub fn any_skeleton(&self) -> bool {
        self.engine == MoveEngine::Unimate
    }

    /// An unused id for a move called `label`.
    pub fn new_id(library: &std::path::Path, label: &str) -> String {
        let base = format!("{OWN_PREFIX}{}", crate::library::slug(label, 32));
        let mut id = base.clone();
        let mut n = 2;
        while Self::dir(library, &id).exists() {
            id = format!("{base}-{n}");
            n += 1;
        }
        id
    }
}

/// Every own move in the Library, oldest first (a Kimodo move only with its clip).
pub fn own_moves(library: &std::path::Path) -> Vec<OwnMove> {
    let Ok(entries) = std::fs::read_dir(library.join(OWN_DIR)) else { return vec![] };
    let mut out: Vec<OwnMove> = entries
        .flatten()
        .filter_map(|e| serde_json::from_str(&std::fs::read_to_string(e.path().join("move.json")).ok()?).ok())
        .filter(|m: &OwnMove| m.engine == MoveEngine::Unimate || OwnMove::clip_path(library, &m.id).is_file())
        .collect();
    out.sort_by_key(|m| m.created);
    out
}

/// What a move is made from.
#[derive(Debug, Clone)]
pub enum MoveSource {
    /// A packed SOMA clip (a preset or a Kimodo move), retargeted onto humanoid rigs.
    Clip(std::borrow::Cow<'static, [u8]>),
    /// A UniMate move: made on the rig itself.
    Sentence(OwnMove),
}

/// A move by id: a preset, or one of the Library's own.
pub fn find(library: &std::path::Path, id: &str) -> Option<(Preset, MoveSource)> {
    if let Some(p) = preset(id) {
        return Some((p.clone(), MoveSource::Clip(std::borrow::Cow::Borrowed(clip_bytes(&p.id)?))));
    }
    let m = own_moves(library).into_iter().find(|m| m.id == id)?;
    if m.engine == MoveEngine::Unimate {
        return Some((m.preset(), MoveSource::Sentence(m)));
    }
    let bytes = std::fs::read(OwnMove::clip_path(library, &m.id)).ok()?;
    Some((m.preset(), MoveSource::Clip(std::borrow::Cow::Owned(bytes))))
}

/// A label for a move made from `prompt`: its first words.
pub fn own_label(prompt: &str) -> String {
    let words: Vec<&str> = prompt.split_whitespace().take(6).collect();
    let text = words.join(" ");
    let text = text.trim_end_matches(['.', ',', '!']);
    let mut c = text.chars();
    match c.next() {
        Some(f) => f.to_uppercase().chain(c).take(40).collect(),
        None => "New move".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_preset_has_its_clip_and_rules() {
        let all = presets();
        assert_eq!(all.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(), CLIPS.iter().map(|c| c.0).collect::<Vec<_>>());
        assert!(DEFAULT_MOVES.iter().all(|id| all.iter().any(|p| p.id == *id)));
        let rules = |id: &str| preset(id).map(|p| (p.loops(), p.keep_whole(), p.in_place())).unwrap();
        assert_eq!(rules("walk"), (true, false, true));
        assert_eq!(rules("idle"), (true, true, true));
        assert_eq!(rules("jump"), (false, false, false));
        assert!(preset("jab").unwrap().speed > 1.0 && preset("bow").unwrap().speed == 1.0);
    }

    #[test]
    fn ids_of_earlier_versions_still_work() {
        assert_eq!(preset("run_b").unwrap().id, "run");
        assert_eq!(preset("death_2").unwrap().id, "collapse");
        assert!(catalogue().renamed.iter().all(|(old, new)| clip_bytes(old).is_none() && clip_bytes(new).is_some()));
        assert!(preset("moonwalk").is_none());
    }

    #[test]
    fn own_moves_play_as_they_were_made() {
        let once = OwnMove {
            id: "my-cartwheel".into(),
            label: "Cartwheel".into(),
            prompt: "a person does a cartwheel".into(),
            seconds: 4.0,
            seed: 1,
            steps: 100,
            in_place: false,
            loop_: false,
            created: chrono::Local::now(),
            engine: MoveEngine::Kimodo,
            cfg: None,
        };
        let p = once.preset();
        assert!(!p.loops() && !p.in_place() && !p.keep_whole());
        let cycle = OwnMove { in_place: true, loop_: true, ..once }.preset();
        assert!(cycle.loops() && cycle.in_place() && !cycle.keep_whole());
        assert_eq!(own_label("a person walks slowly, then stops and waves."), "A person walks slowly, then stops");
    }

    #[test]
    fn unimate_moves_need_no_clip() {
        let dir = tempfile::tempdir().unwrap();
        let lib = dir.path();
        let m = OwnMove {
            id: "my-swim".into(),
            label: "Swim".into(),
            prompt: "An object swims.".into(),
            seconds: 2.0,
            seed: 9,
            steps: 0,
            in_place: true,
            loop_: true,
            created: chrono::Local::now(),
            engine: MoveEngine::Unimate,
            cfg: Some(6.0),
        };
        std::fs::create_dir_all(OwnMove::dir(lib, &m.id)).unwrap();
        std::fs::write(OwnMove::dir(lib, &m.id).join("move.json"), serde_json::to_string(&m).unwrap()).unwrap();
        // A Kimodo move without its clip is skipped; an old move.json (no engine) reads as Kimodo.
        let old = r#"{"id":"my-old","label":"Old","prompt":"p","seconds":2,"seed":1,"steps":100,"in_place":false,"loop":false,"created":"2026-11-22T10:00:00+01:00"}"#;
        std::fs::create_dir_all(OwnMove::dir(lib, "my-old")).unwrap();
        std::fs::write(OwnMove::dir(lib, "my-old").join("move.json"), old).unwrap();
        let all = own_moves(lib);
        assert_eq!(all.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(), ["my-swim"]);
        assert!(matches!(find(lib, "my-swim"), Some((_, MoveSource::Sentence(_)))));
        assert!(matches!(find(lib, "walk"), Some((_, MoveSource::Clip(_)))));
        assert_eq!(m.rig_cache(std::path::Path::new("/a/rig-2")), std::path::PathBuf::from("/a/rig-2/moves/my-swim-s9.f32"));
        let parsed: OwnMove = serde_json::from_str(old).unwrap();
        assert_eq!(parsed.engine, MoveEngine::Kimodo);
    }
}
