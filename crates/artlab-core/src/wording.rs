//! The prompt helper's instructions of the person's own (docs/prompt-helper.md#your-own-instructions): per task, instructions in place of
//! artlab's, which one runs (Automatic, artlab's, or one by name), and LoRA files an instruction is linked to.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// What the helper is asked to do, as far as its instruction goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WordingTask {
    /// Image › Generate: a description to draw from.
    #[default]
    Image,
    /// Image › Edit and Compose: an edit of the pictures.
    ImageEdit,
    /// Image › Generate › Describe a picture.
    Describe,
    /// Video › Generate and References › Describe a video.
    DescribeVideo,
    /// Music › Generate: ACE Music's description.
    Music,
    /// Music › Generate: Write, Shorten and Extend lyrics.
    Lyrics,
    /// Video › Generate, References and Extend: H3's form.
    Video,
    /// Video › Edit: H3's editing form.
    VideoEdit,
    /// Change wording, in every box: the prompt with one change.
    Change,
    /// Change wording with the result to look at: the prompt corrected by what came of it
    /// (docs/prompt-helper.md#change-wording-from-the-result).
    ChangeSeen,
    /// Music, a song on a record: the artist style and the song's words as one description (docs/music-studio.md#records).
    Blend,
    /// Music › Records › Cover: a description to draw from, written from the record.
    Cover,
    /// Music › Records › Track list: names and wording of new songs.
    TrackList,
}

impl WordingTask {
    pub const ALL: [WordingTask; 13] = [
        Self::Image,
        Self::ImageEdit,
        Self::Describe,
        Self::Music,
        Self::Lyrics,
        Self::Blend,
        Self::TrackList,
        Self::Cover,
        Self::Video,
        Self::VideoEdit,
        Self::DescribeVideo,
        Self::Change,
        Self::ChangeSeen,
    ];

    /// A short name for tabs and menus.
    pub fn label(self) -> &'static str {
        match self {
            Self::Image => "Pictures",
            Self::ImageEdit => "Picture edits",
            Self::Describe => "Describe a picture",
            Self::DescribeVideo => "Describe a video",
            Self::Music => "Music description",
            Self::Lyrics => "Lyrics",
            Self::Video => "Video",
            Self::VideoEdit => "Video edits",
            Self::Change => "Change wording",
            Self::ChangeSeen => "Change from result",
            Self::Blend => "Style and song",
            Self::Cover => "Record cover",
            Self::TrackList => "Track list",
        }
    }

    /// Where it runs.
    pub fn where_used(self) -> &'static str {
        match self {
            Self::Image => "Image › Generate › Improve wording",
            Self::ImageEdit => "Image › Edit, Inpaint and Compose › Improve wording",
            Self::Describe => "Image › Generate › Describe a picture",
            Self::DescribeVideo => "Video › Generate and References › Describe a video",
            Self::Music => "Music › Generate › Improve wording",
            Self::Lyrics => "Music › Generate › Write lyrics, Shorten, Extend",
            Self::Video => "Video › Generate, References and Extend › Improve wording",
            Self::VideoEdit => "Video › Edit › Improve wording",
            Self::Change => "Change wording, under every text box the helper works on",
            Self::ChangeSeen => "Change wording with “Look at the result” on",
            Self::Blend => "Music › Generate, for a song on a record: With the artist style › Blended",
            Self::Cover => "Music › Records › Make a cover › Write it from the record",
            Self::TrackList => "Music › Records › Suggest songs",
        }
    }

    /// Whether the forms of this task have LoRAs an instruction can be linked to.
    pub fn has_loras(self) -> bool {
        matches!(self, Self::Image | Self::ImageEdit | Self::Video | Self::VideoEdit)
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::ImageEdit => "image-edit",
            Self::Describe => "describe",
            Self::DescribeVideo => "describe-video",
            Self::Music => "music",
            Self::Lyrics => "lyrics",
            Self::Video => "video",
            Self::VideoEdit => "video-edit",
            Self::Change => "change",
            Self::ChangeSeen => "change-result",
            Self::Blend => "blend",
            Self::Cover => "cover",
            Self::TrackList => "track-list",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.key() == key)
    }
}

/// An instruction of the person's own.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Instruction {
    pub name: String,
    pub task: WordingTask,
    pub text: String,
    /// LoRA file names (not paths); when one of them is on, Automatic picks this instruction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loras: Vec<String>,
}

/// Which instruction runs for a task.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Choice {
    /// One linked to a LoRA that is on, else artlab's.
    #[default]
    Auto,
    Artlab,
    Mine(String),
}

/// What runs, once picked.
#[derive(Debug, Clone, PartialEq)]
pub enum Picked<'a> {
    Artlab,
    /// The person's, and whether a LoRA picked it (Automatic).
    Mine(&'a Instruction, Option<String>),
}

impl Picked<'_> {
    /// The text to send in place of artlab's instruction.
    pub fn text(&self) -> Option<String> {
        match self {
            Picked::Artlab => None,
            Picked::Mine(i, _) => Some(i.text.clone()),
        }
    }

    /// The name shown in the menu ("artlab's", "Sakura").
    pub fn name(&self) -> String {
        match self {
            Picked::Artlab => "artlab's".into(),
            Picked::Mine(i, _) => i.name.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Instructions {
    pub mine: Vec<Instruction>,
    #[serde(rename = "use", skip_serializing_if = "BTreeMap::is_empty")]
    pub choice: BTreeMap<WordingTask, Choice>,
}

/// A LoRA's file name from a name or path ("sub/sakura.safetensors" → "sakura.safetensors").
pub fn lora_name(s: &str) -> String {
    let s = s.trim();
    s.rsplit(['/', '\\']).next().unwrap_or(s).to_string()
}

impl Instructions {
    /// The person's instructions for `task`.
    pub fn of(&self, task: WordingTask) -> impl Iterator<Item = &Instruction> {
        self.mine.iter().filter(move |i| i.task == task)
    }

    pub fn find(&self, task: WordingTask, name: &str) -> Option<&Instruction> {
        self.of(task).find(|i| i.name == name)
    }

    pub fn index_of(&self, task: WordingTask, name: &str) -> Option<usize> {
        self.mine.iter().position(|i| i.task == task && i.name == name)
    }

    pub fn choice(&self, task: WordingTask) -> Choice {
        self.choice.get(&task).cloned().unwrap_or_default()
    }

    pub fn set_choice(&mut self, task: WordingTask, c: Choice) {
        if c == Choice::Auto {
            self.choice.remove(&task);
        } else {
            self.choice.insert(task, c);
        }
    }

    /// The instruction linked to one of `loras_on` (names or paths), first in the list wins.
    pub fn linked<'a>(&'a self, task: WordingTask, loras_on: &[String]) -> Option<(&'a Instruction, String)> {
        let on: Vec<String> = loras_on.iter().map(|l| lora_name(l)).collect();
        self.of(task)
            .find_map(|i| on.iter().find(|o| i.loras.iter().any(|l| o.eq_ignore_ascii_case(&lora_name(l)))).map(|o| (i, o.clone())))
    }

    /// Which instruction runs for `task` with these LoRAs on. A choice of an instruction that is gone falls back to
    /// Automatic.
    pub fn pick(&self, task: WordingTask, loras_on: &[String]) -> Picked<'_> {
        match self.choice(task) {
            Choice::Artlab => Picked::Artlab,
            Choice::Mine(n) if self.find(task, &n).is_some() => Picked::Mine(self.find(task, &n).unwrap(), None),
            _ => match self.linked(task, loras_on) {
                Some((i, l)) => Picked::Mine(i, Some(l)),
                None => Picked::Artlab,
            },
        }
    }

    /// A name for a new instruction of `task` not taken yet ("Mine", "Mine 2").
    pub fn free_name(&self, task: WordingTask, base: &str) -> String {
        let base = if base.trim().is_empty() { "Mine" } else { base.trim() };
        let mut name = base.to_string();
        let mut n = 2;
        while self.of(task).any(|i| i.name.eq_ignore_ascii_case(&name)) {
            name = format!("{base} {n}");
            n += 1;
        }
        name
    }

    /// Add an instruction; returns its index.
    pub fn add(&mut self, task: WordingTask, name: &str, text: String) -> usize {
        let name = self.free_name(task, name);
        self.mine.push(Instruction { name, task, text, loras: Vec::new() });
        self.mine.len() - 1
    }

    /// Rename the instruction at `i` (the choice follows it).
    pub fn rename(&mut self, i: usize, new: &str) -> Result<(), String> {
        let new = new.trim();
        let task = self.mine[i].task;
        if new.is_empty() {
            return Err("A name, please.".into());
        }
        if self.of(task).any(|x| x.name.eq_ignore_ascii_case(new) && x.name != self.mine[i].name) {
            return Err(format!("There is an instruction named {new} already."));
        }
        let old = std::mem::replace(&mut self.mine[i].name, new.to_string());
        if self.choice(task) == Choice::Mine(old) {
            self.choice.insert(task, Choice::Mine(new.to_string()));
        }
        Ok(())
    }

    /// Delete the instruction at `i` (a choice of it goes back to Automatic).
    pub fn delete(&mut self, i: usize) {
        let gone = self.mine.remove(i);
        if self.choice(gone.task) == Choice::Mine(gone.name) {
            self.choice.remove(&gone.task);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_two() -> Instructions {
        let mut w = Instructions::default();
        let a = w.add(WordingTask::Image, "Sakura", "Write tags.".into());
        w.mine[a].loras = vec!["sakura.safetensors".into()];
        w.add(WordingTask::Image, "Short", "Be brief.".into());
        w
    }

    #[test]
    fn automatic_takes_a_linked_lora_else_artlabs() {
        let w = with_two();
        assert_eq!(w.pick(WordingTask::Image, &[]), Picked::Artlab);
        let p = w.pick(WordingTask::Image, &["/loras/anime/Sakura.safetensors".into()]);
        assert_eq!((p.name(), p.text()), ("Sakura".to_string(), Some("Write tags.".to_string())));
        assert!(matches!(p, Picked::Mine(_, Some(ref l)) if l == "Sakura.safetensors"));
        // Another task doesn't see it.
        assert_eq!(w.pick(WordingTask::Video, &["sakura.safetensors".into()]), Picked::Artlab);
    }

    #[test]
    fn a_choice_by_hand_wins_and_follows_renames() {
        let mut w = with_two();
        w.set_choice(WordingTask::Image, Choice::Artlab);
        assert_eq!(w.pick(WordingTask::Image, &["sakura.safetensors".into()]), Picked::Artlab);
        w.set_choice(WordingTask::Image, Choice::Mine("Short".into()));
        assert_eq!(w.pick(WordingTask::Image, &["sakura.safetensors".into()]).name(), "Short");
        let i = w.index_of(WordingTask::Image, "Short").unwrap();
        w.rename(i, "Brief").unwrap();
        assert_eq!(w.choice(WordingTask::Image), Choice::Mine("Brief".into()));
        assert!(w.rename(i, "sakura").is_err());
        w.delete(i);
        assert_eq!(w.choice(WordingTask::Image), Choice::Auto);
        assert_eq!(w.free_name(WordingTask::Image, "Sakura"), "Sakura 2");
    }

    #[test]
    fn round_trip() {
        let mut w = with_two();
        w.set_choice(WordingTask::Lyrics, Choice::Artlab);
        w.set_choice(WordingTask::Image, Choice::Mine("Short".into()));
        let s = serde_json::to_string(&w).unwrap();
        assert!(s.contains("\"use\"") && s.contains("\"lyrics\":\"artlab\"") && s.contains("{\"mine\":\"Short\"}"), "{s}");
        assert_eq!(serde_json::from_str::<Instructions>(&s).unwrap(), w);
        assert_eq!(serde_json::from_str::<Instructions>("{}").unwrap(), Instructions::default());
    }
}
