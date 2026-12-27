//! Records of the Music studio (docs/music-studio.md#records): singles, EPs and albums. A record is an ordinary asset (`Want::Record`): its
//! covers are Picture versions, its name is the title, and [`RecordInfo`] in its `asset.json` holds the artist, the
//! artist style and the songs in order. Songs are music assets of their own and may be on several records; a planned
//! song (a name and its wording, no music yet) lives only in the record.

use std::collections::HashSet;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::plan::{Have, Step, Want};
use crate::{Asset, AssetId, Library};

/// A label: it sets no limit on the songs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordKind {
    Single,
    Ep,
    #[default]
    Album,
}

impl RecordKind {
    pub const ALL: [RecordKind; 3] = [Self::Single, Self::Ep, Self::Album];

    pub fn label(self) -> &'static str {
        match self {
            Self::Single => "Single",
            Self::Ep => "EP",
            Self::Album => "Album",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Ep => "ep",
            Self::Album => "album",
        }
    }

    pub fn from_key(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.key().eq_ignore_ascii_case(s.trim()))
    }
}

/// How the artist style and a song's own words become the one description ACE Music reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Joined {
    /// The style, then the song's words, as they are.
    #[default]
    AsWritten,
    /// One paragraph by the prompt helper, in which the song wins where the two disagree (docs/music-studio.md#records).
    Blended,
}

/// A song thought up but not made yet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SongPlan {
    pub name: String,
    /// The song's own wording, without the artist style.
    pub words: String,
    pub vocals: bool,
    /// Empty for a song with vocals: the helper writes them before it is made.
    pub lyrics: String,
    /// A lyric language code, or "auto".
    pub language: String,
    pub seconds: f32,
}

impl Default for SongPlan {
    fn default() -> Self {
        Self { name: String::new(), words: String::new(), vocals: false, lyrics: String::new(), language: "auto".into(), seconds: 120.0 }
    }
}

/// One place on a record: a song of the Library, or a planned one.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RecordSong {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub song: Option<AssetId>,
    /// What it was thought up as. Kept once it is being made: a run that stops leaves a song without music, and this
    /// is then what it is made from again.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan: Option<SongPlan>,
}

impl RecordSong {
    pub fn of(song: &str) -> Self {
        Self { song: Some(song.to_string()), plan: None }
    }

    pub fn planned(plan: SongPlan) -> Self {
        Self { song: None, plan: Some(plan) }
    }

    pub fn id(&self) -> Option<&str> {
        self.song.as_deref()
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RecordInfo {
    pub kind: RecordKind,
    pub artist: String,
    /// The one description every song of this record starts from.
    pub style: String,
    pub joined: Joined,
    pub songs: Vec<RecordSong>,
}

impl RecordInfo {
    pub fn song_ids(&self) -> impl Iterator<Item = &str> {
        self.songs.iter().filter_map(|s| s.id())
    }

    pub fn holds(&self, song: &str) -> bool {
        self.song_ids().any(|s| s == song)
    }

    /// Move the song at `from` so that it stands at `to`.
    pub fn move_song(&mut self, from: usize, to: usize) -> Result<()> {
        if from >= self.songs.len() || to >= self.songs.len() {
            bail!("The record has {} songs.", self.songs.len());
        }
        let s = self.songs.remove(from);
        self.songs.insert(to, s);
        Ok(())
    }
}

/// The style and the song's words in one text, as [`Joined::AsWritten`] has it. An instrumental says so when there is a
/// style, because artist styles usually name a voice.
pub fn join_words(style: &str, song: &str, vocals: bool) -> String {
    let (style, song) = (style.trim(), song.trim());
    if style.is_empty() {
        return song.to_string();
    }
    let mut out = String::new();
    for part in [style, song, if vocals { "" } else { "Instrumental, no vocals." }] {
        if part.is_empty() {
            continue;
        }
        if !out.is_empty() {
            if !out.ends_with(['.', '!', '?', ';', ':', ',']) {
                out.push('.');
            }
            out.push(' ');
        }
        out.push_str(part);
    }
    out
}

/// Whether two artist names are the same one.
fn same_artist(a: &str, b: &str) -> bool {
    !a.trim().is_empty() && a.trim().to_lowercase() == b.trim().to_lowercase()
}

/// The artist's latest record among `assets` (newest first, as the Library lists them), other than `not`.
pub fn latest_of<'a>(assets: &'a [Asset], artist: &str, not: Option<&str>) -> Option<&'a Asset> {
    assets.iter().find(|a| {
        Some(a.id.as_str()) != not && a.record.as_ref().is_some_and(|r| same_artist(&r.artist, artist) && !r.style.trim().is_empty())
    })
}

/// The records among `assets` that `song` is on.
pub fn with_song<'a>(assets: &'a [Asset], song: &str) -> impl Iterator<Item = &'a Asset> {
    assets.iter().filter(move |a| a.record.as_ref().is_some_and(|r| r.holds(song)))
}

impl Library {
    /// A new, empty record.
    pub fn create_record(&self, title: &str, info: RecordInfo) -> Result<Asset> {
        let title: String = title.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(80).collect();
        if title.is_empty() {
            bail!("Give the record a title first.");
        }
        let mut a = self.create(Have::Idea, Want::Record, &title, "", 0, vec![Step::Picture])?;
        self.modify(&mut a, |a| {
            a.name = title;
            a.record = Some(info);
            Ok(())
        })?;
        Ok(a)
    }

    /// Change a record as it is on disk now. While hidden assets are shown it is hidden with that (docs/hidden-assets.md#hiding).
    pub fn change_record<T>(&self, id: &str, change: impl FnOnce(&mut RecordInfo) -> Result<T>) -> Result<(Asset, T)> {
        let mut a = self.load(id)?;
        let hide = self.hides_new();
        let out = self.modify(&mut a, |a| {
            let name = a.name.clone();
            let Some(info) = a.record.as_mut() else { bail!("\"{name}\" isn't a record.") };
            let out = change(info)?;
            a.hidden |= hide;
            Ok(out)
        })?;
        Ok((a, out))
    }

    /// Put a song at the end of a record. Nothing happens when it is on it already.
    pub fn add_song(&self, record: &str, song: &str) -> Result<Asset> {
        let s = self.load(song)?;
        if s.want != Want::Music {
            bail!("\"{}\" isn't a song.", s.name);
        }
        Ok(self
            .change_record(record, |r| {
                if !r.holds(song) {
                    r.songs.push(RecordSong::of(song));
                }
                Ok(())
            })?
            .0)
    }

    /// Take a song off a record; the song itself stays in the Library.
    pub fn remove_song(&self, record: &str, song: &str) -> Result<Asset> {
        Ok(self
            .change_record(record, |r| {
                let n = r.songs.len();
                r.songs.retain(|s| s.id() != Some(song));
                if r.songs.len() == n {
                    bail!("That song isn't on the record.");
                }
                Ok(())
            })?
            .0)
    }

    /// Hide or show an asset. A record takes its songs along, but a song that is also on a record left in sight stays
    /// (docs/music-studio.md#records). Returns the ids changed.
    pub fn set_hidden_with_songs(&self, id: &str, hidden: bool) -> Result<Vec<AssetId>> {
        let a = self.load(id)?;
        let mut ids = vec![a.id.clone()];
        if let Some(r) = &a.record {
            let mut stay: HashSet<AssetId> = HashSet::new();
            if hidden {
                for other in self.list().iter().filter(|o| o.id != a.id && !o.hidden) {
                    stay.extend(other.record.iter().flat_map(|r| r.song_ids()).map(String::from));
                }
            }
            ids.extend(r.song_ids().filter(|s| !stay.contains(*s) && self.load(s).is_ok()).map(String::from));
        }
        if let Some(f) = &a.film {
            let mut stay: HashSet<AssetId> = HashSet::new();
            if hidden {
                for other in self.list().iter().filter(|o| o.id != a.id && !o.hidden) {
                    if let Some(of) = &other.film {
                        stay.extend(of.asset_ids());
                    }
                }
            }
            for cid in f.asset_ids() {
                if !stay.contains(&cid)
                    && let Ok(ca) = self.load(&cid)
                    && ca.want == Want::Video
                    && !ids.contains(&cid)
                {
                    ids.push(cid);
                }
            }
        }
        for id in &ids {
            self.set_hidden(id, hidden)?;
        }
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn song(lib: &Library, words: &str) -> Asset {
        lib.create(Have::Idea, Want::Music, words, words, 1, vec![Step::Music]).unwrap()
    }

    #[test]
    fn style_and_song_become_one_text() {
        assert_eq!(join_words("", " slow piano ", false), "slow piano");
        assert_eq!(join_words("Dark synthwave", "a night train", true), "Dark synthwave. a night train");
        assert_eq!(
            join_words("Dark synthwave, breathy alto.", "A night train.", false),
            "Dark synthwave, breathy alto. A night train. Instrumental, no vocals."
        );
        assert_eq!(join_words("Dark synthwave.", "", true), "Dark synthwave.");
    }

    #[test]
    fn songs_go_on_off_and_around() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib")).with_trash(dir.path().join("trash"));
        assert!(lib.create_record("  ", RecordInfo::default()).is_err());
        let r = lib.create_record("Glass  Harbour", RecordInfo { artist: "Mira Vale".into(), ..Default::default() }).unwrap();
        assert_eq!((r.name.as_str(), r.want), ("Glass Harbour", Want::Record));
        let ids: Vec<_> = ["one", "two", "three"].iter().map(|w| song(&lib, w).id).collect();
        for id in ids.iter().chain(&ids[..1]) {
            lib.add_song(&r.id, id).unwrap();
        }
        assert!(lib.add_song(&r.id, &r.id).is_err(), "a record is no song");
        assert!(lib.add_song(&ids[0], &ids[1]).is_err(), "a song is no record");
        let order = || lib.load(&r.id).unwrap().record.unwrap().song_ids().map(String::from).collect::<Vec<_>>();
        assert_eq!(order(), ids);
        lib.change_record(&r.id, |r| r.move_song(2, 0)).unwrap();
        assert_eq!(order(), [&ids[2], &ids[0], &ids[1]].map(String::clone));
        assert!(lib.change_record(&r.id, |r| r.move_song(3, 0)).is_err());
        lib.remove_song(&r.id, &ids[0]).unwrap();
        assert!(lib.remove_song(&r.id, &ids[0]).is_err());
        lib.delete_asset(&r.id).unwrap();
        assert!(ids.iter().all(|id| lib.load(id).is_ok()), "deleting a record keeps its songs");
        // An ordinary asset's file says nothing about records.
        assert!(!std::fs::read_to_string(lib.dir(&ids[0]).join("asset.json")).unwrap().contains("record"));
    }

    #[test]
    fn planned_songs_survive_the_file() {
        let info = RecordInfo {
            kind: RecordKind::Ep,
            songs: vec![RecordSong::of("a"), RecordSong::planned(SongPlan { name: "Low Tide".into(), ..Default::default() })],
            ..Default::default()
        };
        let back: RecordInfo = serde_json::from_str(&serde_json::to_string(&info).unwrap()).unwrap();
        assert_eq!(back, info);
    }

    #[test]
    fn a_record_hides_its_songs_but_not_those_seen_elsewhere() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let (a, b) = (song(&lib, "a"), song(&lib, "b"));
        let album = lib.create_record("Album", RecordInfo::default()).unwrap();
        let single = lib.create_record("Single", RecordInfo::default()).unwrap();
        lib.add_song(&album.id, &a.id).unwrap();
        lib.add_song(&album.id, &b.id).unwrap();
        lib.add_song(&single.id, &a.id).unwrap();
        let hidden = |id: &str| lib.load(id).unwrap().hidden;
        assert_eq!(lib.set_hidden_with_songs(&album.id, true).unwrap(), [album.id.clone(), b.id.clone()]);
        assert!(hidden(&album.id) && hidden(&b.id) && !hidden(&a.id));
        lib.set_hidden_with_songs(&single.id, true).unwrap();
        assert!(hidden(&a.id), "no record in sight has it any more");
        lib.set_hidden_with_songs(&album.id, false).unwrap();
        assert!(!hidden(&a.id) && !hidden(&b.id));
    }

    #[test]
    fn the_artists_latest_record_is_found() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path());
        let of = |artist: &str, style: &str| RecordInfo { artist: artist.into(), style: style.into(), ..Default::default() };
        lib.create_record("One", of("Mira Vale", "old")).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let two = lib.create_record("Two", of("mira vale ", "new")).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        lib.create_record("Three", of("Mira Vale", "")).unwrap();
        let all = lib.list();
        assert_eq!(latest_of(&all, "Mira Vale", None).map(|a| a.id.clone()), Some(two.id.clone()));
        assert_eq!(latest_of(&all, "Mira Vale", Some(&two.id)).unwrap().name, "One");
        assert!(latest_of(&all, "", None).is_none());
    }
}
