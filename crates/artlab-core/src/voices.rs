//! Reusable voices for Music › Voice conversion (docs/music-studio.md#voice-designer):
//! created with Qwen3-TTS 1.7B VoiceDesign, imported from an existing audio sample (+ optional transcript/notes),
//! or captured from a separated vocal stem.
//!
//! Each voice lives in `<library>/voices/<id>/` (or `<vault>/voices/<id>/` when created while hidden assets are
//! shown and encrypted) with `voice.json`, `voice.wav` (24 kHz mono PCM16), and `voice.wav.provenance.json`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};

use crate::{AssetId, Library};

/// Folder name inside the library (or vault) where saved voices live.
pub const VOICES_DIR: &str = "voices";
/// Filename of the voice profile metadata inside each voice folder.
pub const META_FILE: &str = "voice.json";
/// Filename of the 24 kHz mono reference WAV inside each voice folder.
pub const AUDIO_FILE: &str = "voice.wav";

/// Where a saved voice came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VoiceSource {
    /// Synthesized from a voice description with Qwen3-TTS 1.7B VoiceDesign.
    Designed {
        instruct: String,
        #[serde(default)]
        text: String,
        #[serde(default)]
        language: String,
        #[serde(default)]
        seed: u64,
    },
    /// Imported from an audio file on disk or captured from a song's separated vocals stem.
    Sample {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        original_file: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        from_asset: Option<AssetId>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        from_unit: Option<String>,
    },
}

/// One saved reusable voice in the Music studio.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceProfile {
    pub id: String,
    pub name: String,
    pub created: DateTime<Local>,
    /// Length of `voice.wav` in seconds.
    #[serde(default)]
    pub seconds: f64,
    pub source: VoiceSource,
    /// Spoken sample text (for designed voices) or optional transcript of the audio sample.
    #[serde(default)]
    pub text: String,
    /// Voice description or user notes.
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub hidden: bool,
}

impl VoiceProfile {
    pub fn is_designed(&self) -> bool {
        matches!(self.source, VoiceSource::Designed { .. })
    }

    /// Short one-line summary for list cards and pickers.
    pub fn summary(&self) -> String {
        match &self.source {
            VoiceSource::Designed { instruct, .. } => {
                if !instruct.trim().is_empty() {
                    instruct.trim().to_string()
                } else if !self.notes.trim().is_empty() {
                    self.notes.trim().to_string()
                } else {
                    "Designed voice".into()
                }
            }
            VoiceSource::Sample { original_file, from_asset, .. } => {
                if !self.notes.trim().is_empty() {
                    self.notes.trim().to_string()
                } else if !self.text.trim().is_empty() {
                    format!("“{}”", self.text.trim())
                } else if from_asset.is_some() {
                    "Captured from song vocals".into()
                } else if let Some(file) = original_file {
                    format!("Sample · {file}")
                } else {
                    "Audio sample".into()
                }
            }
        }
    }
}

/// Generate a unique, file-name-safe voice id for `name`.
pub fn new_id(lib: &Library, name: &str) -> String {
    let created = Local::now();
    let slug = if lib.hides_new() { String::new() } else { crate::library::slug(name, 28) };
    let base = format!("voice-{}-{}", created.format("%Y%m%d-%H%M%S"), if slug.is_empty() { "v" } else { &slug });
    let mut id = base.clone();
    let mut n = 2usize;
    while find_dir(lib, &id).is_some() || lib.root().join(VOICES_DIR).join(&id).exists() {
        id = format!("{base}-{n}");
        n += 1;
    }
    id
}

/// Where a new voice with `id` is created: in the vault when hiding + vault open, else `<library>/voices/<id>`.
pub fn target_dir(lib: &Library, id: &str) -> Result<PathBuf> {
    if !Library::valid_id(id) {
        bail!("{id:?} is not a valid voice id");
    }
    Ok(lib.voices_root().join(id))
}

/// Locate an existing voice folder (checking open vault first, then plain library).
pub fn find_dir(lib: &Library, id: &str) -> Option<PathBuf> {
    if !Library::valid_id(id) {
        return None;
    }
    if let Some(vault_root) = lib.vault_voices_root() {
        let p = vault_root.join(id);
        if p.join(META_FILE).is_file() {
            return Some(p);
        }
    }
    let plain = lib.root().join(VOICES_DIR).join(id);
    if plain.join(META_FILE).is_file() { Some(plain) } else { None }
}

/// Atomically write `voice.json` into `dir`.
pub fn write_profile(dir: &Path, profile: &VoiceProfile) -> Result<()> {
    static N: AtomicU64 = AtomicU64::new(0);
    if !Library::valid_id(&profile.id) {
        bail!("{:?} is not a valid voice id", profile.id);
    }
    std::fs::create_dir_all(dir)?;
    let path = dir.join(META_FILE);
    let tmp = dir.join(format!("{META_FILE}.{}-{}.tmp", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let json = serde_json::to_string_pretty(profile)?;
    let res = std::fs::write(&tmp, json).and_then(|_| std::fs::rename(&tmp, &path));
    if let Err(e) = res {
        std::fs::remove_file(&tmp).ok();
        return Err(e).with_context(|| format!("writing {}", path.display()));
    }
    Ok(())
}

fn read_dir_voices(root: &Path, out: &mut Vec<(VoiceProfile, PathBuf)>) {
    let Ok(entries) = std::fs::read_dir(root) else { return };
    for entry in entries.flatten() {
        let dir = entry.path();
        let meta = dir.join(META_FILE);
        let audio = dir.join(AUDIO_FILE);
        if !meta.is_file() || !audio.is_file() {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&meta) else { continue };
        let Ok(profile) = serde_json::from_str::<VoiceProfile>(&text) else { continue };
        if !Library::valid_id(&profile.id) {
            continue;
        }
        out.push((profile, audio));
    }
}

/// Every saved voice in the library, newest first. Hidden voices are included only when `include_hidden` is true.
pub fn list(lib: &Library, include_hidden: bool) -> Vec<(VoiceProfile, PathBuf)> {
    let mut out = Vec::new();
    read_dir_voices(&lib.root().join(VOICES_DIR), &mut out);
    if include_hidden && let Some(vault_root) = lib.vault_voices_root() {
        read_dir_voices(&vault_root, &mut out);
    }
    out.retain(|(v, _)| include_hidden || !v.hidden);
    out.sort_by(|a, b| b.0.created.cmp(&a.0.created).then_with(|| a.0.id.cmp(&b.0.id)));
    out
}

/// Load a single voice by `id` (or exact case-insensitive name match as fallback for CLI ergonomics).
pub fn resolve(lib: &Library, query: &str, include_hidden: bool) -> Result<(VoiceProfile, PathBuf)> {
    let q = query.trim();
    if q.is_empty() {
        bail!("Voice name or id is empty.");
    }
    if Library::valid_id(q)
        && let Some(dir) = find_dir(lib, q)
    {
        let profile: VoiceProfile = serde_json::from_str(&std::fs::read_to_string(dir.join(META_FILE))?)?;
        if !include_hidden && profile.hidden {
            bail!("Voice {q:?} is hidden (pass --hidden to use hidden voices).");
        }
        let audio = dir.join(AUDIO_FILE);
        if !audio.is_file() {
            bail!("Voice {q:?} is missing its audio file ({}).", audio.display());
        }
        return Ok((profile, audio));
    }
    let all = list(lib, include_hidden);
    let matches: Vec<_> = all.into_iter().filter(|(v, _)| v.name.eq_ignore_ascii_case(q)).collect();
    match matches.len() {
        1 => Ok(matches.into_iter().next().unwrap()),
        0 => bail!("No saved voice matching {q:?}. List voices with `artlab music voices`."),
        n => bail!("{n} saved voices are named {q:?}; pass the voice id instead."),
    }
}

/// Rename a saved voice.
pub fn rename(lib: &Library, id: &str, name: &str) -> Result<VoiceProfile> {
    let clean = name.trim();
    if clean.is_empty() {
        bail!("Voice name cannot be empty.");
    }
    let dir = find_dir(lib, id).with_context(|| format!("voice {id:?} not found"))?;
    let mut profile: VoiceProfile = serde_json::from_str(&std::fs::read_to_string(dir.join(META_FILE))?)?;
    profile.name = clean.chars().take(60).collect();
    write_profile(&dir, &profile)?;
    Ok(profile)
}

/// Update optional transcript text and notes on a saved voice.
pub fn update_details(lib: &Library, id: &str, text: String, notes: String) -> Result<VoiceProfile> {
    let dir = find_dir(lib, id).with_context(|| format!("voice {id:?} not found"))?;
    let mut profile: VoiceProfile = serde_json::from_str(&std::fs::read_to_string(dir.join(META_FILE))?)?;
    profile.text = text;
    profile.notes = notes;
    write_profile(&dir, &profile)?;
    Ok(profile)
}

/// Move a saved voice folder to the trash.
pub fn delete(lib: &Library, id: &str) -> Result<()> {
    let dir = find_dir(lib, id).with_context(|| format!("voice {id:?} not found"))?;
    lib.discard_path(&dir)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_list_resolve_rename_and_delete() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib"));
        let id = new_id(&lib, "Warm Alto");
        let vdir = target_dir(&lib, &id).unwrap();
        std::fs::create_dir_all(&vdir).unwrap();
        std::fs::write(vdir.join(AUDIO_FILE), b"RIFF....WAVE").unwrap();
        let prof = VoiceProfile {
            id: id.clone(),
            name: "Warm Alto".into(),
            created: Local::now(),
            seconds: 6.5,
            source: VoiceSource::Designed {
                instruct: "Warm husky female alto singer".into(),
                text: "Testing one two".into(),
                language: "en".into(),
                seed: 42,
            },
            text: "Testing one two".into(),
            notes: "Warm husky female alto singer".into(),
            hidden: false,
        };
        write_profile(&vdir, &prof).unwrap();

        let items = list(&lib, false);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].0.id, id);

        let (by_name, wav) = resolve(&lib, "warm alto", false).unwrap();
        assert_eq!(by_name.id, id);
        assert!(wav.ends_with(AUDIO_FILE));

        let renamed = rename(&lib, &id, "Velvet Alto").unwrap();
        assert_eq!(renamed.name, "Velvet Alto");

        let updated = update_details(&lib, &id, "New transcript".into(), "Clean take".into()).unwrap();
        assert_eq!((updated.text.as_str(), updated.notes.as_str()), ("New transcript", "Clean take"));

        // Hidden voice stays out of plain list unless include_hidden is true.
        let hid = new_id(&lib, "Secret");
        let hdir = target_dir(&lib, &hid).unwrap();
        std::fs::create_dir_all(&hdir).unwrap();
        std::fs::write(hdir.join(AUDIO_FILE), b"RIFF....WAVE").unwrap();
        write_profile(
            &hdir,
            &VoiceProfile {
                id: hid.clone(),
                name: "Secret".into(),
                created: Local::now(),
                seconds: 4.0,
                source: VoiceSource::Sample { original_file: Some("s.wav".into()), from_asset: None, from_unit: None },
                text: String::new(),
                notes: String::new(),
                hidden: true,
            },
        )
        .unwrap();
        assert_eq!(list(&lib, false).len(), 1);
        assert_eq!(list(&lib, true).len(), 2);
        assert!(resolve(&lib, &hid, false).is_err());
        assert!(resolve(&lib, &hid, true).is_ok());

        // Reject path traversal ids.
        assert!(target_dir(&lib, "../escape").is_err());
        assert!(find_dir(&lib, "..").is_none());

        delete(&lib, &id).unwrap();
        assert_eq!(list(&lib, false).len(), 0);
    }
}
