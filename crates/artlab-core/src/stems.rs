//! Separated audio saved as part of a song version (docs/music-studio.md#separate).
//!
//! Stems for `music-N.wav` live inside the song's asset folder in `music-N-stems/` (one WAV +
//! provenance record per kept stem), and [`VersionStems`] is indexed by version unit (`"music-N"`)
//! in `asset.json` so the UI and CLI know at a glance whether a song has separated audio and
//! whether it is outdated relative to a newer version.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// One separated stem WAV saved inside a song version's `<unit>-stems/` folder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StemEntry {
    /// `"vocals"`, `"drums"`, `"bass"`, `"guitar"`, `"piano"`, `"other"`, or `"instrumental"`.
    pub key: String,
    /// Display label (`"Vocals"`, `"Drums"`, …, `"Instrumental"`).
    pub label: String,
    /// Path relative to the asset folder, e.g. `"music-1-stems/vocals.wav"`.
    pub file: PathBuf,
}

/// Separated stems saved for one version of a song (`Step::Music`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VersionStems {
    /// Overlap used when separating (1, 2, or 4).
    #[serde(default)]
    pub overlap: u32,
    /// Saved stems, in display order.
    #[serde(default)]
    pub stems: Vec<StemEntry>,
}

/// Whether a song (or a specific version of a song) has separated audio, and whether it matches
/// the current/target version or is outdated because another version is active now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StemsStatus {
    /// The target/current version has its own separated audio (up to date).
    Current {
        /// Version index in `Step::Music`.
        version: usize,
        /// Version unit, e.g. `"music-1"`.
        unit: String,
        /// Display version number (e.g. `1` for `v1`).
        number: usize,
        /// Number of stems saved for this version.
        count: usize,
    },
    /// The target/current version has no separated audio yet, while another version of this song
    /// does — so the song's separated audio is outdated.
    Outdated {
        /// Version index of the newest version that has separated audio.
        from_version: usize,
        /// Version unit of that separated audio, e.g. `"music-1"`.
        from_unit: String,
        /// Display version number that the separated audio came from (e.g. `1` for `v1`).
        from_number: usize,
        /// Display version number of the current/target version (e.g. `2` for `v2`).
        current_number: usize,
        /// Number of stems saved on `from_version`.
        count: usize,
    },
}

impl StemsStatus {
    pub fn is_outdated(&self) -> bool {
        matches!(self, Self::Outdated { .. })
    }

    pub fn count(&self) -> usize {
        match self {
            Self::Current { count, .. } | Self::Outdated { count, .. } => *count,
        }
    }

    /// Version unit whose `<unit>-stems/` folder holds the separated stems.
    pub fn unit(&self) -> &str {
        match self {
            Self::Current { unit, .. } | Self::Outdated { from_unit: unit, .. } => unit,
        }
    }

    /// Version index in `Step::Music` that holds the separated stems.
    pub fn version(&self) -> usize {
        match self {
            Self::Current { version, .. } | Self::Outdated { from_version: version, .. } => *version,
        }
    }

    /// Display version number (as in `v1`) that the separated stems belong to.
    pub fn from_number(&self) -> usize {
        match self {
            Self::Current { number, .. } | Self::Outdated { from_number: number, .. } => *number,
        }
    }
}

/// Companion folder name inside the asset directory for `unit`'s separated audio (`music-1` → `music-1-stems`).
pub fn stems_dir_name(unit: &str) -> String {
    format!("{unit}-stems")
}

/// Relative path inside the asset directory for one stem WAV (`music-1`, `vocals` → `music-1-stems/vocals.wav`).
pub fn stem_rel_path(unit: &str, key: &str) -> PathBuf {
    PathBuf::from(stems_dir_name(unit)).join(format!("{key}.wav"))
}
