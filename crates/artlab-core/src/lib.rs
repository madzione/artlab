//! artlab's data model: settings, the Create plan, prompt recipes, the asset library and
//! provenance records. No processes, no GPU, no GUI — everything here is plain data and
//! file I/O, so it is cheap to test.

pub mod films;
pub mod gameready;
pub mod hash;
pub mod library;
pub mod merge_split;
pub mod model_sets;
pub mod moves;
pub mod plan;
pub mod provenance;
pub mod recipes;
pub mod records;
pub mod settings;
pub mod sound;
pub mod stems;
pub mod styles;
pub mod timings;
pub mod trash;
pub mod vault;
pub mod voices;
pub mod wording;

pub use library::{Asset, AssetId, Library, Stale, StepRecord, StepState};
pub use plan::{Have, Step, Want};
pub use settings::Settings;
pub use stems::{StemEntry, StemsStatus, VersionStems};
pub use styles::{ArtStyle, StyleRef, StyleRefSource};
pub use voices::{VoiceProfile, VoiceSource};
