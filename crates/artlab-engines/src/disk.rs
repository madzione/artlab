//! Disk use for Setup › Overview (docs/setup-and-models.md#disk-use): what artlab's downloads really take (converted files included), the
//! person's own files in the model sets, what was made with artlab by studio, and the room left where the models are.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use artlab_core::Settings;
use artlab_core::library::{Asset, Library};
use artlab_core::moves::OWN_DIR;
use artlab_core::plan::{Step, Want};
use artlab_core::settings::{FastWay, SetModel};

use crate::catalog::{self, Resolved, WEIGHT_SETS, WeightSet, top};

/// The models a studio takes, in bytes on disk.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Part {
    /// artlab's downloads.
    pub downloads: u64,
    /// Files of the person's own.
    pub own: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Place {
    pub bytes: u64,
    /// The part of `bytes` that isn't on the models folder's file system.
    pub elsewhere: u64,
}

impl Place {
    fn add(&mut self, n: u64, elsewhere: bool) {
        self.bytes += n;
        if elsewhere {
            self.elsewhere += n;
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiskUse {
    /// Each studio's models; None: 3D. A file two studios use counts in both.
    pub studios: BTreeMap<Option<SetModel>, Part>,
    /// artlab's downloads.
    pub downloads: u64,
    /// Model files of the person's own, each once.
    pub own: Place,
    /// What was made, by studio; None: 3D.
    pub made: BTreeMap<Option<SetModel>, Place>,
    /// Room left for the person on the models folder's file system, and where that is mounted. None: unknown.
    pub free: Option<(u64, PathBuf)>,
}

/// The studio a download belongs to; None: 3D.
fn studio_of(set: &WeightSet) -> Option<SetModel> {
    match set.id {
        id if [catalog::QWEN_IMAGE_21.id, catalog::QWEN_TURBO.id, catalog::TAEQI.id].contains(&id) => Some(SetModel::QwenImage),
        id if [
            catalog::ACE_MUSIC.id,
            catalog::MUSIC_CAPTIONER.id,
            catalog::BS_ROFORMER_SW.id,
            catalog::SOULX_SINGER_SVC.id,
            catalog::QWEN3_TTS_VOICEDESIGN.id,
        ]
        .contains(&id) =>
        {
            Some(SetModel::AceMusic)
        }
        id if id == catalog::HELPER.id => Some(SetModel::Helper),
        id if id == catalog::HYPERFLOW_H3.id || id == catalog::RELAYVSR.id || set.dir.starts_with(catalog::MINIMAX_H3.dir) => {
            Some(SetModel::H3)
        }
        _ => None,
    }
}

/// The studio an asset was made in; None: 3D. A picture taken on to a 3D model is a 3D asset.
fn maker(a: &Asset) -> Option<SetModel> {
    match a.want {
        Want::Prop | Want::Props | Want::Character => None,
        Want::Picture => a.current(Step::Model).is_none().then_some(SetModel::QwenImage),
        Want::Music | Want::Record => Some(SetModel::AceMusic),
        Want::Video | Want::Film => Some(SetModel::H3),
    }
}

/// `assets` are those that may be seen: hidden ones count only while they are shown (docs/hidden-assets.md#hiding).
pub fn usage(s: &Settings, library: &Library, assets: &[Asset]) -> DiskUse {
    let mut out = DiskUse::default();
    let folders: BTreeMap<&str, Option<SetModel>> = WEIGHT_SETS.iter().map(|w| (top(w), studio_of(w))).collect();
    for (dir, studio) in &folders {
        let n = folder_size(&s.models_dir.join(dir));
        out.studios.entry(*studio).or_default().downloads += n;
        out.downloads += n;
    }

    let downloads: Vec<PathBuf> = folders.keys().filter_map(|d| s.models_dir.join(d).canonicalize().ok()).collect();
    let base = existing(&s.models_dir);
    let mut seen = BTreeSet::new();
    for (studio, path) in own_files(s) {
        let Ok(path) = path.canonicalize() else { continue };
        if downloads.iter().any(|d| path.starts_with(d)) || seen.contains(&(studio, path.clone())) {
            continue;
        }
        let n = std::fs::metadata(&path).map_or(0, |m| if m.is_file() { m.len() } else { 0 });
        out.studios.entry(studio).or_default().own += n;
        if !seen.iter().any(|(_, p)| *p == path) {
            out.own.add(n, device(&path) != device(&base));
        }
        seen.insert((studio, path));
    }

    // By the library's own place: an open encrypted folder is a mount of its own, but its files are in the library.
    let away = device(&existing(library.root())) != device(&base);
    for a in assets {
        out.made.entry(maker(a)).or_default().add(folder_size(&library.dir(&a.id)), away);
    }
    // Moves made from a sentence are shared by every character.
    out.made.entry(None).or_default().add(folder_size(&library.root().join(OWN_DIR)), away);
    // Saved voices of the Music studio.
    out.made.entry(Some(SetModel::AceMusic)).or_default().add(folder_size(&library.root().join(artlab_core::voices::VOICES_DIR)), away);
    // Saved art styles of the Image studio.
    out.made.entry(Some(SetModel::QwenImage)).or_default().add(folder_size(&library.root().join(artlab_core::styles::STYLES_DIR)), away);
    out.free = free(&base).map(|n| (n, mount_of(&base)));
    out
}

/// The files the sets name or find, with their Fast LoRAs, and those in place of a 3D download's. artlab's downloads are
/// among them.
fn own_files(s: &Settings) -> Vec<(Option<SetModel>, PathBuf)> {
    let r = Resolved::new(s);
    let mut out: Vec<_> = s.model_files.values().map(|p| (None, p.clone())).collect();
    for m in SetModel::ALL {
        for set in &s.model_sets.get(m).sets {
            out.extend(r.role_files(m, set).into_iter().filter_map(|f| f.path).map(|p| (Some(m), p)));
            if let Some(FastWay::Lora { file, .. }) = &set.recipe.fast.way {
                out.push((Some(m), file.clone()));
            }
        }
    }
    out
}

/// The files in a folder and its subfolders; a link to a file counts as the file, a link to a folder isn't followed.
fn folder_size(dir: &Path) -> u64 {
    let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    entries
        .map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => folder_size(&e.path()),
            _ => std::fs::metadata(e.path()).map_or(0, |m| if m.is_file() { m.len() } else { 0 }),
        })
        .sum()
}

/// `p`, or the nearest folder above it that is there (the models folder is made at the first download).
fn existing(p: &Path) -> PathBuf {
    p.ancestors().find_map(|a| a.canonicalize().ok()).unwrap_or_else(|| p.to_path_buf())
}

#[cfg(unix)]
fn device(p: &Path) -> Option<u64> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(p).ok().map(|m| m.dev())
}

#[cfg(not(unix))]
fn device(_: &Path) -> Option<u64> {
    None
}

/// The highest folder above `p` on the same file system.
fn mount_of(p: &Path) -> PathBuf {
    let dev = device(p);
    p.ancestors().take_while(|a| device(a) == dev).last().unwrap_or(p).to_path_buf()
}

#[cfg(unix)]
fn free(p: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(p.as_os_str().as_bytes()).ok()?;
    let mut st = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `c` is a NUL-terminated path and `st` has room for the answer, which is read only when the call worked.
    let st = unsafe {
        if libc::statvfs(c.as_ptr(), st.as_mut_ptr()) != 0 {
            return None;
        }
        st.assume_init()
    };
    Some(st.f_bavail as u64 * st.f_frsize as u64)
}

#[cfg(not(unix))]
fn free(_: &Path) -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use artlab_core::library::StepState;
    use artlab_core::plan::Have;
    use artlab_core::settings::Source;

    fn write(p: PathBuf, n: usize) -> PathBuf {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, vec![0u8; n]).unwrap();
        p
    }

    #[test]
    fn downloads_and_own_files_count_once() {
        let dir = tempfile::tempdir().unwrap();
        let models = dir.path().join("models");
        // The base files, a subfolder of the same download folder, and a converted file no catalogue lists.
        write(models.join("minimax-h3/a.gguf"), 100);
        write(models.join("minimax-h3/upscalers/b.safetensors"), 20);
        write(models.join("vecshape/converted.gguf"), 7);
        // Not a download of artlab's.
        write(models.join("something-else/x.gguf"), 1000);
        let own = write(dir.path().join("mine/encoder.gguf"), 50);
        let klein = write(dir.path().join("mine/klein.gguf"), 5);

        let mut s = Settings { models_dir: models.clone(), engines_dir: dir.path().join("e"), ..Settings::default() };
        s.model_files.insert("flux2-klein/x".into(), klein);
        let h3 = s.model_sets.get_mut(SetModel::H3);
        for name in ["one", "two"] {
            let i = h3.add(name);
            h3.sets[i].files.insert("encoder".into(), Source::File(own.clone()));
            // A set that points at a download by hand doesn't make it the person's own.
            h3.sets[i].files.insert("vae".into(), Source::File(models.join("minimax-h3/a.gguf")));
        }
        // The helper reads the same file: in its row too, once in the total.
        let helper = s.model_sets.get_mut(SetModel::Helper);
        let i = helper.add("same");
        helper.sets[i].files.insert("model".into(), Source::File(own.clone()));
        let u = usage(&s, &Library::new(dir.path().join("lib")), &[]);
        assert_eq!(u.studios[&Some(SetModel::Helper)], Part { downloads: 0, own: 50 });
        assert_eq!(u.studios[&Some(SetModel::H3)], Part { downloads: 120, own: 50 });
        assert_eq!(u.studios[&None], Part { downloads: 7, own: 5 });
        assert_eq!((u.downloads, u.own), (127, Place { bytes: 55, elsewhere: 0 }));
    }

    #[test]
    fn what_was_made_counts_by_studio_and_hidden_ones_only_when_given() {
        let dir = tempfile::tempdir().unwrap();
        let lib = Library::new(dir.path().join("lib"));
        let make = |want, file: &str, n| {
            let a = lib.create(Have::Idea, want, "x", "x", 1, vec![]).unwrap();
            write(lib.dir(&a.id).join(file), n);
            a
        };
        let knight = make(Want::Character, "model-1/model.glb", 1000);
        let mut fox = make(Want::Picture, "picture-1.png", 100);
        let song = make(Want::Music, "music-1.wav", 10);
        let record = make(Want::Record, "picture-1.png", 1);
        let clip = make(Want::Video, "video-1.mp4", 5000);
        write(lib.root().join("moves/wave/move.json"), 7);
        // Work files and logs aren't something made.
        write(lib.root().join(".work/words/a.png"), 90);
        let record_of = |a: &Asset| std::fs::metadata(lib.dir(&a.id).join("asset.json")).unwrap().len();
        let s = Settings { models_dir: dir.path().join("m"), engines_dir: dir.path().join("e"), ..Settings::default() };
        let bytes = |u: &DiskUse, m| u.made.get(&m).copied().unwrap_or_default().bytes;

        let all = [knight.clone(), fox.clone(), song.clone(), record.clone(), clip.clone()];
        let u = usage(&s, &lib, &all);
        assert_eq!(bytes(&u, None), 1007 + record_of(&knight));
        assert_eq!(bytes(&u, Some(SetModel::QwenImage)), 100 + record_of(&fox));
        assert_eq!(bytes(&u, Some(SetModel::AceMusic)), 11 + record_of(&song) + record_of(&record));
        assert_eq!(bytes(&u, Some(SetModel::H3)), 5000 + record_of(&clip));
        assert!(u.made.values().all(|p| p.elsewhere == 0));

        // The clip is hidden, so it isn't handed over: nothing tells it is there.
        assert_eq!(bytes(&usage(&s, &lib, &all[..4]), Some(SetModel::H3)), 0);
        // The picture became a 3D model.
        lib.set_step(&mut fox, Step::Model, StepState::Done, Some("model-1/model.glb".into()), None).unwrap();
        assert_eq!(bytes(&usage(&s, &lib, &[fox]), Some(SetModel::QwenImage)), 0);
    }

    #[test]
    fn free_room_is_known_before_the_models_folder_exists() {
        let dir = tempfile::tempdir().unwrap();
        let s = Settings { models_dir: dir.path().join("not/yet"), engines_dir: dir.path().into(), ..Settings::default() };
        let (_, mount) = usage(&s, &Library::new(dir.path()), &[]).free.expect("free room");
        assert!(dir.path().canonicalize().unwrap().starts_with(mount));
    }
}
