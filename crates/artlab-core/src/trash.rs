//! Moving files to the desktop trash (the freedesktop.org Trash spec, home trash only), so a deleted
//! version or asset can be restored from the file manager. When the home trash is on another disk
//! than the file, the file goes to a `.trash` folder beside the library instead (docs/studio-ui.md).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

/// The home trash: `$XDG_DATA_HOME/Trash`, else `~/.local/share/Trash`.
pub fn home_trash() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("XDG_DATA_HOME").filter(|d| !d.is_empty()) {
        return Some(PathBuf::from(d).join("Trash"));
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share/Trash"))
}

/// `Path=` in a `.trashinfo` is percent-encoded like a URI path.
fn encode(path: &Path) -> String {
    let mut out = String::new();
    for &b in path.as_os_str().as_encoded_bytes() {
        if b.is_ascii_alphanumeric() || b"/-_.~".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Move `path` (a file or a folder) into the trash at `trash` (with `files/` and `info/`). Returns where it went.
fn into(trash: &Path, path: &Path) -> std::io::Result<PathBuf> {
    let files = trash.join("files");
    let info = trash.join("info");
    std::fs::create_dir_all(&files)?;
    std::fs::create_dir_all(&info)?;
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "artlab".into());
    let abs = std::path::absolute(path)?;
    let text = format!("[Trash Info]\nPath={}\nDeletionDate={}\n", encode(&abs), chrono::Local::now().format("%Y-%m-%dT%H:%M:%S"));
    for n in 1.. {
        let candidate = if n == 1 { name.clone() } else { format!("{name}.{n}") };
        let info_file = info.join(format!("{candidate}.trashinfo"));
        // The info file is claimed first (create_new), as the spec asks, so two deletes can't pick one name.
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&info_file) {
            Ok(mut f) => {
                use std::io::Write;
                f.write_all(text.as_bytes())?;
                let dest = files.join(&candidate);
                if dest.exists() {
                    std::fs::remove_file(&info_file).ok();
                    continue;
                }
                return match std::fs::rename(path, &dest) {
                    Ok(()) => Ok(dest),
                    Err(e) => {
                        std::fs::remove_file(&info_file).ok();
                        Err(e)
                    }
                };
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    unreachable!()
}

/// Move `path` to the home trash, or into `fallback` (a trash folder of the same layout) when the
/// home trash can't take it (another disk). Returns where it went.
pub fn move_to_trash(path: &Path, fallback: &Path) -> Result<PathBuf> {
    if let Some(home) = home_trash()
        && let Ok(p) = into(&home, path)
    {
        return Ok(p);
    }
    into(fallback, path).with_context(|| format!("moving {} to the trash", path.display()))
}

/// Move `path` into the trash folder `trash` (tests, or a library's own trash).
pub fn move_to_trash_at(trash: &Path, path: &Path) -> Result<PathBuf> {
    into(trash, path).with_context(|| format!("moving {} to {}", path.display(), trash.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moves_files_and_folders_with_info() {
        let dir = tempfile::tempdir().unwrap();
        let trash = dir.path().join("Trash");
        let f = dir.path().join("a b.png");
        std::fs::write(&f, b"x").unwrap();
        let d = dir.path().join("model-1");
        std::fs::create_dir(&d).unwrap();
        std::fs::write(d.join("model.glb"), b"y").unwrap();
        let p1 = into(&trash, &f).unwrap();
        let p2 = into(&trash, &d).unwrap();
        assert!(!f.exists() && !d.exists());
        assert!(p1.is_file() && p2.join("model.glb").is_file());
        let info = std::fs::read_to_string(trash.join("info/a b.png.trashinfo")).unwrap();
        assert!(info.contains("a%20b.png"), "{info}");
        // The same name again gets a new one.
        std::fs::write(&f, b"z").unwrap();
        let p3 = into(&trash, &f).unwrap();
        assert_eq!(p3.file_name().unwrap(), "a b.png.2");
    }
}
