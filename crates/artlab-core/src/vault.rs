//! The encrypted folder for hidden assets (docs/hidden-assets.md#encryption): `<library>/.hidden/`, in gocryptfs's format, mounted while
//! hidden assets are shown. Everything but the mounting is the same on every system; `mount` is the part that isn't.
//!
//! Assets lie in it as they do in the Library: `<mount>/<asset-id>/`. Moving one in or out is copy, compare, delete, and
//! is only done by [`Vault::settle`], when nothing uses it: paths never change under an open tool or a run.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, RwLock};

use anyhow::{Context, Result, bail, ensure};
use sha2::Digest;

use crate::library::{ASSET_FILE, Asset};

/// The encrypted folder's name in the library.
pub const DIR: &str = ".hidden";
/// The trash inside it.
pub(crate) const TRASH: &str = ".trash";
const CONF: &str = "gocryptfs.conf";
/// A copy on its way in or out; left over only by a crash, and then removed.
const COPYING: &str = ".copying-";
/// The original, once its copy is complete.
const LEAVING: &str = ".leaving-";

/// The programs that make and open the folder.
#[derive(Debug, Clone)]
pub struct Tools {
    pub gocryptfs: PathBuf,
    /// `gocryptfs-xray`: checks a password without mounting, and reads the recovery key.
    pub xray: PathBuf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WrongPassword;

impl std::fmt::Display for WrongPassword {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("That isn't the password.")
    }
}
impl std::error::Error for WrongPassword {}

/// What [`Vault::settle`] did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Settled {
    pub moved_in: usize,
    pub moved_out: usize,
    /// Assets a run still uses: they move once it is done.
    pub waiting: Vec<String>,
    /// Assets that couldn't be moved, and why. They stay whole where they were.
    pub failed: Vec<(String, String)>,
}

#[derive(Debug)]
pub struct Vault {
    root: PathBuf,
    mount: PathBuf,
    open: AtomicBool,
    /// The assets in it, while open.
    ids: RwLock<BTreeSet<String>>,
    /// Serializes open/close transitions so concurrent callers cannot overwrite or leak a live mount.
    lifecycle: Mutex<()>,
    /// The mount, if this process made it (another artlab may have it open already).
    held: Mutex<Option<mount::Held>>,
}

/// Whether hidden assets can be encrypted on this system.
pub fn supported() -> bool {
    mount::SUPPORTED
}

/// Whether FUSE mounts actually work right now (containers/sandboxes may have `/dev/fuse` without mount permission).
pub fn can_mount(tools: &Tools) -> bool {
    mount::can_mount(tools)
}

/// Where the folders of every library are mounted: private to this user, and gone after a restart.
fn mounts() -> PathBuf {
    let base = std::env::var_os("XDG_RUNTIME_DIR").filter(|d| !d.is_empty()).map(PathBuf::from).or_else(|| {
        let dirs = directories::ProjectDirs::from("", "", "artlab")?;
        Some(dirs.cache_dir().to_path_buf())
    });
    match base {
        Some(b) => b.join("artlab"),
        None => {
            #[cfg(unix)]
            let dir = format!("artlab-{}", unsafe { libc::geteuid() });
            #[cfg(not(unix))]
            let dir = "artlab".to_string();
            std::env::temp_dir().join(dir)
        }
    }
}

/// The opened folder `path` lies in: what is made from it (a clip's sound for the player) must stay in there too.
pub fn holding(path: &Path) -> Option<PathBuf> {
    let base = mounts();
    let first = path.strip_prefix(&base).ok()?.components().next()?;
    Some(base.join(first))
}

impl Vault {
    /// The encrypted folder of the library at `root`; it need not exist yet.
    pub fn of(root: &Path) -> Self {
        let root = std::path::absolute(root).unwrap_or_else(|_| root.to_path_buf());
        let name = hex::encode(sha2::Sha256::digest(root.as_os_str().as_encoded_bytes()));
        Self {
            mount: mounts().join(&name[..12]),
            root,
            open: AtomicBool::new(false),
            ids: RwLock::default(),
            lifecycle: Mutex::new(()),
            held: Mutex::new(None),
        }
    }

    /// The library it belongs to.
    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn cipher_dir(&self) -> PathBuf {
        self.root.join(DIR)
    }

    /// Whether a password is set for this library.
    pub fn exists(&self) -> bool {
        self.cipher_dir().join(CONF).is_file()
    }

    pub fn is_open(&self) -> bool {
        if !self.open.load(Ordering::Acquire) {
            return false;
        }
        match self.held.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            Some(h) => h.alive(),
            None => mount::mounted(&self.mount),
        }
    }

    /// Where the opened folder is.
    pub fn path(&self) -> &Path {
        &self.mount
    }

    pub fn has(&self, id: &str) -> bool {
        self.open.load(Ordering::Acquire) && self.ids.read().unwrap_or_else(|e| e.into_inner()).contains(id)
    }

    /// Whether `text` names one of its assets.
    pub fn names_one(&self, text: &str) -> bool {
        self.ids.read().unwrap_or_else(|e| e.into_inner()).iter().any(|id| text.contains(id.as_str()))
    }

    pub(crate) fn note(&self, id: &str, there: bool) {
        let mut ids = self.ids.write().unwrap_or_else(|e| e.into_inner());
        if there {
            ids.insert(id.to_string())
        } else {
            ids.remove(id)
        };
    }

    /// Look again which assets are in it.
    pub(crate) fn read_ids(&self) -> BTreeSet<String> {
        if !self.is_open() {
            return BTreeSet::new();
        }
        let now = assets_in(&self.mount);
        *self.ids.write().unwrap_or_else(|e| e.into_inner()) = now.clone();
        now
    }

    // ---------------------------------------------------------------------------------------- password and key

    /// Make the encrypted folder. Returns the recovery key; it is not kept anywhere.
    pub fn create(&self, tools: &Tools, password: &str) -> Result<String> {
        ensure!(supported(), "Encryption isn't built for this system yet.");
        check_new(password)?;
        ensure!(!self.exists(), "There is a password already.");
        let dir = self.cipher_dir();
        std::fs::create_dir_all(&dir).with_context(|| format!("making {}", dir.display()))?;
        let out = run(
            &tools.gocryptfs,
            [OsStr::new("-q"), "-init".as_ref(), "-passfile".as_ref(), "/dev/stdin".as_ref(), "--".as_ref(), dir.as_ref()],
            &[password],
        )?;
        ensure!(out.status.success(), "gocryptfs couldn't make {}: {}", dir.display(), said(&out));
        self.key(tools, password)
    }

    /// The recovery key, in gocryptfs's own form (eight groups of eight digits).
    pub fn key(&self, tools: &Tools, password: &str) -> Result<String> {
        let out = run(&tools.xray, [OsStr::new("-dumpmasterkey"), "--".as_ref(), self.cipher_dir().join(CONF).as_ref()], &[password])?;
        if !out.status.success() {
            return Err(failure(&out));
        }
        let hex = String::from_utf8_lossy(&out.stdout).trim().to_string();
        ensure!(is_key(&hex), "gocryptfs-xray gave no key");
        Ok(hex.as_bytes().chunks(8).map(|c| String::from_utf8_lossy(c).into_owned()).collect::<Vec<_>>().join("-"))
    }

    /// Whether `password` opens it (also while it is open).
    pub fn check(&self, tools: &Tools, password: &str) -> Result<()> {
        self.key(tools, password).map(|_| ())
    }

    pub fn change_password(&self, tools: &Tools, old: &str, new: &str) -> Result<()> {
        check_new(new)?;
        self.check(tools, old)?;
        self.passwd(tools, &[], &[old, new])
    }

    /// A new password with the recovery key in place of the old one.
    pub fn recover(&self, tools: &Tools, key: &str, new: &str) -> Result<()> {
        let hex: String = key.chars().filter(|c| !c.is_whitespace() && *c != '-').collect::<String>().to_lowercase();
        ensure!(is_key(&hex), "A recovery key has 64 digits (0-9, a-f); this has {}.", hex.chars().count());
        check_new(new)?;
        // gocryptfs takes any key here and would lock everything up with a wrong one, so it is tried on the names first.
        ensure!(mount::key_fits(tools, &self.cipher_dir(), &hex)?, "That isn't the recovery key of this library.");
        self.passwd(tools, &["-masterkey=stdin"], &[&hex, new])
    }

    fn passwd(&self, tools: &Tools, more: &[&str], lines: &[&str]) -> Result<()> {
        let dir = self.cipher_dir();
        // With a key, gocryptfs keeps the old settings as `.bak`: the old password would still open them.
        let bak = dir.join(format!("{CONF}.bak"));
        std::fs::remove_file(&bak).ok();
        let args = ["-q", "-passwd"].iter().chain(more).chain(&["--"]).map(OsStr::new).chain([dir.as_os_str()]);
        let out = run(&tools.gocryptfs, args, lines);
        std::fs::remove_file(&bak).ok();
        let out = out?;
        if out.status.success() { Ok(()) } else { Err(failure(&out)) }
    }

    // ---------------------------------------------------------------------------------------- open and close

    /// Open it: from now on `path()` shows the assets.
    pub fn open(&self, tools: &Tools, password: &str) -> Result<()> {
        let _guard = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(self.exists(), "No password is set for hidden assets.");
        if !self.is_open() {
            mount::clear_dead(&self.mount);
        }
        if self.is_open() || mount::mounted(&self.mount) {
            // Open here, or in another artlab: the password is asked for all the same.
            self.check(tools, password)?;
        }
        if self.is_open() {
            return Ok(());
        }
        self.close_locked()?;
        if !mount::mounted(&self.mount) {
            let held = mount::open(tools, &self.cipher_dir(), &self.mount, password)?;
            *self.held.lock().unwrap_or_else(|e| e.into_inner()) = Some(held);
        }
        self.open.store(true, Ordering::Release);
        if self.ours() {
            self.tidy();
        }
        self.read_ids();
        Ok(())
    }

    /// Whether this process opened it (and so closes it, and moves assets).
    pub fn ours(&self) -> bool {
        self.held.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    /// Lock it. Files still open in it don't keep it open: after a few seconds it goes all the same.
    pub fn close(&self) -> Result<()> {
        let _guard = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        self.close_locked()
    }

    fn close_locked(&self) -> Result<()> {
        self.open.store(false, Ordering::Release);
        self.ids.write().unwrap_or_else(|e| e.into_inner()).clear();
        let held = self.held.lock().unwrap_or_else(|e| e.into_inner()).take();
        match held {
            Some(h) => h.close(&self.mount),
            None => Ok(()),
        }
    }

    /// Its own trash (deleted hidden assets never go to the desktop's), and how much is in it.
    pub fn trash(&self) -> (PathBuf, u64) {
        fn size(dir: &Path) -> u64 {
            let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
            entries.map(|e| if e.path().is_dir() { size(&e.path()) } else { e.metadata().map_or(0, |m| m.len()) }).sum()
        }
        let files = self.mount.join(TRASH).join("files");
        let n = size(&files);
        (files, n)
    }

    pub fn empty_trash(&self) -> Result<()> {
        ensure!(self.is_open(), "Hidden assets are locked.");
        let dir = self.mount.join(TRASH);
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        Ok(())
    }

    /// Take the empty folder away (encryption turned off). Everything must have been moved out.
    pub fn remove(&self) -> Result<()> {
        ensure!(self.is_open() && self.ours(), "Hidden assets are open in another artlab; close it first.");
        let left = self.read_ids();
        ensure!(left.is_empty(), "{} hidden assets are still encrypted.", left.len());
        self.close()?;
        let dir = self.cipher_dir();
        std::fs::remove_dir_all(&dir).with_context(|| format!("removing {}", dir.display()))
    }

    // ---------------------------------------------------------------------------------------- moving assets

    /// Finish what a crash in the middle of a move left: part copies go, and of an asset there twice the right one stays.
    fn tidy(&self) {
        for dir in [&self.root, &self.mount] {
            for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.starts_with(COPYING) || name.starts_with(LEAVING) {
                    std::fs::remove_dir_all(e.path()).ok();
                }
            }
        }
        for id in assets_in(&self.mount) {
            let (outside, inside) = (self.root.join(&id), self.mount.join(&id));
            let (Some(_), Some(a)) = (record(&outside), record(&inside)) else { continue };
            // Both are whole: the copy was finished, the original not yet taken away.
            std::fs::remove_dir_all(if a.hidden { outside } else { inside }).ok();
        }
    }

    /// Put every asset where it belongs: hidden ones in, the others out (all of them out with `everything_out`), but
    /// none that is `busy`. `on` hears how many are done, of how many.
    pub fn settle(&self, busy: &dyn Fn(&str) -> bool, everything_out: bool, on: &mut dyn FnMut(usize, usize)) -> Settled {
        let mut done = Settled::default();
        // Another artlab opened it, and will do this when it closes it.
        if !self.is_open() || !self.ours() {
            return done;
        }
        let goes_in = |id: &String| !everything_out && record(&self.root.join(id)).is_some_and(|a| a.hidden);
        let goes_out = |id: &String| everything_out || record(&self.mount.join(id)).is_some_and(|a| !a.hidden);
        let mut jobs: Vec<(String, bool)> = assets_in(&self.root).into_iter().filter(goes_in).map(|id| (id, true)).collect();
        jobs.extend(self.read_ids().into_iter().filter(goes_out).map(|id| (id, false)));
        let n = jobs.len();
        for (i, (id, inward)) in jobs.into_iter().enumerate() {
            on(i, n);
            if busy(&id) {
                done.waiting.push(id);
                continue;
            }
            let (from, to) = if inward { (&self.root, &self.mount) } else { (&self.mount, &self.root) };
            match move_asset(from, to, &id) {
                Ok(()) => {
                    self.note(&id, inward);
                    *(if inward { &mut done.moved_in } else { &mut done.moved_out }) += 1;
                }
                Err(e) => done.failed.push((id, format!("{e:#}"))),
            }
        }
        done
    }
}

impl Drop for Vault {
    fn drop(&mut self) {
        self.close().ok();
    }
}

fn check_new(password: &str) -> Result<()> {
    ensure!(!password.is_empty(), "Type a password first.");
    ensure!(password.len() <= 1000, "That password is too long.");
    ensure!(!password.contains(['\n', '\r', '\0']), "A password can't have line breaks.");
    Ok(())
}

fn is_key(hex: &str) -> bool {
    hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

fn assets_in(dir: &Path) -> BTreeSet<String> {
    let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    let names = entries.filter(|e| e.path().join(ASSET_FILE).is_file()).map(|e| e.file_name().to_string_lossy().into_owned());
    names.filter(|n| !n.starts_with('.')).collect()
}

fn record(dir: &Path) -> Option<Asset> {
    serde_json::from_str(&std::fs::read_to_string(dir.join(ASSET_FILE)).ok()?).ok()
}

/// Copy, compare, then delete the original. On any error the original is whole and the copy is gone.
fn move_asset(from: &Path, to: &Path, id: &str) -> Result<()> {
    let (src, dst) = (from.join(id), to.join(id));
    ensure!(!dst.exists(), "{} is there already", dst.display());
    let copy = to.join(format!("{COPYING}{id}"));
    std::fs::remove_dir_all(&copy).ok();
    let paths = Paths { from: &src, to: &dst };
    let made = copy_tree(&src, &copy, &paths).and_then(|_| compare_tree(&src, &copy, &paths));
    if let Err(e) = made.and_then(|_| Ok(std::fs::rename(&copy, &dst)?)) {
        std::fs::remove_dir_all(&copy).ok();
        return Err(e.context("nothing was changed"));
    }
    // Renamed first, so the original is never half there under its own name.
    let gone = from.join(format!("{LEAVING}{id}"));
    std::fs::rename(&src, &gone).with_context(|| format!("taking {} away", src.display()))?;
    std::fs::remove_dir_all(&gone).with_context(|| format!("deleting {}", gone.display()))
}

/// The asset's folder before and after: its records name files by their whole path.
struct Paths<'a> {
    from: &'a Path,
    to: &'a Path,
}

impl Paths<'_> {
    /// What the copy of `file` should hold, when that isn't just its bytes.
    fn rewritten(&self, file: &Path) -> Result<Option<String>> {
        if file.extension().is_none_or(|e| e != "json") {
            return Ok(None);
        }
        let Ok(text) = String::from_utf8(std::fs::read(file)?) else { return Ok(None) };
        // As they stand in JSON (Windows paths have doubled backslashes there), up to the end of the folder's name.
        let quoted = |p: &Path| serde_json::to_string(&p.to_string_lossy()).map(|s| s.trim_matches('"').to_string());
        let (from, to) = (quoted(self.from)?, quoted(self.to)?);
        let mut out = text.clone();
        for end in ["/", "\\\\", "\""] {
            out = out.replace(&format!("{from}{end}"), &format!("{to}{end}"));
        }
        Ok((out != text).then_some(out))
    }
}

fn copy_tree(src: &Path, dst: &Path, paths: &Paths) -> Result<()> {
    std::fs::create_dir(dst).with_context(|| format!("making {}", dst.display()))?;
    for e in std::fs::read_dir(src)? {
        let e = e?;
        let (a, b) = (e.path(), dst.join(e.file_name()));
        let kind = e.file_type()?;
        if kind.is_dir() {
            copy_tree(&a, &b, paths)?;
        } else if kind.is_symlink() {
            copy_link(&a, &b)?;
        } else {
            let at = || format!("copying {}", a.display());
            match paths.rewritten(&a)? {
                Some(text) => std::fs::write(&b, text).with_context(at)?,
                None => std::fs::copy(&a, &b).map(|_| ()).with_context(at)?,
            }
            // For writing, as Windows wants it to flush a file; a write-protected one is opened as it is.
            let f = std::fs::OpenOptions::new().append(true).open(&b).or_else(|_| std::fs::File::open(&b)).with_context(at)?;
            if let Ok(t) = e.metadata().and_then(|m| m.modified()) {
                f.set_modified(t).ok();
            }
            f.sync_all().with_context(at)?;
        }
    }
    Ok(())
}

/// Links in an asset point at LoRA files of a video run (docs/video-studio.md#fast-is-hyperflow-h3-flash), never at its own files.
#[cfg(unix)]
fn copy_link(a: &Path, b: &Path) -> Result<()> {
    Ok(std::os::unix::fs::symlink(std::fs::read_link(a)?, b)?)
}
#[cfg(not(unix))]
fn copy_link(a: &Path, b: &Path) -> Result<()> {
    Ok(std::fs::copy(a, b).map(|_| ())?)
}

fn compare_tree(src: &Path, dst: &Path, paths: &Paths) -> Result<()> {
    let names = |d: &Path| -> Result<BTreeSet<_>> {
        Ok(std::fs::read_dir(d)?.collect::<std::io::Result<Vec<_>>>()?.iter().map(|e| e.file_name()).collect())
    };
    let all = names(src)?;
    ensure!(all == names(dst)?, "{} changed while it was copied", src.display());
    for name in all {
        let (a, b) = (src.join(&name), dst.join(&name));
        let kind = a.symlink_metadata()?;
        if kind.is_dir() {
            compare_tree(&a, &b, paths)?;
        } else if !kind.is_symlink() {
            let same = match paths.rewritten(&a)? {
                Some(text) => std::fs::read(&b)? == text.as_bytes(),
                None => same_bytes(&a, &b)?,
            };
            ensure!(same, "the copy of {} differs", a.display());
        }
    }
    Ok(())
}

fn same_bytes(a: &Path, b: &Path) -> Result<bool> {
    let (mut fa, mut fb) = (std::fs::File::open(a)?, std::fs::File::open(b)?);
    if fa.metadata()?.len() != fb.metadata()?.len() {
        return Ok(false);
    }
    let (mut x, mut y) = (vec![0u8; 1 << 20], vec![0u8; 1 << 20]);
    loop {
        let n = fa.read(&mut x)?;
        if n == 0 {
            return Ok(true);
        }
        fb.read_exact(&mut y[..n])?;
        if x[..n] != y[..n] {
            return Ok(false);
        }
    }
}

/// Run one of the tools with `lines` on its standard input: a password never stands on a command line, where other
/// programs could read it.
fn run<I: IntoIterator<Item = S>, S: AsRef<OsStr>>(program: &Path, args: I, lines: &[&str]) -> Result<Output> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("{}, which comes with artlab, doesn't start", program.display()))?;
    let mut stdin = child.stdin.take().expect("piped above");
    // One that stops early (a wrong key) closes its end; its exit code says why.
    stdin.write_all(format!("{}\n", lines.join("\n")).as_bytes()).ok();
    drop(stdin);
    Ok(child.wait_with_output()?)
}

fn said(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).trim().to_string()
}

/// gocryptfs says "Password incorrect" with other exit codes from its two programs (12 and 8).
fn failure(out: &Output) -> anyhow::Error {
    let text = said(out);
    if text.contains("Password incorrect") { WrongPassword.into() } else { anyhow::anyhow!("gocryptfs: {text}") }
}

/// Linux: gocryptfs through FUSE. `fusermount3` must be the system's (it needs root's rights, so it can't come along).
#[cfg(target_os = "linux")]
mod mount {
    use super::*;
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
    use std::os::unix::process::CommandExt;
    use std::sync::atomic::AtomicU64;
    use std::sync::{Arc, OnceLock};
    use std::time::{Duration, Instant};

    pub const SUPPORTED: bool = true;

    /// A running gocryptfs. Dropping it unmounts and terminates the child so mounts cannot leak on early returns.
    #[derive(Debug)]
    pub struct Held {
        at: PathBuf,
        #[cfg(test)]
        pid: libc::pid_t,
        gone: Arc<AtomicBool>,
        /// Signal channel to the watcher thread, which owns the unreaped `Child` so PIDs cannot be reused before signalling.
        signal: std::sync::mpsc::Sender<libc::c_int>,
        closed: bool,
    }

    /// Escape a path the way Linux `/proc/self/mountinfo` escapes field 5.
    pub(crate) fn escape_mountinfo(path: &str) -> String {
        let mut out = String::with_capacity(path.len());
        for c in path.chars() {
            match c {
                '\\' => out.push_str("\\134"),
                ' ' => out.push_str("\\040"),
                '\t' => out.push_str("\\011"),
                '\n' => out.push_str("\\012"),
                _ => out.push(c),
            }
        }
        out
    }

    /// Whether something is mounted at `at` (`/proc/self/mountinfo`: a stat fails on a mount whose program died).
    pub fn mounted(at: &Path) -> bool {
        let Ok(table) = std::fs::read_to_string("/proc/self/mountinfo") else { return false };
        let want = escape_mountinfo(&at.to_string_lossy());
        table.lines().any(|l| l.split(' ').nth(4) == Some(want.as_str()))
    }

    /// Verify `dir` is a real directory owned by the current user with `0o700` permissions (never follow a pre-existing symlink).
    fn ensure_private_dir(dir: &Path) -> Result<()> {
        match std::fs::symlink_metadata(dir) {
            Ok(meta) => {
                ensure!(meta.file_type().is_dir(), "{} is not a directory", dir.display());
                let uid = unsafe { libc::geteuid() };
                ensure!(meta.uid() == uid, "{} is owned by another user", dir.display());
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir).with_context(|| format!("making {}", dir.display()))?;
            }
            Err(e) => return Err(e).with_context(|| format!("checking {}", dir.display())),
        }
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
        Ok(())
    }

    fn unmount(at: &Path, lazy: bool) -> bool {
        ["fusermount3", "fusermount"].iter().any(|p| {
            let mut c = Command::new(p);
            c.arg("-u").args(lazy.then_some("-z")).arg("--").arg(at);
            c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success())
        })
    }

    pub fn open(tools: &Tools, cipher: &Path, at: &Path, password: &str) -> Result<Held> {
        let base = at.parent().context("no place to mount at")?;
        ensure_private_dir(base)?;
        std::fs::create_dir_all(at)?;
        let mut cmd = Command::new(&tools.gocryptfs);
        cmd.args(["-q", "-fg", "-nosyslog", "-passfile", "/dev/stdin"]).arg("--").arg(cipher).arg(at);
        let held = start(cmd, at, password);
        if held.is_err() {
            std::fs::remove_dir(at).ok();
        }
        held
    }

    fn start(mut cmd: Command, at: &Path, input: &str) -> Result<Held> {
        cmd.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped());
        // It must not outlive artlab, however artlab ends: the kernel sends it SIGTERM then, and it unmounts.
        // SAFETY: prctl is async-signal-safe and touches nothing of the parent's.
        unsafe {
            cmd.pre_exec(|| {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let (sig_tx, sig_rx) = std::sync::mpsc::channel::<libc::c_int>();
        let gone = Arc::new(AtomicBool::new(false));
        let ended = gone.clone();
        // The kernel's signal comes when the *thread* that started it ends, so that thread stays with it and keeps
        // the `Child` unreaped until it exits, making PID reuse before `libc::kill` impossible.
        std::thread::Builder::new().name("artlab-vault-mount".into()).spawn(move || {
            let mut child = match cmd.spawn() {
                Ok(c) => c,
                Err(e) => return drop(tx.send(Err(e))),
            };
            let pid = child.id() as libc::pid_t;
            let (stdin, stderr) = (child.stdin.take(), child.stderr.take());
            tx.send(Ok((pid, stdin, stderr))).ok();
            loop {
                match child.try_wait() {
                    Ok(Some(_)) | Err(_) => break,
                    Ok(None) => {}
                }
                match sig_rx.recv_timeout(Duration::from_millis(15)) {
                    Ok(sig) => {
                        if matches!(child.try_wait(), Ok(None)) {
                            // SAFETY: `child` is still unreaped, so the kernel cannot have recycled `pid`.
                            unsafe { libc::kill(pid, sig) };
                        }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        child.wait().ok();
                        break;
                    }
                }
            }
            ended.store(true, Ordering::Release);
        })?;
        let (pid, stdin, stderr) = rx.recv()?.with_context(|| "gocryptfs, which comes with artlab, doesn't start")?;
        #[cfg(not(test))]
        let _ = pid;
        let held = Held {
            at: at.to_path_buf(),
            #[cfg(test)]
            pid,
            gone,
            signal: sig_tx,
            closed: false,
        };
        if let Some(mut s) = stdin {
            s.write_all(format!("{input}\n").as_bytes()).ok();
        }
        // What it says: read on for as long as it runs (a full pipe would stop it), the start kept for the error.
        let text = Arc::new(Mutex::new(String::new()));
        let keep = text.clone();
        let reader = std::thread::spawn(move || {
            let mut buf = [0u8; 4096];
            let mut from = stderr;
            while let Some(n) = from.as_mut().and_then(|s| s.read(&mut buf).ok()).filter(|n| *n > 0) {
                let mut t = keep.lock().unwrap_or_else(|e| e.into_inner());
                if t.len() < 4000 {
                    t.push_str(&String::from_utf8_lossy(&buf[..n]));
                }
            }
        });
        let began = Instant::now();
        while !mounted(at) {
            if !held.alive() {
                reader.join().ok();
                let mut held = held;
                held.closed = true;
                let t = text.lock().unwrap_or_else(|e| e.into_inner()).trim().to_string();
                if t.contains("Password incorrect") {
                    return Err(WrongPassword.into());
                }
                if t.contains("fusermount") && t.contains("not found") {
                    bail!("The system's fusermount3 is missing: install the package fuse3.");
                }
                bail!("gocryptfs: {t}");
            }
            if began.elapsed() > Duration::from_secs(60) {
                held.close(at).ok();
                bail!("gocryptfs didn't open the folder within a minute.");
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        Ok(held)
    }

    impl Held {
        pub fn alive(&self) -> bool {
            !self.gone.load(Ordering::Acquire)
        }

        #[cfg(test)]
        pub fn pid(&self) -> libc::pid_t {
            self.pid
        }

        fn wait(&self, for_: Duration) -> bool {
            let began = Instant::now();
            while self.alive() && began.elapsed() < for_ {
                std::thread::sleep(Duration::from_millis(15));
            }
            !self.alive()
        }

        pub fn close(mut self, at: &Path) -> Result<()> {
            self.closed = true;
            self.close_inner(at)
        }

        fn close_inner(&self, at: &Path) -> Result<()> {
            // Properly, as long as something has a file open in it; then with force: gocryptfs unmounts on SIGTERM
            // whatever is open, and forgets the key.
            let began = Instant::now();
            while self.alive() && !unmount(at, false) && began.elapsed() < Duration::from_secs(3) {
                std::thread::sleep(Duration::from_millis(150));
            }
            if !self.wait(Duration::from_secs(1)) {
                self.signal.send(libc::SIGTERM).ok();
                if !self.wait(Duration::from_secs(5)) {
                    self.signal.send(libc::SIGKILL).ok();
                    self.wait(Duration::from_secs(2));
                }
            }
            if mounted(at) {
                unmount(at, true);
            }
            std::fs::remove_dir(at).ok();
            ensure!(!mounted(at) && !self.alive(), "The encrypted folder couldn't be locked; it is still open at {}.", at.display());
            Ok(())
        }
    }

    impl Drop for Held {
        fn drop(&mut self) {
            if !self.closed {
                self.closed = true;
                self.close_inner(&self.at).ok();
            }
        }
    }

    /// A folder left by a gocryptfs that was killed: nothing can read it, and nothing can be mounted over it.
    pub fn clear_dead(at: &Path) {
        if mounted(at) && std::fs::metadata(at).is_err_and(|e| e.raw_os_error() == Some(libc::ENOTCONN)) {
            unmount(at, true);
        }
    }

    /// Whether the recovery key opens `cipher`: mounted read-only beside the usual place, its names must be readable.
    pub fn key_fits(tools: &Tools, cipher: &Path, hex: &str) -> Result<bool> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let base = mounts();
        ensure_private_dir(&base)?;
        let at = base.join(format!("key-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(&at)?;
        let mut cmd = Command::new(&tools.gocryptfs);
        cmd.args(["-q", "-fg", "-nosyslog", "-ro", "-masterkey=stdin"]).arg("--").arg(cipher).arg(&at);
        let held = match start(cmd, &at, hex) {
            Ok(h) => h,
            Err(e) => {
                std::fs::remove_dir(&at).ok();
                return Err(e);
            }
        };
        // With another key every name is unreadable, and gocryptfs leaves such files out.
        let seen = std::fs::read_dir(&at).is_ok_and(|mut d| d.next().is_some());
        let own = [CONF, "gocryptfs.diriv"];
        let empty = !std::fs::read_dir(cipher)?.flatten().any(|e| !own.iter().any(|n| e.file_name().to_string_lossy().starts_with(n)));
        let fits = seen || empty;
        held.close(&at)?;
        Ok(fits)
    }

    /// Probe once whether FUSE mounts work in this environment (containers may have `/dev/fuse` without mount permission).
    pub fn can_mount(tools: &Tools) -> bool {
        static OK: OnceLock<bool> = OnceLock::new();
        if !tools.gocryptfs.is_file() || !tools.xray.is_file() || !Path::new("/dev/fuse").exists() {
            return false;
        }
        *OK.get_or_init(|| {
            let probe = mounts().join(format!("fuse-probe-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&probe);
            let v = Vault::of(&probe);
            let ok = v.create(tools, "probe").is_ok() && v.open(tools, "probe").is_ok();
            v.close().ok();
            std::fs::remove_dir_all(&probe).ok();
            ok
        })
    }
}

/// Windows and others: not yet (docs/hidden-assets.md#encryption).
#[cfg(not(target_os = "linux"))]
mod mount {
    use super::*;

    pub const SUPPORTED: bool = false;
    const WHY: &str = "Encrypted hidden assets can't be opened on this system yet.";

    #[derive(Debug)]
    pub struct Held;

    impl Held {
        pub fn alive(&self) -> bool {
            false
        }
        pub fn close(self, _at: &Path) -> Result<()> {
            Ok(())
        }
    }

    pub fn mounted(_at: &Path) -> bool {
        false
    }
    pub fn clear_dead(_at: &Path) {}
    pub fn open(_tools: &Tools, _cipher: &Path, _at: &Path, _password: &str) -> Result<Held> {
        bail!(WHY)
    }
    pub fn key_fits(_tools: &Tools, _cipher: &Path, _hex: &str) -> Result<bool> {
        bail!(WHY)
    }
    pub fn can_mount(_tools: &Tools) -> bool {
        false
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::library::Library;
    use crate::plan::{Have, Step, Want};
    use std::sync::Arc;

    /// gocryptfs from this checkout's engines; without them, or where nothing can be mounted (a container), these tests
    /// have nothing to run on and say so.
    fn tools() -> Option<Tools> {
        let dir = std::fs::read_dir(crate::settings::engines_dir()).ok()?.flatten().map(|e| e.path());
        let dir = dir.into_iter().find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("gocryptfs-")))?;
        let t = Tools { gocryptfs: dir.join("gocryptfs"), xray: dir.join("gocryptfs-xray") };
        if !can_mount(&t) {
            eprintln!("skipped: no gocryptfs in the engines folder, or FUSE mounts unavailable");
            return None;
        }
        Some(t)
    }

    #[test]
    fn mountinfo_escaping_handles_whitespace_and_backslashes() {
        assert_eq!(mount::escape_mountinfo("/a/b c\td\ne\\f"), "/a/b\\040c\\011d\\012e\\134f");
    }

    #[test]
    fn paths_rewritten_only_updates_matching_json_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("p.json");
        let from = Path::new("/lib/asset-1");
        let to = Path::new("/vault/asset-1");
        std::fs::write(&file, r#"{"a":"/lib/asset-1/pic.png","b":"/lib/asset-10/pic.png","c":"/lib/asset-1"}"#).unwrap();
        let out = Paths { from, to }.rewritten(&file).unwrap().unwrap();
        assert_eq!(out, r#"{"a":"/vault/asset-1/pic.png","b":"/lib/asset-10/pic.png","c":"/vault/asset-1"}"#);
    }

    /// Whether any file under `dir` holds `word`, in its name or in its bytes.
    fn found(dir: &Path, word: &str) -> bool {
        std::fs::read_dir(dir).unwrap().flatten().any(|e| {
            let p = e.path();
            e.file_name().to_string_lossy().contains(word)
                || if p.is_dir() { found(&p, word) } else { std::fs::read(&p).unwrap().windows(word.len()).any(|w| w == word.as_bytes()) }
        })
    }

    #[test]
    fn hidden_assets_are_unreadable_while_locked() {
        let Some(t) = tools() else { return };
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("lib");
        let vault = Arc::new(Vault::of(&root));
        let lib = Library::new(&root).with_vault(vault.clone());
        let plain = lib.create(Have::Idea, Want::Picture, "a barrel", "a barrel", 1, vec![Step::Picture]).unwrap();
        // Hidden before there was a password, with a record that names its files by their whole path.
        let old = lib.create(Have::Idea, Want::Picture, "zanzibar", "zanzibar", 1, vec![Step::Picture]).unwrap();
        let rec = lib.dir(&old.id).join("picture-1.png.provenance.json");
        let whole = |id: &str| serde_json::to_string(&lib.dir(id).join("picture-1.png")).unwrap();
        std::fs::write(&rec, format!("{{\"a\":{},\"b\":{}}}", whole(&old.id), whole(&plain.id))).unwrap();
        std::fs::create_dir(lib.dir(&old.id).join("model-1")).unwrap();
        std::fs::write(lib.dir(&old.id).join("model-1/model.glb"), vec![7u8; 3 << 20]).unwrap();
        lib.set_hidden(&old.id, true).unwrap();

        vault.create(&t, "pass wörd").unwrap();
        assert!(vault.open(&t, "wrong").unwrap_err().is::<WrongPassword>());
        assert!(!vault.is_open() && !mount::mounted(vault.path()));
        let hiding = lib.clone().hiding(true);
        let e = hiding.create(Have::Idea, Want::Picture, "x", "x", 1, vec![]).unwrap_err();
        assert!(e.to_string().contains("locked"), "never made in plain: {e}");
        vault.open(&t, "pass wörd").unwrap();

        // New hidden work never touches the library folder in plain.
        let new = hiding.create(Have::Idea, Want::Picture, "zanzibar too", "zanzibar too", 1, vec![Step::Picture]).unwrap();
        assert!(lib.encrypted(&new.id) && lib.dir(&new.id).starts_with(vault.path()) && !root.join(&new.id).exists());
        assert!(hiding.logs().starts_with(vault.path()) && lib.logs().starts_with(&root));
        assert_eq!(holding(&lib.dir(&new.id)).as_deref(), Some(vault.path()));

        // One a run still uses waits.
        let s = vault.settle(&|id| id == old.id, false, &mut |_, _| {});
        assert_eq!((s.moved_in, s.waiting.clone()), (0, vec![old.id.clone()]));
        let s = vault.settle(&|_| false, false, &mut |_, _| {});
        assert_eq!((s.moved_in, s.moved_out, s.failed.len()), (1, 0, 0), "{s:?}");
        assert!(!root.join(&old.id).exists() && lib.load(&old.id).unwrap().hidden);
        assert_eq!(std::fs::read(lib.dir(&old.id).join("model-1/model.glb")).unwrap(), vec![7u8; 3 << 20]);
        // Its record names the file where it is now, and still the other asset's.
        let text = std::fs::read_to_string(lib.dir(&old.id).join("picture-1.png.provenance.json")).unwrap();
        assert_eq!(text, format!("{{\"a\":{},\"b\":{}}}", whole(&old.id), whole(&plain.id)));
        assert_eq!(lib.list().len(), 3);

        // Deleted ones stay encrypted too.
        lib.delete_asset(&new.id).unwrap();
        assert!(vault.path().join(".trash/files").join(&new.id).is_dir() && lib.list().len() == 2);

        // Locked, even with a file still open in it.
        let _open = std::fs::File::open(lib.dir(&old.id).join("model-1/model.glb")).unwrap();
        vault.close().unwrap();
        assert!(!vault.path().exists());
        assert_eq!(lib.list().iter().map(|a| a.id.clone()).collect::<Vec<_>>(), std::slice::from_ref(&plain.id));
        assert!(!found(&root, "zanzibar") && !found(&root, &old.id));
        // A late save doesn't bring it back in plain.
        assert!(lib.save(&old).is_err() && !root.join(&old.id).exists());

        // Shown again for good: out it comes.
        vault.open(&t, "pass wörd").unwrap();
        lib.set_hidden(&old.id, false).unwrap();
        assert_eq!(vault.settle(&|_| false, false, &mut |_, _| {}).moved_out, 1);
        assert!(root.join(&old.id).join("model-1/model.glb").is_file() && !vault.has(&old.id));
        vault.remove().unwrap();
        assert!(!vault.exists() && lib.list().len() == 2);
    }

    #[test]
    fn password_and_recovery_key() {
        let Some(t) = tools() else { return };
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("lib");
        std::fs::create_dir_all(&root).unwrap();
        let v = Vault::of(&root);
        assert!(v.create(&t, "").is_err() && !v.exists());
        let key = v.create(&t, "one").unwrap();
        assert_eq!(key.split('-').count(), 8);
        v.open(&t, "one").unwrap();
        std::fs::write(v.path().join("x"), "y").unwrap();
        // Open already: the password still has to be right.
        assert!(v.open(&t, "two").unwrap_err().is::<WrongPassword>());
        v.close().unwrap();
        assert!(v.change_password(&t, "two", "three").unwrap_err().is::<WrongPassword>());
        v.change_password(&t, "one", "two").unwrap();
        assert!(v.check(&t, "one").is_err());
        v.check(&t, "two").unwrap();
        // A key that isn't this library's changes nothing.
        let other: String = key
            .chars()
            .map(|c| {
                if c == '0' {
                    '1'
                } else if c == '-' {
                    '-'
                } else {
                    '0'
                }
            })
            .collect();
        assert!(v.recover(&t, &other, "three").is_err());
        assert!(v.recover(&t, "12", "three").is_err());
        v.check(&t, "two").unwrap();
        v.recover(&t, &key.to_uppercase(), "three").unwrap();
        assert!(v.check(&t, "two").is_err());
        assert!(!v.cipher_dir().join("gocryptfs.conf.bak").exists(), "the old password would open it");
        v.open(&t, "three").unwrap();
        assert_eq!(std::fs::read_to_string(v.path().join("x")).unwrap(), "y");
    }

    #[test]
    fn a_crash_in_a_move_loses_nothing() {
        let Some(t) = tools() else { return };
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("lib");
        let v = Arc::new(Vault::of(&root));
        let lib = Library::new(&root).with_vault(v.clone());
        let a = lib.create(Have::Idea, Want::Picture, "a", "a", 1, vec![]).unwrap();
        lib.set_hidden(&a.id, true).unwrap();
        v.create(&t, "p").unwrap();
        v.open(&t, "p").unwrap();
        // Stopped after the copy was complete, and another one half way.
        let paths = Paths { from: &root.join(&a.id), to: &v.path().join(&a.id) };
        copy_tree(paths.from, paths.to, &paths).unwrap();
        std::fs::create_dir(v.path().join(".copying-b")).unwrap();
        // The program that holds it is killed: a dead mount, which the next open clears away.
        let pid = v.held.lock().unwrap().as_ref().unwrap().pid();
        unsafe { libc::kill(pid, libc::SIGKILL) };
        while v.is_open() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        v.open(&t, "p").unwrap();
        assert!(!root.join(&a.id).exists() && lib.load(&a.id).unwrap().hidden);
        assert!(!v.path().join(".copying-b").exists());
    }
}
