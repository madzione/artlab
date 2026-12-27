//! Encrypted hidden assets in the runner (docs/hidden-assets.md#encryption): when the encrypted folder opens, what keeps it open, and
//! putting everything away again. The folder itself is `artlab_core::vault`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, mpsc as std_mpsc};
use std::time::Duration;

use anyhow::{Result, ensure};
use artlab_core::vault::{Settled, Tools, Vault};
use artlab_engines::catalog::Resolved;
use tokio::sync::mpsc;

use crate::{GpuTask, Runner, Shared, TaskId};

pub use artlab_core::vault::{WrongPassword, supported};

/// The state of the encrypted folder, for the studio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VaultView {
    /// A password is set: hidden assets are encrypted.
    pub exists: bool,
    pub open: bool,
    /// To be locked as soon as nothing needs it any more.
    pub closing: bool,
    /// Runs of hidden work that keep it open.
    pub runs: usize,
    /// Assets being moved in or out: how many are done, of how many.
    pub moving: Option<(usize, usize)>,
}

pub(crate) struct Keeper {
    now: RwLock<Arc<Vault>>,
    /// Serializes `begin()` against the final close check in `put_away()` so a vault is never unmounted under a newly queued task.
    close_gate: Mutex<()>,
    /// What every queued or running task works with (its asset and its job, as text): an asset named here isn't moved.
    uses: Mutex<HashMap<TaskId, String>>,
    /// The tasks of hidden work.
    hidden: Mutex<HashSet<TaskId>>,
    closing: AtomicBool,
    /// Held by whoever opens, locks or moves.
    one: Mutex<()>,
    moving: Mutex<Option<(usize, usize)>>,
    /// What went wrong (true) or is worth knowing, for the studio to show.
    notes: Mutex<Vec<(String, bool)>>,
    /// sd-server runs with its log in the encrypted folder.
    server_inside: AtomicBool,
    /// Set while waiting to stop an sd-server whose log is in the encrypted folder.
    want_stop_server: AtomicBool,
    /// Set when the vault locks so the GPU worker drops any cached music blend from RAM.
    clear_blend: AtomicBool,
    wake: std_mpsc::Sender<()>,
}

impl Keeper {
    pub fn new(library: &Path, wake: std_mpsc::Sender<()>) -> Self {
        Self {
            now: RwLock::new(Arc::new(Vault::of(library))),
            close_gate: Mutex::default(),
            uses: Mutex::default(),
            hidden: Mutex::default(),
            closing: AtomicBool::new(false),
            one: Mutex::default(),
            moving: Mutex::default(),
            notes: Mutex::default(),
            server_inside: AtomicBool::new(false),
            want_stop_server: AtomicBool::new(false),
            clear_blend: AtomicBool::new(false),
            wake,
        }
    }

    pub fn current(&self) -> Arc<Vault> {
        self.now.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The Library is another folder now: the old one's hidden assets are locked.
    pub fn of_library(&self, dir: &Path) {
        let next = Vault::of(dir);
        if next.root() == self.current().root() {
            return;
        }
        let _one = self.one.lock().unwrap_or_else(|e| e.into_inner());
        let old = std::mem::replace(&mut *self.now.write().unwrap_or_else(|e| e.into_inner()), Arc::new(next));
        self.closing.store(false, Ordering::Release);
        self.clear_blend.store(true, Ordering::Release);
        if let Err(e) = old.close() {
            self.note(format!("{e:#}"), true);
        }
    }

    pub fn begin(&self, id: TaskId, uses: String, hide_new: bool) {
        let _gate = self.close_gate.lock().unwrap_or_else(|e| e.into_inner());
        let v = self.current();
        // Work on an encrypted asset counts too, however it was started.
        if v.is_open() && (hide_new || uses.contains(&*v.path().to_string_lossy()) || v.names_one(&uses)) {
            self.hidden.lock().unwrap_or_else(|e| e.into_inner()).insert(id);
        }
        self.uses.lock().unwrap_or_else(|e| e.into_inner()).insert(id, uses);
    }

    pub fn end(&self, id: TaskId) {
        self.uses.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
        self.hidden.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
        if self.closing.load(Ordering::Acquire) {
            self.wake.send(()).ok();
        }
    }

    pub fn hidden(&self, id: TaskId) -> bool {
        self.hidden.lock().unwrap_or_else(|e| e.into_inner()).contains(&id)
    }

    pub fn server_logs_to(&self, log: Option<&Path>) {
        let v = self.current();
        let inside = log.is_some_and(|l| l.starts_with(v.path()));
        self.server_inside.store(inside, Ordering::Release);
        if !inside {
            self.want_stop_server.store(false, Ordering::Release);
        }
    }

    pub fn stop_server_requested(&self) -> bool {
        self.want_stop_server.load(Ordering::Acquire) && self.server_inside.load(Ordering::Acquire)
    }

    pub fn take_clear_blend(&self) -> bool {
        self.clear_blend.swap(false, Ordering::AcqRel)
    }

    fn note(&self, text: String, error: bool) {
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).push((text, error));
    }

    fn busy(&self, id: &str) -> bool {
        self.uses.lock().unwrap_or_else(|e| e.into_inner()).values().any(|u| u.contains(id))
    }

    /// An idle sd-server would keep its log open in the folder. (A busy one isn't there: hidden runs are over, and an
    /// ordinary run starts it anew.)
    fn stop_server(&self, gpu: &mpsc::UnboundedSender<GpuTask>, at_most: Option<Duration>, mut keep_waiting: impl FnMut() -> bool) {
        let began = std::time::Instant::now();
        if self.server_inside.load(Ordering::Acquire) {
            self.want_stop_server.store(true, Ordering::Release);
            if gpu.send(GpuTask::StopServer).is_ok() {
                let on = || at_most.is_none_or(|t| began.elapsed() < t);
                while self.server_inside.load(Ordering::Acquire) && !gpu.is_closed() && on() && keep_waiting() {
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
            self.want_stop_server.store(false, Ordering::Release);
        }
    }

    fn settle(&self, v: &Vault, everything_out: bool) -> Settled {
        let done = v.settle(&|id| self.busy(id), everything_out, &mut |i, n| {
            *self.moving.lock().unwrap_or_else(|e| e.into_inner()) = Some((i, n));
        });
        *self.moving.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if done.moved_in > 0 {
            self.forget_traces(v.root());
        }
        for (id, why) in &done.failed {
            // Without a name: it may be read when hidden assets are out of sight.
            let what = if everything_out { "take a hidden asset out of" } else { "move an asset into or out of" };
            tracing::warn!("{id}: {why}");
            self.note(format!("Couldn't {what} the encrypted folder: {why}"), true);
        }
        done
    }

    /// What ordinary work left about assets that are encrypted now: the logs all runs share hold their prompts, and the
    /// player's copies their sound. Nobody can tell which lines are whose, so all of it goes.
    fn forget_traces(&self, library: &Path) {
        for e in std::fs::read_dir(library.join(".logs")).into_iter().flatten().flatten() {
            // Emptied, not deleted: sd-server may be writing to it.
            if let Ok(f) = std::fs::OpenOptions::new().write(true).open(e.path()) {
                f.set_len(0).ok();
            }
        }
        if self.uses.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
            std::fs::remove_dir_all(library.join(".work").join("words")).ok();
        }
        if let Some(d) = plain_sounds().filter(|_| !cfg!(test)) {
            std::fs::remove_dir_all(d).ok();
        }
    }

    /// Put everything away and lock, if that is wanted and nothing needs the folder any more.
    fn put_away(&self, gpu: &mpsc::UnboundedSender<GpuTask>) {
        let wanted = || self.closing.load(Ordering::Acquire) && self.hidden.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        if !wanted() {
            return;
        }
        // Wait for sd-server outside `self.one` so vault_open / vault_password / of_library aren't stalled behind the GPU queue.
        self.stop_server(gpu, None, wanted);
        let _one = self.one.lock().unwrap_or_else(|e| e.into_inner());
        if !wanted() {
            return;
        }
        let v = self.current();
        // An asset a run still uses keeps it open: locked now, it would stay unencrypted. Asked again when a run ends.
        if !self.settle(&v, false).waiting.is_empty() || !wanted() {
            return;
        }
        let _gate = self.close_gate.lock().unwrap_or_else(|e| e.into_inner());
        if !wanted() {
            return;
        }
        self.clear_blend.store(true, Ordering::Release);
        if let Err(e) = v.close() {
            self.note(format!("{e:#}"), true);
        }
        self.closing.store(false, Ordering::Release);
    }
}

/// The thread that puts hidden assets away; it ends with the runner.
pub(crate) fn keep(shared: &Arc<Shared>, gpu: &mpsc::UnboundedSender<GpuTask>, rx: std_mpsc::Receiver<()>) -> Result<()> {
    let (shared, gpu) = (Arc::downgrade(shared), gpu.downgrade());
    std::thread::Builder::new().name("artlab-vault".into()).spawn(move || {
        while rx.recv().is_ok() {
            let (Some(s), Some(gpu)) = (shared.upgrade(), gpu.upgrade()) else { break };
            s.vault.put_away(&gpu);
        }
    })?;
    Ok(())
}

/// Where the video player keeps clips' sound as WAV.
fn plain_sounds() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?;
    Some(base.join("artlab").join("video-sound"))
}

/// Where the player keeps `clip`'s sound: an encrypted clip's stays in the encrypted folder.
pub fn sounds_of(clip: &Path) -> Option<PathBuf> {
    match artlab_core::vault::holding(clip) {
        Some(inside) => Some(inside.join(".work").join("video-sound")),
        None => plain_sounds(),
    }
}

impl Runner {
    fn tools(&self) -> Tools {
        Resolved::new(&self.settings()).vault
    }

    pub fn vault(&self) -> VaultView {
        let k = &self.shared.vault;
        let v = k.current();
        VaultView {
            exists: v.exists(),
            open: v.is_open(),
            closing: k.closing.load(Ordering::Acquire),
            runs: k.hidden.lock().unwrap_or_else(|e| e.into_inner()).len(),
            moving: *k.moving.lock().unwrap_or_else(|e| e.into_inner()),
        }
    }

    /// What there is to say about the encrypted folder since the last call (true: something went wrong).
    pub fn vault_notes(&self) -> Vec<(String, bool)> {
        std::mem::take(&mut *self.shared.vault.notes.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Open the encrypted folder (about 0.1 s; longer while assets are being put away).
    pub fn vault_open(&self, password: &str) -> Result<()> {
        let k = &self.shared.vault;
        let _one = k.one.lock().unwrap_or_else(|e| e.into_inner());
        let v = k.current();
        let was_open = v.is_open();
        v.open(&self.tools(), password)?;
        k.closing.store(false, Ordering::Release);
        if !was_open && v.ours() {
            // Runs that a crash ended while it was open.
            self.shared.library().recover_encrypted(&|id| k.busy(id))?;
        }
        Ok(())
    }

    /// Lock it as soon as the runs of hidden work are done and every asset is where it belongs.
    pub fn vault_close(&self) {
        let k = &self.shared.vault;
        k.clear_blend.store(true, Ordering::Release);
        if k.current().is_open() {
            k.closing.store(true, Ordering::Release);
            k.wake.send(()).ok();
        }
    }

    /// Set the password: from now on hidden assets are encrypted. Leaves the folder open, and returns the recovery key.
    pub fn vault_create(&self, password: &str) -> Result<String> {
        let k = &self.shared.vault;
        let _one = k.one.lock().unwrap_or_else(|e| e.into_inner());
        let v = k.current();
        let key = v.create(&self.tools(), password)?;
        v.open(&self.tools(), password)?;
        k.closing.store(false, Ordering::Release);
        Ok(key)
    }

    pub fn vault_password(&self, old: &str, new: &str) -> Result<()> {
        let _one = self.shared.vault.one.lock().unwrap_or_else(|e| e.into_inner());
        self.shared.vault.current().change_password(&self.tools(), old, new)
    }

    /// A new password with the recovery key.
    pub fn vault_recover(&self, key: &str, new: &str) -> Result<()> {
        let _one = self.shared.vault.one.lock().unwrap_or_else(|e| e.into_inner());
        self.shared.vault.current().recover(&self.tools(), key, new)
    }

    /// Stop encrypting: every asset back into the library folder (they stay hidden), the encrypted folder deleted.
    pub fn vault_off(&self, password: &str) -> Result<()> {
        let k = &self.shared.vault;
        let _one = k.one.lock().unwrap_or_else(|e| e.into_inner());
        let v = k.current();
        let was_open = v.is_open();
        v.open(&self.tools(), password)?;
        let done = (|| {
            ensure!(v.ours(), "Hidden assets are open in another artlab; close it first.");
            ensure!(k.hidden.lock().unwrap_or_else(|e| e.into_inner()).is_empty(), "A run of hidden work isn't done yet.");
            k.stop_server(&self.gpu, Some(Duration::from_secs(30)), || true);
            let done = k.settle(&v, true);
            ensure!(done.waiting.is_empty(), "A run still uses {} of the assets.", done.waiting.len());
            ensure!(done.failed.is_empty(), "{} assets couldn't be taken out; they are still encrypted.", done.failed.len());
            v.remove()
        })();
        if done.is_ok() {
            k.closing.store(false, Ordering::Release);
        } else if !was_open {
            v.close()?;
        }
        done
    }

    /// What was deleted from hidden assets: the encrypted folder's own trash and its size, while it is open.
    pub fn vault_trash(&self) -> Option<(PathBuf, u64)> {
        let v = self.shared.vault.current();
        v.is_open().then(|| v.trash())
    }

    pub fn vault_empty_trash(&self) -> Result<()> {
        self.shared.vault.current().empty_trash()
    }

    /// Before artlab ends: stop the runs of hidden work, put everything away and lock.
    pub fn vault_finish(&self) {
        let k = &self.shared.vault;
        k.clear_blend.store(true, Ordering::Release);
        if !k.current().is_open() {
            return;
        }
        let live: Vec<TaskId> = k.uses.lock().unwrap_or_else(|e| e.into_inner()).keys().copied().collect();
        for id in live {
            self.cancel(id);
        }
        let began = std::time::Instant::now();
        while !k.uses.lock().unwrap_or_else(|e| e.into_inner()).is_empty() && began.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(50));
        }
        let _one = k.one.lock().unwrap_or_else(|e| e.into_inner());
        k.stop_server(&self.gpu, Some(Duration::from_secs(3)), || true);
        let v = k.current();
        if v.is_open() {
            k.settle(&v, false);
            if let Err(e) = v.close() {
                k.note(format!("{e:#}"), true);
            }
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use artlab_core::plan::{Have, Step, Want};

    fn wait(what: &str, mut until: impl FnMut() -> bool) {
        let began = std::time::Instant::now();
        while !until() {
            assert!(began.elapsed() < Duration::from_secs(20), "{what}");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Hidden again while runs go on: it locks when the last hidden run is done and no run uses an asset that must move.
    #[test]
    fn runs_keep_it_open() {
        let dir = tempfile::tempdir().unwrap();
        let settings = dir.path().join("settings.json");
        let s = artlab_core::Settings { library_dir: dir.path().join("lib"), ..Default::default() };
        let tools = Resolved::new(&s).vault;
        if !artlab_core::vault::can_mount(&tools) {
            return eprintln!("skipped: no gocryptfs in the engines folder, or FUSE mounts unavailable");
        }
        s.save_to(&settings).unwrap();
        let runner = Runner::new(settings, |_| {}).unwrap();
        let (sh, k) = (&runner.shared, &runner.shared.vault);
        let lib = runner.library();
        let make = |words: &str| lib.create(Have::Idea, Want::Picture, words, words, 1, vec![Step::Picture]).unwrap();
        let (used, free) = (make("used"), make("free"));
        std::fs::create_dir_all(lib.logs()).unwrap();
        std::fs::write(lib.logs().join("llama.log"), "free words").unwrap();
        runner.vault_create("p").unwrap();
        runner.hide_new(true);

        // A hidden run, with a log of its own; an ordinary one that reads a picture of an asset hidden meanwhile.
        let made = runner.library().create(Have::Idea, Want::Picture, "x", "x", 1, vec![]).unwrap();
        sh.begin(100, format!("{} job", made.id));
        runner.hide_new(false);
        sh.begin(101, format!("other-asset {:?}", lib.dir(&used.id).join("picture-1.png")));
        assert!(k.hidden(100) && !k.hidden(101));
        assert!(sh.library_for(100).logs().starts_with(k.current().path()) && sh.library_for(101).logs().starts_with(lib.root()));
        lib.set_hidden(&used.id, true).unwrap();
        lib.set_hidden(&free.id, true).unwrap();

        runner.vault_close();
        std::thread::sleep(Duration::from_millis(200));
        let v = runner.vault();
        assert!(v.open && v.closing && v.runs == 1 && !lib.encrypted(&free.id), "{v:?}");
        sh.forget(100);
        wait("the free one goes in", || lib.encrypted(&free.id));
        wait("moved", || runner.vault().moving.is_none());
        assert!(runner.vault().open && !lib.encrypted(&used.id), "a run still reads it");
        assert_eq!(std::fs::read(lib.root().join(".logs/llama.log")).unwrap(), b"", "it held the hidden one's words");
        sh.forget(101);
        wait("locked", || !runner.vault().closing);
        assert!(!runner.vault().open);
        assert!(!lib.dir(&used.id).exists() && lib.list().is_empty() && !runner.vault().closing);
        assert!(runner.vault_notes().is_empty());

        // Shown again before the last run ended: it stays open.
        runner.vault_open("p").unwrap();
        assert_eq!(lib.list().len(), 3);
        sh.begin(102, made.id.clone());
        assert!(k.hidden(102), "work on an encrypted asset, however it was started");
        runner.vault_close();
        runner.vault_open("p").unwrap();
        sh.forget(102);
        std::thread::sleep(Duration::from_millis(200));
        assert!(runner.vault().open && !runner.vault().closing);
        assert!(runner.vault_open("wrong").unwrap_err().is::<WrongPassword>() && runner.vault().open);

        runner.vault_off("p").unwrap();
        let all = lib.list();
        assert!(!runner.vault().exists && all.len() == 3 && all.iter().all(|a| a.hidden));
    }
}
