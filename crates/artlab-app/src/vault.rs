//! The password of hidden assets (docs/hidden-assets.md#encryption): its window (open, set, change, turn off, forgotten), Setup's page on
//! it, and what the studio does when the encrypted folder opens or locks. Passwords are checked on a thread: scrypt takes a
//! moment, and an asset may just be on its way in.

use std::sync::{Mutex, mpsc};

use artlab_core::AssetId;
use artlab_pipeline::{VaultView, WrongPassword, human_bytes};
use bevy_egui::egui;
use egui::{Margin, RichText};

use crate::state::Studio;
use crate::theme::{self, ACCENT, BAD, TEXT, TEXT2, TEXT3, WARN, icon};
use crate::viewer::ViewerState;

/// What the password is wanted for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Why {
    /// The eye.
    Show,
    /// Hide on a card, with hidden assets out of sight.
    Hide(AssetId),
    Set,
    Change,
    Off,
}

pub struct Ask {
    pub why: Why,
    /// The password as it is now (or the recovery key, with `forgot`).
    now: String,
    new: String,
    again: String,
    forgot: bool,
    error: Option<String>,
    /// The cursor goes into the first field.
    focus: bool,
}

impl Ask {
    pub fn new(why: Why) -> Self {
        Self { why, now: String::new(), new: String::new(), again: String::new(), forgot: false, error: None, focus: true }
    }
}

type Answer = anyhow::Result<Option<String>>;

#[derive(Default)]
pub struct VaultState {
    pub ask: Option<Ask>,
    /// The check under way, and what it was for.
    job: Option<(Why, Mutex<mpsc::Receiver<Answer>>)>,
    /// The recovery key, until the person has put it somewhere.
    key: Option<String>,
    was: VaultView,
    /// Hide them again at the next frame (the Library is another folder now).
    pub hide_again: bool,
}

/// Each frame: the password check's answer, and what changed in the encrypted folder.
pub fn tick(studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context) {
    if std::mem::take(&mut studio.vault.hide_again) && studio.show_hidden {
        crate::hidden::show_now(studio, viewer, ctx, false);
    }
    let got = studio.vault.job.as_ref().and_then(|(why, rx)| match rx.lock().unwrap().try_recv() {
        Ok(a) => Some((why.clone(), a)),
        Err(mpsc::TryRecvError::Disconnected) => Some((why.clone(), Err(anyhow::anyhow!("The check stopped.")))),
        Err(mpsc::TryRecvError::Empty) => None,
    });
    if let Some((why, answer)) = got {
        studio.vault.job = None;
        match answer {
            Ok(key) => done(studio, viewer, ctx, why, key),
            Err(e) => {
                if let Some(a) = &mut studio.vault.ask {
                    if e.is::<WrongPassword>() {
                        a.now.clear();
                    }
                    a.error = Some(format!("{e:#}"));
                    a.focus = true;
                }
            }
        }
    }
    for (text, error) in studio.runner.vault_notes() {
        studio.toast(text, error);
    }
    let now = studio.runner.vault();
    let was = std::mem::replace(&mut studio.vault.was, now);
    if was.open && !now.open {
        if studio.show_hidden && now.exists {
            // Gone without being asked (its program was ended from outside): nothing of it can be read any more.
            crate::hidden::show_now(studio, viewer, ctx, false);
            studio.toast("The encrypted folder was closed from outside artlab. Hidden assets are locked.", true);
        }
        studio.refresh_assets();
    }
    if studio.vault.job.is_some() || now.moving.is_some() || now.closing {
        ctx.request_repaint_after(std::time::Duration::from_millis(100));
    }
}

/// The password was right.
fn done(studio: &mut Studio, viewer: &mut ViewerState, ctx: &egui::Context, why: Why, key: Option<String>) {
    studio.vault.ask = None;
    forget_typed(ctx);
    match why {
        Why::Show => crate::hidden::show_now(studio, viewer, ctx, true),
        Why::Hide(id) => {
            if let Some(a) = studio.assets.iter().find(|a| a.id == id).cloned() {
                crate::hidden::set_now(studio, viewer, ctx, &a, true);
            }
            studio.runner.vault_close();
        }
        Why::Set => {
            studio.vault.key = key;
            if !studio.show_hidden {
                studio.runner.vault_close();
            }
        }
        Why::Change => studio.toast("The password is changed. The recovery key stays the same.", false),
        Why::Off => {
            studio.refresh_assets();
            studio.toast("Hidden assets aren't encrypted any more. They are still hidden.", false);
        }
    }
}

/// Text boxes keep what was typed, for Undo.
fn forget_typed(ctx: &egui::Context) {
    ctx.data_mut(|d| d.remove_by_type::<egui::text_edit::TextEditState>());
}

fn start(studio: &mut Studio, ctx: &egui::Context) {
    let Some(ask) = &studio.vault.ask else { return };
    let (runner, why, ctx) = (studio.runner.clone(), ask.why.clone(), ctx.clone());
    let (now, new, forgot, for_) = (ask.now.clone(), ask.new.clone(), ask.forgot, ask.why.clone());
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let answer = (|| -> Answer {
            if forgot {
                runner.vault_recover(&now, &new)?;
            }
            let password = if forgot { &new } else { &now };
            match why {
                Why::Show | Why::Hide(_) => runner.vault_open(password)?,
                Why::Set => return runner.vault_create(&new).map(Some),
                Why::Change if !forgot => runner.vault_password(&now, &new)?,
                Why::Change => {}
                Why::Off => runner.vault_off(password)?,
            }
            Ok(None)
        })();
        tx.send(answer).ok();
        ctx.request_repaint();
    });
    studio.vault.job = Some((for_, Mutex::new(rx)));
}

fn secret(ui: &mut egui::Ui, id: &str, text: &mut String, label: &str, hide: bool, focus: bool) -> bool {
    ui.label(RichText::new(label).size(12.0).color(*TEXT2));
    let r =
        ui.add(egui::TextEdit::singleline(text).id_salt(id).password(hide).desired_width(f32::INFINITY).margin(Margin::symmetric(8, 6)));
    if focus {
        r.request_focus();
    }
    ui.add_space(4.0);
    r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))
}

pub fn window(ctx: &egui::Context, studio: &mut Studio) {
    if let Some(key) = studio.vault.key.clone() {
        return key_window(ctx, studio, &key);
    }
    let waiting = studio.vault.job.is_some();
    let moving = studio.runner.vault().moving;
    let Some(ask) = &mut studio.vault.ask else { return };
    let (title, text, button) = match &ask.why {
        Why::Show => ("Show hidden assets", "They are encrypted. The password opens them until you hide them again.", "Show"),
        Why::Hide(_) => ("Hide and encrypt", "The password is needed to put it with the other hidden assets.", "Hide"),
        Why::Set => (
            "Encrypt hidden assets",
            "Hidden assets will be encrypted: their pictures, clips, songs, models, words and names. artlab asks for this password \
             whenever you show them. A few random words make a good one.",
            "Encrypt",
        ),
        Why::Change => ("Change the password", "", "Change"),
        Why::Off => (
            "Stop encrypting",
            "Hidden assets go back into the library folder, readable by any program. They stay hidden in artlab. What is in their trash \
             is deleted for good.",
            "Stop encrypting",
        ),
    };
    let (mut go, mut close) = (false, false);
    let r = egui::Modal::new("vault-ask".into()).frame(theme::panel_frame().inner_margin(Margin::same(18))).show(ctx, |ui| {
        ui.set_width(400.0);
        ui.label(theme::bold(format!("{}  {title}", icon::LOCK_KEY), 15.0));
        ui.add_space(6.0);
        if !text.is_empty() {
            ui.label(theme::dim(text));
            ui.add_space(8.0);
        }
        let focus = std::mem::take(&mut ask.focus);
        ui.add_enabled_ui(!waiting, |ui| {
            let first = ask.why != Why::Set;
            if first {
                let label = if ask.forgot { "Recovery key" } else { "Password" };
                go |= secret(ui, "vault-now", &mut ask.now, label, !ask.forgot, focus);
            }
            if ask.forgot || matches!(ask.why, Why::Set | Why::Change) {
                go |= secret(ui, "vault-new", &mut ask.new, "New password", true, focus && !first);
                go |= secret(ui, "vault-again", &mut ask.again, "New password again", true, false);
            }
        });
        let two = ask.forgot || matches!(ask.why, Why::Set | Why::Change);
        let differ = two && !ask.again.is_empty() && ask.new != ask.again;
        if differ {
            ui.label(RichText::new("The two aren't the same yet.").size(12.0).color(*WARN));
        } else if let Some(e) = &ask.error {
            ui.label(RichText::new(format!("{}  {e}", icon::WARNING)).size(12.0).color(*BAD));
        }
        let full = (ask.why == Why::Set || !ask.now.is_empty()) && (!two || (!ask.new.is_empty() && ask.new == ask.again));
        go &= full;
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if waiting {
                ui.spinner();
                let text = match moving {
                    Some((i, n)) => format!("Moving assets: {} of {n}", i + 1),
                    None => "One moment…".into(),
                };
                ui.label(theme::dim(text));
                return;
            }
            go |= theme::accent_button(ui, icon::LOCK_KEY, button, full).clicked();
            if ui.button("Cancel").clicked() {
                close = true;
            }
            if ask.why != Why::Set {
                let text = if ask.forgot { "Use the password" } else { "Forgot it?" };
                if theme::link(ui, "", text, true).on_hover_text("The recovery key was shown when the password was set").clicked() {
                    (ask.forgot, ask.error, ask.focus) = (!ask.forgot, None, true);
                    ask.now.clear();
                }
            }
        });
    });
    if waiting {
        return;
    }
    if go {
        ask.error = None;
        start(studio, ctx);
    } else if close || r.should_close() {
        studio.vault.ask = None;
        forget_typed(ctx);
    }
}

fn key_window(ctx: &egui::Context, studio: &mut Studio, key: &str) {
    egui::Modal::new("vault-key".into()).frame(theme::panel_frame().inner_margin(Margin::same(18))).show(ctx, |ui| {
        ui.set_width(440.0);
        ui.label(theme::bold(format!("{}  Your recovery key", icon::KEY), 15.0));
        ui.add_space(6.0);
        ui.label(theme::dim(
            "If you forget the password, this key opens your hidden assets. artlab doesn't keep it and shows it only now. Write it down \
             or put it in a password manager.",
        ));
        ui.add_space(8.0);
        let groups: Vec<&str> = key.split('-').collect();
        for half in groups.chunks(4) {
            ui.label(RichText::new(half.join("-")).monospace().size(15.0).color(*TEXT));
        }
        ui.add_space(6.0);
        ui.label(
            RichText::new("If you lose both the password and this key, the assets are lost. Nobody can bring them back.")
                .size(12.0)
                .color(*WARN),
        );
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            if theme::button(ui, icon::COPY, "Copy", true).clicked() {
                ui.ctx().copy_text(key.to_string());
            }
            if theme::accent_button(ui, icon::CHECK, "I have saved it", true).clicked() {
                studio.vault.key = None;
            }
        });
    });
}

/// The lock in the top bar: hidden assets are out of sight, but not locked yet.
pub fn closing_mark(ui: &mut egui::Ui, studio: &Studio) {
    let v = studio.runner.vault();
    if !v.closing {
        return;
    }
    let why = match (v.moving, v.runs) {
        (Some((i, n)), _) => format!("Encrypting hidden assets: {} of {n}", i + 1),
        (None, 0) if !v.open => "Locking hidden assets".into(),
        (None, 0) => "Hidden assets are locked as soon as the runs that use them are done.".into(),
        (None, n) => {
            format!("Hidden assets are out of sight. They are locked when {n} hidden run{} done.", if n == 1 { " is" } else { "s are" })
        }
    };
    ui.label(RichText::new(icon::LOCK_OPEN).size(16.0).color(*ACCENT)).on_hover_text(why);
}

/// Setup › Hidden assets.
pub fn page(ui: &mut egui::Ui, studio: &mut Studio) {
    let v = studio.runner.vault();
    let line = |ui: &mut egui::Ui, text: &str| ui.label(RichText::new(text).size(12.5).color(*TEXT2));
    if !v.exists {
        line(
            ui,
            "Hidden assets leave the Gallery and every picker. Their files stay in the library folder, where other programs can read them. \
             With a password, artlab encrypts them.",
        );
        ui.add_space(8.0);
        let can = artlab_pipeline::vault_supported();
        if theme::accent_button(ui, icon::LOCK_KEY, "Set a password…", can).clicked() {
            studio.vault.ask = Some(Ask::new(Why::Set));
        }
        if !can {
            line(ui, "Encryption isn't built for this system yet.");
        }
    } else {
        let lib = studio.runner.library();
        let plain = studio.hidden.iter().filter(|id| !lib.encrypted(id) && lib.root().join(id).is_dir()).count();
        let state = match (v.open, v.closing) {
            (_, true) => format!("{}  Being locked", icon::LOCK_OPEN),
            (true, false) => format!("{}  Open, until you hide them again", icon::LOCK_OPEN),
            (false, false) => format!("{}  Encrypted and locked", icon::LOCK),
        };
        ui.label(RichText::new(state).font(theme::medium(14.0)).color(if v.open { *ACCENT } else { *TEXT }));
        if plain > 0 {
            let (s, are) = if plain == 1 { ("", "isn't") } else { ("s", "aren't") };
            let when = if v.open { "It happens when you hide them again." } else { "Show them and hide them again to do it." };
            ui.label(RichText::new(format!("{plain} hidden asset{s} {are} encrypted yet. {when}")).size(12.0).color(*WARN));
        }
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if theme::button(ui, icon::KEY, "Change the password…", true).clicked() {
                studio.vault.ask = Some(Ask::new(Why::Change));
            }
            if theme::button(ui, icon::LOCK_OPEN, "Stop encrypting…", !v.closing).clicked() {
                studio.vault.ask = Some(Ask::new(Why::Off));
            }
        });
        // Only while they are shown: walking the trash each frame is cheap, but its files' names are theirs.
        if let Some((dir, bytes)) = studio.runner.vault_trash().filter(|(_, n)| studio.show_hidden && *n > 0) {
            ui.add_space(12.0);
            line(ui, &format!("Deleted hidden assets: {}. They don't go to the desktop trash.", human_bytes(bytes)));
            ui.horizontal(|ui| {
                if theme::button(ui, icon::FOLDER_OPEN, "Open their trash", true).clicked() {
                    crate::ui::open_path(&dir);
                }
                if theme::button(ui, icon::TRASH, "Delete for good", true).clicked()
                    && let Err(e) = studio.runner.vault_empty_trash()
                {
                    studio.toast(format!("{e:#}"), true);
                }
            });
        }
    }
    ui.add_space(16.0);
    ui.label(RichText::new("Good to know").font(theme::medium(13.0)).color(*TEXT));
    for t in [
        "While hidden assets are shown, other programs you run can read them too.",
        "How many files there are, their sizes and dates can be seen without the password. Names and contents can't.",
        "Setting a password empties artlab's shared logs and the player's copies of clips' sound: they hold traces of hidden work.",
        "Copies made before stay as they are: backups, snapshots, the desktop trash, and thumbnails of your file manager.",
        "Moves made from a sentence belong to every character and aren't encrypted.",
    ] {
        ui.label(RichText::new(format!("•  {t}")).size(12.0).color(*TEXT3));
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    fn answer(s: &mut Studio, v: &mut ViewerState, ctx: &egui::Context) {
        start(s, ctx);
        while s.vault.job.is_some() {
            std::thread::sleep(std::time::Duration::from_millis(5));
            tick(s, v, ctx);
        }
    }

    /// The studio's way: set a password, show with it, make something, hide again, and nothing is left to see.
    #[test]
    fn shown_only_with_the_password() {
        let dir = tempfile::tempdir().unwrap();
        let pic = dir.path().join("p.png");
        image::RgbImage::new(8, 8).save(&pic).unwrap();
        let ctx = egui::Context::default();
        let mut v = ViewerState::default();
        let mut s = crate::state::tests::studio_in(dir.path());
        let tools = artlab_engines::catalog::Resolved::new(&s.runner.settings()).vault;
        if !artlab_core::vault::can_mount(&tools) {
            return eprintln!("skipped: no gocryptfs in the engines folder, or FUSE mounts unavailable");
        }
        s.vault.ask = Some(Ask { new: "p".into(), again: "p".into(), ..Ask::new(Why::Set) });
        answer(&mut s, &mut v, &ctx);
        assert!(s.vault.key.take().is_some() && s.vault.ask.is_none() && !s.show_hidden);
        let locked = |s: &mut Studio, v: &mut ViewerState| {
            while s.runner.vault().open {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            tick(s, v, &ctx);
        };
        locked(&mut s, &mut v);

        crate::hidden::show(&mut s, &mut v, &ctx, true);
        assert!(!s.show_hidden && s.vault.ask.is_some(), "it asks first");
        s.vault.ask.as_mut().unwrap().now = "wrong".into();
        answer(&mut s, &mut v, &ctx);
        assert!(!s.show_hidden && s.vault.ask.as_ref().is_some_and(|a| a.error.is_some() && a.now.is_empty()));
        s.vault.ask.as_mut().unwrap().now = "p".into();
        answer(&mut s, &mut v, &ctx);
        assert!(s.show_hidden && s.vault.ask.is_none());

        let made = s.runner.import_picture(&pic).unwrap();
        s.refresh_assets();
        assert!(made.hidden && s.runner.library().encrypted(&made.id) && s.assets.len() == 1);
        crate::hidden::show(&mut s, &mut v, &ctx, false);
        assert!(s.assets.is_empty(), "out of sight at once");
        locked(&mut s, &mut v);
        assert!(s.assets.is_empty() && s.out_of_sight(Some(&made.id)), "a late message about it says nothing of it");
        assert!(!dir.path().join("lib").join(&made.id).exists());

        // Closed from outside while shown: hidden, and said so.
        crate::hidden::show(&mut s, &mut v, &ctx, true);
        s.vault.ask.as_mut().unwrap().now = "p".into();
        answer(&mut s, &mut v, &ctx);
        assert_eq!(s.assets.len(), 1);
        let at = s.runner.library().dir(&made.id);
        let at = at.parent().unwrap();
        assert!(std::process::Command::new("fusermount3").arg("-u").arg(at).status().unwrap().success());
        locked(&mut s, &mut v);
        assert!(!s.show_hidden && s.assets.is_empty() && s.toasts.iter().any(|t| t.text.contains("outside")));
    }
}
