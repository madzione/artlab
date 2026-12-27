//! Run an engine as a child process: stream its stdout+stderr line by line (engines redraw
//! progress bars with `\r`, so both `\r` and `\n` end a line), keep a full log file, and stop it
//! on cancel or when the line handler says so (e.g. a GPU engine that fell back to the CPU).

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{Context, Result};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Debug, thiserror::Error)]
#[error("cancelled")]
pub struct Cancelled;

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct Aborted(pub String);

/// What the line handler wants.
pub enum Control {
    Continue,
    /// Kill the process and fail with this message.
    Abort(String),
}

#[derive(Debug, Clone)]
pub struct Invocation {
    pub program: PathBuf,
    pub args: Vec<OsString>,
    pub cwd: Option<PathBuf>,
    pub env: Vec<(String, String)>,
}

impl Invocation {
    pub fn new(program: impl Into<PathBuf>) -> Self {
        Self { program: program.into(), args: Vec::new(), cwd: None, env: Vec::new() }
    }

    pub fn arg(mut self, a: impl Into<OsString>) -> Self {
        self.args.push(a.into());
        self
    }

    pub fn args<I: IntoIterator<Item = S>, S: Into<OsString>>(mut self, a: I) -> Self {
        self.args.extend(a.into_iter().map(Into::into));
        self
    }

    pub fn cwd(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cwd = Some(dir.into());
        self
    }

    pub fn env(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.env.push((k.into(), v.into()));
        self
    }

    /// A shell-like rendering for logs and error messages.
    pub fn display(&self) -> String {
        let mut s = self.program.display().to_string();
        for a in &self.args {
            let a = a.to_string_lossy();
            if a.contains(' ') || a.is_empty() {
                s.push_str(&format!(" '{a}'"));
            } else {
                s.push(' ');
                s.push_str(&a);
            }
        }
        s
    }
}

#[derive(Debug)]
pub struct Outcome {
    pub code: Option<i32>,
    /// The last line that wasn't a progress bar — usually the reason a run failed.
    pub last_line: Option<String>,
}

impl Outcome {
    pub fn success(&self) -> bool {
        self.code == Some(0)
    }
}

/// Split a byte stream into lines on `\r` or `\n`, keeping a partial tail between calls.
#[derive(Default)]
pub struct LineSplitter {
    buf: Vec<u8>,
}

impl LineSplitter {
    pub fn push(&mut self, bytes: &[u8]) -> Vec<String> {
        let mut out = Vec::new();
        for &b in bytes {
            if b == b'\n' || b == b'\r' {
                if !self.buf.is_empty() {
                    out.push(String::from_utf8_lossy(&self.buf).into_owned());
                    self.buf.clear();
                }
            } else {
                self.buf.push(b);
            }
        }
        out
    }

    pub fn finish(&mut self) -> Option<String> {
        (!self.buf.is_empty()).then(|| String::from_utf8_lossy(&std::mem::take(&mut self.buf)).into_owned())
    }
}

async fn pump(mut src: impl AsyncRead + Unpin, is_err: bool, tx: mpsc::UnboundedSender<(bool, Vec<u8>)>) {
    let mut buf = vec![0u8; 16 * 1024];
    loop {
        match src.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if tx.send((is_err, buf[..n].to_vec())).is_err() {
                    break;
                }
            }
        }
    }
}

/// Run `inv`, appending everything it prints to `log`. `on_line` sees every line.
/// Returns the exit code, or `Cancelled` / `Aborted` errors.
pub async fn run(inv: &Invocation, log: &Path, cancel: &CancellationToken, mut on_line: impl FnMut(&str) -> Control) -> Result<Outcome> {
    if let Some(dir) = log.parent() {
        tokio::fs::create_dir_all(dir).await.ok();
    }
    let mut logf = tokio::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log)
        .await
        .with_context(|| format!("opening log {}", log.display()))?;
    logf.write_all(format!("$ {}\n", inv.display()).as_bytes()).await?;

    let mut cmd = Command::new(&inv.program);
    cmd.args(&inv.args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
    if let Some(dir) = &inv.cwd {
        cmd.current_dir(dir);
    }
    for (k, v) in &inv.env {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().with_context(|| format!("starting {}", inv.program.display()))?;

    let (tx, mut rx) = mpsc::unbounded_channel();
    tokio::spawn(pump(child.stdout.take().unwrap(), false, tx.clone()));
    tokio::spawn(pump(child.stderr.take().unwrap(), true, tx));

    let mut split_out = LineSplitter::default();
    let mut split_err = LineSplitter::default();
    let mut last_line: Option<String> = None;
    let mut abort: Option<String> = None;
    loop {
        tokio::select! {
            _ = cancel.cancelled() => {
                child.kill().await.ok();
                logf.write_all(b"\n[artlab] cancelled\n").await.ok();
                return Err(Cancelled.into());
            }
            item = rx.recv() => {
                let Some((is_err, chunk)) = item else { break };
                logf.write_all(&chunk).await.ok();
                let split = if is_err { &mut split_err } else { &mut split_out };
                for line in split.push(&chunk) {
                    if !is_bar(&line) {
                        last_line = Some(line.trim().to_string());
                    }
                    if let Control::Abort(msg) = on_line(&line) {
                        abort = Some(msg);
                        break;
                    }
                }
                if abort.is_some() {
                    child.kill().await.ok();
                    break;
                }
            }
        }
    }
    if abort.is_none() {
        for split in [&mut split_out, &mut split_err] {
            if let Some(line) = split.finish() {
                if !is_bar(&line) {
                    last_line = Some(line.trim().to_string());
                }
                if let Control::Abort(msg) = on_line(&line) {
                    abort = Some(msg);
                    break;
                }
            }
        }
    }
    let status = child.wait().await?;
    logf.flush().await.ok();
    if let Some(msg) = abort {
        return Err(Aborted(msg).into());
    }
    Ok(Outcome { code: status.code(), last_line })
}

/// Progress-bar redraws aren't useful as "the last thing it said".
fn is_bar(line: &str) -> bool {
    let t = line.trim();
    t.is_empty() || t.starts_with('|') || t.contains("[flow] [") || t.contains("\u{1b}[K")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_on_cr_and_lf_across_chunks() {
        let mut s = LineSplitter::default();
        assert_eq!(s.push(b"a\rb"), vec!["a"]);
        assert_eq!(s.push(b"c\n\nd"), vec!["bc"]);
        assert_eq!(s.finish(), Some("d".into()));
        assert_eq!(s.finish(), None);
    }

    #[tokio::test]
    async fn runs_streams_and_aborts() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("log.txt");
        let cancel = CancellationToken::new();
        let inv = Invocation::new("sh").args(["-c", "echo one; echo two 1>&2; exit 3"]);
        let mut seen = Vec::new();
        let out = run(&inv, &log, &cancel, |l| {
            seen.push(l.to_string());
            Control::Continue
        })
        .await
        .unwrap();
        assert_eq!(out.code, Some(3));
        seen.sort();
        assert_eq!(seen, vec!["one", "two"]);
        assert!(std::fs::read_to_string(&log).unwrap().contains("one"));

        let inv = Invocation::new("sh").args(["-c", "echo bad; sleep 5"]);
        let err =
            run(&inv, &log, &cancel, |l| if l == "bad" { Control::Abort("nope".into()) } else { Control::Continue }).await.unwrap_err();
        assert!(err.downcast_ref::<Aborted>().is_some());
    }

    #[tokio::test]
    async fn cancels() {
        let dir = tempfile::tempdir().unwrap();
        let cancel = CancellationToken::new();
        let c2 = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            c2.cancel();
        });
        let inv = Invocation::new("sleep").arg("5");
        let t = std::time::Instant::now();
        let err = run(&inv, &dir.path().join("l"), &cancel, |_| Control::Continue).await.unwrap_err();
        assert!(err.downcast_ref::<Cancelled>().is_some());
        assert!(t.elapsed().as_secs() < 3);
    }
}
