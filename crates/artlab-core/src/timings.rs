//! How long runs take on this machine (docs/studio-ui.md#run-times): every finished run is written down with what decides its time (model,
//! engine, steps, size; never a prompt, a seed or a file of the person's), and an estimate is the usual time of the
//! latest runs like it. artlab's own formulas only stand in until there is one.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::Result;
use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};

/// An estimate looks at this many of the latest runs like it.
pub const KEEP: usize = 30;
/// The latest runs count most: a run this many runs older counts half. So an engine that got faster shows after a few
/// runs, not after half of [`KEEP`].
const HALF_LIFE: f64 = 5.0;
/// The file is thinned out (to [`KEEP`] of each kind of run) when it grows past this many runs.
const THIN_ABOVE: usize = 3000;

/// What a run does, as far as its time goes.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Work {
    /// "video generate", "picture", "music", "build", …
    pub kind: String,
    /// The model's file (or name).
    #[serde(default)]
    pub model: String,
    /// Everything else that is picked: engine, steps, guidance, parts switched on, …
    #[serde(default)]
    pub settings: BTreeMap<String, String>,
    /// How much is made: "1344×736 ×4", "864×480 × 124".
    #[serde(default)]
    pub size: String,
    /// What artlab's own formula says, in seconds. It carries times over between sizes and steps, so it has to grow
    /// the way the run does; its level doesn't matter once a run is on record.
    pub guess: f64,
}

impl Work {
    pub fn new(kind: &str, model: impl Into<String>, guess: f64) -> Self {
        Self { kind: kind.into(), model: model.into(), guess, ..Default::default() }
    }

    pub fn with(mut self, key: &str, value: impl ToString) -> Self {
        self.settings.insert(key.into(), value.to_string());
        self
    }

    pub fn size(mut self, size: impl Into<String>) -> Self {
        self.size = size.into();
        self
    }
}

/// One finished run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Run {
    pub at: DateTime<Local>,
    #[serde(flatten)]
    pub work: Work,
    pub seconds: f64,
}

/// Where an estimate comes from, the least sure first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Basis {
    /// artlab's own formula: nothing like it has run here.
    Formula,
    /// This many runs of the same model with other settings, scaled.
    Model(usize),
    /// This many runs with the same settings at other sizes, scaled.
    Settings(usize),
    /// This many runs of exactly this.
    Same(usize),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    pub seconds: f64,
    /// Of several runs together, the least sure one's.
    pub basis: Basis,
}

impl Estimate {
    pub fn times(self, n: u32) -> Self {
        Self { seconds: self.seconds * n as f64, ..self }
    }

    pub fn plus(self, other: Self) -> Self {
        Self { seconds: self.seconds + other.seconds, basis: self.basis.min(other.basis) }
    }

    /// Where the time comes from, for a tooltip.
    pub fn why(&self) -> String {
        let runs = |n: usize| if n == 1 { "the last run".to_string() } else { format!("the last {n} runs") };
        match self.basis {
            Basis::Same(n) => format!("Time from {} with these settings", runs(n)),
            Basis::Settings(n) => format!("Time from {} with these settings at other sizes", runs(n)),
            Basis::Model(n) => format!("Time from {} of this model with other settings", runs(n)),
            Basis::Formula => "A rough time: this hasn't run here yet. It gets exact with the first run.".into(),
        }
    }
}

/// Runs one after another.
impl std::iter::Sum for Estimate {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self { seconds: 0.0, basis: Basis::Same(usize::MAX) }, Self::plus)
    }
}

/// The runs on record, oldest first, in a file of one JSON line each.
#[derive(Debug, Default)]
pub struct History {
    path: PathBuf,
    runs: Vec<Run>,
}

impl History {
    /// The file beside the settings, so a settings file of its own (`--settings`) has times of its own.
    pub fn path_beside(settings: &Path) -> PathBuf {
        settings.with_file_name("timings.jsonl")
    }

    /// Read the file; lines that can't be read are left out, a missing file is an empty history.
    pub fn load(path: &Path) -> Self {
        let text = std::fs::read_to_string(path).unwrap_or_default();
        let runs: Vec<Run> = text.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
        let mut h = Self { path: path.to_path_buf(), runs };
        if h.runs.len() > THIN_ABOVE {
            h.thin();
            h.rewrite().ok();
        }
        h
    }

    pub fn runs(&self) -> &[Run] {
        &self.runs
    }

    /// Write down a finished run. The file is read again, so runs of another artlab (the CLI beside the studio) count.
    pub fn add(&mut self, work: Work, seconds: f64) -> Result<()> {
        self.add_all(vec![Run { at: Local::now(), work, seconds }])
    }

    /// Write down several runs, oldest first.
    pub fn add_all(&mut self, runs: Vec<Run>) -> Result<()> {
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut lines = String::new();
        for r in &runs {
            lines += &serde_json::to_string(r)?;
            lines.push('\n');
        }
        // One write in append mode: two artlabs don't cut into each other's lines.
        std::fs::OpenOptions::new().create(true).append(true).open(&self.path)?.write_all(lines.as_bytes())?;
        *self = Self::load(&self.path);
        Ok(())
    }

    /// Forget every run (the file goes too).
    pub fn clear(&mut self) -> Result<()> {
        self.runs.clear();
        match std::fs::remove_file(&self.path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
            _ => Ok(()),
        }
    }

    fn thin(&mut self) {
        let mut seen: Vec<(Work, usize)> = Vec::new();
        let mut kept: Vec<Run> = Vec::new();
        for r in self.runs.drain(..).rev() {
            let same =
                |w: &Work| w.kind == r.work.kind && w.model == r.work.model && w.settings == r.work.settings && w.size == r.work.size;
            let n = match seen.iter_mut().find(|(w, _)| same(w)) {
                Some((_, n)) => {
                    *n += 1;
                    *n
                }
                None => {
                    seen.push((r.work.clone(), 1));
                    1
                }
            };
            if n <= KEEP {
                kept.push(r);
            }
        }
        kept.reverse();
        self.runs = kept;
    }

    fn rewrite(&self) -> Result<()> {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let mut text = String::new();
        for r in &self.runs {
            text += &serde_json::to_string(r)?;
            text.push('\n');
        }
        let tmp =
            self.path.with_extension(format!("jsonl.{}-{}.tmp", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        let res = std::fs::write(&tmp, text).and_then(|_| std::fs::rename(&tmp, &self.path));
        if let Err(e) = res {
            std::fs::remove_file(&tmp).ok();
            return Err(e.into());
        }
        Ok(())
    }

    /// How long `work` should take: the usual time of the latest runs of exactly this; else of the same settings at
    /// other sizes, or of the same model with other settings, each scaled by what the formula says of both; else the
    /// formula itself.
    pub fn estimate(&self, work: &Work) -> Estimate {
        let model = |w: &Work| w.kind == work.kind && w.model == work.model;
        let settings = |w: &Work| model(w) && w.settings == work.settings;
        let latest = |like: &dyn Fn(&Work) -> bool, value: &dyn Fn(&Run) -> f64| -> Vec<f64> {
            self.runs.iter().rev().filter(|r| r.seconds > 0.0 && r.work.guess > 0.0 && like(&r.work)).take(KEEP).map(value).collect()
        };
        let same = latest(&|w| settings(w) && w.size == work.size, &|r| r.seconds);
        if !same.is_empty() {
            return Estimate { seconds: usual(&same), basis: Basis::Same(same.len()) };
        }
        let scaled = |r: &Run| r.seconds / r.work.guess * work.guess;
        let other_sizes = latest(&settings, &scaled);
        if !other_sizes.is_empty() {
            return Estimate { seconds: usual(&other_sizes), basis: Basis::Settings(other_sizes.len()) };
        }
        let other_settings = latest(&model, &scaled);
        if !other_settings.is_empty() {
            return Estimate { seconds: usual(&other_settings), basis: Basis::Model(other_settings.len()) };
        }
        Estimate { seconds: work.guess, basis: Basis::Formula }
    }
}

/// The usual one of `times` (newest first): the middle one, newer ones counting more. Not the mean: one run beside a
/// game, or the first one that loads 14 GB from disk, would drag that along for a long time.
fn usual(times: &[f64]) -> f64 {
    let mut v: Vec<(f64, f64)> = times.iter().enumerate().map(|(i, t)| (*t, 0.5f64.powf(i as f64 / HALF_LIFE))).collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = v.iter().map(|x| x.1).sum::<f64>() / 2.0;
    let mut sum = 0.0;
    for (i, (t, w)) in v.iter().enumerate() {
        sum += w;
        // Between two that share the middle (as with two runs of about equal weight), halfway.
        if (sum - half).abs() < 0.05 * half
            && let Some(next) = v.get(i + 1)
        {
            return (t + next.0) / 2.0;
        }
        if sum >= half {
            return *t;
        }
    }
    0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn work(steps: u32, size: &str, guess: f64) -> Work {
        Work::new("picture", "qwen.safetensors", guess).with("steps", steps).size(size)
    }

    fn history(runs: &[(Work, f64)]) -> (tempfile::TempDir, History) {
        let dir = tempfile::tempdir().unwrap();
        let mut h = History::load(&History::path_beside(&dir.path().join("settings.json")));
        for (w, s) in runs {
            h.add(w.clone(), *s).unwrap();
        }
        (dir, h)
    }

    #[test]
    fn the_closest_runs_decide() {
        let (_d, h) = history(&[(work(8, "1024×1024", 30.0), 20.0), (work(20, "1024×1024", 110.0), 220.0)]);
        let est = |w: &Work| h.estimate(w);
        assert_eq!(est(&work(8, "1024×1024", 30.0)), Estimate { seconds: 20.0, basis: Basis::Same(1) });
        // Same settings, twice the work: scaled from that run, not from the other steps.
        assert_eq!(est(&work(20, "2048×1024", 220.0)), Estimate { seconds: 440.0, basis: Basis::Settings(1) });
        // Other steps: both runs of the model, scaled (0.67× and 2× the formula).
        let e = est(&work(12, "1024×1024", 60.0));
        assert_eq!(e.basis, Basis::Model(2));
        assert!(e.seconds > 40.0 && e.seconds <= 120.0);
        // Another model: the formula.
        let other = Work { model: "flux".into(), ..work(8, "1024×1024", 30.0) };
        assert_eq!(est(&other), Estimate { seconds: 30.0, basis: Basis::Formula });
    }

    #[test]
    fn one_odd_run_does_not_count_and_a_faster_engine_shows_soon() {
        let w = work(8, "1024×1024", 30.0);
        let mut runs = vec![(w.clone(), 100.0); 20];
        runs.push((w.clone(), 900.0));
        let (_d, mut h) = history(&runs);
        assert_eq!(h.estimate(&w).seconds, 100.0);
        assert_eq!(h.estimate(&w).basis, Basis::Same(21));
        for _ in 0..6 {
            h.add(w.clone(), 40.0).unwrap();
        }
        assert_eq!(h.estimate(&w).seconds, 40.0);
        // Two runs: about their mean.
        let (_d, h) = history(&[(w.clone(), 100.0), (w.clone(), 110.0)]);
        assert!((100.0..=110.0).contains(&h.estimate(&w).seconds));
    }

    #[test]
    fn the_file_is_shared_and_forgiving() {
        let w = work(8, "1024×1024", 30.0);
        let (dir, mut a) = history(&[(w.clone(), 10.0)]);
        let path = dir.path().join("timings.jsonl");
        let mut b = History::load(&path);
        b.add(w.clone(), 12.0).unwrap();
        std::fs::OpenOptions::new().append(true).open(&path).unwrap().write_all(b"half a li\n").unwrap();
        a.add(w.clone(), 14.0).unwrap();
        assert_eq!(a.runs().len(), 3, "the other artlab's run counts, the broken line doesn't");
        a.clear().unwrap();
        assert!(!path.exists() && a.runs().is_empty());
        a.clear().unwrap();
    }

    #[test]
    fn a_long_file_is_thinned() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("timings.jsonl");
        let mut h = History::load(&path);
        let run = |size: String, s: f64| Run { at: Local::now(), work: work(8, &size, 30.0), seconds: s };
        let rare = run("rare".into(), 5.0);
        let many = (0..THIN_ABOVE).map(|i| run("often".into(), i as f64 + 1.0));
        h.add_all(std::iter::once(rare).chain(many).collect()).unwrap();
        assert_eq!(h.runs().len(), KEEP + 1);
        assert_eq!(h.runs().last().unwrap().seconds, THIN_ABOVE as f64, "the latest stay, in order");
        assert_eq!(History::load(&path).runs().len(), KEEP + 1);
    }

    #[test]
    fn several_runs_add_up() {
        let a = Estimate { seconds: 10.0, basis: Basis::Same(4) };
        let b = Estimate { seconds: 5.0, basis: Basis::Formula };
        assert_eq!(a.times(3).plus(b), Estimate { seconds: 35.0, basis: Basis::Formula });
        assert_eq!(a.why(), "Time from the last 4 runs with these settings");
    }
}
