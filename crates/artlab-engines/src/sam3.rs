//! sam3-cli (docs/image-studio.md#extract): SAM 3 finds the things words name, or the one that is clicked, in a picture. One run
//! reads one picture and answers any number of questions; loading takes about a second, the picture 0.4 s, a question 0.2 s.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::catalog::{Resolved, SAM3};
use crate::process::{Control, Invocation, run};

/// Certainty from which something counts as found.
pub const THRESHOLD: f32 = 0.5;

/// A click, in the picture's pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Click {
    pub x: f32,
    pub y: f32,
    /// On the thing, or on something that doesn't belong to it.
    pub on: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Question {
    /// Every instance of what the words name.
    Words(String),
    /// One thing by clicks. A single click can mean a hat or its wearer: it gets up to three readings, the biggest first.
    Clicks(Vec<Click>),
    /// The one thing in a box: left, top, right, bottom.
    Box([f32; 4]),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Found {
    /// A mask of 288 × 288 cells over the whole picture; 128 and up is inside.
    pub mask: PathBuf,
    pub score: f32,
}

pub fn weights(r: &Resolved) -> PathBuf {
    SAM3.path(&r.models_dir).join(SAM3.files[0].name)
}

/// The command file: the picture, then a line per question. Masks go to `dir` as `q<n>-<k>.png`.
fn commands(picture: &Path, questions: &[Question], dir: &Path) -> Result<String> {
    let path = |p: &Path| -> Result<String> {
        let s = p.to_str().with_context(|| format!("{} isn't readable text", p.display()))?;
        ensure!(!s.contains(['\t', '\n']), "{s}: a tab or line break in a file's name isn't supported here");
        Ok(s.to_string())
    };
    let mut out = format!("image\t{}\n", path(picture)?);
    for (n, q) in questions.iter().enumerate() {
        let prefix = path(&dir.join(format!("q{n}")))?;
        match q {
            Question::Words(w) => {
                let w = w.split_whitespace().collect::<Vec<_>>().join(" ");
                ensure!(!w.is_empty(), "Say what to look for.");
                out += &format!("find\t{prefix}\t{w}\n");
            }
            Question::Clicks(c) => {
                ensure!(c.iter().any(|c| c.on), "Click on the thing first.");
                out += &format!("pick\t{prefix}");
                for c in c {
                    out += &format!("\t{}{:.1},{:.1}", if c.on { '+' } else { '-' }, c.x, c.y);
                }
                out.push('\n');
            }
            Question::Box([a, b, c, d]) => out += &format!("pick\t{prefix}\t={a:.1},{b:.1},{c:.1},{d:.1}\n"),
        }
    }
    Ok(out)
}

/// The answers, one list per question. The first two lines are about the model and the picture.
fn answers(text: &str, questions: usize) -> Result<Vec<Vec<Found>>> {
    let lines: Vec<Value> = text.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    if let Some(e) = lines.iter().take(2).find_map(|v| v["error"].as_str()) {
        bail!("SAM 3: {e}");
    }
    ensure!(lines.len() == questions + 2, "SAM 3 stopped after {} of {questions} questions", lines.len().saturating_sub(2));
    lines[2..]
        .iter()
        .map(|v| match (v["found"].as_array(), v["error"].as_str()) {
            (Some(f), _) => f
                .iter()
                .map(|m| {
                    let mask = m["mask"].as_str().context("a mask without a file")?.into();
                    Ok(Found { mask, score: m["score"].as_f64().unwrap_or(0.0) as f32 })
                })
                .collect(),
            (None, Some("nothing found there")) => Ok(vec![]),
            (None, e) => bail!("SAM 3: {}", e.unwrap_or("an answer it doesn't usually give")),
        })
        .collect()
}

pub fn command(r: &Resolved, commands: &Path, answers: &Path) -> Invocation {
    Invocation::new(&r.sam3)
        .arg("--model")
        .arg(weights(r))
        .arg("--commands")
        .arg(commands)
        .arg("--answers")
        .arg(answers)
        .args(["--threshold", &THRESHOLD.to_string()])
}

/// Ask `questions` about `picture` (upright PNG or JPEG). Masks and the command file lie in `dir`. `on` hears how many
/// questions are answered.
pub async fn ask(
    r: &Resolved,
    picture: &Path,
    questions: &[Question],
    dir: &Path,
    log: &Path,
    mut on: impl FnMut(usize),
    cancel: &CancellationToken,
) -> Result<Vec<Vec<Found>>> {
    std::fs::create_dir_all(dir)?;
    let (cmds, ans) = (dir.join("commands.txt"), dir.join("answers.txt"));
    std::fs::write(&cmds, commands(picture, questions, dir)?)?;
    std::fs::remove_file(&ans).ok();
    let mut begun = 0;
    let done = run(&command(r, &cmds, &ans), log, cancel, |line| {
        if line.starts_with("[sam3] find") || line.starts_with("[sam3] pick") {
            on(begun);
            begun += 1;
        }
        if line.contains("using CPU backend") {
            return Control::Abort("SAM 3 found no usable GPU (Vulkan). Check `vulkaninfo --summary`.".into());
        }
        Control::Continue
    })
    .await?;
    let text = std::fs::read_to_string(&ans).unwrap_or_default();
    if !done.success() && !text.contains("\"error\"") {
        bail!("SAM 3 failed: {}; see {}", done.last_line.unwrap_or_default(), log.display());
    }
    answers(&text, questions.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_commands() {
        let q = [
            Question::Words(" traffic \n light ".into()),
            Question::Clicks(vec![Click { x: 10.0, y: 20.5, on: true }, Click { x: 3.0, y: 4.0, on: false }]),
            Question::Box([1.0, 2.0, 30.0, 40.0]),
        ];
        assert_eq!(
            commands(Path::new("/p/a b.png"), &q, Path::new("/w")).unwrap(),
            "image\t/p/a b.png\nfind\t/w/q0\ttraffic light\npick\t/w/q1\t+10.0,20.5\t-3.0,4.0\npick\t/w/q2\t=1.0,2.0,30.0,40.0\n"
        );
        assert!(commands(Path::new("/p/a\tb.png"), &q, Path::new("/w")).is_err());
        assert!(commands(Path::new("/p"), &[Question::Words("  ".into())], Path::new("/w")).is_err());
        assert!(commands(Path::new("/p"), &[Question::Clicks(vec![Click { x: 0.0, y: 0.0, on: false }])], Path::new("/w")).is_err());
    }

    #[test]
    fn reads_answers() {
        let head = "{\"ready\": true, \"ms\": 600}\n{\"image\": [640, 480], \"ms\": 350}\n";
        let a = answers(
            &format!(
                "{head}{{\"found\": [{{\"mask\": \"/w/q0-1.png\", \"score\": 0.95}}], \"ms\": 1}}\n{{\"error\": \"nothing found there\"}}\n"
            ),
            2,
        )
        .unwrap();
        assert_eq!(a, vec![vec![Found { mask: "/w/q0-1.png".into(), score: 0.95 }], vec![]]);
        assert!(answers(head, 1).unwrap_err().to_string().contains("0 of 1"));
        assert!(answers("{\"error\": \"could not load the model\"}\n", 1).unwrap_err().to_string().contains("load the model"));
    }
}
