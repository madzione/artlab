//! llama.cpp's `llama-server` for the prompt helper (docs/prompt-helper.md): Gemma 4 12B Heretic writes the
//! Image studio's descriptions and edits, describes pictures and clips, and writes the Music studio's words and lyrics. One
//! child process per request (the model loads in seconds from the page cache), driven through its
//! OpenAI-style `/v1/chat/completions`, streamed so the thinking shows as progress.
//!
//! The command line, the request body and the answers are built and read by pure functions (unit-tested
//! without a GPU); [`chat`] is the thin process + HTTP part.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use crate::Progress;
use crate::catalog::HelperModel;
use crate::process::{Cancelled, Invocation};

/// The context the server is started with: Qwen's instructions are 2.5–5 k tokens, a picture ~1 k, and the
/// answers up to ~2 k.
pub const CONTEXT: u32 = 16_384;

/// The `llama-server` invocation: every layer on the GPU, Jinja chat templates (the GGUF's own), thinking
/// returned apart from the answer.
pub fn server_command(llama_server: &Path, m: &HelperModel, port: u16) -> Invocation {
    let mut inv = Invocation::new(llama_server)
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("-m")
        .arg(&m.model)
        .args(["-ngl", "999", "-c", &CONTEXT.to_string(), "--jinja", "--reasoning-format", "deepseek", "--no-webui", "-np", "1"]);
    if let Some(mm) = &m.mmproj {
        inv = inv.arg("--mmproj").arg(mm);
    }
    inv
}

/// One question to the model.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Ask {
    pub system: String,
    /// The words; pictures go before them, in order (Qwen's edit instruction calls them "<image1>", "<image2>" …).
    pub text: String,
    /// PNG or JPEG files.
    pub pictures: Vec<PathBuf>,
    /// WAV files, after the pictures. Gemma 4 hears speech in them, not music (docs/prompt-helper.md#describe-a-video); the ACE-Step
    /// Captioner hears music (docs/prompt-helper.md#describe-a-song).
    pub sounds: Vec<PathBuf>,
    /// Let the model think first.
    pub thinking: bool,
    pub max_tokens: u32,
    /// Gemma 4's own sampling (its generation_config): temperature 1.0, top-p 0.95, top-k 64.
    pub temperature: f32,
    /// 0: llama.cpp's default (40).
    pub top_k: u32,
    /// None: a random one.
    pub seed: Option<u32>,
}

fn data_url(p: &Path) -> Result<String> {
    let bytes = std::fs::read(p).with_context(|| format!("reading {}", p.display()))?;
    let mime = if bytes.starts_with(&[0xFF, 0xD8]) { "image/jpeg" } else { "image/png" };
    Ok(format!("data:{mime};base64,{}", B64.encode(bytes)))
}

/// The `POST /v1/chat/completions` body. Reads the pictures and sounds it names.
pub fn request_body(a: &Ask) -> Result<Value> {
    let mut content: Vec<Value> =
        a.pictures.iter().map(|p| Ok(json!({ "type": "image_url", "image_url": { "url": data_url(p)? } }))).collect::<Result<_>>()?;
    for p in &a.sounds {
        let bytes = std::fs::read(p).with_context(|| format!("reading {}", p.display()))?;
        content.push(json!({ "type": "input_audio", "input_audio": { "data": B64.encode(bytes), "format": "wav" } }));
    }
    content.push(json!({ "type": "text", "text": a.text }));
    let mut messages = Vec::new();
    if !a.system.trim().is_empty() {
        messages.push(json!({ "role": "system", "content": a.system }));
    }
    messages.push(json!({ "role": "user", "content": content }));
    let mut body = json!({
        "messages": messages,
        "stream": true,
        "max_tokens": a.max_tokens,
        "temperature": a.temperature,
        "top_p": 0.95,
        "top_k": if a.top_k == 0 { 40 } else { a.top_k },
        "chat_template_kwargs": { "enable_thinking": a.thinking },
    });
    if let Some(seed) = a.seed {
        body["seed"] = seed.into();
    }
    Ok(body)
}

/// Drain all complete `\n`-terminated SSE lines from a raw byte buffer, decoding UTF-8 only on full lines
/// so multi-byte characters split across TCP chunks never turn into replacement characters.
fn drain_sse_lines(pending: &mut Vec<u8>) -> Vec<String> {
    let mut lines = Vec::new();
    while let Some(i) = pending.iter().position(|&b| b == b'\n') {
        let line_bytes: Vec<u8> = pending.drain(..=i).collect();
        lines.push(String::from_utf8_lossy(&line_bytes).into_owned());
    }
    lines
}

/// One streamed chunk: (thinking, answer) text it adds.
pub fn parse_chunk(line: &str) -> Option<(String, String)> {
    let data = line.strip_prefix("data:")?.trim();
    if data == "[DONE]" {
        return None;
    }
    let v: Value = serde_json::from_str(data).ok()?;
    let d = &v["choices"][0]["delta"];
    let s = |k: &str| d[k].as_str().unwrap_or("").to_string();
    Some((s("reasoning_content"), s("content")))
}

/// What the helper answers under Qwen's rewriter instructions: the new words, and the shape it suggests ("16:9"; I2I may
/// say instead which picture's shape to follow, "<image1>").
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Rewrite {
    pub prompt: String,
    pub ratio: Option<String>,
    pub follow: Option<usize>,
}

/// Read a rewriter's answer: one JSON object, maybe after leftover thinking or inside a code fence.
pub fn parse_rewrite(answer: &str) -> Result<Rewrite> {
    let answer = answer.rsplit("</think>").next().unwrap_or(answer);
    let (Some(a), Some(b)) = (answer.find('{'), answer.rfind('}')) else {
        bail!("the helper gave no JSON: {}", answer.trim().chars().take(200).collect::<String>())
    };
    let raw = &answer[a..=b];
    // A model not trained on the format may break the line inside the string: JSON forbids raw newlines there.
    let v: Value = serde_json::from_str(raw)
        .or_else(|_| serde_json::from_str(&raw.replace(['\n', '\r'], " ")))
        .with_context(|| format!("reading the helper's answer {raw}"))?;
    let prompt = v["rewritten_prompt"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        // At temperature 1.0 a quantized helper occasionally typos the key (e.g. "rewired_prompt").
        .or_else(|| {
            v.as_object()?.iter().find_map(|(k, val)| {
                let k = k.to_ascii_lowercase();
                (k.contains("prompt") && !k.contains("negative") && !k.contains("original") && !k.contains("input"))
                    .then(|| val.as_str().map(str::trim).filter(|s| !s.is_empty()))
                    .flatten()
            })
        })
        .unwrap_or("")
        .to_string();
    if prompt.is_empty() {
        bail!("the helper gave no rewritten_prompt");
    }
    let ratio = v["wh_ratio"].as_str().map(str::trim).filter(|r| r.contains(':')).map(String::from);
    let follow = v["ratio_follow"].as_str().and_then(|f| f.trim().strip_prefix("<image")?.strip_suffix('>')?.parse().ok());
    Ok(Rewrite { prompt, ratio, follow })
}

async fn copy_to_log(mut src: impl tokio::io::AsyncRead + Unpin, log: PathBuf) {
    let mut f = tokio::fs::OpenOptions::new().create(true).append(true).open(&log).await.ok();
    let mut buf = vec![0u8; 16 * 1024];
    while let Ok(n) = src.read(&mut buf).await {
        if n == 0 {
            break;
        }
        // Keep draining stdout/stderr even if log writes fail so llama-server never dies from SIGPIPE.
        if let Some(file) = f.as_mut()
            && file.write_all(&buf[..n]).await.is_err()
        {
            f = None;
        }
    }
}

/// What came back: the answer, the thinking before it, and how long it all took.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Answer {
    pub text: String,
    pub thinking: String,
    pub seconds: f32,
}

/// Start `llama-server` with `model`, ask `ask`, stop the server. Progress: loading, then thinking and
/// writing with a word count. Its output is appended to `log`.
pub async fn chat(
    llama_server: &Path,
    model: &HelperModel,
    ask: &Ask,
    log: &Path,
    on: &mut (dyn FnMut(Progress) + Send),
    cancel: &CancellationToken,
) -> Result<Answer> {
    let started = std::time::Instant::now();
    let s = Session::start(llama_server, model, log, on, cancel).await?;
    let out = s.ask(ask, on, cancel).await;
    s.stop().await;
    let mut out = out?;
    out.seconds = started.elapsed().as_secs_f32();
    Ok(out)
}

/// A running `llama-server`, for several questions to one loaded model. It stops when dropped.
pub struct Session {
    child: tokio::process::Child,
    http: reqwest::Client,
    base: String,
    log: PathBuf,
}

impl Session {
    /// Start `llama-server` with `model` and wait until it is loaded.
    pub async fn start(
        llama_server: &Path,
        model: &HelperModel,
        log: &Path,
        on: &mut (dyn FnMut(Progress) + Send),
        cancel: &CancellationToken,
    ) -> Result<Self> {
        if !llama_server.is_file() {
            bail!("llama.cpp is missing ({} not found). {}", llama_server.display(), crate::catalog::ENGINES_GONE);
        }
        if let Some(dir) = log.parent() {
            tokio::fs::create_dir_all(dir).await.ok();
        }
        let port = crate::sd_server::free_port()?;
        let inv = server_command(llama_server, model, port);
        tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log)
            .await?
            .write_all(format!("$ {}\n", inv.display()).as_bytes())
            .await?;
        let mut cmd = Command::new(&inv.program);
        cmd.args(&inv.args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
        // The libraries sit beside the binary in llama.cpp's release.
        if let Some(dir) = llama_server.parent() {
            cmd.env("LD_LIBRARY_PATH", dir);
        }
        #[cfg(target_os = "linux")]
        // SAFETY: prctl is async-signal-safe and touches nothing of the parent's.
        unsafe {
            cmd.pre_exec(|| {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let mut child = cmd.spawn().with_context(|| format!("starting {}", inv.program.display()))?;
        tokio::spawn(copy_to_log(child.stdout.take().unwrap(), log.to_path_buf()));
        tokio::spawn(copy_to_log(child.stderr.take().unwrap(), log.to_path_buf()));
        let http = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(10))
            .read_timeout(Duration::from_secs(300))
            .build()?;
        let base = format!("http://127.0.0.1:{port}");
        on(Progress::new("Loading the model", Some(0.0)));
        // Ready when /health answers 200 (503 while loading).
        let mut ready = false;
        for _ in 0..1200 {
            if cancel.is_cancelled() {
                child.kill().await.ok();
                return Err(Cancelled.into());
            }
            if let Some(code) = child.try_wait()? {
                bail!("llama-server stopped while loading (exit {:?}); see {}", code.code(), log.display());
            }
            if http.get(format!("{base}/health")).send().await.is_ok_and(|r| r.status().is_success()) {
                ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        if !ready {
            child.kill().await.ok();
            bail!("llama-server didn't load the model within two minutes; see {}", log.display());
        }
        Ok(Self { child, http, base, log: log.to_path_buf() })
    }

    pub async fn stop(mut self) {
        self.child.kill().await.ok();
    }

    /// Ask one question; the ones before it aren't remembered. The server goes on when it refuses one.
    pub async fn ask(&self, ask: &Ask, on: &mut (dyn FnMut(Progress) + Send), cancel: &CancellationToken) -> Result<Answer> {
        let started = std::time::Instant::now();
        let Self { http, base, log, .. } = self;
        let body = request_body(ask)?;
        let req =
            http.post(format!("{base}/v1/chat/completions")).header("Content-Type", "application/json").body(serde_json::to_vec(&body)?);
        let resp = tokio::select! {
            _ = cancel.cancelled() => return Err(Cancelled.into()),
            r = req.send() => r?,
        };
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("llama-server refused the question ({status}): {}", text.chars().take(400).collect::<String>());
        }
        let mut out = Answer::default();
        let mut stream = resp.bytes_stream();
        // Buffer raw bytes until '\n' so multi-byte UTF-8 sequences split across TCP chunks decode cleanly.
        let mut pending: Vec<u8> = Vec::new();
        let mut last = std::time::Instant::now();
        loop {
            let chunk = tokio::select! {
                c = stream.next() => c,
                _ = cancel.cancelled() => {
                    return Err(Cancelled.into());
                }
            };
            let Some(chunk) = chunk else { break };
            pending.extend_from_slice(&chunk?);
            for line in drain_sse_lines(&mut pending) {
                if let Some((think, say)) = parse_chunk(line.trim()) {
                    out.thinking.push_str(&think);
                    out.text.push_str(&say);
                }
            }
            if last.elapsed() > Duration::from_millis(250) {
                last = std::time::Instant::now();
                let words = |s: &str| s.split_whitespace().count();
                let p = if out.text.is_empty() {
                    format!("Thinking · {} words", words(&out.thinking))
                } else {
                    format!("Writing · {} words", words(&out.text))
                };
                // Answers run to a few hundred words, after thinking if asked for: no fraction.
                on(Progress::new(p, None));
            }
        }
        if !pending.is_empty() {
            let line = String::from_utf8_lossy(&pending);
            if let Some((think, say)) = parse_chunk(line.trim()) {
                out.thinking.push_str(&think);
                out.text.push_str(&say);
            }
        }
        out.seconds = started.elapsed().as_secs_f32();
        tokio::fs::OpenOptions::new()
            .append(true)
            .open(log)
            .await?
            .write_all(format!("\n--- thinking ({} chars)\n{}\n--- answer\n{}\n", out.thinking.len(), out.thinking, out.text).as_bytes())
            .await
            .ok();
        if out.text.trim().is_empty() {
            bail!("The model gave no answer (it may have run out of room while thinking); see {}", log.display());
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_puts_everything_on_the_gpu() {
        let m = HelperModel { model: "/m/pe.gguf".into(), mmproj: Some("/m/mm.gguf".into()), system: None };
        let s = server_command(Path::new("/e/llama-server"), &m, 4321).display();
        for want in
            ["--port 4321", "-m /m/pe.gguf", "--mmproj /m/mm.gguf", "-ngl 999", "--jinja", "--reasoning-format deepseek", "127.0.0.1"]
        {
            assert!(s.contains(want), "{want} missing in {s}");
        }
    }

    #[test]
    fn body_puts_pictures_before_the_words() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.png");
        std::fs::write(&p, b"\x89PNG").unwrap();
        let a = Ask {
            system: "sys".into(),
            text: "make it night".into(),
            pictures: vec![p],
            thinking: true,
            max_tokens: 100,
            temperature: 1.0,
            top_k: 64,
            ..Default::default()
        };
        let v = request_body(&a).unwrap();
        assert_eq!(v["messages"][0]["role"], "system");
        let c = &v["messages"][1]["content"];
        assert!(c[0]["image_url"]["url"].as_str().unwrap().starts_with("data:image/png;base64,"));
        assert_eq!(c[1]["text"], "make it night");
        assert_eq!(v["chat_template_kwargs"]["enable_thinking"], true);
        let none = request_body(&Ask { text: "x".into(), ..Default::default() }).unwrap();
        assert_eq!(none["messages"].as_array().unwrap().len(), 1, "no empty system message");
    }

    #[test]
    fn body_carries_sound_after_the_pictures() {
        let dir = tempfile::tempdir().unwrap();
        let (a, s) = (dir.path().join("a.png"), dir.path().join("s.wav"));
        std::fs::write(&a, b"\x89PNG").unwrap();
        std::fs::write(&s, b"RIFF").unwrap();
        let ask = Ask { text: "what is it".into(), pictures: vec![a], sounds: vec![s], seed: Some(2), ..Default::default() };
        let v = request_body(&ask).unwrap();
        let kinds: Vec<_> = v["messages"][0]["content"].as_array().unwrap().iter().map(|c| c["type"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["image_url", "input_audio", "text"]);
        assert_eq!(v["messages"][0]["content"][1]["input_audio"], json!({ "data": "UklGRg==", "format": "wav" }));
        assert_eq!(v["seed"], 2);
        assert!(request_body(&Ask { text: "x".into(), ..Default::default() }).unwrap().get("seed").is_none());
    }

    #[test]
    fn reads_streamed_chunks() {
        let l = r#"data: {"choices":[{"delta":{"reasoning_content":"hmm"}}]}"#;
        assert_eq!(parse_chunk(l), Some(("hmm".into(), "".into())));
        let l = r#"data: {"choices":[{"delta":{"content":"{\"a\""}}]}"#;
        assert_eq!(parse_chunk(l), Some(("".into(), "{\"a\"".into())));
        assert_eq!(parse_chunk("data: [DONE]"), None);
        assert_eq!(parse_chunk(""), None);
    }

    #[test]
    fn reads_rewrites() {
        let r = parse_rewrite(r#"{"rewritten_prompt": "A red fox.", "wh_ratio": "16:9"}"#).unwrap();
        assert_eq!((r.prompt.as_str(), r.ratio.as_deref(), r.follow), ("A red fox.", Some("16:9"), None));
        let r = parse_rewrite(
            "x</think>\n```json\n{\"rewritten_prompt\": \"Night sky.\", \"wh_ratio\": \"\", \"ratio_follow\": \"<image2>\"}\n```",
        )
        .unwrap();
        assert_eq!((r.ratio, r.follow), (None, Some(2)));
        let r = parse_rewrite("{\"rewritten_prompt\": \"Two lines\nof words.\", \"wh_ratio\": \"1:1\"}").unwrap();
        assert_eq!(r.prompt, "Two lines of words.");
        let r = parse_rewrite(r#"{"rewired_prompt": "Cyberpunk sewer.", "wh_ratio": "16:9"}"#).unwrap();
        assert_eq!((r.prompt.as_str(), r.ratio.as_deref()), ("Cyberpunk sewer.", Some("16:9")));
        assert!(parse_rewrite("no json here").is_err());
        assert!(parse_rewrite(r#"{"wh_ratio": "1:1"}"#).is_err());
        assert!(parse_rewrite(r#"{"negative_prompt": "blurry", "wh_ratio": "1:1"}"#).is_err());
    }

    #[test]
    fn sse_utf8_split_across_chunks() {
        let full = "data: {\"choices\":[{\"delta\":{\"content\":\"Größe — 🦊\"}}]}\n".as_bytes();
        // Split right in the middle of the 2-byte 'ö' and 4-byte '🦊'.
        let mut pending = Vec::new();
        let mut collected = String::new();
        for piece in full.chunks(3) {
            pending.extend_from_slice(piece);
            for line in drain_sse_lines(&mut pending) {
                if let Some((_, say)) = parse_chunk(line.trim()) {
                    collected.push_str(&say);
                }
            }
        }
        assert!(pending.is_empty());
        assert_eq!(collected, "Größe — 🦊");
        assert!(!collected.contains('\u{FFFD}'));
    }
}
