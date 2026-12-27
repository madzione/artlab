//! Downloading weights. Every function here is only called after the person pressed
//! a button that named what, from where, how big and under which licence (the Setup page).
//!
//! Downloads resume from `<file>.part`, are SHA-256 checked, and only then renamed into place,
//! so a half-written file is never mistaken for a good one.

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use futures_util::StreamExt;
use tokio::io::AsyncWriteExt;
use tokio_util::sync::CancellationToken;

use crate::Progress;
use crate::catalog::{WeightSet, human_bytes};
use crate::process::Cancelled;

const USER_AGENT: &str = concat!("artlab/", env!("CARGO_PKG_VERSION"));

pub type OnProgress<'a> = &'a mut (dyn FnMut(Progress) + Send);

fn client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(60))
        .build()?)
}

async fn sha256_file(path: &Path) -> Result<String> {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || artlab_core::hash::sha256_file(&path)).await?.map_err(Into::into)
}

/// Download `url` to `dest`, resuming a previous `.part`, and verify size and SHA-256.
/// `done_before`/`total` place this file inside a larger set for the progress fraction.
#[allow(clippy::too_many_arguments)]
pub async fn download(
    url: &str,
    dest: &Path,
    sha256: &str,
    size: u64,
    label: &str,
    (done_before, total): (u64, u64),
    on: OnProgress<'_>,
    cancel: &CancellationToken,
) -> Result<()> {
    if cancel.is_cancelled() {
        return Err(Cancelled.into());
    }
    if tokio::fs::metadata(dest).await.map(|m| m.len() == size).unwrap_or(false) {
        if sha256_file(dest).await.ok().as_deref() == Some(sha256) {
            return Ok(());
        }
        // Existing file has the right length but failed integrity check: remove and re-download.
        tokio::fs::remove_file(dest).await.ok();
    }
    if let Some(dir) = dest.parent() {
        tokio::fs::create_dir_all(dir).await?;
    }
    let part = PathBuf::from(format!("{}.part", dest.display()));
    let mut have = tokio::fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);
    if have > size {
        tokio::fs::remove_file(&part).await.ok();
        have = 0;
    }
    if have < size {
        let http = client()?;
        let resp = loop {
            let mut req = http.get(url);
            if have > 0 {
                req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
            }
            let resp = tokio::select! {
                _ = cancel.cancelled() => return Err(Cancelled.into()),
                r = req.send() => r.with_context(|| format!("requesting {url}"))?,
            };
            let status = resp.status();
            if have > 0 && status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
                tokio::fs::remove_file(&part).await.ok();
                have = 0;
                continue;
            }
            ensure!(status.is_success(), "{url}: HTTP {status}");
            if have > 0 && status != reqwest::StatusCode::PARTIAL_CONTENT {
                have = 0; // server ignored the range: start over
            }
            break resp;
        };
        let mut file = tokio::fs::OpenOptions::new().create(true).write(true).append(have > 0).truncate(have == 0).open(&part).await?;
        let mut stream = resp.bytes_stream();
        let mut got = have;
        let started = std::time::Instant::now();
        let mut last = std::time::Instant::now();
        loop {
            let chunk = tokio::select! {
                _ = cancel.cancelled() => { file.flush().await.ok(); return Err(Cancelled.into()); }
                c = stream.next() => c,
            };
            let Some(chunk) = chunk else { break };
            let chunk = chunk.with_context(|| format!("downloading {url}"))?;
            let next_got = got.saturating_add(chunk.len() as u64);
            if next_got > size {
                drop(file);
                tokio::fs::remove_file(&part).await.ok();
                bail!("{label}: download exceeded expected size ({size} bytes); aborted.");
            }
            file.write_all(&chunk).await?;
            got = next_got;
            if last.elapsed().as_millis() > 250 {
                last = std::time::Instant::now();
                let rate = (got - have) as f64 / started.elapsed().as_secs_f64().max(0.001);
                let all_done = done_before + got;
                on(Progress {
                    phase: format!("{label}: {} of {}", human_bytes(got), human_bytes(size)),
                    fraction: Some(all_done as f32 / total.max(1) as f32),
                    eta_secs: (rate > 0.0).then(|| ((total - all_done.min(total)) as f64 / rate) as f32),
                });
            }
        }
        file.flush().await?;
    }
    if cancel.is_cancelled() {
        return Err(Cancelled.into());
    }
    let got = tokio::fs::metadata(&part).await?.len();
    ensure!(got == size, "{label}: got {got} bytes, expected {size}");
    on(Progress::new(format!("{label}: checking"), Some((done_before + size) as f32 / total.max(1) as f32)));
    let actual = sha256_file(&part).await?;
    if actual != sha256 {
        tokio::fs::remove_file(&part).await.ok();
        bail!("{label} does not match the tested file (SHA-256 {actual}, expected {sha256}). It was deleted.");
    }
    tokio::fs::rename(&part, dest).await?;
    Ok(())
}

/// Run a blocking GGUF conversion with progress forwarding and cancellation support.
async fn run_convert<T: Send + 'static>(
    on: OnProgress<'_>,
    cancel: &CancellationToken,
    work: impl FnOnce(tokio::sync::mpsc::UnboundedSender<(usize, usize, String)>) -> Result<T> + Send + 'static,
) -> Result<()> {
    if cancel.is_cancelled() {
        return Err(Cancelled.into());
    }
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let mut job = tokio::task::spawn_blocking(move || work(tx));
    loop {
        tokio::select! {
            _ = cancel.cancelled() => return Err(Cancelled.into()),
            msg = rx.recv() => match msg {
                Some((i, n, name)) => {
                    on(Progress::new(format!("Converting {name} ({}/{n})", i + 1), Some(i as f32 / n.max(1) as f32)));
                }
                None => break,
            }
        }
    }
    tokio::select! {
        _ = cancel.cancelled() => Err(Cancelled.into()),
        res = &mut job => res?.map(|_| ()),
    }
}

/// Download `set` into `models_dir`, leaving out the files in `own` (the person's own in their place, docs/setup-and-models.md#model-sets).
pub async fn install_weights(
    set: &WeightSet,
    models_dir: &Path,
    own: &[String],
    on: OnProgress<'_>,
    cancel: &CancellationToken,
) -> Result<()> {
    if set.id == crate::catalog::D3V3.id {
        return install_d3v3(models_dir, on, cancel).await;
    }
    let total = set.total_bytes();
    let mut done = 0;
    let converted = set.converted(models_dir);
    for f in set.files {
        if converted.iter().any(|c| c == f.name) || own.iter().any(|o| o == f.name) {
            // artlab runs the converted file (the original may have been deleted to free space), or the person's own
            done += f.size;
            continue;
        }
        download(f.url, &set.file(models_dir, f.name), f.sha256, f.size, f.name, (done, total), on, cancel).await?;
        done += f.size;
    }
    if cancel.is_cancelled() {
        return Err(Cancelled.into());
    }
    if set.id == crate::catalog::BEN3.id {
        // trellis-cli reads GGUF: the state dict (read by torch_pt, never executed), BatchNorms folded (seconds).
        on(Progress::new("Converting ben3.gguf", None));
        let dir = models_dir.to_path_buf();
        run_convert(on, cancel, move |_| crate::ben3::convert_all(&dir, |_, _, _| ())).await?;
    }
    if set.id == crate::catalog::HI3D.id {
        // The hi3d engine reads GGUF: convert what isn't converted yet (minutes; the files are read one tensor at a time).
        let dir = models_dir.to_path_buf();
        run_convert(on, cancel, move |tx| {
            crate::hi3d::convert_all(&dir, |i, n, name| {
                tx.send((i, n, name.to_string())).ok();
            })
        })
        .await?;
    }
    if set.id == crate::catalog::LATO2.id {
        // The lato2 engine reads GGUF: the six checkpoints into one file (read by torch_pt, never executed) and DINOv2.
        let dir = models_dir.to_path_buf();
        run_convert(on, cancel, move |tx| {
            crate::lato2::convert_all(&dir, |i, n, name| {
                tx.send((i, n, name.to_string())).ok();
            })
        })
        .await?;
    }
    if set.id == crate::catalog::UNIMATE.id || set.id == crate::catalog::UNIMATE_MIXAMO.id {
        // The unimate engine reads GGUF: the EMA weights of the checkpoint (read by torch_pt, never executed) and the T5
        // encoder (seconds to a minute).
        let (dir, set) = (models_dir.to_path_buf(), *set);
        run_convert(on, cancel, move |tx| {
            crate::unimate::convert_all(&dir, &set, |i, n, name| {
                tx.send((i, n, name.to_string())).ok();
            })
        })
        .await?;
    }
    if set.id == crate::catalog::VECSHAPE.id {
        // vecshape-cli reads GGUF: DiT and decoder (their 17.4 GB fp32 files are deleted after), DINOv2-large (minutes).
        let dir = models_dir.to_path_buf();
        run_convert(on, cancel, move |tx| {
            crate::d3v3::convert_vecshape_all(&dir, |i, n, name| {
                tx.send((i, n, name.to_string())).ok();
            })
        })
        .await?;
    }
    if set.id == crate::catalog::ULTRATEX.id {
        // sd.cpp's files: the VAE with UltraTex's decoder, and the LoRAs under sd.cpp's names (seconds).
        on(Progress::new("Preparing the UltraTex VAE and LoRAs", None));
        let dir = models_dir.to_path_buf();
        run_convert(on, cancel, move |_| crate::ultratex::prepare(&dir)).await?;
    }
    on(Progress::new("Done", Some(1.0)));
    Ok(())
}

/// Direct3D-V3 (docs/model-and-refine.md#vecshape--direct3d-v3): the person's DINOv3 download checked first (nothing is fetched without
/// it), then only the stages not converted yet, each converted to GGUF and its fp32 file deleted.
async fn install_d3v3(models_dir: &Path, on: OnProgress<'_>, cancel: &CancellationToken) -> Result<()> {
    on(Progress::new("Checking your DINOv3 ViT-H+ download", None));
    let dir = models_dir.to_path_buf();
    tokio::task::spawn_blocking(move || crate::d3v3::check_by_hand(&dir)).await??;
    let files = crate::d3v3::to_download(models_dir);
    let total: u64 = files.iter().map(|f| f.size).sum();
    let mut done = 0;
    let set = &crate::catalog::D3V3;
    for f in files {
        download(f.url, &set.file(models_dir, f.name), f.sha256, f.size, f.name, (done, total), on, cancel).await?;
        done += f.size;
    }
    let dir = models_dir.to_path_buf();
    run_convert(on, cancel, move |tx| {
        crate::d3v3::convert_all(&dir, |i, n, name| {
            tx.send((i, n, name.to_string())).ok();
        })
    })
    .await?;
    on(Progress::new("Done", Some(1.0)));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn existing_file_of_right_size_and_hash_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("w.bin");
        std::fs::write(&f, b"abc").unwrap();
        let sha = artlab_core::hash::sha256_file(&f).unwrap();
        let mut seen = 0;
        let mut on = |_p: Progress| seen += 1;
        // URL is never contacted: the file is already complete and verified.
        download("http://127.0.0.1:9/never", &f, &sha, 3, "w", (0, 3), &mut on, &CancellationToken::new()).await.unwrap();
        assert_eq!(seen, 0);
    }

    #[tokio::test]
    async fn existing_file_with_wrong_hash_is_removed_and_redownloaded() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("w.bin");
        std::fs::write(&f, b"abc").unwrap();
        let mut on = |_p: Progress| {};
        let err = download("http://127.0.0.1:9/never", &f, "0000", 3, "w", (0, 3), &mut on, &CancellationToken::new()).await;
        assert!(err.is_err());
        assert!(!f.exists(), "corrupt existing file should be removed");
    }

    #[tokio::test]
    async fn download_respects_cancellation() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("w.bin");
        let cancel = CancellationToken::new();
        cancel.cancel();
        let mut on = |_p: Progress| {};
        let err = download("http://127.0.0.1:9/never", &f, "0000", 3, "w", (0, 3), &mut on, &cancel).await.unwrap_err();
        assert!(err.downcast_ref::<Cancelled>().is_some());
    }
}
