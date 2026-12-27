//! Generates `THIRD_PARTY_LICENSES.txt` for the `artlab` executable: embedded fonts, vendored C++ (`xatlas`),
//! and every Rust crate statically linked into the binary (docs/engines-and-packaging.md).
//!
//!     third_party_licenses --out FILE [--platform TRIPLE]
//!
//! Runs offline from `Cargo.lock` and the Cargo registry that built `artlab` (`cargo metadata --locked`).
//! For the separate C++ engine programs, see `engines/SOURCES.md` and each engine's `licences/` folder.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

const DEFAULT_PLATFORM: &str = "x86_64-unknown-linux-gnu";

#[derive(Deserialize)]
struct Metadata {
    workspace_root: PathBuf,
    workspace_members: Vec<String>,
    packages: Vec<Package>,
    resolve: Resolve,
}

#[derive(Deserialize)]
struct Package {
    id: String,
    name: String,
    version: String,
    license: Option<String>,
    license_file: Option<String>,
    repository: Option<String>,
    manifest_path: PathBuf,
}

#[derive(Deserialize)]
struct Resolve {
    nodes: Vec<Node>,
}

#[derive(Deserialize)]
struct Node {
    id: String,
    deps: Vec<Dep>,
}

#[derive(Deserialize)]
struct Dep {
    pkg: String,
    dep_kinds: Vec<DepKind>,
}

#[derive(Deserialize)]
struct DepKind {
    kind: Option<String>,
}

fn main() -> Result<()> {
    let mut out_path: Option<PathBuf> = None;
    let mut platform = DEFAULT_PLATFORM.to_string();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let v = args.next().with_context(|| format!("{a} needs a value"))?;
        match a.as_str() {
            "--out" => out_path = Some(PathBuf::from(v)),
            "--platform" => platform = v,
            _ => bail!("unknown option {a}"),
        }
    }
    let out_path = out_path.context("--out FILE")?;

    let raw = Command::new("cargo")
        .args(["metadata", "--locked", "--format-version", "1", "--filter-platform", &platform])
        .output()
        .context("running cargo metadata")?;
    ensure!(raw.status.success(), "cargo metadata failed: {}", String::from_utf8_lossy(&raw.stderr).trim());
    let meta: Metadata = serde_json::from_slice(&raw.stdout).context("parsing cargo metadata")?;

    let workspace: BTreeSet<&str> = meta.workspace_members.iter().map(String::as_str).collect();
    let pkgs: BTreeMap<&str, &Package> = meta.packages.iter().map(|p| (p.id.as_str(), p)).collect();
    let nodes: BTreeMap<&str, &Node> = meta.resolve.nodes.iter().map(|n| (n.id.as_str(), n)).collect();

    let root_id = meta
        .workspace_members
        .iter()
        .find(|id| pkgs.get(id.as_str()).is_some_and(|p| p.name == "artlab"))
        .context("workspace member `artlab` not found")?;

    // Walk normal dependencies transitively from the `artlab` binary crate.
    let mut visited: BTreeSet<&str> = BTreeSet::new();
    let mut queue: VecDeque<&str> = VecDeque::from([root_id.as_str()]);
    while let Some(id) = queue.pop_front() {
        if !visited.insert(id) {
            continue;
        }
        let Some(node) = nodes.get(id) else { continue };
        for dep in &node.deps {
            if dep.dep_kinds.iter().any(|k| k.kind.is_none()) {
                queue.push_back(dep.pkg.as_str());
            }
        }
    }

    let mut crates: Vec<&Package> =
        visited.into_iter().filter(|id| !workspace.contains(id)).filter_map(|id| pkgs.get(id).copied()).collect();
    crates.sort_by(|a, b| (&a.name, &a.version).cmp(&(&b.name, &b.version)));
    ensure!(!crates.is_empty(), "no runtime crates resolved for `artlab`");

    let mut doc = String::with_capacity(256 * 1024);
    writeln!(
        doc,
        "Third-Party Licences and Notices for the `artlab` Executable ({platform})\n\
         ========================================================================\n\n\
         This file lists the copyright notices, licence texts, and source locations for\n\
         components statically linked or embedded into the `artlab` binary (embedded fonts,\n\
         vendored xatlas, and {} Rust crates).\n\n\
         The separate C++ engine programs shipped in `engines/` carry their own licences in\n\
         each engine's `licences/` folder and are indexed in `engines/SOURCES.md`.\n",
        crates.len()
    )?;

    // 1. Weak-copyleft source availability notice (e.g. MPL-2.0 crates).
    let copyleft: Vec<&Package> =
        crates.iter().copied().filter(|p| p.license.as_deref().is_some_and(|l| l.contains("MPL-") && !l.contains(" OR "))).collect();
    if !copyleft.is_empty() {
        writeln!(doc, "------------------------------------------------------------------------")?;
        writeln!(doc, "Source Code Availability (MPL-2.0 Components)")?;
        writeln!(doc, "------------------------------------------------------------------------\n")?;
        writeln!(doc, "The following components linked into `artlab` are licensed under the")?;
        writeln!(doc, "Mozilla Public License 2.0. Their unmodified source code is available at:\n")?;
        for p in &copyleft {
            writeln!(doc, "  - {} {} ({}): {}", p.name, p.version, p.license.as_deref().unwrap_or("unknown"), source_url(p))?;
        }
        writeln!(doc)?;
    }

    // 2. Embedded fonts and vendored C++ from artlab's repository.
    writeln!(doc, "------------------------------------------------------------------------")?;
    writeln!(doc, "Embedded Fonts & Vendored C++ in artlab")?;
    writeln!(doc, "------------------------------------------------------------------------\n")?;

    let fira_ofl = fs::read_to_string(meta.workspace_root.join("crates/artlab-app/assets/fonts/OFL.txt"))
        .context("reading Fira Sans OFL.txt")?
        .replace("\r\n", "\n");
    writeln!(doc, "### Fira Sans (embedded UI font, SIL OFL-1.1)\n\n{}\n", fira_ofl.trim())?;

    let xatlas_h = fs::read_to_string(meta.workspace_root.join("crates/artlab-xatlas/vendor/xatlas.h"))
        .context("reading vendored xatlas.h")?
        .replace("\r\n", "\n");
    let xatlas_notice = leading_c_comments(&xatlas_h);
    ensure!(!xatlas_notice.is_empty(), "no copyright header found in vendored xatlas.h");
    writeln!(
        doc,
        "### xatlas & thekla_atlas (vendored UV unwrapper, MIT)\n\
         Source: https://github.com/jpcy/xatlas\n\n{}\n",
        xatlas_notice.trim()
    )?;

    // 3. Index of all statically linked Rust crates.
    writeln!(doc, "------------------------------------------------------------------------")?;
    writeln!(doc, "Statically Linked Rust Crates ({} crates)", crates.len())?;
    writeln!(doc, "------------------------------------------------------------------------\n")?;
    for p in &crates {
        let lic = p.license.as_deref().or(p.license_file.as_deref()).unwrap_or("see licence text below");
        writeln!(doc, "  {} {} | {} | {}", p.name, p.version, lic, source_url(p))?;
    }
    writeln!(doc)?;

    // 4. Deduplicated verbatim licence/notice/copyright/font-licence texts from the crates.
    // Identical boilerplate texts are grouped; any distinct copyright notice or NOTICE/font licence stays verbatim.
    let mut texts: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for p in &crates {
        let dir = p.manifest_path.parent().context("manifest_path has no parent")?;
        let mut files = collect_crate_licences(dir, p.license_file.as_deref())?;
        files.sort();
        files.dedup();
        for rel in files {
            let full = dir.join(&rel);
            let Ok(content) = fs::read_to_string(&full) else { continue };
            let trimmed = content.trim().replace("\r\n", "\n");
            if trimmed.is_empty() {
                continue;
            }
            let label = format!("{} {} ({})", p.name, p.version, rel.display());
            texts.entry(trimmed).or_default().push(label);
        }
    }

    // Sort groups by their first crate label for stable, readable output.
    let mut groups: Vec<(Vec<String>, String)> = texts.into_iter().map(|(text, labels)| (labels, text)).collect();
    groups.sort_by(|a, b| a.0.cmp(&b.0));

    writeln!(doc, "------------------------------------------------------------------------")?;
    writeln!(doc, "Licence & Notice Texts ({} distinct texts)", groups.len())?;
    writeln!(doc, "------------------------------------------------------------------------\n")?;
    for (labels, text) in groups {
        writeln!(doc, "========================================================================")?;
        writeln!(doc, "Applies to:")?;
        for l in labels {
            writeln!(doc, "  - {l}")?;
        }
        writeln!(doc, "========================================================================\n")?;
        writeln!(doc, "{text}\n")?;
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, doc).with_context(|| format!("writing {}", out_path.display()))?;
    println!("wrote {} ({} crates)", out_path.display(), crates.len());
    Ok(())
}

fn source_url(p: &Package) -> String {
    match p.repository.as_deref() {
        Some(r) if !r.trim().is_empty() => r.trim().to_string(),
        _ => format!("https://crates.io/crates/{}/{}", p.name, p.version),
    }
}

/// Extracts leading `/* ... */` comment blocks from a C/C++ header (used for vendored `xatlas.h`).
fn leading_c_comments(src: &str) -> String {
    let mut rest = src.trim_start();
    let mut out = String::new();
    while let Some(after_open) = rest.strip_prefix("/*") {
        let Some((body, tail)) = after_open.split_once("*/") else { break };
        if !out.is_empty() {
            out.push_str("\n---\n");
        }
        out.push_str(body.trim());
        rest = tail.trim_start();
    }
    out
}

/// Collects licence, notice, copyright, and embedded font-licence files from a crate directory.
fn collect_crate_licences(root: &Path, explicit: Option<&str>) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    if let Some(rel) = explicit {
        let p = PathBuf::from(rel);
        if root.join(&p).is_file() {
            found.push(p);
        }
    }
    walk(root, root, 3, false, &mut found)?;
    Ok(found)
}

fn walk(root: &Path, dir: &Path, depth: usize, in_fonts: bool, found: &mut Vec<PathBuf>) -> Result<()> {
    let Ok(entries) = fs::read_dir(dir) else { return Ok(()) };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() {
            let lower = name.to_lowercase();
            if depth > 0 && !name.starts_with('.') && !matches!(lower.as_str(), "target" | "tests" | "benches" | "examples") {
                walk(root, &path, depth - 1, in_fonts || lower == "fonts", found)?;
            }
            continue;
        }
        if !path.is_file() {
            continue;
        }
        let upper = name.to_uppercase();
        let is_licence =
            ["LICENSE", "LICENCE", "COPYING", "COPYRIGHT", "NOTICE", "UNLICENSE", "THIRDPARTY", "THIRD_PARTY", "OFL", "UFL", "EULA"]
                .iter()
                .any(|prefix| upper.starts_with(prefix));
        // Font directories (e.g. epaint_default_fonts/fonts/) store per-font licences as *.txt alongside *.ttf.
        let is_font_licence = in_fonts && (upper.ends_with(".TXT") || upper.ends_with(".MD"));
        if (is_licence || is_font_licence)
            && !upper.ends_with(".RS")
            && !upper.ends_with(".TTF")
            && !upper.ends_with(".OTF")
            && let Ok(rel) = path.strip_prefix(root)
        {
            found.push(rel.to_path_buf());
        }
    }
    Ok(())
}
