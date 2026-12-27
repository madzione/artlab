//! Builds the engines that come with artlab, from the recipes in `catalog.rs` (docs/engines-and-packaging.md). `packaging/build.sh` runs it
//! in its Debian 12 container; nothing here is part of the product.
//!
//!     build_engines --into DIR --work DIR [--only id,id]
//!
//! `--work` keeps the checkouts and build folders, so a second run only rebuilds what changed. `--into` gets one folder
//! per engine with its programs, the libraries a desktop may lack, and the licences; an engine whose recipe hasn't
//! changed is left as it is (`recipe.sha256`), and folders of engines artlab no longer has are removed.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail, ensure};
use artlab_engines::catalog::{BuildSystem, SourceBuild, builds};
use sha2::Digest;

/// Added to every CMake recipe: static libraries inside the program, and CPU code for any CPU with AVX2, not this one.
const CMAKE: [&str; 5] = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DBUILD_SHARED_LIBS=OFF"];

/// Libraries that must be the user's own: the C library, and what their graphics driver loads too (a second, older
/// libstdc++ in the process would keep the driver from loading).
const SYSTEM: [&str; 9] =
    ["ld-linux", "libc.so", "libm.so", "libdl.so", "libpthread.so", "librt.so", "libstdc++.so", "libgcc_s.so", "libvulkan.so"];

const STAMP: &str = "recipe.sha256";

fn main() -> Result<()> {
    let (mut into, mut work, mut only) = (None, None, None::<Vec<String>>);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let v = args.next().with_context(|| format!("{a} needs a value"))?;
        match a.as_str() {
            "--into" => into = Some(PathBuf::from(v)),
            "--work" => work = Some(PathBuf::from(v)),
            "--only" => only = Some(v.split(',').map(String::from).collect()),
            _ => bail!("unknown option {a}"),
        }
    }
    let (into, work) = (into.context("--into DIR")?, work.context("--work DIR")?);
    fs::create_dir_all(&into)?;
    fs::create_dir_all(&work)?;
    for id in only.iter().flatten() {
        ensure!(builds().any(|e| e.id == id), "no engine {id}; there are {}", builds().map(|e| e.id).collect::<Vec<_>>().join(", "));
    }
    let mut failed = Vec::new();
    let all = builds().count();
    for (i, e) in builds().enumerate() {
        if only.as_ref().is_some_and(|o| !o.iter().any(|x| x == e.id)) {
            continue;
        }
        let dest = into.join(e.dir);
        let stamp = recipe_hash(e);
        if fs::read_to_string(dest.join(STAMP)).is_ok_and(|s| s == stamp) {
            // Refresh extra licences, referenced /usr/share/common-licenses/* texts, and Debian package versions
            // without forcing a rebuild of unchanged engines.
            if let Err(why) = finish_licences(e, &dest.join("licences")) {
                println!("[{}/{}] {}: FAILED refreshing licences: {why:#}", i + 1, all, e.id);
                failed.push(e.id);
            } else {
                println!("[{}/{}] {}: up to date", i + 1, all, e.id);
            }
            continue;
        }
        println!("[{}/{}] {}: building {}", i + 1, all, e.id, e.version);
        let started = std::time::Instant::now();
        let root = work.join(e.dir);
        fs::create_dir_all(&root)?;
        let log = root.join("build.log");
        fs::write(&log, "")?;
        match build(e, &root, &log).and_then(|b| install(e, &root.join("src"), &b, &dest)) {
            Ok(()) => {
                fs::write(dest.join(STAMP), stamp)?;
                println!("        done in {} s", started.elapsed().as_secs());
            }
            Err(why) => {
                println!("        FAILED: {why:#} (see {})", log.display());
                failed.push(e.id);
            }
        }
    }
    for d in fs::read_dir(&into)?.flatten().filter(|d| d.path().is_dir()) {
        // Only what this tool put there.
        if d.path().join(STAMP).is_file() && !builds().any(|e| d.file_name() == e.dir) {
            println!("removing {}, no engine of this artlab", d.path().display());
            fs::remove_dir_all(d.path())?;
        }
    }
    fs::write(into.join("SOURCES.md"), sources(&into)?)?;
    ensure!(failed.is_empty(), "not built: {}", failed.join(", "));
    Ok(())
}

/// Everything that decides what gets built.
fn recipe_hash(e: &SourceBuild) -> String {
    hex::encode(sha2::Sha256::digest(format!("{e:?}{CMAKE:?}").as_bytes()))
}

/// Run `cmd`, its output going to `log`.
fn run(cmd: &mut Command, log: &Path) -> Result<()> {
    let out = fs::OpenOptions::new().append(true).open(log)?;
    let what = format!("{cmd:?}");
    let status = cmd.stdin(Stdio::null()).stdout(out.try_clone()?).stderr(out).status().with_context(|| format!("running {what}"))?;
    ensure!(status.success(), "{} failed ({status})", what.chars().take(160).collect::<String>());
    Ok(())
}

fn text(cmd: &mut Command) -> Result<String> {
    let out = cmd.output().with_context(|| format!("running {cmd:?}"))?;
    ensure!(out.status.success(), "{cmd:?}: {}", String::from_utf8_lossy(&out.stderr).trim());
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Check out, patch and compile; returns the folder the recipe's `binaries` are relative to.
fn build(e: &SourceBuild, root: &Path, log: &Path) -> Result<PathBuf> {
    let src = root.join("src");
    let git = |dir: &Path| {
        let mut c = Command::new("git");
        c.arg("-C").arg(dir);
        c
    };
    if !src.join(".git").is_dir() {
        run(Command::new("git").args(["init", "-q"]).arg(&src), log)?;
        run(git(&src).args(["remote", "add", "origin", e.repo]), log)?;
    }
    if !git(&src).args(["cat-file", "-e", e.commit]).output()?.status.success() {
        run(git(&src).args(["fetch", "--depth", "1", "origin", e.commit]), log)?;
    }
    // Earlier patches undone, here and in the submodules, then this recipe's applied.
    run(git(&src).args(["checkout", "--force", e.commit]), log)?;
    run(git(&src).args(["submodule", "update", "--init", "--recursive", "--force", "--depth", "1"]), log)?;
    run(git(&src).args(["clean", "-fdq", "-e", "/build"]), log)?;
    run(git(&src).args(["submodule", "foreach", "--recursive", "git clean -fdq"]), log)?;
    for p in e.patches {
        let file = root.join(p.name);
        fs::write(&file, p.diff)?;
        run(git(&src.join(p.dir)).arg("apply").arg(&file), log).with_context(|| format!("applying {}", p.name))?;
    }
    for f in e.files {
        let path = src.join(f.path);
        fs::create_dir_all(path.parent().unwrap())?;
        if fs::read_to_string(&path).ok().as_deref() != Some(f.contents) {
            fs::write(&path, f.contents)?;
        }
    }
    let jobs = format!("-j{}", std::thread::available_parallelism().map_or(4, |n| n.get()));
    Ok(match e.system {
        BuildSystem::CMake { flags, targets } => {
            let out = src.join("build");
            run(Command::new("cmake").arg("-S").arg(src.join(e.cmake_dir)).arg("-B").arg(&out).args(CMAKE).args(flags), log)?;
            run(Command::new("cmake").arg("--build").arg(&out).arg(&jobs).arg("--target").args(targets), log)?;
            out
        }
        BuildSystem::Qmake => {
            run(Command::new("qmake").arg("CONFIG+=release").current_dir(&src), log)?;
            run(Command::new("make").arg(&jobs).current_dir(&src), log)?;
            src
        }
        BuildSystem::Configure { flags, targets } => {
            run(Command::new("./configure").args(flags).current_dir(&src), log)?;
            run(Command::new("make").arg(&jobs).args(targets).current_dir(&src), log)?;
            src
        }
        BuildSystem::Go { name, packages, flags } => {
            // Vendored, so the modules' licences lie in the checkout.
            run(Command::new("go").args(["mod", "vendor"]).current_dir(&src), log)?;
            for p in packages {
                let out = Path::new(p).file_name().map_or(name.into(), |n| n.to_string_lossy().into_owned());
                let mut go = Command::new("go");
                go.args(["build", "-mod=vendor", "-trimpath"]).args(flags).arg("-o").arg(src.join("build").join(out)).arg(p);
                run(go.env("CGO_ENABLED", "0").env("GOTOOLCHAIN", "local").current_dir(&src), log)?;
            }
            src.join("build")
        }
    })
}

/// Put the programs into `dest`, stripped, with the libraries they need beside them (`$ORIGIN`) and the licences.
fn install(e: &SourceBuild, src: &Path, built: &Path, dest: &Path) -> Result<()> {
    if dest.exists() {
        fs::remove_dir_all(dest)?;
    }
    fs::create_dir_all(dest)?;
    // What goes in: programs and run-time plugins first, then every library they load, all the way down.
    let mut files: Vec<(PathBuf, PathBuf)> = Vec::new();
    for b in e.binaries {
        let from = built.join(b);
        ensure!(from.is_file(), "the build finished but {b} is missing");
        files.push((from.clone(), dest.join(from.file_name().unwrap())));
    }
    for p in e.plugins {
        let (dir, prefix) = p.rsplit_once('/').unwrap_or(("", p));
        let before = files.len();
        for f in fs::read_dir(built.join(dir))?.flatten() {
            let name = f.file_name().to_string_lossy().into_owned();
            if name.starts_with(prefix) && name.ends_with(".so") {
                files.push((f.path(), dest.join(name)));
            }
        }
        ensure!(files.len() > before, "no library {p}*.so was built");
    }
    if matches!(e.system, BuildSystem::Qmake) {
        // Qt loads its window system by name, from `platforms/` beside the program.
        let plugins = text(Command::new("qmake").args(["-query", "QT_INSTALL_PLUGINS"]))?;
        fs::create_dir_all(dest.join("platforms"))?;
        files.push((Path::new(plugins.trim()).join("platforms/libqoffscreen.so"), dest.join("platforms/libqoffscreen.so")));
    }
    if matches!(e.system, BuildSystem::Go { .. }) {
        // Static, and built without symbols: nothing to look for, nothing to set.
        for (from, to) in &files {
            fs::copy(from, to).with_context(|| format!("copying {}", from.display()))?;
        }
        return licences(e, src, &BTreeSet::new(), &dest.join("licences"));
    }
    let mut seen: BTreeSet<String> = files.iter().map(|(f, _)| f.file_name().unwrap().to_string_lossy().into_owned()).collect();
    let mut system: BTreeSet<PathBuf> = BTreeSet::new();
    for (from, _) in files.clone() {
        for line in text(Command::new("ldd").arg(&from))?.lines() {
            let Some((name, path)) = line.trim().split_once(" => ") else { continue };
            ensure!(!path.contains("not found"), "{}: {name} not found", from.display());
            if SYSTEM.iter().any(|s| name.starts_with(s)) || !seen.insert(name.to_string()) {
                continue;
            }
            let path = PathBuf::from(path.split(" (").next().unwrap());
            if !path.starts_with(src) {
                system.insert(path.clone());
            }
            files.push((path, dest.join(name)));
        }
    }
    for (from, to) in &files {
        fs::copy(from, to).with_context(|| format!("copying {}", from.display()))?; // follows links
        text(Command::new("strip").arg("--strip-unneeded").arg(to))?;
        let origin = if to.parent() == Some(dest) { "$ORIGIN" } else { "$ORIGIN/.." };
        text(Command::new("patchelf").args(["--set-rpath", origin]).arg(to))?;
    }
    licences(e, src, &system, &dest.join("licences"))
}

/// The licence files of the engine's sources (two folders deep: ggml and the like bring their own) and of the
/// distribution's libraries beside it.
fn licences(e: &SourceBuild, src: &Path, libraries: &BTreeSet<PathBuf>, dest: &Path) -> Result<()> {
    fn collect(dir: &Path, prefix: &str, depth: usize, dest: &Path) -> Result<()> {
        for f in fs::read_dir(dir)?.flatten() {
            let name = f.file_name().to_string_lossy().into_owned();
            let upper = name.to_uppercase();
            if f.path().is_dir() {
                if depth > 0 && !name.starts_with('.') && name != "build" {
                    collect(&f.path(), &format!("{prefix}{name}-"), depth - 1, dest)?;
                }
            } else if ["LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT", "THIRD_PARTY"].iter().any(|w| upper.starts_with(w)) {
                fs::copy(f.path(), dest.join(format!("{prefix}{name}")))?;
            }
        }
        Ok(())
    }
    fs::create_dir_all(dest)?;
    // A Go module's folder is its address: `vendor/github.com/hanwen/go-fuse/v2`.
    collect(src, "", if matches!(e.system, BuildSystem::Go { .. }) { 6 } else { 2 }, dest)?;
    for lib in libraries {
        let real = lib.canonicalize()?;
        // /lib is a link to /usr/lib: dpkg may know a file by either name.
        let short = real.strip_prefix("/usr").map_or(real.clone(), |r| Path::new("/").join(r));
        let owner = text(Command::new("dpkg").arg("-S").arg(&real)).or_else(|_| text(Command::new("dpkg").arg("-S").arg(&short)))?;
        let package = owner.split(':').next().unwrap_or_default();
        fs::copy(format!("/usr/share/doc/{package}/copyright"), dest.join(format!("{package}.txt")))
            .with_context(|| format!("the licence of {package} ({})", lib.display()))?;
    }
    finish_licences(e, dest)?;
    ensure!(fs::read_dir(dest)?.next().is_some(), "{} has no licence file", e.id);
    Ok(())
}

/// Static or header-only dependencies installed in the build container (invisible to `ldd`), whose licence
/// files must still accompany the compiled engine.
fn extra_licences(id: &str) -> &'static [(&'static str, &'static str)] {
    match id {
        "wtivo-engine" => &[("openvdb", "/usr/local/share/doc/openvdb"), ("cgal", "/usr/local/share/doc/cgal")],
        "skintokens" => &[("nlohmann-json3-dev.txt", "/usr/share/doc/nlohmann-json3-dev/copyright")],
        _ => &[],
    }
}

/// Completes an engine's `licences/` folder:
/// 1. Copies static/header-only container licences (`extra_licences`).
/// 2. Copies every `/usr/share/common-licenses/<NAME>` referenced by Debian `copyright` stubs, so full
///    GPL/LGPL/Apache/MPL texts travel with the binary on non-Debian distros.
/// 3. Records exact Debian binary and source package versions in `debian-packages.tsv` for `SOURCES.md`
///    and `packaging/build.sh sources`.
fn finish_licences(e: &SourceBuild, dest: &Path) -> Result<()> {
    fs::create_dir_all(dest)?;
    for (prefix, src_str) in extra_licences(e.id) {
        let src = Path::new(src_str);
        if src.is_dir() {
            for entry in fs::read_dir(src)?.flatten() {
                if entry.path().is_file() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    fs::copy(entry.path(), dest.join(format!("{prefix}-{name}")))
                        .with_context(|| format!("copying {}", entry.path().display()))?;
                }
            }
        } else if src.is_file() {
            fs::copy(src, dest.join(prefix)).with_context(|| format!("copying {}", src.display()))?;
        } else {
            bail!("missing container licence path {} for {} (rebuild the build container)", src.display(), e.id);
        }
    }

    let mut common: BTreeSet<String> = BTreeSet::new();
    let mut debian_rows: BTreeSet<(String, String, String, String)> = BTreeSet::new();
    for entry in fs::read_dir(dest)?.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.ends_with(".txt") {
            continue;
        }
        if let Ok(body) = fs::read_to_string(&path) {
            for lic in common_license_refs(&body) {
                common.insert(lic);
            }
        }
        // Only record real Debian packages (skip upstream files like thirdparty-cutlass-LICENSE.txt).
        let pkg = name.trim_end_matches(".txt");
        if let Ok(out) =
            Command::new("dpkg-query").args(["-W", "-f=${Package}\t${Version}\t${source:Package}\t${source:Version}\n", pkg]).output()
            && out.status.success()
        {
            let line = String::from_utf8_lossy(&out.stdout);
            let mut parts = line.trim().split('\t');
            if let (Some(p), Some(v), Some(sp), Some(sv)) = (parts.next(), parts.next(), parts.next(), parts.next()) {
                let sp = if sp.is_empty() { p } else { sp };
                let sv = if sv.is_empty() { v } else { sv };
                debian_rows.insert((p.to_string(), v.to_string(), sp.to_string(), sv.to_string()));
            }
        }
    }

    for lic in common {
        let src = Path::new("/usr/share/common-licenses").join(&lic);
        if src.is_file() {
            fs::copy(&src, dest.join(format!("common-{lic}"))).with_context(|| format!("copying {}", src.display()))?;
        }
    }

    let tsv = dest.join("debian-packages.tsv");
    if debian_rows.is_empty() {
        let _ = fs::remove_file(&tsv);
    } else {
        let mut buf = String::from("package\tversion\tsource_package\tsource_version\n");
        for (p, v, sp, sv) in debian_rows {
            writeln!(buf, "{p}\t{v}\t{sp}\t{sv}")?;
        }
        fs::write(&tsv, buf)?;
    }
    Ok(())
}

/// Finds every `/usr/share/common-licenses/<NAME>` referenced inside a Debian copyright file.
fn common_license_refs(text: &str) -> BTreeSet<String> {
    const PREFIX: &str = "/usr/share/common-licenses/";
    let mut out = BTreeSet::new();
    let mut rest = text;
    while let Some(idx) = rest.find(PREFIX) {
        let after = &rest[idx + PREFIX.len()..];
        let name: String = after.chars().take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_')).collect();
        let name = name.trim_end_matches('.');
        if !name.is_empty() {
            out.insert(name.to_string());
        }
        rest = after;
    }
    out
}

/// Where each program's source is: the GPL and LGPL ask for it, and it helps the others too.
fn sources(into: &Path) -> Result<String> {
    let mut out = String::from(
        "# The engines and their sources\n\nEach folder here is a program of its own that artlab runs. It was built from the commit named below, with the \
         patches and files of artlab's `crates/artlab-engines/` (`patches/`, `engines/`), by `packaging/build.sh`.\nLibraries beside a \
         program are Debian 12's, unchanged (exact versions below); full licence texts lie in `licences/` in each \
         folder. Release builds also provide a companion `artlab-<version>-copyleft-sources.tar.zst` archive with exact corresponding sources for all GPL, LGPL and MPL components.\n\n| Folder | Program | Source | Commit | Licence |\n|---|---|---|---|---|\n",
    );
    for e in builds() {
        writeln!(out, "| `{}` | {} | {} | `{}` | {} |", e.dir, e.label, e.repo, e.commit, e.licence)?;
    }

    let mut debian: BTreeMap<(String, String), (String, String, BTreeSet<String>)> = BTreeMap::new();
    for e in builds() {
        let tsv = into.join(e.dir).join("licences/debian-packages.tsv");
        let Ok(body) = fs::read_to_string(&tsv) else { continue };
        for line in body.lines().skip(1) {
            let mut parts = line.split('\t');
            if let (Some(p), Some(v), Some(sp), Some(sv)) = (parts.next(), parts.next(), parts.next(), parts.next()) {
                let entry =
                    debian.entry((p.to_string(), v.to_string())).or_insert_with(|| (sp.to_string(), sv.to_string(), BTreeSet::new()));
                entry.2.insert(e.dir.to_string());
            }
        }
    }
    if !debian.is_empty() {
        out += "\n## Bundled Debian 12 libraries\n\n";
        out += "Exact Debian 12 binary and source package versions copied into `engines/` (upstream: https://packages.debian.org/source/bookworm/ and https://snapshot.debian.org/):\n\n";
        out += "| Binary package | Version | Source package | Source version | Used by |\n|---|---|---|---|---|\n";
        for ((pkg, ver), (spkg, sver, dirs)) in debian {
            let used: Vec<&str> = dirs.iter().map(String::as_str).collect();
            writeln!(out, "| `{pkg}` | `{ver}` | `{spkg}` | `{sver}` | `{}` |", used.join("`, `"))?;
        }
    }
    Ok(out)
}
