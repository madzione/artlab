#!/usr/bin/env bash
# Collects the exact corresponding source code for every GPL, LGPL and MPL component shipped in a
# portable artlab binary release (docs/engines-and-packaging.md).
#
# Run inside the artlab-build container by `packaging/build.sh sources`:
#   bash /src/packaging/copyleft_sources.sh /dist/artlab-<version>-copyleft-sources
set -euo pipefail

dest="${1:?usage: copyleft_sources.sh OUT_DIR}"
rm -rf "$dest"
mkdir -p "$dest"/{build-scripts,upstream,debian-bookworm,rust-mpl}

[[ -f /dist/engines/SOURCES.md ]] || {
    echo "missing /dist/engines/SOURCES.md — run 'packaging/build.sh engines' first" >&2
    exit 1
}

# 1. Build scripts (GPLv3 §1: scripts used to control compilation and installation).
cp -a /src/packaging/Containerfile /src/packaging/build.sh /src/packaging/copyleft_sources.sh \
    /src/crates/artlab-engines/examples/build_engines.rs \
    /src/crates/artlab-engines/examples/third_party_licenses.rs \
    /src/crates/artlab-engines/src/catalog.rs \
    /dist/engines/SOURCES.md \
    "$dest/build-scripts/"

# 2. Exact upstream source trees for copyleft engines and their statically linked / header-only deps.
archive_git() {
    local label="$1" repo="$2" commit="$3" existing="$4"
    local repo_dir="$existing"
    local tmp=""
    if [[ ! -d "$repo_dir/.git" ]] || ! git -C "$repo_dir" cat-file -e "${commit}^{commit}" 2>/dev/null; then
        tmp=$(mktemp -d "/tmp/src-${label}.XXXXXX")
        fetch "$repo" "$commit" "$tmp"
        repo_dir="$tmp"
    fi
    echo "  archiving ${label} (${commit:0:12})"
    git -C "$repo_dir" archive --format=tar --prefix="${label}/" "$commit" \
        | zstd -q -f -T0 -10 -o "$dest/upstream/${label}.tar.zst"
    [[ -n "$tmp" ]] && rm -rf "$tmp" || true
}

# Parse pinned commits from catalog.rs and Containerfile so there is one source of truth.
catalog_commit() {
    local dir="$1"
    python3 -c '
import re, sys
txt = open("/src/crates/artlab-engines/src/catalog.rs").read()
m = re.search(r"repo:\s*\"([^\"]+)\",\s*commit:\s*\"([0-9a-f]+)\",\s*dir:\s*\"" + re.escape(sys.argv[1]) + r"\"", txt)
assert m, f"engine dir {sys.argv[1]} not found in catalog.rs"
print(m.group(1), m.group(2))
' "$dir"
}

container_commit() {
    local needle="$1"
    python3 -c '
import re, sys
txt = open("/src/packaging/Containerfile").read()
m = re.search(r"fetch\s+(https://\S*" + re.escape(sys.argv[1]) + r"\S*)\s+([0-9a-f]{40})", txt)
assert m, f"{sys.argv[1]} not found in Containerfile"
print(m.group(1), m.group(2))
' "$needle"
}

echo "-- upstream copyleft engine sources"
read -r repo commit < <(catalog_commit "ffmpeg-9.1")
archive_git "ffmpeg-9.1" "$repo" "$commit" "/build/work/ffmpeg-9.1/src"

read -r repo commit < <(catalog_commit "wtivo-7a0ac7c-e1")
archive_git "wtivo-7a0ac7c" "$repo" "$commit" "/build/work/wtivo-7a0ac7c-e1/src"
cp -a /src/crates/artlab-engines/engines/wtivo "$dest/upstream/wtivo-artlab-port"

read -r repo commit < <(container_commit "CGAL/cgal.git")
archive_git "cgal-6.2.1" "$repo" "$commit" ""

read -r repo commit < <(container_commit "AcademySoftwareFoundation/openvdb.git")
archive_git "openvdb-13.0.0" "$repo" "$commit" ""

read -r repo commit < <(catalog_commit "autoremesher-4a49f82")
archive_git "autoremesher-4a49f82" "$repo" "$commit" "/build/work/autoremesher-4a49f82/src"

# 3. Exact Debian 12 source packages for all shipped GPL/LGPL/MPL shared libraries.
echo "-- Debian 12 copyleft library sources"
# Map every shipped Debian binary package -> (source_package, source_version) from debian-packages.tsv,
# then select every copyleft source package (GPL / LGPL / MPL libraries shipped beside the engines).
mapfile -t deb_sources < <(python3 -c '
import glob, os
# Copyleft Debian source packages whose .so files ship in dist/engines/.
copyleft_srcs = {
    "gcc-12",                # libgomp.so.1 (GPL-3.0+ with GCC Runtime Library Exception)
    "x264",                  # libx264.so.164 (GPL-2.0+)
    "gmp",                   # libgmp.so.10 (GPL-2+ / LGPL-3+)
    "qtbase-opensource-src", # libQt5*.so.5, libqoffscreen.so (LGPL-3.0)
    "glib2.0",               # libglib-2.0.so.0 (LGPL-2.1+)
    "graphite2",             # libgraphite2.so.3 (LGPL-2.1+ / MPL-1.1 / GPL-2+)
}
found = {}
for tsv in sorted(glob.glob("/dist/engines/*/licences/debian-packages.tsv")):
    for line in open(tsv).read().splitlines()[1:]:
        pkg, ver, spkg, sver = line.split("\t")
        if spkg in copyleft_srcs:
            found[spkg] = sver
for spkg in sorted(found):
    print(f"{spkg}\t{found[spkg]}")
')

if [[ ${#deb_sources[@]} -eq 0 ]]; then
    echo "no Debian copyleft packages found in /dist/engines/*/licences/debian-packages.tsv" >&2
    exit 1
fi

apt_tmp=$(mktemp -d /tmp/apt-src.XXXXXX)
trap 'rm -rf "$apt_tmp"' EXIT
mkdir -p "$apt_tmp"/{lists/partial,cache/archives/partial}
cat > "$apt_tmp/deb-src.list" <<'EOF'
deb-src http://deb.debian.org/debian bookworm main
deb-src http://deb.debian.org/debian bookworm-updates main
deb-src http://deb.debian.org/debian-security bookworm-security main
EOF

apt_opts=(
    -o "Dir::Etc::sourcelist=$apt_tmp/deb-src.list"
    -o "Dir::Etc::sourceparts=-"
    -o "Dir::State::lists=$apt_tmp/lists"
    -o "Dir::Cache=$apt_tmp/cache"
)
apt-get -qq "${apt_opts[@]}" update

for entry in "${deb_sources[@]}"; do
    IFS=$'\t' read -r spkg sver <<< "$entry"
    out_dir="$dest/debian-bookworm/$spkg"
    mkdir -p "$out_dir"
    echo "  fetching Debian source ${spkg}=${sver}"
    if ! (cd "$out_dir" && apt-get -qq "${apt_opts[@]}" source --download-only "${spkg}=${sver}"); then
        cat >&2 <<EOF
ERROR: exact Debian source ${spkg}=${sver} is no longer in current bookworm apt indexes.
Either rebuild the build container fresh (podman build --no-cache -t artlab-build -f packaging/Containerfile packaging)
so binaries and sources match current Debian 12, or fetch ${spkg} ${sver} from https://snapshot.debian.org/package/${spkg}/${sver}/
EOF
        exit 1
    fi
done

# 4. MPL-2.0 Rust crates linked into the `artlab` executable.
echo "-- MPL-2.0 Rust crate sources"
python3 -c '
import json, os, subprocess, tarfile, sys
out = subprocess.check_output(
    ["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", "x86_64-unknown-linux-gnu"],
    cwd="/src", text=True
)
meta = json.loads(out)
ws = set(meta["workspace_members"])
pkgs = {p["id"]: p for p in meta["packages"]}
nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
root = [pid for pid in ws if pkgs[pid]["name"] == "artlab"][0]
visited, stack = set(), [root]
while stack:
    pid = stack.pop()
    if pid in visited: continue
    visited.add(pid)
    for dep in nodes[pid]["deps"]:
        if any(k["kind"] is None for k in dep["dep_kinds"]):
            stack.append(dep["pkg"])
dest = sys.argv[1]
for pid in sorted(visited):
    if pid in ws: continue
    p = pkgs[pid]
    lic = p.get("license") or ""
    if "MPL-" in lic and " OR " not in lic:
        src_dir = os.path.dirname(p["manifest_path"])
        name, ver = p["name"], p["version"]
        label = f"{name}-{ver}"
        archive = os.path.join(dest, f"{label}.tar.gz")
        print(f"  archiving Rust crate {label} ({lic})")
        with tarfile.open(archive, "w:gz") as tf:
            tf.add(src_dir, arcname=label)
' "$dest/rust-mpl"

# 5. Top-level README explaining contents and rebuild steps.
cat > "$dest/README.txt" <<'EOF'
Corresponding Source Code for artlab Binary Releases
====================================================

This archive accompanies the artlab Linux x86-64 binary release and provides
the exact corresponding source code and build scripts for every GPL, LGPL,
and MPL component shipped in the binary archive:

  build-scripts/
    Containerfile, build.sh, build_engines.rs, catalog.rs, and SOURCES.md
    used to configure, compile, and package every engine and library.

  upstream/
    - ffmpeg-9.1.tar.zst         FFmpeg (GPL-2.0-or-later as built with x264)
    - wtivo-7a0ac7c.tar.zst      WTiVo + wtivo-artlab-port/ (GPL-3.0-or-later)
    - cgal-6.2.1.tar.zst         CGAL (GPL-3.0-or-later / LGPL-3.0-or-later)
    - openvdb-13.0.0.tar.zst     OpenVDB (Apache-2.0, statically linked into wtivo-cli)
    - autoremesher-4a49f82.tar.zst  AutoRemesher (MIT, with vendored Eigen MPL-2.0)

  debian-bookworm/
    Exact Debian 12 (.dsc, .orig.tar.*, .debian.tar.*) source packages matching
    the shared libraries shipped beside the engines (libgomp1 / gcc-12,
    libx264-164 / x264, libgmp10 / gmp, libQt5* / qtbase-opensource-src,
    libglib-2.0 / glib2.0, libgraphite2 / graphite2).

  rust-mpl/
    Unmodified source archives for MPL-2.0 Rust crates statically linked into
    the `artlab` executable (e.g. option-ext).

Rebuilding from source:
  With podman or docker installed, run `packaging/build.sh` from an artlab
  source checkout. Every engine commit, patch, and Debian library version is
  listed in build-scripts/SOURCES.md.
EOF
