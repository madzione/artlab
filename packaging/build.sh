#!/usr/bin/env bash
# Build a portable artlab: the studio and every engine it runs, for any x86-64 Linux with glibc 2.36 or newer
# (docs/engines-and-packaging.md). Needs only podman (or docker): compilers and libraries are in the container.
#
#   packaging/build.sh            everything: dist/artlab-<version>-linux-x86_64.tar.zst and the folder it was packed from
#   packaging/build.sh engines    only the engines, into dist/engines (what `cargo run` uses in this checkout)
#   packaging/build.sh engines --only sd-vulkan,ffmpeg    only these
#   packaging/build.sh sources    companion GPL/LGPL/MPL corresponding source archive for a binary release
#
# Sources and build folders are kept in target/portable, so a second run rebuilds only what changed. No model weights
# are fetched here; the studio downloads those when the person picks them.
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")/.."

what="${1:-all}"
[[ $# -gt 0 ]] && shift
case "$what" in
    all|engines|sources) ;;
    -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown: $what (see --help)" >&2; exit 2 ;;
esac

engine=$(command -v podman || command -v docker) || { echo "This needs podman or docker." >&2; exit 1; }
# Files written in the container belong to the person: podman maps its root to them, docker needs the ids.
user=()
[[ $(basename "$engine") == docker ]] && user=(--user "$(id -u):$(id -g)" -e HOME=/tmp)

echo "== build environment"
"$engine" build -q -t artlab-build -f packaging/Containerfile packaging

mkdir -p dist/engines target/portable/{work,cargo,registry,ccache}
in_container() {
    "$engine" run --rm --init "${user[@]}" --security-opt label=disable \
        -v "$PWD:/src:ro" -v "$PWD/dist:/dist" -v "$PWD/target/portable:/build" \
        -v "$PWD/target/portable/registry:/opt/cargo/registry" \
        -e CARGO_TARGET_DIR=/build/cargo -w /src artlab-build "$@"
}

version=$(sed -n '/^\[workspace.package\]/,/^\[/s/^version = "\(.*\)"/\1/p' Cargo.toml)

if [[ $what == sources ]]; then
    echo "== engines (ensuring SOURCES.md and Debian package versions are up to date)"
    in_container cargo run --locked --release -q -p artlab-engines --example build_engines -- --into /dist/engines --work /build/work
    srcname="artlab-$version-copyleft-sources"
    echo "== $srcname"
    in_container bash /src/packaging/copyleft_sources.sh "/dist/$srcname"
    tar -C dist -cf - "$srcname" | zstd -q -f -T0 -10 -o "dist/$srcname.tar.zst"
    du -sh "dist/$srcname" "dist/$srcname.tar.zst"
    exit 0
fi

echo "== engines"
in_container cargo run --locked --release -q -p artlab-engines --example build_engines -- --into /dist/engines --work /build/work "$@"
[[ $what == engines ]] && exit 0

echo "== artlab"
in_container cargo build --locked --release -p artlab

name="artlab-$version-linux-x86_64"
echo "== $name"
rm -rf "dist/$name"
mkdir -p "dist/$name/share"
install -m755 target/portable/cargo/release/artlab "dist/$name/artlab"
in_container strip --strip-unneeded "/dist/$name/artlab"
in_container cargo run --locked --release -q -p artlab-engines --example third_party_licenses -- --out "/dist/$name/THIRD_PARTY_LICENSES.txt"
cp -a --reflink=auto dist/engines "dist/$name/engines"
cp -a crates/artlab-app/assets/icons "dist/$name/share/icons"
cp packaging/artlab.desktop "dist/$name/share/"
cp install.sh README.md LICENSE NOTICE "dist/$name/"
tar -C dist -cf - "$name" | zstd -q -f -T0 -10 -o "dist/$name.tar.zst"
du -sh "dist/$name" "dist/$name.tar.zst"
