#!/usr/bin/env bash
# Install artlab with its engines, the lab-flask icon and the desktop entry.
#
#   ./install.sh                 install for this user into ~/.local
#   ./install.sh --prefix /usr   install somewhere else (system prefixes need sudo)
#   ./install.sh --no-build      in a source checkout: install what packaging/build.sh made last
#   ./install.sh --uninstall     remove what this script installed (never your Library, models or settings)
#
# From an unpacked release archive this copies files and needs no tools. In a source checkout it first runs
# packaging/build.sh, which needs podman or docker and nothing else.
#
#   $PREFIX/lib/artlab/          the program, engines/ and the licences
#   $PREFIX/bin/artlab           a link to it
#   $PREFIX/share/icons/hicolor/{16..512}x{16..512}/apps/artlab.png and scalable/apps/artlab.svg
#   $PREFIX/share/applications/artlab.desktop
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"

prefix="$HOME/.local"
build=1
uninstall=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix) prefix="${2:?--prefix needs a directory}"; shift 2 ;;
        --prefix=*) prefix="${1#--prefix=}"; shift ;;
        --no-build) build=0; shift ;;
        --uninstall) uninstall=1; shift ;;
        -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
    esac
done

bindir="$prefix/bin"
libdir="$prefix/lib/artlab"
icondir="$prefix/share/icons/hicolor"
appdir="$prefix/share/applications"
sizes=(16 24 32 48 64 128 256 512)

refresh_caches() {
    command -v gtk-update-icon-cache >/dev/null && gtk-update-icon-cache -q -t -f "$icondir" 2>/dev/null || true
    command -v update-desktop-database >/dev/null && update-desktop-database -q "$appdir" 2>/dev/null || true
    command -v kbuildsycoca6 >/dev/null && kbuildsycoca6 --noincremental >/dev/null 2>&1 || true
}

# Everything in $libdir is this script's: the program, engines/ and five text files.
remove_program() {
    rm -rf "$libdir/engines" "$libdir/engines.new"
    rm -f "$libdir"/{artlab,LICENSE,NOTICE,README.md,THIRD_PARTY_LICENSES.txt}
    rmdir "$libdir" 2>/dev/null || true
}

if [[ $uninstall -eq 1 ]]; then
    remove_program
    rm -fv "$bindir/artlab" "$appdir/artlab.desktop" "$icondir/scalable/apps/artlab.svg"
    for s in "${sizes[@]}"; do rm -fv "$icondir/${s}x${s}/apps/artlab.png"; done
    refresh_caches
    echo "artlab uninstalled from $prefix"
    exit 0
fi

# An unpacked archive has the program beside this script; a checkout builds one first.
from=.
if [[ ! -x ./artlab ]]; then
    [[ $build -eq 1 ]] && packaging/build.sh
    from=$(ls -dt dist/artlab-*-linux-x86_64 2>/dev/null | head -1 || true)
    [[ -n $from && -x $from/artlab ]] || { echo "nothing built yet; run without --no-build" >&2; exit 1; }
fi

# The new engines are complete before the old ones go, so a failed copy leaves the installed artlab working.
mkdir -p "$libdir" "$bindir"
rm -rf "$libdir/engines.new"
cp -a --reflink=auto "$from/engines" "$libdir/engines.new"
rm -rf "$libdir/engines"
mv "$libdir/engines.new" "$libdir/engines"
install -m755 "$from/artlab" "$libdir/artlab"
install -m644 "$from"/{LICENSE,NOTICE,README.md} "$libdir/"
[[ -f "$from/THIRD_PARTY_LICENSES.txt" ]] && install -m644 "$from/THIRD_PARTY_LICENSES.txt" "$libdir/"
ln -sfn "$(realpath -s --relative-to="$bindir" "$libdir/artlab")" "$bindir/artlab"

for s in "${sizes[@]}"; do
    install -Dm644 "$from/share/icons/artlab-$s.png" "$icondir/${s}x${s}/apps/artlab.png"
done
install -Dm644 "$from/share/icons/artlab.svg" "$icondir/scalable/apps/artlab.svg"

# Exec=artlab relies on the PATH; point it at the installed binary so the launcher works even when $bindir isn't on it.
install -dm755 "$appdir"
exec_path="$bindir/artlab"
exec_escaped="${exec_path//\\/\\\\}"
exec_escaped="${exec_escaped//\"/\\\"}"
exec_escaped="${exec_escaped//\$/\\\$}"
exec_escaped="${exec_escaped//\`/\\\`}"
exec_escaped="${exec_escaped//%/%%}"
while IFS= read -r line; do
    if [[ "$line" == "Exec=artlab" ]]; then
        printf 'Exec="%s"\n' "$exec_escaped"
    else
        printf '%s\n' "$line"
    fi
done < "$from/share/artlab.desktop" > "$appdir/artlab.desktop"
chmod 644 "$appdir/artlab.desktop"

refresh_caches

echo "installed artlab to $libdir, started as $bindir/artlab (icon + desktop entry under $prefix/share)"
case ":$PATH:" in
    *":$bindir:"*) ;;
    *) echo "note: $bindir is not on your PATH; add it to run 'artlab' from a terminal" ;;
esac
