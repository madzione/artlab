# Packaging

| File | |
|---|---|
| `build.sh` | builds the studio and every engine in a container into `dist/` (`build.sh engines [--only id,id]`: only the engines; `build.sh sources`: companion GPL/LGPL/MPL corresponding source archive for a binary release). See [docs/engines-and-packaging.md](../docs/engines-and-packaging.md) |
| `copyleft_sources.sh` | helper run inside the build container by `build.sh sources` to pack exact upstream commits, Debian 12 `deb-src` packages, MPL-2.0 Rust crate sources and build scripts |
| `Containerfile` | the build environment: Debian 12, so the result runs on glibc 2.36 and newer |
| `artlab.desktop` | the menu entry |

`./install.sh` in the project root runs `build.sh`, then installs the program with its engines into `~/.local/lib/artlab`, a link in
`~/.local/bin`, the icons and the menu entry (`--prefix DIR`, `--no-build`, `--uninstall`; see `--help`). A release archive has the same
script and only installs.

## Desktop entry and icons

The window's app id is `artlab`; desktops (Wayland in particular) take the window and taskbar icon from a desktop file
with that name, not from the program. `Exec=artlab` expects the program on the PATH.

All PNGs come from the one drawing `crates/artlab-app/assets/icons/artlab.svg`, so the icon looks the same in the studio, the window frame
and the taskbar; render them with `rsvg-convert -w N -h N artlab.svg -o artlab-N.png`.
