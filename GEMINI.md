# artlab: notes for Gemini

A native Rust desktop studio (Bevy + egui) for 3D models, pictures, music and video, without Python, built and tested on an AMD RX 9070 via Vulkan. Thirteen C++ engines come with it and run as **child processes**.

**Start here:** `docs/README.md` lists every doc; `docs/architecture.md` has the crates and where new things belong; `docs/development.md` covers `ARTLAB_*` hooks and pitfalls.

## Documentation Rules

**The docs are public and describe what exists.** One doc per topic, present tense: what it does, how it works, what was measured, *Alternatives evaluated*, *Known limits*. No phases, roadmaps, dates of work, conversations, home paths, private links, or names and IDs of personal assets.

Code comments cite docs as `docs/<name>.md#<heading>`: **when a heading changes, fix all citations** (`git grep 'docs/<name>.md#'`).

| Topic | Doc (`docs/`) |
|---|---|
| Picture models, cut-outs, brush, Pixel Match; back and sides | `images-for-3d.md`, `four-views.md` |
| Picture → 3D, Refine, Straighten | `model-and-refine.md` |
| Textures; watertight clean-up | `textures.md`, `watertight.md` |
| Prop sheets, Fix a spot, Skins, Hero face | `props-and-painting.md` |
| Quads, triangles, LODs | `game-ready.md` |
| Rig, moves, any skeleton | `rig-and-moves.md` |
| Separate parts (research, not built) | `parts.md` |
| Image, Music (with records), Video studio | `image-studio.md`, `music-studio.md`, `video-studio.md` |
| Prompt helper, own instructions, Change wording, Describe | `prompt-helper.md` |
| Interface, themes, Start over, run times | `studio-ui.md` |
| Setup, model sets, model folders | `setup-and-models.md` |
| Hidden assets and encryption | `hidden-assets.md` |
| Engines, build, licences | `engines-and-packaging.md` |

## Where New Things Belong

- **Run-time setting:** any setting that changes a run's duration goes into `crates/artlab-pipeline/src/steps/timing.rs`.
- **Form field with words or files:** wire into `crates/artlab-app/src/hidden.rs` (`clear` and `in_use`) and the form's `start_over` (preserving user settings on `What::Inputs`); register new tools in `crates/artlab-app/src/fresh.rs`.
- **Asset lists in the studio:** read `Studio::assets`, never `Library::list` or `Library::load` directly in UI code.
- **Shared logs / work files:** route through `Library::logs` / `Library::words_work` using unique per-task filenames (never fixed shared names that race across queued jobs).
- **New kind of run:** register via `Shared::begin` with the files it reads, and use `s.library_for(id)` (including for non-GPU jobs) so hidden work stays isolated in the vault.
- **Song on a record:** route through `MusicJob::on_record`.
- **Auto-discovered weight file:** match by name in `Resolved::own_weights`, no folder of its own.
- **Redrawn on-screen texture:** use `crates/artlab-app/src/mask_overlay.rs` or buffered swapping (`Steady`/ring buffer), never replace and draw a `TextureHandle` on the same frame (it blinks out).
- **UI colours:** add tokens in `crates/artlab-app/src/theme.rs` for both dark and light palettes; use `theme::OVER` over pictures. Do not hardcode `Color32::from_rgb` / `Color32::WHITE` in studio modules.
- **Engines:** add a recipe in `crates/artlab-engines/src/catalog.rs`, built by `packaging/build.sh engines`; only model weights are downloaded at runtime.
- **UI module layout:** 3D workspaces in `crates/artlab-app/src/ws/`, Setup in `setup/`, Image in `image_studio/`, Music in `music_studio/`, Video in `video_studio/`, shared widgets and palettes in `theme.rs`.

## Working Rules

- **No Python in the product.** Reuse existing native libraries/CLIs instead of reinventing them.
- **Blender is optional**, never a requirement.
- **Research before large changes:** record findings and alternatives in the topic's doc and keep docs current.
- **Never download model weights** without the user's explicit choice (show name, source, size, and licence first).
- **Don't commit unless asked.** Local repo only (no remote).
- **Licence duties:**
  - `"ACE Music"` linked to `https://acemusic.ai` must stay on every Music screen, in CLI help, and in `README.md`.
  - MiniMax H3 is named in Setup, not on Video screens; never stamp `"AI-generated with MiniMax H3"` onto user-imported clips.
  - `NOTICE` names what the preset moves and Hi3D port were made with; keep `provenance::KEYS` in sync with `licence_of()`.

## Engineering Guardrails

### UI & Bevy/egui Performance (`artlab-app`)
- **No per-frame blocking I/O or subprocesses:** Never call `Record::read`, `picture::dimensions`, `has_alpha`, `Library::load`, `std::fs::read_dir`, or `ffprobe`/`ffmpeg` directly inside Bevy `Update` systems or egui draw closures. Cache file metadata keyed by `(PathBuf, mtime, len)`.
- **No idle redraw loops:** Gate `RequestRedraw` on active visibility (e.g., 3D animation only when the 3D camera is active; stop video repaint timers on error or EOF).
- **Bound GPU & memory caches:** Evict or cap `Studio::textures` and clear `ViewerState::normals` on model switch / asset hide. Virtualize large galleries (`show_rows`) and bound background audio/waveform decoding threads.
- **Avoid per-frame full-image scans:** Cache dirty/painted flags on brush and inpaint masks instead of scanning `mask.pixels()` every frame.
- **UTF-8 safe text editing:** Never slice `&str` using byte indices derived from a case-folded string (`to_lowercase()` can shift byte boundaries while keeping equal length); use `char_indices`.

### Async, Subprocesses & Persistence (`artlab-core`, `artlab-engines`, `artlab-pipeline`)
- **Keep Tokio workers non-blocking:** Run synchronous `ffmpeg`/`ffprobe`, large file reads/base64, and heavy Lanczos3/GLB/WAV CPU work inside `cpu(...)` / `tokio::task::spawn_blocking`, never directly inside `async fn`s on the 4-thread runtime.
- **Cancellation & cleanup:** Propagate `CancellationToken` through engine runs, server startup, HTTP requests/prefill, downloads, and conversions. Set explicit HTTP timeouts. Remove `work/` temp directories on both `Ok` and `Err`/cancel paths.
- **Subprocess streams & lifecycle:** Keep stdout and stderr `LineSplitter`s separate (never interleave into one splitter). Handle log write errors without dropping pipes into `SIGPIPE`. Remember Linux `PR_SET_PDEATHSIG` tracks the spawning *OS thread*, not the process.
- **Atomic persistence & validation:** Write persistent files (`settings.json`, `asset.json`, `.provenance.json`, `.glb`, `.wav`) via unique per-write temp filenames + rename, never shared fixed `.tmp` paths. Always validate `AssetId` (reject empty, `.`, `/`, `\`) before joining to library paths. Verify SHA-256 and enforce `got <= size` during downloads.
- **Vault & hidden-asset safety:** Serialize mount/unmount and `begin`/`put_away` transitions under lock, never signal a PID after `child.wait()` has reaped it, pass `--` before user paths to `gocryptfs`, and ensure CLI/UI filters hide/show hidden assets consistently (`hidden || !a.hidden`).

### Geometry, FFI & C++ Engines (`artlab-geo`, `artlab-xatlas`, `crates/artlab-engines/engines/`)
- **Total ordering in `sort_by`:** Never use fuzzy epsilon equality or `partial_cmp().unwrap_or(Equal)` in `slice::sort_by` (panics under Rust's `driftsort`). Use `f32::total_cmp`/`f64::total_cmp` or quantized sort keys.
- **Safe FFI (`artlab-xatlas`):** Reject empty/non-finite inputs before FFI, pass `std::ptr::null()` (never empty `Vec::as_ptr()`), wrap `extern "C"` C++ calls in `try { ... } catch (...)`, guard `memcpy` against null, and free C++ handles via RAII drop guards.
- **Defensive binary parsers & mesh ops:** Use checked arithmetic before slicing or `Vec::with_capacity` in GLB, GGUF, `.npy`, `.pt`, and WAV readers; guard against cyclic glTF node hierarchies, `0×0` images, non-square textures, zero-area triangles, and zero-length normals/rays.
- **Hot-loop hygiene:** Iterate only the target sub-rectangle (never `enumerate_pixels()` over a full image per row), short-circuit `has_alpha()` before RGBA conversion, and avoid redundant full-atlas rasterizations or duplicate GLB/WAV decodes.
- **C++ engine hygiene:** Check `fopen()`/`fwrite()`/`ggml_init()` returns, validate OBJ face indices against vertex count, respect Vulkan `req.memoryTypeBits`, free GGML/Vulkan resources via RAII on error paths, and keep CLI parsing inside `try`/`catch`.

### Structure & Modularity
- Prefer focused submodules over adding to existing large files (`cli.rs`, `catalog.rs`, `steps.rs`, `state.rs`, `video.rs`, `hero.rs`).
- Consolidate new `ARTLAB_*` debug/screenshot hooks rather than scattering `std::env::var` checks across UI modules.
- Reuse existing crate dependencies (e.g., `base64`, `serde_json`, `glam`) instead of hand-rolling duplicates.

## Commands

```sh
# Build engines (podman/docker; needed once and after engine recipe changes)
packaging/build.sh engines [--only id,id]

# Build and run studio (uses dist/engines)
cargo build --release -p artlab && ./target/release/artlab

# Portable release & local install
packaging/build.sh                                   # dist/artlab-<version>-linux-x86_64{.tar.zst}
./install.sh [--prefix DIR] [--no-build] [--uninstall]

# Quality checks (run before finishing changes)
cargo fmt --check
cargo clippy --workspace --all-targets -- -W clippy::all
cargo test --workspace                               # first run compiles Bevy; 5 FUSE vault tests need working fusermount3

# Standalone C++ dev build (wtivo-cli)
cmake -S crates/artlab-engines/engines/wtivo -B target/wtivo-dev -G Ninja && cmake --build target/wtivo-dev
```

CLI entry point (`./target/release/artlab --help` for full flags):
- **Core / Setup:** `status`, `settings`, `install <id>`, `sets [list|new|use|rename|delete|file|recipe]`, `wording [list|show]`, `list [--hidden]`, `times [--clear]`
- **3D studio:** `create`, `run <asset> picture|cutout|back|model|split|game-ready|rig`, `turn`, `brush`, `fix`, `skin`, `straighten`, `use-side`, `mirror`, `labels`, `moves`, `new-move`, `delete-move`, `delete`
- **Image studio:** `image generate|edit|inpaint|compose|extend|extract|upscale|cutout|redraw|words|describe`
- **Music studio:** `music generate|rename|separate|voice|convert|import|finish|save|describe|words|lyrics`, `record new|list|show|edit|add|remove|move|again|suggest|make|cover|use-cover|save`
- **Video studio:** `video generate|refs|edit|extend|import|upscale|finish|save|words|describe`
- **Helper & Vault:** `change`, `hide`, `unhide`, `--hidden <cmd>`, `encrypt [on|off|password|recover]`

## Gotchas

- **GPU / Vulkan:** Vulkan for everything artlab ships. Pixal3D needs `--no-fa` on RADV. Avoid hardcoding Vulkan device `0` where iGPUs may exist.
- **Shell & tmp:** `/tmp` is RAM; don't `pkill -f` patterns matching your own command.
- **Headless GUI screenshots:** Use `env -u DISPLAY kwin_wayland --virtual --width 1600 --height 960 --exit-with-session <script>` (not Xvfb) with `ARTLAB_SCREENSHOT`, `ARTLAB_MODE`, `ARTLAB_WORKSPACE`, `ARTLAB_TOOL`, `ARTLAB_OPEN`, `ARTLAB_SETUP`, `ARTLAB_THEME`, `ARTLAB_HIDDEN`, `ARTLAB_POINTER`, `ARTLAB_TYPE`, `ARTLAB_RUN`, `ARTLAB_PLAY`, `ARTLAB_VOLUME` (full table in `docs/development.md`).
- **Vault tests in containers/sandboxes:** `vault` unit tests currently check `/dev/fuse` existence rather than mount capability, so they may fail with `fusermount3: mount failed` in restricted containers while all non-FUSE tests pass.
