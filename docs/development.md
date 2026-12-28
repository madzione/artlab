# Development

```sh
packaging/build.sh engines          # once, and after changing an engine; needs podman or docker
cargo build --release -p artlab     # Rust 1.90 or newer
./target/release/artlab             # the studio; with --help the command line
cargo test --workspace              # the first run compiles Bevy
cargo fmt
```

Tests run without a GPU or model weights. Those that need an engine, FFmpeg or `/dev/fuse` skip themselves with a message.

**Use a scratch library for experiments.** `--settings FILE` gives the command line other settings. The studio ignores it: point `XDG_CONFIG_HOME` at a folder
with its own `artlab/settings.json`.

## Rules

- No Python in the product. Blender may help, but is never required.
- Reuse existing native engines before writing one.
- Model weights are only downloaded when the user picks them, with name, source, size and licence shown first.
- "ACE Music", linked to acemusic.ai, stays on every Music screen, in the command line's help and in the README; its licence asks for it.
- Each topic has one document here. Describe what exists, and add to *Alternatives evaluated* what was tried and dropped, with the numbers.

## Tools for looking closer

```sh
cargo run --release -p artlab-geo --example chamfer -- A B [POINTS] [--fit] [--write B.obj]   # distance between two surfaces
cargo run --release -p artlab-geo --example gameready -- model.glb OUT NAME FACES             # the Game-ready chain alone
cargo run --release -p artlab-geo --example unimate_cond -- cond.npy                          # UniMate's input against upstream's
cargo run --release -p artlab-geo --example unimate_seams -- move.f32 rig.glb                 # seams of a chained move
```

`GGML_VK_PERF_LOGGER=1` makes a ggml engine print the time of each operation.

## The studio without a screen

Xvfb can't show it, because Vulkan on AMD needs DRI3. KWin's virtual display can:

```sh
env -u DISPLAY kwin_wayland --virtual --width 1600 --height 960 --exit-with-session <script>
```

The script sets these variables and starts the studio:

| Variable | Does |
|---|---|
| `ARTLAB_SCREENSHOT=<png>`, `ARTLAB_SCREENSHOT_AFTER=<s>`, `ARTLAB_WINDOW=WxH`, `ARTLAB_FPS=1` | takes a picture after a delay; window size; frame rate in the log |
| `ARTLAB_MODE=3d\|image\|music\|video`, `ARTLAB_TOOL=…`, `ARTLAB_WORKSPACE=create\|image\|edit\|upscale\|cutout\|views\|model\|game\|paint\|rig` | where to open |
| `ARTLAB_SELECT=<asset>`, `ARTLAB_BOARD=<name>`, `ARTLAB_HIDDEN=1`, `ARTLAB_NEW_VERSION=1` | what to open |
| `ARTLAB_OPEN=setup\|versions\|brush\|fix\|straighten\|delete\|labels`, `ARTLAB_HIGHLIGHT=bone_N` | a window or tab |
| `ARTLAB_SETUP=<page>`, `ARTLAB_SETUP_SET`, `_ROW`, `_TASK`, `_OPEN` | a page of Setup and what is open on it |
| `ARTLAB_POINTER="x,y;x,y!"` | moves the pointer from second 3, a step every 1.5 s; `!` clicks, `*` right-clicks, `(` … `)` drags |
| `ARTLAB_TYPE="words"` | types, then Enter; a tab goes to the next field |
| `ARTLAB_SHOW=<glb>`, `ARTLAB_COMPARE=<glb>`, `ARTLAB_LOOK=clay\|wire\|normals`, `ARTLAB_ANGLE="<turn>,<tilt>[,<distance>]"`, `ARTLAB_BONES=1`, `ARTLAB_VIEWS_SIDE=right`, `ARTLAB_FIX_AT`, `ARTLAB_FIX_PATCH=1` | 3D |
| `ARTLAB_GENERATE`, `ARTLAB_SKETCH=<png>\|1`, `ARTLAB_EDIT` + `_MARKS`, `ARTLAB_INPAINT` + `_MASK`, `ARTLAB_COMPOSE` + `_PICTURES`, `ARTLAB_EXTEND` + `_SHAPE`, `ARTLAB_EXTRACT="dog, ball"\|everything\|@x,y` + `_EXTRAS=complete,background`, `ARTLAB_FINISH` + `ARTLAB_SAVE_TO` | fill the Image forms |
| `ARTLAB_MUSIC` + `_LYRICS`, `_SECONDS`, `_NAME`, `_VERSION`; `ARTLAB_RECORD=cover\|songs\|save` | Music |
| `ARTLAB_VIDEO` + `_START`, `_SECONDS`, `_FULL` | Video |
| `ARTLAB_HELPER_POPUP=wording\|change\|describe` | the prompt helper's menus |
| `ARTLAB_THEME=system\|dark\|light` | the theme |
| `ARTLAB_RUN=1`, `ARTLAB_PLAY=1`, `ARTLAB_VOLUME=0` | runs one try; plays; silently |

`ARTLAB_ENGINES=<dir>` uses the engines from another folder.

## Pitfalls

**GPU**

- **Flash attention in Pixal3D gives garbage** on RADV; artlab passes `--no-fa` ([model-and-refine.md](model-and-refine.md#pixal3d)).
- **ggml's Vulkan softmax gives garbage above 16,384 columns.** artlab patches it ([four-views.md](four-views.md#a-softmax-bug-on-long-inputs)).
- **A tensor over 4 GB** silently runs on the CPU, 10 to 20 times slower. The log says "Failed to allocate pinned memory".
- **`vk::DeviceLost` in the middle of a run:** one GPU job took over two seconds, and the driver reset the card. `journalctl -k` shows `ring comp_… timeout`. Split the
  work.

**Files**

- **post-replay's models lie on their back**, and their WebP textures don't load in Bevy. The pipeline fixes both (`frame::upright_post_replay`,
  `textures::webp_to_core`).
- **Photos from phones** carry an orientation tag that `image::open` and the engines ignore. Use `artlab_geo::picture`.
- **Changing textures blink** unless they are drawn in turns ([studio-ui.md](studio-ui.md#drawing-changing-textures)).
