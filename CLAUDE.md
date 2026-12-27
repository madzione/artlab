# artlab: notes for Claude

A native Rust desktop studio (Bevy + egui) for 3D models, pictures, music and video, without Python, for an AMD RX 9070 via Vulkan.
Thirteen C++ engines come with it and run as **child processes**.

**Start here:** `docs/README.md` lists every doc; `docs/architecture.md` has the crates and where new things belong, `docs/development.md` the
`ARTLAB_*` hooks and pitfalls.

**The docs are public and describe what exists.** One doc per topic, present tense: what it does, how it works, what was measured, *Alternatives
evaluated*, *Known limits*. No phases, roadmaps, dates of work, conversations, home paths, private links, or names and ids of the person's own assets.
Code comments cite them as `docs/<name>.md#<heading>`: **when a heading changes, fix the citations** (`git grep 'docs/<name>.md#'`).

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

Where new things belong:
- a setting that changes a run's time: `crates/artlab-pipeline/src/steps/timing.rs`
- a form field with words or files: `hidden.rs` `clear` and its form's `start_over`; a new tool: `fresh.rs`
- lists of assets in the studio read `Studio::assets`, never `Library::list`
- a shared log or work file: `Library::logs`/`words_work`; a new kind of run: `Shared::begin` with the files it reads
- a song on a record: `MusicJob::on_record`
- a file artlab finds by itself: by name in `Resolved::own_weights`, no folder of its own
- a texture redrawn while it is on screen: `mask_overlay.rs` or the same way, else it blinks out
- a colour: a token in `theme.rs`, in both palettes; over a picture `theme::OVER`
- an engine: a recipe in `catalog.rs`, built by `packaging/build.sh engines`; only models are downloaded

Licence duties: "ACE Music" linked to acemusic.ai stays on every Music screen, in the CLI's help and in the README; MiniMax H3 is named in Setup, not on the
Video screens. `NOTICE` names what the preset moves were made with.

## Working rules (from the user)

- No Python in the product. Reuse existing native libraries/CLIs instead of reinventing them.
- Research first before implementing anything big; what was found goes into the topic's doc. Keep docs current.
- Blender may be an **optional** helper, never a requirement.
- Never download model weights without the user's explicit choice (name, source, size, licence first).
- Don't commit unless asked. Local repo only (no remote).

## Commands

```sh
packaging/build.sh engines [--only id,id]                            # the engines into dist/engines (podman); needed once, and after an engine recipe changes
cargo build --release -p artlab && ./target/release/artlab          # studio, on dist/engines
packaging/build.sh                                                   # portable release: dist/artlab-<version>-linux-x86_64{/,.tar.zst}
./install.sh [--prefix DIR] [--no-build] [--uninstall]               # packaging/build.sh + install into ~/.local/lib/artlab, bin link, icon, desktop entry
./target/release/artlab status | settings [--theme system|dark|light] [--model-folder D --forget-model-folder D --picture-model|--edit-model qwen-image-2.1|flux2-klein --res N --model-engine pixal3d|d3v3 --refine-engine hi3d|d3v3 --vecshape-detail on|off --vecshape-paint on|off] | install <id> | create --want prop|props "…" [--res 1024..1536] [--picture-model qwen-image-2.1] | run <asset> model --res 1536 | run <asset> split [--names a,b,…] | turn <asset> <prop> | run <asset> game-ready [--triangles N --height M] [--remesher lato2] | brush <asset> --mask m.png "…" | fix <asset> spots.json [--keep] | skin <asset> "make the armour gold" | run <asset> model --hero | run <asset> model --refine [512|1024|1536] [--faces N] [--refine-engine hi3d|d3v3] | run <asset> model --engine d3v3 [--res 1024|1536] [--faces N] [--detail off] [--paint off] | run <asset> model --retexture [512|1024|2048] | new-move "a person does a cartwheel" [--seconds 4] [--engine unimate [--strength 6] [--seconds 2..6]] | image generate|edit|inpaint|compose|extend|upscale|cutout|redraw "…" [--turbo] [--size WxH] [--batch N] [--source FILE|asset] [--marks m.png] [--mask m.png] [--pictures a,b,…] [--extend L,T,R,B] [--transparent cutout|qwen] [--scale 2|4] [--crop] [--into asset] [--lora FILE:K] | image extract "dog, ball"|--everything|--at X,Y [--not X,Y] --source FILE|asset [--list] [--pick 1,3] [--complete] [--background [--behind "…"]] [--turbo] | image words "…" [--pictures a,b] | image describe --source FILE | run <asset> picture --upscale 2 | run <asset> model --shape-steps 8 --texture-steps 8 --atlas 1024 | run <asset> model --cleanup watertight|pixal3d | run <asset> rig --any-shape [--body auto|four-legs|bird|fish|snake] | run <asset> back --side-tries 3 --all-tries [--own left=FILE] | use-side <asset> left 2 | delete <asset> [model 3] [--yes] | music generate "…" [--lyrics "…"|--lyrics-file F] [--seconds 30] [--language de] [--tries N] [--seed S] [--name "…"|--into asset] | music rename <asset> "…" | music finish <asset> [--version N] [--trim A,B] [--loop X] [--fade-in S] [--fade-out S] [--loudness -14] | music save <asset> out.wav [--bits 24] | music describe <asset|FILE> [--version N] | record new|list|show|edit|add|remove|move|again|suggest|make|cover|use-cover|save … | music generate "…" --record <id> [--blend] | music words "…" --record <id>|--artist | video generate "…" [--start P] [--end P] [--loop] [--seconds 5] [--shape 16:9] [--short 480|768] [--full] [--upscale] [--say "who|German:…"] [--sound "…"] [--music "…"] [--silent] [--lora F:K] [--tries N] [--into asset] | video refs "@1 walks into @2" --ref a.png --ref song.wav | video edit <asset> "…" [--version N] [--ref P] [--new-sound] [--short 480|768] [--full] | video extend <asset> "…" | video import FILE | video words "…" [--extend <asset>|--edit <asset>] | video describe <asset|FILE> [--version N] [--silent] | video upscale <asset> [--scale 1.6 | --to 1080|1440 [--redraw] | --quick [--to 1080|1440]] | video finish <asset> [--trim A,B] [--loop X] [--fade-in S] [--fade-out S] [--mute|--music F|--under F:0.4] [--loudness -14] | video save <asset> out.mp4|.webm|.wav|.png --sheet N|DIR | settings --video-encoder F | music words "…" [--vocals] [--seconds N] | music lyrics "…" [--theme "…"|--lyrics-file F] [--seconds N] [--language de] [--shorten|--extend] | change "what" --prompt "…" | change "what is off" --result <asset|FILE> [--version N] [--prompt "…"] [--kind picture|edit|music|lyrics|video|video-edit] [--wording NAME|artlab] | wording [list | show TASK [NAME]] | image|video|music words … --wording NAME|artlab | settings --audiocpp F | sets [list] | sets new|use|rename|delete image|video|music|helper NAME | sets file MODEL SET ROLE PATH|default|download|auto | sets recipe MODEL SET [--steps N --edit-steps N --guidance G --shift S --sigmas a,b,… --fast turbo|builtin|lora:F:K --fast-steps N --fast-guidance G --fast-shift S --fast-sigmas … --lora-dir D|none --reset] | image|video …|music generate … --set NAME | run <asset> rig animate --moves walk,run [--from model] | run <asset> back [--front mine|drawn] [--side left] | mirror <asset> left | times [--clear] | moves | delete-move <id> [--yes] | hide <asset>… | unhide <asset>… | list --hidden | --hidden <any command> | encrypt [on|off|password|recover] (passwords from the terminal or stdin) | labels <asset> [bone_5=Tail …] [--reset] | run <asset> cutout --whole | straighten <asset> [--x D --z D | --guess] | list
cargo test --workspace                                               # all tests; the first run compiles Bevy
cargo run --release -p artlab-geo --example gameready -- HIGH.glb OUTDIR NAME 8000 [--autoremesher PATH]
cargo run --release -p artlab-geo --example chamfer -- A B [POINTS] [--fit] [--write B.obj]   # surface distance (OBJ, GLB, D3F2)
cargo run --release -p artlab-geo --example unimate_cond -- COND.npy   # UniMate condition vs upstream
cargo run --release -p artlab-geo --example unimate_seams -- MODELS_DIR CACHE.f32 RIGGED.glb   # seams of a chained UniMate move
cmake -S crates/artlab-engines/engines/wtivo -B target/wtivo-dev -G Ninja && cmake --build target/wtivo-dev   # wtivo-cli (dev)
cargo fmt
```

## Gotchas

- Vulkan for everything artlab ships. ROCm 10.2 HIP now runs sd.cpp stably (10.1 crashed), not used by the product. Pixal3D needs `--no-fa` on RADV.
- zsh shell; don't `pkill -f` patterns that match your own command; `/tmp` is RAM.
- GUI screenshots headless: `kwin_wayland --virtual … --exit-with-session` + `ARTLAB_SCREENSHOT` (not Xvfb); `ARTLAB_WORKSPACE=image|views|model|game|paint|rig…` opens a workspace, `ARTLAB_OPEN=setup ARTLAB_SETUP=<page> [ARTLAB_SETUP_SET=<set>]` a Setup page (`ARTLAB_SETUP=instructions ARTLAB_SETUP_TASK=… ARTLAB_SETUP_OPEN=…`, `ARTLAB_HELPER_POPUP=wording|change|describe`), `ARTLAB_HIDDEN=1` with hidden assets shown, `ARTLAB_THEME=light|dark` the theme, `ARTLAB_POINTER="x,y;x,y!"` moves the pointer (`!` clicks, `*` right-clicks, `(` … `)` drags), `ARTLAB_TYPE="words"` types them and Enter (a tab: next field), `ARTLAB_MODE=image` the Image studio, `ARTLAB_MODE=music` the Music studio (`ARTLAB_MUSIC="…"`, `ARTLAB_PLAY=1 ARTLAB_VOLUME=0`), `ARTLAB_MODE=video` the Video studio (`ARTLAB_VIDEO="…"`, `ARTLAB_VIDEO_START`, `ARTLAB_TOOL=generate|references|edit|extend|finish`, `ARTLAB_PLAY=1`) (`ARTLAB_TOOL=generate|…`, `ARTLAB_EDIT="…"` with `ARTLAB_EDIT_MARKS` for Edit, `ARTLAB_INPAINT`, `ARTLAB_COMPOSE`, `ARTLAB_EXTEND`, `ARTLAB_EXTRACT`, `ARTLAB_FINISH` for the others, `ARTLAB_RUN=1` to run one try).
- The studio UI is one module per workspace in `crates/artlab-app/src/ws/` (3D), Setup in `crates/artlab-app/src/setup/`, the Image studio in `crates/artlab-app/src/image_studio/`, the Music studio in `crates/artlab-app/src/music_studio/`, the Video studio in `crates/artlab-app/src/video_studio/`, shared widgets and colours in `theme.rs`.
- More in `docs/development.md`.
