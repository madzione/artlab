# Architecture

One Rust program. Without arguments it opens the studio, otherwise it is a command line that does the same things through the same code.

```
        studio (Bevy + egui)          command line (clap)
                    └──────────┬──────────┘
              Runner: one GPU job at a time, events
        ┌──────────────┬───────┴────────┬────────────────┐
     library        engines          geometry         settings,
  asset.json,   command lines,   meshes, baking,     model sets,
  versions,     progress, kill   rig, pictures       encryption
  provenance          │
                child processes: sd-cli, sd-server, llama-server, trellis-cli, …
```

## Crates

| Crate | Has |
|---|---|
| `artlab` | the program: the studio, else the command line (`cli.rs`, `record_cli.rs`) |
| `artlab-core` | settings, model sets, the library, records, provenance, plans and prompt recipes, run times, sound, encryption, trash |
| `artlab-engines` | the catalogue of engines and models, downloads, one module per engine with its command line and progress parser; `engines/`, `patches/`, `dgl/` |
| `artlab-geo` | GLB, meshes and textures, remeshing and baking, Pixel Match, four views, prop sheets, spot fixes, skins, rig and retargeting, pictures and masks |
| `artlab-pipeline` | the `Runner` with its queues, and every step in `steps/` |
| `artlab-app` | the studio, the only crate that knows Bevy ([studio-ui.md](studio-ui.md)) |
| `artlab-xatlas` | vendored [xatlas](https://github.com/jpcy/xatlas) with two bugs fixed |

## How a run works

1. A form or a command fills in options and queues a run.
2. The worker takes one GPU job at a time. FFmpeg and other short CPU work run beside it.
3. The step builds a command line, a plain function that can be tested without a GPU, and starts the engine.
4. The engine's output is parsed into progress. Cancel kills the engine's process group.
5. The result becomes a new version with a record: words, seed, settings, models with their licences, and checksums of what it was made from.

`sd-server` stays loaded between runs of the Image studio; every other engine runs once per job.

## On disk

| What | Where |
|---|---|
| Settings, run times | `~/.config/artlab/` |
| Library | the folder set in Setup; one folder per asset with `asset.json`, `picture-N.png`, `model-N/`, `gameready-N/`, `rig-N/`, … |
| Hidden assets | `.hidden/` in the library, encrypted once a password is set |
| Engines | `engines/` beside the program |
| Models | the Models folder set in Setup, one folder per download |

`asset.json` is the truth: nothing is guessed from file names. Saves go through `Library::modify`, which changes the record as it is on disk under one lock.

## Where new things belong

| New | Goes into |
|---|---|
| engine | a recipe in `artlab-engines/src/catalog.rs` ([engines-and-packaging.md](engines-and-packaging.md)) |
| setting that changes a run's time | `artlab-pipeline/src/steps/timing.rs` ([studio-ui.md](studio-ui.md#run-times)) |
| form field | `start_over` of its form, and `clear` in `hidden.rs` if it holds words or files |
| tool | `artlab-app/src/fresh.rs` |
| kind of run | `Shared::begin`, with the files it reads ([hidden-assets.md](hidden-assets.md#for-developers)) |
| list of assets in the studio | read `Studio::assets`, never `Library::list` |
| shared log or work file | `Library::logs` or `Library::words_work` |
| model file found by itself | by name in `Resolved::own_weights` ([setup-and-models.md](setup-and-models.md#my-models)) |
| colour | a token in `theme.rs`, in both palettes |

## Alternatives evaluated

| Alternative | Result |
|---|---|
| **egui with an own wgpu renderer** | lighter and faster to compile, but skinned animation, PBR and lighting would have to be written. Bevy has them. Everything outside `artlab-app` stays free of Bevy |
| **`three-d`** | no skeletal animation |
| **Rust bindings to the engines** (`diffusion-rs`) | see [why separate programs](engines-and-packaging.md#why-separate-programs) |
| **`gltf` crate** | artlab mostly edits buffers in place and has a small reader and writer of its own (`artlab_geo::glb`) |
| **`hf-hub`** | downloads are pinned files with checksums; plain HTTP is enough |
| **`meshopt` for LODs** | LODs are remeshed and baked again, which keeps their outline and texture |
| **Blender** | not needed for anything. Optional for looking at results |
