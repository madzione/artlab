# The studio's interface

One window with four studios, **3D | Image | Music | Video**, that share a gallery, the queue for the GPU and Setup.

```
┌ top bar: logo · 3D | Image | Music | Video · asset · pipeline strip (3D) · GPU queue · bell · Setup ┐
│ rail   │ tool panel            │ viewer, canvas or player                  │ Gallery | Versions     │
│ tools  │ basics, Advanced,     │ versions strip below                      │ search, boards, cards  │
│        │ run button with time  │                                           │                        │
```

In 3D the rail holds the workspaces **Create, Picture, Views, Model, Game-ready, Paint, Rig & moves**. The pipeline strip shows which step is done, current or out
of date, and opens it.

![The model workspace](images/model.webp)

## Principles

- **Every result is a new version.** A run button says what it makes and that the others are kept.
- **Out of date is shown, not fixed behind your back.** Each version records what it was made from (`artlab_core::provenance`), so a rig made from an older
  model says so.
- **Deleting goes to the desktop's trash**, and warns when something was made from the version.
- **Nothing is faked.** A control without a working backend isn't there.
- **Simple first.** *Create* takes a description or picture, a quality and "how far", and runs the whole chain. The workspaces have the detail.

## Merging and splitting

Pictures, songs and videos can be reorganized without regenerating them:

- **Split a version.** Right-click any version in the Versions strip or tab to **Make vN its own picture/song/video**, or right-click a card in the Gallery for
  **Split versions…** to move chosen versions into one new asset or split every version into its own (`artlab split <asset> <versions> [--name "…"] [--all]`).
- **Move a version.** Right-click a version and pick **Move vN to another…** to transfer it into an existing asset of the same kind (`artlab split <asset> <versions> --into <target>`).
- **Merge assets.** Right-click a card in the Gallery for **Merge into…** or **Merge with…** to combine one or more assets of the same kind into one asset's
  versions (`artlab merge <target> <sources>…`). Boards combine, provenance paths and Music records update to follow the moved versions, and merging any hidden
  asset hides the merged result too.

## Start over

Every tool's header has **Start over**: it empties what was typed, picked and drawn and restores the defaults. The arrow beside it does one half, *Clear the
inputs* or *Reset the settings*, and brings back the last one. It never touches anything made. Defaults are those of the model set in use.

A new form field belongs in its form's `start_over`; a new tool in `crates/artlab-app/src/fresh.rs`.

## Run times

Every run button shows how long it will take. The estimate comes from your own runs: each finished one adds a line to `timings.jsonl` beside the settings, with
the model, the settings that decide the time, and the size. Prompts, names and seeds are never written.

artlab uses the first of these that has runs, at most the last 30:

1. the same model, settings and size;
2. the same model and settings at other sizes, scaled by artlab's formula;
3. the same model with other settings, scaled;
4. the formula alone.

It takes a median in which a run's weight halves every five runs, so one slow run doesn't spoil the number and a faster engine shows soon. An updated engine counts
as a new one. `artlab times` lists them, `--clear` forgets them.

A new setting that changes a run's time belongs in `crates/artlab-pipeline/src/steps/timing.rs`, which the runner and the forms share.

## Look

- **Theme:** System, Dark or Light (*Setup › Defaults*). System asks the desktop through the XDG portal and follows changes.
- **Colours** are tokens in `theme.rs`, one palette each for dark and light, with a test for contrast. What lies over a picture uses `theme::OVER`, the same in both.
- **Translucent colours:** bevy_egui blends in linear light, so half-transparent light colours turn grey. `theme::faded` and `theme::shade` correct that.
- **Font:** Fira Sans (OFL), icons from Phosphor. Chinese, Japanese, Korean, Arabic and other scripts use the system's fonts; without one, boxes show and the
  log names the script.
- **Smallest window:** 1280 × 680.

### Drawing changing textures

bevy_egui draws nothing for one frame after a texture changes. Anything redrawn while on screen, such as a brush stroke, a video frame or a live preview,
must write into a texture that isn't shown yet and switch to it a frame later. `mask_overlay.rs` and `video_studio/frames.rs` do this.

## Code

| Part | Where (`crates/artlab-app/src`) |
|---|---|
| Shell, top bar, viewer tools | `ui.rs` |
| Colours, fonts, shared widgets | `theme.rs` |
| 3D workspaces | `ws/` |
| Image, Music, Video | `image_studio/`, `music_studio/`, `video_studio/` |
| Setup | `setup/` |
| Gallery of all studios | `gallery.rs` |

## Alternatives evaluated

| Alternative | Result |
|---|---|
| **One long column of steps** | the first version; workspaces replaced it once every step had options |
| **Fixed time estimates** | wrong after each engine update |
| **A plain average of past runs** | one run beside a game would have spoiled it for weeks |
| **An own bar of actions under a picture** | repeated the rail and pushed the versions away |

[architecture.md](architecture.md) has the choice of Bevy and egui.
