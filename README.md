# artlab

A local AI desktop studio for making game assets and media on your own machine: **3D models, images, music and video**. Written in Rust, with
C++ engines on Vulkan. No Python, no cloud. Built on and for AMD graphics cards.

![Juniper the fox flies the mail over the Windward Isles](docs/images/banner.webp)

![Juniper, a fox sky courier, running on a new skeleton in the 3D studio](docs/images/hero.webp)

Everything shown here was made in artlab, on one PC, starting from a few sentences about a fox who flies the mail between floating
islands.

## 3D: from a sentence to a game character

<table>
<tr>
<td width="34%"><img src="docs/images/fox-turn.webp" alt="The fox turning round, complete from every side"></td>
<td>

**One image in, a whole model out.** The fox was drawn from a sentence and built from that one front view; the
model worked out the back by itself.

- **Build** from one image or from four views, up to a million triangles with colour, metal and roughness maps
- **Game-ready:** clean quads or triangles, baked maps, LODs, real height in metres
- **Rig and moves:** a skeleton for people, animals and other shapes, 31 preset moves, and new ones from a sentence
- **Prop sheets:** nine props from one drawing, split into nine models
- **Paint:** a brush, fixing a spot, painting anew, and skins (on models built by Pixal3D)

</td>
</tr>
</table>

| ![A cloud drake built from one image](docs/images/model.webp) | ![The drake's skeleton, wings and tail included](docs/images/rig.webp) |
|---|---|
| One image → 3D model | A skeleton for any shape: wings, tail and four legs |
| ![Nine props from one drawing](docs/images/props.webp) | ![The hover-scooter as a clean quad mesh](docs/images/game.webp) |
| A prop sheet, split into nine models | Game-ready: quads, LODs, baked maps |
| ![The fox in a second skin](docs/images/paint.webp) | ![A floating island with a lighthouse](docs/images/island.webp) |
| Skins: the same model in other colours | Scenery, too |

## Image: draw, combine, change

![Compose: the fox, the harbour and the drake become one scene](docs/images/compose.webp)

*Compose* puts up to ten images into one scene and keeps the characters who they are. *Generate* also letters posters and covers, and can be guided by a rough sketch drawn right on the canvas. *Edit*
follows marks drawn on the image, *Inpaint* redraws a painted area, *Extend* adds what is outside the frame, *Extract* takes persons,
animals and objects out as images of their own, and *Finish* upscales or cuts out.

| ![A travel poster with lettering](docs/images/generate.webp) | ![An edit steered by a drawn circle and arrow](docs/images/edit.webp) |
|---|---|
| Generate, lettering included | Edit: the airship and the lit lamp came from a circle, an arrow and one sentence |
| ![Sketch-to-image: a rough drawing on the sketch pad](docs/images/sketch.webp) | ![The result: the airship, cottage and lighthouse painted from the sketch](docs/images/sketch-result.webp) |
| Sketch to image: block out the layout on the pad … | … and let Qwen-Image 2.1 paint it in |
| ![Inpaint: a painted area on the dock and a sentence](docs/images/inpaint.webp) | ![The result: a cat asleep on two trunks under a lamp](docs/images/inpaint-result.webp) |
| Inpaint: paint an area, say what goes there … | … and only that area changes |
| ![Extract: the fox, the drake and the parcels found by name and outlined](docs/images/extract.webp) | ![The result: three transparent images and the empty dock](docs/images/extract-result.webp) |
| Extract: name things, click them, or have everything found … | … and each becomes an image of its own, the empty scene too |

## Music: songs and whole records

![An album with cover, five songs and one artist style](docs/images/record.webp)

Songs with vocals or instrumentals up to 10 minutes, in one artist style per single, EP or album. The prompt helper suggests songs and writes the
lyrics, the Image studio draws the cover, *Separate* splits any song or audio file into six stems plus an instrumental, *Voice* designs new reusable
voices or converts a song's singing voice and mixes it back with the accompaniment, and *Finish* trims, loops without a seam and sets the loudness.

| ![Six-stem separation: vocals, drums, bass, guitar, piano and other stems](docs/images/separate.webp) | ![Voice designer and singing voice conversion with saved voices and stems](docs/images/voice.webp) |
|---|---|
| Separate: six stems in one pass, playable and ready to remix | Voice: design a singer from words, or convert a song's vocals |

## Video: clips with sound

<p align="center"><img src="docs/images/flight.webp" width="100%" alt="The fox flies the hover-scooter through the clouds into the sunset"></p>

*The image from the top of this page, set in motion.* Clips are made from words, from a start or end image, or from references: characters, places, sounds. With speech, ambience and music; edit, extend,
upscale and finish the clips afterwards, or cut them together into multi-shot *Films* with a shared look, pinned cast references, multiple video and audio tracks and a final render.

| ![A clip made from an image, with a spoken line](docs/images/video.webp) | ![A clip made from two references](docs/images/references.webp) |
|---|---|
| An image starts to move, and speaks | References: this drake, that lighthouse |

![Films: a multi-shot Windward Isles film with pinned cast, transitions and multi-track audio](docs/images/film.webp)

*Films:* chain generated shots with a shared look and `@cast`, layer cutaways, clip sound and Music studio scores on a multi-track timeline, and render to MP4 or WebM.

## In every studio

| ![Change wording: say what is off and the helper rewrites the prompt](docs/images/change.webp) | ![The light theme](docs/images/light.webp) |
|---|---|
| A local language model improves wording, and looks at the result to change it | Dark, light, or as the system |

- **Nothing leaves your machine.** No account, no cloud; hidden assets can be encrypted with a password.
- **Every try is kept** as a version, with the words and settings that made it — split versions into assets of their own, move them between assets, or merge assets together.
- **Time estimates** come from your own past runs.
- **Everything also works from the command line.**

**Status:** built for and tested on one machine (RX 9070, 16 GB). Each [document](docs/README.md) names the known limits of its part.

## Install

You need an x86-64 Linux with glibc 2.36 or newer (Debian 12, Ubuntu 24.04, Fedora 38 and later), a CPU with AVX2 and a
graphics driver with Vulkan (Mesa RADV on AMD). Encrypting hidden assets also needs the package `fuse3`.

Every engine comes with artlab. Only the models are downloaded, and only when you press their button in Setup, which shows source, size and
licence first. One needs a step of your own: Direct3D-V3's image encoder needs access granted by Meta (without it
Pixal3D builds the models).

From a release archive:

```sh
tar xf artlab-0.2.0-linux-x86_64.tar.zst
cd artlab-0.2.0-linux-x86_64
./artlab                 # run it from here, or
./install.sh             # install it into ~/.local, with a menu entry
```

From the source, with podman (or docker) as the only tool you need:

```sh
./install.sh             # builds artlab and all its engines in a container, then installs them
packaging/build.sh       # only builds: dist/artlab-<version>-linux-x86_64.tar.zst
```

## Develop

```sh
packaging/build.sh engines          # once, and after changing an engine: dist/engines, which cargo's builds use
cargo build --release -p artlab     # needs Rust 1.90+
./target/release/artlab             # opens the studio
./target/release/artlab --help      # the same steps from the command line
```

## Engines (native C++, included, run as child processes)

| Engine | Does |
|--------|------|
| [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) | images and edits (Qwen-Image 2.1, FLUX.2 klein), textures (UltraTex), video with sound (MiniMax H3) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | the prompt helper; describing images, clips and songs |
| d3v3.cpp (artlab's port) | one image → 3D and finer detail ([VecShape and Direct3D-V3](docs/model-and-refine.md)) |
| [pixal3d.cpp](https://github.com/raven38/pixal3d.cpp) | four views → 3D, prop sheets, skins; cut-outs with artlab's BEN3 port |
| hi3d.cpp, lato2.cpp, unimate.cpp (artlab's ports) | finer detail ([Hi3D](docs/model-and-refine.md#hi3d)), game-ready triangles ([LATO.2](docs/game-ready.md#triangles-with-lato2)), moves for any skeleton ([UniMate](docs/rig-and-moves.md#any-shape)) |
| wtivo-cli (artlab's port, GPL-3.0) | watertight clean-up |
| [AutoRemesher](https://github.com/huxingyi/autoremesher) | game-ready quads |
| [skin-tokens.cpp](https://github.com/localai-org/skin-tokens.cpp), [kimodo.cpp](https://github.com/localai-org/kimodo.cpp) | rig; new moves for humanoids from a sentence |
| [sam3.cpp](https://github.com/PABannier/sam3.cpp) | finds persons and objects in an image, to take them out ([SAM 3](docs/image-studio.md#extract)) |
| [audio.cpp](https://github.com/0xShug0/audio.cpp) | music (ACE Music V1 Flash), six-stem separation (BS-RoFormer-SW), voice design (Qwen3-TTS) and singing voice conversion (SoulX-Singer) |

Unwrapping uses vendored [xatlas](https://github.com/jpcy/xatlas); remeshing, baking, retargeting, loops and loudness are Rust. Also part of artlab:
[FFmpeg](https://ffmpeg.org) (GPL as built, a separate program) for video and sound files, and
[gocryptfs](https://github.com/rfjakob/gocryptfs) (MIT), which encrypts hidden assets.

## Docs

**[docs/](docs/README.md)** explains each part: what it does, how it works, what was measured, and which alternatives were tried.

| Topic | Docs |
|-----|---------|
| 3D | [images for 3D](docs/images-for-3d.md) · [four views](docs/four-views.md) · [model and refine](docs/model-and-refine.md) · [textures](docs/textures.md) · [watertight clean-up](docs/watertight.md) · [props and painting](docs/props-and-painting.md) · [game-ready](docs/game-ready.md) · [rig and moves](docs/rig-and-moves.md) |
| Image, Music, Video | [Image studio](docs/image-studio.md) · [Music studio](docs/music-studio.md) · [Video studio](docs/video-studio.md) · [prompt helper](docs/prompt-helper.md) |
| The program | [interface](docs/studio-ui.md) · [Setup and model sets](docs/setup-and-models.md) · [hidden assets](docs/hidden-assets.md) |
| For developers | [architecture](docs/architecture.md) · [engines and packaging](docs/engines-and-packaging.md) · [development](docs/development.md) |

## Licences

artlab is Apache-2.0. It includes some material from other projects, listed in [NOTICE](NOTICE). One folder is not Apache-2.0 throughout:
the Hi3D port in `crates/artlab-engines/engines/hi3d` contains Hi3D code, which stays under the
[Hi3D Open License Agreement](crates/artlab-engines/engines/hi3d/LICENSE). Engines run as programs of their own under their own licences.
Models are not part of artlab: you download them yourself, under the terms Setup shows.

Music by [ACE Music](https://acemusic.ai): the Music studio runs ACE Music v1 Flash (ACE Music v1 Flash Community License)
through audio.cpp. The licence claims no rights in the music made with it, and asks that it isn't used to train other AI models.
