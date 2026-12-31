# Engines and packaging

The heavy work runs in thirteen C++ engines. Each is a program of its own that artlab starts, reads and stops. They are built from pinned commits, ship with
artlab and run on Vulkan. Only models are downloaded.

## The engines

| Engine | Does | Licence | More |
|---|---|---|---|
| [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), patched | pictures, edits, upscaling, textures, video | MIT | [images for 3D](images-for-3d.md), [image](image-studio.md), [video](video-studio.md) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp), patched | the prompt helper | MIT | [prompt helper](prompt-helper.md) |
| [pixal3d.cpp](https://github.com/raven38/pixal3d.cpp), patched | four views → 3D, prop sheets, skins, cut-outs | MIT | [model](model-and-refine.md#pixal3d) |
| d3v3.cpp, artlab's port | one picture → 3D, Refine | Apache-2.0; the models' code MIT | [model](model-and-refine.md#vecshape--direct3d-v3) |
| hi3d.cpp, artlab's port | Refine's other choice | Apache-2.0; ported Hi3D code under the Hi3D Open License 1.0 | [refine](model-and-refine.md#refine-detail) |
| lato2.cpp, artlab's port | triangles | Apache-2.0; LATO.2 is MIT | [game-ready](game-ready.md#triangles-with-lato2) |
| [AutoRemesher](https://github.com/huxingyi/autoremesher) | quads | MIT, on Qt 5 (LGPL-3.0) | [game-ready](game-ready.md) |
| wtivo-cli, artlab's port | watertight clean-up | GPL-3.0-or-later as built, through CGAL | [watertight](watertight.md) |
| [skin-tokens.cpp](https://github.com/localai-org/skin-tokens.cpp) | rig | Apache-2.0 | [rig](rig-and-moves.md) |
| [kimodo.cpp](https://github.com/localai-org/kimodo.cpp) | moves for humanoids | Apache-2.0 | [moves](rig-and-moves.md#new-moves-from-a-sentence) |
| unimate.cpp, artlab's port | moves for any skeleton | Apache-2.0; UniMate is MIT | [moves](rig-and-moves.md#any-shape) |
| [sam3.cpp](https://github.com/PABannier/sam3.cpp), patched for Vulkan, with a front end of artlab's | finds things in a picture | MIT | [image](image-studio.md#extract) |
| [audio.cpp](https://github.com/0xShug0/audio.cpp) | music, stem separation, voice design and singing voice conversion | Apache-2.0 | [music](music-studio.md) |

[FFmpeg](https://ffmpeg.org) (GPL as built, with x264) and [gocryptfs](https://github.com/rfjakob/gocryptfs) (MIT) are built and shipped the same way.

The recipes are in `crates/artlab-engines/src/catalog.rs`: repository, commit, patches, files of ours and build steps. The ports lie in
`crates/artlab-engines/engines/`, the patches in `patches/`, scripts for sd.cpp in `dgl/`.

### Why separate programs

- A driver crash or a full card ends the engine, not the studio.
- The card's memory is free as soon as an engine ends. Two large models don't fit on 16 GB.
- Cancel is a kill.
- The engines use three different versions of ggml, whose symbols would clash in one process.
- wtivo-cli and FFmpeg are GPL. As separate programs they don't change artlab's own licence.

## Building

```sh
packaging/build.sh                         # everything: dist/artlab-<version>-linux-x86_64.tar.zst
packaging/build.sh engines [--only id,id]  # only the engines, into dist/engines, which cargo's builds use
packaging/build.sh sources                 # companion GPL/LGPL/MPL source archive for a binary release
```

It needs podman or docker. The container is Debian 12, so the result runs with glibc 2.36 and newer.

1. `crates/artlab-engines/examples/build_engines.rs` runs the catalogue's recipes, so there is one source of truth.
2. It adds portable flags (AVX2, no `-march=native`), copies needed libraries beside each program, collects the licences (including full `/usr/share/common-licenses/*` texts and static/header-only container licences) and writes `SOURCES.md` with exact Debian 12 package versions.
3. `crates/artlab-engines/examples/third_party_licenses.rs` writes `THIRD_PARTY_LICENSES.txt` for the `artlab` executable (embedded fonts, vendored xatlas, and every statically linked Rust crate).
4. An engine whose recipe hasn't changed is skipped. The recipe's checksum covers the patches and our source files.

| | |
|---|---|
| Archive | 259 MB, 1.2 GB unpacked, mostly Vulkan shaders |
| First build | about 45 minutes on a six-core CPU |
| After a change | that engine only |
| Needed to run | an x86-64 CPU with AVX2, a Vulkan driver, glibc 2.36, ALSA, udev |

All programs start in clean Debian 12, Ubuntu 24.04 and Fedora 42 containers. GPU runs were only made on an RX 9070 (Mesa RADV).

**Things to know when changing the build:**

- **Shader compiler:** ggml leaves out what an old `glslc` doesn't know, without an error, and the engine is only slower. The container builds a current shaderc.
- **libstdc++ stays the system's.** The Vulkan driver loads into the same process and needs the newer one.
- **Random numbers:** GCC 16 draws `std::normal_distribution` differently from GCC 12. An engine built outside the container can give another result for the same seed.

## Finding engines and models

Engines are looked for in `$ARTLAB_ENGINES`, then `engines/` beside the program, then `dist/engines` for a program built by cargo. *Setup › Engines* can name
programs of your own instead, except where artlab needs its patches.

Models: see [setup-and-models.md](setup-and-models.md).

## Patches to sd.cpp

One build does pictures, textures and video. Two patches: `sd-token-drop.patch` leaves empty background out of UltraTex's runs ([textures.md](textures.md)), and
`sd-reference-pixels.patch` sets the size of reference pictures. UltraTex and the video upscalers are scripts in sd.cpp's own language (`dgl/`), not patches.

The decoder's direct convolutions are switched on explicitly. sd.cpp chooses by a very short probe that falls either way on this card, and the wrong
choice takes 10 to 15 s instead of 1 to 2.

## Licences when passing artlab on

- Every licence text goes into the archive: `THIRD_PARTY_LICENSES.txt` covers the `artlab` executable (embedded Fira Sans and egui default fonts, Phosphor Icons, vendored xatlas, and all statically linked Rust crates including MPL-2.0 source pointers), and each engine's `licences/` folder holds its upstream, static/header-only, Debian `copyright`, and referenced `common-*` full licence texts.
- **GPL, LGPL and MPL parts** (wtivo-cli with CGAL and OpenVDB, FFmpeg with x264, `libgomp.so.1`, Qt 5, GMP, GLib, Graphite2, AutoRemesher/Eigen, and `option-ext`) need their exact corresponding source offered alongside a binary release. `SOURCES.md` names every commit and exact Debian 12 source package version, and `packaging/build.sh sources` builds the companion `dist/artlab-<version>-copyleft-sources.tar.zst` archive to upload beside the binary tarball.
- **Hi3D** asks for its agreement, its notice and its use policy to be passed on ([NOTICE](../NOTICE)).
- Model weights are never part of a release. Licences on weights cover the files; what you make with them follows each model's own terms.
- **ACE Music** asks any product that uses it to show a link to acemusic.ai, in the program and in the README
  ([music](music-studio.md#the-licence-of-ace-music-v1-flash)).
- **MiniMax H3** has terms for whoever offers a product that generates with it ([video](video-studio.md#before-you-use-it-the-licence)).

## Alternatives evaluated

| Alternative | Result |
|---|---|
| **ROCm (HIP)** | version 10.1 crashed in its runtime on the test machine. 10.2 runs sd.cpp stably, and SageAttention makes a 768p video step 1.8 times faster, but decoding is five times slower and users would need ROCm installed |
| **Linking the engines into artlab** | clashing ggml versions, GPL for the whole program, a crash takes the studio down |
| **Embedding them in one file** | 1 GB that unpacks itself, nothing gained over an archive |
| **Building engines on the user's machine** | needs compilers, Qt, OpenVDB and CGAL. This is how it first worked |
| **Upstream's prebuilt releases** | need a newer glibc, or lack a program or patch artlab needs |
| **ONNX Runtime, candle, burn** | the models already run in ggml |
| **AppImage** | the archive runs from where it is unpacked; may still be useful |
| **Python and PyTorch** | what most of these models are published for. Avoided on purpose |
