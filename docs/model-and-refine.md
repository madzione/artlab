# From a picture to a 3D model

The Model step turns a cut-out picture into a textured model of up to a million triangles. Two engines build models, and two can add finer
detail to a model that already exists. All of them run on Vulkan as child processes, and all times are from an RX 9070 with 16 GB.

| Engine | Job | Input |
|---|---|---|
| **VecShape + Direct3D-V3**, painted by UltraTex (default) | build | one picture of one subject |
| **Pixal3D** | build | one or four pictures, prop sheets; the quick choice |
| **Direct3D-V3** (default) | refine | any model plus the picture |
| **Hi3D v1.0** | refine | any model plus the picture |

While the default engine or its weights are missing, Pixal3D builds and Hi3D refines. Both choices are in Setup › Defaults, in the Model workspace,
and on the command line (`--engine`, `--refine-engine`).

## VecShape + Direct3D-V3

[VecShape](https://github.com/DreamTechAI/VecShape) and [Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3) (both MIT) are two models made for
each other. `d3v3.cpp` is artlab's own C++/GGML port of both (`crates/artlab-engines/engines/d3v3`), with two programs, `vecshape-cli` and
`d3v3-cli`.

### The chain

1. **VecShape** makes a closed, coarse mesh from the cut-out: a transformer of 3.8 billion parameters over 4,096 latent tokens, 50 steps, then a
   decoder evaluated on a 512 grid. The picture goes in with red and blue swapped, as upstream's own chain does; a bowl of soup came out flat
   otherwise.
2. **A normal map of the picture** is drawn by Qwen-Image 2.1 with upstream's prompt (about 100 s). Direct3D-V3 reads this instead of the colour
   picture, because it takes painted things for relief: eyes became rings with a pit. Without Qwen-Image it reads the colour picture.
3. **Direct3D-V3** builds the fine geometry on a thin shell around the coarse surface, in stages of 512, 1024 and, for *High*, 1536. Pieces under
   0.5 % of the faces are dropped, and the result is simplified to 1 M faces (`--faces`).
4. **Placing.** VecShape doesn't say which camera it assumed, and it turns subjects to face the front. artlab searches scale, position and turn until
   the model's outline matches the picture's (`artlab_geo::picture_fit`). From an overlap of 0.8 the camera is saved, so Pixel Match works as on any
   model.
5. **UVs** by xatlas on a 4096² atlas, in groups of at most 20,000 faces so that all CPU threads work.
6. **Paint** by UltraTex, from six sides ([textures.md](textures.md)).

### The switches

| Switch | On (default) | Off |
|---|---|---|
| **Refine detail** (`--detail`) | the normal map and Direct3D-V3 | VecShape's own shape on a 512 grid |
| **Paint** (`--paint`) | UltraTex | a grey model, to be painted later with Retexture |

With both off, a build is a quick grey draft in three to four minutes. That is what Create's *Draft* does.

### Time

At 1024, all on: 10 to 50 minutes, depending on how much of the picture the subject fills. A knight:

| VecShape | Normal map | Direct3D-V3 | Placing, UVs | Paint | Total |
|---|---|---|---|---|---|
| 131 s | 99 s | 214 s | ~1 min | 336 s | 14 min |

At 1536 the last stage alone takes 13 minutes for the knight and up to an hour for bulky models. The card holds at most 180,000 tokens; bulkier models
are scaled down inside the grid until they fit.

### What such a model can't do

*Quick finish* and *Skins* need Pixal3D's own data and say so. Prop sheets stay with Pixal3D: VecShape makes one subject and pushed nine props together
into one scene.

### Weights

VecShape (17.4 GB) and Direct3D-V3 1.1 (18.3 GB) are downloaded in full precision, converted to f16 GGUF and the originals deleted; about 18 GB stays.
Direct3D-V3's picture encoder, DINOv3 ViT-H+/16 (3.4 GB, DINOv3 License), is **gated**: you ask Meta for access on its Hugging Face page and put the
two files into the folder Setup names.

VecShape's upstream code contains two speed-ups adapted from Tencent's FlashVDM, whose licence grants nothing in the EU, the UK or South Korea.
artlab's port uses neither: it attends to all keys, which is exact, and has its own coarse-to-fine grid.

## Pixal3D

[Pixal3D](https://github.com/TencentARC/Pixal3D) runs in [pixal3d.cpp](https://github.com/raven38/pixal3d.cpp) (MIT) with artlab's patches. It makes
shape and paint in one run, from one picture or from four ([four-views.md](four-views.md)), and saves its raw decode and its shape for Quick
finish and Skins. The clean-up after it has a page of its own: [watertight.md](watertight.md).

### 3D detail

The size of the 3D grid, not of the picture: *Standard* (1024) or *High* (1536, the default), and anything between in steps of 16.

| Subject | Grid | Tokens | Engine | Clean-up |
|---|---|---|---|---|
| Knight | 1024 | 4,528 | 62 s | 68 s |
| Knight | 1536 | 11,364 | 156 s | 141 s |
| Treasure chest (bulky) | 1024 | 13,585 | 195 s | 141 s |
| Treasure chest | 1536 | 31,583 | 770 s | 292 s |

At 1536 eyes, rivets and edges are clearly crisper. Over 49,152 tokens the grid steps down by itself, never below 1024, and the Model card says
"built at N". There is no 512 grid: Pixal3D has no texture model for it.

**Advanced** has the shape and texture steps (12 each), the atlas size and the structure guidance. The guidance is 10 instead of the engine's 7.5,
which can drop a sword blade.

### Flash attention is off

ggml's flash attention gives fragments instead of a model on RADV, so artlab always passes `--no-fa`. The fault is in the cooperative-matrix path of
ggml-vulkan and was still there in ggml 0.20.2. With working flash attention a build would take less than half the time (23 s instead of 59 s).

## Refine detail

Refine makes a new Model version with finer geometry from the model on screen and the cut-out. It works on every model.

1. The engine builds new geometry around the model's surface, at the model's own detail unless you pick another grid. A coarser grid than the model's
   loses relief, and the studio warns about it.
2. The result comes back centred and scaled, so it is fitted onto the old model by closest points (`artlab_geo::refine::fit_into`; the error
   is about 0.1 % of the size).
3. It gets new UVs and the old model's paint, baked at the old texture's size. Relief that is new has no paint of its own; *Retexture* fixes that.

| | Direct3D-V3 | Hi3D |
|---|---|---|
| 512 | 2–3 min | 1–3 min |
| 1024 | 6–14 min | 4–21 min |
| 1536 | 19–62 min | 20–40 min |
| Reads | the normal map, else the picture | the picture |
| Strength | follows the picture closely: belts, buckles, collars, smiles | works without gated files |
| Weakness | digs into the surface where the model disagrees with the picture | ragged seams; thin walls become stacked sheets |

Faces: 1 M by default, 400k or 2 M under Advanced.

### Hi3D

[Hi3D v1.0](https://github.com/hi3d-official/Hi3Dv1.0) runs in `hi3d-cli`, artlab's port (`crates/artlab-engines/engines/hi3d`): two flow transformers, a
point-transformer decoder and FlexiCubes, conditioned on DINOv2 and CLIP. Compared with the official code in an online demo, the results at 512 match
down to the grain on wooden planks.

- It runs **one pass at the target grid**, not upstream's ladder of 512, 1024, 1536. The ladder put terraces on smooth skin.
- The decoder keeps its features in RAM and works in pieces of a million points; at 1536 it peaks at 14 GB of VRAM.
- Licence: Hi3D Open License 1.0. Meshes made with it carry no duties. Commercial *products* that integrate it must show "Powered by Hi3D 1.0", and
  above 200,000 monthly users or USD 1 M monthly revenue a separate licence is needed.

### Unwrapping large meshes

Two problems in xatlas showed only on refined models, and artlab's wrapper (`artlab_xatlas::unwrap_grouped`) works around both:

- it ignores triangles below a fixed area, which on a million-face model were 10 % of them: single triangles in a wrong colour. The mesh is
  handed over at 1,000 units across;
- it lets the atlas grow when the charts don't fit. The wrapper packs again at a smaller scale until they do.

## Straighten

A picture taken from above gives a model that tips back. *Straighten* turns it, and its cameras with it, into a new version, so Pixel Match and all later
steps stay lined up (`straighten <asset> [--x D --z D | --guess]`).

## Alternatives evaluated

| Alternative | Result |
|---|---|
| **Pixal3D for single pictures** | in a blind comparison of nine models, VecShape + Direct3D-V3 was preferred 7 to 2. Pixal3D is three to ten times faster and stays a choice |
| **Colour picture or clay render for Direct3D-V3** | both left rings in the eyes; the normal map was best |
| **TRELLIS.2** | the base of Pixal3D; its encoders are described in [parts.md](parts.md) |
| **Fewer Pixal3D steps** (8 instead of 12) | 18 % faster, but a face visibly changed |
| **Euler for Hi3D** | half the time per pass, available in `hi3d-cli`, not used by artlab |

## Known limits

- Realistic faces keep a faint ring around the iris, even from the normal map.
- Direct3D-V3 only reshapes a shell around the coarse surface: a thin part the coarse mesh misses can't appear.
- Bulky models reach the token limit, so "1536" is effectively nearer 1200 for them.
- Hi3D: a bowl with thin walls came out with rings and speckle; at 1536 there are more loose bits than at 1024.
