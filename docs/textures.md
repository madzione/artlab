# Textures with UltraTex

[UltraTex](https://github.com/yiboz2001/UltraTex) paints a model from its picture: base colour without baked-in light, and a metal/roughness map. artlab uses
it in two places: as the *Paint* part of every VecShape build ([model-and-refine.md](model-and-refine.md)), and as **Retexture**, which paints any model
again (`run <asset> model --retexture [512|1024|2048]`). The mesh and its UVs stay; the result is a new Model version.

## How it works

UltraTex is a pair of LoRAs on FLUX.2 [klein] base 9B, run by the stable-diffusion.cpp that ships with artlab.

1. **Six views.** artlab renders the model's normals from front, back, left, right, top and bottom, with the cameras the LoRAs were trained on
   (35.5° field of view), as one 3 × 2 picture.
2. **Two passes** of 25 steps: colour, then metal and roughness. The normal maps and the cut-out are the two reference pictures; the prompt is empty.
3. **Projection** (`artlab_geo::ultratex`): each texel takes the views that see it, weighted by how squarely they face it.
4. **What no view sees**, such as recesses, keeps the old paint on a Pixal3D model. A VecShape model has no old paint there, so the painted colours are
   spread into the gaps along the surface and blended (`ultratex::fill_unseen`). A VecShape model built with an older version keeps its hard-edged
   patches until it is retextured.

### Dropping the background

At 1024 per view the full input would be 53,000 tokens, most of them empty background. artlab's patch (`sd-token-drop.patch`) lets only tokens on the object
into the transformer, each with its original position, and a small script (`dgl/ultratex.dgl`) decodes view by view. That is how the model was trained,
and it brings the knight at 1024 down to about 9,000 tokens. At 512 the full input gave better colours, so nothing is dropped there.

### Sizes and times

| Pixels per view | Knight, both passes | Difference to the true colours of a demo object (0–255) |
|---|---|---|
| 512 | ~7 min | 17.7 |
| **1024** (default) | 3.5–6 min | 14.6 |
| 2048 | 45 min | 12.8 |

- A subject that fills more of its views takes longer: up to 27 minutes at 1024.
- At 2048 the maps become 4096². Above 38,000 tokens a 16 GB card can't hold a step, so artlab says so at once instead of failing after minutes.
- sd.cpp is run with `--offload-to-cpu --max-vram 10`: the 9.5 GB of weights leave too little room otherwise.

## Weights and licence

19.7 GB: the UltraTex LoRAs and decoder (MIT), FLUX.2 [klein] base 9B in Q8 (FLUX Non-Commercial License) and Qwen3-8B as text encoder (Apache-2.0).
On install the LoRAs are renamed for sd.cpp, which would otherwise load them and silently use nothing, and the decoder is put into the VAE.

The non-commercial licence covers the **model files**. Its §2(d) allows outputs to be used for any purpose, commercial included; running the model as a
revenue-generating service is not allowed, and §2(e) asks for a review of outputs before you distribute them. Setup shows the licence before the
download, and each model's record names it.

## Alternatives evaluated

| Alternative | Result |
|---|---|
| **Pixal3D's own paint** | fast, and what Pixal3D models start with. It bakes light into the colours; a brown-haired knight came out black-haired |
| **[MIKU](https://github.com/DreamTechAI/MIKU)** | the same base model with a 4-step variant, so sampling should take a quarter to a ninth of the time (estimated). Its weights are only on a Google Drive folder behind a sign-in, without a stated licence, and it has no 2048. Not built |
| **[SUPRA-Tex](https://github.com/Supra-3D/supra-tex)** | completes the texture in 3D, so there would be no unseen areas. It needs a new engine for a transformer of 2.1 billion parameters. Not built |
| **TRELLIS.2's texture stage on a given mesh** | would also bring skins to VecShape models; needs its shape encoder. Not built |
| **UltraTex on FLUX.2 klein 4B** | no such LoRA exists, and the 9B one doesn't fit |

## Known limits

- Colours come out slightly dark below 2048. Upstream trains and samples with a sparse attention that sd.cpp doesn't have, which is the likely reason.
- The text encoder is loaded twice per run, only to encode an empty prompt.
- Paint is the longest part of most VecShape builds.
