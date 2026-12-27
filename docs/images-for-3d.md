# Images for 3D

A 3D model in artlab starts from a picture: drawn from a sentence, or your own. This page covers drawing it, cutting it out, changing part
of it with the brush, and *Pixel Match*, which later puts the picture's own pixels back onto the finished model. Drawing the other sides
has a page of its own: [four-views.md](four-views.md). The Image studio does much more with the same model: [image-studio.md](image-studio.md).

All times are from an RX 9070 (16 GB) on Vulkan.

## The picture models

| Model | Used for | Files | Licence of the weights |
|---|---|---|---|
| **Qwen-Image 2.1** (default) | pictures and edits | downloaded in Setup, 14.1 GB, or your own | Qwen Research License: the model files are for research and non-commercial use; what you draw with them is yours |
| **FLUX.2 [klein] 4B** | the fallback, or by choice | downloaded in Setup, 8.9 GB | Apache-2.0 |

Both run in stable-diffusion.cpp. Pictures and edits each have their own choice in Setup › Defaults, and a picture can be drawn with the
other model from its card. When Qwen-Image 2.1 is chosen but its files aren't found, FLUX.2 klein draws and the record says why.

Qwen-Image 2.1 needs four files: the diffusion model, the text encoder (Qwen3-VL 8B), its vision projector (for edits only) and the VAE.
Setup downloads Comfy-Org's int8 diffusion model and VAE, and Qwen's own GGUFs of Qwen3-VL. For a fine-tune, make a set of your own: its
files are found in your model folders by their role (`catalog::QwenImageFiles::find_roles`), because fine-tunes are named differently. How sets of files
work: [setup-and-models.md](setup-and-models.md).

### Steps and guidance

| | Steps / guidance | Time at 1024² | Why |
|---|---|---|---|
| Picture, Qwen-Image 2.1 | 20 / 4.0 | 108 s | with 12 steps (68 s) armour came out soft and plain |
| Edit, Qwen-Image 2.1 | 12 / 4.0 | 97 s | looked the same as 20 / 6.0 (144 s): the reference picture holds the detail |
| Picture, FLUX.2 klein | 4 (8 when the picture is the end product) / 1.0 | 7 s | the model is distilled |

About 25 s of each Qwen run is loading and reading the reference. No offloading flag is needed on 16 GB: sd.cpp keeps the diffusion model
in VRAM (6.9 GB) and stages the text encoder and the VAE.

### Wording

Create adds a fixed wording per goal to your description, for example the A-pose and the plain background for a character. The wordings,
the tips and the words that tend to cause trouble are in `assets/prompt_recipes.json`; the prompts for the back, the sides and the straight
front are in `crates/artlab-core/src/recipes.rs`. Two rules held up in every test:

- **Don't name parts** in the prompt for a drawn back: naming a part summons it, even on subjects that have none.
- **Say what you want**, not what you don't want.

## Cut-out

[BEN3](https://github.com/PramaLLC/BEN3) removes the background. artlab runs its own C++ port, built into `trellis-cli`
(`crates/artlab-engines/engines/ben3`, `--bg-removal ben3`):

- a DINOv3 ViT-B/16 encoder and a DPT head make three candidate mattes at 1024², and a small score head picks one;
- `ben3.pth` (465 MB, MIT; the encoder comes from DINOv3, so the DINOv3 License applies too) is converted to a 216 MB GGUF on install;
- one cut-out takes 0.4–0.5 s.

The port was compared with BEN3's own online demo on a public photo: the mean difference of the mattes is 0.03 %, all of it on edges.

A picture that already has transparency is kept as it is. **Keep the whole picture** (`cutout --whole`) skips the cut-out, for scenes or when
a cut-out fails; it adds a one-pixel clear border, because Pixal3D refuses a picture without alpha.

## The brush

Paint over part of the picture and say what should be there; only that area is redrawn (`artlab brush <asset> --mask m.png "…"`).

1. The stroke is grown by 6 px and becomes the mask.
2. The model gets the picture with that area filled grey as a reference. Shown the old pixels, FLUX.2 klein redrew them whatever the words said.
3. Only the stroke area, feathered by 3 px, is pasted back onto the original, so the rest stays byte for byte the same.

The result is a new version of the picture. It works on the back picture as well.

## Pixel Match

Every picture-to-3D model *redraws* its picture, so small exact things such as lettering and faces come back as lookalikes. Pixel Match
projects the real picture onto the finished model through the camera the model was built with, and keeps the model's own paint only where no
picture looks. It is part of Game-ready, on by default, and changes the base colour only.

How it works (`artlab_geo::pixel_match`, `artlab_geo::view_align`):

- **Cameras.** Every model keeps `model.svviews/`: the pictures and `transforms.json` with their cameras (NeRF convention, 20° field of view).
  Camera space is `(x, −z, y)` of the upright model. Painting happens before Game-ready applies height and pivot.
- **Alignment.** First the picture is scaled (0.97–1.03) and shifted (±6 px at 768 px width) until its outline fits the model's best; then small
  patches of 25 × 25 px are matched by normalised cross-correlation and nudge the picture by at most 6 px.
- **Trust.** Each texel gets a weight: is it visible from the camera, does it face it, how far is it from the outline, from inner depth
  edges and from the cut-out's edge.
- **Blend.** The model's own paint is first matched in colour to the picture around it (a screened Laplacian over the mesh), then blended by
  the trust. Several views add up.
- **Normal map.** Where the picture paints, it brings its own shading, so the baked normal map fades to flat there. Otherwise faces look carved.

The Game-ready report lists each view's outline fit, its matches and the share of trusted texels. It takes 3–5 s per LOD.

## Alternatives evaluated

| Alternative | Result |
|---|---|
| **FLUX.2 klein for edits** | seconds instead of 1.5 minutes, but its backs change size and pose, and its sides disagree with the front in 3D ([four-views.md](four-views.md)). Kept as the fallback |
| **BiRefNet** for cut-outs | the first engine. On 12 pictures BEN3 was as good or better on each: no grey rim around hair and shoulders, crisper edges, 0.4 s instead of 9 s, 216 MB instead of 883 MB |
| **BRIA RMBG-2.0** | non-commercial weights |
| **Dense optical flow** for Pixel Match's alignment | unreliable on cloth and skin; patch matching is used instead |

## Known limits

- Pixel Match: fading at inner edges can darken deep eye sockets or speckle layered hair, and a turned head can make the nudge place a
  feature twice. The switches exist in `pixel_match::Settings`, not in the form.
- Cut-outs are made at 1024² and scaled back up, which leaves slight stair-steps on long smooth edges at full zoom.
- The cut-out itself can't be brushed.
