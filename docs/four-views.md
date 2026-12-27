# Four views

The default engine builds a model from the front picture alone and invents the rest ([model-and-refine.md](model-and-refine.md)). When you want a
say in how the back and the sides look, artlab can draw them first and let **Pixal3D** build from four pictures. This page explains how the
views are drawn and checked. All of it is in the *Views* workspace, or `artlab run <asset> back`.

## What the step does

1. **A straight front.** Pixal3D's four cameras stand level around the subject, so the front must be a real front. The model redraws your picture
   "straight from its own front at eye level", and the two outlines are compared: at 0.85 or more your picture already is a front and stays in
   use (`views::MIN_FRONT_AGREEMENT`); below it the drawn front is used.
2. **Characters are drawn in a T-pose** and always built from that drawn front (see [below](#why-a-t-pose)).
3. **The back**, from the front in use.
4. **Left and right**, up to three tries each. The first try that clearly faces the asked way is kept, otherwise the best of the three.

Each picture has its own buttons: *Draw again*, *Mirror* for a side that faces the wrong way, *Use my picture* or *Use the drawn front*, and your
own picture in place of a drawn one (`--own left=FILE`). `--side-tries` and `--all-tries` keep more tries to choose from (`use-side`).

Qwen-Image 2.1 draws the views by default, FLUX.2 klein when it is chosen or Qwen-Image is missing. With Qwen-Image the whole step takes 7 to
11 minutes, with FLUX.2 klein one to three.

## The checks

Nobody wants to wait for a model built from pictures that contradict each other. These checks run before the build (`artlab_geo::views`):

| Check | How | When it fails |
|---|---|---|
| The back belongs to the front | two views half a turn apart have the same outline, mirrored. Below 0.8 (`MIN_OUTLINE_AGREEMENT`) they can't agree | the model is built from the front alone, and the Model card says why |
| The back isn't a second front | brightness correlation of the back with the front, 0.93 or more (`SECOND_FRONT`) | the same |
| A side faces the right way | in a profile, the half towards the subject's front shows the front picture's colours, the other half the back's; compared band by band (`facing_left`) | the card shows a warning; *Mirror* fixes it at once |

The facing check was right on 13 of 16 drawn sides, undecided on one and wrong on two (a dress that is the same all round). That is why the card
shows the sides instead of only trusting the number.

## The build

The four pictures are scaled to the front's height, placed on cameras at 0°, 90°, 180° and 270°, and built by Pixal3D's multi-view flows
(`trellis-cli --views`, an optional download of 5.9 GB, MIT). For busts cut off at the bottom edge the scale is searched so that hair line and
chin line up, because "the same height" would shrink the side heads. Pixel Match later paints from all four pictures
([images-for-3d.md](images-for-3d.md#pixel-match)).

## Why four views, and why they must agree

Pixal3D projects every point of its grid into every picture and **averages** what it finds there, without knowing what hides what. Two
consequences shaped this step:

- **Front and back alone fuse.** With two cameras on one axis, every point gets half its features from the front and half from the back. A visor turned
  into goggles and a rifle vanished. The multi-view weights were trained on four views, and the sides tell the model at which depth something sits.
- **Every disagreement ends up in the shape.** A nose that sits a little lower in the profile than in the front becomes a seam down the face.

### Why a T-pose

A character in an A-pose came out with **four arms**: the drawn ones, and a thin horizontal pair. A point beside the shoulder lands on the shoulder
in both side views and on background in front and back; averaged, it is half a body, and the model grows an arm from it. In a T-pose an arm really is
there, and all views agree.

### Prompts for the sides

"The same outline as in the reference" is right for a back and wrong for a side: it made the model draw the front again. What works is to keep only
the **height** and to say that the width is now the depth seen from the side (`recipes::SIDE_PROMPT`). A treasure chest went from "the
front again, lock and all" in most tries to six of six correct ends.

## A softmax bug on long inputs

Subjects with more than 16,384 tokens came out as scattered noise. ggml's Vulkan backend switches to a different, three-pass softmax for such long rows,
and that path gives garbage on RADV. artlab's patch (`pixal3d-ggml-vulkan-softmax.patch`) keeps the one-pass shader for every length. Without the patch
the log shows `HR slat … std=` in the thousands instead of 5 to 7.

## Alternatives evaluated

| Alternative | Result |
|---|---|
| **Front and back only** | fuses the two pictures, see above |
| **Rendering the sides from a single-view model** and redrawing the renders | agrees in 3D by construction, but takes twice as long, copies that model's flaws and loses the picture's style |
| **Multi-view generators** (Zero123++, MV-Adapter, Era3D) | Python and CUDA only, no native port |
| **Estimating the camera** of a picture that isn't a front | not needed: the drawn front solves it, and gives an upright model |
| **FLUX.2 klein for the views** | fast, but the views agree less in 3D; one in three sides faced the wrong way on a knight |

## Known limits

- A subtler second front, with only the lock repeated for example, passes the checks. Look at the back picture before building.
- "From above" pictures of flat things can get a back that shows the top again.
- For a prop, "front" is the model's choice: a shoe's front is its toe end.
- The facing threshold (0.25) was set on FLUX.2 klein's sides. Qwen-Image's correct sides sometimes score 0.22, which costs an extra try.
