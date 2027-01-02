# Image studio

Everything Qwen-Image 2.1 can do with pictures, in eight tools and a board view. It shares the gallery, the queue for the GPU and the library with the other
studios; **Make 3D** sends any picture to the 3D studio.

| Tool | Does | Command line |
|---|---|---|
| **Generate** | text, sketch, or saved art style to pictures: seven shapes, about 1 or 4 megapixels, transparent backgrounds | `image generate "…" [--sketch s.png] [--style S]` |
| **Edit** | changes a picture by a sentence, and by marks drawn on it | `image edit "…" --source P [--marks m.png]` |
| **Inpaint** | redraws only a painted area | `image inpaint "…" --source P --mask m.png` |
| **Compose** | up to ten pictures into one | `image compose "@knight in @tavern" --pictures a,b` |
| **Extend** | draws past the edges, or zooms out | `image extend --source P --extend L,T,R,B` |
| **[Extract](#extract)** | makes a picture of each person, animal or object in a picture | `image extract "dog, ball" --source P` |
| **[Styles](#art-styles)** | reusable art style library with generated or imported reference images | `style create`, `import`, `add-ref`, `list` |
| **Finish** | enlarges, cuts out, saves a copy | `image upscale`, `cutout`, `redraw` |

## Working with it

- **Versions.** Every result is a new version of the same picture; nothing is overwritten. A version picked in the strip becomes the one the tool works on, and
  the marks or masks stay when the size is the same. Versions can be split into pictures of their own or moved between pictures, and separate pictures merged into
  one ([studio-ui.md](studio-ui.md#merging-and-splitting)).
- **A 3D asset's own picture is never changed** here. The first edit of one makes a new picture. Its own picture is changed in 3D › Picture.
- **Leave out** is a field of its own. At guidance 1 and with Fast, the model has no negative pass, so the field is switched off.
- **LoRAs** from the model folder can be switched on in Generate, Edit, Inpaint and Compose, each with a strength.
- **Boards** are labels: one picture can be on several. Pictures come in by a button or by dropping them on the window.
- **Improve wording**, **Change wording** and **Describe a picture** come from the prompt helper ([prompt-helper.md](prompt-helper.md)).

### Generate from a sketch

In Generate, **Guide with a sketch** opens a drawing pad on the canvas with a pen, straight line, box, circle (outline or filled), eraser, ten colours, undo/redo and a **Sketch · Result · Split** view once a picture is drawn. An existing sketch or line drawing can also be loaded from a file or the Library and drawn over.

**Loose · Balanced · Close** (`--sketch-follow`) sets how tightly Qwen-Image 2.1 follows the sketch's layout and shapes: **Close** sends the crisp sketch at up to one megapixel, **Balanced** softens it lightly at 512², and **Loose** blurs it into rough massing at 256². The original sketch is kept beside each generated version (`picture-N.sketch.png` and `.sketch.json`), so **New version** brings it back for another pass.

### Art styles

**Styles** ships a bundled starter library of eighteen curated visual styles with pre-generated reference images (`assets/styles/`), ready to pick immediately without setup: *Modern Anime*, *3D Animated Film*, *2D Classic Animation*, *Fantasy Concept Art*, *Gouache Storybook*, *Watercolor Wash*, *Oil Impasto*, *Cyberpunk Neon*, *Cinematic 35mm Film*, *Ukiyo-e Woodblock*, *Charcoal & Ink*, *Retro Risograph*, *Art Nouveau Poster*, *Cel-Shaded Anime*, *Noir Graphic Novel*, *Isometric Pixel Art*, *Clay Diorama*, and *Low-Poly Stylized*. Custom user styles live in `<library>/styles/<id>/` (or inside the encrypted vault when created while hidden assets are shown). Each style holds a visual description (medium, brushwork, palette, lighting, texture), category, optional leave-out words, notes, and **one to four reference images** with provenance records.

- **Visual style browser.** Clicking the **Art style** card in **Generate**, **Compose**, **Edit**, or **3D › Picture** opens a visual thumbnail grid filtered by *All · My styles · Starter* and category (*Illustration*, *Painting*, *Comic & Anime*, *Print & Ink*, *Retro & 3D*, *Photo & Film*). On the command line, `--style NAME` and `--style-follow subtle|balanced|strong` work on `image generate`, `image compose`, `image edit`, and `create`.
- **Create, customize or import.** Create a custom style with 1 showcase reference image by default (up to 4) using Qwen-Image 2.1 (`artlab style create "…" [--refs 1..4]`), duplicate any bundled starter style to customize it (**Customize** / `artlab style duplicate`), or import 1–4 existing files or Library pictures without GPU (`artlab style import …`, or right-click any picture in the Gallery → **Save as art style…**). Existing custom styles can be renamed, edited, expanded (`artlab style add-ref`), regenerated in place (`--replace N`), or trimmed (`artlab style remove-ref`).
- **Extract style from a picture.** In **Styles**, **Extract style from picture…** (`artlab style describe <picture>`) asks the prompt helper (or Qwen3-VL) to describe strictly the visual style traits (medium, brushwork, linework, palette, lighting, texture) while ignoring the picture's subject.
- **How style transfer runs.** **Subtle · Balanced · Strong** (`--style-follow`) sets both the style-transfer wording and, in **Generate**, the VAE reference pixel budget (`192²` · `256²` · `384²` per reference, capped within `3 × 512²` total across all references). Keeping reference pixels compact lets Qwen-Image 2.1 transfer medium, brushwork, palette and lighting while discarding the reference image's layout. In **Edit** and **Compose**, whenever the style has a visual description (all bundled starters and generated/extracted styles), artlab keeps the edited/composed picture(s) at full resolution and applies the style through restyle wording and leave-out words instead of passing a 512² style image beside `picture 1` (preventing style-reference objects from being composited into the edited scene); **Edit** also allows leaving the change sentence empty to restyle the picture directly. The style directive and traits are placed at the start of the prompt sent to Qwen-Image 2.1 (and reinforced at the end) so long prompts don't drown out the chosen medium. When an art style is selected, **Improve wording** (`image words --style NAME`) and **Change wording** write a **style-neutral** scene description (subject, pose, setting, framing, colours and lighting direction with no camera, photographic, or medium wording baked in), so you can switch freely between any art styles without re-running *Improve wording*; if you already improved a prompt before picking a style, a one-time **Make wording style-neutral** link directly under the style bar strips the baked-in medium words once for all styles. A style combines cleanly with **Guide with a sketch** (picture 1 is the sketch; pictures 2..N are the style references), **Leave out** merges style and prompt negative words at generation time without leaking into the version's saved *Leave out* box, and **New version** / **More like this** restore the style from the picture's provenance record. In **3D › Picture**, Qwen-Image 2.1 reads the style reference image(s) directly while FLUX.2 klein applies the style's visual description and leave-out words.

### Edit with marks

Circles, arrows, a free pen and short notes in red, green or blue are drawn into the picture the model sees, and the sentence can name them: "replace the
candle in the red circle". artlab adds a request to remove the marks. By default everything outside the marked area is put back exactly, because an
edit otherwise changes the whole picture's tone.

Up to nine more pictures can be borrowed from: "put the hat from picture 2 on her". Picture 1 is the one being edited. A click on a borrowed picture, or on
its chip under the sentence, puts its name in at the cursor.

### Inpaint

Masks are painted with a brush, an eraser, a lasso or a box; a picture can have several, with names. *Subject* and *Background* come from the cut-out model in
under a second. The model sees the picture with the area greyed out. So **describe what goes there**, not what to remove: naming the old thing
brings it back.

### Compose

Each picture has a short name to use in the sentence, such as `@knight`; a click on its chip puts it in at the cursor. All references together get the pixels
of three at 512², whatever their number: with three at 1024² each the model's cache no longer fit, a run took 625 s instead of 131 s, and the result was
worse.

### Extend

The picture is set into a larger frame and the new border is drawn at full strength, with the original as a small reference. That keeps the tone; without the
reference a brightness step showed at both edges. An empty sentence continues the scene with the words that first drew it. At most 2048 × 2048.

### Finish

- **Upscale** two or four times with Real-ESRGAN in seconds, or **Redraw details** with Qwen-Image (about 4½ minutes for 2048²).
- **Cut out** with BEN3 (sharp, under a second) or with Qwen-Image itself, for hair, glass and smoke. The latter needs the subject named.
- **Save a copy** as PNG, WebP or JPEG, with the words and the seed in the file.

## Extract

Every person, animal or object of a picture becomes a transparent picture of its own. The source stays as it is. The new pictures go on its boards.

What to take out is said in one of three ways:

| | On the command line | Finds | Time |
|---|---|---|---|
| **Words** | `"dog, ball"` | every instance of each name | 1 to 2 s |
| **Click** | `--at X,Y`, more `--at` and `--not` | the thing there; Shift-click adds a missed part, right-click takes a part away | 1 to 2 s |
| **Everything** | `--everything` | what the prompt helper names; not what takes less than 0.4 % of the picture, and at most eight of a kind | about 8 s |

What is found is outlined on the picture and listed, each thing in its colour. A tick in the list, or a click on the thing, leaves it out or takes it back; the × takes it off the list. A
double-click on a name changes it: the new picture is called that, and *complete* and *background* go by it. A new search by words replaces what words found;
clicked things stay. On the command line `--list` only shows what is found, `--pick 1,3` takes some of it.

After a run the new pictures lie side by side in place of the canvas. **Save all…** writes them into a folder as PNG and never over a file that is there;
**Compose with them** puts the newest version of each into Compose, the background first, because it gives the shape. A new picture opened from there can be
the next one to take something out of.

A click is ambiguous: a man is also his shirt. The model gives up to three readings, and the biggest is nearly always the whole thing. It is taken unless its
score is under 0.3. *Whole · Smaller · Smallest* picks another; on the command line they follow in the list.

### How it works

1. [SAM 3](https://github.com/facebookresearch/sam3) finds the things. It runs in `sam3-cli`, artlab's front end to
   [sam3.cpp](https://github.com/PABannier/sam3.cpp) with a Vulkan backend (`artlab_engines::sam3`). One run reads the picture once and answers all questions.
2. Things found under two names count once, by how much their masks overlap.
3. SAM 3's masks have 288 × 288 cells whatever the picture's size, too coarse for an outline. So each thing is cropped and [BEN3](images-for-3d.md#cut-out)
   draws its outline, down to single hairs. SAM 3 decides what belongs to the thing: where both sides are solid, as with a ball in a dog's mouth, its own
   line stays, smoothed (`artlab_geo::extract`). Without BEN3 that is so everywhere.
4. The old background's colour is taken out of the soft rim.

### Complete and background

Both are off by default and drawn by Qwen-Image 2.1's Edit. The studio draws them Fast where the set in use can; on the command line that is `--turbo`.

- **Complete hidden parts** (`--complete`) draws what was covered or cut off, as a second version of each picture. **It is invented.** The first version stays as the picture had it.
  The model sees the thing on plain grey, enlarged to about one megapixel, with room for what is missing: 0.3 of its longer side, and a whole one where the
  picture's edge cut it off. It is asked for the whole thing by its name, so a name that says more ("knight in leather armour") gives closer clothes.
- **Background without them** (`--background`) adds the scene without the things. They are outlined in red and named in the sentence, and the prompt helper describes what lies behind them
  (or you do, with `--behind "…"`). Only the places of the things and their shadows are taken from the result, in the picture's own tones: the model
  redraws the whole picture a little greener or harder, which made the new part stand out as a patch.

### Measured

On an RX 9070, with photos of 2.6 to 3.8 thousand pixels:

| | |
|---|---|
| Load SAM 3 | 0.6 to 1.1 s |
| Read a picture | 0.4 to 0.6 s |
| A name, a click | 0.15 s, 0.01 s |
| Cut out one thing | about 0.7 s |
| Complete one, Fast | 13 to 17 s |
| Background, Fast | about 25 s, with the helper's look |

## Engine

`sd-server` of stable-diffusion.cpp stays loaded between runs and tells artlab its progress, live previews and results over a local port
(`artlab_engines::sd_server`). It is stopped before any other GPU job and after ten idle minutes. The 3D steps run `sd-cli` once per job instead.

A cancel stops at the end of a step; after eight seconds artlab ends the server.

### Times at about one megapixel

| | Steps | Time |
|---|---|---|
| Generate, Standard | 20 | 112 s |
| Generate, **Fast** (Turbo) | 8 | 30 s |
| Edit, Standard | 12 | 91–97 s |
| Edit, Fast | 8 | 47 s |
| Inpaint | 12 | 91 s |
| Compose, three pictures | 20 | 132 s |
| Extend, 1024² to 1824 × 1024 | 20 | 240 s |
| Generate at 2048² | 20 | 12 min |

These were measured with an earlier build of the engine; most tools are now two to three times as fast. The studio shows an estimate from your own last
runs.

## Weights

| | Size | Licence |
|---|---|---|
| Qwen-Image 2.1: diffusion model, VAE, Qwen3-VL 8B with its vision projector | 14.1 GB | Qwen Research License on the files (Qwen3-VL: Apache-2.0); pictures are not covered |
| Turbo (optional) | 7.3 GB | the same |
| TAEQI2.1, sharp live previews (optional) | 31 MB | MIT |
| SAM 3, for Extract (optional) | 1.8 GB | SAM License: commercial use allowed; bans military, nuclear, espionage and weapons uses |

Turbo is not a lesser picture. For a short sentence it drew a well-lit scene where the base model, with the same seed, drew an almost black one: the base model
wants long descriptions.

## Alternatives evaluated

| Alternative | Result |
|---|---|
| **A process per picture** (`sd-cli`) | works, but loads the model for every try and can't show previews as data |
| **FLUX.2 klein** | draws and edits for the 3D studio when Qwen-Image is missing; this studio is built around what Qwen-Image can do |
| **Inpaint with the unchanged picture as reference** | the reference wins and nothing changes |
| **Inpaint with the mask as a second picture** | twice the time, and it changed everything |
| **Inpaint with no reference** | a stray half object |
| **Extend with the greyed frame as reference** | the grey was copied into the picture |
| **Two-pass 1K to 2K** in Generate | only 22 % faster than drawing at 2K |
| **Transparency by Qwen-Image** as default | a real alpha channel, but soft edges. BEN3 is the default |
| **Extract with the prompt helper's boxes** | the names are right, the boxes too loose to cut by |
| **Extract with SAM 3's masks alone** | steps along the outline, and hair is lost |
| **Extract with a colour-guided filter** for the outline | tore fur and dark clothes on large photos |
| **Background by Inpaint** | left the masked shapes white |
| **Background from a picture with grey holes** | filled one hole well, and turned the other two into grey dogs |
| **Background with Standard** | a flat green smear on a lawn that Fast filled with grass |
| **"Remove the fox with a satchel"** | removed the satchel and kept the fox; now only "the fox" is said |
| **"Remove everything inside the outlines"** | removed the outlines and kept the things: they have to be named |
| **Complete on a small, tight picture** | a man of 130 × 480 pixels behind others got half a chest: the new parts stopped at the old outline |
| **Complete with "draw only the missing parts"** of a "cut-out" | no arm and no legs where there was little room, and a purple background that left a halo |
| **Style transfer at 512² reference pixels or with portrait/framed/landscape references** | Qwen-Image 2.1 locked onto reference portraits (copying hair/species onto new characters), foreground frames/signs (window borders, vertical neon signs), or full landscapes/roads; `256²` Balanced reference pixels + explicit new-composition wording + self-contained unframed still-life/material showcase subjects eliminated identity and layout leakage across all eighteen starter styles |
| **Sending a 512² style reference image beside picture 1 in Edit** | Qwen-Image 2.1 treated the two 512² references as a multi-image composite, pasting objects from the style image into the edited photo (e.g. a wooden sailboat in a knight's hand, or a willow and bridge into a street) or replacing picture 1 altogether; keeping picture 1 at native resolution and driving Edit/Compose restyling through the style's visual description eliminated leakage completely (falling back to image refs only for description-less imported styles) |
| **4×4 shuffled texture-mosaic swatches for style transfer** | broke object leakage on some styles, but Qwen-Image 2.1's 2D VAE positional alignment copied the 4×4 grid lines onto Ukiyo-e and Art Nouveau results |
| **ControlNets, layers** | none exist for Qwen-Image 2.1 |

## Known limits

- Edits through the reference path come back a little over-sharpened. Guidance doesn't change that.
- Inpaint and Extend have no Fast mode, and Extend no LoRAs.
- Seamless tiling is a switch of the whole server in sd.cpp, so it isn't offered.
- Inpaint's masks can't be made by clicking an object; Extract's things can.
- In a lawn or other fine texture, the emptied background is smoother than what is around it.
- What a figure wears or carries can be missing: "fox" left out the satchel, "fox with a satchel" brought it.
- A thing cut in two by something in front of it is one picture with a gap; *complete* closes it.
- *Complete* redraws the whole thing, so small details of the visible part can change. Of clothes that hardly show, it guesses the rest: a man in armour cut
  off at the chest got a suit.
- *Complete* is weaker with Standard than Fast: thin arms and feet cut off, in 35 s instead of 13 to 17.
