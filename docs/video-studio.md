# Video studio

Clips with picture and sound by **MiniMax H3**, an open model that draws both together: speech, effects and music. Six tools:

| Tool | Does | Command line |
|---|---|---|
| **Generate** | a clip from words, optionally between a start and an end picture | `video generate "…" [--start P] [--end P] [--loop]` |
| **References** | a clip with people, places, clips or voices you give it | `video refs "@1 walks into @2" --ref a.png --ref song.wav` |
| **Edit** | changes something in a clip and keeps the rest | `video edit <clip> "…"` |
| **Extend** | goes on where a clip ends | `video extend <clip> "…"` |
| **Films** | cohesive multi-shot films with shared look, `@cast`, multiple tracks and final render | `film new\|list\|show\|add-shot\|pin-ref\|generate\|render` |
| **Finish** | upscale, trim, loop, sound, save | `video upscale`, `finish`, `save` |

Clips have 24 frames a second. The short side is 480 (*Draft*) or 768 pixels (*Full size*), which is the size H3 was trained at.

## Before you use it: the licence

H3's Community License grants rights worldwide **except in the European Union, the United Kingdom, South Korea and the United States**, outputs included. There
you need a licence from MiniMax first ([application form](https://platform.minimax.io/h3-license)). It also says:

- MiniMax claims no rights over what you make, but it must not be used to improve another AI model.
- Machine-made content posted in public must be marked as such. artlab writes "AI-generated with MiniMax H3" into every file.
- A commercial product must show "MiniMax H3" in its interface, and above USD 20 M yearly revenue must ask first.
- Whoever offers a product that generates with H3 must bind its users to the use rules and keep safeguards.

Everything derived from H3, such as HyperFlow and the LoRAs, falls under the same licence. artlab contains no weights and names the terms in Setup before the
download. This is a summary, not legal advice.

## Generate

- **Spoken lines** have a speaker, a language and words. H3 speaks eleven languages steadily, German among them.
- **Sound** and **music** have fields of their own; **Silent** leaves the sound out.
- **Start and end picture.** The clip takes the picture's shape. The same picture at both ends gives a seamless loop. **Make video** on any picture of the other
  studios starts here.
- **Fast** (default) or **Full**. **Upscale** adds a second pass to 768p in the same run.
- **New video or New version.** *New version* fills the form from the clip in the player.
- **LoRAs** and own model files are set per model set ([setup-and-models.md](setup-and-models.md)). LoRAs made for full H3 don't fit HyperFlow, which Fast uses;
  the form says so.

H3 was trained on prompts in a labelled form with shots, soundscape and music. artlab writes that form from the fields, and *Improve wording* writes it from a
plain idea.

### Fast is HyperFlow H3 Flash

[HyperFlow H3 Flash](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash) is a smaller H3 that needs 6 steps. Seven ways were rated blind on four prompts,
1 to 5, at 864 × 480 and 5 seconds:

| Way | Mean score | Time |
|---|---|---|
| H3, 30 steps (*Full*) | 4.25 | 9.5 min |
| pi-H3 1.5, 4 steps | 4.00 on three prompts | 2 min |
| **HyperFlow, 6 steps** (*Fast*) | **3.75** | **2 min** |
| HyperFlow, 4 steps | 3.00 | 1.5 min |
| PDMD LoRA, 4 steps | 3.00 | 3–5.5 min |
| lightx2v LoRA, 4 steps | 2.75 | 2.2 min |
| lightx2v Turbo LoRA, 8 steps | 2.00 | 3.7 min |

HyperFlow was never the best and never weak. pi-H3 had wrong sound in two of three clips and takes no start picture.

## References

Up to nine pictures, three clips and three sounds, named in the sentence as `@name` (a click on the name puts it in at the cursor): the same character in a
new scene, a voice, a song. A 5-second clip with a clip and a voice as references took about 10 minutes.

## Edit

"The fox is replaced by a grey wolf" keeps the place, the light, the camera and the steps. H3 needs a prompt form of its own for this; in the form used by
References the same wish gave a new scene. The clip's sound is copied back bit for bit, or made new.

- **Name what has to go.** "Make it autumn" left the snow; "all the snow is gone" removed it.
- **Restyling a whole clip doesn't work**: a hand-painted look hardly changed anything in three runs.
- Clips up to 15 s, 768p up to about 5 s. A 4-second edit takes about 8 minutes.

## Extend

The clip's last frame becomes the start picture, and the words say that the same shot goes on. The sounds are joined with short fades. A line spoken across the
join would break.

sd.cpp's own way, carrying the last frames as latents, made H3 cut to a new shot in all six tests.

## Films

A film brings many generated clips together into one longer, cohesive video (`film new|list|show|add-shot|pin-ref|add-track|add-clip|generate|render`).

- **Film look & cast.** One shared visual look is joined onto every shot's wording, and pictures, clips or voices pinned under `@references` stay one click away across the whole film.
- **Per-shot generation controls.** Each shot on `V1` chooses how it is generated: **Text only**, **Start / End frame** (anchoring directly to the previous shot's last frame, the next shot's first frame, or a Gallery still), **With `@references`** (using the film's pinned `@cast` or `@prev_shot`), or **Continue shot** (a seamless single-take extension from the previous shot's final frame). Queued planned shots extract chained anchor frames as each preceding shot finishes. Every take of a shot stays selectable in place.
- **Multiple video and audio tracks with grouping.** `V1` holds the main story shots with clickable cut/crossfade/fade joins; `V2` (and additional `+ Video` tracks) holds cutaways and titles; `A1–A3` (and additional `+ Audio` tracks) holds clip audio, ambience/SFX and Music studio scores with full-length real audio waveforms, source-end indicators and magnetic end-snapping when trimming or resizing, per-track visibility, Mute, Solo, Lock and volume faders, plus per-clip gain, fades, pan and auto-ducking. Tracks can be organized into named track groups (with shared Mute/Hide and Lock controls), and clips across tracks can be grouped or ungrouped (`Ctrl+G` / `Ctrl+Shift+G`). Video clips with sound automatically place their audio line on an audio track grouped with the video clip so they move, trim and delete together until ungrouped for independent J/L-cuts.
- **Render final video.** FFmpeg composites all visible video tracks and mixes active audio tracks (with optional LUFS loudness normalization) to MP4 (H.264 / H.265) or WebM (VP9), optionally keeping each rendered cut as a version on the film asset.

## Finish

### Quick upscale

**Quick** doubles the size with [RelayVSR](https://github.com/kopperx/RelayVSR) (Apache-2.0, 5.3 GB) and keeps the clip exactly. It needs no H3, so it works on
any imported clip.

| Clip | Result | Time |
|---|---|---|
| 4 s at 768p | 2560 × 1440 | 2.3 min |
| 10 s at 480p | 1728 × 960 | 1.9 min |
| 15 s at 768p | 1920 × 1088 | 9.4 min |

RelayVSR draws every 15th frame with a large model and the rest with a small one. Upstream's template draws each of those frames twice with different noise, which
shows as a pop. artlab draws it once and puts the clip's own coarse colours back (`dgl/quick-upscale.dgl`).

### Redrawing in 1080p and 1440p

For 768p clips [Open-H3-Regenerate-2K](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K) (12.5 GB) redraws the clip larger:
**Keep the take** starts late in the schedule and keeps every house and window; **Redraw details** starts earlier and invents new ones. A 5-second clip takes about
30 minutes at 1080p and 85 at 1440p. Smaller clips can be drawn again by a factor of 1.2 to 2.

### The rest

Trim, a cross-faded loop, fades, music in place of or under the sound, even loudness, and saving as MP4, WebM, WAV, single frames or a sprite sheet. FFmpeg does
this in seconds.

## Engine

`sd-cli` of stable-diffusion.cpp on Vulkan, one run per clip, and FFmpeg for everything around it. Both come with artlab. Clips can be imported; they are kept
as H.264 at 24 frames a second.

- **Memory:** the card is nearly full during a run (15 GB), with up to 28 GB of RAM. The GPU does one job at a time.
- **Long GPU jobs.** The Linux driver resets the card when one job runs over two seconds, and attention over a 768p clip did. artlab splits it so that each
  job takes about half a second (`video::attn_budget`), which costs 6 %.
- **Player.** FFmpeg decodes frames at the size on screen, and the picture follows the sound's clock.

| Download | Size | Licence |
|---|---|---|
| H3 core: transformer Q4, text encoder, video and audio decoders | 35.5 GB | MiniMax H3; the encoder (Qwen3-VL 32B) Apache-2.0 |
| HyperFlow H3 Flash (*Fast*) | 18.3 GB | MiniMax H3 |
| Reference transformer (*References*, *Edit* at full quality) | 11.4 GB | MiniMax H3 |
| RelayVSR (*Quick*) | 5.3 GB | Apache-2.0 |
| Latent upscaler, Regenerate-2K | 0.7 and 12.5 GB | Apache-2.0; MiniMax H3 |

## Alternatives evaluated

### Models

| Model | Result |
|---|---|
| **LTX-2.5** | sound, licensed worldwide, runs in sd.cpp; clearly below H3 in public rankings, and with a content policy of its own |
| **Wan 2.2** | Apache-2.0 and many LoRAs, but silent and a year older |
| **Kandinsky 6.0** | MIT, with sound; would need an engine of its own |
| **HunyuanVideo 1.5** | its licence excludes the EU, the UK and South Korea |

### Engines and speed

| Alternative | Result |
|---|---|
| **[h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan)** | reported 1.6 to 2.5 times faster per step, but needs 128 to 206 GB of its own files |
| **sd.cpp on ROCm with SageAttention** | a 768p step in 42 s instead of 75, but decoding five times slower. Sampling on ROCm and decoding on Vulkan made a whole run 1.5 times faster. Needs a ROCm installation, so it isn't part of artlab |
| **[tela](https://github.com/sfumato-ai/tela)** | NVIDIA only |
| **[AnyFlow 2.0](https://github.com/NVlabs/AnyFlow)** | 4 steps for References too; sd.cpp can't load it yet |
| **MoE Experts**, **DWD-UltraFrame**, **Singularity V3** | ComfyUI only, or worse at keeping references |
| **Sol VAE** | no faster than the normal decoder on Vulkan |

### Upscalers

| Alternative | Result |
|---|---|
| **[SeedVR2](https://github.com/IceClear/SeedVR2)** 3B | a little sharper than RelayVSR, about 20 minutes for 5 s, shifts colours |
| **[TaoMate-RefVSR](https://github.com/TaoLiveAIGC/TaoMate-RefVSR)** | 480p straight to 1440p; no commercial use |
| **[Kandinsky ImageSR](https://github.com/kandinskylab/kandinsky-image-sr)** | for single pictures; would flicker |
| **Regenerate-2K-IC** | keeps faces and lettering closer, costs more; not tried |

## Known limits

- H3 makes quiet scenes very quiet. The player shows "quiet sound", and Finish can raise it.
- Fast smears legs and fur in motion a little; Full doesn't.
- An edit of a 15-second clip at 480p takes hours.
- H3 leaves a faint line along the frame's edge, and upscaling makes it a little clearer.
