# Prompt helper

A language model on your own machine that writes and rewrites prompts in all studios. It is **Gemma 4 12B Heretic** in Q4 (7.6 GB with its vision file), run by
llama.cpp. Without it everything works; you write the prompts yourself.

| Button | Where | Does |
|---|---|---|
| **Improve wording** | Image, Music, Video | turns a short idea into the kind of prompt the model likes |
| **Change wording…** | under every prompt | changes one thing and keeps the rest word for word |
| **Describe a picture… / a video… / a song…** | Image, Video, Music | writes a prompt from something you have |
| **Extract style from picture…** | Image › Styles | extracts strictly the visual art style (medium, brushwork, palette, lighting, texture), ignoring the subject |
| **Write lyrics**, **Shorten**, **Extend** | Music | lyrics sized to the song's length |
| **Suggest songs…**, **Blend**, cover ideas | Records | see [music-studio.md](music-studio.md#records) |

Each answer replaces the text, with Undo. On the command line: `image|music|video words "…"`, `image|music|video describe`, `music lyrics`, `change`.

## How it runs

One `llama-server` per request, on the shared GPU queue, so it never competes with a drawing model for memory. A request takes 5 to 15 seconds, about three of
them for loading.

By default the helper answers **without thinking** (`enable_thinking: false`, 5–12 s across tasks on Gemma 4 12B Heretic). With thinking turned on and capped at 2 048 tokens on Gemma 4 12B Heretic, runs take 35–45 s: *Improve wording* hits Qwen's full 400–500-word target more reliably, while *Describe a picture*, *Change wording* and *Lyrics* show no clear gain — and because this Heretic revision was abliterated for non-thinking mode, enabling thinking can drop adult/nude terms from a brief, while unbounded thinking on *Describe a picture* (at temperature 0.4) can loop past four minutes. Each prompt-helper model set in *Setup › Prompt helper* (or `artlab sets recipe helper <set>`) has its own **Thinking & context** settings: **Thinking** (Off / On), **Effort** (`reasoning_effort`, left on *Model default* for models without effort levels such as Gemma 4, or set to `low`/`medium`/`high`/`xhigh` for always-thinking models such as Muse Glimmer 1.5), **Thinking budget** (`thinking_budget_tokens`: a token cap such as 2 048, or *Unlimited*), and **Context** (`-c`, default 16 384). When thinking is enabled, a finite thinking budget is added on top of each task's answer token limit (and *Unlimited* lifts `max_tokens` up to the context window) so thinking does not cut off the answer. Writing new lyrics runs at temperature 0.95 with a fresh random seed and a varied songwriting angle (while *Shorten* and *Extend* stay at 0.7); pressing *Write lyrics* again keeps your original theme and steers away from earlier drafts instead of echoing them.

For pictures it follows Qwen's own rewriting instructions (Qwen Research License), with artlab's additions: keep what was asked for, answer in the
language of the request, and spell edits out. When an **Art style** is selected in Image › Generate, Edit, or Compose (or `--style` is passed to `image words`), the helper writes a **style-neutral** scene description (stripping any photographic, camera, or medium words) so you can freely switch between art styles at generation time without re-running *Improve wording*. For video it writes the labelled form the video model was trained on.

## Change wording from the result

When a result made with the tool is open, *Change wording…* can look at it: "the art style isn't what I wanted". The helper gets the picture, frames of the clip, or
a description of the song, along with the prompt that made it.

It first writes what it **sees**, which words **caused** it and what you probably **wanted**, and only then the new prompt. All three are shown under the button, so
a wrong guess is visible. That order matters. Asked for a prompt alone, it guessed wrong in some tries; with the steps, a knight that should have been
a comic but came out as a photo was put right in six of six tries, with the camera-lens words that caused it gone.

`change "the style is off" --result <asset|FILE>`. A vague complaint about a result that matches its prompt gives it nothing to work with.

## Your own instructions

*Setup › Helper instructions* shows the instruction behind every task, and lets you write your own beside it. That is useful for a LoRA that wants tags instead of
sentences.

- An own instruction replaces artlab's; length, language and lyrics still reach the helper.
- It can be **linked to LoRA files**. *Automatic* then uses it when that LoRA is on.
- The menu beside *Improve wording* picks one by name (`--wording NAME`; `wording list` shows them).

They are kept in `settings.json` (`artlab_core::wording`).

## Describe a video

Eight to sixteen frames of the first 15 seconds and the sound go to the helper; about 10 s for a short clip.

Speech gets special care. From wind or surf the model makes speech up, a different sentence each time, so it is asked **twice** and only lines both answers share
are kept. In 48 answers that sorted every one correctly.

- With several speakers and cuts, check who says what.
- The music line is a guess from the picture.
- The camera's direction is often wrong.

## Describe a song

The helper can't hear music: of ten descriptions of instrumental pieces none was right, each in confident prose. So the
[ACE-Step Captioner](https://huggingface.co/dernet/acestep-captioner-GGUF) (MIT, 6.2 GB) listens instead; 4 to 7 s for up to three minutes.

llama.cpp runs the captioner's sound encoder over 30 s at once, while the original works in 2 s pieces; a slow piano nocturne became "frantic avant-garde
jazz". artlab builds llama.cpp with a small patch (`llama-qwen2a-encoder.patch`) that restores the pieces, and repeats short sounds to fill a window.
It leaves out tempo and key.

## Alternatives evaluated

### The helper

| Model | Result |
|---|---|
| **Muse Glimmer 1.5 30B (uncensored, IQ3_S)** | always-thinking model; works well as an alternative helper set with `Thinking: On`, `Effort: Low`, `Thinking budget: 2048`, `Context: 32768` (13–38 s across tasks: stronger *Describe a picture*, *Change wording*, *Video*, and *Lyrics*, and stays uncensored; `Effort: Medium` takes 23–98 s for modest extra detail). Larger (~13.5 GB) than Gemma 4 12B |
| **Qwen-Image 2.1 PE rewriters** (Qwen3.5-VL 9B) | made for this, for pictures only. Slower because they think, and they quietly changed requests they didn't like |
| **Gemma 4 12B, other uncensored versions** | same base, less documented or still refusing |
| **Qwen3.5 9B, uncensored** | weaker at lyrics |
| **Qwen3-VL 8B** | already on disk as Qwen-Image's text encoder; describes pictures when the helper is missing |
| **Mistral Small 3.2 24B** | fills the card |

An uncensored version was chosen because an art tool shouldn't rewrite a brief behind your back.

### Listening to music

| Model | Result |
|---|---|
| **Gemma 4's own ear** | hears speech and sung words, not instruments |
| **Music Flamingo** | runs in llama.cpp; non-commercial weights; not tried |
| **MOSS-Music 8B** | runs only in an engine of its own |
| **Qwen3-Omni 30B Captioner** | larger than a 16 GB card |

## Known limits

- German lyrics are readable, sometimes with a clumsy rhyme. A second try usually helps.
- The model is loaded again for every request.
- For video, *Change wording* leaves the separate fields for spoken lines, sound and music alone.
