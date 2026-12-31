# Music studio

Songs and instrumentals with [ACE Music](https://acemusic.ai) V1 Flash, records to put them on, stem separation, voice design & singing voice conversion, and tools to finish them. Five tools in the rail: **Generate**,
**Records**, **Separate**, **Voice** and **Finish**.

## Generate

A description, instrumental or with lyrics, up to ten minutes at 48 kHz stereo (`music generate "…" [--lyrics "…"] [--seconds 30] [--language de]`).

- **Lyrics** take section labels: `[Intro]`, `[Verse]`, `[Pre-Chorus]`, `[Chorus]`, `[Bridge]`, `[Outro]`. 50 languages, or detected.
- **Too many words:** a song that is too short ends before its lyrics. The panel counts how many lines fit (one every 5.5 seconds), and the prompt helper can
  shorten or extend them, or write them.
- **New song or new version:** changed words can become another version of the same song. *More like this* takes a new seed, *Use these settings* the same one.
- **Describe a song…** writes a description from music you have ([prompt-helper.md](prompt-helper.md#describe-a-song)).
- **Advanced:** steps (15), sampler, plan depth, and writing a score first.

The song plays in the studio with its waveform; click or drag to seek.

### Engine and time

`audiocpp_cli` of [audio.cpp](https://github.com/0xShug0/audio.cpp) (Apache-2.0) runs once per song on Vulkan and loads in about four seconds. A song takes
**4.5 s plus 0.47 s per second of music**: a minute of music in about 33 s. The engine reports no progress, so the bar is an estimate.

In a check with speech recognition, all eight lines of a two-minute song came back in order.

## Records

A record is a single, an EP or an album: a title, an artist, a cover, an **artist style** and songs in order (`record new|list|show|…`).

- **Artist style.** What all songs of an artist share. A song on the record adds only its own wording. A new record of the same artist starts
  with the style of the latest one.
- **Joining style and song.** *As written* puts one text before the other. *Blended* lets the prompt helper write one text in which the song wins. This matters
  when the two disagree: with a synth style and a song asking for a piano without drums, plain joining gave a piano in none of three tries and blending in three
  of three. The text the model gets is shown and can be edited.
- **Suggest songs…** plans names and wordings from the title and the style. Planned songs can wait on the record and be made later.
- **Cover** by Qwen-Image 2.1, with title and artist lettered into the picture or not; from the gallery; or from a file.
- **Older style.** Every version keeps the style it was made with. After a change, songs in use show *older style* and can be made again.
- **Save the record…** writes a folder with numbered, tagged songs, the cover and a playlist, as FLAC, Opus or WAV. WAV can't carry a cover. Loudness stays as it
  is, or becomes even per song or for the whole record.

A song can be on several records. Taking it off, or deleting a record, never deletes the song.

**The same singer on every song isn't guaranteed.** The model takes no reference voice. A precise voice in the artist style brings songs closer.

## Separate

Six-stem voice and instrument separation with **BS-RoFormer-SW** (`music separate <song-or-file> [--stems vocals,drums,bass,guitar,piano,other,instrumental] [--overlap 4] [--out-dir DIR]`).

- **Source:** the song open in the player, or any audio/video file on disk (WAV, FLAC, MP3, OGG, Opus, M4A, AAC, AIFF). FFmpeg converts the input to 44.1 kHz stereo float32 WAV for the model; an external file is imported as a song in the Gallery with its separated stems attached. Audio files can also be dragged into the Music studio or brought in with `music import <file>`.
- **Six stems in one pass:** **vocals**, **drums**, **bass**, **guitar**, **piano** and **other** share one backbone pass, so keeping more stems adds no GPU time. An optional **Instrumental** track sums the five non-vocal stems.
- **Saved with the song version:** kept stems are stored inside the song's asset folder alongside that version (`music-N-stems/`) with their own provenance, and move or delete with the version (including across Merge and Split). Songs with separated audio show a stems indicator on their Gallery card, in the player header, in Versions, on Records, and in `artlab list`. When a newer version of the song is generated or finished, separated audio from an older version is flagged as **outdated** until the new version is separated.
- **Audition and custom mix:** on the Separate stage, saved stems can be played, deleted individually to the trash, saved individually or into a folder, promoted to their own song in the Gallery, or summed in any subset into a new custom mix (pure Rust, no GPU).
- **Overlap (`bs_roformer.num_overlap`):** 4 (Best, package default), 2 (Fast, ~2× faster) or 1 (Draft, single pass).
- **Engine and weights:** runs in the same `audiocpp_cli` (`--task sep --family bs_roformer`) on Vulkan. Setup › Music offers [audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf)'s Q8_0 GGUF (188 MB; upstream validation measured 0.999995 waveform cosine against F32), or artlab auto-discovers a `bs-roformer-sw-*.gguf` file placed in *My models*. The upstream BS-RoFormer-SW checkpoint does not declare a weights licence; separated stems record this in their provenance alongside the source audio's licences.

## Voice conversion

Zero-shot singing voice conversion with **SoulX-Singer SVC** (`music convert <song-or-vocals> --voice <voice-or-file> [--vocals-only] [--pitch-shift 0] [--vocal-gain 0] [--steps 32]`).

- **Requires separated vocals:** works on any separated song in the Gallery (at least its `vocals` stem from **Separate**), or any isolated vocals audio file on disk. If the open song isn't separated yet, the panel links directly to Separate.
- **Target voice:** pick any saved reusable **Voice** (created in the Voice designer or imported from an audio sample), any existing audio/video file on disk (+ optional transcript/notes), or another separated song's `vocals` stem. SoulX-Singer SVC converts purely from audio — no transcript is required. Reference audio is converted to 24 kHz mono and capped at 25 s (within Whisper's 30 s encoder window).
- **Output and remix:** by default, the converted vocals (24 kHz mono from SoulX-Singer) are resampled to match the accompaniment, auto-levelled to match the original vocals' loudness (plus any **Vocal level** offset), mixed with the song's accompaniment (`instrumental` or summed non-vocal stems), and saved as a **new song version** with its separated stems (`<unit>-stems/` holding the converted vocals + copied accompaniment stems) attached. Switching **Mix with accompaniment** off (or `--vocals-only`) saves converted vocals only. Original song details (description, artist style, lyrics, language, ACE Music settings and licences) carry forward onto the converted version, and voice-converted versions are marked with a microphone indicator in the player header, details view, Versions strip and tab, Gallery cards, Separate, Records, and `artlab list`.
- **Stage playback and stems:** the Voice stage includes a full interactive waveform and transport bar (play/pause, skip back, active track indicator, live time, loop, volume), all separated stems with seekable waveforms and position-synced A/B switching between the full mix and individual stems, the saved voices library, and the song's Versions strip for comparing original and converted takes.
- **Pitch:** quick key-safe octave chips (`−12`, `0`, `+12`) keep vocals in key with the accompaniment; a `−24..+24` semitone slider and optional **Auto pitch shift** (median pitch matching when shift is 0; best for vocals-only) are also available.
- **Engine and weights:** runs in `audiocpp_cli` (`--task svc --family soulx_singer`) on Vulkan. Setup › Music offers [audio-cpp/SoulX-Singer-GGUF](https://huggingface.co/audio-cpp/SoulX-Singer-GGUF)'s self-contained Q8_0 GGUF (1.59 GB; Apache-2.0, bundling Whisper-base MIT and RMVPE MIT), or artlab auto-discovers `soulx-singer-svc-*.gguf` in *My models*.

## Voice designer

Create and manage reusable voices (`music voice design|import|list|rename|delete`) stored under `<library>/voices/<id>/` (or inside the encrypted vault when created while hidden assets are shown):

- **Design from a description:** **Qwen3-TTS 12Hz 1.7B VoiceDesign** (`--task vdes --family qwen3_tts`, Vulkan) synthesizes a 24 kHz mono voice sample from a natural-language voice description (`--instruct`), a sample phrase (`--text`), and an optional language across 10 languages (English, German, French, Spanish, Italian, Portuguese, Russian, Chinese, Japanese, Korean). Setup › Music offers [audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf)'s Q8_0 GGUF (2.82 GB; Apache-2.0), or artlab auto-discovers `qwen3-tts-12hz-1.7b-voicedesign-*.gguf` in *My models*.
- **Import existing audio samples:** bring in any audio/video file on disk (WAV, FLAC, MP3, OGG, Opus, M4A, AAC, AIFF…) or capture a song's separated `vocals` stem directly as a reusable Voice, with optional transcript text and notes stored in `voice.json`.
- **Audition and reuse:** saved voices show waveforms in the Voice stage with click/drag seek, inline rename, transcript/notes editing, regeneration with a new seed (for designed voices), and one-click selection as the target voice for **Convert**.

## Finish

Plain signal processing in Rust, no model (`music finish <song>`): trim, fades, a **seamless loop** for games (the end is cross-faded into the start) and
even loudness at −14, −16 or −18 LUFS. The measurement follows ITU-R BS.1770-4 and was checked against EBU Tech 3341 and FFmpeg. Each result is a new
version.

## The licence of ACE Music V1 Flash

Setup downloads [audio-cpp/ACE-Music-V1-Flash-GGUF](https://huggingface.co/audio-cpp/ACE-Music-V1-Flash-GGUF) in Q8 (6.8 GB), with its licence. The
revision is pinned to the one that goes with artlab's audio.cpp: later ones hold the same tensors, but option names of later versions. The ACE Music v1 Flash
Community License Agreement:

- **Songs are yours**, commercial use included. They must not be used to train other AI models (§5.3), and imitating a real singer without consent is not allowed.
- **Attribution** (§3): a product with the model must show "ACE Music", linked to acemusic.ai, on the screen where music is made or played, in a command
  line's help and in the README. That is why it stands at the foot of the Music rail.
- **Offering the model as a service** (§4.3): a hosted service mainly for making music needs a separate licence. artlab hosts nothing: it runs on your own
  computer with the file you downloaded, and music is one of its four studios. Above USD 500,000 yearly revenue a licence is needed too (§4.2).

artlab writes "AI-generated with ACE Music v1 Flash" into each WAV.

## Alternatives evaluated

| Alternative | Result |
|---|---|
| **ACE-Step** in audio.cpp | has covers, repainting and stems, which ACE Music V1 Flash lacks. Separate covers six-stem splitting for any song or audio file via BS-RoFormer-SW |
| **HTDemucs 6-stem** | also supported by audio.cpp, but BS-RoFormer-SW separates vocals and instruments more cleanly |
| **Standalone `BSRoformer.cpp` or ONNX Runtime** | would add another C++ engine or runtime; `audio.cpp` already ships with artlab and runs `bs_roformer` on Vulkan with F32-accumulating Flash Attention |
| **F32 BS-RoFormer-SW weights (699 MB)** | Q8_0 (188 MB) is nearly 4× smaller and faster with 0.999995 waveform cosine against F32; an F32 file in *My models* is still auto-discovered |
| **Seed-VC (`v1_svc`)** for singing voice conversion | also in `audio.cpp` with 44.1 kHz BigVGAN, but upstream is archived read-only, GPL-3.0 licensed, and speech-VC origin rather than singing-first |
| **Vevo2 (`style_preserved_svc`)** for singing voice conversion | also in `audio.cpp` (~3.2 GB Q8_0) with strong prosody disentanglement, but weights are CC-BY-NC-ND-4.0 (non-commercial, no derivatives) |
| **RVC** for singing voice conversion | high timbre accuracy once trained, but requires 10+ minutes of training data per voice and cannot run zero-shot from a designed voice or short sample |
| **YingMusic-Singer-Plus** | also in `audio.cpp`, but targets lyric replacement rather than audio-only SVC, adds an eSpeak-ng dependency, and carries a restricted codec licence |
| **MOSS-VoiceGenerator** for Voice designer | Apache-2.0 and expressive in `audio.cpp`, but ~5.7 GB (BF16 backbone; F16 produces NaN), supports only English and Chinese, and has ~2% empty text-mode starts |
| **OmniVoice** for Voice designer | 600+ languages in `audio.cpp`, but pre-trained weights are CC-BY-NC (non-commercial) |
| **`audiocpp_server`** | would save four seconds per song and could play while composing, but keeps a second model on the card |
| **F16 or Q4 weights** | Q8 is the engine's advice for ACE Music: Q4 lost two of eight lyric lines |
| **MP3** | needs LAME in the FFmpeg build; FLAC and Opus cover saving |

## Known limits

- No covers or extending of an existing song.
- A song can end earlier than asked. The player and the record use the real length.
- Neither the FLAC nor the Opus export has cross-fades between songs.
- BS-RoFormer-SW operates at 44.1 kHz, so 48 kHz songs are resampled to 44.1 kHz when separated.
- SoulX-Singer SVC outputs 24 kHz mono vocals (resampled up to match accompaniment when remixed) and caps reference audio to Whisper's 30 s window (artlab trims references to 25 s). Non-octave pitch shifts will move vocals out of key relative to the original accompaniment.
