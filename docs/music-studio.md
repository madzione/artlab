# Music studio

Songs and instrumentals with [ACE Music](https://acemusic.ai) V1 Flash, records to put them on, and tools to finish them. Three tools in the rail: **Generate**,
**Records** and **Finish**.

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
| **ACE-Step** in audio.cpp | has covers, repainting and stems, which this model lacks. artlab offers one music model on purpose |
| **`audiocpp_server`** | would save four seconds per song and could play while composing, but keeps a second model on the card |
| **F16 or Q4 weights** | Q8 is the engine's advice: Q4 lost two of eight lyric lines |
| **MP3** | needs LAME in the FFmpeg build; FLAC and Opus cover saving |

## Known limits

- No covers, stems or extending of an existing song.
- A song can end earlier than asked. The player and the record use the real length.
- Neither the FLAC nor the Opus export has cross-fades between songs.
